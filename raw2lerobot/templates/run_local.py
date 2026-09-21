#!/usr/bin/env python3
"""Driver: convert -> finalize -> (annotations) -> validate -> schema evidence,
on this machine.

Single machine, all cores:
    python3 run_local.py --dataset <name> --out-root <out> --src-root <raw>

Several machines / a SLURM array / a few tmux panes — each takes one shard,
and the shard that owns id 0 waits for the markers and finalizes:
    python3 run_local.py ... --num-shards 4 --shard-id $I --wait

Sharding rules that matter:

  * shards are balanced BY COST, not by episode count. When episodes-per-source
    -file varies (deduplication, variable-length units), an equal-episode split
    can hand one shard several times another's read volume.
  * a shard boundary never falls inside a source unit, so no source file is read
    twice no matter how many shards run.
  * shards write disjoint files, so there is no lock and no rendezvous — only
    marker files on the shared output directory.
  * everything is idempotent, so a shard that dies is re-run with the identical
    command and picks up exactly where it stopped.

Phases are chained with hard failure propagation: finalize NEVER runs on a
half-converted dataset. Finalizing partial data produces meta that looks
plausible and is wrong, and the error surfaces much later.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

# Cost model for balancing shards; tune from one real run's timings.
SEC_PER_GB = 6.0          # sustained read throughput of the source storage
SEC_PER_EPISODE = 7.0     # decode + encode cost of one episode


def unit_cost(ur, sec_per_gb, sec_per_ep):
    return (ur.get("bytes", 0) / 1e9 * sec_per_gb
            + (ur["end"] - ur["start"]) * sec_per_ep)


def shard_slices(unit_ranges, n_shards, sec_per_gb, sec_per_ep):
    """Partition contiguous source-unit ranges into `n_shards` balanced groups."""
    costs = [unit_cost(ur, sec_per_gb, sec_per_ep) for ur in unit_ranges]
    target = sum(costs) / max(n_shards, 1)
    groups = [[] for _ in range(n_shards)]
    r, acc = 0, 0.0
    for ur, c in zip(unit_ranges, costs):
        groups[r].append(ur)
        acc += c
        if r < n_shards - 1 and acc >= target * (r + 1):
            r += 1
    return [((g[0]["start"], g[-1]["end"]) if g else (0, 0)) for g in groups], \
           [sum(unit_cost(u, sec_per_gb, sec_per_ep) for u in g) for g in groups]


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=HERE).returncode


def wait_for(path, timeout_s, what, poll=30):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > timeout_s:
            sys.exit(f"timed out after {timeout_s}s waiting for {what} ({path})")
        time.sleep(poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--src-root", default="")
    ap.add_argument("--workers", type=int, default=max(os.cpu_count() // 2, 1),
                    help="processes inside this shard")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--wait", action="store_true",
                    help="shard 0 waits for the other shards, then finalizes")
    ap.add_argument("--wait-hours", type=float, default=48)
    ap.add_argument("--stage-dir", default="")
    ap.add_argument("--validate-episodes", type=int, default=20)
    ap.add_argument("--sec-per-gb", type=float, default=SEC_PER_GB)
    ap.add_argument("--sec-per-episode", type=float, default=SEC_PER_EPISODE)
    ap.add_argument("--plan", action="store_true", help="print the split, exit")
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--skip-schema", action="store_true",
                    help="skip phase 6a (meta/schema.json evidence)")
    args = ap.parse_args()

    ds_dir = os.path.join(args.out_root, args.dataset)
    minfo_path = os.path.join(ds_dir, "manifest_info.json")
    if not os.path.isfile(minfo_path):
        sys.exit(f"{minfo_path} missing — run phases 0 and 1 first:\n"
                 f"  python3 scan_source.py --src-root <raw> "
                 f"--out {args.out_root}/source_scan.jsonl\n"
                 f"  python3 build_manifest.py --scan {args.out_root}/"
                 f"source_scan.jsonl --out-root {args.out_root} "
                 f"--src-root <raw>")
    minfo = json.load(open(minfo_path))
    src_root = args.src_root or minfo.get("src_root", "")

    slices, costs = shard_slices(minfo["unit_ranges"], args.num_shards,
                                 args.sec_per_gb, args.sec_per_episode)
    if args.plan or args.num_shards > 1:
        print(f"[{args.dataset}] {minfo['total_episodes']} episodes, "
              f"{len(minfo['unit_ranges'])} units -> {args.num_shards} shard(s):")
        for i, ((s, e), c) in enumerate(zip(slices, costs)):
            print(f"  shard {i}: episodes [{s},{e})  {e - s:6d} ep  "
                  f"est {c / 3600:6.2f} h")
    if args.plan:
        return 0

    # ---- phase 2: this shard's slice ----------------------------------------
    start, end = slices[args.shard_id]
    rc = 0
    if start < end:
        cmd = [sys.executable, "convert_shard.py", "--dataset", args.dataset,
               "--out-root", args.out_root, "--start", start, "--end", end,
               "--workers", args.workers]
        if src_root:
            cmd += ["--src-root", src_root]
        if args.stage_dir:
            cmd += ["--stage-dir", args.stage_dir]
        rc = run(cmd)
        if args.num_shards > 1:
            # Marker written even on partial failure, so shard 0 is never stuck;
            # finalize refuses to run on an incomplete dataset anyway.
            with open(os.path.join(
                    ds_dir, f".done_shard_{args.shard_id}_of_{args.num_shards}"),
                    "w") as f:
                json.dump({"rc": rc, "start": start, "end": end}, f)
        if rc != 0:
            print("WARNING: shard had failures (see failed_*.jsonl)", flush=True)

    if args.shard_id != 0:
        return 0
    if args.num_shards > 1:
        if not args.wait:
            print(f"\nshard 0 done. Rerun with --wait (or run finalize.py "
                  f"yourself) once all {args.num_shards} shards finish.")
            return rc
        for r in range(args.num_shards):
            if slices[r][0] >= slices[r][1]:      # empty slice -> no marker coming
                continue
            wait_for(os.path.join(ds_dir,
                                  f".done_shard_{r}_of_{args.num_shards}"),
                     timeout_s=args.wait_hours * 3600, what=f"shard {r}")

    # ---- phases 3-5 ---------------------------------------------------------
    if run([sys.executable, "finalize.py", "--dataset", args.dataset,
            "--out-root", args.out_root]) != 0:
        sys.exit("finalize failed — do NOT run validate on this output")
    if os.path.isfile(os.path.join(HERE, "convert_annotations.py")):
        run([sys.executable, "convert_annotations.py", "--dataset", args.dataset,
             "--out-root", args.out_root])
    if args.skip_validate:
        return 0
    rc = run([sys.executable, "validate.py", "--dataset", args.dataset,
              "--out-root", args.out_root,
              "--episodes", args.validate_episodes])
    print("ALL DONE" if rc == 0 else "VALIDATION FAILED", flush=True)

    # ---- phase 6a: evidence for meta/schema.json ----------------------------
    # Only the deterministic half runs here. schema.json itself needs someone to
    # look at the camera frames and at whatever rotation the algebra could not
    # decide, so the chain stops at the evidence and says what to do next.
    if rc == 0 and not args.skip_schema:
        if run([sys.executable, "schema_probe.py", "--dataset", args.dataset,
                "--out-root", args.out_root]) == 0:
            print(f"\nmeta/schema.json is still missing. Read "
                  f"{ds_dir}/schema_evidence/evidence.json + frames/, write it "
                  f"(references/schema-json.md), then:\n"
                  f"  python3 validate_schema.py --dataset {args.dataset} "
                  f"--out-root {args.out_root}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
