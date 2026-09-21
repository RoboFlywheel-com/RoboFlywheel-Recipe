#!/usr/bin/env python3
"""Phase 3 (dataset-agnostic): episodes_meta/*.json -> LeRobot v2.1 meta/.

Writes meta/{info.json, episodes.jsonl, episodes_stats.jsonl} after enforcing
the invariants a sharded, interruptible conversion can quietly violate:

  * every manifest episode was converted — a hole in episode_index breaks
    lerobot's loader, and a partial run that gets finalized anyway produces meta
    that *looks* fine;
  * the camera set and the feature set are byte-identical across all episodes —
    lerobot requires one schema per dataset, and mixed hardware inside one robot
    directory is the norm, not the exception;
  * the global `index` column is contiguous 0..total_frames-1 — an episode whose
    real length differed from the manifest estimate shifts every later episode's
    base, so those parquets are rewritten here.

Invariants are checked over the WHOLE dataset, never sampled.

Reads   <out-root>/<dataset>/{manifest_info.json, manifest.jsonl,
                              episodes_meta/*.json, meta/tasks.jsonl}
Writes  <out-root>/<dataset>/meta/{info.json, episodes.jsonl, episodes_stats.jsonl}

Usage: python3 finalize.py --dataset <name> --out-root <root> [--allow-missing]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lerobot_io as L


def patch_index(args_tuple):
    """Rewrite one parquet's global `index` column. Returns 1 if it changed."""
    out_dir, i, base, chunk_size = args_tuple
    path = L.parquet_path(out_dir, i, chunk_size)
    df = pd.read_parquet(path)
    want = np.arange(len(df), dtype=np.int64) + base
    if np.array_equal(df["index"].to_numpy(), want):
        return 0
    df["index"] = want
    L.write_parquet(pa.Table.from_pandas(df, preserve_index=False), path)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--allow-missing", action="store_true",
                    help="finalize a partial dataset (leaves index holes — the "
                         "result is NOT a loadable lerobot dataset; debug only)")
    ap.add_argument("--index-workers", type=int, default=16)
    args = ap.parse_args()

    out_dir = os.path.join(args.out_root, args.dataset)
    meta_dir = os.path.join(out_dir, "meta")
    minfo = json.load(open(os.path.join(out_dir, "manifest_info.json")))
    manifest = L.load_jsonl(os.path.join(out_dir, "manifest.jsonl"))
    chunk_size = minfo.get("chunks_size", L.CHUNK_SIZE)

    ep_meta_dir = os.path.join(out_dir, "episodes_meta")
    metas = {}
    for name in sorted(os.listdir(ep_meta_dir)):
        if name.endswith(".json"):
            m = json.load(open(os.path.join(ep_meta_dir, name)))
            metas[m["episode_index"]] = m
    if not metas:
        sys.exit("no converted episodes found in episodes_meta/")

    # ---- completeness --------------------------------------------------------
    missing = [m["episode_index"] for m in manifest
               if m["episode_index"] not in metas]
    if missing:
        msg = (f"{len(missing)} of {len(manifest)} episodes not converted "
               f"(first: {missing[:10]}) — rerun the covering shards")
        if not args.allow_missing:
            sys.exit("ERROR: " + msg)
        print("WARNING: " + msg, file=sys.stderr)

    ep_indices = sorted(metas)
    if not args.allow_missing and ep_indices != list(range(len(ep_indices))):
        sys.exit(f"ERROR: episode indices are not 0..N-1 "
                 f"(got {ep_indices[:5]}..{ep_indices[-3:]})")

    # ---- schema consistency across every episode -----------------------------
    ref_cams = tuple(sorted(metas[ep_indices[0]]["video_keys"]))
    ref_stats = tuple(sorted(metas[ep_indices[0]]["stats"]))
    for i in ep_indices:
        if tuple(sorted(metas[i]["video_keys"])) != ref_cams:
            sys.exit(f"ERROR: inconsistent camera set at ep{i}:\n"
                     f"  {sorted(metas[i]['video_keys'])}\n  != {list(ref_cams)}\n"
                     f"  -> split these into separate datasets at manifest time")
        if tuple(sorted(metas[i]["stats"])) != ref_stats:
            extra = set(metas[i]["stats"]) - set(ref_stats)
            gone = set(ref_stats) - set(metas[i]["stats"])
            sys.exit(f"ERROR: inconsistent feature set at ep{i} "
                     f"(extra={sorted(extra)}, missing={sorted(gone)})")

    features = dict(minfo["features"])
    for k, dtype in L.BOOKKEEPING.items():
        features[k] = {"dtype": dtype, "shape": [1], "names": None}
    declared = set(features)
    if declared != set(ref_stats):
        sys.exit(f"ERROR: manifest_info features != episode stats keys\n"
                 f"  only in manifest_info: {sorted(declared - set(ref_stats))}\n"
                 f"  only in episodes:      {sorted(set(ref_stats) - declared)}")
    if set(ref_cams) - declared:
        sys.exit(f"ERROR: video keys not declared in features: "
                 f"{sorted(set(ref_cams) - declared)}")

    # ---- global `index` continuity ------------------------------------------
    # convert_shard wrote `index` from a base it assumed before reading the data.
    # Recompute from the real lengths and rewrite whatever disagrees.
    real, acc = {}, 0
    for i in ep_indices:
        real[i] = acc
        acc += metas[i]["length"]
    total_frames = acc

    mode = minfo.get("index_base", "manifest")
    if mode == "manifest" and all("length" in m for m in manifest):
        assumed, acc2 = {}, 0
        for m in manifest:
            assumed[m["episode_index"]] = acc2
            acc2 += m["length"]
    else:                                     # shards wrote a 0-based local index
        assumed = {i: 0 for i in ep_indices}
    todo = [(out_dir, i, real[i], chunk_size)
            for i in ep_indices if assumed.get(i) != real[i]]
    if todo:
        print(f"checking global index in {len(todo)} parquet files "
              f"({args.index_workers} threads)...", flush=True)
        with ThreadPoolExecutor(max_workers=args.index_workers) as pool:
            n_patched = sum(pool.map(patch_index, todo))
        print(f"patched {n_patched}")

    # ---- write meta ----------------------------------------------------------
    tasks_path = os.path.join(meta_dir, "tasks.jsonl")
    if not os.path.isfile(tasks_path):
        sys.exit(f"ERROR: {tasks_path} missing — build_manifest.py writes it")
    n_tasks = sum(1 for l in open(tasks_path) if l.strip())

    with L.atomic_write(os.path.join(meta_dir, "episodes.jsonl")) as f:
        for i in ep_indices:
            f.write(json.dumps({"episode_index": i, "tasks": metas[i]["tasks"],
                                "length": metas[i]["length"]},
                               ensure_ascii=False) + "\n")
    with L.atomic_write(os.path.join(meta_dir, "episodes_stats.jsonl")) as f:
        for i in ep_indices:
            f.write(json.dumps({"episode_index": i, "stats": metas[i]["stats"]},
                               ensure_ascii=False) + "\n")

    info = {
        "codebase_version": L.CODEBASE_VERSION,
        "robot_type": minfo["robot_type"],
        "total_episodes": len(ep_indices),
        "total_frames": total_frames,
        "total_tasks": n_tasks,
        "total_videos": len(ep_indices) * len(ref_cams),
        "total_chunks": ep_indices[-1] // chunk_size + 1,
        "chunks_size": chunk_size,
        "fps": minfo["fps"],
        "splits": minfo.get("splits", {"train": f"0:{len(ep_indices)}"}),
        "data_path": L.DATA_PATH,
        "video_path": L.VIDEO_PATH,
        "features": features,
    }
    with L.atomic_write(os.path.join(meta_dir, "info.json")) as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in info.items() if k != "features"},
                     indent=2, ensure_ascii=False))
    print(f"features ({len(features)}): {list(features)}")
    print(f"meta written to {meta_dir}")


if __name__ == "__main__":
    main()
