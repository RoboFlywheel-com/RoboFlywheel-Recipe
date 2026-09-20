#!/usr/bin/env python3
"""Phase 5 (dataset-agnostic): validate a converted dataset against LeRobot v2.1.

Global invariants — checked over the WHOLE dataset, never sampled. Sampling is
how a dataset with a hole in its episode numbering passes review: the sample
happens to miss the bad region.

  1. lerobot's own metadata loader accepts meta/ (when lerobot is installed)
  2. episodes.jsonl indices are exactly 0..N-1 and agree with info.json
  3. episode lengths sum to total_frames; every task_index resolves
  4. episodes_stats.jsonl covers exactly the same episodes
  5. raw_annotations.jsonl (if present) has one line per episode
  6. --full-index: every parquet's `index` column is globally contiguous

Per-episode checks on a sample (--episodes):
  7. parquet rows == declared length, timestamps == frame_index/fps within 1e-4 s
  8. every declared feature present with the declared width, no NaN/Inf
  9. every video exists, decodes to exactly `length` frames, and its packet
     timestamps match the parquet timestamps within 1e-4 s
 10. episodes_stats entries carry min/max/mean/std/count, image stats are (3,1,1)

Add a dataset-specific round-trip check (output vs source) at the marked hook —
that is the only check that catches a systematically wrong mapping.

Usage: python3 validate.py --dataset <name> --out-root <root> [--episodes 20]
                           [--full-index]
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lerobot_io as L

TOL = L.SYNC_TOL


def as_2d(col):
    """A parquet column -> (N, D), whether it holds fixed-size lists or scalars."""
    v = col.to_numpy()
    if len(v) and isinstance(v[0], (np.ndarray, list)):
        return np.stack([np.asarray(x) for x in v])
    return np.asarray(v).reshape(-1, 1)


def index_range(args_tuple):
    """(first, last, n) of one parquet's `index` column, read column-only."""
    import pyarrow.parquet as pq
    out_dir, i, chunk_size = args_tuple
    t = pq.read_table(L.parquet_path(out_dir, i, chunk_size), columns=["index"])
    a = t.column("index").to_numpy()
    return i, (int(a[0]), int(a[-1]), len(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--full-index", action="store_true",
                    help="read every parquet to verify global index continuity")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    root = Path(args.out_root) / args.dataset
    out_dir = str(root)
    failures = []
    info = json.load(open(root / "meta/info.json"))
    fps = info["fps"]
    chunk_size = info["chunks_size"]
    feats = info["features"]
    video_keys = [k for k, v in feats.items() if v["dtype"] == "video"]
    depth_keys = {k for k in video_keys
                  if feats[k].get("info", {}).get("video.is_depth_map")}
    vec_keys = [k for k, v in feats.items()
                if k not in L.BOOKKEEPING and v["dtype"] != "video"]

    print(f"[{args.dataset}] {info['codebase_version']} "
          f"episodes={info['total_episodes']} frames={info['total_frames']} "
          f"tasks={info['total_tasks']} fps={fps} robot={info.get('robot_type')}")
    print(f"  videos ({len(video_keys)}, depth={len(depth_keys)}):",
          [k.split('.')[-1] for k in video_keys])
    print(f"  vectors ({len(vec_keys)}):",
          [f"{k.split('.', 1)[-1]}[{feats[k]['shape'][0]}]" for k in vec_keys])
    for k in vec_keys:
        if not feats[k].get("names"):
            print(f"  WARNING: {k} has no per-dimension names")

    # ---- 1. lerobot's own loader --------------------------------------------
    try:
        from lerobot.datasets.lerobot_dataset import (LeRobotDatasetMetadata,
                                                      CODEBASE_VERSION)
        meta = object.__new__(LeRobotDatasetMetadata)
        meta.repo_id = f"local/{args.dataset}"
        meta.root, meta.revision = root, CODEBASE_VERSION
        meta.load_metadata()
        assert meta.total_episodes == info["total_episodes"]
        print("  lerobot metadata loader: OK")
    except ImportError:
        print("  lerobot not installed — skipping official loader check")
    except Exception as e:                                          # noqa: BLE001
        failures.append(f"lerobot metadata loader: {e}")

    # ---- 2-5. global meta invariants ----------------------------------------
    eps = L.load_jsonl(root / "meta/episodes.jsonl")
    got = [e["episode_index"] for e in eps]
    if got != list(range(len(got))):
        bad = [i for i, g in enumerate(got) if i != g][:5]
        failures.append(f"episodes.jsonl indices not contiguous (first bad {bad})")
    if len(got) != info["total_episodes"]:
        failures.append(f"episodes.jsonl has {len(got)} lines != total_episodes "
                        f"{info['total_episodes']}")
    n_frames = sum(e["length"] for e in eps)
    if n_frames != info["total_frames"]:
        failures.append(f"episode lengths sum {n_frames} != total_frames "
                        f"{info['total_frames']}")

    tasks = {json.loads(l)["task"] for l in open(root / "meta/tasks.jsonl")
             if l.strip()}
    unknown = {t for e in eps for t in e["tasks"]} - tasks
    if unknown:
        failures.append(f"episodes cite tasks absent from tasks.jsonl: "
                        f"{sorted(unknown)[:3]}")
    if len(tasks) != info["total_tasks"]:
        failures.append(f"tasks.jsonl has {len(tasks)} unique tasks != "
                        f"total_tasks {info['total_tasks']}")

    stat_lines = L.load_jsonl(root / "meta/episodes_stats.jsonl")
    if [s["episode_index"] for s in stat_lines] != got:
        failures.append("episodes_stats.jsonl episodes != episodes.jsonl episodes")

    ann = root / "meta/raw_annotations.jsonl"
    if ann.exists():
        n_ann = sum(1 for l in open(ann) if l.strip())
        if n_ann != info["total_episodes"]:
            failures.append(f"raw_annotations.jsonl has {n_ann} lines != "
                            f"{info['total_episodes']} episodes")
    else:
        print("  raw_annotations.jsonl absent (ok only if the source carries no "
              "annotations at all)")

    # ---- 6. full global index continuity ------------------------------------
    if args.full_index:
        print(f"  reading `index` from {len(got)} parquet files...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            ranges = dict(pool.map(index_range,
                                   [(out_dir, i, chunk_size) for i in got]))
        base = 0
        for i in got:
            first, last, n = ranges[i]
            if first != base or last != base + n - 1:
                failures.append(f"ep{i}: index [{first},{last}] != expected "
                                f"[{base},{base + n - 1}]")
                break
            if n != eps[i]["length"]:
                failures.append(f"ep{i}: parquet rows {n} != length {eps[i]['length']}")
                break
            base += n
        else:
            print(f"  global index contiguous over all {len(got)} episodes: OK")

    # ---- 7-10. sampled per-episode checks -----------------------------------
    import av
    step = max(1, len(eps) // max(args.episodes, 1))
    sample = eps[::step][:args.episodes]
    for ep in sample:
        i = ep["episode_index"]
        df = pd.read_parquet(L.parquet_path(out_dir, i, chunk_size))
        if len(df) != ep["length"]:
            failures.append(f"ep{i}: rows {len(df)} != length {ep['length']}")
        ts = df["timestamp"].to_numpy()
        want = np.arange(len(df)) / fps
        if len(df) and np.max(np.abs(ts - want)) >= TOL:
            failures.append(f"ep{i}: timestamps drift "
                            f"{np.max(np.abs(ts - want)):.2e}s (tol {TOL})")
        for k in vec_keys:
            if k not in df.columns:
                failures.append(f"ep{i}: column {k} missing from parquet")
                continue
            col = as_2d(df[k])
            if col.shape[1] != feats[k]["shape"][0]:
                failures.append(f"ep{i} {k}: width {col.shape[1]} != "
                                f"declared {feats[k]['shape'][0]}")
            elif col.dtype.kind == "f" and not np.isfinite(col).all():
                failures.append(f"ep{i} {k}: contains NaN/Inf")
        for vk in video_keys:
            vp = L.video_path(out_dir, i, vk, chunk_size)
            if not os.path.exists(vp):
                failures.append(f"ep{i} {vk}: video missing")
                continue
            try:
                with av.open(vp) as c:
                    s = c.streams.video[0]
                    pts = sorted(float(p.pts * s.time_base) for p in c.demux(s)
                                 if p.pts is not None)
            except Exception as e:                                  # noqa: BLE001
                failures.append(f"ep{i} {vk}: unreadable ({e}) — an interrupted "
                                f"encode leaves exactly this")
                continue
            if len(pts) != len(df):
                failures.append(f"ep{i} {vk}: {len(pts)} frames != {len(df)} rows")
            elif len(df) and np.max(np.abs(np.asarray(pts) - ts)) >= TOL:
                failures.append(f"ep{i} {vk}: pts drift "
                                f"{np.max(np.abs(np.asarray(pts) - ts)):.2e}s")

    by_index = {s["episode_index"]: s for s in stat_lines}
    for ep in sample:
        s = by_index.get(ep["episode_index"])
        if s is None:
            continue
        for k, v in s["stats"].items():
            if not {"min", "max", "mean", "std", "count"} <= set(v):
                failures.append(f"ep{s['episode_index']} stats[{k}]: missing fields")
        for vk in video_keys:
            if vk not in s["stats"]:
                failures.append(f"ep{s['episode_index']} stats[{vk}]: missing")
                continue
            shape = np.array(s["stats"][vk]["mean"]).shape
            if shape != (3, 1, 1):
                failures.append(f"ep{s['episode_index']} stats[{vk}]: shape "
                                f"{shape} != (3,1,1) — lerobot's validator "
                                f"rejects anything else for an image key")

    # ---- dataset-specific round-trip hook -----------------------------------
    # Decode one episode straight from the SOURCE and compare against the output:
    # state/action columns element-wise, and for lossless depth, the decoded mp4
    # bit-for-bit. This is what catches a wrong column mapping, a swapped
    # left/right, an off-by-one in a downsample, or BGR/RGB inversion. Nothing
    # above can catch any of those — the output is perfectly self-consistent.
    #
    #   import h5py
    #   man = {m["episode_index"]: m for m in
    #          L.load_jsonl(root / "manifest.jsonl")}
    #   for ep in sample[:2]:
    #       m = man[ep["episode_index"]]
    #       src = os.path.join(minfo["src_root"], m["src_file"])
    #       with h5py.File(src, "r") as f:
    #           ref = f[m["src_trial"]]["joint_pos"][:]
    #       df = pd.read_parquet(L.parquet_path(out_dir, ep["episode_index"],
    #                                           chunk_size))
    #       out = as_2d(df["observation.state.armJoint"])
    #       if not np.allclose(out, ref[:len(df)], atol=1e-6):
    #           failures.append(f"round-trip ep{ep['episode_index']}: "
    #                           f"armJoint != source joint_pos")

    if failures:
        print(f"  FAIL ({len(failures)}):")
        for f in failures[:25]:
            print("   -", f)
        sys.exit(1)
    print(f"  PASS: global invariants + {len(sample)} sampled episodes")


if __name__ == "__main__":
    main()
