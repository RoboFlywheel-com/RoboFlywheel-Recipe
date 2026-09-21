#!/usr/bin/env python3
"""Phase 6b (dataset-agnostic): validate meta/schema.json against the parquets.

schema.json is the one file in meta/ that a model writes rather than a
converter computes, which makes it the one file that can be confidently,
plausibly wrong. A wrong schema.json is worse than a missing one: downstream
code slices dimension 3:7 as a quaternion, gets three euler angles and a
gripper width, and trains on it without a single error.

So every claim is re-derived from the data:

  1. structure: known groups, list-vs-object shape, legal enum values
  2. addressing: every col_idx exists, every col_arr_idx slice is in bounds and
     matches the column's real width
  3. no bookkeeping column (timestamp/frame_index/episode_index/index/
     task_index) is claimed as a signal
  4. no dimension is claimed twice, by anything
  5. COVERAGE: every non-bookkeeping dimension is claimed by something. What is
     left over is exactly the set of dimensions nobody described — they belong
     in "others", and silence about them is the most common failure here
  6. ROTATION: the declared rotation_type must survive its own algebra on real
     rows — unit norm for a quaternion, |r| <= pi for axis-angle, orthonormal
     rows for 6D. This is what catches a guess.
  7. ordering conventions: translation before rotation in ee_pose, gripper
     opening first
  8. video: the three view buckets partition the real video keys exactly once,
     and undistorted_from points at a key that exists

Usage: python3 validate_schema.py --dataset <name> --out-root <root>
                                  [--episodes 8] [--strict-coverage]
"""

import argparse
import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lerobot_io as L
import schema_probe as P

PI = math.pi

SIGNAL_GROUPS = ["ee_pose", "gripper", "hands", "arm_joint", "head", "waist",
                 "mobile_base", "mano", "others"]
VIDEO_GROUPS = ["main_video_view", "wrist_video_view", "other_video_view"]
EXTRA_GROUPS = ["main_camera_extrinsics"]

ROT_WIDTH = {"axis_angle": 3, "euler": 3, "quaternion": 4, "rotation_6d": 6,
             "rotation_matrix": 9}
SIDES = {"left", "right", "front", "top", "back", "bottom", "top_front",
         "top_left", "top_right", "unknown"}
WRIST_SIDES = {"left", "right"}
VIEW_TYPES = {"image", "depth", "tactile"}
DISTORTS = {"fisheye", "pinhole", "common"}
CONFIDENCES = {"high", "medium", "low"}


def as_list(v):
    """head/waist/mobile_base are objects in the spec, ee_pose/gripper are
    lists. Normalise so one code path validates both."""
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def slice_to_dims(col_arr_idx, shape):
    """A col_arr_idx -> flat row-major dimension indices of that column.

    Three forms, per the spec: a bare int (scalar column), [lo, hi) for a 1-D
    array, and [[lo,hi), ...] per axis for a multi-dimensional one.
    """
    if isinstance(col_arr_idx, (int, np.integer)):
        return [int(col_arr_idx)]
    if not isinstance(col_arr_idx, (list, tuple)) or not col_arr_idx:
        raise ValueError(f"malformed col_arr_idx {col_arr_idx!r}")
    if isinstance(col_arr_idx[0], (list, tuple)):
        if len(col_arr_idx) != len(shape):
            raise ValueError(f"col_arr_idx has {len(col_arr_idx)} axes but the "
                             f"column is {shape}")
        out = []
        for combo in itertools.product(*[range(int(lo), int(hi))
                                         for lo, hi in col_arr_idx]):
            flat = 0
            for ax, v in enumerate(combo):
                flat = flat * shape[ax] + v
            out.append(flat)
        return out
    lo, hi = int(col_arr_idx[0]), int(col_arr_idx[1])
    return list(range(lo, hi))


def walk_entries(schema):
    """Yield (path, entry) for every addressing entry in every signal group."""
    for g in SIGNAL_GROUPS:
        for gi, item in enumerate(as_list(schema.get(g))):
            if not isinstance(item, dict):
                continue
            for side_key in ("action", "observation"):
                for ei, ent in enumerate(item.get(side_key) or []):
                    yield f"{g}[{gi}].{side_key}[{ei}]", ent


def gather(cols, entries, shapes):
    """Entries (in order) -> (N, k) matrix of the dimensions they address.

    Order is load-bearing: the spec says translation first, then rotation, so
    concatenating in declaration order is what reconstructs the pose vector.
    """
    parts = []
    for ent in entries:
        ci = int(ent["col_idx"])
        a = cols.get(ci)
        if a is None:
            return None
        for d in slice_to_dims(ent["col_arr_idx"], shapes[ci]):
            if d >= a.shape[1]:
                return None
            parts.append(a[:, d])
    return np.stack(parts, axis=1) if parts else None


# ---------------------------------------------------------------------------
def check_rotation(fail, warn, tag, block, rot_type, rot_order, conf):
    """Re-derive the declared rotation from real numbers."""
    if rot_type == "quaternion":
        n = np.linalg.norm(block, axis=1)
        dev = float(np.abs(n - 1).max())
        if dev > P.UNIT_TOL:
            fail.append(f"{tag}: declared quaternion but ‖q‖ deviates by "
                        f"{dev:.3f} (range {n.min():.3f}..{n.max():.3f}) — "
                        f"these 4 dimensions are not a quaternion")
            return
        if rot_order not in ("wxyz", "xyzw"):
            fail.append(f"{tag}: quaternion needs rotation_order wxyz or xyzw, "
                        f"got {rot_order!r}")
            return
        absmean = np.abs(block).mean(axis=0)
        real = 0 if rot_order == "wxyz" else 3
        if absmean[real] < absmean.max() - 1e-6:
            biggest = int(np.argmax(absmean))
            msg = (f"{tag}: rotation_order={rot_order} puts the real part at "
                   f"dim {real}, but dim {biggest} has the largest |mean| "
                   f"({[round(float(x), 3) for x in absmean]}) — likely "
                   f"{'xyzw' if rot_order == 'wxyz' else 'wxyz'}")
            (warn if conf in ("medium", "low") else fail).append(msg)
    elif rot_type == "rotation_6d":
        u, v = block[:, :3], block[:, 3:]
        nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        dot = float(np.abs((u * v).sum(axis=1)).max())
        if (float(np.abs(nu - 1).max()) > P.UNIT_TOL
                or float(np.abs(nv - 1).max()) > P.UNIT_TOL
                or dot > P.ORTHO_TOL):
            fail.append(f"{tag}: declared rotation_6d but the two rows are not "
                        f"orthonormal (‖u‖max dev {np.abs(nu - 1).max():.3f}, "
                        f"‖v‖max dev {np.abs(nv - 1).max():.3f}, "
                        f"max|u·v| {dot:.3f}) — a 6-wide block is far more "
                        f"often position+axis_angle")
    elif rot_type == "rotation_matrix":
        R = block.reshape(-1, 3, 3)
        err = float(np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max())
        if err > P.ORTHO_TOL:
            fail.append(f"{tag}: declared rotation_matrix but R Rᵀ deviates "
                        f"from I by {err:.3f}")
        warn.append(f"{tag}: rotation_type=rotation_matrix is outside the four "
                    f"values the spec allows — confirm with the consumer")
    elif rot_type == "axis_angle":
        n = np.linalg.norm(block, axis=1)
        if float(n.max()) > PI + P.AXIS_TOL:
            fail.append(f"{tag}: declared axis_angle but max‖r‖ = {n.max():.3f} "
                        f"> pi, which an axis-angle vector cannot reach — "
                        f"these are euler angles"
                        + (" in degrees" if float(np.abs(block).max()) <= 181
                           else ""))
        elif conf == "high":
            warn.append(f"{tag}: axis_angle marked high confidence, but "
                        f"max‖r‖ = {n.max():.3f} <= pi is also consistent with "
                        f"small euler angles — numbers cannot confirm this, "
                        f"medium is the honest value unless the source says so")
    elif rot_type == "euler":
        amax = float(np.abs(block).max())
        n = np.linalg.norm(block, axis=1)
        if 4.0 < amax <= 181.0:
            warn.append(f"{tag}: euler values reach {amax:.1f} — these look "
                        f"like DEGREES, not radians; make sure the consumer "
                        f"knows")
        elif float(n.max()) <= PI + P.AXIS_TOL and conf == "high":
            warn.append(f"{tag}: euler marked high confidence, but every sample "
                        f"satisfies ‖r‖ <= pi, so axis_angle is equally "
                        f"consistent — medium is the honest value")
    else:
        fail.append(f"{tag}: unknown rotation_type {rot_type!r}")


def check_views(fail, warn, schema, video_keys, depth_keys):
    seen = {}
    for g in VIDEO_GROUPS:
        for i, v in enumerate(as_list(schema.get(g))):
            tag = f"{g}[{i}]"
            if not isinstance(v, dict):
                fail.append(f"{tag}: not an object")
                continue
            k = v.get("key_name")
            if k not in video_keys:
                fail.append(f"{tag}: key_name {k!r} is not a video key of this "
                            f"dataset")
            elif k in seen:
                fail.append(f"{tag}: video key {k!r} already classified in "
                            f"{seen[k]} — each key belongs to exactly one bucket")
            else:
                seen[k] = tag
            allowed = WRIST_SIDES if g == "wrist_video_view" else SIDES
            if v.get("side") not in allowed:
                fail.append(f"{tag}: side {v.get('side')!r} not in "
                            f"{sorted(allowed)}")
            if v.get("type") not in VIEW_TYPES:
                fail.append(f"{tag}: type {v.get('type')!r} not in {sorted(VIEW_TYPES)}")
            elif k in depth_keys and v.get("type") != "depth":
                fail.append(f"{tag}: {k} decodes as a single-plane gray stream "
                            f"(a depth map) but is typed {v.get('type')!r}")
            elif k in video_keys and k not in depth_keys and v.get("type") == "depth":
                fail.append(f"{tag}: {k} is a colour stream but typed depth")
            if v.get("distort") not in DISTORTS:
                fail.append(f"{tag}: distort {v.get('distort')!r} not in "
                            f"{sorted(DISTORTS)}")
            src = v.get("undistorted_from")
            if src is not None and src not in video_keys:
                fail.append(f"{tag}: undistorted_from {src!r} is not a video key")
            if src is not None and src == k:
                fail.append(f"{tag}: undistorted_from points at itself")
            if "camera_intrinsics" not in v:
                warn.append(f"{tag}: camera_intrinsics missing — write null if "
                            f"the dataset carries no calibration")
    missing = [k for k in video_keys if k not in seen]
    if missing:
        fail.append(f"{len(missing)} video key(s) classified in no bucket: "
                    f"{missing[:5]} — every camera must appear exactly once")
    if not as_list(schema.get("main_video_view")) and video_keys:
        warn.append("main_video_view is empty — downstream single-view training "
                    "takes its camera from this list, in order")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--strict-coverage", action="store_true",
                    help="uncovered dimensions fail instead of warn")
    args = ap.parse_args()

    root = Path(args.out_root) / args.dataset
    out_dir = str(root)
    sp = root / "meta/schema.json"
    if not sp.exists():
        sys.exit(f"{sp} missing — run schema_probe.py, write it, then re-run")
    schema = json.load(open(sp))
    info = json.load(open(root / "meta/info.json"))
    chunk_size = info["chunks_size"]
    eps = L.load_jsonl(root / "meta/episodes.jsonl")
    all_idx = [e["episode_index"] for e in eps]
    step = max(1, len(all_idx) // max(args.episodes, 1))
    sample = all_idx[::step][:args.episodes]

    fail, warn = [], []

    unknown = set(schema) - set(SIGNAL_GROUPS) - set(VIDEO_GROUPS) - set(EXTRA_GROUPS)
    if unknown:
        warn.append(f"unknown top-level group(s): {sorted(unknown)}")

    # ---- physical layout, read from the parquet not from info.json ----------
    names, shapes, _ = P.column_layout(L.parquet_path(out_dir, sample[0],
                                                      chunk_size))
    shapes = [s if s else [1] for s in shapes]
    widths = [int(np.prod(s)) for s in shapes]
    book = {i for i, n in enumerate(names) if n in L.BOOKKEEPING}
    print(f"[{args.dataset}] schema.json vs {len(names)} physical columns, "
          f"{len(sample)} sampled episodes")

    bad_order = P.check_order(out_dir, all_idx, chunk_size, args.workers)
    if bad_order:
        fail += bad_order
        fail.append("column order is not global — col_idx cannot address this "
                    "dataset at all; fix the converter before anything else")

    # ---- 2-4. addressing ----------------------------------------------------
    owner = {}
    for tag, ent in walk_entries(schema):
        if not isinstance(ent, dict) or "col_idx" not in ent:
            fail.append(f"{tag}: entry has no col_idx")
            continue
        ci = ent["col_idx"]
        if not isinstance(ci, (int, np.integer)) or not 0 <= ci < len(names):
            fail.append(f"{tag}: col_idx {ci!r} out of range 0..{len(names) - 1}")
            continue
        if ci in book:
            fail.append(f"{tag}: col_idx {ci} is the bookkeeping column "
                        f"'{names[ci]}', not a signal")
            continue
        if "shape" in ent and list(ent["shape"]) != list(shapes[ci]):
            fail.append(f"{tag}: declared shape {ent['shape']} != the column's "
                        f"real shape {shapes[ci]}")
        try:
            dims = slice_to_dims(ent["col_arr_idx"], shapes[ci])
        except ValueError as e:
            fail.append(f"{tag}: {e}")
            continue
        if not dims:
            fail.append(f"{tag}: empty slice {ent['col_arr_idx']}")
        for d in dims:
            if not 0 <= d < widths[ci]:
                fail.append(f"{tag}: dimension {d} out of bounds for column "
                            f"{ci} of width {widths[ci]}")
            elif (ci, d) in owner:
                fail.append(f"{tag}: column {ci} dim {d} already claimed by "
                            f"{owner[(ci, d)]}")
            else:
                owner[(ci, d)] = tag

    # ---- 5. coverage --------------------------------------------------------
    uncovered = {}
    for ci in range(len(names)):
        if ci in book:
            continue
        miss = [d for d in range(widths[ci]) if (ci, d) not in owner]
        if miss:
            uncovered[ci] = miss
    if uncovered:
        msg = ("dimensions described by nothing (they belong in \"others\"): "
               + "; ".join(f"col {ci} ({names[ci]}) dims {m[:8]}"
                           f"{'...' if len(m) > 8 else ''}"
                           for ci, m in list(uncovered.items())[:6]))
        (fail if args.strict_coverage else warn).append(msg)

    # ---- 6-7. rotation algebra + ordering, on real rows ---------------------
    need = sorted({e["col_idx"] for _, e in walk_entries(schema)
                   if isinstance(e, dict)
                   and isinstance(e.get("col_idx"), int)
                   and 0 <= e["col_idx"] < len(names) and e["col_idx"] not in book})
    cols = {}
    for ci in need:
        a = P.sample_column(out_dir, sample, chunk_size, names[ci], args.workers)
        if a is not None:
            cols[ci] = a

    for gi, item in enumerate(as_list(schema.get("ee_pose"))):
        if not isinstance(item, dict):
            continue
        rt = item.get("rotation_type")
        conf = item.get("rotation_confidence")
        if conf not in CONFIDENCES:
            fail.append(f"ee_pose[{gi}]: rotation_confidence {conf!r} not in "
                        f"{sorted(CONFIDENCES)}")
        w = ROT_WIDTH.get(rt)
        if w is None:
            fail.append(f"ee_pose[{gi}]: rotation_type {rt!r} not in "
                        f"{sorted(ROT_WIDTH)}")
            continue
        for side_key in ("action", "observation"):
            ents = item.get(side_key) or []
            if not ents:
                continue
            tag = f"ee_pose[{gi}].{side_key}"
            m = gather(cols, ents, shapes)
            if m is None:
                continue
            if m.shape[1] < 3 + w:
                fail.append(f"{tag}: addresses {m.shape[1]} dimensions, but "
                            f"xyz + {rt} needs {3 + w} — the spec orders "
                            f"translation first, then rotation")
                continue
            if m.shape[1] > 3 + w:
                warn.append(f"{tag}: addresses {m.shape[1]} dimensions, "
                            f"{m.shape[1] - (3 + w)} more than xyz + {rt}")
            trans, block = m[:, :3], m[:, 3:3 + w]
            check_rotation(fail, warn, tag, block, rt,
                           item.get("rotation_order"), conf)
            # Translation first is a convention the numbers can test: a unit
            # quaternion or a bounded axis-angle sitting in dims 0:3/0:4 means
            # the block order is reversed.
            if w == 4 and float(np.abs(np.linalg.norm(m[:, :4], axis=1)
                                       - 1).max()) < P.UNIT_TOL:
                fail.append(f"{tag}: dimensions 0:4 are themselves unit-norm — "
                            f"the rotation appears to come FIRST, but the spec "
                            f"requires translation then rotation")
            if float(np.abs(trans).max()) > 100:
                warn.append(f"{tag}: |translation| reaches "
                            f"{float(np.abs(trans).max()):.1f} — millimetres "
                            f"rather than metres?")

    for gi, item in enumerate(as_list(schema.get("gripper"))):
        if not isinstance(item, dict):
            continue
        for side_key in ("action", "observation"):
            ents = item.get(side_key) or []
            if not ents:
                continue
            try:
                first = slice_to_dims(ents[0]["col_arr_idx"],
                                      shapes[ents[0]["col_idx"]])
            except Exception:                                       # noqa: BLE001
                continue
            if len(first) != 1:
                fail.append(f"gripper[{gi}].{side_key}: first entry spans "
                            f"{len(first)} dimensions — the spec puts the "
                            f"open/close value first, on its own")

    for g in ("ee_pose", "gripper", "hands", "arm_joint"):
        items = [it for it in as_list(schema.get(g)) if isinstance(it, dict)]
        for s in {it.get("side") for it in items}:
            if s not in ("left", "right"):
                fail.append(f"{g}: side {s!r} must be left or right "
                            f"(single-arm defaults to right)")
        # Two entries may share a side only if they cover different halves.
        # rotation_type is per entry, so a dataset whose action is axis-angle
        # while its observation is a quaternion can ONLY be expressed by
        # splitting into an action-only and an observation-only entry.
        for side_key in ("action", "observation"):
            sides = [it.get("side") for it in items if it.get(side_key)]
            dupes = {s for s in sides if sides.count(s) > 1}
            if dupes:
                fail.append(f"{g}: side {sorted(dupes)} has more than one "
                            f"{side_key} block")

    # ---- 8. video -----------------------------------------------------------
    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    depth_keys = set()
    for vk in video_keys:
        try:
            pix = L.probe_video(L.video_path(out_dir, sample[0], vk,
                                             chunk_size))[3]
        except Exception:                                           # noqa: BLE001
            pix = ""
        if pix.startswith("gray"):
            depth_keys.add(vk)
    check_views(fail, warn, schema, set(video_keys), depth_keys)

    # ---- report -------------------------------------------------------------
    covered = len(owner)
    total = sum(w for i, w in enumerate(widths) if i not in book)
    print(f"  addressed {covered}/{total} signal dimensions across "
          f"{len(names) - len(book)} columns")
    for w_ in warn:
        print("  WARN:", w_)
    if fail:
        print(f"  FAIL ({len(fail)}):")
        for f in fail[:25]:
            print("   -", f)
        return 1
    print(f"  PASS: schema.json is addressable, non-overlapping, and every "
          f"declared rotation survives its own algebra")
    return 0


if __name__ == "__main__":
    sys.exit(main())
