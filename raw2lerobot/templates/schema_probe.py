#!/usr/bin/env python3
"""Phase 6a (dataset-agnostic): gather the evidence meta/schema.json is written from.

schema.json answers the one question info.json cannot: *what is dimension i*.
info.json says `action` is float32[14]; it does not say which slice is the left
arm, which scalar is the gripper, or whether the 4 numbers at offset 3 are wxyz
or xyzw. Every dataset answers those differently, so the answer has to be
written down per dataset — see references/schema-json.md.

The answer is addressed by PHYSICAL PARQUET POSITION (column ordinal + array
slice), never by feature name, because that is how a consumer that mmaps the
parquet actually reads it. Two things follow, and this script does both:

  * the column ORDER must be identical in every episode, or a single col_idx
    cannot describe the dataset. finalize.py checks the feature *set*; nothing
    checked the *order* until here. A reordered tail is invisible to every
    other check in this pipeline and silently corrupts schema.json.
  * the rotation representation is DERIVED, not guessed. Unit norm, axis-angle's
    |r| <= pi bound, 6D's orthonormality and a rotation matrix's R Rᵀ = I are
    all decidable from the numbers. A language model looking at min/max tables
    guesses; this computes. Whatever is left genuinely ambiguous is reported as
    such, with the numbers needed to break the tie.

Usage:
    python3 schema_probe.py --dataset <name> --out-root <root>
                            [--episodes 8] [--frames 2] [--emit-prompt]
                            [--skip-order-check]

Writes <out-root>/<dataset>/schema_evidence/{evidence.json, frames/*.jpg,
prompt.txt}. Nothing under meta/ is touched — writing meta/schema.json is the
next step, and validate_schema.py checks it against these same parquets.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lerobot_io as L

PI = math.pi

# Tolerances for the algebraic rotation tests. Loose enough for float32 that has
# been through a controller and a serialiser, tight enough that a non-rotation
# never passes: a random 4-vector has no reason to sit on the unit sphere.
UNIT_TOL = 2e-2      # |‖q‖ - 1|
ORTHO_TOL = 3e-2     # |u·v| for 6D, |R Rᵀ - I| for a matrix
AXIS_TOL = 1e-3      # slack on the |r| <= pi bound
MAX_FRAMES_PER_EP = 200


# ---------------------------------------------------------------------------
# Physical parquet layout
# ---------------------------------------------------------------------------
def list_shape(arrow_type):
    """Nested fixed-size-list depth -> shape, e.g. list<list<float>[7]>[2] -> [2,7].

    Returns [] for a scalar column. Variable-size lists report None for that
    axis: a column whose width changes between rows cannot be addressed by a
    fixed slice and must be reported rather than silently flattened.
    """
    shape, t = [], arrow_type
    while True:
        if hasattr(t, "list_size") and t.list_size is not None and t.list_size >= 0:
            shape.append(int(t.list_size))
            t = t.value_type
        elif str(t).startswith("list<"):
            shape.append(None)
            t = t.value_type
        else:
            return shape


def column_layout(path):
    """(names, [shape per column], [arrow type str]) in PHYSICAL order."""
    sch = pq.read_schema(path)
    return (list(sch.names),
            [list_shape(sch.field(i).type) for i in range(len(sch.names))],
            [str(sch.field(i).type) for i in range(len(sch.names))])


def check_order(out_dir, episodes, chunk_size, workers):
    """Every episode's column order must match episode 0's. Returns failures."""
    ref = None
    bad = []

    def one(i):
        return i, column_layout(L.parquet_path(out_dir, i, chunk_size))[0]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, names in pool.map(one, episodes):
            if ref is None:
                ref = names
            elif names != ref:
                diff = [(k, a, b) for k, (a, b) in enumerate(zip(ref, names))
                        if a != b][:3]
                bad.append(f"ep{i}: column order differs from ep{episodes[0]} "
                           f"(first mismatch {diff}, {len(names)} vs {len(ref)} cols)")
                if len(bad) >= 5:
                    break
    return bad


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def flat_row(x):
    """One parquet cell -> a flat float64 vector, row-major.

    A nested fixed-size list (a [2,7] bimanual column, say) comes back from
    pyarrow as an object array of object arrays, which numpy will not cast
    directly. `.tolist()` materialises the nesting so asarray can parse it,
    and flattening row-major is exactly the order col_arr_idx addresses.
    """
    a = np.asarray(x)
    if a.dtype == object:
        a = np.asarray(a.tolist())
    return a.astype(np.float64).reshape(-1)


def sample_column(out_dir, episodes, chunk_size, name, workers):
    """Stack one column across sampled episodes -> (N, D) float64, or None.

    Reads that column only; parquet is columnar, so this costs a fraction of
    reading the files. D is the row-major flattened width, so a [2,7] column
    yields 14 — the same indexing col_arr_idx's nested form maps onto.
    """
    def one(i):
        t = pq.read_table(L.parquet_path(out_dir, i, chunk_size), columns=[name])
        v = t.column(name).to_numpy(zero_copy_only=False)
        if len(v) == 0:
            return None
        a = (np.stack([flat_row(x) for x in v])
             if isinstance(v[0], (np.ndarray, list))
             else np.asarray(v, dtype=np.float64).reshape(-1, 1))
        if len(a) > MAX_FRAMES_PER_EP:
            a = a[np.linspace(0, len(a) - 1, MAX_FRAMES_PER_EP).astype(int)]
        return a

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = [p for p in pool.map(one, episodes) if p is not None]
    if not parts:
        return None
    width = parts[0].shape[1]
    parts = [p for p in parts if p.shape[1] == width]
    return np.concatenate(parts, axis=0)


def dim_stats(a):
    """Per-dimension summary. `const` flags the degenerate dimensions that a
    normaliser divides by zero on — padding for an arm the task never uses."""
    lo, hi = a.min(axis=0), a.max(axis=0)
    mean, std = a.mean(axis=0), a.std(axis=0)
    return [{"i": i, "min": round(float(lo[i]), 6), "max": round(float(hi[i]), 6),
             "mean": round(float(mean[i]), 6), "std": round(float(std[i]), 6),
             "const": bool(std[i] < 1e-9)}
            for i in range(a.shape[1])]


# ---------------------------------------------------------------------------
# Rotation probes — algebra, not pattern matching
# ---------------------------------------------------------------------------
def probe_quaternion(w):
    """4 columns on the unit sphere. Also ranks which end holds the real part."""
    n = np.linalg.norm(w, axis=1)
    if n.max() < 1e-9 or np.abs(n - 1.0).max() > UNIT_TOL:
        return None
    absmean = np.abs(w).mean(axis=0)
    pos = (w > 0).mean(axis=0)
    # cos(theta/2) dominates for any rotation under 180 deg, and pipelines
    # canonicalise the sign so the real part stays positive. Both point at the
    # same index when the data is well behaved; when they disagree, or the two
    # ends are close, the order is genuinely undecidable from numbers alone.
    big = int(np.argmax(absmean))
    order = "wxyz" if big == 0 else ("xyzw" if big == 3 else None)
    margin = float(abs(absmean[0] - absmean[3]) / (absmean.max() + 1e-12))
    return {"verdict": "quaternion",
            "evidence_class": "decided",
            "rotation_order": order,
            "order_margin": round(margin, 3),
            "abs_mean_per_dim": [round(float(x), 4) for x in absmean],
            "frac_positive_per_dim": [round(float(x), 3) for x in pos],
            "norm": [round(float(n.min()), 5), round(float(n.max()), 5)],
            "note": ("real part is the dim with the largest |mean| AND "
                     "frac_positive near 1" if order else
                     "largest |mean| is an interior dim — order undecidable here")}


def probe_rot6d(w):
    """Two unit rows that stay orthogonal: the 6D continuous representation.

    Both tests are required. [x,y,z,rx,ry,rz] (position + axis-angle) is the far
    more common 6-wide block and fails unit norm immediately.
    """
    u, v = w[:, :3], w[:, 3:]
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    if nu.max() < 1e-9 or nv.max() < 1e-9:
        return None
    if (np.abs(nu - 1).max() > UNIT_TOL or np.abs(nv - 1).max() > UNIT_TOL):
        return None
    dot = np.abs((u * v).sum(axis=1))
    if dot.max() > ORTHO_TOL:
        return None
    return {"verdict": "rotation_6d", "evidence_class": "decided",
            "rotation_order": "xyz",
            "row_norms": [round(float(nu.mean()), 5), round(float(nv.mean()), 5)],
            "max_abs_dot": round(float(dot.max()), 5)}


def probe_rotmat(w):
    """9 columns forming R Rᵀ = I, det = +1. Row-major vs column-major is not
    decidable from this test — a transposed rotation matrix is still one."""
    R = w.reshape(-1, 3, 3)
    err = np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max(axis=(1, 2))
    det = np.linalg.det(R)
    if err.max() > ORTHO_TOL or np.abs(det - 1).max() > ORTHO_TOL:
        return None
    return {"verdict": "rotation_matrix", "evidence_class": "decided",
            "rotation_order": "row_major?",
            "max_orthogonality_err": round(float(err.max()), 5),
            "det": [round(float(det.min()), 5), round(float(det.max()), 5)],
            "note": "9-wide rotation matrix; NOT one of the four allowed "
                    "rotation_type values — see references/schema-json.md"}


def probe_three(w):
    """3 columns: euler, axis-angle, or a position. Separated by hard bounds.

    |r| <= pi holds for every axis-angle vector by construction, while euler
    triples reach sqrt(3)*pi ~ 5.44. So max-norm above pi RULES OUT axis-angle,
    which is the only crisp separator available; below pi both remain possible
    and this says so instead of picking one.
    """
    n = np.linalg.norm(w, axis=1)
    lo, hi = w.min(axis=0), w.max(axis=0)
    amax = float(np.abs(w).max())
    # A wrap is a jump larger than pi between consecutive samples: angles wrap,
    # positions do not.
    wraps = int((np.abs(np.diff(w, axis=0)) > PI).sum()) if len(w) > 1 else 0
    degrees = bool(4.0 < amax <= 181.0)
    out = {"max_norm": round(float(n.max()), 4), "abs_max": round(amax, 4),
           "wraps": wraps,
           "range_per_dim": [[round(float(lo[i]), 4), round(float(hi[i]), 4)]
                             for i in range(3)]}
    if degrees:
        out["verdict"] = "euler_or_axis_angle_in_degrees"
        out["evidence_class"] = "ambiguous"
        out["note"] = ("values span beyond +-pi but stay within +-180 — likely "
                       "DEGREES; confirm before writing rotation_type")
    elif n.max() > PI + AXIS_TOL:
        out["verdict"] = "euler_not_axis_angle"
        out["evidence_class"] = "decided"
        out["note"] = (f"max|r| = {n.max():.3f} > pi, which axis-angle cannot "
                       f"reach -> euler. NOTE this only RULES OUT axis-angle; "
                       f"it does not establish that the block is a rotation at "
                       f"all. Most 3-wide windows of a joint-angle vector also "
                       f"exceed pi — if this column is a joint vector, ignore "
                       f"the finding")
    elif amax < 1e-9:
        out["verdict"] = "all_zero"
        out["evidence_class"] = "none"
        out["note"] = "degenerate block, all zero"
    elif amax <= PI + AXIS_TOL:
        out["verdict"] = "axis_angle_or_euler_or_position"
        out["evidence_class"] = "ambiguous"
        out["note"] = ("within the axis-angle bound"
                       + (" and wraps at +-pi" if wraps else ", no wrap")
                       + " — axis_angle, small euler angles and a position in "
                         "metres are all consistent with these numbers; decide "
                         "from the column's role and the source convention")
    else:
        out["verdict"] = "position_or_unbounded"
        out["evidence_class"] = "none"
        out["note"] = ("beyond any angle range for this unit — more likely a "
                       "position (metres) than a rotation")
    return out


def merge_overlapping(cands, const_dims, scales):
    """Collapse overlapping same-verdict windows in one column into one finding.

    A rotation block does not announce its offset, so a scan that finds euler at
    [2:5) also finds it at [3:6) and [4:7) — one fact, three rows. Reporting all
    three buries the decided facts under near-duplicates. They are merged, the
    alternative offsets kept, and the representative offset is chosen by two
    physical arguments:

      * it should avoid constant (padding) dimensions — a rotation component
        that never moves means the window is misaligned;
      * its dimensions should share a magnitude. [z, roll, pitch] spans 0.45 m
        and 3.05 rad and spreads ~7x; [roll, pitch, yaw] spreads ~1.1x. The
        tight window is the real block.
    """
    def spread(lo, hi):
        s = np.abs(scales[lo:hi])
        s = s[s > 1e-9]
        return float(s.max() / s.min()) if len(s) else 1e9

    out = []
    for c in cands:
        lo, hi = c["col_arr_idx"]
        for m in out:
            if (m["col_idx"] == c["col_idx"] and m["verdict"] == c["verdict"]
                    and not (hi <= m["span"][0] or lo >= m["span"][1])):
                m["alt_offsets"].append(lo)
                m["span"] = [min(m["span"][0], lo), max(m["span"][1], hi)]
                m["_cands"].append(c)
                break
        else:
            c = dict(c)
            c.update(alt_offsets=[lo], span=[lo, hi], _cands=[c])
            out.append(c)
    for m in out:
        bad = set(const_dims)
        best = min(m["_cands"],
                   key=lambda c: (len(bad & set(range(*c["col_arr_idx"]))),
                                  round(spread(*c["col_arr_idx"]), 2),
                                  c["col_arr_idx"][0]))
        m.update({k: v for k, v in best.items() if k not in ("alt_offsets",
                                                             "span", "_cands")})
        m["alt_offsets"] = sorted(set(m["alt_offsets"]))
        m["magnitude_spread"] = round(spread(*m["col_arr_idx"]), 2)
        if len(m["alt_offsets"]) > 1:
            m["note"] = (m.get("note", "") + f" | the same block also passes at "
                         f"offsets {m['alt_offsets']} within dims "
                         f"{m['span'][0]}..{m['span'][1]}; this offset was "
                         f"picked for avoiding constant dims and for the "
                         f"tightest magnitude spread "
                         f"({m['magnitude_spread']}x) — verify it")
        m.pop("_cands", None)
    return out


def rotation_scan(a, col_idx, const_dims=()):
    """Slide every 3/4/6/9-wide window over one column; keep what a test decides.

    Windows are scanned at every offset rather than at guessed boundaries: the
    whole point is that the layout is unknown. A wrong window fails the algebra
    — four numbers do not land on the unit sphere by accident.

    Returns (decided, ambiguous_3d_offsets). The ambiguous list is offsets only:
    "these three columns could be axis-angle, small euler angles or a position"
    is true of almost every 3-wide window in a joint vector, so it is reported
    as a compact span rather than as candidates competing with the real findings.
    """
    decided, ambiguous, D = [], [], a.shape[1]
    for width, probe in ((4, probe_quaternion), (9, probe_rotmat),
                         (6, probe_rot6d), (3, probe_three)):
        if D < width:
            continue
        for s in range(D - width + 1):
            r = probe(a[:, s:s + width])
            if r is None or r.get("evidence_class") == "none":
                continue
            rec = {"col_idx": col_idx, "col_arr_idx": [s, s + width],
                   "width": width, **r}
            (decided if r["evidence_class"] == "decided"
             else ambiguous).append(rec)
    scales = np.maximum(np.abs(a.min(axis=0)), np.abs(a.max(axis=0)))
    decided = merge_overlapping(decided, const_dims, scales)
    # An ambiguous window sitting inside something the algebra already decided
    # carries no information — drop it.
    spans = [d["span"] for d in decided]
    amb = [c["col_arr_idx"][0] for c in ambiguous
           if not any(c["col_arr_idx"][0] < hi and lo < c["col_arr_idx"][1]
                      for lo, hi in spans)]
    for d in decided:
        d.pop("span", None)
    return decided, sorted(set(amb))


# ---------------------------------------------------------------------------
# Frames (the video-view half of schema.json needs pixels, not key names)
# ---------------------------------------------------------------------------
def save_jpeg(rgb, path):
    """Encode one RGB frame to jpg through PyAV.

    Deliberately not PIL: `av.VideoFrame.to_image()` pulls in Pillow, and this
    pipeline's dependency list is numpy/pandas/pyarrow/av on purpose.
    """
    import av
    h, w = rgb.shape[:2]
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
    with av.open(path, "w", format="mjpeg") as oc:
        st = oc.add_stream("mjpeg", rate=1)
        st.width, st.height, st.pix_fmt = w, h, "yuvj420p"
        for p in st.encode(frame):
            oc.mux(p)
        for p in st.encode():
            oc.mux(p)


def grab_frames(path, n_frames, is_depth):
    """Decode n evenly spaced frames, streaming — never the whole episode.

    Holding every frame of a 1000-frame 720p video is ~2.7 GB, which is exactly
    how the converter OOMs (pitfalls #4). Decode in order, keep the wanted
    indices, stop at the last one.

    Depth is contrast-stretched: a raw gray16 depth map rendered as RGB is a
    near-black rectangle, and the whole point of these frames is that someone
    looks at them and says "that is a depth map".
    """
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        total = int(s.frames or 0)
    if total <= 0:
        total = L.probe_video(path)[4]
    want = sorted(set(np.unique(np.linspace(0, max(total - 1, 0),
                                            min(n_frames, max(total, 1)))
                                .astype(int)).tolist()))
    hi, out = want[-1], []
    with av.open(path) as c:
        s = c.streams.video[0]
        for idx, f in enumerate(c.decode(s)):
            if idx in want:
                if is_depth:
                    d = f.to_ndarray().astype(np.float32)
                    if d.ndim == 3:
                        d = d[..., 0]
                    lo, peak = float(d.min()), float(d.max())
                    g = (np.zeros_like(d, np.uint8) if peak - lo < 1e-6
                         else ((d - lo) / (peak - lo) * 255).astype(np.uint8))
                    out.append((idx, np.repeat(g[:, :, None], 3, axis=2)))
                else:
                    out.append((idx, f.to_ndarray(format="rgb24")))
            if idx >= hi:
                break
    return out, total


def extract_frames(out_dir, video_keys, depth_keys, episodes, chunk_size,
                   n_frames, dst):
    """A few frames per camera, as jpg. Camera key names lie — `cam_2`, `top`
    and `head` have all been seen pointing somewhere else. Only pixels settle
    side / type / distortion."""
    L.ensure_dir(str(dst / "frames"))
    got, notes = {}, {}
    for vk in video_keys:
        paths = []
        for ep in episodes[:2]:
            vp = L.video_path(out_dir, ep, vk, chunk_size)
            if not os.path.exists(vp):
                notes[vk] = "video missing"
                continue
            try:
                frames, total = grab_frames(vp, n_frames, vk in depth_keys)
            except Exception as e:                                  # noqa: BLE001
                notes[vk] = f"decode failed: {e}"
                continue
            for idx, rgb in frames:
                rel = f"frames/{vk}__ep{ep:06d}_f{idx:04d}.jpg"
                save_jpeg(rgb, str(dst / rel))
                paths.append(rel)
            if frames:
                h, w = frames[0][1].shape[:2]
                notes[vk] = (f"{total} frames, {w}x{h}"
                             + (", depth (contrast-stretched for viewing)"
                                if vk in depth_keys else ""))
        if paths:
            got[vk] = paths
    return got, notes


# ---------------------------------------------------------------------------
PROMPT_HEAD = """\
请依据下列信息，抽取该 parquet 数据集的语义 schema，按 references/schema-json.md
的格式输出 meta/schema.json。

硬性约束：所有位置引用必须是 parquet 的物理坐标（col_idx = 列序号，
col_arr_idx = 该列数组下标，左闭右开）。不要出现任何 info.json 里的字段名或
索引号 —— 列名在下面仅作语义提示，不进入输出。

旋转分量：下面的 rotation_candidates 是由数值直接判定的（单位模长、
|r| <= pi 界、6D 正交归一、R Rᵀ = I），不是猜测。verdict 为
axis_angle_or_euler 时才需要你结合本体惯例判断，并把 rotation_confidence
标为 medium 或 low。

视频视角：按截图判断 side / type / distort，不要照搬 key 名。
main_video_view 按"能完整看到任务执行过程"排优先级。
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--episodes", type=int, default=8,
                    help="episodes sampled for statistics and rotation probes")
    ap.add_argument("--frames", type=int, default=2, help="frames per camera")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--emit-prompt", action="store_true",
                    help="also write prompt.txt for an external VLM pipeline")
    ap.add_argument("--skip-order-check", action="store_true",
                    help="skip reading every parquet footer (large datasets)")
    ap.add_argument("--skip-frames", action="store_true")
    args = ap.parse_args()

    root = Path(args.out_root) / args.dataset
    out_dir = str(root)
    dst = root / "schema_evidence"
    info = json.load(open(root / "meta/info.json"))
    chunk_size = info["chunks_size"]
    eps = L.load_jsonl(root / "meta/episodes.jsonl")
    all_idx = [e["episode_index"] for e in eps]
    if not all_idx:
        sys.exit("no episodes — run finalize.py first")

    step = max(1, len(all_idx) // max(args.episodes, 1))
    sample = all_idx[::step][:args.episodes]
    print(f"[{args.dataset}] {len(all_idx)} episodes, sampling {len(sample)}: "
          f"{sample[:6]}{'...' if len(sample) > 6 else ''}", flush=True)

    # ---- physical layout, from the parquet itself ---------------------------
    names, shapes, types = column_layout(L.parquet_path(out_dir, sample[0],
                                                        chunk_size))
    print(f"  {len(names)} physical columns in episode {sample[0]}")

    fatal = []
    if not args.skip_order_check:
        print(f"  checking column order across all {len(all_idx)} episodes...",
              flush=True)
        bad = check_order(out_dir, all_idx, chunk_size, args.workers)
        if bad:
            fatal += bad
        else:
            print("  column order identical in every episode: OK")
    else:
        fatal.append("column order NOT verified (--skip-order-check) — a single "
                     "col_idx is only meaningful if the order is global")

    for k, sh in zip(names, shapes):
        if None in sh:
            fatal.append(f"column '{k}' is a variable-size list {sh} — it cannot "
                         f"be addressed by a fixed col_arr_idx slice")

    # ---- per-column statistics + rotation probes ----------------------------
    columns, candidates = [], []
    for ci, (nm, sh, ty) in enumerate(zip(names, shapes, types)):
        rec = {"col_idx": ci, "name": nm, "arrow_type": ty,
               "shape": sh if sh else [1],
               "kind": "array" if sh else "scalar"}
        if nm in L.BOOKKEEPING:
            rec["bookkeeping"] = True
            columns.append(rec)
            continue
        if ty.startswith(("string", "large_string", "binary")):
            rec["note"] = "non-numeric column"
            columns.append(rec)
            continue
        a = sample_column(out_dir, sample, chunk_size, nm, args.workers)
        if a is None:
            rec["note"] = "no rows sampled"
            columns.append(rec)
            continue
        rec["n_rows_sampled"] = int(a.shape[0])
        rec["dims"] = dim_stats(a)
        const = [d["i"] for d in rec["dims"] if d["const"]]
        if const:
            rec["const_dims"] = const
            rec["note"] = (f"{len(const)} constant dimension(s) — usually "
                           f"padding for hardware this task never moves")
        if len(sh) <= 1:
            dec, amb = rotation_scan(a, ci, const)
            candidates += dec
            if amb:
                rec["ambiguous_3d_offsets"] = amb
                rec["ambiguous_3d_note"] = (
                    "3-wide windows at these offsets satisfy |r| <= pi, so "
                    "axis_angle / small euler / a position in metres are all "
                    "consistent — the algebra cannot separate them")
        else:
            rec["note"] = ((rec.get("note", "") + "; ") if rec.get("note") else "") \
                + f"multi-dim column {sh}: col_arr_idx must be a nested slice"
        columns.append(rec)

    for c in candidates:
        c["column_name_hint"] = names[c["col_idx"]]
    print(f"  rotation blocks decided by algebra: {len(candidates)}")
    for c in candidates:
        alt = (f"  (also at offsets {c['alt_offsets']})"
               if len(c.get("alt_offsets", [])) > 1 else "")
        print(f"    col {c['col_idx']} [{c['col_arr_idx'][0]}:"
              f"{c['col_arr_idx'][1]}) -> {c['verdict']}"
              f"{' ' + str(c.get('rotation_order')) if c.get('rotation_order') else ''}"
              f"   ({c['column_name_hint']}){alt}")
    amb_cols = [c for c in columns if c.get("ambiguous_3d_offsets")]
    if amb_cols:
        print(f"  ambiguous 3-wide windows (axis_angle / euler / position "
              f"indistinguishable) in {len(amb_cols)} column(s):")
        for c in amb_cols:
            print(f"    col {c['col_idx']} offsets {c['ambiguous_3d_offsets']}"
                  f"   ({c['name']})")

    # ---- video evidence -----------------------------------------------------
    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    # Depth is detected from the stream's own pixel format first — the file
    # proves what it is, the declaration only claims it. (v2.1 declares depth
    # with 3 channels, so the declared shape says nothing either way.)
    depth_keys = set()
    for vk in video_keys:
        vp = L.video_path(out_dir, sample[0], vk, chunk_size)
        try:
            pix = L.probe_video(vp)[3]
        except Exception:                                           # noqa: BLE001
            pix = ""
        if pix.startswith("gray") or info["features"][vk].get(
                "info", {}).get("video.is_depth_map"):
            depth_keys.add(vk)

    frames, vnotes = ({}, {})
    if not args.skip_frames:
        frames, vnotes = extract_frames(out_dir, video_keys, depth_keys, sample,
                                        chunk_size, args.frames, dst)
        print(f"  extracted frames for {len(frames)}/{len(video_keys)} cameras"
              + (f" ({len(depth_keys)} depth)" if depth_keys else ""))

    calib = None
    cal_path = root / "meta/camera_calibration.jsonl"
    if cal_path.exists():
        lines = L.load_jsonl(cal_path)
        calib = lines[0] if lines else None
        print("  camera_calibration.jsonl present -> camera_intrinsics can be "
              "filled instead of null")

    evidence = {
        "dataset": args.dataset,
        "robot_type": info.get("robot_type"),
        "fps": info["fps"],
        "total_episodes": info["total_episodes"],
        "sampled_episodes": sample,
        "column_order_verified": not args.skip_order_check and not fatal,
        "columns": columns,
        "rotation_candidates": candidates,
        "video_keys": video_keys,
        "depth_video_keys": sorted(depth_keys),
        "video_notes": vnotes,
        "frames": frames,
        "camera_calibration_sample": calib,
        "fatal": fatal,
    }
    L.ensure_dir(str(dst))
    with open(dst / "evidence.json", "w") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=1)
    print(f"  wrote {dst / 'evidence.json'}")

    if args.emit_prompt:
        with open(dst / "prompt.txt", "w") as f:
            f.write(PROMPT_HEAD + "\n证据包：\n")
            json.dump(evidence, f, ensure_ascii=False, indent=1)
            f.write("\n\n截图文件（需以图片形式随 prompt 一并输入）：\n")
            for vk, ps in frames.items():
                f.write(f"  {vk}: " + ", ".join(ps) + "\n")
        print(f"  wrote {dst / 'prompt.txt'}")

    if fatal:
        print(f"  FAIL ({len(fatal)}): schema.json cannot be addressed by "
              f"col_idx on this dataset")
        for m in fatal[:10]:
            print("   -", m)
        return 1
    print(f"\nNext: write {root}/meta/schema.json from the evidence above "
          f"(see references/schema-json.md), then\n"
          f"  python3 validate_schema.py --dataset {args.dataset} "
          f"--out-root {args.out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
