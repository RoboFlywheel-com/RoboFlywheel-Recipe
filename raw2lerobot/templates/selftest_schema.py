#!/usr/bin/env python3
"""Self-test for phase 6 (dataset-agnostic): run this after copying templates/.

Builds a tiny synthetic v2.1 dataset whose layout is known exactly, then checks
that schema_probe.py derives it and that validate_schema.py rejects thirteen
ways of getting it wrong. Takes a few seconds and needs no source data, so
there is no reason to skip it: it proves PyAV/pyarrow work here, and it proves
the validator is not just printing PASS.

    python3 selftest_schema.py            # build, test, clean up
    python3 selftest_schema.py --keep     # leave the fixture for inspection

Ground truth (physical column order — that is what col_idx addresses):
    0 observation.state.rightEePose   [7]    xyz(0:3) + quaternion XYZW(3:7)
    1 observation.state.rightGripper  scalar
    2 observation.state.rightArmJoint [7]    dims 5,6 constant (padding)
    3 observation.state.bimanualJoint [2,7]  nested, needs a 2-axis slice
    4 action.rightEePose              [6]    xyz(0:3) + axis-angle(3:6)
    5 action.rightGripper             scalar
    6 action.leftEePose               [7]    xyz(0:3) + euler(3:6) + pad(6)
    7..11 the five bookkeeping columns
    videos: ...images.top (h264), ...images.topDepth (lossless gray16)
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lerobot_io as L

DS = "selftest_fixture"
FPS = 10.0
N_EP, N_F = 3, 40

ORDER = ["observation.state.rightEePose", "observation.state.rightGripper",
         "observation.state.rightArmJoint", "observation.state.bimanualJoint",
         "action.rightEePose", "action.rightGripper", "action.leftEePose"]


def quat_xyzw(rng, n):
    """Small rotations: |w| largest and w > 0 — the canonical, decidable case."""
    ang = rng.uniform(-0.6, 0.6, (n, 3))
    mag = np.maximum(np.linalg.norm(ang, axis=1, keepdims=True), 1e-9)
    q = np.concatenate([ang / mag * np.sin(mag / 2), np.cos(mag / 2)], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def build(root):
    rng = np.random.default_rng(0)
    L.ensure_dir(os.path.join(root, "meta"))
    episodes, stat_lines, total = [], [], 0
    for ep in range(N_EP):
        n, t = N_F, np.linspace(0, 1, N_F)
        pos = np.stack([0.3 + 0.1 * np.sin(6 * t), 0.1 * t, 0.45 - 0.05 * t], 1)
        obs_ee = np.concatenate([pos, quat_xyzw(rng, n)], axis=1)
        grip_o = np.clip(np.sin(3 * t), 0, 1).astype(np.float32)
        joints = np.concatenate([rng.uniform(-2, 2, (n, 5)),
                                 np.zeros((n, 2))], axis=1)
        bim = rng.uniform(-2, 2, (n, 2, 7))
        act_ee = np.concatenate([pos + 0.01, rng.uniform(-1, 1, (n, 3))], axis=1)
        grip_a = (grip_o > 0.5).astype(np.float32)
        eul = np.stack([3.05 + 0.05 * np.sin(5 * t), np.linspace(-3.1, 3.1, n),
                        -2.9 + 0.1 * np.cos(4 * t)], 1)
        left_ee = np.concatenate([pos - 0.2, eul, np.zeros((n, 1))], axis=1)

        cols = {
            ORDER[0]: L.fixed_list(obs_ee),
            ORDER[1]: pa.array(grip_o, pa.float32()),
            ORDER[2]: L.fixed_list(joints),
            ORDER[3]: pa.array([[r.tolist() for r in f] for f in bim],
                               type=pa.list_(pa.list_(pa.float32(), 7), 2)),
            ORDER[4]: L.fixed_list(act_ee),
            ORDER[5]: pa.array(grip_a, pa.float32()),
            ORDER[6]: L.fixed_list(left_ee),
        }
        cols.update(L.bookkeeping_columns(n, ep, total, 0, FPS))
        L.ensure_dir(os.path.dirname(L.parquet_path(root, ep)))
        L.write_parquet(pa.table(cols), L.parquet_path(root, ep), tmpdir=root)

        rgb = rng.integers(0, 255, (n, 48, 64, 3)).astype(np.uint8)
        depth = rng.integers(0, 60000, (n, 48, 64)).astype(np.uint16)
        for vk, frames, enc in (("observation.images.top", rgb, L.encode_rgb),
                                ("observation.images.topDepth", depth,
                                 L.encode_depth)):
            vp = L.video_path(root, ep, vk)
            L.ensure_dir(os.path.dirname(vp))
            enc(frames, vp, FPS, tmpdir=root)

        st = {k: L.stats_to_json(L.array_stats(v)) for k, v in
              ((ORDER[0], obs_ee), (ORDER[2], joints),
               (ORDER[3], bim.reshape(n, -1)), (ORDER[4], act_ee),
               (ORDER[6], left_ee))}
        st[ORDER[1]] = L.stats_to_json(L.scalar_stats(grip_o))
        st[ORDER[5]] = L.stats_to_json(L.scalar_stats(grip_a))
        st["observation.images.top"] = L.stats_to_json(L.image_stats(rgb))
        st["observation.images.topDepth"] = L.stats_to_json(L.image_stats(depth))
        st.update(L.bookkeeping_stats(n, ep, total, 0, FPS))
        episodes.append({"episode_index": ep, "tasks": ["pick up the cube"],
                         "length": n})
        stat_lines.append({"episode_index": ep, "stats": st})
        total += n

    features = {
        ORDER[0]: L.motor_feature(7, ["x", "y", "z", "qx", "qy", "qz", "qw"]),
        ORDER[1]: L.motor_feature(1, ["gripper"]),
        ORDER[2]: L.motor_feature(7, [f"joint{i}" for i in range(1, 8)]),
        ORDER[3]: {"dtype": "float32", "shape": [2, 7], "names": None},
        ORDER[4]: L.motor_feature(6, ["x", "y", "z", "rx", "ry", "rz"]),
        ORDER[5]: L.motor_feature(1, ["gripper"]),
        ORDER[6]: L.motor_feature(7, ["x", "y", "z", "roll", "pitch", "yaw",
                                      "pad"]),
        "observation.images.top": L.video_feature(FPS, 48, 64),
        "observation.images.topDepth": L.video_feature(FPS, 48, 64,
                                                       is_depth=True),
    }
    for k, dt in L.BOOKKEEPING.items():
        features[k] = {"dtype": dt, "shape": [1], "names": None}
    meta = os.path.join(root, "meta")
    json.dump({"codebase_version": "v2.1", "robot_type": "selftest_bimanual",
               "total_episodes": N_EP, "total_frames": total, "total_tasks": 1,
               "total_videos": N_EP * 2, "total_chunks": 1, "chunks_size": 1000,
               "fps": FPS, "splits": {"train": f"0:{N_EP}"},
               "data_path": L.DATA_PATH, "video_path": L.VIDEO_PATH,
               "features": features},
              open(os.path.join(meta, "info.json"), "w"), indent=1)
    for name, rows in (("episodes.jsonl", episodes),
                       ("episodes_stats.jsonl", stat_lines),
                       ("tasks.jsonl", [{"task_index": 0,
                                         "task": "pick up the cube"}])):
        with open(os.path.join(meta, name), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def schema_for(idx):
    """The correct schema.json, addressed through the probed column ordinals."""
    def e(name, sl, shape):
        return {"col_idx": idx[name], "shape": shape, "col_arr_idx": sl}

    return {
        "ee_pose": [
            # Two right-hand entries: the observation is a quaternion while the
            # action is axis-angle. rotation_type is per entry, so splitting by
            # half is the only way to express that.
            {"side": "right", "rotation_type": "quaternion",
             "rotation_order": "xyzw", "rotation_confidence": "high",
             "observation": [e(ORDER[0], [0, 3], [7]),
                             e(ORDER[0], [3, 7], [7])]},
            {"side": "right", "rotation_type": "axis_angle",
             "rotation_order": "xyz", "rotation_confidence": "medium",
             "action": [e(ORDER[4], [0, 3], [6]), e(ORDER[4], [3, 6], [6])]},
            {"side": "left", "rotation_type": "euler", "rotation_order": "xyz",
             "rotation_confidence": "high",
             "action": [e(ORDER[6], [0, 3], [7]), e(ORDER[6], [3, 6], [7])]},
        ],
        "gripper": [{"side": "right",
                     "action": [e(ORDER[5], 0, [1])],
                     "observation": [e(ORDER[1], 0, [1])]}],
        "arm_joint": [
            {"side": "right", "observation": [e(ORDER[2], [0, 7], [7])]},
            # nested slice into the [2,7] column: row 0 is left, row 1 is right
            {"side": "left",
             "observation": [e(ORDER[3], [[0, 1], [0, 7]], [2, 7])]},
        ],
        "others": [{"side": "left", "action": [e(ORDER[6], [6, 7], [7])]},
                   {"side": "right",
                    "observation": [e(ORDER[3], [[1, 2], [0, 7]], [2, 7])]}],
        "main_video_view": [
            {"key_name": "observation.images.top", "side": "top",
             "type": "image", "distort": "pinhole", "camera_intrinsics": None,
             "undistorted_from": None}],
        "wrist_video_view": [],
        "other_video_view": [
            {"key_name": "observation.images.topDepth", "side": "top",
             "type": "depth", "distort": "pinhole", "camera_intrinsics": None,
             "undistorted_from": None}],
    }


# Thirteen ways to be wrong, and the phrase that must come back.
def _m(fn, expect):
    return fn, expect


MUTATIONS = [
    _m(lambda m: m["ee_pose"][0].__setitem__("rotation_order", "wxyz"),
       "likely xyzw"),
    _m(lambda m: m["ee_pose"][2].__setitem__("rotation_type", "axis_angle"),
       "which an axis-angle vector cannot reach"),
    _m(lambda m: (m["ee_pose"][1].__setitem__("rotation_type", "rotation_6d"),
                  m["ee_pose"][1].__setitem__(
                      "action", [dict(m["ee_pose"][1]["action"][0]),
                                 dict(m["ee_pose"][1]["action"][1],
                                      col_arr_idx=[0, 6])])),
       "orthonormal"),
    _m(lambda m: m["ee_pose"][0]["observation"][0].__setitem__("col_idx", 99),
       "out of range"),
    _m(lambda m: m["ee_pose"][0]["observation"][1].__setitem__("col_arr_idx",
                                                               [3, 99]),
       "out of bounds"),
    _m(lambda m: m["arm_joint"][0]["observation"].append(
        dict(m["ee_pose"][0]["observation"][0])), "already claimed by"),
    _m(lambda m: m.__setitem__("others", []), "described by nothing"),
    _m(lambda m: m["others"][0]["action"][0].__setitem__("col_idx", 7),
       "is the bookkeeping column"),
    _m(lambda m: m.__setitem__("other_video_view", []),
       "classified in no bucket"),
    _m(lambda m: m["other_video_view"][0].__setitem__("type", "image"),
       "depth map"),
    _m(lambda m: m["ee_pose"][0].__setitem__(
        "observation", list(reversed(m["ee_pose"][0]["observation"]))),
       "rotation appears to come FIRST"),
    _m(lambda m: (m["gripper"][0].__setitem__(
        "observation", [dict(m["arm_joint"][0]["observation"][0]),
                        dict(m["gripper"][0]["observation"][0])]),
        m.__setitem__("arm_joint", m["arm_joint"][1:])), "first entry spans"),
    _m(lambda m: m["ee_pose"][0]["observation"][0].__setitem__("shape", [6]),
       "real shape"),
]


def run(script, root, *extra):
    return subprocess.run([sys.executable, os.path.join(HERE, script),
                           "--dataset", DS, "--out-root", root, *extra],
                          cwd=HERE, capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="raw2lerobot_selftest_")
    root = os.path.join(tmp, DS)
    bad = []
    try:
        print(f"building fixture in {root} ...", flush=True)
        build(root)

        # ---- 1. the probe must derive the layout --------------------------
        p = run("schema_probe.py", tmp)
        if p.returncode != 0:
            print(p.stdout + p.stderr)
            sys.exit("schema_probe.py failed on the fixture")
        ev = json.load(open(os.path.join(root, "schema_evidence/evidence.json")))
        idx = {c["name"]: c["col_idx"] for c in ev["columns"]}
        got = [c["name"] for c in ev["columns"]
               if not c.get("bookkeeping")]
        if got != ORDER:
            bad.append(f"probed column order {got} != {ORDER}")
        found = {(c["col_idx"], tuple(c["col_arr_idx"])): c
                 for c in ev["rotation_candidates"]}
        want = [(idx[ORDER[0]], (3, 7), "quaternion", "xyzw"),
                (idx[ORDER[6]], (3, 6), "euler_not_axis_angle", None)]
        for ci, sl, verdict, order in want:
            c = found.get((ci, sl))
            if c is None:
                bad.append(f"probe missed the {verdict} block at col {ci} {sl} "
                           f"(found {sorted(found)})")
            elif c["verdict"] != verdict:
                bad.append(f"col {ci} {sl}: probed {c['verdict']}, want {verdict}")
            elif order and c.get("rotation_order") != order:
                bad.append(f"col {ci} {sl}: probed order "
                           f"{c.get('rotation_order')}, want {order}")
        # The joint column trips the >pi test too — a known and unavoidable
        # consequence of the bound only RULING OUT axis-angle. It must come with
        # the caveat, or someone copies "euler, high confidence" into
        # schema.json for a 7-DoF joint vector.
        joint = [c for k, c in found.items() if k[0] == idx[ORDER[2]]]
        if joint and "if this column is a joint vector" not in joint[0]["note"]:
            bad.append("the joint-vector false positive lost its caveat")
        if ev["depth_video_keys"] != ["observation.images.topDepth"]:
            bad.append(f"depth detection: {ev['depth_video_keys']}")
        if not ev["column_order_verified"]:
            bad.append("column_order_verified is False on a consistent fixture")
        n_frames = sum(len(v) for v in ev["frames"].values())
        if n_frames < 2:
            bad.append(f"only {n_frames} frames extracted")
        print(f"  probe: {len(ev['rotation_candidates'])} rotation block(s), "
              f"{n_frames} frames, order verified")

        # ---- 2. a correct schema.json must pass ---------------------------
        sp = os.path.join(root, "meta/schema.json")
        base = schema_for(idx)
        json.dump(base, open(sp, "w"), indent=1)
        p = run("validate_schema.py", tmp, "--strict-coverage")
        if p.returncode != 0:
            bad.append("the correct schema.json was rejected")
            print(p.stdout + p.stderr)
        else:
            print("  validate: correct schema.json passes, "
                  + p.stdout.strip().splitlines()[1].strip())

        # ---- 3. each way of being wrong must be caught --------------------
        caught = 0
        for i, (fn, expect) in enumerate(MUTATIONS):
            m = copy.deepcopy(base)
            fn(m)
            json.dump(m, open(sp, "w"))
            p = run("validate_schema.py", tmp, "--strict-coverage")
            if p.returncode != 0 and expect in (p.stdout + p.stderr):
                caught += 1
            else:
                bad.append(f"mutation {i} not caught (expected {expect!r}, "
                           f"rc={p.returncode})")
        print(f"  validate: {caught}/{len(MUTATIONS)} mutations caught")
        json.dump(base, open(sp, "w"), indent=1)
    finally:
        if args.keep:
            print(f"fixture kept at {root}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    if bad:
        print(f"\nFAIL ({len(bad)}):")
        for b in bad:
            print(" -", b)
        return 1
    print("\nPASS: phase 6 works in this environment")
    return 0


if __name__ == "__main__":
    sys.exit(main())
