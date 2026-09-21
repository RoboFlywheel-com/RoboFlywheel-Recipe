"""Dataset-agnostic I/O for raw -> LeRobot v2.1 conversions on local disk.

Copy this file into the per-dataset conversion directory unchanged; keep the
dataset-specific parsing in `convert_shard.py` / `build_manifest.py` and import
from here.

Three rules are load-bearing. Each one exists because ignoring it produces a
dataset that *looks* converted and is quietly broken:

  1. Never write an mp4 (or any seek-back format) straight to its final path.
     The muxer seeks back to write the moov atom at close time, so a process
     killed mid-write leaves a file that exists, has a plausible size, and
     cannot be decoded — and the next idempotent rerun will happily skip it.
     Encode into local scratch, then `publish()` (atomic rename).
     The same rule is mandatory, not merely prudent, when the output directory
     is a network mount (NFS/SMB/s3fs/sshfs): most of them do not support the
     random writes the muxer needs, and some return success anyway.
  2. Parallelise HDF5 work with PROCESSES, never threads. h5py holds a global
     lock, so a thread pool over HDF5 reads does not overlap at all.
  3. Every phase must be idempotent. Long conversions get killed — by OOM, by a
     preempted node, by you. "kill and rerun" is the only recovery that always
     works, and it only works if every episode has a single completion marker
     that lands last (`write_episode_meta`).
"""

import json
import os
import shutil
import tempfile
import time
from fractions import Fraction

import numpy as np

# ---------------------------------------------------------------------------
# LeRobot v2.1 constants
# ---------------------------------------------------------------------------
CODEBASE_VERSION = "v2.1"
CHUNK_SIZE = 1000                  # episodes per chunk dir
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = ("videos/chunk-{episode_chunk:03d}/{video_key}/"
              "episode_{episode_index:06d}.mp4")
BOOKKEEPING = {                    # columns every v2.1 parquet must carry
    "timestamp": "float32", "frame_index": "int64", "episode_index": "int64",
    "index": "int64", "task_index": "int64",
}
SYNC_TOL = 1e-4                    # lerobot's timestamp sync tolerance, seconds


def chunk_of(episode_index: int, chunk_size: int = CHUNK_SIZE) -> str:
    return f"chunk-{episode_index // chunk_size:03d}"


def parquet_path(out_dir: str, i: int, chunk_size: int = CHUNK_SIZE) -> str:
    return os.path.join(out_dir, "data", chunk_of(i, chunk_size),
                        f"episode_{i:06d}.parquet")


def video_path(out_dir: str, i: int, video_key: str,
               chunk_size: int = CHUNK_SIZE) -> str:
    return os.path.join(out_dir, "videos", chunk_of(i, chunk_size), video_key,
                        f"episode_{i:06d}.mp4")


def episode_meta_path(out_dir: str, i: int) -> str:
    return os.path.join(out_dir, "episodes_meta", f"episode_{i:06d}.json")


# ---------------------------------------------------------------------------
# Crash-safe writes
# ---------------------------------------------------------------------------
def ensure_dir(path: str, retries: int = 3):
    """makedirs(exist_ok=True), retried.

    Race-free on a local filesystem; the retry is for network mounts, where a
    concurrent mkdir can fail EEXIST while `isdir` still reports False for the
    same path a moment later.
    """
    if not path:
        return
    for attempt in range(retries):
        try:
            os.makedirs(path, exist_ok=True)
            return
        except OSError:
            time.sleep(0.2 * (attempt + 1))
            if os.path.isdir(path):
                return
    if not os.path.isdir(path):
        raise OSError(f"could not create directory {path}")


def publish(local_src: str, dst: str):
    """Move a finished temp file to its final path atomically.

    Same filesystem -> plain rename. Across filesystems (scratch on local disk,
    output on a network mount) -> copy to `dst.part.<pid>` first, then rename,
    so a reader never sees a partial file and a crash never leaves one behind
    under the real name.
    """
    ensure_dir(os.path.dirname(dst))
    try:
        os.replace(local_src, dst)
        return
    except OSError:
        pass                        # EXDEV (cross-device) or a fussy remote fs
    part = f"{dst}.part.{os.getpid()}"
    try:
        shutil.copyfile(local_src, part)
        os.replace(part, dst)
    except BaseException:
        if os.path.exists(part):
            try:
                os.remove(part)
            except OSError:
                pass
        raise
    finally:
        if os.path.exists(local_src):
            try:
                os.remove(local_src)
            except OSError:
                pass


class atomic_write:
    """Text writer that only becomes visible at `dst` on a clean exit.

    with atomic_write(f"{meta}/episodes.jsonl") as f:
        for e in eps: f.write(json.dumps(e, ensure_ascii=False) + "\\n")

    An exception inside the block leaves the old file untouched — important for
    meta/, where a half-written episodes.jsonl is worse than none at all.
    """

    def __init__(self, dst, tmpdir=None):
        self.dst, self.tmpdir = dst, tmpdir

    def __enter__(self):
        ensure_dir(os.path.dirname(self.dst))
        fd, self.tmp = tempfile.mkstemp(suffix=os.path.basename(self.dst),
                                        dir=self.tmpdir)
        self.f = os.fdopen(fd, "w")
        return self.f

    def __exit__(self, exc_type, *a):
        self.f.close()
        if exc_type is None:
            publish(self.tmp, self.dst)          # consumes self.tmp
        elif os.path.exists(self.tmp):
            os.unlink(self.tmp)


def write_parquet(table, dst: str, tmpdir: str = None):
    """pyarrow Table -> temp parquet -> atomic install at `dst`."""
    import pyarrow.parquet as pq
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir=tmpdir)
    os.close(fd)
    try:
        pq.write_table(table, tmp)
    except BaseException:
        os.unlink(tmp)
        raise
    publish(tmp, dst)


def pick_scratch(*candidates) -> str:
    """First writable scratch dir among candidates / $TMPDIR / /var/tmp / /tmp.

    Must be real local disk with room for a few episodes' worth of video: the
    encoders seek backwards, and some network filesystems cannot serve that.
    """
    for base in list(candidates) + [os.environ.get("TMPDIR"), "/var/tmp", "/tmp"]:
        if not base:
            continue
        try:
            os.makedirs(base, exist_ok=True)
            probe = os.path.join(base, f".probe.{os.getpid()}")
            with open(probe, "w") as f:
                f.write("ok")
            os.unlink(probe)
            return base
        except OSError:
            continue
    raise OSError("no writable local scratch dir found")


def stage_source(path: str, workdir: str) -> str:
    """Sequential-copy a source file to local scratch; return the local path.

    Only worth it when the source lives on something slower than local disk
    (NAS, s3fs/sshfs, a spinning array). HDF5 metadata access is random
    -read heavy and every B-tree hop is a separate round trip, so opening a 2 GB
    .h5 over a network mount can take ~10 s while a straight sequential copy of
    the whole file runs at link speed. Caller deletes when done.

    Pass workdir=None to skip staging entirely (source already on local disk).
    """
    if not workdir:
        return path
    ensure_dir(workdir)
    local = os.path.join(workdir, os.path.basename(path))
    if os.path.isfile(local) and os.path.getsize(local) == os.path.getsize(path):
        return local
    tmp = f"{local}.part.{os.getpid()}"
    shutil.copyfile(path, tmp)
    os.replace(tmp, local)
    return local


# ---------------------------------------------------------------------------
# Video. All three writers put frame i at exactly i/fps on an integer tick
# timebase; lerobot's loader rejects a >1e-4 s drift between the parquet
# `timestamp` column and the container timestamps.
#
# Do NOT use `ffmpeg -itsscale` to retime: it quantizes against the inherited
# source timebase and lands ~1e-4 s off, right at the tolerance line. Do NOT
# assume an ffmpeg CLI exists either — PyAV bundles the FFmpeg libraries, so
# everything here (probe, encode, remux) works from a plain `pip install av`.
# ---------------------------------------------------------------------------
TIMESCALE = 90000            # 1/90000 s: exact for 12.5 / 25 / 30 / 50 fps


def _pts(i: int, fps: float, timescale: int = TIMESCALE) -> int:
    return int(round(i * timescale / fps))


def _encode(frames, dst, fps, codec, stream_fmt, frame_fmt, options=None,
            tmpdir=None):
    """Encode a list of ndarrays to `dst` (via scratch + atomic install).

    `stream_fmt` is the codec's pixel format and may differ from `frame_fmt`:
    libx264 will not accept rgb24, so RGB frames go in as rgb24 and PyAV
    converts to yuv420p on the way into the encoder.
    """
    import av

    tb = Fraction(1, TIMESCALE)
    fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=tmpdir)
    os.close(fd)
    try:
        out = av.open(tmp, "w", options={"movflags": "+faststart"})
        stream = out.add_stream(codec, rate=Fraction(fps).limit_denominator(1000))
        stream.pix_fmt = stream_fmt
        stream.height, stream.width = frames[0].shape[0], frames[0].shape[1]
        stream.time_base = tb
        if options:
            stream.options = options
        for i, img in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(img, format=frame_fmt)
            frame.pts = _pts(i, fps)
            frame.time_base = tb
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
        out.close()
    except BaseException:
        os.unlink(tmp)
        raise
    publish(tmp, dst)


def encode_rgb(frames, dst: str, fps: float, crf: int = 23, tmpdir=None):
    """(N,H,W,3) uint8 RGB -> h264 mp4. g=2 keeps random frame access cheap."""
    _encode([np.ascontiguousarray(f) for f in np.asarray(frames)], dst, fps,
            "libx264", "yuv420p", "rgb24",
            {"crf": str(crf), "g": "2", "preset": "veryfast"}, tmpdir)


def encode_depth(frames, dst: str, fps: float, tmpdir=None):
    """(N,H,W) uint8/uint16 depth -> LOSSLESS PNG-in-mp4 (gray / gray16be).

    h264 would destroy depth values. PNG-in-mp4 keeps the bytes exact and needs
    no new container downstream; decode it directly with PyAV to get the real
    16 bits back (the lerobot video path decodes everything to 8-bit RGB — see
    `video_info` for why info.json still declares 3 channels).
    """
    arr = np.asarray(frames)
    fmt = "gray16be" if arr.dtype == np.uint16 else "gray"
    _encode([np.ascontiguousarray(f) for f in arr], dst, fps, "png", fmt, fmt,
            None, tmpdir)


def remux_to_fps(src: str, dst: str, dst_fps: float, src_fps: float = None,
                 tmpdir=None):
    """Rewrite an existing mp4's timestamps so frame i sits at i/dst_fps.

    Stream copy — pixels are untouched, so this is ~100x cheaper than
    re-encoding and lossless. Each packet's pts/dts maps to a frame number via
    the container's exact average_rate (rational arithmetic, so B-frames map
    independently and correctly), then to integer ticks.
    """
    import av

    fps_int = max(int(round(dst_fps)), 1)
    ticks = 512
    my_tb = Fraction(1, fps_int * ticks)
    fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=tmpdir)
    os.close(fd)
    try:
        inp = av.open(src)
        ist = inp.streams.video[0]
        rate = ist.average_rate or Fraction(src_fps or dst_fps).limit_denominator(100000)
        tb = ist.time_base
        out = av.open(tmp, "w", options={"movflags": "+faststart"})
        ost = (out.add_stream_from_template(ist)
               if hasattr(out, "add_stream_from_template")
               else out.add_stream(template=ist))
        # A request only: the mp4 muxer may choose another header timescale, so
        # packets carry my_tb explicitly and PyAV rescales them to whatever the
        # muxer picked (residual rounding <= 0.5/timescale, well inside 1e-4 s).
        ost.time_base = my_tb

        def to_ticks(v):
            return None if v is None else round(Fraction(v) * tb * rate * ticks)

        for pkt in inp.demux(ist):
            if pkt.pts is None and pkt.dts is None:
                continue
            pkt.pts, pkt.dts = to_ticks(pkt.pts), to_ticks(pkt.dts)
            pkt.duration = ticks
            pkt.stream = ost
            pkt.time_base = my_tb
            out.mux(pkt)
        out.close()
        inp.close()
    except BaseException:
        os.unlink(tmp)
        raise
    publish(tmp, dst)


def probe_video(path: str):
    """(width, height, codec, pix_fmt, n_packets) via PyAV — no ffprobe CLI.

    Raises on a corrupt/truncated file, which callers rely on to detect the
    half-written mp4 a killed encoder leaves behind.
    """
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        n = sum(1 for p in c.demux(s) if p.pts is not None or p.dts is not None)
        if n == 0:
            raise ValueError(f"no video packets in {path}")
        cc = s.codec_context
        return cc.width, cc.height, cc.name, cc.pix_fmt or "", n


def video_info(fps: float, height: int, width: int, is_depth: bool = False,
               depth_dtype: str = "uint16") -> dict:
    """The `info` block info.json carries for a visual feature.

    Depth is declared with 3 channels even though the stored stream is a single
    gray/gray16be plane: lerobot decodes every visual feature to RGB and its
    stats validator hard-requires (3,1,1) for any key containing "image"
    (compute_stats._assert_type_and_shape). `video.pix_fmt` records what is
    really stored, so a consumer that wants the true 16-bit depth can decode the
    mp4 with PyAV directly.
    """
    return {
        "video.fps": fps,
        "video.height": int(height),
        "video.width": int(width),
        "video.channels": 3,
        "video.codec": "png" if is_depth else "h264",
        "video.pix_fmt": (("gray16be" if depth_dtype == "uint16" else "gray")
                          if is_depth else "yuv420p"),
        "video.is_depth_map": bool(is_depth),
        "has_audio": False,
    }


def video_feature(fps: float, height: int, width: int, is_depth: bool = False,
                  depth_dtype: str = "uint16") -> dict:
    """A complete info.json entry for one camera."""
    return {
        "dtype": "video",
        "shape": [int(height), int(width), 3],
        "names": ["height", "width", "channel"],
        "info": video_info(fps, height, width, is_depth, depth_dtype),
    }


def motor_feature(dim: int, names=None, dtype: str = "float32") -> dict:
    """A complete info.json entry for one state/action sub-feature.

    `names` should label every dimension (joint1..joint7, x/y/z, r00..r22) so
    downstream tooling can recognise the semantics — see the naming convention
    in references/lerobot-v21-format.md.
    """
    return {"dtype": dtype, "shape": [int(dim)],
            "names": list(names) if names else None}


# ---------------------------------------------------------------------------
# Stats (lerobot v2.1 episodes_stats.jsonl)
# ---------------------------------------------------------------------------
def array_stats(arr) -> dict:
    """Per-dimension stats for an (N, D) signal."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {"min": a.min(axis=0), "max": a.max(axis=0), "mean": a.mean(axis=0),
            "std": a.std(axis=0), "count": np.array([a.shape[0]])}


def scalar_stats(arr) -> dict:
    a = np.asarray(arr).reshape(-1).astype(np.float64)
    return {"min": np.array([a.min()]), "max": np.array([a.max()]),
            "mean": np.array([a.mean()]), "std": np.array([a.std()]),
            "count": np.array([a.shape[0]])}


def image_stats(frames, max_samples: int = 8) -> dict:
    """Per-channel stats over sampled frames, normalized to [0,1], as (3,1,1).

    Always (3,1,1): lerobot's validator rejects any other shape for a key
    containing "image", so single-channel depth is broadcast across 3 channels.
    """
    a = np.asarray(frames)
    n = a.shape[0]
    if n == 0:
        z = np.zeros((3, 1, 1))
        return {"min": z, "max": z, "mean": z, "std": z, "count": np.array([0])}
    idx = np.unique(np.linspace(0, n - 1, min(max_samples, n)).astype(int))
    sel = a[idx].astype(np.float32)
    if sel.ndim == 3:                                # depth (k,H,W) -> (k,H,W,1)
        sel = sel[..., None]
    scale = 65535.0 if a.dtype == np.uint16 else 255.0
    flat = (sel / scale).reshape(-1, sel.shape[-1])

    def bc(fn):
        return np.broadcast_to(fn(flat, axis=0).reshape(-1, 1, 1), (3, 1, 1)).copy()

    return {"min": bc(np.min), "max": bc(np.max), "mean": bc(np.mean),
            "std": bc(np.std), "count": np.array([len(idx)])}


def video_stats_from_file(path: str, max_samples: int = 8) -> dict:
    """image_stats() for an mp4 that was copied rather than encoded from frames."""
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    if not frames:
        return image_stats(np.zeros((0, 1, 1, 3), np.uint8))
    idx = np.unique(np.linspace(0, len(frames) - 1,
                                min(max_samples, len(frames))).astype(int))
    return image_stats(np.stack([frames[i] for i in idx]), max_samples=len(idx))


def stats_to_json(stats: dict) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in stats.items()}


def bookkeeping_stats(n: int, episode_index: int, index_base: int,
                      task_index: int, fps: float) -> dict:
    """Stats for the five columns every v2.1 parquet carries."""
    return {
        "timestamp": stats_to_json(scalar_stats(np.arange(n) / fps)),
        "frame_index": stats_to_json(scalar_stats(np.arange(n))),
        "episode_index": stats_to_json(scalar_stats(np.full(n, episode_index))),
        "index": stats_to_json(scalar_stats(np.arange(index_base, index_base + n))),
        "task_index": stats_to_json(scalar_stats(np.full(n, task_index))),
    }


# ---------------------------------------------------------------------------
# Parquet assembly
# ---------------------------------------------------------------------------
def fixed_list(arr2d, dtype=None):
    """(N,D) float array -> pyarrow fixed-size-list column (lerobot's layout)."""
    import pyarrow as pa
    a = np.ascontiguousarray(arr2d, dtype=np.float32 if dtype is None else dtype)
    if a.ndim == 1:
        a = a[:, None]
    return pa.array([r.tolist() for r in a],
                    type=pa.list_(pa.float32(), a.shape[1]))


def bookkeeping_columns(n: int, episode_index: int, index_base: int,
                        task_index: int, fps: float) -> dict:
    import pyarrow as pa
    return {
        "timestamp": pa.array((np.arange(n, dtype=np.float64) / fps
                               ).astype(np.float32), pa.float32()),
        "frame_index": pa.array(np.arange(n, dtype=np.int64), pa.int64()),
        "episode_index": pa.array(np.full(n, episode_index, np.int64), pa.int64()),
        "index": pa.array(np.arange(index_base, index_base + n, dtype=np.int64),
                          pa.int64()),
        "task_index": pa.array(np.full(n, task_index, np.int64), pa.int64()),
    }


def write_episode_meta(out_dir: str, meta: dict):
    """Write episodes_meta/episode_NNNNNN.json — ALWAYS LAST.

    This file is both finalize's input and the per-episode completion marker,
    which is what makes convert_shard idempotent: a rerun after a crash, an OOM
    kill or a preemption skips exactly the episodes that fully landed.
    """
    ensure_dir(os.path.join(out_dir, "episodes_meta"))
    path = episode_meta_path(out_dir, meta["episode_index"])
    fd, tmp = tempfile.mkstemp(suffix=".json", dir=os.path.dirname(path))
    with os.fdopen(fd, "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    publish(tmp, path)


def episode_done(out_dir: str, i: int) -> bool:
    return os.path.exists(episode_meta_path(out_dir, i))


def load_jsonl(path: str):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
