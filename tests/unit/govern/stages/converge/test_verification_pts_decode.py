"""PTS probing preserves seek/decode selection on independently generated media."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import av
import numpy as np
import pytest

from recipe.common.core.errors import DataInvariantError
from recipe.govern.stages.operators.embedding_dedup_verification import (
    _EmbeddingSequenceVerifier,
)


def _write_h264(
    path: Path, *, variable_rate: bool, origin_ms: int, gop: int = 250, open_gop: bool = False
) -> None:
    """Synthetic pixels and timestamps; no downloaded or private fixture assets."""
    time_base = Fraction(1, 1000)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.time_base = time_base
        stream.codec_context.time_base = time_base
        stream.options = {
            "x264-params": (
                f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=3:open-gop={int(open_gop)}"
            )
        }
        for index in range(72):
            pixels = np.full((48, 64, 3), index * 3, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = origin_ms + index * 40 + (index // 9) * 80 * variable_rate
            frame.time_base = time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(params=[(False, 0), (True, 0), (True, 5000)], ids=["cfr", "vfr", "vfr-origin"])
def media(tmp_path, request):
    variable_rate, origin_ms = request.param
    path = tmp_path / "synthetic.mp4"
    _write_h264(path, variable_rate=variable_rate, origin_ms=origin_ms)
    # Inspect the actual output rather than assuming encoder options took effect.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base)
        assert stream.codec_context.has_b_frames
        frames = list(container.decode(video=0))
        assert len(frames) == 72
        assert sum(frame.key_frame for frame in frames) == 1
        assert any(frame.pict_type == av.video.frame.PictureType.B for frame in frames)
        times = np.asarray([float(frame.time) - origin for frame in frames])
    assert origin == pytest.approx(origin_ms / 1000)
    assert np.all(np.diff(times) > 0)
    assert len(np.unique(np.round(np.diff(times), decimals=6))) == (2 if variable_rate else 1)
    assert times[-1] < duration
    return path, times, duration


def _legacy_probe_times(path, targets):
    """Frozen per-target backward-seek implementation, retained as a differential oracle."""
    times = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "NONE"
        origin = float((stream.start_time or 0) * stream.time_base)
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None
            else float(container.duration or 0) / av.time_base
        )
        for target in targets:
            if not math.isfinite(target) or not 0 <= target < duration:
                times.append(float("nan"))
                continue
            container.seek(int((target + origin) / stream.time_base), stream=stream, backward=True)
            decoded = False
            for frame in container.decode(video=0):
                decoded = decoded or frame.time is not None
                if frame.time is not None and float(frame.time) - origin >= target - 1e-6:
                    times.append(float(frame.time) - origin)
                    break
            else:
                if decoded:
                    times.append(float("nan"))
                    continue
                raise DataInvariantError("verification could not decode a requested timestamp")
    return np.asarray(times)


@pytest.fixture(
    params=list(product([False, True], [False, True], [0, 5000])),
    ids=lambda case: f"{'open' if case[0] else 'closed'}-{'vfr' if case[1] else 'cfr'}-{case[2]}",
)
def multigop_media(tmp_path, request):
    open_gop, variable_rate, origin_ms = request.param
    path = tmp_path / "multigop.mp4"
    _write_h264(path, variable_rate=variable_rate, origin_ms=origin_ms, gop=12, open_gop=open_gop)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        duration = float(stream.duration * stream.time_base)
        frames = list(container.decode(video=0))
        assert stream.codec_context.has_b_frames
        assert len(frames) == 72
        assert sum(frame.key_frame for frame in frames) >= 5
        assert any(frame.pict_type == av.video.frame.PictureType.B for frame in frames)
        times = np.asarray([float(frame.time) - origin for frame in frames])
    # In an open GOP, packets after a new keyframe include leading B pictures
    # presented before that keyframe. Verify this in the generated bitstream.
    leading_pictures = []
    with av.open(str(path)) as container:
        key_pts = None
        for packet in container.demux(video=0):
            if packet.pts is None:
                continue
            if packet.is_keyframe:
                key_pts = packet.pts
            if key_pts is not None and packet.pts < key_pts:
                leading_pictures.append(packet.pts)
    assert bool(leading_pictures) == open_gop
    assert origin == pytest.approx(origin_ms / 1000)
    assert len(np.unique(np.round(np.diff(times), decimals=6))) == (2 if variable_rate else 1)
    return path, times, duration, open_gop


@pytest.mark.parametrize(
    "packet_pos", ["native", -1, None], ids=["native-pos", "negative-pos", "no-pos"]
)
def test_multigop_probe_preserves_seek_pts_and_sample_model_inputs(
    multigop_media, monkeypatch, packet_pos
):
    path, decoded_times, duration, open_gop = multigop_media
    # Include both sides of every GOP boundary and the ceil tolerance. Reverse
    # order and repeat targets so grouping cannot change caller-visible order.
    targets = np.concatenate(
        [decoded_times, decoded_times + 5e-7, decoded_times + 2e-6, decoded_times + 0.01]
    )[::-1].tolist()
    targets += [0.0, decoded_times[9], decoded_times[9], duration, float("nan")]
    expected = _legacy_probe_times(path, targets)
    if packet_pos != "native":
        real_open = av.open

        class PacketProxy:
            def __init__(self, packet):
                self.packet = packet
                self.pos = packet_pos

            def __getattr__(self, name):
                return getattr(self.packet, name)

        class ContainerProxy:
            def __init__(self, *args, **kwargs):
                self.container = real_open(*args, **kwargs)

            def __enter__(self):
                self.container.__enter__()
                return self

            def __exit__(self, *args):
                return self.container.__exit__(*args)

            def __getattr__(self, name):
                return getattr(self.container, name)

            def demux(self, *args, **kwargs):
                return (PacketProxy(packet) for packet in self.container.demux(*args, **kwargs))

        monkeypatch.setattr(av, "open", ContainerProxy)
    verifier = _EmbeddingSequenceVerifier({}, {"image_size": 32, "dimension": 2}, lambda: None)
    actual = verifier._probe_times(path, targets)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)

    linear_ceil = np.asarray(
        [next((pts for pts in decoded_times if pts >= target - 1e-6), np.nan) for target in targets]
    )
    # A continuous full decode is a valid ceil oracle only for closed GOPs.
    mismatch = np.flatnonzero(~np.isclose(expected, linear_ceil, rtol=0, atol=0, equal_nan=True))
    assert bool(len(mismatch)) == open_gop

    # Exercise the actual downstream per-target seek path and its pre-inference
    # expected-PTS assertion; the local client only supplies deterministic vectors.
    selected = [len(targets) - 5, len(targets) - 4, len(targets) - 3]
    selected += mismatch[:3].tolist() if open_gop else [20, 40, 60]
    sample_targets = [targets[index] for index in selected]
    sampled_inputs = []

    def embed(images):
        sampled_inputs.extend(images)
        return [[1.0, 0.0] for _ in images]

    verifier._client = embed
    sample = verifier._sample(path, sample_targets, actual[selected])
    np.testing.assert_array_equal(sample["times"], expected[selected])
    np.testing.assert_array_equal(sample["vectors"], np.tile([1.0, 0.0], (len(selected), 1)))
    assert len(sampled_inputs) == len(selected)
    assert all(min(image.shape[:2]) == 32 and image.shape[2] == 3 for image in sampled_inputs)
    _assert_probe_metric(verifier)


def _verifier():
    return _EmbeddingSequenceVerifier({}, {}, lambda: None)


def _assert_probe_metric(verifier):
    assert "pts_probe_seconds" in verifier._metrics
    assert math.isfinite(verifier._metrics["pts_probe_seconds"])
    assert verifier._metrics["pts_probe_seconds"] >= 0


def test_pts_probe_matches_legacy_and_actual_decoded_ceil(media):
    path, decoded_times, duration = media
    midpoint = (decoded_times[8] + decoded_times[9]) / 2
    final_gap = (decoded_times[-1] + duration) / 2
    targets = [
        decoded_times[40],
        midpoint,
        0.0,
        decoded_times[8],
        midpoint,
        decoded_times[8] + 5e-7,
        decoded_times[8] + 2e-6,
        decoded_times[-1],
        final_gap,
        float("nan"),
        -0.01,
        duration,
        duration + 1,
        float("inf"),
        -float("inf"),
        decoded_times[12],
    ]
    verifier = _verifier()
    actual = verifier._probe_times(path, targets)
    np.testing.assert_allclose(
        actual, _legacy_probe_times(path, targets), rtol=0, atol=0, equal_nan=True
    )
    # Full linear decode gives an independent ceil fact, including the 1us tolerance.
    expected = []
    for target in targets:
        candidates = decoded_times[decoded_times >= target - 1e-6]
        valid = math.isfinite(target) and 0 <= target < duration and len(candidates)
        expected.append(candidates[0] if valid else float("nan"))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert actual[1] == actual[4] == decoded_times[9]
    assert actual[5] == decoded_times[8]
    assert actual[6] == decoded_times[9]
    assert math.isnan(actual[8])  # Legal target after final frame has no ceil.
    _assert_probe_metric(verifier)


@pytest.mark.parametrize("targets", [[], [float("nan"), -1.0, float("inf"), -float("inf"), 999.0]])
def test_pts_probe_empty_and_invalid_targets(media, targets):
    path, _, _ = media
    verifier = _verifier()
    actual = verifier._probe_times(path, targets)
    np.testing.assert_allclose(actual, _legacy_probe_times(path, targets), equal_nan=True)
    assert actual.shape == (len(targets),)
    assert np.isnan(actual).all()
    _assert_probe_metric(verifier)


@pytest.mark.parametrize("tail_only", [False, True], ids=["interior", "final-gap"])
def test_pts_probe_seeks_to_nonzero_first_target(media, tail_only):
    path, decoded_times, duration = media
    targets = (
        [(decoded_times[-1] + duration) / 2]
        if tail_only
        else [decoded_times[60], decoded_times[39] + 0.001, decoded_times[40], decoded_times[60]]
    )
    verifier = _verifier()
    np.testing.assert_allclose(
        verifier._probe_times(path, targets),
        _legacy_probe_times(path, targets),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    _assert_probe_metric(verifier)


@pytest.mark.parametrize("failure", ["decode-error", "no-frames"])
def test_pts_probe_propagates_decode_failure_closes_container_and_records_metric(
    media, monkeypatch, failure
):
    path, decoded_times, _ = media
    real_open = av.open
    closed = []
    error = RuntimeError("injected decoder failure")

    class FailingContainer:
        def __init__(self, *args, **kwargs):
            self.container = real_open(*args, **kwargs)

        def __enter__(self):
            self.container.__enter__()
            return self

        def __exit__(self, *args):
            try:
                return self.container.__exit__(*args)
            finally:
                closed.append(True)

        @property
        def streams(self):
            return self.container.streams

        @property
        def duration(self):
            return self.container.duration

        def seek(self, *args, **kwargs):
            return self.container.seek(*args, **kwargs)

        def demux(self, *args, **kwargs):
            return self.container.demux(*args, **kwargs)

        def decode(self, **kwargs):
            if failure == "decode-error":
                yield next(self.container.decode(**kwargs))
                raise error

    monkeypatch.setattr(av, "open", FailingContainer)
    verifier = _verifier()
    if failure == "decode-error":
        with pytest.raises(RuntimeError, match="injected decoder failure") as raised:
            verifier._probe_times(path, [0.0, decoded_times[40]])
        assert raised.value is error
    else:
        with pytest.raises(DataInvariantError, match="could not decode a requested timestamp"):
            verifier._probe_times(path, [decoded_times[40]])
    assert closed == [True]
    _assert_probe_metric(verifier)
