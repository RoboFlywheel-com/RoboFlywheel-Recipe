from pathlib import Path

import av
import numpy as np
import pytest
from tests.training_fixtures import make_artifacts
from tests.unit.govern.stages.operators.test_video_undistortion import _task, _write_video

from recipe.common.core.errors import EpisodeDataError
from recipe.common.media import LocalMediaFileStore, MediaAccessor
from recipe.common.media.downsample import VideoDownsampleConfig
from recipe.common.storage import PosixArtifactStore, StorageScope, StoreSet
from recipe.govern.stages.operators.video_resize_encode import VideoResizeEncodeOperator


def test_video_determinism_crop_dimensions_topology_and_depth_rejection(tmp_path):
    source = tmp_path / "source.avi"
    _write_video(source)
    original = source.read_bytes()
    artifacts = make_artifacts(tmp_path)
    view = "observation.images.ego"
    config = {view: {"width": 8, "height": 8, "crop": [4, 2, 8, 8]}}
    output_bytes = []
    for filtered in (False, True):
        item = _task(source).episodes[0]
        item.metadata["fps"] = 5
        if filtered:
            item.mark_filtered("quality", "test")
        operator = VideoResizeEncodeOperator(
            views=config, artifact_store_factory=lambda: artifacts.store
        )
        operator.setup_on_node()
        operator.process_episode(item)
        output = item.dataset_outputs[f"{view}_processed"].artifact_ref
        path = Path(output.location.uri.removeprefix("file://"))
        output_bytes.append(path.read_bytes())
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            assert float(stream.average_rate) == 5
            frames = list(video.decode(stream))
        assert len(frames) == 4 and all((f.width, f.height) == (8, 8) for f in frames)
        assert np.diff([f.to_ndarray(format="rgb24").mean() for f in frames]).min() > 20
        report = item.metadata["operator_results"]["video_resize_encode"]["views"][view]
        assert report["pixel_transform"] == [[1, 0, -4], [0, 1, -2], [0, 0, 1]]
        assert report["calibration"] == "not_provided" and item.is_active != filtered
    assert source.read_bytes() == original and output_bytes[0] == output_bytes[1]
    item.metadata["media_metadata"] = {view: {"video_info": {"video.is_depth_map": True}}}
    with pytest.raises(EpisodeDataError, match="RGB"):
        operator.process_episode(item)


def test_video_resize_crop_uses_source_pixels_with_downsample_enabled(tmp_path: Path) -> None:
    source = tmp_path / "source.avi"
    _write_video(source)
    episode = _task(source).episodes[0]
    episode.metadata["fps"] = 5
    accessor = MediaAccessor(
        sources=StoreSet({"source": PosixArtifactStore(tmp_path, scope=StorageScope.NODE_LOCAL)}),
        files=LocalMediaFileStore(tmp_path / "cache", store_id="media", node_id="test-node"),
        video_downsample=VideoDownsampleConfig.from_dict(
            {"enabled": True, "threshold": 10, "target_resolution": [8, 8]}
        ),
    )
    assert (
        accessor.acquire(episode, "observation.images.ego").path.parent.parent.name == "downsampled"
    )
    artifacts = make_artifacts(tmp_path)
    operator = VideoResizeEncodeOperator(
        views={"observation.images.ego": {"width": 8, "height": 8, "crop": [4, 2, 8, 8]}},
        media_accessor_factory=lambda: accessor,
        artifact_store_factory=lambda: artifacts.store,
    )
    operator.setup_on_node()
    operator.process_episode(episode)
    report = episode.metadata["operator_results"]["video_resize_encode"]["views"][
        "observation.images.ego"
    ]
    assert report["pixel_transform"] == [[1, 0, -4], [0, 1, -2], [0, 0, 1]]
    assert any(
        item.locator.startswith("objects/")
        for item in episode.media["observation.images.ego"].materializations
    )
