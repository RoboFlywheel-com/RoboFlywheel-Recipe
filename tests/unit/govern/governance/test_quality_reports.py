import json
from pathlib import Path

import pytest

from recipe.govern.governance.quality_reports import _write_details

pa = pytest.importorskip("pyarrow")


def test_quality_report_keeps_failed_stream_diagnostics(tmp_path: Path) -> None:
    details_path = tmp_path / "qc-details.jsonl.zst"
    count = _write_details(
        details_path,
        identity={"dataset_id": "example", "run_id": "run"},
        dataset_format={},
        facts=[
            {
                "episode_uid": "episode",
                "video_checks": {
                    "video_quality": {
                        "camera": {
                            "success": True,
                            "semantic_roles": ["main"],
                        },
                        "wrist": {
                            "success": False,
                            "semantic_roles": ["wrist"],
                            "error_message": "could not decode stream",
                        },
                    }
                },
            }
        ],
    )

    assert count == 1
    with pa.input_stream(str(details_path), compression="zstd") as stream:
        _, detail = [json.loads(line) for line in stream.read().splitlines()]
    assert detail["episode_uid"] == "episode"
    assert detail["video_checks"]["video_quality"]["wrist"] == {
        "success": False,
        "semantic_roles": ["wrist"],
        "error_message": "could not decode stream",
    }
