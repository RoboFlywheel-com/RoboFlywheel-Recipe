from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_parallel_verification_does_not_reenter_unguarded_caller(tmp_path: Path) -> None:
    """The documented top-level Python API must not require a new main guard."""
    from recipe.govern.governance import segmented_finalization

    repository = Path(segmented_finalization.__file__).resolve().parents[3]
    script = tmp_path / "unguarded.py"
    script.write_text("""from pathlib import Path
import sys
from recipe.govern.governance import GovernanceSchemaDescriptor
from recipe.govern.governance import segmented_finalization as module
from tests.unit.govern.governance.test_segmented_finalization import _dataset, _identity, _row

root = Path(sys.argv[1])
with (root / "entries.txt").open("a") as stream:
    stream.write(__name__ + "\\n")
module._PARALLEL_VERIFY_MIN_ROWS = 0
manifest, refs = _dataset(root, "source", 2)
identity = _identity(manifest)
spool = module.SegmentedGovernanceSpool(
    root / "spool", manifests={manifest.dataset_uri: manifest},
    identities={manifest.dataset_uri: identity}, ordinals={manifest.dataset_uri: 0},
    part_row_limit=1, split_large_parts=True,
    catalog_projection=lambda row: {"episode_uid": row.episode_uid,
                                    "source_order": row.source_ref.source_order})
schema = GovernanceSchemaDescriptor()
try:
    spool.append_batches(((manifest.dataset_uri, identity, (_row(identity, ref) for ref in refs)),))
    for order in (0, 1):
        spool.mark_contribution(manifest.dataset_uri, start=order, end=order, schema=schema)
    spool.verify_contributions(schema, max_workers=2)
    (root / "passed.txt").write_text("2 rows fully verified")
finally:
    spool.close()
""")
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        cwd=repository,
        env={**os.environ, "PYTHONPATH": str(repository)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "entries.txt").read_text().splitlines() == ["__main__"]
    assert (tmp_path / "passed.txt").read_text() == "2 rows fully verified"
