from __future__ import annotations

from dataclasses import replace

import pytest

from recipe.common.core import DatasetManifest, EpisodeRef, EpisodeRefTask, SourceRef
from recipe.common.core.errors import DataInvariantError
from recipe.common.storage import PosixArtifactStore, StorageScope, VerificationLevel
from recipe.govern.checkpoint.result_shards import ResultShardFiles
from recipe.govern.governance.annotation.materialization import (
    AnnotationFormat,
    read_annotation_file,
)
from recipe.govern.governance.annotation.models import (
    DerivationProducer,
    DerivationResult,
    DerivedEpisodeSpec,
    EpisodeDerivation,
    EpisodeViewRef,
)
from recipe.govern.governance.descriptor import (
    CatalogQueryProfile,
    GovernanceOutputDescriptor,
    GovernanceOutputSource,
    GovernanceOutputType,
    GovernanceSchemaDescriptor,
)
from recipe.govern.governance.range_assembly import (
    ReplayRangeSeal,
    _merge_parquets,
    _verify_concatenation,
    assemble_replay_ranges,
)
from recipe.govern.governance.range_replay import (
    ReplayRangeRequest,
    ReplayRangeTask,
    prepare_replay_range,
)
from recipe.govern.governance.schema import (
    GovernanceEpisodeState,
    GovernanceFileIdentity,
    GovernanceFormat,
    GovernanceRow,
    read_governance_file,
)
from recipe.govern.stages.writers.governance import GovernanceTaskResult


@pytest.fixture(params=[False, True])
def range_case(tmp_path, request):
    visible_output = request.param
    manifest = DatasetManifest(
        "lerobot_v21",
        "file:///dataset",
        "file:///dataset/meta/episodes.jsonl",
        expected_episode_count=4,
    )
    schema = GovernanceSchemaDescriptor(
        (
            GovernanceOutputDescriptor(
                0, "score", GovernanceOutputSource.ATTRIBUTE, "x", "x", GovernanceOutputType.FLOAT64
            ),
        )
        if visible_output
        else ()
    )
    identity = GovernanceFileIdentity(
        "range",
        manifest.dataset_id,
        manifest.dataset_uri,
        manifest.format_name,
        "a" * 64,
        "b" * 64,
        schema.digest,
    )
    producer = DerivationProducer.from_parameters(name="label", version="1", parameters={})
    refs = tuple(
        EpisodeRef.from_source(SourceRef(manifest.format_name, manifest.dataset_uri, str(i), i))
        for i in range(4)
    )
    files = ResultShardFiles(tmp_path / "checkpoint", run_id=identity.run_id)
    inputs, expected_rows = [], []
    for start in (0, 2):
        task = EpisodeRefTask.from_refs(refs[start : start + 2])
        rows = tuple(
            GovernanceRow.create(
                identity,
                episode_uid=ref.episode_uid,
                source_ref=ref.source_ref,
                episode_state=GovernanceEpisodeState.ACTIVE,
                frame_count=5,
                task_names=("中文\n🙂",),
                schema_descriptor=schema,
                output_values={"x": -0.0 if ref.source_ref.source_order == 0 else 0.1}
                if visible_output
                else {},
            )
            for ref in task.episode_refs
        )
        derivations = tuple(
            EpisodeDerivation(
                ref.episode_uid,
                ref.source_ref.source_order,
                manifest.dataset_uri,
                producer,
                DerivationResult(
                    tuple(
                        DerivedEpisodeSpec(
                            str(j), j, EpisodeViewRef(ref.episode_uid, j, j + 1), {}, {}, {}
                        )
                        for j in range(ref.source_ref.source_order)
                    ),
                    "empty" if ref.source_ref.source_order == 0 else None,
                ),
            )
            for ref in task.episode_refs
        )
        result = GovernanceTaskResult(manifest.dataset_uri, task.task_id, rows, derivations)
        descriptor = files.write((result,), plan_fingerprint="c" * 64, source_fingerprint="d" * 64)
        inputs.append(ReplayRangeTask(task, descriptor))
        expected_rows.extend(rows)
    store = PosixArtifactStore(tmp_path / "shared", scope=StorageScope.CLUSTER_SHARED, create=True)
    request = ReplayRangeRequest(
        manifest,
        tuple(inputs),
        0,
        identity,
        CatalogQueryProfile(schema, ("x",) if visible_output else ()),
        "c" * 64,
        "d" * 64,
        64 * 1024**2,
    )
    return request, files, store, expected_rows


@pytest.mark.parametrize("fault", ["corrupt", "missing", "permission", "capacity"])
def test_range_transfer_preserves_task_ownership_and_global_failures(
    range_case, monkeypatch, fault
):
    from types import SimpleNamespace

    from recipe.govern.checkpoint.result_shards import TaskReplayError
    from recipe.govern.governance.range_replay import ReplayRangeCapacityError
    from recipe.govern.pipeline.ray_range_replay import _stage_checkpoint_range

    request, files, store, _ = range_case
    item = request.tasks[-1]
    path = files.root / item.descriptor.relative_path
    if fault == "corrupt":
        path.write_bytes(b"corrupt committed checkpoint bytes")
        expected = TaskReplayError
    elif fault == "missing":
        path.unlink()
        expected = FileNotFoundError
    else:
        expected = PermissionError if fault == "permission" else ReplayRangeCapacityError

        def fail(self, descriptor):
            raise expected("injected global failure")

        monkeypatch.setattr(ResultShardFiles, "validate", fail)
    with pytest.raises(expected) as raised:
        _stage_checkpoint_range(
            str(files.root.parent), request, SimpleNamespace(build=lambda: store), "attempt"
        )
    if fault == "corrupt":
        assert raised.value.task_id == item.task.task_id
    else:
        assert not isinstance(raised.value, TaskReplayError)


def test_range_outputs_are_complete_verified_artifacts_without_wide_return(range_case, tmp_path):
    import pyarrow.parquet as pq

    request, files, store, rows = range_case
    output = prepare_replay_range(
        request,
        files=files,
        store=store,
        scratch_root=tmp_path / "scratch",
        output_prefix="attempt",
    )
    assert output.input_digest == request.digest
    assert output.task_ids == tuple(item.task.task_id for item in request.tasks)
    assert output.first_order == 0 and output.last_order == 3
    for ref in (output.governance, output.annotations, output.catalog):
        assert store.verify(ref, level=VerificationLevel.CONTENT).valid

    def read(ref, name):
        path = tmp_path / name
        with store.open_reader(ref.location, expected_version=ref.version) as stream:
            path.write_bytes(stream.read())
        return path

    path = read(output.governance, "governance.parquet")
    metadata, actual = read_governance_file(path, storage_format=GovernanceFormat.PARQUET)
    assert metadata == output.metadata and actual == tuple(rows)
    annotations = read_annotation_file(
        read(output.annotations, "annotations.parquet"), storage_format=AnnotationFormat.PARQUET
    )
    assert len(annotations) == 7 and sum(row.empty_reason is not None for row in annotations) == 1
    assert output.annotation_counts.derivation_result_count == 4
    catalog = pq.read_table(read(output.catalog, "catalog.parquet")).to_pylist()
    assert [row["episode_uid"] for row in catalog] == [row.episode_uid for row in rows]
    assert all(row["dataset_ordinal"] == 0 for row in catalog)
    if request.catalog_profile.visible_outputs:
        assert all(
            row["x"] == expected.to_file_dict()["x"]
            for row, expected in zip(catalog, rows, strict=True)
        )
    assert list((tmp_path / "scratch").iterdir()) == []


@pytest.mark.parametrize("failure", ["coverage", "file_sha", "budget", "context"])
def test_range_rejects_invalid_inputs_before_artifact_commit(range_case, tmp_path, failure):
    request, files, store, _ = range_case
    if failure == "coverage":
        first = request.tasks[0]
        refs = list(first.task.episode_refs)
        refs[0] = replace(refs[0], source_ref=replace(refs[0].source_ref, source_order=9))
        bad = replace(first, task=replace(first.task, episode_refs=tuple(refs)))
        request = replace(request, tasks=(bad, request.tasks[1]))
    elif failure == "file_sha":
        path = files.root / request.tasks[0].descriptor.relative_path
        data = bytearray(path.read_bytes())
        data[20] ^= 1
        path.write_bytes(data)
    elif failure == "budget":
        request = replace(request, budget_bytes=1)
    else:
        request = replace(
            request, identity=replace(request.identity, source_dataset_fingerprint="e" * 64)
        )
    with pytest.raises(DataInvariantError):
        prepare_replay_range(
            request,
            files=files,
            store=store,
            scratch_root=tmp_path / "scratch",
            output_prefix="attempt",
        )
    assert not list((tmp_path / "shared").rglob("*.parquet"))


def _render_parts(request, files, store, tmp_path):
    requests = tuple(replace(request, tasks=(item,)) for item in request.tasks)
    outputs = tuple(
        prepare_replay_range(
            part,
            files=files,
            store=store,
            scratch_root=tmp_path / "scratch",
            output_prefix=f"parts/{index}",
        )
        for index, part in enumerate(requests)
    )
    return tuple(ReplayRangeSeal.from_request(part) for part in requests), outputs


def test_worker_assembly_preserves_all_three_artifact_bytes(range_case, tmp_path):
    request, files, store, _ = range_case
    baseline = prepare_replay_range(
        request,
        files=files,
        store=store,
        scratch_root=tmp_path / "scratch",
        output_prefix="baseline",
    )
    seals, parts = _render_parts(request, files, store, tmp_path)
    combined = assemble_replay_ranges(
        request.manifest,
        seals,
        parts,
        store=store,
        scratch_root=tmp_path / "scratch",
        output_prefix="assembled",
        budget_bytes=request.budget_bytes,
    )
    assert combined.metadata == baseline.metadata
    assert combined.annotation_counts == baseline.annotation_counts
    for field in ("governance", "annotations", "catalog"):
        actual = getattr(combined, field)
        assert actual.identity == getattr(baseline, field).identity
        assert store.verify(actual, level=VerificationLevel.CONTENT).valid
    assert list((tmp_path / "scratch").iterdir()) == []


@pytest.mark.parametrize("failure", ["stale", "sha", "missing", "budget"])
def test_worker_assembly_rejects_incomplete_or_changed_ranges(range_case, tmp_path, failure):
    request, files, store, _ = range_case
    seals, parts = _render_parts(request, files, store, tmp_path)
    budget = request.budget_bytes
    if failure == "stale":
        parts = (replace(parts[0], input_digest="f" * 64), parts[1])
    elif failure == "sha":
        store.remove(parts[0].governance, reason="test corrupt range")
        path = tmp_path / "wrong.parquet"
        path.write_bytes(b"different")
        from recipe.common.storage._io import compute_file_identity

        store.commit_file(
            path, parts[0].governance.location, compute_file_identity(path), kind="replay_range"
        )
    elif failure == "missing":
        parts = parts[:1]
    else:
        budget = 1
    # Object version changes and byte changes are both invalid inputs.
    from recipe.common.storage.errors import StoragePreconditionFailedError

    with pytest.raises((DataInvariantError, StoragePreconditionFailedError)):
        assemble_replay_ranges(
            request.manifest,
            seals,
            parts,
            store=store,
            scratch_root=tmp_path / "scratch",
            output_prefix="assembled",
            budget_bytes=budget,
        )
    assert not (tmp_path / "shared/assembled").exists()


def test_worker_assembly_enforces_cross_range_uid_and_episode_key_uniqueness(range_case, tmp_path):
    request, files, store, _ = range_case
    second = request.tasks[1]
    (result,) = tuple(files.iter_results(second.descriptor, task_id=second.task.task_id))
    first_key = request.tasks[0].task.episode_refs[0].source_ref.episode_key
    ref = EpisodeRef.from_source(
        replace(second.task.episode_refs[0].source_ref, episode_key=first_key)
    )
    task = EpisodeRefTask.from_refs((ref, second.task.episode_refs[1]))
    rows = (
        replace(result.rows[0], episode_uid=ref.episode_uid, source_ref=ref.source_ref),
        result.rows[1],
    )
    changed = GovernanceTaskResult(request.manifest.dataset_uri, task.task_id, rows)
    descriptor = files.write(
        (changed,),
        plan_fingerprint=request.plan_fingerprint,
        source_fingerprint=request.source_fingerprint,
    )
    request = replace(request, tasks=(request.tasks[0], ReplayRangeTask(task, descriptor)))
    seals, parts = _render_parts(request, files, store, tmp_path)
    with pytest.raises(DataInvariantError, match="UID or EpisodeKey"):
        assemble_replay_ranges(
            request.manifest,
            seals,
            parts,
            store=store,
            scratch_root=tmp_path / "scratch",
            output_prefix="assembled",
            budget_bytes=request.budget_bytes,
        )


def test_native_assembly_readback_distinguishes_zero_sign(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source, output = tmp_path / "source.parquet", tmp_path / "output.parquet"
    pq.write_table(pa.table({"value": [-0.0, 1.0]}), source)
    pq.write_table(pa.table({"value": [0.0, 1.0]}), output)
    with pytest.raises(DataInvariantError, match="float bits"):
        _verify_concatenation(output, [source], pq.read_schema(source), budget_bytes=64 * 1024**2)


def test_assembly_sorts_annotation_parent_indices_independently_of_source_order(
    range_case, tmp_path
):
    request, files, store, _ = range_case
    changed = []
    for item in request.tasks:
        (result,) = tuple(files.iter_results(item.descriptor, task_id=item.task.task_id))
        result = replace(
            result,
            derivations=tuple(
                replace(derivation, parent_episode_index=10 - derivation.parent_episode_index)
                for derivation in result.derivations
            ),
        )
        descriptor = files.write(
            (result,),
            plan_fingerprint=request.plan_fingerprint,
            source_fingerprint=request.source_fingerprint,
        )
        changed.append(replace(item, descriptor=descriptor))
    request = replace(request, tasks=tuple(changed))
    whole = prepare_replay_range(
        request,
        files=files,
        store=store,
        scratch_root=tmp_path / "whole",
        output_prefix="whole",
    )
    seals, parts = _render_parts(request, files, store, tmp_path)
    assembled = assemble_replay_ranges(
        request.manifest,
        seals,
        parts,
        store=store,
        scratch_root=tmp_path / "assembly",
        output_prefix="assembled",
        budget_bytes=request.budget_bytes,
    )
    assert assembled.annotations.identity == whole.annotations.identity


def test_catalog_range_readback_rejects_changed_signed_zero(range_case, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    request, files, store, _ = range_case
    if not request.catalog_profile.outputs:
        pytest.skip("requires the FLOAT64 fixture")
    original = pq.ParquetWriter

    class Writer:
        def __init__(self, *args, **kwargs):
            self.writer = original(*args, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.writer.close()

        def close(self):
            self.writer.close()

        def write_table(self, table, **kwargs):
            if "dataset_ordinal" in table.column_names:
                index = table.schema.get_field_index("x")
                table = table.set_column(
                    index,
                    table.schema.field(index),
                    pa.array(
                        [
                            abs(value) if value == 0.0 else value
                            for value in table.column("x").to_pylist()
                        ],
                        type=pa.float64(),
                    ),
                )
            self.writer.write_table(table, **kwargs)

    monkeypatch.setattr(pq, "ParquetWriter", Writer)
    with pytest.raises(DataInvariantError, match="Catalog readback"):
        prepare_replay_range(
            request,
            files=files,
            store=store,
            scratch_root=tmp_path / "scratch",
            output_prefix="corrupt-catalog",
        )
    assert not list((tmp_path / "shared").rglob("*.parquet"))


def test_assembly_checks_accumulated_row_group_memory(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "source.parquet"
    pq.write_table(pa.table({"value": ["x" * 100_000] * 100}), source)
    with pytest.raises(DataInvariantError, match="budget"):
        _merge_parquets(
            tmp_path / "output.parquet",
            [source],
            pq.read_schema(source),
            budget_bytes=32 * 1024**2,
            row_group_size=65536,
            use_dictionary=True,
        )


def test_prepared_publication_preserves_files_jsonl_and_catalog_generations(range_case, tmp_path):
    from recipe.common.storage import (
        CatalogStorageProfile,
        DatasetRoute,
        OutputKind,
        OutputRouter,
        PublicationMode,
        PublicationStorageProfile,
        StorageProfile,
        StoreProfile,
        StoreSet,
    )
    from recipe.govern.governance.catalog import CatalogCollection, CatalogDataset
    from recipe.govern.governance.catalog.projection import CatalogProjector
    from recipe.govern.governance.catalog.publication import CatalogPublisher
    from recipe.govern.governance.range_publication import (
        prepare_replay_catalog,
        publish_replay_dataset,
    )

    request, files, store, expected_rows = range_case
    seals, parts = _render_parts(request, files, store, tmp_path)
    value = assemble_replay_ranges(
        request.manifest,
        seals,
        parts,
        store=store,
        scratch_root=tmp_path / "assembly",
        output_prefix="assembled",
        budget_bytes=request.budget_bytes,
    )
    profile = StorageProfile(
        stores={
            "shared": StoreProfile(
                provider="posix", root_uri=store.root_uri, scope=StorageScope.CLUSTER_SHARED
            )
        },
        publication=PublicationStorageProfile(mode=PublicationMode.UNIFIED, store="shared"),
        datasets=(DatasetRoute(source_root_uri=request.manifest.dataset_uri),),
        catalog=CatalogStorageProfile(tmp_path / "catalog-local", 1024**3),
    )
    stores = StoreSet({"shared": store}, profile=profile)
    router = OutputRouter(stores)
    manifest = request.manifest
    gov, annotation = publish_replay_dataset(
        value,
        source_store=store,
        governance_target=router.resolve_dataset(OutputKind.GOVERNANCE, manifest.dataset_uri),
        annotation_target=router.resolve_dataset(OutputKind.ANNOTATION, manifest.dataset_uri),
        scratch_root=tmp_path / "publish",
        annotation_formats=("parquet", "jsonl"),
        governance_rows=1000,
        governance_bytes=1024**3,
    )
    assert gov.row_count == 4 and gov.artifact_ref.identity == value.governance.identity
    assert annotation.counts == value.annotation_counts
    assert annotation.jsonl_status == "published" and annotation.jsonl_ref is not None
    from urllib.parse import unquote, urlsplit

    assert read_annotation_file(
        unquote(urlsplit(annotation.jsonl_ref.location.uri).path),
        storage_format=AnnotationFormat.JSONL,
    ) == read_annotation_file(
        tmp_path / "publish/annotations.parquet", storage_format=AnnotationFormat.PARQUET
    )
    collection = CatalogCollection.create(
        root_uri=manifest.dataset_uri,
        datasets=(
            CatalogDataset.from_manifest(
                manifest,
                collection_root_uri=manifest.dataset_uri,
                source_dataset_fingerprint=request.identity.source_dataset_fingerprint,
            ),
        ),
    )
    expected = CatalogProjector(
        tmp_path / "reference",
        query_profile=request.catalog_profile,
        collection=collection,
        shard_row_limit=3,
        row_group_size=2,
    ).project_collection({manifest.dataset_uri: expected_rows}, run_id=request.identity.run_id)
    prepared = prepare_replay_catalog(
        (value,),
        profile=request.catalog_profile,
        store=store,
        scratch_root=tmp_path / "native",
        output_prefix="catalog-staging",
        shard_row_limit=3,
        row_group_size=2,
        budget_bytes=request.budget_bytes,
    )
    assert [shard.row_count for shard in prepared.projection.shards] == [3, 1]
    assert [shard.sha256 for shard in expected.shards] == [
        shard.sha256 for shard in prepared.projection.shards
    ]
    projection = prepared.retain(store, tmp_path / "retained")
    result = CatalogPublisher(stores, router=router).publish(projection, collection=collection)
    assert result.row_count == 4 and result.manifest_ref.sha256
    assert (tmp_path / "catalog-local").is_dir()
    with pytest.raises(DataInvariantError, match="sharded"):
        publish_replay_dataset(
            value,
            source_store=store,
            governance_target=router.resolve_dataset(OutputKind.GOVERNANCE, manifest.dataset_uri),
            annotation_target=router.resolve_dataset(OutputKind.ANNOTATION, manifest.dataset_uri),
            scratch_root=tmp_path / "rejected",
            annotation_formats=("parquet",),
            governance_rows=3,
            governance_bytes=1024**3,
        )


def test_annotation_disabled_range_and_assembly_create_no_annotation_artifacts(
    range_case, tmp_path, monkeypatch
):
    request, original_files, store, _ = range_case
    files = ResultShardFiles(tmp_path / "no-annotation-checkpoint", run_id=request.identity.run_id)
    inputs = []
    for item in request.tasks:
        (result,) = original_files.iter_results(item.descriptor, task_id=item.task.task_id)
        descriptor = files.write(
            (replace(result, derivations=()),),
            plan_fingerprint=request.plan_fingerprint,
            source_fingerprint=request.source_fingerprint,
        )
        inputs.append(ReplayRangeTask(item.task, descriptor))
    request = replace(request, tasks=tuple(inputs), annotation_enabled=False)

    def reject_placeholder(*args, **kwargs):
        raise AssertionError("Annotation-disabled replay created an Annotation spool")

    monkeypatch.setattr(
        "recipe.govern.governance.range_replay.AnnotationRowSpool", reject_placeholder
    )
    monkeypatch.setattr(
        "recipe.govern.governance.range_assembly.AnnotationRowSpool", reject_placeholder
    )
    seals, parts = _render_parts(request, files, store, tmp_path)
    assert all(part.annotations is None for part in parts)
    combined = assemble_replay_ranges(
        request.manifest,
        seals,
        parts,
        store=store,
        scratch_root=tmp_path / "assembly",
        output_prefix="no-annotation",
        budget_bytes=request.budget_bytes,
    )
    assert combined.annotations is None
    assert combined.annotation_counts.annotation_row_count == 0
    assert not list((tmp_path / "shared").rglob("*annotations*"))
