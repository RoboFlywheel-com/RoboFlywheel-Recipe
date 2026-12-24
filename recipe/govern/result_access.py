"""Read committed governance Tasks from retained original SQL inputs."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Generator, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from recipe.common.core.errors import DataInvariantError
from recipe.common.core.models import DatasetManifest
from recipe.common.core.tasks import EpisodeRefTask
from recipe.common.storage import StoreSet
from recipe.govern.governance.finalization import GovernanceRowSpool
from recipe.govern.governance.schema import GovernanceFormat, GovernanceRow
from recipe.govern.result_retention import load_retained_results, release_retained_results


@dataclass(frozen=True, slots=True)
class CommittedGovernanceTask:
    run_id: str
    task: EpisodeRefTask
    commit_digest: str
    input_files: tuple[Path, ...]
    input_identities: tuple[str | None, ...] = ()

    @property
    def task_id(self) -> str:
        return self.task.task_id

    @property
    def dataset_uri(self) -> str:
        return self.task.episode_refs[0].source_ref.dataset_uri


def _connect(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"required retained governance SQL is missing: {path}")
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _input_identity(path: Path) -> str | None:
    with closing(_connect(path)) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='publication_input_identity'"
            ).fetchone()
            is None
        ):
            return None
        row = connection.execute(
            "SELECT token FROM publication_input_identity WHERE id=1"
        ).fetchone()
        return None if row is None else f"{version}:{row[0]}"


class GovernanceResultSource:
    """A backend-independent consumer facade; no ODPS dependency or row copies."""

    def __init__(self, run_directory: str | Path, *, consumer_id: str) -> None:
        self.directory = Path(run_directory)
        metadata = load_retained_results(self.directory)
        if metadata is None:
            raise FileNotFoundError(self.directory / "retained-results.json")
        if metadata["consumer_id"] != consumer_id:
            raise DataInvariantError("retained result consumer differs")
        self.metadata = metadata
        self.consumer_id = consumer_id
        self.run_id = str(metadata["run_id"])
        self.sql_root = Path(metadata["sql_root"])
        self._readers = 0
        self._reader_lock = threading.Lock()
        self._plan_source: Any = None

    @contextmanager
    def _reading(self, *, allow_released: bool = False) -> Iterator[None]:
        import fcntl

        lock = (self.directory / ".retained-results.lock").open("a+b")
        registered = False
        try:
            with self._reader_lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise DataInvariantError("governance input release is in progress") from error
                current = load_retained_results(self.directory)
                if current is None or {**current, "released": False} != {
                    **self.metadata,
                    "released": False,
                }:
                    raise DataInvariantError("retained result descriptor identity differs")
                self.metadata = current
                if self.released and not allow_released:
                    raise DataInvariantError("retained governance inputs were already released")
                self._readers += 1
                registered = True
            yield
        finally:
            with self._reader_lock:
                if registered:
                    self._readers -= 1
                fcntl.flock(lock, fcntl.LOCK_UN)
                lock.close()

    def _plan(self) -> Any:
        from recipe.govern.checkpoint.run import (
            compute_task_source_fingerprint,
            load_run_checkpoint,
        )
        from recipe.govern.pipeline.task_plan_store import TaskPlanStore

        if self._plan_source is None:
            if self.metadata["plan_root"] is None:
                raise DataInvariantError("retained governance input has no frozen plan")
            source = TaskPlanStore(Path(self.metadata["plan_root"])).open_source(
                validate_records=False
            )
            record = load_run_checkpoint(Path(self.metadata["checkpoint_root"]), run_id=self.run_id)
            fingerprint = (
                source.collection.plan_fingerprint
                if self.metadata["shared_datasets"]
                else compute_task_source_fingerprint(source)
            )
            if record is None or record.source_fingerprint != fingerprint:
                raise DataInvariantError("retained frozen source differs from Run checkpoint")
            self._plan_source = source
        return self._plan_source

    @property
    def released(self) -> bool:
        return bool(self.metadata["released"])

    @property
    def datasets(self) -> tuple[DatasetManifest, ...]:
        return tuple(self._plan().manifests)

    def dataset_published(self, dataset_uri: str) -> bool:
        if self.released:
            return self.finalized
        manifest = next((m for m in self.datasets if m.dataset_uri == dataset_uri), None)
        if manifest is None:
            raise DataInvariantError("Dataset is outside the retained Run")
        return self._published(dataset_uri, manifest.dataset_id)

    def task_groups(self) -> Iterator[tuple[str, str]]:
        source = self._plan()
        for manifest in source.manifests:
            for task in source.iter_dataset_tasks(manifest):
                yield task.task_id, manifest.dataset_id

    def task_ids(self) -> Iterator[str]:
        source = self._plan()
        for manifest in source.manifests:
            for task in source.iter_dataset_tasks(manifest):
                yield task.task_id

    @property
    def finalized(self) -> bool:
        from recipe.govern.checkpoint.run import load_run_checkpoint

        record = load_run_checkpoint(Path(self.metadata["checkpoint_root"]), run_id=self.run_id)
        return record is not None and record.status == "finalized"

    @property
    def identity(self) -> str:
        import hashlib

        from recipe.govern.checkpoint.run import load_run_checkpoint

        record = load_run_checkpoint(Path(self.metadata["checkpoint_root"]), run_id=self.run_id)
        if record is None:
            raise FileNotFoundError("retained Run checkpoint is missing")
        self._plan()
        return hashlib.sha256(
            json.dumps(
                {
                    "run_id": self.run_id,
                    "plan": record.plan_fingerprint,
                    "source": record.source_fingerprint,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def _sql_directory(self, dataset_id: str | None = None) -> Path:
        root = self.sql_root
        if self.metadata["shared_datasets"]:
            if dataset_id is None:
                raise DataInvariantError("shared governance SQL requires a Dataset identity")
            root = root / "datasets" / dataset_id
        return root / f".governance-finalize.{self.run_id}"

    def _published(self, dataset_uri: str, dataset_id: str | None = None) -> bool:
        index = self._sql_directory(dataset_id) / "segments/index.sqlite3"
        if not index.exists():
            if self.finalized:
                raise FileNotFoundError(f"required retained publication index is missing: {index}")
            return False
        with closing(_connect(index)) as connection:
            published = (
                connection.execute(
                    "SELECT 1 FROM published_datasets WHERE dataset_uri=?", (dataset_uri,)
                ).fetchone()
                is not None
            )
        if not published and self.finalized:
            raise DataInvariantError("finalized retained Dataset has no publication fact")
        return published

    def _files(
        self, task: EpisodeRefTask, proof: Mapping[str, Any] | None, dataset_id: str | None
    ) -> tuple[Path, ...]:
        sql_root = self._sql_directory(dataset_id)
        if proof is not None and proof.get("schema_version") == "sqlite-publication-inputs/v2":
            files = proof.get("files")
            if not isinstance(files, dict):
                raise DataInvariantError("invalid committed SQL binding")
            paths = []
            for name, identity in files.items():
                if not name.startswith("governance/"):
                    continue
                relative = Path(name.removeprefix("governance/"))
                if relative.is_absolute() or len(relative.parts) != 1:
                    raise DataInvariantError("invalid committed governance SQL path")
                path = sql_root / "segments" / relative
                if _input_identity(path) != identity:
                    raise DataInvariantError(f"retained SQL instance differs: {path}")
                if path.name != "index.sqlite3":
                    paths.append(path)
            if paths:
                return tuple(sorted(set(paths)))
        # Postprocessing binds its own original input. Final rows become readable
        # only after their existing Dataset publication fact commits.
        uri = task.episode_refs[0].source_ref.dataset_uri
        if not self._published(uri, dataset_id):
            return ()
        paths = []
        for path in sorted((sql_root / "segments").glob("*.sqlite3")):
            if path.name == "index.sqlite3":
                continue
            with closing(_connect(path)) as connection:
                if connection.execute(
                    "SELECT 1 FROM dataset_row_context WHERE dataset_uri=?", (uri,)
                ).fetchone():
                    paths.append(path)
        return tuple(paths)

    def iter_ready_tasks(self) -> Generator[CommittedGovernanceTask, None, None]:
        """Enumerate original committed coverage; notifications are not authority."""
        with self._reading(allow_released=True):
            if not self.released:
                yield from self._iter_ready_tasks()

    def _iter_ready_tasks(self) -> Iterator[CommittedGovernanceTask]:
        import lmdb

        from recipe.common.checkpoint._paths import checkpoint_database_path
        from recipe.govern.checkpoint.dataset_bindings import (
            DatasetCheckpointBinding,
            FrozenTaskVerifier,
        )
        from recipe.govern.checkpoint.result_shards import ResultShardDescriptor
        from recipe.govern.checkpoint.run import load_run_checkpoint

        if self._plan().collection.task_count == 0:
            return
        record = load_run_checkpoint(Path(self.metadata["checkpoint_root"]), run_id=self.run_id)
        if record is None:
            raise DataInvariantError("retained Run checkpoint is missing")
        database = checkpoint_database_path(
            Path(self.metadata["checkpoint_root"]), run_id=self.run_id
        )
        if not database.is_file():
            raise FileNotFoundError(database)
        environment = lmdb.open(
            str(database), subdir=False, readonly=True, create=False, lock=True, max_dbs=3
        )
        try:
            commits = environment.open_db(b"task_commits", create=False)
            shards = environment.open_db(b"result_shards", create=False)
            if record.status == "finalized":
                with environment.begin() as transaction:
                    if (
                        transaction.stat(db=commits)["entries"]
                        != self._plan().collection.task_count
                    ):
                        raise DataInvariantError("finalized retained Task commit coverage differs")
            if self.metadata["shared_datasets"]:
                bindings = environment.open_db(b"dataset_bindings", create=False)
                verifier = FrozenTaskVerifier()
                after_key: bytes | None = None
                while True:
                    with (
                        environment.begin() as transaction,
                        transaction.cursor(db=commits) as cursor,
                    ):
                        found = cursor.first() if after_key is None else cursor.set_range(after_key)
                        if found and after_key is not None and cursor.key() == after_key:
                            found = cursor.next()
                        if not found:
                            break
                        key, encoded = cursor.item()
                        raw = json.loads(encoded)
                        binding_raw = transaction.get(raw["dataset_id"].encode(), db=bindings)
                        if binding_raw is None:
                            raise DataInvariantError("retained Task has no Dataset binding")
                        shard_raw = transaction.get(raw["shard_id"].encode(), db=shards)
                        if shard_raw is None:
                            raise DataInvariantError("retained Task shard descriptor is missing")
                    # SDK latency must not hold an LMDB reader transaction open.
                    # Commits sorting before this key are visited on the next scan.
                    after_key = key
                    binding = DatasetCheckpointBinding.from_dict(json.loads(binding_raw))
                    if raw.get("binding_digest") != binding.digest:
                        raise DataInvariantError("retained Task Dataset binding differs")
                    descriptor = ResultShardDescriptor.from_dict(json.loads(shard_raw))
                    if (
                        descriptor.run_id != self.run_id
                        or descriptor.shard_id != raw["shard_id"]
                        or descriptor.plan_fingerprint != binding.plan_fingerprint
                        or descriptor.source_fingerprint != binding.source_fingerprint
                        or len(descriptor.coverage) != 1
                        or descriptor.coverage[0].dataset_id != binding.dataset_id
                        or binding.dataset_id != raw["dataset_id"]
                        or Path(binding.frozen_plan_root) != Path(self.metadata["plan_root"])
                        or binding.frozen_plan_fingerprint
                        != self._plan().collection.plan_fingerprint
                    ):
                        raise DataInvariantError("retained Task shard Dataset identity differs")
                    task_identity = next(
                        (t for t in descriptor.tasks if t.task_id == key.decode()), None
                    )
                    if task_identity is None or task_identity.digest != raw["digest"]:
                        raise DataInvariantError("retained Task commit digest differs")
                    task = verifier.load_task(
                        binding, key.decode(), raw["task_binding"], task_identity.episode_count
                    )
                    if task.task_id != key.decode():
                        raise DataInvariantError("retained Task differs from frozen plan")
                    candidate = self._ready(task, raw)
                    if candidate is not None:
                        yield candidate
            else:
                source = self._plan()
                for manifest in source.manifests:
                    for task in source.iter_dataset_tasks(manifest):
                        with environment.begin() as transaction:
                            encoded = transaction.get(task.task_id.encode(), db=commits)
                            if encoded is None:
                                if record.status == "finalized":
                                    raise DataInvariantError(
                                        f"finalized retained Task commit is missing: {task.task_id}"
                                    )
                                continue
                            raw = json.loads(encoded)
                            shard_raw = transaction.get(raw["shard_id"].encode(), db=shards)
                        if shard_raw is None:
                            raise DataInvariantError("retained Task shard descriptor is missing")
                        descriptor = ResultShardDescriptor.from_dict(json.loads(shard_raw))
                        task_identity = next(
                            (t for t in descriptor.tasks if t.task_id == task.task_id), None
                        )
                        if (
                            descriptor.run_id != self.run_id
                            or descriptor.shard_id != raw["shard_id"]
                            or descriptor.plan_fingerprint != record.plan_fingerprint
                            or descriptor.source_fingerprint != record.source_fingerprint
                            or task_identity is None
                            or task_identity.digest != raw.get("digest")
                            or task_identity.episode_count != len(task.episode_refs)
                        ):
                            raise DataInvariantError("retained Task shard identity differs")
                        if encoded is not None:
                            candidate = self._ready(task, raw)
                            if candidate is not None:
                                yield candidate
        finally:
            environment.close()

    def _ready(
        self, task: EpisodeRefTask, commit: Mapping[str, Any]
    ) -> CommittedGovernanceTask | None:
        uri = task.episode_refs[0].source_ref.dataset_uri
        files = self._files(task, commit.get("local_inputs"), commit.get("dataset_id"))
        if self.metadata["defer_rows"] and not self._published(uri, commit.get("dataset_id")):
            return None
        if not files:
            if self.finalized:
                raise DataInvariantError("finalized retained Task has no original SQL input")
            return None
        return CommittedGovernanceTask(
            self.run_id,
            task,
            str(commit["digest"]),
            files,
            tuple(_input_identity(path) for path in files),
        )

    def iter_rows(
        self, reference: CommittedGovernanceTask, *, batch_rows: int = 256
    ) -> Generator[GovernanceRow, None, None]:
        """Read exact Task coverage, using independent read-only SQL connections."""
        if type(batch_rows) is not int or batch_rows <= 0:
            raise ValueError("batch_rows must be a positive integer")
        if reference.run_id != self.run_id:
            raise DataInvariantError("governance Task Run differs")
        if len(reference.input_identities) != len(reference.input_files):
            raise DataInvariantError("retained governance Task has no SQL instance binding")
        refs = {item.episode_uid: item.source_ref for item in reference.task.episode_refs}
        seen = set()
        orders = [item.source_order for item in refs.values()]
        with self._reading():
            for path, identity in zip(
                reference.input_files, reference.input_identities, strict=True
            ):
                if _input_identity(path) != identity:
                    raise DataInvariantError("retained governance SQL instance changed after ready")
                after = (min(orders) - 1, "")
                while True:
                    with GovernanceRowSpool(path, read_only=True) as spool:
                        page = tuple(
                            islice(
                                spool.dataset_rows_range(
                                    reference.dataset_uri,
                                    after=after,
                                    end=(max(orders), "\U0010ffff"),
                                ),
                                batch_rows,
                            )
                        )
                    if not page:
                        break
                    after = (page[-1].source_ref.source_order, page[-1].episode_uid)
                    for row in page:
                        if row.episode_uid not in refs:
                            continue
                        if (
                            row.episode_uid in seen
                            or row.identity.run_id != self.run_id
                            or row.source_ref.lineage_dict() != refs[row.episode_uid].lineage_dict()
                        ):
                            raise DataInvariantError("retained governance row identity differs")
                        seen.add(row.episode_uid)
                        yield row
            if seen != set(refs):
                raise DataInvariantError("retained governance Task coverage is incomplete")

    def iter_published_rows(
        self,
        dataset_uri: str,
        stores: StoreSet,
        *,
        scratch_root: Path,
        storage_format: GovernanceFormat = GovernanceFormat.PARQUET,
    ) -> Generator[GovernanceRow, None, None]:
        """Read the verified formal Dataset output, independently of retained SQL."""
        from recipe.govern.governance.publisher import GovernancePublisher, GovernancePublishResult
        from recipe.govern.governance.verifier import GovernanceDatasetVerifier
        from recipe.govern.governance.writer import GovernanceWriteResult

        manifest = next((m for m in self.datasets if m.dataset_uri == dataset_uri), None)
        if manifest is None:
            raise DataInvariantError("Dataset is outside the retained Run")
        if not self.dataset_published(dataset_uri):
            raise DataInvariantError("Dataset governance has not been published")
        scratch_root.mkdir(parents=True, exist_ok=True)
        with (
            self._reading(),
            tempfile.TemporaryDirectory(
                dir=scratch_root, prefix="published-readback-"
            ) as directory,
        ):
            root = Path(directory)
            verified = GovernanceDatasetVerifier(stores, scratch_root=root).verify(
                manifest=manifest,
                expected_episode_refs=(
                    ref
                    for task in self._plan().iter_dataset_tasks(manifest)
                    for ref in task.episode_refs
                ),
                run_id=self.run_id,
                storage_format=storage_format,
                retain_local_root=root / "verified",
            )
            publication = GovernancePublishResult(
                store_name=verified.store_name,
                file=GovernanceWriteResult(
                    metadata=verified.metadata,
                    artifact_ref=verified.artifact_ref,
                    output_form=verified.output_form,
                    part_artifact_refs=verified.part_artifact_refs,
                    local_data_paths=verified.local_data_paths,
                ),
            )
            yield from GovernancePublisher(stores, scratch_root=root).stream_published_rows(
                publication,
                storage_format=storage_format,
            )

    def release(self) -> None:
        """Release this consumer after finalization and all its readers have closed."""
        import fcntl

        from recipe.govern.checkpoint.result_shards import ResultShardCommitStore
        from recipe.govern.checkpoint.run import load_run_checkpoint

        with self._reader_lock, (self.directory / ".retained-results.lock").open("a+b") as lock:
            if self._readers:
                raise DataInvariantError("cannot release governance inputs with active readers")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise DataInvariantError(
                    "cannot release governance inputs with active readers"
                ) from error
            current = load_retained_results(self.directory)
            if current is None or {**current, "released": False} != {
                **self.metadata,
                "released": False,
            }:
                raise DataInvariantError("retained result descriptor identity differs")
            # Validate the frozen identity before changing the durable pin. The plan
            # remains available for completed-consumer reuse after SQL is reclaimed.
            self._plan()
            value = release_retained_results(self.directory, consumer_id=self.consumer_id)
            self.metadata = {**self.metadata, "released": True}
            record = load_run_checkpoint(Path(value["checkpoint_root"]), run_id=self.run_id)
            assert record is not None
            with ResultShardCommitStore(
                Path(value["checkpoint_root"]),
                run_id=self.run_id,
                plan_fingerprint=record.plan_fingerprint,
                source_fingerprint=record.source_fingerprint,
                map_size=value["map_size"],
                shared_datasets=value["shared_datasets"],
            ) as store:
                store.reclaim_finalized()
            directories = (
                tuple(self._sql_directory(manifest.dataset_id) for manifest in self.datasets)
                if value["shared_datasets"]
                else (self._sql_directory(),)
            )
            for directory in directories:
                if directory.exists():
                    shutil.rmtree(directory)
