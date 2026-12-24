"""Read-only, commit-pinned ModelScope Dataset repository source."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import replace
from http.client import HTTPMessage
from types import TracebackType
from typing import IO, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from recipe.common.storage.config import StoreProfile
from recipe.common.storage.errors import (
    ArtifactConflictError,
    InvalidStorageLocationError,
    RetryableStorageError,
    StorageConfigurationError,
    StorageNotFoundError,
    StoragePermissionError,
)
from recipe.common.storage.models import (
    ByteRange,
    ObjectStat,
    StorageBackend,
    StorageLocation,
    StorageRole,
    StorageScope,
    canonicalize_uri,
    validate_relative_key,
)
from recipe.common.storage.transfer import TransferBudget

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PAGE_SIZE = 100


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        request: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> None:
        return None


_OPENER = build_opener(_NoRedirect)


class _SourceReader:
    def __init__(
        self,
        response: BinaryIO,
        permit: AbstractContextManager[None],
        budget: TransferBudget,
    ) -> None:
        self._response: BinaryIO | None = response
        self._permit = permit
        self._budget = budget
        self.status = getattr(response, "status", None)

    def read(self, size: int = -1) -> bytes:
        if self._response is None:
            raise ValueError("ModelScope source reader is closed")
        payload = self._response.read(size)
        self._budget.record_downloaded_bytes(len(payload))
        return payload

    def close(self) -> None:
        if self._response is not None:
            response, self._response = self._response, None
            try:
                response.close()
            finally:
                self._permit.__exit__(None, None, None)

    def __enter__(self) -> _SourceReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def validate_modelscope_profile(profile: StoreProfile) -> None:
    root = profile.root_uri
    if root is None or canonicalize_uri(root, backend=StorageBackend.OBJECT) != root:
        raise StorageConfigurationError("ModelScope source requires a canonical root_uri")
    parts = urlsplit(root)
    if (
        parts.scheme != "modelscope"
        or parts.netloc != "datasets"
        or len(parts.path.strip("/").split("/")) != 2
    ):
        raise StorageConfigurationError(
            "ModelScope source root must be modelscope://datasets/<namespace>/<repo>"
        )
    if profile.scope not in {None, StorageScope.SERVICE_SHARED}:
        raise StorageConfigurationError("ModelScope source requires service_shared scope")
    if set(profile.options) - {"endpoint", "revision", "commit"}:
        raise StorageConfigurationError("unsupported ModelScope source option")
    endpoint = profile.options.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint:
        raise StorageConfigurationError("ModelScope source requires options.endpoint")
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.path.rstrip("/")
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise StorageConfigurationError("ModelScope endpoint must be an HTTPS origin")
    revision = profile.options.get("revision", "HEAD")
    if (
        not isinstance(revision, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", revision) is None
        or ".." in revision
        or revision.endswith("/")
    ):
        raise StorageConfigurationError("ModelScope revision must be a non-empty Git reference")
    commit = profile.options.get("commit")
    if commit is not None and (not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None):
        raise StorageConfigurationError("ModelScope frozen commit must be a 40-character hex SHA")
    if profile.credential_profile is None and (profile.auth_strategy or "none") != "none":
        raise StorageConfigurationError("ModelScope non-anonymous auth requires credential_profile")
    if profile.credential_profile is not None and (profile.auth_strategy or "token") != "token":
        raise StorageConfigurationError("ModelScope credential_profile requires token auth")


def resolve_modelscope_commit(profile: StoreProfile, credentials: Mapping[str, str]) -> str:
    """Resolve a mutable selector once, before the profile reaches any Worker."""

    frozen = profile.options.get("commit")
    if isinstance(frozen, str):
        return frozen
    root = profile.root_uri
    endpoint = profile.options["endpoint"]
    assert root is not None and isinstance(endpoint, str)
    revision = profile.options.get("revision", "HEAD")
    assert isinstance(revision, str)
    if _COMMIT.fullmatch(revision):
        return revision
    repo = root.removeprefix("modelscope://datasets/")
    remote = f"{endpoint.rstrip('/')}/datasets/{repo}.git"
    environment = dict(os.environ)
    token = credentials.get("token")
    if token is not None and any(character in token for character in "\r\n;"):
        raise StorageConfigurationError("ModelScope token contains invalid HTTP header characters")
    if token:
        environment.update(
            {
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.extraHeader",
                "GIT_CONFIG_VALUE_0": f"Authorization: Bearer {token}",
            }
        )
    try:
        patterns = (
            ["HEAD"]
            if revision == "HEAD"
            else [
                f"refs/heads/{revision}",
                f"refs/tags/{revision}",
                f"refs/tags/{revision}^{{}}",
            ]
        )
        result = subprocess.run(
            ["git", "ls-remote", "--symref", remote, *patterns],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            env=environment,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "").lower()
        if any(marker in detail for marker in ("401", "403", "authentication failed")):
            raise StoragePermissionError(f"ModelScope revision access denied for {root}") from error
        if any(marker in detail for marker in ("404", "repository not found")):
            raise StorageNotFoundError(f"ModelScope repository does not exist: {root}") from error
        raise RetryableStorageError(f"cannot resolve ModelScope revision for {root}") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RetryableStorageError(f"cannot resolve ModelScope revision for {root}") from error
    refs: dict[str, str] = {}
    for line in result.stdout.splitlines():
        columns = line.split("\t", 1)
        if len(columns) == 2 and _COMMIT.fullmatch(columns[0]):
            refs[columns[1]] = columns[0]
    candidates = (
        ("HEAD", f"refs/heads/{revision}", f"refs/tags/{revision}^{{}}", f"refs/tags/{revision}")
        if revision == "HEAD"
        else (f"refs/heads/{revision}", f"refs/tags/{revision}^{{}}", f"refs/tags/{revision}")
    )
    for name in candidates:
        if name in refs:
            return refs[name]
    raise StorageNotFoundError(f"ModelScope revision {revision!r} does not exist for {root}")


def freeze_modelscope_profile(
    profile: StoreProfile, credentials: Mapping[str, str]
) -> StoreProfile:
    commit = resolve_modelscope_commit(profile, credentials)
    return replace(profile, options={**profile.options, "commit": commit})


def restore_modelscope_profile(current: StoreProfile, frozen: StoreProfile) -> StoreProfile:
    validate_modelscope_profile(current)
    validate_modelscope_profile(frozen)
    commit = frozen.options.get("commit")
    if not isinstance(commit, str):
        raise StorageConfigurationError("Run recovery has no frozen ModelScope commit")
    if replace(
        current, options={key: value for key, value in current.options.items() if key != "commit"}
    ) != replace(
        frozen, options={key: value for key, value in frozen.options.items() if key != "commit"}
    ) or (current.options.get("commit") is not None and current.options["commit"] != commit):
        raise StorageConfigurationError("ModelScope source settings changed during Run recovery")
    return replace(current, options={**current.options, "commit": commit})


class ModelScopeDatasetSource:
    """Bounded tree lookup and exact-file reads under one immutable repo commit."""

    backend = StorageBackend.OBJECT
    scope = StorageScope.SERVICE_SHARED

    def __init__(
        self, profile: StoreProfile, credentials: Mapping[str, str], budget: TransferBudget
    ) -> None:
        validate_modelscope_profile(profile)
        assert profile.root_uri is not None
        self.root_uri = profile.root_uri
        self.endpoint = str(profile.options["endpoint"]).rstrip("/")
        self.commit = resolve_modelscope_commit(profile, credentials)
        self._token = credentials.get("token")
        self._budget = budget
        self._repo = self.root_uri.removeprefix("modelscope://datasets/")
        self._tree_reads_ok = False

    def parse_location(self, uri: str, *, role: StorageRole) -> StorageLocation:
        if canonicalize_uri(uri, backend=self.backend) != uri or not uri.startswith(
            self.root_uri + "/"
        ):
            raise InvalidStorageLocationError(f"URI is outside ModelScope source: {uri}")
        return StorageLocation(uri, self.backend, self.scope, role)

    @property
    def transfer_budget(self) -> TransferBudget:
        return self._budget

    def _relative(self, location: StorageLocation) -> str:
        if location.backend is not self.backend or location.scope is not self.scope:
            raise InvalidStorageLocationError(
                "ModelScope source location has incompatible backend or scope"
            )
        self.parse_location(location.uri, role=location.role)
        return validate_relative_key(location.uri.removeprefix(self.root_uri + "/"))

    def _tree_page(self, root: str, page: int) -> tuple[list[dict[str, object]], int | None]:
        query: dict[str, str | int] = {
            "Revision": self.commit,
            "Recursive": "False",
            "PageNumber": page,
            "PageSize": _PAGE_SIZE,
        }
        if root:
            query["Root"] = root
        params = urlencode(query)
        for attempt in range(4):
            try:
                payload = self._request(f"/api/v1/datasets/{self._repo}/repo/tree?{params}")
                self._tree_reads_ok = True
                break
            except StoragePermissionError as error:
                if not self._tree_reads_ok:
                    raise
                if attempt == 3:
                    raise RetryableStorageError(
                        "ModelScope tree page kept denying an already authorized source"
                    ) from error
                self._budget.record_retry()
                time.sleep(min(2**attempt, 4))
            except StorageNotFoundError as error:
                if not root:
                    raise ArtifactConflictError(
                        "ModelScope repository or frozen commit is unavailable"
                    ) from error
                self._tree_page("", 1)
                return [], 0
        else:
            raise RuntimeError("unreachable ModelScope tree retry state")
        try:
            document = json.loads(payload)
            data = document.get("Data", document.get("data", document))
            files = data if isinstance(data, list) else data.get("Files", data.get("files"))
            if not isinstance(files, list) or any(not isinstance(item, dict) for item in files):
                raise ValueError("invalid Files")
            total = (
                data.get("TotalCount", data.get("totalCount")) if isinstance(data, dict) else None
            )
            if not isinstance(total, int) or isinstance(total, bool) or total < 0:
                total = None
            return files, total
        except (ValueError, AttributeError, TypeError) as error:
            raise ArtifactConflictError(
                "ModelScope tree API returned an invalid response"
            ) from error

    def _iter_tree(self, root: str) -> Iterator[dict[str, object]]:
        # A short page can be a transient truncated response; only an enumeration
        # covering TotalCount distinct paths proves a file is absent. Incomplete
        # walks are retried, then surfaced as retryable rather than not-found.
        for attempt in range(3):
            entries: list[dict[str, object]] = []
            total: int | None = None
            page = 1
            while True:
                files, page_total = self._tree_page(root, page)
                if page_total is not None:
                    total = page_total
                entries.extend(files)
                if len(files) < _PAGE_SIZE:
                    break
                page += 1
            paths = {
                entry.get("Path") or entry.get("path") or entry.get("Name") for entry in entries
            }
            if total is None or len(paths) >= total:
                yield from entries
                return
            self._budget.record_retry()
            time.sleep(min(2**attempt, 4))
        raise RetryableStorageError(
            f"ModelScope tree enumeration kept truncating below TotalCount for {root or '/'}"
        )

    def stat(self, location: StorageLocation) -> ObjectStat:
        relative = self._relative(location)
        parent = relative.rpartition("/")[0]
        for entry in self._iter_tree(parent):
            path = entry.get("Path") or entry.get("path") or entry.get("Name")
            if path != relative:
                continue
            if entry.get("Type", entry.get("type")) == "tree":
                continue
            size = entry.get("Size", entry.get("size"))
            if isinstance(size, str) and size.isdecimal():
                size = int(size)
            sha = entry.get("Sha256", entry.get("sha256"))
            if (
                not isinstance(size, int)
                or size < 0
                or (
                    sha is not None
                    and (not isinstance(sha, str) or _SHA256.fullmatch(sha.lower()) is None)
                )
            ):
                raise ArtifactConflictError(f"invalid ModelScope file identity: {relative}")
            return ObjectStat(
                location,
                size,
                f"{self.commit}:{relative}",
                sha256=sha.lower() if isinstance(sha, str) else None,
            )
        raise StorageNotFoundError(
            f"ModelScope file does not exist at frozen commit: {location.uri}"
        )

    def open_reader(
        self,
        location: StorageLocation,
        *,
        byte_range: ByteRange | None = None,
        expected_version: str | None = None,
    ) -> BinaryIO:
        relative = self._relative(location)
        version = f"{self.commit}:{relative}"
        if expected_version is not None and expected_version != version:
            raise ArtifactConflictError(f"ModelScope source version changed: {location.uri}")
        params = urlencode({"Revision": self.commit, "FilePath": relative})
        headers = (
            {"Range": f"bytes={byte_range.start}-{byte_range.end - 1}"} if byte_range else None
        )
        try:
            response = self._open(f"/api/v1/datasets/{self._repo}/repo?{params}", headers=headers)
        except StorageNotFoundError as error:
            raise ArtifactConflictError(
                f"ModelScope file vanished from frozen commit: {location.uri}"
            ) from error
        if byte_range is not None and response.status != 206:
            response.close()
            raise ArtifactConflictError(f"ModelScope ignored byte range: {location.uri}")
        return response  # type: ignore[return-value]

    def list_child_prefixes(self, prefix: str = "") -> tuple[str, ...]:
        if prefix:
            validate_relative_key(prefix)
        prefixes: set[str] = set()
        for entry in self._iter_tree(prefix):
            path = entry.get("Path") or entry.get("path") or entry.get("Name")
            if not isinstance(path, str) or not path.startswith(prefix + "/" if prefix else ""):
                raise ArtifactConflictError("ModelScope tree entry escaped requested prefix")
            suffix = path[len(prefix) + 1 :] if prefix else path
            if "/" in suffix:
                prefixes.add(f"{prefix}/{suffix.split('/', 1)[0]}".lstrip("/"))
            elif entry.get("Type", entry.get("type")) in {"tree", "directory", "dir"}:
                prefixes.add(path)
        return tuple(sorted(prefixes))

    def _request(self, path: str, *, headers: Mapping[str, str] | None = None) -> bytes:
        with self._open(path, headers=headers) as reader:
            return reader.read()

    def _open(self, path: str, *, headers: Mapping[str, str] | None = None) -> _SourceReader:
        for attempt in range(3):
            try:
                return self._open_once(path, headers=headers)
            except RetryableStorageError:
                if attempt == 2:
                    raise
                self._budget.record_retry()
                time.sleep(0.2 * (2**attempt))
        raise RuntimeError("unreachable ModelScope retry state")

    def _open_once(self, path: str, *, headers: Mapping[str, str] | None = None) -> _SourceReader:
        url = self.endpoint + path
        request_headers = dict(headers or {})
        if self._token:
            request_headers["Authorization"] = f"Bearer {self._token}"
            request_headers["Cookie"] = f"m_session_id={self._token}"
        for _ in range(4):
            permit = self._budget.request()
            permit.__enter__()
            try:
                response = _OPENER.open(Request(url, headers=request_headers), timeout=60)
                return _SourceReader(response, permit, self._budget)
            except HTTPError as error:
                permit.__exit__(None, None, None)
                if error.code in {301, 302, 303, 307, 308}:
                    target = urljoin(url, error.headers.get("Location", ""))
                    parsed = urlsplit(target)
                    if (
                        parsed.scheme != "https"
                        or not parsed.hostname
                        or parsed.username
                        or parsed.password
                    ):
                        raise ArtifactConflictError(
                            "ModelScope download redirect is unsafe"
                        ) from error
                    if parsed.netloc != urlsplit(url).netloc:
                        request_headers.pop("Authorization", None)
                        request_headers.pop("Cookie", None)
                    url = target
                    continue
                self._budget.record_response_status(error.code)
                if error.code in {401, 403}:
                    raise StoragePermissionError(
                        f"ModelScope rejected source access: HTTP {error.code}"
                    ) from error
                if error.code == 404:
                    raise StorageNotFoundError(
                        f"ModelScope object or revision does not exist: {path.split('?', 1)[0]}"
                    ) from error
                if error.code in {408, 429, 500, 502, 503, 504}:
                    raise RetryableStorageError(
                        f"ModelScope request failed: HTTP {error.code}"
                    ) from error
                raise ArtifactConflictError(
                    f"ModelScope request failed: HTTP {error.code}"
                ) from error
            except (TimeoutError, URLError) as error:
                permit.__exit__(None, None, None)
                raise RetryableStorageError("ModelScope request failed") from error
            except BaseException:
                permit.__exit__(None, None, None)
                raise
        raise ArtifactConflictError("ModelScope download redirected too many times")

    def close(self, *, wait: bool = True) -> None:
        del wait


def build_modelscope_source(
    profile: StoreProfile, credentials: Mapping[str, str], budget: TransferBudget
) -> ModelScopeDatasetSource:
    token = credentials.get("token")
    if profile.credential_profile is not None and not token:
        raise StorageConfigurationError("ModelScope token credential profile requires token")
    if token is not None and any(character in token for character in "\r\n;"):
        raise StorageConfigurationError("ModelScope token contains invalid HTTP header characters")
    return ModelScopeDatasetSource(profile, credentials, budget)
