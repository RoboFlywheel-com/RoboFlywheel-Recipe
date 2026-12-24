"""Built-in storage provider implementations.

Provider-specific SDK and filesystem behavior lives in this package. Core storage
contracts, profiles, and registries remain provider-neutral in ``recipe.common.storage``.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from recipe.common.storage.providers.aliyun_oss import AliyunOss2Transport, OssArtifactStore
    from recipe.common.storage.providers.posix import PosixArtifactStore

__all__ = ["AliyunOss2Transport", "OssArtifactStore", "PosixArtifactStore"]


def __getattr__(name: str) -> object:
    if name in {"AliyunOss2Transport", "OssArtifactStore"}:
        from recipe.common.storage.providers import aliyun_oss

        return getattr(aliyun_oss, name)
    if name == "PosixArtifactStore":
        from recipe.common.storage.providers.posix import PosixArtifactStore

        return PosixArtifactStore
    raise AttributeError(name)
