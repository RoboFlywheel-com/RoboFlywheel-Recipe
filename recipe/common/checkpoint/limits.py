"""Environment-independent checkpoint batching and capacity defaults."""

DEFAULT_LMDB_MAP_SIZE = 1 << 36
LMDB_MAX_KEY_BYTES = 511
DEFAULT_LOOKUP_MAX_RECORDS = 10_000
DEFAULT_LOOKUP_MAX_RESPONSE_BYTES = 64 << 20
DEFAULT_COMMIT_MAX_RECORDS = 10_000
DEFAULT_COMMIT_MAX_BYTES = 16 << 20


def lmdb_key_bytes(episode_uid: str) -> bytes:
    if not isinstance(episode_uid, str) or not episode_uid:
        raise ValueError("episode_uid must be a non-empty string")
    key = episode_uid.encode("utf-8")
    if len(key) > LMDB_MAX_KEY_BYTES:
        raise ValueError(f"episode_uid exceeds LMDB key limit of {LMDB_MAX_KEY_BYTES} bytes")
    return key
