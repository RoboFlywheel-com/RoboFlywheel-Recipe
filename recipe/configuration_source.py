"""Read configuration documents from local files or directly accessible HTTP URLs."""

from __future__ import annotations

import math
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from urllib.request import urlopen

from recipe.common.core.errors import ConfigurationError

DEFAULT_CONFIGURATION_TIMEOUT = 60.0


def configuration_location(location: str | Path) -> str:
    """Return a diagnostic location without URL credentials or signed query parameters."""
    uri = urlsplit(str(location))
    if not uri.scheme or "://" not in str(location):
        return str(location)
    return urlunsplit((uri.scheme, uri.netloc.rsplit("@", 1)[-1], uri.path, "", ""))


def read_configuration_bytes(
    location: str | Path, *, timeout: float = DEFAULT_CONFIGURATION_TIMEOUT
) -> bytes:
    """Read once without credentials or retries; timeout bounds HTTP socket operations."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigurationError("configuration timeout must be finite and positive")
    if "://" not in str(location):
        return Path(location).expanduser().read_bytes()
    uri = urlsplit(str(location))
    if (
        uri.scheme not in {"http", "https"}
        or not uri.hostname
        or uri.username is not None
        or uri.password is not None
        or uri.fragment
    ):
        raise ConfigurationError("configuration requires a local file or HTTP/HTTPS YAML URL")
    try:
        with urlopen(str(location), timeout=timeout) as response:  # noqa: S310
            if response.headers.get_content_type() == "text/html":
                raise ConfigurationError("configuration URL returned HTML; use the raw YAML URL")
            return bytes(response.read())
    except OSError as error:
        raise ConfigurationError(
            f"cannot read configuration URL {configuration_location(location)} "
            f"({type(error).__name__})"
        ) from error


def read_configuration_text(
    location: str | Path, *, timeout: float = DEFAULT_CONFIGURATION_TIMEOUT
) -> tuple[str, Path]:
    """Resolve local paths beside local YAML, and URL-authored relative paths from cwd."""
    base = Path.cwd() if "://" in str(location) else Path(location).expanduser().resolve().parent
    try:
        return read_configuration_bytes(location, timeout=timeout).decode("utf-8"), base
    except UnicodeError as error:
        raise ConfigurationError("configuration document must be UTF-8 YAML") from error
