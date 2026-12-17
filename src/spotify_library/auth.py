"""Spotify OAuth2 configuration and Spotipy client factory."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .exceptions import AuthenticationError, DependencyError

READ_ONLY_SCOPES: tuple[str, ...] = (
    "user-read-private",
    "user-library-read",
    "user-follow-read",
    "playlist-read-private",
    "playlist-read-collaborative",
)

FULL_LIBRARY_SCOPES: tuple[str, ...] = (
    "user-read-private",
    "user-library-read",
    "user-library-modify",
    "user-follow-read",
    "user-follow-modify",
    "playlist-read-private",
    "playlist-read-collaborative",
    "playlist-modify-public",
    "playlist-modify-private",
)

DEFAULT_REDIRECT_URI = "http://127.0.0.1:8888/callback"
DEFAULT_CACHE_PATH = ".spotify_cache"


def load_env_file(env_path: str | Path = ".env", *, override: bool = False) -> bool:
    """Load key=value pairs from a ``.env`` file into ``os.environ``.

    Uses ``python-dotenv`` when available and falls back to a minimal built-in
    parser so configuration loading never fails in slim environments.
    """
    path = Path(env_path)
    if not path.is_file():
        return False

    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        return bool(load_dotenv(dotenv_path=path, override=override))
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if override or key not in os.environ:
            os.environ[key] = value
    return True


@dataclass(slots=True)
class SpotifyAuthConfig:
    """Configuration for Spotify OAuth2 via Spotipy."""

    client_id: str
    client_secret: str
    redirect_uri: str = DEFAULT_REDIRECT_URI
    scopes: tuple[str, ...] = field(default_factory=lambda: FULL_LIBRARY_SCOPES)
    cache_path: str | None = DEFAULT_CACHE_PATH
    open_browser: bool = True
    show_dialog: bool = False
    requests_timeout: int = 15
    # Disabled so Spotipy/urllib3 never silently hangs for hours on long 429 Retry-After
    # headers (e.g. Spotify Development Mode 24h lockouts); QuotaTrackingProxy handles
    # short retries/fail-fast cleanly instead.
    retries: int = 0
    status_retries: int = 0
    backoff_factor: float = 0.5

    @property
    def scope_string(self) -> str:
        return " ".join(self.scopes)

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = ".env",
        read_only: bool = False,
        scopes: tuple[str, ...] | list[str] | None = None,
        cache_path: str | None = None,
        open_browser: bool = True,
        show_dialog: bool = False,
    ) -> SpotifyAuthConfig:
        """Build an auth config from environment variables (and optional ``.env``)."""
        if env_file is not None:
            load_env_file(env_file)

        client_id = os.environ.get("SPOTIPY_CLIENT_ID", "").strip()
        client_secret = os.environ.get("SPOTIPY_CLIENT_SECRET", "").strip()
        redirect_uri = (
            os.environ.get("SPOTIPY_REDIRECT_URI", "").strip() or DEFAULT_REDIRECT_URI
        )
        resolved_cache = (
            cache_path
            if cache_path is not None
            else os.environ.get("SPOTIFY_CACHE_PATH", DEFAULT_CACHE_PATH)
        )

        missing = [
            name
            for name, val in (
                ("SPOTIPY_CLIENT_ID", client_id),
                ("SPOTIPY_CLIENT_SECRET", client_secret),
            )
            if not val
        ]
        if missing:
            raise AuthenticationError(
                f"Missing required Spotify environment variable(s): {', '.join(missing)}. "
                "Set them in your environment or copy .env.example to .env."
            )

        if scopes is not None:
            resolved_scopes = tuple(scopes)
        else:
            resolved_scopes = READ_ONLY_SCOPES if read_only else FULL_LIBRARY_SCOPES

        return cls(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            scopes=resolved_scopes,
            cache_path=resolved_cache,
            open_browser=open_browser,
            show_dialog=show_dialog,
        )


def create_spotipy_client(config: SpotifyAuthConfig) -> Any:
    """Create and return an authenticated ``spotipy.Spotify`` client."""
    try:
        import spotipy  # type: ignore[import-not-found]
        from spotipy.oauth2 import SpotifyOAuth  # type: ignore[import-not-found]
    except ImportError as exc:
        if getattr(exc, "name", None) == "spotipy":
            raise DependencyError(
                "spotipy is required to connect to the Spotify API. "
                "Install it with: pip install spotipy"
            ) from exc
        raise

    auth_manager = SpotifyOAuth(
        client_id=config.client_id,
        client_secret=config.client_secret,
        redirect_uri=config.redirect_uri,
        scope=config.scope_string,
        cache_path=config.cache_path,
        open_browser=config.open_browser,
        show_dialog=config.show_dialog,
    )

    # When Spotipy retries are disabled (our default), pass a plain requests.Session()
    # so Spotipy does NOT mount its urllib3 Retry adapter with status_forcelist=(429, ...).
    # Otherwise urllib3 intercepts HTTP 429 even at status_retries=0, strips the
    # Retry-After header and Spotify's JSON error reason (e.g. QUOTA_EXCEEDED), and
    # raises a generic "too many 429 error responses" MaxRetryError.
    session_arg: Any = True
    if config.retries == 0 and config.status_retries == 0:
        try:
            import requests  # type: ignore[import-not-found]

            session_arg = requests.Session()
        except ImportError:
            session_arg = True

    return spotipy.Spotify(
        auth_manager=auth_manager,
        requests_session=session_arg,
        requests_timeout=config.requests_timeout,
        retries=config.retries,
        status_retries=config.status_retries,
        backoff_factor=config.backoff_factor,
    )
