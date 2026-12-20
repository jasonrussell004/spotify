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


def _repo_root() -> Path | None:
    """Return the source repository root when running directly from a checkout (e.g. via PYTHONPATH)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() or (candidate / ".env.example").is_file():
        return candidate
    return None


def _resolve_env_path(env_path: str | Path) -> Path:
    """Resolve ``env_path``, falling back to ``<repo_root>/.env`` for the default relative ``.env``."""
    path = Path(env_path).expanduser()
    if path.is_file():
        return path
    if str(env_path) == ".env":
        root = _repo_root()
        if root is not None:
            repo_env = root / ".env"
            if repo_env.is_file():
                return repo_env
    return path


def _resolve_default_cache_path() -> str:
    """Resolve the OAuth token cache path with repo-root fallback when invoked outside the repo."""
    env_cache = os.environ.get("SPOTIFY_CACHE_PATH", "").strip()
    if env_cache:
        return str(Path(env_cache).expanduser())
    cwd_cache = Path(DEFAULT_CACHE_PATH)
    if cwd_cache.is_file():
        return DEFAULT_CACHE_PATH
    root = _repo_root()
    if root is not None:
        repo_cache = root / DEFAULT_CACHE_PATH
        if repo_cache.is_file() or (root / ".env").is_file():
            return str(repo_cache)
    return DEFAULT_CACHE_PATH


def load_env_file(env_path: str | Path = ".env", *, override: bool = False) -> bool:
    """Load key=value pairs from a ``.env`` file into ``os.environ``.

    Uses ``python-dotenv`` when available and falls back to a minimal built-in
    parser so configuration loading never fails in slim environments.
    """
    path = _resolve_env_path(env_path)
    if not path.is_file():
        return False

    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        return bool(load_dotenv(dotenv_path=path, override=override))
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith(("export ", "export\t")) and len(line) > 7:
            line = line[6:].lstrip()
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = raw_value.strip()
        if not key:
            continue
        if value and value[0] in ("'", '"'):
            quote = value[0]
            if quote == '"':
                chars: list[str] = []
                idx = 1
                end = -1
                while idx < len(value):
                    ch = value[idx]
                    if ch == "\\" and idx + 1 < len(value):
                        nxt = value[idx + 1]
                        if nxt in ('"', "\\"):
                            chars.append(nxt)
                            idx += 2
                            continue
                    if ch == '"':
                        end = idx
                        break
                    chars.append(ch)
                    idx += 1
                if end != -1:
                    trailing = value[end + 1 :].strip()
                    if not trailing or trailing.startswith("#"):
                        value = "".join(chars)
            else:
                end = value.find(quote, 1)
                if end != -1:
                    trailing = value[end + 1 :].strip()
                    if not trailing or trailing.startswith("#"):
                        value = value[1:end]
        elif value.startswith("#") and raw_value[:1].isspace():
            value = ""
        else:
            # Strip unquoted inline comments preceded by whitespace (e.g. KEY=val # note)
            for idx, ch in enumerate(value):
                if ch == "#" and idx > 0 and value[idx - 1].isspace():
                    value = value[:idx].rstrip()
                    break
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
            str(Path(str(cache_path).strip()).expanduser())
            if cache_path is not None and str(cache_path).strip()
            else _resolve_default_cache_path()
        )
        env_open_browser = os.environ.get("SPOTIFY_OPEN_BROWSER", "").strip().lower()
        resolved_open_browser = (
            False
            if (not open_browser or env_open_browser in ("0", "false", "no", "off"))
            else True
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
            open_browser=resolved_open_browser,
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
