"""Utility functions for Spotify IDs, URIs, chunking, and formatting."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, TypeVar
from urllib.parse import urlparse

from .exceptions import InvalidSpotifyIDError

T = TypeVar("T")

_SPOTIFY_ID_RE = re.compile(r"^[A-Za-z0-9]{22}$")
_RELAXED_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_VALID_ENTITY_TYPES = frozenset(
    {"track", "album", "artist", "playlist", "show", "episode", "audiobook", "user"}
)


def parse_spotify_ref(
    ref: Any,
    expected_type: str | None = None,
) -> tuple[str | None, str]:
    """Extract ``(entity_type, spotify_id)`` from an ID, URI, URL, or model object.

    Accepted inputs:
    - Model objects with ``.uri`` or ``.id`` attributes (e.g. ``Track``, ``SavedTrack``)
    - Spotify URIs: ``spotify:track:<id>`` (also handles legacy ``spotify:user:<u>:playlist:<id>``)
    - Spotify URLs: ``https://open.spotify.com/track/<id>?si=...``
    - Raw Spotify IDs: ``4cOdK2wGLETKBW3PvgPWqT``
    """
    if ref is None:
        raise InvalidSpotifyIDError("Spotify reference cannot be None.")

    # Support model dataclasses directly.
    if not isinstance(ref, str):
        uri_attr = getattr(ref, "uri", None)
        id_attr = getattr(ref, "id", None)
        if isinstance(uri_attr, str) and uri_attr.strip():
            ref = uri_attr
        elif isinstance(id_attr, str) and id_attr.strip():
            ref = id_attr
        else:
            raise InvalidSpotifyIDError(
                f"Expected a Spotify ID, URI, URL, or model object; got {type(ref).__name__}."
            )

    raw = ref.strip()
    if not raw:
        raise InvalidSpotifyIDError("Spotify reference cannot be empty.")

    entity_type: str | None = None
    spotify_id: str | None = None

    if raw.startswith("spotify:"):
        parts = raw.split(":")
        # Handle spotify:local:...
        if len(parts) >= 2 and parts[1] == "local":
            raise InvalidSpotifyIDError(f"Local Spotify URI is not an API ID: {raw!r}")
        # Handle legacy spotify:user:<user_id>:playlist:<playlist_id>
        if len(parts) == 5 and parts[1] == "user" and parts[3] == "playlist":
            entity_type, spotify_id = "playlist", parts[4]
        elif len(parts) == 3 and parts[1] in _VALID_ENTITY_TYPES:
            entity_type, spotify_id = parts[1], parts[2]
        else:
            raise InvalidSpotifyIDError(f"Invalid Spotify URI: {raw!r}")
    elif raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        if "spotify.com" not in (parsed.netloc or "").lower():
            raise InvalidSpotifyIDError(f"Not a Spotify URL: {raw!r}")
        segments = [seg for seg in parsed.path.split("/") if seg]
        # Strip optional locale prefix such as /intl-en/track/<id>
        if segments and segments[0].startswith("intl-"):
            segments = segments[1:]
        # Strip optional /embed/ prefix
        if segments and segments[0] == "embed":
            segments = segments[1:]
        # Handle /user/<user>/playlist/<id>
        if len(segments) >= 4 and segments[0] == "user" and segments[2] == "playlist":
            entity_type, spotify_id = "playlist", segments[3]
        elif len(segments) >= 2 and segments[0] in _VALID_ENTITY_TYPES:
            entity_type, spotify_id = segments[0], segments[1]
        else:
            raise InvalidSpotifyIDError(f"Could not parse Spotify URL path: {raw!r}")
    else:
        spotify_id = raw
        if not _RELAXED_ID_RE.match(spotify_id):
            raise InvalidSpotifyIDError(f"Invalid Spotify ID: {raw!r}")

    if not spotify_id or not _RELAXED_ID_RE.match(spotify_id):
        raise InvalidSpotifyIDError(f"Invalid Spotify ID extracted from {raw!r}")

    if expected_type and entity_type and entity_type != expected_type:
        raise InvalidSpotifyIDError(
            f"Expected Spotify {expected_type!r} reference, got {entity_type!r}: {raw!r}"
        )

    return entity_type or expected_type, spotify_id


def normalize_id(ref: Any, expected_type: str | None = None) -> str:
    """Return the bare Spotify ID for any supported reference."""
    _, spotify_id = parse_spotify_ref(ref, expected_type=expected_type)
    return spotify_id


def normalize_uri(ref: Any, default_type: str) -> str:
    """Return a canonical ``spotify:<type>:<id>`` URI for any supported reference."""
    if isinstance(ref, str) and ref.strip().startswith("spotify:local:"):
        return ref.strip()
    entity_type, spotify_id = parse_spotify_ref(ref)
    resolved_type = entity_type or default_type
    return f"spotify:{resolved_type}:{spotify_id}"


def normalize_ids(
    refs: Iterable[Any],
    expected_type: str | None = None,
    *,
    deduplicate: bool = True,
) -> list[str]:
    """Normalize an iterable of Spotify references into a list of bare IDs."""
    result: list[str] = []
    seen: set[str] = set()
    for ref in refs:
        item_id = normalize_id(ref, expected_type=expected_type)
        if deduplicate:
            if item_id in seen:
                continue
            seen.add(item_id)
        result.append(item_id)
    return result


def normalize_uris(
    refs: Iterable[Any],
    default_type: str = "track",
    *,
    deduplicate: bool = False,
) -> list[str]:
    """Normalize an iterable of Spotify references into canonical URIs."""
    result: list[str] = []
    seen: set[str] = set()
    for ref in refs:
        uri = normalize_uri(ref, default_type=default_type)
        if deduplicate:
            if uri in seen:
                continue
            seen.add(uri)
        result.append(uri)
    return result


def chunked(items: Sequence[T] | Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield consecutive slices of length up to ``size``."""
    if size <= 0:
        raise ValueError("Chunk size must be a positive integer.")
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def format_duration(duration_ms: int | None) -> str:
    """Format milliseconds into ``M:SS`` or ``H:MM:SS``."""
    if not duration_ms or duration_ms <= 0:
        return "0:00"
    total_seconds = duration_ms // 1000
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def is_standard_spotify_id(value: str) -> bool:
    """Return True if ``value`` matches Spotify's standard 22-char base62 ID."""
    return bool(_SPOTIFY_ID_RE.match(value))


def matches_query(query: str | None, *fields: str | None) -> bool:
    """Case-insensitive substring match against one or more text fields."""
    if not query:
        return True
    needle = query.strip().lower()
    if not needle:
        return True
    return any(needle in (field or "").lower() for field in fields)
