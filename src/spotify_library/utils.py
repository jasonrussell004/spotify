"""Utility functions for Spotify IDs, URIs, chunking, and formatting."""

from __future__ import annotations

import difflib
import os
import re
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlparse

from .exceptions import InvalidSpotifyIDError

T = TypeVar("T")

_SPOTIFY_ID_RE = re.compile(r"^[A-Za-z0-9]{22}$")
_RELAXED_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_VALID_ENTITY_TYPES = frozenset(
    {"track", "album", "artist", "playlist", "show", "episode", "audiobook", "user"}
)

_EDITION_BODY = (
    r"(?:"
    r"(?:\d{4}\s+)?remaster(?:ed)?(?:\s+\d{4})?(?:\s+(?:version|mix|stereo|mono))*"
    r"|(?:\d{4}\s+)?(?:stereo|mono)(?:\s+(?:mix|version|remaster(?:ed)?))*"
    r"|\d{4}\s+mix"
    r"|radio\s+(?:edit|version|mix)"
    r"|extended(?:\s+(?:version|mix|edit|cut))?"
    r"|(?:album|single|original|short|long|full|lp|7\"|12\"|7\s*inch|12\s*inch)\s+(?:version|mix|edit|cut|length)"
    r"|full\s+length"
    r"|edit"
    r"|bonus\s+track"
    r"|deluxe(?:\s+edition)?"
    r"|(?:\d+(?:th|st|nd|rd)\s+)?anniversary(?:\s+(?:edition|remaster(?:ed)?|mix))?"
    r")"
)
_EDITION_SUFFIX_RE = re.compile(
    rf"(?:"
    rf"\s+[-–—]\s+{_EDITION_BODY}\s*$"
    rf"|\s+[-–—]\s+{_EDITION_BODY}(?=\s*[\)\]]\s*$)"
    rf"|\s*\(\s*{_EDITION_BODY}\s*\)\s*$"
    rf"|\s*\[\s*{_EDITION_BODY}\s*\]\s*$"
    rf")",
    re.IGNORECASE,
)

_FEAT_SUFFIX_RE = re.compile(
    r"(?:\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring|with)\s+[^\)\]]+[\)\]]"
    r"|\s+(?:feat\.?|ft\.?|featuring)\s+.+$)",
    re.IGNORECASE,
)

_ROMAN_PART_RE = re.compile(
    r"\b(?:pt\.?|part|vol\.?|volume|act|no\.?|chapter)\s+([ivxlcdm]+|\d+)\b",
    re.IGNORECASE,
)
_ROMAN_MAP = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
    "xi": "11",
    "xii": "12",
}

_HARD_VARIANT_TAGS = (
    "live",
    "acoustic",
    "remix",
    "instrumental",
    "karaoke",
    "demo",
    "acapella",
    "a cappella",
    "unplugged",
    "sped up",
    "slowed",
    "orchestral",
    "commentary",
)
_BRACKET_OR_DASH_SEGMENT_RE = re.compile(r"[\(\[]([^\)\]]+)[\)\]]|\s+[-–—]\s+(.+)$")


def parse_spotify_ref(
    ref: Any,
    expected_type: str | None = None,
    *,
    default_type: str | None = None,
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
        host = (parsed.hostname or "").lower()
        if host != "spotify.com" and not host.endswith(".spotify.com"):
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
        effective_bare_type = expected_type or default_type
        id_re = _USER_ID_RE if effective_bare_type == "user" else _RELAXED_ID_RE
        if not id_re.match(spotify_id):
            raise InvalidSpotifyIDError(f"Invalid Spotify ID: {raw!r}")

    resolved_type = entity_type or expected_type
    validation_type = resolved_type or default_type
    id_re = _USER_ID_RE if validation_type == "user" else _RELAXED_ID_RE
    if not spotify_id or not id_re.match(spotify_id):
        raise InvalidSpotifyIDError(f"Invalid Spotify ID extracted from {raw!r}")

    if expected_type and entity_type and entity_type != expected_type:
        raise InvalidSpotifyIDError(
            f"Expected Spotify {expected_type!r} reference, got {entity_type!r}: {raw!r}"
        )

    return resolved_type, spotify_id


def normalize_id(ref: Any, expected_type: str | None = None) -> str:
    """Return the bare Spotify ID for any supported reference."""
    _, spotify_id = parse_spotify_ref(ref, expected_type=expected_type)
    return spotify_id


def normalize_uri(ref: Any, default_type: str) -> str:
    """Return a canonical ``spotify:<type>:<id>`` URI for any supported reference."""
    if isinstance(ref, str) and ref.strip().startswith("spotify:local:"):
        return ref.strip()
    if not isinstance(ref, str):
        uri_attr = getattr(ref, "uri", None)
        if isinstance(uri_attr, str) and uri_attr.strip().startswith("spotify:local:"):
            return uri_attr.strip()
    entity_type, spotify_id = parse_spotify_ref(ref, default_type=default_type)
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


def normalize_track_name(name: str) -> str:
    """Normalize a track title for comparison (lowercase, uniform punctuation/spaces)."""
    cleaned = (
        (name or "")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .strip()
        .lower()
    )
    return re.sub(r"\s+", " ", cleaned)


def core_track_name(name: str) -> str:
    """Return a normalized track title with harmless edition/remaster and feat. suffixes stripped."""
    current = normalize_track_name(name)
    while True:
        stripped = _EDITION_SUFFIX_RE.sub("", current).strip()
        stripped = _FEAT_SUFFIX_RE.sub("", stripped).strip()
        if not stripped or stripped == current:
            break
        current = stripped
    return current


def _extract_numeric_tokens(core_name: str) -> tuple[str, ...]:
    """Extract normalized numeric / part-number tokens from a core track title."""
    replaced = _ROMAN_PART_RE.sub(
        lambda m: f" part {_ROMAN_MAP.get(m.group(1).lower(), m.group(1).lower())} ",
        core_name,
    )
    return tuple(re.findall(r"\b\d+\b", replaced))


def extract_variant_tags(name: str) -> frozenset[str]:
    """Extract musical variant tags (live, acoustic, remix, etc.) from title suffixes/parentheticals."""
    normalized = normalize_track_name(name)
    segments: list[str] = []
    for match in _BRACKET_OR_DASH_SEGMENT_RE.finditer(normalized):
        seg = match.group(1) or match.group(2) or ""
        if seg:
            segments.append(seg)
    combined_suffix = " ".join(segments)
    found: set[str] = set()
    for tag in _HARD_VARIANT_TAGS:
        pattern = r"\b" + re.escape(tag) + r"\b"
        if re.search(pattern, combined_suffix):
            found.add(tag)
        elif tag not in ("live", "demo") and re.search(pattern, normalized):
            found.add(tag)
    return frozenset(found)


def track_name_similarity(name_a: str, name_b: str) -> float:
    """Compute similarity in ``[0.0, 1.0]`` between two track titles.

    Returns ``0.0`` when:
    - One title carries a distinct recording variant tag (such as ``(Live)``,
      ``(Acoustic)``, ``(Remix)``, ``(Instrumental)``) that the other does not.
    - Core titles contain differing numbers or part numbers (e.g. ``Pt. 1`` vs
      ``Pt. 2``, ``Track 1`` vs ``Track 2``).
    """
    if extract_variant_tags(name_a) != extract_variant_tags(name_b):
        return 0.0
    norm_a = normalize_track_name(name_a)
    norm_b = normalize_track_name(name_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    core_a = core_track_name(name_a)
    core_b = core_track_name(name_b)
    if _extract_numeric_tokens(core_a) != _extract_numeric_tokens(core_b):
        return 0.0
    if core_a and core_b and core_a == core_b:
        return 0.95
    raw_ratio = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
    core_ratio = difflib.SequenceMatcher(None, core_a, core_b).ratio()
    return max(raw_ratio, core_ratio)


def atomic_write_text(
    path: str | Path,
    content: str,
    *,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write ``content`` to ``path`` using a same-directory temp file, fsync, and os.replace.

    Cleans up the temporary file even on ``KeyboardInterrupt`` or ``SystemExit``
    so an interrupted write can never truncate or corrupt an existing file.
    """
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    fd_closed = False
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            fd_closed = True
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if not fd_closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target
