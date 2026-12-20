"""Offline Spotipy-compatible backend backed by a JSON library backup snapshot."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote_plus, urlsplit

from .exceptions import ResourceNotFoundError, SpotifyLibraryError
from .models import (
    Artist,
    Audiobook,
    Playlist,
    PlaylistItem,
    SavedAlbum,
    SavedEpisode,
    SavedShow,
    SavedTrack,
    Track,
    UserProfile,
)

from .progress import NullProgressReporter, ProgressReporter
from .utils import atomic_write_text

DEFAULT_BACKUP_DIR = "backups"
_COMPLETION_INDEX_VERSION = 1
_MAX_COMPLETION_CACHE_ENTRIES = 8
_FAST_SNIFF_THRESHOLD_BYTES = 65_536
_FAST_SNIFF_BYTES = 8_192


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_snapshot_file(path: Path) -> bool:
    """Return True if ``path`` is a JSON file matching the library snapshot schema.

    For small files (<= 64 KB), validates by parsing JSON. For large backups,
    sniffs the header/tail in constant time instead of deserializing tens of
    megabytes of track data just to identify the latest snapshot.
    """
    if not path.is_file() or path.suffix.lower() != ".json":
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size <= 2:
        return False

    if size <= _FAST_SNIFF_THRESHOLD_BYTES:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        if not isinstance(data, dict):
            return False
        return "user" in data and any(
            key in data for key in ("saved_tracks", "saved_albums", "playlists")
        )

    try:
        with path.open("rb") as fh:
            head_bytes = fh.read(_FAST_SNIFF_BYTES)
            fh.seek(max(0, size - 256))
            tail_bytes = fh.read(256)
    except OSError:
        return False

    head = head_bytes.decode("utf-8", errors="ignore").lstrip()
    tail = tail_bytes.decode("utf-8", errors="ignore").rstrip()
    if not head.startswith("{") or not tail.endswith("}"):
        return False
    has_user = '"user"' in head
    has_marker = any(
        marker in head
        for marker in ('"exported_at"', '"saved_tracks"', '"saved_albums"', '"playlists"')
    )
    return has_user and has_marker


def default_completion_index_path() -> Path:
    """Return the path for the lightweight shell tab-completion index cache."""
    env_path = os.environ.get("SPOTIFY_COMPLETION_CACHE", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".cache" / "spotify-library" / "completion_index.json"


def build_completion_index(snapshot_data: dict[str, Any]) -> dict[str, Any]:
    """Extract only playlist/artist/album names needed for fast shell tab completion."""
    playlists: list[list[Any]] = []
    seen_pl_ids: set[str] = set()
    for pl in snapshot_data.get("playlists") or []:
        if isinstance(pl, dict) and pl.get("name"):
            pl_id = str(pl.get("id") or "")
            if pl_id:
                if pl_id in seen_pl_ids:
                    continue
                seen_pl_ids.add(pl_id)
            total = pl.get("total_tracks")
            if total is None:
                items = pl.get("items")
                total = len(items) if isinstance(items, list) else 0
            playlists.append([str(pl["name"]), int(total or 0)])

    artists_seen: set[str] = set()
    artists: list[str] = []

    def _add_artist(name: Any) -> None:
        if not name:
            return
        s = str(name)
        if s not in artists_seen:
            artists_seen.add(s)
            artists.append(s)

    for art in snapshot_data.get("followed_artists") or []:
        if isinstance(art, dict):
            _add_artist(art.get("name"))
    for st in snapshot_data.get("saved_tracks") or []:
        if isinstance(st, dict):
            for name in (st.get("track") or {}).get("artists") or []:
                _add_artist(name)
    for sa in snapshot_data.get("saved_albums") or []:
        if isinstance(sa, dict):
            for name in (sa.get("album") or {}).get("artists") or []:
                _add_artist(name)

    albums_seen: set[str] = set()
    albums: list[str] = []

    def _add_album(name: Any) -> None:
        if not name:
            return
        s = str(name)
        if s not in albums_seen:
            albums_seen.add(s)
            albums.append(s)

    for sa in snapshot_data.get("saved_albums") or []:
        if isinstance(sa, dict):
            _add_album((sa.get("album") or {}).get("name"))
    for st in snapshot_data.get("saved_tracks") or []:
        if isinstance(st, dict):
            _add_album((st.get("track") or {}).get("album_name"))

    return {
        "playlists": playlists,
        "artists": artists,
        "albums": albums,
    }


def _read_completion_cache_file(cache_path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            isinstance(raw, dict)
            and raw.get("version") == _COMPLETION_INDEX_VERSION
            and isinstance(raw.get("entries"), dict)
        ):
            return raw
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return {"version": _COMPLETION_INDEX_VERSION, "entries": {}}


def write_completion_index(
    snapshot_data: dict[str, Any],
    backup_path: str | Path,
    *,
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build and atomically persist the lightweight completion index for ``backup_path``."""
    resolved = Path(backup_path).expanduser().resolve()
    stat = resolved.stat()
    entry = {
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        **build_completion_index(snapshot_data),
    }

    target = Path(cache_path).expanduser() if cache_path is not None else default_completion_index_path()
    try:
        cache = _read_completion_cache_file(target)
        entries: dict[str, Any] = dict(cache.get("entries") or {})
        key = str(resolved)
        entries.pop(key, None)
        entries[key] = entry
        while len(entries) > _MAX_COMPLETION_CACHE_ENTRIES:
            oldest_key = next(iter(entries))
            entries.pop(oldest_key, None)
        payload = {"version": _COMPLETION_INDEX_VERSION, "entries": entries}

        atomic_write_text(
            target, json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
    except OSError:
        # Best-effort cache; never fail a backup export or completion on unwritable cache dir.
        pass
    return entry


def load_completion_index(
    backup_path: str | Path,
    *,
    cache_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load the cached completion index for ``backup_path``, rebuilding only when stale."""
    try:
        resolved = Path(backup_path).expanduser().resolve()
        stat = resolved.stat()
    except OSError:
        return None

    target = Path(cache_path).expanduser() if cache_path is not None else default_completion_index_path()
    cache = _read_completion_cache_file(target)
    entry = (cache.get("entries") or {}).get(str(resolved))
    if (
        isinstance(entry, dict)
        and entry.get("mtime_ns") == stat.st_mtime_ns
        and entry.get("size") == stat.st_size
        and isinstance(entry.get("playlists"), list)
    ):
        return entry

    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return write_completion_index(data, resolved, cache_path=target)


def _repo_root() -> Path | None:
    """Return the source repository root when running directly from a checkout (e.g. via PYTHONPATH)."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() or (candidate / ".env.example").is_file():
        return candidate
    return None


def find_latest_backup(path_or_dir: str | Path | None = None) -> Path:
    """Locate a JSON backup file or the most recently modified snapshot in a directory.

    Search order when ``path_or_dir`` is omitted:
    1. ``SPOTIFY_BACKUP_PATH`` environment variable (file or directory)
    2. ``SPOTIFY_BACKUP_DIR`` environment variable (directory)
    3. ``./backups`` directory
    4. Current working directory (``./``)
    5. ``<repo_root>/backups`` directory (when invoked outside the repo via ``PYTHONPATH``)
    """
    candidates_to_check: list[Path] = []

    if path_or_dir is not None:
        target = Path(path_or_dir).expanduser()
        if target.is_file():
            return target
        if target.is_dir():
            candidates_to_check.append(target)
        else:
            raise ResourceNotFoundError(
                f"Backup path does not exist: {target}"
            )
    else:
        env_path = os.environ.get("SPOTIFY_BACKUP_PATH", "").strip()
        env_dir = os.environ.get("SPOTIFY_BACKUP_DIR", "").strip()
        if env_path:
            p = Path(env_path).expanduser()
            if p.is_file():
                return p
            if p.is_dir():
                candidates_to_check.append(p)
        if env_dir:
            p = Path(env_dir).expanduser()
            if p.is_dir():
                candidates_to_check.append(p)
        default_dir = Path(DEFAULT_BACKUP_DIR)
        if default_dir.is_dir():
            candidates_to_check.append(default_dir)
        candidates_to_check.append(Path("."))
        root = _repo_root()
        if root is not None:
            repo_backups = root / DEFAULT_BACKUP_DIR
            if repo_backups.is_dir() and repo_backups.resolve() != default_dir.resolve():
                candidates_to_check.append(repo_backups)

    for directory in candidates_to_check:
        json_files = sorted(
            (p for p in directory.glob("*.json") if p.is_file()),
            key=lambda p: (p.stat().st_mtime, p.name),
            reverse=True,
        )
        for candidate in json_files:
            if _is_snapshot_file(candidate):
                return candidate

    searched = ", ".join(str(p) for p in candidates_to_check) or DEFAULT_BACKUP_DIR
    raise ResourceNotFoundError(
        f"No Spotify library JSON backup found in: {searched}. "
        "Create one first with: spotify-lib --online backup export backups/library.json"
    )


# ---------------------------------------------------------------------------
# Lossless snapshot dict -> Spotipy API payload converters
# ---------------------------------------------------------------------------


def _pair_artists(
    names: list[str] | None, ids: list[str] | None
) -> list[dict[str, Any]]:
    artist_names = list(names or [])
    artist_ids = list(ids or [])
    result: list[dict[str, Any]] = []
    for idx, name in enumerate(artist_names):
        entry: dict[str, Any] = {"name": name}
        if idx < len(artist_ids) and artist_ids[idx]:
            entry["id"] = artist_ids[idx]
        result.append(entry)
    return result


def _user_to_api(data: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {
        "id": data.get("id", "offline_user"),
        "display_name": data.get("display_name"),
        "country": data.get("country"),
        "product": data.get("product"),
        "uri": data.get("uri"),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
        "followers": {"total": int(data.get("followers") or 0)},
    }
    if data.get("account_id"):
        res["account_id"] = data["account_id"]
    return res


def _artist_to_api(data: dict[str, Any]) -> dict[str, Any]:
    artist_id = data.get("id", "")
    followers = data.get("followers")
    return {
        "id": artist_id,
        "type": "artist",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:artist:{artist_id}" if artist_id else ""),
        "genres": list(data.get("genres") or []),
        "popularity": data.get("popularity"),
        "followers": {"total": followers} if followers is not None else {},
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }


def _album_to_api(data: dict[str, Any]) -> dict[str, Any]:
    album_id = data.get("id", "")
    res: dict[str, Any] = {
        "id": album_id,
        "type": "album",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:album:{album_id}" if album_id else ""),
        "artists": _pair_artists(data.get("artists"), data.get("artist_ids")),
        "album_type": data.get("album_type"),
        "album_group": data.get("album_group"),
        "release_date": data.get("release_date"),
        "total_tracks": int(data.get("total_tracks") or 0),
        "popularity": data.get("popularity"),
        "label": data.get("label"),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }
    if data.get("upc"):
        res["external_ids"] = {"upc": data["upc"]}
    return res


def _track_to_api(data: dict[str, Any]) -> dict[str, Any]:
    track_id = data.get("id", "")
    album_block: dict[str, Any] = {}
    if data.get("album_id") is not None:
        album_block["id"] = data["album_id"]
    if data.get("album_name") is not None:
        album_block["name"] = data["album_name"]
    if data.get("album_type") is not None:
        album_block["album_type"] = data["album_type"]
    if data.get("album_total_tracks") is not None:
        album_block["total_tracks"] = int(data["album_total_tracks"])
    if data.get("release_date") is not None:
        album_block["release_date"] = data["release_date"]

    result: dict[str, Any] = {
        "id": track_id,
        "type": "track",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:track:{track_id}" if track_id else ""),
        "artists": _pair_artists(data.get("artists"), data.get("artist_ids")),
        "album": album_block,
        "duration_ms": int(data.get("duration_ms") or 0),
        "explicit": bool(data.get("explicit", False)),
        "popularity": data.get("popularity"),
        "track_number": data.get("track_number"),
        "disc_number": data.get("disc_number"),
        "is_local": bool(data.get("is_local", False)),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }
    if data.get("isrc"):
        result["external_ids"] = {"isrc": data["isrc"]}
    if data.get("is_playable") is not None:
        result["is_playable"] = bool(data["is_playable"])
    if data.get("available_markets") is not None:
        result["available_markets"] = list(data["available_markets"])
    if data.get("restriction_reason"):
        result["restrictions"] = {"reason": data["restriction_reason"]}
    return result


def _show_to_api(data: dict[str, Any]) -> dict[str, Any]:
    show_id = data.get("id", "")
    return {
        "id": show_id,
        "type": "show",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:show:{show_id}" if show_id else ""),
        "publisher": data.get("publisher", ""),
        "description": data.get("description", ""),
        "total_episodes": int(data.get("total_episodes") or 0),
        "explicit": bool(data.get("explicit", False)),
        "languages": list(data.get("languages") or []),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }


def _episode_to_api(data: dict[str, Any]) -> dict[str, Any]:
    episode_id = data.get("id", "")
    show_block: dict[str, Any] = {}
    if data.get("show_id") is not None:
        show_block["id"] = data["show_id"]
    if data.get("show_name") is not None:
        show_block["name"] = data["show_name"]
    result: dict[str, Any] = {
        "id": episode_id,
        "type": "episode",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:episode:{episode_id}" if episode_id else ""),
        "show": show_block,
        "release_date": data.get("release_date"),
        "duration_ms": int(data.get("duration_ms") or 0),
        "explicit": bool(data.get("explicit", False)),
        "description": data.get("description", ""),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }
    if data.get("is_playable") is not None:
        result["is_playable"] = bool(data["is_playable"])
    if data.get("restriction_reason"):
        result["restrictions"] = {"reason": data["restriction_reason"]}
    return result


def _audiobook_to_api(data: dict[str, Any]) -> dict[str, Any]:
    book_id = data.get("id", "")
    return {
        "id": book_id,
        "type": "audiobook",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:audiobook:{book_id}" if book_id else ""),
        "authors": [{"name": a} for a in (data.get("authors") or [])],
        "narrators": [{"name": n} for n in (data.get("narrators") or [])],
        "publisher": data.get("publisher", ""),
        "total_chapters": int(data.get("total_chapters") or 0),
        "description": data.get("description", ""),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }


def _playlist_to_api(data: dict[str, Any], total_tracks: int) -> dict[str, Any]:
    pl_id = data.get("id", "")
    return {
        "id": pl_id,
        "type": "playlist",
        "name": data.get("name", ""),
        "uri": data.get("uri") or (f"spotify:playlist:{pl_id}" if pl_id else ""),
        "description": data.get("description") or "",
        "owner": {
            "id": data.get("owner_id"),
            "display_name": data.get("owner_name") or data.get("owner_id"),
        },
        "public": data.get("public"),
        "collaborative": bool(data.get("collaborative", False)),
        "tracks": {"total": total_tracks},
        "snapshot_id": data.get("snapshot_id"),
        "external_urls": {"spotify": data["url"]} if data.get("url") else {},
    }


def _playlist_item_to_api(data: dict[str, Any]) -> dict[str, Any]:
    item_type = data.get("item_type") or ("episode" if data.get("episode") else "track")
    if item_type == "episode" and data.get("episode"):
        raw_obj = _episode_to_api(data["episode"])
    elif data.get("track"):
        raw_obj = _track_to_api(data["track"])
    else:
        raw_obj = {}
    return {
        "added_at": data.get("added_at"),
        "added_by": {"id": data.get("added_by")} if data.get("added_by") else {},
        "is_local": bool(data.get("is_local", False)),
        "track": raw_obj,
    }


# ---------------------------------------------------------------------------
# OfflineSpotipyClient
# ---------------------------------------------------------------------------


class OfflineSpotipyClient:
    """Drop-in Spotipy-compatible client operating purely on a JSON backup file.

    Every read queries the loaded JSON snapshot in memory, and every write
    updates the in-memory state and atomically persists it back to the JSON
    file when ``auto_save=True``.
    """

    def __init__(
        self,
        backup_path: str | Path,
        *,
        auto_save: bool = True,
        progress: ProgressReporter | None = None,
    ) -> None:
        self.backup_path = Path(backup_path).expanduser()
        self.auto_save = auto_save
        self._progress: ProgressReporter = progress or NullProgressReporter()
        if not self.backup_path.is_file():
            raise ResourceNotFoundError(f"Backup file not found: {self.backup_path}")

        try:
            raw = json.loads(self.backup_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SpotifyLibraryError(
                f"Failed to read backup JSON '{self.backup_path}': {exc}"
            ) from exc

        if not isinstance(raw, dict):
            raise SpotifyLibraryError(
                f"Invalid backup JSON format in '{self.backup_path}': expected object."
            )

        self._version: int = int(raw.get("version") or 1)
        self._created_at: str = raw.get("created_at") or _now_iso()
        self._updated_at: str | None = raw.get("updated_at")
        self._user: dict[str, Any] = _user_to_api(raw.get("user") or {})

        # Indexed catalog of all known entities seen anywhere in the backup
        self._catalog_tracks: dict[str, dict[str, Any]] = {}
        self._catalog_albums: dict[str, dict[str, Any]] = {}
        self._catalog_artists: dict[str, dict[str, Any]] = {}
        self._catalog_shows: dict[str, dict[str, Any]] = {}
        self._catalog_episodes: dict[str, dict[str, Any]] = {}
        self._catalog_audiobooks: dict[str, dict[str, Any]] = {}

        raw_tracks = raw.get("saved_tracks") or []
        raw_albums = raw.get("saved_albums") or []
        raw_artists = raw.get("followed_artists") or []
        raw_shows = raw.get("saved_shows") or []
        raw_episodes = raw.get("saved_episodes") or []
        raw_books = raw.get("saved_audiobooks") or []
        raw_playlists = raw.get("playlists") or []

        total_entries = (
            len(raw_tracks)
            + len(raw_albums)
            + len(raw_artists)
            + len(raw_shows)
            + len(raw_episodes)
            + len(raw_books)
            + len(raw_playlists)
        )

        # Saved library collections
        self._saved_tracks: list[dict[str, Any]] = []
        self._saved_albums: list[dict[str, Any]] = []
        self._followed_artists: list[dict[str, Any]] = []
        self._saved_shows: list[dict[str, Any]] = []
        self._saved_episodes: list[dict[str, Any]] = []
        self._saved_audiobooks: list[dict[str, Any]] = []
        self._playlists: dict[str, dict[str, Any]] = {}
        self._playlist_order: list[str] = []
        self._playlist_items: dict[str, list[dict[str, Any]]] = {}
        self._playlist_has_items: dict[str, bool] = {}
        self._playlist_items_unavailable_reason: dict[str, str] = {}

        with self._progress.task(
            f"Loading offline backup ({self.backup_path.name})",
            total=total_entries,
        ) as task:
            for entry in raw_tracks:
                track_api = _track_to_api(entry.get("track") or {})
                self._index_track(track_api)
                self._saved_tracks.append(
                    {"added_at": entry.get("added_at"), "track": track_api}
                )
                task.advance(1)

            for entry in raw_albums:
                album_api = _album_to_api(entry.get("album") or {})
                self._index_album(album_api)
                self._saved_albums.append(
                    {"added_at": entry.get("added_at"), "album": album_api}
                )
                task.advance(1)

            seen_followed_artist_ids: set[str] = set()
            for entry in raw_artists:
                artist_api = _artist_to_api(entry)
                self._index_artist(artist_api)
                aid = artist_api.get("id")
                if aid:
                    if aid in seen_followed_artist_ids:
                        task.advance(1)
                        continue
                    seen_followed_artist_ids.add(aid)
                self._followed_artists.append(artist_api)
                task.advance(1)

            for entry in raw_shows:
                show_api = _show_to_api(entry.get("show") or {})
                self._index_show(show_api)
                self._saved_shows.append(
                    {"added_at": entry.get("added_at"), "show": show_api}
                )
                task.advance(1)

            for entry in raw_episodes:
                ep_api = _episode_to_api(entry.get("episode") or {})
                self._index_episode(ep_api)
                self._saved_episodes.append(
                    {"added_at": entry.get("added_at"), "episode": ep_api}
                )
                task.advance(1)

            for entry in raw_books:
                book_api = _audiobook_to_api(entry)
                if book_api.get("id"):
                    self._catalog_audiobooks[book_api["id"]] = deepcopy(book_api)
                self._saved_audiobooks.append(book_api)
                task.advance(1)

            for pl_raw in raw_playlists:
                if not isinstance(pl_raw, dict):
                    task.advance(1)
                    continue
                pl_id = pl_raw.get("id")
                if not pl_id:
                    task.advance(1)
                    continue
                already_loaded = pl_id in self._playlists
                has_items = "items" in pl_raw and isinstance(pl_raw["items"], list)
                raw_unavail = pl_raw.get("items_unavailable_reason")
                unavail_reason = (
                    str(raw_unavail).strip()
                    if isinstance(raw_unavail, str) and raw_unavail.strip()
                    else None
                )
                if already_loaded:
                    prev_unavailable = pl_id in self._playlist_items_unavailable_reason
                    prev_has_items = self._playlist_has_items.get(pl_id, False)
                    can_supersede = (
                        has_items
                        and not unavail_reason
                        and (not prev_has_items or prev_unavailable)
                    )
                    if not can_supersede:
                        task.advance(1)
                        continue
                api_items: list[dict[str, Any]] = []
                if has_items:
                    for item_raw in pl_raw["items"]:
                        api_item = _playlist_item_to_api(
                            item_raw if isinstance(item_raw, dict) else {}
                        )
                        obj = api_item.get("track") or {}
                        if obj.get("type") == "episode":
                            self._index_episode(obj)
                        elif obj:
                            self._index_track(obj)
                        api_items.append(api_item)
                if unavail_reason and not api_items:
                    total_tracks = int(pl_raw.get("total_tracks") or 0)
                    self._playlist_items_unavailable_reason[pl_id] = unavail_reason
                else:
                    total_tracks = (
                        len(api_items)
                        if has_items
                        else int(pl_raw.get("total_tracks") or 0)
                    )
                    self._playlist_items_unavailable_reason.pop(pl_id, None)
                self._playlists[pl_id] = _playlist_to_api(
                    pl_raw, total_tracks=total_tracks
                )
                self._playlist_items[pl_id] = api_items
                self._playlist_has_items[pl_id] = has_items
                if not already_loaded:
                    self._playlist_order.append(pl_id)
                task.advance(1)

        self._offline_seq = 1
        self._defer_save_depth = 0
        self._pending_save = False

    # --- Indexing helpers ---
    def _index_artist(
        self, artist_api: dict[str, Any], *, overwrite: bool = True
    ) -> None:
        aid = artist_api.get("id")
        if aid and (overwrite or aid not in self._catalog_artists):
            self._catalog_artists[aid] = deepcopy(artist_api)

    def _index_album(
        self, album_api: dict[str, Any], *, overwrite: bool = True
    ) -> None:
        aid = album_api.get("id")
        if aid and (overwrite or aid not in self._catalog_albums):
            self._catalog_albums[aid] = deepcopy(album_api)
        for art in album_api.get("artists") or []:
            if art.get("id") and art["id"] not in self._catalog_artists:
                self._catalog_artists[art["id"]] = {
                    "id": art["id"],
                    "type": "artist",
                    "name": art.get("name", ""),
                    "uri": f"spotify:artist:{art['id']}",
                    "genres": [],
                    "popularity": None,
                    "followers": {},
                    "external_urls": {},
                }

    def _index_track(self, track_api: dict[str, Any], *, overwrite: bool = False) -> None:
        tid = track_api.get("id")
        if tid:
            if overwrite or tid not in self._catalog_tracks:
                self._catalog_tracks[tid] = deepcopy(track_api)
            else:
                existing = self._catalog_tracks[tid]
                src_ext_ids = track_api.get("external_ids")
                if isinstance(src_ext_ids, dict) and src_ext_ids:
                    dst_ext_ids = existing.setdefault("external_ids", {})
                    if isinstance(dst_ext_ids, dict):
                        for k, v in src_ext_ids.items():
                            if v and not dst_ext_ids.get(k):
                                dst_ext_ids[k] = deepcopy(v)
                for field in (
                    "popularity",
                    "is_playable",
                    "available_markets",
                    "restrictions",
                    "track_number",
                    "disc_number",
                ):
                    if existing.get(field) is None and track_api.get(field) is not None:
                        existing[field] = deepcopy(track_api[field])
                if not existing.get("external_urls") and track_api.get("external_urls"):
                    existing["external_urls"] = deepcopy(track_api["external_urls"])
                if not existing.get("artists") and track_api.get("artists"):
                    existing["artists"] = deepcopy(track_api["artists"])
                if not existing.get("duration_ms") and track_api.get("duration_ms"):
                    existing["duration_ms"] = int(track_api["duration_ms"])
                src_alb = track_api.get("album") or {}
                if isinstance(src_alb, dict) and src_alb:
                    dst_alb = existing.setdefault("album", {})
                    if isinstance(dst_alb, dict):
                        for key in (
                            "id",
                            "name",
                            "album_type",
                            "album_group",
                            "release_date",
                            "total_tracks",
                        ):
                            if not dst_alb.get(key) and src_alb.get(key):
                                dst_alb[key] = deepcopy(src_alb[key])

        album = track_api.get("album") or {}
        aid = album.get("id")
        if aid:
            if overwrite or aid not in self._catalog_albums:
                existing_alb = self._catalog_albums.get(aid) or {}
                indexed_album: dict[str, Any] = {
                    "id": aid,
                    "type": "album",
                    "name": album.get("name") or existing_alb.get("name", ""),
                    "uri": f"spotify:album:{aid}",
                    "artists": deepcopy(
                        existing_alb.get("artists") or track_api.get("artists") or []
                    ),
                    "album_type": album.get("album_type") or existing_alb.get("album_type"),
                    "album_group": album.get("album_group") or existing_alb.get("album_group"),
                    "release_date": album.get("release_date")
                    or existing_alb.get("release_date"),
                    "total_tracks": int(
                        album.get("total_tracks")
                        or existing_alb.get("total_tracks")
                        or 0
                    ),
                    "popularity": existing_alb.get("popularity"),
                    "label": existing_alb.get("label"),
                    "external_urls": existing_alb.get("external_urls") or {},
                }
                if existing_alb.get("external_ids"):
                    indexed_album["external_ids"] = deepcopy(existing_alb["external_ids"])
                self._catalog_albums[aid] = indexed_album
            else:
                existing_alb = self._catalog_albums[aid]
                for key in ("name", "album_type", "album_group", "release_date"):
                    if not existing_alb.get(key) and album.get(key):
                        existing_alb[key] = album[key]
                if not existing_alb.get("total_tracks") and album.get("total_tracks"):
                    existing_alb["total_tracks"] = int(album["total_tracks"])
                if not existing_alb.get("artists") and track_api.get("artists"):
                    existing_alb["artists"] = deepcopy(track_api["artists"])
        for art in track_api.get("artists") or []:
            if art.get("id") and art["id"] not in self._catalog_artists:
                self._catalog_artists[art["id"]] = {
                    "id": art["id"],
                    "type": "artist",
                    "name": art.get("name", ""),
                    "uri": f"spotify:artist:{art['id']}",
                    "genres": [],
                    "popularity": None,
                    "followers": {},
                    "external_urls": {},
                }

    def register_track(self, track: Track | dict[str, Any]) -> None:
        """Register full track metadata in the offline catalog before adding by URI.

        Prevents ``_resolve_uri`` from falling back to ``"Track <id>"`` stubs when
        applying externally discovered tracks (e.g. ``--from-review`` upgrades) in
        offline mode.
        """
        raw = track.to_dict() if isinstance(track, Track) else dict(track)
        track_api = _track_to_api(raw)
        if track_api.get("id"):
            self._index_track(track_api, overwrite=True)

    def _index_show(
        self, show_api: dict[str, Any], *, overwrite: bool = True
    ) -> None:
        sid = show_api.get("id")
        if sid and (overwrite or sid not in self._catalog_shows):
            self._catalog_shows[sid] = deepcopy(show_api)

    def _index_episode(self, ep_api: dict[str, Any]) -> None:
        eid = ep_api.get("id")
        if eid:
            if eid not in self._catalog_episodes:
                self._catalog_episodes[eid] = deepcopy(ep_api)
            else:
                existing_ep = self._catalog_episodes[eid]
                for field in ("is_playable", "restrictions", "release_date"):
                    if existing_ep.get(field) is None and ep_api.get(field) is not None:
                        existing_ep[field] = deepcopy(ep_api[field])
                if not existing_ep.get("external_urls") and ep_api.get("external_urls"):
                    existing_ep["external_urls"] = deepcopy(ep_api["external_urls"])
                if not existing_ep.get("description") and ep_api.get("description"):
                    existing_ep["description"] = ep_api["description"]
                if not existing_ep.get("duration_ms") and ep_api.get("duration_ms"):
                    existing_ep["duration_ms"] = int(ep_api["duration_ms"])
                src_show = ep_api.get("show") or {}
                if isinstance(src_show, dict) and src_show:
                    dst_show = existing_ep.setdefault("show", {})
                    if isinstance(dst_show, dict):
                        for key in ("id", "name"):
                            if not dst_show.get(key) and src_show.get(key):
                                dst_show[key] = src_show[key]
        show = ep_api.get("show") or {}
        if show.get("id") and show["id"] not in self._catalog_shows:
            self._catalog_shows[show["id"]] = {
                "id": show["id"],
                "type": "show",
                "name": show.get("name", ""),
                "uri": f"spotify:show:{show['id']}",
                "publisher": "",
                "description": "",
                "total_episodes": 0,
                "explicit": False,
                "languages": [],
                "external_urls": {},
            }

    # --- Persistence ---
    def to_snapshot_dict(self) -> dict[str, Any]:
        """Serialize current in-memory state back to the canonical snapshot schema."""
        playlists_out: list[dict[str, Any]] = []
        for pid in self._playlist_order:
            if pid not in self._playlists:
                continue
            pl_model = Playlist.from_api(self._playlists[pid])
            entry = pl_model.to_dict()
            if self._playlist_has_items.get(pid, True):
                entry["items"] = [
                    PlaylistItem.from_api(raw_item, position=idx).to_dict()
                    for idx, raw_item in enumerate(self._playlist_items.get(pid, []))
                ]
            if pid in self._playlist_items_unavailable_reason:
                entry["items_unavailable_reason"] = (
                    self._playlist_items_unavailable_reason[pid]
                )
            playlists_out.append(entry)

        payload: dict[str, Any] = {
            "version": self._version,
            "created_at": self._created_at,
            "user": UserProfile.from_api(self._user).to_dict(),
            "saved_tracks": [
                SavedTrack.from_api(e).to_dict() for e in self._saved_tracks
            ],
            "saved_albums": [
                SavedAlbum.from_api(e).to_dict() for e in self._saved_albums
            ],
            "followed_artists": [
                Artist.from_api(a).to_dict() for a in self._followed_artists
            ],
            "saved_shows": [SavedShow.from_api(e).to_dict() for e in self._saved_shows],
            "saved_episodes": [
                SavedEpisode.from_api(e).to_dict() for e in self._saved_episodes
            ],
            "saved_audiobooks": [
                Audiobook.from_api(b).to_dict() for b in self._saved_audiobooks
            ],
            "playlists": playlists_out,
        }
        if self._updated_at is not None:
            payload["updated_at"] = self._updated_at
        return payload

    def save(self, output_path: str | Path | None = None, *, indent: int = 2) -> Path:
        """Atomically persist the current offline library state to JSON."""
        target = (
            Path(output_path).expanduser()
            if output_path is not None
            else self.backup_path
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        self._updated_at = _now_iso()
        with self._progress.task(
            f"Saving offline backup ({target.name})", total=2, unit="steps"
        ) as task:
            snapshot_dict = self.to_snapshot_dict()
            serialized = json.dumps(
                snapshot_dict, indent=indent, ensure_ascii=False
            )
            task.advance(1)
            atomic_write_text(target, serialized)
            if output_path is None:
                self._pending_save = False
            write_completion_index(snapshot_dict, target)
            task.advance(1)
        return target

    def _maybe_save(self) -> None:
        if not self.auto_save:
            return
        if self._defer_save_depth > 0:
            self._pending_save = True
            return
        self.save()

    @property
    def is_deferring_saves(self) -> bool:
        """Return True while inside a :meth:`deferred_save` block."""
        return self._defer_save_depth > 0

    @contextmanager
    def deferred_save(self) -> Iterator[OfflineSpotipyClient]:
        """Batch many offline mutations into a single JSON write.

        With ``auto_save=True`` every mutation normally re-serializes and rewrites
        the entire backup file, which is very slow for large backups when applying
        hundreds of edits. Inside this block, saves are deferred and performed
        once on exit (only if something changed). Nested blocks are supported;
        only the outermost block writes. Changes applied before an exception are
        still persisted so the JSON stays consistent with completed edits.
        """
        self._defer_save_depth += 1
        try:
            yield self
        finally:
            self._defer_save_depth -= 1
            if self._defer_save_depth == 0 and self._pending_save:
                if self.auto_save:
                    self.save()
                else:
                    self._pending_save = False

    @staticmethod
    def _paginate(items: list[Any], limit: int, offset: int) -> dict[str, Any]:
        safe_offset = max(0, offset)
        safe_limit = max(0, limit)
        chunk = items[safe_offset : safe_offset + safe_limit]
        has_next = safe_limit > 0 and (safe_offset + len(chunk)) < len(items)
        return {
            "items": deepcopy(chunk),
            "total": len(items),
            "limit": safe_limit,
            "offset": safe_offset,
            "next": "offline://next" if has_next else None,
        }

    # --- User ---
    def current_user(self) -> dict[str, Any]:
        return deepcopy(self._user)

    # --- Tracks ---
    def track(self, track_id: str, market: str | None = None) -> dict[str, Any]:
        if track_id in self._catalog_tracks:
            return deepcopy(self._catalog_tracks[track_id])
        raise ResourceNotFoundError(f"Track {track_id!r} not found in offline backup.")

    def current_user_saved_tracks(
        self, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(self._saved_tracks, limit, offset)

    def current_user_saved_tracks_contains(self, tracks: list[str]) -> list[bool]:
        saved_ids = {e["track"]["id"] for e in self._saved_tracks}
        return [tid in saved_ids for tid in tracks]

    def current_user_saved_tracks_add(self, tracks: list[str]) -> None:
        existing = {e["track"]["id"] for e in self._saved_tracks}
        changed = False
        now = _now_iso()
        for tid in tracks:
            if tid not in existing:
                obj = deepcopy(
                    self._catalog_tracks.get(tid)
                    or {
                        "id": tid,
                        "type": "track",
                        "name": f"Track {tid}",
                        "uri": f"spotify:track:{tid}",
                        "artists": [],
                        "album": {},
                        "duration_ms": 0,
                        "explicit": False,
                        "is_local": False,
                        "external_urls": {},
                    }
                )
                self._index_track(obj)
                self._saved_tracks.insert(0, {"added_at": now, "track": obj})
                existing.add(tid)
                changed = True
        if changed:
            self._maybe_save()

    def current_user_saved_tracks_delete(self, tracks: list[str]) -> None:
        to_remove = set(tracks)
        before = len(self._saved_tracks)
        self._saved_tracks = [
            e for e in self._saved_tracks if e["track"]["id"] not in to_remove
        ]
        if len(self._saved_tracks) != before:
            self._maybe_save()

    # --- Albums ---
    def album(self, album_id: str, market: str | None = None) -> dict[str, Any]:
        if album_id in self._catalog_albums:
            return deepcopy(self._catalog_albums[album_id])
        raise ResourceNotFoundError(f"Album {album_id!r} not found in offline backup.")

    def album_tracks(
        self, album_id: str, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        matching = [
            t
            for t in self._catalog_tracks.values()
            if (t.get("album") or {}).get("id") == album_id
        ]
        matching.sort(
            key=lambda t: (t.get("disc_number") or 1, t.get("track_number") or 0)
        )
        return self._paginate(matching, limit, offset)

    def current_user_saved_albums(
        self, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(self._saved_albums, limit, offset)

    def current_user_saved_albums_contains(self, albums: list[str]) -> list[bool]:
        saved_ids = {e["album"]["id"] for e in self._saved_albums}
        return [aid in saved_ids for aid in albums]

    def current_user_saved_albums_add(self, albums: list[str]) -> None:
        existing = {e["album"]["id"] for e in self._saved_albums}
        changed = False
        now = _now_iso()
        for aid in albums:
            if aid not in existing:
                obj = deepcopy(
                    self._catalog_albums.get(aid)
                    or {
                        "id": aid,
                        "type": "album",
                        "name": f"Album {aid}",
                        "uri": f"spotify:album:{aid}",
                        "artists": [],
                        "total_tracks": 0,
                        "external_urls": {},
                    }
                )
                self._index_album(obj)
                self._saved_albums.insert(0, {"added_at": now, "album": obj})
                existing.add(aid)
                changed = True
        if changed:
            self._maybe_save()

    def current_user_saved_albums_delete(self, albums: list[str]) -> None:
        to_remove = set(albums)
        before = len(self._saved_albums)
        self._saved_albums = [
            e for e in self._saved_albums if e["album"]["id"] not in to_remove
        ]
        if len(self._saved_albums) != before:
            self._maybe_save()

    # --- Artists ---
    def artist(self, artist_id: str) -> dict[str, Any]:
        if artist_id in self._catalog_artists:
            return deepcopy(self._catalog_artists[artist_id])
        raise ResourceNotFoundError(
            f"Artist {artist_id!r} not found in offline backup."
        )

    def artist_albums(
        self,
        artist_id: str,
        album_type: str | None = None,
        country: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        allowed_types = (
            {t.strip().lower() for t in album_type.split(",") if t.strip()}
            if album_type
            else None
        )
        matching = []
        for alb in self._catalog_albums.values():
            art_ids = {
                a.get("id") for a in (alb.get("artists") or []) if isinstance(a, dict)
            }
            if artist_id not in art_ids:
                continue
            alb_t = (alb.get("album_type") or "album").lower()
            if allowed_types and alb_t not in allowed_types:
                continue
            matching.append(alb)
        return self._paginate(matching, limit, offset)

    def current_user_followed_artists(
        self, limit: int = 50, after: str | None = None
    ) -> dict[str, Any]:
        safe_limit = max(0, limit)
        start = 0
        if after is not None:
            ids = [a["id"] for a in self._followed_artists]
            start = ids.index(after) + 1 if after in ids else len(ids)
        chunk = self._followed_artists[start : start + safe_limit]
        has_next = safe_limit > 0 and (start + len(chunk)) < len(self._followed_artists)
        next_cursor = chunk[-1]["id"] if chunk and has_next else None
        return {
            "artists": {
                "items": deepcopy(chunk),
                "total": len(self._followed_artists),
                "limit": safe_limit,
                "cursors": {"after": next_cursor},
                "next": "offline://next" if has_next else None,
            }
        }

    def current_user_following_artists(self, ids: list[str]) -> list[bool]:
        followed = {a["id"] for a in self._followed_artists}
        return [aid in followed for aid in ids]

    def user_follow_artists(self, ids: list[str]) -> None:
        existing = {a["id"] for a in self._followed_artists}
        changed = False
        for aid in ids:
            if aid not in existing:
                obj = deepcopy(
                    self._catalog_artists.get(aid)
                    or {
                        "id": aid,
                        "type": "artist",
                        "name": f"Artist {aid}",
                        "uri": f"spotify:artist:{aid}",
                        "genres": [],
                        "popularity": None,
                        "followers": {},
                        "external_urls": {},
                    }
                )
                self._index_artist(obj)
                self._followed_artists.append(obj)
                existing.add(aid)
                changed = True
        if changed:
            self._maybe_save()

    def user_unfollow_artists(self, ids: list[str]) -> None:
        to_remove = set(ids)
        before = len(self._followed_artists)
        self._followed_artists = [
            a for a in self._followed_artists if a["id"] not in to_remove
        ]
        if len(self._followed_artists) != before:
            self._maybe_save()

    # --- Shows ---
    def show(self, show_id: str, market: str | None = None) -> dict[str, Any]:
        if show_id in self._catalog_shows:
            return deepcopy(self._catalog_shows[show_id])
        raise ResourceNotFoundError(f"Show {show_id!r} not found in offline backup.")

    def show_episodes(
        self, show_id: str, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        matching = [
            ep
            for ep in self._catalog_episodes.values()
            if (ep.get("show") or {}).get("id") == show_id
        ]
        return self._paginate(matching, limit, offset)

    def current_user_saved_shows(
        self, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(self._saved_shows, limit, offset)

    def current_user_saved_shows_contains(self, shows: list[str]) -> list[bool]:
        saved = {e["show"]["id"] for e in self._saved_shows}
        return [sid in saved for sid in shows]

    def current_user_saved_shows_add(self, shows: list[str]) -> None:
        existing = {e["show"]["id"] for e in self._saved_shows}
        changed = False
        now = _now_iso()
        for sid in shows:
            if sid not in existing:
                obj = deepcopy(
                    self._catalog_shows.get(sid)
                    or {
                        "id": sid,
                        "type": "show",
                        "name": f"Show {sid}",
                        "uri": f"spotify:show:{sid}",
                        "publisher": "",
                        "description": "",
                        "total_episodes": 0,
                        "explicit": False,
                        "languages": [],
                        "external_urls": {},
                    }
                )
                self._index_show(obj)
                self._saved_shows.insert(0, {"added_at": now, "show": obj})
                existing.add(sid)
                changed = True
        if changed:
            self._maybe_save()

    def current_user_saved_shows_delete(self, shows: list[str]) -> None:
        to_remove = set(shows)
        before = len(self._saved_shows)
        self._saved_shows = [
            e for e in self._saved_shows if e["show"]["id"] not in to_remove
        ]
        if len(self._saved_shows) != before:
            self._maybe_save()

    # --- Episodes ---
    def episode(self, episode_id: str, market: str | None = None) -> dict[str, Any]:
        if episode_id in self._catalog_episodes:
            return deepcopy(self._catalog_episodes[episode_id])
        raise ResourceNotFoundError(
            f"Episode {episode_id!r} not found in offline backup."
        )

    def current_user_saved_episodes(
        self, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(self._saved_episodes, limit, offset)

    def current_user_saved_episodes_contains(self, episodes: list[str]) -> list[bool]:
        saved = {e["episode"]["id"] for e in self._saved_episodes}
        return [eid in saved for eid in episodes]

    def current_user_saved_episodes_add(self, episodes: list[str]) -> None:
        existing = {e["episode"]["id"] for e in self._saved_episodes}
        changed = False
        now = _now_iso()
        for eid in episodes:
            if eid not in existing:
                obj = deepcopy(
                    self._catalog_episodes.get(eid)
                    or {
                        "id": eid,
                        "type": "episode",
                        "name": f"Episode {eid}",
                        "uri": f"spotify:episode:{eid}",
                        "show": {},
                        "release_date": None,
                        "duration_ms": 0,
                        "explicit": False,
                        "description": "",
                        "external_urls": {},
                    }
                )
                self._index_episode(obj)
                self._saved_episodes.insert(0, {"added_at": now, "episode": obj})
                existing.add(eid)
                changed = True
        if changed:
            self._maybe_save()

    def current_user_saved_episodes_delete(self, episodes: list[str]) -> None:
        to_remove = set(episodes)
        before = len(self._saved_episodes)
        self._saved_episodes = [
            e for e in self._saved_episodes if e["episode"]["id"] not in to_remove
        ]
        if len(self._saved_episodes) != before:
            self._maybe_save()

    # --- Audiobooks ---
    def get_audiobook(self, book_id: str, market: str | None = None) -> dict[str, Any]:
        if book_id in self._catalog_audiobooks:
            return deepcopy(self._catalog_audiobooks[book_id])
        raise ResourceNotFoundError(
            f"Audiobook {book_id!r} not found in offline backup."
        )

    @staticmethod
    def _parse_request(
        url: str,
        args: dict[str, Any] | None = None,
        kwargs: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        split = urlsplit(url)
        path = split.path.lstrip("/")
        params: dict[str, Any] = {}
        for key, values in parse_qs(split.query, keep_blank_values=False).items():
            params[key] = ",".join(values)
        if isinstance(args, dict):
            for key, val in args.items():
                if val is not None:
                    params[key] = val
        if kwargs:
            for key, val in kwargs.items():
                if val is not None:
                    params[key] = val
        return path, params

    @staticmethod
    def _split_csv(value: Any) -> list[str]:
        if isinstance(value, (list, tuple, set)):
            items: list[str] = []
            for entry in value:
                items.extend(part.strip() for part in str(entry).split(",") if part.strip())
            return items
        return [part.strip() for part in str(value or "").split(",") if part.strip()]

    @staticmethod
    def _parse_spotify_uri(uri: str) -> tuple[str, str]:
        parts = uri.split(":")
        if len(parts) >= 3 and parts[0] == "spotify":
            return parts[1].lower(), parts[2]
        return "", uri

    def _get(
        self,
        url: str,
        args: dict[str, Any] | None = None,
        payload: Any = None,
        **kwargs: Any,
    ) -> Any:
        path, params = self._parse_request(url, args, kwargs)
        if path == "me/audiobooks":
            return self._paginate(
                self._saved_audiobooks,
                int(params.get("limit", 50)),
                int(params.get("offset", 0)),
            )
        if path == "me/audiobooks/contains":
            ids = self._split_csv(params.get("ids"))
            saved = {b["id"] for b in self._saved_audiobooks}
            return [bid in saved for bid in ids]
        if path.startswith("audiobooks/") and "/" not in path[len("audiobooks/") :]:
            book_id = path[len("audiobooks/") :]
            return self.get_audiobook(book_id, market=params.get("market"))
        if path == "me/library/contains":
            uris = self._split_csv(params.get("uris"))
            saved_sets = {
                "track": {e["track"]["id"] for e in self._saved_tracks},
                "album": {e["album"]["id"] for e in self._saved_albums},
                "artist": {a["id"] for a in self._followed_artists},
                "show": {e["show"]["id"] for e in self._saved_shows},
                "episode": {e["episode"]["id"] for e in self._saved_episodes},
                "audiobook": {b["id"] for b in self._saved_audiobooks},
                "playlist": set(self._playlists),
            }
            results: list[bool] = []
            for uri in uris:
                entity_type, item_id = self._parse_spotify_uri(uri)
                results.append(item_id in saved_sets.get(entity_type, set()))
            return results
        if path.startswith("playlists/") and path.endswith("/items"):
            pl_id = path[len("playlists/") : -len("/items")]
            if pl_id and "/" not in pl_id:
                return self.playlist_items(
                    pl_id,
                    fields=params.get("fields"),
                    limit=int(params.get("limit", 100)),
                    offset=int(params.get("offset", 0)),
                    market=params.get("market"),
                )
        if path == "search":
            return self.search(
                q=str(params.get("q", "")),
                limit=int(params.get("limit", 10)),
                offset=int(params.get("offset", 0)),
                type=str(params.get("type", "track")),
                market=params.get("market"),
            )
        raise NotImplementedError(f"Offline client does not support GET {url!r}")

    def _post(
        self,
        url: str,
        args: dict[str, Any] | None = None,
        payload: Any = None,
        **kwargs: Any,
    ) -> Any:
        path, _params = self._parse_request(url, args, kwargs)
        body = payload if isinstance(payload, dict) else {}
        if path == "me/playlists":
            return self.user_playlist_create(
                user=self._user["id"],
                name=str(body.get("name", "")),
                public=bool(body.get("public", True)),
                collaborative=bool(body.get("collaborative", False)),
                description=str(body.get("description", "")),
            )
        if path.startswith("playlists/") and path.endswith("/items"):
            pl_id = path[len("playlists/") : -len("/items")]
            if pl_id and "/" not in pl_id:
                return self.playlist_add_items(
                    pl_id,
                    list(body.get("uris") or []),
                    position=body.get("position"),
                )
        raise NotImplementedError(f"Offline client does not support POST {url!r}")

    def _put(
        self,
        url: str,
        args: dict[str, Any] | None = None,
        payload: Any = None,
        **kwargs: Any,
    ) -> Any:
        path, params = self._parse_request(url, args, kwargs)
        if path == "me/audiobooks":
            ids = self._split_csv(params.get("ids"))
            existing = {b["id"] for b in self._saved_audiobooks}
            changed = False
            for bid in ids:
                if bid not in existing:
                    obj = deepcopy(
                        self._catalog_audiobooks.get(bid)
                        or {
                            "id": bid,
                            "type": "audiobook",
                            "name": f"Audiobook {bid}",
                            "uri": f"spotify:audiobook:{bid}",
                            "authors": [],
                            "narrators": [],
                            "publisher": "",
                            "total_chapters": 0,
                            "description": "",
                            "external_urls": {},
                        }
                    )
                    self._catalog_audiobooks[bid] = deepcopy(obj)
                    self._saved_audiobooks.append(obj)
                    existing.add(bid)
                    changed = True
            if changed:
                self._maybe_save()
            return None
        if path == "me/library":
            uris = self._split_csv(params.get("uris"))
            grouped: dict[str, list[str]] = {}
            for uri in uris:
                entity_type, item_id = self._parse_spotify_uri(uri)
                if entity_type and item_id:
                    grouped.setdefault(entity_type, []).append(item_id)
            with self.deferred_save():
                if grouped.get("track"):
                    self.current_user_saved_tracks_add(grouped["track"])
                if grouped.get("album"):
                    self.current_user_saved_albums_add(grouped["album"])
                if grouped.get("artist"):
                    self.user_follow_artists(grouped["artist"])
                if grouped.get("show"):
                    self.current_user_saved_shows_add(grouped["show"])
                if grouped.get("episode"):
                    self.current_user_saved_episodes_add(grouped["episode"])
                if grouped.get("audiobook"):
                    self._put("me/audiobooks", ids=",".join(grouped["audiobook"]))
                for pl_id in grouped.get("playlist", []):
                    self.current_user_follow_playlist(pl_id)
            return None
        if path.startswith("playlists/") and path.endswith("/items"):
            pl_id = path[len("playlists/") : -len("/items")]
            if pl_id and "/" not in pl_id:
                body = payload if isinstance(payload, dict) else {}
                if "uris" in body:
                    self.playlist_replace_items(pl_id, list(body.get("uris") or []))
                    return {"snapshot_id": "offline-replaced"}
                if "range_start" in body and "insert_before" in body:
                    return self.playlist_reorder_items(
                        pl_id,
                        range_start=int(body["range_start"]),
                        insert_before=int(body["insert_before"]),
                        range_length=int(body.get("range_length", 1)),
                        snapshot_id=body.get("snapshot_id"),
                    )
        raise NotImplementedError(f"Offline client does not support PUT {url!r}")

    def _delete(
        self,
        url: str,
        args: dict[str, Any] | None = None,
        payload: Any = None,
        **kwargs: Any,
    ) -> Any:
        path, params = self._parse_request(url, args, kwargs)
        if path == "me/audiobooks":
            ids = set(self._split_csv(params.get("ids")))
            if not ids:
                return None
            before = len(self._saved_audiobooks)
            self._saved_audiobooks = [
                b for b in self._saved_audiobooks if b["id"] not in ids
            ]
            if len(self._saved_audiobooks) != before:
                self._maybe_save()
            return None
        if path == "me/library":
            uris = self._split_csv(params.get("uris"))
            grouped: dict[str, list[str]] = {}
            for uri in uris:
                entity_type, item_id = self._parse_spotify_uri(uri)
                if entity_type and item_id:
                    grouped.setdefault(entity_type, []).append(item_id)
            with self.deferred_save():
                if grouped.get("track"):
                    self.current_user_saved_tracks_delete(grouped["track"])
                if grouped.get("album"):
                    self.current_user_saved_albums_delete(grouped["album"])
                if grouped.get("artist"):
                    self.user_unfollow_artists(grouped["artist"])
                if grouped.get("show"):
                    self.current_user_saved_shows_delete(grouped["show"])
                if grouped.get("episode"):
                    self.current_user_saved_episodes_delete(grouped["episode"])
                if grouped.get("audiobook"):
                    self._delete("me/audiobooks", ids=",".join(grouped["audiobook"]))
                for pl_id in grouped.get("playlist", []):
                    self.current_user_unfollow_playlist(pl_id)
            return None
        if path.startswith("playlists/") and path.endswith("/items"):
            pl_id = path[len("playlists/") : -len("/items")]
            if pl_id and "/" not in pl_id:
                body = payload if isinstance(payload, dict) else {}
                items = list(body.get("items") or body.get("tracks") or [])
                if items and any(
                    isinstance(it, dict) and "positions" in it for it in items
                ):
                    return self.playlist_remove_specific_occurrences_of_items(
                        pl_id, items, snapshot_id=body.get("snapshot_id")
                    )
                uris = [
                    it["uri"]
                    for it in items
                    if isinstance(it, dict) and it.get("uri")
                ]
                return self.playlist_remove_all_occurrences_of_items(
                    pl_id, uris, snapshot_id=body.get("snapshot_id")
                )
        raise NotImplementedError(f"Offline client does not support DELETE {url!r}")

    # --- Playlists ---
    def _sync_playlist_total(self, playlist_id: str) -> None:
        self._playlists[playlist_id]["tracks"]["total"] = len(
            self._playlist_items[playlist_id]
        )
        self._playlist_has_items[playlist_id] = True
        self._playlist_items_unavailable_reason.pop(playlist_id, None)

    def _resolve_uri(self, uri: str) -> dict[str, Any]:
        if uri.startswith("spotify:local:"):
            parts = uri.split(":")
            artist_name = unquote_plus(parts[2]) if len(parts) >= 3 and parts[2] else ""
            album_name = unquote_plus(parts[3]) if len(parts) >= 4 and parts[3] else ""
            track_name = unquote_plus(parts[4]) if len(parts) >= 5 and parts[4] else uri
            duration_ms = (
                int(parts[5]) * 1000
                if len(parts) >= 6 and parts[5].isdigit()
                else 0
            )
            return {
                "added_at": _now_iso(),
                "added_by": {"id": self._user["id"]},
                "is_local": True,
                "track": {
                    "id": "",
                    "type": "track",
                    "name": track_name,
                    "uri": uri,
                    "artists": [{"name": artist_name}] if artist_name else [],
                    "album": {"name": album_name} if album_name else {},
                    "duration_ms": duration_ms,
                    "explicit": False,
                    "is_local": True,
                    "external_urls": {},
                },
            }
        parts = uri.split(":")
        entity_type = parts[1] if len(parts) >= 3 else "track"
        item_id = parts[2] if len(parts) >= 3 else uri
        if entity_type == "episode":
            obj = deepcopy(
                self._catalog_episodes.get(item_id)
                or {
                    "id": item_id,
                    "type": "episode",
                    "name": f"Episode {item_id}",
                    "uri": uri,
                    "show": {},
                    "duration_ms": 0,
                    "explicit": False,
                    "description": "",
                    "external_urls": {},
                }
            )
        else:
            obj = deepcopy(
                self._catalog_tracks.get(item_id)
                or {
                    "id": item_id,
                    "type": "track",
                    "name": f"Track {item_id}",
                    "uri": uri,
                    "artists": [],
                    "album": {},
                    "duration_ms": 0,
                    "explicit": False,
                    "is_local": False,
                    "external_urls": {},
                }
            )
        return {
            "added_at": _now_iso(),
            "added_by": {"id": self._user["id"]},
            "is_local": False,
            "track": obj,
        }

    def current_user_playlists(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        items = [
            self._playlists[pid] for pid in self._playlist_order if pid in self._playlists
        ]
        return self._paginate(items, limit, offset)

    def playlist(
        self,
        playlist_id: str,
        fields: str | None = None,
        market: str | None = None,
        additional_types: tuple[str, ...] = ("track", "episode"),
    ) -> dict[str, Any]:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        return deepcopy(self._playlists[playlist_id])

    def playlist_items(
        self,
        playlist_id: str,
        fields: str | None = None,
        limit: int = 100,
        offset: int = 0,
        market: str | None = None,
        additional_types: tuple[str, ...] = ("track", "episode"),
    ) -> dict[str, Any]:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        return self._paginate(self._playlist_items.get(playlist_id, []), limit, offset)

    def user_playlist_create(
        self,
        user: str,
        name: str,
        public: bool = True,
        collaborative: bool = False,
        description: str = "",
    ) -> dict[str, Any]:
        while True:
            pid = f"offline_pl_{self._offline_seq:04d}"
            self._offline_seq += 1
            if pid not in self._playlists:
                break

        pl = {
            "id": pid,
            "type": "playlist",
            "name": name,
            "uri": f"spotify:playlist:{pid}",
            "description": description,
            "owner": {
                "id": user,
                "display_name": self._user.get("display_name") or user,
            },
            "public": public,
            "collaborative": collaborative,
            "tracks": {"total": 0},
            "snapshot_id": "offline-1",
            "external_urls": {},
        }
        self._playlists[pid] = pl
        self._playlist_items[pid] = []
        self._playlist_has_items[pid] = True
        self._playlist_order.append(pid)
        self._maybe_save()
        return deepcopy(pl)

    def playlist_change_details(self, playlist_id: str, **kwargs: Any) -> None:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        pl = self._playlists[playlist_id]
        for key in ("name", "description", "public", "collaborative"):
            if key in kwargs and kwargs[key] is not None:
                pl[key] = kwargs[key]
        self._maybe_save()

    def current_user_follow_playlist(self, playlist_id: str, public: bool = True) -> None:
        if playlist_id not in self._playlists:
            self._playlists[playlist_id] = {
                "id": playlist_id,
                "type": "playlist",
                "name": f"Playlist {playlist_id}",
                "uri": f"spotify:playlist:{playlist_id}",
                "description": "",
                "owner": {"id": "unknown", "display_name": "unknown"},
                "public": public,
                "collaborative": False,
                "tracks": {"total": 0},
                "snapshot_id": "offline-followed",
                "external_urls": {},
            }
            self._playlist_items[playlist_id] = []
            self._playlist_has_items[playlist_id] = True
        if playlist_id not in self._playlist_order:
            self._playlist_order.append(playlist_id)
        self._maybe_save()

    def current_user_unfollow_playlist(self, playlist_id: str) -> None:
        removed = False
        if playlist_id in self._playlist_order:
            self._playlist_order = [
                pid for pid in self._playlist_order if pid != playlist_id
            ]
            removed = True
        if playlist_id in self._playlists:
            self._playlists.pop(playlist_id, None)
            self._playlist_items.pop(playlist_id, None)
            self._playlist_has_items.pop(playlist_id, None)
            self._playlist_items_unavailable_reason.pop(playlist_id, None)
            removed = True
        if removed:
            self._maybe_save()

    def playlist_add_items(
        self, playlist_id: str, items: list[str], position: int | None = None
    ) -> dict[str, str]:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        if position is not None and position < 0:
            raise ValueError(f"position must be non-negative, got {position}.")
        if not items:
            return {"snapshot_id": "offline-updated"}
        store = self._playlist_items.setdefault(playlist_id, [])
        entries = [self._resolve_uri(uri) for uri in items]
        if position is None:
            store.extend(entries)
        else:
            store[position:position] = entries
        self._sync_playlist_total(playlist_id)
        self._maybe_save()
        return {"snapshot_id": "offline-updated"}

    def replace_playlist_item_at(
        self,
        playlist_id: str,
        position: int,
        track: Track | dict[str, Any],
        *,
        preserve_added_at: bool = True,
        added_at: str | None = None,
    ) -> dict[str, str]:
        """Replace a single playlist slot in place in O(1) time without list shifts.

        Registers ``track`` in the offline catalog, preserves the slot's existing
        ``added_at`` (unless overridden or ``preserve_added_at=False``) and
        ``added_by`` metadata, and respects :meth:`deferred_save`.
        """
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        store = self._playlist_items.setdefault(playlist_id, [])
        if position < 0 or position >= len(store):
            raise IndexError(
                f"Position {position} is out of range for playlist of length {len(store)}."
            )
        raw = track.to_dict() if isinstance(track, Track) else dict(track)
        track_api = _track_to_api(raw)
        if track_api.get("id"):
            self._index_track(track_api, overwrite=True)

        existing = store[position] if isinstance(store[position], dict) else {}
        if added_at is not None:
            resolved_added_at: str | None = added_at
        elif preserve_added_at and existing.get("added_at"):
            resolved_added_at = existing["added_at"]
        else:
            resolved_added_at = _now_iso()

        existing_added_by = existing.get("added_by")
        resolved_added_by = (
            deepcopy(existing_added_by)
            if isinstance(existing_added_by, dict)
            else {"id": self._user["id"]}
        )
        store[position] = {
            "added_at": resolved_added_at,
            "added_by": resolved_added_by,
            "is_local": bool(track_api.get("is_local", False)),
            "track": deepcopy(track_api),
        }
        self._sync_playlist_total(playlist_id)
        self._maybe_save()
        return {"snapshot_id": "offline-replaced-pos"}

    def reorder_playlist_by_indices(
        self, playlist_id: str, ordered_indices: list[int]
    ) -> dict[str, str]:
        """Reorder (and optionally subset) offline playlist slots while preserving per-slot metadata."""
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        store = self._playlist_items.get(playlist_id, [])
        self._playlist_items[playlist_id] = [
            store[idx] for idx in ordered_indices if 0 <= idx < len(store)
        ]
        self._sync_playlist_total(playlist_id)
        self._maybe_save()
        return {"snapshot_id": "offline-reordered"}

    def preserve_playlist_timestamps(
        self,
        playlist_id: str,
        added_at_by_uri: dict[str, str],
        *,
        keep_oldest: bool = True,
    ) -> int:
        """Update ``added_at`` on offline playlist entries to preserve historical timestamps.

        When ``keep_oldest=True``, an item's ``added_at`` is replaced only if
        the provided timestamp is strictly older (or the existing timestamp is
        empty). Returns the number of items updated.
        """
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        def _is_older(candidate_ts: str, current_ts: str) -> bool:
            try:
                dt_cand = datetime.fromisoformat(candidate_ts.replace("Z", "+00:00"))
                dt_curr = datetime.fromisoformat(current_ts.replace("Z", "+00:00"))
                if dt_cand.tzinfo is None:
                    dt_cand = dt_cand.replace(tzinfo=timezone.utc)
                if dt_curr.tzinfo is None:
                    dt_curr = dt_curr.replace(tzinfo=timezone.utc)
                return dt_cand < dt_curr
            except ValueError:
                return candidate_ts < current_ts

        store = self._playlist_items.get(playlist_id, [])
        updated = 0
        for entry in store:
            uri = (entry.get("track") or {}).get("uri")
            if not uri or uri not in added_at_by_uri:
                continue
            candidate = added_at_by_uri[uri]
            if not candidate:
                continue
            current = entry.get("added_at") or ""
            if not keep_oldest or not current or _is_older(candidate, current):
                if entry.get("added_at") != candidate:
                    entry["added_at"] = candidate
                    updated += 1
        if updated:
            self._maybe_save()
        return updated

    def playlist_remove_all_occurrences_of_items(
        self, playlist_id: str, items: list[str], snapshot_id: str | None = None
    ) -> dict[str, str]:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        to_remove = set(items)
        store = self._playlist_items.get(playlist_id, [])
        filtered = [
            entry
            for entry in store
            if (entry.get("track") or {}).get("uri") not in to_remove
        ]
        if len(filtered) != len(store):
            self._playlist_items[playlist_id] = filtered
            self._sync_playlist_total(playlist_id)
            self._maybe_save()
        return {"snapshot_id": "offline-removed"}

    def playlist_remove_specific_occurrences_of_items(
        self,
        playlist_id: str,
        items: list[dict[str, Any]],
        snapshot_id: str | None = None,
    ) -> dict[str, str]:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        store = self._playlist_items.get(playlist_id, [])
        remove_indices: set[int] = set()
        for spec in items:
            uri = spec["uri"]
            for pos in spec["positions"]:
                if 0 <= pos < len(store) and (store[pos].get("track") or {}).get("uri") == uri:
                    remove_indices.add(pos)
        if remove_indices:
            self._playlist_items[playlist_id] = [
                entry for idx, entry in enumerate(store) if idx not in remove_indices
            ]
            self._sync_playlist_total(playlist_id)
            self._maybe_save()
        return {"snapshot_id": "offline-removed-pos"}

    def playlist_replace_items(self, playlist_id: str, items: list[str]) -> None:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        self._playlist_items[playlist_id] = [self._resolve_uri(uri) for uri in items]
        self._sync_playlist_total(playlist_id)
        self._maybe_save()

    def playlist_reorder_items(
        self,
        playlist_id: str,
        range_start: int,
        insert_before: int,
        range_length: int = 1,
        snapshot_id: str | None = None,
    ) -> dict[str, str]:
        if playlist_id not in self._playlists:
            raise ResourceNotFoundError(
                f"Playlist {playlist_id!r} not found in offline backup."
            )
        store = self._playlist_items.get(playlist_id, [])
        if range_length <= 0 or range_start < 0 or range_start >= len(store):
            return {"snapshot_id": "offline-reordered"}
        range_end = min(len(store), range_start + range_length)
        actual_len = range_end - range_start
        clamped_insert = max(0, min(len(store), insert_before))
        if range_start <= clamped_insert <= range_end:
            return {"snapshot_id": "offline-reordered"}
        moving = store[range_start:range_end]
        del store[range_start:range_end]
        target = (
            clamped_insert - actual_len if clamped_insert > range_start else clamped_insert
        )
        store[target:target] = moving
        self._maybe_save()
        return {"snapshot_id": "offline-reordered"}

    # --- Search across all entities known in the offline backup ---
    def search(
        self,
        q: str,
        limit: int = 10,
        offset: int = 0,
        type: str = "track",
        market: str | None = None,
    ) -> dict[str, Any]:
        needle = q.strip().lower()
        sources: dict[str, list[dict[str, Any]]] = {
            "track": list(self._catalog_tracks.values()),
            "album": list(self._catalog_albums.values()),
            "artist": list(self._catalog_artists.values()),
            "playlist": [
                self._playlists[pid]
                for pid in self._playlist_order
                if pid in self._playlists
            ],
            "show": list(self._catalog_shows.values()),
            "episode": list(self._catalog_episodes.values()),
            "audiobook": list(self._catalog_audiobooks.values()),
        }

        if needle.startswith("isrc:") and type == "track":
            target_isrc = needle.split(":", 1)[1].strip().strip("\"'")
            if not target_isrc:
                return {"tracks": self._paginate([], limit, offset)}
            matches = [
                item
                for item in sources["track"]
                if str((item.get("external_ids") or {}).get("isrc") or "").strip().lower()
                == target_isrc
            ]
            return {"tracks": self._paginate(matches, limit, offset)}

        cleaned = re.sub(
            r"\b(?:track|artist|album|show|episode|audiobook|year|genre|tag):",
            "",
            needle,
        )
        tokens = [
            stripped
            for raw_tok in cleaned.split()
            if (stripped := raw_tok.strip("\"'"))
        ]

        def _matches(item: dict[str, Any]) -> bool:
            combined = " ".join(
                [
                    str(item.get("name") or ""),
                    str(item.get("description") or ""),
                    str(item.get("publisher") or ""),
                    " ".join(
                        a.get("name", "")
                        for a in (item.get("artists") or [])
                        if isinstance(a, dict)
                    ),
                    " ".join(
                        a.get("name", "")
                        for a in (item.get("authors") or [])
                        if isinstance(a, dict)
                    ),
                    " ".join(
                        n.get("name", "")
                        for n in (item.get("narrators") or [])
                        if isinstance(n, dict)
                    ),
                    " ".join(str(g) for g in (item.get("genres") or [])),
                    str((item.get("album") or {}).get("name") or ""),
                    str((item.get("album") or {}).get("release_date") or item.get("release_date") or ""),
                    str((item.get("show") or {}).get("name") or ""),
                ]
            ).lower()
            return all(tok in combined for tok in tokens)

        matches = [item for item in sources.get(type, []) if _matches(item)]
        return {f"{type}s": self._paginate(matches, limit, offset)}
