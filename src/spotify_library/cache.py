"""Persistent on-disk SQLite cache for Spotify catalog lookups (search, artist albums, album tracks).

Avoids repeating identical Spotify Web API calls across multi-day resumable scans
or across different playlists that share artists, albums, or tracks.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from .models import Album, Artist, Track

DEFAULT_CACHE_TTL_DAYS = 30.0


def default_upgrade_cache_path() -> Path:
    """Return the default per-user cache path for album-upgrade catalog lookups."""
    return Path.home() / ".cache" / "spotify-library" / "upgrade_cache.sqlite"


class UpgradeLookupCache:
    """Zero-dependency SQLite cache for track searches, artist albums, and album tracklists."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        ttl_days: float | None = DEFAULT_CACHE_TTL_DAYS,
    ) -> None:
        self.path = (
            Path(path).expanduser() if path is not None else default_upgrade_cache_path()
        )
        self.ttl_seconds: float | None = (
            None if ttl_days is None else max(0.0, float(ttl_days) * 86400.0)
        )
        self.hits = 0
        self.misses = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), timeout=5.0)
        try:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                # Filesystems such as WSL /mnt/c (DrvFs) or network shares may not support WAL.
                pass
            self._conn.execute("PRAGMA busy_timeout=5000")
            with self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS lookup_cache (
                        namespace TEXT NOT NULL,
                        cache_key TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (namespace, cache_key)
                    )
                    """
                )
        except BaseException:
            self._conn.close()
            raise

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> UpgradeLookupCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    _MISSING = object()

    def _get_raw(self, namespace: str, key: str) -> Any:
        row = self._conn.execute(
            "SELECT payload, updated_at FROM lookup_cache WHERE namespace = ? AND cache_key = ?",
            (namespace, key),
        ).fetchone()
        if row is None:
            self.misses += 1
            return self._MISSING
        payload_str, updated_at = row
        if self.ttl_seconds is not None and (
            self.ttl_seconds == 0.0
            or (time.time() - float(updated_at)) > self.ttl_seconds
        ):
            self.misses += 1
            return self._MISSING
        try:
            return json.loads(payload_str)
        except (TypeError, ValueError):
            self.misses += 1
            return self._MISSING

    def _set_raw(self, namespace: str, key: str, payload: Any) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO lookup_cache (namespace, cache_key, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(namespace, cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (namespace, key, json.dumps(payload, ensure_ascii=False), time.time()),
            )

    # --- Typed helpers ---
    def get_search(self, key: str) -> list[Track] | None:
        raw = self._get_raw("search", key)
        if raw is self._MISSING:
            return None
        if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
            self.misses += 1
            return None
        try:
            tracks = [Track.from_dict(item) for item in raw]
        except (KeyError, TypeError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return tracks

    def set_search(self, key: str, tracks: list[Track]) -> None:
        self._set_raw("search", key, [t.to_dict() for t in tracks])

    def get_artist_albums(self, key: str) -> list[Album] | None:
        raw = self._get_raw("artist_albums", key)
        if raw is self._MISSING:
            return None
        if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
            self.misses += 1
            return None
        try:
            albums = [Album.from_dict(item) for item in raw]
        except (KeyError, TypeError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return albums

    def set_artist_albums(self, key: str, albums: list[Album]) -> None:
        self._set_raw("artist_albums", key, [a.to_dict() for a in albums])

    def get_album_tracks(self, key: str) -> list[Track] | None:
        raw = self._get_raw("album_tracks", key)
        if raw is self._MISSING:
            return None
        if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
            self.misses += 1
            return None
        try:
            tracks = [Track.from_dict(item) for item in raw]
        except (KeyError, TypeError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return tracks

    def set_album_tracks(self, key: str, tracks: list[Track]) -> None:
        self._set_raw("album_tracks", key, [t.to_dict() for t in tracks])

    def get_artist(self, artist_id: str) -> Artist | None:
        raw = self._get_raw("artist", artist_id)
        if raw is self._MISSING:
            return None
        if not isinstance(raw, dict):
            self.misses += 1
            return None
        try:
            artist = Artist.from_dict(raw)
        except (KeyError, TypeError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return artist

    def set_artist(self, artist: Artist) -> None:
        if not artist.id:
            return
        self._set_raw("artist", artist.id, artist.to_dict())
