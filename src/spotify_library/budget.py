"""Persistent rolling 24-hour per-bucket Spotify API budget ledger.

Tracks live Spotify Web API calls across separate CLI invocations and scheduled
batch runs in a concurrency-safe SQLite database (WAL mode), preventing any
endpoint bucket from silently crossing Spotify Personal tier's hidden 24-hour
quota ceiling. Also persists real server HTTP 429 lockouts across processes so
subsequent commands fail fast with 0 API calls until the lockout expires.
"""

from __future__ import annotations

import math
import os
import sqlite3
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .exceptions import DailyBudgetExceededError, RateLimitError

DEFAULT_DAILY_WINDOW_SECONDS = 86400.0
# Independent buckets safely sum to 3,000+ calls/24h on Personal tier; 0 disables global cap.
DEFAULT_DAILY_TOTAL_LIMIT = 0

# Empirically calibrated 24-hour per-bucket ceilings (~95% of Spotify Personal Web API limits):
# - artist_albums:  100/24h measured -> default 95
# - catalog:        600/24h measured (shared across /albums/{id}/tracks, /albums/{id}, /artists/{id}, /tracks/{id}) -> default 580
# - search:         700/24h measured -> default 680
# - playlists:      800/24h measured (shared across /me/playlists & /playlists/{id}/items) -> default 780
# - library:        800/24h measured (shared across /me/tracks, /me/library, & /me) -> default 780
# Setting any bucket limit (or total) to 0 disables that ceiling.
DEFAULT_DAILY_BUCKET_LIMITS: dict[str, int] = {
    "search": 680,
    "playlists": 780,
    "library": 780,
    "catalog": 580,
    "artist_albums": 95,
    "other": 200,
}

# Legacy/sub-bucket aliases mapped to Spotify's actual shared server quota buckets.
BUCKET_ALIASES: dict[str, str] = {
    "playlist_items": "playlists",
    "profile": "library",
    "saved_tracks": "library",
    "album_tracks": "catalog",
}

ALL_BUDGET_BUCKETS: tuple[str, ...] = tuple(DEFAULT_DAILY_BUCKET_LIMITS.keys())


def normalize_bucket_name(bucket: str) -> str:
    """Resolve a bucket name or legacy alias to its canonical Spotify server bucket."""
    key = (bucket or "").strip().lower()
    if key == "total":
        return "total"
    return BUCKET_ALIASES.get(key, key)


def default_budget_db_path() -> Path:
    """Return the default SQLite path for the persistent 24-hour API budget ledger."""
    env_path = os.environ.get("SPOTIFY_BUDGET_DB", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".cache" / "spotify-library" / "api_budget.sqlite"


def _format_wait(seconds: int | float) -> str:
    secs = max(0, int(round(seconds)))
    if secs >= 3600:
        hours, rem = divmod(secs, 3600)
        mins = rem // 60
        return f"{secs}s (~{hours}h {mins}m)"
    if secs >= 60:
        mins, rem_s = divmod(secs, 60)
        return f"{secs}s (~{mins}m {rem_s}s)"
    return f"{secs}s"


def classify_endpoint_bucket(endpoint: str) -> str:
    """Map a Spotipy method name or HTTP endpoint label to its shared Spotify quota bucket."""
    raw = (endpoint or "").strip()
    if not raw:
        return "other"

    # Strip HTTP method prefix (e.g. "GET playlists/abc/items") and API version prefix
    parts = raw.split(None, 1)
    if len(parts) == 2 and parts[0].upper() in ("GET", "POST", "PUT", "DELETE", "PATCH"):
        path = parts[1].strip()
    else:
        path = raw

    path = path.split("?", 1)[0].strip()
    if "://api.spotify.com/" in path:
        path = path.split("://api.spotify.com/", 1)[1]
    path = path.lstrip("/")
    if path.startswith("v1/"):
        path = path[3:]
    low = path.lower()

    # 1. Search (700/24h)
    if low == "search" or low.startswith("search/"):
        return "search"

    # 2. Artist albums (100/24h)
    if low == "artist_albums" or (low.startswith("artists/") and low.endswith("/albums")):
        return "artist_albums"

    # 3. Album tracks -> shared catalog bucket (600/24h)
    if low == "album_tracks" or (low.startswith("albums/") and low.endswith("/tracks")):
        return "catalog"

    # 4. Playlists + playlist items (shared 800/24h Spotify bucket)
    if (
        low
        in (
            "current_user_playlists",
            "user_playlist_create",
            "playlist",
            "playlist_change_details",
            "current_user_follow_playlist",
            "current_user_unfollow_playlist",
            "playlist_is_following",
            "playlist_items",
            "playlist_add_items",
            "playlist_remove_all_occurrences_of_items",
            "playlist_remove_specific_occurrences_of_items",
            "playlist_replace_items",
            "playlist_reorder_items",
        )
        or low == "me/playlists"
        or low.startswith("me/playlists/")
        or low.startswith("playlists/")
        or (low.startswith("users/") and "/playlists" in low)
    ):
        return "playlists"

    # 5. User library + profile (shared 800/24h Spotify bucket: /me, /me/tracks, /me/library, etc.)
    if (
        low in ("current_user", "me")
        or low.startswith("current_user_saved_")
        or low in (
            "current_user_followed_artists",
            "current_user_following_artists",
            "user_follow_artists",
            "user_unfollow_artists",
        )
        or low == "me/library"
        or low.startswith("me/library/")
        or low.startswith("me/tracks")
        or low.startswith("me/albums")
        or low.startswith("me/shows")
        or low.startswith("me/episodes")
        or low.startswith("me/audiobooks")
        or low.startswith("me/following")
    ):
        return "library"

    # 6. General catalog lookups
    if (
        low
        in (
            "track",
            "tracks",
            "album",
            "albums",
            "artist",
            "artists",
            "show",
            "shows",
            "show_episodes",
            "episode",
            "episodes",
            "get_audiobook",
            "get_audiobooks",
        )
        or low.startswith(
            ("tracks/", "albums/", "artists/", "shows/", "episodes/", "audiobooks/")
        )
        or low in ("tracks", "albums", "artists", "shows", "episodes", "audiobooks")
    ):
        return "catalog"

    return "other"


class DailyBudgetLedger:
    """Persistent rolling 24-hour API call & 429 lockout ledger backed by SQLite."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        window_seconds: float = DEFAULT_DAILY_WINDOW_SECONDS,
        bucket_limits: Mapping[str, int] | None = None,
        total_limit: int | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.path = Path(path).expanduser() if path is not None else default_budget_db_path()
        self.window_seconds = float(window_seconds)
        self._explicit_bucket_limits: dict[str, int] = {
            normalize_bucket_name(k): int(v) for k, v in (bucket_limits or {}).items()
        }
        explicit_total_from_map = self._explicit_bucket_limits.pop("total", None)
        self._explicit_total_limit: int | None = (
            int(total_limit)
            if total_limit is not None
            else explicit_total_from_map
        )
        self._clock = clock or time.time
        self._writes_since_prune = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), timeout=5.0)
        try:
            try:
                self._conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                # Filesystems such as WSL /mnt/c (DrvFs) or network shares may not support WAL.
                pass
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    bucket TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    http_status INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_api_calls_ts ON api_calls (ts);
                CREATE INDEX IF NOT EXISTS idx_api_calls_bucket_ts ON api_calls (bucket, ts);

                CREATE TABLE IF NOT EXISTS bucket_lockouts (
                    bucket TEXT PRIMARY KEY,
                    locked_until REAL NOT NULL,
                    reason TEXT NOT NULL,
                    recorded_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bucket_limits (
                    bucket TEXT PRIMARY KEY,
                    daily_limit INTEGER NOT NULL
                );
                """
            )
            self._conn.commit()
        except BaseException:
            self._conn.close()
            raise

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> DailyBudgetLedger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _stored_limits(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT bucket, daily_limit FROM bucket_limits").fetchall()
        return {str(bucket): int(limit) for bucket, limit in rows}

    def get_limit(self, bucket: str) -> int:
        """Return effective 24h limit for a bucket (or 'total'). 0 means unlimited."""
        key = normalize_bucket_name(bucket)
        if key == "total":
            if self._explicit_total_limit is not None:
                return max(0, self._explicit_total_limit)
            env_val = os.environ.get("SPOTIFY_DAILY_BUDGET_TOTAL", "").strip()
            if env_val:
                try:
                    return max(0, int(env_val))
                except ValueError:
                    pass
            stored = self._stored_limits().get("total")
            if stored is not None:
                return max(0, stored)
            return DEFAULT_DAILY_TOTAL_LIMIT

        if key in self._explicit_bucket_limits:
            return max(0, self._explicit_bucket_limits[key])
        env_key = f"SPOTIFY_DAILY_BUDGET_{key.upper()}"
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            try:
                return max(0, int(env_val))
            except ValueError:
                pass
        stored = self._stored_limits().get(key)
        if stored is not None:
            return max(0, stored)
        return DEFAULT_DAILY_BUCKET_LIMITS.get(key, DEFAULT_DAILY_BUCKET_LIMITS["other"])

    def set_limit(self, bucket: str, daily_limit: int) -> None:
        """Persist a custom 24h limit for a bucket or 'total' (0 = unlimited)."""
        key = normalize_bucket_name(bucket)
        valid = set(ALL_BUDGET_BUCKETS) | {"total"}
        if key not in valid:
            raise ValueError(
                f"Unknown bucket {bucket!r}. Valid choices: {', '.join(sorted(valid))}"
            )
        if daily_limit < 0:
            raise ValueError("daily_limit cannot be negative.")
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO bucket_limits (bucket, daily_limit)
                VALUES (?, ?)
                ON CONFLICT(bucket) DO UPDATE SET daily_limit = excluded.daily_limit
                """,
                (key, int(daily_limit)),
            )
        if key == "total":
            self._explicit_total_limit = None
        else:
            self._explicit_bucket_limits.pop(key, None)

    def _window_stats(self, bucket: str | None, now: float) -> tuple[int, float | None]:
        cutoff = now - self.window_seconds
        if bucket is None:
            row = self._conn.execute(
                "SELECT COUNT(*), MIN(ts) FROM api_calls WHERE ts > ?",
                (cutoff,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*), MIN(ts) FROM api_calls WHERE bucket = ? AND ts > ?",
                (normalize_bucket_name(bucket), cutoff),
            ).fetchone()
        count = int(row[0] or 0) if row else 0
        oldest = float(row[1]) if (row and row[1] is not None) else None
        return count, oldest

    def get_lockout(self, bucket: str, *, now: float | None = None) -> tuple[float, str] | None:
        """Return ``(remaining_seconds, reason)`` if ``bucket`` has an active server 429 lockout."""
        current = self._clock() if now is None else now
        row = self._conn.execute(
            "SELECT locked_until, reason FROM bucket_lockouts WHERE bucket = ?",
            (normalize_bucket_name(bucket),),
        ).fetchone()
        if not row:
            return None
        locked_until = float(row[0])
        remaining = locked_until - current
        if remaining > 0:
            return remaining, str(row[1] or "QUOTA_EXCEEDED")
        return None

    def check_can_call(
        self,
        endpoint: str,
        *,
        bucket: str | None = None,
        bypass_lockouts: bool = False,
    ) -> None:
        """Raise before making a live API call if locked out or at 24h local budget ceiling."""
        resolved_bucket = (
            normalize_bucket_name(bucket) if bucket else classify_endpoint_bucket(endpoint)
        )
        now = self._clock()

        # 1. Active persisted server 429 lockout for this bucket
        if not bypass_lockouts:
            lockout = self.get_lockout(resolved_bucket, now=now)
            if lockout is not None:
                remaining_s, reason = lockout
                retry_int = max(1, int(math.ceil(remaining_s)))
                hint = (
                    f"spotify-lib --online api-status --bucket {resolved_bucket}"
                    if resolved_bucket != "other"
                    else "spotify-lib --online api-status"
                )
                raise RateLimitError(
                    f"Persisted 429 lockout active on bucket '{resolved_bucket}' ({reason}): "
                    f"{_format_wait(retry_int)} remaining. Blocked locally with 0 API calls "
                    f"(check live status with: {hint}).",
                    retry_after=retry_int,
                    endpoint=endpoint,
                    reason=reason,
                )

        # 2. Per-bucket rolling 24h ceiling
        bucket_limit = self.get_limit(resolved_bucket)
        if bucket_limit > 0:
            used, oldest = self._window_stats(resolved_bucket, now)
            if used >= bucket_limit:
                wait_s = (
                    max(1, int(math.ceil((oldest + self.window_seconds) - now)))
                    if oldest is not None
                    else int(self.window_seconds)
                )
                raise DailyBudgetExceededError(
                    f"Local 24h budget reached for bucket '{resolved_bucket}' "
                    f"({used}/{bucket_limit} calls in 24h). Stopping before Spotify's daily limit — "
                    f"next slot opens in {_format_wait(wait_s)} "
                    f"(inspect/adjust with: spotify-lib budget status).",
                    bucket=resolved_bucket,
                    used=used,
                    limit=bucket_limit,
                    retry_after=wait_s,
                    endpoint=endpoint,
                )

        # 3. Global 24h ceiling across all buckets combined
        total_limit = self.get_limit("total")
        if total_limit > 0:
            total_used, oldest_total = self._window_stats(None, now)
            if total_used >= total_limit:
                wait_s = (
                    max(1, int(math.ceil((oldest_total + self.window_seconds) - now)))
                    if oldest_total is not None
                    else int(self.window_seconds)
                )
                raise DailyBudgetExceededError(
                    f"Local 24h TOTAL API budget reached ({total_used}/{total_limit} calls in 24h). "
                    f"Stopping before Spotify's daily limit — next slot opens in {_format_wait(wait_s)} "
                    f"(inspect/adjust with: spotify-lib budget status).",
                    bucket="total",
                    used=total_used,
                    limit=total_limit,
                    retry_after=wait_s,
                    endpoint=endpoint,
                )

    def check_budget(self, required_by_bucket: Mapping[str, int]) -> None:
        """Pre-flight check ensuring enough 24h budget exists for a multi-call operation.

        Prevents partially completed writes (e.g. creating a playlist on Spotify and
        running out of ``playlists`` budget halfway through uploading its tracks).
        """
        now = self._clock()
        aggregated: dict[str, int] = {}
        for raw_bucket, raw_needed in required_by_bucket.items():
            needed = int(raw_needed)
            if needed <= 0:
                continue
            bucket = normalize_bucket_name(raw_bucket)
            aggregated[bucket] = aggregated.get(bucket, 0) + needed

        total_needed = sum(aggregated.values())

        for bucket, needed in aggregated.items():
            lockout = self.get_lockout(bucket, now=now)
            if lockout is not None:
                remaining_s, reason = lockout
                retry_int = max(1, int(math.ceil(remaining_s)))
                hint = (
                    f"spotify-lib --online api-status --bucket {bucket}"
                    if bucket != "other"
                    else "spotify-lib --online api-status"
                )
                raise RateLimitError(
                    f"Persisted 429 lockout active on bucket '{bucket}' ({reason}): "
                    f"{_format_wait(retry_int)} remaining. Aborting before starting "
                    f"(check live status with: {hint}).",
                    retry_after=retry_int,
                    endpoint=bucket,
                    reason=reason,
                )

            bucket_limit = self.get_limit(bucket)
            if bucket_limit > 0:
                used, oldest = self._window_stats(bucket, now)
                if needed > bucket_limit:
                    raise DailyBudgetExceededError(
                        f"Operation needs {needed} '{bucket}' API call(s), which exceeds "
                        f"the configured 24h budget limit of {bucket_limit} "
                        f"(currently {used}/{bucket_limit} used; inspect/adjust with: "
                        f"spotify-lib budget set {bucket} <LIMIT>).",
                        bucket=bucket,
                        used=used,
                        limit=bucket_limit,
                        retry_after=None,
                        endpoint=bucket,
                    )
                remaining = max(0, bucket_limit - used)
                if needed > remaining:
                    wait_s = (
                        max(1, int(math.ceil((oldest + self.window_seconds) - now)))
                        if oldest is not None
                        else int(self.window_seconds)
                    )
                    raise DailyBudgetExceededError(
                        f"Operation needs {needed} '{bucket}' API call(s), but only "
                        f"{remaining} remaining in 24h budget ({used}/{bucket_limit}). "
                        f"Oldest slot opens in {_format_wait(wait_s)} "
                        f"(inspect/adjust with: spotify-lib budget set {bucket} <LIMIT>).",
                        bucket=bucket,
                        used=used,
                        limit=bucket_limit,
                        retry_after=wait_s,
                        endpoint=bucket,
                    )

        total_limit = self.get_limit("total")
        if total_limit > 0 and total_needed > 0:
            total_used, oldest_total = self._window_stats(None, now)
            if total_needed > total_limit:
                raise DailyBudgetExceededError(
                    f"Operation needs {total_needed} total API call(s), which exceeds "
                    f"the configured 24h TOTAL budget limit of {total_limit} "
                    f"(currently {total_used}/{total_limit} used; inspect/adjust with: "
                    f"spotify-lib budget set total <LIMIT>).",
                    bucket="total",
                    used=total_used,
                    limit=total_limit,
                    retry_after=None,
                    endpoint="total",
                )
            total_remaining = max(0, total_limit - total_used)
            if total_needed > total_remaining:
                wait_s = (
                    max(1, int(math.ceil((oldest_total + self.window_seconds) - now)))
                    if oldest_total is not None
                    else int(self.window_seconds)
                )
                raise DailyBudgetExceededError(
                    f"Operation needs {total_needed} total API call(s), but only "
                    f"{total_remaining} remaining in 24h TOTAL budget ({total_used}/{total_limit}). "
                    f"Oldest slot opens in {_format_wait(wait_s)} "
                    f"(inspect/adjust with: spotify-lib budget set total <LIMIT>).",
                    bucket="total",
                    used=total_used,
                    limit=total_limit,
                    retry_after=wait_s,
                    endpoint="total",
                )

    def record_call(
        self,
        endpoint: str,
        *,
        bucket: str | None = None,
        http_status: int = 200,
        retry_after: int | None = None,
        reason: str | None = None,
        lockout_threshold: float = 60.0,
    ) -> str:
        """Record a completed live API call and update persisted 429 lockouts."""
        resolved_bucket = (
            normalize_bucket_name(bucket) if bucket else classify_endpoint_bucket(endpoint)
        )
        now = self._clock()
        with self._conn:
            self._conn.execute(
                "INSERT INTO api_calls (ts, bucket, endpoint, http_status) VALUES (?, ?, ?, ?)",
                (now, resolved_bucket, endpoint, int(http_status)),
            )

            reason_upper = (reason or "").upper()
            explicit_retry = retry_after is not None and retry_after > 0
            is_long_lockout = http_status == 429 and (
                reason_upper == "QUOTA_EXCEEDED"
                or "TOO MANY 429" in reason_upper
                or (explicit_retry and retry_after > lockout_threshold)
            )
            if is_long_lockout:
                lock_duration = float(retry_after) if explicit_retry else 3600.0
                locked_until = now + lock_duration
                if explicit_retry:
                    self._conn.execute(
                        """
                        INSERT INTO bucket_lockouts (bucket, locked_until, reason, recorded_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(bucket) DO UPDATE SET
                            locked_until = excluded.locked_until,
                            reason = excluded.reason,
                            recorded_at = excluded.recorded_at
                        """,
                        (resolved_bucket, locked_until, reason or "429_LOCKOUT", now),
                    )
                else:
                    self._conn.execute(
                        """
                        INSERT INTO bucket_lockouts (bucket, locked_until, reason, recorded_at)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(bucket) DO UPDATE SET
                            locked_until = MAX(bucket_lockouts.locked_until, excluded.locked_until),
                            reason = excluded.reason,
                            recorded_at = excluded.recorded_at
                        """,
                        (resolved_bucket, locked_until, reason or "429_LOCKOUT", now),
                    )
            elif http_status == 429 and explicit_retry:
                # An authoritative shorter burst Retry-After shrinks any stale longer lockout guess.
                self._conn.execute(
                    """
                    UPDATE bucket_lockouts
                    SET locked_until = MIN(locked_until, ?),
                        recorded_at = ?
                    WHERE bucket = ?
                    """,
                    (now + float(retry_after), now, resolved_bucket),
                )
            elif 200 <= int(http_status) < 300:
                # A successful live response proves any previous local lockout for this bucket cleared.
                self._conn.execute(
                    "DELETE FROM bucket_lockouts WHERE bucket = ?",
                    (resolved_bucket,),
                )

            self._writes_since_prune += 1
            if self._writes_since_prune >= 50:
                self._prune(now)
                self._writes_since_prune = 0
        return resolved_bucket

    def _prune(self, now: float) -> None:
        keep_cutoff = now - max(self.window_seconds * 2.0, 172800.0)
        self._conn.execute("DELETE FROM api_calls WHERE ts < ?", (keep_cutoff,))
        self._conn.execute("DELETE FROM bucket_lockouts WHERE locked_until <= ?", (now,))

    def clear_lockouts(self, bucket: str | None = None) -> int:
        with self._conn:
            if bucket:
                cur = self._conn.execute(
                    "DELETE FROM bucket_lockouts WHERE bucket = ?",
                    (normalize_bucket_name(bucket),),
                )
            else:
                cur = self._conn.execute("DELETE FROM bucket_lockouts")
        return cur.rowcount

    def reset_usage(self, bucket: str | None = None) -> int:
        with self._conn:
            if bucket:
                cur = self._conn.execute(
                    "DELETE FROM api_calls WHERE bucket = ?",
                    (normalize_bucket_name(bucket),),
                )
            else:
                cur = self._conn.execute("DELETE FROM api_calls")
        return cur.rowcount

    def bucket_summary(self, bucket: str, *, now: float | None = None) -> dict[str, Any]:
        """Return rolling 24h stats for a single bucket (or 'total')."""
        current = self._clock() if now is None else now
        key = normalize_bucket_name(bucket)
        used, oldest = self._window_stats(None if key == "total" else key, current)
        limit = self.get_limit(key)
        remaining = max(0, limit - used) if limit > 0 else None
        pct = round((used / limit) * 100.0, 1) if limit > 0 else 0.0

        next_slot_s: int | None = None
        next_slot_utc: str | None = None
        if oldest is not None and used > 0:
            next_slot_s = max(0, int(math.ceil((oldest + self.window_seconds) - current)))
            next_slot_utc = datetime.fromtimestamp(
                oldest + self.window_seconds, tz=timezone.utc
            ).isoformat()

        lock_remaining_s: int | None = None
        locked_until_utc: str | None = None
        lock_reason: str | None = None
        if key != "total":
            lockout = self.get_lockout(key, now=current)
            if lockout is not None:
                rem, lreason = lockout
                lock_remaining_s = max(1, int(math.ceil(rem)))
                locked_until_utc = (
                    datetime.fromtimestamp(current, tz=timezone.utc)
                    + timedelta(seconds=lock_remaining_s)
                ).isoformat()
                lock_reason = lreason

        return {
            "bucket": key,
            "used": used,
            "limit": limit,
            "remaining": remaining,
            "utilization_pct": pct,
            "next_slot_in_seconds": next_slot_s,
            "next_slot_human": _format_wait(next_slot_s) if next_slot_s is not None else None,
            "next_slot_utc": next_slot_utc,
            "locked": lock_remaining_s is not None,
            "lock_remaining_seconds": lock_remaining_s,
            "lock_remaining_human": (
                _format_wait(lock_remaining_s) if lock_remaining_s is not None else None
            ),
            "locked_until_utc": locked_until_utc,
            "lock_reason": lock_reason,
        }

    def summary(self) -> dict[str, Any]:
        """Return a complete 24h usage report across all buckets and the global total."""
        now = self._clock()
        buckets = [self.bucket_summary(b, now=now) for b in ALL_BUDGET_BUCKETS]
        total = self.bucket_summary("total", now=now)
        return {
            "db_path": str(self.path),
            "window_seconds": self.window_seconds,
            "total": total,
            "buckets": buckets,
        }
