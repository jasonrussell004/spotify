"""Main SpotifyLibrary facade composing every Spotify library resource manager."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .auth import SpotifyAuthConfig, create_spotipy_client
from .budget import DailyBudgetLedger
from .managers import (
    AlbumsManager,
    ArtistsManager,
    AudiobooksManager,
    BackupManager,
    EpisodesManager,
    PlaylistsManager,
    SearchManager,
    ShowsManager,
    TracksManager,
)
from .models import LibrarySummary, UserProfile
from .offline import OfflineSpotipyClient, find_latest_backup
from .progress import ProgressReporter, create_progress_reporter
from .quota import (
    DEFAULT_MIN_CALL_INTERVAL_SECONDS,
    DEFAULT_QUOTA_WINDOW_LIMIT,
    DEFAULT_QUOTA_WINDOW_SECONDS,
    QuotaTracker,
    QuotaTrackingProxy,
)


def _resolve_daily_budget(
    daily_budget: DailyBudgetLedger | bool | str | Path | None,
    *,
    default_enabled: bool,
) -> DailyBudgetLedger | None:
    if isinstance(daily_budget, DailyBudgetLedger):
        return daily_budget
    if daily_budget is False:
        return None
    if daily_budget is True:
        return DailyBudgetLedger()
    if isinstance(daily_budget, (str, Path)):
        return DailyBudgetLedger(daily_budget)
    if not default_enabled:
        return None
    env_flag = os.environ.get("SPOTIFY_DAILY_BUDGET", "").strip().lower()
    if env_flag in ("0", "false", "off", "no"):
        return None
    return DailyBudgetLedger()


class SpotifyLibrary:
    """High-level Spotipy framework for viewing and modifying a Spotify library.

    Attach any existing ``spotipy.Spotify`` instance directly, initialize via
    :meth:`from_env` / :meth:`from_oauth`, or work completely offline against
    a JSON backup via :meth:`from_backup`.

    Example::

        lib = SpotifyLibrary.from_env(progress=True, show_quota=True)
        print(lib.summary())
        liked = lib.tracks.list(artist="Daft Punk")
        lib.playlists.deduplicate("My Mix", dry_run=True)

        # Offline mode against the latest JSON backup (0 API calls):
        offline = SpotifyLibrary.from_backup(progress=True)
        offline.playlists.deduplicate("My Mix")
    """

    def __init__(
        self,
        sp: Any,
        *,
        market: str | None = None,
        dry_run: bool = False,
        read_only: bool = False,
        progress: bool | ProgressReporter = False,
        show_quota: bool = False,
        quota_limit: int = DEFAULT_QUOTA_WINDOW_LIMIT,
        quota_window: float = DEFAULT_QUOTA_WINDOW_SECONDS,
        session_quota: int | None = None,
        throttle: bool = True,
        min_interval: float = 0.0,
        quota_tracker: QuotaTracker | None = None,
        daily_budget: DailyBudgetLedger | bool | str | Path | None = None,
        personal_api: bool | None = None,
    ) -> None:
        self.market = market
        self.dry_run = dry_run
        self.read_only = read_only
        self.progress: ProgressReporter = create_progress_reporter(progress)
        self._owns_daily_budget: bool = False
        self._owns_sp_session: bool = False
        opened_budget: DailyBudgetLedger | None = None
        if isinstance(sp, QuotaTrackingProxy) and quota_tracker is None:
            self.quota: QuotaTracker = sp._tracker
            self.sp = sp
        else:
            resolved_budget = (
                None
                if isinstance(sp, OfflineSpotipyClient) or quota_tracker is not None
                else _resolve_daily_budget(daily_budget, default_enabled=False)
            )
            if resolved_budget is not None and not isinstance(
                daily_budget, DailyBudgetLedger
            ):
                opened_budget = resolved_budget
                self._owns_daily_budget = True
            try:
                self.quota = quota_tracker or QuotaTracker(
                    window_limit=quota_limit,
                    window_seconds=quota_window,
                    session_limit=session_quota,
                    print_each_call=show_quota,
                    throttle=throttle,
                    min_interval_seconds=min_interval,
                    daily_budget=resolved_budget,
                    log_fn=getattr(self.progress, "log", None),
                )
            except BaseException:
                if opened_budget is not None:
                    opened_budget.close()
                raise
            if isinstance(sp, OfflineSpotipyClient):
                self.sp = sp
            elif isinstance(sp, QuotaTrackingProxy):
                self.sp = QuotaTrackingProxy(sp.unwrapped, self.quota)
            else:
                self.sp = QuotaTrackingProxy(sp, self.quota)
        raw_sp = self.sp.unwrapped if isinstance(self.sp, QuotaTrackingProxy) else self.sp
        if personal_api is not None:
            self.personal_api = bool(personal_api)
        else:
            self.personal_api = (
                not isinstance(raw_sp, OfflineSpotipyClient)
                and callable(getattr(raw_sp, "_internal_call", None))
            )
        self._me: UserProfile | None = None

        self.tracks = TracksManager(self)
        self.albums = AlbumsManager(self)
        self.artists = ArtistsManager(self)
        self.shows = ShowsManager(self)
        self.episodes = EpisodesManager(self)
        self.audiobooks = AudiobooksManager(self)
        self.playlists = PlaylistsManager(self)
        self.search = SearchManager(self)
        self.backup = BackupManager(self)

    def close(self) -> None:
        """Close any owned SQLite daily-budget ledger and HTTP session."""
        if self._owns_daily_budget and self.quota.daily_budget is not None:
            self.quota.daily_budget.close()
            self._owns_daily_budget = False
        if self._owns_sp_session:
            raw_sp = (
                self.sp.unwrapped if isinstance(self.sp, QuotaTrackingProxy) else self.sp
            )
            session = getattr(raw_sp, "_session", None)
            if session is not None and callable(getattr(session, "close", None)):
                try:
                    session.close()
                except Exception:
                    pass
            self._owns_sp_session = False

    def __enter__(self) -> SpotifyLibrary:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @classmethod
    def from_oauth(
        cls,
        config: SpotifyAuthConfig,
        *,
        market: str | None = None,
        dry_run: bool = False,
        read_only: bool = False,
        progress: bool | ProgressReporter = False,
        show_quota: bool = False,
        quota_limit: int = DEFAULT_QUOTA_WINDOW_LIMIT,
        quota_window: float = DEFAULT_QUOTA_WINDOW_SECONDS,
        session_quota: int | None = None,
        throttle: bool = True,
        min_interval: float = DEFAULT_MIN_CALL_INTERVAL_SECONDS,
        quota_tracker: QuotaTracker | None = None,
        daily_budget: DailyBudgetLedger | bool | str | Path | None = None,
        personal_api: bool | None = None,
    ) -> SpotifyLibrary:
        """Create a :class:`SpotifyLibrary` from a :class:`SpotifyAuthConfig`."""
        sp = create_spotipy_client(config)
        owns_budget = False
        resolved_budget: DailyBudgetLedger | None = None
        try:
            resolved_budget = (
                None
                if quota_tracker is not None
                else _resolve_daily_budget(daily_budget, default_enabled=True)
            )
            owns_budget = resolved_budget is not None and not isinstance(
                daily_budget, DailyBudgetLedger
            )
            lib = cls(
                sp,
                market=market,
                dry_run=dry_run,
                read_only=read_only,
                progress=progress,
                show_quota=show_quota,
                quota_limit=quota_limit,
                quota_window=quota_window,
                session_quota=session_quota,
                throttle=throttle,
                min_interval=min_interval,
                quota_tracker=quota_tracker,
                daily_budget=resolved_budget,
                personal_api=personal_api,
            )
            lib._owns_daily_budget = owns_budget
            lib._owns_sp_session = True
            return lib
        except BaseException:
            if owns_budget and resolved_budget is not None:
                resolved_budget.close()
            session = getattr(sp, "_session", None)
            if session is not None and callable(getattr(session, "close", None)):
                try:
                    session.close()
                except Exception:
                    pass
            raise

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | Path | None = ".env",
        read_only: bool = False,
        dry_run: bool = False,
        market: str | None = None,
        scopes: tuple[str, ...] | list[str] | None = None,
        cache_path: str | None = None,
        open_browser: bool = True,
        show_dialog: bool = False,
        progress: bool | ProgressReporter = False,
        show_quota: bool = False,
        quota_limit: int = DEFAULT_QUOTA_WINDOW_LIMIT,
        quota_window: float = DEFAULT_QUOTA_WINDOW_SECONDS,
        session_quota: int | None = None,
        throttle: bool = True,
        min_interval: float = DEFAULT_MIN_CALL_INTERVAL_SECONDS,
        quota_tracker: QuotaTracker | None = None,
        daily_budget: DailyBudgetLedger | bool | str | Path | None = None,
        personal_api: bool | None = None,
    ) -> SpotifyLibrary:
        """Authenticate using ``SPOTIPY_*`` environment variables or a ``.env`` file."""
        config = SpotifyAuthConfig.from_env(
            env_file=env_file,
            read_only=read_only,
            scopes=scopes,
            cache_path=cache_path,
            open_browser=open_browser,
            show_dialog=show_dialog,
        )
        resolved_market = (
            (market.strip() if isinstance(market, str) else "")
            or os.environ.get("SPOTIFY_MARKET", "").strip()
            or None
        )
        return cls.from_oauth(
            config,
            market=resolved_market,
            dry_run=dry_run,
            read_only=read_only,
            progress=progress,
            show_quota=show_quota,
            quota_limit=quota_limit,
            quota_window=quota_window,
            session_quota=session_quota,
            throttle=throttle,
            min_interval=min_interval,
            quota_tracker=quota_tracker,
            daily_budget=daily_budget,
            personal_api=personal_api,
        )

    @classmethod
    def from_backup(
        cls,
        backup_path: str | Path | None = None,
        *,
        auto_save: bool = True,
        dry_run: bool = False,
        read_only: bool = False,
        market: str | None = None,
        progress: bool | ProgressReporter = False,
    ) -> SpotifyLibrary:
        """Load a :class:`SpotifyLibrary` completely offline from a JSON backup.

        If ``backup_path`` is a directory or omitted, automatically selects the
        latest snapshot JSON file in ``backups/`` (or ``SPOTIFY_BACKUP_PATH`` /
        ``SPOTIFY_BACKUP_DIR``). Makes zero Spotify API calls.
        """
        reporter = create_progress_reporter(progress)
        resolved = find_latest_backup(backup_path)
        sp = OfflineSpotipyClient(resolved, auto_save=auto_save, progress=reporter)
        return cls(
            sp,
            market=market,
            dry_run=dry_run,
            read_only=read_only,
            progress=reporter,
        )

    @property
    def is_offline(self) -> bool:
        """Return True if this client is backed by an offline JSON snapshot."""
        return isinstance(self.sp, OfflineSpotipyClient)

    @property
    def backup_path(self) -> Path | None:
        """Return the active JSON backup file path when running offline."""
        if isinstance(self.sp, OfflineSpotipyClient):
            return self.sp.backup_path
        return None

    def save_offline(self, output_path: str | Path | None = None) -> Path:
        """Explicitly persist offline changes to disk (useful when ``auto_save=False``)."""
        if not isinstance(self.sp, OfflineSpotipyClient):
            raise RuntimeError("save_offline() is only available in offline mode.")
        return self.sp.save(output_path=output_path)

    @property
    def me(self) -> UserProfile:
        """Return the cached authenticated user profile."""
        if self._me is None:
            self._me = UserProfile.from_api(self.sp.current_user())
        return self._me

    @property
    def user_id(self) -> str:
        """Return the authenticated user's Spotify ID."""
        return self.me.id

    def refresh_profile(self) -> UserProfile:
        """Re-fetch and cache the authenticated user's profile."""
        self._me = UserProfile.from_api(self.sp.current_user())
        return self._me

    @contextmanager
    def dry_run_mode(self, enabled: bool = True) -> Iterator[SpotifyLibrary]:
        """Temporarily enable (or disable) dry-run mode inside a ``with`` block."""
        previous = self.dry_run
        self.dry_run = enabled
        try:
            yield self
        finally:
            self.dry_run = previous

    @contextmanager
    def deferred_save(self) -> Iterator[SpotifyLibrary]:
        """Batch offline mutations into a single backup JSON write (no-op when online)."""
        if isinstance(self.sp, OfflineSpotipyClient):
            with self.sp.deferred_save():
                yield self
        else:
            yield self

    def summary(self, *, include_audiobooks: bool = True) -> LibrarySummary:
        """Return a fast overview of item counts across the entire library."""
        total_steps = 7 if include_audiobooks else 6
        with self.progress.task(
            "Collecting library summary", total=total_steps, unit="sections"
        ) as task:
            user = self.me
            saved_tracks = self.tracks.count()
            task.advance(1)
            saved_albums = self.albums.count()
            task.advance(1)
            followed_artists = self.artists.count()
            task.advance(1)
            all_playlists = self.playlists.list()
            owned_count = sum(1 for pl in all_playlists if pl.owner_id == user.id)
            task.advance(1)
            saved_shows = self.shows.count()
            task.advance(1)
            saved_episodes = self.episodes.count()
            task.advance(1)

            audiobook_count = 0
            if include_audiobooks:
                from .exceptions import AuthenticationError, RateLimitError

                try:
                    audiobook_count = self.audiobooks.count()
                except (RateLimitError, AuthenticationError):
                    raise
                except Exception:
                    audiobook_count = 0
                task.advance(1)

        return LibrarySummary(
            user=user,
            saved_tracks=saved_tracks,
            saved_albums=saved_albums,
            followed_artists=followed_artists,
            playlists=len(all_playlists),
            owned_playlists=owned_count,
            saved_shows=saved_shows,
            saved_episodes=saved_episodes,
            saved_audiobooks=audiobook_count,
        )

    DEFAULT_STATUS_ARTIST_ID = "2BQWHuvxG4kMYnfghdaCIy"  # Fox Stevenson
    DEFAULT_STATUS_PLAYLIST_ID = "5598jjd11zLOzDSs95F4Ws"  # Fox Stevenson Complete Collection

    def api_status(
        self,
        *,
        buckets: tuple[str, ...] | list[str] | None = None,
        playlist_id: str | None = None,
        artist_id: str | None = None,
        check_artist_albums: bool = True,
    ) -> list[dict[str, Any]]:
        """Probe Spotify Web API endpoint buckets with 1 lightweight call each and zero retries.

        Probing a rate-limited endpoint does not reset Spotify's Retry-After countdown;
        each bucket is called at most once so you can inspect which buckets are open
        and the exact remaining cooldown on any locked bucket.
        """
        import time
        from datetime import datetime, timedelta, timezone

        from .exceptions import RateLimitError, SpotifyLibraryError
        from .quota import _extract_rate_limit_info, _format_retry_after
        from .utils import normalize_id

        if self.is_offline:
            raise SpotifyLibraryError(
                "api_status() checks live Spotify Web API endpoints; re-run with --online."
            )

        valid_buckets = (
            "profile",
            "library",
            "search",
            "saved_tracks",
            "playlists",
            "playlist_items",
            "catalog",
            "artist_albums",
        )
        if buckets:
            selected = list(dict.fromkeys(b.strip().lower() for b in buckets if b.strip()))
            invalid = [b for b in selected if b not in valid_buckets]
            if invalid:
                raise ValueError(
                    f"Unknown bucket(s): {', '.join(invalid)}. "
                    f"Valid choices: {', '.join(valid_buckets)}"
                )
        else:
            selected = ["profile", "search", "saved_tracks", "playlists", "playlist_items"]
            if check_artist_albums:
                selected.append("artist_albums")

        resolved_pl_id: str = normalize_id(
            playlist_id or self.DEFAULT_STATUS_PLAYLIST_ID, expected_type="playlist"
        )
        resolved_artist_id: str = normalize_id(
            artist_id or self.DEFAULT_STATUS_ARTIST_ID, expected_type="artist"
        )

        prev_retries = self.quota.max_rate_limit_retries
        prev_server_retries = self.quota.max_server_error_retries
        prev_throttle = self.quota.throttle
        prev_enforce_daily = self.quota.enforce_daily_budget
        prev_bypass_lockouts = self.quota.bypass_lockouts
        self.quota.max_rate_limit_retries = 0
        self.quota.max_server_error_retries = 0
        self.quota.throttle = False
        self.quota.enforce_daily_budget = False
        self.quota.bypass_lockouts = True

        results: list[dict[str, Any]] = []
        probe_to_budget_bucket = {
            "profile": "library",
            "library": "library",
            "search": "search",
            "saved_tracks": "library",
            "playlists": "playlists",
            "playlist_items": "playlists",
            "catalog": "catalog",
            "artist_albums": "artist_albums",
        }

        def _daily_info(probe_bucket: str) -> tuple[int | None, int | None]:
            if self.quota.daily_budget is None:
                return None, None
            b_key = probe_to_budget_bucket.get(probe_bucket, probe_bucket)
            info = self.quota.daily_budget.bucket_summary(b_key)
            return int(info["used"]), int(info["limit"])

        def _probe(bucket: str, endpoint_label: str, fn: Any) -> Any:
            started = time.monotonic()
            try:
                payload = fn()
                latency_ms = round((time.monotonic() - started) * 1000.0, 1)
                d_used, d_limit = _daily_info(bucket)
                results.append(
                    {
                        "bucket": bucket,
                        "endpoint": endpoint_label,
                        "status": "ok",
                        "http_status": 200,
                        "retry_after_seconds": None,
                        "retry_after_human": None,
                        "available_at_utc": None,
                        "reason": None,
                        "latency_ms": latency_ms,
                        "daily_used": d_used,
                        "daily_limit": d_limit,
                        "detail": "OK",
                    }
                )
                return payload
            except Exception as exc:
                latency_ms = round((time.monotonic() - started) * 1000.0, 1)
                d_used, d_limit = _daily_info(bucket)
                if isinstance(exc, RateLimitError):
                    retry_s = exc.retry_after
                    reason = exc.reason or "rate_limited"
                    avail_utc = (
                        (datetime.now(timezone.utc) + timedelta(seconds=retry_s)).isoformat()
                        if retry_s is not None
                        else None
                    )
                    results.append(
                        {
                            "bucket": bucket,
                            "endpoint": endpoint_label,
                            "status": "rate_limited",
                            "http_status": 429,
                            "retry_after_seconds": retry_s,
                            "retry_after_human": (
                                _format_retry_after(retry_s) if retry_s is not None else None
                            ),
                            "available_at_utc": avail_utc,
                            "reason": reason,
                            "latency_ms": latency_ms,
                            "daily_used": d_used,
                            "daily_limit": d_limit,
                            "detail": str(exc),
                        }
                    )
                    return None

                is_429, retry_s, reason = _extract_rate_limit_info(exc)
                if is_429:
                    avail_utc = (
                        (datetime.now(timezone.utc) + timedelta(seconds=retry_s)).isoformat()
                        if retry_s is not None
                        else None
                    )
                    results.append(
                        {
                            "bucket": bucket,
                            "endpoint": endpoint_label,
                            "status": "rate_limited",
                            "http_status": 429,
                            "retry_after_seconds": retry_s,
                            "retry_after_human": (
                                _format_retry_after(retry_s) if retry_s is not None else None
                            ),
                            "available_at_utc": avail_utc,
                            "reason": reason or "rate_limited",
                            "latency_ms": latency_ms,
                            "daily_used": d_used,
                            "daily_limit": d_limit,
                            "detail": str(exc),
                        }
                    )
                    return None

                http_status = getattr(exc, "http_status", None)
                results.append(
                    {
                        "bucket": bucket,
                        "endpoint": endpoint_label,
                        "status": "error",
                        "http_status": http_status,
                        "retry_after_seconds": None,
                        "retry_after_human": None,
                        "available_at_utc": None,
                        "reason": getattr(exc, "reason", None),
                        "latency_ms": latency_ms,
                        "daily_used": d_used,
                        "daily_limit": d_limit,
                        "detail": str(exc),
                    }
                )
                return None

        try:
            for bucket in selected:
                if bucket == "profile":
                    _probe("profile", "GET /me", lambda: self.sp.current_user())
                elif bucket == "library":
                    _probe(
                        "library",
                        "GET /me/tracks",
                        lambda: self.sp.current_user_saved_tracks(limit=1, offset=0),
                    )
                elif bucket == "search":
                    _probe(
                        "search",
                        "GET /search",
                        lambda: self.sp.search(q="a", type="track", limit=1),
                    )
                elif bucket == "saved_tracks":
                    _probe(
                        "saved_tracks",
                        "GET /me/tracks",
                        lambda: self.sp.current_user_saved_tracks(limit=1, offset=0),
                    )
                elif bucket == "playlists":
                    _probe(
                        "playlists",
                        "GET /me/playlists",
                        lambda: self.sp.current_user_playlists(limit=1, offset=0),
                    )
                elif bucket == "playlist_items":
                    if self.personal_api:
                        probe_fn = lambda pid=resolved_pl_id: self.sp._get(
                            f"playlists/{pid}/items",
                            limit=1,
                            offset=0,
                            additional_types="track,episode",
                        )
                    else:
                        probe_fn = lambda pid=resolved_pl_id: self.sp.playlist_items(
                            pid, limit=1, offset=0
                        )
                    _probe("playlist_items", f"GET /playlists/{resolved_pl_id}/items", probe_fn)
                elif bucket == "catalog":
                    _probe(
                        "catalog",
                        f"GET /artists/{resolved_artist_id}",
                        lambda aid=resolved_artist_id: self.sp.artist(aid),
                    )
                elif bucket == "artist_albums":
                    _probe(
                        "artist_albums",
                        f"GET /artists/{resolved_artist_id}/albums",
                        lambda aid=resolved_artist_id: self.sp.artist_albums(
                            aid, album_type="album", limit=1, offset=0
                        ),
                    )
        finally:
            self.quota.max_rate_limit_retries = prev_retries
            self.quota.max_server_error_retries = prev_server_retries
            self.quota.throttle = prev_throttle
            self.quota.enforce_daily_budget = prev_enforce_daily
            self.quota.bypass_lockouts = prev_bypass_lockouts

        return results
