"""Main SpotifyLibrary facade composing every Spotify library resource manager."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .auth import SpotifyAuthConfig, create_spotipy_client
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
        personal_api: bool | None = None,
    ) -> None:
        self.market = market
        self.dry_run = dry_run
        self.read_only = read_only
        self.progress: ProgressReporter = create_progress_reporter(progress)
        self.quota: QuotaTracker = quota_tracker or QuotaTracker(
            window_limit=quota_limit,
            window_seconds=quota_window,
            session_limit=session_quota,
            print_each_call=show_quota,
            throttle=throttle,
            min_interval_seconds=min_interval,
            log_fn=getattr(self.progress, "log", None),
        )
        if isinstance(sp, (OfflineSpotipyClient, QuotaTrackingProxy)):
            self.sp = sp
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
        personal_api: bool | None = None,
    ) -> SpotifyLibrary:
        """Create a :class:`SpotifyLibrary` from a :class:`SpotifyAuthConfig`."""
        sp = create_spotipy_client(config)
        return cls(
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
            personal_api=personal_api,
        )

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
        resolved_market = market or os.environ.get("SPOTIFY_MARKET") or None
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
                try:
                    audiobook_count = self.audiobooks.count()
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
