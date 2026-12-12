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


class SpotifyLibrary:
    """High-level Spotipy framework for viewing and modifying a Spotify library.

    Attach any existing ``spotipy.Spotify`` instance directly, or initialize
    automatically via :meth:`from_env` / :meth:`from_oauth`.

    Example::

        lib = SpotifyLibrary.from_env()
        print(lib.summary())
        liked = lib.tracks.list(artist="Daft Punk")
        lib.playlists.deduplicate("My Mix", dry_run=True)
    """

    def __init__(
        self,
        sp: Any,
        *,
        market: str | None = None,
        dry_run: bool = False,
        read_only: bool = False,
    ) -> None:
        self.sp = sp
        self.market = market
        self.dry_run = dry_run
        self.read_only = read_only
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
    ) -> SpotifyLibrary:
        """Create a :class:`SpotifyLibrary` from a :class:`SpotifyAuthConfig`."""
        sp = create_spotipy_client(config)
        return cls(sp, market=market, dry_run=dry_run, read_only=read_only)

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
        )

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
        user = self.me
        all_playlists = self.playlists.list()
        owned_count = sum(1 for pl in all_playlists if pl.owner_id == user.id)

        audiobook_count = 0
        if include_audiobooks:
            try:
                audiobook_count = self.audiobooks.count()
            except Exception:
                audiobook_count = 0

        return LibrarySummary(
            user=user,
            saved_tracks=self.tracks.count(),
            saved_albums=self.albums.count(),
            followed_artists=self.artists.count(),
            playlists=len(all_playlists),
            owned_playlists=owned_count,
            saved_shows=self.shows.count(),
            saved_episodes=self.episodes.count(),
            saved_audiobooks=audiobook_count,
        )
