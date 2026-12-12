"""Search manager for discovering Spotify tracks, albums, artists, shows, episodes, and playlists."""

from __future__ import annotations

from typing import Any

from ..models import Album, Artist, Episode, Playlist, Show, Track
from .base import BaseManager


class SearchManager(BaseManager):
    """Typed search helpers wrapping ``spotipy.Spotify.search``."""

    def _search_raw(
        self,
        query: str,
        *,
        entity_type: str,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            return []
        resolved_market = market if market is not None else self._market
        kwargs: dict[str, Any] = {
            "q": query.strip(),
            "type": entity_type,
            "limit": max(1, min(limit, 50)),
            "offset": max(0, offset),
        }
        if resolved_market:
            kwargs["market"] = resolved_market
        payload = self._sp.search(**kwargs) or {}
        plural_key = f"{entity_type}s"
        block = payload.get(plural_key) or {}
        return [item for item in (block.get("items") or []) if isinstance(item, dict)]

    def tracks(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Track]:
        return [
            Track.from_api(raw)
            for raw in self._search_raw(
                query, entity_type="track", limit=limit, offset=offset, market=market
            )
        ]

    def albums(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Album]:
        return [
            Album.from_api(raw)
            for raw in self._search_raw(
                query, entity_type="album", limit=limit, offset=offset, market=market
            )
        ]

    def artists(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Artist]:
        return [
            Artist.from_api(raw)
            for raw in self._search_raw(
                query, entity_type="artist", limit=limit, offset=offset, market=market
            )
        ]

    def playlists(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Playlist]:
        return [
            Playlist.from_api(raw)
            for raw in self._search_raw(
                query,
                entity_type="playlist",
                limit=limit,
                offset=offset,
                market=market,
            )
        ]

    def shows(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Show]:
        return [
            Show.from_api(raw)
            for raw in self._search_raw(
                query, entity_type="show", limit=limit, offset=offset, market=market
            )
        ]

    def episodes(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Episode]:
        return [
            Episode.from_api(raw)
            for raw in self._search_raw(
                query,
                entity_type="episode",
                limit=limit,
                offset=offset,
                market=market,
            )
        ]
