"""Search manager for discovering Spotify tracks, albums, artists, shows, episodes, and playlists."""

from __future__ import annotations

from typing import Any

from ..models import Album, Artist, Episode, Playlist, Show, Track
from .base import BaseManager


class SearchManager(BaseManager):
    """Typed search helpers wrapping ``spotipy.Spotify.search``."""

    MAX_PAGE_SIZE = 10

    def _search_raw(
        self,
        query: str,
        *,
        entity_type: str,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip() or limit <= 0:
            return []
        resolved_market = market if market is not None else self._market
        plural_key = f"{entity_type}s"
        collected: list[dict[str, Any]] = []
        current_offset = max(0, offset)
        remaining = limit

        while remaining > 0:
            page_limit = min(remaining, self.MAX_PAGE_SIZE)
            kwargs: dict[str, Any] = {
                "q": query.strip(),
                "type": entity_type,
                "limit": page_limit,
                "offset": current_offset,
            }
            if resolved_market:
                kwargs["market"] = resolved_market
            payload = self._sp.search(**kwargs) or {}
            block = payload.get(plural_key) or {}
            items = [
                item for item in (block.get("items") or []) if isinstance(item, dict)
            ]
            if not items:
                break
            collected.extend(items)
            remaining -= len(items)
            if not block.get("next") or len(items) < page_limit:
                break
            current_offset += len(items)

        return collected[:limit]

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
