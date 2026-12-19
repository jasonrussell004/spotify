"""Search manager for discovering Spotify tracks, albums, artists, shows, episodes, and playlists."""

from __future__ import annotations

from typing import Any

from ..models import Album, Artist, Audiobook, Episode, Playlist, Show, Track
from .base import BaseManager


class SearchManager(BaseManager):
    """Typed search helpers wrapping ``spotipy.Spotify.search``."""

    MAX_PAGE_SIZE = 10
    MAX_QUERY_LENGTH = 250
    MAX_OFFSET_PLUS_LIMIT = 1000

    @classmethod
    def _sanitize_query(cls, query: str) -> str:
        """Trim and clamp search query to Spotify's 250-character maximum."""
        cleaned = query.strip()
        if len(cleaned) <= cls.MAX_QUERY_LENGTH:
            return cleaned
        truncated = cleaned[: cls.MAX_QUERY_LENGTH].rsplit(" ", 1)[0].strip()
        return truncated or cleaned[: cls.MAX_QUERY_LENGTH]

    def _search_raw(
        self,
        query: str,
        *,
        entity_type: str,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
        best_match: bool = False,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip() or limit <= 0:
            return []
        safe_query = self._sanitize_query(query)
        resolved_market = market if market is not None else self._market
        plural_key = f"{entity_type}s"
        collected: list[dict[str, Any]] = []
        current_offset = max(0, offset)
        remaining = limit

        while remaining > 0 and current_offset < self.MAX_OFFSET_PLUS_LIMIT:
            max_allowed = self.MAX_OFFSET_PLUS_LIMIT - current_offset
            page_limit = min(remaining, self.MAX_PAGE_SIZE, max_allowed)
            if page_limit <= 0:
                break
            kwargs: dict[str, Any] = {
                "q": safe_query,
                "type": entity_type,
                "limit": page_limit,
                "offset": current_offset,
            }
            if resolved_market:
                kwargs["market"] = resolved_market
            if best_match and self._use_personal_api:
                payload = (
                    self._sp._get(
                        "search",
                        best_match="true",
                        **kwargs,
                    )
                    or {}
                )
            else:
                payload = self._sp.search(**kwargs) or {}
            block = payload.get(plural_key) or {}
            raw_items = block.get("items") or []
            raw_len = len(raw_items)
            if raw_len == 0:
                break
            items = [item for item in raw_items if isinstance(item, dict)]
            collected.extend(items)
            remaining -= len(items)
            if not block.get("next") or raw_len < page_limit:
                break
            current_offset += raw_len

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

    def audiobooks(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        market: str | None = None,
    ) -> list[Audiobook]:
        return [
            Audiobook.from_api(raw)
            for raw in self._search_raw(
                query,
                entity_type="audiobook",
                limit=limit,
                offset=offset,
                market=market,
            )
        ]
