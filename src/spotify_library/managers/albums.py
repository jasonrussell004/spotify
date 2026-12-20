"""Manager for the user's Saved Albums."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..models import Album, OperationResult, SavedAlbum, Track
from ..utils import matches_query, normalize_id, normalize_ids
from .base import BaseManager


class AlbumsManager(BaseManager):
    """View, inspect, save, and remove albums in the user's library."""

    MAX_PAGE_SIZE = 50
    # Spotify Web API limits album save/remove/contains batches to 20 IDs.
    MAX_BATCH_SIZE = 20

    def iter_saved(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
    ) -> Iterator[SavedAlbum]:
        """Stream saved albums across all pages."""
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"limit": page_limit, "offset": page_offset}
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.current_user_saved_albums(**kwargs)

        for raw in self._iter_offset_pages(
            fetch,
            page_size=self.MAX_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching saved albums",
        ):
            yield SavedAlbum.from_api(raw)

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
        query: str | None = None,
        artist: str | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[SavedAlbum], bool] | None = None,
    ) -> list[SavedAlbum]:
        """Return saved albums, optionally filtered and sorted."""
        key_map: dict[str, Callable[[SavedAlbum], Any]] = {
            "added_at": lambda sa: self._timestamp_sort_key(
                sa.added_at, missing_last=False
            ),
            "name": lambda sa: sa.album.name.lower(),
            "artist": lambda sa: sa.album.artists_display.lower(),
            "release_date": lambda sa: sa.album.release_date or "",
            "total_tracks": lambda sa: sa.album.total_tracks,
        }
        if sort_by and sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(
                f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
            )
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            any(v is not None for v in (query, artist, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        albums = list(self.iter_saved(limit=fetch_limit, offset=offset, market=market))

        if query:
            albums = [
                sa
                for sa in albums
                if matches_query(query, sa.album.name, sa.album.artists_display)
            ]
        if artist:
            albums = [
                sa for sa in albums if matches_query(artist, sa.album.artists_display)
            ]
        if predicate is not None:
            albums = [sa for sa in albums if predicate(sa)]

        if sort_by:
            albums.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            albums.reverse()

        if needs_full_fetch and limit is not None:
            albums = albums[: max(0, limit)]
        return albums

    def count(self) -> int:
        """Return total number of saved albums using a single API call."""
        page = self._sp.current_user_saved_albums(limit=1, offset=0) or {}
        return int(page.get("total") or 0)

    def get(self, album_ref: Any, *, market: str | None = None) -> Album:
        """Fetch metadata for a single album."""
        album_id = normalize_id(album_ref, expected_type="album")
        resolved_market = market if market is not None else self._market
        kwargs: dict[str, Any] = {}
        if resolved_market:
            kwargs["market"] = resolved_market
        return Album.from_api(self._sp.album(album_id, **kwargs))

    def tracks(
        self,
        album_ref: Any,
        *,
        limit: int | None = None,
        market: str | None = None,
    ) -> list[Track]:
        """Return all tracks belonging to a given album."""
        album_id = normalize_id(album_ref, expected_type="album")
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"limit": page_limit, "offset": page_offset}
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.album_tracks(album_id, **kwargs)

        return [
            Track.from_api(raw)
            for raw in self._iter_offset_pages(
                fetch, page_size=self.MAX_PAGE_SIZE, limit=limit
            )
        ]

    def contains(self, album_refs: Iterable[Any]) -> dict[str, bool]:
        """Check whether each album is saved in the user's library."""
        ids = normalize_ids(album_refs, expected_type="album")
        return self._library_contains(
            "album",
            ids,
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_checker=lambda batch: self._sp.current_user_saved_albums_contains(
                albums=batch
            ),
        )

    def is_saved(self, album_ref: Any) -> bool:
        album_id = normalize_id(album_ref, expected_type="album")
        return self.contains([album_id]).get(album_id, False)

    def add(
        self,
        album_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Save one or more albums to the user's library."""
        ids = normalize_ids(album_refs, expected_type="album")
        return self._library_mutate(
            "album",
            ids,
            method="put",
            action="add",
            resource="saved_albums",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_albums_add(
                albums=batch
            ),
            dry_run=dry_run,
        )

    def remove(
        self,
        album_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove one or more albums from the user's library."""
        ids = normalize_ids(album_refs, expected_type="album")
        return self._library_mutate(
            "album",
            ids,
            method="delete",
            action="remove",
            resource="saved_albums",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_albums_delete(
                albums=batch
            ),
            dry_run=dry_run,
        )
