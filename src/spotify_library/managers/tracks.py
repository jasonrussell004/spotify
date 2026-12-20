"""Manager for the user's Saved Tracks (Liked Songs)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..models import OperationResult, SavedTrack, Track
from ..utils import matches_query, normalize_id, normalize_ids
from .base import BaseManager


class TracksManager(BaseManager):
    """View, search, filter, add, and remove the user's Saved Tracks."""

    MAX_PAGE_SIZE = 50
    MAX_BATCH_SIZE = 50

    def iter_saved(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
    ) -> Iterator[SavedTrack]:
        """Stream saved tracks one by one across all pages."""
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"limit": page_limit, "offset": page_offset}
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.current_user_saved_tracks(**kwargs)

        for raw in self._iter_offset_pages(
            fetch,
            page_size=self.MAX_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching saved tracks",
        ):
            yield SavedTrack.from_api(raw)

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
        query: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        explicit: bool | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[SavedTrack], bool] | None = None,
    ) -> list[SavedTrack]:
        """Return saved tracks, optionally filtered and sorted.

        ``sort_by`` supports: ``"added_at"``, ``"name"``, ``"artist"``,
        ``"album"``, ``"duration"``, ``"popularity"``, ``"release_date"``.
        """
        sort_key = self._sort_key(sort_by) if sort_by else None
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            any(v is not None for v in (query, artist, album, explicit, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        tracks = list(self.iter_saved(limit=fetch_limit, offset=offset, market=market))

        if query:
            tracks = [
                st
                for st in tracks
                if matches_query(
                    query, st.track.name, st.track.artists_display, st.track.album_name
                )
            ]
        if artist:
            tracks = [
                st for st in tracks if matches_query(artist, st.track.artists_display)
            ]
        if album:
            tracks = [st for st in tracks if matches_query(album, st.track.album_name)]
        if explicit is not None:
            tracks = [st for st in tracks if st.track.explicit is explicit]
        if predicate is not None:
            tracks = [st for st in tracks if predicate(st)]

        if sort_key is not None:
            tracks.sort(key=sort_key, reverse=reverse)
        elif reverse:
            tracks.reverse()

        if needs_full_fetch and limit is not None:
            tracks = tracks[: max(0, limit)]
        return tracks

    def count(self) -> int:
        """Return the total number of saved tracks using a single API call."""
        page = self._sp.current_user_saved_tracks(limit=1, offset=0) or {}
        return int(page.get("total") or 0)

    def get(self, track_ref: Any, *, market: str | None = None) -> Track:
        """Fetch full metadata for a single track by ID, URI, or URL."""
        track_id = normalize_id(track_ref, expected_type="track")
        resolved_market = market if market is not None else self._market
        kwargs: dict[str, Any] = {}
        if resolved_market:
            kwargs["market"] = resolved_market
        return Track.from_api(self._sp.track(track_id, **kwargs))

    def contains(self, track_refs: Iterable[Any]) -> dict[str, bool]:
        """Check whether each track is saved in the user's library."""
        ids = normalize_ids(track_refs, expected_type="track")
        return self._library_contains(
            "track",
            ids,
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_checker=lambda batch: self._sp.current_user_saved_tracks_contains(
                tracks=batch
            ),
        )

    def is_saved(self, track_ref: Any) -> bool:
        """Check whether a single track is saved in the user's library."""
        track_id = normalize_id(track_ref, expected_type="track")
        return self.contains([track_id]).get(track_id, False)

    def add(
        self,
        track_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Save one or more tracks to the user's Liked Songs."""
        ids = normalize_ids(track_refs, expected_type="track")
        return self._library_mutate(
            "track",
            ids,
            method="put",
            action="add",
            resource="saved_tracks",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_tracks_add(
                tracks=batch
            ),
            dry_run=dry_run,
        )

    def remove(
        self,
        track_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove one or more tracks from the user's Liked Songs."""
        ids = normalize_ids(track_refs, expected_type="track")
        return self._library_mutate(
            "track",
            ids,
            method="delete",
            action="remove",
            resource="saved_tracks",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_tracks_delete(
                tracks=batch
            ),
            dry_run=dry_run,
        )

    def remove_matching(
        self,
        *,
        query: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        explicit: bool | None = None,
        predicate: Callable[[SavedTrack], bool] | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove all saved tracks matching the provided filter criteria."""
        has_text_filter = any(
            isinstance(v, str) and bool(v.strip()) for v in (query, artist, album)
        )
        if not has_text_filter and explicit is None and predicate is None:
            raise ValueError(
                "At least one non-empty filter (query, artist, album, explicit, or predicate) "
                "must be provided to remove_matching()."
            )
        self._ensure_writable("remove matching saved tracks", dry_run)
        matches = self.list(
            query=query,
            artist=artist,
            album=album,
            explicit=explicit,
            predicate=predicate,
        )
        return self.remove([st.track.id for st in matches if st.track.id], dry_run=dry_run)

    @staticmethod
    def _sort_key(sort_by: str) -> Callable[[SavedTrack], Any]:
        key_map: dict[str, Callable[[SavedTrack], Any]] = {
            "added_at": lambda st: BaseManager._timestamp_sort_key(
                st.added_at, missing_last=False
            ),
            "name": lambda st: st.track.name.lower(),
            "artist": lambda st: st.track.artists_display.lower(),
            "album": lambda st: (st.track.album_name or "").lower(),
            "duration": lambda st: st.track.duration_ms,
            "popularity": lambda st: st.track.popularity or 0,
            "release_date": lambda st: st.track.release_date or "",
        }
        if sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(f"Unsupported sort_by={sort_by!r}. Choose from: {valid}")
        return key_map[sort_by]
