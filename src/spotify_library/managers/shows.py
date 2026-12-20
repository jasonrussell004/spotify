"""Manager for the user's Saved Shows (Podcasts)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..models import Episode, OperationResult, SavedShow, Show
from ..utils import matches_query, normalize_id, normalize_ids
from .base import BaseManager


class ShowsManager(BaseManager):
    """View, inspect, save, and remove podcast shows."""

    MAX_PAGE_SIZE = 50
    MAX_BATCH_SIZE = 50

    def iter_saved(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
    ) -> Iterator[SavedShow]:
        """Stream saved podcast shows across all pages."""
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"limit": page_limit, "offset": page_offset}
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.current_user_saved_shows(**kwargs)

        for raw in self._iter_offset_pages(
            fetch,
            page_size=self.MAX_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching saved shows",
        ):
            yield SavedShow.from_api(raw)

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
        query: str | None = None,
        publisher: str | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[SavedShow], bool] | None = None,
    ) -> list[SavedShow]:
        """Return saved shows, optionally filtered and sorted."""
        key_map: dict[str, Callable[[SavedShow], Any]] = {
            "added_at": lambda ss: self._timestamp_sort_key(
                ss.added_at, missing_last=False
            ),
            "name": lambda ss: ss.show.name.lower(),
            "publisher": lambda ss: ss.show.publisher.lower(),
            "total_episodes": lambda ss: ss.show.total_episodes,
        }
        if sort_by and sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(
                f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
            )
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            any(v is not None for v in (query, publisher, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        shows = list(self.iter_saved(limit=fetch_limit, offset=offset, market=market))

        if query:
            shows = [
                ss
                for ss in shows
                if matches_query(query, ss.show.name, ss.show.publisher, ss.show.description)
            ]
        if publisher:
            shows = [ss for ss in shows if matches_query(publisher, ss.show.publisher)]
        if predicate is not None:
            shows = [ss for ss in shows if predicate(ss)]

        if sort_by:
            shows.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            shows.reverse()

        if needs_full_fetch and limit is not None:
            shows = shows[: max(0, limit)]
        return shows

    def count(self) -> int:
        """Return total number of saved shows using a single API call."""
        page = self._sp.current_user_saved_shows(limit=1, offset=0) or {}
        return int(page.get("total") or 0)

    def get(self, show_ref: Any, *, market: str | None = None) -> Show:
        """Fetch metadata for a single show."""
        show_id = normalize_id(show_ref, expected_type="show")
        resolved_market = market if market is not None else self._market
        kwargs: dict[str, Any] = {}
        if resolved_market:
            kwargs["market"] = resolved_market
        return Show.from_api(self._sp.show(show_id, **kwargs))

    def episodes(
        self,
        show_ref: Any,
        *,
        limit: int | None = None,
        market: str | None = None,
        include_chapters: bool = False,
    ) -> list[Episode]:
        """List episodes belonging to a given show.

        Per Spotify's Dec 2026 Web API docs, ``GET /shows/{id}/episodes`` can
        include audiobook ``chapter`` items alongside podcast ``episode`` items;
        chapters are filtered out unless ``include_chapters=True``.
        """
        show_id = normalize_id(show_ref, expected_type="show")
        if limit is not None and limit <= 0:
            return []
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"limit": page_limit, "offset": page_offset}
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.show_episodes(show_id, **kwargs)

        items = self._iter_offset_pages(
            fetch, page_size=self.MAX_PAGE_SIZE, limit=None if not include_chapters else limit
        )
        episodes: list[Episode] = []
        for raw in items:
            if not include_chapters and (raw.get("type") or "").lower() == "chapter":
                continue
            episodes.append(Episode.from_api(raw))
            if limit is not None and len(episodes) >= limit:
                break
        return episodes

    def contains(self, show_refs: Iterable[Any]) -> dict[str, bool]:
        """Check whether each show is saved in the user's library."""
        ids = normalize_ids(show_refs, expected_type="show")
        return self._library_contains(
            "show",
            ids,
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_checker=lambda batch: self._sp.current_user_saved_shows_contains(
                shows=batch
            ),
        )

    def is_saved(self, show_ref: Any) -> bool:
        show_id = normalize_id(show_ref, expected_type="show")
        return self.contains([show_id]).get(show_id, False)

    def add(
        self,
        show_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Save one or more podcast shows to the user's library."""
        ids = normalize_ids(show_refs, expected_type="show")
        return self._library_mutate(
            "show",
            ids,
            method="put",
            action="add",
            resource="saved_shows",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_shows_add(
                shows=batch
            ),
            dry_run=dry_run,
        )

    def remove(
        self,
        show_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove one or more podcast shows from the user's library."""
        ids = normalize_ids(show_refs, expected_type="show")
        return self._library_mutate(
            "show",
            ids,
            method="delete",
            action="remove",
            resource="saved_shows",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_shows_delete(
                shows=batch
            ),
            dry_run=dry_run,
        )
