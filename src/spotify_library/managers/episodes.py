"""Manager for the user's Saved Episodes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..models import Episode, OperationResult, SavedEpisode
from ..utils import matches_query, normalize_id, normalize_ids
from .base import BaseManager


class EpisodesManager(BaseManager):
    """View, filter, save, and remove podcast episodes."""

    MAX_PAGE_SIZE = 50
    MAX_BATCH_SIZE = 50

    def iter_saved(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
    ) -> Iterator[SavedEpisode]:
        """Stream saved episodes across all pages."""
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            kwargs: dict[str, Any] = {"limit": page_limit, "offset": page_offset}
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.current_user_saved_episodes(**kwargs)

        for raw in self._iter_offset_pages(
            fetch,
            page_size=self.MAX_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching saved episodes",
        ):
            yield SavedEpisode.from_api(raw)

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
        query: str | None = None,
        show: str | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[SavedEpisode], bool] | None = None,
    ) -> list[SavedEpisode]:
        """Return saved episodes, optionally filtered and sorted."""
        key_map: dict[str, Callable[[SavedEpisode], Any]] = {
            "added_at": lambda se: self._timestamp_sort_key(
                se.added_at, missing_last=False
            ),
            "name": lambda se: se.episode.name.lower(),
            "show": lambda se: (se.episode.show_name or "").lower(),
            "release_date": lambda se: se.episode.release_date or "",
            "duration": lambda se: se.episode.duration_ms,
        }
        if sort_by and sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(
                f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
            )
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            any(v is not None for v in (query, show, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        episodes = list(self.iter_saved(limit=fetch_limit, offset=offset, market=market))

        if query:
            episodes = [
                se
                for se in episodes
                if matches_query(
                    query, se.episode.name, se.episode.show_name, se.episode.description
                )
            ]
        if show:
            episodes = [
                se for se in episodes if matches_query(show, se.episode.show_name)
            ]
        if predicate is not None:
            episodes = [se for se in episodes if predicate(se)]

        if sort_by:
            episodes.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            episodes.reverse()

        if needs_full_fetch and limit is not None:
            episodes = episodes[: max(0, limit)]
        return episodes

    def count(self) -> int:
        """Return total number of saved episodes using a single API call."""
        page = self._sp.current_user_saved_episodes(limit=1, offset=0) or {}
        return int(page.get("total") or 0)

    def get(self, episode_ref: Any, *, market: str | None = None) -> Episode:
        """Fetch metadata for a single episode."""
        episode_id = normalize_id(episode_ref, expected_type="episode")
        resolved_market = market if market is not None else self._market
        kwargs: dict[str, Any] = {}
        if resolved_market:
            kwargs["market"] = resolved_market
        return Episode.from_api(self._sp.episode(episode_id, **kwargs))

    def contains(self, episode_refs: Iterable[Any]) -> dict[str, bool]:
        """Check whether each episode is saved in the user's library."""
        ids = normalize_ids(episode_refs, expected_type="episode")
        return self._library_contains(
            "episode",
            ids,
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_checker=lambda batch: self._sp.current_user_saved_episodes_contains(
                episodes=batch
            ),
        )

    def is_saved(self, episode_ref: Any) -> bool:
        episode_id = normalize_id(episode_ref, expected_type="episode")
        return self.contains([episode_id]).get(episode_id, False)

    def add(
        self,
        episode_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Save one or more episodes to the user's library."""
        ids = normalize_ids(episode_refs, expected_type="episode")
        return self._library_mutate(
            "episode",
            ids,
            method="put",
            action="add",
            resource="saved_episodes",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_episodes_add(
                episodes=batch
            ),
            dry_run=dry_run,
        )

    def remove(
        self,
        episode_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove one or more episodes from the user's library."""
        ids = normalize_ids(episode_refs, expected_type="episode")
        return self._library_mutate(
            "episode",
            ids,
            method="delete",
            action="remove",
            resource="saved_episodes",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.current_user_saved_episodes_delete(
                episodes=batch
            ),
            dry_run=dry_run,
        )
