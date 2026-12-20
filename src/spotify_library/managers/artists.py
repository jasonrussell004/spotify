"""Manager for the user's Followed Artists."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..models import Artist, OperationResult
from ..utils import matches_query, normalize_id, normalize_ids
from .base import BaseManager


class ArtistsManager(BaseManager):
    """View, filter, follow, and unfollow artists."""

    MAX_PAGE_SIZE = 50
    MAX_BATCH_SIZE = 50

    def iter_followed(self, *, limit: int | None = None) -> Iterator[Artist]:
        """Stream followed artists using Spotify's cursor-based pagination."""
        if limit is not None and limit <= 0:
            return
        yielded = 0
        after: str | None = None
        seen_cursors: set[str] = set()
        known_total: int | None = None

        with self._progress.task("Fetching followed artists", total=limit) as task:
            while True:
                remaining = None if limit is None else max(0, limit - yielded)
                if remaining == 0:
                    break
                request_limit = (
                    self.MAX_PAGE_SIZE
                    if remaining is None
                    else min(self.MAX_PAGE_SIZE, remaining)
                )
                payload = self._sp.current_user_followed_artists(
                    limit=request_limit, after=after
                )
                artists_block = (payload or {}).get("artists") or {}
                if known_total is None and artists_block.get("total") is not None:
                    available = int(artists_block["total"])
                    known_total = (
                        min(available, limit) if limit is not None else available
                    )
                    task.update(total=known_total)

                items = artists_block.get("items") or []
                if not items:
                    break

                for raw in items:
                    if raw is None:
                        continue
                    yield Artist.from_api(raw)
                    yielded += 1
                    task.advance(1)
                    if limit is not None and yielded >= limit:
                        return

                cursors = artists_block.get("cursors") or {}
                next_after = cursors.get("after")
                if (
                    not artists_block.get("next")
                    or not next_after
                    or next_after == after
                    or next_after in seen_cursors
                ):
                    break
                seen_cursors.add(next_after)
                after = next_after

    def list(
        self,
        *,
        limit: int | None = None,
        query: str | None = None,
        genre: str | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[Artist], bool] | None = None,
    ) -> list[Artist]:
        """Return followed artists, optionally filtered and sorted."""
        key_map: dict[str, Callable[[Artist], Any]] = {
            "name": lambda a: a.name.lower(),
            "popularity": lambda a: a.popularity or 0,
            "followers": lambda a: a.followers or 0,
        }
        if sort_by and sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(
                f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
            )
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            any(v is not None for v in (query, genre, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        artists = list(self.iter_followed(limit=fetch_limit))

        if query:
            artists = [
                a for a in artists if matches_query(query, a.name, " ".join(a.genres))
            ]
        if genre:
            artists = [a for a in artists if matches_query(genre, " ".join(a.genres))]
        if predicate is not None:
            artists = [a for a in artists if predicate(a)]

        if sort_by:
            artists.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            artists.reverse()

        if needs_full_fetch and limit is not None:
            artists = artists[: max(0, limit)]
        return artists

    def count(self) -> int:
        """Return total number of followed artists using a single API call."""
        payload = self._sp.current_user_followed_artists(limit=1) or {}
        artists_block = payload.get("artists") or {}
        return int(artists_block.get("total") or 0)

    def get(self, artist_ref: Any) -> Artist:
        """Fetch metadata for a single artist."""
        artist_id = normalize_id(artist_ref, expected_type="artist")
        return Artist.from_api(self._sp.artist(artist_id))

    def contains(self, artist_refs: Iterable[Any]) -> dict[str, bool]:
        """Check whether the user follows each artist."""
        ids = normalize_ids(artist_refs, expected_type="artist")
        return self._library_contains(
            "artist",
            ids,
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_checker=lambda batch: self._sp.current_user_following_artists(
                ids=batch
            ),
        )

    def is_following(self, artist_ref: Any) -> bool:
        artist_id = normalize_id(artist_ref, expected_type="artist")
        return self.contains([artist_id]).get(artist_id, False)

    def follow(
        self,
        artist_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Follow one or more artists."""
        ids = normalize_ids(artist_refs, expected_type="artist")
        return self._library_mutate(
            "artist",
            ids,
            method="put",
            action="follow",
            resource="followed_artists",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.user_follow_artists(ids=batch),
            dry_run=dry_run,
        )

    def unfollow(
        self,
        artist_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Unfollow one or more artists."""
        ids = normalize_ids(artist_refs, expected_type="artist")
        return self._library_mutate(
            "artist",
            ids,
            method="delete",
            action="unfollow",
            resource="followed_artists",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=lambda batch: self._sp.user_unfollow_artists(ids=batch),
            dry_run=dry_run,
        )
