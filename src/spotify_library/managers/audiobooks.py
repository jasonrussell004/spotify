"""Manager for the user's Saved Audiobooks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..models import Audiobook, OperationResult
from ..utils import matches_query, normalize_id, normalize_ids
from .base import BaseManager


class AudiobooksManager(BaseManager):
    """View, save, and remove audiobooks in the user's library.

    Uses dedicated Spotipy methods when present and falls back cleanly to
    Spotipy's ``_get`` / ``_put`` / ``_delete`` helpers against Spotify's
    ``/v1/me/audiobooks`` endpoints for full compatibility across versions.
    """

    MAX_PAGE_SIZE = 50
    MAX_BATCH_SIZE = 50

    def _fetch_page(self, limit: int, offset: int) -> dict[str, Any]:
        if hasattr(self._sp, "current_user_saved_audiobooks"):
            return self._sp.current_user_saved_audiobooks(limit=limit, offset=offset)
        return self._sp._get("me/audiobooks", limit=limit, offset=offset)

    def _contains_batch(self, batch: list[str]) -> list[bool]:
        if hasattr(self._sp, "current_user_saved_audiobooks_contains"):
            return self._sp.current_user_saved_audiobooks_contains(audiobooks=batch)
        return self._sp._get("me/audiobooks/contains?ids=" + ",".join(batch))

    def _add_batch(self, batch: list[str]) -> Any:
        if hasattr(self._sp, "current_user_saved_audiobooks_add"):
            return self._sp.current_user_saved_audiobooks_add(audiobooks=batch)
        return self._sp._put("me/audiobooks?ids=" + ",".join(batch))

    def _remove_batch(self, batch: list[str]) -> Any:
        if hasattr(self._sp, "current_user_saved_audiobooks_delete"):
            return self._sp.current_user_saved_audiobooks_delete(audiobooks=batch)
        return self._sp._delete("me/audiobooks?ids=" + ",".join(batch))

    def iter_saved(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> Iterator[Audiobook]:
        """Stream saved audiobooks across all pages."""
        for raw in self._iter_offset_pages(
            self._fetch_page,
            page_size=self.MAX_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching saved audiobooks",
        ):
            # Spotify returns audiobook objects directly in /me/audiobooks items.
            payload = raw.get("audiobook") if isinstance(raw, dict) and "audiobook" in raw else raw
            yield Audiobook.from_api(payload or {})

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        query: str | None = None,
        author: str | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[Audiobook], bool] | None = None,
    ) -> list[Audiobook]:
        """Return saved audiobooks, optionally filtered and sorted."""
        key_map: dict[str, Callable[[Audiobook], Any]] = {
            "name": lambda b: b.name.lower(),
            "publisher": lambda b: b.publisher.lower(),
            "total_chapters": lambda b: b.total_chapters,
        }
        if sort_by and sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(
                f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
            )
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            any(v is not None for v in (query, author, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        books = list(self.iter_saved(limit=fetch_limit, offset=offset))

        if query:
            books = [
                b
                for b in books
                if matches_query(query, b.name, " ".join(b.authors), b.publisher)
            ]
        if author:
            books = [b for b in books if matches_query(author, " ".join(b.authors))]
        if predicate is not None:
            books = [b for b in books if predicate(b)]

        if sort_by:
            books.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            books.reverse()

        if needs_full_fetch and limit is not None:
            books = books[: max(0, limit)]
        return books

    def count(self) -> int:
        """Return total number of saved audiobooks using a single API call."""
        page = self._fetch_page(limit=1, offset=0) or {}
        return int(page.get("total") or 0)

    def get(self, audiobook_ref: Any, *, market: str | None = None) -> Audiobook:
        """Fetch metadata for a single audiobook."""
        book_id = normalize_id(audiobook_ref, expected_type="audiobook")
        resolved_market = market if market is not None else self._market
        if hasattr(self._sp, "get_audiobook"):
            kwargs: dict[str, Any] = {}
            if resolved_market:
                kwargs["market"] = resolved_market
            return Audiobook.from_api(self._sp.get_audiobook(book_id, **kwargs))
        params = {"market": resolved_market} if resolved_market else {}
        return Audiobook.from_api(self._sp._get(f"audiobooks/{book_id}", **params))

    def contains(self, audiobook_refs: Iterable[Any]) -> dict[str, bool]:
        """Check whether each audiobook is saved in the user's library."""
        ids = normalize_ids(audiobook_refs, expected_type="audiobook")
        return self._library_contains(
            "audiobook",
            ids,
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_checker=self._contains_batch,
        )

    def is_saved(self, audiobook_ref: Any) -> bool:
        book_id = normalize_id(audiobook_ref, expected_type="audiobook")
        return self.contains([book_id]).get(book_id, False)

    def add(
        self,
        audiobook_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Save one or more audiobooks to the user's library."""
        ids = normalize_ids(audiobook_refs, expected_type="audiobook")
        return self._library_mutate(
            "audiobook",
            ids,
            method="put",
            action="add",
            resource="saved_audiobooks",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=self._add_batch,
            dry_run=dry_run,
        )

    def remove(
        self,
        audiobook_refs: Iterable[Any],
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove one or more audiobooks from the user's library."""
        ids = normalize_ids(audiobook_refs, expected_type="audiobook")
        return self._library_mutate(
            "audiobook",
            ids,
            method="delete",
            action="remove",
            resource="saved_audiobooks",
            legacy_batch_size=self.MAX_BATCH_SIZE,
            legacy_executor=self._remove_batch,
            dry_run=dry_run,
        )
