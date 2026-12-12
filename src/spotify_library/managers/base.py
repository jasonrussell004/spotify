"""Base manager providing pagination, batching, and dry-run/read-only guards."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import TYPE_CHECKING, Any, TypeVar

from ..exceptions import ReadOnlyModeError
from ..models import OperationResult
from ..utils import chunked

if TYPE_CHECKING:
    from ..client import SpotifyLibrary

T = TypeVar("T")


class BaseManager:
    """Shared base class for all Spotify library resource managers."""

    def __init__(self, library: SpotifyLibrary) -> None:
        self._library = library

    @property
    def _sp(self) -> Any:
        return self._library.sp

    @property
    def _market(self) -> str | None:
        return self._library.market

    def _effective_dry_run(self, dry_run: bool | None) -> bool:
        return self._library.dry_run if dry_run is None else dry_run

    def _ensure_writable(self, action: str, dry_run: bool | None) -> bool:
        """Validate write permissions and return the resolved ``dry_run`` flag."""
        is_dry_run = self._effective_dry_run(dry_run)
        if self._library.read_only and not is_dry_run:
            raise ReadOnlyModeError(
                f"Cannot perform '{action}' while SpotifyLibrary is in read_only mode. "
                "Re-initialize with read_only=False or pass dry_run=True to preview."
            )
        return is_dry_run

    def _iter_offset_pages(
        self,
        fetch_page: Callable[[int, int], dict[str, Any]],
        *,
        page_size: int = 50,
        limit: int | None = None,
        offset: int = 0,
    ) -> Iterator[dict[str, Any]]:
        """Yield raw items across an offset-paginated Spotify endpoint."""
        yielded = 0
        current_offset = max(0, offset)

        while True:
            remaining = None if limit is None else max(0, limit - yielded)
            if remaining == 0:
                break
            request_limit = page_size if remaining is None else min(page_size, remaining)
            page = fetch_page(request_limit, current_offset) or {}
            items = page.get("items") or []
            if not items:
                break

            for item in items:
                if item is None:
                    continue
                yield item
                yielded += 1
                if limit is not None and yielded >= limit:
                    return

            if not page.get("next") or len(items) < request_limit:
                break
            current_offset += len(items)

    def _batch_mutate(
        self,
        item_ids: list[str],
        *,
        batch_size: int,
        action: str,
        resource: str,
        executor: Callable[[list[str]], Any],
        dry_run: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> OperationResult:
        """Run a batched mutation with dry-run & read-only enforcement."""
        is_dry_run = self._ensure_writable(f"{action} {resource}", dry_run)
        batches = list(chunked(item_ids, batch_size)) if item_ids else []
        if not is_dry_run:
            for batch in batches:
                executor(batch)
        return OperationResult(
            action=action,
            resource=resource,
            item_ids=item_ids,
            dry_run=is_dry_run,
            batches=len(batches),
            details=details or {},
        )

    def _batch_contains(
        self,
        item_ids: Iterable[str],
        *,
        batch_size: int,
        checker: Callable[[list[str]], list[bool]],
    ) -> dict[str, bool]:
        """Run a batched membership check returning ``{id: bool}``."""
        id_list = list(item_ids)
        results: dict[str, bool] = {}
        for batch in chunked(id_list, batch_size):
            flags = checker(batch) or []
            for item_id, flag in zip(batch, flags):
                results[item_id] = bool(flag)
        return results
