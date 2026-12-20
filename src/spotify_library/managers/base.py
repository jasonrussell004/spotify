"""Base manager providing pagination, batching, and dry-run/read-only guards."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, TypeVar

from ..exceptions import ReadOnlyModeError
from ..models import OperationResult
from ..utils import chunked

if TYPE_CHECKING:
    from ..client import SpotifyLibrary

T = TypeVar("T")


class BaseManager:
    """Shared base class for all Spotify library resource managers."""

    MAX_PERSONAL_LIBRARY_BATCH = 40

    @staticmethod
    def _timestamp_sort_key(
        ts: str | None, *, missing_last: bool = False
    ) -> tuple[int, float, str]:
        """Convert an ISO-8601 timestamp into an instant-aware comparable key."""
        cleaned = (ts or "").strip()
        if not cleaned:
            return (2, float("inf"), "") if missing_last else (0, float("-inf"), "")
        try:
            dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return (1, dt.timestamp(), "")
        except ValueError:
            return (1, float("inf") if missing_last else float("-inf"), cleaned)

    def __init__(self, library: SpotifyLibrary) -> None:
        self._library = library

    @property
    def _sp(self) -> Any:
        return self._library.sp

    @property
    def _market(self) -> str | None:
        return self._library.market

    @property
    def _progress(self) -> Any:
        return self._library.progress

    @property
    def _use_personal_api(self) -> bool:
        return bool(getattr(self._library, "personal_api", False))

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
        progress_label: str | None = None,
        include_none: bool = False,
    ) -> Iterator[Any]:
        """Yield raw items across an offset-paginated Spotify endpoint."""
        if limit is not None and limit <= 0:
            return
        yielded = 0
        current_offset = max(0, offset)
        known_total: int | None = None

        if progress_label:
            with self._progress.task(progress_label, total=limit) as task:
                while True:
                    remaining = None if limit is None else max(0, limit - yielded)
                    if remaining == 0:
                        break
                    request_limit = (
                        page_size if remaining is None else min(page_size, remaining)
                    )
                    page = fetch_page(request_limit, current_offset) or {}
                    if known_total is None and page.get("total") is not None:
                        available = max(0, int(page["total"]) - max(0, offset))
                        known_total = (
                            min(available, limit) if limit is not None else available
                        )
                        task.update(total=known_total)

                    items = page.get("items") or []
                    if not items:
                        break

                    for item in items:
                        if item is None and not include_none:
                            continue
                        yield item
                        yielded += 1
                        task.advance(1)
                        if limit is not None and yielded >= limit:
                            return

                    if not page.get("next") or len(items) < request_limit:
                        break
                    current_offset += len(items)
            return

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
                if item is None and not include_none:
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
        if not is_dry_run and batches:
            label = f"{action.replace('_', ' ').capitalize()} {resource.replace('_', ' ')}"
            with self._library.deferred_save(), self._progress.task(
                label, total=len(item_ids)
            ) as task:
                for batch in batches:
                    executor(batch)
                    task.advance(len(batch))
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
        progress_label: str | None = None,
    ) -> dict[str, bool]:
        """Run a batched membership check returning ``{id: bool}``."""
        id_list = list(item_ids)
        results: dict[str, bool] = {}
        batches = list(chunked(id_list, batch_size)) if id_list else []
        if progress_label and len(batches) > 1:
            with self._progress.task(progress_label, total=len(id_list)) as task:
                for batch in batches:
                    flags = checker(batch) or []
                    for item_id, flag in zip(batch, flags):
                        results[item_id] = bool(flag)
                    task.advance(len(batch))
            return results

        for batch in batches:
            flags = checker(batch) or []
            for item_id, flag in zip(batch, flags):
                results[item_id] = bool(flag)
        return results

    def _library_contains(
        self,
        entity_type: str,
        item_ids: list[str],
        *,
        legacy_batch_size: int,
        legacy_checker: Callable[[list[str]], list[bool]],
    ) -> dict[str, bool]:
        """Check library membership via Personal API ``GET /me/library/contains`` (max 40 URIs) or legacy fallback."""
        if self._use_personal_api:
            return self._batch_contains(
                item_ids,
                batch_size=self.MAX_PERSONAL_LIBRARY_BATCH,
                checker=lambda batch: self._sp._get(
                    "me/library/contains",
                    uris=",".join(f"spotify:{entity_type}:{item_id}" for item_id in batch),
                ),
            )
        return self._batch_contains(
            item_ids,
            batch_size=legacy_batch_size,
            checker=legacy_checker,
        )

    def _library_mutate(
        self,
        entity_type: str,
        item_ids: list[str],
        *,
        method: str,
        action: str,
        resource: str,
        legacy_batch_size: int,
        legacy_executor: Callable[[list[str]], Any],
        dry_run: bool | None = None,
        details: dict[str, Any] | None = None,
    ) -> OperationResult:
        """Save/remove library items via Personal API ``PUT/DELETE /me/library`` (max 40 URIs) or legacy fallback."""
        if self._use_personal_api:
            http_fn = self._sp._put if method == "put" else self._sp._delete
            return self._batch_mutate(
                item_ids,
                batch_size=self.MAX_PERSONAL_LIBRARY_BATCH,
                action=action,
                resource=resource,
                executor=lambda batch: http_fn(
                    "me/library",
                    uris=",".join(f"spotify:{entity_type}:{item_id}" for item_id in batch),
                ),
                dry_run=dry_run,
                details=details,
            )
        return self._batch_mutate(
            item_ids,
            batch_size=legacy_batch_size,
            action=action,
            resource=resource,
            executor=legacy_executor,
            dry_run=dry_run,
            details=details,
        )
