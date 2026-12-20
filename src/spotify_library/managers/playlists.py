"""Manager for Spotify Playlists and playlist item operations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from ..cache import UpgradeLookupCache
from ..decisions import (
    DEFER_UPGRADE_REVIEW,
    UpgradeDecisionStore,
    extract_upgrades_from_backup_diff,
)
from ..exceptions import (
    AuthenticationError,
    DailyBudgetExceededError,
    InvalidSpotifyIDError,
    RateLimitError,
    ResourceNotFoundError,
    SpotifyLibraryError,
)
from ..models import (
    Album,
    AlbumUpgradeProposal,
    OperationResult,
    Playlist,
    PlaylistItem,
    Track,
    UnavailableItem,
)
from ..splitter import (
    EXISTING_POLICIES,
    SPLIT_MODES,
    SplitPlan,
    SplitRule,
    TrackMetadata,
    build_split_plan,
    load_metadata_csv,
    load_split_rules,
)
from ..utils import (
    atomic_write_text,
    chunked,
    core_track_name,
    matches_query,
    normalize_id,
    normalize_track_name,
    normalize_uri,
    normalize_uris,
    track_name_similarity,
)
from .base import BaseManager


class PlaylistsManager(BaseManager):
    """View, create, edit, follow/unfollow, deduplicate, sort, and merge playlists."""

    MAX_PLAYLIST_PAGE_SIZE = 50
    MAX_ITEMS_PAGE_SIZE = 100
    MAX_ITEMS_BATCH_SIZE = 100

    def iter_playlists(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> Iterator[Playlist]:
        """Stream all playlists in the current user's library (owned and followed)."""

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            return self._sp.current_user_playlists(limit=page_limit, offset=page_offset)

        seen_ids: set[str] = set()
        for raw in self._iter_offset_pages(
            fetch,
            page_size=self.MAX_PLAYLIST_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching playlists",
        ):
            pl = Playlist.from_api(raw)
            if pl.id and pl.id in seen_ids:
                continue
            if pl.id:
                seen_ids.add(pl.id)
            yield pl

    def list(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
        owned_only: bool = False,
        query: str | None = None,
        sort_by: str | None = None,
        reverse: bool = False,
        predicate: Callable[[Playlist], bool] | None = None,
    ) -> list[Playlist]:
        """Return user playlists, optionally filtered and sorted."""
        key_map: dict[str, Callable[[Playlist], Any]] = {
            "name": lambda p: p.name.lower(),
            "total_tracks": lambda p: p.total_tracks,
            "owner": lambda p: (p.owner_name or "").lower(),
        }
        if sort_by and sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(
                f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
            )
        if limit is not None and limit <= 0:
            return []
        needs_full_fetch = (
            owned_only
            or any(v is not None for v in (query, predicate))
            or sort_by is not None
            or reverse
        )
        fetch_limit = None if needs_full_fetch else limit
        playlists = list(self.iter_playlists(limit=fetch_limit, offset=offset))

        if owned_only:
            me_id = self._library.user_id
            playlists = [p for p in playlists if p.owner_id == me_id]
        if query:
            playlists = [
                p for p in playlists if matches_query(query, p.name, p.description)
            ]
        if predicate is not None:
            playlists = [p for p in playlists if predicate(p)]

        if sort_by:
            playlists.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            playlists.reverse()

        if needs_full_fetch and limit is not None:
            playlists = playlists[: max(0, limit)]
        return playlists

    def count(self) -> int:
        """Return total number of playlists in the user's library."""
        page = self._sp.current_user_playlists(limit=1, offset=0) or {}
        return int(page.get("total") or 0)

    def get(self, playlist_ref: Any, *, market: str | None = None) -> Playlist:
        """Fetch metadata for a single playlist by ID, URI, or URL."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        resolved_market = market if market is not None else self._market
        kwargs: dict[str, Any] = {"additional_types": ("track", "episode")}
        if resolved_market:
            kwargs["market"] = resolved_market
        return Playlist.from_api(self._sp.playlist(playlist_id, **kwargs))

    def find_by_name(
        self,
        name: str,
        *,
        exact: bool = True,
        owned_only: bool = False,
    ) -> list[Playlist]:
        """Find playlists in the user's library matching ``name``."""
        needle = name.strip().lower()
        playlists = self.list(owned_only=owned_only)
        if exact:
            return [p for p in playlists if p.name.strip().lower() == needle]
        return [p for p in playlists if needle in p.name.lower()]

    def iter_items(
        self,
        playlist_ref: Any,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
        show_progress: bool = True,
    ) -> Iterator[PlaylistItem]:
        """Stream all tracks/episodes in a playlist."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        resolved_market = market if market is not None else self._market

        def fetch(page_limit: int, page_offset: int) -> dict[str, Any]:
            if self._use_personal_api:
                params: dict[str, Any] = {
                    "limit": page_limit,
                    "offset": page_offset,
                    "additional_types": "track,episode",
                }
                if resolved_market:
                    params["market"] = resolved_market
                return self._sp._get(f"playlists/{playlist_id}/items", **params)
            kwargs: dict[str, Any] = {
                "limit": page_limit,
                "offset": page_offset,
                "additional_types": ("track", "episode"),
            }
            if resolved_market:
                kwargs["market"] = resolved_market
            return self._sp.playlist_items(playlist_id, **kwargs)

        for idx, raw in enumerate(
            self._iter_offset_pages(
                fetch,
                page_size=self.MAX_ITEMS_PAGE_SIZE,
                limit=limit,
                offset=offset,
                progress_label="Fetching playlist items" if show_progress else None,
                include_none=True,
            ),
            start=max(0, offset),
        ):
            yield PlaylistItem.from_api(raw if isinstance(raw, dict) else {}, position=idx)

    def items(
        self,
        playlist_ref: Any,
        *,
        limit: int | None = None,
        offset: int = 0,
        market: str | None = None,
        show_progress: bool = True,
    ) -> list[PlaylistItem]:
        """Return all items in a playlist."""
        return list(
            self.iter_items(
                playlist_ref,
                limit=limit,
                offset=offset,
                market=market,
                show_progress=show_progress,
            )
        )

    def create(
        self,
        name: str,
        *,
        description: str = "",
        public: bool = False,
        collaborative: bool = False,
        dry_run: bool | None = None,
    ) -> Playlist:
        """Create a new playlist owned by the current user."""
        is_dry_run = self._ensure_writable("create playlist", dry_run)
        if collaborative and public:
            raise ValueError("Spotify collaborative playlists must have public=False.")

        if is_dry_run:
            me_id = self._library.user_id
            return Playlist(
                id="dry-run-playlist",
                name=name,
                uri="spotify:playlist:dry-run-playlist",
                description=description,
                owner_id=me_id,
                owner_name=me_id,
                public=public,
                collaborative=collaborative,
                total_tracks=0,
            )

        if self._use_personal_api:
            raw = self._sp._post(
                "me/playlists",
                payload={
                    "name": name,
                    "public": public,
                    "collaborative": collaborative,
                    "description": description,
                },
            )
            return Playlist.from_api(raw)

        me_id = self._library.user_id
        raw = self._sp.user_playlist_create(
            user=me_id,
            name=name,
            public=public,
            collaborative=collaborative,
            description=description,
        )
        return Playlist.from_api(raw)

    def update_details(
        self,
        playlist_ref: Any,
        *,
        name: str | None = None,
        description: str | None = None,
        public: bool | None = None,
        collaborative: bool | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Update playlist title, description, visibility, or collaborative flag."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("update playlist details", dry_run)
        changes = {
            k: v
            for k, v in (
                ("name", name),
                ("description", description),
                ("public", public),
                ("collaborative", collaborative),
            )
            if v is not None
        }
        if not changes:
            return OperationResult(
                action="update_details",
                resource="playlist",
                item_ids=[playlist_id],
                dry_run=is_dry_run,
                batches=0,
                details={"changes": {}},
            )
        if not is_dry_run:
            self._sp.playlist_change_details(playlist_id, **changes)
        return OperationResult(
            action="update_details",
            resource="playlist",
            item_ids=[playlist_id],
            dry_run=is_dry_run,
            batches=1,
            details={"changes": changes},
        )

    def follow(
        self,
        playlist_ref: Any,
        *,
        public: bool = True,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Follow (add to library) an existing playlist."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("follow playlist", dry_run)
        if not is_dry_run:
            if self._use_personal_api:
                self._sp._put("me/library", uris=f"spotify:playlist:{playlist_id}")
            else:
                self._sp.current_user_follow_playlist(playlist_id, public=public)
        return OperationResult(
            action="follow",
            resource="playlist",
            item_ids=[playlist_id],
            dry_run=is_dry_run,
            batches=1,
            details={"public": public},
        )

    def unfollow(
        self,
        playlist_ref: Any,
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Unfollow a playlist (for owned playlists, this removes/deletes it)."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("unfollow playlist", dry_run)
        if not is_dry_run:
            if self._use_personal_api:
                self._sp._delete("me/library", uris=f"spotify:playlist:{playlist_id}")
            else:
                self._sp.current_user_unfollow_playlist(playlist_id)
        return OperationResult(
            action="unfollow",
            resource="playlist",
            item_ids=[playlist_id],
            dry_run=is_dry_run,
            batches=1,
        )

    def add_items(
        self,
        playlist_ref: Any,
        item_refs: Iterable[Any],
        *,
        position: int | None = None,
        skip_duplicates: bool = False,
        default_type: str = "track",
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Add tracks or episodes to a playlist in batches of up to 100."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("add playlist items", dry_run)
        uris = normalize_uris(item_refs, default_type=default_type, deduplicate=False)

        if skip_duplicates and uris:
            existing = {item.uri for item in self.iter_items(playlist_id) if item.uri}
            filtered: list[str] = []
            seen = set(existing)
            for uri in uris:
                if uri not in seen:
                    filtered.append(uri)
                    seen.add(uri)
            uris = filtered

        batches = list(chunked(uris, self.MAX_ITEMS_BATCH_SIZE)) if uris else []
        if not is_dry_run and batches:
            with self._library.deferred_save(), self._progress.task(
                "Adding playlist items", total=len(uris)
            ) as task:
                current_pos = position
                for batch in batches:
                    if self._use_personal_api:
                        body: dict[str, Any] = {"uris": batch}
                        if current_pos is not None:
                            body["position"] = current_pos
                        self._sp._post(f"playlists/{playlist_id}/items", payload=body)
                    else:
                        self._sp.playlist_add_items(
                            playlist_id, batch, position=current_pos
                        )
                    if current_pos is not None:
                        current_pos += len(batch)
                    task.advance(len(batch))

        return OperationResult(
            action="add_items",
            resource="playlist",
            item_ids=uris,
            dry_run=is_dry_run,
            batches=len(batches),
            details={"playlist_id": playlist_id, "position": position},
        )

    def remove_items(
        self,
        playlist_ref: Any,
        item_refs: Iterable[Any],
        *,
        default_type: str = "track",
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove all occurrences of the specified tracks/episodes from a playlist."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        uris = normalize_uris(item_refs, default_type=default_type, deduplicate=True)
        if self._use_personal_api:
            executor = lambda batch: self._sp._delete(
                f"playlists/{playlist_id}/items",
                payload={"items": [{"uri": u} for u in batch]},
            )
        else:
            executor = lambda batch: self._sp.playlist_remove_all_occurrences_of_items(
                playlist_id, batch
            )
        return self._batch_mutate(
            uris,
            batch_size=self.MAX_ITEMS_BATCH_SIZE,
            action="remove_items",
            resource="playlist",
            executor=executor,
            dry_run=dry_run,
            details={"playlist_id": playlist_id},
        )

    def remove_positions(
        self,
        playlist_ref: Any,
        positions: Iterable[int],
        *,
        current_items: list[PlaylistItem] | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove items at exact 0-based positions without deleting other copies."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("remove playlist positions", dry_run)
        target_positions = sorted(set(positions))
        if not target_positions:
            return OperationResult(
                action="remove_positions",
                resource="playlist",
                item_ids=[],
                dry_run=is_dry_run,
                batches=0,
                details={"playlist_id": playlist_id, "positions": []},
            )

        resolved_items = (
            current_items if current_items is not None else self.items(playlist_id)
        )
        for pos in target_positions:
            if pos < 0 or pos >= len(resolved_items):
                raise IndexError(
                    f"Position {pos} is out of range for playlist of length {len(resolved_items)}."
                )

        # Group positions by URI, removing from the end first in batches of 100
        # so earlier indices never shift across batches.
        removed_uris: list[str] = []
        skipped_local_positions: list[int] = []
        batches = 0
        descending = sorted(target_positions, reverse=True)
        pos_chunks = list(chunked(descending, self.MAX_ITEMS_BATCH_SIZE))
        if not is_dry_run:
            with self._library.deferred_save(), self._progress.task(
                "Removing playlist positions", total=len(target_positions)
            ) as task:
                for pos_chunk in pos_chunks:
                    uri_to_positions: dict[str, list[int]] = defaultdict(list)
                    for pos in sorted(pos_chunk):
                        item = resolved_items[pos]
                        uri = item.uri
                        if not uri:
                            continue
                        if not self._library.is_offline and (
                            item.is_local or uri.startswith("spotify:local:")
                        ):
                            skipped_local_positions.append(pos)
                            continue
                        uri_to_positions[uri].append(pos)
                        removed_uris.append(uri)

                    payload = [
                        {"uri": uri, "positions": pos_list}
                        for uri, pos_list in uri_to_positions.items()
                    ]
                    if payload:
                        batches += 1
                        if self._use_personal_api and not getattr(
                            self, "_personal_delete_positions_unsupported", False
                        ):
                            try:
                                self._sp._delete(
                                    f"playlists/{playlist_id}/items",
                                    payload={"items": payload},
                                )
                            except Exception as exc:
                                if getattr(exc, "http_status", None) == 400:
                                    self._personal_delete_positions_unsupported = True
                                    self._sp.playlist_remove_specific_occurrences_of_items(
                                        playlist_id, payload
                                    )
                                else:
                                    raise
                        else:
                            self._sp.playlist_remove_specific_occurrences_of_items(
                                playlist_id, payload
                            )
                    task.advance(len(pos_chunk))
        else:
            for pos_chunk in pos_chunks:
                uri_to_positions = defaultdict(list)
                for pos in sorted(pos_chunk):
                    item = resolved_items[pos]
                    uri = item.uri
                    if not uri:
                        continue
                    if not self._library.is_offline and (
                        item.is_local or uri.startswith("spotify:local:")
                    ):
                        skipped_local_positions.append(pos)
                        continue
                    uri_to_positions[uri].append(pos)
                    removed_uris.append(uri)
                if uri_to_positions:
                    batches += 1

        details: dict[str, Any] = {
            "playlist_id": playlist_id,
            "positions": target_positions,
        }
        if skipped_local_positions:
            details["skipped_local_positions"] = sorted(skipped_local_positions)
        return OperationResult(
            action="remove_positions",
            resource="playlist",
            item_ids=removed_uris,
            dry_run=is_dry_run,
            batches=batches,
            details=details,
        )

    @staticmethod
    def _replace_recovery_path(
        playlist_id: str,
        recovery_dir: str | Path | None = None,
    ) -> Path:
        if recovery_dir is not None:
            base = Path(recovery_dir).expanduser()
        else:
            env_dir = os.environ.get("SPOTIFY_RECOVERY_DIR", "").strip()
            base = (
                Path(env_dir).expanduser()
                if env_dir
                else Path.home() / ".cache" / "spotify-library"
            )
        return base / f"replace_recovery_{playlist_id}.json"

    def replace_items(
        self,
        playlist_ref: Any,
        item_refs: Iterable[Any],
        *,
        default_type: str = "track",
        recovery_dir: str | Path | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Replace the entire contents of a playlist (supports >100 items).

        Before sending the destructive first 100-item ``PUT`` online:
        - Checks the 24-hour ``playlists`` daily budget for all ``len(batches)`` calls.
        - When ``len(batches) > 1``, atomically saves the full target URI list to a
          local recovery JSON file (deleted automatically once all batches succeed)
          so an interrupted multi-batch replacement can never permanently lose tracks.
        """
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("replace playlist items", dry_run)
        uris = normalize_uris(item_refs, default_type=default_type, deduplicate=False)

        batches = list(chunked(uris, self.MAX_ITEMS_BATCH_SIZE)) if uris else [[]]
        recovery_path: Path | None = None
        if not is_dry_run:
            if (
                not self._library.is_offline
                and self._library.quota.daily_budget is not None
                and self._library.quota.enforce_daily_budget
            ):
                self._library.quota.daily_budget.check_budget(
                    {"playlists": len(batches)}
                )

            if not self._library.is_offline and len(batches) > 1:
                candidate_path = self._replace_recovery_path(playlist_id, recovery_dir)
                recovery_payload = {
                    "playlist_id": playlist_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "total_items": len(uris),
                    "total_batches": len(batches),
                    "uris": uris,
                }
                try:
                    atomic_write_text(
                        candidate_path,
                        json.dumps(recovery_payload, indent=2, ensure_ascii=False),
                    )
                    recovery_path = candidate_path
                except OSError:
                    if recovery_dir is not None:
                        raise
                    recovery_path = None

            succeeded = False
            try:
                with self._library.deferred_save(), self._progress.task(
                    "Updating playlist order", total=max(1, len(uris))
                ) as task:
                    first_batch = batches[0]
                    if self._use_personal_api:
                        self._sp._put(
                            f"playlists/{playlist_id}/items",
                            payload={"uris": first_batch},
                        )
                    else:
                        self._sp.playlist_replace_items(playlist_id, first_batch)
                    task.advance(
                        max(1, len(first_batch)) if not uris else len(first_batch)
                    )
                    for extra_batch in batches[1:]:
                        if self._use_personal_api:
                            self._sp._post(
                                f"playlists/{playlist_id}/items",
                                payload={"uris": extra_batch},
                            )
                        else:
                            self._sp.playlist_add_items(playlist_id, extra_batch)
                        task.advance(len(extra_batch))
                succeeded = True
            finally:
                if recovery_path is not None:
                    if succeeded:
                        try:
                            recovery_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                    else:
                        log_fn = getattr(self._progress, "log", None)
                        if callable(log_fn):
                            log_fn(
                                f"[recovery] Multi-batch replace_items interrupted for "
                                f"{playlist_id}; full target URI list ({len(uris)} items) "
                                f"preserved at {recovery_path}"
                            )

        return OperationResult(
            action="replace_items",
            resource="playlist",
            item_ids=uris,
            dry_run=is_dry_run,
            batches=len(batches),
            details={"playlist_id": playlist_id},
        )

    def reorder_items(
        self,
        playlist_ref: Any,
        range_start: int,
        insert_before: int,
        *,
        range_length: int = 1,
        snapshot_id: str | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Move a contiguous range of items within a playlist."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("reorder playlist items", dry_run)
        if not is_dry_run:
            if self._use_personal_api:
                body: dict[str, Any] = {
                    "range_start": range_start,
                    "insert_before": insert_before,
                    "range_length": range_length,
                }
                if snapshot_id is not None:
                    body["snapshot_id"] = snapshot_id
                self._sp._put(f"playlists/{playlist_id}/items", payload=body)
            else:
                self._sp.playlist_reorder_items(
                    playlist_id,
                    range_start=range_start,
                    insert_before=insert_before,
                    range_length=range_length,
                    snapshot_id=snapshot_id,
                )
        return OperationResult(
            action="reorder_items",
            resource="playlist",
            item_ids=[playlist_id],
            dry_run=is_dry_run,
            batches=1,
            details={
                "playlist_id": playlist_id,
                "range_start": range_start,
                "insert_before": insert_before,
                "range_length": range_length,
            },
        )

    def deduplicate(
        self,
        playlist_ref: Any,
        *,
        keep: str = "first",
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove duplicate URIs from a playlist.

        ``keep`` controls which occurrence is preserved:
        - ``"first"``: lowest playlist position
        - ``"last"``: highest playlist position
        - ``"oldest"``: earliest ``added_at`` timestamp (preserves oldest Date Added even on live Spotify)
        - ``"newest"``: most recent ``added_at`` timestamp
        """
        if keep not in ("first", "last", "oldest", "newest"):
            raise ValueError(
                "keep must be one of 'first', 'last', 'oldest', or 'newest'."
            )
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        self._ensure_writable("deduplicate playlist", dry_run)
        current_items = self.items(playlist_id)

        items_by_uri: dict[str, list[PlaylistItem]] = defaultdict(list)
        for item in current_items:
            if item.uri:
                items_by_uri[item.uri].append(item)

        dup_positions: list[int] = []
        for group in items_by_uri.values():
            if len(group) <= 1:
                continue
            if keep == "first":
                keeper = group[0]
            elif keep == "last":
                keeper = group[-1]
            elif keep == "oldest":
                keeper = min(
                    group,
                    key=lambda it: (
                        self._timestamp_sort_key(it.added_at, missing_last=True),
                        it.position,
                    ),
                )
            else:  # newest
                keeper = max(
                    group,
                    key=lambda it: (
                        self._timestamp_sort_key(it.added_at, missing_last=False),
                        it.position,
                    ),
                )
            dup_positions.extend(
                it.position for it in group if it.position != keeper.position
            )

        result = self.remove_positions(
            playlist_id, dup_positions, current_items=current_items, dry_run=dry_run
        )
        result.action = "deduplicate"
        result.details["keep"] = keep
        return result

    def sort(
        self,
        playlist_ref: Any,
        *,
        sort_by: str = "artist",
        reverse: bool = False,
        allow_drop_unwritable: bool = False,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Sort a playlist in place by rewriting its item order.

        ``sort_by`` supports: ``"name"``, ``"artist"``, ``"album"``,
        ``"added_at"``, ``"duration"``, ``"popularity"``, ``"release_date"``.

        Because Spotify's replace-items API cannot rewrite local files or
        purged (``track: null``) entries, sorting refuses by default if any
        such items are present unless ``allow_drop_unwritable=True`` is passed.
        """
        key_map: dict[str, Callable[[PlaylistItem], Any]] = {
            "name": lambda pi: pi.name.lower(),
            "artist": lambda pi: (
                pi.track.artists_display.lower()
                if pi.track
                else (pi.episode.show_name or "").lower()
                if pi.episode
                else ""
            ),
            "album": lambda pi: (
                (pi.track.album_name or "").lower() if pi.track else ""
            ),
            "added_at": lambda pi: self._timestamp_sort_key(
                pi.added_at, missing_last=False
            ),
            "duration": lambda pi: (
                pi.track.duration_ms
                if pi.track
                else pi.episode.duration_ms
                if pi.episode
                else 0
            ),
            "popularity": lambda pi: (
                (pi.track.popularity or 0) if pi.track else 0
            ),
            "release_date": lambda pi: (
                (pi.track.release_date or "")
                if pi.track
                else (pi.episode.release_date or "")
                if pi.episode
                else ""
            ),
        }
        if sort_by not in key_map:
            valid = ", ".join(sorted(key_map))
            raise ValueError(f"Unsupported sort_by={sort_by!r}. Choose from: {valid}")

        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("sort playlist", dry_run)
        current_items = self.items(playlist_id)

        def _is_local_item(item: PlaylistItem) -> bool:
            return bool(item.is_local or (item.uri or "").startswith("spotify:local:"))

        local_count = sum(1 for item in current_items if _is_local_item(item))
        purged_count = sum(
            1 for item in current_items if not _is_local_item(item) and not item.uri
        )
        if (local_count or purged_count) and not allow_drop_unwritable:
            parts: list[str] = []
            if local_count:
                parts.append(f"{local_count} local file(s)")
            if purged_count:
                parts.append(f"{purged_count} purged/null item(s)")
            summary = " and ".join(parts)
            raise SpotifyLibraryError(
                f"Refusing to sort playlist '{playlist_id}' because rewriting it would "
                f"drop {summary} that Spotify's API cannot re-add. "
                "Pass allow_drop_unwritable=True (or --allow-drop-unwritable) to proceed anyway."
            )

        indexed_sorted = sorted(
            enumerate(current_items),
            key=lambda pair: key_map[sort_by](pair[1]),
            reverse=reverse,
        )
        kept_pairs = [
            (orig_idx, item)
            for orig_idx, item in indexed_sorted
            if item.uri and not _is_local_item(item)
        ]
        ordered_uris = [item.uri for _, item in kept_pairs]

        if hasattr(self._sp, "reorder_playlist_by_indices"):
            # Offline mode: reorder existing playlist slot dicts directly so every
            # track's historical added_at and added_by metadata is preserved.
            if not is_dry_run:
                self._sp.reorder_playlist_by_indices(
                    playlist_id, [orig_idx for orig_idx, _ in kept_pairs]
                )
            batches = (
                len(list(chunked(ordered_uris, self.MAX_ITEMS_BATCH_SIZE)))
                if ordered_uris
                else 1
            )
            result = OperationResult(
                action="sort",
                resource="playlist",
                item_ids=ordered_uris,
                dry_run=is_dry_run,
                batches=batches,
                details={"playlist_id": playlist_id},
            )
        else:
            result = self.replace_items(playlist_id, ordered_uris, dry_run=is_dry_run)
            result.action = "sort"
        result.details["sort_by"] = sort_by
        result.details["reverse"] = reverse
        result.details["dropped_local"] = local_count
        result.details["dropped_purged"] = purged_count
        return result

    def _find_playable_replacement(self, track: Track) -> Track | None:
        """Search for a playable re-upload matching ``track`` by ISRC, name, and artist."""
        if not track.name or not track.name.strip():
            return None
        candidates: list[Track] = []
        seen_ids: set[str] = set()
        clean_isrc = (track.isrc or "").strip()
        if clean_isrc:
            for cand in self._library.search.tracks(f"isrc:{clean_isrc}", limit=10):
                if cand.id and cand.id not in seen_ids:
                    seen_ids.add(cand.id)
                    candidates.append(cand)
        primary_artist = track.artists[0] if track.artists else ""
        query = f"{track.name} {primary_artist}".strip()
        if not any(
            not c.is_unavailable and not c.is_local and c.id and c.id != track.id
            for c in candidates
        ):
            for cand in self._library.search.tracks(query, limit=10):
                if cand.id and cand.id not in seen_ids:
                    seen_ids.add(cand.id)
                    candidates.append(cand)

        target_name = track.name.strip().lower()
        target_artists = {a.strip().lower() for a in track.artists if a.strip()}
        target_isrc = clean_isrc.upper()

        playable = [
            c
            for c in candidates
            if not c.is_unavailable and not c.is_local and c.id and c.id != track.id
        ]
        if not playable:
            return None

        def _score(cand: Track) -> tuple[int, int, int, int, int]:
            cand_name = cand.name.strip().lower()
            cand_artists = {a.strip().lower() for a in cand.artists if a.strip()}
            isrc_match = (
                1
                if target_isrc and (cand.isrc or "").strip().upper() == target_isrc
                else 0
            )
            exact_name = (
                2
                if cand_name == target_name
                else (
                    1
                    if cand_name
                    and (target_name in cand_name or cand_name in target_name)
                    else 0
                )
            )
            artist_match = (
                2
                if target_artists and (target_artists & cand_artists)
                else (1 if not target_artists else 0)
            )
            studio_album = 1 if (cand.album_type or "").lower() == "album" else 0
            return (isrc_match, exact_name, artist_match, studio_album, cand.popularity or 0)

        playable.sort(key=_score, reverse=True)
        best = playable[0]
        isrc_score, best_name_score, best_artist_score, _, _ = _score(best)
        if isrc_score == 0 and (
            best_name_score == 0 or (target_artists and best_artist_score == 0)
        ):
            return None
        return best

    def find_unavailable(
        self,
        playlist_ref: Any | None = None,
        *,
        owned_only: bool = False,
        include_local: bool = False,
        find_replacements: bool = False,
    ) -> list[UnavailableItem]:
        """Audit one or all playlists for unavailable, removed, or local items."""
        if playlist_ref is not None:
            pl = self.get(normalize_id(playlist_ref, expected_type="playlist"))
            target_playlists = [pl]
        else:
            target_playlists = self.list(owned_only=owned_only)

        findings: list[UnavailableItem] = []
        if target_playlists:
            log_fn = getattr(self._progress, "log", None)
            with self._progress.task(
                "Auditing playlists for unavailable tracks",
                total=len(target_playlists),
                unit="playlists",
            ) as task:
                for pl in target_playlists:
                    task.update(description=f"Auditing: {pl.name[:32]}")
                    try:
                        pl_items = self.items(pl.id, show_progress=False)
                    except Exception as exc:
                        if (
                            playlist_ref is None
                            and getattr(exc, "http_status", None) == 404
                        ):
                            if callable(log_fn):
                                log_fn(
                                    f"[skip 404] Spotify editorial/restricted playlist "
                                    f"'{pl.name}' ({pl.id}) — items unavailable on Personal tier"
                                )
                            task.advance(1)
                            continue
                        raise
                    for item in pl_items:
                        reason: str | None = None
                        if item.is_unavailable:
                            reason = item.unavailable_reason or "unavailable"
                        elif include_local and item.is_local:
                            reason = "local_file"
                        if reason is not None:
                            findings.append(
                                UnavailableItem(
                                    playlist_id=pl.id,
                                    playlist_name=pl.name,
                                    position=item.position,
                                    item=item,
                                    reason=reason,
                                )
                            )
                    task.advance(1)

        if find_replacements and findings:
            with self._progress.task(
                "Searching for playable replacements",
                total=len(findings),
                unit="tracks",
            ) as task:
                for entry in findings:
                    if entry.item.track is not None and not entry.item.is_local:
                        entry.replacement = self._find_playable_replacement(
                            entry.item.track
                        )
                    task.advance(1)

        return findings

    def remove_unavailable(
        self,
        playlist_ref: Any,
        *,
        include_local: bool = False,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Remove unavailable items from a playlist by exact position.

        Purged (``track: null``) items with no URI cannot be removed via
        Spotify's API and are reported in ``details['skipped_purged_positions']``.
        """
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("remove unavailable playlist items", dry_run)
        current_items = self.items(playlist_id)
        removable_positions: list[int] = []
        skipped_purged: list[int] = []
        for item in current_items:
            if item.is_unavailable or (include_local and item.is_local):
                if item.uri:
                    removable_positions.append(item.position)
                else:
                    skipped_purged.append(item.position)

        result = self.remove_positions(
            playlist_id,
            removable_positions,
            current_items=current_items,
            dry_run=is_dry_run,
        )
        result.action = "remove_unavailable"
        result.details["skipped_purged_positions"] = skipped_purged
        return result

    def replace_unavailable(
        self,
        playlist_ref: Any,
        *,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Replace unavailable tracks in a playlist with playable matches at the same positions."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable(
            "replace unavailable playlist items", dry_run
        )
        findings = self.find_unavailable(
            playlist_id, include_local=False, find_replacements=True
        )

        replaced_records: list[dict[str, Any]] = []
        unmatched_records: list[dict[str, Any]] = []
        skipped_stale: list[dict[str, Any]] = []
        replacement_uris: list[str] = []

        # Process from highest position downward so earlier positions never shift.
        sorted_findings = sorted(findings, key=lambda f: f.position, reverse=True)
        swappable_entries = [
            entry
            for entry in sorted_findings
            if entry.replacement is not None and entry.item.uri
        ]
        for entry in sorted_findings:
            if entry.replacement is None or not entry.item.uri:
                unmatched_records.append(
                    {
                        "position": entry.position,
                        "name": entry.item.name,
                        "reason": entry.reason,
                    }
                )

        if not is_dry_run and swappable_entries:
            live_items = self.items(playlist_id)
            positions_by_uri: dict[str, list[int]] = defaultdict(list)
            for idx, live_item in enumerate(live_items):
                if live_item.uri:
                    positions_by_uri[live_item.uri].append(idx)

            claimed_positions: set[int] = set()
            resolved_swaps: list[tuple[int, UnavailableItem]] = []
            deferred_fallback: list[UnavailableItem] = []
            # Pass 1: claim exact-position matches and detect already-replaced slots first
            # so drifted earlier entries cannot steal a later entry's exact live position.
            for entry in sorted(swappable_entries, key=lambda f: f.position):
                expected_uri = entry.item.uri
                assert entry.replacement is not None
                if (
                    0 <= entry.position < len(live_items)
                    and live_items[entry.position].uri == expected_uri
                    and entry.position not in claimed_positions
                ):
                    claimed_positions.add(entry.position)
                    resolved_swaps.append((entry.position, entry))
                elif (
                    0 <= entry.position < len(live_items)
                    and live_items[entry.position].uri == entry.replacement.uri
                ):
                    # Already replaced at this slot; do not hijack another duplicate copy.
                    skipped_stale.append(
                        {
                            "position": entry.position,
                            "old_uri": expected_uri,
                            "old_name": entry.item.name,
                            "reason": entry.reason,
                        }
                    )
                else:
                    deferred_fallback.append(entry)

            # Pass 2: fallback to nearest unclaimed matching URI for drifted entries.
            for entry in deferred_fallback:
                expected_uri = entry.item.uri
                target_pos: int | None = None
                if expected_uri:
                    unclaimed = [
                        p
                        for p in positions_by_uri.get(expected_uri, [])
                        if p not in claimed_positions
                    ]
                    if unclaimed:
                        target_pos = min(unclaimed, key=lambda p: abs(p - entry.position))
                if target_pos is None:
                    skipped_stale.append(
                        {
                            "position": entry.position,
                            "old_uri": expected_uri,
                            "old_name": entry.item.name,
                            "reason": entry.reason,
                        }
                    )
                    continue
                claimed_positions.add(target_pos)
                resolved_swaps.append((target_pos, entry))

            if (
                resolved_swaps
                and not self._library.is_offline
                and self._library.quota.daily_budget is not None
                and self._library.quota.enforce_daily_budget
            ):
                self._library.quota.daily_budget.check_budget(
                    {"playlists": 2 * len(resolved_swaps)}
                )

            resolved_swaps.sort(key=lambda pair: pair[0], reverse=True)
            use_offline_inplace = hasattr(self._sp, "replace_playlist_item_at")
            with self._library.deferred_save():
                for target_pos, entry in resolved_swaps:
                    assert entry.replacement is not None
                    slot_added_at = (
                        live_items[target_pos].added_at or entry.item.added_at
                    )
                    if use_offline_inplace:
                        self._sp.replace_playlist_item_at(
                            playlist_id,
                            target_pos,
                            entry.replacement,
                            preserve_added_at=True,
                            added_at=slot_added_at,
                        )
                    else:
                        if hasattr(self._sp, "register_track"):
                            self._sp.register_track(entry.replacement)
                        # Add replacement first, then remove shifted original at position + 1
                        # so an interrupted swap never drops a track from the playlist.
                        self.add_items(
                            playlist_id,
                            [entry.replacement.uri],
                            position=target_pos,
                            dry_run=False,
                        )
                        live_items.insert(
                            target_pos,
                            PlaylistItem(
                                position=target_pos,
                                added_at=entry.item.added_at,
                                added_by=entry.item.added_by,
                                is_local=False,
                                item_type="track",
                                track=entry.replacement,
                            ),
                        )
                        self.remove_positions(
                            playlist_id,
                            [target_pos + 1],
                            current_items=live_items,
                            dry_run=False,
                        )
                        del live_items[target_pos + 1]

                    replacement_uris.append(entry.replacement.uri)
                    replaced_records.append(
                        {
                            "position": target_pos,
                            "old_uri": entry.item.uri,
                            "old_name": entry.item.name,
                            "new_uri": entry.replacement.uri,
                            "new_name": entry.replacement.name,
                        }
                    )
        else:
            for entry in swappable_entries:
                assert entry.replacement is not None
                replacement_uris.append(entry.replacement.uri)
                replaced_records.append(
                    {
                        "position": entry.position,
                        "old_uri": entry.item.uri,
                        "old_name": entry.item.name,
                        "new_uri": entry.replacement.uri,
                        "new_name": entry.replacement.name,
                    }
                )

        replaced_records.reverse()
        replacement_uris.reverse()
        unmatched_records.reverse()
        details: dict[str, Any] = {
            "playlist_id": playlist_id,
            "replaced": replaced_records,
            "unmatched": unmatched_records,
        }
        if skipped_stale:
            details["skipped_stale"] = skipped_stale
        return OperationResult(
            action="replace_unavailable",
            resource="playlist",
            item_ids=replacement_uris,
            dry_run=is_dry_run,
            batches=len(replaced_records) * 2 if replaced_records else 0,
            details=details,
        )

    def find_album_upgrades(
        self,
        playlist_ref: Any,
        *,
        max_duration_diff_ms: int = 1000,
        min_name_similarity: float = 0.85,
        exclude_compilations: bool = True,
        exact_artists: bool = True,
        match_explicit: bool = True,
        search_limit: int = 10,
        use_isrc: bool = True,
        check_artist_albums: bool = True,
        max_artist_albums: int = 3,
        max_artist_album_pages: int = 2,
        max_current_album_tracks: int | None = None,
        start_after_position: int | None = None,
        max_api_calls: int | None = None,
        items: list[PlaylistItem] | None = None,
        lookup_cache: UpgradeLookupCache | None = None,
        partial_out: list[AlbumUpgradeProposal] | None = None,
        scan_state: dict[str, Any] | None = None,
    ) -> list[AlbumUpgradeProposal]:
        """Scan a playlist and find instances of each song on larger albums.

        Supports large-playlist / multi-day workflows via:
        - ``use_isrc``: query ``isrc:<CODE>`` first when a track has an ISRC
          (restored in Spotify's Personal Web API) to find exact studio-master
          album pressings in a single search call without artist-album fan-out.
        - ``max_current_album_tracks``: skip tracks already on albums with more
          tracks than this threshold (0 API calls; e.g. ``6`` for singles/EPs).
        - ``start_after_position``: resume scanning strictly after this playlist
          position.
        - ``max_api_calls``: stop cleanly once this many live API calls have been
          consumed during the scan so you stay below Spotify's daily quota.
        - ``items``: pass pre-loaded :class:`PlaylistItem` objects (e.g. read
          from a local JSON backup) to avoid re-fetching the playlist over the API.
        - ``lookup_cache``: optional persistent :class:`UpgradeLookupCache`
          (SQLite) so search/artist/album lookups are reused across runs & days.
        - ``scan_state``: optional dict updated in place with
          ``last_scanned_position``, ``scan_complete``, ``stopped_early``,
          ``stop_reason``, ``api_calls_used``, etc.
        """
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        calls_at_start = self._library.quota.session_calls
        current_items = items if items is not None else self.items(playlist_id)

        album_size_cache: dict[str, int] = {}
        album_type_cache: dict[str, str] = {}
        search_cache: dict[str, list[Track]] = {}
        artist_albums_cache: dict[str, list[Album]] = {}
        album_tracks_cache: dict[str, list[Track]] = {}

        _album_stopwords = frozenset(
            {
                "the",
                "and",
                "for",
                "with",
                "from",
                "but",
                "its",
                "that",
                "this",
                "also",
                "still",
                "edition",
                "deluxe",
                "version",
                "single",
                "album",
                "explicit",
                "clean",
                "remastered",
                "remaster",
                "vol",
                "volume",
            }
        )

        def _is_rate_limit(exc: Exception) -> bool:
            return isinstance(exc, RateLimitError) or (
                getattr(exc, "http_status", None) == 429
            )

        def _significant_words(text: str | None) -> set[str]:
            return {
                w
                for w in normalize_track_name(text or "").split()
                if len(w) >= 3 and w not in _album_stopwords
            }

        def _get_album_tracks(track: Track) -> int:
            if track.album_id and track.album_type:
                album_type_cache[track.album_id] = track.album_type
            if track.album_total_tracks is not None and track.album_total_tracks > 0:
                if track.album_id:
                    album_size_cache[track.album_id] = track.album_total_tracks
                    if not track.album_type and track.album_id in album_type_cache:
                        track.album_type = album_type_cache[track.album_id]
                return track.album_total_tracks
            if not track.album_id:
                return 0
            if track.album_id in album_size_cache:
                cached_size = album_size_cache[track.album_id]
                if cached_size > 0:
                    track.album_total_tracks = cached_size
                if not track.album_type and track.album_id in album_type_cache:
                    track.album_type = album_type_cache[track.album_id]
                return cached_size
            try:
                album_obj = self._library.albums.get(track.album_id)
                size = max(0, int(album_obj.total_tracks or 0))
                fetched_type = album_obj.album_type
            except Exception as exc:
                if _is_rate_limit(exc) or isinstance(exc, AuthenticationError):
                    raise
                # Do not cache 0 on transient errors (5xx/timeout) so later tracks can retry.
                return 0
            album_size_cache[track.album_id] = size
            if size > 0:
                track.album_total_tracks = size
            if fetched_type:
                album_type_cache[track.album_id] = fetched_type
                if not track.album_type:
                    track.album_type = fetched_type
            return size

        def _search_cached(query: str) -> list[Track]:
            key = f"{query.lower()}|{search_limit}|{self._market or ''}"
            if key in search_cache:
                return search_cache[key]
            if lookup_cache is not None:
                cached = lookup_cache.get_search(key)
                if cached is not None:
                    search_cache[key] = cached
                    return cached
            results = self._library.search.tracks(query, limit=search_limit)
            search_cache[key] = results
            if lookup_cache is not None:
                lookup_cache.set_search(key, results)
            return results

        artist_albums_disabled = False
        log_fn = getattr(self._progress, "log", None)

        def _disable_artist_albums(exc: Exception) -> None:
            nonlocal artist_albums_disabled
            if not artist_albums_disabled:
                artist_albums_disabled = True
                state["artist_albums_disabled"] = True
                state["artist_albums_disabled_reason"] = str(exc)
                msg = (
                    "[quota] artist_albums/album_tracks quota bucket hit 429 — "
                    "disabling artist-album lookups for the rest of this scan and "
                    "continuing with search only."
                )
                if callable(log_fn):
                    log_fn(msg)

        def _get_artist_albums(artist_id: str) -> list[Album]:
            if artist_albums_disabled:
                return []
            groups = "album" if exclude_compilations else "album,compilation"
            max_items = max(10, max_artist_album_pages * 10)
            cache_key = f"{artist_id}|{groups}|{max_items}|{self._market or ''}"
            if cache_key in artist_albums_cache:
                return artist_albums_cache[cache_key]
            if lookup_cache is not None:
                cached = lookup_cache.get_artist_albums(cache_key)
                if cached is not None:
                    artist_albums_cache[cache_key] = cached
                    for alb in cached:
                        if alb.id and alb.total_tracks > 0:
                            album_size_cache[alb.id] = alb.total_tracks
                        if alb.id and alb.album_type:
                            album_type_cache[alb.id] = alb.album_type
                    return cached

            def _fetch_artist_albums(
                page_limit: int, page_offset: int
            ) -> dict[str, Any]:
                kwargs: dict[str, Any] = {
                    "album_type": groups,
                    "limit": page_limit,
                    "offset": page_offset,
                }
                if self._market:
                    kwargs["country"] = self._market
                return self._sp.artist_albums(artist_id, **kwargs)

            try:
                albums = [
                    Album.from_api(raw)
                    for raw in self._iter_offset_pages(
                        _fetch_artist_albums, page_size=10, limit=max_items
                    )
                ]
            except Exception as exc:
                if isinstance(exc, AuthenticationError):
                    raise
                if isinstance(exc, DailyBudgetExceededError) and exc.bucket in (
                    "total",
                    "session",
                ):
                    raise
                if _is_rate_limit(exc):
                    _disable_artist_albums(exc)
                    return []
                # Never poison in-memory or 30-day SQLite cache on transient failures.
                return []
            artist_albums_cache[cache_key] = albums
            if lookup_cache is not None:
                lookup_cache.set_artist_albums(cache_key, albums)
            for alb in albums:
                if alb.id and alb.total_tracks > 0:
                    album_size_cache[alb.id] = alb.total_tracks
                if alb.id and alb.album_type:
                    album_type_cache[alb.id] = alb.album_type
            return albums

        def _get_album_track_list(alb: Album) -> list[Track]:
            if artist_albums_disabled:
                return []
            cache_key = f"{alb.id}|{self._market or ''}"
            if cache_key in album_tracks_cache:
                return album_tracks_cache[cache_key]
            if lookup_cache is not None:
                cached = lookup_cache.get_album_tracks(cache_key)
                if cached is not None:
                    album_tracks_cache[cache_key] = cached
                    return cached
            try:
                tracks = self._library.albums.tracks(alb.id)
            except Exception as exc:
                if isinstance(exc, AuthenticationError):
                    raise
                if isinstance(exc, DailyBudgetExceededError) and exc.bucket in (
                    "total",
                    "session",
                ):
                    raise
                if _is_rate_limit(exc):
                    _disable_artist_albums(exc)
                    return []
                # Never poison in-memory or 30-day SQLite cache on transient failures.
                return []
            for t in tracks:
                if not t.album_id:
                    t.album_id = alb.id
                if not t.album_name:
                    t.album_name = alb.name
                if not t.album_type:
                    t.album_type = alb.album_type
                if not t.album_total_tracks:
                    t.album_total_tracks = alb.total_tracks
                if not t.release_date:
                    t.release_date = alb.release_date
            album_tracks_cache[cache_key] = tracks
            if lookup_cache is not None:
                lookup_cache.set_album_tracks(cache_key, tracks)
            return tracks

        proposals: list[AlbumUpgradeProposal] = []
        max_playlist_pos = (
            max((it.position for it in current_items), default=-1)
            if current_items
            else -1
        )
        all_valid = [
            it
            for it in current_items
            if it.track is not None and not it.is_local and it.uri and it.track.name
        ]
        if start_after_position is not None:
            remaining_valid = [
                it for it in all_valid if it.position > start_after_position
            ]
        else:
            remaining_valid = all_valid

        skipped_by_size = 0
        track_items: list[PlaylistItem] = []
        for it in remaining_valid:
            assert it.track is not None
            if (
                max_current_album_tracks is not None
                and it.track.album_total_tracks is not None
                and it.track.album_total_tracks > max_current_album_tracks
            ):
                skipped_by_size += 1
                continue
            track_items.append(it)

        state: dict[str, Any] = scan_state if scan_state is not None else {}
        state.update(
            {
                "last_scanned_position": start_after_position,
                "total_playlist_items": len(current_items),
                "eligible_tracks": len(track_items),
                "tracks_scanned_this_run": 0,
                "skipped_by_size": skipped_by_size,
                "isrc_matches": 0,
                "stopped_early": False,
                "stop_reason": None,
                "scan_complete": False,
                "artist_albums_disabled": False,
                "api_calls_used": self._library.quota.session_calls - calls_at_start,
            }
        )

        if not track_items:
            state["last_scanned_position"] = max_playlist_pos
            state["scan_complete"] = True
            return proposals

        def _evaluate_candidates(
            cand_list: list[Track],
            track: Track,
            orig_artists: set[str],
            current_size: int,
        ) -> tuple[
            list[tuple[int, int, int, float, int, int, Track]],
            list[tuple[int, int, int, float, int, int, Track]],
        ]:
            exact_list: list[tuple[int, int, int, float, int, int, Track]] = []
            diff_list: list[tuple[int, int, int, float, int, int, Track]] = []
            target_isrc = (track.isrc or "").strip().upper()
            for cand in cand_list:
                if (
                    not cand.id
                    or not cand.uri
                    or cand.id == track.id
                    or cand.is_local
                    or cand.is_unavailable
                ):
                    continue
                if (
                    exclude_compilations
                    and (cand.album_type or "").lower() == "compilation"
                ):
                    continue
                if match_explicit and cand.explicit != track.explicit:
                    continue

                cand_artists = {
                    normalize_track_name(a) for a in cand.artists if a.strip()
                }
                if orig_artists:
                    if exact_artists:
                        if cand_artists != orig_artists:
                            continue
                    elif not (orig_artists & cand_artists):
                        continue

                sim = track_name_similarity(track.name, cand.name)
                if sim < min_name_similarity:
                    continue

                cand_size = _get_album_tracks(cand)
                if (
                    exclude_compilations
                    and (cand.album_type or "").lower() == "compilation"
                ):
                    continue
                if cand_size <= current_size:
                    continue

                diff_ms = abs(cand.duration_ms - track.duration_ms)
                isrc_match = (
                    1
                    if target_isrc
                    and (cand.isrc or "").strip().upper() == target_isrc
                    else 0
                )
                studio_album = 1 if (cand.album_type or "").lower() == "album" else 0
                rank_tuple = (
                    cand_size,
                    isrc_match,
                    studio_album,
                    sim,
                    -diff_ms,
                    cand.popularity or 0,
                    cand,
                )
                if diff_ms <= max_duration_diff_ms:
                    exact_list.append(rank_tuple)
                else:
                    diff_list.append(rank_tuple)
            return exact_list, diff_list

        auto_found = 0
        review_found = 0
        try:
            with self._progress.task(
                "Scanning tracks (auto: 0, review: 0)",
                total=len(track_items),
                unit="tracks",
            ) as task:
                for item in track_items:
                    calls_used = self._library.quota.session_calls - calls_at_start
                    state["api_calls_used"] = calls_used
                    if max_api_calls is not None and calls_used >= max_api_calls:
                        state["stopped_early"] = True
                        state["stop_reason"] = (
                            f"Reached --max-api-calls budget ({calls_used}/{max_api_calls})"
                        )
                        break

                    track = item.track
                    assert track is not None
                    task.update(
                        description=(
                            f"Scanning (auto: {auto_found}, review: {review_found}): "
                            f"{track.name[:24]}"
                        )
                    )
                    current_size = _get_album_tracks(track)
                    if current_size <= 0:
                        # Unknown current album track count (e.g. missing album_id or
                        # transient lookup error): skip rather than proposing a downgrade.
                        state["last_scanned_position"] = item.position
                        state["tracks_scanned_this_run"] += 1
                        state["api_calls_used"] = (
                            self._library.quota.session_calls - calls_at_start
                        )
                        task.advance(1)
                        continue
                    if (
                        max_current_album_tracks is not None
                        and current_size > max_current_album_tracks
                    ):
                        state["skipped_by_size"] += 1
                        state["last_scanned_position"] = item.position
                        state["tracks_scanned_this_run"] += 1
                        state["api_calls_used"] = (
                            self._library.quota.session_calls - calls_at_start
                        )
                        task.advance(1)
                        continue

                    orig_artists = {
                        normalize_track_name(a) for a in track.artists if a.strip()
                    }
                    candidates: list[Track] = []
                    seen_cand_ids: set[str] = set()
                    isrc_resolved = False

                    # Fast path: ISRC search returns exact studio-master pressings across
                    # singles, standard, and deluxe albums in a single search call.
                    clean_isrc = (track.isrc or "").strip()
                    if use_isrc and clean_isrc:
                        for cand in _search_cached(f"isrc:{clean_isrc}"):
                            if cand.id and cand.id not in seen_cand_ids:
                                seen_cand_ids.add(cand.id)
                                candidates.append(cand)
                        isrc_exact, _ = _evaluate_candidates(
                            candidates, track, orig_artists, current_size
                        )
                        if isrc_exact:
                            isrc_resolved = True
                            state["isrc_matches"] += 1

                    if not isrc_resolved:
                        primary_artist = track.artists[0] if track.artists else ""
                        base_title = core_track_name(track.name) or track.name
                        query = f"{base_title} {primary_artist}".strip()

                        for cand in _search_cached(query):
                            if cand.id and cand.id not in seen_cand_ids:
                                seen_cand_ids.add(cand.id)
                                candidates.append(cand)

                        if (
                            check_artist_albums
                            and not artist_albums_disabled
                            and track.artist_ids
                            and max_artist_albums > 0
                        ):
                            orig_album_words = _significant_words(track.album_name)
                            larger_albums: list[tuple[int, int, Album]] = []
                            for alb in _get_artist_albums(track.artist_ids[0]):
                                alb_type = (alb.album_type or "").lower()
                                alb_group = (alb.album_group or "").lower()
                                if (
                                    not alb.id
                                    or alb.total_tracks <= current_size
                                    or alb_group == "appears_on"
                                    or (
                                        exclude_compilations
                                        and (
                                            alb_type == "compilation"
                                            or alb_group == "compilation"
                                        )
                                    )
                                ):
                                    continue
                                overlap = (
                                    len(orig_album_words & _significant_words(alb.name))
                                    if orig_album_words
                                    else 0
                                )
                                # For full albums (>6 tracks), only inspect larger albums
                                # whose title shares a significant word (e.g. deluxe/expanded
                                # editions) so we don't burn API calls on unrelated albums.
                                if current_size > 6 and orig_album_words and overlap == 0:
                                    continue
                                larger_albums.append((overlap, alb.total_tracks, alb))

                            larger_albums.sort(key=lambda r: (r[0], r[1]), reverse=True)
                            for _, _, alb in larger_albums[:max_artist_albums]:
                                if artist_albums_disabled:
                                    break
                                for cand in _get_album_track_list(alb):
                                    if cand.id and cand.id not in seen_cand_ids:
                                        seen_cand_ids.add(cand.id)
                                        candidates.append(cand)

                    exact_candidates, diff_candidates = _evaluate_candidates(
                        candidates, track, orig_artists, current_size
                    )

                    best_exact = (
                        max(exact_candidates, key=lambda r: r[:6])
                        if exact_candidates
                        else None
                    )
                    best_diff = (
                        max(diff_candidates, key=lambda r: r[:6])
                        if diff_candidates
                        else None
                    )

                    proposal: AlbumUpgradeProposal | None = None
                    if best_exact is not None and (
                        best_diff is None or best_exact[0] >= best_diff[0]
                    ):
                        cand_size, _, _, sim, neg_diff, _, cand_track = best_exact
                        proposal = AlbumUpgradeProposal(
                            playlist_id=playlist_id,
                            position=item.position,
                            current_item=item,
                            current_album_tracks=current_size,
                            candidate=cand_track,
                            candidate_album_tracks=cand_size,
                            name_similarity=sim,
                            duration_diff_ms=-neg_diff,
                            requires_confirmation=False,
                        )
                        auto_found += 1
                    elif best_diff is not None:
                        cand_size, _, _, sim, neg_diff, _, cand_track = best_diff
                        proposal = AlbumUpgradeProposal(
                            playlist_id=playlist_id,
                            position=item.position,
                            current_item=item,
                            current_album_tracks=current_size,
                            candidate=cand_track,
                            candidate_album_tracks=cand_size,
                            name_similarity=sim,
                            duration_diff_ms=-neg_diff,
                            requires_confirmation=True,
                            exact_duration_alternative=(
                                best_exact[6] if best_exact is not None else None
                            ),
                            exact_duration_alternative_tracks=(
                                best_exact[0] if best_exact is not None else None
                            ),
                        )
                        review_found += 1

                    if proposal is not None:
                        proposals.append(proposal)
                        if partial_out is not None:
                            partial_out.append(proposal)

                    state["last_scanned_position"] = item.position
                    state["tracks_scanned_this_run"] += 1
                    state["api_calls_used"] = (
                        self._library.quota.session_calls - calls_at_start
                    )
                    task.update(
                        description=(
                            f"Scanning (auto: {auto_found}, review: {review_found}): "
                            f"{track.name[:24]}"
                        )
                    )
                    task.advance(1)

                if not state["stopped_early"]:
                    state["last_scanned_position"] = max_playlist_pos
                    state["scan_complete"] = True
                    task.update(
                        description=f"Scanned tracks (auto: {auto_found}, review: {review_found})"
                    )
                else:
                    task.update(
                        description=f"Paused scan (auto: {auto_found}, review: {review_found})"
                    )
        finally:
            state["api_calls_used"] = (
                self._library.quota.session_calls - calls_at_start
            )

        return proposals

    @staticmethod
    def save_upgrade_review(
        path: str | Path,
        playlist_id: str,
        proposals: list[AlbumUpgradeProposal],
        *,
        playlist_name: str | None = None,
        last_scanned_position: int | None = None,
        total_playlist_items: int | None = None,
        scan_complete: bool = True,
    ) -> dict[str, Any]:
        """Persist scanned album-upgrade proposals to a JSON review queue file.

        Separates automatic matches (``<= max_duration_diff_ms``) and items
        needing user review (``requires_confirmation=True``), and stores
        checkpoint metadata (``last_scanned_position``, ``total_playlist_items``,
        ``scan_complete``) so multi-day scans can pause and resume cleanly.
        """
        # Deduplicate by playlist position (latest proposal wins)
        by_pos: dict[int, AlbumUpgradeProposal] = {}
        for p in proposals:
            by_pos[p.position] = p
        deduped = [by_pos[pos] for pos in sorted(by_pos)]
        auto_proposals = [p for p in deduped if not p.requires_confirmation]
        review_proposals = [p for p in deduped if p.requires_confirmation]
        payload: dict[str, Any] = {
            "version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "playlist_id": playlist_id,
            "playlist_name": playlist_name,
            "last_scanned_position": last_scanned_position,
            "total_playlist_items": total_playlist_items,
            "scan_complete": scan_complete,
            "auto_count": len(auto_proposals),
            "review_count": len(review_proposals),
            "auto_upgrades": [p.to_dict() for p in auto_proposals],
            "needs_review": [p.to_dict() for p in review_proposals],
        }
        atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    @staticmethod
    def load_upgrade_review(
        path: str | Path,
    ) -> tuple[str, list[AlbumUpgradeProposal], dict[str, Any]]:
        """Load previously saved album-upgrade proposals and checkpoint metadata."""
        source = Path(path).expanduser()
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not payload.get("playlist_id"):
            raise ValueError(f"Invalid album-upgrade review file: {source}")
        playlist_id = str(payload["playlist_id"])
        raw_auto = payload.get("auto_upgrades") or []
        raw_review = payload.get("needs_review") or []
        proposals = [
            AlbumUpgradeProposal.from_dict(item)
            for item in (*raw_auto, *raw_review)
            if isinstance(item, dict)
        ]
        proposals.sort(key=lambda p: p.position)
        meta = {
            "playlist_id": playlist_id,
            "playlist_name": payload.get("playlist_name"),
            "created_at": payload.get("created_at"),
            "last_scanned_position": payload.get("last_scanned_position"),
            "total_playlist_items": payload.get("total_playlist_items"),
            "scan_complete": bool(payload.get("scan_complete", True)),
            "auto_count": sum(1 for p in proposals if not p.requires_confirmation),
            "review_count": sum(1 for p in proposals if p.requires_confirmation),
        }
        return playlist_id, proposals, meta

    @staticmethod
    def prune_upgrade_review(
        path: str | Path,
        resolved_keys: set[tuple[int, str]],
    ) -> dict[str, Any]:
        """Remove decided/applied proposals from a review JSON while preserving scan checkpoints.

        Acquires the same ``<review-file>.lock`` file used by ``upgrade_playlist_batch.py``
        and re-reads the file under the lock so concurrent scheduled scan ticks never lose
        newly discovered proposals or updated ``last_scanned_position`` checkpoints.
        """
        target = Path(path).expanduser().resolve()
        lock_path = target.with_suffix(target.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            import fcntl  # type: ignore[import-not-found]
        except ImportError:
            fcntl = None  # type: ignore[assignment]

        with lock_path.open("w", encoding="utf-8") as lock_fh:
            if fcntl is not None:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

            playlist_id, current_proposals, meta = PlaylistsManager.load_upgrade_review(target)
            remaining: list[AlbumUpgradeProposal] = []
            removed = 0
            for prop in current_proposals:
                key = (prop.position, prop.current_item.uri or prop.current_item.id or "")
                if key in resolved_keys:
                    removed += 1
                else:
                    remaining.append(prop)

            payload = PlaylistsManager.save_upgrade_review(
                target,
                playlist_id,
                remaining,
                playlist_name=meta.get("playlist_name"),
                last_scanned_position=meta.get("last_scanned_position"),
                total_playlist_items=meta.get("total_playlist_items"),
                scan_complete=bool(meta.get("scan_complete", True)),
            )

        return {
            "removed": removed,
            "remaining_auto": int(payload["auto_count"]),
            "remaining_review": int(payload["review_count"]),
            "last_scanned_position": meta.get("last_scanned_position"),
            "total_playlist_items": meta.get("total_playlist_items"),
            "scan_complete": bool(meta.get("scan_complete", True)),
        }

    @staticmethod
    def _filter_compilation_proposals(
        proposals: list[AlbumUpgradeProposal],
    ) -> tuple[list[AlbumUpgradeProposal], list[AlbumUpgradeProposal]]:
        """Remove or demote compilation-album candidates from pre-scanned proposals.

        - If ``candidate`` is a compilation and ``exact_duration_alternative`` is a
          non-compilation track, promotes the non-compilation exact alternative to
          an automatic upgrade.
        - If ``candidate`` is a compilation with no non-compilation alternative,
          drops the proposal and includes it in the returned ``dropped`` list.
        - If ``candidate`` is not a compilation but ``exact_duration_alternative``
          is, strips the compilation alternative.
        """
        kept: list[AlbumUpgradeProposal] = []
        dropped: list[AlbumUpgradeProposal] = []
        for prop in proposals:
            cand_is_comp = (prop.candidate.album_type or "").lower() == "compilation"
            alt = prop.exact_duration_alternative
            alt_is_comp = (
                alt is not None and (alt.album_type or "").lower() == "compilation"
            )
            if cand_is_comp:
                if alt is not None and not alt_is_comp:
                    orig = prop.current_item.track
                    diff_ms = abs(alt.duration_ms - orig.duration_ms) if orig else 0
                    alt_tracks = (
                        prop.exact_duration_alternative_tracks
                        or alt.album_total_tracks
                        or prop.current_album_tracks
                    )
                    sim = (
                        track_name_similarity(orig.name, alt.name)
                        if orig
                        else prop.name_similarity
                    )
                    kept.append(
                        AlbumUpgradeProposal(
                            playlist_id=prop.playlist_id,
                            position=prop.position,
                            current_item=prop.current_item,
                            current_album_tracks=prop.current_album_tracks,
                            candidate=alt,
                            candidate_album_tracks=alt_tracks,
                            name_similarity=sim,
                            duration_diff_ms=diff_ms,
                            requires_confirmation=False,
                            exact_duration_alternative=None,
                            exact_duration_alternative_tracks=None,
                        )
                    )
                else:
                    dropped.append(prop)
            elif alt_is_comp:
                kept.append(
                    AlbumUpgradeProposal(
                        playlist_id=prop.playlist_id,
                        position=prop.position,
                        current_item=prop.current_item,
                        current_album_tracks=prop.current_album_tracks,
                        candidate=prop.candidate,
                        candidate_album_tracks=prop.candidate_album_tracks,
                        name_similarity=prop.name_similarity,
                        duration_diff_ms=prop.duration_diff_ms,
                        requires_confirmation=prop.requires_confirmation,
                        exact_duration_alternative=None,
                        exact_duration_alternative_tracks=None,
                    )
                )
            else:
                kept.append(prop)
        return kept, dropped

    def upgrade_to_largest_albums(
        self,
        playlist_ref: Any,
        *,
        max_duration_diff_ms: int = 1000,
        min_name_similarity: float = 0.85,
        exclude_compilations: bool = True,
        exact_artists: bool = True,
        match_explicit: bool = True,
        search_limit: int = 10,
        use_isrc: bool = True,
        check_artist_albums: bool = True,
        max_artist_albums: int = 3,
        max_current_album_tracks: int | None = None,
        max_api_calls: int | None = None,
        items: list[PlaylistItem] | None = None,
        lookup_cache: UpgradeLookupCache | None = None,
        proposals: list[AlbumUpgradeProposal] | None = None,
        on_scan_complete: Callable[
            [list[AlbumUpgradeProposal], list[AlbumUpgradeProposal]], None
        ]
        | None = None,
        confirm_callback: Callable[[AlbumUpgradeProposal], Any]
        | None = None,
        auto_approve_duration_mismatch: bool = False,
        preserve_oldest_added_at: bool = True,
        completed_out: list[AlbumUpgradeProposal] | None = None,
        recalled_skipped_out: list[AlbumUpgradeProposal] | None = None,
        decision_store: UpgradeDecisionStore | None = None,
        use_decisions: bool = True,
        record_decisions: bool = True,
        source_playlist_name: str | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Replace playlist tracks with matching instances on larger albums.

        - Scans all tracks first (or uses pre-scanned ``proposals``).
        - Excludes Spotify compilation albums (``album_type == "compilation"``)
          by default, both during live scans and when applying pre-saved
          ``proposals`` (pass ``exclude_compilations=False`` to opt in).
        - When ``decision_store`` is supplied and ``use_decisions=True``,
          automatically recalls previously approved swaps and skips previously
          declined candidates without re-prompting.
        - Calls ``on_scan_complete(auto_proposals, review_proposals)`` once the
          full scan finishes and before any interactive review prompts start.
        - Automatically replaces tracks whose name similarity is
          ``>= min_name_similarity`` and duration differs by
          ``<= max_duration_diff_ms`` (1 second by default).
        - For tracks with a very similar name on a larger album whose duration
          differs by more than ``max_duration_diff_ms``, invokes
          ``confirm_callback(proposal)`` so the caller can decide whether to
          replace (return ``True`` or a specific ``Track``), skip (``False`` /
          ``None``), or defer remaining prompts (:data:`DEFER_UPGRADE_REVIEW`).
        """
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("upgrade playlist albums", dry_run)

        filtered_compilations: list[dict[str, Any]] = []
        if proposals is None:
            proposals = self.find_album_upgrades(
                playlist_id,
                max_duration_diff_ms=max_duration_diff_ms,
                min_name_similarity=min_name_similarity,
                exclude_compilations=exclude_compilations,
                exact_artists=exact_artists,
                match_explicit=match_explicit,
                search_limit=search_limit,
                use_isrc=use_isrc,
                check_artist_albums=check_artist_albums,
                max_artist_albums=max_artist_albums,
                max_current_album_tracks=max_current_album_tracks,
                max_api_calls=max_api_calls,
                items=items,
                lookup_cache=lookup_cache,
            )
        elif exclude_compilations:
            proposals, dropped_comp = self._filter_compilation_proposals(proposals)
            filtered_compilations = [p.to_dict() for p in dropped_comp]

        raw_auto = [p for p in proposals if not p.requires_confirmation]
        raw_review = [p for p in proposals if p.requires_confirmation]

        recalled_approved: list[tuple[AlbumUpgradeProposal, Track]] = []
        recalled_approved_keys: set[tuple[int, str]] = set()
        recalled_skipped: list[dict[str, Any]] = []
        auto_proposals: list[AlbumUpgradeProposal] = []
        review_proposals: list[AlbumUpgradeProposal] = []

        if use_decisions and decision_store is not None:
            for prop in raw_auto:
                old_uri = prop.current_item.uri
                recalled = decision_store.get_approval(
                    old_uri, exclude_compilations=exclude_compilations
                )
                if recalled is not None and recalled.uri != old_uri:
                    recalled_approved.append((prop, recalled))
                    recalled_approved_keys.add(
                        (prop.position, old_uri or prop.current_item.id or "")
                    )
                elif decision_store.is_declined(old_uri, prop.candidate.uri):
                    recalled_skipped.append(prop.to_dict())
                    if recalled_skipped_out is not None:
                        recalled_skipped_out.append(prop)
                else:
                    auto_proposals.append(prop)

            for prop in raw_review:
                old_uri = prop.current_item.uri
                recalled = decision_store.get_approval(
                    old_uri, exclude_compilations=exclude_compilations
                )
                if recalled is not None and recalled.uri != old_uri:
                    recalled_approved.append((prop, recalled))
                    recalled_approved_keys.add(
                        (prop.position, old_uri or prop.current_item.id or "")
                    )
                    continue
                cand_declined = decision_store.is_declined(old_uri, prop.candidate.uri)
                if cand_declined:
                    alt = prop.exact_duration_alternative
                    if alt is not None and not decision_store.is_declined(old_uri, alt.uri):
                        orig = prop.current_item.track
                        alt_diff = abs(alt.duration_ms - orig.duration_ms) if orig else 0
                        alt_tracks = (
                            prop.exact_duration_alternative_tracks
                            or alt.album_total_tracks
                            or prop.current_album_tracks
                        )
                        alt_sim = (
                            track_name_similarity(orig.name, alt.name)
                            if orig
                            else prop.name_similarity
                        )
                        review_proposals.append(
                            AlbumUpgradeProposal(
                                playlist_id=prop.playlist_id,
                                position=prop.position,
                                current_item=prop.current_item,
                                current_album_tracks=prop.current_album_tracks,
                                candidate=alt,
                                candidate_album_tracks=alt_tracks,
                                name_similarity=alt_sim,
                                duration_diff_ms=alt_diff,
                                requires_confirmation=True,
                                exact_duration_alternative=None,
                                exact_duration_alternative_tracks=None,
                            )
                        )
                    else:
                        recalled_skipped.append(prop.to_dict())
                        if recalled_skipped_out is not None:
                            recalled_skipped_out.append(prop)
                else:
                    review_proposals.append(prop)
        else:
            auto_proposals = raw_auto
            review_proposals = raw_review

        if on_scan_complete is not None:
            on_scan_complete(
                [p for p, _ in recalled_approved] + auto_proposals,
                review_proposals,
            )

        approved: list[tuple[AlbumUpgradeProposal, Track]] = list(recalled_approved) + [
            (prop, prop.candidate) for prop in auto_proposals
        ]
        skipped: list[dict[str, Any]] = []
        needs_confirmation: list[dict[str, Any]] = []
        newly_declined_pairs: list[tuple[str, str]] = []
        interactive_approved_keys: set[tuple[int, str]] = set()

        deferred = False
        for prop in review_proposals:
            if deferred:
                needs_confirmation.append(prop.to_dict())
                continue
            if confirm_callback is not None:
                choice = confirm_callback(prop)
                if choice is DEFER_UPGRADE_REVIEW:
                    deferred = True
                    needs_confirmation.append(prop.to_dict())
                elif isinstance(choice, Track):
                    approved.append((prop, choice))
                    interactive_approved_keys.add(
                        (prop.position, prop.current_item.uri or prop.current_item.id or "")
                    )
                elif choice is True:
                    approved.append((prop, prop.candidate))
                    interactive_approved_keys.add(
                        (prop.position, prop.current_item.uri or prop.current_item.id or "")
                    )
                else:
                    skipped.append(prop.to_dict())
                    if prop.current_item.uri:
                        newly_declined_pairs.append(
                            (prop.current_item.uri, prop.candidate.uri)
                        )
                        if (
                            prop.exact_duration_alternative is not None
                            and prop.exact_duration_alternative.uri
                        ):
                            newly_declined_pairs.append(
                                (
                                    prop.current_item.uri,
                                    prop.exact_duration_alternative.uri,
                                )
                            )
            elif auto_approve_duration_mismatch:
                approved.append((prop, prop.candidate))
            elif prop.exact_duration_alternative is not None:
                approved.append((prop, prop.exact_duration_alternative))
            else:
                needs_confirmation.append(prop.to_dict())

        # Persist explicit interactive declines immediately (even if no swaps run or apply later hits 429)
        if (
            not is_dry_run
            and record_decisions
            and decision_store is not None
            and newly_declined_pairs
        ):
            for old_u, cand_u in newly_declined_pairs:
                decision_store.record_decline(
                    old_u,
                    cand_u,
                    source_playlist=source_playlist_name or playlist_id,
                    save=False,
                )
            decision_store.save()

        upgraded_records: list[dict[str, Any]] = []
        replacement_uris: list[str] = []
        preserved_ts_by_uri: dict[str, str] = {}
        skipped_stale: list[dict[str, Any]] = []
        applied_pairs: list[tuple[int, AlbumUpgradeProposal, Track]] = []

        if not is_dry_run and approved:
            live_items = self.items(playlist_id)
            positions_by_uri: dict[str, list[int]] = defaultdict(list)
            for idx, live_item in enumerate(live_items):
                if live_item.uri:
                    positions_by_uri[live_item.uri].append(idx)

            claimed_positions: set[int] = set()
            resolved_swaps: list[tuple[int, AlbumUpgradeProposal, Track]] = []
            deferred_fallback: list[tuple[AlbumUpgradeProposal, Track]] = []
            # Pass 1: claim all exact-position matches (and detect already-upgraded slots)
            # before running nearest-unclaimed fallback so drifted earlier proposals can
            # never steal the exact live slot of a later proposal for the same duplicate URI.
            for prop, chosen in approved:
                expected_uri = prop.current_item.uri
                if (
                    expected_uri
                    and 0 <= prop.position < len(live_items)
                    and live_items[prop.position].uri == expected_uri
                    and prop.position not in claimed_positions
                ):
                    claimed_positions.add(prop.position)
                    resolved_swaps.append((prop.position, prop, chosen))
                elif (
                    0 <= prop.position < len(live_items)
                    and chosen.uri
                    and live_items[prop.position].uri == chosen.uri
                ):
                    # Slot at prop.position was already upgraded to the chosen track;
                    # do not fall back and hijack an unrelated duplicate copy elsewhere.
                    skipped_stale.append(prop.to_dict())
                else:
                    deferred_fallback.append((prop, chosen))

            # Pass 2: fallback to nearest unclaimed matching URI for drifted proposals.
            for prop, chosen in deferred_fallback:
                expected_uri = prop.current_item.uri
                target_pos: int | None = None
                if expected_uri:
                    unclaimed = [
                        p
                        for p in positions_by_uri.get(expected_uri, [])
                        if p not in claimed_positions
                    ]
                    if unclaimed:
                        target_pos = min(unclaimed, key=lambda p: abs(p - prop.position))
                if target_pos is None:
                    skipped_stale.append(prop.to_dict())
                    continue
                claimed_positions.add(target_pos)
                resolved_swaps.append((target_pos, prop, chosen))

            if (
                resolved_swaps
                and not self._library.is_offline
                and self._library.quota.daily_budget is not None
                and self._library.quota.enforce_daily_budget
            ):
                self._library.quota.daily_budget.check_budget(
                    {"playlists": 2 * len(resolved_swaps)}
                )

            # Apply from highest live position downward so earlier indices never shift.
            # In offline mode, defer backup JSON writes so hundreds of swaps produce a
            # single save instead of rewriting the whole backup after every edit.
            resolved_swaps.sort(key=lambda triple: triple[0], reverse=True)
            use_offline_inplace = hasattr(self._sp, "replace_playlist_item_at")
            with self._library.deferred_save(), self._progress.task(
                "Upgrading tracks to larger albums",
                total=len(resolved_swaps),
                unit="tracks",
            ) as task:
                try:
                    for target_pos, prop, chosen in resolved_swaps:
                        slot_added_at = (
                            live_items[target_pos].added_at or prop.current_item.added_at
                        )
                        replacement_item = PlaylistItem(
                            position=target_pos,
                            added_at=slot_added_at,
                            added_by=live_items[target_pos].added_by or prop.current_item.added_by,
                            is_local=False,
                            item_type="track",
                            track=chosen,
                        )
                        if use_offline_inplace:
                            # Fast O(1) in-place offline swap: preserves per-slot
                            # added_at/added_by without list shifts or nested bars.
                            self._sp.replace_playlist_item_at(
                                playlist_id,
                                target_pos,
                                chosen,
                                preserve_added_at=preserve_oldest_added_at,
                                added_at=(
                                    slot_added_at
                                    if preserve_oldest_added_at and slot_added_at
                                    else None
                                ),
                            )
                            live_items[target_pos] = replacement_item
                        else:
                            if hasattr(self._sp, "register_track"):
                                self._sp.register_track(chosen)
                            # Add upgraded track first, then remove the shifted original at
                            # target_pos + 1 so an interrupted swap leaves a harmless duplicate
                            # rather than losing a track from the playlist.
                            self.add_items(
                                playlist_id,
                                [chosen.uri],
                                position=target_pos,
                                dry_run=False,
                            )
                            live_items.insert(target_pos, replacement_item)
                            self.remove_positions(
                                playlist_id,
                                [target_pos + 1],
                                current_items=live_items,
                                dry_run=False,
                            )
                            del live_items[target_pos + 1]
                            if slot_added_at:
                                preserved_ts_by_uri[chosen.uri] = slot_added_at
                        applied_pairs.append((target_pos, prop, chosen))
                        if completed_out is not None:
                            completed_out.append(prop)
                        task.advance(1)
                finally:
                    if (
                        preserve_oldest_added_at
                        and preserved_ts_by_uri
                        and hasattr(self._sp, "preserve_playlist_timestamps")
                    ):
                        self._sp.preserve_playlist_timestamps(
                            playlist_id, preserved_ts_by_uri, keep_oldest=False
                        )
                    if (
                        record_decisions
                        and decision_store is not None
                        and applied_pairs
                    ):
                        recorded_any = False
                        for _pos, ap_prop, ap_chosen in applied_pairs:
                            if not ap_prop.current_item.uri:
                                continue
                            pkey = (
                                ap_prop.position,
                                ap_prop.current_item.uri or ap_prop.current_item.id or "",
                            )
                            src_label = (
                                "review"
                                if pkey in interactive_approved_keys
                                else ("recalled" if pkey in recalled_approved_keys else "auto")
                            )
                            if decision_store.record_approval(
                                ap_prop.current_item.uri,
                                ap_chosen,
                                old_track=ap_prop.current_item.track,
                                source_playlist=source_playlist_name or playlist_id,
                                source=src_label,
                                save=False,
                            ):
                                recorded_any = True
                        if recorded_any:
                            decision_store.save()
            applied_pairs.sort(key=lambda triple: triple[0])
        else:
            applied_pairs = [(prop.position, prop, chosen) for prop, chosen in approved]

        for applied_pos, prop, chosen in applied_pairs:
            replacement_uris.append(chosen.uri)
            old_track = prop.current_item.track
            pkey = (prop.position, prop.current_item.uri or prop.current_item.id or "")
            is_recalled = pkey in recalled_approved_keys
            is_exact_alt = (
                prop.exact_duration_alternative is not None
                and chosen.uri == prop.exact_duration_alternative.uri
                and bool(prop.exact_duration_alternative_tracks)
            )
            upgraded_records.append(
                {
                    "position": applied_pos,
                    "old_uri": prop.current_item.uri,
                    "old_name": prop.current_item.name,
                    "old_album": old_track.album_name if old_track else None,
                    "old_album_tracks": prop.current_album_tracks,
                    "new_uri": chosen.uri,
                    "new_name": chosen.name,
                    "new_album": chosen.album_name,
                    "new_album_tracks": chosen.album_total_tracks
                    or (
                        prop.exact_duration_alternative_tracks
                        if is_exact_alt
                        else prop.candidate_album_tracks
                    ),
                    "duration_diff_ms": abs(
                        chosen.duration_ms
                        - (old_track.duration_ms if old_track else 0)
                    ),
                    "auto_matched": not prop.requires_confirmation,
                    "recalled": is_recalled,
                }
            )

        return OperationResult(
            action="upgrade_albums",
            resource="playlist",
            item_ids=replacement_uris,
            dry_run=is_dry_run,
            batches=len(applied_pairs) * 2 if applied_pairs else 0,
            details={
                "playlist_id": playlist_id,
                "upgraded": upgraded_records,
                "skipped": skipped,
                "recalled_skipped": recalled_skipped,
                "recalled_approved_count": len(recalled_approved),
                "recalled_skipped_count": len(recalled_skipped),
                "skipped_stale": skipped_stale,
                "filtered_compilations": filtered_compilations,
                "needs_confirmation": needs_confirmation,
            },
        )

    def merge(
        self,
        source_refs: Iterable[Any],
        target_ref: Any | None = None,
        *,
        new_name: str | None = None,
        description: str = "",
        public: bool = False,
        deduplicate: bool = True,
        sort_by_oldest_added: bool = False,
        preserve_oldest_added_at: bool = True,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Merge items from multiple source playlists into a target or new playlist.

        - Tracks the earliest ``added_at`` timestamp for each URI across all
          source playlists.
        - When ``sort_by_oldest_added=True``, orders merged tracks chronologically
          from oldest ``added_at`` to newest (works in both online and offline modes).
        - In offline mode (when ``preserve_oldest_added_at=True``), preserves the
          oldest ``added_at`` timestamp for every merged track in the JSON backup
          (note: live Spotify's API always stamps newly added items with the
          current time).
        """
        if target_ref is None and not new_name:
            raise ValueError("Provide either target_ref or new_name when merging playlists.")

        is_dry_run = self._ensure_writable("merge playlists", dry_run)
        collected: list[tuple[str, str | None]] = []
        seen: set[str] = set()
        oldest_added_by_uri: dict[str, str] = {}
        source_ids: list[str] = []

        for src in source_refs:
            src_id = normalize_id(src, expected_type="playlist")
            source_ids.append(src_id)
            for item in self.iter_items(src_id):
                if not item.uri or item.is_local:
                    continue
                if item.added_at:
                    prev_oldest = oldest_added_by_uri.get(item.uri)
                    if prev_oldest is None or (
                        self._timestamp_sort_key(item.added_at, missing_last=True)
                        < self._timestamp_sort_key(prev_oldest, missing_last=True)
                    ):
                        oldest_added_by_uri[item.uri] = item.added_at
                if deduplicate and item.uri in seen:
                    continue
                seen.add(item.uri)
                collected.append((item.uri, item.added_at))

        if sort_by_oldest_added:
            if deduplicate:
                collected = [
                    (uri, oldest_added_by_uri.get(uri))
                    for uri, _ in collected
                ]
            collected.sort(
                key=lambda pair: self._timestamp_sort_key(pair[1], missing_last=True)
            )

        collected_uris = [uri for uri, _ in collected]

        with self._library.deferred_save():
            if target_ref is None:
                created = self.create(
                    new_name or "Merged Playlist",
                    description=description,
                    public=public,
                    dry_run=dry_run,
                )
                target_id = created.id
            else:
                target_id = normalize_id(target_ref, expected_type="playlist")

            # When creating a new playlist in dry-run mode, avoid querying the nonexistent dry-run ID.
            skip_dups = deduplicate and target_ref is not None
            result = self.add_items(
                target_id,
                collected_uris,
                skip_duplicates=skip_dups,
                dry_run=dry_run,
            )

            preserved_count = 0
            if (
                preserve_oldest_added_at
                and not is_dry_run
                and oldest_added_by_uri
                and hasattr(self._sp, "preserve_playlist_timestamps")
            ):
                preserved_count = self._sp.preserve_playlist_timestamps(
                    target_id, oldest_added_by_uri, keep_oldest=True
                )

        result.action = "merge"
        result.details["source_playlist_ids"] = source_ids
        result.details["target_playlist_id"] = target_id
        result.details["sort_by_oldest_added"] = sort_by_oldest_added
        result.details["preserved_timestamps"] = preserved_count
        return result

    def copy_saved_tracks(
        self,
        target_ref: Any | None = None,
        *,
        new_name: str | None = None,
        query: str | None = None,
        artist: str | None = None,
        album: str | None = None,
        limit: int | None = None,
        deduplicate: bool = True,
        public: bool = False,
        preserve_oldest_added_at: bool = True,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Copy (optionally filtered) Liked Songs into a target or newly created playlist."""
        if target_ref is None and not new_name:
            raise ValueError("Provide either target_ref or new_name.")

        is_dry_run = self._ensure_writable("copy saved tracks to playlist", dry_run)
        saved = self._library.tracks.list(
            limit=limit, query=query, artist=artist, album=album
        )
        uris: list[str] = []
        seen_uris: set[str] = set()
        added_by_uri: dict[str, str] = {}
        for st in saved:
            uri = st.track.uri
            if not uri or st.track.is_local:
                continue
            if st.added_at:
                prev_ts = added_by_uri.get(uri)
                if prev_ts is None or (
                    self._timestamp_sort_key(st.added_at, missing_last=True)
                    < self._timestamp_sort_key(prev_ts, missing_last=True)
                ):
                    added_by_uri[uri] = st.added_at
            if deduplicate and uri in seen_uris:
                continue
            seen_uris.add(uri)
            uris.append(uri)

        with self._library.deferred_save():
            if target_ref is None:
                created = self.create(
                    new_name or "Liked Songs Export",
                    description="Generated from Liked Songs via spotify-library",
                    public=public,
                    dry_run=dry_run,
                )
                target_id = created.id
            else:
                target_id = normalize_id(target_ref, expected_type="playlist")

            skip_dups = deduplicate and target_ref is not None
            result = self.add_items(
                target_id, uris, skip_duplicates=skip_dups, dry_run=dry_run
            )
            preserved_count = 0
            if (
                preserve_oldest_added_at
                and not is_dry_run
                and added_by_uri
                and hasattr(self._sp, "preserve_playlist_timestamps")
            ):
                preserved_count = self._sp.preserve_playlist_timestamps(
                    target_id, added_by_uri, keep_oldest=True
                )
        result.action = "copy_saved_tracks"
        result.details["target_playlist_id"] = target_id
        result.details["preserved_timestamps"] = preserved_count
        return result

    def resolve_playlist(self, ref_or_name: str, *, owned_only: bool = False) -> Playlist:
        """Resolve a playlist by ID/URI/URL first, or fall back to exact name lookup."""
        try:
            playlist_id = normalize_id(ref_or_name, expected_type="playlist")
            if (
                ref_or_name.startswith(("spotify:", "http://", "https://"))
                or playlist_id.startswith("offline_pl_")
                or len(playlist_id) == 22
            ):
                return self.get(playlist_id)
        except (RateLimitError, AuthenticationError):
            raise
        except Exception:
            pass

        matches = self.find_by_name(ref_or_name, exact=True, owned_only=owned_only)
        unique_matches: list[Playlist] = []
        seen_match_ids: set[str] = set()
        for pl in matches:
            if pl.id not in seen_match_ids:
                seen_match_ids.add(pl.id)
                unique_matches.append(pl)
        if len(unique_matches) == 1:
            return unique_matches[0]
        if len(unique_matches) > 1:
            ids = ", ".join(p.id for p in unique_matches)
            raise ResourceNotFoundError(
                f"Multiple playlists named {ref_or_name!r} found ({ids}); pass a playlist ID or URI."
            )
        raise ResourceNotFoundError(f"Playlist not found: {ref_or_name!r}")

    def diff(
        self,
        playlist1_ref: Any,
        playlist2_ref: Any,
        *,
        match_by: str = "uri",
    ) -> dict[str, Any]:
        """Compute the set difference ``playlist1 - playlist2``.

        Returns a dict containing both resolved :class:`Playlist` objects, counts,
        and ``only_in_playlist1`` (unique items in ``playlist1`` absent from
        ``playlist2``, preserving their first-seen order and positions in ``playlist1``).

        ``match_by`` controls track identity:
        - ``"uri"`` (default): exact Spotify URI / ID (fallback to normalized name + artists).
        - ``"isrc"``: track ISRC when present (fallback to URI / ID).
        - ``"name"``: normalized core track name + sorted artist names (catches same song across different releases).
        """
        mode = (match_by or "uri").strip().lower()
        if mode not in ("uri", "isrc", "name"):
            raise ValueError(
                f"Unsupported match_by={match_by!r}. Choose from: uri, isrc, name"
            )

        pl1 = (
            playlist1_ref
            if isinstance(playlist1_ref, Playlist)
            else self.resolve_playlist(str(playlist1_ref))
        )
        pl2 = (
            playlist2_ref
            if isinstance(playlist2_ref, Playlist)
            else self.resolve_playlist(str(playlist2_ref))
        )
        items1 = self.items(pl1.id)
        items2 = self.items(pl2.id)

        def _uri_or_id_key(item: PlaylistItem) -> str | None:
            if item.uri:
                uri = item.uri.strip()
                parts = uri.split(":", 2)
                if (
                    len(parts) == 3
                    and parts[0].lower() == "spotify"
                    and parts[1].lower() != "local"
                ):
                    return f"uri:spotify:{parts[1].lower()}:{parts[2]}"
                return f"uri:{uri}"
            if item.id:
                return f"id:{item.id.strip()}"
            return None

        def _normalized_artists(artists: Iterable[str]) -> str:
            return "|".join(
                sorted(
                    (normalize_track_name(a) or a.strip().lower())
                    for a in artists
                    if a and a.strip()
                )
            )

        def _item_key(item: PlaylistItem) -> str:
            if mode == "isrc" and item.track and item.track.isrc:
                clean_isrc = item.track.isrc.strip()
                if clean_isrc:
                    return f"isrc:{clean_isrc.upper()}"
            if mode == "name":
                if item.track:
                    artists = _normalized_artists(item.track.artists)
                    return f"name:{core_track_name(item.track.name)}::{artists}"
                if item.episode:
                    show_key = normalize_track_name(item.episode.show_name or "")
                    return f"ep:{normalize_track_name(item.episode.name)}::{show_key}"
            uid_key = _uri_or_id_key(item)
            if uid_key:
                return uid_key
            if item.track:
                artists = _normalized_artists(item.track.artists)
                return f"fallback:{normalize_track_name(item.track.name)}::{artists}"
            return f"pos:{item.position}:{item.name}"

        keys2: set[str] = set()
        match_keys2: set[str] = set()
        for it in items2:
            k = _item_key(it)
            keys2.add(k)
            match_keys2.add(k)
            if mode == "isrc":
                uid_k = _uri_or_id_key(it)
                if uid_k:
                    match_keys2.add(uid_k)

        seen1: set[str] = set()
        only_in_1: list[PlaylistItem] = []
        in_both = 0

        for it in items1:
            key = _item_key(it)
            if key in seen1:
                continue
            seen1.add(key)
            matched = key in match_keys2
            if not matched and mode == "isrc":
                uid_k = _uri_or_id_key(it)
                if uid_k and uid_k in match_keys2:
                    matched = True
            if matched:
                in_both += 1
            else:
                only_in_1.append(it)

        return {
            "playlist1": pl1,
            "playlist2": pl2,
            "match_by": mode,
            "playlist1_total": len(items1),
            "playlist2_total": len(items2),
            "playlist1_unique": len(seen1),
            "playlist2_unique": len(keys2),
            "in_both_count": in_both,
            "only_in_playlist1": only_in_1,
        }

    def push_from_backup(
        self,
        playlist_ref: str,
        *,
        backup_path: str | Path | None = None,
        create_new: bool = False,
        replace_existing: bool = False,
        name: str | None = None,
        description: str | None = None,
        public: bool | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Push a single playlist from your local JSON backup up to Spotify online.

        - Reads the playlist and all its items locally from your JSON backup (0 read API calls).
        - Runs a pre-flight 24h budget check *before* creating or modifying anything online so
          a playlist is never left half-uploaded.
        - For offline-only playlists (``offline_pl_*``), creates the live Spotify playlist,
          uploads all valid tracks in 100-track batches, and updates the local JSON backup
          to replace ``offline_pl_*`` with the real Spotify playlist ID.
        """
        import math

        from ..client import SpotifyLibrary
        from ..offline import find_latest_backup, write_completion_index

        if create_new and replace_existing:
            raise ValueError("Cannot combine --create-new and --replace-existing.")

        if self._library.is_offline:
            raise SpotifyLibraryError(
                "playlists push uploads a local backup playlist to Spotify; re-run with --online."
            )

        is_dry_run = self._ensure_writable("push playlist from backup", dry_run)
        resolved_backup = find_latest_backup(backup_path)
        backup_lib = SpotifyLibrary.from_backup(resolved_backup, auto_save=False)
        b_pl = backup_lib.playlists.resolve_playlist(playlist_ref)
        b_items = backup_lib.playlists.items(b_pl.id, show_progress=False)

        has_items_map = getattr(backup_lib.sp, "_playlist_has_items", None)
        if (
            isinstance(has_items_map, dict)
            and has_items_map.get(b_pl.id) is False
        ) or (not b_items and b_pl.total_tracks > 0):
            raise SpotifyLibraryError(
                f"Backup playlist '{b_pl.name}' ({b_pl.id}) has no saved track items "
                f"(backup reports {b_pl.total_tracks} tracks — was it exported with "
                "--no-playlist-items?). Refusing to push an empty track list."
            )

        valid_uris: list[str] = []
        skipped_local = 0
        skipped_unavailable = 0
        for item in b_items:
            uri = (item.uri or "").strip()
            if item.is_local or uri.startswith("spotify:local:"):
                skipped_local += 1
                continue
            if not uri or not uri.startswith(("spotify:track:", "spotify:episode:")):
                skipped_unavailable += 1
                continue
            try:
                normalized = normalize_uri(uri, default_type="track")
            except InvalidSpotifyIDError:
                skipped_unavailable += 1
                continue
            valid_uris.append(normalized)

        target_name = name if name is not None else b_pl.name
        target_desc = description if description is not None else (b_pl.description or "")
        target_public = public if public is not None else bool(b_pl.public)
        target_collab = bool(b_pl.collaborative) and not target_public

        is_offline_only = b_pl.id.startswith("offline_pl_")
        if is_offline_only or create_new:
            mode = "create"
            item_batches = (
                int(math.ceil(len(valid_uris) / self.MAX_ITEMS_BATCH_SIZE))
                if valid_uris
                else 0
            )
            planned_calls: dict[str, int] = {"playlists": 1 + item_batches}
        else:
            if not replace_existing:
                raise SpotifyLibraryError(
                    f"Playlist '{b_pl.name}' ({b_pl.id}) already has a live Spotify ID. "
                    "Pass --replace-existing to overwrite its live tracks on Spotify, or "
                    "--create-new to upload a separate new copy."
                )
            mode = "replace"
            item_batches = max(
                1,
                int(math.ceil(len(valid_uris) / self.MAX_ITEMS_BATCH_SIZE))
                if valid_uris
                else 1,
            )
            planned_calls = {"playlists": 1 + item_batches}

        total_planned_calls = sum(planned_calls.values())

        if (
            not is_dry_run
            and self._library.quota.daily_budget is not None
            and self._library.quota.enforce_daily_budget
        ):
            self._library.quota.daily_budget.check_budget(planned_calls)

        if is_dry_run:
            return OperationResult(
                action="push_playlist_from_backup",
                resource="playlist",
                item_ids=valid_uris,
                dry_run=True,
                batches=item_batches,
                details={
                    "mode": mode,
                    "source_playlist_id": b_pl.id,
                    "target_playlist_id": b_pl.id if mode == "replace" else "(new playlist)",
                    "playlist_name": target_name,
                    "public": target_public,
                    "total_backup_items": len(b_items),
                    "valid_items": len(valid_uris),
                    "skipped_local": skipped_local,
                    "skipped_unavailable": skipped_unavailable,
                    "planned_api_calls": planned_calls,
                    "total_planned_api_calls": total_planned_calls,
                    "backup_path": str(resolved_backup),
                    "backup_updated": False,
                },
            )

        backup_updated = False
        if mode == "create":
            created = self.create(
                target_name,
                description=target_desc,
                public=target_public,
                collaborative=target_collab,
                dry_run=False,
            )
            target_id = created.id

            # Update offline_pl_* entry in the local backup JSON immediately after
            # create() (before add_items()) so an interruption mid-upload does not
            # leave the backup pointing at offline_pl_* and create a duplicate on retry.
            # When --create-new is explicitly passed, leave the original entry intact.
            if is_offline_only and not create_new:
                raw_backup = json.loads(resolved_backup.read_text(encoding="utf-8"))
                for pl_entry in raw_backup.get("playlists") or []:
                    if isinstance(pl_entry, dict) and pl_entry.get("id") == b_pl.id:
                        pl_entry["id"] = created.id
                        pl_entry["uri"] = created.uri or f"spotify:playlist:{created.id}"
                        if created.url:
                            pl_entry["url"] = created.url
                        if created.owner_id:
                            pl_entry["owner_id"] = created.owner_id
                        if created.owner_name:
                            pl_entry["owner_name"] = created.owner_name
                        if created.snapshot_id:
                            pl_entry["snapshot_id"] = created.snapshot_id
                        pl_entry["name"] = target_name
                        pl_entry["description"] = target_desc
                        pl_entry["public"] = target_public
                        pl_entry["collaborative"] = target_collab
                        backup_updated = True
                        break
                if backup_updated:
                    atomic_write_text(
                        resolved_backup,
                        json.dumps(raw_backup, indent=2, ensure_ascii=False),
                    )
                    write_completion_index(raw_backup, resolved_backup)

            if valid_uris:
                self.add_items(target_id, valid_uris, dry_run=False)
        else:
            target_id = b_pl.id
            self.update_details(
                target_id,
                name=target_name,
                description=target_desc,
                public=target_public,
                collaborative=target_collab,
                dry_run=False,
            )
            self.replace_items(target_id, valid_uris, dry_run=False)

        return OperationResult(
            action="push_playlist_from_backup",
            resource="playlist",
            item_ids=valid_uris,
            dry_run=False,
            batches=item_batches,
            details={
                "mode": mode,
                "source_playlist_id": b_pl.id,
                "target_playlist_id": target_id,
                "playlist_name": target_name,
                "public": target_public,
                "total_backup_items": len(b_items),
                "valid_items": len(valid_uris),
                "skipped_local": skipped_local,
                "skipped_unavailable": skipped_unavailable,
                "planned_api_calls": planned_calls,
                "total_planned_api_calls": total_planned_calls,
                "backup_path": str(resolved_backup),
                "backup_updated": backup_updated,
            },
        )

    def _collect_artist_genres(
        self,
        items: list[PlaylistItem],
        *,
        lookup_cache: UpgradeLookupCache | None = None,
        fetch_artist_genres: bool = False,
        max_api_calls: int | None = None,
    ) -> tuple[
        dict[str, list[str]],
        dict[str, list[str]],
        dict[str, Any],
    ]:
        """Gather artist genres from local backup, SQLite cache, and optional online fetches."""
        genres_by_id: dict[str, list[str]] = {}
        genres_by_name: dict[str, list[str]] = {}

        # Count artist frequency so any budget-capped online enrichment covers
        # the highest-impact artists in the playlist first.
        artist_freq: dict[str, int] = defaultdict(int)
        for item in items:
            if item.track is None or item.is_local:
                continue
            for aid in item.track.artist_ids:
                if aid:
                    artist_freq[aid] += 1

        # 1. Local offline catalog / followed artists (0 API calls)
        raw_sp = getattr(self._sp, "unwrapped", self._sp)
        catalog_artists = getattr(raw_sp, "_catalog_artists", None)
        if isinstance(catalog_artists, dict):
            for aid, art_raw in catalog_artists.items():
                if not isinstance(art_raw, dict):
                    continue
                g = [str(x).strip() for x in (art_raw.get("genres") or []) if str(x).strip()]
                if g:
                    genres_by_id[aid] = g
                    name = str(art_raw.get("name") or "").strip().lower()
                    if name:
                        genres_by_name[name] = g

        # 2. Persistent SQLite artist cache (0 API calls; also works offline)
        cached_ids: set[str] = set()
        if lookup_cache is not None:
            for aid in artist_freq:
                cached_artist = lookup_cache.get_artist(aid)
                if cached_artist is not None:
                    cached_ids.add(aid)
                    if cached_artist.genres:
                        genres_by_id[aid] = list(cached_artist.genres)
                        if cached_artist.name:
                            genres_by_name[cached_artist.name.strip().lower()] = list(
                                cached_artist.genres
                            )

        # 3. Optional online artist-genre enrichment (budget & rate-limit safe)
        fetched = 0
        stopped_early = False
        stop_reason: str | None = None
        if fetch_artist_genres and not self._library.is_offline:
            missing_ids = [
                aid
                for aid, _ in sorted(
                    artist_freq.items(), key=lambda pair: (-pair[1], pair[0])
                )
                if aid not in genres_by_id and aid not in cached_ids
            ]
            if missing_ids:
                calls_at_start = self._library.quota.session_calls
                with self._progress.task(
                    "Fetching artist genres",
                    total=len(missing_ids),
                    unit="artists",
                ) as task:
                    for aid in missing_ids:
                        if max_api_calls is not None and (
                            self._library.quota.session_calls - calls_at_start
                        ) >= max_api_calls:
                            stopped_early = True
                            stop_reason = f"max_api_calls ({max_api_calls})"
                            break
                        try:
                            artist = self._library.artists.get(aid)
                        except (DailyBudgetExceededError, RateLimitError) as exc:
                            stopped_early = True
                            stop_reason = str(exc)
                            break
                        except AuthenticationError:
                            raise
                        except Exception:
                            task.advance(1)
                            continue
                        fetched += 1
                        if lookup_cache is not None:
                            lookup_cache.set_artist(artist)
                        if artist.genres:
                            genres_by_id[aid] = list(artist.genres)
                            if artist.name:
                                genres_by_name[artist.name.strip().lower()] = list(
                                    artist.genres
                                )
                        task.advance(1)

        artists_with_genres = sum(1 for aid in artist_freq if aid in genres_by_id)
        stats = {
            "unique_artists": len(artist_freq),
            "artists_with_genres": artists_with_genres,
            "artist_genres_fetched": fetched,
            "artist_genres_stopped_early": stopped_early,
            "artist_genres_stop_reason": stop_reason,
        }
        return genres_by_id, genres_by_name, stats

    def plan_split(
        self,
        playlist_ref: Any,
        *,
        by: str = "genre",
        all_artists: bool = False,
        multi_assign: bool = False,
        min_tracks: int = 1,
        max_playlists: int | None = None,
        other_bucket: str | None = None,
        only: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
        include_unknown: bool = True,
        name_template: str = "{source} - {category}",
        rules: list[SplitRule] | None = None,
        rules_path: str | Path | None = None,
        unmatched_bucket: str | None = None,
        metadata_csv: str | Path | None = None,
        lookup_cache: UpgradeLookupCache | None = None,
        fetch_artist_genres: bool = False,
        max_api_calls: int | None = None,
        reference_year: int | None = None,
    ) -> SplitPlan:
        """Preview how a playlist will be divided into sub-playlists without writing."""
        mode = by.strip().lower()
        if mode not in SPLIT_MODES:
            valid = ", ".join(SPLIT_MODES)
            raise ValueError(f"Unsupported split mode {by!r}. Choose from: {valid}")

        resolved_rules = list(rules) if rules is not None else None
        resolved_unmatched = unmatched_bucket
        if rules_path is not None:
            loaded_rules, file_unmatched = load_split_rules(rules_path)
            resolved_rules = loaded_rules
            if resolved_unmatched is None:
                resolved_unmatched = file_unmatched
        if mode == "rules" and not resolved_rules:
            raise ValueError(
                "Split mode 'rules' requires rules or rules_path (a JSON rules file)."
            )

        meta_map: dict[str, TrackMetadata] = (
            load_metadata_csv(metadata_csv) if metadata_csv is not None else {}
        )

        pl = (
            playlist_ref
            if isinstance(playlist_ref, Playlist)
            else self.resolve_playlist(str(playlist_ref))
        )
        current_items = self.items(pl.id)

        genres_by_id: dict[str, list[str]] = {}
        genres_by_name: dict[str, list[str]] = {}
        genre_stats: dict[str, Any] = {
            "unique_artists": 0,
            "artists_with_genres": 0,
            "artist_genres_fetched": 0,
            "artist_genres_stopped_early": False,
            "artist_genres_stop_reason": None,
        }
        if mode in ("genre", "subgenre", "mood", "rules"):
            genres_by_id, genres_by_name, genre_stats = self._collect_artist_genres(
                current_items,
                lookup_cache=lookup_cache,
                fetch_artist_genres=fetch_artist_genres,
                max_api_calls=max_api_calls,
            )

        return build_split_plan(
            source_playlist_id=pl.id,
            source_playlist_name=pl.name,
            items=current_items,
            by=mode,
            artist_genres_by_id=genres_by_id,
            artist_genres_by_name=genres_by_name,
            metadata_by_track=meta_map,
            rules=resolved_rules,
            unmatched_bucket=resolved_unmatched,
            all_artists=all_artists,
            multi_assign=multi_assign,
            min_tracks=min_tracks,
            max_playlists=max_playlists,
            other_bucket=other_bucket,
            only=list(only) if only is not None else None,
            exclude=list(exclude) if exclude is not None else None,
            include_unknown=include_unknown,
            name_template=name_template,
            reference_year=reference_year,
            unique_artists=int(genre_stats["unique_artists"]),
            artists_with_genres=int(genre_stats["artists_with_genres"]),
            artist_genres_fetched=int(genre_stats["artist_genres_fetched"]),
            artist_genres_stopped_early=bool(genre_stats["artist_genres_stopped_early"]),
            artist_genres_stop_reason=genre_stats["artist_genres_stop_reason"],
        )

    def split(
        self,
        playlist_ref: Any,
        *,
        by: str = "genre",
        all_artists: bool = False,
        multi_assign: bool = False,
        min_tracks: int = 1,
        max_playlists: int | None = None,
        other_bucket: str | None = None,
        only: Iterable[str] | None = None,
        exclude: Iterable[str] | None = None,
        include_unknown: bool = True,
        name_template: str = "{source} - {category}",
        rules: list[SplitRule] | None = None,
        rules_path: str | Path | None = None,
        unmatched_bucket: str | None = None,
        metadata_csv: str | Path | None = None,
        lookup_cache: UpgradeLookupCache | None = None,
        fetch_artist_genres: bool = False,
        max_api_calls: int | None = None,
        reference_year: int | None = None,
        existing_policy: str = "skip",
        sort_by: str | None = None,
        reverse: bool = False,
        public: bool = False,
        preserve_timestamps: bool = True,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Split a playlist into sub-playlists by category (works offline or online).

        ``existing_policy`` controls what happens when an owned playlist with the
        same generated name already exists:
        - ``"skip"`` (default): leave existing playlist untouched
        - ``"replace"``: overwrite its items & description with the new split
        - ``"append"``: append only tracks not already present in that playlist
        - ``"create-new"``: always create a brand-new playlist
        """
        policy = existing_policy.strip().lower()
        if policy not in EXISTING_POLICIES:
            valid = ", ".join(EXISTING_POLICIES)
            raise ValueError(
                f"Unsupported existing_policy={existing_policy!r}. Choose from: {valid}"
            )

        sort_key_map: dict[str, Callable[[PlaylistItem], Any]] = {
            "name": lambda pi: pi.name.lower(),
            "artist": lambda pi: (
                pi.track.artists_display.lower() if pi.track else ""
            ),
            "album": lambda pi: (
                (pi.track.album_name or "").lower() if pi.track else ""
            ),
            "added_at": lambda pi: self._timestamp_sort_key(
                pi.added_at, missing_last=False
            ),
            "duration": lambda pi: (pi.track.duration_ms if pi.track else 0),
            "popularity": lambda pi: ((pi.track.popularity or 0) if pi.track else 0),
            "release_date": lambda pi: (
                (pi.track.release_date or "") if pi.track else ""
            ),
        }
        if sort_by is not None and sort_by not in sort_key_map:
            valid_s = ", ".join(sorted(sort_key_map))
            raise ValueError(f"Unsupported sort_by={sort_by!r}. Choose from: {valid_s}")

        is_dry_run = self._ensure_writable("split playlist", dry_run)
        plan = self.plan_split(
            playlist_ref,
            by=by,
            all_artists=all_artists,
            multi_assign=multi_assign,
            min_tracks=min_tracks,
            max_playlists=max_playlists,
            other_bucket=other_bucket,
            only=only,
            exclude=exclude,
            include_unknown=include_unknown,
            name_template=name_template,
            rules=rules,
            rules_path=rules_path,
            unmatched_bucket=unmatched_bucket,
            metadata_csv=metadata_csv,
            lookup_cache=lookup_cache,
            fetch_artist_genres=fetch_artist_genres,
            max_api_calls=max_api_calls,
            reference_year=reference_year,
        )

        existing_by_name: dict[str, Playlist] = {}
        if policy != "create-new":
            me_id = self._library.user_id
            for pl in self.list():
                if pl.owner_id == me_id:
                    existing_by_name.setdefault(pl.name.strip().lower(), pl)

        created_records: list[dict[str, Any]] = []
        replaced_records: list[dict[str, Any]] = []
        appended_records: list[dict[str, Any]] = []
        skipped_existing: list[dict[str, Any]] = []
        created_or_updated_ids: list[str] = []
        total_batches = 0

        with self._library.deferred_save():
            for bucket in plan.buckets:
                bucket_items = list(bucket.items)
                if sort_by is not None:
                    bucket_items.sort(key=sort_key_map[sort_by], reverse=reverse)
                elif reverse:
                    bucket_items.reverse()

                # Deduplicate URIs within the bucket while keeping oldest added_at
                uris: list[str] = []
                seen_uris: set[str] = set()
                added_by_uri: dict[str, str] = {}
                for it in bucket_items:
                    if not it.uri:
                        continue
                    if it.added_at:
                        prev_ts = added_by_uri.get(it.uri)
                        if prev_ts is None or (
                            self._timestamp_sort_key(it.added_at, missing_last=True)
                            < self._timestamp_sort_key(prev_ts, missing_last=True)
                        ):
                            added_by_uri[it.uri] = it.added_at
                    if it.uri not in seen_uris:
                        seen_uris.add(it.uri)
                        uris.append(it.uri)

                existing_pl = existing_by_name.get(bucket.playlist_name.strip().lower())
                if existing_pl is not None and policy == "skip":
                    skipped_existing.append(
                        {
                            "category": bucket.category,
                            "playlist_name": bucket.playlist_name,
                            "playlist_id": existing_pl.id,
                            "count": len(uris),
                            "action": "skipped_existing",
                        }
                    )
                    continue

                if existing_pl is not None and policy == "replace":
                    if not is_dry_run:
                        self.update_details(
                            existing_pl.id,
                            description=bucket.description,
                            dry_run=False,
                        )
                        rep_res = self.replace_items(
                            existing_pl.id, uris, dry_run=False
                        )
                        total_batches += rep_res.batches
                        if (
                            preserve_timestamps
                            and added_by_uri
                            and hasattr(self._sp, "preserve_playlist_timestamps")
                        ):
                            self._sp.preserve_playlist_timestamps(
                                existing_pl.id, added_by_uri, keep_oldest=False
                            )
                    created_or_updated_ids.append(existing_pl.id)
                    replaced_records.append(
                        {
                            "category": bucket.category,
                            "playlist_name": bucket.playlist_name,
                            "playlist_id": existing_pl.id,
                            "count": len(uris),
                            "action": "replaced",
                        }
                    )
                elif existing_pl is not None and policy == "append":
                    added_count = len(uris)
                    if not is_dry_run:
                        add_res = self.add_items(
                            existing_pl.id,
                            uris,
                            skip_duplicates=True,
                            dry_run=False,
                        )
                        total_batches += add_res.batches
                        added_count = add_res.count
                        if (
                            preserve_timestamps
                            and added_by_uri
                            and hasattr(self._sp, "preserve_playlist_timestamps")
                        ):
                            self._sp.preserve_playlist_timestamps(
                                existing_pl.id, added_by_uri, keep_oldest=True
                            )
                    created_or_updated_ids.append(existing_pl.id)
                    appended_records.append(
                        {
                            "category": bucket.category,
                            "playlist_name": bucket.playlist_name,
                            "playlist_id": existing_pl.id,
                            "count": added_count,
                            "action": "appended",
                        }
                    )
                else:
                    new_pl = self.create(
                        bucket.playlist_name,
                        description=bucket.description,
                        public=public,
                        dry_run=is_dry_run,
                    )
                    if not is_dry_run:
                        if uris:
                            add_res = self.add_items(
                                new_pl.id, uris, dry_run=False
                            )
                            total_batches += add_res.batches
                        if (
                            preserve_timestamps
                            and added_by_uri
                            and hasattr(self._sp, "preserve_playlist_timestamps")
                        ):
                            self._sp.preserve_playlist_timestamps(
                                new_pl.id, added_by_uri, keep_oldest=False
                            )
                        existing_by_name[bucket.playlist_name.strip().lower()] = new_pl
                    created_or_updated_ids.append(new_pl.id)
                    created_records.append(
                        {
                            "category": bucket.category,
                            "playlist_name": bucket.playlist_name,
                            "playlist_id": new_pl.id,
                            "count": len(uris),
                            "action": "created",
                        }
                    )

        return OperationResult(
            action="split",
            resource="playlist",
            item_ids=created_or_updated_ids,
            dry_run=is_dry_run,
            batches=total_batches,
            details={
                "plan": plan.to_dict(),
                "existing_policy": policy,
                "created": created_records,
                "replaced": replaced_records,
                "appended": appended_records,
                "skipped_existing": skipped_existing,
            },
        )

    def seed_upgrade_decisions(
        self,
        before_backup_path: str | Path,
        *,
        after_backup_path: str | Path | None = None,
        playlist_ref: str | None = None,
        decision_store: UpgradeDecisionStore | None = None,
        decisions_path: str | Path | None = None,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Recover past album-upgrade swaps by diffing a pre-upgrade backup against a post-upgrade backup.

        Compares ``before_backup_path`` (e.g. ``backups/library_copy.json``) with
        ``after_backup_path`` (defaults to the active library / current backup) and
        records every recovered ``old_uri -> new_track`` approval into
        :class:`UpgradeDecisionStore` so future runs on smaller subset playlists
        automatically recall those exact choices.
        """
        from ..client import SpotifyLibrary
        from ..decisions import _is_stub_track

        is_dry_run = self._effective_dry_run(dry_run)
        store = (
            decision_store
            if decision_store is not None
            else UpgradeDecisionStore(decisions_path)
        )

        before_lib = SpotifyLibrary.from_backup(
            before_backup_path, auto_save=False, progress=False
        )
        after_lib: SpotifyLibrary | None = None
        owns_after = False
        try:
            if after_backup_path is not None:
                after_lib = SpotifyLibrary.from_backup(
                    after_backup_path, auto_save=False, progress=False
                )
                owns_after = True
            else:
                after_lib = self._library

            playlist_pairs: list[tuple[Playlist, Playlist]] = []
            if playlist_ref is not None:
                b_pl = before_lib.playlists.resolve_playlist(playlist_ref)
                a_pl = after_lib.playlists.resolve_playlist(playlist_ref)
                playlist_pairs.append((b_pl, a_pl))
            else:
                after_by_id = {p.id: p for p in after_lib.playlists.list()}
                for b_pl in before_lib.playlists.list():
                    a_pl = after_by_id.get(b_pl.id)
                    if a_pl is not None:
                        playlist_pairs.append((b_pl, a_pl))

            recovered_total = 0
            recorded_new_or_updated = 0
            stub_count = 0
            swaps_preview: list[dict[str, Any]] = []
            playlists_with_swaps: list[dict[str, Any]] = []
            item_uris: list[str] = []

            for b_pl, a_pl in playlist_pairs:
                b_items = before_lib.playlists.items(b_pl.id, show_progress=False)
                a_items = after_lib.playlists.items(a_pl.id, show_progress=False)
                swaps = extract_upgrades_from_backup_diff(b_items, a_items)
                if not swaps:
                    continue
                playlists_with_swaps.append(
                    {
                        "playlist_id": a_pl.id,
                        "playlist_name": a_pl.name,
                        "swaps_recovered": len(swaps),
                    }
                )
                for old_tr, new_tr in swaps:
                    recovered_total += 1
                    item_uris.append(new_tr.uri)
                    if _is_stub_track(new_tr):
                        stub_count += 1
                    if len(swaps_preview) < 25:
                        swaps_preview.append(
                            {
                                "playlist": a_pl.name,
                                "old_uri": old_tr.uri,
                                "old_name": old_tr.name,
                                "old_album": old_tr.album_name,
                                "new_uri": new_tr.uri,
                                "new_name": new_tr.name,
                                "new_album": new_tr.album_name,
                                "is_stub": _is_stub_track(new_tr),
                            }
                        )
                    if not is_dry_run:
                        if store.record_approval(
                            old_tr.uri,
                            new_tr,
                            old_track=old_tr,
                            source_playlist=a_pl.name,
                            source="seed",
                            save=False,
                        ):
                            recorded_new_or_updated += 1
                    else:
                        existing = store.get_approval_record(old_tr.uri)
                        if existing is None or existing.get("chosen_uri") != new_tr.uri:
                            recorded_new_or_updated += 1

            if not is_dry_run and recorded_new_or_updated > 0:
                store.save()

            return OperationResult(
                action="seed_upgrade_decisions",
                resource="decisions",
                item_ids=item_uris,
                dry_run=is_dry_run,
                batches=1 if recorded_new_or_updated else 0,
                details={
                    "before_backup": str(Path(before_backup_path).expanduser()),
                    "after_backup": (
                        str(Path(after_backup_path).expanduser())
                        if after_backup_path is not None
                        else (
                            str(self._library.backup_path)
                            if self._library.backup_path is not None
                            else "live"
                        )
                    ),
                    "decisions_file": str(store.path),
                    "playlists_inspected": len(playlist_pairs),
                    "playlists_with_swaps": playlists_with_swaps,
                    "swaps_recovered": recovered_total,
                    "decisions_added_or_updated": recorded_new_or_updated,
                    "stub_metadata_count": stub_count,
                    "store_summary": store.summary(),
                    "sample_swaps": swaps_preview,
                },
            )
        finally:
            before_lib.close()
            if owns_after and after_lib is not None:
                after_lib.close()

    def sync_upgrades(
        self,
        playlist_ref: Any,
        *,
        reference_playlist_ref: Any | None = None,
        decision_store: UpgradeDecisionStore | None = None,
        use_decisions: bool = True,
        record_decisions: bool = True,
        exclude_compilations: bool = True,
        max_duration_diff_ms: int = 1000,
        min_name_similarity: float = 0.85,
        exact_artists: bool = True,
        match_explicit: bool = True,
        on_scan_complete: Callable[
            [list[AlbumUpgradeProposal], list[AlbumUpgradeProposal]], None
        ]
        | None = None,
        confirm_callback: Callable[[AlbumUpgradeProposal], Any] | None = None,
        auto_approve_duration_mismatch: bool = False,
        preserve_oldest_added_at: bool = True,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Upgrade a playlist offline/online with 0 search API calls using decision memory and/or a reference playlist.

        1. Applies any remembered ``old_uri -> chosen_track`` approvals from
           ``decision_store`` (when ``use_decisions=True``).
        2. If ``reference_playlist_ref`` (e.g. ``"MASTER 1"``) is supplied, matches
           remaining tracks against larger-album versions already present in the
           reference playlist (by ISRC or core track name + artist).
        """
        if not (use_decisions and decision_store is not None) and reference_playlist_ref is None:
            raise ValueError(
                "Provide a decision_store (with use_decisions=True) and/or reference_playlist_ref."
            )

        target_pl = (
            playlist_ref
            if isinstance(playlist_ref, Playlist)
            else self.resolve_playlist(str(playlist_ref))
        )
        target_items = self.items(target_pl.id)

        ref_pl: Playlist | None = None
        ref_uris: set[str] = set()
        ref_by_isrc: dict[str, list[Track]] = defaultdict(list)
        ref_by_core: dict[str, list[Track]] = defaultdict(list)

        if reference_playlist_ref is not None:
            ref_pl = (
                reference_playlist_ref
                if isinstance(reference_playlist_ref, Playlist)
                else self.resolve_playlist(str(reference_playlist_ref))
            )
            if ref_pl.id == target_pl.id:
                raise ValueError("Reference playlist must be different from target playlist.")
            ref_items = self.items(ref_pl.id)
            seen_ref_uris: set[str] = set()
            for r_item in ref_items:
                r_tr = r_item.track
                if r_tr is None or r_item.is_local or not r_tr.uri:
                    continue
                ref_uris.add(r_tr.uri)
                if r_tr.uri in seen_ref_uris:
                    continue
                seen_ref_uris.add(r_tr.uri)
                if (
                    exclude_compilations
                    and (r_tr.album_type or "").strip().lower() == "compilation"
                ):
                    continue
                if r_tr.is_unavailable:
                    continue
                code = (r_tr.isrc or "").strip().upper()
                if code:
                    ref_by_isrc[code].append(r_tr)
                core = core_track_name(r_tr.name)
                if core:
                    ref_by_core[core].append(r_tr)

        proposals: list[AlbumUpgradeProposal] = []
        from_decisions_count = 0
        from_reference_count = 0

        for item in target_items:
            tr = item.track
            if tr is None or item.is_local or not item.uri:
                continue

            cur_size = int(tr.album_total_tracks or 0)

            # Priority 1: Exact recalled decision from UpgradeDecisionStore
            if use_decisions and decision_store is not None:
                recalled = decision_store.get_approval(
                    item.uri, exclude_compilations=exclude_compilations
                )
                if recalled is not None and recalled.uri != item.uri:
                    cand_size = int(recalled.album_total_tracks or 0)
                    diff_ms = abs(recalled.duration_ms - tr.duration_ms)
                    sim = (
                        track_name_similarity(tr.name, recalled.name)
                        if recalled.name and recalled.name != f"Track {recalled.id}"
                        else 1.0
                    )
                    proposals.append(
                        AlbumUpgradeProposal(
                            playlist_id=target_pl.id,
                            position=item.position,
                            current_item=item,
                            current_album_tracks=cur_size,
                            candidate=recalled,
                            candidate_album_tracks=cand_size,
                            name_similarity=sim,
                            duration_diff_ms=diff_ms,
                            requires_confirmation=False,
                        )
                    )
                    from_decisions_count += 1
                    continue

            # Priority 2: Match against already-upgraded version in reference playlist
            if ref_pl is None or item.uri in ref_uris:
                continue

            pool: list[Track] = []
            seen_cand: set[str] = set()
            t_isrc = (tr.isrc or "").strip().upper()
            if t_isrc and t_isrc in ref_by_isrc:
                for c in ref_by_isrc[t_isrc]:
                    if c.uri and c.uri != item.uri and c.uri not in seen_cand:
                        seen_cand.add(c.uri)
                        pool.append(c)
            t_core = core_track_name(tr.name)
            if t_core and t_core in ref_by_core:
                for c in ref_by_core[t_core]:
                    if c.uri and c.uri != item.uri and c.uri not in seen_cand:
                        seen_cand.add(c.uri)
                        pool.append(c)
            if not pool:
                continue

            orig_artists = {
                normalize_track_name(a) for a in tr.artists if a and a.strip()
            }
            exact_cands: list[tuple[int, int, int, float, int, int, Track]] = []
            diff_cands: list[tuple[int, int, int, float, int, int, Track]] = []

            for cand in pool:
                if match_explicit and cand.explicit != tr.explicit:
                    continue
                cand_artists = {
                    normalize_track_name(a) for a in cand.artists if a and a.strip()
                }
                if orig_artists:
                    if exact_artists:
                        if cand_artists != orig_artists:
                            continue
                    elif not (orig_artists & cand_artists):
                        continue
                sim = track_name_similarity(tr.name, cand.name)
                if sim < min_name_similarity:
                    continue
                cand_size = int(cand.album_total_tracks or 0)
                if cand_size <= cur_size:
                    continue
                diff_ms = abs(cand.duration_ms - tr.duration_ms)
                isrc_match = (
                    1
                    if t_isrc and (cand.isrc or "").strip().upper() == t_isrc
                    else 0
                )
                studio_album = 1 if (cand.album_type or "").lower() == "album" else 0
                rank = (
                    cand_size,
                    isrc_match,
                    studio_album,
                    sim,
                    -diff_ms,
                    cand.popularity or 0,
                    cand,
                )
                if diff_ms <= max_duration_diff_ms:
                    exact_cands.append(rank)
                else:
                    diff_cands.append(rank)

            best_exact = max(exact_cands, key=lambda r: r[:6]) if exact_cands else None
            best_diff = max(diff_cands, key=lambda r: r[:6]) if diff_cands else None
            if best_exact is None and best_diff is None:
                continue

            if best_exact is not None and (
                best_diff is None or best_exact[0] >= best_diff[0]
            ):
                chosen_size, _, _, chosen_sim, neg_diff, _, chosen_tr = best_exact
                proposals.append(
                    AlbumUpgradeProposal(
                        playlist_id=target_pl.id,
                        position=item.position,
                        current_item=item,
                        current_album_tracks=cur_size,
                        candidate=chosen_tr,
                        candidate_album_tracks=chosen_size,
                        name_similarity=chosen_sim,
                        duration_diff_ms=-neg_diff,
                        requires_confirmation=False,
                    )
                )
            else:
                assert best_diff is not None
                chosen_size, _, _, chosen_sim, neg_diff, _, chosen_tr = best_diff
                alt_tr = best_exact[6] if best_exact is not None else None
                alt_size = best_exact[0] if best_exact is not None else None
                proposals.append(
                    AlbumUpgradeProposal(
                        playlist_id=target_pl.id,
                        position=item.position,
                        current_item=item,
                        current_album_tracks=cur_size,
                        candidate=chosen_tr,
                        candidate_album_tracks=chosen_size,
                        name_similarity=chosen_sim,
                        duration_diff_ms=-neg_diff,
                        requires_confirmation=True,
                        exact_duration_alternative=alt_tr,
                        exact_duration_alternative_tracks=alt_size,
                    )
                )
            from_reference_count += 1

        res = self.upgrade_to_largest_albums(
            target_pl.id,
            max_duration_diff_ms=max_duration_diff_ms,
            min_name_similarity=min_name_similarity,
            exclude_compilations=exclude_compilations,
            exact_artists=exact_artists,
            match_explicit=match_explicit,
            proposals=proposals,
            on_scan_complete=on_scan_complete,
            confirm_callback=confirm_callback,
            auto_approve_duration_mismatch=auto_approve_duration_mismatch,
            preserve_oldest_added_at=preserve_oldest_added_at,
            decision_store=decision_store,
            use_decisions=use_decisions,
            record_decisions=record_decisions,
            source_playlist_name=target_pl.name,
            dry_run=dry_run,
        )
        res.action = "sync_upgrades"
        res.details["from_decisions_count"] = from_decisions_count
        res.details["from_reference_count"] = from_reference_count
        res.details["reference_playlist_id"] = ref_pl.id if ref_pl is not None else None
        res.details["reference_playlist_name"] = ref_pl.name if ref_pl is not None else None
        return res


