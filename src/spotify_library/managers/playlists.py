"""Manager for Spotify Playlists and playlist item operations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..exceptions import ResourceNotFoundError
from ..models import OperationResult, Playlist, PlaylistItem
from ..utils import chunked, matches_query, normalize_id, normalize_uris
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

        for raw in self._iter_offset_pages(
            fetch,
            page_size=self.MAX_PLAYLIST_PAGE_SIZE,
            limit=limit,
            offset=offset,
            progress_label="Fetching playlists",
        ):
            yield Playlist.from_api(raw)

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
        filtering = owned_only or any(v is not None for v in (query, predicate))
        fetch_limit = None if filtering else limit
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
            key_map: dict[str, Callable[[Playlist], Any]] = {
                "name": lambda p: p.name.lower(),
                "total_tracks": lambda p: p.total_tracks,
                "owner": lambda p: (p.owner_name or "").lower(),
            }
            if sort_by not in key_map:
                valid = ", ".join(sorted(key_map))
                raise ValueError(
                    f"Unsupported sort_by={sort_by!r}. Choose from: {valid}"
                )
            playlists.sort(key=key_map[sort_by], reverse=reverse)
        elif reverse:
            playlists.reverse()

        if filtering and limit is not None:
            playlists = playlists[:limit]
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
            ),
            start=offset,
        ):
            yield PlaylistItem.from_api(raw, position=idx)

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

        me_id = self._library.user_id
        if is_dry_run:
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
            with self._progress.task(
                "Adding playlist items", total=len(uris)
            ) as task:
                current_pos = position
                for batch in batches:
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
        return self._batch_mutate(
            uris,
            batch_size=self.MAX_ITEMS_BATCH_SIZE,
            action="remove_items",
            resource="playlist",
            executor=lambda batch: self._sp.playlist_remove_all_occurrences_of_items(
                playlist_id, batch
            ),
            dry_run=dry_run,
            details={"playlist_id": playlist_id},
        )

    def remove_positions(
        self,
        playlist_ref: Any,
        positions: Iterable[int],
        *,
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

        current_items = self.items(playlist_id)
        for pos in target_positions:
            if pos < 0 or pos >= len(current_items):
                raise IndexError(
                    f"Position {pos} is out of range for playlist of length {len(current_items)}."
                )

        # Group positions by URI, removing from the end first in batches of 100
        # so earlier indices never shift across batches.
        removed_uris: list[str] = []
        batches = 0
        descending = sorted(target_positions, reverse=True)
        pos_chunks = list(chunked(descending, self.MAX_ITEMS_BATCH_SIZE))
        if not is_dry_run:
            with self._progress.task(
                "Removing playlist positions", total=len(target_positions)
            ) as task:
                for pos_chunk in pos_chunks:
                    uri_to_positions: dict[str, list[int]] = defaultdict(list)
                    for pos in sorted(pos_chunk):
                        uri = current_items[pos].uri
                        if not uri:
                            continue
                        uri_to_positions[uri].append(pos)
                        removed_uris.append(uri)

                    payload = [
                        {"uri": uri, "positions": pos_list}
                        for uri, pos_list in uri_to_positions.items()
                    ]
                    if payload:
                        batches += 1
                        self._sp.playlist_remove_specific_occurrences_of_items(
                            playlist_id, payload
                        )
                    task.advance(len(pos_chunk))
        else:
            for pos_chunk in pos_chunks:
                uri_to_positions = defaultdict(list)
                for pos in sorted(pos_chunk):
                    uri = current_items[pos].uri
                    if not uri:
                        continue
                    uri_to_positions[uri].append(pos)
                    removed_uris.append(uri)
                if uri_to_positions:
                    batches += 1

        return OperationResult(
            action="remove_positions",
            resource="playlist",
            item_ids=removed_uris,
            dry_run=is_dry_run,
            batches=batches,
            details={"playlist_id": playlist_id, "positions": target_positions},
        )

    def replace_items(
        self,
        playlist_ref: Any,
        item_refs: Iterable[Any],
        *,
        default_type: str = "track",
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Replace the entire contents of a playlist (supports >100 items)."""
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        is_dry_run = self._ensure_writable("replace playlist items", dry_run)
        uris = normalize_uris(item_refs, default_type=default_type, deduplicate=False)

        batches = list(chunked(uris, self.MAX_ITEMS_BATCH_SIZE)) if uris else [[]]
        if not is_dry_run:
            with self._progress.task(
                "Updating playlist order", total=max(1, len(uris))
            ) as task:
                first_batch = batches[0]
                self._sp.playlist_replace_items(playlist_id, first_batch)
                task.advance(max(1, len(first_batch)) if not uris else len(first_batch))
                for extra_batch in batches[1:]:
                    self._sp.playlist_add_items(playlist_id, extra_batch)
                    task.advance(len(extra_batch))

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
        """Remove duplicate URIs from a playlist while keeping the first or last copy."""
        if keep not in ("first", "last"):
            raise ValueError("keep must be either 'first' or 'last'.")
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        current_items = self.items(playlist_id)

        positions_by_uri: dict[str, list[int]] = defaultdict(list)
        for item in current_items:
            if item.uri:
                positions_by_uri[item.uri].append(item.position)

        dup_positions: list[int] = []
        for pos_list in positions_by_uri.values():
            if len(pos_list) <= 1:
                continue
            if keep == "first":
                dup_positions.extend(pos_list[1:])
            else:
                dup_positions.extend(pos_list[:-1])

        result = self.remove_positions(playlist_id, dup_positions, dry_run=dry_run)
        result.action = "deduplicate"
        result.details["keep"] = keep
        return result

    def sort(
        self,
        playlist_ref: Any,
        *,
        sort_by: str = "artist",
        reverse: bool = False,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Sort a playlist in place by rewriting its item order.

        ``sort_by`` supports: ``"name"``, ``"artist"``, ``"album"``,
        ``"added_at"``, ``"duration"``, ``"popularity"``, ``"release_date"``.
        """
        playlist_id = normalize_id(playlist_ref, expected_type="playlist")
        current_items = self.items(playlist_id)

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
            "added_at": lambda pi: pi.added_at or "",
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

        sorted_items = sorted(current_items, key=key_map[sort_by], reverse=reverse)
        ordered_uris = [item.uri for item in sorted_items if item.uri and not item.is_local]
        result = self.replace_items(playlist_id, ordered_uris, dry_run=dry_run)
        result.action = "sort"
        result.details["sort_by"] = sort_by
        result.details["reverse"] = reverse
        return result

    def merge(
        self,
        source_refs: Iterable[Any],
        target_ref: Any | None = None,
        *,
        new_name: str | None = None,
        description: str = "",
        public: bool = False,
        deduplicate: bool = True,
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Merge items from multiple source playlists into a target or new playlist."""
        if target_ref is None and not new_name:
            raise ValueError("Provide either target_ref or new_name when merging playlists.")

        collected_uris: list[str] = []
        seen: set[str] = set()
        source_ids: list[str] = []
        for src in source_refs:
            src_id = normalize_id(src, expected_type="playlist")
            source_ids.append(src_id)
            for item in self.iter_items(src_id):
                if not item.uri or item.is_local:
                    continue
                if deduplicate and item.uri in seen:
                    continue
                seen.add(item.uri)
                collected_uris.append(item.uri)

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
        result.action = "merge"
        result.details["source_playlist_ids"] = source_ids
        result.details["target_playlist_id"] = target_id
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
        dry_run: bool | None = None,
    ) -> OperationResult:
        """Copy (optionally filtered) Liked Songs into a target or newly created playlist."""
        if target_ref is None and not new_name:
            raise ValueError("Provide either target_ref or new_name.")

        saved = self._library.tracks.list(
            limit=limit, query=query, artist=artist, album=album
        )
        uris = [st.track.uri for st in saved if st.track.uri and not st.track.is_local]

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
        result.action = "copy_saved_tracks"
        result.details["target_playlist_id"] = target_id
        return result

    def resolve_playlist(self, ref_or_name: str, *, owned_only: bool = False) -> Playlist:
        """Resolve a playlist by ID/URI/URL first, or fall back to exact name lookup."""
        try:
            playlist_id = normalize_id(ref_or_name, expected_type="playlist")
            if (
                ref_or_name.startswith(("spotify:", "http://", "https://"))
                or len(playlist_id) == 22
            ):
                return self.get(playlist_id)
        except Exception:
            pass

        matches = self.find_by_name(ref_or_name, exact=True, owned_only=owned_only)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ResourceNotFoundError(
                f"Multiple playlists named {ref_or_name!r} found; pass a playlist ID or URI."
            )
        raise ResourceNotFoundError(f"Playlist not found: {ref_or_name!r}")
