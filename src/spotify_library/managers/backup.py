"""Library backup, export (JSON/CSV), diffing, and restore manager."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..models import LibraryDiff, LibrarySnapshot, OperationResult
from ..utils import atomic_write_text, format_duration
from .base import BaseManager


class BackupManager(BaseManager):
    """Capture full library snapshots, export CSV/JSON, diff, and restore."""

    def snapshot(
        self,
        *,
        include_playlist_items: bool = True,
        include_audiobooks: bool = True,
    ) -> LibrarySnapshot:
        """Fetch a complete snapshot of the user's Spotify library."""
        user = self._library.me
        saved_tracks = self._library.tracks.list()
        saved_albums = self._library.albums.list()
        followed_artists = self._library.artists.list()
        saved_shows = self._library.shows.list()
        saved_episodes = self._library.episodes.list()

        saved_audiobooks = []
        if include_audiobooks:
            from ..exceptions import AuthenticationError, RateLimitError

            try:
                saved_audiobooks = self._library.audiobooks.list()
            except (RateLimitError, AuthenticationError):
                raise
            except Exception:
                # Audiobooks endpoint may be unavailable in some markets/tiers.
                saved_audiobooks = []

        playlists_list = self._library.playlists.list()
        playlists_data: list[dict[str, Any]] = []
        if include_playlist_items and playlists_list:
            log_fn = getattr(self._progress, "log", None)
            with self._progress.task(
                "Fetching playlist items",
                total=len(playlists_list),
                unit="playlists",
            ) as task:
                for pl in playlists_list:
                    task.update(description=f"Fetching playlist: {pl.name[:32]}")
                    entry: dict[str, Any] = pl.to_dict()
                    try:
                        entry["items"] = [
                            item.to_dict()
                            for item in self._library.playlists.items(
                                pl.id, show_progress=False
                            )
                        ]
                    except Exception as exc:
                        if getattr(exc, "http_status", None) == 404:
                            entry["items"] = []
                            entry["items_unavailable_reason"] = "spotify_editorial_404"
                            if callable(log_fn):
                                log_fn(
                                    f"[skip 404] Spotify editorial/restricted playlist "
                                    f"'{pl.name}' ({pl.id}) — items unavailable on Personal tier"
                                )
                        else:
                            raise
                    playlists_data.append(entry)
                    task.advance(1)
        else:
            for pl in playlists_list:
                playlists_data.append(pl.to_dict())

        return LibrarySnapshot(
            created_at=datetime.now(timezone.utc).isoformat(),
            user=user,
            saved_tracks=saved_tracks,
            saved_albums=saved_albums,
            followed_artists=followed_artists,
            saved_shows=saved_shows,
            saved_episodes=saved_episodes,
            saved_audiobooks=saved_audiobooks,
            playlists=playlists_data,
        )

    def export_json(
        self,
        output_path: str | Path,
        *,
        include_playlist_items: bool = True,
        include_audiobooks: bool = True,
        indent: int = 2,
    ) -> Path:
        """Write a complete library snapshot to a JSON file."""
        snap = self.snapshot(
            include_playlist_items=include_playlist_items,
            include_audiobooks=include_audiobooks,
        )
        path = Path(output_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._progress.task(
            f"Writing snapshot ({path.name})", total=2, unit="steps"
        ) as task:
            snap_dict = snap.to_dict()
            payload = json.dumps(snap_dict, indent=indent, ensure_ascii=False)
            task.advance(1)
            atomic_write_text(path, payload)
            from ..offline import write_completion_index

            write_completion_index(snap_dict, path)
            task.advance(1)
        return path

    def refresh_playlist(
        self,
        playlist_ref: Any,
        backup_path: str | Path | None = None,
        *,
        indent: int = 2,
    ) -> dict[str, Any]:
        """Refresh a single playlist's metadata and items (including ISRCs) inside an existing JSON backup.

        Avoids exporting all liked songs, albums, and other playlists when you only
        need fresh metadata/ISRCs for one large playlist.
        """
        from ..exceptions import SpotifyLibraryError
        from ..offline import find_latest_backup, write_completion_index
        from ..utils import is_standard_spotify_id, normalize_id

        if self._library.is_offline:
            raise SpotifyLibraryError(
                "backup refresh-playlist fetches fresh playlist data from Spotify; "
                "re-run with --online."
            )

        target = find_latest_backup(backup_path)
        data = self.load_snapshot_file(target)
        playlists_raw = data.get("playlists")
        if not isinstance(playlists_raw, list):
            playlists_raw = []
            data["playlists"] = playlists_raw

        # Try resolving playlist_ref locally against the backup first (0 API calls)
        resolved_id: str | None = None
        if isinstance(playlist_ref, str):
            raw_ref = playlist_ref.strip()
            needle = raw_ref.lower()
            exact_match_ids: list[str] = []
            seen_match_ids: set[str] = set()
            for pl in playlists_raw:
                if not isinstance(pl, dict):
                    continue
                pl_id = str(pl.get("id") or "")
                if not pl_id:
                    continue
                if pl_id == raw_ref or str(pl.get("name") or "").strip().lower() == needle:
                    if pl_id not in seen_match_ids:
                        seen_match_ids.add(pl_id)
                        exact_match_ids.append(pl_id)
            if len(exact_match_ids) == 1:
                resolved_id = exact_match_ids[0]
            elif not exact_match_ids and (
                raw_ref.startswith(("spotify:", "http://", "https://"))
                or is_standard_spotify_id(raw_ref)
            ):
                try:
                    resolved_id = normalize_id(raw_ref, expected_type="playlist")
                except Exception:
                    resolved_id = None
        else:
            resolved_id = normalize_id(playlist_ref, expected_type="playlist")

        if resolved_id is not None and resolved_id.startswith("offline_pl_"):
            raise SpotifyLibraryError(
                f"Playlist {playlist_ref!r} only exists locally ({resolved_id}) and has not "
                "been pushed to Spotify yet. Push it first with: "
                f"spotify-lib --online playlists push {playlist_ref!r}"
            )

        if resolved_id is None:
            pl_obj = self._library.playlists.resolve_playlist(playlist_ref)
            resolved_id = pl_obj.id
        else:
            pl_obj = self._library.playlists.get(resolved_id)

        fresh_items = self._library.playlists.items(resolved_id)
        entry: dict[str, Any] = pl_obj.to_dict()
        entry["items"] = [item.to_dict() for item in fresh_items]
        isrc_count = sum(
            1 for item in fresh_items if item.track is not None and bool(item.track.isrc)
        )

        replaced = False
        new_playlists_raw: list[Any] = []
        for existing in playlists_raw:
            if isinstance(existing, dict) and existing.get("id") == resolved_id:
                if not replaced:
                    new_playlists_raw.append(entry)
                    replaced = True
                continue
            new_playlists_raw.append(existing)
        if not replaced:
            new_playlists_raw.append(entry)
        data["playlists"] = new_playlists_raw

        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_text(
            target, json.dumps(data, indent=indent, ensure_ascii=False)
        )
        write_completion_index(data, target)
        return {
            "backup_path": str(target),
            "playlist_id": resolved_id,
            "playlist_name": pl_obj.name,
            "item_count": len(fresh_items),
            "isrc_count": isrc_count,
        }

    @staticmethod
    def load_snapshot_file(input_path: str | Path) -> dict[str, Any]:
        """Load a previously exported snapshot JSON file."""
        path = Path(input_path).expanduser()
        return json.loads(path.read_text(encoding="utf-8"))

    def export_tracks_csv(self, output_path: str | Path) -> Path:
        """Export all Liked Songs to a CSV spreadsheet."""
        path = Path(output_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        tracks = self._library.tracks.list()

        with self._progress.task(
            f"Writing tracks CSV ({path.name})", total=len(tracks), unit="rows"
        ) as task:
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "added_at",
                        "track_id",
                        "name",
                        "artists",
                        "album",
                        "release_date",
                        "duration",
                        "explicit",
                        "popularity",
                        "uri",
                        "url",
                    ]
                )
                for st in tracks:
                    t = st.track
                    writer.writerow(
                        [
                            st.added_at or "",
                            t.id,
                            t.name,
                            t.artists_display,
                            t.album_name or "",
                            t.release_date or "",
                            format_duration(t.duration_ms),
                            t.explicit,
                            t.popularity if t.popularity is not None else "",
                            t.uri,
                            t.url or "",
                        ]
                    )
                    task.advance(1)
        return path

    def export_playlist_csv(
        self,
        playlist_ref: Any,
        output_path: str | Path,
    ) -> Path:
        """Export all items in a playlist to a CSV spreadsheet."""
        path = Path(output_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        items = self._library.playlists.items(playlist_ref)

        with self._progress.task(
            f"Writing playlist CSV ({path.name})", total=len(items), unit="rows"
        ) as task:
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "position",
                        "added_at",
                        "added_by",
                        "type",
                        "id",
                        "name",
                        "artists_or_show",
                        "album",
                        "duration",
                        "uri",
                    ]
                )
                for item in items:
                    if item.track:
                        creator = item.track.artists_display
                        album = item.track.album_name or ""
                        duration = format_duration(item.track.duration_ms)
                    elif item.episode:
                        creator = item.episode.show_name or ""
                        album = ""
                        duration = format_duration(item.episode.duration_ms)
                    else:
                        creator = ""
                        album = ""
                        duration = "0:00"
                    writer.writerow(
                        [
                            item.position,
                            item.added_at or "",
                            item.added_by or "",
                            item.item_type,
                            item.id,
                            item.name,
                            creator,
                            album,
                            duration,
                            item.uri,
                        ]
                    )
                    task.advance(1)
        return path

    def diff_snapshot(self, snapshot_data: dict[str, Any] | str | Path) -> LibraryDiff:
        """Compare the live Spotify library against a snapshot dict or JSON file."""
        data = (
            self.load_snapshot_file(snapshot_data)
            if isinstance(snapshot_data, (str, Path))
            else snapshot_data
        )

        def _nested_ids(key: str, child_key: str) -> set[str]:
            ids: set[str] = set()
            for entry in data.get(key) or []:
                if not isinstance(entry, dict):
                    continue
                child = entry.get(child_key)
                if isinstance(child, dict) and child.get("id"):
                    ids.add(str(child["id"]))
            return ids

        def _direct_ids(key: str) -> set[str]:
            ids: set[str] = set()
            for entry in data.get(key) or []:
                if isinstance(entry, dict) and entry.get("id"):
                    ids.add(str(entry["id"]))
            return ids

        snap_tracks = _nested_ids("saved_tracks", "track")
        live_tracks = {st.track.id for st in self._library.tracks.list() if st.track.id}

        snap_albums = _nested_ids("saved_albums", "album")
        live_albums = {sa.album.id for sa in self._library.albums.list() if sa.album.id}

        snap_artists = _direct_ids("followed_artists")
        live_artists = {a.id for a in self._library.artists.list() if a.id}

        snap_shows = _nested_ids("saved_shows", "show")
        live_shows = {ss.show.id for ss in self._library.shows.list() if ss.show.id}

        snap_episodes = _nested_ids("saved_episodes", "episode")
        live_episodes = {
            se.episode.id for se in self._library.episodes.list() if se.episode.id
        }

        snap_books = _direct_ids("saved_audiobooks")
        from ..exceptions import AuthenticationError, RateLimitError

        try:
            live_books = {b.id for b in self._library.audiobooks.list() if b.id}
        except (RateLimitError, AuthenticationError):
            raise
        except Exception:
            live_books = set()

        snap_playlists = _direct_ids("playlists")
        live_playlists = {p.id for p in self._library.playlists.list() if p.id}

        return LibraryDiff(
            tracks_added=sorted(live_tracks - snap_tracks),
            tracks_removed=sorted(snap_tracks - live_tracks),
            albums_added=sorted(live_albums - snap_albums),
            albums_removed=sorted(snap_albums - live_albums),
            artists_followed=sorted(live_artists - snap_artists),
            artists_unfollowed=sorted(snap_artists - live_artists),
            shows_added=sorted(live_shows - snap_shows),
            shows_removed=sorted(snap_shows - live_shows),
            episodes_added=sorted(live_episodes - snap_episodes),
            episodes_removed=sorted(snap_episodes - live_episodes),
            audiobooks_added=sorted(live_books - snap_books),
            audiobooks_removed=sorted(snap_books - live_books),
            playlists_added=sorted(live_playlists - snap_playlists),
            playlists_removed=sorted(snap_playlists - live_playlists),
        )

    def restore_snapshot(
        self,
        snapshot_data: dict[str, Any] | str | Path,
        *,
        sync_removals: bool = False,
        restore_playlists: bool = False,
        dry_run: bool | None = None,
    ) -> list[OperationResult]:
        """Restore library items from a snapshot dict or JSON file.

        By default, restoration is additive (re-saves missing tracks, albums,
        artists, shows, episodes, and audiobooks). Pass ``sync_removals=True``
        to also remove items added since the snapshot, and ``restore_playlists=True``
        to recreate missing owned playlists or re-follow missing followed playlists.
        """
        self._ensure_writable("restore snapshot", dry_run)
        data = (
            self.load_snapshot_file(snapshot_data)
            if isinstance(snapshot_data, (str, Path))
            else snapshot_data
        )
        diff = self.diff_snapshot(data)
        results: list[OperationResult] = []

        with self._library.deferred_save():
            if diff.tracks_removed:
                results.append(
                    self._library.tracks.add(diff.tracks_removed, dry_run=dry_run)
                )
            if sync_removals and diff.tracks_added:
                results.append(
                    self._library.tracks.remove(diff.tracks_added, dry_run=dry_run)
                )

            if diff.albums_removed:
                results.append(
                    self._library.albums.add(diff.albums_removed, dry_run=dry_run)
                )
            if sync_removals and diff.albums_added:
                results.append(
                    self._library.albums.remove(diff.albums_added, dry_run=dry_run)
                )

            if diff.artists_unfollowed:
                results.append(
                    self._library.artists.follow(diff.artists_unfollowed, dry_run=dry_run)
                )
            if sync_removals and diff.artists_followed:
                results.append(
                    self._library.artists.unfollow(
                        diff.artists_followed, dry_run=dry_run
                    )
                )

            if diff.shows_removed:
                results.append(
                    self._library.shows.add(diff.shows_removed, dry_run=dry_run)
                )
            if sync_removals and diff.shows_added:
                results.append(
                    self._library.shows.remove(diff.shows_added, dry_run=dry_run)
                )

            if diff.episodes_removed:
                results.append(
                    self._library.episodes.add(diff.episodes_removed, dry_run=dry_run)
                )
            if sync_removals and diff.episodes_added:
                results.append(
                    self._library.episodes.remove(diff.episodes_added, dry_run=dry_run)
                )

            if diff.audiobooks_removed:
                results.append(
                    self._library.audiobooks.add(diff.audiobooks_removed, dry_run=dry_run)
                )
            if sync_removals and diff.audiobooks_added:
                results.append(
                    self._library.audiobooks.remove(
                        diff.audiobooks_added, dry_run=dry_run
                    )
                )

            if restore_playlists and diff.playlists_removed:
                from ..exceptions import InvalidSpotifyIDError
                from ..utils import normalize_uri

                me_id = self._library.user_id
                missing_set = set(diff.playlists_removed)
                missing_by_id: dict[str, dict[str, Any]] = {}
                for pl_data in data.get("playlists") or []:
                    if not isinstance(pl_data, dict):
                        continue
                    pl_id = pl_data.get("id")
                    if not pl_id or pl_id not in missing_set:
                        continue
                    existing_entry = missing_by_id.get(pl_id)
                    if existing_entry is None or (
                        isinstance(pl_data.get("items"), list)
                        and not isinstance(existing_entry.get("items"), list)
                    ):
                        missing_by_id[pl_id] = pl_data

                for pl_id, pl_data in missing_by_id.items():
                    if pl_data.get("owner_id") == me_id:
                        is_public = bool(pl_data.get("public", False))
                        is_collaborative = (
                            bool(pl_data.get("collaborative", False)) and not is_public
                        )
                        created = self._library.playlists.create(
                            name=pl_data.get("name") or "Restored Playlist",
                            description=pl_data.get("description") or "",
                            public=is_public,
                            collaborative=is_collaborative,
                            dry_run=dry_run,
                        )
                        valid_uris: list[str] = []
                        for item in pl_data.get("items") or []:
                            if not isinstance(item, dict):
                                continue
                            media = item.get("track") or item.get("episode")
                            if not isinstance(media, dict):
                                continue
                            uri = media.get("uri")
                            if (
                                not isinstance(uri, str)
                                or not uri
                                or uri.startswith("spotify:local:")
                            ):
                                continue
                            try:
                                valid_uris.append(
                                    normalize_uri(uri, default_type="track")
                                )
                            except InvalidSpotifyIDError:
                                continue
                        results.append(
                            self._library.playlists.add_items(
                                created.id, valid_uris, dry_run=dry_run
                            )
                        )
                    else:
                        results.append(
                            self._library.playlists.follow(pl_id, dry_run=dry_run)
                        )

        return results
