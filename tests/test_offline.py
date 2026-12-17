"""Tests for offline mode (OfflineSpotipyClient, find_latest_backup, SDK & CLI)."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

from spotify_library import (
    ReadOnlyModeError,
    ResourceNotFoundError,
    SpotifyLibrary,
    find_latest_backup,
)
from spotify_library.cli import cli
from tests.fake_spotipy import (
    FakeSpotipy,
    make_album,
    make_artist,
    make_audiobook,
    make_episode,
    make_show,
    make_track,
)


def _seed_live_library() -> tuple[FakeSpotipy, SpotifyLibrary]:
    sp = FakeSpotipy(user_id="mathlete", display_name="Mathlete")
    sp.catalog_tracks["t1"] = make_track("t1", name="One More Time", artist="Daft Punk", album="Discovery")
    sp.catalog_tracks["t2"] = make_track("t2", name="Aerodynamic", artist="Daft Punk", album="Discovery")
    sp.catalog_tracks["t3"] = make_track("t3", name="So What", artist="Miles Davis", album="Kind of Blue")
    sp.catalog_albums["alb_discovery"] = make_album("alb_discovery", name="Discovery", artist="Daft Punk", total_tracks=14)
    sp.catalog_artists["art_daft_punk"] = make_artist("art_daft_punk", name="Daft Punk", genres=["french house", "electronic"])
    sp.catalog_shows["sh1"] = make_show("sh1", name="Song Exploder", publisher="Radiotopia")
    sp.catalog_episodes["ep1"] = make_episode("ep1", name="Daft Punk Breakdown", show_name="Song Exploder", show_id="sh1")
    sp.catalog_audiobooks["bk1"] = make_audiobook("bk1", name="Dune", author="Frank Herbert")

    lib = SpotifyLibrary(sp)
    lib.tracks.add(["t1", "t2", "t3"])
    lib.albums.add(["alb_discovery"])
    lib.artists.follow(["art_daft_punk"])
    lib.shows.add(["sh1"])
    lib.episodes.add(["ep1"])
    lib.audiobooks.add(["bk1"])

    pl = lib.playlists.create("Mix Tape", description="All favorites", public=False)
    lib.playlists.add_items(pl.id, ["t1", "t2", "t1", "t3"])
    return sp, lib


class TestOfflineMode(unittest.TestCase):
    def test_find_latest_backup_ignores_unrelated_json_and_picks_newest(self) -> None:
        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "backups"
            bdir.mkdir()
            older = live.backup.export_json(bdir / "2026-01-01.json")
            # Ensure newer mtime on second snapshot
            os.utime(older, (1_700_000_000, 1_700_000_000))
            newer = live.backup.export_json(bdir / "2026-02-01.json")
            os.utime(newer, (1_700_000_500, 1_700_000_500))
            # Unrelated JSON that is even newer should be skipped
            noise = bdir / "random.json"
            noise.write_text('{"hello": "world"}', encoding="utf-8")
            os.utime(noise, (1_700_001_000, 1_700_001_000))

            self.assertEqual(find_latest_backup(bdir), newer)
            self.assertEqual(find_latest_backup(older), older)

            with patch.dict(os.environ, {"SPOTIFY_BACKUP_DIR": str(bdir)}, clear=False):
                self.assertEqual(find_latest_backup(), newer)

        with tempfile.TemporaryDirectory() as empty_tmp:
            with self.assertRaises(ResourceNotFoundError):
                find_latest_backup(empty_tmp)

    def test_lossless_round_trip_and_offline_mutations_persist(self) -> None:
        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")

            offline = SpotifyLibrary.from_backup(backup_file)
            self.assertTrue(offline.is_offline)
            self.assertEqual(offline.backup_path, backup_file)

            summary = offline.summary()
            self.assertEqual(summary.user.display_name, "Mathlete")
            self.assertEqual(summary.saved_tracks, 3)
            self.assertEqual(summary.saved_albums, 1)
            self.assertEqual(summary.followed_artists, 1)
            self.assertEqual(summary.playlists, 1)
            self.assertEqual(summary.saved_shows, 1)
            self.assertEqual(summary.saved_episodes, 1)
            self.assertEqual(summary.saved_audiobooks, 1)

            # Verify search works offline across snapshot catalog
            self.assertEqual(len(offline.search.tracks("Daft Punk")), 2)
            self.assertEqual(len(offline.search.artists("french house")), 1)
            self.assertEqual(len(offline.search.playlists("Mix Tape")), 1)

            # Modify library offline: deduplicate playlist, sort by name, remove a track, create playlist
            mix = offline.playlists.resolve_playlist("Mix Tape")
            dedup = offline.playlists.deduplicate(mix.id, keep="first")
            self.assertEqual(dedup.count, 1)

            offline.playlists.sort(mix.id, sort_by="name")
            offline.tracks.remove(["t3"])
            offline.albums.remove(["alb_discovery"])
            offline.artists.unfollow(["art_daft_punk"])
            offline.shows.remove(["sh1"])
            offline.episodes.remove(["ep1"])
            offline.audiobooks.remove(["bk1"])
            created = offline.playlists.create("Offline Only Mix", description="Built offline")
            offline.playlists.add_items(created.id, ["t1", "t2"])

            # Reload from disk into a brand-new Offline client to confirm persistence
            reloaded = SpotifyLibrary.from_backup(backup_file)
            self.assertEqual(reloaded.tracks.count(), 2)
            self.assertEqual(reloaded.albums.count(), 0)
            self.assertEqual(reloaded.artists.count(), 0)
            self.assertEqual(reloaded.shows.count(), 0)
            self.assertEqual(reloaded.episodes.count(), 0)
            self.assertEqual(reloaded.audiobooks.count(), 0)
            self.assertEqual(reloaded.playlists.count(), 2)

            reloaded_mix_items = reloaded.playlists.items(mix.id)
            self.assertEqual(
                [i.name for i in reloaded_mix_items],
                ["Aerodynamic", "One More Time", "So What"],
            )

            # Diff live library against the offline-modified JSON backup
            diff = live.backup.diff_snapshot(backup_file)
            self.assertEqual(diff.tracks_added, ["t3"])  # present live, removed offline
            self.assertEqual(diff.playlists_removed, [created.id])  # added offline, missing live

    def test_offline_dry_run_and_read_only_do_not_touch_disk(self) -> None:
        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")
            before_bytes = backup_file.read_bytes()

            dry_lib = SpotifyLibrary.from_backup(backup_file, dry_run=True)
            res = dry_lib.tracks.remove(["t1"])
            self.assertTrue(res.dry_run)
            self.assertEqual(backup_file.read_bytes(), before_bytes)

            ro_lib = SpotifyLibrary.from_backup(backup_file, read_only=True)
            with self.assertRaises(ReadOnlyModeError):
                ro_lib.tracks.remove(["t1"])
            self.assertEqual(backup_file.read_bytes(), before_bytes)

    def test_cli_offline_flags_and_env_var(self) -> None:
        _, live = _seed_live_library()
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "backups"
            bdir.mkdir()
            snap = live.backup.export_json(bdir / "library.json")

            # Direct --backup implies --offline and runs with zero Spotify credentials
            res = runner.invoke(
                cli,
                ["--json", "--backup", str(snap), "summary"],
                env={"SPOTIPY_CLIENT_ID": "", "SPOTIPY_CLIENT_SECRET": ""},
                catch_exceptions=False,
            )
            self.assertEqual(res.exit_code, 0)
            data = json.loads(res.output)
            self.assertEqual(data["saved_tracks"], 3)
            self.assertEqual(data["offline_backup"], str(snap))

            # Default mode is offline (no --offline flag or SPOTIFY_OFFLINE needed)
            default_env = {
                "SPOTIFY_BACKUP_DIR": str(bdir),
                "SPOTIPY_CLIENT_ID": "",
                "SPOTIPY_CLIENT_SECRET": "",
            }
            default_res = runner.invoke(
                cli,
                ["--json", "summary"],
                env=default_env,
                catch_exceptions=False,
            )
            self.assertEqual(default_res.exit_code, 0)
            self.assertEqual(json.loads(default_res.output)["offline_backup"], str(snap))

            # --online overrides the offline default and attempts live Spotify auth
            from spotify_library import AuthenticationError

            with self.assertRaises(AuthenticationError):
                runner.invoke(
                    cli,
                    ["--online", "--env-file", "/nonexistent/.env", "summary"],
                    env=default_env,
                    catch_exceptions=False,
                )

            # Offline mutations auto-load latest backup and persist edits
            dedup_res = runner.invoke(
                cli,
                ["playlists", "deduplicate", "Mix Tape"],
                env=default_env,
                catch_exceptions=False,
            )
            self.assertEqual(dedup_res.exit_code, 0)
            self.assertIn("[OFFLINE]", dedup_res.output)

            # Confirm the modified JSON on disk now has 3 items in Mix Tape
            show_res = runner.invoke(
                cli,
                ["--json", "playlists", "show", "Mix Tape"],
                env=default_env,
                catch_exceptions=False,
            )
            self.assertEqual(show_res.exit_code, 0)
            shown = json.loads(show_res.output)
            self.assertEqual(len(shown["items"]), 3)

    def test_offline_merge_preserves_oldest_added_at_timestamps(self) -> None:
        sp, live = _seed_live_library()
        sp.seed_playlist(
            "pl_old",
            "Old List",
            tracks=[sp.catalog_tracks["t1"], sp.catalog_tracks["t2"]],
        )
        sp.playlist_items_store["pl_old"][0]["added_at"] = "2020-04-10T00:00:00Z"
        sp.playlist_items_store["pl_old"][1]["added_at"] = "2022-08-01T00:00:00Z"

        sp.seed_playlist(
            "pl_new",
            "New List",
            tracks=[sp.catalog_tracks["t1"], sp.catalog_tracks["t3"]],
        )
        sp.playlist_items_store["pl_new"][0]["added_at"] = "2025-11-20T00:00:00Z"
        sp.playlist_items_store["pl_new"][1]["added_at"] = "2019-01-05T00:00:00Z"

        with tempfile.TemporaryDirectory() as tmp:
            snap = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(snap)

            # Merge New List + Old List into a brand-new playlist ordered by oldest added_at
            merged = offline.playlists.merge(
                ["pl_new", "pl_old"],
                new_name="Combined Chrono",
                sort_by_oldest_added=True,
            )
            target_id = merged.details["target_playlist_id"]
            self.assertEqual(merged.details["preserved_timestamps"], 3)

            # Reload from disk to verify timestamps persisted in the JSON backup
            reloaded = SpotifyLibrary.from_backup(snap)
            items = reloaded.playlists.items(target_id)
            self.assertEqual([i.id for i in items], ["t3", "t1", "t2"])
            self.assertEqual(
                [i.added_at for i in items],
                [
                    "2019-01-05T00:00:00Z",
                    "2020-04-10T00:00:00Z",
                    "2022-08-01T00:00:00Z",
                ],
            )

            # Merging Old List into existing New List updates t1's added_at from 2025 -> 2020
            reloaded.playlists.merge(["pl_old"], target_ref="pl_new")
            reloaded2 = SpotifyLibrary.from_backup(snap)
            new_list_by_id = {
                i.id: i.added_at for i in reloaded2.playlists.items("pl_new")
            }
            self.assertEqual(new_list_by_id["t1"], "2020-04-10T00:00:00Z")
            self.assertEqual(new_list_by_id["t2"], "2022-08-01T00:00:00Z")
            self.assertEqual(new_list_by_id["t3"], "2019-01-05T00:00:00Z")

    def test_completion_index_cache_avoids_reparsing_backup_and_updates_on_save(self) -> None:
        from unittest.mock import patch

        import click

        from spotify_library.cli import (
            _complete_album_name,
            _complete_artist_name,
            _complete_playlist_ref,
        )
        from spotify_library.offline import load_completion_index

        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cache_file = tmp_dir / "completion_index.json"
            snap_path = tmp_dir / "library.json"

            with patch.dict(os.environ, {"SPOTIFY_COMPLETION_CACHE": str(cache_file)}):
                live.backup.export_json(snap_path)
                self.assertTrue(cache_file.is_file())

                # Subsequent load_completion_index must be a pure cache hit (0 reads of snap_path)
                orig_read_text = Path.read_text

                def guarded_read_text(p: Path, *args: object, **kwargs: object) -> str:
                    if p.resolve() == snap_path.resolve():
                        raise AssertionError("Cache hit should NOT re-read full backup JSON!")
                    return orig_read_text(p, *args, **kwargs)  # type: ignore[arg-type]

                with patch.object(Path, "read_text", autospec=True, side_effect=guarded_read_text):
                    idx = load_completion_index(snap_path)
                    assert idx is not None
                    self.assertEqual(idx["playlists"][0][0], "Mix Tape")
                    self.assertIn("Daft Punk", idx["artists"])
                    self.assertIn("Discovery", idx["albums"])

                    # Click shell completion helpers also hit the tiny cache directly
                    root_ctx = click.Context(cli, info_name="spotify-lib")
                    root_ctx.params["backup_path"] = str(snap_path)
                    pl_hits = _complete_playlist_ref(root_ctx, click.Argument(["playlist_ref"]), "mix")
                    self.assertEqual([c.value for c in pl_hits], ["Mix Tape"])
                    art_hits = _complete_artist_name(root_ctx, click.Option(["--artist"]), "daft")
                    self.assertEqual([c.value for c in art_hits], ["Daft Punk"])
                    alb_hits = _complete_album_name(root_ctx, click.Option(["--album"]), "disc")
                    self.assertEqual([c.value for c in alb_hits], ["Discovery"])

                # Offline edit auto-refreshes the cached completion index
                offline = SpotifyLibrary.from_backup(snap_path)
                pl_id = offline.playlists.resolve_playlist("Mix Tape").id
                offline.playlists.update_details(pl_id, name="Renamed Tape")
                idx_after = load_completion_index(snap_path)
                assert idx_after is not None
                self.assertEqual(idx_after["playlists"][0][0], "Renamed Tape")

    def test_find_latest_backup_sniffs_large_snapshot_without_full_json_parse(self) -> None:
        from unittest.mock import patch

        from spotify_library.offline import find_latest_backup

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            big_snap = bdir / "big_library.json"
            payload = {
                "exported_at": "2026-12-12T00:00:00Z",
                "user": {"id": "u1", "display_name": "Mathlete"},
                "saved_tracks": [
                    {"added_at": "2026-01-01T00:00:00Z", "track": {"id": f"t{i}", "name": f"Track {i}"}}
                    for i in range(1500)
                ],
                "playlists": [],
            }
            big_snap.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.assertGreater(big_snap.stat().st_size, 65_536)

            with patch("spotify_library.offline.json.loads", side_effect=AssertionError("Should not json.loads large backup")):
                found = find_latest_backup(bdir)
            self.assertEqual(found, big_snap)

    def test_duplicate_playlist_ids_deduplicated_in_pagination_offline_load_and_unfollow(self) -> None:
        # 1. Live pagination returning duplicate playlist ID across page boundaries
        sp, live = _seed_live_library()
        orig_playlists = sp.current_user_playlists

        def dup_playlists(limit: int = 50, offset: int = 0) -> dict[str, object]:
            page = orig_playlists(limit=limit, offset=offset)
            items = list(page["items"])
            if offset == 0 and items:
                items = [items[0], items[0]]
            return {**page, "items": items, "total": len(items), "next": None}

        sp.current_user_playlists = dup_playlists  # type: ignore[method-assign]
        listed = live.playlists.list()
        self.assertEqual(len(listed), 1)

        # 2. Existing backup JSON containing duplicate entries with the same playlist ID
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "dup_backup.json"
            pl_entry = {
                "id": "07suzKCBQFsHKvbzJ971jh",
                "name": "things i wanna text u",
                "owner_id": "mathlete",
                "owner_name": "Mathlete",
                "public": True,
                "collaborative": False,
                "total_tracks": 1,
                "items": [
                    {
                        "added_at": "2026-01-01T00:00:00Z",
                        "track": {"id": "t1", "name": "Song", "artists": ["Art"], "duration_ms": 180000},
                    }
                ],
            }
            snap.write_text(
                json.dumps(
                    {
                        "exported_at": "2026-12-12T00:00:00Z",
                        "user": {"id": "mathlete", "display_name": "Mathlete"},
                        "saved_tracks": [],
                        "playlists": [pl_entry, pl_entry],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            offline = SpotifyLibrary.from_backup(snap)
            self.assertEqual(len(offline.playlists.list()), 1)
            resolved = offline.playlists.resolve_playlist("things i wanna text u")
            self.assertEqual(resolved.id, "07suzKCBQFsHKvbzJ971jh")

            # Single unfollow removes it completely
            offline.playlists.unfollow(resolved.id)
            self.assertEqual(offline.playlists.list(), [])
            reloaded = SpotifyLibrary.from_backup(snap)
            self.assertEqual(reloaded.playlists.list(), [])


class TestOfflineDeferredSave(unittest.TestCase):
    def test_deferred_save_batches_many_mutations_into_one_write(self) -> None:
        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(backup_file)
            mix = offline.playlists.resolve_playlist("Mix Tape")
            client = offline.sp

            with patch.object(client, "save", wraps=client.save) as save_spy:
                with offline.deferred_save():
                    with offline.deferred_save():  # nested blocks only write once
                        offline.playlists.add_items(mix.id, ["t3"])
                        offline.playlists.add_items(mix.id, ["t2"], position=0)
                    offline.tracks.remove(["t3"])
                    self.assertEqual(save_spy.call_count, 0)
                    self.assertTrue(client.is_deferring_saves)
                self.assertEqual(save_spy.call_count, 1)
                self.assertFalse(client.is_deferring_saves)

                # No changes -> no write
                with offline.deferred_save():
                    offline.playlists.items(mix.id)
                self.assertEqual(save_spy.call_count, 1)

                # Outside a block, each mutation saves immediately again
                offline.playlists.add_items(mix.id, ["t1"])
                self.assertEqual(save_spy.call_count, 2)

            reloaded = SpotifyLibrary.from_backup(backup_file)
            uris = [i.uri for i in reloaded.playlists.items(mix.id)]
            self.assertEqual(uris[0], "spotify:track:t2")
            self.assertEqual(len(uris), 7)
            self.assertEqual(reloaded.tracks.count(), 2)

    def test_deferred_save_persists_completed_changes_on_error(self) -> None:
        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(backup_file)
            with self.assertRaises(RuntimeError):
                with offline.deferred_save():
                    offline.tracks.remove(["t3"])
                    raise RuntimeError("boom")
            self.assertEqual(SpotifyLibrary.from_backup(backup_file).tracks.count(), 2)

    def test_deferred_save_is_noop_online(self) -> None:
        _, live = _seed_live_library()
        with live.deferred_save() as lib:
            self.assertIs(lib, live)

    def test_offline_upgrade_preserves_external_track_metadata_in_single_save(self) -> None:
        from spotify_library.models import AlbumUpgradeProposal, Track

        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(backup_file)
            mix = offline.playlists.resolve_playlist("Mix Tape")
            items = offline.playlists.items(mix.id)

            # Candidate track discovered online — NOT present in the offline backup catalog
            external_cand = Track(
                id="ext_deluxe_01",
                name="One More Time (Deluxe)",
                uri="spotify:track:ext_deluxe_01",
                artists=["Daft Punk"],
                artist_ids=["art_dp"],
                album_name="Discovery (Deluxe Edition)",
                album_id="alb_disc_deluxe",
                album_type="album",
                album_total_tracks=20,
                release_date="2001-03-12",
                duration_ms=items[0].track.duration_ms if items[0].track else 200_000,
                explicit=False,
                isrc="GBDUW0000059",
            )
            prop = AlbumUpgradeProposal(
                playlist_id=mix.id,
                position=0,
                current_item=items[0],
                current_album_tracks=1,
                candidate=external_cand,
                candidate_album_tracks=20,
                name_similarity=1.0,
                duration_diff_ms=0,
                requires_confirmation=False,
            )

            with patch.object(offline.sp, "save", wraps=offline.sp.save) as save_spy:
                res = offline.playlists.upgrade_to_largest_albums(
                    mix.id, proposals=[prop]
                )
                self.assertEqual(res.count, 1)
                self.assertEqual(save_spy.call_count, 1)

            reloaded = SpotifyLibrary.from_backup(backup_file)
            upgraded_item = reloaded.playlists.items(mix.id)[0]
            assert upgraded_item.track is not None
            self.assertEqual(upgraded_item.track.id, "ext_deluxe_01")
            self.assertEqual(upgraded_item.track.name, "One More Time (Deluxe)")
            self.assertEqual(upgraded_item.track.artists, ["Daft Punk"])
            self.assertEqual(upgraded_item.track.album_name, "Discovery (Deluxe Edition)")
            self.assertEqual(upgraded_item.track.album_type, "album")
            self.assertEqual(upgraded_item.track.album_total_tracks, 20)
            self.assertEqual(upgraded_item.track.isrc, "GBDUW0000059")

    def test_bulk_offline_operations_each_perform_single_save(self) -> None:
        _, live = _seed_live_library()
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(backup_file)
            mix = offline.playlists.resolve_playlist("Mix Tape")

            many_uris = [f"spotify:track:bulk_{i:03d}" for i in range(150)]
            with patch.object(offline.sp, "save", wraps=offline.sp.save) as save_spy:
                # 150 items = 2 batches -> 1 save
                offline.playlists.add_items(mix.id, many_uris)
                self.assertEqual(save_spy.call_count, 1)

                # 150 items replace = 2 batches -> 1 save
                offline.playlists.replace_items(mix.id, many_uris)
                self.assertEqual(save_spy.call_count, 2)

                # 120 positions removed = 2 batches -> 1 save
                offline.playlists.remove_positions(mix.id, list(range(120)))
                self.assertEqual(save_spy.call_count, 3)

                # merge (create + add_items + preserve_timestamps) -> 1 save
                offline.playlists.merge([mix.id], new_name="Merged Bulk")
                self.assertEqual(save_spy.call_count, 4)

                # copy_saved_tracks (create + add_items + preserve_timestamps) -> 1 save
                offline.playlists.copy_saved_tracks(new_name="Liked Copy")
                self.assertEqual(save_spy.call_count, 5)

                # BaseManager._batch_mutate (60 tracks = 2 batches of 40/50) -> 1 save
                offline.tracks.add([f"bulk_save_{i:03d}" for i in range(60)])
                self.assertEqual(save_spy.call_count, 6)

    def test_offline_upgrade_and_replace_unavailable_use_inplace_swaps(self) -> None:
        from spotify_library.models import AlbumUpgradeProposal, Track

        sp, live = _seed_live_library()
        # Give two tracks distinct historical added_at timestamps
        mix_id = live.playlists.resolve_playlist("Mix Tape").id
        sp.playlist_items_store[mix_id][0]["added_at"] = "2019-01-10T00:00:00Z"
        sp.playlist_items_store[mix_id][1]["added_at"] = "2021-06-15T00:00:00Z"

        # Add an unavailable track (pos 4) + playable replacement in catalog
        unavail = make_track("t_unavail", name="Lost Track", artist="Daft Punk")
        unavail["available_markets"] = []
        playable_rep = make_track("t_playable_rep", name="Lost Track", artist="Daft Punk", popularity=90)
        playable_rep["is_playable"] = True
        playable_rep["available_markets"] = ["US"]
        sp.catalog_tracks[unavail["id"]] = unavail
        sp.catalog_tracks[playable_rep["id"]] = playable_rep
        sp.playlist_items_store[mix_id].append(
            {
                "added_at": "2020-03-20T00:00:00Z",
                "added_by": {"id": "user_custom"},
                "is_local": False,
                "track": unavail,
            }
        )
        sp._sync_playlist_total(mix_id)
        live.tracks.add(["t_playable_rep"])  # index playable replacement in offline backup catalog

        with tempfile.TemporaryDirectory() as tmp:
            backup_file = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(backup_file)
            items = offline.playlists.items(mix_id)

            cand0 = Track(
                id="ext_up_0",
                name="Upgraded 0",
                uri="spotify:track:ext_up_0",
                artists=["Daft Punk"],
                artist_ids=["art_dp"],
                album_name="Big Album 0",
                album_id="alb_big_0",
                album_type="album",
                album_total_tracks=18,
                duration_ms=200_000,
            )
            cand1 = Track(
                id="ext_up_1",
                name="Upgraded 1",
                uri="spotify:track:ext_up_1",
                artists=["Justice"],
                artist_ids=["art_j"],
                album_name="Big Album 1",
                album_id="alb_big_1",
                album_type="album",
                album_total_tracks=16,
                duration_ms=210_000,
            )
            props = [
                AlbumUpgradeProposal(
                    playlist_id=mix_id,
                    position=0,
                    current_item=items[0],
                    current_album_tracks=1,
                    candidate=cand0,
                    candidate_album_tracks=18,
                    name_similarity=1.0,
                    duration_diff_ms=0,
                    requires_confirmation=False,
                ),
                AlbumUpgradeProposal(
                    playlist_id=mix_id,
                    position=1,
                    current_item=items[1],
                    current_album_tracks=1,
                    candidate=cand1,
                    candidate_album_tracks=16,
                    name_similarity=1.0,
                    duration_diff_ms=0,
                    requires_confirmation=False,
                ),
            ]

            with (
                patch.object(
                    offline.sp,
                    "replace_playlist_item_at",
                    wraps=offline.sp.replace_playlist_item_at,
                ) as inplace_spy,
                patch.object(
                    offline.sp, "playlist_add_items", wraps=offline.sp.playlist_add_items
                ) as add_spy,
                patch.object(
                    offline.sp,
                    "playlist_remove_specific_occurrences_of_items",
                    wraps=offline.sp.playlist_remove_specific_occurrences_of_items,
                ) as rem_spy,
                patch.object(offline.sp, "save", wraps=offline.sp.save) as save_spy,
            ):
                res = offline.playlists.upgrade_to_largest_albums(mix_id, proposals=props)
                self.assertEqual(res.count, 2)
                self.assertEqual(inplace_spy.call_count, 2)
                self.assertEqual(add_spy.call_count, 0)
                self.assertEqual(rem_spy.call_count, 0)
                self.assertEqual(save_spy.call_count, 1)

                rep_res = offline.playlists.replace_unavailable(mix_id)
                self.assertEqual(rep_res.count, 1)
                self.assertEqual(inplace_spy.call_count, 3)
                self.assertEqual(add_spy.call_count, 0)
                self.assertEqual(rem_spy.call_count, 0)
                self.assertEqual(save_spy.call_count, 2)

            reloaded_items = SpotifyLibrary.from_backup(backup_file).playlists.items(mix_id)
            self.assertEqual(reloaded_items[0].id, "ext_up_0")
            self.assertEqual(reloaded_items[0].added_at, "2019-01-10T00:00:00Z")
            self.assertEqual(reloaded_items[1].id, "ext_up_1")
            self.assertEqual(reloaded_items[1].added_at, "2021-06-15T00:00:00Z")
            self.assertEqual(reloaded_items[-1].id, "t_playable_rep")
            self.assertEqual(reloaded_items[-1].added_at, "2020-03-20T00:00:00Z")
            self.assertEqual(reloaded_items[-1].added_by, "user_custom")


if __name__ == "__main__":
    unittest.main()
