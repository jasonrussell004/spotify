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


if __name__ == "__main__":
    unittest.main()
