"""Tests for BackupManager (snapshot, JSON/CSV, diff, restore), SearchManager, and Summary."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from spotify_library import SpotifyLibrary
from tests.fake_spotipy import (
    FakeSpotipy,
    make_album,
    make_artist,
    make_audiobook,
    make_episode,
    make_show,
    make_track,
)


class TestBackupAndSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.lib = SpotifyLibrary(self.sp)

        self.sp.catalog_tracks["t1"] = make_track("t1", name="One More Time", artist="Daft Punk")
        self.sp.catalog_tracks["t2"] = make_track("t2", name="Digital Love", artist="Daft Punk")
        self.sp.catalog_tracks["t3"] = make_track("t3", name="Extra Song", artist="Other")
        self.sp.catalog_albums["a1"] = make_album("a1", name="Discovery", artist="Daft Punk")
        self.sp.catalog_artists["ar1"] = make_artist("ar1", name="Daft Punk", genres=["french house"])
        self.sp.catalog_shows["sh1"] = make_show("sh1", name="Song Exploder")
        self.sp.catalog_episodes["ep1"] = make_episode("ep1", name="Ep 1", show_name="Song Exploder")
        self.sp.catalog_audiobooks["bk1"] = make_audiobook("bk1", name="Dune", author="Frank Herbert")

        self.lib.tracks.add(["t1", "t2"])
        self.lib.albums.add(["a1"])
        self.lib.artists.follow(["ar1"])
        self.lib.shows.add(["sh1"])
        self.lib.episodes.add(["ep1"])
        self.lib.audiobooks.add(["bk1"])
        pl = self.lib.playlists.create("Favorites")
        self.lib.playlists.add_items(pl.id, ["t1", "t2"])
        self.pl_id = pl.id

    def test_summary_counts_entire_library(self) -> None:
        summary = self.lib.summary()
        self.assertEqual(summary.user.id, "user_jason")
        self.assertEqual(summary.saved_tracks, 2)
        self.assertEqual(summary.saved_albums, 1)
        self.assertEqual(summary.followed_artists, 1)
        self.assertEqual(summary.playlists, 1)
        self.assertEqual(summary.owned_playlists, 1)
        self.assertEqual(summary.saved_shows, 1)
        self.assertEqual(summary.saved_episodes, 1)
        self.assertEqual(summary.saved_audiobooks, 1)

    def test_search_across_entities(self) -> None:
        self.assertEqual(len(self.lib.search.tracks("Daft Punk")), 2)
        self.assertEqual([a.id for a in self.lib.search.albums("Discovery")], ["a1"])
        self.assertEqual([a.id for a in self.lib.search.artists("Daft")], ["ar1"])
        self.assertEqual([p.name for p in self.lib.search.playlists("Favorites")], ["Favorites"])
        self.assertEqual([s.id for s in self.lib.search.shows("Exploder")], ["sh1"])
        self.assertEqual([e.id for e in self.lib.search.episodes("Ep 1")], ["ep1"])

        # Search >10 items paginates in chunks of 10 (Spotify's max search limit)
        for i in range(15):
            tid = f"pg_t{i:02d}"
            self.sp.catalog_tracks[tid] = make_track(tid, name=f"Synth Wave {i:02d}", artist="Synth")
        self.assertEqual(len(self.lib.search.tracks("Synth Wave", limit=15)), 15)

    def test_snapshot_export_diff_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "library.json"
            self.lib.backup.export_json(snap_file)
            self.assertTrue(snap_file.is_file())

            # Mutate the live library after snapshot
            self.lib.tracks.remove(["t1"])
            self.lib.tracks.add(["t3"])
            self.lib.albums.remove(["a1"])
            self.lib.artists.unfollow(["ar1"])
            self.lib.playlists.unfollow(self.pl_id)

            diff = self.lib.backup.diff_snapshot(snap_file)
            self.assertTrue(diff.has_changes)
            self.assertEqual(diff.tracks_removed, ["t1"])
            self.assertEqual(diff.tracks_added, ["t3"])
            self.assertEqual(diff.albums_removed, ["a1"])
            self.assertEqual(diff.artists_unfollowed, ["ar1"])
            self.assertEqual(diff.playlists_removed, [self.pl_id])

            # Additive restore with playlists enabled
            self.lib.backup.restore_snapshot(
                snap_file, sync_removals=True, restore_playlists=True
            )
            self.assertTrue(self.lib.tracks.is_saved("t1"))
            self.assertFalse(self.lib.tracks.is_saved("t3"))
            self.assertTrue(self.lib.albums.is_saved("a1"))
            self.assertTrue(self.lib.artists.is_following("ar1"))
            restored_pls = self.lib.playlists.find_by_name("Favorites")
            self.assertEqual(len(restored_pls), 1)
            self.assertEqual(len(self.lib.playlists.items(restored_pls[0].id)), 2)

    def test_csv_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tracks_csv = Path(tmp) / "tracks.csv"
            pl_csv = Path(tmp) / "playlist.csv"

            self.lib.backup.export_tracks_csv(tracks_csv)
            self.lib.backup.export_playlist_csv(self.pl_id, pl_csv)

            with tracks_csv.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertEqual({r["track_id"] for r in rows}, {"t1", "t2"})

            with pl_csv.open(encoding="utf-8") as fh:
                pl_rows = list(csv.DictReader(fh))
            self.assertEqual(len(pl_rows), 2)
            self.assertEqual([r["id"] for r in pl_rows], ["t1", "t2"])


    def test_atomic_write_text_preserves_existing_file_on_interrupt(self) -> None:
        from spotify_library.utils import atomic_write_text

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "library.json"
            original = '{"sentinel": "intact"}'
            target.write_text(original, encoding="utf-8")

            with mock.patch("spotify_library.utils.os.replace", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    atomic_write_text(target, '{"sentinel": "partial"}')

            self.assertEqual(target.read_text(encoding="utf-8"), original)
            leftovers = [p.name for p in Path(tmp).iterdir() if p.name != "library.json"]
            self.assertEqual(leftovers, [])

    def test_export_json_and_refresh_playlist_preserve_backup_on_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snap_file = Path(tmp) / "library.json"
            self.lib.backup.export_json(snap_file)
            original_content = snap_file.read_text(encoding="utf-8")

            # Simulated KeyboardInterrupt during export_json leaves original backup intact
            with mock.patch("spotify_library.utils.os.replace", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.lib.backup.export_json(snap_file)
            self.assertEqual(snap_file.read_text(encoding="utf-8"), original_content)
            self.assertEqual(
                [p.name for p in Path(tmp).iterdir() if p.suffix == ".tmp"], []
            )

            # Simulated KeyboardInterrupt during refresh_playlist leaves original backup intact
            with mock.patch("spotify_library.utils.os.replace", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.lib.backup.refresh_playlist("Favorites", backup_path=snap_file)
            self.assertEqual(snap_file.read_text(encoding="utf-8"), original_content)
            self.assertEqual(
                [p.name for p in Path(tmp).iterdir() if p.suffix == ".tmp"], []
            )

            # Normal refresh_playlist succeeds and leaves no .tmp artifacts
            res = self.lib.backup.refresh_playlist("Favorites", backup_path=snap_file)
            self.assertEqual(res["item_count"], 2)
            self.assertEqual(
                [p.name for p in Path(tmp).iterdir() if p.suffix == ".tmp"], []
            )
            reloaded = json.loads(snap_file.read_text(encoding="utf-8"))
            self.assertEqual(len(reloaded["playlists"][0]["items"]), 2)

if __name__ == "__main__":
    unittest.main()
