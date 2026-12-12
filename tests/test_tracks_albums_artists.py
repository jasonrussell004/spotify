"""Tests for TracksManager, AlbumsManager, and ArtistsManager."""

from __future__ import annotations

import unittest

from spotify_library import ReadOnlyModeError, SpotifyLibrary
from tests.fake_spotipy import FakeSpotipy, make_album, make_artist, make_track


class TestTracksAlbumsArtists(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.lib = SpotifyLibrary(self.sp)

    def test_tracks_batch_add_paginate_filter_sort_and_remove(self) -> None:
        # Add 125 tracks (exceeds 50-item API batch limit -> 3 batches)
        ids = [f"trk{i:03d}" for i in range(125)]
        for i, tid in enumerate(ids):
            artist = "Daft Punk" if i % 5 == 0 else "Other Band"
            self.sp.catalog_tracks[tid] = make_track(
                tid,
                name=f"Song {i:03d}",
                artist=artist,
                album="Discovery" if artist == "Daft Punk" else "Misc",
                duration_ms=100_000 + i * 1000,
                popularity=i % 100,
                explicit=(i % 2 == 0),
            )

        res = self.lib.tracks.add(ids)
        self.assertEqual(res.count, 125)
        self.assertEqual(res.batches, 3)
        self.assertEqual(self.lib.tracks.count(), 125)

        all_tracks = self.lib.tracks.list()
        self.assertEqual(len(all_tracks), 125)

        daft_tracks = self.lib.tracks.list(artist="daft punk", sort_by="name")
        self.assertEqual(len(daft_tracks), 25)
        self.assertEqual(daft_tracks[0].track.name, "Song 000")

        # Contains check across >50 IDs
        contains_map = self.lib.tracks.contains(ids[:60] + ["not_saved"])
        self.assertTrue(contains_map["trk000"])
        self.assertFalse(contains_map["not_saved"])
        self.assertTrue(self.lib.tracks.is_saved("https://open.spotify.com/track/trk005"))

        # Dry-run remove_matching should not mutate
        preview = self.lib.tracks.remove_matching(artist="Daft Punk", dry_run=True)
        self.assertTrue(preview.dry_run)
        self.assertEqual(preview.count, 25)
        self.assertEqual(self.lib.tracks.count(), 125)

        # Real remove_matching removes all 25 Daft Punk tracks
        removed = self.lib.tracks.remove_matching(artist="Daft Punk")
        self.assertEqual(removed.count, 25)
        self.assertEqual(self.lib.tracks.count(), 100)

    def test_albums_batch_size_20_and_tracks_inspection(self) -> None:
        ids = [f"alb{i:03d}" for i in range(45)]
        for i, aid in enumerate(ids):
            self.sp.catalog_albums[aid] = make_album(aid, name=f"Album {i:03d}", artist="Miles")
        self.sp.catalog_album_tracks["alb000"] = [
            make_track("at1", name="So What", artist="Miles"),
            make_track("at2", name="Freddie Freeloader", artist="Miles"),
        ]

        res = self.lib.albums.add(ids)
        self.assertEqual(res.count, 45)
        self.assertEqual(res.batches, 3)  # 20 + 20 + 5
        self.assertEqual(self.lib.albums.count(), 45)
        self.assertTrue(self.lib.albums.is_saved("spotify:album:alb000"))

        album_tracks = self.lib.albums.tracks("alb000")
        self.assertEqual([t.name for t in album_tracks], ["So What", "Freddie Freeloader"])

        rem = self.lib.albums.remove(ids[:25])
        self.assertEqual(rem.batches, 2)
        self.assertEqual(self.lib.albums.count(), 20)

    def test_artists_cursor_pagination_and_follow_unfollow(self) -> None:
        ids = [f"art{i:03d}" for i in range(75)]
        for i, aid in enumerate(ids):
            self.sp.catalog_artists[aid] = make_artist(
                aid,
                name=f"Artist {i:03d}",
                genres=["jazz"] if i < 10 else ["house"],
                popularity=i,
            )

        res = self.lib.artists.follow(ids)
        self.assertEqual(res.count, 75)
        self.assertEqual(res.batches, 2)
        self.assertEqual(self.lib.artists.count(), 75)

        listed = self.lib.artists.list()
        self.assertEqual(len(listed), 75)

        jazz = self.lib.artists.list(genre="jazz", sort_by="popularity", reverse=True)
        self.assertEqual(len(jazz), 10)
        self.assertEqual(jazz[0].id, "art009")

        self.assertTrue(self.lib.artists.is_following("art000"))
        self.lib.artists.unfollow(["spotify:artist:art000"])
        self.assertFalse(self.lib.artists.is_following("art000"))

    def test_read_only_and_dry_run_context_manager(self) -> None:
        ro_lib = SpotifyLibrary(self.sp, read_only=True)
        with self.assertRaises(ReadOnlyModeError):
            ro_lib.tracks.add(["trk001"])

        # Dry run is still allowed even in read_only mode to preview changes
        preview = ro_lib.tracks.add(["trk001"], dry_run=True)
        self.assertTrue(preview.dry_run)
        self.assertEqual(self.lib.tracks.count(), 0)

        with self.lib.dry_run_mode():
            res = self.lib.tracks.add(["trk001"])
            self.assertTrue(res.dry_run)
        self.assertFalse(self.lib.dry_run)
        self.assertEqual(self.lib.tracks.count(), 0)


if __name__ == "__main__":
    unittest.main()
