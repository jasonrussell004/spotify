"""Tests for PlaylistsManager CRUD, batching, deduplication, sorting, merging, and copying."""

from __future__ import annotations

import unittest

from spotify_library import SpotifyLibrary
from tests.fake_spotipy import FakeSpotipy, make_track


class TestPlaylistsManager(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.lib = SpotifyLibrary(self.sp)
        for idx, (tid, name, artist, pop) in enumerate(
            [
                ("t1", "Zebra", "Beta", 30),
                ("t2", "Alpha", "Charlie", 90),
                ("t3", "Middle", "Alpha", 60),
                ("t4", "Encore", "Delta", 10),
            ]
        ):
            self.sp.catalog_tracks[tid] = make_track(
                tid, name=name, artist=artist, popularity=pop, duration_ms=180_000 + idx * 10_000
            )

    def test_create_update_follow_unfollow(self) -> None:
        pl = self.lib.playlists.create("Road Trip", description="Fun songs", public=False)
        self.assertEqual(pl.name, "Road Trip")
        self.assertEqual(self.lib.playlists.count(), 1)

        self.lib.playlists.update_details(pl.id, name="Summer Road Trip", public=True)
        updated = self.lib.playlists.get(pl.id)
        self.assertEqual(updated.name, "Summer Road Trip")
        self.assertTrue(updated.public)

        resolved = self.lib.playlists.resolve_playlist("Summer Road Trip")
        self.assertEqual(resolved.id, pl.id)

        self.lib.playlists.follow("ext_pl_1")
        self.assertEqual(self.lib.playlists.count(), 2)
        owned = self.lib.playlists.list(owned_only=True)
        self.assertEqual([p.id for p in owned], [pl.id])

        self.lib.playlists.unfollow("ext_pl_1")
        self.assertEqual(self.lib.playlists.count(), 1)

    def test_large_add_replace_and_positional_insert(self) -> None:
        pl = self.lib.playlists.create("Mega Mix")
        bulk_ids = [f"bulk{i:03d}" for i in range(135)]
        res = self.lib.playlists.add_items(pl.id, bulk_ids)
        self.assertEqual(res.count, 135)
        self.assertEqual(res.batches, 2)
        self.assertEqual(len(self.lib.playlists.items(pl.id)), 135)

        # Insert 105 items at position 0 and ensure order is preserved across batches
        front_ids = [f"front{i:03d}" for i in range(105)]
        self.lib.playlists.add_items(pl.id, front_ids, position=0)
        items = self.lib.playlists.items(pl.id)
        self.assertEqual(len(items), 240)
        self.assertEqual(items[0].id, "front000")
        self.assertEqual(items[104].id, "front104")
        self.assertEqual(items[105].id, "bulk000")

        # Replace with >100 items
        rep_ids = [f"rep{i:03d}" for i in range(110)]
        rep_res = self.lib.playlists.replace_items(pl.id, rep_ids)
        self.assertEqual(rep_res.batches, 2)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl.id)], rep_ids)

    def test_deduplicate_keep_first_and_keep_last(self) -> None:
        pl = self.lib.playlists.create("Dupes")
        self.lib.playlists.add_items(pl.id, ["t1", "t2", "t1", "t3", "t2", "t1"])

        # Preview dry-run
        preview = self.lib.playlists.deduplicate(pl.id, keep="first", dry_run=True)
        self.assertEqual(preview.count, 3)
        self.assertEqual(len(self.lib.playlists.items(pl.id)), 6)

        # Apply keep="first"
        res = self.lib.playlists.deduplicate(pl.id, keep="first")
        self.assertEqual(res.count, 3)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl.id)], ["t1", "t2", "t3"])

        # Test keep="last"
        pl2 = self.lib.playlists.create("Dupes Last")
        self.lib.playlists.add_items(pl2.id, ["t1", "t2", "t1", "t3"])
        self.lib.playlists.deduplicate(pl2.id, keep="last")
        self.assertEqual([i.id for i in self.lib.playlists.items(pl2.id)], ["t2", "t1", "t3"])

    def test_deduplicate_large_multi_batch(self) -> None:
        pl = self.lib.playlists.create("Huge Dupes")
        # 20 unique tracks followed by 130 duplicate copies -> 2 delete batches
        unique = [f"u{i:02d}" for i in range(20)]
        dups = [unique[i % 20] for i in range(130)]
        self.lib.playlists.add_items(pl.id, unique + dups)
        res = self.lib.playlists.deduplicate(pl.id, keep="first")
        self.assertEqual(res.count, 130)
        self.assertEqual(res.batches, 2)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl.id)], unique)

    def test_sort_reorder_merge_and_copy_saved(self) -> None:
        pl_a = self.lib.playlists.create("A")
        self.lib.playlists.add_items(pl_a.id, ["t1", "t2", "t3"])

        # Sort by artist: Alpha (t3), Beta (t1), Charlie (t2)
        self.lib.playlists.sort(pl_a.id, sort_by="artist")
        self.assertEqual([i.id for i in self.lib.playlists.items(pl_a.id)], ["t3", "t1", "t2"])

        # Reorder: move index 2 (t2) before index 0
        self.lib.playlists.reorder_items(pl_a.id, range_start=2, insert_before=0)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl_a.id)], ["t2", "t3", "t1"])

        # Merge pl_a + pl_b into new playlist with deduplication
        pl_b = self.lib.playlists.create("B")
        self.lib.playlists.add_items(pl_b.id, ["t1", "t4"])
        merged = self.lib.playlists.merge([pl_a.id, pl_b.id], new_name="Merged", deduplicate=True)
        target_id = merged.details["target_playlist_id"]
        self.assertEqual(
            [i.id for i in self.lib.playlists.items(target_id)],
            ["t2", "t3", "t1", "t4"],
        )

        # Copy filtered saved tracks into new playlist
        self.lib.tracks.add(["t1", "t2", "t3", "t4"])
        copied = self.lib.playlists.copy_saved_tracks(new_name="Alpha Only", artist="Alpha")
        self.assertEqual(copied.count, 1)
        copy_pl_id = copied.details["target_playlist_id"]
        self.assertEqual([i.id for i in self.lib.playlists.items(copy_pl_id)], ["t3"])

        # Skip duplicates on add_items
        dup_add = self.lib.playlists.add_items(copy_pl_id, ["t3", "t4"], skip_duplicates=True)
        self.assertEqual(dup_add.count, 1)
        self.assertEqual([i.id for i in self.lib.playlists.items(copy_pl_id)], ["t3", "t4"])

    def test_deduplicate_keep_oldest_and_newest_by_added_at(self) -> None:
        # Position 0 is newer (2025), position 1 is oldest (2020), position 2 is middle (2022)
        self.sp.seed_playlist(
            "pl_ts",
            "Timestamp Dupes",
            tracks=[
                self.sp.catalog_tracks["t1"],
                self.sp.catalog_tracks["t1"],
                self.sp.catalog_tracks["t1"],
                self.sp.catalog_tracks["t2"],
            ],
        )
        store = self.sp.playlist_items_store["pl_ts"]
        store[0]["added_at"] = "2025-03-01T00:00:00Z"
        store[1]["added_at"] = "2020-01-15T00:00:00Z"
        store[2]["added_at"] = "2022-06-10T00:00:00Z"
        store[3]["added_at"] = "2023-01-01T00:00:00Z"

        self.lib.playlists.deduplicate("pl_ts", keep="oldest")
        remaining = self.lib.playlists.items("pl_ts")
        self.assertEqual(len(remaining), 2)
        self.assertEqual(remaining[0].added_at, "2020-01-15T00:00:00Z")

        # Now test keep="newest"
        self.sp.seed_playlist(
            "pl_ts2",
            "Timestamp Dupes 2",
            tracks=[self.sp.catalog_tracks["t1"], self.sp.catalog_tracks["t1"]],
        )
        store2 = self.sp.playlist_items_store["pl_ts2"]
        store2[0]["added_at"] = "2025-09-01T00:00:00Z"
        store2[1]["added_at"] = "2021-01-01T00:00:00Z"
        self.lib.playlists.deduplicate("pl_ts2", keep="newest")
        self.assertEqual(
            self.lib.playlists.items("pl_ts2")[0].added_at,
            "2025-09-01T00:00:00Z",
        )

    def test_merge_sort_by_oldest_added_across_sources(self) -> None:
        self.sp.seed_playlist(
            "pl_src1",
            "Src 1",
            tracks=[self.sp.catalog_tracks["t1"], self.sp.catalog_tracks["t2"]],
        )
        self.sp.playlist_items_store["pl_src1"][0]["added_at"] = "2024-05-01T00:00:00Z"
        self.sp.playlist_items_store["pl_src1"][1]["added_at"] = "2023-01-01T00:00:00Z"

        # t1 has an OLDER date (2021) in Src 2 than in Src 1 (2024); t3 is newest (2025)
        self.sp.seed_playlist(
            "pl_src2",
            "Src 2",
            tracks=[self.sp.catalog_tracks["t1"], self.sp.catalog_tracks["t3"]],
        )
        self.sp.playlist_items_store["pl_src2"][0]["added_at"] = "2021-02-01T00:00:00Z"
        self.sp.playlist_items_store["pl_src2"][1]["added_at"] = "2025-07-01T00:00:00Z"

        res = self.lib.playlists.merge(
            ["pl_src1", "pl_src2"],
            new_name="Chrono Merge",
            sort_by_oldest_added=True,
        )
        target_id = res.details["target_playlist_id"]
        # Oldest to newest: t1 (2021) -> t2 (2023) -> t3 (2025)
        self.assertEqual(
            [i.id for i in self.lib.playlists.items(target_id)],
            ["t1", "t2", "t3"],
        )


if __name__ == "__main__":
    unittest.main()
