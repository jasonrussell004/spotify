"""Regression tests for safe add-then-remove swaps, pre-flight budget, partial-apply pruning, and Ctrl-C checkpointing."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from spotify_library import SpotifyLibrary
from spotify_library.budget import DailyBudgetLedger
from spotify_library.exceptions import DailyBudgetExceededError, RateLimitError
from spotify_library.managers.playlists import PlaylistsManager
from tests.fake_spotipy import FakeSpotipy, make_track


def _load_batch_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "upgrade_playlist_batch.py"
    spec = importlib.util.spec_from_file_location("upgrade_playlist_batch_fix3", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestSafeSwapsAndBatchCheckpointing(unittest.TestCase):
    def test_upgrade_adds_before_removing_so_interrupted_swap_never_loses_track(self) -> None:
        sp = FakeSpotipy()
        s1 = make_track("s1", "Alpha", "Art A", "Alpha Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_A")
        a1 = make_track("a1", "Alpha", "Art A", "Alpha Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_A")
        s2 = make_track("s2", "Beta", "Art B", "Beta Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_B")
        a2 = make_track("a2", "Beta", "Art B", "Beta Album", 200_000, album_type="album", album_total_tracks=14, isrc="ISRC_B")
        for t in (s1, a1, s2, a2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[s1, s2])

        lib = SpotifyLibrary(sp)
        proposals = lib.playlists.find_album_upgrades("pl1", check_artist_albums=False)
        self.assertEqual(len(proposals), 2)

        # Fail on the remove step of the first swap (highest position = s2)
        def _fail_remove(*args: Any, **kwargs: Any) -> None:
            raise RateLimitError("429 during remove", retry_after=120)

        with mock.patch.object(sp, "playlist_remove_specific_occurrences_of_items", side_effect=_fail_remove):
            with self.assertRaises(RateLimitError):
                lib.playlists.upgrade_to_largest_albums("pl1", proposals=proposals)

        # Neither s2 nor s1 was lost: a2 was inserted before s2's removal failed
        final_ids = [it["track"]["id"] for it in sp.playlist_items_store["pl1"]]
        self.assertEqual(final_ids, ["s1", "a2", "s2"])

    def test_upgrade_preflight_budget_blocks_before_any_mutation(self) -> None:
        sp = FakeSpotipy()
        s1 = make_track("s1", "Alpha", "Art A", "Alpha Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_A")
        a1 = make_track("a1", "Alpha", "Art A", "Alpha Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_A")
        s2 = make_track("s2", "Beta", "Art B", "Beta Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_B")
        a2 = make_track("a2", "Beta", "Art B", "Beta Album", 200_000, album_type="album", album_total_tracks=14, isrc="ISRC_B")
        for t in (s1, a1, s2, a2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[s1, s2])

        # Pre-scan without budget, then apply with a tight playlists budget (3 calls < 4 needed)
        scan_lib = SpotifyLibrary(sp)
        proposals = scan_lib.playlists.find_album_upgrades("pl1", check_artist_albums=False)

        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyBudgetLedger(
                Path(tmp) / "budget.sqlite",
                bucket_limits={"playlists": 4},  # 1 call for self.items() leaves 3 < 4 for 2 swaps
            )
            try:
                lib = SpotifyLibrary(sp, daily_budget=ledger)
                with self.assertRaises(DailyBudgetExceededError):
                    lib.playlists.upgrade_to_largest_albums("pl1", proposals=proposals)
                # Playlist must remain completely untouched
                final_ids = [it["track"]["id"] for it in sp.playlist_items_store["pl1"]]
                self.assertEqual(final_ids, ["s1", "s2"])
            finally:
                ledger.close()

    def test_replace_unavailable_adds_before_removing_and_checks_budget(self) -> None:
        sp = FakeSpotipy()
        ok = make_track("t_ok", "Good Song", "Daft Punk", "Discovery")
        ok["is_playable"] = True
        ok["available_markets"] = ["US"]
        dead = make_track("t_dead", "Lost Track", "Daft Punk", "Discovery")
        dead["is_playable"] = False
        dead["available_markets"] = []
        reupload = make_track("t_new", "Lost Track", "Daft Punk", "Discovery")
        reupload["is_playable"] = True
        reupload["available_markets"] = ["US"]
        for t in (ok, dead, reupload):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[ok, dead])

        lib = SpotifyLibrary(sp)
        with mock.patch.object(
            sp,
            "playlist_remove_specific_occurrences_of_items",
            side_effect=RateLimitError("429 on remove", retry_after=60),
        ):
            with self.assertRaises(RateLimitError):
                lib.playlists.replace_unavailable("pl1")

        # t_new was added before t_dead removal failed — track was not lost
        ids = [it["track"]["id"] for it in sp.playlist_items_store["pl1"]]
        self.assertEqual(ids, ["t_ok", "t_new", "t_dead"])

        # Pre-flight budget check blocks replace_unavailable before mutating when playlists budget < 2
        sp.seed_playlist("pl2", "Mix 2", tracks=[ok, dead])
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyBudgetLedger(
                Path(tmp) / "budget.sqlite",
                bucket_limits={"playlists": 2},  # 1 call for find_unavailable leaves 1 < 2 needed for swap
            )
            try:
                budget_lib = SpotifyLibrary(sp, daily_budget=ledger)
                with self.assertRaises(DailyBudgetExceededError):
                    budget_lib.playlists.replace_unavailable("pl2")
                self.assertEqual(
                    [it["track"]["id"] for it in sp.playlist_items_store["pl2"]],
                    ["t_ok", "t_dead"],
                )
            finally:
                ledger.close()

    def test_offline_upgrade_preserves_timestamps_in_finally_on_mid_loop_error(self) -> None:
        sp = FakeSpotipy()
        s1 = make_track("s1", "Alpha", "Art A", "Alpha Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_A")
        a1 = make_track("a1", "Alpha", "Art A", "Alpha Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_A")
        s2 = make_track("s2", "Beta", "Art B", "Beta Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_B")
        a2 = make_track("a2", "Beta", "Art B", "Beta Album", 200_000, album_type="album", album_total_tracks=14, isrc="ISRC_B")
        for t in (s1, a1, s2, a2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[s1, s2])
        sp.playlist_items_store["pl1"][0]["added_at"] = "2020-01-01T00:00:00Z"
        sp.playlist_items_store["pl1"][1]["added_at"] = "2021-05-05T00:00:00Z"

        live_lib = SpotifyLibrary(sp)
        proposals = live_lib.playlists.find_album_upgrades("pl1", check_artist_albums=False)

        with tempfile.TemporaryDirectory() as tmp:
            backup_file = Path(tmp) / "library.json"
            live_lib.backup.export_json(backup_file)

            offline = SpotifyLibrary.from_backup(backup_file)
            real_replace = offline.sp.replace_playlist_item_at
            call_count = 0

            def _fail_second_swap(*args: Any, **kwargs: Any):
                nonlocal call_count
                call_count += 1
                if call_count == 2:
                    raise RuntimeError("boom on second swap")
                return real_replace(*args, **kwargs)

            with mock.patch.object(
                offline.sp, "replace_playlist_item_at", side_effect=_fail_second_swap
            ):
                with self.assertRaises(RuntimeError):
                    offline.playlists.upgrade_to_largest_albums("pl1", proposals=proposals)

            # Reload from disk: first swap (pos 1 -> a2) succeeded and kept its original added_at!
            reloaded = SpotifyLibrary.from_backup(backup_file)
            items = reloaded.playlists.items("pl1")
            self.assertEqual([it.id for it in items], ["s1", "a2"])
            self.assertEqual(items[1].added_at, "2021-05-05T00:00:00Z")

    def test_batch_apply_auto_prunes_completed_swaps_on_mid_run_rate_limit(self) -> None:
        mod = _load_batch_module()
        sp = FakeSpotipy()
        s1 = make_track("s1", "Alpha", "Art A", "Alpha Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_A")
        a1 = make_track("a1", "Alpha", "Art A", "Alpha Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_A")
        s2 = make_track("s2", "Beta", "Art B", "Beta Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_B")
        a2 = make_track("a2", "Beta", "Art B", "Beta Album", 200_000, album_type="album", album_total_tracks=14, isrc="ISRC_B")
        for t in (s1, a1, s2, a2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[s1, s2])

        lib = SpotifyLibrary(sp)
        proposals = lib.playlists.find_album_upgrades("pl1", check_artist_albums=False)
        self.assertEqual(len(proposals), 2)

        with tempfile.TemporaryDirectory() as tmp:
            review_file = Path(tmp) / "review.json"
            PlaylistsManager.save_upgrade_review(
                review_file,
                "pl1",
                proposals,
                playlist_name="Mix",
                last_scanned_position=1,
                total_playlist_items=2,
                scan_complete=True,
            )

            real_add = lib.playlists.add_items
            add_calls = 0

            def _rate_limit_second_swap(*args: Any, **kwargs: Any):
                nonlocal add_calls
                add_calls += 1
                if add_calls == 2:
                    raise RateLimitError("429 on swap 2", retry_after=120)
                return real_add(*args, **kwargs)

            parser = mod.build_parser()
            args = parser.parse_args(
                ["--review-file", str(review_file), "--apply-auto", "--max-apply-swaps", "10"]
            )
            with mock.patch.object(lib.playlists, "add_items", side_effect=_rate_limit_second_swap):
                rc = mod.run_batch(args, live_lib=lib, clock=lambda: 1000.0)

            self.assertEqual(rc, 2)
            # Only the unfinished swap (pos 0, s1 -> a1) should remain in the review file
            _, remaining, meta = PlaylistsManager.load_upgrade_review(review_file)
            self.assertTrue(meta["scan_complete"])
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0].current_item.id, "s1")
            # And s2 -> a2 is applied in the playlist
            final_ids = [it["track"]["id"] for it in sp.playlist_items_store["pl1"]]
            self.assertEqual(final_ids, ["s1", "a2"])

    def test_batch_scan_saves_checkpoint_on_keyboard_interrupt(self) -> None:
        mod = _load_batch_module()
        sp = FakeSpotipy()
        s1 = make_track("s1", "Alpha", "Art A", "Alpha Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_A")
        a1 = make_track("a1", "Alpha", "Art A", "Alpha Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_A")
        s2 = make_track("s2", "Beta", "Art B", "Beta Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_B")
        for t in (s1, a1, s2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[s1, s2])

        lib = SpotifyLibrary(sp)
        # Pre-compute one proposal to inject into partial_out before KeyboardInterrupt
        first_prop = lib.playlists.find_album_upgrades("pl1", check_artist_albums=False)[0]

        def _interrupt_scan(*args: Any, **kwargs: Any):
            kwargs["partial_out"].append(first_prop)
            kwargs["scan_state"]["last_scanned_position"] = 0
            kwargs["scan_state"]["total_playlist_items"] = 2
            kwargs["scan_state"]["api_calls_used"] = 1
            raise KeyboardInterrupt()

        with tempfile.TemporaryDirectory() as tmp:
            review_file = Path(tmp) / "review.json"
            parser = mod.build_parser()
            args = parser.parse_args(
                [
                    "--playlist",
                    "Mix",
                    "--review-file",
                    str(review_file),
                    "--no-playlist-from-backup",
                    "--no-cache",
                ]
            )
            with mock.patch.object(lib.playlists, "find_album_upgrades", side_effect=_interrupt_scan):
                rc = mod.run_batch(args, live_lib=lib, clock=lambda: 2000.0)

            self.assertEqual(rc, 130)
            self.assertTrue(review_file.is_file())
            pl_id, props, meta = PlaylistsManager.load_upgrade_review(review_file)
            self.assertEqual(pl_id, "pl1")
            self.assertEqual(len(props), 1)
            self.assertEqual(meta["last_scanned_position"], 0)
            self.assertFalse(meta["scan_complete"])
            # Ensure no leftover .tmp files exist
            self.assertEqual([p.name for p in Path(tmp).iterdir() if p.suffix == ".tmp"], [])


if __name__ == "__main__":
    unittest.main()
