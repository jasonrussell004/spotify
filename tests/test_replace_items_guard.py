"""Regression tests for replace_items() online truncation guard (budget check + recovery snapshot)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from spotify_library import SpotifyLibrary
from spotify_library.budget import DailyBudgetLedger
from spotify_library.exceptions import DailyBudgetExceededError, RateLimitError
from tests.fake_spotipy import FakeSpotipy, make_track


class TestReplaceItemsTruncationGuard(unittest.TestCase):
    def _seed_large_playlist(self, sp: FakeSpotipy, count: int = 250) -> list[str]:
        tracks = []
        for idx in range(count):
            tid = f"t{idx:04d}"
            t = make_track(tid, name=f"Track {idx:04d}", artist=f"Artist {idx % 10}")
            sp.catalog_tracks[tid] = t
            tracks.append(t)
        sp.seed_playlist("pl_big", "MASTER 1", tracks=tracks)
        return [t["uri"] for t in tracks]

    def test_replace_items_preflight_budget_blocks_before_first_put(self) -> None:
        sp = FakeSpotipy()
        uris = self._seed_large_playlist(sp, count=250)  # 3 batches: 100 + 100 + 50
        new_order = list(reversed(uris))

        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyBudgetLedger(
                Path(tmp) / "budget.sqlite",
                bucket_limits={"playlists": 2},  # < 3 batches required
            )
            try:
                lib = SpotifyLibrary(sp, daily_budget=ledger)
                with self.assertRaises(DailyBudgetExceededError):
                    lib.playlists.replace_items("pl_big", new_order, recovery_dir=tmp)

                # Playlist must NOT have been truncated to 100 tracks
                current_uris = [it["track"]["uri"] for it in sp.playlist_items_store["pl_big"]]
                self.assertEqual(current_uris, uris)
                # No recovery file should be left behind since pre-flight blocked before writing
                self.assertFalse((Path(tmp) / "replace_recovery_pl_big.json").exists())
            finally:
                ledger.close()

    def test_replace_items_writes_recovery_before_put_and_deletes_on_success(self) -> None:
        sp = FakeSpotipy()
        uris = self._seed_large_playlist(sp, count=250)
        new_order = list(reversed(uris))
        lib = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            recovery_file = Path(tmp) / "replace_recovery_pl_big.json"
            seen_snapshot_at_put: dict[str, Any] = {}
            real_replace = sp.playlist_replace_items

            def _spy_replace(playlist_id: str, items: list[str]) -> None:
                self.assertTrue(recovery_file.is_file())
                seen_snapshot_at_put.update(
                    json.loads(recovery_file.read_text(encoding="utf-8"))
                )
                return real_replace(playlist_id, items)

            with mock.patch.object(sp, "playlist_replace_items", side_effect=_spy_replace):
                res = lib.playlists.replace_items("pl_big", new_order, recovery_dir=tmp)

            self.assertEqual(res.batches, 3)
            self.assertEqual(seen_snapshot_at_put["playlist_id"], "pl_big")
            self.assertEqual(seen_snapshot_at_put["total_items"], 250)
            self.assertEqual(seen_snapshot_at_put["uris"], new_order)
            # Cleaned up automatically on full success
            self.assertFalse(recovery_file.exists())
            self.assertEqual(
                [it["track"]["uri"] for it in sp.playlist_items_store["pl_big"]],
                new_order,
            )

    def test_replace_items_preserves_recovery_snapshot_on_mid_batch_error(self) -> None:
        sp = FakeSpotipy()
        uris = self._seed_large_playlist(sp, count=250)
        new_order = list(reversed(uris))
        lib = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            recovery_file = Path(tmp) / "replace_recovery_pl_big.json"
            with mock.patch.object(
                sp,
                "playlist_add_items",
                side_effect=RateLimitError("429 on batch 2", retry_after=300),
            ):
                with self.assertRaises(RateLimitError):
                    lib.playlists.replace_items("pl_big", new_order, recovery_dir=tmp)

            # Live playlist was truncated to 100 by PUT, but full 250 URIs are preserved on disk!
            self.assertEqual(len(sp.playlist_items_store["pl_big"]), 100)
            self.assertTrue(recovery_file.is_file())
            snap = json.loads(recovery_file.read_text(encoding="utf-8"))
            self.assertEqual(snap["uris"], new_order)

    def test_replace_items_preserves_recovery_snapshot_on_keyboard_interrupt(self) -> None:
        sp = FakeSpotipy()
        uris = self._seed_large_playlist(sp, count=210)
        new_order = list(reversed(uris))
        lib = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"SPOTIFY_RECOVERY_DIR": tmp}):
                recovery_file = Path(tmp) / "replace_recovery_pl_big.json"
                with mock.patch.object(sp, "playlist_add_items", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        lib.playlists.replace_items("pl_big", new_order)

                self.assertTrue(recovery_file.is_file())
                snap = json.loads(recovery_file.read_text(encoding="utf-8"))
                self.assertEqual(snap["uris"], new_order)

    def test_sort_large_playlist_protected_by_replace_items_budget_guard(self) -> None:
        sp = FakeSpotipy()
        uris = self._seed_large_playlist(sp, count=150)  # 2 fetch pages + 2 replace batches

        with tempfile.TemporaryDirectory() as tmp:
            # 2 calls consumed by self.items() leaves 1 < 2 needed for replace_items()
            ledger = DailyBudgetLedger(
                Path(tmp) / "budget.sqlite",
                bucket_limits={"playlists": 3},
            )
            try:
                lib = SpotifyLibrary(sp, daily_budget=ledger)
                with mock.patch.dict(os.environ, {"SPOTIFY_RECOVERY_DIR": tmp}):
                    with self.assertRaises(DailyBudgetExceededError):
                        lib.playlists.sort("pl_big", sort_by="name", reverse=True)
                # Original 150-track playlist must remain intact (not truncated to 100)
                self.assertEqual(len(sp.playlist_items_store["pl_big"]), 150)
                self.assertEqual(
                    [it["track"]["uri"] for it in sp.playlist_items_store["pl_big"]],
                    uris,
                )
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
