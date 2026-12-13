"""Tests for the persistent rolling 24-hour per-bucket Spotify API budget ledger."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from click.testing import CliRunner

from spotify_library import (
    DailyBudgetExceededError,
    DailyBudgetLedger,
    RateLimitError,
    SpotifyLibrary,
    classify_endpoint_bucket,
)
from spotify_library.cli import cli
from tests.fake_spotipy import FakeSpotipy, make_track


class TestDailyBudgetLedger(unittest.TestCase):
    def test_endpoint_classification(self) -> None:
        cases = {
            "search": "search",
            "GET search": "search",
            "GET https://api.spotify.com/v1/search?q=foo&offset=10": "search",
            "current_user_playlists": "playlists",
            "GET me/playlists": "playlists",
            "POST me/playlists": "playlists",
            "playlist": "playlists",
            "playlist_items": "playlist_items",
            "playlist_add_items": "playlist_items",
            "GET playlists/abc123/items": "playlist_items",
            "DELETE playlists/abc123/items": "playlist_items",
            "GET https://api.spotify.com/v1/playlists/abc123/items?offset=100": "playlist_items",
            "artist_albums": "artist_albums",
            "GET artists/2BQWHuvxG4kMYnfghdaCIy/albums": "artist_albums",
            "album_tracks": "album_tracks",
            "GET albums/alb1/tracks": "album_tracks",
            "current_user_saved_tracks": "library",
            "PUT me/library": "library",
            "GET me/library/contains": "library",
            "current_user_followed_artists": "library",
            "current_user": "profile",
            "GET me": "profile",
            "track": "catalog",
            "GET albums/alb1": "catalog",
            "unknown_method": "other",
        }
        for ep, expected in cases.items():
            self.assertEqual(classify_endpoint_bucket(ep), expected, f"endpoint={ep!r}")

    def test_cross_process_24h_bucket_and_total_limits_and_expiry(self) -> None:
        now = [1_700_000_000.0]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "budget.sqlite"

            # Process 1 uses 2 search calls (limit 2)
            sp1 = FakeSpotipy()
            t1 = make_track("t1", "Song One", "Artist A")
            sp1.catalog_tracks["t1"] = t1
            ledger1 = DailyBudgetLedger(
                db_path,
                bucket_limits={"search": 2, "profile": 5},
                total_limit=3,
                clock=lambda: now[0],
            )
            lib1 = SpotifyLibrary(sp1, daily_budget=ledger1)
            lib1.search.tracks("Song One")
            now[0] += 10.0
            lib1.search.tracks("Song One")
            ledger1.close()

            # Process 2 opens the SAME SQLite DB -> 3rd search call is blocked with 0 live calls
            sp2 = FakeSpotipy()
            search_calls = 0

            def counting_search(*args: Any, **kwargs: Any) -> dict[str, Any]:
                nonlocal search_calls
                search_calls += 1
                return {"tracks": {"items": []}}

            sp2.search = counting_search  # type: ignore[method-assign]
            ledger2 = DailyBudgetLedger(
                db_path,
                bucket_limits={"search": 2, "profile": 5},
                total_limit=3,
                clock=lambda: now[0],
            )
            lib2 = SpotifyLibrary(sp2, daily_budget=ledger2)
            with self.assertRaises(DailyBudgetExceededError) as ctx:
                lib2.search.tracks("Blocked")
            self.assertEqual(search_calls, 0)
            self.assertEqual(ctx.exception.bucket, "search")
            self.assertEqual(ctx.exception.used, 2)
            self.assertEqual(ctx.exception.limit, 2)
            self.assertGreater(ctx.exception.retry_after or 0, 86_000)

            # Another bucket (profile) still works up to total_limit=3
            _ = lib2.me
            # Now total is 3/3 -> even profile is blocked by global 24h ceiling!
            with self.assertRaises(DailyBudgetExceededError) as total_ctx:
                lib2.refresh_profile()
            self.assertEqual(total_ctx.exception.bucket, "total")
            self.assertEqual(total_ctx.exception.used, 3)
            self.assertEqual(total_ctx.exception.limit, 3)

            # Advance clock past 24h from first call -> 1 slot opens for search & total!
            now[0] = 1_700_000_000.0 + 86401.0
            lib2.search.tracks("Now Open")
            self.assertEqual(search_calls, 1)
            ledger2.close()

    def test_persisted_429_lockout_blocks_other_processes_and_api_status_clears_on_ok(self) -> None:
        now = [1_700_000_000.0]

        class Quota429(Exception):
            http_status = 429
            headers = {"Retry-After": "7200"}
            reason = "QUOTA_EXCEEDED"

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "budget.sqlite"

            # Process 1 hits a real 429 QUOTA_EXCEEDED on playlists
            sp1 = FakeSpotipy()

            def failing_playlists(**kwargs: Any) -> dict[str, Any]:
                raise Quota429("Quota exceeded")

            sp1.current_user_playlists = failing_playlists  # type: ignore[method-assign]
            ledger1 = DailyBudgetLedger(db_path, clock=lambda: now[0])
            lib1 = SpotifyLibrary(sp1, daily_budget=ledger1)
            with self.assertRaises(RateLimitError):
                lib1.playlists.list()
            ledger1.close()

            # Process 2 tries playlists -> blocked locally with 0 live calls
            sp2 = FakeSpotipy()
            live_playlist_calls = 0
            orig_playlists = sp2.current_user_playlists

            def counting_playlists(**kwargs: Any) -> dict[str, Any]:
                nonlocal live_playlist_calls
                live_playlist_calls += 1
                return orig_playlists(**kwargs)

            sp2.current_user_playlists = counting_playlists  # type: ignore[method-assign]
            ledger2 = DailyBudgetLedger(db_path, clock=lambda: now[0])
            lib2 = SpotifyLibrary(sp2, daily_budget=ledger2)
            with self.assertRaises(RateLimitError) as lock_ctx:
                lib2.playlists.list()
            self.assertEqual(live_playlist_calls, 0)
            self.assertIn("Persisted 429 lockout", str(lock_ctx.exception))

            # Meanwhile api_status() CAN still probe playlists live (bypassing local block)
            # and because Spotify returns 200 OK now, the persisted lockout clears automatically!
            probe = lib2.api_status(buckets=["playlists"])
            self.assertEqual(live_playlist_calls, 1)
            self.assertEqual(probe[0]["status"], "ok")
            self.assertIsNotNone(probe[0]["daily_used"])
            self.assertIsNone(ledger2.get_lockout("playlists"))

            # Subsequent normal playlists.list() now succeeds!
            lib2.playlists.list()
            self.assertEqual(live_playlist_calls, 2)
            ledger2.close()

    def test_cli_budget_commands_work_offline_with_zero_api_calls(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "budget.sqlite"
            with DailyBudgetLedger(db_path) as ledger:
                ledger.record_call("search", http_status=200)
                ledger.record_call("artist_albums", http_status=429, retry_after=3600, reason="QUOTA_EXCEEDED")

            # `spotify-lib --budget-db ... --json budget status`
            res = runner.invoke(cli, ["--budget-db", str(db_path), "--json", "budget", "status"])
            self.assertEqual(res.exit_code, 0, res.output)
            report = json.loads(res.output)
            by_bucket = {b["bucket"]: b for b in report["buckets"]}
            self.assertEqual(by_bucket["search"]["used"], 1)
            self.assertTrue(by_bucket["artist_albums"]["locked"])

            # `budget set search 1200` persists custom ceiling
            res_set = runner.invoke(
                cli, ["--budget-db", str(db_path), "--json", "budget", "set", "search", "1200"]
            )
            self.assertEqual(res_set.exit_code, 0, res_set.output)
            self.assertEqual(json.loads(res_set.output)["limit"], 1200)

            # `budget reset --lockouts-only` clears lockout without wiping call counts
            res_reset = runner.invoke(
                cli, ["--budget-db", str(db_path), "--json", "budget", "reset", "--lockouts-only"]
            )
            self.assertEqual(res_reset.exit_code, 0, res_reset.output)
            reset_payload = json.loads(res_reset.output)
            self.assertEqual(reset_payload["cleared_lockouts"], 1)
            self.assertEqual(reset_payload["cleared_calls"], 0)

            res_after = runner.invoke(cli, ["--budget-db", str(db_path), "--json", "budget"])
            self.assertEqual(res_after.exit_code, 0, res_after.output)
            after_by_bucket = {b["bucket"]: b for b in json.loads(res_after.output)["buckets"]}
            self.assertEqual(after_by_bucket["search"]["used"], 1)
            self.assertEqual(after_by_bucket["search"]["limit"], 1200)
            self.assertFalse(after_by_bucket["artist_albums"]["locked"])

    def test_batch_runner_stops_cleanly_on_daily_budget_without_429_cooldown(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "upgrade_playlist_batch.py"
        spec = importlib.util.spec_from_file_location("upgrade_playlist_batch_daily", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sp = FakeSpotipy()
        s1 = make_track("s1", "One", "Art A", "One Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC1")
        a1 = make_track("a1", "One", "Art A", "One Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC1")
        s2 = make_track("s2", "Two", "Art B", "Two Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC2")
        a2 = make_track("a2", "Two", "Art B", "Two Album", 200_000, album_type="album", album_total_tracks=14, isrc="ISRC2")
        for t in (s1, a1, s2, a2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Huge Mix", tracks=[s1, s2])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            backup_path = tmp_dir / "library.json"
            review_path = tmp_dir / "review.json"
            cache_path = tmp_dir / "cache.sqlite"
            db_path = tmp_dir / "budget.sqlite"
            SpotifyLibrary(sp).backup.export_json(backup_path)
            backup_lib = SpotifyLibrary.from_backup(backup_path)

            # Only 1 search call allowed in 24h -> track 0 scans & succeeds, track 1 hits local daily ceiling!
            ledger = DailyBudgetLedger(db_path, bucket_limits={"search": 1}, total_limit=100)
            live_lib = SpotifyLibrary(sp, daily_budget=ledger)
            parser = mod.build_parser()
            args = parser.parse_args(
                [
                    "--playlist", "Huge Mix",
                    "--review-file", str(review_path),
                    "--cache-file", str(cache_path),
                    "--max-api-calls", "10",
                    "--no-check-artist-albums",
                ]
            )
            rc = mod.run_batch(args, live_lib=live_lib, backup_lib=backup_lib)
            ledger.close()

            # Clean exit code 0, checkpoint saved, NO 429 cooldown file written!
            self.assertEqual(rc, 0)
            cooldown_path = review_path.with_suffix(review_path.suffix + ".cooldown.json")
            self.assertFalse(cooldown_path.exists())
            _, props, meta = live_lib.playlists.load_upgrade_review(review_path)
            self.assertFalse(meta["scan_complete"])
            self.assertEqual(meta["last_scanned_position"], 0)
            self.assertEqual(len(props), 1)


if __name__ == "__main__":
    unittest.main()
