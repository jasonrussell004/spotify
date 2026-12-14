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
            "playlist_items": "playlists",
            "playlist_add_items": "playlists",
            "GET playlists/abc123/items": "playlists",
            "DELETE playlists/abc123/items": "playlists",
            "GET https://api.spotify.com/v1/playlists/abc123/items?offset=100": "playlists",
            "artist_albums": "artist_albums",
            "GET artists/2BQWHuvxG4kMYnfghdaCIy/albums": "artist_albums",
            "album_tracks": "catalog",
            "GET albums/alb1/tracks": "catalog",
            "current_user_saved_tracks": "library",
            "PUT me/library": "library",
            "GET me/library/contains": "library",
            "current_user_followed_artists": "library",
            "current_user": "library",
            "GET me": "library",
            "track": "catalog",
            "GET albums/alb1": "catalog",
            "unknown_method": "other",
        }
        for ep, expected in cases.items():
            self.assertEqual(classify_endpoint_bucket(ep), expected, f"endpoint={ep!r}")

    def test_legacy_split_buckets_migrate_into_shared_spotify_buckets(self) -> None:
        import sqlite3
        import time

        now = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.sqlite"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE api_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    bucket TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    http_status INTEGER NOT NULL
                );
                CREATE TABLE bucket_lockouts (
                    bucket TEXT PRIMARY KEY,
                    locked_until REAL NOT NULL,
                    reason TEXT NOT NULL,
                    recorded_at REAL NOT NULL
                );
                CREATE TABLE bucket_limits (
                    bucket TEXT PRIMARY KEY,
                    daily_limit INTEGER NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT INTO api_calls (ts, bucket, endpoint, http_status) VALUES (?, 'playlists', 'current_user_playlists', 200)",
                (now,),
            )
            conn.execute(
                "INSERT INTO api_calls (ts, bucket, endpoint, http_status) VALUES (?, 'playlist_items', 'GET playlists/p1/items', 200)",
                (now,),
            )
            conn.execute(
                "INSERT INTO api_calls (ts, bucket, endpoint, http_status) VALUES (?, 'profile', 'current_user', 200)",
                (now,),
            )
            conn.execute(
                "INSERT INTO api_calls (ts, bucket, endpoint, http_status) VALUES (?, 'album_tracks', 'album_tracks', 200)",
                (now,),
            )
            conn.execute(
                "INSERT INTO bucket_lockouts (bucket, locked_until, reason, recorded_at) VALUES ('playlist_items', ?, 'QUOTA_EXCEEDED', ?)",
                (now + 3600, now),
            )
            conn.commit()
            conn.close()

            with DailyBudgetLedger(db_path) as ledger:
                self.assertEqual(ledger.bucket_summary("playlists")["used"], 2)
                self.assertEqual(ledger.bucket_summary("playlist_items")["used"], 2)
                self.assertTrue(ledger.bucket_summary("playlists")["locked"])
                self.assertEqual(ledger.bucket_summary("library")["used"], 1)
                self.assertEqual(ledger.bucket_summary("profile")["used"], 1)
                self.assertEqual(ledger.bucket_summary("catalog")["used"], 1)
                self.assertEqual(ledger.bucket_summary("album_tracks")["used"], 1)
                # Verified empirical defaults
                self.assertEqual(ledger.get_limit("artist_albums"), 95)
                self.assertEqual(ledger.get_limit("catalog"), 580)
                self.assertEqual(ledger.get_limit("album_tracks"), 580)
                self.assertEqual(ledger.get_limit("search"), 680)
                self.assertEqual(ledger.get_limit("playlists"), 780)
                self.assertEqual(ledger.get_limit("library"), 780)
                self.assertEqual(ledger.get_limit("total"), 0)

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

    def test_calibrate_api_buckets_handles_burst_429_daily_429_and_applies_recommended(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "calibrate_api_buckets.py"
        spec = importlib.util.spec_from_file_location("calibrate_api_buckets", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        class Burst429(Exception):
            http_status = 429
            headers = {"Retry-After": "2"}
            reason = None

        class DailyQuota429(Exception):
            http_status = 429
            headers = {"Retry-After": "86400"}
            reason = "QUOTA_EXCEEDED"

        sp = FakeSpotipy()
        orig_playlists = sp.current_user_playlists
        pl_calls = 0

        def fake_playlists(limit: int = 50, offset: int = 0) -> dict[str, Any]:
            nonlocal pl_calls
            pl_calls += 1
            if pl_calls == 4:
                raise Burst429("Burst limit")
            if pl_calls == 10:
                raise DailyQuota429("Daily quota exhausted")
            return orig_playlists(limit=limit, offset=offset)

        sp.current_user_playlists = fake_playlists  # type: ignore[method-assign]

        sleeps: list[float] = []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "budget.sqlite"
            report_path = tmp_dir / "cal.json"

            # Seed 2 prior calls in the last 24h for playlists
            ledger = DailyBudgetLedger(db_path)
            ledger.record_call("current_user_playlists", http_status=200)
            ledger.record_call("current_user_playlists", http_status=200)
            live_lib = SpotifyLibrary(sp, daily_budget=ledger)

            parser = mod.build_parser()
            # 1. Dry-run makes 0 API calls
            dry_args = parser.parse_args(
                ["--dry-run", "--bucket", "playlists", "--budget-db", str(db_path)]
            )
            self.assertEqual(mod.run_calibration(dry_args, sleeper=sleeps.append), 0)
            self.assertEqual(pl_calls, 0)

            # 2. Live calibration: playlists hits 1 burst 429 (recovered) then daily 429 on call #10 (8 OK calls);
            #    profile hits --max-calls 5 cleanly without 429.
            args = parser.parse_args(
                [
                    "--bucket", "playlists",
                    "--bucket", "profile",
                    "--interval", "0.5",
                    "--max-calls", "50",
                    "--safety-factor", "0.80",
                    "--output", str(report_path),
                    "--apply-recommended",
                    "--yes",
                ]
            )
            # Limit profile via a second run with max-calls=5; test playlists first
            args_pl = parser.parse_args(
                [
                    "--bucket", "playlists",
                    "--interval", "0.5",
                    "--max-calls", "50",
                    "--safety-factor", "0.80",
                    "--output", str(report_path),
                    "--apply-recommended",
                    "--yes",
                ]
            )
            self.assertEqual(
                mod.run_calibration(args_pl, live_lib=live_lib, sleeper=sleeps.append), 0
            )
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            r = report["results"][0]
            self.assertEqual(r["bucket"], "playlists")
            self.assertEqual(r["status"], "quota_hit")
            self.assertEqual(r["prior_24h_used"], 2)
            self.assertEqual(r["calls_ok_this_run"], 8)  # 10 attempts - 1 burst - 1 daily 429 = 8 OK
            self.assertEqual(r["estimated_24h_limit"], 10)  # 2 prior + 8 OK
            self.assertEqual(r["recommended_safe_limit"], 8)  # 80% of 10
            self.assertEqual(r["burst_429s_seen"], 1)
            self.assertEqual(r["retry_after_seconds"], 86400)
            # Lockout persisted in ledger + recommended 80% limit applied!
            self.assertIsNotNone(ledger.get_lockout("playlists"))
            self.assertEqual(ledger.get_limit("playlists"), 8)

            # Cap-reached test on profile
            args_prof = parser.parse_args(
                [
                    "--bucket", "profile",
                    "--interval", "0.0",
                    "--max-calls", "5",
                    "--output", str(report_path),
                    "--yes",
                ]
            )
            self.assertEqual(
                mod.run_calibration(args_prof, live_lib=live_lib, sleeper=sleeps.append), 0
            )
            prof_r = json.loads(report_path.read_text(encoding="utf-8"))["results"][0]
            self.assertEqual(prof_r["status"], "cap_reached")
            self.assertEqual(prof_r["calls_ok_this_run"], 5)

            # Catalog probes: track, album, artist all record under ledger bucket 'catalog'
            t_cat = make_track("t_cat", "Bruises", "Fox Stevenson", "Enemy Brain Entertainment Suite")
            sp.catalog_tracks["t_cat"] = t_cat
            sp.catalog_albums[mod.DEFAULT_ALBUM_ID] = {
                "id": mod.DEFAULT_ALBUM_ID,
                "name": "Enemy Brain Entertainment Suite",
                "artists": [{"id": SpotifyLibrary.DEFAULT_STATUS_ARTIST_ID, "name": "Fox Stevenson"}],
                "total_tracks": 13,
            }
            sp.catalog_artists[SpotifyLibrary.DEFAULT_STATUS_ARTIST_ID] = {
                "id": SpotifyLibrary.DEFAULT_STATUS_ARTIST_ID,
                "name": "Fox Stevenson",
            }
            args_cat = parser.parse_args(
                [
                    "--bucket", "track",
                    "--bucket", "album",
                    "--bucket", "artist",
                    "--track-id", "t_cat",
                    "--interval", "0.0",
                    "--max-calls", "2",
                    "--output", str(report_path),
                    "--yes",
                ]
            )
            self.assertEqual(
                mod.run_calibration(args_cat, live_lib=live_lib, sleeper=sleeps.append), 0
            )
            cat_results = json.loads(report_path.read_text(encoding="utf-8"))["results"]
            self.assertEqual([c["bucket"] for c in cat_results], ["track", "album", "artist"])
            self.assertTrue(all(c["ledger_bucket"] == "catalog" for c in cat_results))
            self.assertEqual(ledger.bucket_summary("catalog")["used"], 6)

            # Already-locked bucket (429 on call #1) reports already_locked and skips recommendation!
            def always_locked_artist(artist_id: str) -> dict[str, Any]:
                raise DailyQuota429("Already locked")

            sp.artist = always_locked_artist  # type: ignore[method-assign]
            args_locked = parser.parse_args(
                [
                    "--bucket", "artist",
                    "--interval", "0.0",
                    "--output", str(report_path),
                    "--apply-recommended",
                    "--yes",
                ]
            )
            self.assertEqual(
                mod.run_calibration(args_locked, live_lib=live_lib, sleeper=sleeps.append), 0
            )
            locked_r = json.loads(report_path.read_text(encoding="utf-8"))["results"][0]
            self.assertEqual(locked_r["status"], "already_locked")
            self.assertIsNone(locked_r["recommended_safe_limit"])
            # Catalog limit must NOT have been overwritten with 1!
            self.assertEqual(ledger.get_limit("catalog"), 580)
            ledger.close()

    def test_batch_runner_min_hours_between_runs_anchors_to_actual_run_time(self) -> None:
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "upgrade_playlist_batch.py"
        spec = importlib.util.spec_from_file_location("upgrade_playlist_batch_spacing", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sp = FakeSpotipy()
        tracks = []
        for i in range(3):
            s = make_track(f"s{i}", f"Song {i}", f"Art {i}", f"Single {i}", 200_000, album_type="single", album_total_tracks=1, isrc=f"ISRC_{i}")
            a = make_track(f"a{i}", f"Song {i}", f"Art {i}", f"Album {i}", 200_000, album_type="album", album_total_tracks=12, isrc=f"ISRC_{i}")
            sp.catalog_tracks[s["id"]] = s
            sp.catalog_tracks[a["id"]] = a
            tracks.append(s)
        sp.seed_playlist("pl1", "MASTER 1", tracks=tracks)

        now = [1_700_000_000.0]  # Day 1 00:00
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            backup_path = tmp_dir / "library.json"
            review_path = tmp_dir / "master1.json"
            cache_path = tmp_dir / "cache.sqlite"
            SpotifyLibrary(sp).backup.export_json(backup_path)
            backup_lib = SpotifyLibrary.from_backup(backup_path)
            live_lib = SpotifyLibrary(sp)

            parser = mod.build_parser()
            args = parser.parse_args(
                [
                    "--playlist", "MASTER 1",
                    "--review-file", str(review_path),
                    "--cache-file", str(cache_path),
                    "--max-api-calls", "1",
                    "--min-hours-between-runs", "25",
                    "--no-check-artist-albums",
                ]
            )

            # Day 1 00:00 -> runs track 0 (1 API call)
            self.assertEqual(mod.run_batch(args, live_lib=live_lib, backup_lib=backup_lib, clock=lambda: now[0]), 0)
            self.assertEqual(live_lib.quota.session_calls, 1)

            # Day 2 00:00 (+24h < 25h) -> skipped with 0 API calls
            now[0] += 24 * 3600
            self.assertEqual(mod.run_batch(args, live_lib=live_lib, backup_lib=backup_lib, clock=lambda: now[0]), 0)
            self.assertEqual(live_lib.quota.session_calls, 1)

            # Day 2 18:00 (+42h >= 25h; PC woke up at 6pm!) -> runs track 1 (API call #2)
            now[0] += 18 * 3600
            self.assertEqual(mod.run_batch(args, live_lib=live_lib, backup_lib=backup_lib, clock=lambda: now[0]), 0)
            self.assertEqual(live_lib.quota.session_calls, 2)

            # Day 3 18:00 (+24h since Day 2 6pm < 25h) -> skipped with 0 API calls
            now[0] += 24 * 3600
            self.assertEqual(mod.run_batch(args, live_lib=live_lib, backup_lib=backup_lib, clock=lambda: now[0]), 0)
            self.assertEqual(live_lib.quota.session_calls, 2)

            # Day 3 19:00 (+25h since Day 2 6pm) -> runs track 2 (API call #3) and completes!
            now[0] += 1 * 3600
            self.assertEqual(mod.run_batch(args, live_lib=live_lib, backup_lib=backup_lib, clock=lambda: now[0]), 0)
            self.assertEqual(live_lib.quota.session_calls, 3)
            _, _, meta = live_lib.playlists.load_upgrade_review(review_path)
            self.assertTrue(meta["scan_complete"])


if __name__ == "__main__":
    unittest.main()
