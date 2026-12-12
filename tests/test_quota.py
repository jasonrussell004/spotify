"""Tests for rolling-window API call quota tracking, printing, 429 handling, and CLI options."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from spotify_library import QuotaTracker, SpotifyLibrary
from spotify_library.cli import CLIContext, cli
from tests.fake_spotipy import FakeSpotipy, make_track


class _Fake429Error(Exception):
    def __init__(self, retry_after: int) -> None:
        super().__init__("Too Many Requests")
        self.http_status = 429
        self.headers = {"Retry-After": str(retry_after)}


class TestQuotaTracking(unittest.TestCase):
    def test_rolling_window_and_session_quota(self) -> None:
        now = [100.0]
        lines: list[str] = []
        tracker = QuotaTracker(
            window_limit=10,
            window_seconds=30.0,
            session_limit=25,
            print_each_call=True,
            log_fn=lines.append,
            clock=lambda: now[0],
        )

        # Make 8 calls at t=100 (80% utilization -> warning marker)
        for i in range(8):
            status = tracker.record_call(f"ep_{i}")
        self.assertEqual(status.window_calls, 8)
        self.assertEqual(status.remaining_in_window, 2)
        self.assertEqual(status.session_calls, 8)
        self.assertEqual(status.remaining_in_session, 17)
        self.assertIn("[API! 8/10 in 30s | 2 left (80%)]", lines[-1])
        self.assertIn("session 8/25 (17 left)", lines[-1])

        # Advance past the 30s rolling window -> window resets, session total keeps growing
        now[0] = 135.0
        next_status = tracker.record_call("after_window")
        self.assertEqual(next_status.window_calls, 1)
        self.assertEqual(next_status.remaining_in_window, 9)
        self.assertEqual(next_status.session_calls, 9)

    def test_live_library_prints_quota_after_each_api_call(self) -> None:
        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        lines: list[str] = []
        tracker = QuotaTracker(
            window_limit=50,
            window_seconds=30.0,
            print_each_call=True,
            log_fn=lines.append,
        )
        lib = SpotifyLibrary(sp, quota_tracker=tracker)

        lib.tracks.add(["t1"])
        lib.tracks.list()

        self.assertEqual(lib.quota.session_calls, 2)
        self.assertEqual(len(lines), 2)
        self.assertIn("1/50 in 30s | 49 left", lines[0])
        self.assertIn("current_user_saved_tracks_add", lines[0])
        self.assertIn("2/50 in 30s | 48 left", lines[1])
        self.assertIn("current_user_saved_tracks", lines[1])

    def test_offline_mode_records_zero_api_calls(self) -> None:
        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        live = SpotifyLibrary(sp)
        live.tracks.add(["t1"])

        with tempfile.TemporaryDirectory() as tmp:
            snap = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(snap)
            offline.summary()
            offline.tracks.list()
            offline.tracks.remove(["t1"])
            self.assertEqual(offline.quota.session_calls, 0)

    def test_429_rate_limit_captures_retry_after(self) -> None:
        sp = FakeSpotipy()

        def failing_saved_tracks(**kwargs):
            raise _Fake429Error(retry_after=7)

        sp.current_user_saved_tracks = failing_saved_tracks  # type: ignore[assignment]
        lines: list[str] = []
        tracker = QuotaTracker(
            print_each_call=True,
            max_rate_limit_retries=0,
            log_fn=lines.append,
        )
        lib = SpotifyLibrary(sp, quota_tracker=tracker)

        with self.assertRaises(_Fake429Error):
            lib.tracks.list()

        self.assertEqual(lib.quota.rate_limit_hits, 1)
        self.assertEqual(lib.quota.last_retry_after, 7)
        self.assertIn("429 RATE LIMITED", lines[-1])
        self.assertIn("Retry-After: 7s", lines[-1])

    def test_cli_quota_flags_and_clean_json(self) -> None:
        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        lines: list[str] = []
        tracker = QuotaTracker(print_each_call=False, log_fn=lines.append)
        lib = SpotifyLibrary(sp, quota_tracker=tracker)
        lib.tracks.add(["t1"])
        lines.clear()

        runner = CliRunner()
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=lib,
        )
        res = runner.invoke(
            cli,
            ["--show-quota", "--quota-limit", "40", "--session-quota", "100", "tracks", "list"],
            obj=ctx_obj,
            catch_exceptions=False,
        )
        self.assertEqual(res.exit_code, 0)
        self.assertTrue(any("/40 in 30s" in line and "session " in line for line in lines))

        # --no-quota suppresses output
        lines.clear()
        res_quiet = runner.invoke(
            cli,
            ["--no-quota", "tracks", "list"],
            obj=ctx_obj,
            catch_exceptions=False,
        )
        self.assertEqual(res_quiet.exit_code, 0)
        self.assertEqual(lines, [])

        # --json disables quota printing by default and produces pure JSON
        lines.clear()
        res_json = runner.invoke(
            cli,
            ["--json", "tracks", "list"],
            obj=ctx_obj,
            catch_exceptions=False,
        )
        self.assertEqual(res_json.exit_code, 0)
        self.assertEqual(lines, [])
        self.assertEqual(len(json.loads(res_json.output)), 1)

    def test_proactive_sliding_window_and_min_interval_throttling(self) -> None:
        now = [1000.0]
        sleeps: list[float] = []
        lines: list[str] = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        tracker = QuotaTracker(
            window_limit=2,
            window_seconds=30.0,
            print_each_call=True,
            throttle=True,
            min_interval_seconds=0.25,
            log_fn=lines.append,
            clock=lambda: now[0],
            sleeper=fake_sleep,
        )
        sp = FakeSpotipy()
        lib = SpotifyLibrary(sp, quota_tracker=tracker)

        # Call 1 at t=1000.0 -> no wait
        lib.tracks.list()
        self.assertEqual(sleeps, [])

        # Call 2 immediately at t=1000.0 -> min_interval spacing sleeps 0.25s
        lib.tracks.list()
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 0.25, places=3)

        # Call 3 immediately at t=1000.25 -> hits 2/2 sliding-window gate!
        # Must wait until Call 1 (t=1000.0) ages out of 30s window (~29.8s)
        lib.tracks.list()
        self.assertEqual(len(sleeps), 2)
        self.assertGreater(sleeps[1], 29.0)
        self.assertEqual(tracker.throttle_events, 1)
        self.assertTrue(any("[API throttle]" in line for line in lines))

        # With throttle=False, no sleeping occurs even when over window_limit
        tracker.throttle = False
        before_sleeps = len(sleeps)
        lib.tracks.list()
        lib.tracks.list()
        self.assertEqual(len(sleeps), before_sleeps)

    def test_429_cooldown_waits_before_next_call(self) -> None:
        now = [500.0]
        sleeps: list[float] = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now[0] += seconds

        tracker = QuotaTracker(
            window_limit=100,
            window_seconds=30.0,
            throttle=True,
            clock=lambda: now[0],
            sleeper=fake_sleep,
        )
        tracker.record_call("search", retry_after=6, rate_limited=True)
        waited = tracker.wait_if_needed("search")
        self.assertAlmostEqual(waited, 6.0, places=3)
        self.assertEqual(sleeps, [6.0])

    def test_long_429_retry_after_fails_fast_with_rate_limit_error(self) -> None:
        from spotify_library import RateLimitError

        sp = FakeSpotipy()
        sleeps: list[float] = []

        def failing_search(**kwargs):
            raise _Fake429Error(retry_after=86155)

        sp.search = failing_search  # type: ignore[assignment]
        tracker = QuotaTracker(
            max_retry_after_seconds=60.0,
            sleeper=sleeps.append,
        )
        lib = SpotifyLibrary(sp, quota_tracker=tracker)

        with self.assertRaises(RateLimitError) as ctx:
            lib.search.tracks("Brat")

        self.assertEqual(ctx.exception.retry_after, 86155)
        self.assertIn("23h 55m", str(ctx.exception))
        # Must NEVER sleep for 24 hours!
        self.assertEqual(sleeps, [])

        # Subsequent call to same endpoint while long cooldown is active also fails fast
        with self.assertRaises(RateLimitError):
            lib.search.tracks("Brat")
        self.assertEqual(sleeps, [])

    def test_quota_exceeded_reason_fails_fast_and_isolates_endpoint_bucket(self) -> None:
        from spotify_library import RateLimitError

        class _FakeQuota429(Exception):
            http_status = 429
            headers = {"Retry-After": "10"}
            reason = "QUOTA_EXCEEDED"

        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        sleeps: list[float] = []
        lines: list[str] = []

        def quota_exceeded_artist_albums(*args, **kwargs):
            raise _FakeQuota429("Too many requests")

        sp.artist_albums = quota_exceeded_artist_albums  # type: ignore[assignment]
        tracker = QuotaTracker(
            print_each_call=True,
            max_retry_after_seconds=60.0,
            sleeper=sleeps.append,
            log_fn=lines.append,
        )
        lib = SpotifyLibrary(sp, quota_tracker=tracker)

        # Even though Retry-After is only 10s, reason="QUOTA_EXCEEDED" must fail fast with ZERO retries!
        with self.assertRaises(RateLimitError) as ctx:
            lib.sp.artist_albums("art_1")
        self.assertTrue(ctx.exception.is_quota_exceeded)
        self.assertEqual(sleeps, [])
        self.assertTrue(any("429 QUOTA_EXCEEDED" in line for line in lines))

        # Another endpoint in a separate bucket (search) still works!
        results = lib.search.tracks("Song 1")
        self.assertEqual(len(results), 1)

    def test_burst_429_without_quota_reason_waits_and_retries(self) -> None:
        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        original = sp.search
        attempts = [0]
        sleeps: list[float] = []

        def burst_once(**kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise _Fake429Error(retry_after=3)
            return original(**kwargs)

        sp.search = burst_once  # type: ignore[assignment]
        tracker = QuotaTracker(
            throttle=True,
            max_rate_limit_retries=3,
            sleeper=sleeps.append,
        )
        lib = SpotifyLibrary(sp, quota_tracker=tracker)
        results = lib.search.tracks("Song 1")
        self.assertEqual(len(results), 1)
        self.assertEqual(attempts[0], 2)
        self.assertEqual(sleeps, [3.0])

    def test_transient_502_retries_cleanly(self) -> None:
        class _Fake502Error(Exception):
            http_status = 502

        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        original = sp.current_user_saved_tracks
        attempts = [0]

        def flaky_saved_tracks(**kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise _Fake502Error("Bad Gateway")
            return original(**kwargs)

        sp.current_user_saved_tracks = flaky_saved_tracks  # type: ignore[assignment]
        sleeps: list[float] = []
        tracker = QuotaTracker(sleeper=sleeps.append)
        lib = SpotifyLibrary(sp, quota_tracker=tracker)
        lib.tracks.add(["t1"])
        result = lib.tracks.list()
        self.assertEqual(len(result), 1)
        self.assertEqual(attempts[0], 2)
        self.assertEqual(sleeps, [0.5])


if __name__ == "__main__":
    unittest.main()
