"""Regression tests for api-status --bucket support of 'library' and 'catalog' budget buckets."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from spotify_library import SpotifyLibrary
from spotify_library.budget import DailyBudgetLedger
from spotify_library.cli import CLIContext, cli
from tests.fake_spotipy import FakeSpotipy


class TestApiStatusBudgetBuckets(unittest.TestCase):
    def test_cli_api_status_accepts_library_and_catalog_buckets(self) -> None:
        sp = FakeSpotipy()
        lib = SpotifyLibrary(sp)
        runner = CliRunner()
        ctx = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=True,
            offline=False,
            library=lib,
        )

        res = runner.invoke(
            cli,
            ["--online", "--json", "api-status", "--bucket", "library", "--bucket", "catalog"],
            obj=ctx,
            catch_exceptions=False,
        )
        self.assertEqual(res.exit_code, 0, res.output)
        payload = json.loads(res.output)
        self.assertEqual([row["bucket"] for row in payload], ["library", "catalog"])
        self.assertEqual(payload[0]["endpoint"], "GET /me/tracks")
        self.assertEqual(payload[0]["status"], "ok")
        self.assertTrue(payload[1]["endpoint"].startswith("GET /artists/"))
        self.assertEqual(payload[1]["status"], "ok")

    def test_api_status_library_and_catalog_clear_persisted_429_lockouts(self) -> None:
        sp = FakeSpotipy()
        now = 1_700_000_000.0
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyBudgetLedger(Path(tmp) / "budget.sqlite", clock=lambda: now)
            try:
                ledger.record_call(
                    "current_user_saved_tracks",
                    bucket="library",
                    http_status=429,
                    retry_after=3600,
                    reason="rate_limited",
                )
                ledger.record_call(
                    "artist",
                    bucket="catalog",
                    http_status=429,
                    retry_after=3600,
                    reason="rate_limited",
                )
                self.assertIsNotNone(ledger.get_lockout("library", now=now))
                self.assertIsNotNone(ledger.get_lockout("catalog", now=now))

                lib = SpotifyLibrary(sp, daily_budget=ledger)
                results = lib.api_status(buckets=["library", "catalog"])
                self.assertEqual([r["status"] for r in results], ["ok", "ok"])
                self.assertEqual(results[0]["daily_limit"], ledger.get_limit("library"))
                self.assertEqual(results[1]["daily_limit"], ledger.get_limit("catalog"))
                self.assertIsNone(ledger.get_lockout("library", now=now))
                self.assertIsNone(ledger.get_lockout("catalog", now=now))
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
