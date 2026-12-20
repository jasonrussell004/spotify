"""Regression tests for CLI default UpgradeLookupCache, SQLite WAL fallback, and auth ImportError handling."""

from __future__ import annotations

import builtins
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from click.testing import CliRunner

from spotify_library import SpotifyLibrary
from spotify_library.auth import SpotifyAuthConfig, create_spotipy_client
from spotify_library.budget import DailyBudgetLedger
from spotify_library.cache import UpgradeLookupCache
from spotify_library.cli import CLIContext, cli
from spotify_library.exceptions import DependencyError
from tests.fake_spotipy import FakeSpotipy, make_track


class TestCliCacheSqliteAndAuth(unittest.TestCase):
    def test_cli_upgrade_albums_opens_default_cache_when_library_not_injected(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", name="Song", artist="Artist", album="Single")
        sp.catalog_tracks["t1"] = t1
        sp.seed_playlist("pl1", "Mix", tracks=[t1])
        lib = SpotifyLibrary(sp)

        created_cache_paths: list[Path | None] = []
        real_cache_cls = UpgradeLookupCache

        with tempfile.TemporaryDirectory() as tmp:
            default_db = Path(tmp) / "upgrade_cache.sqlite"

            def _tracking_cache(path=None, **kwargs):
                created_cache_paths.append(path)
                return real_cache_cls(default_db if path is None else path, **kwargs)

            runner = CliRunner()
            ctx = CLIContext(
                env_file=None,
                market=None,
                dry_run=True,
                read_only=False,
                as_json=True,
                offline=False,
                library=None,
            )

            def _fake_get_library(self_ctx: CLIContext) -> SpotifyLibrary:
                self_ctx.library = lib
                return lib

            with (
                mock.patch.object(CLIContext, "get_library", _fake_get_library),
                mock.patch("spotify_library.cli.UpgradeLookupCache", side_effect=_tracking_cache),
            ):
                res = runner.invoke(
                    cli,
                    ["--online", "--json", "playlists", "upgrade-albums", "Mix", "--no-prompt"],
                    obj=ctx,
                    catch_exceptions=False,
                )

            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(created_cache_paths, [None])
            self.assertTrue(default_db.exists())

    def test_cli_upgrade_albums_respects_no_cache_flag(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", name="Song", artist="Artist", album="Single")
        sp.catalog_tracks["t1"] = t1
        sp.seed_playlist("pl1", "Mix", tracks=[t1])
        lib = SpotifyLibrary(sp)

        runner = CliRunner()
        ctx = CLIContext(
            env_file=None,
            market=None,
            dry_run=True,
            read_only=False,
            as_json=True,
            offline=False,
            library=None,
        )

        with (
            mock.patch.object(CLIContext, "get_library", return_value=lib),
            mock.patch("spotify_library.cli.UpgradeLookupCache") as mock_cache,
        ):
            res = runner.invoke(
                cli,
                ["--online", "--json", "playlists", "upgrade-albums", "Mix", "--no-cache", "--no-prompt"],
                obj=ctx,
                catch_exceptions=False,
            )

        self.assertEqual(res.exit_code, 0, res.output)
        mock_cache.assert_not_called()

    def test_upgrade_lookup_cache_sets_busy_timeout_and_survives_wal_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "cache.sqlite"
            with UpgradeLookupCache(db_path) as cache:
                busy = cache._conn.execute("PRAGMA busy_timeout").fetchone()[0]
                self.assertEqual(busy, 5000)

            real_connect = sqlite3.connect

            class _NoWalConn:
                def __init__(self, inner: sqlite3.Connection) -> None:
                    self._inner = inner

                def execute(self, sql: str, *args, **kwargs):
                    if "journal_mode=WAL" in sql:
                        raise sqlite3.OperationalError("database is locked (WAL unsupported)")
                    return self._inner.execute(sql, *args, **kwargs)

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

                def __getattr__(self, name: str):
                    return getattr(self._inner, name)

            with mock.patch(
                "spotify_library.cache.sqlite3.connect",
                side_effect=lambda *a, **kw: _NoWalConn(real_connect(*a, **kw)),
            ):
                with UpgradeLookupCache(Path(tmp) / "nowal_cache.sqlite") as cache:
                    cache.set_search("k", [])
                    self.assertEqual(cache.get_search("k"), [])

    def test_daily_budget_ledger_survives_wal_failure(self) -> None:
        real_connect = sqlite3.connect

        class _NoWalConn:
            def __init__(self, inner: sqlite3.Connection) -> None:
                self._inner = inner

            def execute(self, sql: str, *args, **kwargs):
                if "journal_mode=WAL" in sql:
                    raise sqlite3.OperationalError("WAL unsupported")
                return self._inner.execute(sql, *args, **kwargs)

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, exc_type, exc, tb):
                return self._inner.__exit__(exc_type, exc, tb)

            def __getattr__(self, name: str):
                return getattr(self._inner, name)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "spotify_library.budget.sqlite3.connect",
                side_effect=lambda *a, **kw: _NoWalConn(real_connect(*a, **kw)),
            ):
                ledger = DailyBudgetLedger(Path(tmp) / "budget.sqlite")
                try:
                    ledger.record_call("search", bucket="search")
                    self.assertEqual(ledger.bucket_summary("search")["used"], 1)
                finally:
                    ledger.close()

    def test_create_spotipy_client_does_not_mask_transitive_import_error(self) -> None:
        cfg = SpotifyAuthConfig(client_id="cid", client_secret="sec")
        real_import = builtins.__import__

        def _missing_spotipy(name, *args, **kwargs):
            if name == "spotipy":
                raise ModuleNotFoundError("No module named 'spotipy'", name="spotipy")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", side_effect=_missing_spotipy):
            with self.assertRaises(DependencyError):
                create_spotipy_client(cfg)

        def _missing_requests(name, *args, **kwargs):
            if name == "spotipy":
                raise ModuleNotFoundError("No module named 'requests'", name="requests")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", side_effect=_missing_requests):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                create_spotipy_client(cfg)
            self.assertEqual(ctx.exception.name, "requests")


if __name__ == "__main__":
    unittest.main()
