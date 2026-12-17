"""Regression tests for WSL + PYTHONPATH ergonomics (completion quoting/interpreter, repo-root fallbacks, SPOTIFY_OPEN_BROWSER)."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from click.testing import CliRunner

from spotify_library import auth as auth_mod
from spotify_library import offline as offline_mod
from spotify_library.auth import SpotifyAuthConfig
from spotify_library.cli import cli
from spotify_library.offline import find_latest_backup


def _load_batch_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "upgrade_playlist_batch.py"
    spec = importlib.util.spec_from_file_location("upgrade_playlist_batch_fix6", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestWslAndPythonpathErgonomics(unittest.TestCase):
    def test_completion_preserves_opening_quote_and_uses_active_python(self) -> None:
        runner = CliRunner()
        bash_res = runner.invoke(cli, ["completion", "bash"], catch_exceptions=False)
        self.assertEqual(bash_res.exit_code, 0, bash_res.output)
        self.assertIn('COMPREPLY+=("${cur:0:1}${value}")', bash_res.output)
        self.assertIn(shlex.quote(sys.executable), bash_res.output)
        self.assertNotIn("__PYTHON_BIN__", bash_res.output)

        # Custom --python override works for both bash and zsh
        custom_py = "/home/jrr/anaconda3/bin/python"
        zsh_res = runner.invoke(
            cli, ["completion", "zsh", "--python", custom_py], catch_exceptions=False
        )
        self.assertEqual(zsh_res.exit_code, 0, zsh_res.output)
        self.assertIn(custom_py, zsh_res.output)
        self.assertNotIn("__PYTHON_BIN__", zsh_res.output)

    def test_auth_falls_back_to_repo_root_env_and_cache_outside_repo(self) -> None:
        with tempfile.TemporaryDirectory() as fake_repo, tempfile.TemporaryDirectory() as other_cwd:
            repo_path = Path(fake_repo)
            (repo_path / "pyproject.toml").write_text(
                "[project]\nname='spotify-library'\n", encoding="utf-8"
            )
            (repo_path / ".env").write_text(
                "SPOTIPY_CLIENT_ID=repo_cid\n"
                "SPOTIPY_CLIENT_SECRET=repo_secret\n"
                "SPOTIFY_OPEN_BROWSER=0\n",
                encoding="utf-8",
            )
            repo_cache = repo_path / ".spotify_cache"
            repo_cache.write_text("{}", encoding="utf-8")

            prev_cwd = os.getcwd()
            try:
                os.chdir(other_cwd)
                with (
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch.object(auth_mod, "_repo_root", return_value=repo_path),
                ):
                    cfg = SpotifyAuthConfig.from_env()
                    self.assertEqual(cfg.client_id, "repo_cid")
                    self.assertEqual(cfg.client_secret, "repo_secret")
                    self.assertEqual(Path(cfg.cache_path or "").resolve(), repo_cache.resolve())
                    self.assertFalse(cfg.open_browser)
            finally:
                os.chdir(prev_cwd)

    def test_auth_honors_spotify_open_browser_env_and_explicit_false(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "SPOTIPY_CLIENT_ID": "cid",
                "SPOTIPY_CLIENT_SECRET": "sec",
                "SPOTIFY_OPEN_BROWSER": "false",
            },
            clear=True,
        ):
            cfg = SpotifyAuthConfig.from_env(env_file=None)
            self.assertFalse(cfg.open_browser)

        with mock.patch.dict(
            os.environ,
            {
                "SPOTIPY_CLIENT_ID": "cid",
                "SPOTIPY_CLIENT_SECRET": "sec",
                "SPOTIFY_OPEN_BROWSER": "1",
            },
            clear=True,
        ):
            cfg_true = SpotifyAuthConfig.from_env(env_file=None, open_browser=True)
            self.assertTrue(cfg_true.open_browser)
            cfg_explicit_false = SpotifyAuthConfig.from_env(env_file=None, open_browser=False)
            self.assertFalse(cfg_explicit_false.open_browser)

    def test_find_latest_backup_falls_back_to_repo_root_backups_outside_repo(self) -> None:
        with tempfile.TemporaryDirectory() as fake_repo, tempfile.TemporaryDirectory() as other_cwd:
            repo_path = Path(fake_repo)
            backups_dir = repo_path / "backups"
            backups_dir.mkdir()
            snap = backups_dir / "library.json"
            snap.write_text(
                json.dumps(
                    {
                        "created_at": "2026-12-16T00:00:00Z",
                        "user": {"id": "u1"},
                        "playlists": [],
                    }
                ),
                encoding="utf-8",
            )

            prev_cwd = os.getcwd()
            try:
                os.chdir(other_cwd)
                with (
                    mock.patch.dict(os.environ, {}, clear=True),
                    mock.patch.object(offline_mod, "_repo_root", return_value=repo_path),
                ):
                    found = find_latest_backup()
                    self.assertEqual(found.resolve(), snap.resolve())
            finally:
                os.chdir(prev_cwd)

    def test_batch_script_accepts_no_browser_flag(self) -> None:
        mod = _load_batch_module()
        parser = mod.build_parser()
        args_default = parser.parse_args(["--review-file", "r.json"])
        self.assertFalse(args_default.no_browser)
        args_nb = parser.parse_args(["--review-file", "r.json", "--no-browser"])
        self.assertTrue(args_nb.no_browser)


if __name__ == "__main__":
    unittest.main()
