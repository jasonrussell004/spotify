"""Unit tests for OAuth2 configuration and .env loading."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spotify_library.auth import (
    FULL_LIBRARY_SCOPES,
    READ_ONLY_SCOPES,
    SpotifyAuthConfig,
    load_env_file,
)
from spotify_library.exceptions import AuthenticationError


class TestAuthConfig(unittest.TestCase):
    def test_from_env_loads_dotenv_and_scopes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                'SPOTIPY_CLIENT_ID="cid_123"\n'
                "SPOTIPY_CLIENT_SECRET=csec_456\n"
                "SPOTIPY_REDIRECT_URI=http://127.0.0.1:9999/cb\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                cfg = SpotifyAuthConfig.from_env(env_file=env_path)
                self.assertEqual(cfg.client_id, "cid_123")
                self.assertEqual(cfg.client_secret, "csec_456")
                self.assertEqual(cfg.redirect_uri, "http://127.0.0.1:9999/cb")
                self.assertEqual(cfg.scopes, FULL_LIBRARY_SCOPES)

                ro_cfg = SpotifyAuthConfig.from_env(env_file=env_path, read_only=True)
                self.assertEqual(ro_cfg.scopes, READ_ONLY_SCOPES)
                self.assertNotIn("user-library-modify", ro_cfg.scope_string)

    def test_missing_credentials_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(AuthenticationError):
                SpotifyAuthConfig.from_env(env_file=None)

    def test_load_env_file_missing_returns_false(self) -> None:
        self.assertFalse(load_env_file("/nonexistent/path/.env"))


if __name__ == "__main__":
    unittest.main()
