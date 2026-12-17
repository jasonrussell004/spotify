"""Tests for the Click CLI (`spotify-lib`)."""

from __future__ import annotations

import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from spotify_library import SpotifyLibrary
from spotify_library.cli import CLIContext, cli
from tests.fake_spotipy import FakeSpotipy, make_track


class TestCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.sp.catalog_tracks["t1"] = make_track("t1", name="Harder Better", artist="Daft Punk")
        self.sp.catalog_tracks["t2"] = make_track("t2", name="Aerodynamic", artist="Daft Punk")
        self.lib = SpotifyLibrary(self.sp)
        self.lib.tracks.add(["t1"])
        self.runner = CliRunner()

    def _invoke(self, args: list[str]):
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=self.lib,
        )
        return self.runner.invoke(cli, args, obj=ctx_obj, catch_exceptions=False)

    def test_summary_and_tracks_json(self) -> None:
        res = self._invoke(["--json", "summary"])
        self.assertEqual(res.exit_code, 0)
        data = json.loads(res.output)
        self.assertEqual(data["saved_tracks"], 1)
        self.assertEqual(data["user"]["id"], "user_jason")

        list_res = self._invoke(["--json", "tracks", "list"])
        self.assertEqual(list_res.exit_code, 0)
        tracks = json.loads(list_res.output)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]["track"]["id"], "t1")

    def test_dry_run_and_live_mutations(self) -> None:
        dry_res = self._invoke(["--dry-run", "tracks", "add", "t2"])
        self.assertEqual(dry_res.exit_code, 0)
        self.assertIn("[DRY RUN]", dry_res.output)
        self.assertFalse(self.lib.tracks.is_saved("t2"))

        add_res = self._invoke(["tracks", "add", "t2"])
        self.assertEqual(add_res.exit_code, 0)
        self.assertTrue(self.lib.tracks.is_saved("t2"))

    def test_playlist_workflow_and_backup_cli(self) -> None:
        create_res = self._invoke(["playlists", "create", "Workout", "--private"])
        self.assertEqual(create_res.exit_code, 0)
        self.assertIn("Created playlist 'Workout'", create_res.output)

        add_res = self._invoke(["playlists", "add-items", "Workout", "t1", "t1", "t2"])
        self.assertEqual(add_res.exit_code, 0)

        dedup_res = self._invoke(["--json", "playlists", "deduplicate", "Workout"])
        self.assertEqual(dedup_res.exit_code, 0)
        self.assertEqual(json.loads(dedup_res.output)["count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            snap_path = str(Path(tmp) / "snap.json")
            exp_res = self._invoke(["backup", "export", snap_path])
            self.assertEqual(exp_res.exit_code, 0)
            self.assertTrue(Path(snap_path).is_file())

            diff_res = self._invoke(["--json", "backup", "diff", snap_path])
            self.assertEqual(diff_res.exit_code, 0)
            self.assertEqual(json.loads(diff_res.output)["tracks_removed"], [])

            csv_path = str(Path(tmp) / "workout.csv")
            csv_res = self._invoke(["playlists", "export-csv", "Workout", csv_path])
            self.assertEqual(csv_res.exit_code, 0)
            self.assertTrue(Path(csv_path).is_file())

        copy_res = self._invoke(["--json", "playlists", "copy-liked", "--new-name", "My Liked"])
        self.assertEqual(copy_res.exit_code, 0)
        self.assertEqual(json.loads(copy_res.output)["count"], 1)

        search_res = self._invoke(["--json", "search", "track", "Daft Punk"])
        self.assertEqual(search_res.exit_code, 0)
        self.assertEqual(len(json.loads(search_res.output)), 2)

    def test_shell_completion_commands_and_dynamic_backup_values(self) -> None:
        from click.shell_completion import BashComplete

        bash_res = self._invoke(["completion", "bash"])
        self.assertEqual(bash_res.exit_code, 0)
        self.assertIn("complete -o nosort -F _spotify_lib_completion spotify-lib", bash_res.output)
        expected_py = shlex.quote(sys.executable or "python3")
        self.assertIn(f"{expected_py} -m spotify_library", bash_res.output)

        zsh_res = self._invoke(["completion", "zsh"])
        self.assertEqual(zsh_res.exit_code, 0)
        self.assertIn("compdef _spotify_lib_completion spotify-lib", zsh_res.output)

        # Verify dynamic playlist & artist completion from an offline JSON backup
        self.lib.playlists.create("Road Trip Mix")
        self.lib.playlists.create("Chill Vibes")
        with tempfile.TemporaryDirectory() as tmp:
            snap = self.lib.backup.export_json(Path(tmp) / "library.json")
            comp = BashComplete(cli, {}, "spotify-lib", "_SPOTIFY_LIB_COMPLETE")

            # Subcommand completion
            sub_items = [
                c.value for c in comp.get_completions(["playlists"], "up")
            ]
            self.assertIn("upgrade-albums", sub_items)
            self.assertIn("update", sub_items)

            # Dynamic playlist name completion from --backup
            pl_items = [
                c.value
                for c in comp.get_completions(
                    ["--backup", str(snap), "playlists", "show"], "Road"
                )
            ]
            self.assertEqual(pl_items, ["Road Trip Mix"])

            # Dynamic artist completion on tracks list --artist
            art_items = [
                c.value
                for c in comp.get_completions(
                    ["--backup", str(snap), "tracks", "list", "--artist"], "Daft"
                )
            ]
            self.assertEqual(art_items, ["Daft Punk"])


if __name__ == "__main__":
    unittest.main()
