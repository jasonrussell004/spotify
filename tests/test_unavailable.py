"""Tests for unavailable/unlisted/removed tracks, audit/remove/replace, offline round-trips, and sort guard."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from spotify_library import SpotifyLibrary, SpotifyLibraryError
from spotify_library.cli import CLIContext, cli
from tests.cli_helpers import capture_cli_tables
from tests.fake_spotipy import FakeSpotipy, make_track


def _make_unavailable_track(
    track_id: str,
    name: str,
    artist: str,
    *,
    is_playable: bool | None = None,
    available_markets: list[str] | None = None,
    restriction_reason: str | None = None,
    is_local: bool = False,
) -> dict:
    t = make_track(track_id, name=name, artist=artist)
    t["is_local"] = is_local
    if is_local:
        t["id"] = ""
        t["uri"] = f"spotify:local:{artist}:Album:{name}:200"
    if is_playable is not None:
        t["is_playable"] = is_playable
    if available_markets is not None:
        t["available_markets"] = available_markets
    if restriction_reason is not None:
        t["restrictions"] = {"reason": restriction_reason}
    return t


class TestUnavailableAndSortGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.playable = make_track("t_ok", name="Good Song", artist="Daft Punk")
        self.playable["is_playable"] = True
        self.playable["available_markets"] = ["US", "CA"]

        self.delisted = _make_unavailable_track(
            "t_delisted",
            name="Lost Track",
            artist="Daft Punk",
            available_markets=[],
        )
        self.region_locked = _make_unavailable_track(
            "t_locked",
            name="Region Song",
            artist="Justice",
            is_playable=False,
            restriction_reason="market",
        )
        self.local_file = _make_unavailable_track(
            "",
            name="My Demo MP3",
            artist="Local Artist",
            is_local=True,
        )
        # Playable re-upload in the catalog for replacement testing
        self.reupload = make_track("t_reupload", name="Lost Track", artist="Daft Punk", popularity=88)
        self.reupload["is_playable"] = True
        self.reupload["available_markets"] = ["US"]

        for t in (self.playable, self.delisted, self.region_locked, self.reupload):
            self.sp.catalog_tracks[t["id"]] = t

        self.sp.seed_playlist(
            "pl_mixed",
            "Mixed Playlist",
            tracks=[self.playable, self.delisted, self.region_locked],
        )
        # Append a local file entry and a purged track=None entry directly
        self.sp.playlist_items_store["pl_mixed"].append(
            {
                "added_at": "2026-01-04T00:00:00Z",
                "added_by": {"id": "user_jason"},
                "is_local": True,
                "track": self.local_file,
            }
        )
        self.sp.playlist_items_store["pl_mixed"].append(
            {
                "added_at": "2026-01-05T00:00:00Z",
                "added_by": {"id": "user_jason"},
                "is_local": False,
                "track": None,
            }
        )
        self.sp._sync_playlist_total("pl_mixed")

        self.lib = SpotifyLibrary(self.sp)

    def test_availability_flags_and_offline_round_trip(self) -> None:
        items = self.lib.playlists.items("pl_mixed")
        self.assertEqual(len(items), 5)

        self.assertFalse(items[0].is_unavailable)
        self.assertEqual(items[0].status_label, "ok")

        self.assertTrue(items[1].is_unavailable)
        self.assertEqual(items[1].unavailable_reason, "no_available_markets")

        self.assertTrue(items[2].is_unavailable)
        self.assertEqual(items[2].unavailable_reason, "market")

        self.assertTrue(items[3].is_local)
        self.assertFalse(items[3].is_unavailable)
        self.assertEqual(items[3].status_label, "local")

        self.assertTrue(items[4].is_purged)
        self.assertTrue(items[4].is_unavailable)
        self.assertEqual(items[4].unavailable_reason, "removed_from_spotify")

        # Verify lossless round-trip through JSON backup + OfflineSpotipyClient
        with tempfile.TemporaryDirectory() as tmp:
            snap = self.lib.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(snap)
            off_items = offline.playlists.items("pl_mixed")
            self.assertEqual(len(off_items), 5)
            self.assertEqual(off_items[1].unavailable_reason, "no_available_markets")
            self.assertEqual(off_items[2].unavailable_reason, "market")
            self.assertTrue(off_items[3].is_local)
            self.assertTrue(off_items[4].is_purged)

    def test_find_remove_and_replace_unavailable(self) -> None:
        findings = self.lib.playlists.find_unavailable(
            "pl_mixed", include_local=False, find_replacements=True
        )
        # delisted, region_locked, purged (local excluded unless include_local=True)
        self.assertEqual(len(findings), 3)
        self.assertEqual(findings[0].reason, "no_available_markets")
        self.assertIsNotNone(findings[0].replacement)
        self.assertEqual(findings[0].replacement.id, "t_reupload")
        self.assertIsNone(findings[1].replacement)
        self.assertEqual(findings[2].reason, "removed_from_spotify")

        with_local = self.lib.playlists.find_unavailable("pl_mixed", include_local=True)
        self.assertEqual(len(with_local), 4)

        # Dry-run replace does not mutate
        preview = self.lib.playlists.replace_unavailable("pl_mixed", dry_run=True)
        self.assertTrue(preview.dry_run)
        self.assertEqual(preview.count, 1)
        self.assertEqual(self.lib.playlists.items("pl_mixed")[1].id, "t_delisted")

        # Real replace swaps t_delisted -> t_reupload at the exact same position (1)
        rep = self.lib.playlists.replace_unavailable("pl_mixed")
        self.assertEqual(rep.count, 1)
        after_rep = self.lib.playlists.items("pl_mixed")
        self.assertEqual(after_rep[1].id, "t_reupload")
        self.assertEqual(after_rep[2].id, "t_locked")

        # Remove remaining removable unavailable tracks (t_locked); purged item reported in skipped
        rem = self.lib.playlists.remove_unavailable("pl_mixed")
        self.assertEqual(rem.count, 1)
        self.assertEqual(rem.details["skipped_purged_positions"], [4])
        remaining_ids = [i.id for i in self.lib.playlists.items("pl_mixed")]
        self.assertNotIn("t_locked", remaining_ids)
        self.assertIn("t_reupload", remaining_ids)

    def test_sort_refuses_to_drop_local_or_purged_by_default(self) -> None:
        with self.assertRaises(SpotifyLibraryError) as ctx:
            self.lib.playlists.sort("pl_mixed", sort_by="name")
        self.assertIn("1 local file(s)", str(ctx.exception))
        self.assertIn("1 purged/null item(s)", str(ctx.exception))

        # Explicitly opting in succeeds and records dropped counts
        res = self.lib.playlists.sort(
            "pl_mixed", sort_by="name", allow_drop_unwritable=True
        )
        self.assertEqual(res.details["dropped_local"], 1)
        self.assertEqual(res.details["dropped_purged"], 1)
        self.assertEqual(len(self.lib.playlists.items("pl_mixed")), 3)

    def test_cli_unavailable_and_sort_guard(self) -> None:
        runner = CliRunner()
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=self.lib,
        )

        # CLI audit with --find-replacements
        res = runner.invoke(
            cli,
            ["--json", "playlists", "unavailable", "Mixed Playlist", "--find-replacements"],
            obj=ctx_obj,
            catch_exceptions=False,
        )
        self.assertEqual(res.exit_code, 0)
        findings = json.loads(res.output)
        self.assertEqual(len(findings), 3)
        self.assertEqual(findings[0]["replacement"]["id"], "t_reupload")

        # CLI playlists show displays Status column
        with capture_cli_tables() as tables:
            show_res = runner.invoke(
                cli,
                ["playlists", "show", "Mixed Playlist"],
                obj=ctx_obj,
                catch_exceptions=False,
            )
        self.assertEqual(show_res.exit_code, 0)
        self.assertEqual(len(tables), 1)
        show_table = tables[0]
        self.assertIn("Mixed Playlist", show_table.title)
        statuses = show_table.column_values("Status")
        self.assertIn("unavailable (market)", statuses)
        self.assertIn("local", statuses)

        # CLI sort with --allow-drop-unwritable succeeds
        sort_res = runner.invoke(
            cli,
            ["--dry-run", "playlists", "sort", "Mixed Playlist", "--allow-drop-unwritable"],
            obj=ctx_obj,
            catch_exceptions=False,
        )
        self.assertEqual(sort_res.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
