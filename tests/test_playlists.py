"""Tests for PlaylistsManager CRUD, batching, deduplication, sorting, merging, and copying."""

from __future__ import annotations

import unittest

from spotify_library import SpotifyLibrary
from tests.cli_helpers import capture_cli_tables
from tests.fake_spotipy import FakeSpotipy, make_track


class TestPlaylistsManager(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.lib = SpotifyLibrary(self.sp)
        for idx, (tid, name, artist, pop) in enumerate(
            [
                ("t1", "Zebra", "Beta", 30),
                ("t2", "Alpha", "Charlie", 90),
                ("t3", "Middle", "Alpha", 60),
                ("t4", "Encore", "Delta", 10),
            ]
        ):
            self.sp.catalog_tracks[tid] = make_track(
                tid, name=name, artist=artist, popularity=pop, duration_ms=180_000 + idx * 10_000
            )

    def test_create_update_follow_unfollow(self) -> None:
        pl = self.lib.playlists.create("Road Trip", description="Fun songs", public=False)
        self.assertEqual(pl.name, "Road Trip")
        self.assertEqual(self.lib.playlists.count(), 1)

        self.lib.playlists.update_details(pl.id, name="Summer Road Trip", public=True)
        updated = self.lib.playlists.get(pl.id)
        self.assertEqual(updated.name, "Summer Road Trip")
        self.assertTrue(updated.public)

        resolved = self.lib.playlists.resolve_playlist("Summer Road Trip")
        self.assertEqual(resolved.id, pl.id)

        self.lib.playlists.follow("ext_pl_1")
        self.assertEqual(self.lib.playlists.count(), 2)
        owned = self.lib.playlists.list(owned_only=True)
        self.assertEqual([p.id for p in owned], [pl.id])

        self.lib.playlists.unfollow("ext_pl_1")
        self.assertEqual(self.lib.playlists.count(), 1)

    def test_large_add_replace_and_positional_insert(self) -> None:
        pl = self.lib.playlists.create("Mega Mix")
        bulk_ids = [f"bulk{i:03d}" for i in range(135)]
        res = self.lib.playlists.add_items(pl.id, bulk_ids)
        self.assertEqual(res.count, 135)
        self.assertEqual(res.batches, 2)
        self.assertEqual(len(self.lib.playlists.items(pl.id)), 135)

        # Insert 105 items at position 0 and ensure order is preserved across batches
        front_ids = [f"front{i:03d}" for i in range(105)]
        self.lib.playlists.add_items(pl.id, front_ids, position=0)
        items = self.lib.playlists.items(pl.id)
        self.assertEqual(len(items), 240)
        self.assertEqual(items[0].id, "front000")
        self.assertEqual(items[104].id, "front104")
        self.assertEqual(items[105].id, "bulk000")

        # Replace with >100 items
        rep_ids = [f"rep{i:03d}" for i in range(110)]
        rep_res = self.lib.playlists.replace_items(pl.id, rep_ids)
        self.assertEqual(rep_res.batches, 2)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl.id)], rep_ids)

    def test_deduplicate_keep_first_and_keep_last(self) -> None:
        pl = self.lib.playlists.create("Dupes")
        self.lib.playlists.add_items(pl.id, ["t1", "t2", "t1", "t3", "t2", "t1"])

        # Preview dry-run
        preview = self.lib.playlists.deduplicate(pl.id, keep="first", dry_run=True)
        self.assertEqual(preview.count, 3)
        self.assertEqual(len(self.lib.playlists.items(pl.id)), 6)

        # Apply keep="first"
        res = self.lib.playlists.deduplicate(pl.id, keep="first")
        self.assertEqual(res.count, 3)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl.id)], ["t1", "t2", "t3"])

        # Test keep="last"
        pl2 = self.lib.playlists.create("Dupes Last")
        self.lib.playlists.add_items(pl2.id, ["t1", "t2", "t1", "t3"])
        self.lib.playlists.deduplicate(pl2.id, keep="last")
        self.assertEqual([i.id for i in self.lib.playlists.items(pl2.id)], ["t2", "t1", "t3"])

    def test_deduplicate_large_multi_batch(self) -> None:
        pl = self.lib.playlists.create("Huge Dupes")
        # 20 unique tracks followed by 130 duplicate copies -> 2 delete batches
        unique = [f"u{i:02d}" for i in range(20)]
        dups = [unique[i % 20] for i in range(130)]
        self.lib.playlists.add_items(pl.id, unique + dups)
        res = self.lib.playlists.deduplicate(pl.id, keep="first")
        self.assertEqual(res.count, 130)
        self.assertEqual(res.batches, 2)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl.id)], unique)

    def test_sort_reorder_merge_and_copy_saved(self) -> None:
        pl_a = self.lib.playlists.create("A")
        self.lib.playlists.add_items(pl_a.id, ["t1", "t2", "t3"])

        # Sort by artist: Alpha (t3), Beta (t1), Charlie (t2)
        self.lib.playlists.sort(pl_a.id, sort_by="artist")
        self.assertEqual([i.id for i in self.lib.playlists.items(pl_a.id)], ["t3", "t1", "t2"])

        # Reorder: move index 2 (t2) before index 0
        self.lib.playlists.reorder_items(pl_a.id, range_start=2, insert_before=0)
        self.assertEqual([i.id for i in self.lib.playlists.items(pl_a.id)], ["t2", "t3", "t1"])

        # Merge pl_a + pl_b into new playlist with deduplication
        pl_b = self.lib.playlists.create("B")
        self.lib.playlists.add_items(pl_b.id, ["t1", "t4"])
        merged = self.lib.playlists.merge([pl_a.id, pl_b.id], new_name="Merged", deduplicate=True)
        target_id = merged.details["target_playlist_id"]
        self.assertEqual(
            [i.id for i in self.lib.playlists.items(target_id)],
            ["t2", "t3", "t1", "t4"],
        )

        # Copy filtered saved tracks into new playlist
        self.lib.tracks.add(["t1", "t2", "t3", "t4"])
        copied = self.lib.playlists.copy_saved_tracks(new_name="Alpha Only", artist="Alpha")
        self.assertEqual(copied.count, 1)
        copy_pl_id = copied.details["target_playlist_id"]
        self.assertEqual([i.id for i in self.lib.playlists.items(copy_pl_id)], ["t3"])

        # Skip duplicates on add_items
        dup_add = self.lib.playlists.add_items(copy_pl_id, ["t3", "t4"], skip_duplicates=True)
        self.assertEqual(dup_add.count, 1)
        self.assertEqual([i.id for i in self.lib.playlists.items(copy_pl_id)], ["t3", "t4"])

    def test_deduplicate_keep_oldest_and_newest_by_added_at(self) -> None:
        # Position 0 is newer (2025), position 1 is oldest (2020), position 2 is middle (2022)
        self.sp.seed_playlist(
            "pl_ts",
            "Timestamp Dupes",
            tracks=[
                self.sp.catalog_tracks["t1"],
                self.sp.catalog_tracks["t1"],
                self.sp.catalog_tracks["t1"],
                self.sp.catalog_tracks["t2"],
            ],
        )
        store = self.sp.playlist_items_store["pl_ts"]
        store[0]["added_at"] = "2025-03-01T00:00:00Z"
        store[1]["added_at"] = "2020-01-15T00:00:00Z"
        store[2]["added_at"] = "2022-06-10T00:00:00Z"
        store[3]["added_at"] = "2023-01-01T00:00:00Z"

        self.lib.playlists.deduplicate("pl_ts", keep="oldest")
        remaining = self.lib.playlists.items("pl_ts")
        self.assertEqual(len(remaining), 2)
        self.assertEqual(remaining[0].added_at, "2020-01-15T00:00:00Z")

        # Now test keep="newest"
        self.sp.seed_playlist(
            "pl_ts2",
            "Timestamp Dupes 2",
            tracks=[self.sp.catalog_tracks["t1"], self.sp.catalog_tracks["t1"]],
        )
        store2 = self.sp.playlist_items_store["pl_ts2"]
        store2[0]["added_at"] = "2025-09-01T00:00:00Z"
        store2[1]["added_at"] = "2021-01-01T00:00:00Z"
        self.lib.playlists.deduplicate("pl_ts2", keep="newest")
        self.assertEqual(
            self.lib.playlists.items("pl_ts2")[0].added_at,
            "2025-09-01T00:00:00Z",
        )

    def test_merge_sort_by_oldest_added_across_sources(self) -> None:
        self.sp.seed_playlist(
            "pl_src1",
            "Src 1",
            tracks=[self.sp.catalog_tracks["t1"], self.sp.catalog_tracks["t2"]],
        )
        self.sp.playlist_items_store["pl_src1"][0]["added_at"] = "2024-05-01T00:00:00Z"
        self.sp.playlist_items_store["pl_src1"][1]["added_at"] = "2023-01-01T00:00:00Z"

        # t1 has an OLDER date (2021) in Src 2 than in Src 1 (2024); t3 is newest (2025)
        self.sp.seed_playlist(
            "pl_src2",
            "Src 2",
            tracks=[self.sp.catalog_tracks["t1"], self.sp.catalog_tracks["t3"]],
        )
        self.sp.playlist_items_store["pl_src2"][0]["added_at"] = "2021-02-01T00:00:00Z"
        self.sp.playlist_items_store["pl_src2"][1]["added_at"] = "2025-07-01T00:00:00Z"

        res = self.lib.playlists.merge(
            ["pl_src1", "pl_src2"],
            new_name="Chrono Merge",
            sort_by_oldest_added=True,
        )
        target_id = res.details["target_playlist_id"]
        # Oldest to newest: t1 (2021) -> t2 (2023) -> t3 (2025)
        self.assertEqual(
            [i.id for i in self.lib.playlists.items(target_id)],
            ["t1", "t2", "t3"],
        )

    def test_playlists_diff_uri_isrc_name_and_cli(self) -> None:
        import json

        from click.testing import CliRunner

        from spotify_library.cli import CLIContext, cli

        t_single = make_track(
            "t_single", "Midnight City", "M83", "Midnight City - Single", isrc="USM831100001"
        )
        t_album = make_track(
            "t_album", "Midnight City (Radio Edit)", "M83", "Hurry Up, We're Dreaming", isrc="USM831100001"
        )
        t_only1 = make_track("t_only1", "Wait", "M83", "Hurry Up, We're Dreaming", isrc="USM831100002")
        t_only2 = make_track("t_only2", "Outro", "M83", "Hurry Up, We're Dreaming", isrc="USM831100003")
        for t in (t_single, t_album, t_only1, t_only2):
            self.sp.catalog_tracks[t["id"]] = t

        self.sp.seed_playlist("pl_a", "MASTER LIST", tracks=[t_single, t_only1, t_only1, t_only2])
        self.sp.seed_playlist("pl_b", "MASTER 1", tracks=[t_album, t_only2])

        # Default match_by='uri': t_single != t_album, t_only1 deduped once, t_only2 in both
        diff_uri = self.lib.playlists.diff("MASTER LIST", "MASTER 1")
        self.assertEqual([i.id for i in diff_uri["only_in_playlist1"]], ["t_single", "t_only1"])
        self.assertEqual(diff_uri["in_both_count"], 1)

        # match_by='isrc': t_single matches t_album by ISRC -> only t_only1 remains!
        diff_isrc = self.lib.playlists.diff("MASTER LIST", "MASTER 1", match_by="isrc")
        self.assertEqual([i.id for i in diff_isrc["only_in_playlist1"]], ["t_only1"])
        self.assertEqual(diff_isrc["in_both_count"], 2)

        # match_by='name': ignores "(Radio Edit)" suffix -> t_single matches t_album!
        diff_name = self.lib.playlists.diff("MASTER LIST", "MASTER 1", match_by="name")
        self.assertEqual([i.id for i in diff_name["only_in_playlist1"]], ["t_only1"])

        # CLI table and --json output
        runner = CliRunner()
        ctx = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=self.lib,
        )
        with capture_cli_tables() as tables:
            res_table = runner.invoke(cli, ["playlists", "diff", "MASTER LIST", "MASTER 1"], obj=ctx)
        self.assertEqual(res_table.exit_code, 0, res_table.output)
        self.assertEqual(len(tables), 1)
        diff_table = tables[0]
        self.assertIn("MASTER LIST", diff_table.title)
        row_titles = diff_table.column_values("Title")
        self.assertEqual(row_titles, ["Midnight City", "Wait"])
        self.assertNotIn("Outro", row_titles)

        res_json = runner.invoke(
            cli, ["--json", "playlists", "diff", "--match-by", "isrc", "MASTER LIST", "MASTER 1"], obj=ctx
        )
        self.assertEqual(res_json.exit_code, 0, res_json.output)
        parsed = json.loads(res_json.output)
        self.assertEqual(parsed["only_in_playlist1_count"], 1)
        self.assertEqual(parsed["items"][0]["track"]["id"], "t_only1")

    def test_playlists_push_from_backup_preflight_budget_and_id_rewrite(self) -> None:
        import json
        import tempfile
        from pathlib import Path

        from click.testing import CliRunner

        from spotify_library import (
            DailyBudgetExceededError,
            DailyBudgetLedger,
            SpotifyLibrary,
            SpotifyLibraryError,
        )
        from spotify_library.cli import CLIContext, cli

        # Seed 105 catalog tracks so push requires 1 playlists + 2 playlist_items = 3 calls
        batch_tracks = [make_track(f"tb{i}", f"Track {i}", "Art") for i in range(105)]
        for t in batch_tracks:
            self.sp.catalog_tracks[t["id"]] = t

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            backup_file = tmp_dir / "library.json"
            budget_db = tmp_dir / "budget.sqlite"
            self.lib.backup.export_json(backup_file)

            # Create an offline-only playlist ("offline_pl_0001") + inject 1 local track
            offline = SpotifyLibrary.from_backup(backup_file)
            created_off = offline.playlists.create("MASTER 1", description="Offline split", public=False)
            self.assertTrue(created_off.id.startswith("offline_pl_"))
            offline.playlists.add_items(created_off.id, [t["uri"] for t in batch_tracks])
            raw = json.loads(backup_file.read_text(encoding="utf-8"))
            for pl_entry in raw["playlists"]:
                if pl_entry["id"] == created_off.id:
                    pl_entry["items"].append(
                        {
                            "added_at": "2026-01-01T00:00:00Z",
                            "is_local": True,
                            "track": {
                                "id": "",
                                "uri": "spotify:local:Art:Alb:LocalSong:180",
                                "name": "LocalSong",
                                "artists": ["Art"],
                                "duration_ms": 180000,
                                "is_local": True,
                            },
                        }
                    )
            backup_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            # 1. Offline client refuses cleanly
            with self.assertRaises(SpotifyLibraryError):
                offline.playlists.push_from_backup("MASTER 1", backup_path=backup_file)

            # 2. Pre-flight budget check blocks BEFORE creating playlist if shared playlists bucket < 3
            ledger_tight = DailyBudgetLedger(
                budget_db, bucket_limits={"playlists": 2}, total_limit=100
            )
            live_tight = SpotifyLibrary(self.sp, daily_budget=ledger_tight)
            playlists_before = len(self.sp.playlists)
            with self.assertRaises(DailyBudgetExceededError) as exc_ctx:
                live_tight.playlists.push_from_backup("MASTER 1", backup_path=backup_file)
            self.assertEqual(exc_ctx.exception.bucket, "playlists")
            # Zero playlists created on Spotify!
            self.assertEqual(len(self.sp.playlists), playlists_before)
            ledger_tight.close()

            # 3. --dry-run previews plan with 0 API calls
            ledger_ok = DailyBudgetLedger(
                budget_db, bucket_limits={"playlists": 10}, total_limit=100
            )
            live_ok = SpotifyLibrary(self.sp, daily_budget=ledger_ok)
            dry_res = live_ok.playlists.push_from_backup(
                "MASTER 1", backup_path=backup_file, dry_run=True
            )
            self.assertTrue(dry_res.dry_run)
            self.assertEqual(dry_res.details["valid_items"], 105)
            self.assertEqual(dry_res.details["skipped_local"], 1)
            self.assertEqual(dry_res.details["total_planned_api_calls"], 3)
            self.assertEqual(len(self.sp.playlists), playlists_before)

            # 4. Real push via CLI creates live playlist, uploads 105 tracks in 2 batches, and rewrites offline_pl_* ID
            runner = CliRunner()
            ctx = CLIContext(
                env_file=None,
                market=None,
                dry_run=False,
                read_only=False,
                as_json=False,
                offline=False,
                library=live_ok,
            )
            cli_res = runner.invoke(
                cli,
                ["--online", "playlists", "push", "MASTER 1", "--backup", str(backup_file)],
                obj=ctx,
                catch_exceptions=False,
            )
            self.assertEqual(cli_res.exit_code, 0, cli_res.output)
            self.assertIn("Uploaded 'MASTER 1'", cli_res.output)
            self.assertIn("Skipped 1 local", cli_res.output)
            self.assertIn("Updated local backup", cli_res.output)

            # Verify live Spotify has all 105 tracks and backup JSON now stores the real live ID!
            reloaded_off = SpotifyLibrary.from_backup(backup_file)
            updated_pl = reloaded_off.playlists.resolve_playlist("MASTER 1")
            self.assertFalse(updated_pl.id.startswith("offline_pl_"))
            self.assertEqual(len(self.sp.playlist_items_store[updated_pl.id]), 105)

            # 5. Re-pushing a live-ID playlist without --replace-existing or --create-new is blocked safely
            with self.assertRaises(SpotifyLibraryError):
                live_ok.playlists.push_from_backup("MASTER 1", backup_path=backup_file)
            rep_res = live_ok.playlists.push_from_backup(
                "MASTER 1", backup_path=backup_file, replace_existing=True
            )
            self.assertEqual(rep_res.details["mode"], "replace")
            self.assertEqual(len(self.sp.playlist_items_store[updated_pl.id]), 105)
            ledger_ok.close()


if __name__ == "__main__":
    unittest.main()
