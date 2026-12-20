"""Unit and CLI tests for persistent upgrade decision memory, backup-diff seeding, and reference sync."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from click.testing import CliRunner

from spotify_library import (
    AlbumUpgradeProposal,
    DEFER_UPGRADE_REVIEW,
    PlaylistItem,
    SpotifyLibrary,
    Track,
    UpgradeDecisionStore,
    extract_upgrades_from_backup_diff,
)
from spotify_library.cli import cli
from spotify_library.managers.playlists import PlaylistsManager
from tests.fake_spotipy import FakeSpotipy, make_track


def _make_pi(pos: int, track: Track, added_at: str = "2023-01-01T00:00:00Z") -> PlaylistItem:
    return PlaylistItem(
        position=pos,
        added_at=added_at,
        added_by="user_jason",
        is_local=False,
        item_type="track",
        track=track,
    )


def _load_batch_script() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "upgrade_playlist_batch.py"
    spec = importlib.util.spec_from_file_location("upgrade_playlist_batch_dec_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestUpgradeDecisionStore(unittest.TestCase):
    def test_store_approvals_declines_chains_compilations_and_concurrent_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dec_path = Path(tmp) / "decisions.json"
            store = UpgradeDecisionStore(dec_path)

            t_old = Track.from_api(make_track("t_old", "Song", "Artist", album="Single", album_total_tracks=1))
            t_mid = Track.from_api(make_track("t_mid", "Song", "Artist", album="EP", album_total_tracks=5))
            t_final = Track.from_api(make_track("t_final", "Song", "Artist", album="Full LP", album_total_tracks=14))
            t_comp = Track.from_api(
                make_track("t_comp", "CompSong", "Artist", album="Hits", album_type="compilation", album_total_tracks=30)
            )
            t_stub = Track(id="t_final", name="Track t_final", uri="spotify:track:t_final")

            # Transitive chain: t_old -> t_mid -> t_final
            store.record_approval(t_old.uri, t_mid, old_track=t_old, source_playlist="MASTER 1")
            store.record_approval(t_mid.uri, t_final, old_track=t_mid, source_playlist="MASTER 1")
            recalled = store.get_approval(t_old.uri)
            self.assertIsNotNone(recalled)
            assert recalled is not None
            self.assertEqual(recalled.uri, t_final.uri)
            self.assertEqual(recalled.album_name, "Full LP")

            # Re-recording same URI with a stub track does NOT clobber rich metadata
            store.record_approval(t_mid.uri, t_stub, source="seed")
            recalled_after_stub = store.get_approval(t_mid.uri)
            assert recalled_after_stub is not None
            self.assertEqual(recalled_after_stub.album_name, "Full LP")

            # Cycle safety: t_final -> t_old does not infinite-loop
            store.record_approval(t_final.uri, t_old)
            self.assertIsNotNone(store.get_approval(t_old.uri))

            # Compilation approval excluded by default when exclude_compilations=True
            store.record_approval("spotify:track:t_c_old", t_comp)
            self.assertIsNone(store.get_approval("spotify:track:t_c_old", exclude_compilations=True))
            self.assertIsNotNone(store.get_approval("spotify:track:t_c_old", exclude_compilations=False))

            # Decline & superseding behavior
            store.record_decline("spotify:track:t_x", "spotify:track:t_bad")
            self.assertTrue(store.is_declined("spotify:track:t_x", "spotify:track:t_bad"))
            self.assertFalse(store.is_declined("spotify:track:t_x", "spotify:track:t_good"))
            # Explicit approval clears prior decline for the same pair
            t_bad = Track.from_api(make_track("t_bad", "X", "A"))
            store.record_approval("spotify:track:t_x", t_bad)
            self.assertFalse(store.is_declined("spotify:track:t_x", "spotify:track:t_bad"))
            # Explicit decline removes prior approval pointing to that same candidate
            store.record_decline("spotify:track:t_x", "spotify:track:t_bad")
            self.assertIsNone(store.get_approval("spotify:track:t_x"))
            self.assertTrue(store.is_declined("spotify:track:t_x", "spotify:track:t_bad"))

            # Concurrent store merge preserves entries written by another instance
            store_a = UpgradeDecisionStore(dec_path)
            store_b = UpgradeDecisionStore(dec_path)
            t_a = Track.from_api(make_track("ta_new", "A", "Art"))
            t_b = Track.from_api(make_track("tb_new", "B", "Art"))
            store_a.record_approval("spotify:track:ta_old", t_a)
            store_b.record_approval("spotify:track:tb_old", t_b)
            store_verify = UpgradeDecisionStore(dec_path)
            self.assertIsNotNone(store_verify.get_approval("spotify:track:ta_old"))
            self.assertIsNotNone(store_verify.get_approval("spotify:track:tb_old"))

            # Clear empties everything
            prev = store_verify.clear()
            self.assertGreater(prev["approvals"], 0)
            self.assertEqual(UpgradeDecisionStore(dec_path).summary()["approvals"], 0)

    def test_extract_upgrades_from_backup_diff_aligned_stub_and_shifted(self) -> None:
        t1_old = Track.from_api(make_track("t1_old", "Bruises", "Fox Stevenson", album="Single", album_total_tracks=1, isrc="US111"))
        t1_new = Track.from_api(make_track("t1_new", "Bruises", "Fox Stevenson", album="Killjoy", album_total_tracks=13, isrc="US111"))
        t2_old = Track.from_api(make_track("t2_old", "Dreamland", "Fox Stevenson", album="Single", album_total_tracks=1))
        t2_stub = Track(id="t2_new", name="Track t2_new", uri="spotify:track:t2_new")
        t3_same = Track.from_api(make_track("t3_same", "Unchanged", "Artist", album="LP", album_total_tracks=10))
        t4_old = Track.from_api(make_track("t4_old", "Shifted Song", "Band", album="Single", album_total_tracks=1, isrc="US444"))
        t4_new = Track.from_api(make_track("t4_new", "Shifted Song", "Band", album="Big LP", album_total_tracks=12, isrc="US444"))
        t_extra = Track.from_api(make_track("t_extra", "Inserted Track", "Other", album="Other LP", album_total_tracks=10))

        # 1. Position-aligned diff recovers both full-metadata swap and offline stub swap
        before = [_make_pi(0, t1_old), _make_pi(1, t2_old), _make_pi(2, t3_same)]
        after = [_make_pi(0, t1_new), _make_pi(1, t2_stub), _make_pi(2, t3_same)]
        swaps = extract_upgrades_from_backup_diff(before, after)
        swap_map = {old.uri: new.uri for old, new in swaps}
        self.assertEqual(
            swap_map,
            {t1_old.uri: t1_new.uri, t2_old.uri: t2_stub.uri},
        )

        # 2. Shifted-position diff (extra track inserted at pos 0) recovers t4_old -> t4_new
        before_s = [_make_pi(0, t3_same), _make_pi(1, t4_old)]
        after_s = [_make_pi(0, t_extra), _make_pi(1, t3_same), _make_pi(2, t4_new)]
        swaps_s = extract_upgrades_from_backup_diff(before_s, after_s)
        self.assertEqual([(o.uri, n.uri) for o, n in swaps_s], [(t4_old.uri, t4_new.uri)])


class TestDecisionMemoryWorkflowAndCLI(unittest.TestCase):
    def test_interactive_decisions_recalled_on_subset_and_disabled_with_no_decisions(self) -> None:
        sp = FakeSpotipy()
        t1_old = make_track("t1_old", "Song 1", "Art", album="Single 1", album_total_tracks=1, duration_ms=200_000)
        t1_big = make_track("t1_big", "Song 1", "Art", album="Deluxe 1", album_total_tracks=18, duration_ms=215_000)
        t1_exact = make_track("t1_exact", "Song 1", "Art", album="Studio 1", album_total_tracks=12, duration_ms=200_200)

        t2_old = make_track("t2_old", "Song 2", "Art", album="Single 2", album_total_tracks=1, duration_ms=200_000)
        t2_bad = make_track("t2_bad", "Song 2 (Live)", "Art", album="Live LP", album_total_tracks=15, duration_ms=260_000)

        t3_old = make_track("t3_old", "Song 3", "Art", album="Single 3", album_total_tracks=1, duration_ms=200_000)
        t3_cand = make_track("t3_cand", "Song 3", "Art", album="LP 3", album_total_tracks=12, duration_ms=205_000)

        for tr in (t1_old, t1_big, t1_exact, t2_old, t2_bad, t3_old, t3_cand):
            sp.catalog_tracks[tr["id"]] = tr

        pl_master = sp.user_playlist_create(sp.user["id"], "MASTER 1")["id"]
        sp.playlist_add_items(pl_master, [t1_old["uri"], t2_old["uri"], t3_old["uri"]])

        pl_sub1 = sp.user_playlist_create(sp.user["id"], "Subset 1")["id"]
        sp.playlist_add_items(pl_sub1, [t1_old["uri"], t2_old["uri"], t3_old["uri"]])

        pl_sub2 = sp.user_playlist_create(sp.user["id"], "Subset 2")["id"]
        sp.playlist_add_items(pl_sub2, [t1_old["uri"], t2_old["uri"], t3_old["uri"]])

        def _make_proposals(pid: str) -> list[AlbumUpgradeProposal]:
            return [
                AlbumUpgradeProposal(
                    playlist_id=pid,
                    position=0,
                    current_item=_make_pi(0, Track.from_api(t1_old)),
                    current_album_tracks=1,
                    candidate=Track.from_api(t1_big),
                    candidate_album_tracks=18,
                    name_similarity=1.0,
                    duration_diff_ms=15_000,
                    requires_confirmation=True,
                    exact_duration_alternative=Track.from_api(t1_exact),
                    exact_duration_alternative_tracks=12,
                ),
                AlbumUpgradeProposal(
                    playlist_id=pid,
                    position=1,
                    current_item=_make_pi(1, Track.from_api(t2_old)),
                    current_album_tracks=1,
                    candidate=Track.from_api(t2_bad),
                    candidate_album_tracks=15,
                    name_similarity=0.9,
                    duration_diff_ms=60_000,
                    requires_confirmation=True,
                ),
                AlbumUpgradeProposal(
                    playlist_id=pid,
                    position=2,
                    current_item=_make_pi(2, Track.from_api(t3_old)),
                    current_album_tracks=1,
                    candidate=Track.from_api(t3_cand),
                    candidate_album_tracks=12,
                    name_similarity=1.0,
                    duration_diff_ms=5_000,
                    requires_confirmation=True,
                ),
            ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bp = tmp_path / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            dec_path = tmp_path / "decisions.json"
            rev_master = tmp_path / "master_rev.json"
            rev_sub1 = tmp_path / "sub1_rev.json"
            rev_sub2 = tmp_path / "sub2_rev.json"

            PlaylistsManager.save_upgrade_review(rev_master, pl_master, _make_proposals(pl_master), playlist_name="MASTER 1", scan_complete=True)
            PlaylistsManager.save_upgrade_review(rev_sub1, pl_sub1, _make_proposals(pl_sub1), playlist_name="Subset 1", scan_complete=True)
            PlaylistsManager.save_upgrade_review(rev_sub2, pl_sub2, _make_proposals(pl_sub2), playlist_name="Subset 2", scan_complete=True)

            runner = CliRunner()

            # 1. Interactive review on MASTER 1:
            #    Track 1 -> pick [2] Exact (t1_exact)
            #    Track 2 -> pick [n] Decline (t2_bad)
            #    Track 3 -> pick [q] Defer (must NOT be recorded as declined!)
            res_m = runner.invoke(
                cli,
                [
                    "--backup", str(bp),
                    "playlists", "upgrade-albums",
                    "--from-review", str(rev_master),
                    "--decisions-file", str(dec_path),
                ],
                input="2\nn\nq\n",
            )
            self.assertEqual(res_m.exit_code, 0, res_m.output)

            store = UpgradeDecisionStore(dec_path)
            recalled_t1 = store.get_approval(t1_old["uri"])
            self.assertIsNotNone(recalled_t1)
            assert recalled_t1 is not None
            self.assertEqual(recalled_t1.uri, t1_exact["uri"])
            self.assertTrue(store.is_declined(t2_old["uri"], t2_bad["uri"]))
            self.assertFalse(store.is_declined(t3_old["uri"], t3_cand["uri"]))

            # 2. Run on Subset 1 with default --decisions:
            #    Track 1 auto-recalled as t1_exact (0 prompts!)
            #    Track 2 auto-skipped (0 prompts!)
            #    ONLY Track 3 prompts -> user approves [y]!
            res_s1 = runner.invoke(
                cli,
                [
                    "--backup", str(bp),
                    "playlists", "upgrade-albums",
                    "--from-review", str(rev_sub1),
                    "--decisions-file", str(dec_path),
                ],
                input="y\n",
            )
            self.assertEqual(res_s1.exit_code, 0, res_s1.output)
            self.assertIn("recalled 1 approval(s) and 1 skip(s)", res_s1.output)
            reloaded = SpotifyLibrary.from_backup(bp, auto_save=False)
            self.assertEqual(
                [it.uri for it in reloaded.playlists.items(pl_sub1)],
                [t1_exact["uri"], t2_old["uri"], t3_cand["uri"]],
            )
            # Review file for Subset 1 should be fully pruned (all 3 resolved: recalled approval, recalled skip, confirmed)
            _, rem_sub1, _ = PlaylistsManager.load_upgrade_review(rev_sub1)
            self.assertEqual(rem_sub1, [])

            # 3. Run on Subset 2 with --no-decisions:
            #    Ignores all saved decisions -> prompts all 3 tracks!
            #    User picks [1] Largest for Track 1, [y] for Track 2, [n] for Track 3
            res_s2 = runner.invoke(
                cli,
                [
                    "--backup", str(bp),
                    "playlists", "upgrade-albums",
                    "--from-review", str(rev_sub2),
                    "--no-decisions",
                    "--decisions-file", str(dec_path),
                ],
                input="1\ny\nn\n",
            )
            self.assertEqual(res_s2.exit_code, 0, res_s2.output)
            self.assertNotIn("Decision memory:", res_s2.output)
            reloaded2 = SpotifyLibrary.from_backup(bp, auto_save=False)
            self.assertEqual(
                [it.uri for it in reloaded2.playlists.items(pl_sub2)],
                [t1_big["uri"], t2_bad["uri"], t3_old["uri"]],
            )
            # Store must remain untouched by --no-decisions run!
            store_after = UpgradeDecisionStore(dec_path)
            self.assertEqual(store_after.get_approval(t1_old["uri"]).uri, t1_exact["uri"])  # type: ignore[union-attr]
            self.assertTrue(store_after.is_declined(t2_old["uri"], t2_bad["uri"]))

    def test_seed_from_library_copy_and_sync_upgrades_offline_zero_api_calls(self) -> None:
        sp = FakeSpotipy()
        t1_old = make_track("t1_old", "Bruises", "Fox Stevenson", album="Bruises Single", album_total_tracks=1, isrc="ISRC1")
        t1_new = make_track("t1_new", "Bruises", "Fox Stevenson", album="Killjoy", album_total_tracks=13, isrc="ISRC1")
        t2_old = make_track("t2_old", "Dreamland", "Fox Stevenson", album="Dreamland Single", album_total_tracks=1, isrc="ISRC2")
        t2_new = make_track("t2_new", "Dreamland", "Fox Stevenson", album="Dreamland LP", album_total_tracks=10, isrc="ISRC2")
        t3_old = make_track("t3_old", "Ref Only", "Fox Stevenson", album="Ref Single", album_total_tracks=1, isrc="ISRC3")
        t3_new = make_track("t3_new", "Ref Only", "Fox Stevenson", album="Ref LP", album_total_tracks=11, isrc="ISRC3")
        for tr in (t1_old, t1_new, t2_old, t2_new, t3_old, t3_new):
            sp.catalog_tracks[tr["id"]] = tr

        pl_master = sp.user_playlist_create(sp.user["id"], "MASTER 1")["id"]
        sp.playlist_items_store[pl_master] = [
            {"added_at": "2020-01-01T00:00:00Z", "added_by": {"id": sp.user["id"]}, "is_local": False, "track": t1_old},
            {"added_at": "2020-02-01T00:00:00Z", "added_by": {"id": sp.user["id"]}, "is_local": False, "track": t2_old},
            {"added_at": "2020-03-01T00:00:00Z", "added_by": {"id": sp.user["id"]}, "is_local": False, "track": t3_new},
        ]
        sp.playlists[pl_master]["tracks"]["total"] = 3

        pl_subset = sp.user_playlist_create(sp.user["id"], "Workout Subset")["id"]
        sp.playlist_items_store[pl_subset] = [
            {"added_at": "2021-05-05T00:00:00Z", "added_by": {"id": sp.user["id"]}, "is_local": False, "track": t1_old},
            {"added_at": "2021-06-06T00:00:00Z", "added_by": {"id": sp.user["id"]}, "is_local": False, "track": t2_old},
            {"added_at": "2021-07-07T00:00:00Z", "added_by": {"id": sp.user["id"]}, "is_local": False, "track": t3_old},
        ]
        sp.playlists[pl_subset]["tracks"]["total"] = 3

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Save pre-upgrade library_copy.json
            before_bp = tmp_path / "library_copy.json"
            SpotifyLibrary(sp).backup.export_json(before_bp)

            # Simulate MASTER 1 upgraded in library.json:
            #   t1_old -> t1_new (rich metadata)
            #   t2_old -> t2_new (simulated offline stub metadata before refresh!)
            #   t3_new was already on album in MASTER 1 (not a diff swap, tests --from reference matching!)
            after_bp = tmp_path / "library.json"
            sp.playlist_items_store[pl_master][0]["track"] = t1_new
            sp.playlist_items_store[pl_master][1]["track"] = {
                "id": "t2_new",
                "type": "track",
                "name": "Track t2_new",
                "uri": "spotify:track:t2_new",
                "artists": [],
                "album": {},
                "duration_ms": 0,
            }
            SpotifyLibrary(sp).backup.export_json(after_bp)

            dec_path = tmp_path / "decisions.json"
            runner = CliRunner()

            # 1. Dry-run seed from library_copy.json does not write file
            res_seed_dry = runner.invoke(
                cli,
                [
                    "--backup", str(after_bp),
                    "--dry-run",
                    "playlists", "seed-upgrade-decisions",
                    "--before", str(before_bp),
                    "--playlist", "MASTER 1",
                    "--decisions-file", str(dec_path),
                ],
            )
            self.assertEqual(res_seed_dry.exit_code, 0, res_seed_dry.output)
            self.assertFalse(dec_path.exists())
            self.assertIn("recovered 2 swap(s)", res_seed_dry.output)

            # 2. Real seed recovers both t1_old->t1_new and stub t2_old->t2_new
            res_seed = runner.invoke(
                cli,
                [
                    "--backup", str(after_bp),
                    "playlists", "seed-upgrade-decisions",
                    "--before", str(before_bp),
                    "--playlist", "MASTER 1",
                    "--decisions-file", str(dec_path),
                ],
            )
            self.assertEqual(res_seed.exit_code, 0, res_seed.output)
            self.assertIn("stub metadata", res_seed.output)

            # 3. Inspect via `playlists upgrade-decisions --json`
            res_info = runner.invoke(
                cli,
                ["--json", "playlists", "upgrade-decisions", "--decisions-file", str(dec_path)],
            )
            self.assertEqual(res_info.exit_code, 0, res_info.output)
            info_json = json.loads(res_info.output)
            self.assertEqual(info_json["approvals"], 2)

            # 4. Sync upgrades to "Workout Subset" using BOTH decision memory + --from "MASTER 1" (0 API calls!)
            res_sync = runner.invoke(
                cli,
                [
                    "--backup", str(after_bp),
                    "playlists", "sync-upgrades", "Workout Subset",
                    "--from", "MASTER 1",
                    "--decisions-file", str(dec_path),
                ],
            )
            self.assertEqual(res_sync.exit_code, 0, res_sync.output)
            self.assertIn("Matched 2 from decision memory and 1 from 'MASTER 1'", res_sync.output)

            # Verify all 3 tracks in Workout Subset were upgraded AND kept their original added_at timestamps!
            reloaded = SpotifyLibrary.from_backup(after_bp, auto_save=False)
            items = reloaded.playlists.items(pl_subset)
            self.assertEqual(
                [it.uri for it in items],
                [t1_new["uri"], t2_new["uri"], t3_new["uri"]],
            )
            self.assertEqual(
                [it.added_at for it in items],
                ["2021-05-05T00:00:00Z", "2021-06-06T00:00:00Z", "2021-07-07T00:00:00Z"],
            )
            # And t3_old -> t3_new learned from --from was automatically recorded in decision memory!
            self.assertEqual(
                UpgradeDecisionStore(dec_path).get_approval(t3_old["uri"]).uri,  # type: ignore[union-attr]
                t3_new["uri"],
            )

            # 5. Clear via CLI
            res_clear = runner.invoke(
                cli,
                ["playlists", "upgrade-decisions", "--clear", "--yes", "--decisions-file", str(dec_path)],
            )
            self.assertEqual(res_clear.exit_code, 0, res_clear.output)
            self.assertEqual(UpgradeDecisionStore(dec_path).summary()["approvals"], 0)

    def test_batch_script_apply_auto_records_and_respects_decisions_flag(self) -> None:
        mod = _load_batch_script()
        parser = mod.build_parser()

        sp = FakeSpotipy()
        t_old = make_track("bt_old", "Song", "Art", album="Single", album_total_tracks=1)
        t_new = make_track("bt_new", "Song", "Art", album="LP", album_total_tracks=12)
        sp.catalog_tracks[t_old["id"]] = t_old
        sp.catalog_tracks[t_new["id"]] = t_new
        pl_id = sp.user_playlist_create(sp.user["id"], "Batch Mix")["id"]
        sp.playlist_add_items(pl_id, [t_old["uri"]])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bp = tmp_path / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            dec_path = tmp_path / "batch_decisions.json"
            rev_path = tmp_path / "rev.json"

            prop = AlbumUpgradeProposal(
                playlist_id=pl_id,
                position=0,
                current_item=_make_pi(0, Track.from_api(t_old)),
                current_album_tracks=1,
                candidate=Track.from_api(t_new),
                candidate_album_tracks=12,
                name_similarity=1.0,
                duration_diff_ms=0,
                requires_confirmation=False,
            )
            PlaylistsManager.save_upgrade_review(
                rev_path, pl_id, [prop], playlist_name="Batch Mix", scan_complete=True
            )
            args = parser.parse_args(
                [
                    "--review-file", str(rev_path),
                    "--backup-path", str(bp),
                    "--offline",
                    "--apply-auto",
                    "--decisions-file", str(dec_path),
                ]
            )
            self.assertEqual(mod.run_batch(args), 0)
            store = UpgradeDecisionStore(dec_path)
            self.assertEqual(store.get_approval(t_old["uri"]).uri, t_new["uri"])  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
