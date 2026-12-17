"""Tests for largest-album playlist track upgrading, similarity matching, and interactive prompts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from spotify_library import (
    AlbumUpgradeProposal,
    SpotifyLibrary,
    track_name_similarity,
)
from spotify_library.cli import CLIContext, cli
from tests.cli_helpers import capture_cli_tables
from tests.fake_spotipy import FakeSpotipy, make_track


class TestAlbumUpgrade(unittest.TestCase):
    def test_track_name_similarity_and_variant_guards(self) -> None:
        self.assertEqual(track_name_similarity("Around the World", "Around the World"), 1.0)
        self.assertGreaterEqual(
            track_name_similarity("Around the World", "Around the World - 2011 Remaster"),
            0.95,
        )
        # "Live Forever" has 'live' in the main title, not as a live-recording tag
        self.assertGreaterEqual(
            track_name_similarity("Live Forever", "Live Forever (Remastered)"),
            0.95,
        )
        # feat. / ft. tags and YYYY Stereo Mix suffixes should match core title
        self.assertGreaterEqual(
            track_name_similarity("Get Lucky", "Get Lucky (feat. Pharrell Williams)"),
            0.95,
        )
        self.assertGreaterEqual(
            track_name_similarity(
                "Get Lucky (feat. Pharrell Williams)",
                "Get Lucky (feat. Pharrell Williams & Nile Rodgers)",
            ),
            0.95,
        )
        self.assertGreaterEqual(
            track_name_similarity("Hey Jude", "Hey Jude - 2015 Stereo Mix"),
            0.95,
        )
        self.assertGreaterEqual(
            track_name_similarity("1999", "1999 - 2019 Remaster"),
            0.95,
        )
        # Radio edit, extended, and similar cut/length suffixes should match core title
        # (duration diff > 1s will still prompt the user before replacing)
        for variant in (
            "Around the World - Radio Edit",
            "Around the World (Extended)",
            "Around the World - Extended Mix",
            "Around the World (Edit)",
            "Around the World - Full Length",
            "Around the World - LP Version",
            'Around the World - 12" Version',
        ):
            self.assertGreaterEqual(
                track_name_similarity("Around the World", variant),
                0.95,
                msg=f"Expected high similarity for {variant!r}",
            )
        # Differing part / sequence numbers must be rejected
        self.assertEqual(
            track_name_similarity(
                "Another Brick in the Wall, Pt. 2",
                "Another Brick in the Wall, Pt. 1",
            ),
            0.0,
        )
        self.assertEqual(
            track_name_similarity("Track 1", "Track 2"),
            0.0,
        )
        self.assertEqual(
            track_name_similarity("Part I", "Part II"),
            0.0,
        )
        # Distinct recording variants must not match studio versions
        self.assertEqual(
            track_name_similarity("Around the World", "Around the World (Acoustic)"),
            0.0,
        )
        self.assertEqual(
            track_name_similarity("Around the World", "Around the World - Live at Bercy"),
            0.0,
        )
        self.assertEqual(
            track_name_similarity("Around the World", "Around the World (Club Remix)"),
            0.0,
        )

    def _build_fixture(self) -> tuple[FakeSpotipy, SpotifyLibrary]:
        sp = FakeSpotipy()

        # Position 0: Single (1 track, 200.0s) -> exact <=1s match on 16-track album AND 12-track album
        s0_single = make_track(
            "t0_single",
            name="Digital Love",
            artist="Daft Punk",
            album="Digital Love Single",
            duration_ms=200_000,
            album_type="single",
            album_total_tracks=1,
        )
        s0_std = make_track(
            "t0_std",
            name="Digital Love",
            artist="Daft Punk",
            album="Discovery",
            duration_ms=200_400,  # 400ms diff <= 1s
            album_type="album",
            album_total_tracks=12,
        )
        s0_deluxe = make_track(
            "t0_deluxe",
            name="Digital Love - Remastered",
            artist="Daft Punk",
            album="Discovery (Deluxe)",
            duration_ms=200_800,  # 800ms diff <= 1s, largest album (16 tracks)
            album_type="album",
            album_total_tracks=16,
        )
        s0_comp = make_track(
            "t0_comp",
            name="Digital Love",
            artist="Daft Punk",
            album="Giant Hits Compilation",
            duration_ms=200_000,
            album_type="compilation",
            album_total_tracks=40,
        )
        # Cover by another artist on a 50-track album (must NEVER match!)
        s0_cover = make_track(
            "t0_cover",
            name="Digital Love",
            artist="Random Cover Band",
            album="50 Covers",
            duration_ms=200_000,
            album_type="album",
            album_total_tracks=50,
        )
        # Acoustic variant on a 30-track album (must NEVER match!)
        s0_acoustic = make_track(
            "t0_acoustic",
            name="Digital Love (Acoustic)",
            artist="Daft Punk",
            album="Unplugged Box",
            duration_ms=200_000,
            album_type="album",
            album_total_tracks=30,
        )

        # Position 1: Single (2 tracks, 240.0s) -> larger album (14 tracks) has DIFFERENT duration (245.5s, diff 5.5s > 1s)
        s1_single = make_track(
            "t1_single",
            name="One More Time",
            artist="Daft Punk",
            album="One More Time Single",
            duration_ms=240_000,
            album_type="single",
            album_total_tracks=2,
        )
        s1_album_diff = make_track(
            "t1_album_diff",
            name="One More Time",
            artist="Daft Punk",
            album="Discovery Full",
            duration_ms=245_500,  # +5.5s -> requires prompt!
            album_type="album",
            album_total_tracks=14,
        )

        # Position 2: Already on the largest album (20 tracks) -> no upgrade needed
        s2_already_max = make_track(
            "t2_max",
            name="Voyager",
            artist="Daft Punk",
            album="Complete Works",
            duration_ms=227_000,
            album_type="album",
            album_total_tracks=20,
        )
        s2_smaller = make_track(
            "t2_small",
            name="Voyager",
            artist="Daft Punk",
            album="Voyager Single",
            duration_ms=227_000,
            album_type="single",
            album_total_tracks=1,
        )

        for t in (
            s0_single,
            s0_std,
            s0_deluxe,
            s0_comp,
            s0_cover,
            s0_acoustic,
            s1_single,
            s1_album_diff,
            s2_already_max,
            s2_smaller,
        ):
            sp.catalog_tracks[t["id"]] = t

        sp.seed_playlist(
            "pl_up",
            "Singles Mix",
            tracks=[s0_single, s1_single, s2_already_max],
        )
        sp.playlist_items_store["pl_up"][0]["added_at"] = "2020-05-01T00:00:00Z"
        sp.playlist_items_store["pl_up"][1]["added_at"] = "2021-06-01T00:00:00Z"
        sp.playlist_items_store["pl_up"][2]["added_at"] = "2022-07-01T00:00:00Z"
        return sp, SpotifyLibrary(sp)

    def test_auto_upgrade_largest_album_and_exclude_compilations(self) -> None:
        _, lib = self._build_fixture()

        # Default (exclude_compilations=True): t0_deluxe (16 tracks) wins over t0_std (12 tracks)
        # and t0_comp (40-track compilation) is excluded
        proposals = lib.playlists.find_album_upgrades("pl_up")
        self.assertEqual(len(proposals), 2)  # pos 0 (auto) and pos 1 (needs prompt); pos 2 skipped
        self.assertEqual(proposals[0].position, 0)
        self.assertEqual(proposals[0].candidate.id, "t0_deluxe")
        self.assertEqual(proposals[0].candidate_album_tracks, 16)
        self.assertFalse(proposals[0].requires_confirmation)

        self.assertEqual(proposals[1].position, 1)
        self.assertEqual(proposals[1].candidate.id, "t1_album_diff")
        self.assertTrue(proposals[1].requires_confirmation)
        self.assertEqual(proposals[1].duration_diff_ms, 5500)

        # Opting in (exclude_compilations=False): t0_comp (40 tracks) beats t0_deluxe (16 tracks)
        with_comp = lib.playlists.find_album_upgrades("pl_up", exclude_compilations=False)
        self.assertEqual(with_comp[0].candidate.id, "t0_comp")
        self.assertEqual(with_comp[0].candidate_album_tracks, 40)

    def test_upgrade_confirm_callback_accept_and_decline(self) -> None:
        _, lib = self._build_fixture()
        prompted: list[AlbumUpgradeProposal] = []

        def decline_mismatch(prop: AlbumUpgradeProposal) -> bool:
            prompted.append(prop)
            return False

        # Decline the >1s mismatch -> pos 0 auto-upgrades, pos 1 stays t1_single, pos 2 stays t2_max
        res = lib.playlists.upgrade_to_largest_albums(
            "pl_up",
            exclude_compilations=True,
            confirm_callback=decline_mismatch,
        )
        self.assertEqual(len(prompted), 1)
        self.assertEqual(prompted[0].position, 1)
        self.assertEqual(res.count, 1)
        self.assertEqual(
            [i.id for i in lib.playlists.items("pl_up")],
            ["t0_deluxe", "t1_single", "t2_max"],
        )

        # Now accept the >1s mismatch -> pos 1 upgrades to t1_album_diff in place
        res2 = lib.playlists.upgrade_to_largest_albums(
            "pl_up",
            exclude_compilations=True,
            confirm_callback=lambda p: True,
        )
        self.assertEqual(res2.count, 1)
        self.assertEqual(
            [i.id for i in lib.playlists.items("pl_up")],
            ["t0_deluxe", "t1_album_diff", "t2_max"],
        )

    def test_offline_upgrade_preserves_added_at_and_persists(self) -> None:
        _, live = self._build_fixture()
        # Add t0_deluxe to Liked Songs so it is indexed in the offline backup catalog
        live.tracks.add(["t0_deluxe"])

        with tempfile.TemporaryDirectory() as tmp:
            snap = live.backup.export_json(Path(tmp) / "library.json")
            offline = SpotifyLibrary.from_backup(snap)

            res = offline.playlists.upgrade_to_largest_albums(
                "pl_up", exclude_compilations=True
            )
            self.assertEqual(res.count, 1)

            reloaded = SpotifyLibrary.from_backup(snap)
            items = reloaded.playlists.items("pl_up")
            self.assertEqual(items[0].id, "t0_deluxe")
            self.assertEqual(items[0].added_at, "2020-05-01T00:00:00Z")

    def test_cli_interactive_prompt_for_duration_mismatch(self) -> None:
        _, lib = self._build_fixture()
        runner = CliRunner()
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=lib,
        )

        # User answers "y" to the duration-mismatch prompt -> both pos 0 and pos 1 upgrade!
        res = runner.invoke(
            cli,
            [
                "playlists",
                "upgrade-albums",
                "Singles Mix",
                "--exclude-compilations",
            ],
            obj=ctx_obj,
            input="y\n",
            catch_exceptions=False,
        )
        self.assertEqual(res.exit_code, 0)
        self.assertIn("Duration differs at position #1", res.output)
        self.assertEqual(
            [i.id for i in lib.playlists.items("pl_up")],
            ["t0_deluxe", "t1_album_diff", "t2_max"],
        )

    def test_exact_artist_set_rejects_featured_artist_remixes(self) -> None:
        sp = FakeSpotipy()
        orig = make_track(
            "t_solo",
            name="I think about it all the time",
            artist="Charli xcx",
            album="Brat (18 tracks)",
            duration_ms=135_900,
            album_total_tracks=18,
            explicit=True,
        )
        remix = make_track(
            "t_feat_bon_iver",
            name="I think about it all the time featuring bon iver",
            artist="Charli xcx",
            album="Brat and it's completely different (35 tracks)",
            duration_ms=200_000,
            album_total_tracks=35,
            explicit=True,
        )
        remix["artists"] = [
            {"id": "art_charli_xcx", "name": "Charli xcx"},
            {"id": "art_bon_iver", "name": "Bon Iver"},
        ]
        sp.catalog_tracks[orig["id"]] = orig
        sp.catalog_tracks[remix["id"]] = remix
        sp.seed_playlist("pl_brat", "Brat Mix", tracks=[orig])
        lib = SpotifyLibrary(sp)

        # Default exact_artists=True rejects the featured-artist remix
        self.assertEqual(lib.playlists.find_album_upgrades("pl_brat"), [])

        # Opting out (exact_artists=False) surfaces the featured-artist version as a duration mismatch
        relaxed = lib.playlists.find_album_upgrades("pl_brat", exact_artists=False)
        self.assertEqual(len(relaxed), 1)
        self.assertEqual(relaxed[0].candidate.id, "t_feat_bon_iver")
        self.assertTrue(relaxed[0].requires_confirmation)

    def test_match_explicit_preserves_explicit_and_clean_versions(self) -> None:
        sp = FakeSpotipy()
        orig_explicit = make_track(
            "t_exp",
            name="Sympathy is a knife",
            artist="Charli xcx",
            album="Brat (18 tracks)",
            duration_ms=151_000,
            album_total_tracks=18,
            explicit=True,
        )
        cand_clean = make_track(
            "t_clean_35",
            name="Sympathy is a knife",
            artist="Charli xcx",
            album="Brat Deluxe (Clean)",
            duration_ms=151_000,
            album_total_tracks=35,
            explicit=False,
        )
        cand_explicit = make_track(
            "t_exp_34",
            name="Sympathy is a knife",
            artist="Charli xcx",
            album="Brat Deluxe (Explicit)",
            duration_ms=151_000,
            album_total_tracks=34,
            explicit=True,
        )
        for t in (orig_explicit, cand_clean, cand_explicit):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl_exp", "Explicit Mix", tracks=[orig_explicit])
        lib = SpotifyLibrary(sp)

        # Default match_explicit=True picks the 34-track explicit album, skipping the 35-track clean one
        strict = lib.playlists.find_album_upgrades("pl_exp")
        self.assertEqual(len(strict), 1)
        self.assertEqual(strict[0].candidate.id, "t_exp_34")
        self.assertTrue(strict[0].candidate.explicit)

        # Opting out (match_explicit=False) allows the 35-track clean edition
        relaxed = lib.playlists.find_album_upgrades("pl_exp", match_explicit=False)
        self.assertEqual(len(relaxed), 1)
        self.assertEqual(relaxed[0].candidate.id, "t_clean_35")
        self.assertFalse(relaxed[0].candidate.explicit)

    def test_check_artist_albums_discovers_track_missed_by_search(self) -> None:
        from tests.fake_spotipy import make_album

        sp = FakeSpotipy()
        orig = make_track(
            "t_orig_18",
            name="I think about it all the time",
            artist="Charli xcx",
            album="Brat and it's the same",
            album_id="alb_18",
            duration_ms=135_900,
            album_total_tracks=18,
            explicit=True,
        )
        sp.catalog_tracks[orig["id"]] = orig
        sp.seed_playlist("pl_deep", "Deep Search", tracks=[orig])

        # Register the 35-track deluxe album ONLY under catalog_albums + catalog_album_tracks
        # (NOT in catalog_tracks, so /v1/search will NOT return it!)
        deluxe_album = make_album(
            "alb_35",
            name="Brat and it's completely different but also still brat",
            artist="Charli xcx",
            total_tracks=35,
            release_date="2024-10-11",
        )
        sp.catalog_albums["alb_35"] = deluxe_album

        # Spotify /v1/albums/{id}/tracks returns SimplifiedTrackObject (no nested `album` dict)
        simplified_track = {
            "id": "t_exact_35",
            "type": "track",
            "name": "I think about it all the time",
            "uri": "spotify:track:t_exact_35",
            "artists": [{"id": "art_charli_xcx", "name": "Charli xcx"}],
            "duration_ms": 135_900,
            "explicit": True,
            "track_number": 35,
            "disc_number": 2,
            "is_local": False,
        }
        sp.catalog_album_tracks["alb_35"] = [simplified_track]

        lib = SpotifyLibrary(sp)

        # With check_artist_albums=False, search alone misses t_exact_35
        self.assertEqual(
            lib.playlists.find_album_upgrades("pl_deep", check_artist_albums=False), []
        )

        # By default (check_artist_albums=True), artist_albums + album_tracks discovers and enriches it!
        found = lib.playlists.find_album_upgrades("pl_deep")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].candidate.id, "t_exact_35")
        self.assertEqual(found[0].candidate_album_tracks, 35)
        self.assertEqual(
            found[0].candidate.album_name,
            "Brat and it's completely different but also still brat",
        )
        self.assertFalse(found[0].requires_confirmation)

        # Also verify the CLI uses check_artist_albums=True by default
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
            [
                "playlists",
                "upgrade-albums",
                "Deep Search",
                "--search-limit",
                "20",
            ],
            obj=ctx_obj,
            catch_exceptions=False,
        )
        self.assertEqual(res.exit_code, 0)
        self.assertEqual([i.id for i in lib.playlists.items("pl_deep")], ["t_exact_35"])

    def test_save_review_and_from_review_workflow_zero_search_on_resume(self) -> None:
        import json

        sp, lib = self._build_fixture()
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp:
            review_file = Path(tmp) / "upgrade_review.json"
            ctx_obj = CLIContext(
                env_file=None,
                market=None,
                dry_run=False,
                read_only=False,
                as_json=False,
                library=lib,
            )

            # Step 1: Unattended scan + save review queue (no prompts, no mutations)
            with capture_cli_tables() as save_tables:
                res_save = runner.invoke(
                    cli,
                    [
                        "playlists",
                        "upgrade-albums",
                        "Singles Mix",
                        "--exclude-compilations",
                        "--save-review",
                        str(review_file),
                    ],
                    obj=ctx_obj,
                    catch_exceptions=False,
                )
            self.assertEqual(res_save.exit_code, 0)
            self.assertTrue(review_file.exists())
            self.assertIn("1 automatic upgrade(s) ready, 1 track(s) need your review", res_save.output)
            self.assertEqual(len(save_tables), 1)
            self.assertEqual(save_tables[0].title, "Saved Review Queue for 'Singles Mix' (1)")
            self.assertEqual(len(save_tables[0].rows), 1)

            # Playlist MUST NOT be modified during --save-review
            self.assertEqual(
                [i.id for i in lib.playlists.items("pl_up")],
                ["t0_single", "t1_single", "t2_max"],
            )

            saved_data = json.loads(review_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_data["auto_count"], 1)
            self.assertEqual(saved_data["review_count"], 1)
            self.assertEqual(saved_data["auto_upgrades"][0]["candidate"]["id"], "t0_deluxe")
            self.assertEqual(saved_data["needs_review"][0]["candidate"]["id"], "t1_album_diff")

            # Step 2: Resume from saved review file WITHOUT passing PLAYLIST_REF
            # Ensure search() is NEVER called during --from-review
            original_search = sp.search

            def _forbid_search(*args, **kwargs):
                raise AssertionError("search() must not be called when using --from-review")

            sp.search = _forbid_search  # type: ignore[method-assign]
            try:
                res_apply = runner.invoke(
                    cli,
                    [
                        "playlists",
                        "upgrade-albums",
                        "--from-review",
                        str(review_file),
                    ],
                    obj=ctx_obj,
                    input="y\n",
                    catch_exceptions=False,
                )
            finally:
                sp.search = original_search  # type: ignore[method-assign]

            self.assertEqual(res_apply.exit_code, 0)
            self.assertIn("Loaded review file for 'Singles Mix': 1 automatic upgrade(s) ready, 1 track(s) to review", res_apply.output)
            self.assertIn("[1/1] Duration differs at position #1", res_apply.output)
            self.assertEqual(
                [i.id for i in lib.playlists.items("pl_up")],
                ["t0_deluxe", "t1_album_diff", "t2_max"],
            )

    def test_interactive_upfront_summary_and_skip_remaining_with_q(self) -> None:
        sp, lib = self._build_fixture()
        # Add a second track needing review at position 3
        s3_single = make_track(
            "t3_single",
            name="Aerodynamic",
            artist="Daft Punk",
            album="Aerodynamic Single",
            duration_ms=200_000,
            album_type="single",
            album_total_tracks=1,
        )
        s3_album = make_track(
            "t3_album_diff",
            name="Aerodynamic",
            artist="Daft Punk",
            album="Discovery Extended",
            duration_ms=215_000,  # +15s -> needs review
            album_type="album",
            album_total_tracks=14,
        )
        sp.catalog_tracks["t3_single"] = s3_single
        sp.catalog_tracks["t3_album_diff"] = s3_album
        sp.playlist_items_store["pl_up"].append(
            {"added_at": "2023-01-01T00:00:00Z", "is_local": False, "track": s3_single}
        )

        runner = CliRunner()
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=lib,
        )

        # User sees 2 items to review, presses 'q' on [1/2] -> skips BOTH review items, still applies auto pos 0
        with capture_cli_tables() as tables:
            res = runner.invoke(
                cli,
                [
                    "playlists",
                    "upgrade-albums",
                    "Singles Mix",
                    "--exclude-compilations",
                ],
                obj=ctx_obj,
                input="q\n",
                catch_exceptions=False,
            )
        self.assertEqual(res.exit_code, 0)
        self.assertIn("1 automatic upgrade(s) ready, 2 track(s) to review", res.output)
        self.assertGreaterEqual(len(tables), 1)
        self.assertEqual(tables[0].title, "Tracks Queued for Review (2)")
        self.assertEqual(len(tables[0].rows), 2)
        self.assertIn("[1/2] Duration differs at position #1", res.output)
        self.assertNotIn("[2/2]", res.output)
        self.assertEqual(
            [i.id for i in lib.playlists.items("pl_up")],
            ["t0_deluxe", "t1_single", "t2_max", "t3_single"],
        )

    def test_live_review_counter_in_progress_bar(self) -> None:
        from contextlib import contextmanager

        sp, _ = self._build_fixture()
        descriptions: list[str] = []

        class _RecordingTask:
            def advance(self, amount: int = 1) -> None:
                pass

            def update(self, *, completed=None, total=None, description=None) -> None:
                if description is not None:
                    descriptions.append(description)

        class _RecordingProgress:
            @contextmanager
            def task(self, description: str, *, total=None, unit: str = "items"):
                descriptions.append(description)
                yield _RecordingTask()

        lib = SpotifyLibrary(sp, progress=_RecordingProgress())
        lib.playlists.find_album_upgrades("pl_up", exclude_compilations=True)

        self.assertIn("Scanning tracks (auto: 0, review: 0)", descriptions)
        self.assertTrue(any("(auto: 1, review: 0)" in d for d in descriptions))
        self.assertTrue(any("(auto: 1, review: 1)" in d for d in descriptions))
        self.assertEqual(descriptions[-1], "Scanned tracks (auto: 1, review: 1)")

    def test_full_album_skips_unrelated_artist_albums(self) -> None:
        from tests.fake_spotipy import make_album

        sp = FakeSpotipy()
        orig = make_track(
            "t_brat_18",
            name="Sympathy is a knife",
            artist="Charli xcx",
            album="Brat and it's the same",
            album_id="alb_brat_18",
            duration_ms=151_000,
            album_total_tracks=18,
            explicit=True,
        )
        sp.catalog_tracks[orig["id"]] = orig
        sp.seed_playlist("pl_smart", "Smart Check", tracks=[orig])

        # Add an unrelated larger album AND a related larger Brat deluxe album
        sp.catalog_albums["alb_unrelated"] = make_album(
            "alb_unrelated",
            name="Crash Anthology",
            artist="Charli xcx",
            total_tracks=30,
        )
        sp.catalog_albums["alb_brat_35"] = make_album(
            "alb_brat_35",
            name="Brat and it's completely different",
            artist="Charli xcx",
            total_tracks=35,
        )
        sp.catalog_album_tracks["alb_brat_35"] = [
            {
                "id": "t_brat_35",
                "type": "track",
                "name": "Sympathy is a knife",
                "uri": "spotify:track:t_brat_35",
                "artists": [{"id": "art_charli_xcx", "name": "Charli xcx"}],
                "duration_ms": 151_000,
                "explicit": True,
                "is_local": False,
            }
        ]

        fetched_album_ids: list[str] = []
        orig_album_tracks = sp.album_tracks

        def tracking_album_tracks(album_id: str, **kwargs):
            fetched_album_ids.append(album_id)
            return orig_album_tracks(album_id, **kwargs)

        sp.album_tracks = tracking_album_tracks  # type: ignore[assignment]
        lib = SpotifyLibrary(sp)
        found = lib.playlists.find_album_upgrades("pl_smart")

        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].candidate.id, "t_brat_35")
        # Unrelated "Crash Anthology" was NEVER fetched -> zero wasted API calls!
        self.assertEqual(fetched_album_ids, ["alb_brat_35"])

    def test_rate_limit_error_aborts_and_saves_partial_review(self) -> None:
        from spotify_library import RateLimitError

        class _Fake429(Exception):
            http_status = 429
            headers = {"Retry-After": "86155"}

        sp, lib = self._build_fixture()
        orig_search = sp.search
        call_num = [0]

        def rate_limited_on_second_track(**kwargs):
            call_num[0] += 1
            if call_num[0] >= 2:
                raise _Fake429("Too Many Requests")
            return orig_search(**kwargs)

        sp.search = rate_limited_on_second_track  # type: ignore[assignment]
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            review_file = Path(tmp) / "partial.json"
            ctx_obj = CLIContext(
                env_file=None,
                market=None,
                dry_run=False,
                read_only=False,
                as_json=False,
                library=lib,
            )
            with self.assertRaises(RateLimitError):
                runner.invoke(
                    cli,
                    [
                        "playlists",
                        "upgrade-albums",
                        "Singles Mix",
                        "--exclude-compilations",
                        "--save-review",
                        str(review_file),
                    ],
                    obj=ctx_obj,
                    catch_exceptions=False,
                )
            # Partial progress from track #0 was saved before aborting!
            self.assertTrue(review_file.exists())
            _, loaded, meta = lib.playlists.load_upgrade_review(review_file)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].candidate.id, "t0_deluxe")
            self.assertEqual(meta["auto_count"], 1)

    def test_max_current_tracks_skips_full_albums_with_zero_api_calls(self) -> None:
        _, lib = self._build_fixture()
        # Fixture: pos 0 = 1 track, pos 1 = 2 tracks, pos 2 = 20 tracks
        # Filter to <= 1 track -> only pos 0 is scanned (pos 1 and pos 2 skipped!)
        state: dict = {}
        found = lib.playlists.find_album_upgrades(
            "pl_up",
            exclude_compilations=True,
            max_current_album_tracks=1,
            scan_state=state,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].position, 0)
        self.assertEqual(found[0].candidate.id, "t0_deluxe")
        self.assertEqual(state["skipped_by_size"], 2)
        self.assertEqual(state["tracks_scanned_this_run"], 1)
        self.assertTrue(state["scan_complete"])

    def test_resumable_budgeted_scan_with_playlist_from_backup_and_sqlite_cache(self) -> None:
        sp, lib = self._build_fixture()
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            backup_file = lib.backup.export_json(tmp_path / "library.json")
            review_file = tmp_path / "master_review.json"
            cache_file = tmp_path / "upgrade_cache.sqlite"

            # Verify --playlist-from-backup NEVER calls playlist_items or current_user_playlists on live client
            def _forbid_playlist_fetch(*args, **kwargs):
                raise AssertionError("Playlist read should come from backup, not live API")

            orig_pl_items = sp.playlist_items
            orig_pl_list = sp.current_user_playlists
            sp.playlist_items = _forbid_playlist_fetch  # type: ignore[assignment]
            sp.current_user_playlists = _forbid_playlist_fetch  # type: ignore[assignment]
            try:
                ctx_obj = CLIContext(
                    env_file=None,
                    market=None,
                    dry_run=False,
                    read_only=False,
                    as_json=False,
                    offline=False,
                    backup_path=str(backup_file),
                    library=lib,
                )

                # Batch 1: cap to 1 API call -> scans pos 0 (t0_single -> t0_deluxe), pauses before pos 1!
                res1 = runner.invoke(
                    cli,
                    [
                        "--online",
                        "--backup",
                        str(backup_file),
                        "playlists",
                        "upgrade-albums",
                        "Singles Mix",
                        "--exclude-compilations",
                        "--no-check-artist-albums",
                        "--playlist-from-backup",
                        "--max-api-calls",
                        "1",
                        "--cache-file",
                        str(cache_file),
                        "--save-review",
                        str(review_file),
                        "--resume",
                    ],
                    obj=ctx_obj,
                    catch_exceptions=False,
                )
                self.assertEqual(res1.exit_code, 0)
                self.assertIn("Scan paused for 'Singles Mix'", res1.output)
                _, props1, meta1 = lib.playlists.load_upgrade_review(review_file)
                self.assertFalse(meta1["scan_complete"])
                self.assertEqual(meta1["last_scanned_position"], 0)
                self.assertEqual([p.candidate.id for p in props1], ["t0_deluxe"])

                # Batch 2: resume with generous budget -> finishes pos 1 & pos 2, merges proposals!
                res2 = runner.invoke(
                    cli,
                    [
                        "--online",
                        "--backup",
                        str(backup_file),
                        "playlists",
                        "upgrade-albums",
                        "Singles Mix",
                        "--exclude-compilations",
                        "--no-check-artist-albums",
                        "--playlist-from-backup",
                        "--max-api-calls",
                        "10",
                        "--cache-file",
                        str(cache_file),
                        "--save-review",
                        str(review_file),
                        "--resume",
                    ],
                    obj=ctx_obj,
                    catch_exceptions=False,
                )
                self.assertEqual(res2.exit_code, 0)
                self.assertIn("Scan complete for 'Singles Mix'", res2.output)
                _, props2, meta2 = lib.playlists.load_upgrade_review(review_file)
                self.assertTrue(meta2["scan_complete"])
                self.assertEqual(
                    [p.candidate.id for p in props2],
                    ["t0_deluxe", "t1_album_diff"],
                )

                # Batch 3: re-running --resume when already complete makes 0 API calls!
                calls_before = lib.quota.session_calls
                res3 = runner.invoke(
                    cli,
                    [
                        "--online",
                        "playlists",
                        "upgrade-albums",
                        "--save-review",
                        str(review_file),
                        "--resume",
                    ],
                    obj=ctx_obj,
                    catch_exceptions=False,
                )
                self.assertEqual(res3.exit_code, 0)
                self.assertIn("is already complete", res3.output)
                self.assertEqual(lib.quota.session_calls, calls_before)

                # Persistent SQLite cache check: a brand-new scan against a fresh client makes 0 search calls!
                fresh_lib = SpotifyLibrary(sp)
                orig_search = sp.search

                def _forbid_search(*args, **kwargs):
                    raise AssertionError("SQLite cache should serve all search results with 0 API calls")

                sp.search = _forbid_search  # type: ignore[assignment]
                try:
                    fresh_ctx = CLIContext(
                        env_file=None,
                        market=None,
                        dry_run=False,
                        read_only=False,
                        as_json=False,
                        offline=False,
                        backup_path=str(backup_file),
                        library=fresh_lib,
                    )
                    cached_review = tmp_path / "cached_review.json"
                    res_cached = runner.invoke(
                        cli,
                        [
                            "--online",
                            "--backup",
                            str(backup_file),
                            "playlists",
                            "upgrade-albums",
                            "Singles Mix",
                            "--exclude-compilations",
                            "--no-check-artist-albums",
                            "--playlist-from-backup",
                            "--cache-file",
                            str(cache_file),
                            "--save-review",
                            str(cached_review),
                        ],
                        obj=fresh_ctx,
                        catch_exceptions=False,
                    )
                    self.assertEqual(res_cached.exit_code, 0)
                    self.assertEqual(fresh_lib.quota.session_calls, 0)
                    self.assertIn("cache hits: 3", res_cached.output)
                finally:
                    sp.search = orig_search  # type: ignore[assignment]
            finally:
                sp.playlist_items = orig_pl_items  # type: ignore[assignment]
                sp.current_user_playlists = orig_pl_list  # type: ignore[assignment]

    def test_artist_albums_quota_exceeded_degrades_to_search_only(self) -> None:
        class _FakeQuota429(Exception):
            http_status = 429
            headers = {"Retry-After": "86155"}
            reason = "QUOTA_EXCEEDED"

        sp, lib = self._build_fixture()
        artist_calls = [0]

        def failing_artist_albums(*args, **kwargs):
            artist_calls[0] += 1
            raise _FakeQuota429("Too many requests")

        sp.artist_albums = failing_artist_albums  # type: ignore[assignment]
        state: dict = {}
        found = lib.playlists.find_album_upgrades(
            "pl_up", exclude_compilations=True, scan_state=state
        )

        # artist_albums failed once, disabled itself, and search STILL found both upgrades!
        self.assertEqual(artist_calls[0], 1)
        self.assertTrue(state["artist_albums_disabled"])
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0].candidate.id, "t0_deluxe")
        self.assertEqual(found[1].candidate.id, "t1_album_diff")

    def test_dec_2026_personal_api_compatibility(self) -> None:
        from spotify_library.models import Album, Playlist

        # Playlist.from_api supports Dec 2026 `items` key when `tracks` is absent
        pl = Playlist.from_api(
            {
                "id": "pl_new",
                "name": "Personal Playlist",
                "owner": {"id": "u1"},
                "items": {"total": 42},
            }
        )
        self.assertEqual(pl.total_tracks, 42)

        # Album.from_api captures restored `album_group`
        alb = Album.from_api(
            {
                "id": "alb_g",
                "name": "Comp",
                "album_type": "album",
                "album_group": "compilation",
                "total_tracks": 20,
            }
        )
        self.assertEqual(alb.album_group, "compilation")

        # ShowsManager.episodes filters audiobook chapters by default
        sp = FakeSpotipy()
        sp.catalog_show_episodes["show_mix"] = [
            {"id": "ep1", "type": "episode", "name": "Real Episode", "duration_ms": 1000},
            {"id": "ch1", "type": "chapter", "name": "Audiobook Chapter", "duration_ms": 2000},
        ]
        lib = SpotifyLibrary(sp)
        eps_only = lib.shows.episodes("show_mix")
        self.assertEqual([e.id for e in eps_only], ["ep1"])
        with_chapters = lib.shows.episodes("show_mix", include_chapters=True)
        self.assertEqual([e.id for e in with_chapters], ["ep1", "ch1"])

    def test_from_review_prunes_decided_items_preserves_deferred_and_scan_checkpoint(self) -> None:
        sp, lib = self._build_fixture()
        # Add two more review tracks at positions 3 and 4
        for idx, (tid, title) in enumerate([("t3", "Aerodynamic"), ("t4", "Voyager")], start=3):
            s = make_track(
                f"{tid}_single",
                name=title,
                artist="Daft Punk",
                album=f"{title} Single",
                duration_ms=200_000,
                album_type="single",
                album_total_tracks=1,
            )
            a = make_track(
                f"{tid}_album",
                name=title,
                artist="Daft Punk",
                album=f"{title} Deluxe",
                duration_ms=215_000,
                album_type="album",
                album_total_tracks=16,
            )
            sp.catalog_tracks[s["id"]] = s
            sp.catalog_tracks[a["id"]] = a
            sp.playlist_items_store["pl_up"].append(
                {"added_at": "2023-01-01T00:00:00Z", "is_local": False, "track": s}
            )

        proposals = lib.playlists.find_album_upgrades("pl_up", check_artist_albums=False)
        # 1 auto (pos 0) + 3 review (pos 1, 3, 4)
        self.assertEqual(sum(1 for p in proposals if not p.requires_confirmation), 1)
        self.assertEqual(sum(1 for p in proposals if p.requires_confirmation), 3)

        runner = CliRunner()
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=lib,
        )

        with tempfile.TemporaryDirectory() as tmp:
            review_file = Path(tmp) / "master1_pass1.json"
            lib.playlists.save_upgrade_review(
                review_file,
                "pl_up",
                proposals,
                playlist_name="Singles Mix",
                last_scanned_position=4,
                total_playlist_items=4942,
                scan_complete=False,
            )

            # 1. --dry-run must NOT modify review_file
            before_text = review_file.read_text(encoding="utf-8")
            res_dry = runner.invoke(
                cli,
                ["--dry-run", "playlists", "upgrade-albums", "--from-review", str(review_file)],
                obj=ctx_obj,
                input="y\nn\nq\n",
                catch_exceptions=False,
            )
            self.assertEqual(res_dry.exit_code, 0, res_dry.output)
            self.assertEqual(review_file.read_text(encoding="utf-8"), before_text)

            # 2. Interactive review: approve #1 (y), decline #3 (n), defer #4 (q)
            #    Auto (#0) + #1 (y) + #3 (n) should be pruned; #4 (q) stays queued; checkpoint preserved!
            res_apply = runner.invoke(
                cli,
                ["playlists", "upgrade-albums", "--from-review", str(review_file)],
                obj=ctx_obj,
                input="y\nn\nq\n",
                catch_exceptions=False,
            )
            self.assertEqual(res_apply.exit_code, 0, res_apply.output)
            self.assertIn("pruned 3 resolved item(s), 0 auto and 1 review remaining", res_apply.output)
            self.assertIn("checkpoint preserved at #4/4942", res_apply.output)

            _, rem_props, meta = lib.playlists.load_upgrade_review(review_file)
            self.assertEqual([p.position for p in rem_props], [4])
            self.assertEqual(meta["last_scanned_position"], 4)
            self.assertEqual(meta["total_playlist_items"], 4942)
            self.assertFalse(meta["scan_complete"])
            # Playlist has pos 0 (auto -> t0_deluxe, excluding compilation) and pos 1 (y) upgraded; pos 3 (n) and pos 4 (q) unchanged
            self.assertEqual(
                [i.id for i in lib.playlists.items("pl_up")],
                ["t0_deluxe", "t1_album_diff", "t2_max", "t3_single", "t4_single"],
            )

            # 3. prune_upgrade_review preserves new proposals & newer checkpoint appended concurrently
            extra_prop = proposals[0]  # reuse structure with a new position 99
            extra_dict = extra_prop.to_dict()
            extra_dict["position"] = 99
            from spotify_library.models import AlbumUpgradeProposal

            lib.playlists.save_upgrade_review(
                review_file,
                "pl_up",
                rem_props + [AlbumUpgradeProposal.from_dict(extra_dict)],
                playlist_name="Singles Mix",
                last_scanned_position=120,
                total_playlist_items=4942,
                scan_complete=False,
            )
            key_pos4 = (rem_props[0].position, rem_props[0].current_item.uri)
            prune_res = lib.playlists.prune_upgrade_review(review_file, {key_pos4})
            self.assertEqual(prune_res["removed"], 1)
            self.assertEqual(prune_res["last_scanned_position"], 120)
            _, after_props, after_meta = lib.playlists.load_upgrade_review(review_file)
            self.assertEqual([p.position for p in after_props], [99])
            self.assertEqual(after_meta["last_scanned_position"], 120)

    def test_compilations_excluded_by_default_and_filtered_from_saved_review(self) -> None:
        from click.testing import CliRunner
        from spotify_library.cli import CLIContext, cli
        from spotify_library.models import AlbumUpgradeProposal, PlaylistItem, Track

        sp = FakeSpotipy()
        # Track 0: only larger version is a compilation -> must NOT upgrade by default
        s0 = make_track(
            "s0_single",
            name="Neon Sky",
            artist="Starlight",
            album="Neon Sky - Single",
            duration_ms=200_000,
            album_type="single",
            album_total_tracks=1,
            album_id="alb_s0",
        )
        c0 = make_track(
            "c0_comp",
            name="Neon Sky",
            artist="Starlight",
            album="Best Hits 2026",
            duration_ms=200_000,
            album_type="compilation",
            album_total_tracks=50,
            album_id="alb_c0",
        )
        # Track 1: saved review had a compilation (duration diff) + a studio exact alt
        s1 = make_track(
            "s1_single",
            name="Solar Wind",
            artist="Starlight",
            album="Solar Wind - Single",
            duration_ms=210_000,
            album_type="single",
            album_total_tracks=1,
            album_id="alb_s1",
        )
        c1_comp_diff = make_track(
            "c1_comp_diff",
            name="Solar Wind",
            artist="Starlight",
            album="Mega Mix Vol 9",
            duration_ms=225_000,
            album_type="compilation",
            album_total_tracks=45,
            album_id="alb_c1_comp",
        )
        c1_studio_exact = make_track(
            "c1_studio_exact",
            name="Solar Wind",
            artist="Starlight",
            album="Starlight LP",
            duration_ms=210_100,
            album_type="album",
            album_total_tracks=14,
            album_id="alb_c1_lp",
        )
        for t in (s0, c0, s1, c1_comp_diff, c1_studio_exact):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl_comp", "Comp Test", tracks=[s0, s1])
        lib = SpotifyLibrary(sp)

        # Default scan excludes compilations: pos 0 skipped, pos 1 upgrades to studio album
        default_props = lib.playlists.find_album_upgrades("pl_comp")
        self.assertEqual([p.position for p in default_props], [1])
        self.assertEqual(default_props[0].candidate.id, "c1_studio_exact")
        self.assertFalse(default_props[0].requires_confirmation)

        # Simulate a legacy review JSON saved BEFORE compilations were excluded by default:
        # pos 0 -> compilation only (c0_comp)
        # pos 1 -> compilation primary (c1_comp_diff) with studio exact_duration_alternative (c1_studio_exact)
        legacy_proposals = [
            AlbumUpgradeProposal(
                playlist_id="pl_comp",
                position=0,
                current_item=PlaylistItem(
                    position=0,
                    added_at=None,
                    added_by=None,
                    is_local=False,
                    item_type="track",
                    track=Track.from_api(s0),
                ),
                current_album_tracks=1,
                candidate=Track.from_api(c0),
                candidate_album_tracks=50,
                name_similarity=1.0,
                duration_diff_ms=0,
                requires_confirmation=False,
            ),
            AlbumUpgradeProposal(
                playlist_id="pl_comp",
                position=1,
                current_item=PlaylistItem(
                    position=1,
                    added_at=None,
                    added_by=None,
                    is_local=False,
                    item_type="track",
                    track=Track.from_api(s1),
                ),
                current_album_tracks=1,
                candidate=Track.from_api(c1_comp_diff),
                candidate_album_tracks=45,
                name_similarity=1.0,
                duration_diff_ms=15_000,
                requires_confirmation=True,
                exact_duration_alternative=Track.from_api(c1_studio_exact),
                exact_duration_alternative_tracks=14,
            ),
        ]

        runner = CliRunner()
        ctx_obj = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=False,
            library=lib,
        )

        with tempfile.TemporaryDirectory() as tmp:
            review_file = Path(tmp) / "legacy_review.json"
            lib.playlists.save_upgrade_review(
                review_file,
                "pl_comp",
                legacy_proposals,
                playlist_name="Comp Test",
                last_scanned_position=1,
                total_playlist_items=2,
                scan_complete=True,
            )

            # Applying --from-review with default --exclude-compilations:
            # - pos 0 (compilation only) is excluded & pruned, track stays s0_single
            # - pos 1 promotes non-compilation exact alternative (c1_studio_exact) to auto-upgrade!
            res = runner.invoke(
                cli,
                ["playlists", "upgrade-albums", "--from-review", str(review_file)],
                obj=ctx_obj,
                catch_exceptions=False,
            )
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertIn("Excluded 1 compilation candidate(s)", res.output)
            self.assertEqual(
                [i.id for i in lib.playlists.items("pl_comp")],
                ["s0_single", "c1_studio_exact"],
            )
            # Both pos 0 (filtered compilation) and pos 1 (applied) are pruned from review_file
            _, rem_props, _ = lib.playlists.load_upgrade_review(review_file)
            self.assertEqual(rem_props, [])

            # Verify --include-compilations opts back in when explicitly passed
            with capture_cli_tables() as inc_tables:
                res_inc = runner.invoke(
                    cli,
                    [
                        "--dry-run",
                        "playlists",
                        "upgrade-albums",
                        "Comp Test",
                        "--include-compilations",
                        "--no-cache",
                        "--no-prompt",
                    ],
                    obj=ctx_obj,
                    catch_exceptions=False,
                )
            self.assertEqual(res_inc.exit_code, 0, res_inc.output)
            self.assertEqual(len(inc_tables), 1)
            new_albums = inc_tables[0].column_values("New Album (tracks)")
            self.assertTrue(any("Best Hits 2026" in album for album in new_albums))

        # Verify batch runner defaults --exclude-compilations to True and supports --no-exclude-compilations
        import importlib.util

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "upgrade_playlist_batch.py"
        spec = importlib.util.spec_from_file_location("upgrade_playlist_batch", script_path)
        assert spec is not None and spec.loader is not None
        batch_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(batch_mod)
        parser = batch_mod.build_parser()
        default_args = parser.parse_args(["--review-file", "r.json"])
        self.assertTrue(default_args.exclude_compilations)
        opt_out_args = parser.parse_args(["--review-file", "r.json", "--no-exclude-compilations"])
        self.assertFalse(opt_out_args.exclude_compilations)


if __name__ == "__main__":
    unittest.main()
