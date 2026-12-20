"""Unit tests for the playlist splitting & categorization engine and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from click.testing import CliRunner

from spotify_library import (
    Artist,
    DailyBudgetLedger,
    QuotaTracker,
    SpotifyLibrary,
    UpgradeLookupCache,
    classify_macro_genres,
    classify_mood,
    load_metadata_csv,
    load_split_rules,
    sample_rules_template,
)
from spotify_library.cli import cli
from spotify_library.exceptions import DailyBudgetExceededError, RateLimitError
from spotify_library.models import Track
from spotify_library.splitter import TrackMetadata
from tests.fake_spotipy import FakeSpotipy, make_artist, make_track


def _mk_track(
    track_id: str,
    name: str,
    artist: str,
    *,
    artist_id: str,
    **kwargs: Any,
) -> dict[str, Any]:
    tr = make_track(track_id, name, artist, **kwargs)
    tr["artists"][0]["id"] = artist_id
    return tr


def _seed_master_playlist(sp: FakeSpotipy) -> str:
    """Build a diverse test playlist with rich artist/genre/date/popularity/duration metadata."""
    artists = [
        make_artist("ar_dnb", "Fox Stevenson", genres=["liquid funk", "drum and bass"]),
        make_artist("ar_metal", "Bring Me The Horizon", genres=["metalcore", "alternative metal"]),
        make_artist("ar_pop", "Dua Lipa", genres=["dance pop", "uk pop"]),
        make_artist("ar_lofi", "ChilledCow", genres=["lo-fi beats", "chillhop"]),
        make_artist("ar_rock", "Queen", genres=["classic rock", "glam rock"]),
        make_artist("ar_ost", "Jeremy Soule", genres=["video game music", "soundtrack"]),
    ]
    for art in artists:
        sp.catalog_artists[art["id"]] = art
        sp.followed_artists.append(art)

    tracks = [
        _mk_track(
            "t_dnb1",
            "Bruises",
            "Fox Stevenson",
            artist_id="ar_dnb",
            album="Killjoy",
            album_id="alb1",
            album_type="album",
            album_total_tracks=13,
            release_date="2019-10-18",
            duration_ms=215_000,
            explicit=False,
            popularity=62,
        ),
        _mk_track(
            "t_dnb2",
            "Dreamland (VIP)",
            "Fox Stevenson",
            artist_id="ar_dnb",
            album="Dreamland",
            album_id="alb2",
            album_type="single",
            album_total_tracks=1,
            release_date="2021-04-02",
            duration_ms=250_000,
            explicit=False,
            popularity=54,
        ),
        _mk_track(
            "t_metal",
            "Shadow Moses",
            "Bring Me The Horizon",
            artist_id="ar_metal",
            album="Sempiternal",
            album_id="alb3",
            album_type="album",
            album_total_tracks=11,
            release_date="2013-04-01",
            duration_ms=243_000,
            explicit=True,
            popularity=78,
        ),
        _mk_track(
            "t_pop",
            "Levitating",
            "Dua Lipa",
            artist_id="ar_pop",
            album="Future Nostalgia",
            album_id="alb4",
            album_type="album",
            album_total_tracks=11,
            release_date="2020-03-27",
            duration_ms=203_000,
            explicit=False,
            popularity=88,
        ),
        _mk_track(
            "t_lofi",
            "Midnight Rain (Acoustic)",
            "ChilledCow",
            artist_id="ar_lofi",
            album="Chill Sessions",
            album_id="alb5",
            album_type="compilation",
            album_total_tracks=20,
            release_date="2025-02-14",
            duration_ms=130_000,
            explicit=False,
            popularity=22,
        ),
        _mk_track(
            "t_rock",
            "Bohemian Rhapsody",
            "Queen",
            artist_id="ar_rock",
            album="A Night at the Opera",
            album_id="alb6",
            album_type="album",
            album_total_tracks=12,
            release_date="1975-11-21",
            duration_ms=354_000,
            explicit=False,
            popularity=85,
        ),
        _mk_track(
            "t_ost",
            "Secunda",
            "Jeremy Soule",
            artist_id="ar_ost",
            album="Skyrim OST",
            album_id="alb7",
            album_type="album",
            album_total_tracks=53,
            release_date="2011-11-11",
            duration_ms=450_000,
            explicit=False,
            popularity=66,
        ),
    ]
    # Add a co-artist on t_dnb2 to test --all-artists
    tracks[1]["artists"].append({"id": "ar_pop", "name": "Dua Lipa"})

    for tr in tracks:
        sp.catalog_tracks[tr["id"]] = tr

    pl_id = sp.user_playlist_create(sp.user["id"], "MASTER 1")["id"]
    added_dates = [
        "2020-05-01T12:00:00Z",
        "2021-06-15T12:00:00Z",
        "2019-03-10T12:00:00Z",
        "2022-01-20T12:00:00Z",
        "2025-03-01T12:00:00Z",
        "2018-08-08T12:00:00Z",
        "2020-11-30T12:00:00Z",
    ]
    sp.playlist_items_store[pl_id] = [
        {
            "added_at": ts,
            "added_by": {"id": sp.user["id"]},
            "is_local": False,
            "track": tr,
        }
        for tr, ts in zip(tracks, added_dates)
    ]
    # Also include 1 local file and 1 episode to verify they are cleanly skipped
    sp.playlist_items_store[pl_id].append(
        {
            "added_at": "2023-01-01T00:00:00Z",
            "added_by": {"id": sp.user["id"]},
            "is_local": True,
            "track": {
                "id": "",
                "type": "track",
                "name": "Local Demo",
                "uri": "spotify:local:Me:Demo:Local+Demo:180",
                "artists": [{"name": "Me"}],
                "album": {"name": "Demo"},
                "duration_ms": 180_000,
                "is_local": True,
            },
        }
    )
    sp.playlist_items_store[pl_id].append(
        {
            "added_at": "2023-01-02T00:00:00Z",
            "added_by": {"id": sp.user["id"]},
            "is_local": False,
            "track": {
                "id": "ep_1",
                "type": "episode",
                "name": "Podcast Ep 1",
                "uri": "spotify:episode:ep_1",
                "show": {"id": "sh_1", "name": "My Show"},
                "duration_ms": 1_200_000,
            },
        }
    )
    sp.playlists[pl_id]["tracks"]["total"] = len(sp.playlist_items_store[pl_id])
    return pl_id


class TestPlaylistSplitterUnit(unittest.TestCase):
    def test_macro_genre_and_mood_classifiers(self) -> None:
        self.assertEqual(classify_macro_genres(["liquid funk", "drum and bass"]), ["Drum & Bass"])
        self.assertEqual(classify_macro_genres(["metalcore", "alternative metal"]), ["Metal"])
        self.assertEqual(classify_macro_genres(["pop punk"]), ["Punk / Emo"])
        self.assertEqual(classify_macro_genres(["dance pop", "uk pop"]), ["Pop"])
        self.assertEqual(classify_macro_genres(["obscure microtag"]), ["Other"])
        self.assertEqual(classify_macro_genres([]), [])

        # Mood from real audio features (Exportify style)
        t = Track(id="t1", name="Song", uri="spotify:track:t1")
        self.assertIn(
            "High Energy",
            classify_mood(t, genres=[], meta=TrackMetadata(energy=0.9, valence=0.7, tempo=174.0)),
        )
        self.assertIn(
            "Dark / Intense",
            classify_mood(t, genres=[], meta=TrackMetadata(energy=0.85, valence=0.2)),
        )
        self.assertIn(
            "Focus / Instrumental",
            classify_mood(t, genres=[], meta=TrackMetadata(energy=0.3, valence=0.4, instrumentalness=0.85)),
        )
        self.assertIn(
            "Melancholic / Sad",
            classify_mood(t, genres=[], meta=TrackMetadata(energy=0.35, valence=0.15)),
        )
        self.assertEqual(
            classify_mood(t, genres=[], meta=TrackMetadata(mood="Late Night Drive")),
            ["Late Night Drive"],
        )

        # Offline mood fallback from title cues + genres
        t_ac = Track(id="t2", name="My Song (Acoustic)", uri="spotify:track:t2")
        self.assertEqual(classify_mood(t_ac, genres=[]), ["Chill / Mellow"])
        self.assertEqual(classify_mood(t, genres=["metalcore"])[0], "Dark / Intense")

    def test_all_built_in_split_modes_on_offline_backup(self) -> None:
        sp = FakeSpotipy()
        _seed_master_playlist(sp)

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            lib = SpotifyLibrary.from_backup(bp, auto_save=False)

            # 1. Artist (primary vs all_artists)
            plan_art = lib.playlists.plan_split("MASTER 1", by="artist")
            self.assertEqual(plan_art.eligible_items, 7)
            self.assertEqual(plan_art.skipped_local, 1)
            self.assertEqual(plan_art.skipped_episodes, 1)
            counts_art = {b.category: b.count for b in plan_art.buckets}
            self.assertEqual(counts_art["Fox Stevenson"], 2)
            self.assertEqual(counts_art["Dua Lipa"], 1)

            plan_all_art = lib.playlists.plan_split("MASTER 1", by="artist", all_artists=True)
            counts_all = {b.category: b.count for b in plan_all_art.buckets}
            self.assertEqual(counts_all["Dua Lipa"], 2)  # own track + co-artist on Dreamland

            # 2. Macro-genre (from local backup followed_artists — 0 API calls!)
            plan_genre = lib.playlists.plan_split("MASTER 1", by="genre")
            self.assertEqual(plan_genre.artists_with_genres, 6)
            self.assertEqual(plan_genre.unique_artists, 6)
            genre_map = {b.category: [it.id for it in b.items] for b in plan_genre.buckets}
            self.assertEqual(genre_map["Drum & Bass"], ["t_dnb1", "t_dnb2"])
            self.assertEqual(genre_map["Metal"], ["t_metal"])
            self.assertEqual(genre_map["Pop"], ["t_pop"])
            self.assertEqual(genre_map["Electronic / EDM"], ["t_lofi"])
            self.assertEqual(genre_map["Rock"], ["t_rock"])
            self.assertEqual(genre_map["Soundtrack / Game"], ["t_ost"])

            # 3. Subgenre
            plan_sub = lib.playlists.plan_split("MASTER 1", by="subgenre", multi_assign=True)
            sub_cats = {b.category for b in plan_sub.buckets}
            self.assertIn("Liquid Funk", sub_cats)
            self.assertIn("Drum And Bass", sub_cats)

            # 4. Mood (offline genre + title cues)
            plan_mood = lib.playlists.plan_split("MASTER 1", by="mood")
            mood_map = {b.category: [it.id for it in b.items] for b in plan_mood.buckets}
            self.assertIn("t_metal", mood_map.get("Dark / Intense", []))
            self.assertIn("t_lofi", mood_map.get("Chill / Mellow", []))
            self.assertIn("t_ost", mood_map.get("Focus / Instrumental", []))

            # 5. Decade, Year, Age
            plan_dec = lib.playlists.plan_split("MASTER 1", by="decade")
            self.assertEqual([b.category for b in plan_dec.buckets], ["1970s", "2010s", "2020s"])
            plan_yr = lib.playlists.plan_split("MASTER 1", by="year")
            self.assertIn("1975", {b.category for b in plan_yr.buckets})
            plan_age = lib.playlists.plan_split("MASTER 1", by="age", reference_year=2026)
            age_map = {b.category: [it.id for it in b.items] for b in plan_age.buckets}
            self.assertEqual(age_map["Brand New (0-1y)"], ["t_lofi"])
            self.assertEqual(age_map["Vintage (30y+)"], ["t_rock"])

            # 6. Added-year, Added-decade, Added-month
            plan_ay = lib.playlists.plan_split("MASTER 1", by="added-year")
            self.assertEqual(
                [b.category for b in plan_ay.buckets],
                ["2018", "2019", "2020", "2021", "2022", "2025"],
            )
            plan_ad = lib.playlists.plan_split("MASTER 1", by="added-decade")
            self.assertEqual([b.category for b in plan_ad.buckets], ["2010s", "2020s"])
            plan_am = lib.playlists.plan_split("MASTER 1", by="added-month")
            self.assertIn("2020-05", {b.category for b in plan_am.buckets})

            # 7. Popularity, Duration, Explicit, Album-Type
            plan_pop = lib.playlists.plan_split("MASTER 1", by="popularity")
            pop_map = {b.category: [it.id for it in b.items] for b in plan_pop.buckets}
            self.assertEqual(set(pop_map["Mainstream (75+)"]), {"t_metal", "t_pop", "t_rock"})
            self.assertEqual(pop_map["Deep Cuts (<25)"], ["t_lofi"])

            plan_dur = lib.playlists.plan_split("MASTER 1", by="duration")
            dur_map = {b.category: [it.id for it in b.items] for b in plan_dur.buckets}
            self.assertEqual(dur_map["Short (<2:30)"], ["t_lofi"])
            self.assertEqual(dur_map["Epic (7:00+)"], ["t_ost"])

            plan_exp = lib.playlists.plan_split("MASTER 1", by="explicit")
            exp_map = {b.category: b.count for b in plan_exp.buckets}
            self.assertEqual(exp_map, {"Clean": 6, "Explicit": 1})

            plan_at = lib.playlists.plan_split("MASTER 1", by="album-type")
            at_map = {b.category: b.count for b in plan_at.buckets}
            self.assertEqual(at_map, {"Album": 5, "Compilation": 1, "Single": 1})

    def test_min_tracks_max_playlists_other_bucket_and_filters(self) -> None:
        sp = FakeSpotipy()
        _seed_master_playlist(sp)
        lib = SpotifyLibrary(sp)

        # min_tracks=2 with other_bucket collapses 1-track artists into "Other Artists"
        plan = lib.playlists.plan_split(
            "MASTER 1",
            by="artist",
            min_tracks=2,
            other_bucket="Other Artists",
            name_template="{source} [{category}]",
        )
        cats = {b.category: (b.playlist_name, b.count) for b in plan.buckets}
        self.assertEqual(cats["Fox Stevenson"], ("MASTER 1 [Fox Stevenson]", 2))
        self.assertEqual(cats["Other Artists"], ("MASTER 1 [Other Artists]", 5))

        # max_playlists=2 caps output to top 2 largest buckets
        plan_cap = lib.playlists.plan_split("MASTER 1", by="decade", max_playlists=2)
        self.assertEqual(len(plan_cap.buckets), 2)
        self.assertEqual({b.category for b in plan_cap.buckets}, {"2010s", "2020s"})

        # only & exclude filters
        plan_only = lib.playlists.plan_split("MASTER 1", by="decade", only=["1970s", "2020s"])
        self.assertEqual([b.category for b in plan_only.buckets], ["1970s", "2020s"])
        plan_excl = lib.playlists.plan_split("MASTER 1", by="decade", exclude=["1970s"])
        self.assertEqual([b.category for b in plan_excl.buckets], ["2010s", "2020s"])

    def test_exportify_csv_and_custom_json_rules(self) -> None:
        sp = FakeSpotipy()
        _seed_master_playlist(sp)
        lib = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "exportify.csv"
            csv_path.write_text(
                "Track URI,Track Name,Artist Genres,Energy,Valence,Danceability,Acousticness,Instrumentalness,Tempo\n"
                "spotify:track:t_dnb1,Bruises,\"drum and bass,liquid funk\",0.92,0.75,0.62,0.02,0.01,174.0\n"
                "spotify:track:t_lofi,Midnight Rain,lo-fi beats,0.22,0.35,0.50,0.85,0.80,82.0\n"
                "spotify:track:t_metal,Shadow Moses,metalcore,0.95,0.18,0.40,0.01,0.00,145.0\n",
                encoding="utf-8",
            )
            meta = load_metadata_csv(csv_path)
            self.assertAlmostEqual(meta["t_dnb1"].tempo or 0.0, 174.0)

            # Mood split using real Exportify audio features
            plan_mood = lib.playlists.plan_split(
                "MASTER 1",
                by="mood",
                metadata_csv=csv_path,
                only=["High Energy", "Dark / Intense", "Focus / Instrumental"],
            )
            mood_map = {b.category: [it.id for it in b.items] for b in plan_mood.buckets}
            self.assertIn("t_dnb1", mood_map["High Energy"])
            self.assertIn("t_metal", mood_map["Dark / Intense"])
            self.assertIn("t_lofi", mood_map["Focus / Instrumental"])

            # Custom JSON rules combining audio features, year ranges, explicit, and unmatched_bucket
            rules_path = tmp_path / "rules.json"
            rules_payload = {
                "unmatched_bucket": "Everything Else",
                "rules": [
                    {
                        "name": "Fast High-Energy",
                        "description": "Fast bangers >= 140 BPM",
                        "energy_min": 0.85,
                        "tempo_min": 140,
                    },
                    {
                        "name": "Classic Pre-2000",
                        "year_max": 1999,
                    },
                ],
            }
            rules_path.write_text(json.dumps(rules_payload), encoding="utf-8")
            loaded_rules, unmatched = load_split_rules(rules_path)
            self.assertEqual(len(loaded_rules), 2)
            self.assertEqual(unmatched, "Everything Else")

            plan_rules = lib.playlists.plan_split(
                "MASTER 1",
                by="rules",
                rules_path=rules_path,
                metadata_csv=csv_path,
            )
            rmap = {b.category: [it.id for it in b.items] for b in plan_rules.buckets}
            self.assertEqual(rmap["Fast High-Energy"], ["t_dnb1", "t_metal"])
            self.assertEqual(rmap["Classic Pre-2000"], ["t_rock"])
            self.assertEqual(len(rmap["Everything Else"]), 4)

    def test_split_execution_existing_policies_timestamps_and_deferred_save(self) -> None:
        sp = FakeSpotipy()
        _seed_master_playlist(sp)

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            lib = SpotifyLibrary.from_backup(bp, auto_save=True)

            # Dry run makes no mutations
            res_dry = lib.playlists.split("MASTER 1", by="decade", dry_run=True)
            self.assertTrue(res_dry.dry_run)
            self.assertEqual(len(res_dry.details["created"]), 3)
            self.assertEqual(len(lib.playlists.list()), 1)

            # Real offline split creates 3 decade playlists and preserves original added_at!
            res = lib.playlists.split(
                "MASTER 1",
                by="decade",
                sort_by="added_at",
                preserve_timestamps=True,
            )
            self.assertFalse(res.dry_run)
            self.assertEqual(len(res.details["created"]), 3)

            # Reload from disk to verify persistence and preserved timestamps
            reloaded = SpotifyLibrary.from_backup(bp, auto_save=True)
            pl_2010s = reloaded.playlists.resolve_playlist("MASTER 1 - 2010s")
            items_2010s = reloaded.playlists.items(pl_2010s.id)
            self.assertEqual([it.id for it in items_2010s], ["t_metal", "t_dnb1", "t_ost"])
            self.assertEqual(items_2010s[0].added_at, "2019-03-10T12:00:00Z")
            self.assertEqual(items_2010s[1].added_at, "2020-05-01T12:00:00Z")

            # Re-running with existing_policy='skip' skips all 3
            res_skip = reloaded.playlists.split("MASTER 1", by="decade", existing_policy="skip")
            self.assertEqual(len(res_skip.details["skipped_existing"]), 3)
            self.assertEqual(len(res_skip.details["created"]), 0)

            # Re-running with existing_policy='replace' updates existing playlists in place
            res_rep = reloaded.playlists.split(
                "MASTER 1", by="decade", existing_policy="replace", reverse=True
            )
            self.assertEqual(len(res_rep.details["replaced"]), 3)
            items_rev = reloaded.playlists.items(pl_2010s.id)
            self.assertEqual([it.id for it in items_rev], ["t_ost", "t_metal", "t_dnb1"])

            # existing_policy='append' adds only new tracks (0 duplicates)
            res_app = reloaded.playlists.split("MASTER 1", by="decade", existing_policy="append")
            self.assertEqual(len(res_app.details["appended"]), 3)
            self.assertEqual(len(reloaded.playlists.items(pl_2010s.id)), 3)

            # existing_policy='create-new' creates fresh playlists even if names match
            before_count = len(reloaded.playlists.list())
            res_new = reloaded.playlists.split(
                "MASTER 1", by="decade", only=["1970s"], existing_policy="create-new"
            )
            self.assertEqual(len(res_new.details["created"]), 1)
            self.assertEqual(len(reloaded.playlists.list()), before_count + 1)

    def test_online_artist_genre_enrichment_with_sqlite_cache_and_budget_cap(self) -> None:
        sp = FakeSpotipy()
        # Seed tracks whose artists are NOT in followed_artists (simulating online enrichment)
        a_freq = make_artist("ar_freq", "Frequent Artist", genres=["drum and bass"])
        a_rare = make_artist("ar_rare", "Rare Artist", genres=["indie rock"])
        sp.catalog_artists[a_freq["id"]] = a_freq
        sp.catalog_artists[a_rare["id"]] = a_rare

        t1 = _mk_track("t1", "Song 1", "Frequent Artist", artist_id="ar_freq")
        t2 = _mk_track("t2", "Song 2", "Frequent Artist", artist_id="ar_freq")
        t3 = _mk_track("t3", "Song 3", "Rare Artist", artist_id="ar_rare")
        for tr in (t1, t2, t3):
            sp.catalog_tracks[tr["id"]] = tr
        pl_id = sp.user_playlist_create(sp.user["id"], "Enrich Me")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"], t2["uri"], t3["uri"]])

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.sqlite"
            with UpgradeLookupCache(cache_path) as cache:
                lib = SpotifyLibrary(sp, daily_budget=False, min_interval=0.0)
                # Cap to 1 API call -> fetches ar_freq (2 tracks) first and stops early!
                plan1 = lib.playlists.plan_split(
                    "Enrich Me",
                    by="genre",
                    lookup_cache=cache,
                    fetch_artist_genres=True,
                    max_api_calls=1,
                )
                self.assertEqual(plan1.artist_genres_fetched, 1)
                self.assertTrue(plan1.artist_genres_stopped_early)
                self.assertIsNotNone(cache.get_artist("ar_freq"))
                self.assertIsNone(cache.get_artist("ar_rare"))
                cats1 = {b.category: b.count for b in plan1.buckets}
                self.assertEqual(cats1, {"Drum & Bass": 2, "Unknown": 1})

                # Second run with max_api_calls=1 uses cached ar_freq and fetches ar_rare!
                plan2 = lib.playlists.plan_split(
                    "Enrich Me",
                    by="genre",
                    lookup_cache=cache,
                    fetch_artist_genres=True,
                    max_api_calls=1,
                )
                self.assertEqual(plan2.artist_genres_fetched, 1)
                self.assertFalse(plan2.artist_genres_stopped_early)
                cats2 = {b.category: b.count for b in plan2.buckets}
                self.assertEqual(cats2, {"Drum & Bass": 2, "Indie / Alternative": 1})

                # Third run makes 0 artist fetches because both are cached!
                plan3 = lib.playlists.plan_split(
                    "Enrich Me",
                    by="genre",
                    lookup_cache=cache,
                    fetch_artist_genres=True,
                )
                self.assertEqual(plan3.artist_genres_fetched, 0)
                self.assertEqual(plan3.artists_with_genres, 2)

            # Offline mode also reads the persisted SQLite artist cache (0 API calls)!
            bp = Path(tmp) / "backup.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            off_lib = SpotifyLibrary.from_backup(bp, auto_save=False)
            with UpgradeLookupCache(cache_path) as cache_off:
                plan_off = off_lib.playlists.plan_split(
                    "Enrich Me", by="genre", lookup_cache=cache_off
                )
                self.assertEqual(plan_off.artists_with_genres, 2)
                self.assertEqual(
                    {b.category: b.count for b in plan_off.buckets},
                    {"Drum & Bass": 2, "Indie / Alternative": 1},
                )

    def test_online_enrichment_handles_budget_and_rate_limit_gracefully(self) -> None:
        sp = FakeSpotipy()
        t1 = _mk_track("t1", "Song 1", "Art 1", artist_id="ar1")
        sp.catalog_tracks[t1["id"]] = t1
        pl_id = sp.user_playlist_create(sp.user["id"], "Quota Test")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"]])

        def fail_429(artist_id: str) -> dict[str, Any]:
            raise RateLimitError("429 on artist", retry_after=120)

        sp.artist = fail_429  # type: ignore[method-assign]
        lib = SpotifyLibrary(sp, daily_budget=False, min_interval=0.0)
        plan = lib.playlists.plan_split("Quota Test", by="genre", fetch_artist_genres=True)
        self.assertTrue(plan.artist_genres_stopped_early)
        self.assertIn("429", plan.artist_genres_stop_reason or "")

    def test_cli_playlists_split_end_to_end(self) -> None:
        sp = FakeSpotipy()
        _seed_master_playlist(sp)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bp = tmp_path / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            cache_db = tmp_path / "cache.sqlite"
            sample_rules = tmp_path / "sample_rules.json"
            runner = CliRunner()

            # 1. --write-sample-rules generates valid starter rules JSON
            res_sample = runner.invoke(
                cli,
                ["playlists", "split", "--write-sample-rules", str(sample_rules)],
            )
            self.assertEqual(res_sample.exit_code, 0, res_sample.output)
            self.assertTrue(sample_rules.is_file())
            rules_obj = json.loads(sample_rules.read_text(encoding="utf-8"))
            self.assertEqual(rules_obj, sample_rules_template())

            # 2. Dry-run JSON preview offline (0 API calls)
            res_dry = runner.invoke(
                cli,
                [
                    "--backup",
                    str(bp),
                    "--dry-run",
                    "--json",
                    "playlists",
                    "split",
                    "MASTER 1",
                    "--by",
                    "genre",
                    "--cache-db",
                    str(cache_db),
                ],
            )
            self.assertEqual(res_dry.exit_code, 0, res_dry.output)
            payload = json.loads(res_dry.output)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["details"]["plan"]["bucket_count"], 6)

            # 3. Real offline split using the generated sample rules file
            res_real = runner.invoke(
                cli,
                [
                    "--backup",
                    str(bp),
                    "playlists",
                    "split",
                    "MASTER 1",
                    "--rules",
                    str(sample_rules),
                    "--cache-db",
                    str(cache_db),
                ],
            )
            self.assertEqual(res_real.exit_code, 0, res_real.output)
            self.assertIn("Split 'MASTER 1' by rules", res_real.output)

            reloaded = SpotifyLibrary.from_backup(bp, auto_save=False)
            names = {pl.name for pl in reloaded.playlists.list()}
            self.assertIn("MASTER 1 - Drum & Bass", names)
            self.assertIn("MASTER 1 - 2010s Throwbacks", names)


if __name__ == "__main__":
    unittest.main()
