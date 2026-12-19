"""Comprehensive regression tests covering codebase audit bug fixes."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from click.testing import CliRunner

from spotify_library import (
    AuthenticationError,
    DailyBudgetExceededError,
    DailyBudgetLedger,
    QuotaTracker,
    QuotaTrackingProxy,
    RateLimitError,
    ReadOnlyModeError,
    SpotifyLibrary,
    SpotifyLibraryError,
    UpgradeLookupCache,
)
from spotify_library.cli import CLIContext, cli
from spotify_library.models import (
    AlbumUpgradeProposal,
    Artist,
    Audiobook,
    Episode,
    PlaylistItem,
    Show,
    Track,
    UnavailableItem,
    UserProfile,
)
from spotify_library.utils import normalize_uri, parse_spotify_ref
from tests.fake_spotipy import FakeSpotipy, make_album, make_track

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def _load_script_module(name: str):
    path = _SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_track(sp: FakeSpotipy, track: dict[str, Any]) -> None:
    sp.catalog_tracks[track["id"]] = track


def _seed_album(sp: FakeSpotipy, album: dict[str, Any]) -> None:
    sp.catalog_albums[album["id"]] = album


def _make_pi(position: int, track: Track) -> PlaylistItem:
    return PlaylistItem(
        position=position,
        added_at=None,
        added_by=None,
        is_local=track.is_local,
        item_type="track",
        track=track,
    )


def _make_cli_ctx(**kwargs: Any) -> CLIContext:
    defaults: dict[str, Any] = {
        "env_file": None,
        "market": None,
        "dry_run": False,
        "read_only": False,
        "as_json": False,
        "offline": True,
        "show_progress": False,
    }
    defaults.update(kwargs)
    return CLIContext(**defaults)


class _FakeHTTPStatusError(Exception):
    def __init__(
        self,
        http_status: int,
        msg: str = "error",
        *,
        headers: dict[str, str] | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(msg)
        self.http_status = http_status
        self.headers = headers or {}
        self.reason = reason


class TestCoreAndModelsBugfixes(unittest.TestCase):
    def test_cache_expands_tilde_and_ttl_zero_expires_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                cache = UpgradeLookupCache("~/sub/cache.db", ttl_days=0)
                try:
                    self.assertTrue(str(cache.path).startswith(tmp))
                    cache.set_search("isrc:US123", [Track.from_api(make_track("t1"))])
                    # ttl_days=0 should expire immediately rather than caching forever
                    self.assertIsNone(cache.get_search("isrc:US123"))
                finally:
                    cache.close()

                no_expiry = UpgradeLookupCache(Path(tmp) / "noexp.db", ttl_days=None)
                try:
                    no_expiry.set_search("isrc:US123", [Track.from_api(make_track("t1"))])
                    cached = no_expiry.get_search("isrc:US123")
                    self.assertIsNotNone(cached)
                    assert cached is not None
                    self.assertEqual([t.id for t in cached], ["t1"])
                finally:
                    no_expiry.close()

    def test_utils_dotted_user_ids_and_local_model_uri(self) -> None:
        self.assertEqual(
            parse_spotify_ref("spotify:user:john.doe", expected_type="user"),
            ("user", "john.doe"),
        )
        self.assertEqual(
            parse_spotify_ref("https://open.spotify.com/user/john.doe", expected_type="user"),
            ("user", "john.doe"),
        )
        self.assertEqual(
            parse_spotify_ref("john.doe", expected_type="user"),
            ("user", "john.doe"),
        )

        local_track = Track(
            id="",
            name="Local File",
            uri="spotify:local:Artist:Album:Local+File:180",
            is_local=True,
        )
        self.assertEqual(
            normalize_uri(local_track, default_type="track"),
            "spotify:local:Artist:Album:Local+File:180",
        )

    def test_models_null_fields_user_profile_int_followers_and_local_flag(self) -> None:
        profile = UserProfile.from_api(
            {
                "display_name": "Jason",
                "followers": 42,
                "url": "https://open.spotify.com/user/jason.r",
            }
        )
        self.assertEqual(profile.id, "")
        self.assertEqual(profile.followers, 42)
        self.assertEqual(profile.url, "https://open.spotify.com/user/jason.r")

        artist = Artist.from_api({"id": None, "name": None, "uri": None})
        self.assertEqual((artist.id, artist.name, artist.uri), ("", "", ""))

        show = Show.from_api({"id": None, "name": None, "publisher": None})
        self.assertEqual((show.id, show.name, show.publisher), ("", "", ""))

        ep = Episode.from_api({"id": None, "name": None, "uri": None})
        self.assertEqual((ep.id, ep.name, ep.uri), ("", "", ""))

        ab = Audiobook.from_api({"id": None, "name": None, "uri": None})
        self.assertEqual((ab.id, ab.name, ab.uri), ("", "", ""))

        # Outer is_local=True with inner track lacking is_local should still mark item local
        # and NOT report it as unavailable.
        pi = PlaylistItem.from_api(
            {
                "is_local": True,
                "track": {
                    "id": None,
                    "type": "track",
                    "name": "Local Rip",
                    "uri": "spotify:local:Art:Alb:Local+Rip:200",
                    "is_local": False,
                },
            },
            position=0,
        )
        self.assertTrue(pi.is_local)
        self.assertIsNotNone(pi.track)
        assert pi.track is not None
        self.assertTrue(pi.track.is_local)
        self.assertIsNone(pi.unavailable_reason)


class TestQuotaBudgetAndClientBugfixes(unittest.TestCase):
    def test_budget_omits_other_hint_and_persists_too_many_429_lockout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyBudgetLedger(Path(tmp) / "budget.db")
            try:
                ledger.set_limit("other", 1)
                ledger.record_call("some_unknown_ep", bucket="other", http_status=200)
                with self.assertRaises(DailyBudgetExceededError) as ctx:
                    ledger.check_can_call("other")
                self.assertNotIn("--bucket other", str(ctx.exception))

                # urllib3 strips Retry-After and sets reason containing "TOO MANY 429"
                ledger.record_call(
                    "search",
                    bucket="search",
                    http_status=429,
                    retry_after=None,
                    reason="too many 429 error responses",
                )
                self.assertIsNotNone(ledger.get_lockout("search"))
            finally:
                ledger.close()

    def test_session_limit_and_lockout_key_normalization_and_api_status_bypass(self) -> None:
        sp = FakeSpotipy()
        _seed_track(sp, make_track("t1", "Song 1", "Artist"))
        pl1 = sp.user_playlist_create("test_user", "P1")["id"]
        pl2 = sp.user_playlist_create("test_user", "P2")["id"]

        # 1. session_limit enforced before sending call
        tracker = QuotaTracker(session_limit=1, throttle=False, min_interval_seconds=0.0)
        proxy = QuotaTrackingProxy(sp, tracker)
        lib = SpotifyLibrary(proxy)
        # Reuses proxy._tracker
        self.assertIs(lib.quota, tracker)
        lib.sp.current_user()
        with self.assertRaises(DailyBudgetExceededError) as ctx:
            lib.sp.current_user()
        self.assertEqual(ctx.exception.bucket, "session")

        # 2. Path-normalized lockout blocks playlists/pl2/items after playlists/pl1/items 429
        #    without blocking unrelated current_user_playlists, AND api_status bypasses lockout
        tracker2 = QuotaTracker(throttle=False, min_interval_seconds=0.0, max_rate_limit_retries=0)
        tracker2.record_call(
            f"_get:playlists/{pl1}/items",
            http_status=429,
            retry_after=3600,
            reason="QUOTA_EXCEEDED",
        )
        with self.assertRaises(RateLimitError):
            tracker2.wait_if_needed(f"_get:playlists/{pl2}/items")
        # Unrelated endpoint is NOT blocked
        tracker2.wait_if_needed("current_user_playlists")

        # api_status sets bypass_lockouts=True and restores False afterward
        sp2 = FakeSpotipy()
        lib2 = SpotifyLibrary(sp2, quota_tracker=tracker2)
        status = lib2.api_status(
            playlist_id=pl1,
            artist_id="2BQWHuvxG4kMYnfghdaCIy",
            buckets=["profile"],
        )
        self.assertFalse(lib2.quota.bypass_lockouts)
        self.assertEqual(status[0]["status"], "ok")

        # 2xx success clears the in-memory lockout for that route
        tracker2.record_call(f"_get:playlists/{pl2}/items", http_status=200)
        tracker2.wait_if_needed(f"_get:playlists/{pl1}/items")

    def test_non_idempotent_mutations_never_retried_on_5xx_and_noop_next(self) -> None:
        class _FlakySpotipy:
            def __init__(self) -> None:
                self.calls: dict[str, int] = {}

            def playlist_reorder_items(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.calls["reorder"] = self.calls.get("reorder", 0) + 1
                raise _FakeHTTPStatusError(500, "Internal Server Error")

            def playlist_remove_specific_occurrences_of_items(
                self, *args: Any, **kwargs: Any
            ) -> dict[str, Any]:
                self.calls["remove_pos"] = self.calls.get("remove_pos", 0) + 1
                raise _FakeHTTPStatusError(502, "Bad Gateway")

            def _put(self, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
                self.calls["_put"] = self.calls.get("_put", 0) + 1
                raise _FakeHTTPStatusError(503, "Service Unavailable")

            def _delete(self, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
                self.calls["_delete"] = self.calls.get("_delete", 0) + 1
                raise _FakeHTTPStatusError(500, "Internal Server Error")

            def next(self, page: dict[str, Any]) -> None:
                return None

            def previous(self, page: dict[str, Any]) -> None:
                return None

        raw = _FlakySpotipy()
        tracker = QuotaTracker(throttle=False, min_interval_seconds=0.0, max_rate_limit_retries=2)
        proxy = QuotaTrackingProxy(raw, tracker)

        with self.assertRaises(_FakeHTTPStatusError):
            proxy.playlist_reorder_items("pl1", range_start=0, insert_before=2)
        self.assertEqual(raw.calls["reorder"], 1)

        with self.assertRaises(_FakeHTTPStatusError):
            proxy.playlist_remove_specific_occurrences_of_items("pl1", [{"uri": "u", "positions": [0]}])
        self.assertEqual(raw.calls["remove_pos"], 1)

        with self.assertRaises(_FakeHTTPStatusError):
            proxy._put("playlists/pl1/items", payload={"range_start": 0, "insert_before": 2})
        self.assertEqual(raw.calls["_put"], 1)

        with self.assertRaises(_FakeHTTPStatusError):
            proxy._delete("playlists/pl1/items", payload={"items": [{"uri": "u", "positions": [0]}]})
        self.assertEqual(raw.calls["_delete"], 1)

        # No-op next()/previous() without URL must not increment session_calls
        before = tracker.session_calls
        self.assertIsNone(proxy.next({"items": [], "next": None}))
        self.assertIsNone(proxy.previous({"items": [], "previous": None}))
        self.assertEqual(tracker.session_calls, before)

    def test_exhausted_burst_429_raises_rate_limit_error(self) -> None:
        class _BurstSpotipy:
            def current_user(self) -> dict[str, Any]:
                raise _FakeHTTPStatusError(429, "Too Many Requests", headers={"Retry-After": "1"})

        tracker = QuotaTracker(
            throttle=True,
            min_interval_seconds=0.0,
            max_rate_limit_retries=1,
            max_retry_after_seconds=60.0,
        )
        proxy = QuotaTrackingProxy(_BurstSpotipy(), tracker)
        with mock.patch("spotify_library.quota.time.sleep"):
            with self.assertRaises(RateLimitError):
                proxy.current_user()

    def test_summary_and_backup_snapshot_reraise_rate_limit_on_audiobooks(self) -> None:
        sp = FakeSpotipy()

        def boom_audiobooks(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RateLimitError("Audiobooks rate limited", retry_after=120)

        sp.current_user_saved_audiobooks = boom_audiobooks  # type: ignore[method-assign]
        lib = SpotifyLibrary(sp)
        with self.assertRaises(RateLimitError):
            lib.summary()
        with self.assertRaises(RateLimitError):
            lib.backup.snapshot()


class TestOfflineBackupAndListManagersBugfixes(unittest.TestCase):
    def test_offline_unfollow_cleanup_reorder_bounds_and_sort_preserves_timestamps(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "Zebra", "Artist B")
        t2 = make_track("t2", "Alpha", "Artist A")
        t3 = make_track("t3", "Middle", "Artist M")
        for t in (t1, t2, t3):
            _seed_track(sp, t)
        pl_id = sp.user_playlist_create("test_user", "Mix")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"], t2["uri"], t3["uri"]])
        # Give distinct timestamps
        sp.playlist_items_store[pl_id][0]["added_at"] = "2021-01-01T00:00:00Z"
        sp.playlist_items_store[pl_id][1]["added_at"] = "2022-02-02T00:00:00Z"
        sp.playlist_items_store[pl_id][2]["added_at"] = "2023-03-03T00:00:00Z"

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            offline = SpotifyLibrary.from_backup(bp, auto_save=True)

            # Overlap reorder (insert_before inside [range_start, range_end]) must be a no-op
            before_uris = [it.uri for it in offline.playlists.items(pl_id)]
            offline.sp.playlist_reorder_items(pl_id, range_start=0, insert_before=1, range_length=2)
            self.assertEqual([it.uri for it in offline.playlists.items(pl_id)], before_uris)

            # Offline sort preserves each track's original added_at timestamp
            offline.playlists.sort(pl_id, sort_by="name")
            sorted_items = offline.playlists.items(pl_id)
            self.assertEqual([it.name for it in sorted_items], ["Alpha", "Middle", "Zebra"])
            self.assertEqual(
                [it.added_at for it in sorted_items],
                ["2022-02-02T00:00:00Z", "2023-03-03T00:00:00Z", "2021-01-01T00:00:00Z"],
            )

            # Unfollow cleans up _playlists, _playlist_items, _playlist_has_items
            offline.playlists.unfollow(pl_id)
            self.assertNotIn(pl_id, offline.sp._playlists)
            self.assertNotIn(pl_id, offline.sp._playlist_items)
            self.assertNotIn(pl_id, offline.sp._playlist_has_items)

    def test_refresh_playlist_single_word_name_and_deduplication(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "One", "Artist", isrc="US111")
        _seed_track(sp, t1)
        pl_id = sp.user_playlist_create("test_user", "Workout")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"]])

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            raw = {
                "exported_at": "2026-01-01T00:00:00Z",
                "profile": {"id": "test_user", "display_name": "Tester"},
                "tracks": [],
                "albums": [],
                "artists": [],
                "shows": [],
                "episodes": [],
                "audiobooks": [],
                "playlists": [],
            }
            bp.write_text(json.dumps(raw), encoding="utf-8")

            live = SpotifyLibrary(sp)
            info = live.backup.refresh_playlist("Workout", backup_path=bp)
            self.assertEqual(info["playlist_id"], pl_id)
            self.assertEqual(info["item_count"], 1)

            # Duplicate the playlist entry manually and refresh again -> deduplicates to 1
            data = json.loads(bp.read_text(encoding="utf-8"))
            data["playlists"].append(dict(data["playlists"][0]))
            bp.write_text(json.dumps(data), encoding="utf-8")
            live.backup.refresh_playlist(f"spotify:playlist:{pl_id}", backup_path=bp)
            deduped = json.loads(bp.read_text(encoding="utf-8"))
            self.assertEqual(
                sum(1 for p in deduped["playlists"] if p["id"] == pl_id),
                1,
            )

    def test_list_sorting_applies_limit_after_sort(self) -> None:
        sp = FakeSpotipy()
        for tid, name in [("t1", "Charlie"), ("t2", "Alpha"), ("t3", "Bravo")]:
            _seed_track(sp, make_track(tid, name, "Artist"))
        sp.current_user_saved_tracks_add(["t1", "t2", "t3"])
        for aid, name in [("a1", "Zebra Album"), ("a2", "Alpha Album"), ("a3", "Mid Album")]:
            _seed_album(sp, make_album(aid, name, "Artist"))
        sp.current_user_saved_albums_add(["a1", "a2", "a3"])
        sp.user_playlist_create("test_user", "Zeta")
        sp.user_playlist_create("test_user", "Alpha")
        sp.user_playlist_create("test_user", "Mid")

        lib = SpotifyLibrary(sp)
        top_tracks = lib.tracks.list(sort_by="name", limit=2)
        self.assertEqual([st.track.name for st in top_tracks], ["Alpha", "Bravo"])

        rev_tracks = lib.tracks.list(reverse=True, limit=1)
        self.assertEqual(len(rev_tracks), 1)
        # current_user_saved_tracks_add inserts at 0 -> [Bravo, Alpha, Charlie]; reversed starts with Charlie
        self.assertEqual(rev_tracks[0].track.name, "Charlie")

        top_albums = lib.albums.list(sort_by="name", limit=1)
        self.assertEqual([sa.album.name for sa in top_albums], ["Alpha Album"])

        top_pls = lib.playlists.list(sort_by="name", limit=2)
        self.assertEqual([p.name for p in top_pls], ["Alpha", "Mid"])

    def test_cli_backup_export_offline_guard(self) -> None:
        sp = FakeSpotipy()
        _seed_track(sp, make_track("t1", "One", "Artist"))
        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            other = Path(tmp) / "other.json"

            runner = CliRunner()
            # Default offline (no --backup): refuses export
            with mock.patch("spotify_library.cli.SpotifyLibrary.from_backup") as m_fb:
                m_fb.return_value = SpotifyLibrary.from_backup(bp, auto_save=False)
                res = runner.invoke(cli, ["backup", "export", str(bp)])
                self.assertNotEqual(res.exit_code, 0)

            # Explicit --backup pointing at same file as output: refuses self-overwrite
            res_same = runner.invoke(cli, ["--backup", str(bp), "backup", "export", str(bp)])
            self.assertNotEqual(res_same.exit_code, 0)

            # Explicit --backup with a different output file: allowed
            res_diff = runner.invoke(cli, ["--backup", str(bp), "backup", "export", str(other)])
            self.assertEqual(res_diff.exit_code, 0)
            self.assertTrue(other.is_file())


class TestPlaylistsManagerBugfixes(unittest.TestCase):
    def test_iter_items_preserves_positions_across_none_slots(self) -> None:
        sp = FakeSpotipy()
        t0 = make_track("t0", "Zero", "Artist")
        t2 = make_track("t2", "Two", "Artist")
        _seed_track(sp, t0)
        _seed_track(sp, t2)
        pl_id = sp.user_playlist_create("test_user", "Gapped")["id"]
        sp.playlist_items_store[pl_id] = [
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t0},
            None,  # tombstone slot
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t2},
        ]
        lib = SpotifyLibrary(sp)
        items = lib.playlists.items(pl_id)
        self.assertEqual(len(items), 3)
        self.assertEqual([it.position for it in items], [0, 1, 2])
        self.assertEqual(items[2].uri, t2["uri"])

    def test_remove_positions_skips_local_online_and_caches_personal_400_fallback(self) -> None:
        sp = FakeSpotipy()
        t0 = make_track("t0", "Keep", "Artist")
        t1 = make_track("t1", "Drop1", "Artist")
        t2 = make_track("t2", "Drop2", "Artist")
        for t in (t0, t1, t2):
            _seed_track(sp, t)
        pl_id = sp.user_playlist_create("test_user", "Locals")["id"]
        sp.playlist_items_store[pl_id] = [
            {
                "added_at": "2026-01-01T00:00:00Z",
                "added_by": {"id": "u"},
                "is_local": True,
                "track": {"id": None, "name": "Loc", "uri": "spotify:local:A:B:Loc:100", "is_local": True},
            },
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t1},
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t2},
        ]

        orig_get = sp._get

        def personal_get(url: str, **kwargs: Any) -> dict[str, Any]:
            if url == f"playlists/{pl_id}/items":
                return sp.playlist_items(
                    pl_id,
                    limit=kwargs.get("limit", 100),
                    offset=kwargs.get("offset", 0),
                )
            return orig_get(url, **kwargs)

        delete_calls: list[dict[str, Any]] = []
        orig_delete = sp._delete

        def rejecting_pos_delete(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
            delete_calls.append(payload or {})
            items_payload = (payload or {}).get("items") or []
            if any("positions" in entry for entry in items_payload):
                raise _FakeHTTPStatusError(400, "positions unsupported")
            return orig_delete(url, payload=payload)

        sp._get = personal_get  # type: ignore[method-assign]
        sp._delete = rejecting_pos_delete  # type: ignore[method-assign]
        lib = SpotifyLibrary(sp, personal_api=True)

        res1 = lib.playlists.remove_positions(pl_id, [0, 1])
        self.assertEqual(res1.details["skipped_local_positions"], [0])
        # First positional removal tries _delete once (400), caches unsupported flag, and falls back
        self.assertEqual(len(delete_calls), 1)
        self.assertTrue(getattr(lib.playlists, "_personal_delete_positions_unsupported", False))

        # Second positional removal goes straight to fallback without issuing another _delete
        res2 = lib.playlists.remove_positions(pl_id, [1])
        self.assertEqual(res2.count, 1)
        self.assertEqual(len(delete_calls), 1)

    def test_remove_unavailable_fetches_once_and_replace_unavailable_checks_stale(self) -> None:
        sp = FakeSpotipy()
        t0 = make_track("t0", "Live Track", "Artist")
        _seed_track(sp, t0)
        pl_id = sp.user_playlist_create("test_user", "Unavail")["id"]
        sp.playlist_items_store[pl_id] = [
            {
                "added_at": "2026-01-01T00:00:00Z",
                "added_by": {"id": "u"},
                "is_local": False,
                "track": {
                    "id": "unavail1",
                    "name": "Ghost Song",
                    "uri": "spotify:track:unavail1",
                    "artists": [{"id": "a1", "name": "Artist"}],
                    "album": {"id": "alb1", "name": "Alb"},
                    "duration_ms": 200_000,
                    "is_playable": False,
                },
            },
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t0},
        ]
        lib = SpotifyLibrary(sp)
        calls_before = lib.quota.session_calls
        res = lib.playlists.remove_unavailable(pl_id, dry_run=False)
        self.assertEqual(res.count, 1)
        # 1 fetch (items) + 1 remove call = 2 calls (not 2 fetches!)
        self.assertEqual(lib.quota.session_calls - calls_before, 2)

        # replace_unavailable skips stale entry whose live position now holds a different URI
        t_rep = make_track("trep", "Ghost Song", "Artist")
        _seed_track(sp, t_rep)
        stale_unavail = UnavailableItem(
            playlist_id=pl_id,
            playlist_name="Unavail",
            position=0,
            reason="unplayable",
            item=_make_pi(
                0,
                Track(id="unavail1", name="Ghost Song", uri="spotify:track:unavail1", artists=["Artist"]),
            ),
            replacement=Track.from_api(t_rep),
        )
        with mock.patch.object(
            lib.playlists, "find_unavailable", return_value=[stale_unavail]
        ):
            rep_res = lib.playlists.replace_unavailable(pl_id, dry_run=False)
        self.assertEqual(rep_res.count, 0)
        self.assertEqual(len(rep_res.details["skipped_stale"]), 1)
        # Live playlist still intact with t0
        self.assertEqual([it.uri for it in lib.playlists.items(pl_id)], [t0["uri"]])

    def test_find_album_upgrades_no_cache_poisoning_zero_tracks_and_api_count_on_error(self) -> None:
        sp = FakeSpotipy()
        t_zero = make_track("tzero", "Zero Alb", "Artist", album_total_tracks=0, isrc="USZERO")
        t_single = make_track("tsing", "Single Song", "Artist", album_total_tracks=1, isrc="USSING")
        _seed_track(sp, t_zero)
        _seed_track(sp, t_single)
        pl_id = sp.user_playlist_create("test_user", "Scan")["id"]
        sp.playlist_add_items(pl_id, [t_zero["uri"], t_single["uri"]])

        def failing_artist_albums(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("transient 503")

        sp.artist_albums = failing_artist_albums  # type: ignore[method-assign]
        lib = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            cache = UpgradeLookupCache(Path(tmp) / "cache.db")
            try:
                state: dict[str, Any] = {}
                props = lib.playlists.find_album_upgrades(
                    pl_id,
                    check_artist_albums=True,
                    lookup_cache=cache,
                    scan_state=state,
                )
                self.assertEqual(props, [])
                # Transient error on artist_albums must NOT poison the SQLite cache with []
                art_id = t_single["artists"][0]["id"]
                self.assertIsNone(cache.get_artist_albums(f"{art_id}|album|30|"))
                # t_zero (current_size == 0) was skipped cleanly
                self.assertGreaterEqual(state["api_calls_used"], 1)
            finally:
                cache.close()

        # AuthenticationError must propagate (not be swallowed) and still update api_calls_used
        def auth_fail_search(*args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AuthenticationError("token expired")

        sp.search = auth_fail_search  # type: ignore[method-assign]
        state2: dict[str, Any] = {}
        with self.assertRaises(AuthenticationError):
            lib.playlists.find_album_upgrades(
                pl_id, check_artist_albums=False, scan_state=state2
            )
        self.assertIn("api_calls_used", state2)

    def test_upgrade_to_largest_albums_no_empty_uri_match_or_duplicate_hijack(self) -> None:
        sp = FakeSpotipy()
        t_old = make_track("told", "Song", "Artist", album="Single", album_total_tracks=1)
        t_new = make_track("tnew", "Song", "Artist", album="LP", album_total_tracks=12)
        _seed_track(sp, t_old)
        _seed_track(sp, t_new)
        pl_id = sp.user_playlist_create("test_user", "Dup")["id"]
        # Slot 0 is ALREADY upgraded to t_new; slot 1 is an unrelated duplicate of t_old
        sp.playlist_add_items(pl_id, [t_new["uri"], t_old["uri"]])

        prop_already_done = AlbumUpgradeProposal(
            playlist_id=pl_id,
            position=0,
            current_item=_make_pi(0, Track.from_api(t_old)),
            candidate=Track.from_api(t_new),
            current_album_tracks=1,
            candidate_album_tracks=12,
            duration_diff_ms=0,
            name_similarity=1.0,
            requires_confirmation=False,
        )
        # Empty-URI proposal should also never match an empty live URI
        prop_empty = AlbumUpgradeProposal(
            playlist_id=pl_id,
            position=0,
            current_item=_make_pi(0, Track(id="", name="Purged", uri="")),
            candidate=Track.from_api(t_new),
            current_album_tracks=1,
            candidate_album_tracks=12,
            duration_diff_ms=0,
            name_similarity=1.0,
            requires_confirmation=False,
        )
        lib = SpotifyLibrary(sp)
        res = lib.playlists.upgrade_to_largest_albums(
            pl_id, proposals=[prop_already_done, prop_empty], dry_run=False
        )
        self.assertEqual(len(res.details["upgraded"]), 0)
        self.assertEqual(len(res.details["skipped_stale"]), 2)
        # Slot 1 (the duplicate t_old) MUST remain untouched!
        self.assertEqual([it.uri for it in lib.playlists.items(pl_id)], [t_new["uri"], t_old["uri"]])

    def test_merge_and_copy_saved_tracks_upfront_read_only_check(self) -> None:
        sp = FakeSpotipy()
        _seed_track(sp, make_track("t1", "One", "Artist"))
        sp.current_user_saved_tracks_add(["t1"])
        pl_id = sp.user_playlist_create("test_user", "Src")["id"]
        sp.playlist_add_items(pl_id, ["spotify:track:t1"])

        ro_lib = SpotifyLibrary(sp, read_only=True)
        calls_before = ro_lib.quota.session_calls
        with self.assertRaises(ReadOnlyModeError):
            ro_lib.playlists.merge([pl_id], new_name="Dest")
        with self.assertRaises(ReadOnlyModeError):
            ro_lib.playlists.copy_saved_tracks(new_name="Liked Copy")
        self.assertEqual(ro_lib.quota.session_calls, calls_before)

    def test_resolve_playlist_offline_id_and_reraise_rate_limit(self) -> None:
        sp = FakeSpotipy()
        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            offline = SpotifyLibrary.from_backup(bp, auto_save=True)
            created = offline.playlists.create("My Offline List")
            self.assertTrue(created.id.startswith("offline_pl_"))
            resolved = offline.playlists.resolve_playlist(created.id)
            self.assertEqual(resolved.id, created.id)

        # RateLimitError on playlist() must propagate (not turn into ResourceNotFoundError)
        def rl_playlist(pid: str, **kwargs: Any) -> dict[str, Any]:
            raise RateLimitError("rate limited", retry_after=300)

        sp.playlist = rl_playlist  # type: ignore[method-assign]
        live = SpotifyLibrary(sp)
        with self.assertRaises(RateLimitError):
            live.playlists.resolve_playlist("5598jjd11zLOzDSs95F4Ws")

    def test_diff_isrc_cross_fallback_and_name_artist_normalization(self) -> None:
        sp = FakeSpotipy()
        t_with_isrc = make_track("t1", "Same Song", "Guns N\u2019 Roses", isrc="USABC1234567")
        t_no_isrc = make_track("t1", "Same Song", "Guns N'  Roses", isrc=None)
        t_other_rel = make_track("t2", "Same Song (Remastered)", "Guns N'  Roses")
        _seed_track(sp, t_with_isrc)
        _seed_track(sp, t_other_rel)
        pl1 = sp.user_playlist_create("test_user", "P1")["id"]
        pl2 = sp.user_playlist_create("test_user", "P2")["id"]
        sp.playlist_items_store[pl1] = [
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t_with_isrc}
        ]
        sp.playlist_items_store[pl2] = [
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t_no_isrc}
        ]
        lib = SpotifyLibrary(sp)
        # ISRC present only in P1, absent in P2, same URI -> must match (0 diff)
        d1 = lib.playlists.diff("P1", "P2", match_by="isrc")
        self.assertEqual(d1["only_in_playlist1"], [])
        self.assertEqual(d1["in_both_count"], 1)
        # Reverse direction (ISRC absent in P1, present in P2) -> must match too
        d2 = lib.playlists.diff("P2", "P1", match_by="isrc")
        self.assertEqual(d2["only_in_playlist1"], [])

        # match_by="name" normalizes smart apostrophe & extra spaces in artist name
        sp.playlist_items_store[pl2] = [
            {"added_at": "2026-01-01T00:00:00Z", "added_by": {"id": "u"}, "is_local": False, "track": t_other_rel}
        ]
        d_name = lib.playlists.diff("P1", "P2", match_by="name")
        self.assertEqual(d_name["only_in_playlist1"], [])
        self.assertEqual(d_name["in_both_count"], 1)

    def test_push_from_backup_guards_and_immediate_id_persistence(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "Song 1", "Artist")
        _seed_track(sp, t1)
        pl_id = sp.user_playlist_create("test_user", "MetaOnly")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"]])

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Conflicting flags create_new + replace_existing
            bp_meta = Path(tmp) / "meta_only.json"
            live = SpotifyLibrary(sp)
            live.backup.export_json(bp_meta, include_playlist_items=False)

            with self.assertRaises(ValueError):
                live.playlists.push_from_backup(
                    "MetaOnly", backup_path=bp_meta, create_new=True, replace_existing=True
                )

            # 2. Metadata-only backup refused (prevents wiping live playlist empty)
            with self.assertRaises(SpotifyLibraryError):
                live.playlists.push_from_backup(
                    "MetaOnly", backup_path=bp_meta, replace_existing=True
                )

            # 3. Full backup with offline_pl_* + malformed URI
            bp_full = Path(tmp) / "full.json"
            live.backup.export_json(bp_full, include_playlist_items=True)
            offline = SpotifyLibrary.from_backup(bp_full, auto_save=True)
            off_pl = offline.playlists.create("Offline Mix")
            offline.playlists.add_items(off_pl.id, [t1["uri"]])
            # Inject a malformed URI directly into the JSON
            raw = json.loads(bp_full.read_text(encoding="utf-8"))
            for p in raw["playlists"]:
                if p["id"] == off_pl.id:
                    p["items"].append(
                        {"position": 1, "is_local": False, "track": {"id": "", "name": "Bad", "uri": "spotify:track:"}}
                    )
            bp_full.write_text(json.dumps(raw), encoding="utf-8")

            # --create-new must NOT overwrite offline_pl_* in backup JSON
            res_cn = live.playlists.push_from_backup(
                off_pl.id, backup_path=bp_full, create_new=True
            )
            self.assertFalse(res_cn.details["backup_updated"])
            self.assertEqual(res_cn.details["skipped_unavailable"], 1)
            after_cn = json.loads(bp_full.read_text(encoding="utf-8"))
            self.assertTrue(any(p["id"] == off_pl.id for p in after_cn["playlists"]))

            # Normal push of offline_pl_* updates backup JSON immediately after create(),
            # even if add_items() raises mid-upload!
            def fail_add_items(*args: Any, **kwargs: Any) -> dict[str, Any]:
                raise RateLimitError("mid-upload 429", retry_after=120)

            sp.playlist_add_items = fail_add_items  # type: ignore[method-assign]
            with self.assertRaises(RateLimitError):
                live.playlists.push_from_backup(off_pl.id, backup_path=bp_full)
            after_fail = json.loads(bp_full.read_text(encoding="utf-8"))
            self.assertFalse(any(p["id"] == off_pl.id for p in after_fail["playlists"]))


class TestScriptsAndLockingBugfixes(unittest.TestCase):
    def test_cli_save_review_respects_active_lock(self) -> None:
        import fcntl

        sp = FakeSpotipy()
        _seed_track(sp, make_track("t1", "Song", "Artist"))
        pl_id = sp.user_playlist_create("test_user", "Locked")["id"]
        sp.playlist_add_items(pl_id, ["spotify:track:t1"])

        with tempfile.TemporaryDirectory() as tmp:
            review_path = Path(tmp) / "rev.json"
            lock_path = review_path.with_suffix(".json.lock")
            with lock_path.open("w", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    runner = CliRunner()
                    ctx = _make_cli_ctx(library=SpotifyLibrary(sp), offline=False)
                    res = runner.invoke(
                        cli,
                        ["playlists", "upgrade-albums", "Locked", "--save-review", str(review_path)],
                        obj=ctx,
                    )
                    self.assertNotEqual(res.exit_code, 0)
                    self.assertIn("holds", res.output + str(res.exception or ""))
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def test_upgrade_playlist_batch_fixes(self) -> None:
        mod = _load_script_module("upgrade_playlist_batch")
        parser = mod.build_parser()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Malformed cooldown / lastrun JSON (list or non-numeric) must not crash
            bad_cd = tmp_path / "bad.cooldown.json"
            bad_cd.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(mod._read_cooldown(bad_cd), (False, 0.0, ""))
            bad_cd.write_text('{"cooldown_until": "not-a-float"}', encoding="utf-8")
            self.assertEqual(mod._read_cooldown(bad_cd), (False, 0.0, ""))

            bad_lr = tmp_path / "bad.lastrun.json"
            bad_lr.write_text('["wrong"]', encoding="utf-8")
            self.assertEqual(mod._read_last_run(bad_lr, 24.0), (False, 0.0, 0.0))

            # 2. --offline --apply-auto actually persists upgraded track to library.json
            sp = FakeSpotipy()
            t_old = make_track("told", "Song", "Artist", album="Single", album_total_tracks=1)
            t_new = make_track("tnew", "Song", "Artist", album="LP", album_total_tracks=12)
            t_comp = make_track(
                "tcomp", "Other", "Artist", album="Hits", album_type="compilation", album_total_tracks=30
            )
            for t in (t_old, t_new, t_comp):
                _seed_track(sp, t)
            pl_id = sp.user_playlist_create("test_user", "OfflineApply")["id"]
            sp.playlist_add_items(pl_id, [t_old["uri"]])

            bp = tmp_path / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)

            review_path = tmp_path / "rev.json"
            prop = AlbumUpgradeProposal(
                playlist_id=pl_id,
                position=0,
                current_item=_make_pi(0, Track.from_api(t_old)),
                candidate=Track.from_api(t_new),
                current_album_tracks=1,
                candidate_album_tracks=12,
                duration_diff_ms=0,
                name_similarity=1.0,
                requires_confirmation=False,
            )
            from spotify_library.managers.playlists import PlaylistsManager

            PlaylistsManager.save_upgrade_review(
                review_path,
                pl_id,
                [prop],
                playlist_name="OfflineApply",
                last_scanned_position=0,
                total_playlist_items=1,
                scan_complete=True,
            )
            args = parser.parse_args(
                [
                    "--review-file", str(review_path),
                    "--backup-path", str(bp),
                    "--offline",
                    "--apply-auto",
                ]
            )
            self.assertEqual(mod.run_batch(args), 0)
            reloaded = SpotifyLibrary.from_backup(bp, auto_save=False)
            self.assertEqual([it.uri for it in reloaded.playlists.items(pl_id)], [t_new["uri"]])

            # 3. Complete review with compilation-only proposals persists pruned file
            rev_comp = tmp_path / "rev_comp.json"
            comp_prop = AlbumUpgradeProposal(
                playlist_id=pl_id,
                position=0,
                current_item=_make_pi(0, Track.from_api(t_old)),
                candidate=Track.from_api(t_comp),
                current_album_tracks=1,
                candidate_album_tracks=30,
                duration_diff_ms=0,
                name_similarity=1.0,
                requires_confirmation=False,
            )
            PlaylistsManager.save_upgrade_review(
                rev_comp,
                pl_id,
                [comp_prop],
                playlist_name="OfflineApply",
                last_scanned_position=0,
                total_playlist_items=1,
                scan_complete=True,
            )
            args_comp = parser.parse_args(["--review-file", str(rev_comp)])
            self.assertEqual(mod.run_batch(args_comp), 0)
            _, remaining_after_prune, _ = PlaylistsManager.load_upgrade_review(rev_comp)
            self.assertEqual(remaining_after_prune, [])

            # 4. Metadata-only backup refuses to mark scan complete
            bp_meta = tmp_path / "meta.json"
            SpotifyLibrary(sp).backup.export_json(bp_meta, include_playlist_items=False)
            args_meta = parser.parse_args(
                [
                    "--playlist", "OfflineApply",
                    "--review-file", str(tmp_path / "meta_rev.json"),
                    "--backup-path", str(bp_meta),
                    "--offline",
                ]
            )
            with self.assertRaises(SpotifyLibraryError):
                mod.run_batch(args_meta)

            # 5. Live resolve_playlist 429 records cooldown and returns 2
            sp_rl = FakeSpotipy()

            def rl_pl(*a: Any, **kw: Any) -> dict[str, Any]:
                raise RateLimitError("429 on resolve", retry_after=300)

            sp_rl.current_user_playlists = rl_pl  # type: ignore[method-assign]
            rev_rl = tmp_path / "rl_rev.json"
            args_rl = parser.parse_args(
                [
                    "--playlist", "MissingOrLive",
                    "--review-file", str(rev_rl),
                    "--no-playlist-from-backup",
                ]
            )
            rc = mod.run_batch(args_rl, live_lib=SpotifyLibrary(sp_rl))
            self.assertEqual(rc, 2)
            self.assertTrue(rev_rl.with_suffix(".json.cooldown.json").is_file())

            # 6. Transient error mid-scan saves checkpoint before re-raising
            sp_err = FakeSpotipy()
            t_a = make_track("ta", "Song A", "Artist", album="Single A", album_total_tracks=1, isrc="USA")
            t_a_lp = make_track("talp", "Song A", "Artist", album="LP A", album_total_tracks=10, isrc="USA")
            t_b = make_track("tb", "Song B", "Artist", album="Single B", album_total_tracks=1, isrc="USB")
            for t in (t_a, t_a_lp, t_b):
                _seed_track(sp_err, t)
            pl_err = sp_err.user_playlist_create("test_user", "ErrScan")["id"]
            sp_err.playlist_add_items(pl_err, [t_a["uri"], t_b["uri"]])
            bp_err = tmp_path / "err_backup.json"
            SpotifyLibrary(sp_err).backup.export_json(bp_err)

            live_err = SpotifyLibrary(sp_err)

            def partial_then_boom(*a: Any, **kw: Any) -> list[AlbumUpgradeProposal]:
                kw["partial_out"].append(prop)
                kw["scan_state"]["last_scanned_position"] = 0
                kw["scan_state"]["total_playlist_items"] = 2
                raise RuntimeError("boom 502")

            live_err.playlists.find_album_upgrades = partial_then_boom  # type: ignore[method-assign]
            rev_err = tmp_path / "err_rev.json"
            args_err = parser.parse_args(
                [
                    "--playlist", "ErrScan",
                    "--review-file", str(rev_err),
                    "--backup-path", str(bp_err),
                    "--no-cache",
                ]
            )
            with self.assertRaises(RuntimeError):
                mod.run_batch(
                    args_err,
                    live_lib=live_err,
                    backup_lib=SpotifyLibrary.from_backup(bp_err, auto_save=False),
                )
            _, saved_props, saved_meta = PlaylistsManager.load_upgrade_review(rev_err)
            self.assertEqual(len(saved_props), 1)
            self.assertEqual(saved_meta["last_scanned_position"], 0)
            self.assertFalse(saved_meta["scan_complete"])

    def test_calibrate_api_buckets_fixes(self) -> None:
        mod = _load_script_module("calibrate_api_buckets")
        parser = mod.build_parser()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ledger = DailyBudgetLedger(tmp_path / "budget.db")
            try:
                sp = FakeSpotipy()
                tracker = QuotaTracker(daily_budget=ledger, throttle=False, min_interval_seconds=0.0)
                live_lib = SpotifyLibrary(sp, quota_tracker=tracker)

                # 1. Invalid args rejected
                with self.assertRaises(ValueError):
                    mod.run_calibration(
                        parser.parse_args(["--max-calls", "0", "--yes"]),
                        live_lib=live_lib,
                        sleeper=lambda _: None,
                    )
                with self.assertRaises(ValueError):
                    mod.run_calibration(
                        parser.parse_args(["--safety-factor", "1.5", "--yes"]),
                        live_lib=live_lib,
                        sleeper=lambda _: None,
                    )

                # 2. --apply-recommended MUST NOT apply cap_reached limits
                orig_lib_limit = ledger.get_limit("library")
                report_cap = tmp_path / "cap.json"
                mod.run_calibration(
                    parser.parse_args(
                        [
                            "--bucket", "profile",
                            "--interval", "0.0",
                            "--max-calls", "3",
                            "--output", str(report_cap),
                            "--apply-recommended",
                            "--yes",
                        ]
                    ),
                    live_lib=live_lib,
                    sleeper=lambda _: None,
                )
                self.assertEqual(ledger.get_limit("library"), orig_lib_limit)

                # 3. Non-429 error sets recommended_safe_limit to None
                def fail_me() -> dict[str, Any]:
                    raise _FakeHTTPStatusError(500, "Server Error")

                sp.current_user = fail_me  # type: ignore[method-assign]
                res_err = mod.calibrate_bucket(
                    live_lib,
                    "profile",
                    playlist_id="pl1",
                    artist_id="art1",
                    interval=0.0,
                    max_calls=5,
                    sleeper=lambda _: None,
                )
                self.assertEqual(res_err["status"], "error")
                self.assertIsNone(res_err["recommended_safe_limit"])

                # 4. Shared ledger_bucket selection prefers quota_hit and ignores cap_reached
                selected = mod._select_applicable_recommendations(
                    [
                        {
                            "ledger_bucket": "catalog",
                            "status": "quota_hit",
                            "estimated_24h_limit": 600,
                            "recommended_safe_limit": 570,
                        },
                        {
                            "ledger_bucket": "catalog",
                            "status": "cap_reached",
                            "estimated_24h_limit": 5,
                            "recommended_safe_limit": 4,
                        },
                    ]
                )
                self.assertEqual(selected, {"catalog": 570})

                # 5. KeyboardInterrupt saves partial "interrupted" result in report
                call_n = {"n": 0}

                def interrupt_on_third(*a: Any, **kw: Any) -> dict[str, Any]:
                    call_n["n"] += 1
                    if call_n["n"] >= 3:
                        raise KeyboardInterrupt()
                    return {"items": [], "total": 0}

                sp.current_user_playlists = interrupt_on_third  # type: ignore[method-assign]
                report_int = tmp_path / "interrupted.json"
                mod.run_calibration(
                    parser.parse_args(
                        [
                            "--bucket", "playlists",
                            "--interval", "0.0",
                            "--max-calls", "10",
                            "--output", str(report_int),
                            "--yes",
                        ]
                    ),
                    live_lib=live_lib,
                    sleeper=lambda _: None,
                )
                self.assertTrue(report_int.is_file())
                saved = json.loads(report_int.read_text(encoding="utf-8"))
                self.assertEqual(saved["results"][0]["status"], "interrupted")
                self.assertEqual(saved["results"][0]["calls_ok_this_run"], 2)
                self.assertIsNone(saved["results"][0]["recommended_safe_limit"])
            finally:
                ledger.close()


class SecondPassBugFixTests(unittest.TestCase):
    """Regression tests for the second-pass codebase audit fixes."""

    def test_load_env_file_fallback_strips_export_prefix(self) -> None:
        from spotify_library.auth import load_env_file

        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "# comment\n"
                "export SPOTIPY_CLIENT_ID='cid_from_export'\n"
                "export  SPOTIPY_REDIRECT_URI=\"http://127.0.0.1:8888/callback\"\n"
                "export =ignored_empty_key\n"
                "PLAIN_KEY=plain_val\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
                "builtins.__import__",
                side_effect=lambda name, *a, **kw: (
                    (_ for _ in ()).throw(ImportError("no dotenv"))
                    if name == "dotenv"
                    else __import__(name, *a, **kw)
                ),
            ):
                loaded = load_env_file(env_path)
                self.assertTrue(loaded)
                self.assertEqual(os.environ.get("SPOTIPY_CLIENT_ID"), "cid_from_export")
                self.assertEqual(
                    os.environ.get("SPOTIPY_REDIRECT_URI"),
                    "http://127.0.0.1:8888/callback",
                )
                self.assertEqual(os.environ.get("PLAIN_KEY"), "plain_val")
                self.assertNotIn("", os.environ)

    def test_check_budget_exceeds_configured_limit_reports_clear_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = DailyBudgetLedger(Path(tmp) / "budget.sqlite", clock=lambda: 1000.0)
            try:
                ledger.set_limit("playlists", 10)
                with self.assertRaises(DailyBudgetExceededError) as cm:
                    ledger.check_budget({"playlists": 25})
                self.assertEqual(cm.exception.bucket, "playlists")
                self.assertEqual(cm.exception.limit, 10)
                self.assertIsNone(cm.exception.retry_after)
                self.assertIn("exceeds the configured 24h budget limit", str(cm.exception))
                self.assertNotIn("Oldest slot opens", str(cm.exception))

                ledger.set_limit("total", 20)
                ledger.set_limit("playlists", 50)
                with self.assertRaises(DailyBudgetExceededError) as cm_tot:
                    ledger.check_budget({"playlists": 25})
                self.assertEqual(cm_tot.exception.bucket, "total")
                self.assertIsNone(cm_tot.exception.retry_after)
                self.assertIn("exceeds the configured 24h TOTAL budget limit", str(cm_tot.exception))
            finally:
                ledger.close()

    def test_upgrade_lookup_cache_corrupt_payload_treated_as_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = UpgradeLookupCache(Path(tmp) / "cache.sqlite")
            try:
                # Corrupt JSON payloads (non-dict entries inside lists)
                cache._conn.execute(
                    "INSERT INTO lookup_cache (namespace, cache_key, payload, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    ("search", "bad_s", json.dumps(["not-a-dict"]), 1000.0),
                )
                cache._conn.execute(
                    "INSERT INTO lookup_cache (namespace, cache_key, payload, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    ("artist_albums", "bad_a", json.dumps(["not-a-dict"]), 1000.0),
                )
                cache._conn.execute(
                    "INSERT INTO lookup_cache (namespace, cache_key, payload, updated_at) "
                    "VALUES (?, ?, ?, ?)",
                    ("album_tracks", "bad_t", json.dumps(["not-a-dict"]), 1000.0),
                )
                cache._conn.commit()

                self.assertIsNone(cache.get_search("bad_s"))
                self.assertIsNone(cache.get_artist_albums("bad_a"))
                self.assertIsNone(cache.get_album_tracks("bad_t"))
                self.assertEqual(cache.hits, 0)
                self.assertEqual(cache.misses, 3)
            finally:
                cache.close()

    def test_from_oauth_with_existing_quota_tracker_does_not_open_extra_ledger(self) -> None:
        from spotify_library.auth import SpotifyAuthConfig

        fake_sp = FakeSpotipy()
        tracker = QuotaTracker(daily_budget=None)
        cfg = SpotifyAuthConfig(client_id="cid", client_secret="sec")
        with mock.patch(
            "spotify_library.client.create_spotipy_client", return_value=fake_sp
        ), mock.patch("spotify_library.client._resolve_daily_budget") as resolve_mock:
            lib = SpotifyLibrary.from_oauth(
                cfg,
                quota_tracker=tracker,
                daily_budget=True,
                progress=False,
            )
            resolve_mock.assert_not_called()
            self.assertIs(lib.quota, tracker)

    def test_quota_lockout_key_matches_full_pagination_url_and_relative_path(self) -> None:
        k_rel = QuotaTracker._lockout_key("GET playlists/5598jjd11zLOzDSs95F4Ws/items")
        k_next = QuotaTracker._lockout_key(
            "GET https://api.spotify.com/v1/playlists/5598jjd11zLOzDSs95F4Ws/items"
        )
        self.assertEqual(k_rel, k_next)
        self.assertEqual(k_next, "GET playlists/{id}/items")

    def test_parse_spotify_ref_rejects_lookalike_domain(self) -> None:
        from spotify_library.exceptions import InvalidSpotifyIDError

        self.assertEqual(
            parse_spotify_ref("https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT"),
            ("track", "4cOdK2wGLETKBW3PvgPWqT"),
        )
        with self.assertRaises(InvalidSpotifyIDError):
            parse_spotify_ref("https://evilspotify.com/track/4cOdK2wGLETKBW3PvgPWqT")
        with self.assertRaises(InvalidSpotifyIDError):
            parse_spotify_ref("https://spotify.com.attacker.test/track/4cOdK2wGLETKBW3PvgPWqT")

    def test_offline_none_playlist_item_local_uri_and_structured_search(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track(
            "t1",
            "Don't Stop",
            "The Chainsmokers",
            album="Collage",
            isrc="USQX91601347",
        )
        _seed_track(sp, t1)
        pl_id = sp.user_playlist_create("test_user", "Offline Edge")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"]])

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            SpotifyLibrary(sp).backup.export_json(bp)
            # Inject a None tombstone into playlist items
            raw = json.loads(bp.read_text(encoding="utf-8"))
            raw["playlists"][0]["items"].append(None)
            bp.write_text(json.dumps(raw), encoding="utf-8")

            offline = SpotifyLibrary.from_backup(bp, auto_save=True)
            items = offline.playlists.items(pl_id)
            self.assertEqual(len(items), 2)

            # Replacing a None slot in-place does not crash
            offline.sp.replace_playlist_item_at(pl_id, 1, Track.from_api(t1))
            self.assertEqual(offline.playlists.items(pl_id)[1].uri, t1["uri"])

            # Adding a spotify:local: URI sets is_local=True and id=""
            local_uri = "spotify:local:My%20Artist:My%20Album:My%20Track:180"
            resolved = offline.sp._resolve_uri(local_uri)
            self.assertTrue(resolved["is_local"])
            self.assertTrue(resolved["track"]["is_local"])
            self.assertEqual(resolved["track"]["id"], "")
            self.assertEqual(resolved["track"]["name"], "My Track")
            self.assertEqual(resolved["track"]["duration_ms"], 180_000)

            # Structured field queries work in offline search
            hits = offline.search.tracks(
                'track:"Don\'t Stop" artist:"The Chainsmokers"', limit=5
            )
            self.assertEqual([h.id for h in hits], ["t1"])
            isrc_hits = offline.search.tracks('isrc:"USQX91601347"', limit=5)
            self.assertEqual([h.id for h in isrc_hits], ["t1"])

    def test_refresh_playlist_deduplicates_local_ids_and_rejects_offline_id(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "Song 1", "Artist")
        _seed_track(sp, t1)
        pl_id = sp.user_playlist_create("test_user", "Dup Backup")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"]])

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "library.json"
            live = SpotifyLibrary(sp)
            live.backup.export_json(bp)

            # Duplicate the same playlist entry in the JSON + add an offline_pl_* entry
            raw = json.loads(bp.read_text(encoding="utf-8"))
            raw["playlists"].append(dict(raw["playlists"][0]))
            raw["playlists"].append(
                {
                    "id": "offline_pl_1",
                    "name": "Local Only",
                    "owner_id": "test_user",
                    "items": [],
                }
            )
            bp.write_text(json.dumps(raw), encoding="utf-8")

            # Refresh by name resolves locally (0 list calls) despite duplicate entries
            list_calls = {"n": 0}
            orig_list = sp.current_user_playlists

            def counting_list(*a: Any, **kw: Any) -> dict[str, Any]:
                list_calls["n"] += 1
                return orig_list(*a, **kw)

            sp.current_user_playlists = counting_list  # type: ignore[method-assign]
            info = live.backup.refresh_playlist("Dup Backup", bp)
            self.assertEqual(info["playlist_id"], pl_id)
            self.assertEqual(list_calls["n"], 0)

            # Refreshing an unpushed offline_pl_* fails clearly without hitting Spotify
            with self.assertRaises(SpotifyLibraryError) as cm:
                live.backup.refresh_playlist("Local Only", bp)
            self.assertIn("offline_pl_1", str(cm.exception))
            self.assertIn("playlists push", str(cm.exception))

    def test_restore_snapshot_read_only_upfront_collaborative_and_corrupt_items(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "Song 1", "Artist")
        _seed_track(sp, t1)

        snap = {
            "user": {"id": sp.user["id"]},
            "saved_tracks": [],
            "saved_albums": [],
            "followed_artists": [],
            "saved_shows": [],
            "saved_episodes": [],
            "saved_audiobooks": [],
            "playlists": [
                {
                    "id": "pl_missing",
                    "name": "Collab Public",
                    "owner_id": sp.user["id"],
                    "public": True,
                    "collaborative": True,
                    "items": [
                        None,
                        {"track": None},
                        {"track": {"uri": "spotify:track:"}},
                        {"track": {"uri": "spotify:local:A:B:C:10"}},
                        {"track": {"uri": t1["uri"]}},
                    ],
                }
            ],
        }

        ro_lib = SpotifyLibrary(sp, read_only=True)
        calls_before = ro_lib.quota.session_calls
        with self.assertRaises(ReadOnlyModeError):
            ro_lib.backup.restore_snapshot(snap, restore_playlists=True)
        self.assertEqual(ro_lib.quota.session_calls, calls_before)

        live = SpotifyLibrary(sp)
        results = live.backup.restore_snapshot(snap, restore_playlists=True)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].count, 1)
        created_pl = live.playlists.list()[0]
        self.assertTrue(created_pl.public)
        self.assertFalse(created_pl.collaborative)
        self.assertEqual([it.uri for it in live.playlists.items(created_pl.id)], [t1["uri"]])

    def test_search_pagination_handles_none_entries_without_truncating_or_overlapping(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "Alpha", "Artist")
        t2 = make_track("t2", "Beta", "Artist")
        t3 = make_track("t3", "Gamma", "Artist")
        seen_offsets: list[int] = []

        def paged_search(q: str, type: str = "track", limit: int = 10, offset: int = 0, **kw: Any) -> dict[str, Any]:
            seen_offsets.append(offset)
            if offset == 0:
                return {
                    "tracks": {
                        "items": [t1, None, t2],
                        "next": "https://api.spotify.com/v1/search?offset=3",
                    }
                }
            if offset == 3:
                return {"tracks": {"items": [t3], "next": None}}
            return {"tracks": {"items": [], "next": None}}

        sp.search = paged_search  # type: ignore[method-assign]
        lib = SpotifyLibrary(sp)
        # Force MAX_PAGE_SIZE=3 so page 1 has raw_len == page_limit (3) with 1 None
        orig_max = lib.search.MAX_PAGE_SIZE
        lib.search.MAX_PAGE_SIZE = 3
        try:
            tracks = lib.search.tracks("test", limit=3)
        finally:
            lib.search.MAX_PAGE_SIZE = orig_max
        self.assertEqual([t.id for t in tracks], ["t1", "t2", "t3"])
        self.assertEqual(seen_offsets, [0, 3])

    def test_tracks_remove_matching_and_playlists_deduplicate_upfront_read_only(self) -> None:
        sp = FakeSpotipy()
        t1 = make_track("t1", "Song", "Artist")
        _seed_track(sp, t1)
        sp.current_user_saved_tracks_add(["t1"])
        pl_id = sp.user_playlist_create("test_user", "Dupes")["id"]
        sp.playlist_add_items(pl_id, [t1["uri"], t1["uri"]])

        ro = SpotifyLibrary(sp, read_only=True)
        before = ro.quota.session_calls
        with self.assertRaises(ReadOnlyModeError):
            ro.tracks.remove_matching(artist="Artist")
        with self.assertRaises(ReadOnlyModeError):
            ro.playlists.deduplicate(pl_id)
        self.assertEqual(ro.quota.session_calls, before)

    def test_shows_episodes_limit_zero_makes_zero_api_calls(self) -> None:
        sp = FakeSpotipy()
        lib = SpotifyLibrary(sp)
        before = lib.quota.session_calls
        self.assertEqual(lib.shows.episodes("show123", limit=0), [])
        self.assertEqual(lib.shows.episodes("show123", limit=-5), [])
        self.assertEqual(lib.quota.session_calls, before)

    def test_cli_from_review_prunes_completed_and_declined_on_interruption(self) -> None:
        sp = FakeSpotipy()
        t1_old = make_track("t1old", "One", "Artist", album="Single 1", album_total_tracks=1, duration_ms=200_000)
        t1_new = make_track("t1new", "One", "Artist", album="LP 1", album_total_tracks=12, duration_ms=200_000)
        t2_old = make_track("t2old", "Two", "Artist", album="Single 2", album_total_tracks=1, duration_ms=200_000)
        t2_new = make_track("t2new", "Two", "Artist", album="LP 2", album_total_tracks=12, duration_ms=200_000)
        t3_old = make_track("t3old", "Three", "Artist", album="Single 3", album_total_tracks=1, duration_ms=200_000)
        t3_new = make_track("t3new", "Three", "Artist", album="LP 3", album_total_tracks=12, duration_ms=210_000)
        for tr in (t1_old, t1_new, t2_old, t2_new, t3_old, t3_new):
            _seed_track(sp, tr)

        pl_id = sp.user_playlist_create("test_user", "Interrupt Mix")["id"]
        sp.playlist_add_items(pl_id, [t1_old["uri"], t2_old["uri"], t3_old["uri"]])

        props = [
            AlbumUpgradeProposal(
                playlist_id=pl_id,
                position=0,
                current_item=_make_pi(0, Track.from_api(t1_old)),
                candidate=Track.from_api(t1_new),
                current_album_tracks=1,
                candidate_album_tracks=12,
                duration_diff_ms=0,
                name_similarity=1.0,
                requires_confirmation=False,
            ),
            AlbumUpgradeProposal(
                playlist_id=pl_id,
                position=1,
                current_item=_make_pi(1, Track.from_api(t2_old)),
                candidate=Track.from_api(t2_new),
                current_album_tracks=1,
                candidate_album_tracks=12,
                duration_diff_ms=0,
                name_similarity=1.0,
                requires_confirmation=False,
            ),
            AlbumUpgradeProposal(
                playlist_id=pl_id,
                position=2,
                current_item=_make_pi(2, Track.from_api(t3_old)),
                candidate=Track.from_api(t3_new),
                current_album_tracks=1,
                candidate_album_tracks=12,
                duration_diff_ms=10_000,
                name_similarity=1.0,
                requires_confirmation=True,
            ),
        ]

        # Fail on the 2nd swap (remember swaps run descending: pos 1 first, then pos 0)
        add_calls = {"n": 0}
        orig_add = sp.playlist_add_items

        def fail_second_swap(pid: str, items: list[str], position: int | None = None) -> dict[str, Any]:
            add_calls["n"] += 1
            if add_calls["n"] == 2:
                raise RateLimitError("429 on second swap", retry_after=120)
            return orig_add(pid, items, position=position)

        sp.playlist_add_items = fail_second_swap  # type: ignore[method-assign]
        live = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            rev = Path(tmp) / "review.json"
            live.playlists.save_upgrade_review(
                rev, pl_id, props, playlist_name="Interrupt Mix", scan_complete=True
            )
            runner = CliRunner()
            with mock.patch.object(CLIContext, "get_library", return_value=live):
                # User declines review item at pos 2 ("n"); pos 1 succeeds, pos 0 hits 429
                res = runner.invoke(
                    cli,
                    ["--online", "playlists", "upgrade-albums", "--from-review", str(rev)],
                    input="n\n",
                )
            self.assertNotEqual(res.exit_code, 0)
            _, remaining, _ = live.playlists.load_upgrade_review(rev)
            # Pos 1 (completed) and pos 2 (declined) pruned; pos 0 (failed) preserved!
            self.assertEqual([p.position for p in remaining], [0])

    def test_cli_save_review_checkpoints_on_transient_error_and_zsh_completion_uses_custom_python(
        self,
    ) -> None:
        sp = FakeSpotipy()
        t1_old = make_track("t1old", "One", "Artist", album="Single 1", album_total_tracks=1)
        t1_new = make_track("t1new", "One", "Artist", album="LP 1", album_total_tracks=12)
        t2_old = make_track("t2old", "Two", "Artist", album="Single 2", album_total_tracks=1)
        for tr in (t1_old, t1_new, t2_old):
            _seed_track(sp, tr)

        pl_id = sp.user_playlist_create("test_user", "Transient Mix")["id"]
        sp.playlist_add_items(pl_id, [t1_old["uri"], t2_old["uri"]])

        search_n = {"n": 0}

        def flaky_search(q: str, **kw: Any) -> dict[str, Any]:
            search_n["n"] += 1
            if search_n["n"] == 1:
                return {"tracks": {"items": [t1_new], "next": None}}
            raise AuthenticationError("token expired mid-scan")

        sp.search = flaky_search  # type: ignore[method-assign]
        live = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            rev = Path(tmp) / "partial.json"
            runner = CliRunner()
            with mock.patch.object(CLIContext, "get_library", return_value=live):
                res = runner.invoke(
                    cli,
                    [
                        "--online",
                        "playlists",
                        "upgrade-albums",
                        "Transient Mix",
                        "--no-check-artist-albums",
                        "--no-cache",
                        "--save-review",
                        str(rev),
                    ],
                )
            self.assertNotEqual(res.exit_code, 0)
            self.assertTrue(rev.is_file())
            _, saved_props, meta = live.playlists.load_upgrade_review(rev)
            self.assertEqual([p.position for p in saved_props], [0])
            self.assertEqual(meta["last_scanned_position"], 0)
            self.assertFalse(meta["scan_complete"])

            # Zsh completion with custom --python should not hardcode $+commands[python3]
            zsh_res = runner.invoke(
                cli, ["completion", "zsh", "--python", "/opt/anaconda3/bin/python"]
            )
            self.assertEqual(zsh_res.exit_code, 0)
            self.assertNotIn("commands[python3]", zsh_res.output)
            self.assertIn("command -v /opt/anaconda3/bin/python", zsh_res.output)

    def test_batch_script_validates_limits_and_prunes_on_transient_apply_error(self) -> None:
        mod = _load_script_module("upgrade_playlist_batch")
        parser = mod.build_parser()

        with tempfile.TemporaryDirectory() as tmp:
            rev = Path(tmp) / "rev.json"
            with self.assertRaises(ValueError):
                mod.run_batch(
                    parser.parse_args(
                        ["--review-file", str(rev), "--max-api-calls", "0"]
                    )
                )
            with self.assertRaises(ValueError):
                mod.run_batch(
                    parser.parse_args(
                        ["--review-file", str(rev), "--max-apply-swaps", "0"]
                    )
                )

            sp = FakeSpotipy()
            t1_old = make_track("t1old", "One", "Artist", album="Single 1", album_total_tracks=1)
            t1_new = make_track("t1new", "One", "Artist", album="LP 1", album_total_tracks=12)
            t2_old = make_track("t2old", "Two", "Artist", album="Single 2", album_total_tracks=1)
            t2_new = make_track("t2new", "Two", "Artist", album="LP 2", album_total_tracks=12)
            for tr in (t1_old, t1_new, t2_old, t2_new):
                _seed_track(sp, tr)
            pl_id = sp.user_playlist_create("test_user", "Batch Mix")["id"]
            sp.playlist_add_items(pl_id, [t1_old["uri"], t2_old["uri"]])

            props = [
                AlbumUpgradeProposal(
                    playlist_id=pl_id,
                    position=0,
                    current_item=_make_pi(0, Track.from_api(t1_old)),
                    candidate=Track.from_api(t1_new),
                    current_album_tracks=1,
                    candidate_album_tracks=12,
                    duration_diff_ms=0,
                    name_similarity=1.0,
                    requires_confirmation=False,
                ),
                AlbumUpgradeProposal(
                    playlist_id=pl_id,
                    position=1,
                    current_item=_make_pi(1, Track.from_api(t2_old)),
                    candidate=Track.from_api(t2_new),
                    current_album_tracks=1,
                    candidate_album_tracks=12,
                    duration_diff_ms=0,
                    name_similarity=1.0,
                    requires_confirmation=False,
                ),
            ]
            live = SpotifyLibrary(sp)
            live.playlists.save_upgrade_review(
                rev, pl_id, props, playlist_name="Batch Mix", scan_complete=True
            )

            add_calls = {"n": 0}
            orig_add = sp.playlist_add_items

            def fail_on_second(pid: str, items: list[str], position: int | None = None) -> dict[str, Any]:
                add_calls["n"] += 1
                if add_calls["n"] == 2:
                    raise RuntimeError("transient 502 during apply")
                return orig_add(pid, items, position=position)

            sp.playlist_add_items = fail_on_second  # type: ignore[method-assign]
            with self.assertRaises(RuntimeError):
                mod.run_batch(
                    parser.parse_args(
                        [
                            "--review-file",
                            str(rev),
                            "--apply-auto",
                            "--max-apply-swaps",
                            "2",
                        ]
                    ),
                    live_lib=live,
                )
            # Pos 1 succeeded before pos 0 threw RuntimeError -> pos 1 must be pruned!
            _, remaining, _ = live.playlists.load_upgrade_review(rev)
            self.assertEqual([p.position for p in remaining], [0])


if __name__ == "__main__":
    unittest.main()
