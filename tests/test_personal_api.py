"""Tests for Spotify Dec 2026 Personal Web API compliance, ISRC upgrades, 5xx safety, and 404 guards."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from unittest.mock import patch

from spotify_library.cache import UpgradeLookupCache
from spotify_library.cli import main as cli_main
from spotify_library.client import SpotifyLibrary
from spotify_library.models import Album, Playlist, PlaylistItem, Track, UserProfile
from spotify_library.quota import QuotaTracker, QuotaTrackingProxy

from fake_spotipy import FakeSpotipy, make_audiobook, make_track


class _FakeHttpError(Exception):
    def __init__(self, http_status: int, msg: str = "error") -> None:
        super().__init__(msg)
        self.http_status = http_status
        self.msg = msg
        self.headers: dict[str, str] = {}


class _RecordingPersonalClient:
    """Minimal Spotipy-like client recording Personal API _get/_post/_put/_delete calls."""

    def __init__(self, *, reject_positions_400: bool = False) -> None:
        self.calls: list[tuple[str, str, Any, dict[str, Any]]] = []
        self.reject_positions_400 = reject_positions_400
        self.legacy_specific_remove_calls: list[tuple[str, Any]] = []

    def _internal_call(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        return None

    def current_user(self) -> dict[str, Any]:
        return {"id": "u1", "account_id": "acc_immutable_1", "display_name": "Test"}

    def _get(self, url: str, args: Any = None, payload: Any = None, **kwargs: Any) -> Any:
        self.calls.append(("GET", url, payload, dict(kwargs)))
        if url == "me/library/contains":
            uris = str(kwargs.get("uris", "")).split(",")
            return [idx % 2 == 0 for idx, _ in enumerate(uris) if _]
        if url.endswith("/items"):
            return {
                "items": [
                    {
                        "added_at": "2026-06-01T00:00:00Z",
                        "added_by": {"id": "u1"},
                        "is_local": False,
                        "item": make_track("t1", "Song One", "Artist A", isrc="US1234500001"),
                    }
                ],
                "total": 1,
                "limit": 100,
                "offset": 0,
                "next": None,
            }
        return {}

    def _post(self, url: str, args: Any = None, payload: Any = None, **kwargs: Any) -> Any:
        self.calls.append(("POST", url, payload, dict(kwargs)))
        if url == "me/playlists":
            return {
                "id": "pl_new",
                "name": payload["name"],
                "uri": "spotify:playlist:pl_new",
                "description": payload.get("description", ""),
                "owner": {"id": "u1", "display_name": "Test"},
                "public": payload.get("public", False),
                "collaborative": payload.get("collaborative", False),
                "items": {"total": 0},
            }
        return {"snapshot_id": "snap_post"}

    def _put(self, url: str, args: Any = None, payload: Any = None, **kwargs: Any) -> Any:
        self.calls.append(("PUT", url, payload, dict(kwargs)))
        return {"snapshot_id": "snap_put"}

    def _delete(self, url: str, args: Any = None, payload: Any = None, **kwargs: Any) -> Any:
        self.calls.append(("DELETE", url, payload, dict(kwargs)))
        if (
            self.reject_positions_400
            and url.endswith("/items")
            and isinstance(payload, dict)
            and any("positions" in item for item in payload.get("items", []))
        ):
            raise _FakeHttpError(400, "positions not supported")
        return {"snapshot_id": "snap_del"}

    def playlist_remove_specific_occurrences_of_items(
        self, playlist_id: str, items: list[dict[str, Any]]
    ) -> dict[str, Any]:
        self.legacy_specific_remove_calls.append((playlist_id, items))
        return {"snapshot_id": "snap_legacy"}


class TestPersonalApiCompliance(unittest.TestCase):
    def test_non_idempotent_post_methods_never_auto_retry_on_5xx(self) -> None:
        attempts: dict[str, int] = {"playlist_add_items": 0, "user_playlist_create": 0, "_post": 0, "search": 0}

        class FlakyClient:
            def playlist_add_items(self, pl_id: str, items: list[str], position: int | None = None) -> None:
                attempts["playlist_add_items"] += 1
                raise _FakeHttpError(502, "Bad Gateway")

            def user_playlist_create(self, **kwargs: Any) -> dict[str, Any]:
                attempts["user_playlist_create"] += 1
                raise _FakeHttpError(503, "Service Unavailable")

            def _post(self, url: str, payload: Any = None) -> dict[str, Any]:
                attempts["_post"] += 1
                raise _FakeHttpError(500, "Internal Server Error")

            def search(self, **kwargs: Any) -> dict[str, Any]:
                attempts["search"] += 1
                if attempts["search"] < 2:
                    raise _FakeHttpError(502, "Transient")
                return {"tracks": {"items": []}}

        tracker = QuotaTracker(sleeper=lambda _: None)
        proxy = QuotaTrackingProxy(FlakyClient(), tracker)

        with self.assertRaises(_FakeHttpError):
            proxy.playlist_add_items("pl1", ["spotify:track:t1"])
        with self.assertRaises(_FakeHttpError):
            proxy.user_playlist_create(user="u1", name="Mix")
        with self.assertRaises(_FakeHttpError):
            proxy._post("playlists/pl1/items", payload={"uris": ["spotify:track:t1"]})

        self.assertEqual(attempts["playlist_add_items"], 1)
        self.assertEqual(attempts["user_playlist_create"], 1)
        self.assertEqual(attempts["_post"], 1)

        # Safe GET search still retries transient 502 cleanly
        res = proxy.search(q="test", type="track", limit=5)
        self.assertEqual(res, {"tracks": {"items": []}})
        self.assertEqual(attempts["search"], 2)

    def test_isrc_first_upgrade_resolves_in_single_search_without_artist_albums(self) -> None:
        sp = FakeSpotipy()
        single = make_track(
            "t_single",
            name="Midnight Drive",
            artist="Neon Pulse",
            album="Midnight Drive - Single",
            duration_ms=200_000,
            album_type="single",
            album_total_tracks=1,
            album_id="alb_single",
            isrc="USNP12600042",
            popularity=0,
        )
        deluxe = make_track(
            "t_deluxe",
            name="Midnight Drive",
            artist="Neon Pulse",
            album="City Lights (Deluxe)",
            duration_ms=200_150,
            album_type="album",
            album_total_tracks=22,
            album_id="alb_deluxe",
            isrc="USNP12600042",
            popularity=0,
        )
        # Same track count compilation should lose to studio album tie-breaker
        comp = make_track(
            "t_comp",
            name="Midnight Drive",
            artist="Neon Pulse",
            album="Summer Hits 2026",
            duration_ms=200_150,
            album_type="compilation",
            album_total_tracks=22,
            album_id="alb_comp",
            isrc="USNP12600042",
            popularity=0,
        )
        for t in (single, deluxe, comp):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Test Mix", tracks=[single])

        search_queries: list[str] = []
        orig_search = sp.search

        def tracking_search(q: str, **kwargs: Any) -> dict[str, Any]:
            search_queries.append(q)
            return orig_search(q=q, **kwargs)

        sp.search = tracking_search  # type: ignore[method-assign]
        artist_album_calls = 0
        orig_artist_albums = sp.artist_albums

        def tracking_artist_albums(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal artist_album_calls
            artist_album_calls += 1
            return orig_artist_albums(*args, **kwargs)

        sp.artist_albums = tracking_artist_albums  # type: ignore[method-assign]

        lib = SpotifyLibrary(sp)
        state: dict[str, Any] = {}
        with tempfile.TemporaryDirectory() as tmp:
            cache = UpgradeLookupCache(Path(tmp) / "cache.sqlite")
            proposals = lib.playlists.find_album_upgrades(
                "pl1",
                exclude_compilations=False,
                check_artist_albums=True,
                lookup_cache=cache,
                scan_state=state,
            )
            cache.close()

        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].candidate.id, "t_deluxe")
        self.assertFalse(proposals[0].requires_confirmation)
        self.assertEqual(state["isrc_matches"], 1)
        # Only the ISRC search ran; no title+artist fallback and no artist_albums calls!
        self.assertEqual(search_queries, ["isrc:USNP12600042"])
        self.assertEqual(artist_album_calls, 0)

    def test_isrc_falls_back_to_text_search_when_remaster_has_different_isrc(self) -> None:
        sp = FakeSpotipy()
        single = make_track(
            "t_single",
            name="Ocean Echo",
            artist="Blue Tide",
            album="Ocean Echo - Single",
            duration_ms=190_000,
            album_type="single",
            album_total_tracks=1,
            album_id="alb_single",
            isrc="USOLD1999001",
        )
        remaster_album = make_track(
            "t_remaster",
            name="Ocean Echo",
            artist="Blue Tide",
            album="Deep Sea (Expanded)",
            duration_ms=190_200,
            album_type="album",
            album_total_tracks=16,
            album_id="alb_remaster",
            isrc="USNEW2026999",
        )
        for t in (single, remaster_album):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Mix", tracks=[single])

        search_queries: list[str] = []
        orig_search = sp.search

        def tracking_search(q: str, **kwargs: Any) -> dict[str, Any]:
            search_queries.append(q)
            return orig_search(q=q, **kwargs)

        sp.search = tracking_search  # type: ignore[method-assign]

        lib = SpotifyLibrary(sp)
        state: dict[str, Any] = {}
        proposals = lib.playlists.find_album_upgrades(
            "pl1", check_artist_albums=False, scan_state=state
        )

        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].candidate.id, "t_remaster")
        self.assertEqual(state["isrc_matches"], 0)
        self.assertEqual(search_queries, ["isrc:USOLD1999001", "ocean echo Blue Tide"])

    def test_editorial_playlist_404_skipped_in_backup_and_unavailable_audit(self) -> None:
        sp = FakeSpotipy()
        ok_track = make_track("t1", "Fine Song", "Artist A")
        unavail = make_track("t2", "Gone Song", "Artist B")
        unavail["is_playable"] = False
        for t in (ok_track, unavail):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl_user", "My Mix", tracks=[ok_track, unavail])
        sp.seed_playlist("pl_editorial", "Discover Weekly", owner_id="spotify", tracks=[ok_track])

        orig_playlist_items = sp.playlist_items

        def guarded_playlist_items(playlist_id: str, **kwargs: Any) -> dict[str, Any]:
            if playlist_id == "pl_editorial":
                raise _FakeHttpError(404, "Not Found")
            return orig_playlist_items(playlist_id, **kwargs)

        sp.playlist_items = guarded_playlist_items  # type: ignore[method-assign]

        lib = SpotifyLibrary(sp)

        # Backup snapshot skips the 404 editorial playlist without aborting
        snap = lib.backup.snapshot()
        by_id = {pl["id"]: pl for pl in snap.playlists}
        self.assertEqual(len(by_id["pl_user"]["items"]), 2)
        self.assertEqual(by_id["pl_editorial"]["items"], [])
        self.assertEqual(
            by_id["pl_editorial"]["items_unavailable_reason"], "spotify_editorial_404"
        )

        # Multi-playlist unavailable audit also skips 404 editorial playlist
        findings = lib.playlists.find_unavailable()
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].playlist_id, "pl_user")
        self.assertEqual(findings[0].item.id, "t2")

    def test_personal_api_transport_routes_and_40_uri_batching(self) -> None:
        raw_sp = _RecordingPersonalClient()
        lib = SpotifyLibrary(raw_sp)
        # Auto-detected because _RecordingPersonalClient exposes _internal_call
        self.assertTrue(lib.personal_api)

        # 45 albums should batch into 40 + 5 on PUT /me/library (not legacy 20+20+5!)
        album_ids = [f"alb{i:02d}" for i in range(45)]
        add_res = lib.albums.add(album_ids)
        self.assertEqual(add_res.batches, 2)
        put_calls = [c for c in raw_sp.calls if c[0] == "PUT" and c[1] == "me/library"]
        self.assertEqual(len(put_calls), 2)
        self.assertEqual(len(put_calls[0][3]["uris"].split(",")), 40)
        self.assertTrue(put_calls[0][3]["uris"].startswith("spotify:album:alb00"))

        # Check contains uses GET /me/library/contains
        contains = lib.tracks.contains(["t1", "t2"])
        self.assertEqual(contains, {"t1": True, "t2": False})
        self.assertTrue(
            any(
                c[0] == "GET"
                and c[1] == "me/library/contains"
                and c[3]["uris"] == "spotify:track:t1,spotify:track:t2"
                for c in raw_sp.calls
            )
        )

        # Playlist create uses POST /me/playlists
        pl = lib.playlists.create("Personal Mix", description="Fresh")
        self.assertEqual(pl.id, "pl_new")
        self.assertTrue(any(c[0] == "POST" and c[1] == "me/playlists" for c in raw_sp.calls))

        # Playlist follow/unfollow use PUT/DELETE /me/library
        lib.playlists.follow("pl_new")
        lib.playlists.unfollow("pl_new")
        self.assertTrue(
            any(
                c[0] == "PUT"
                and c[1] == "me/library"
                and c[3]["uris"] == "spotify:playlist:pl_new"
                for c in raw_sp.calls
            )
        )
        self.assertTrue(
            any(
                c[0] == "DELETE"
                and c[1] == "me/library"
                and c[3]["uris"] == "spotify:playlist:pl_new"
                for c in raw_sp.calls
            )
        )

        # Playlist items GET / POST / PUT / DELETE use /playlists/{id}/items
        items = lib.playlists.items("pl_new")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].track.isrc, "US1234500001")
        lib.playlists.add_items("pl_new", ["t1"])
        lib.playlists.remove_items("pl_new", ["t1"])
        lib.playlists.replace_items("pl_new", ["t1"])
        lib.playlists.reorder_items("pl_new", 0, 1)
        paths = [(c[0], c[1]) for c in raw_sp.calls]
        self.assertIn(("GET", "playlists/pl_new/items"), paths)
        self.assertIn(("POST", "playlists/pl_new/items"), paths)
        self.assertIn(("DELETE", "playlists/pl_new/items"), paths)
        self.assertIn(("PUT", "playlists/pl_new/items"), paths)

    def test_remove_positions_falls_back_on_http_400(self) -> None:
        raw_sp = _RecordingPersonalClient(reject_positions_400=True)
        lib = SpotifyLibrary(raw_sp, personal_api=True)
        lib.playlists.remove_positions("pl_new", [0])
        self.assertEqual(len(raw_sp.legacy_specific_remove_calls), 1)
        self.assertEqual(raw_sp.legacy_specific_remove_calls[0][0], "pl_new")

    def test_models_personal_api_fields_and_offline_round_trip(self) -> None:
        user = UserProfile.from_api({"id": "u1", "account_id": "acc_999", "display_name": "Me"})
        self.assertEqual(user.account_id, "acc_999")

        album = Album.from_api(
            {
                "id": "a1",
                "name": None,
                "album_group": "album",
                "external_ids": {"upc": "00602458000001"},
            }
        )
        self.assertEqual(album.name, "")
        self.assertEqual(album.upc, "00602458000001")

        # Prefer items/item over deprecated tracks/track and handle nullable LocalTrackObject name
        pl = Playlist.from_api({"id": "p1", "name": "New", "items": {"total": 7}})
        self.assertEqual(pl.total_tracks, 7)

        pi = PlaylistItem.from_api(
            {
                "is_local": True,
                "item": {"id": None, "name": None, "type": "track", "uri": "spotify:local:::x:120"},
            },
            position=0,
        )
        self.assertTrue(pi.is_local)
        self.assertEqual(pi.name, "")

        # Offline backup round-trip preserves Track.isrc and UserProfile.account_id
        sp = FakeSpotipy()
        sp.user["account_id"] = "acc_roundtrip"
        t = make_track("t1", "Keep ISRC", "Artist", isrc="GBAAA2600001")
        sp.catalog_tracks[t["id"]] = t
        sp.saved_tracks.append({"added_at": "2026-06-01T00:00:00Z", "track": t})
        sp.seed_playlist("pl1", "P1", tracks=[t])
        live = SpotifyLibrary(sp)
        with tempfile.TemporaryDirectory() as tmp:
            snap_path = Path(tmp) / "lib.json"
            live.backup.export_json(snap_path)
            offline = SpotifyLibrary.from_backup(snap_path)
            self.assertEqual(offline.me.account_id, "acc_roundtrip")
            self.assertEqual(offline.tracks.list()[0].track.isrc, "GBAAA2600001")
            found = offline.search.tracks("isrc:GBAAA2600001")
            self.assertEqual([x.id for x in found], ["t1"])

    def test_search_guards_query_length_offset_and_audiobooks(self) -> None:
        sp = FakeSpotipy()
        book = make_audiobook("b1", "Deep Space Audio", author="Author X")
        sp.catalog_audiobooks["b1"] = book
        lib = SpotifyLibrary(sp)

        # >250 char query is safely truncated instead of raising 400
        long_query = "word " * 80
        res = lib.search.tracks(long_query, limit=5)
        self.assertEqual(res, [])

        # offset >= 1000 returns empty cleanly without hitting API limit error
        self.assertEqual(lib.search.tracks("anything", limit=10, offset=1000), [])

        # audiobooks search works
        books = lib.search.audiobooks("Deep Space")
        self.assertEqual([b.id for b in books], ["b1"])

    def test_cli_prints_friendly_180_day_invalid_grant_message(self) -> None:
        buf = io.StringIO()
        with (
            patch("spotify_library.cli.cli.main", side_effect=RuntimeError("invalid_grant: Refresh token revoked")),
            redirect_stderr(buf),
        ):
            code = cli_main(["--online", "summary"])
        self.assertEqual(code, 1)
        err = buf.getvalue()
        self.assertIn("180 days", err)
        self.assertIn(".spotify_cache", err)

    def test_upgrade_apply_fetches_playlist_once_and_reconciles_stale_positions(self) -> None:
        sp = FakeSpotipy()
        s1 = make_track("s1", "Track One", "Art A", "One - Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC1")
        a1 = make_track("a1", "Track One", "Art A", "Album One", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC1")
        s2 = make_track("s2", "Track Two", "Art B", "Two - Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC2")
        a2 = make_track("a2", "Track Two", "Art B", "Album Two", 200_000, album_type="album", album_total_tracks=14, isrc="ISRC2")
        s3 = make_track("s3", "Track Three", "Art C", "Three - Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC3")
        a3 = make_track("a3", "Track Three", "Art C", "Album Three", 200_000, album_type="album", album_total_tracks=16, isrc="ISRC3")
        extra = make_track("extra", "New Opener", "Art Z", "Z Album", 180_000, album_type="album", album_total_tracks=10)
        for t in (s1, a1, s2, a2, s3, a3, extra):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Big Mix", tracks=[s1, s2, s3])

        lib = SpotifyLibrary(sp)
        proposals = lib.playlists.find_album_upgrades("pl1", check_artist_albums=False)
        self.assertEqual(len(proposals), 3)

        # Simulate playlist edits during a multi-day scan: insert `extra` at pos 0, remove `s2`
        sp.playlist_items_store["pl1"] = [
            {"added_at": "2026-06-01T00:00:00Z", "added_by": {"id": "u1"}, "is_local": False, "track": extra},
            {"added_at": "2026-06-01T00:00:00Z", "added_by": {"id": "u1"}, "is_local": False, "track": s1},
            {"added_at": "2026-06-01T00:00:00Z", "added_by": {"id": "u1"}, "is_local": False, "track": s3},
        ]

        fetch_count = 0
        orig_items = sp.playlist_items

        def counting_items(*args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal fetch_count
            fetch_count += 1
            return orig_items(*args, **kwargs)

        sp.playlist_items = counting_items  # type: ignore[method-assign]

        res = lib.playlists.upgrade_to_largest_albums("pl1", proposals=proposals)
        # Playlist was fetched ONCE before the swap loop, NOT once per swap!
        self.assertEqual(fetch_count, 1)
        self.assertEqual(len(res.details["upgraded"]), 2)
        self.assertEqual(len(res.details["skipped_stale"]), 1)
        self.assertEqual(res.details["skipped_stale"][0]["current_track"]["id"], "s2")

        final_ids = [it["track"]["id"] for it in sp.playlist_items_store["pl1"]]
        self.assertEqual(final_ids, ["extra", "a1", "a3"])

    def test_batch_runner_resumes_respects_cooldown_and_chunked_apply(self) -> None:
        import importlib.util

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "upgrade_playlist_batch.py"
        spec = importlib.util.spec_from_file_location("upgrade_playlist_batch", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sp = FakeSpotipy()
        s1 = make_track("s1", "Alpha", "Art A", "Alpha Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_A")
        a1 = make_track("a1", "Alpha", "Art A", "Alpha Album", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_A")
        s2 = make_track("s2", "Beta", "Art B", "Beta Single", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_B")
        a2 = make_track("a2", "Beta", "Art B", "Beta Album", 200_000, album_type="album", album_total_tracks=15, isrc="ISRC_B")
        for t in (s1, a1, s2, a2):
            sp.catalog_tracks[t["id"]] = t
        sp.seed_playlist("pl1", "Huge Mix", tracks=[s1, s2])

        live_lib = SpotifyLibrary(sp)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            backup_path = tmp_dir / "library.json"
            review_path = tmp_dir / "review.json"
            cache_path = tmp_dir / "cache.sqlite"
            live_lib.backup.export_json(backup_path)
            backup_lib = SpotifyLibrary.from_backup(backup_path)

            parser = mod.build_parser()
            # Tick 1: budget 1 API call -> scans position 0 and stops cleanly
            args1 = parser.parse_args(
                [
                    "--playlist", "Huge Mix",
                    "--review-file", str(review_path),
                    "--cache-file", str(cache_path),
                    "--max-api-calls", "1",
                    "--no-check-artist-albums",
                ]
            )
            self.assertEqual(mod.run_batch(args1, live_lib=live_lib, backup_lib=backup_lib), 0)
            _, props1, meta1 = live_lib.playlists.load_upgrade_review(review_path)
            self.assertFalse(meta1["scan_complete"])
            self.assertEqual(len(props1), 1)

            # Simulate 429 cooldown -> Tick 2 exits immediately with 0 API calls
            cooldown_path = review_path.with_suffix(review_path.suffix + ".cooldown.json")
            mod._write_cooldown(cooldown_path, 3600, reason="QUOTA_EXCEEDED")
            calls_before = live_lib.quota.session_calls
            self.assertEqual(mod.run_batch(args1, live_lib=live_lib, backup_lib=backup_lib), 0)
            self.assertEqual(live_lib.quota.session_calls, calls_before)
            mod._clear_cooldown(cooldown_path)

            # Tick 3: finishes remaining track -> scan_complete=True
            self.assertEqual(mod.run_batch(args1, live_lib=live_lib, backup_lib=backup_lib), 0)
            _, props3, meta3 = live_lib.playlists.load_upgrade_review(review_path)
            self.assertTrue(meta3["scan_complete"])
            self.assertEqual(len(props3), 2)

            # Tick 4 & 5: chunked --apply-auto --max-apply-swaps 1 applies 1 per tick
            args_apply = parser.parse_args(
                [
                    "--review-file", str(review_path),
                    "--cache-file", str(cache_path),
                    "--apply-auto",
                    "--max-apply-swaps", "1",
                ]
            )
            self.assertEqual(mod.run_batch(args_apply, live_lib=live_lib, backup_lib=backup_lib), 0)
            _, rem1, _ = live_lib.playlists.load_upgrade_review(review_path)
            self.assertEqual(len(rem1), 1)

            self.assertEqual(mod.run_batch(args_apply, live_lib=live_lib, backup_lib=backup_lib), 0)
            _, rem2, _ = live_lib.playlists.load_upgrade_review(review_path)
            self.assertEqual(len(rem2), 0)

            final_ids = [it["track"]["id"] for it in sp.playlist_items_store["pl1"]]
            self.assertEqual(final_ids, ["a1", "a2"])

    def test_stripped_urllib3_too_many_429_fails_fast_without_retrying(self) -> None:
        from spotify_library.exceptions import RateLimitError

        attempts = 0

        class Stripped429Error(Exception):
            http_status = 429
            headers: dict[str, str] = {}
            reason = "too many 429 error responses"
            msg = "Max Retries"

        class Client:
            def _get(self, url: str, **kwargs: Any) -> Any:
                nonlocal attempts
                attempts += 1
                raise Stripped429Error("Max Retries")

        tracker = QuotaTracker(sleeper=lambda _: None)
        proxy = QuotaTrackingProxy(Client(), tracker)
        with self.assertRaises(RateLimitError):
            proxy._get("playlists/pl1/items", limit=100, offset=0)
        self.assertEqual(attempts, 1)

    def test_backup_refresh_playlist_updates_single_playlist_with_isrc(self) -> None:
        sp = FakeSpotipy()
        t_old = make_track("t1", "Song A", "Art A")
        t_other = make_track("t2", "Other Song", "Art B")
        sp.catalog_tracks["t1"] = t_old
        sp.catalog_tracks["t2"] = t_other
        sp.seed_playlist("pl_master", "MASTER LIST", tracks=[t_old])
        sp.seed_playlist("pl_other", "Other Playlist", tracks=[t_other])

        lib = SpotifyLibrary(sp)
        with tempfile.TemporaryDirectory() as tmp:
            backup_file = Path(tmp) / "library.json"
            lib.backup.export_json(backup_file)

            # Now live Spotify returns ISRC on t1
            t_fresh = make_track("t1", "Song A", "Art A", isrc="USNEW2600001")
            sp.playlist_items_store["pl_master"][0]["track"] = t_fresh

            calls_before = lib.quota.session_calls
            info = lib.backup.refresh_playlist("MASTER LIST", backup_path=backup_file)
            calls_used = lib.quota.session_calls - calls_before

            self.assertEqual(info["playlist_id"], "pl_master")
            self.assertEqual(info["item_count"], 1)
            self.assertEqual(info["isrc_count"], 1)
            # Only GET playlist + GET playlist items (2 calls; 0 current_user_playlists calls!)
            self.assertEqual(calls_used, 2)

            offline = SpotifyLibrary.from_backup(backup_file)
            refreshed_items = offline.playlists.items("pl_master")
            self.assertEqual(refreshed_items[0].track.isrc, "USNEW2600001")
            self.assertEqual(len(offline.playlists.items("pl_other")), 1)

    def test_batch_runner_offline_mode_zero_api_calls(self) -> None:
        import importlib.util

        script_path = Path(__file__).resolve().parent.parent / "scripts" / "upgrade_playlist_batch.py"
        spec = importlib.util.spec_from_file_location("upgrade_playlist_batch_offline", script_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sp = FakeSpotipy()
        s1 = make_track("s1", "Track A", "Art A", "Single A", 200_000, album_type="single", album_total_tracks=1, isrc="ISRC_OFF")
        a1 = make_track("a1", "Track A", "Art A", "Album A", 200_000, album_type="album", album_total_tracks=12, isrc="ISRC_OFF")
        sp.catalog_tracks["s1"] = s1
        sp.catalog_tracks["a1"] = a1
        sp.saved_tracks.append({"added_at": "2026-06-01T00:00:00Z", "track": a1})
        sp.seed_playlist("pl1", "Working Area", tracks=[s1])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            backup_path = tmp_dir / "library.json"
            review_path = tmp_dir / "test_review.json"
            SpotifyLibrary(sp).backup.export_json(backup_path)
            before_text = backup_path.read_text(encoding="utf-8")

            rc = mod.main(
                [
                    "--offline",
                    "--backup-path", str(backup_path),
                    "--playlist", "Working Area",
                    "--review-file", str(review_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(review_path.is_file())
            self.assertEqual(backup_path.read_text(encoding="utf-8"), before_text)
            data = json.loads(review_path.read_text(encoding="utf-8"))
            self.assertTrue(data["scan_complete"])
            self.assertEqual(data["auto_count"], 1)

    def test_api_status_probes_once_per_bucket_without_retrying_429(self) -> None:
        from click.testing import CliRunner

        from spotify_library.cli import CLIContext, cli
        from spotify_library.exceptions import SpotifyLibraryError

        sp = FakeSpotipy()
        t1 = make_track("t1", "Alpha", "Daft Punk")
        sp.catalog_tracks["t1"] = t1
        sp.seed_playlist("pl_mine", "My Mix", tracks=[t1])

        playlist_items_attempts = 0

        class Quota429Error(Exception):
            http_status = 429
            headers = {"Retry-After": "3665"}
            reason = "QUOTA_EXCEEDED"
            msg = "Quota exceeded"

        def locked_playlist_items(playlist_id: str, **kwargs: Any) -> dict[str, Any]:
            nonlocal playlist_items_attempts
            playlist_items_attempts += 1
            raise Quota429Error("Quota exceeded")

        sp.playlist_items = locked_playlist_items  # type: ignore[method-assign]

        lib = SpotifyLibrary(sp)
        results = lib.api_status()
        by_bucket = {r["bucket"]: r for r in results}

        self.assertEqual(by_bucket["profile"]["status"], "ok")
        self.assertEqual(by_bucket["search"]["status"], "ok")
        self.assertEqual(by_bucket["saved_tracks"]["status"], "ok")
        self.assertEqual(by_bucket["playlists"]["status"], "ok")
        self.assertEqual(by_bucket["playlist_items"]["status"], "rate_limited")
        self.assertEqual(
            by_bucket["playlist_items"]["endpoint"],
            "GET /playlists/5598jjd11zLOzDSs95F4Ws/items",
        )
        self.assertEqual(by_bucket["playlist_items"]["retry_after_seconds"], 3665)
        self.assertEqual(by_bucket["playlist_items"]["reason"], "QUOTA_EXCEEDED")
        self.assertIsNotNone(by_bucket["playlist_items"]["available_at_utc"])
        self.assertEqual(by_bucket["artist_albums"]["status"], "ok")
        self.assertEqual(
            by_bucket["artist_albums"]["endpoint"],
            "GET /artists/2BQWHuvxG4kMYnfghdaCIy/albums",
        )
        # Never retried the 429 probe!
        self.assertEqual(playlist_items_attempts, 1)

        # CLI --json default includes artist_albums; --no-include-artist-albums omits it
        runner = CliRunner()
        ctx = CLIContext(
            env_file=None,
            market=None,
            dry_run=False,
            read_only=False,
            as_json=True,
            library=lib,
        )
        res_default = runner.invoke(cli, ["--json", "api-status"], obj=ctx)
        self.assertEqual(res_default.exit_code, 0, res_default.output)
        default_buckets = [r["bucket"] for r in json.loads(res_default.output)]
        self.assertIn("artist_albums", default_buckets)

        res_no_artist = runner.invoke(
            cli, ["--json", "api-status", "--no-include-artist-albums"], obj=ctx
        )
        self.assertEqual(res_no_artist.exit_code, 0, res_no_artist.output)
        no_artist_buckets = [r["bucket"] for r in json.loads(res_no_artist.output)]
        self.assertNotIn("artist_albums", no_artist_buckets)

        res = runner.invoke(cli, ["--json", "api-status", "--bucket", "search"], obj=ctx)
        self.assertEqual(res.exit_code, 0, res.output)
        parsed = json.loads(res.output)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["bucket"], "search")
        self.assertEqual(parsed[0]["status"], "ok")

        # Offline mode refuses cleanly with actionable error
        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "lib.json"
            lib.backup.export_json(bp, include_playlist_items=False)
            offline_lib = SpotifyLibrary.from_backup(bp)
            with self.assertRaises(SpotifyLibraryError):
                offline_lib.api_status()

    def test_extract_rate_limit_info_handles_non_dict_mapping_headers(self) -> None:
        from collections.abc import Iterator, Mapping

        from spotify_library.quota import _extract_rate_limit_info

        class CaseInsensitiveMapping(Mapping[str, str]):
            def __init__(self, data: dict[str, str]) -> None:
                self._data = data

            def __getitem__(self, key: str) -> str:
                return self._data[key]

            def __iter__(self) -> Iterator[str]:
                return iter(self._data)

            def __len__(self) -> int:
                return len(self._data)

        class Exc(Exception):
            http_status = 429
            headers = CaseInsensitiveMapping({"retry-after": "12345"})
            reason = "QUOTA_EXCEEDED"

        is_429, retry_after, reason = _extract_rate_limit_info(Exc())
        self.assertTrue(is_429)
        self.assertEqual(retry_after, 12345)
        self.assertEqual(reason, "QUOTA_EXCEEDED")

    def test_backup_refresh_diff_restore_require_online_in_offline_mode(self) -> None:
        from click.testing import CliRunner

        from spotify_library.cli import cli
        from spotify_library.exceptions import SpotifyLibraryError

        sp = FakeSpotipy()
        t1 = make_track("t1", "Song A", "Art A")
        sp.catalog_tracks["t1"] = t1
        sp.seed_playlist("pl1", "MASTER LIST", tracks=[t1])
        live = SpotifyLibrary(sp)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            snap1 = bdir / "library.json"
            snap2 = bdir / "other.json"
            live.backup.export_json(snap1)
            live.backup.export_json(snap2)

            # Python API: refresh_playlist refuses offline client
            offline_lib = SpotifyLibrary.from_backup(snap1)
            with self.assertRaises(SpotifyLibraryError) as ctx:
                offline_lib.backup.refresh_playlist("MASTER LIST", backup_path=snap1)
            self.assertIn("--online", str(ctx.exception))

            runner = CliRunner()
            env = {"SPOTIFY_BACKUP_DIR": str(bdir)}

            # CLI offline default refuses refresh-playlist, diff, and restore
            for args in (
                ["backup", "refresh-playlist", "MASTER LIST"],
                ["backup", "diff", str(snap1)],
                ["backup", "restore", str(snap1)],
                ["--backup", str(snap1), "backup", "diff", str(snap1)],
            ):
                with self.assertRaises(SpotifyLibraryError) as cli_ctx:
                    runner.invoke(cli, args, env=env, catch_exceptions=False)
                self.assertIn("--online", str(cli_ctx.exception), f"args={args}")

            # Explicit --backup pointing to a DIFFERENT file still allows offline diff
            res = runner.invoke(
                cli,
                ["--json", "--backup", str(snap2), "backup", "diff", str(snap1)],
                env=env,
                catch_exceptions=False,
            )
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(json.loads(res.output)["tracks_added"], [])


if __name__ == "__main__":
    unittest.main()
