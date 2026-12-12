"""Stateful in-memory fake Spotipy client enforcing Spotify pagination & batch limits."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def make_track(
    track_id: str,
    name: str = "Track",
    artist: str = "Artist",
    album: str = "Album",
    duration_ms: int = 210_000,
    popularity: int = 50,
    explicit: bool = False,
    release_date: str = "2024-01-01",
    album_type: str = "album",
    album_total_tracks: int = 10,
    album_id: str | None = None,
    isrc: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": track_id,
        "type": "track",
        "name": name,
        "uri": f"spotify:track:{track_id}",
        "artists": [{"id": f"art_{artist.lower().replace(' ', '_')}", "name": artist}],
        "album": {
            "id": album_id or f"alb_{album.lower().replace(' ', '_')}",
            "name": album,
            "album_type": album_type,
            "total_tracks": album_total_tracks,
            "release_date": release_date,
        },
        "duration_ms": duration_ms,
        "explicit": explicit,
        "popularity": popularity,
        "track_number": 1,
        "disc_number": 1,
        "is_local": False,
        "external_urls": {"spotify": f"https://open.spotify.com/track/{track_id}"},
    }
    if isrc:
        payload["external_ids"] = {"isrc": isrc}
    return payload


def make_album(
    album_id: str,
    name: str = "Album",
    artist: str = "Artist",
    release_date: str = "2023-05-01",
    total_tracks: int = 10,
) -> dict[str, Any]:
    return {
        "id": album_id,
        "type": "album",
        "name": name,
        "uri": f"spotify:album:{album_id}",
        "artists": [{"id": f"art_{artist.lower().replace(' ', '_')}", "name": artist}],
        "album_type": "album",
        "release_date": release_date,
        "total_tracks": total_tracks,
        "popularity": 60,
        "label": "Test Records",
        "external_urls": {"spotify": f"https://open.spotify.com/album/{album_id}"},
    }


def make_artist(
    artist_id: str,
    name: str = "Artist",
    genres: list[str] | None = None,
    popularity: int = 70,
    followers: int = 10_000,
) -> dict[str, Any]:
    return {
        "id": artist_id,
        "type": "artist",
        "name": name,
        "uri": f"spotify:artist:{artist_id}",
        "genres": list(genres or ["electronic"]),
        "popularity": popularity,
        "followers": {"total": followers},
        "external_urls": {"spotify": f"https://open.spotify.com/artist/{artist_id}"},
    }


def make_show(
    show_id: str,
    name: str = "Podcast",
    publisher: str = "Publisher",
    total_episodes: int = 25,
) -> dict[str, Any]:
    return {
        "id": show_id,
        "type": "show",
        "name": name,
        "uri": f"spotify:show:{show_id}",
        "publisher": publisher,
        "description": f"About {name}",
        "total_episodes": total_episodes,
        "explicit": False,
        "languages": ["en"],
        "external_urls": {"spotify": f"https://open.spotify.com/show/{show_id}"},
    }


def make_episode(
    episode_id: str,
    name: str = "Episode",
    show_name: str = "Podcast",
    show_id: str = "show1",
    duration_ms: int = 1_800_000,
    release_date: str = "2024-06-01",
) -> dict[str, Any]:
    return {
        "id": episode_id,
        "type": "episode",
        "name": name,
        "uri": f"spotify:episode:{episode_id}",
        "show": {"id": show_id, "name": show_name},
        "release_date": release_date,
        "duration_ms": duration_ms,
        "explicit": False,
        "description": f"Notes for {name}",
        "external_urls": {"spotify": f"https://open.spotify.com/episode/{episode_id}"},
    }


def make_audiobook(
    book_id: str,
    name: str = "Audiobook",
    author: str = "Author",
    publisher: str = "AudioPub",
    total_chapters: int = 12,
) -> dict[str, Any]:
    return {
        "id": book_id,
        "type": "audiobook",
        "name": name,
        "uri": f"spotify:audiobook:{book_id}",
        "authors": [{"name": author}],
        "narrators": [{"name": "Narrator"}],
        "publisher": publisher,
        "total_chapters": total_chapters,
        "description": f"Story of {name}",
        "external_urls": {"spotify": f"https://open.spotify.com/audiobook/{book_id}"},
    }


class FakeSpotipy:
    """In-memory mock matching ``spotipy.Spotify`` methods and Web API limits."""

    def __init__(self, user_id: str = "user_jason", display_name: str = "Jason") -> None:
        self.user = {
            "id": user_id,
            "display_name": display_name,
            "country": "US",
            "product": "premium",
            "uri": f"spotify:user:{user_id}",
            "followers": {"total": 42},
            "external_urls": {"spotify": f"https://open.spotify.com/user/{user_id}"},
        }
        self.catalog_tracks: dict[str, dict[str, Any]] = {}
        self.catalog_albums: dict[str, dict[str, Any]] = {}
        self.catalog_album_tracks: dict[str, list[dict[str, Any]]] = {}
        self.catalog_artists: dict[str, dict[str, Any]] = {}
        self.catalog_shows: dict[str, dict[str, Any]] = {}
        self.catalog_show_episodes: dict[str, list[dict[str, Any]]] = {}
        self.catalog_episodes: dict[str, dict[str, Any]] = {}
        self.catalog_audiobooks: dict[str, dict[str, Any]] = {}

        self.saved_tracks: list[dict[str, Any]] = []
        self.saved_albums: list[dict[str, Any]] = []
        self.followed_artists: list[dict[str, Any]] = []
        self.saved_shows: list[dict[str, Any]] = []
        self.saved_episodes: list[dict[str, Any]] = []
        self.saved_audiobooks: list[dict[str, Any]] = []

        self.playlists: dict[str, dict[str, Any]] = {}
        self.playlist_order: list[str] = []
        self.playlist_items_store: dict[str, list[dict[str, Any]]] = {}
        self._playlist_seq = 1
        self.calls: list[tuple[str, Any]] = []

    def _paginate(self, items: list[Any], limit: int, offset: int) -> dict[str, Any]:
        chunk = items[offset : offset + limit]
        has_next = (offset + len(chunk)) < len(items)
        return {
            "items": deepcopy(chunk),
            "total": len(items),
            "limit": limit,
            "offset": offset,
            "next": "https://api.spotify.com/v1/next" if has_next else None,
        }

    # --- User ---
    def current_user(self) -> dict[str, Any]:
        self.calls.append(("current_user", None))
        return deepcopy(self.user)

    # --- Tracks ---
    def track(self, track_id: str, market: str | None = None) -> dict[str, Any]:
        return deepcopy(self.catalog_tracks.get(track_id) or make_track(track_id))

    def current_user_saved_tracks(
        self, limit: int = 20, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        assert 1 <= limit <= 50, f"Invalid track page limit {limit}"
        return self._paginate(self.saved_tracks, limit, offset)

    def current_user_saved_tracks_contains(self, tracks: list[str]) -> list[bool]:
        assert len(tracks) <= 50
        saved_ids = {entry["track"]["id"] for entry in self.saved_tracks}
        return [tid in saved_ids for tid in tracks]

    def current_user_saved_tracks_add(self, tracks: list[str]) -> None:
        assert len(tracks) <= 50
        self.calls.append(("saved_tracks_add", list(tracks)))
        existing = {entry["track"]["id"] for entry in self.saved_tracks}
        for tid in tracks:
            if tid not in existing:
                obj = self.catalog_tracks.get(tid) or make_track(tid, name=f"Track {tid}")
                self.saved_tracks.insert(
                    0, {"added_at": "2026-01-01T00:00:00Z", "track": deepcopy(obj)}
                )
                existing.add(tid)

    def current_user_saved_tracks_delete(self, tracks: list[str]) -> None:
        assert len(tracks) <= 50
        self.calls.append(("saved_tracks_delete", list(tracks)))
        to_remove = set(tracks)
        self.saved_tracks = [
            e for e in self.saved_tracks if e["track"]["id"] not in to_remove
        ]

    # --- Albums ---
    def album(self, album_id: str, market: str | None = None) -> dict[str, Any]:
        return deepcopy(self.catalog_albums.get(album_id) or make_album(album_id))

    def album_tracks(
        self, album_id: str, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(
            self.catalog_album_tracks.get(album_id, []), limit, offset
        )

    def current_user_saved_albums(
        self, limit: int = 20, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        assert 1 <= limit <= 50
        return self._paginate(self.saved_albums, limit, offset)

    def current_user_saved_albums_contains(self, albums: list[str]) -> list[bool]:
        assert len(albums) <= 20
        saved_ids = {entry["album"]["id"] for entry in self.saved_albums}
        return [aid in saved_ids for aid in albums]

    def current_user_saved_albums_add(self, albums: list[str]) -> None:
        assert len(albums) <= 20
        self.calls.append(("saved_albums_add", list(albums)))
        existing = {entry["album"]["id"] for entry in self.saved_albums}
        for aid in albums:
            if aid not in existing:
                obj = self.catalog_albums.get(aid) or make_album(aid, name=f"Album {aid}")
                self.saved_albums.insert(
                    0, {"added_at": "2026-01-01T00:00:00Z", "album": deepcopy(obj)}
                )
                existing.add(aid)

    def current_user_saved_albums_delete(self, albums: list[str]) -> None:
        assert len(albums) <= 20
        self.calls.append(("saved_albums_delete", list(albums)))
        to_remove = set(albums)
        self.saved_albums = [
            e for e in self.saved_albums if e["album"]["id"] not in to_remove
        ]

    # --- Artists ---
    def artist(self, artist_id: str) -> dict[str, Any]:
        return deepcopy(self.catalog_artists.get(artist_id) or make_artist(artist_id))

    def artist_albums(
        self,
        artist_id: str,
        album_type: str | None = None,
        country: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        assert 1 <= limit <= 10, f"Invalid artist_albums limit {limit}"
        allowed = (
            {t.strip().lower() for t in album_type.split(",") if t.strip()}
            if album_type
            else None
        )
        matching = []
        for alb in self.catalog_albums.values():
            art_ids = {
                a.get("id") for a in (alb.get("artists") or []) if isinstance(a, dict)
            }
            if artist_id not in art_ids:
                continue
            alb_t = (alb.get("album_type") or "album").lower()
            if allowed and alb_t not in allowed:
                continue
            matching.append(alb)
        return self._paginate(matching, limit, offset)

    def current_user_followed_artists(
        self, limit: int = 20, after: str | None = None
    ) -> dict[str, Any]:
        assert 1 <= limit <= 50
        start = 0
        if after is not None:
            ids = [a["id"] for a in self.followed_artists]
            start = ids.index(after) + 1 if after in ids else len(ids)
        chunk = self.followed_artists[start : start + limit]
        has_next = (start + len(chunk)) < len(self.followed_artists)
        next_cursor = chunk[-1]["id"] if chunk and has_next else None
        return {
            "artists": {
                "items": deepcopy(chunk),
                "total": len(self.followed_artists),
                "limit": limit,
                "cursors": {"after": next_cursor},
                "next": "https://api.spotify.com/v1/me/following?next" if has_next else None,
            }
        }

    def current_user_following_artists(self, ids: list[str]) -> list[bool]:
        assert len(ids) <= 50
        followed = {a["id"] for a in self.followed_artists}
        return [aid in followed for aid in ids]

    def user_follow_artists(self, ids: list[str]) -> None:
        assert len(ids) <= 50
        self.calls.append(("follow_artists", list(ids)))
        existing = {a["id"] for a in self.followed_artists}
        for aid in ids:
            if aid not in existing:
                obj = self.catalog_artists.get(aid) or make_artist(aid, name=f"Artist {aid}")
                self.followed_artists.append(deepcopy(obj))
                existing.add(aid)

    def user_unfollow_artists(self, ids: list[str]) -> None:
        assert len(ids) <= 50
        self.calls.append(("unfollow_artists", list(ids)))
        to_remove = set(ids)
        self.followed_artists = [
            a for a in self.followed_artists if a["id"] not in to_remove
        ]

    # --- Shows ---
    def show(self, show_id: str, market: str | None = None) -> dict[str, Any]:
        return deepcopy(self.catalog_shows.get(show_id) or make_show(show_id))

    def show_episodes(
        self, show_id: str, limit: int = 50, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(
            self.catalog_show_episodes.get(show_id, []), limit, offset
        )

    def current_user_saved_shows(
        self, limit: int = 20, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(self.saved_shows, limit, offset)

    def current_user_saved_shows_contains(self, shows: list[str]) -> list[bool]:
        assert len(shows) <= 50
        saved = {e["show"]["id"] for e in self.saved_shows}
        return [sid in saved for sid in shows]

    def current_user_saved_shows_add(self, shows: list[str]) -> None:
        assert len(shows) <= 50
        existing = {e["show"]["id"] for e in self.saved_shows}
        for sid in shows:
            if sid not in existing:
                obj = self.catalog_shows.get(sid) or make_show(sid, name=f"Show {sid}")
                self.saved_shows.insert(
                    0, {"added_at": "2026-01-01T00:00:00Z", "show": deepcopy(obj)}
                )
                existing.add(sid)

    def current_user_saved_shows_delete(self, shows: list[str]) -> None:
        assert len(shows) <= 50
        to_remove = set(shows)
        self.saved_shows = [e for e in self.saved_shows if e["show"]["id"] not in to_remove]

    # --- Episodes ---
    def episode(self, episode_id: str, market: str | None = None) -> dict[str, Any]:
        return deepcopy(self.catalog_episodes.get(episode_id) or make_episode(episode_id))

    def current_user_saved_episodes(
        self, limit: int = 20, offset: int = 0, market: str | None = None
    ) -> dict[str, Any]:
        return self._paginate(self.saved_episodes, limit, offset)

    def current_user_saved_episodes_contains(self, episodes: list[str]) -> list[bool]:
        assert len(episodes) <= 50
        saved = {e["episode"]["id"] for e in self.saved_episodes}
        return [eid in saved for eid in episodes]

    def current_user_saved_episodes_add(self, episodes: list[str]) -> None:
        assert len(episodes) <= 50
        existing = {e["episode"]["id"] for e in self.saved_episodes}
        for eid in episodes:
            if eid not in existing:
                obj = self.catalog_episodes.get(eid) or make_episode(eid, name=f"Ep {eid}")
                self.saved_episodes.insert(
                    0, {"added_at": "2026-01-01T00:00:00Z", "episode": deepcopy(obj)}
                )
                existing.add(eid)

    def current_user_saved_episodes_delete(self, episodes: list[str]) -> None:
        assert len(episodes) <= 50
        to_remove = set(episodes)
        self.saved_episodes = [
            e for e in self.saved_episodes if e["episode"]["id"] not in to_remove
        ]

    # --- Audiobooks via Spotipy's low-level _get/_put/_delete fallback ---
    def get_audiobook(self, book_id: str, market: str | None = None) -> dict[str, Any]:
        return deepcopy(self.catalog_audiobooks.get(book_id) or make_audiobook(book_id))

    def _get(self, url: str, **kwargs: Any) -> Any:
        if url == "me/audiobooks":
            return self._paginate(
                self.saved_audiobooks,
                int(kwargs.get("limit", 20)),
                int(kwargs.get("offset", 0)),
            )
        if url.startswith("me/audiobooks/contains?ids="):
            ids = url.split("ids=", 1)[1].split(",")
            saved = {b["id"] for b in self.saved_audiobooks}
            return [bid in saved for bid in ids]
        raise NotImplementedError(f"Unhandled _get({url!r})")

    def _put(self, url: str, **kwargs: Any) -> None:
        if url.startswith("me/audiobooks?ids="):
            ids = url.split("ids=", 1)[1].split(",")
            existing = {b["id"] for b in self.saved_audiobooks}
            for bid in ids:
                if bid not in existing:
                    obj = self.catalog_audiobooks.get(bid) or make_audiobook(
                        bid, name=f"Book {bid}"
                    )
                    self.saved_audiobooks.append(deepcopy(obj))
                    existing.add(bid)
            return
        raise NotImplementedError(f"Unhandled _put({url!r})")

    def _delete(self, url: str, **kwargs: Any) -> None:
        if url.startswith("me/audiobooks?ids="):
            ids = set(url.split("ids=", 1)[1].split(","))
            self.saved_audiobooks = [
                b for b in self.saved_audiobooks if b["id"] not in ids
            ]
            return
        raise NotImplementedError(f"Unhandled _delete({url!r})")

    # --- Playlists ---
    def seed_playlist(
        self,
        playlist_id: str,
        name: str,
        *,
        owner_id: str | None = None,
        description: str = "",
        public: bool = False,
        collaborative: bool = False,
        tracks: list[dict[str, Any]] | None = None,
        in_library: bool = True,
    ) -> dict[str, Any]:
        owner = owner_id or self.user["id"]
        entries = [
            {
                "added_at": f"2026-01-{idx + 1:02d}T00:00:00Z",
                "added_by": {"id": owner},
                "is_local": False,
                "track": deepcopy(t),
            }
            for idx, t in enumerate(tracks or [])
        ]
        pl = {
            "id": playlist_id,
            "type": "playlist",
            "name": name,
            "uri": f"spotify:playlist:{playlist_id}",
            "description": description,
            "owner": {"id": owner, "display_name": owner},
            "public": public,
            "collaborative": collaborative,
            "tracks": {"total": len(entries)},
            "snapshot_id": "snap-1",
            "external_urls": {"spotify": f"https://open.spotify.com/playlist/{playlist_id}"},
        }
        self.playlists[playlist_id] = pl
        self.playlist_items_store[playlist_id] = entries
        if in_library and playlist_id not in self.playlist_order:
            self.playlist_order.append(playlist_id)
        return pl

    def _sync_playlist_total(self, playlist_id: str) -> None:
        self.playlists[playlist_id]["tracks"]["total"] = len(
            self.playlist_items_store[playlist_id]
        )

    def current_user_playlists(self, limit: int = 50, offset: int = 0) -> dict[str, Any]:
        items = [self.playlists[pid] for pid in self.playlist_order if pid in self.playlists]
        return self._paginate(items, limit, offset)

    def playlist(
        self,
        playlist_id: str,
        fields: str | None = None,
        market: str | None = None,
        additional_types: tuple[str, ...] = ("track", "episode"),
    ) -> dict[str, Any]:
        return deepcopy(self.playlists[playlist_id])

    def playlist_items(
        self,
        playlist_id: str,
        fields: str | None = None,
        limit: int = 100,
        offset: int = 0,
        market: str | None = None,
        additional_types: tuple[str, ...] = ("track", "episode"),
    ) -> dict[str, Any]:
        assert 1 <= limit <= 100
        return self._paginate(
            self.playlist_items_store.get(playlist_id, []), limit, offset
        )

    def user_playlist_create(
        self,
        user: str,
        name: str,
        public: bool = True,
        collaborative: bool = False,
        description: str = "",
    ) -> dict[str, Any]:
        pid = f"pl_created_{self._playlist_seq:03d}"
        self._playlist_seq += 1
        return deepcopy(
            self.seed_playlist(
                pid,
                name,
                owner_id=user,
                description=description,
                public=public,
                collaborative=collaborative,
            )
        )

    def playlist_change_details(self, playlist_id: str, **kwargs: Any) -> None:
        pl = self.playlists[playlist_id]
        for key in ("name", "description", "public", "collaborative"):
            if key in kwargs and kwargs[key] is not None:
                pl[key] = kwargs[key]

    def current_user_follow_playlist(self, playlist_id: str, public: bool = True) -> None:
        if playlist_id not in self.playlists:
            self.seed_playlist(playlist_id, f"Followed {playlist_id}", owner_id="other_user", public=public)
        elif playlist_id not in self.playlist_order:
            self.playlist_order.append(playlist_id)

    def current_user_unfollow_playlist(self, playlist_id: str) -> None:
        if playlist_id in self.playlist_order:
            self.playlist_order.remove(playlist_id)

    def _resolve_uri_to_item(self, uri: str) -> dict[str, Any]:
        parts = uri.split(":")
        entity_type, item_id = parts[1], parts[2]
        if entity_type == "episode":
            obj = self.catalog_episodes.get(item_id) or make_episode(item_id)
        else:
            obj = self.catalog_tracks.get(item_id) or make_track(
                item_id, name=f"Track {item_id}"
            )
        return {
            "added_at": "2026-02-01T00:00:00Z",
            "added_by": {"id": self.user["id"]},
            "is_local": False,
            "track": deepcopy(obj),
        }

    def playlist_add_items(
        self, playlist_id: str, items: list[str], position: int | None = None
    ) -> dict[str, str]:
        assert len(items) <= 100
        store = self.playlist_items_store[playlist_id]
        entries = [self._resolve_uri_to_item(uri) for uri in items]
        if position is None:
            store.extend(entries)
        else:
            store[position:position] = entries
        self._sync_playlist_total(playlist_id)
        return {"snapshot_id": "snap-updated"}

    def playlist_remove_all_occurrences_of_items(
        self, playlist_id: str, items: list[str], snapshot_id: str | None = None
    ) -> dict[str, str]:
        assert len(items) <= 100
        to_remove = set(items)
        store = self.playlist_items_store[playlist_id]
        self.playlist_items_store[playlist_id] = [
            entry for entry in store if entry["track"]["uri"] not in to_remove
        ]
        self._sync_playlist_total(playlist_id)
        return {"snapshot_id": "snap-removed"}

    def playlist_remove_specific_occurrences_of_items(
        self, playlist_id: str, items: list[dict[str, Any]], snapshot_id: str | None = None
    ) -> dict[str, str]:
        assert len(items) <= 100
        store = self.playlist_items_store[playlist_id]
        remove_indices: set[int] = set()
        for spec in items:
            uri = spec["uri"]
            for pos in spec["positions"]:
                if 0 <= pos < len(store) and store[pos]["track"]["uri"] == uri:
                    remove_indices.add(pos)
        self.playlist_items_store[playlist_id] = [
            entry for idx, entry in enumerate(store) if idx not in remove_indices
        ]
        self._sync_playlist_total(playlist_id)
        return {"snapshot_id": "snap-removed-pos"}

    def playlist_replace_items(self, playlist_id: str, items: list[str]) -> None:
        assert len(items) <= 100
        self.playlist_items_store[playlist_id] = [
            self._resolve_uri_to_item(uri) for uri in items
        ]
        self._sync_playlist_total(playlist_id)

    def playlist_reorder_items(
        self,
        playlist_id: str,
        range_start: int,
        insert_before: int,
        range_length: int = 1,
        snapshot_id: str | None = None,
    ) -> dict[str, str]:
        store = self.playlist_items_store[playlist_id]
        moving = store[range_start : range_start + range_length]
        del store[range_start : range_start + range_length]
        target = insert_before - range_length if insert_before > range_start else insert_before
        store[target:target] = moving
        return {"snapshot_id": "snap-reordered"}

    # --- Search ---
    def search(
        self,
        q: str,
        limit: int = 10,
        offset: int = 0,
        type: str = "track",
        market: str | None = None,
    ) -> dict[str, Any]:
        assert 1 <= limit <= 10, f"Invalid search limit {limit} (Spotify max is 10)"
        assert len(q) <= 250, f"Query too long: {len(q)} > 250"
        assert offset + limit <= 1000, f"offset + limit > 1000 ({offset}+{limit})"
        needle = q.strip().lower()
        sources: dict[str, list[dict[str, Any]]] = {
            "track": list(self.catalog_tracks.values()),
            "album": list(self.catalog_albums.values()),
            "artist": list(self.catalog_artists.values()),
            "playlist": list(self.playlists.values()),
            "show": list(self.catalog_shows.values()),
            "episode": list(self.catalog_episodes.values()),
            "audiobook": list(self.catalog_audiobooks.values()),
        }
        if needle.startswith("isrc:") and type == "track":
            target_isrc = needle.split(":", 1)[1].strip()
            matches = [
                item
                for item in sources["track"]
                if str((item.get("external_ids") or {}).get("isrc") or "").strip().lower()
                == target_isrc
            ]
            return {"tracks": self._paginate(matches, limit, offset)}

        tokens = [tok for tok in needle.split() if tok]
        matches = [
            item
            for item in sources.get(type, [])
            if all(
                tok in f"{item.get('name', '')} {item.get('artists', '')}".lower()
                for tok in tokens
            )
        ]
        return {f"{type}s": self._paginate(matches, limit, offset)}
