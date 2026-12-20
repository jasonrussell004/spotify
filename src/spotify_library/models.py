"""Typed data models representing Spotify library entities and results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _safe_url(payload: dict[str, Any]) -> str | None:
    external_urls = payload.get("external_urls")
    if isinstance(external_urls, dict):
        url = external_urls.get("spotify")
        if isinstance(url, str):
            return url
    return None


@dataclass(slots=True)
class UserProfile:
    """Represents the authenticated Spotify user's profile."""

    id: str
    display_name: str | None = None
    account_id: str | None = None
    country: str | None = None
    product: str | None = None
    uri: str | None = None
    url: str | None = None
    followers: int = 0

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> UserProfile:
        raw_followers = data.get("followers")
        if isinstance(raw_followers, dict):
            follower_total = int(raw_followers.get("total", 0) or 0)
        elif isinstance(raw_followers, (int, float)):
            follower_total = int(raw_followers)
        else:
            follower_total = 0
        return cls(
            id=str(data.get("id") or ""),
            display_name=data.get("display_name"),
            account_id=data.get("account_id"),
            country=data.get("country"),
            product=data.get("product"),
            uri=data.get("uri"),
            url=_safe_url(data) or data.get("url"),
            followers=follower_total,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Artist:
    """Represents a Spotify artist."""

    id: str
    name: str
    uri: str
    url: str | None = None
    genres: list[str] = field(default_factory=list)
    popularity: int | None = None
    followers: int | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Artist:
        followers = data.get("followers")
        follower_total = (
            int(followers.get("total", 0) or 0)
            if isinstance(followers, dict) and followers.get("total") is not None
            else None
        )
        artist_id = data.get("id") or ""
        return cls(
            id=artist_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:artist:{artist_id}" if artist_id else ""),
            url=_safe_url(data),
            genres=list(data.get("genres") or []),
            popularity=data.get("popularity"),
            followers=follower_total,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Artist:
        artist_id = data.get("id") or ""
        raw_pop = data.get("popularity")
        raw_fol = data.get("followers")
        return cls(
            id=artist_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:artist:{artist_id}" if artist_id else ""),
            url=data.get("url"),
            genres=list(data.get("genres") or []),
            popularity=int(raw_pop) if raw_pop is not None else None,
            followers=int(raw_fol) if raw_fol is not None else None,
        )


@dataclass(slots=True)
class Album:
    """Represents a Spotify album."""

    id: str
    name: str
    uri: str
    artists: list[str] = field(default_factory=list)
    artist_ids: list[str] = field(default_factory=list)
    album_type: str | None = None
    album_group: str | None = None
    release_date: str | None = None
    total_tracks: int = 0
    popularity: int | None = None
    label: str | None = None
    upc: str | None = None
    url: str | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Album:
        raw_artists = data.get("artists") or []
        album_id = data.get("id") or ""
        ext_ids = data.get("external_ids")
        upc = (
            (ext_ids.get("upc") or ext_ids.get("ean"))
            if isinstance(ext_ids, dict)
            else None
        ) or data.get("upc")
        return cls(
            id=album_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:album:{album_id}" if album_id else ""),
            artists=[a.get("name") or "" for a in raw_artists if isinstance(a, dict)],
            artist_ids=[a["id"] for a in raw_artists if isinstance(a, dict) and a.get("id")],
            album_type=data.get("album_type"),
            album_group=data.get("album_group"),
            release_date=data.get("release_date"),
            total_tracks=int(data.get("total_tracks") or 0),
            popularity=data.get("popularity"),
            label=data.get("label"),
            upc=str(upc) if upc else None,
            url=_safe_url(data),
        )

    @property
    def artists_display(self) -> str:
        return ", ".join(self.artists)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Album:
        album_id = data.get("id") or ""
        return cls(
            id=album_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:album:{album_id}" if album_id else ""),
            artists=list(data.get("artists") or []),
            artist_ids=list(data.get("artist_ids") or []),
            album_type=data.get("album_type"),
            album_group=data.get("album_group"),
            release_date=data.get("release_date"),
            total_tracks=int(data.get("total_tracks") or 0),
            popularity=data.get("popularity"),
            label=data.get("label"),
            upc=data.get("upc"),
            url=data.get("url"),
        )


@dataclass(slots=True)
class SavedAlbum:
    """Represents an album saved in the user's library."""

    added_at: str | None
    album: Album

    @property
    def id(self) -> str:
        return self.album.id

    @property
    def uri(self) -> str:
        return self.album.uri

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> SavedAlbum:
        return cls(
            added_at=data.get("added_at"),
            album=Album.from_api(data.get("album") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"added_at": self.added_at, "album": self.album.to_dict()}


@dataclass(slots=True)
class Track:
    """Represents a Spotify track."""

    id: str
    name: str
    uri: str
    artists: list[str] = field(default_factory=list)
    artist_ids: list[str] = field(default_factory=list)
    album_name: str | None = None
    album_id: str | None = None
    album_type: str | None = None
    album_total_tracks: int | None = None
    release_date: str | None = None
    duration_ms: int = 0
    explicit: bool = False
    popularity: int | None = None
    isrc: str | None = None
    track_number: int | None = None
    disc_number: int | None = None
    is_local: bool = False
    is_playable: bool | None = None
    available_markets: list[str] | None = None
    restriction_reason: str | None = None
    url: str | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Track:
        raw_artists = data.get("artists") or []
        album = data.get("album") or {}
        track_id = data.get("id") or ""
        ext_ids = data.get("external_ids")
        raw_isrc = (
            ext_ids.get("isrc") if isinstance(ext_ids, dict) else None
        ) or data.get("isrc")
        isrc = str(raw_isrc).strip() if raw_isrc else None
        restrictions = data.get("restrictions")
        restriction_reason = (
            restrictions.get("reason")
            if isinstance(restrictions, dict) and restrictions.get("reason")
            else data.get("restriction_reason")
        )
        raw_markets = data.get("available_markets")
        available_markets = (
            list(raw_markets) if isinstance(raw_markets, list) else None
        )
        is_playable = (
            bool(data["is_playable"])
            if "is_playable" in data and data["is_playable"] is not None
            else None
        )
        raw_album_total = (
            album.get("total_tracks")
            if isinstance(album, dict) and album.get("total_tracks") is not None
            else data.get("album_total_tracks")
        )
        album_total_tracks = (
            int(raw_album_total) if raw_album_total is not None else None
        )
        album_type = (
            album.get("album_type")
            if isinstance(album, dict) and album.get("album_type") is not None
            else data.get("album_type")
        )
        return cls(
            id=track_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:track:{track_id}" if track_id else ""),
            artists=[a.get("name") or "" for a in raw_artists if isinstance(a, dict)],
            artist_ids=[a["id"] for a in raw_artists if isinstance(a, dict) and a.get("id")],
            album_name=album.get("name") if isinstance(album, dict) else None,
            album_id=album.get("id") if isinstance(album, dict) else None,
            album_type=album_type,
            album_total_tracks=album_total_tracks,
            release_date=album.get("release_date") if isinstance(album, dict) else None,
            duration_ms=int(data.get("duration_ms") or 0),
            explicit=bool(data.get("explicit", False)),
            popularity=data.get("popularity"),
            isrc=isrc,
            track_number=data.get("track_number"),
            disc_number=data.get("disc_number"),
            is_local=bool(data.get("is_local", False)),
            is_playable=is_playable,
            available_markets=available_markets,
            restriction_reason=restriction_reason,
            url=_safe_url(data),
        )

    @property
    def artists_display(self) -> str:
        return ", ".join(self.artists)

    @property
    def unavailable_reason(self) -> str | None:
        if self.is_local:
            return None
        if self.restriction_reason:
            return self.restriction_reason
        if self.is_playable is False:
            return "unplayable"
        if self.available_markets is not None and len(self.available_markets) == 0:
            return "no_available_markets"
        return None

    @property
    def is_unavailable(self) -> bool:
        return self.unavailable_reason is not None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Track:
        track_id = data.get("id") or ""
        return cls(
            id=track_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:track:{track_id}" if track_id else ""),
            artists=list(data.get("artists") or []),
            artist_ids=list(data.get("artist_ids") or []),
            album_name=data.get("album_name"),
            album_id=data.get("album_id"),
            album_type=data.get("album_type"),
            album_total_tracks=(
                int(data["album_total_tracks"])
                if data.get("album_total_tracks") is not None
                else None
            ),
            release_date=data.get("release_date"),
            duration_ms=int(data.get("duration_ms") or 0),
            explicit=bool(data.get("explicit", False)),
            popularity=data.get("popularity"),
            isrc=data.get("isrc"),
            track_number=data.get("track_number"),
            disc_number=data.get("disc_number"),
            is_local=bool(data.get("is_local", False)),
            is_playable=data.get("is_playable"),
            available_markets=(
                list(data["available_markets"])
                if data.get("available_markets") is not None
                else None
            ),
            restriction_reason=data.get("restriction_reason"),
            url=data.get("url"),
        )


@dataclass(slots=True)
class SavedTrack:
    """Represents a track saved in the user's Liked Songs."""

    added_at: str | None
    track: Track

    @property
    def id(self) -> str:
        return self.track.id

    @property
    def uri(self) -> str:
        return self.track.uri

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> SavedTrack:
        return cls(
            added_at=data.get("added_at"),
            track=Track.from_api(data.get("track") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"added_at": self.added_at, "track": self.track.to_dict()}


@dataclass(slots=True)
class Show:
    """Represents a Spotify podcast show."""

    id: str
    name: str
    uri: str
    publisher: str = ""
    description: str = ""
    total_episodes: int = 0
    explicit: bool = False
    languages: list[str] = field(default_factory=list)
    url: str | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Show:
        show_id = data.get("id") or ""
        return cls(
            id=show_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:show:{show_id}" if show_id else ""),
            publisher=data.get("publisher") or "",
            description=data.get("description") or "",
            total_episodes=int(data.get("total_episodes") or 0),
            explicit=bool(data.get("explicit", False)),
            languages=list(data.get("languages") or []),
            url=_safe_url(data),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SavedShow:
    """Represents a podcast show saved in the user's library."""

    added_at: str | None
    show: Show

    @property
    def id(self) -> str:
        return self.show.id

    @property
    def uri(self) -> str:
        return self.show.uri

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> SavedShow:
        return cls(
            added_at=data.get("added_at"),
            show=Show.from_api(data.get("show") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"added_at": self.added_at, "show": self.show.to_dict()}


@dataclass(slots=True)
class Episode:
    """Represents a Spotify podcast episode."""

    id: str
    name: str
    uri: str
    show_name: str | None = None
    show_id: str | None = None
    release_date: str | None = None
    duration_ms: int = 0
    explicit: bool = False
    description: str = ""
    is_playable: bool | None = None
    restriction_reason: str | None = None
    url: str | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Episode:
        show = data.get("show") or {}
        episode_id = data.get("id") or ""
        restrictions = data.get("restrictions")
        restriction_reason = (
            restrictions.get("reason")
            if isinstance(restrictions, dict) and restrictions.get("reason")
            else data.get("restriction_reason")
        )
        is_playable = (
            bool(data["is_playable"])
            if "is_playable" in data and data["is_playable"] is not None
            else None
        )
        return cls(
            id=episode_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:episode:{episode_id}" if episode_id else ""),
            show_name=show.get("name") if isinstance(show, dict) else None,
            show_id=show.get("id") if isinstance(show, dict) else None,
            release_date=data.get("release_date"),
            duration_ms=int(data.get("duration_ms") or 0),
            explicit=bool(data.get("explicit", False)),
            description=data.get("description") or "",
            is_playable=is_playable,
            restriction_reason=restriction_reason,
            url=_safe_url(data),
        )

    @property
    def unavailable_reason(self) -> str | None:
        if self.restriction_reason:
            return self.restriction_reason
        if self.is_playable is False:
            return "unplayable"
        return None

    @property
    def is_unavailable(self) -> bool:
        return self.unavailable_reason is not None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SavedEpisode:
    """Represents an episode saved in the user's library."""

    added_at: str | None
    episode: Episode

    @property
    def id(self) -> str:
        return self.episode.id

    @property
    def uri(self) -> str:
        return self.episode.uri

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> SavedEpisode:
        return cls(
            added_at=data.get("added_at"),
            episode=Episode.from_api(data.get("episode") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"added_at": self.added_at, "episode": self.episode.to_dict()}


@dataclass(slots=True)
class Audiobook:
    """Represents a Spotify audiobook."""

    id: str
    name: str
    uri: str
    authors: list[str] = field(default_factory=list)
    narrators: list[str] = field(default_factory=list)
    publisher: str = ""
    total_chapters: int = 0
    description: str = ""
    url: str | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Audiobook:
        audiobook_id = data.get("id") or ""
        raw_authors = data.get("authors") or []
        raw_narrators = data.get("narrators") or []
        return cls(
            id=audiobook_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:audiobook:{audiobook_id}" if audiobook_id else ""),
            authors=[
                (a.get("name") or "") if isinstance(a, dict) else str(a)
                for a in raw_authors
            ],
            narrators=[
                (n.get("name") or "") if isinstance(n, dict) else str(n)
                for n in raw_narrators
            ],
            publisher=data.get("publisher") or "",
            total_chapters=int(data.get("total_chapters") or 0),
            description=data.get("description") or "",
            url=_safe_url(data),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Playlist:
    """Represents a Spotify playlist."""

    id: str
    name: str
    uri: str
    description: str = ""
    owner_id: str | None = None
    owner_name: str | None = None
    public: bool | None = None
    collaborative: bool = False
    total_tracks: int = 0
    snapshot_id: str | None = None
    url: str | None = None

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Playlist:
        owner = data.get("owner") or {}
        raw_items = data.get("items")
        raw_tracks = data.get("tracks")
        tracks_info = (
            raw_items
            if isinstance(raw_items, dict)
            else raw_tracks
            if isinstance(raw_tracks, dict)
            else {}
        )
        playlist_id = data.get("id") or ""
        return cls(
            id=playlist_id,
            name=data.get("name") or "",
            uri=data.get("uri") or (f"spotify:playlist:{playlist_id}" if playlist_id else ""),
            description=data.get("description") or "",
            owner_id=owner.get("id") if isinstance(owner, dict) else None,
            owner_name=(
                (owner.get("display_name") or owner.get("id"))
                if isinstance(owner, dict)
                else None
            ),
            public=data.get("public"),
            collaborative=bool(data.get("collaborative", False)),
            total_tracks=int(tracks_info.get("total") or 0)
            if isinstance(tracks_info, dict)
            else 0,
            snapshot_id=data.get("snapshot_id"),
            url=_safe_url(data),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PlaylistItem:
    """Represents an item (track or episode) inside a playlist."""

    position: int
    added_at: str | None
    added_by: str | None
    is_local: bool
    item_type: str
    track: Track | None = None
    episode: Episode | None = None

    @property
    def id(self) -> str:
        if self.track is not None:
            return self.track.id
        if self.episode is not None:
            return self.episode.id
        return ""

    @property
    def uri(self) -> str:
        if self.track is not None:
            return self.track.uri
        if self.episode is not None:
            return self.episode.uri
        return ""

    @property
    def name(self) -> str:
        if self.track is not None:
            return self.track.name
        if self.episode is not None:
            return self.episode.name
        return ""

    @property
    def is_purged(self) -> bool:
        """Return True when Spotify returned ``track: null`` (completely purged item)."""
        return self.track is None and self.episode is None

    @property
    def unavailable_reason(self) -> str | None:
        if self.is_local:
            return None
        if self.is_purged:
            return "removed_from_spotify"
        if self.track is not None:
            return self.track.unavailable_reason
        if self.episode is not None:
            return self.episode.unavailable_reason
        return None

    @property
    def is_unavailable(self) -> bool:
        return self.unavailable_reason is not None

    @property
    def status_label(self) -> str:
        if self.is_local:
            return "local"
        reason = self.unavailable_reason
        if reason:
            return f"unavailable ({reason})"
        return "ok"

    @classmethod
    def from_api(cls, data: dict[str, Any], position: int) -> PlaylistItem:
        added_by = data.get("added_by") or {}
        raw_item = data.get("item") or data.get("track") or {}
        item_type = raw_item.get("type") or ("episode" if "show" in raw_item else "track")
        track_obj = Track.from_api(raw_item) if item_type == "track" and raw_item else None
        episode_obj = Episode.from_api(raw_item) if item_type == "episode" and raw_item else None
        raw_uri = str(raw_item.get("uri") or "") if isinstance(raw_item, dict) else ""
        is_local = (
            bool(data.get("is_local", False))
            or bool(track_obj and track_obj.is_local)
            or raw_uri.startswith("spotify:local:")
        )
        if is_local and track_obj is not None:
            track_obj.is_local = True
        return cls(
            position=position,
            added_at=data.get("added_at"),
            added_by=added_by.get("id") if isinstance(added_by, dict) else None,
            is_local=is_local,
            item_type=item_type,
            track=track_obj,
            episode=episode_obj,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "added_at": self.added_at,
            "added_by": self.added_by,
            "is_local": self.is_local,
            "item_type": self.item_type,
            "track": self.track.to_dict() if self.track else None,
            "episode": self.episode.to_dict() if self.episode else None,
        }


@dataclass(slots=True)
class UnavailableItem:
    """Represents an unavailable, removed, or local item found during a playlist audit."""

    playlist_id: str
    playlist_name: str
    position: int
    item: PlaylistItem
    reason: str
    replacement: Track | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "playlist_id": self.playlist_id,
            "playlist_name": self.playlist_name,
            "position": self.position,
            "reason": self.reason,
            "item": self.item.to_dict(),
            "replacement": self.replacement.to_dict() if self.replacement else None,
        }


@dataclass(slots=True)
class AlbumUpgradeProposal:
    """Proposed swap of a playlist track to a version on a larger album."""

    playlist_id: str
    position: int
    current_item: PlaylistItem
    current_album_tracks: int
    candidate: Track
    candidate_album_tracks: int
    name_similarity: float
    duration_diff_ms: int
    requires_confirmation: bool
    exact_duration_alternative: Track | None = None
    exact_duration_alternative_tracks: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "playlist_id": self.playlist_id,
            "position": self.position,
            "current_added_at": self.current_item.added_at,
            "current_added_by": self.current_item.added_by,
            "current_track": (
                self.current_item.track.to_dict() if self.current_item.track else None
            ),
            "current_album_tracks": self.current_album_tracks,
            "candidate": self.candidate.to_dict(),
            "candidate_album_tracks": self.candidate_album_tracks,
            "name_similarity": round(self.name_similarity, 4),
            "duration_diff_ms": self.duration_diff_ms,
            "requires_confirmation": self.requires_confirmation,
            "exact_duration_alternative": (
                self.exact_duration_alternative.to_dict()
                if self.exact_duration_alternative
                else None
            ),
            "exact_duration_alternative_tracks": self.exact_duration_alternative_tracks,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlbumUpgradeProposal:
        pos = int(data["position"])
        raw_cur = data.get("current_track")
        cur_track = Track.from_dict(raw_cur) if isinstance(raw_cur, dict) else None
        raw_alt = data.get("exact_duration_alternative")
        alt_track = Track.from_dict(raw_alt) if isinstance(raw_alt, dict) else None
        alt_tracks = data.get("exact_duration_alternative_tracks")
        return cls(
            playlist_id=str(data["playlist_id"]),
            position=pos,
            current_item=PlaylistItem(
                position=pos,
                added_at=data.get("current_added_at"),
                added_by=data.get("current_added_by"),
                is_local=bool(cur_track.is_local) if cur_track else False,
                item_type="track",
                track=cur_track,
            ),
            current_album_tracks=int(data.get("current_album_tracks") or 0),
            candidate=Track.from_dict(data["candidate"]),
            candidate_album_tracks=int(data.get("candidate_album_tracks") or 0),
            name_similarity=float(data.get("name_similarity") or 0.0),
            duration_diff_ms=int(data.get("duration_diff_ms") or 0),
            requires_confirmation=bool(data.get("requires_confirmation", False)),
            exact_duration_alternative=alt_track,
            exact_duration_alternative_tracks=(
                int(alt_tracks) if alt_tracks is not None else None
            ),
        )


@dataclass(slots=True)
class OperationResult:
    """Describes the outcome of a library mutation or dry-run preview."""

    action: str
    resource: str
    item_ids: list[str] = field(default_factory=list)
    dry_run: bool = False
    batches: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.item_ids)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["count"] = self.count
        return data


@dataclass(slots=True)
class LibrarySummary:
    """High-level counts across every section of the user's Spotify library."""

    user: UserProfile
    saved_tracks: int = 0
    saved_albums: int = 0
    followed_artists: int = 0
    playlists: int = 0
    owned_playlists: int = 0
    saved_shows: int = 0
    saved_episodes: int = 0
    saved_audiobooks: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "user": self.user.to_dict(),
            "saved_tracks": self.saved_tracks,
            "saved_albums": self.saved_albums,
            "followed_artists": self.followed_artists,
            "playlists": self.playlists,
            "owned_playlists": self.owned_playlists,
            "saved_shows": self.saved_shows,
            "saved_episodes": self.saved_episodes,
            "saved_audiobooks": self.saved_audiobooks,
        }


@dataclass(slots=True)
class LibrarySnapshot:
    """Complete serializable snapshot of a user's Spotify library."""

    created_at: str
    user: UserProfile
    saved_tracks: list[SavedTrack] = field(default_factory=list)
    saved_albums: list[SavedAlbum] = field(default_factory=list)
    followed_artists: list[Artist] = field(default_factory=list)
    saved_shows: list[SavedShow] = field(default_factory=list)
    saved_episodes: list[SavedEpisode] = field(default_factory=list)
    saved_audiobooks: list[Audiobook] = field(default_factory=list)
    playlists: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "created_at": self.created_at,
            "user": self.user.to_dict(),
            "saved_tracks": [t.to_dict() for t in self.saved_tracks],
            "saved_albums": [a.to_dict() for a in self.saved_albums],
            "followed_artists": [a.to_dict() for a in self.followed_artists],
            "saved_shows": [s.to_dict() for s in self.saved_shows],
            "saved_episodes": [e.to_dict() for e in self.saved_episodes],
            "saved_audiobooks": [b.to_dict() for b in self.saved_audiobooks],
            "playlists": self.playlists,
        }


@dataclass(slots=True)
class LibraryDiff:
    """Differences between a saved snapshot and the current live library."""

    tracks_added: list[str] = field(default_factory=list)
    tracks_removed: list[str] = field(default_factory=list)
    albums_added: list[str] = field(default_factory=list)
    albums_removed: list[str] = field(default_factory=list)
    artists_followed: list[str] = field(default_factory=list)
    artists_unfollowed: list[str] = field(default_factory=list)
    shows_added: list[str] = field(default_factory=list)
    shows_removed: list[str] = field(default_factory=list)
    episodes_added: list[str] = field(default_factory=list)
    episodes_removed: list[str] = field(default_factory=list)
    audiobooks_added: list[str] = field(default_factory=list)
    audiobooks_removed: list[str] = field(default_factory=list)
    playlists_added: list[str] = field(default_factory=list)
    playlists_removed: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return any(
            getattr(self, field_name)
            for field_name in (
                "tracks_added",
                "tracks_removed",
                "albums_added",
                "albums_removed",
                "artists_followed",
                "artists_unfollowed",
                "shows_added",
                "shows_removed",
                "episodes_added",
                "episodes_removed",
                "audiobooks_added",
                "audiobooks_removed",
                "playlists_added",
                "playlists_removed",
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
