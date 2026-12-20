"""Playlist splitting & categorization engine (offline-first, zero external deps).

Divides a source playlist (such as a multi-thousand-track master playlist) into
sub-playlists by artist, macro-genre, raw Spotify subgenre, mood/vibe, release
decade/year/age, added date, popularity, duration, explicitness, album type, or
custom JSON rule definitions.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import PlaylistItem, Track

SPLIT_MODES: tuple[str, ...] = (
    "artist",
    "genre",
    "subgenre",
    "mood",
    "decade",
    "year",
    "age",
    "added-year",
    "added-decade",
    "added-month",
    "popularity",
    "duration",
    "explicit",
    "album-type",
    "rules",
)

EXISTING_POLICIES: tuple[str, ...] = ("skip", "replace", "append", "create-new")

UNKNOWN_CATEGORY = "Unknown"

# Ordered macro-genre taxonomy: more specific styles appear before broader ones
# so e.g. "drum and bass" or "pop punk" or "metalcore" map accurately.
MACRO_GENRE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Drum & Bass",
        (
            "drum and bass",
            "drum & bass",
            "dnb",
            "d&b",
            "liquid funk",
            "liquid dnb",
            "neurofunk",
            "jump up",
            "jungle",
            "breakcore",
            "halftime",
            "ragga jungle",
        ),
    ),
    (
        "Metal",
        (
            "metal",
            "djent",
            "deathcore",
            "metalcore",
            "grindcore",
            "thrash",
            "sludge",
            "doom",
            "blackgaze",
            "mathcore",
        ),
    ),
    (
        "Punk / Emo",
        (
            "punk",
            "emo",
            "screamo",
            "post-hardcore",
            "hardcore",
            "ska punk",
            "pop punk",
            "skate punk",
        ),
    ),
    (
        "Hip-Hop / Rap",
        (
            "hip hop",
            "hip-hop",
            "rap",
            "trap",
            "drill",
            "boom bap",
            "grime",
            "crunk",
            "g-funk",
            "phonk",
        ),
    ),
    (
        "Soundtrack / Game",
        (
            "soundtrack",
            "video game",
            "vgm",
            "anime",
            "film score",
            "score",
            "ost",
            "musical",
            "broadway",
            "epicore",
            "trailer",
            "otacore",
        ),
    ),
    (
        "Electronic / EDM",
        (
            "edm",
            "dubstep",
            "future bass",
            "brostep",
            "riddim",
            "melodic bass",
            "complextro",
            "glitch hop",
            "house",
            "techno",
            "trance",
            "electro",
            "electronic",
            "electronica",
            "synthwave",
            "retrowave",
            "vaporwave",
            "chillwave",
            "darksynth",
            "hardstyle",
            "uk garage",
            "2-step",
            "bassline",
            "idm",
            "ambient",
            "downtempo",
            "trip hop",
            "chiptune",
            "hyperpop",
            "lo-fi",
            "lofi",
            "eurodance",
            "big room",
            "breakbeat",
            "bass music",
            "future funk",
            "nightcore",
            "moombahton",
            "drumstep",
            "synthpop",
        ),
    ),
    (
        "R&B / Soul / Funk",
        (
            "r&b",
            "rnb",
            "soul",
            "funk",
            "motown",
            "quiet storm",
            "new jack swing",
            "disco",
            "boogie",
            "gospel",
        ),
    ),
    (
        "Jazz / Blues",
        (
            "jazz",
            "blues",
            "bebop",
            "swing",
            "bossa nova",
            "ragtime",
            "big band",
            "fusion",
        ),
    ),
    (
        "Classical / Orchestral",
        (
            "classical",
            "orchestral",
            "orchestra",
            "opera",
            "baroque",
            "chamber",
            "symphony",
            "piano",
            "choral",
            "minimalism",
            "neoclassical",
        ),
    ),
    (
        "Country / Folk",
        (
            "country",
            "folk",
            "americana",
            "bluegrass",
            "singer-songwriter",
            "honky tonk",
            "acoustic",
            "celtic",
        ),
    ),
    (
        "Latin",
        (
            "latin",
            "reggaeton",
            "salsa",
            "bachata",
            "cumbia",
            "mariachi",
            "urbano",
            "corrido",
            "flamenco",
            "samba",
            "mpb",
            "merengue",
            "norteno",
        ),
    ),
    (
        "Reggae / Ska",
        (
            "reggae",
            "dancehall",
            "ska",
            "rocksteady",
            "dub",
            "calypso",
            "soca",
        ),
    ),
    (
        "Indie / Alternative",
        (
            "indie",
            "alternative",
            "alt-",
            "shoegaze",
            "dream pop",
            "britpop",
            "grunge",
            "post-rock",
            "math rock",
            "bedroom pop",
            "new wave",
        ),
    ),
    (
        "Rock",
        (
            "rock",
            "psychedelic",
            "prog",
            "aor",
            "glam",
            "garage",
            "britrock",
        ),
    ),
    (
        "Pop",
        (
            "pop",
            "boy band",
            "girl group",
            "bubblegum",
            "europop",
            "schlager",
        ),
    ),
)

_MOOD_TITLE_CUES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Focus / Instrumental",
        (
            "instrumental",
            "orchestral",
            "symphony",
            "soundtrack",
            "ost",
            "study",
            "focus",
            "meditation",
            "binaural",
        ),
    ),
    (
        "Chill / Mellow",
        (
            "acoustic",
            "unplugged",
            "stripped",
            "piano version",
            "lofi",
            "lo-fi",
            "chill",
            "ambient",
            "lullaby",
            "downtempo",
            "slow version",
        ),
    ),
    (
        "Melancholic / Sad",
        (
            "slowed",
            "heartbreak",
            "melancholy",
            "sad ",
            "ballad",
            "requiem",
            "elegy",
        ),
    ),
    (
        "High Energy",
        (
            "vip",
            "club mix",
            "festival mix",
            "hardstyle",
            "workout",
            "hype",
            "rave",
            "extended mix",
            "bootleg",
        ),
    ),
)

_MOOD_GENRE_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Dark / Intense",
        (
            "metal",
            "deathcore",
            "metalcore",
            "grindcore",
            "thrash",
            "doom",
            "sludge",
            "hardcore",
            "neurofunk",
            "darksynth",
            "industrial",
            "phonk",
            "drill",
            "riddim",
            "brostep",
            "screamo",
            "goth",
            "darkwave",
            "trap metal",
        ),
    ),
    (
        "High Energy",
        (
            "drum and bass",
            "dnb",
            "jump up",
            "dubstep",
            "edm",
            "hardstyle",
            "punk",
            "pop punk",
            "skate punk",
            "complextro",
            "big room",
            "electro house",
            "techno",
            "trance",
            "drumstep",
            "glitch hop",
            "hyperpop",
            "hard rock",
            "eurodance",
            "nightcore",
            "grime",
        ),
    ),
    (
        "Upbeat / Feel-Good",
        (
            "dance pop",
            "pop",
            "disco",
            "funk",
            "future funk",
            "nu-disco",
            "house",
            "tropical house",
            "reggae",
            "ska",
            "salsa",
            "reggaeton",
            "k-pop",
            "j-pop",
            "electropop",
            "motown",
            "synthpop",
            "future bass",
            "liquid funk",
        ),
    ),
    (
        "Focus / Instrumental",
        (
            "classical",
            "orchestral",
            "soundtrack",
            "video game",
            "score",
            "baroque",
            "chamber",
            "minimalism",
            "neoclassical",
            "post-rock",
            "piano",
            "ambient",
            "idm",
            "synthwave",
        ),
    ),
    (
        "Melancholic / Sad",
        (
            "emo",
            "sad rap",
            "slowcore",
            "shoegaze",
            "dream pop",
            "blues",
            "singer-songwriter",
            "melanchol",
        ),
    ),
    (
        "Chill / Mellow",
        (
            "lo-fi",
            "lofi",
            "chill",
            "downtempo",
            "trip hop",
            "bossa nova",
            "jazz",
            "acoustic",
            "folk",
            "americana",
            "bedroom pop",
            "neo soul",
            "soul",
            "r&b",
            "rnb",
            "quiet storm",
            "vaporwave",
            "chillwave",
            "indie folk",
        ),
    ),
)

_YEAR_RE = re.compile(r"^(\d{4})")


@dataclass(slots=True)
class TrackMetadata:
    """Supplemental track metadata loaded from CSV (e.g. Exportify) or artist cache."""

    genres: list[str] = field(default_factory=list)
    mood: str | None = None
    energy: float | None = None
    valence: float | None = None
    danceability: float | None = None
    acousticness: float | None = None
    instrumentalness: float | None = None
    tempo: float | None = None


@dataclass(slots=True)
class SplitRule:
    """Custom declarative rule defining one target sub-playlist."""

    name: str
    description: str = ""
    artists: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    moods: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    album_types: list[str] = field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    added_year_min: int | None = None
    added_year_max: int | None = None
    popularity_min: int | None = None
    popularity_max: int | None = None
    duration_min_sec: float | None = None
    duration_max_sec: float | None = None
    explicit: bool | None = None
    energy_min: float | None = None
    energy_max: float | None = None
    valence_min: float | None = None
    valence_max: float | None = None
    danceability_min: float | None = None
    danceability_max: float | None = None
    acousticness_min: float | None = None
    acousticness_max: float | None = None
    instrumentalness_min: float | None = None
    instrumentalness_max: float | None = None
    tempo_min: float | None = None
    tempo_max: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SplitRule:
        if not isinstance(data, dict) or not str(data.get("name") or "").strip():
            raise ValueError("Each split rule must be an object with a non-empty 'name'.")

        def _str_list(key: str) -> list[str]:
            val = data.get(key)
            if val is None:
                return []
            if isinstance(val, str):
                return [val.strip()] if val.strip() else []
            if isinstance(val, list):
                return [str(v).strip() for v in val if str(v).strip()]
            raise ValueError(f"Rule {data['name']!r}: {key!r} must be a list of strings.")

        def _opt_int(key: str) -> int | None:
            val = data.get(key)
            return None if val is None or val == "" else int(val)

        def _opt_float(key: str) -> float | None:
            val = data.get(key)
            return None if val is None or val == "" else float(val)

        raw_exp = data.get("explicit")
        if raw_exp is None or raw_exp == "":
            exp_val: bool | None = None
        elif isinstance(raw_exp, bool):
            exp_val = raw_exp
        else:
            exp_val = str(raw_exp).strip().lower() in ("true", "1", "yes")

        return cls(
            name=str(data["name"]).strip(),
            description=str(data.get("description") or ""),
            artists=_str_list("artists"),
            genres=_str_list("genres"),
            moods=_str_list("moods"),
            keywords=_str_list("keywords"),
            album_types=[s.lower() for s in _str_list("album_types")],
            year_min=_opt_int("year_min"),
            year_max=_opt_int("year_max"),
            added_year_min=_opt_int("added_year_min"),
            added_year_max=_opt_int("added_year_max"),
            popularity_min=_opt_int("popularity_min"),
            popularity_max=_opt_int("popularity_max"),
            duration_min_sec=_opt_float("duration_min_sec"),
            duration_max_sec=_opt_float("duration_max_sec"),
            explicit=exp_val,
            energy_min=_opt_float("energy_min"),
            energy_max=_opt_float("energy_max"),
            valence_min=_opt_float("valence_min"),
            valence_max=_opt_float("valence_max"),
            danceability_min=_opt_float("danceability_min"),
            danceability_max=_opt_float("danceability_max"),
            acousticness_min=_opt_float("acousticness_min"),
            acousticness_max=_opt_float("acousticness_max"),
            instrumentalness_min=_opt_float("instrumentalness_min"),
            instrumentalness_max=_opt_float("instrumentalness_max"),
            tempo_min=_opt_float("tempo_min"),
            tempo_max=_opt_float("tempo_max"),
        )


@dataclass(slots=True)
class SplitBucket:
    """One planned output sub-playlist and the items assigned to it."""

    category: str
    playlist_name: str
    items: list[PlaylistItem]
    description: str = ""

    @property
    def count(self) -> int:
        return len(self.items)

    def to_summary_dict(self) -> dict[str, Any]:
        samples = [
            f"{it.name} — {it.track.artists_display}"
            if it.track and it.track.artists_display
            else it.name
            for it in self.items[:3]
        ]
        return {
            "category": self.category,
            "playlist_name": self.playlist_name,
            "count": len(self.items),
            "sample_tracks": samples,
        }


@dataclass(slots=True)
class SplitPlan:
    """Complete preview/plan for splitting a source playlist into sub-playlists."""

    source_playlist_id: str
    source_playlist_name: str
    by: str
    total_source_items: int
    eligible_items: int
    skipped_local: int
    skipped_episodes: int
    skipped_unwritable: int
    buckets: list[SplitBucket]
    unassigned_count: int = 0
    filtered_out_buckets: int = 0
    artists_with_genres: int = 0
    unique_artists: int = 0
    artist_genres_fetched: int = 0
    artist_genres_stopped_early: bool = False
    artist_genres_stop_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_playlist_id": self.source_playlist_id,
            "source_playlist_name": self.source_playlist_name,
            "by": self.by,
            "total_source_items": self.total_source_items,
            "eligible_items": self.eligible_items,
            "skipped_local": self.skipped_local,
            "skipped_episodes": self.skipped_episodes,
            "skipped_unwritable": self.skipped_unwritable,
            "bucket_count": len(self.buckets),
            "assigned_slots": sum(b.count for b in self.buckets),
            "unassigned_count": self.unassigned_count,
            "filtered_out_buckets": self.filtered_out_buckets,
            "artists_with_genres": self.artists_with_genres,
            "unique_artists": self.unique_artists,
            "artist_genres_fetched": self.artist_genres_fetched,
            "artist_genres_stopped_early": self.artist_genres_stopped_early,
            "artist_genres_stop_reason": self.artist_genres_stop_reason,
            "buckets": [b.to_summary_dict() for b in self.buckets],
        }


def parse_year(date_str: str | None) -> int | None:
    """Extract a 4-digit year from an ISO date/timestamp (YYYY, YYYY-MM, YYYY-MM-DD, ISO-8601)."""
    if not date_str:
        return None
    m = _YEAR_RE.match(date_str.strip())
    if not m:
        return None
    year = int(m.group(1))
    return year if 1900 <= year <= 2100 else None


def parse_year_month(date_str: str | None) -> str | None:
    """Extract YYYY-MM from an ISO date/timestamp string."""
    if not date_str:
        return None
    cleaned = date_str.strip()
    m = re.match(r"^(\d{4}-\d{2})", cleaned)
    return m.group(1) if m else None


def map_macro_genre(raw_genre: str) -> str | None:
    """Map a raw Spotify micro-genre (e.g. 'liquid funk') to a macro-genre bucket."""
    g = raw_genre.strip().lower()
    if not g:
        return None
    for macro, keywords in MACRO_GENRE_RULES:
        for kw in keywords:
            if kw in g:
                return macro
    return None


def classify_macro_genres(raw_genres: list[str]) -> list[str]:
    """Convert raw genre tags into deduplicated macro-genre names ordered by match frequency."""
    if not raw_genres:
        return []
    counts: dict[str, int] = {}
    first_idx: dict[str, int] = {}
    for idx, raw in enumerate(raw_genres):
        macro = map_macro_genre(raw)
        if macro:
            counts[macro] = counts.get(macro, 0) + 1
            first_idx.setdefault(macro, idx)
    if not counts:
        return ["Other"]
    return sorted(counts, key=lambda m: (-counts[m], first_idx[m]))


def classify_mood(
    track: Track,
    *,
    genres: list[str],
    meta: TrackMetadata | None = None,
) -> list[str]:
    """Classify a track's mood/vibe using audio features (if supplied) or genre + title cues."""
    # 1. Explicit mood tag from external CSV
    if meta and meta.mood:
        tags = [t.strip() for t in re.split(r"[;,|]", meta.mood) if t.strip()]
        if tags:
            return tags

    # 2. Real audio features (e.g. Exportify CSV)
    if meta and (meta.energy is not None or meta.valence is not None):
        energy = meta.energy if meta.energy is not None else 0.5
        valence = meta.valence if meta.valence is not None else 0.5
        dance = meta.danceability if meta.danceability is not None else 0.5
        acoustic = meta.acousticness if meta.acousticness is not None else 0.0
        instrumental = meta.instrumentalness if meta.instrumentalness is not None else 0.0
        tempo = meta.tempo if meta.tempo is not None else 115.0

        moods: list[str] = []
        if instrumental >= 0.5 or (acoustic >= 0.72 and energy < 0.45):
            moods.append("Focus / Instrumental")
        if energy >= 0.65 and valence < 0.40:
            moods.append("Dark / Intense")
        if energy >= 0.75 and valence >= 0.40:
            moods.append("High Energy")
        elif energy >= 0.80 and tempo >= 128.0:
            moods.append("High Energy")
        if valence >= 0.60 and (dance >= 0.55 or energy >= 0.50):
            moods.append("Upbeat / Feel-Good")
        if valence < 0.35 and energy < 0.55:
            moods.append("Melancholic / Sad")
        if energy < 0.50 and "Focus / Instrumental" not in moods:
            moods.append("Chill / Mellow")
        if not moods:
            moods.append("Upbeat / Feel-Good" if valence >= 0.5 else "Chill / Mellow")
        return moods

    # 3. Offline heuristic: track/album title cues + artist genres
    scores: dict[str, int] = defaultdict(int)
    first_seen: dict[str, int] = {}
    order_seq = 0

    blob = f" {track.name or ''} {track.album_name or ''} ".lower()
    for mood, cues in _MOOD_TITLE_CUES:
        for cue in cues:
            if cue in blob:
                scores[mood] += 3
                first_seen.setdefault(mood, order_seq)
                order_seq += 1
                break

    for raw_g in genres:
        g = raw_g.strip().lower()
        if not g:
            continue
        for mood, hints in _MOOD_GENRE_HINTS:
            if any(h in g for h in hints):
                scores[mood] += 2
                first_seen.setdefault(mood, order_seq)
                order_seq += 1

    if not scores:
        return []
    return sorted(scores, key=lambda m: (-scores[m], first_seen[m]))


def load_metadata_csv(path: str | Path) -> dict[str, TrackMetadata]:
    """Load supplemental genres, moods, and audio features from a CSV (e.g. Exportify).

    Matches rows by Spotify Track URI or Track ID (supports Exportify column
    names such as ``Track URI``, ``Artist Genres``, ``Energy``, ``Valence``,
    ``Danceability``, ``Acousticness``, ``Instrumentalness``, ``Tempo``, plus
    simple custom columns ``uri``, ``id``, ``genres``, ``mood``).
    """
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"Metadata CSV file not found: {target}")

    def _pick(row: dict[str, str], *candidates: str) -> str:
        for key in candidates:
            val = row.get(key)
            if val is not None and val.strip():
                return val.strip()
        return ""

    def _opt_float(val: str) -> float | None:
        if not val:
            return None
        try:
            return float(val)
        except ValueError:
            return None

    result: dict[str, TrackMetadata] = {}
    with target.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            if not raw_row:
                continue
            row = {
                str(k).strip().lower(): (v or "")
                for k, v in raw_row.items()
                if k is not None
            }
            raw_uri = _pick(row, "track uri", "uri", "spotify uri")
            raw_id = _pick(row, "track id", "id", "spotify id")
            if not raw_uri and raw_id:
                raw_uri = (
                    raw_id
                    if raw_id.startswith("spotify:")
                    else f"spotify:track:{raw_id}"
                )
            if not raw_uri:
                continue

            raw_genres = _pick(row, "artist genres", "genres", "genre")
            genres = [
                g.strip()
                for g in re.split(r"[,;|]", raw_genres)
                if g.strip()
            ]
            meta = TrackMetadata(
                genres=genres,
                mood=_pick(row, "mood", "vibe") or None,
                energy=_opt_float(_pick(row, "energy")),
                valence=_opt_float(_pick(row, "valence")),
                danceability=_opt_float(_pick(row, "danceability")),
                acousticness=_opt_float(_pick(row, "acousticness")),
                instrumentalness=_opt_float(_pick(row, "instrumentalness")),
                tempo=_opt_float(_pick(row, "tempo", "bpm")),
            )
            result[raw_uri] = meta
            if raw_uri.startswith("spotify:track:"):
                result[raw_uri.split(":", 2)[2]] = meta
            if raw_id:
                result[raw_id] = meta
    return result


def load_split_rules(path: str | Path) -> tuple[list[SplitRule], str | None]:
    """Load custom playlist split rules from a JSON file.

    Accepts either:
    - a JSON object ``{"rules": [...], "unmatched_bucket": "Other"}``
    - or a bare JSON list of rule objects ``[...]``.
    """
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"Split rules file not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    unmatched_bucket: str | None = None
    if isinstance(raw, dict):
        raw_rules = raw.get("rules")
        if not isinstance(raw_rules, list):
            raise ValueError("Split rules JSON object must contain a 'rules' list.")
        raw_unmatched = raw.get("unmatched_bucket")
        if isinstance(raw_unmatched, str) and raw_unmatched.strip():
            unmatched_bucket = raw_unmatched.strip()
    elif isinstance(raw, list):
        raw_rules = raw
    else:
        raise ValueError("Split rules JSON must be a list of rules or an object with 'rules'.")
    rules = [SplitRule.from_dict(r) for r in raw_rules]
    if not rules:
        raise ValueError("Split rules file must contain at least one rule.")
    return rules, unmatched_bucket


def sample_rules_template() -> dict[str, Any]:
    """Return an annotated starter JSON template for ``playlists split --by rules``."""
    return {
        "unmatched_bucket": "Other",
        "rules": [
            {
                "name": "Drum & Bass",
                "description": "DnB, liquid funk, and neurofunk tracks",
                "genres": ["drum and bass", "liquid funk", "neurofunk", "jungle"],
            },
            {
                "name": "High Energy Workout",
                "description": "High-energy / upbeat bangers",
                "moods": ["High Energy", "Dark / Intense"],
            },
            {
                "name": "2010s Throwbacks",
                "description": "Tracks released between 2010 and 2019",
                "year_min": 2010,
                "year_max": 2019,
            },
            {
                "name": "Chill & Acoustic",
                "description": "Mellow, acoustic, and lo-fi tracks",
                "moods": ["Chill / Mellow"],
                "keywords": ["acoustic", "stripped", "piano", "lofi"],
            },
            {
                "name": "Clean Daytime",
                "description": "Non-explicit tracks under 5 minutes",
                "explicit": False,
                "duration_max_sec": 300,
            },
        ],
    }


def _rule_matches(
    rule: SplitRule,
    item: PlaylistItem,
    *,
    genres: list[str],
    macro_genres: list[str],
    moods: list[str],
    meta: TrackMetadata | None,
) -> bool:
    track = item.track
    if track is None:
        return False

    if rule.artists:
        track_artists_lower = [a.lower() for a in track.artists]
        track_artist_ids = set(track.artist_ids)
        if not any(
            wanted in track_artist_ids
            or any(wanted.lower() in ta for ta in track_artists_lower)
            for wanted in rule.artists
        ):
            return False

    if rule.genres:
        all_genres_lower = [g.lower() for g in genres] + [m.lower() for m in macro_genres]
        if not any(
            any(wanted.lower() in g for g in all_genres_lower)
            for wanted in rule.genres
        ):
            return False

    if rule.moods:
        moods_lower = [m.lower() for m in moods]
        if not any(
            any(wanted.lower() in m for m in moods_lower)
            for wanted in rule.moods
        ):
            return False

    if rule.keywords:
        haystack = " ".join(
            [
                track.name or "",
                track.album_name or "",
                track.artists_display,
            ]
        ).lower()
        if not any(kw.lower() in haystack for kw in rule.keywords):
            return False

    if rule.album_types:
        if (track.album_type or "").lower() not in rule.album_types:
            return False

    if rule.year_min is not None or rule.year_max is not None:
        yr = parse_year(track.release_date)
        if yr is None:
            return False
        if rule.year_min is not None and yr < rule.year_min:
            return False
        if rule.year_max is not None and yr > rule.year_max:
            return False

    if rule.added_year_min is not None or rule.added_year_max is not None:
        ayr = parse_year(item.added_at)
        if ayr is None:
            return False
        if rule.added_year_min is not None and ayr < rule.added_year_min:
            return False
        if rule.added_year_max is not None and ayr > rule.added_year_max:
            return False

    if rule.popularity_min is not None or rule.popularity_max is not None:
        if track.popularity is None:
            return False
        if rule.popularity_min is not None and track.popularity < rule.popularity_min:
            return False
        if rule.popularity_max is not None and track.popularity > rule.popularity_max:
            return False

    dur_sec = track.duration_ms / 1000.0
    if rule.duration_min_sec is not None and dur_sec < rule.duration_min_sec:
        return False
    if rule.duration_max_sec is not None and dur_sec > rule.duration_max_sec:
        return False

    if rule.explicit is not None and bool(track.explicit) != rule.explicit:
        return False

    feature_checks = (
        ("energy", rule.energy_min, rule.energy_max),
        ("valence", rule.valence_min, rule.valence_max),
        ("danceability", rule.danceability_min, rule.danceability_max),
        ("acousticness", rule.acousticness_min, rule.acousticness_max),
        ("instrumentalness", rule.instrumentalness_min, rule.instrumentalness_max),
        ("tempo", rule.tempo_min, rule.tempo_max),
    )
    for attr, low, high in feature_checks:
        if low is None and high is None:
            continue
        val = getattr(meta, attr, None) if meta is not None else None
        if val is None:
            return False
        if low is not None and val < low:
            return False
        if high is not None and val > high:
            return False

    return True


def _age_bucket(year: int | None, reference_year: int) -> str:
    if year is None:
        return UNKNOWN_CATEGORY
    age = max(0, reference_year - year)
    if age <= 1:
        return "Brand New (0-1y)"
    if age <= 3:
        return "Recent (2-3y)"
    if age <= 7:
        return "Modern (4-7y)"
    if age <= 15:
        return "Throwback (8-15y)"
    if age <= 29:
        return "Classic (16-29y)"
    return "Vintage (30y+)"


def _popularity_bucket(popularity: int | None) -> str:
    if popularity is None:
        return UNKNOWN_CATEGORY
    if popularity >= 75:
        return "Mainstream (75+)"
    if popularity >= 50:
        return "Popular (50-74)"
    if popularity >= 25:
        return "Mid-Tier (25-49)"
    return "Deep Cuts (<25)"


def _duration_bucket(duration_ms: int) -> str:
    if duration_ms <= 0:
        return UNKNOWN_CATEGORY
    secs = duration_ms / 1000.0
    if secs < 150:
        return "Short (<2:30)"
    if secs < 270:
        return "Standard (2:30-4:30)"
    if secs < 420:
        return "Long (4:30-7:00)"
    return "Epic (7:00+)"


def _resolve_track_genres(
    track: Track,
    artist_genres_by_id: dict[str, list[str]],
    artist_genres_by_name: dict[str, list[str]],
    meta: TrackMetadata | None,
) -> list[str]:
    genres: list[str] = []
    seen: set[str] = set()

    def _add(values: list[str]) -> None:
        for g in values:
            cleaned = g.strip()
            low = cleaned.lower()
            if cleaned and low not in seen:
                seen.add(low)
                genres.append(cleaned)

    if meta and meta.genres:
        _add(meta.genres)
    for aid in track.artist_ids:
        if aid in artist_genres_by_id:
            _add(artist_genres_by_id[aid])
    for aname in track.artists:
        key = aname.strip().lower()
        if key in artist_genres_by_name:
            _add(artist_genres_by_name[key])
    return genres


def _format_playlist_name(
    template: str,
    *,
    source: str,
    category: str,
    by: str,
) -> str:
    try:
        rendered = template.format(source=source, category=category, by=by).strip()
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid name_template {template!r}. Supported placeholders: "
            "{source}, {category}, {by}."
        ) from exc
    return rendered or f"{source} - {category}"


def build_split_plan(
    *,
    source_playlist_id: str,
    source_playlist_name: str,
    items: list[PlaylistItem],
    by: str,
    artist_genres_by_id: dict[str, list[str]] | None = None,
    artist_genres_by_name: dict[str, list[str]] | None = None,
    metadata_by_track: dict[str, TrackMetadata] | None = None,
    rules: list[SplitRule] | None = None,
    unmatched_bucket: str | None = None,
    all_artists: bool = False,
    multi_assign: bool = False,
    min_tracks: int = 1,
    max_playlists: int | None = None,
    other_bucket: str | None = None,
    only: list[str] | None = None,
    exclude: list[str] | None = None,
    include_unknown: bool = True,
    name_template: str = "{source} - {category}",
    reference_year: int | None = None,
    unique_artists: int = 0,
    artists_with_genres: int = 0,
    artist_genres_fetched: int = 0,
    artist_genres_stopped_early: bool = False,
    artist_genres_stop_reason: str | None = None,
) -> SplitPlan:
    """Group ``items`` into target sub-playlist buckets without mutating Spotify."""
    mode = by.strip().lower()
    if mode not in SPLIT_MODES:
        valid = ", ".join(SPLIT_MODES)
        raise ValueError(f"Unsupported split mode {by!r}. Choose from: {valid}")
    if min_tracks < 1:
        raise ValueError(f"min_tracks must be >= 1, got {min_tracks!r}")
    if max_playlists is not None and max_playlists < 1:
        raise ValueError(f"max_playlists must be >= 1, got {max_playlists!r}")
    if mode == "rules" and not rules:
        raise ValueError("Split mode 'rules' requires a non-empty list of SplitRule objects.")

    ref_year = (
        reference_year
        if reference_year is not None
        else datetime.now(timezone.utc).year
    )
    genres_by_id = artist_genres_by_id or {}
    genres_by_name = artist_genres_by_name or {}
    meta_map = metadata_by_track or {}

    skipped_local = 0
    skipped_episodes = 0
    skipped_unwritable = 0
    eligible: list[PlaylistItem] = []

    for item in items:
        if item.is_local or (item.uri or "").startswith("spotify:local:"):
            skipped_local += 1
            continue
        if item.episode is not None and item.track is None:
            skipped_episodes += 1
            continue
        if item.track is None or not item.uri:
            skipped_unwritable += 1
            continue
        eligible.append(item)

    raw_buckets: dict[str, list[PlaylistItem]] = defaultdict(list)
    rule_descriptions: dict[str, str] = {r.name: r.description for r in (rules or [])}
    unassigned_count = 0

    for item in eligible:
        assert item.track is not None
        track = item.track
        meta = meta_map.get(item.uri or "") or meta_map.get(track.id)
        categories: list[str] = []

        if mode == "artist":
            names = [a.strip() for a in track.artists if a and a.strip()]
            if names:
                categories = names if (all_artists or multi_assign) else [names[0]]
            else:
                categories = [UNKNOWN_CATEGORY]
        elif mode == "genre":
            raw_g = _resolve_track_genres(track, genres_by_id, genres_by_name, meta)
            macros = classify_macro_genres(raw_g)
            if macros:
                categories = macros if multi_assign else [macros[0]]
            else:
                categories = [UNKNOWN_CATEGORY]
        elif mode == "subgenre":
            raw_g = _resolve_track_genres(track, genres_by_id, genres_by_name, meta)
            if raw_g:
                titled = [g.title() for g in raw_g]
                categories = titled if multi_assign else [titled[0]]
            else:
                categories = [UNKNOWN_CATEGORY]
        elif mode == "mood":
            raw_g = _resolve_track_genres(track, genres_by_id, genres_by_name, meta)
            moods = classify_mood(track, genres=raw_g, meta=meta)
            if moods:
                categories = moods if multi_assign else [moods[0]]
            else:
                categories = [UNKNOWN_CATEGORY]
        elif mode == "decade":
            yr = parse_year(track.release_date)
            categories = [f"{(yr // 10) * 10}s" if yr is not None else UNKNOWN_CATEGORY]
        elif mode == "year":
            yr = parse_year(track.release_date)
            categories = [str(yr) if yr is not None else UNKNOWN_CATEGORY]
        elif mode == "age":
            yr = parse_year(track.release_date)
            categories = [_age_bucket(yr, ref_year)]
        elif mode == "added-year":
            ayr = parse_year(item.added_at)
            categories = [str(ayr) if ayr is not None else UNKNOWN_CATEGORY]
        elif mode == "added-decade":
            ayr = parse_year(item.added_at)
            categories = [f"{(ayr // 10) * 10}s" if ayr is not None else UNKNOWN_CATEGORY]
        elif mode == "added-month":
            ym = parse_year_month(item.added_at)
            categories = [ym if ym is not None else UNKNOWN_CATEGORY]
        elif mode == "popularity":
            categories = [_popularity_bucket(track.popularity)]
        elif mode == "duration":
            categories = [_duration_bucket(track.duration_ms)]
        elif mode == "explicit":
            categories = ["Explicit" if track.explicit else "Clean"]
        elif mode == "album-type":
            at = (track.album_type or "").strip().lower()
            label_map = {"album": "Album", "single": "Single", "compilation": "Compilation"}
            categories = [label_map.get(at, at.title() if at else UNKNOWN_CATEGORY)]
        elif mode == "rules":
            raw_g = _resolve_track_genres(track, genres_by_id, genres_by_name, meta)
            macros = classify_macro_genres(raw_g)
            moods = classify_mood(track, genres=raw_g, meta=meta)
            matched_rules: list[str] = []
            for rule in rules or []:
                if _rule_matches(
                    rule,
                    item,
                    genres=raw_g,
                    macro_genres=macros,
                    moods=moods,
                    meta=meta,
                ):
                    matched_rules.append(rule.name)
                    if not multi_assign:
                        break
            if matched_rules:
                categories = matched_rules
            elif unmatched_bucket:
                categories = [unmatched_bucket]

        if not include_unknown:
            categories = [c for c in categories if c != UNKNOWN_CATEGORY]

        if not categories:
            unassigned_count += 1
            continue

        for cat in dict.fromkeys(categories):
            raw_buckets[cat].append(item)

    # Apply --only and --exclude category filters (case-insensitive)
    only_set = {s.strip().lower() for s in (only or []) if s.strip()}
    exclude_set = {s.strip().lower() for s in (exclude or []) if s.strip()}

    filtered_out_buckets = 0
    kept_pairs: list[tuple[str, list[PlaylistItem]]] = []
    for cat, cat_items in raw_buckets.items():
        low = cat.lower()
        if only_set and low not in only_set:
            filtered_out_buckets += 1
            continue
        if exclude_set and low in exclude_set:
            filtered_out_buckets += 1
            continue
        kept_pairs.append((cat, cat_items))

    # Order buckets naturally:
    # - chronological modes sort by category label ascending (Unknown last)
    # - rules mode preserves rule definition order (unmatched last)
    # - other modes sort by descending track count, then category name
    if mode in ("decade", "year", "added-year", "added-decade", "added-month"):
        kept_pairs.sort(key=lambda pair: (pair[0] == UNKNOWN_CATEGORY, pair[0]))
    elif mode == "age":
        age_order = {
            "Brand New (0-1y)": 0,
            "Recent (2-3y)": 1,
            "Modern (4-7y)": 2,
            "Throwback (8-15y)": 3,
            "Classic (16-29y)": 4,
            "Vintage (30y+)": 5,
            UNKNOWN_CATEGORY: 6,
        }
        kept_pairs.sort(key=lambda pair: (age_order.get(pair[0], 99), pair[0]))
    elif mode == "popularity":
        pop_order = {
            "Mainstream (75+)": 0,
            "Popular (50-74)": 1,
            "Mid-Tier (25-49)": 2,
            "Deep Cuts (<25)": 3,
            UNKNOWN_CATEGORY: 4,
        }
        kept_pairs.sort(key=lambda pair: (pop_order.get(pair[0], 99), pair[0]))
    elif mode == "duration":
        dur_order = {
            "Short (<2:30)": 0,
            "Standard (2:30-4:30)": 1,
            "Long (4:30-7:00)": 2,
            "Epic (7:00+)": 3,
            UNKNOWN_CATEGORY: 4,
        }
        kept_pairs.sort(key=lambda pair: (dur_order.get(pair[0], 99), pair[0]))
    elif mode == "rules":
        rule_order = {r.name: idx for idx, r in enumerate(rules or [])}
        kept_pairs.sort(key=lambda pair: (rule_order.get(pair[0], len(rule_order)), pair[0]))
    else:
        kept_pairs.sort(
            key=lambda pair: (pair[0] == UNKNOWN_CATEGORY, -len(pair[1]), pair[0].lower())
        )

    # Apply min_tracks and max_playlists; overflow optionally goes into other_bucket
    overflow_items: list[PlaylistItem] = []
    overflow_seen_uris: set[str] = set()
    final_pairs: list[tuple[str, list[PlaylistItem]]] = []

    # First filter by min_tracks
    above_min: list[tuple[str, list[PlaylistItem]]] = []
    for cat, cat_items in kept_pairs:
        if len(cat_items) < min_tracks:
            filtered_out_buckets += 1
            if other_bucket:
                for it in cat_items:
                    key = it.uri or f"pos:{it.position}"
                    if key not in overflow_seen_uris:
                        overflow_seen_uris.add(key)
                        overflow_items.append(it)
            else:
                unassigned_count += len(cat_items)
        else:
            above_min.append((cat, cat_items))

    # Next apply max_playlists (selecting largest buckets when capping)
    if max_playlists is not None and len(above_min) > max_playlists:
        top_cats = {
            cat
            for cat, _ in sorted(
                above_min, key=lambda pair: (-len(pair[1]), pair[0].lower())
            )[:max_playlists]
        }
        for cat, cat_items in above_min:
            if cat in top_cats:
                final_pairs.append((cat, cat_items))
            else:
                filtered_out_buckets += 1
                if other_bucket:
                    for it in cat_items:
                        key = it.uri or f"pos:{it.position}"
                        if key not in overflow_seen_uris:
                            overflow_seen_uris.add(key)
                            overflow_items.append(it)
                else:
                    unassigned_count += len(cat_items)
    else:
        final_pairs = above_min

    if other_bucket and overflow_items:
        # Merge into an existing bucket with the same name if present, else append
        merged = False
        for idx, (cat, cat_items) in enumerate(final_pairs):
            if cat.lower() == other_bucket.lower():
                existing_keys = {it.uri or f"pos:{it.position}" for it in cat_items}
                extras = [
                    it
                    for it in overflow_items
                    if (it.uri or f"pos:{it.position}") not in existing_keys
                ]
                final_pairs[idx] = (cat, cat_items + extras)
                merged = True
                break
        if not merged:
            final_pairs.append((other_bucket, overflow_items))

    buckets: list[SplitBucket] = []
    for cat, cat_items in final_pairs:
        pl_name = _format_playlist_name(
            name_template,
            source=source_playlist_name,
            category=cat,
            by=mode,
        )
        desc = rule_descriptions.get(cat) or (
            f"Split from '{source_playlist_name}' by {mode}: {cat}"
        )
        buckets.append(
            SplitBucket(
                category=cat,
                playlist_name=pl_name,
                items=cat_items,
                description=desc,
            )
        )

    return SplitPlan(
        source_playlist_id=source_playlist_id,
        source_playlist_name=source_playlist_name,
        by=mode,
        total_source_items=len(items),
        eligible_items=len(eligible),
        skipped_local=skipped_local,
        skipped_episodes=skipped_episodes,
        skipped_unwritable=skipped_unwritable,
        buckets=buckets,
        unassigned_count=unassigned_count,
        filtered_out_buckets=filtered_out_buckets,
        artists_with_genres=artists_with_genres,
        unique_artists=unique_artists,
        artist_genres_fetched=artist_genres_fetched,
        artist_genres_stopped_early=artist_genres_stopped_early,
        artist_genres_stop_reason=artist_genres_stop_reason,
    )
