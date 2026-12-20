"""Persistent upgrade decision memory and pre/post-upgrade backup diff recovery.

Stores approved track swaps (``old_uri -> chosen_track``) and explicitly declined
candidates (``(old_uri, candidate_uri)``) in an atomic, file-locked JSON ledger
so interactive choices made while upgrading a master playlist are automatically
recalled when upgrading smaller subset playlists.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import PlaylistItem, Track
from .utils import atomic_write_text, core_track_name, normalize_track_name, track_name_similarity

DECISIONS_SCHEMA_VERSION = 1

# Returned by an interactive confirm_callback to defer remaining prompts without
# recording them as declined in the persistent decision store.
DEFER_UPGRADE_REVIEW = object()


def default_upgrade_decisions_path() -> Path:
    """Return the default persistent path for remembered album-upgrade decisions."""
    env_path = os.environ.get("SPOTIFY_UPGRADE_DECISIONS_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".cache" / "spotify-library" / "upgrade_decisions.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_stub_track(track: Track | None) -> bool:
    """Return True if ``track`` is a minimal offline stub like ``Track <id>``."""
    if track is None:
        return True
    if not track.artists and track.name == f"Track {track.id}":
        return True
    return False


def _track_from_record(chosen_uri: str, raw_track: Any) -> Track:
    if isinstance(raw_track, dict) and (raw_track.get("uri") or raw_track.get("id")):
        tr = Track.from_dict(raw_track)
        if not tr.uri and chosen_uri:
            tr.uri = chosen_uri
        return tr
    parts = chosen_uri.split(":")
    tid = parts[2] if len(parts) >= 3 and parts[0] == "spotify" else chosen_uri
    return Track(id=tid, name=f"Track {tid}", uri=chosen_uri)


class UpgradeDecisionStore:
    """Persistent, file-locked JSON store of approved and declined album upgrades."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            Path(path).expanduser()
            if path is not None
            else default_upgrade_decisions_path()
        )
        self._approvals: dict[str, dict[str, Any]] = {}
        self._declines: dict[str, dict[str, dict[str, Any]]] = {}
        self._pending_approvals: dict[str, dict[str, Any]] = {}
        self._pending_declines: dict[str, dict[str, dict[str, Any]]] = {}
        self._removed_approvals: set[str] = set()
        self._removed_declines: set[tuple[str, str]] = set()
        self.reload()

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        resolved = self.path.expanduser().resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        lock_path = resolved.with_suffix(resolved.suffix + ".lock")
        try:
            import fcntl  # type: ignore[import-not-found]
        except ImportError:
            fcntl = None  # type: ignore[assignment]
        with lock_path.open("w", encoding="utf-8") as fh:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass

    @staticmethod
    def _load_disk_payload(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
        if not path.is_file():
            return {}, {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return {}, {}
        if not isinstance(raw, dict):
            return {}, {}
        approvals: dict[str, dict[str, Any]] = {}
        raw_approvals = raw.get("approvals")
        if isinstance(raw_approvals, dict):
            for old_uri, entry in raw_approvals.items():
                if (
                    isinstance(old_uri, str)
                    and old_uri.strip()
                    and isinstance(entry, dict)
                    and isinstance(entry.get("chosen_uri"), str)
                    and entry["chosen_uri"].strip()
                ):
                    approvals[old_uri.strip()] = dict(entry)

        declines: dict[str, dict[str, dict[str, Any]]] = {}
        raw_declines = raw.get("declines")
        if isinstance(raw_declines, dict):
            for old_uri, cand_map in raw_declines.items():
                if not isinstance(old_uri, str) or not old_uri.strip():
                    continue
                if isinstance(cand_map, dict):
                    clean_map: dict[str, dict[str, Any]] = {}
                    for cand_uri, d_entry in cand_map.items():
                        if isinstance(cand_uri, str) and cand_uri.strip():
                            clean_map[cand_uri.strip()] = (
                                dict(d_entry)
                                if isinstance(d_entry, dict)
                                else {
                                    "old_uri": old_uri.strip(),
                                    "candidate_uri": cand_uri.strip(),
                                }
                            )
                    if clean_map:
                        declines[old_uri.strip()] = clean_map
        return approvals, declines

    def reload(self) -> None:
        """Reload decisions from disk."""
        approvals, declines = self._load_disk_payload(self.path)
        self._approvals = approvals
        self._declines = declines
        self._pending_approvals.clear()
        self._pending_declines.clear()
        self._removed_approvals.clear()
        self._removed_declines.clear()

    def get_approval(
        self,
        old_uri: str | None,
        *,
        exclude_compilations: bool = True,
    ) -> Track | None:
        """Return the remembered replacement :class:`Track` for ``old_uri``, if any.

        Follows transitive approval chains (e.g. ``A -> B -> C``) with cycle
        protection, and skips compilation targets when ``exclude_compilations=True``.
        """
        start = (old_uri or "").strip()
        if not start:
            return None

        cur_uri = start
        visited: set[str] = {start}
        final_entry: dict[str, Any] | None = None

        while cur_uri in self._approvals:
            entry = self._approvals[cur_uri]
            next_uri = str(entry.get("chosen_uri") or "").strip()
            if not next_uri or next_uri in visited:
                break
            final_entry = entry
            visited.add(next_uri)
            cur_uri = next_uri

        if final_entry is None:
            return None

        chosen_uri = str(final_entry.get("chosen_uri") or "").strip()
        if not chosen_uri or chosen_uri == start:
            return None

        chosen_track = _track_from_record(chosen_uri, final_entry.get("chosen_track"))
        if (
            exclude_compilations
            and (chosen_track.album_type or "").strip().lower() == "compilation"
        ):
            return None
        return chosen_track

    def get_approval_record(self, old_uri: str | None) -> dict[str, Any] | None:
        key = (old_uri or "").strip()
        if not key or key not in self._approvals:
            return None
        return dict(self._approvals[key])

    def is_declined(self, old_uri: str | None, candidate_uri: str | None) -> bool:
        """Return True if the user previously declined swapping ``old_uri -> candidate_uri``."""
        o = (old_uri or "").strip()
        c = (candidate_uri or "").strip()
        if not o or not c:
            return False
        return c in self._declines.get(o, {})

    def record_approval(
        self,
        old_uri: str,
        chosen_track: Track,
        *,
        old_track: Track | None = None,
        source_playlist: str | None = None,
        source: str = "review",
        save: bool = True,
    ) -> bool:
        """Remember an approved upgrade ``old_uri -> chosen_track``.

        Returns True if the entry was newly added or upgraded with richer metadata.
        """
        o = old_uri.strip()
        c = (chosen_track.uri or "").strip()
        if not o or not c or o == c:
            return False

        existing = self._approvals.get(o)
        # Preserve richer metadata if re-recording the same target with a stub track
        chosen_dict = chosen_track.to_dict()
        if existing and existing.get("chosen_uri") == c:
            prev_track = _track_from_record(c, existing.get("chosen_track"))
            if _is_stub_track(chosen_track) and not _is_stub_track(prev_track):
                chosen_dict = prev_track.to_dict()

        old_dict = old_track.to_dict() if old_track is not None else (
            existing.get("old_track") if isinstance(existing, dict) else None
        )
        entry: dict[str, Any] = {
            "old_uri": o,
            "chosen_uri": c,
            "chosen_track": chosen_dict,
            "source": source,
            "updated_at": _now_iso(),
        }
        if old_dict is not None:
            entry["old_track"] = old_dict
        if source_playlist:
            entry["source_playlist"] = source_playlist
        elif isinstance(existing, dict) and existing.get("source_playlist"):
            entry["source_playlist"] = existing["source_playlist"]

        changed = (
            existing is None
            or existing.get("chosen_uri") != c
            or existing.get("chosen_track") != chosen_dict
        )
        self._approvals[o] = entry
        self._pending_approvals[o] = entry
        self._removed_approvals.discard(o)

        # An explicit approval supersedes any prior decline for the same pair
        if o in self._declines and c in self._declines[o]:
            del self._declines[o][c]
            if not self._declines[o]:
                del self._declines[o]
            self._removed_declines.add((o, c))
            if o in self._pending_declines:
                self._pending_declines[o].pop(c, None)

        if save:
            self.save()
        return changed

    def record_decline(
        self,
        old_uri: str,
        candidate_uri: str,
        *,
        source_playlist: str | None = None,
        save: bool = True,
    ) -> bool:
        """Remember that ``old_uri -> candidate_uri`` was explicitly declined/skipped."""
        o = old_uri.strip()
        c = candidate_uri.strip()
        if not o or not c or o == c:
            return False

        cand_map = self._declines.setdefault(o, {})
        is_new = c not in cand_map
        entry: dict[str, Any] = {
            "old_uri": o,
            "candidate_uri": c,
            "updated_at": _now_iso(),
        }
        if source_playlist:
            entry["source_playlist"] = source_playlist
        cand_map[c] = entry
        self._pending_declines.setdefault(o, {})[c] = entry
        self._removed_declines.discard((o, c))

        # If a prior approval pointed to this exact now-declined candidate, remove it
        if self._approvals.get(o, {}).get("chosen_uri") == c:
            self._approvals.pop(o, None)
            self._pending_approvals.pop(o, None)
            self._removed_approvals.add(o)

        if save:
            self.save()
        return is_new

    def save(self) -> Path:
        """Atomically merge pending changes onto disk under a file lock."""
        with self._file_lock():
            disk_approvals, disk_declines = self._load_disk_payload(self.path)

            for rem_o in self._removed_approvals:
                disk_approvals.pop(rem_o, None)
            for rem_o, rem_c in self._removed_declines:
                if rem_o in disk_declines:
                    disk_declines[rem_o].pop(rem_c, None)
                    if not disk_declines[rem_o]:
                        disk_declines.pop(rem_o, None)

            for old_uri, entry in self._pending_approvals.items():
                disk_approvals[old_uri] = entry
            for old_uri, cmap in self._pending_declines.items():
                target_map = disk_declines.setdefault(old_uri, {})
                for cand_uri, d_entry in cmap.items():
                    target_map[cand_uri] = d_entry

            payload = {
                "version": DECISIONS_SCHEMA_VERSION,
                "updated_at": _now_iso(),
                "approvals_count": len(disk_approvals),
                "declined_pairs_count": sum(len(v) for v in disk_declines.values()),
                "approvals": disk_approvals,
                "declines": disk_declines,
            }
            atomic_write_text(
                self.path,
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            )
            self._approvals = disk_approvals
            self._declines = disk_declines
            self._pending_approvals.clear()
            self._pending_declines.clear()
            self._removed_approvals.clear()
            self._removed_declines.clear()
        return self.path

    def clear(self) -> dict[str, int]:
        """Clear all saved approvals and declines from disk."""
        with self._file_lock():
            prev = self.summary()
            self._approvals = {}
            self._declines = {}
            self._pending_approvals.clear()
            self._pending_declines.clear()
            self._removed_approvals.clear()
            self._removed_declines.clear()
            payload = {
                "version": DECISIONS_SCHEMA_VERSION,
                "updated_at": _now_iso(),
                "approvals_count": 0,
                "declined_pairs_count": 0,
                "approvals": {},
                "declines": {},
            }
            atomic_write_text(
                self.path,
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            )
        return prev

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "approvals": len(self._approvals),
            "declined_tracks": len(self._declines),
            "declined_pairs": sum(len(v) for v in self._declines.values()),
        }

    def iter_approvals(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self._approvals.values()]


def _artists_overlap(a: Track, b: Track) -> bool:
    ids_a = {aid for aid in a.artist_ids if aid}
    ids_b = {aid for aid in b.artist_ids if aid}
    if ids_a and ids_b and (ids_a & ids_b):
        return True
    names_a = {normalize_track_name(x) for x in a.artists if x and x.strip()}
    names_b = {normalize_track_name(x) for x in b.artists if x and x.strip()}
    return bool(names_a and names_b and (names_a & names_b))


def _tracks_look_like_same_song(before_t: Track, after_t: Track) -> bool:
    isrc_b = (before_t.isrc or "").strip().upper()
    isrc_a = (after_t.isrc or "").strip().upper()
    if isrc_b and isrc_a and isrc_b == isrc_a:
        return True
    if not _artists_overlap(before_t, after_t):
        return False
    if core_track_name(before_t.name) and core_track_name(before_t.name) == core_track_name(after_t.name):
        return True
    return track_name_similarity(before_t.name, after_t.name) >= 0.70


def extract_upgrades_from_backup_diff(
    before_items: list[PlaylistItem],
    after_items: list[PlaylistItem],
) -> list[tuple[Track, Track]]:
    """Recover ``(old_track, new_track)`` upgrade swaps by diffing pre- vs post-upgrade playlists.

    Pass 1 compares position-aligned slots (exact match for in-place album upgrades,
    including offline upgrades whose metadata was still a ``"Track <id>"`` stub).
    Pass 2 matches any remaining disappeared ``before`` tracks against newly introduced
    ``after`` tracks by ISRC or normalized core title + artist (for playlists whose
    order shifted due to inserts/deletions).
    """
    recovered: dict[str, tuple[Track, Track]] = {}
    matched_after_uris: set[str] = set()

    # Pass 1: position-aligned swaps
    same_len = len(before_items) == len(after_items)
    overlap_len = min(len(before_items), len(after_items))
    for idx in range(overlap_len):
        b_item = before_items[idx]
        a_item = after_items[idx]
        b_tr = b_item.track
        a_tr = a_item.track
        if (
            b_tr is None
            or a_tr is None
            or b_item.is_local
            or a_item.is_local
            or not b_tr.uri
            or not a_tr.uri
            or b_tr.uri == a_tr.uri
        ):
            continue

        neighbor_aligned = same_len
        if not neighbor_aligned:
            prev_same = (
                idx > 0
                and before_items[idx - 1].uri
                and before_items[idx - 1].uri == after_items[idx - 1].uri
            )
            next_same = (
                idx + 1 < overlap_len
                and before_items[idx + 1].uri
                and before_items[idx + 1].uri == after_items[idx + 1].uri
            )
            neighbor_aligned = bool(prev_same or next_same)

        if _tracks_look_like_same_song(b_tr, a_tr):
            recovered[b_tr.uri] = (b_tr, a_tr)
            matched_after_uris.add(a_tr.uri)
        elif neighbor_aligned and _is_stub_track(a_tr):
            # Offline swap recorded before register_track() / refresh-playlist ran.
            recovered[b_tr.uri] = (b_tr, a_tr)
            matched_after_uris.add(a_tr.uri)

    # Pass 2: shifted-position fallback (disappeared before URI -> newly appeared after URI)
    before_uris = {it.uri for it in before_items if it.uri and not it.is_local}
    after_uris = {it.uri for it in after_items if it.uri and not it.is_local}

    new_after_tracks: list[Track] = []
    seen_new: set[str] = set()
    for it in after_items:
        if (
            it.track is not None
            and not it.is_local
            and it.track.uri
            and it.track.uri not in before_uris
            and it.track.uri not in matched_after_uris
            and it.track.uri not in seen_new
            and not _is_stub_track(it.track)
        ):
            seen_new.add(it.track.uri)
            new_after_tracks.append(it.track)

    by_isrc: dict[str, list[Track]] = {}
    by_core: dict[str, list[Track]] = {}
    for tr in new_after_tracks:
        code = (tr.isrc or "").strip().upper()
        if code:
            by_isrc.setdefault(code, []).append(tr)
        core = core_track_name(tr.name)
        if core:
            by_core.setdefault(core, []).append(tr)

    for it in before_items:
        b_tr = it.track
        if (
            b_tr is None
            or it.is_local
            or not b_tr.uri
            or b_tr.uri in after_uris
            or b_tr.uri in recovered
        ):
            continue

        candidates: list[Track] = []
        b_isrc = (b_tr.isrc or "").strip().upper()
        if b_isrc and b_isrc in by_isrc:
            candidates = [
                c for c in by_isrc[b_isrc] if c.uri not in matched_after_uris
            ]
        if not candidates:
            b_core = core_track_name(b_tr.name)
            if b_core and b_core in by_core:
                candidates = [
                    c
                    for c in by_core[b_core]
                    if c.uri not in matched_after_uris and _artists_overlap(b_tr, c)
                ]
        if not candidates:
            continue

        # Prefer candidate on the largest album with closest duration
        best = max(
            candidates,
            key=lambda c: (
                int(c.album_total_tracks or 0),
                -abs(c.duration_ms - b_tr.duration_ms),
            ),
        )
        recovered[b_tr.uri] = (b_tr, best)
        matched_after_uris.add(best.uri)

    return list(recovered.values())
