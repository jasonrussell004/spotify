#!/usr/bin/env python3
"""Calibrate Spotify Personal Web API per-bucket daily limits safely and cleanly.

Sends lightweight, read-only (limit=1) requests to each selected API bucket at a
gentle pace (default 1.0s/call to stay under Spotify's 30s burst limit) until
Spotify returns a long-window / QUOTA_EXCEEDED HTTP 429 (or --max-calls is
reached), then stops that bucket immediately, records the exact call count and
Retry-After, writes a JSON report, and prints recommended 80% safe limits for
`spotify-lib budget set`.

WARNING:
  Intentionally pushing a bucket to QUOTA_EXCEEDED will lock that bucket on
  Spotify for ~24 hours. For the cleanest isolated measurements (in case Spotify
  also enforces a shared account-level ceiling), test one bucket per day with
  `--bucket <name>`, or run multiple buckets together when you don't need the
  API for the next 24 hours.

Examples:
  # Preview plan & current 24h counts (0 API calls)
  python3 scripts/calibrate_api_buckets.py --dry-run

  # Calibrate one bucket cleanly
  python3 scripts/calibrate_api_buckets.py --bucket playlists

  # Calibrate the main buckets in order (tightest first) and save report
  python3 scripts/calibrate_api_buckets.py \\
      --bucket artist_albums --bucket playlists --bucket playlist_items --bucket search \\
      --output reviews/quota_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Allow running directly from the source repo without pip-installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from spotify_library.budget import DailyBudgetLedger
from spotify_library.client import SpotifyLibrary
from spotify_library.exceptions import RateLimitError
from spotify_library.quota import _extract_rate_limit_info, _format_retry_after
from spotify_library.utils import atomic_write_text, normalize_id

# The 5 distinct empirically confirmed Spotify Personal Web API buckets
DEFAULT_BUCKETS: tuple[str, ...] = (
    "artist_albums",
    "playlists",
    "album_tracks",
    "library",
    "search",
)

DEFAULT_ALBUM_ID = "3PNUzMHXIwrNeyXbp7Jkkg"  # Fox Stevenson album

ALL_CALIBRATE_BUCKETS: tuple[str, ...] = (
    "artist_albums",
    "playlists",
    "playlist_items",
    "album_tracks",
    "library",
    "search",
    "profile",
    "track",
    "album",
    "artist",
)

# Budget-bucket key mapping (matches Spotify's shared server quota buckets)
BUCKET_TO_LEDGER_KEY: dict[str, str] = {
    "artist_albums": "artist_albums",
    "playlists": "playlists",
    "playlist_items": "playlists",
    "album_tracks": "catalog",
    "library": "library",
    "search": "search",
    "profile": "library",
    "track": "catalog",
    "album": "catalog",
    "artist": "catalog",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] {msg}", flush=True)


def _format_local_unlock(retry_after_seconds: int | None) -> tuple[str | None, str]:
    if retry_after_seconds is None or retry_after_seconds <= 0:
        return None, "-"
    dt_utc = datetime.now(timezone.utc) + timedelta(seconds=int(retry_after_seconds))
    dt_local = dt_utc.astimezone()
    return dt_utc.isoformat(), dt_local.strftime("%b %d %I:%M %p %Z")


def _make_probe_fn(
    lib: SpotifyLibrary,
    bucket: str,
    *,
    playlist_id: str,
    artist_id: str,
    album_id: str | None,
    track_id: str | None = None,
) -> tuple[str, Callable[[int], Any]]:
    """Return ``(endpoint_label, call_fn(index))`` for a read-only limit=1 probe."""
    if bucket == "profile":
        return "GET /me", lambda _i: lib.sp.current_user()
    if bucket == "playlists":
        return "GET /me/playlists", lambda _i: lib.sp.current_user_playlists(limit=1, offset=0)
    if bucket == "library":
        return "GET /me/tracks", lambda _i: lib.sp.current_user_saved_tracks(limit=1, offset=0)
    if bucket == "artist_albums":
        return (
            f"GET /artists/{artist_id}/albums",
            lambda _i: lib.sp.artist_albums(artist_id, album_type="album", limit=1, offset=0),
        )
    if bucket == "playlist_items":
        if lib.personal_api:
            return (
                f"GET /playlists/{playlist_id}/items",
                lambda _i: lib.sp._get(
                    f"playlists/{playlist_id}/items",
                    limit=1,
                    offset=0,
                    additional_types="track,episode",
                ),
            )
        return (
            f"GET /playlists/{playlist_id}/items",
            lambda _i: lib.sp.playlist_items(playlist_id, limit=1, offset=0),
        )
    if bucket == "album_tracks":
        if not album_id:
            raise ValueError(
                "album_tracks requires an album ID; pass --album-id or let search/artist_albums discover one."
            )
        return (
            f"GET /albums/{album_id}/tracks",
            lambda _i: lib.sp.album_tracks(album_id, limit=1, offset=0),
        )
    if bucket == "track":
        if not track_id:
            raise ValueError(
                "track requires a track ID; pass --track-id or let album_tracks/search discover one."
            )
        return f"GET /tracks/{track_id}", lambda _i: lib.sp.track(track_id)
    if bucket == "album":
        if not album_id:
            raise ValueError(
                "album requires an album ID; pass --album-id or let search/artist_albums discover one."
            )
        return f"GET /albums/{album_id}", lambda _i: lib.sp.album(album_id)
    if bucket == "artist":
        return f"GET /artists/{artist_id}", lambda _i: lib.sp.artist(artist_id)
    if bucket == "search":
        # Rotate harmless queries so any edge/CDN caching does not skew counts
        queries = [
            "Fox Stevenson",
            "Daft Punk",
            "M83",
            "Charli xcx",
            "Madeon",
            "Porter Robinson",
            "Pendulum",
            "Sub Focus",
            "Netsky",
            "Justice",
        ]
        return (
            "GET /search",
            lambda i: lib.sp.search(
                q=f"{queries[i % len(queries)]} {i // len(queries)}" if i >= len(queries) else queries[i],
                type="track",
                limit=1,
            ),
        )
    raise ValueError(f"Unsupported bucket: {bucket!r}")


def _discover_album_id(lib: SpotifyLibrary, artist_id: str) -> str | None:
    """Discover a valid album ID via 1 lightweight lookup (artist_albums or search)."""
    try:
        res = lib.sp.artist_albums(artist_id, album_type="album", limit=1, offset=0) or {}
        items = res.get("items") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    except Exception:
        pass
    try:
        res = lib.sp.search(q="Fox Stevenson", type="track", limit=1) or {}
        tracks = (res.get("tracks") or {}).get("items") or []
        if tracks and isinstance(tracks[0], dict):
            alb = tracks[0].get("album") or {}
            if alb.get("id"):
                return str(alb["id"])
    except Exception:
        pass
    return None


def _discover_track_id(lib: SpotifyLibrary, album_id: str | None) -> str | None:
    """Discover a valid track ID via 1 lightweight lookup (album_tracks or search)."""
    if album_id:
        try:
            res = lib.sp.album_tracks(album_id, limit=1, offset=0) or {}
            items = res.get("items") or []
            if items and isinstance(items[0], dict) and items[0].get("id"):
                return str(items[0]["id"])
        except Exception:
            pass
    try:
        res = lib.sp.search(q="Fox Stevenson", type="track", limit=1) or {}
        tracks = (res.get("tracks") or {}).get("items") or []
        if tracks and isinstance(tracks[0], dict) and tracks[0].get("id"):
            return str(tracks[0]["id"])
    except Exception:
        pass
    return None


def calibrate_bucket(
    lib: SpotifyLibrary,
    bucket: str,
    *,
    playlist_id: str,
    artist_id: str,
    album_id: str | None = None,
    track_id: str | None = None,
    interval: float = 1.0,
    max_calls: int = 2000,
    burst_threshold: int = 60,
    max_consecutive_bursts: int = 5,
    safety_factor: float = 0.95,
    progress_every: int = 10,
    verbose: bool = False,
    sleeper: Callable[[float], None] = time.sleep,
    partial_out: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Probe a single bucket until daily QUOTA_EXCEEDED / long 429 or max_calls."""
    ledger_key = BUCKET_TO_LEDGER_KEY[bucket]
    prior_24h_used = 0
    if lib.quota.daily_budget is not None:
        summary = lib.quota.daily_budget.bucket_summary(ledger_key)
        prior_24h_used = int(summary["used"])

    endpoint_label, probe_fn = _make_probe_fn(
        lib,
        bucket,
        playlist_id=playlist_id,
        artist_id=artist_id,
        album_id=album_id,
        track_id=track_id,
    )

    prev_retries = lib.quota.max_rate_limit_retries
    prev_throttle = lib.quota.throttle
    prev_enforce = lib.quota.enforce_daily_budget
    prev_bypass = lib.quota.bypass_lockouts
    prev_max_retry = lib.quota.max_retry_after_seconds
    lib.quota.max_rate_limit_retries = 0
    lib.quota.throttle = False
    lib.quota.enforce_daily_budget = False
    lib.quota.bypass_lockouts = True
    lib.quota.max_retry_after_seconds = max(
        float(prev_max_retry), float(burst_threshold)
    )

    calls_ok = 0
    burst_429s = 0
    consecutive_bursts = 0
    cur_interval = max(0.0, float(interval))
    started_at = time.monotonic()

    status = "cap_reached"
    retry_after_s: int | None = None
    reason: str | None = None
    error_detail: str | None = None
    http_status: int | None = 200

    def _build_result() -> dict[str, Any]:
        elapsed_s = round(time.monotonic() - started_at, 1)
        est_24h_total = prior_24h_used + calls_ok
        final_status = status
        if final_status == "quota_hit" and calls_ok == 0:
            final_status = "already_locked"
            recommended: int | None = None
        elif final_status in ("quota_hit", "cap_reached"):
            recommended = (
                max(1, int(est_24h_total * safety_factor))
                if est_24h_total > 0
                else None
            )
        else:
            recommended = None
        unlock_utc, unlock_local = _format_local_unlock(retry_after_s)
        return {
            "bucket": bucket,
            "ledger_bucket": ledger_key,
            "endpoint": endpoint_label,
            "status": final_status,
            "http_status": http_status,
            "prior_24h_used": prior_24h_used,
            "calls_ok_this_run": calls_ok,
            "estimated_24h_limit": est_24h_total,
            "recommended_safe_limit": recommended,
            "safety_factor": safety_factor,
            "burst_429s_seen": burst_429s,
            "final_interval_seconds": round(cur_interval, 2),
            "retry_after_seconds": retry_after_s,
            "retry_after_human": (
                _format_retry_after(retry_after_s) if retry_after_s is not None else None
            ),
            "unlocks_utc": unlock_utc,
            "unlocks_local": unlock_local,
            "reason": reason,
            "error": error_detail,
            "elapsed_seconds": elapsed_s,
        }

    _log(
        f"Calibrating bucket '{bucket}' ({endpoint_label}) — "
        f"prior 24h used: {prior_24h_used}, interval: {cur_interval:.2f}s, max_calls: {max_calls}..."
    )

    try:
        while calls_ok < max_calls:
            if calls_ok > 0 and cur_interval > 0:
                sleeper(cur_interval)

            try:
                probe_fn(calls_ok)
                calls_ok += 1
                consecutive_bursts = 0
                if verbose or (progress_every > 0 and calls_ok % progress_every == 0):
                    _log(
                        f"  [{bucket}] {calls_ok} OK "
                        f"(24h est: {prior_24h_used + calls_ok}, interval: {cur_interval:.2f}s, "
                        f"burst 429s: {burst_429s})"
                    )
            except Exception as exc:
                if isinstance(exc, RateLimitError):
                    is_429 = True
                    r_after = exc.retry_after
                    r_reason = exc.reason
                else:
                    is_429, r_after, r_reason = _extract_rate_limit_info(exc)

                if is_429:
                    reason_upper = (r_reason or "").upper()
                    is_daily_lockout = (
                        reason_upper == "QUOTA_EXCEEDED"
                        or (r_after is not None and r_after > burst_threshold)
                        or (r_after is None and "TOO MANY 429" in reason_upper)
                    )
                    if is_daily_lockout:
                        status = "quota_hit"
                        http_status = 429
                        retry_after_s = r_after
                        reason = r_reason or "QUOTA_EXCEEDED"
                        error_detail = str(exc)
                        break

                    # Short-term 30s burst 429: back off gently and continue
                    burst_429s += 1
                    consecutive_bursts += 1
                    wait_s = float(r_after if (r_after and r_after > 0) else 5) + 1.0
                    cur_interval = min(5.0, cur_interval + 0.5)
                    _log(
                        f"  [{bucket}] Short burst 429 #{burst_429s} "
                        f"(Retry-After: {r_after}s) — sleeping {wait_s:.1f}s and slowing "
                        f"interval to {cur_interval:.2f}s..."
                    )
                    if consecutive_bursts >= max_consecutive_bursts:
                        status = "burst_throttled"
                        http_status = 429
                        retry_after_s = r_after
                        reason = r_reason or "repeated_burst_429"
                        error_detail = str(exc)
                        break
                    sleeper(wait_s)
                    continue

                # Non-429 error (401/403/404/5xx/network)
                status = "error"
                http_status = getattr(exc, "http_status", None)
                reason = getattr(exc, "reason", None)
                error_detail = str(exc)
                _log(f"  [{bucket}] Stopped on non-429 error ({http_status}): {exc}")
                break
    except KeyboardInterrupt:
        status = "interrupted"
        _log(f"  [{bucket}] Interrupted by user after {calls_ok} OK call(s).")
        if partial_out is not None:
            partial_out.append(_build_result())
        raise
    finally:
        lib.quota.max_rate_limit_retries = prev_retries
        lib.quota.throttle = prev_throttle
        lib.quota.enforce_daily_budget = prev_enforce
        lib.quota.bypass_lockouts = prev_bypass
        lib.quota.max_retry_after_seconds = prev_max_retry

    result = _build_result()
    final_status = result["status"]
    est_24h_total = result["estimated_24h_limit"]
    recommended = result["recommended_safe_limit"]
    unlock_local = result["unlocks_local"]

    if final_status == "already_locked":
        retry_human = result["retry_after_human"] or "unknown"
        _log(
            f"  [{bucket}] ALREADY LOCKED (429 {reason} on call #1) | "
            f"Retry-After: {retry_human} (unlocks {unlock_local}) — skipping limit recommendation."
        )
    elif final_status == "quota_hit":
        retry_human = result["retry_after_human"] or "unknown"
        _log(
            f"  [{bucket}] HIT 429 ({reason}) after {calls_ok} calls "
            f"(24h total: ~{est_24h_total}) | Retry-After: {retry_human} "
            f"(unlocks {unlock_local}) | recommended safe limit: {recommended}"
        )
    elif final_status == "cap_reached":
        _log(
            f"  [{bucket}] Reached --max-calls ({max_calls}) without hitting daily 429 "
            f"(24h total: >= {est_24h_total})."
        )

    return result


def _select_applicable_recommendations(
    results: list[dict[str, Any]],
) -> dict[str, int]:
    """Return deduplicated ``{ledger_bucket: recommended_limit}`` for confirmed ``quota_hit`` rows.

    ``cap_reached`` only proves a lower bound (never hit 429) and must not overwrite
    a real ``quota_hit`` or shrink local budgets when ``--apply-recommended`` is used.
    When multiple probes share a ``ledger_bucket`` and hit ``quota_hit``, keep the
    highest measured recommendation.
    """
    best: dict[str, tuple[int, int]] = {}
    for r in results:
        if r.get("status") != "quota_hit":
            continue
        rec = r.get("recommended_safe_limit")
        if rec is None:
            continue
        ledger_bucket = str(r["ledger_bucket"])
        est = int(r.get("estimated_24h_limit") or 0)
        rec_int = int(rec)
        prev = best.get(ledger_bucket)
        if prev is None or est >= prev[0]:
            best[ledger_bucket] = (est, rec_int)
    return {k: v[1] for k, v in best.items()}


def _print_summary(results: list[dict[str, Any]], safety_factor: float) -> None:
    print("\n=== Spotify API Bucket Calibration Summary ===")
    header = (
        f"{'Bucket':<15} {'Outcome':<14} {'Prior24h':>8} {'CallsOK':>8} "
        f"{'Est.24h':>8} {'Rec(' + str(int(safety_factor * 100)) + '%)':>9} "
        f"{'Retry-After':<16} {'Unlocks (Local)'}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        est_str = (
            f">={r['estimated_24h_limit']}"
            if r["status"] == "cap_reached"
            else str(r["estimated_24h_limit"])
        )
        rec_str = str(r["recommended_safe_limit"]) if r["recommended_safe_limit"] is not None else "-"
        retry_str = r.get("retry_after_human") or "-"
        unlock_str = r.get("unlocks_local") or "-"
        print(
            f"{r['bucket']:<15} {r['status']:<14} {r['prior_24h_used']:>8} "
            f"{r['calls_ok_this_run']:>8} {est_str:>8} {rec_str:>9} "
            f"{retry_str:<16} {unlock_str}"
        )

    applicable = _select_applicable_recommendations(results)
    if applicable:
        print("\nRecommended local 24h budget commands:")
        for ledger_bucket, rec_limit in applicable.items():
            print(f"  spotify-lib budget set {ledger_bucket} {rec_limit}")


def _save_report(output_path: Path, results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "interval_seconds": args.interval,
        "max_calls_per_bucket": args.max_calls,
        "safety_factor": args.safety_factor,
        "results": results,
    }
    atomic_write_text(output_path, json.dumps(payload, indent=2))
    _log(f"Saved calibration report to {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Gently push selected Spotify Web API read-only buckets to their daily 429 "
            "threshold so you can calibrate accurate local 24h limits."
        )
    )
    parser.add_argument(
        "--bucket",
        dest="buckets",
        action="append",
        choices=list(ALL_CALIBRATE_BUCKETS),
        default=None,
        help=(
            "Bucket(s) to calibrate (repeatable). Defaults to the 5 distinct Spotify buckets "
            f"({', '.join(DEFAULT_BUCKETS)})."
        ),
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between consecutive requests to avoid 30s burst 429s (default: 1.0).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=2000,
        help="Safety cap on requests per bucket so uncapped buckets stop cleanly (default: 2000).",
    )
    parser.add_argument(
        "--burst-threshold",
        type=int,
        default=60,
        help="Retry-After <= this many seconds (without QUOTA_EXCEEDED) is treated as a 30s burst 429 (default: 60).",
    )
    parser.add_argument(
        "--safety-factor",
        type=float,
        default=0.95,
        help="Fraction of measured 24h limit to recommend as your safe local budget (default: 0.95).",
    )
    parser.add_argument(
        "--playlist-id",
        default=SpotifyLibrary.DEFAULT_STATUS_PLAYLIST_ID,
        help=f"Playlist ID for playlist_items probe (default: {SpotifyLibrary.DEFAULT_STATUS_PLAYLIST_ID}).",
    )
    parser.add_argument(
        "--artist-id",
        default=SpotifyLibrary.DEFAULT_STATUS_ARTIST_ID,
        help=f"Artist ID for artist_albums / artist probes (default: {SpotifyLibrary.DEFAULT_STATUS_ARTIST_ID}).",
    )
    parser.add_argument(
        "--album-id",
        default=DEFAULT_ALBUM_ID,
        help=f"Album ID for album_tracks / album probes (default: {DEFAULT_ALBUM_ID}).",
    )
    parser.add_argument(
        "--track-id",
        default=None,
        help="Optional track ID for track probe (auto-discovered if omitted).",
    )
    parser.add_argument(
        "--env-file",
        default=str(_REPO_ROOT / ".env"),
        help="Path to .env file with SPOTIPY_* credentials.",
    )
    parser.add_argument(
        "--budget-db",
        default=None,
        help="Optional custom SQLite path for the 24h API budget ledger.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write JSON calibration report (default: reviews/quota_calibration_<timestamp>.json).",
    )
    parser.add_argument(
        "--apply-recommended",
        action="store_true",
        default=False,
        help="Automatically apply recommended safe limits into `spotify-lib budget` when finished.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Log a progress line every N calls (default: 10).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Log every single API call.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        default=False,
        help="Skip the interactive confirmation prompt before starting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview selected buckets and current 24h ledger counts without making any API calls.",
    )
    return parser


def run_calibration(
    args: argparse.Namespace,
    *,
    live_lib: SpotifyLibrary | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> int:
    if args.max_calls < 1:
        raise ValueError("--max-calls must be >= 1.")
    if not (0.0 < float(args.safety_factor) <= 1.0):
        raise ValueError("--safety-factor must be in (0, 1].")

    selected = list(dict.fromkeys(args.buckets or DEFAULT_BUCKETS))
    playlist_id = normalize_id(args.playlist_id, expected_type="playlist")
    artist_id = normalize_id(args.artist_id, expected_type="artist")
    album_id = normalize_id(args.album_id, expected_type="album") if args.album_id else None
    track_id = normalize_id(args.track_id, expected_type="track") if args.track_id else None

    if args.dry_run:
        with DailyBudgetLedger(args.budget_db) as ledger:
            print("DRY RUN — Calibration Plan (0 API calls will be made):")
            for b in selected:
                info = ledger.bucket_summary(BUCKET_TO_LEDGER_KEY[b])
                lock_note = (
                    f"LOCKED ({info['lock_remaining_human']})" if info["locked"] else "open"
                )
                print(
                    f"  - {b:<15} | 24h used: {info['used']}/{info['limit']} | "
                    f"local lockout: {lock_note} | max_calls: {args.max_calls} @ {args.interval:.2f}s/call"
                )
        return 0

    if not args.yes and live_lib is None:
        print(
            "WARNING: This script intentionally pushes each selected Spotify API bucket "
            "until it returns HTTP 429 (which locks that bucket for ~24 hours):"
        )
        print(f"  Buckets:   {', '.join(selected)}")
        print(f"  Pacing:    {args.interval:.2f}s/call (max {args.max_calls} calls/bucket)")
        print(f"  Safety:    recommends {int(args.safety_factor * 100)}% of measured limit")
        reply = input("Continue? [y/N]: ").strip().lower()
        if reply not in ("y", "yes"):
            print("Aborted — 0 API calls made.")
            return 0

    owns_lib = live_lib is None
    lib = live_lib or SpotifyLibrary.from_env(
        env_file=args.env_file,
        progress=False,
        show_quota=False,
        throttle=False,
        min_interval=0.0,
        daily_budget=args.budget_db or True,
    )

    try:
        if any(b in selected for b in ("album_tracks", "album")) and album_id is None:
            prev_enforce = lib.quota.enforce_daily_budget
            lib.quota.enforce_daily_budget = False
            try:
                album_id = _discover_album_id(lib, artist_id)
            finally:
                lib.quota.enforce_daily_budget = prev_enforce
            if album_id:
                _log(f"Auto-discovered album ID for album probe: {album_id}")

        if "track" in selected and track_id is None:
            prev_enforce = lib.quota.enforce_daily_budget
            lib.quota.enforce_daily_budget = False
            try:
                track_id = _discover_track_id(lib, album_id)
            finally:
                lib.quota.enforce_daily_budget = prev_enforce
            if track_id:
                _log(f"Auto-discovered track ID for track probe: {track_id}")

        ts_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = (
            Path(args.output).expanduser()
            if args.output
            else _REPO_ROOT / "reviews" / f"quota_calibration_{ts_slug}.json"
        )

        results: list[dict[str, Any]] = []
        interrupted_partial: list[dict[str, Any]] = []
        try:
            for bucket in selected:
                if bucket in ("album_tracks", "album") and not album_id:
                    _log(f"Skipping '{bucket}' (could not discover an album ID; pass --album-id).")
                    continue
                if bucket == "track" and not track_id:
                    _log("Skipping 'track' (could not discover a track ID; pass --track-id).")
                    continue
                res = calibrate_bucket(
                    lib,
                    bucket,
                    playlist_id=playlist_id,
                    artist_id=artist_id,
                    album_id=album_id,
                    track_id=track_id,
                    interval=args.interval,
                    max_calls=args.max_calls,
                    burst_threshold=args.burst_threshold,
                    safety_factor=args.safety_factor,
                    progress_every=args.progress_every,
                    verbose=args.verbose,
                    sleeper=sleeper,
                    partial_out=interrupted_partial,
                )
                results.append(res)
                _save_report(output_path, results, args)
        except KeyboardInterrupt:
            if interrupted_partial:
                results.extend(interrupted_partial)
            _log("Calibration stopped early by user.")
            if results:
                _save_report(output_path, results, args)

        if results:
            _print_summary(results, args.safety_factor)
            if args.apply_recommended and lib.quota.daily_budget is not None:
                for ledger_bucket, rec_limit in _select_applicable_recommendations(results).items():
                    lib.quota.daily_budget.set_limit(ledger_bucket, rec_limit)
                    _log(
                        f"Applied recommended 24h budget: {ledger_bucket} = {rec_limit}"
                    )
        return 0
    finally:
        if owns_lib:
            lib.close()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_calibration(args)


if __name__ == "__main__":
    raise SystemExit(main())
