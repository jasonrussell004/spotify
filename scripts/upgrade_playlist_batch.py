#!/usr/bin/env python3
"""Scheduled, rate-limit-safe batch runner for upgrading huge Spotify playlists.

Designed to be invoked at regular intervals via cron or systemd timers so you can
scan (and optionally apply automatic upgrades to) a 9,000+ song playlist steadily
without tripping Spotify's Personal tier daily quota or 30s burst rate limits.

Key safeguards:
- Non-blocking file lock (prevents overlapping cron runs).
- Persistent Retry-After cooldown file (0 API calls while cooling down after a 429).
- Reads the playlist from your local JSON backup (0 playlist-fetch API calls per tick).
- Persistent SQLite lookup cache + ISRC-first 1-call matching.
- Atomic checkpoint saves after every run (and on 429 / Ctrl-C).
- Optional chunked --apply-auto mode to apply <=1s auto-upgrades in safe batches
  once scanning completes, leaving duration-mismatch items for interactive review.

Example cron (every 3 hours, 150 API calls/tick, singles/EPs first):
    0 */3 * * * /path/to/repo/scripts/upgrade_playlist_batch.py \
        --playlist "MASTER LIST" \
        --review-file /path/to/repo/reviews/master_upgrade.json \
        --max-api-calls 150 \
        --max-current-tracks 6 \
        --no-check-artist-albums \
        >> /path/to/repo/reviews/upgrade.log 2>&1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:
    fcntl = None  # type: ignore[assignment]

# Allow running directly from the source repo without pip-installing the package.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from spotify_library.cache import UpgradeLookupCache
from spotify_library.client import SpotifyLibrary
from spotify_library.exceptions import (
    DailyBudgetExceededError,
    RateLimitError,
    SpotifyLibraryError,
)
from spotify_library.models import AlbumUpgradeProposal, PlaylistItem
from spotify_library.utils import atomic_write_text


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] {msg}", flush=True)


def _read_cooldown(cooldown_path: Path, *, now: float | None = None) -> tuple[bool, float, str]:
    """Return ``(active, remaining_seconds, reason)`` from cooldown state file."""
    if not cooldown_path.is_file():
        return False, 0.0, ""
    try:
        data = json.loads(cooldown_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, 0.0, ""
        until_ts = float(data.get("cooldown_until") or 0.0)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False, 0.0, ""
    current = time.time() if now is None else now
    remaining = until_ts - current
    if remaining > 0:
        return True, remaining, str(data.get("reason") or "429 cooldown")
    return False, 0.0, ""


def _write_cooldown(
    cooldown_path: Path,
    retry_after_seconds: float,
    *,
    reason: str = "429",
    buffer_seconds: float = 60.0,
    now: float | None = None,
) -> float:
    current = time.time() if now is None else now
    wait_s = max(60.0, float(retry_after_seconds) + float(buffer_seconds))
    until_ts = current + wait_s
    payload = {
        "cooldown_until": until_ts,
        "cooldown_until_iso": datetime.fromtimestamp(until_ts, tz=timezone.utc).isoformat(),
        "reason": reason,
        "recorded_at": datetime.fromtimestamp(current, tz=timezone.utc).isoformat(),
    }
    atomic_write_text(cooldown_path, json.dumps(payload, indent=2))
    return wait_s


def _clear_cooldown(cooldown_path: Path) -> None:
    try:
        cooldown_path.unlink(missing_ok=True)
    except OSError:
        pass


def _read_last_run(
    last_run_path: Path,
    min_hours: float,
    *,
    now: float | None = None,
) -> tuple[bool, float, float]:
    """Return ``(too_soon, elapsed_seconds, remaining_seconds)``."""
    if min_hours <= 0 or not last_run_path.is_file():
        return False, 0.0, 0.0
    try:
        data = json.loads(last_run_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, 0.0, 0.0
        last_ts = float(data.get("last_run_at") or 0.0)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False, 0.0, 0.0
    if last_ts <= 0:
        return False, 0.0, 0.0
    current = time.time() if now is None else now
    elapsed = max(0.0, current - last_ts)
    required = float(min_hours) * 3600.0
    if elapsed < required:
        return True, elapsed, required - elapsed
    return False, elapsed, 0.0


def _write_last_run(
    last_run_path: Path,
    *,
    api_calls: int,
    mode: str,
    now: float | None = None,
) -> None:
    current = time.time() if now is None else now
    payload = {
        "last_run_at": current,
        "last_run_iso": datetime.fromtimestamp(current, tz=timezone.utc).isoformat(),
        "api_calls": int(api_calls),
        "mode": mode,
    }
    atomic_write_text(last_run_path, json.dumps(payload, indent=2))


def _format_duration_human(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    hours, rem = divmod(secs, 3600)
    mins, rem_s = divmod(rem, 60)
    if hours:
        return f"{hours}h {mins}m"
    if mins:
        return f"{mins}m {rem_s}s"
    return f"{rem_s}s"


def run_batch(
    args: argparse.Namespace,
    *,
    live_lib: SpotifyLibrary | None = None,
    backup_lib: SpotifyLibrary | None = None,
    clock: Any = None,
) -> int:
    if args.max_api_calls is not None and args.max_api_calls < 1:
        raise ValueError(f"--max-api-calls must be >= 1, got {args.max_api_calls!r}")
    if args.max_apply_swaps is not None and args.max_apply_swaps < 1:
        raise ValueError(f"--max-apply-swaps must be >= 1, got {args.max_apply_swaps!r}")
    if args.max_current_tracks is not None and args.max_current_tracks < 1:
        raise ValueError(
            f"--max-current-tracks must be >= 1, got {args.max_current_tracks!r}"
        )
    now_fn = clock or time.time
    review_path = Path(args.review_file).expanduser().resolve()
    review_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = review_path.with_suffix(review_path.suffix + ".lock")
    cooldown_path = review_path.with_suffix(review_path.suffix + ".cooldown.json")
    last_run_path = review_path.with_suffix(review_path.suffix + ".lastrun.json")

    with lock_path.open("w", encoding="utf-8") as lock_fh, ExitStack() as cleanup:
        if fcntl is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                _log(f"Another batch instance holds {lock_path.name} — skipping this tick.")
                return 0

        cooling, remaining, reason = _read_cooldown(cooldown_path, now=now_fn())
        if cooling and not args.ignore_cooldown:
            _log(
                f"In rate-limit cooldown ({reason}) — "
                f"{_format_duration_human(remaining)} remaining. Skipping with 0 API calls."
            )
            return 0
        if not cooling:
            _clear_cooldown(cooldown_path)

        min_hours = float(getattr(args, "min_hours_between_runs", 0.0) or 0.0)
        too_soon, elapsed_s, wait_remaining_s = _read_last_run(
            last_run_path, min_hours, now=now_fn()
        )
        if too_soon:
            next_local = datetime.fromtimestamp(
                now_fn() + wait_remaining_s, tz=timezone.utc
            ).astimezone().strftime("%b %d %I:%M %p %Z")
            _log(
                f"Last run completed {_format_duration_human(elapsed_s)} ago "
                f"(< {min_hours:g}h min interval) — next eligible in "
                f"{_format_duration_human(wait_remaining_s)} ({next_local}). "
                "Skipping with 0 API calls."
            )
            return 0

        prior_proposals: list[AlbumUpgradeProposal] = []
        start_after_pos: int | None = None
        saved_pl_id: str | None = None
        saved_pl_name: str | None = None
        scan_complete = False
        total_items: int | None = None
        dropped_comp_count = 0

        if review_path.is_file():
            from spotify_library.managers.playlists import PlaylistsManager

            saved_pl_id, prior_proposals, prev_meta = PlaylistsManager.load_upgrade_review(
                review_path
            )
            if args.exclude_compilations and prior_proposals:
                prior_proposals, dropped_comp = (
                    PlaylistsManager._filter_compilation_proposals(prior_proposals)
                )
                dropped_comp_count = len(dropped_comp)
                if dropped_comp_count:
                    _log(
                        f"Excluded {dropped_comp_count} compilation candidate(s) "
                        f"from existing {review_path.name}."
                    )
            saved_pl_name = prev_meta.get("playlist_name")
            start_after_pos = prev_meta.get("last_scanned_position")
            total_items = prev_meta.get("total_playlist_items")
            scan_complete = bool(prev_meta.get("scan_complete", False))

        # Check if scanning is already finished
        if scan_complete:
            playlist_arg_verified = False
            if args.playlist and saved_pl_id is not None:
                from spotify_library.utils import is_standard_spotify_id, normalize_id

                raw_pl_arg = args.playlist.strip()
                matched_fast = raw_pl_arg == saved_pl_id or (
                    bool(saved_pl_name)
                    and raw_pl_arg.lower() == str(saved_pl_name).strip().lower()
                )
                if not matched_fast and (
                    raw_pl_arg.startswith(("spotify:", "http://", "https://", "offline_pl_"))
                    or is_standard_spotify_id(raw_pl_arg)
                ):
                    try:
                        arg_pl_id = normalize_id(raw_pl_arg, expected_type="playlist")
                    except Exception:
                        arg_pl_id = None
                    if arg_pl_id is not None:
                        if arg_pl_id != saved_pl_id:
                            _log(
                                f"Error: {review_path.name} belongs to playlist "
                                f"{saved_pl_name or saved_pl_id!r} ({saved_pl_id}), "
                                f"not {raw_pl_arg!r} ({arg_pl_id})."
                            )
                            return 1
                        matched_fast = True
                playlist_arg_verified = matched_fast

            auto_props = [p for p in prior_proposals if not p.requires_confirmation]
            review_props = [p for p in prior_proposals if p.requires_confirmation]
            if not args.apply_auto or not auto_props:
                if dropped_comp_count and not args.dry_run and saved_pl_id is not None:
                    from spotify_library.managers.playlists import PlaylistsManager

                    PlaylistsManager.save_upgrade_review(
                        review_path,
                        saved_pl_id,
                        prior_proposals,
                        playlist_name=saved_pl_name,
                        last_scanned_position=start_after_pos,
                        total_playlist_items=total_items,
                        scan_complete=True,
                    )
                _log(
                    f"Scan complete for '{saved_pl_name or saved_pl_id}': "
                    f"{len(auto_props)} automatic upgrade(s), {len(review_props)} needing review."
                )
                if auto_props or review_props:
                    _log(
                        f"Review & apply interactively with: "
                        f"spotify-lib --online playlists upgrade-albums --from-review {review_path}"
                    )
                return 0

            # Chunked automatic apply mode: apply up to --max-apply-swaps auto-upgrades
            # per scheduled tick, saving remaining proposals back to review_path.
            if live_lib is not None:
                lib = live_lib
            elif args.offline:
                lib = SpotifyLibrary.from_backup(
                    args.backup_path,
                    auto_save=not args.dry_run,
                    dry_run=args.dry_run,
                    progress=False,
                )
                cleanup.callback(lib.close)
            else:
                resolved_budget: bool | str = (
                    (args.budget_db or True) if args.daily_budget else False
                )
                lib = SpotifyLibrary.from_env(
                    env_file=args.env_file,
                    dry_run=args.dry_run,
                    open_browser=not getattr(args, "no_browser", False),
                    progress=False,
                    show_quota=args.show_quota,
                    quota_limit=args.quota_limit,
                    min_interval=args.min_interval,
                    daily_budget=resolved_budget,
                )
                cleanup.callback(lib.close)

            if args.playlist and saved_pl_id is not None and not playlist_arg_verified:
                raw_pl_arg = args.playlist.strip()
                resolver_lib = backup_lib if backup_lib is not None else lib
                try:
                    resolved_pl = resolver_lib.playlists.resolve_playlist(raw_pl_arg)
                except DailyBudgetExceededError as exc:
                    _log(
                        f"Local 24h budget reached while resolving playlist ({exc}) — "
                        "exiting cleanly before Spotify's daily limit."
                    )
                    return 0
                except RateLimitError as exc:
                    wait_s = _write_cooldown(
                        cooldown_path,
                        exc.retry_after or 3600,
                        reason=exc.reason or "429",
                        now=now_fn(),
                    )
                    _log(
                        f"Rate limit hit while resolving playlist ({exc}) — "
                        f"cooling down for {_format_duration_human(wait_s)}."
                    )
                    return 2
                if resolved_pl.id != saved_pl_id:
                    _log(
                        f"Error: {review_path.name} belongs to playlist "
                        f"{saved_pl_name or saved_pl_id!r} ({saved_pl_id}), "
                        f"not {resolved_pl.name!r} ({resolved_pl.id})."
                    )
                    return 1
            batch_auto = auto_props[: args.max_apply_swaps]
            remaining_auto = auto_props[args.max_apply_swaps :]
            _log(
                f"Applying {len(batch_auto)}/{len(auto_props)} automatic upgrade(s) "
                f"to '{saved_pl_name or saved_pl_id}' (dry_run={args.dry_run})..."
            )
            calls_before_apply = lib.quota.session_calls
            completed_swaps: list[AlbumUpgradeProposal] = []
            recalled_skipped_swaps: list[AlbumUpgradeProposal] = []

            def _prune_completed_swaps() -> int:
                resolved = completed_swaps + recalled_skipped_swaps
                if args.dry_run or not resolved:
                    return 0
                from spotify_library.managers.playlists import PlaylistsManager

                resolved_keys = {
                    (p.position, p.current_item.uri, p.candidate.uri)
                    for p in resolved
                }
                unfinished_batch = [
                    p
                    for p in batch_auto
                    if (p.position, p.current_item.uri, p.candidate.uri)
                    not in resolved_keys
                ]
                PlaylistsManager.save_upgrade_review(
                    review_path,
                    saved_pl_id,
                    unfinished_batch + remaining_auto + review_props,
                    playlist_name=saved_pl_name,
                    last_scanned_position=start_after_pos,
                    total_playlist_items=total_items,
                    scan_complete=True,
                )
                return len(resolved)

            decision_store = None
            use_decisions = bool(getattr(args, "decisions", True))
            decisions_file = getattr(args, "decisions_file", None)
            if use_decisions and (decisions_file is not None or live_lib is None):
                from spotify_library.decisions import UpgradeDecisionStore

                decision_store = UpgradeDecisionStore(decisions_file)

            try:
                res = lib.playlists.upgrade_to_largest_albums(
                    saved_pl_id,
                    proposals=batch_auto,
                    exclude_compilations=args.exclude_compilations,
                    completed_out=completed_swaps,
                    recalled_skipped_out=recalled_skipped_swaps,
                    decision_store=decision_store,
                    use_decisions=use_decisions,
                    record_decisions=use_decisions,
                    source_playlist_name=saved_pl_name,
                    dry_run=args.dry_run,
                )
            except DailyBudgetExceededError as exc:
                pruned = _prune_completed_swaps()
                apply_calls = lib.quota.session_calls - calls_before_apply
                if apply_calls > 0 or pruned > 0:
                    _write_last_run(
                        last_run_path, api_calls=apply_calls, mode="apply", now=now_fn()
                    )
                pruned_note = f" (pruned {pruned} completed swap(s))" if pruned else ""
                _log(
                    f"Local 24h budget reached during apply ({exc}){pruned_note} — "
                    "stopping cleanly before Spotify's daily limit."
                )
                return 0
            except RateLimitError as exc:
                pruned = _prune_completed_swaps()
                wait_s = _write_cooldown(
                    cooldown_path,
                    exc.retry_after or 3600,
                    reason=exc.reason or "429",
                    now=now_fn(),
                )
                pruned_note = f" (pruned {pruned} completed swap(s))" if pruned else ""
                _log(
                    f"Hit 429 during apply ({exc}){pruned_note} — recorded cooldown for "
                    f"{_format_duration_human(wait_s)}."
                )
                return 2
            except KeyboardInterrupt:
                pruned = _prune_completed_swaps()
                apply_calls = lib.quota.session_calls - calls_before_apply
                if apply_calls > 0 or pruned > 0:
                    _write_last_run(
                        last_run_path, api_calls=apply_calls, mode="apply", now=now_fn()
                    )
                _log(
                    f"Interrupted (Ctrl-C) during apply — pruned {pruned} completed swap(s)."
                )
                return 130
            except Exception as exc:
                pruned = _prune_completed_swaps()
                apply_calls = lib.quota.session_calls - calls_before_apply
                if apply_calls > 0 or pruned > 0:
                    _write_last_run(
                        last_run_path, api_calls=apply_calls, mode="apply", now=now_fn()
                    )
                pruned_note = f" (pruned {pruned} completed swap(s))" if pruned else ""
                _log(f"Error during apply ({exc}){pruned_note}.")
                raise

            upgraded_count = len(res.details.get("upgraded") or [])
            stale_count = len(res.details.get("skipped_stale") or [])
            apply_calls = lib.quota.session_calls - calls_before_apply
            if not args.dry_run:
                from spotify_library.managers.playlists import PlaylistsManager

                PlaylistsManager.save_upgrade_review(
                    review_path,
                    saved_pl_id,
                    remaining_auto + review_props,
                    playlist_name=saved_pl_name,
                    last_scanned_position=start_after_pos,
                    total_playlist_items=total_items,
                    scan_complete=True,
                )
                if apply_calls > 0 or upgraded_count > 0:
                    _write_last_run(
                        last_run_path, api_calls=apply_calls, mode="apply", now=now_fn()
                    )
            _log(
                f"Applied {upgraded_count} upgrade(s) (stale skipped: {stale_count}, "
                f"remaining auto: {len(remaining_auto)}, needing review: {len(review_props)}, "
                f"API calls: {lib.quota.session_calls})."
            )
            return 0

        # Resolve playlist items (from local backup by default for 0 API calls)
        target_ref = args.playlist or saved_pl_id
        if not target_ref:
            _log("Error: provide --playlist NAME_OR_ID (or an existing --review-file).")
            return 1

        if live_lib is not None:
            lib = live_lib
        elif args.offline:
            lib = SpotifyLibrary.from_backup(
                args.backup_path,
                auto_save=False,
                progress=False,
            )
            cleanup.callback(lib.close)
        else:
            resolved_budget_scan: bool | str = (
                (args.budget_db or True) if args.daily_budget else False
            )
            lib = SpotifyLibrary.from_env(
                env_file=args.env_file,
                open_browser=not getattr(args, "no_browser", False),
                progress=False,
                show_quota=args.show_quota,
                quota_limit=args.quota_limit,
                min_interval=args.min_interval,
                daily_budget=resolved_budget_scan,
            )
            cleanup.callback(lib.close)

        preloaded_items: list[PlaylistItem] | None = None
        if args.offline:
            pl = lib.playlists.resolve_playlist(target_ref)
            pl_id, pl_name = pl.id, pl.name
            preloaded_items = lib.playlists.items(pl_id, show_progress=False)
            has_items_map = getattr(lib.sp, "_playlist_has_items", None)
            if (
                isinstance(has_items_map, dict) and has_items_map.get(pl_id) is False
            ) or (not preloaded_items and pl.total_tracks > 0):
                raise SpotifyLibraryError(
                    f"Backup playlist '{pl_name}' ({pl_id}) has no saved track items "
                    f"(backup reports {pl.total_tracks} tracks — was it exported with "
                    "--no-playlist-items?). Refusing to mark scan complete on an empty track list."
                )
        elif args.playlist_from_backup:
            if backup_lib is not None:
                b_lib = backup_lib
            else:
                b_lib = SpotifyLibrary.from_backup(args.backup_path)
                cleanup.callback(b_lib.close)
            b_pl = b_lib.playlists.resolve_playlist(target_ref)
            pl_id, pl_name = b_pl.id, b_pl.name
            preloaded_items = b_lib.playlists.items(pl_id, show_progress=False)
            has_items_map = getattr(b_lib.sp, "_playlist_has_items", None)
            if (
                isinstance(has_items_map, dict) and has_items_map.get(pl_id) is False
            ) or (not preloaded_items and b_pl.total_tracks > 0):
                raise SpotifyLibraryError(
                    f"Backup playlist '{pl_name}' ({pl_id}) has no saved track items "
                    f"(backup reports {b_pl.total_tracks} tracks — was it exported with "
                    "--no-playlist-items?). Refusing to mark scan complete on an empty track list."
                )
        else:
            try:
                pl = lib.playlists.resolve_playlist(target_ref)
            except DailyBudgetExceededError as exc:
                _log(
                    f"Local 24h budget reached while resolving playlist ({exc}) — "
                    "exiting cleanly before Spotify's daily limit."
                )
                return 0
            except RateLimitError as exc:
                wait_s = _write_cooldown(
                    cooldown_path,
                    exc.retry_after or 3600,
                    reason=exc.reason or "429",
                    now=now_fn(),
                )
                _log(
                    f"Rate limit hit while resolving playlist ({exc}) — "
                    f"cooling down for {_format_duration_human(wait_s)}."
                )
                return 2
            pl_id, pl_name = pl.id, pl.name

        if saved_pl_id is not None and pl_id != saved_pl_id:
            _log(
                f"Error: {review_path} is for playlist {saved_pl_id!r}, "
                f"not {pl_name!r} ({pl_id!r})."
            )
            return 1

        partial: list[AlbumUpgradeProposal] = []
        scan_state: dict[str, Any] = {}
        # Never write offline-only search results into the live Spotify lookup cache.
        cache = (
            UpgradeLookupCache(args.cache_file)
            if (args.use_cache and not args.offline)
            else None
        )
        mode_tag = " [OFFLINE TEST - 0 API calls]" if args.offline else ""
        try:
            _log(
                f"Starting batch scan{mode_tag} for '{pl_name}' ({pl_id}) "
                f"from position {start_after_pos if start_after_pos is not None else -1} "
                f"(budget: {args.max_api_calls} API calls, "
                f"max_current_tracks={args.max_current_tracks}, "
                f"isrc={args.use_isrc}, artist_albums={args.check_artist_albums})..."
            )
            new_proposals = lib.playlists.find_album_upgrades(
                pl_id,
                max_duration_diff_ms=args.max_diff_ms,
                min_name_similarity=args.min_similarity,
                exclude_compilations=args.exclude_compilations,
                exact_artists=not args.allow_different_artists,
                match_explicit=not args.ignore_explicit,
                search_limit=args.search_limit,
                use_isrc=args.use_isrc,
                check_artist_albums=args.check_artist_albums,
                max_artist_albums=args.max_artist_albums,
                max_current_album_tracks=args.max_current_tracks,
                start_after_position=start_after_pos,
                max_api_calls=args.max_api_calls,
                items=preloaded_items,
                lookup_cache=cache,
                partial_out=partial,
                scan_state=scan_state,
            )
        except DailyBudgetExceededError as exc:
            combined = prior_proposals + partial
            lib.playlists.save_upgrade_review(
                review_path,
                pl_id,
                combined,
                playlist_name=pl_name,
                last_scanned_position=scan_state.get("last_scanned_position", start_after_pos),
                total_playlist_items=scan_state.get("total_playlist_items", total_items),
                scan_complete=False,
            )
            calls_used = int(scan_state.get("api_calls_used") or 0)
            if calls_used > 0:
                _write_last_run(
                    last_run_path, api_calls=calls_used, mode="scan", now=now_fn()
                )
            _log(
                f"Local 24h budget reached ({exc}) — saved checkpoint at position "
                f"#{scan_state.get('last_scanned_position', start_after_pos)} "
                f"({len(combined)} proposals). Exiting cleanly before Spotify's daily limit."
            )
            return 0
        except RateLimitError as exc:
            combined = prior_proposals + partial
            lib.playlists.save_upgrade_review(
                review_path,
                pl_id,
                combined,
                playlist_name=pl_name,
                last_scanned_position=scan_state.get("last_scanned_position", start_after_pos),
                total_playlist_items=scan_state.get("total_playlist_items", total_items),
                scan_complete=False,
            )
            wait_s = _write_cooldown(
                cooldown_path,
                exc.retry_after or 3600,
                reason=exc.reason or "429",
                now=now_fn(),
            )
            _log(
                f"Rate limit hit ({exc}) — saved checkpoint at position "
                f"#{scan_state.get('last_scanned_position')} ({len(combined)} proposals). "
                f"Cooling down for {_format_duration_human(wait_s)}."
            )
            return 2
        except KeyboardInterrupt:
            combined = prior_proposals + partial
            lib.playlists.save_upgrade_review(
                review_path,
                pl_id,
                combined,
                playlist_name=pl_name,
                last_scanned_position=scan_state.get("last_scanned_position", start_after_pos),
                total_playlist_items=scan_state.get("total_playlist_items", total_items),
                scan_complete=False,
            )
            calls_used = int(scan_state.get("api_calls_used") or 0)
            if calls_used > 0:
                _write_last_run(
                    last_run_path, api_calls=calls_used, mode="scan", now=now_fn()
                )
            _log(
                f"Interrupted (Ctrl-C) — saved checkpoint at position "
                f"#{scan_state.get('last_scanned_position', start_after_pos)} "
                f"({len(combined)} proposals)."
            )
            return 130
        except Exception as exc:
            last_pos_err = scan_state.get("last_scanned_position", start_after_pos)
            if partial or (
                last_pos_err is not None and last_pos_err != start_after_pos
            ):
                combined = prior_proposals + partial
                lib.playlists.save_upgrade_review(
                    review_path,
                    pl_id,
                    combined,
                    playlist_name=pl_name,
                    last_scanned_position=last_pos_err,
                    total_playlist_items=scan_state.get("total_playlist_items", total_items),
                    scan_complete=False,
                )
                calls_used = int(scan_state.get("api_calls_used") or 0)
                if calls_used > 0:
                    _write_last_run(
                        last_run_path, api_calls=calls_used, mode="scan", now=now_fn()
                    )
                _log(
                    f"Unexpected error ({exc}) — saved checkpoint at position "
                    f"#{last_pos_err} ({len(combined)} proposals)."
                )
            raise
        finally:
            if cache is not None:
                cache.close()

        combined = prior_proposals + new_proposals
        is_complete = bool(scan_state.get("scan_complete", False))
        last_pos = scan_state.get("last_scanned_position")
        total_pl = scan_state.get("total_playlist_items") or 0
        payload = lib.playlists.save_upgrade_review(
            review_path,
            pl_id,
            combined,
            playlist_name=pl_name,
            last_scanned_position=last_pos,
            total_playlist_items=total_pl,
            scan_complete=is_complete,
        )
        calls_used = int(scan_state.get("api_calls_used") or 0)
        scanned_count = int(scan_state.get("tracks_scanned_this_run") or 0)
        if calls_used > 0 or (args.offline and scanned_count > 0):
            _write_last_run(
                last_run_path, api_calls=calls_used, mode="scan", now=now_fn()
            )
        pct = (
            min(100.0, ((last_pos + 1) / total_pl) * 100.0)
            if (last_pos is not None and total_pl > 0)
            else 0.0
        )
        cache_note = (
            f", cache hits/misses={cache.hits}/{cache.misses}"
            if cache is not None
            else ""
        )
        _log(
            f"Batch finished: position #{last_pos}/{total_pl} ({pct:.1f}%), "
            f"scanned={scanned_count}, "
            f"isrc_fast={scan_state.get('isrc_matches', 0)}, "
            f"api_calls={calls_used}{cache_note} | "
            f"totals: auto={payload['auto_count']}, review={payload['review_count']}, "
            f"complete={is_complete}"
        )
        if is_complete:
            _log(
                f"FULL SCAN COMPLETE! Review & apply with:\n"
                f"  spotify-lib --online playlists upgrade-albums --from-review {review_path}"
            )
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rate-limit-safe scheduled batch scanner/applier for large Spotify playlists."
    )
    parser.add_argument(
        "--playlist",
        default=None,
        help="Playlist name, ID, URI, or URL (optional if resuming an existing --review-file).",
    )
    parser.add_argument(
        "--review-file",
        required=True,
        help="Path to the persistent checkpoint/review JSON file.",
    )
    parser.add_argument(
        "--max-api-calls",
        type=int,
        default=150,
        help="Max live API calls per scheduled tick (default: 150).",
    )
    parser.add_argument(
        "--max-current-tracks",
        type=int,
        default=None,
        help="Skip tracks already on albums with > N tracks (e.g. 6 for Pass 1 singles/EPs only).",
    )
    parser.add_argument(
        "--playlist-from-backup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Read the playlist track list from local JSON backup (0 API calls per tick; default: True).",
    )
    parser.add_argument(
        "--backup-path",
        default=None,
        help="Optional explicit backup JSON file or directory (defaults to latest in backups/).",
    )
    parser.add_argument(
        "--env-file",
        default=str(_REPO_ROOT / ".env"),
        help="Path to .env file with SPOTIPY_* credentials (default: <repo>/.env).",
    )
    parser.add_argument(
        "--isrc",
        dest="use_isrc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Query isrc:<CODE> first for 1-call exact studio-master matches (default: True).",
    )
    parser.add_argument(
        "--check-artist-albums",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also fetch artist albums/tracks when ISRC & search miss (default: False for quota safety).",
    )
    parser.add_argument(
        "--max-artist-albums",
        type=int,
        default=3,
        help="Max larger albums to inspect per artist when --check-artist-albums is enabled (default: 3).",
    )
    parser.add_argument(
        "--search-limit",
        type=int,
        default=10,
        help="Search results per query (1-10, default: 10).",
    )
    parser.add_argument(
        "--max-diff-ms",
        type=int,
        default=1000,
        help="Auto-upgrade threshold in milliseconds (default: 1000).",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.85,
        help="Minimum track name similarity 0..1 (default: 0.85).",
    )
    parser.add_argument(
        "--exclude-compilations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude Spotify compilation albums as upgrade sources (default: True).",
    )
    parser.add_argument(
        "--allow-different-artists",
        action="store_true",
        default=False,
        help="Allow matching tracks with different featured artists.",
    )
    parser.add_argument(
        "--ignore-explicit",
        action="store_true",
        default=False,
        help="Allow matching explicit and clean versions interchangeably.",
    )
    parser.add_argument(
        "--cache",
        dest="use_cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use persistent SQLite lookup cache across ticks (default: True).",
    )
    parser.add_argument(
        "--cache-file",
        default=None,
        help="Optional custom SQLite cache path.",
    )
    parser.add_argument(
        "--quota-limit",
        type=int,
        default=50,
        help="Soft rolling 30s window call limit (default: 50).",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.5,
        help="Minimum seconds between consecutive API calls (default: 0.5).",
    )
    parser.add_argument(
        "--show-quota",
        action="store_true",
        default=False,
        help="Print per-call quota lines to stderr.",
    )
    parser.add_argument(
        "--ignore-cooldown",
        action="store_true",
        default=False,
        help="Ignore any saved 429 cooldown file and attempt calls immediately.",
    )
    parser.add_argument(
        "--apply-auto",
        action="store_true",
        default=False,
        help="Once scan is complete, apply up to --max-apply-swaps automatic (<=1s) upgrades per tick.",
    )
    parser.add_argument(
        "--max-apply-swaps",
        type=int,
        default=75,
        help="Max automatic swaps to apply per tick when --apply-auto is set (default: 75 = ~150 write calls).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview --apply-auto swaps without modifying the live playlist.",
    )
    parser.add_argument(
        "--daily-budget",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce persistent rolling 24-hour per-bucket/total API call limits across runs (default: True).",
    )
    parser.add_argument(
        "--budget-db",
        default=None,
        help="Optional custom SQLite path for the 24-hour API budget ledger.",
    )
    parser.add_argument(
        "--min-hours-between-runs",
        type=float,
        default=0.0,
        help="Minimum hours to wait after a completed run before starting the next batch (e.g. 25 with an hourly Task Scheduler trigger; default: 0 = disabled).",
    )
    parser.add_argument(
        "--decisions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use and update persistent upgrade decision memory during --apply-auto (default: True).",
    )
    parser.add_argument(
        "--decisions-file",
        default=None,
        help="Optional custom path for the persistent upgrade decisions JSON file.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="Run completely offline against your local JSON backup (0 Spotify API calls; great for testing cron/Task Scheduler).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=False,
        help="Do not attempt to launch a browser during OAuth (useful in headless WSL/cron; can also set SPOTIFY_OPEN_BROWSER=0 in .env).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(main())
