"""Command-line interface (`spotify-lib`) for viewing and modifying your Spotify library."""

from __future__ import annotations

import json
import os
import shlex
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
from click.shell_completion import CompletionItem

from .budget import ALL_BUDGET_BUCKETS, DailyBudgetLedger
from .cache import UpgradeLookupCache
from .client import SpotifyLibrary
from .decisions import DEFER_UPGRADE_REVIEW, UpgradeDecisionStore
from .exceptions import RateLimitError, SpotifyLibraryError
from .models import AlbumUpgradeProposal, OperationResult, PlaylistItem, Track
from .offline import find_latest_backup, load_completion_index
from .quota import (
    DEFAULT_MIN_CALL_INTERVAL_SECONDS,
    DEFAULT_QUOTA_WINDOW_LIMIT,
    DEFAULT_QUOTA_WINDOW_SECONDS,
)
from .splitter import EXISTING_POLICIES, SPLIT_MODES, sample_rules_template
from .utils import atomic_write_text, format_duration


@contextmanager
def _acquire_review_lock(review_path: Path) -> Iterator[None]:
    """Acquire the shared ``<review-file>.lock`` non-blockingly while reading/writing a review file."""
    target = Path(review_path).expanduser().resolve()
    lock_path = target.with_suffix(target.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl  # type: ignore[import-not-found]
    except ImportError:
        fcntl = None  # type: ignore[assignment]
    with lock_path.open("w", encoding="utf-8") as lock_fh:
        if fcntl is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SpotifyLibraryError(
                    f"Another process holds {lock_path.name}; wait for the active "
                    "scan/batch to finish before writing to this review file."
                ) from exc
        try:
            yield
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def _load_completion_index(ctx: click.Context) -> dict[str, Any] | None:
    """Load the tiny cached completion index for fast zero-API shell tab completion."""
    try:
        root = ctx.find_root()
        backup_path = root.params.get("backup_path") if root else None
        path = find_latest_backup(backup_path)
        return load_completion_index(path)
    except Exception:
        return None


def _match_completions(
    values: list[tuple[str, str | None]],
    incomplete: str,
    *,
    max_results: int = 50,
) -> list[CompletionItem]:
    needle = incomplete.strip().lower()
    prefix_hits: list[CompletionItem] = []
    sub_hits: list[CompletionItem] = []
    seen: set[str] = set()
    for val, help_text in values:
        if not val or val in seen:
            continue
        low = val.lower()
        if not needle or low.startswith(needle):
            seen.add(val)
            prefix_hits.append(CompletionItem(val, help=help_text))
        elif needle in low:
            seen.add(val)
            sub_hits.append(CompletionItem(val, help=help_text))
    return (prefix_hits + sub_hits)[:max_results]


def _complete_playlist_ref(
    ctx: click.Context, param: click.Parameter, incomplete: str
) -> list[CompletionItem]:
    index = _load_completion_index(ctx)
    if not index:
        return []
    entries: list[tuple[str, str | None]] = []
    for item in index.get("playlists") or []:
        if isinstance(item, list) and item and item[0]:
            total = item[1] if len(item) > 1 else 0
            entries.append((str(item[0]), f"{total} tracks"))
    return _match_completions(entries, incomplete)


def _complete_artist_name(
    ctx: click.Context, param: click.Parameter, incomplete: str
) -> list[CompletionItem]:
    index = _load_completion_index(ctx)
    if not index:
        return []
    names = [(str(name), None) for name in (index.get("artists") or []) if name]
    return _match_completions(names, incomplete)


def _complete_album_name(
    ctx: click.Context, param: click.Parameter, incomplete: str
) -> list[CompletionItem]:
    index = _load_completion_index(ctx)
    if not index:
        return []
    names = [(str(name), None) for name in (index.get("albums") or []) if name]
    return _match_completions(names, incomplete)


@dataclass
class CLIContext:
    """Shared CLI options and lazily initialized SpotifyLibrary client."""

    env_file: str | None
    market: str | None
    dry_run: bool
    read_only: bool
    as_json: bool
    offline: bool = True
    backup_path: str | None = None
    no_browser: bool = False
    show_progress: bool = True
    show_quota: bool = False
    quota_limit: int = DEFAULT_QUOTA_WINDOW_LIMIT
    quota_window: float = DEFAULT_QUOTA_WINDOW_SECONDS
    session_quota: int | None = None
    throttle: bool = True
    min_interval: float = DEFAULT_MIN_CALL_INTERVAL_SECONDS
    daily_budget: bool = True
    budget_db: str | None = None
    library: SpotifyLibrary | None = None
    _owns_library: bool = False

    def get_library(self) -> SpotifyLibrary:
        if self.library is None:
            if self.offline:
                self.library = SpotifyLibrary.from_backup(
                    self.backup_path,
                    dry_run=self.dry_run,
                    read_only=self.read_only,
                    market=self.market,
                    progress=self.show_progress,
                )
            else:
                resolved_budget: bool | str = (
                    (self.budget_db or True) if self.daily_budget else False
                )
                self.library = SpotifyLibrary.from_env(
                    env_file=self.env_file,
                    market=self.market,
                    dry_run=self.dry_run,
                    read_only=self.read_only,
                    open_browser=not self.no_browser,
                    progress=self.show_progress,
                    show_quota=self.show_quota,
                    quota_limit=self.quota_limit,
                    quota_window=self.quota_window,
                    session_quota=self.session_quota,
                    throttle=self.throttle,
                    min_interval=self.min_interval,
                    daily_budget=resolved_budget,
                )
            self._owns_library = True
        return self.library

    def close(self) -> None:
        if self._owns_library and self.library is not None:
            self.library.close()
            self.library = None
            self._owns_library = False


def _truncate(text: str, max_len: int = 48) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def _emit_json(payload: Any) -> None:
    click.echo(json.dumps(payload, indent=2, ensure_ascii=False))


def _emit_table(title: str, columns: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """Render a formatted table using Rich if available, or clean plain text."""
    try:
        from rich.console import Console  # type: ignore[import-not-found]
        from rich.table import Table  # type: ignore[import-not-found]

        table = Table(title=title, show_lines=False)
        for col in columns:
            table.add_column(col)
        for row in rows:
            table.add_row(*[str(cell) for cell in row])
        Console(markup=False).print(table)
        return
    except ImportError:
        pass

    click.echo(f"\n{title}")
    if not rows:
        click.echo("  (no items)")
        return

    widths = [len(col) for col in columns]
    str_rows = [[str(cell) for cell in row] for row in rows]
    for row in str_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    header = " | ".join(col.ljust(widths[i]) for i, col in enumerate(columns))
    divider = "-+-".join("-" * widths[i] for i in range(len(columns)))
    click.echo(header)
    click.echo(divider)
    for row in str_rows:
        click.echo(" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _emit_result(ctx_obj: CLIContext, result: OperationResult) -> None:
    if ctx_obj.as_json:
        _emit_json(result.to_dict())
        return
    prefix = "[DRY RUN] " if result.dry_run else ""
    if ctx_obj.library is not None and ctx_obj.library.is_offline:
        prefix = f"[OFFLINE] {prefix}"
    click.echo(
        f"{prefix}{result.action} on {result.resource}: "
        f"{result.count} item(s) across {result.batches} batch(es)."
    )


@click.group(help="View and modify your entire Spotify library via Spotipy.")
@click.option(
    "--env-file",
    default=".env",
    show_default=True,
    help="Path to .env file containing SPOTIPY_* credentials.",
)
@click.option("--market", default=None, help="ISO 3166-1 alpha-2 market code (e.g. US).")
@click.option(
    "--offline/--online",
    default=True,
    show_default=True,
    envvar="SPOTIFY_OFFLINE",
    help="Run offline against the latest JSON backup (0 API calls). Pass --online or set SPOTIFY_OFFLINE=0 to use the live Spotify API.",
)
@click.option(
    "--backup",
    "backup_path",
    default=None,
    envvar="SPOTIFY_BACKUP_PATH",
    help="Specific JSON backup file or directory for offline mode.",
)
@click.option(
    "--no-browser",
    is_flag=True,
    default=False,
    envvar="SPOTIFY_NO_BROWSER",
    help="Print the OAuth login URL instead of launching a browser.",
)
@click.option(
    "--progress/--no-progress",
    "show_progress",
    default=None,
    envvar="SPOTIFY_PROGRESS",
    help="Show live progress bars on stderr for long API and local operations (default: on unless --json).",
)
@click.option(
    "--show-quota/--no-quota",
    "show_quota",
    default=None,
    envvar="SPOTIFY_SHOW_QUOTA",
    help="Print API call count relative to rolling-window quota after each live API call (default: on when online unless --json).",
)
@click.option(
    "--quota-limit",
    type=int,
    default=DEFAULT_QUOTA_WINDOW_LIMIT,
    show_default=True,
    envvar="SPOTIFY_QUOTA_LIMIT",
    help="Soft API call limit per rolling window.",
)
@click.option(
    "--quota-window",
    type=float,
    default=DEFAULT_QUOTA_WINDOW_SECONDS,
    show_default=True,
    envvar="SPOTIFY_QUOTA_WINDOW",
    help="Rolling quota window duration in seconds.",
)
@click.option(
    "--session-quota",
    type=int,
    default=None,
    envvar="SPOTIFY_SESSION_QUOTA",
    help="Optional total API call budget for a single command session.",
)
@click.option(
    "--throttle/--no-throttle",
    default=True,
    show_default=True,
    envvar="SPOTIFY_THROTTLE",
    help="Proactively pause live API calls before exceeding --quota-limit in --quota-window.",
)
@click.option(
    "--min-interval",
    type=float,
    default=DEFAULT_MIN_CALL_INTERVAL_SECONDS,
    show_default=True,
    envvar="SPOTIFY_MIN_INTERVAL",
    help="Minimum delay in seconds between live Spotify API calls (0 to disable per-call spacing).",
)
@click.option(
    "--daily-budget/--no-daily-budget",
    default=True,
    show_default=True,
    envvar="SPOTIFY_DAILY_BUDGET",
    help="Enforce persistent rolling 24-hour per-bucket/total API call limits across runs.",
)
@click.option(
    "--budget-db",
    default=None,
    envvar="SPOTIFY_BUDGET_DB",
    help="Optional custom SQLite path for the 24-hour API budget ledger.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview modifications without mutating your Spotify library or backup file.",
)
@click.option(
    "--read-only",
    is_flag=True,
    default=False,
    help="Use read-only scopes and block all write operations.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON output.",
)
@click.pass_context
def cli(
    ctx: click.Context,
    env_file: str,
    market: str | None,
    offline: bool,
    backup_path: str | None,
    no_browser: bool,
    show_progress: bool | None,
    show_quota: bool | None,
    quota_limit: int,
    quota_window: float,
    session_quota: int | None,
    throttle: bool,
    min_interval: float,
    daily_budget: bool,
    budget_db: str | None,
    dry_run: bool,
    read_only: bool,
    as_json: bool,
) -> None:
    resolved_offline = offline
    resolved_progress = (
        show_progress if show_progress is not None else (not as_json)
    )
    resolved_quota = (
        show_quota
        if show_quota is not None
        else (not resolved_offline and not as_json)
    )
    if isinstance(ctx.obj, CLIContext):
        # Preserve an injected SpotifyLibrary (e.g. in tests) while updating flags.
        ctx.obj.env_file = env_file
        ctx.obj.market = market
        ctx.obj.offline = resolved_offline
        ctx.obj.backup_path = backup_path
        ctx.obj.no_browser = no_browser
        ctx.obj.show_progress = resolved_progress
        ctx.obj.show_quota = resolved_quota
        ctx.obj.quota_limit = quota_limit
        ctx.obj.quota_window = quota_window
        ctx.obj.session_quota = session_quota
        ctx.obj.throttle = throttle
        ctx.obj.min_interval = min_interval
        ctx.obj.daily_budget = daily_budget
        ctx.obj.budget_db = budget_db
        ctx.obj.dry_run = dry_run
        ctx.obj.read_only = read_only
        ctx.obj.as_json = as_json
        if ctx.obj.library is not None:
            ctx.obj.library.dry_run = dry_run
            ctx.obj.library.read_only = read_only
            ctx.obj.library.quota.print_each_call = resolved_quota
            ctx.obj.library.quota.window_limit = quota_limit
            ctx.obj.library.quota.window_seconds = quota_window
            ctx.obj.library.quota.session_limit = session_quota
            ctx.obj.library.quota.throttle = throttle
            ctx.obj.library.quota.enforce_daily_budget = daily_budget
            if market is not None:
                ctx.obj.library.market = market
    else:
        ctx.obj = CLIContext(
            env_file=env_file,
            market=market,
            dry_run=dry_run,
            read_only=read_only,
            as_json=as_json,
            offline=resolved_offline,
            backup_path=backup_path,
            no_browser=no_browser,
            show_progress=resolved_progress,
            show_quota=resolved_quota,
            quota_limit=quota_limit,
            quota_window=quota_window,
            session_quota=session_quota,
            throttle=throttle,
            min_interval=min_interval,
            daily_budget=daily_budget,
            budget_db=budget_db,
        )
    ctx.call_on_close(ctx.obj.close)


@cli.command("summary", help="Show a high-level overview of your Spotify library.")
@click.pass_obj
def summary_cmd(ctx_obj: CLIContext) -> None:
    lib = ctx_obj.get_library()
    info = lib.summary()
    if ctx_obj.as_json:
        payload = info.to_dict()
        if lib.is_offline and lib.backup_path is not None:
            payload["offline_backup"] = str(lib.backup_path)
        _emit_json(payload)
        return
    display_user = info.user.display_name or info.user.id
    title = f"Spotify Library Summary — {display_user}"
    if lib.is_offline and lib.backup_path is not None:
        title += f" [OFFLINE: {lib.backup_path.name}]"
    rows = [
        ("Saved Tracks (Liked Songs)", str(info.saved_tracks)),
        ("Saved Albums", str(info.saved_albums)),
        ("Followed Artists", str(info.followed_artists)),
        ("Playlists (Total / Owned)", f"{info.playlists} / {info.owned_playlists}"),
        ("Saved Shows (Podcasts)", str(info.saved_shows)),
        ("Saved Episodes", str(info.saved_episodes)),
        ("Saved Audiobooks", str(info.saved_audiobooks)),
    ]
    _emit_table(title, ("Section", "Count"), rows)


@cli.command(
    "api-status",
    help="Probe Spotify Web API endpoint buckets (1 call each, no retries) to check live status & Retry-After lockouts.",
)
@click.option(
    "--bucket",
    "buckets",
    multiple=True,
    type=click.Choice(
        [
            "profile",
            "library",
            "search",
            "saved_tracks",
            "playlists",
            "playlist_items",
            "catalog",
            "artist_albums",
        ],
        case_sensitive=False,
    ),
    help="Specific bucket(s) to probe (repeatable). Also accepts budget bucket names 'library' and 'catalog'. Defaults to 6 probes (profile, search, saved_tracks, playlists, playlist_items, artist_albums).",
)
@click.option(
    "--playlist-id",
    default=None,
    help="Playlist ID/URI/URL to probe for playlist_items (default: Fox Stevenson Complete Collection, 5598jjd11zLOzDSs95F4Ws).",
)
@click.option(
    "--artist-id",
    default=None,
    help="Artist ID/URI/URL to probe for artist_albums (default: Fox Stevenson, 2BQWHuvxG4kMYnfghdaCIy).",
)
@click.option(
    "--include-artist-albums/--no-include-artist-albums",
    default=True,
    show_default=True,
    help="Include the GET /artists/{id}/albums bucket in the default probe.",
)
@click.pass_obj
def api_status_cmd(
    ctx_obj: CLIContext,
    buckets: tuple[str, ...],
    playlist_id: str | None,
    artist_id: str | None,
    include_artist_albums: bool,
) -> None:
    from datetime import datetime

    lib = ctx_obj.get_library()
    results = lib.api_status(
        buckets=buckets or None,
        playlist_id=playlist_id,
        artist_id=artist_id,
        check_artist_albums=include_artist_albums,
    )
    if ctx_obj.as_json:
        _emit_json(results)
        return

    rows: list[tuple[str, ...]] = []
    for entry in results:
        status = entry["status"]
        if status == "ok":
            status_label = f"OK ({entry['latency_ms']:.0f}ms)"
        elif status == "rate_limited":
            status_label = "429 LOCKED"
        elif status == "skipped":
            status_label = "SKIPPED"
        else:
            code = entry.get("http_status")
            status_label = f"ERROR ({code})" if code else "ERROR"

        retry_str = entry.get("retry_after_human") or "-"
        unlock_str = "-"
        if entry.get("available_at_utc"):
            try:
                dt_local = datetime.fromisoformat(entry["available_at_utc"]).astimezone()
                unlock_str = dt_local.strftime("%b %d %I:%M %p %Z")
            except ValueError:
                unlock_str = str(entry["available_at_utc"])
        d_used = entry.get("daily_used")
        d_limit = entry.get("daily_limit")
        if d_used is not None:
            lim_str = str(d_limit) if (d_limit and d_limit > 0) else "inf"
            daily_str = f"{d_used}/{lim_str}"
        else:
            daily_str = "-"
        detail = entry.get("reason") or entry.get("detail") or ""
        rows.append(
            (
                entry["bucket"],
                entry["endpoint"],
                status_label,
                daily_str,
                retry_str,
                unlock_str,
                _truncate(str(detail), 34),
            )
        )
    _emit_table(
        "Spotify Web API Bucket Status (1 call/bucket, no retries)",
        ("Bucket", "Endpoint", "Status", "24h Budget", "Retry-After", "Unlocks (Local)", "Details"),
        rows,
    )


# ---------------------------------------------------------------------------
# 24-Hour Persistent Budget Ledger (0 API calls)
# ---------------------------------------------------------------------------


def _emit_budget_status(ctx_obj: CLIContext) -> None:
    from datetime import datetime

    with DailyBudgetLedger(ctx_obj.budget_db) as ledger:
        report = ledger.summary()
    if ctx_obj.as_json:
        _emit_json(report)
        return

    rows: list[tuple[str, ...]] = []
    visible_buckets = [
        b
        for b in report["buckets"]
        if b["bucket"] != "other" or int(b["used"]) > 0 or b.get("locked")
    ]
    entries = visible_buckets + [report["total"]]
    for entry in entries:
        lim = int(entry["limit"])
        lim_str = str(lim) if lim > 0 else "unlimited"
        rem_str = str(entry["remaining"]) if entry["remaining"] is not None else "unlimited"
        pct_str = f"{entry['utilization_pct']:.0f}%" if lim > 0 else "-"
        next_slot = entry.get("next_slot_human") or "-"
        if entry.get("locked"):
            lock_str = f"LOCKED ({entry.get('lock_remaining_human') or '?'})"
            if entry.get("locked_until_utc"):
                try:
                    dt_local = datetime.fromisoformat(entry["locked_until_utc"]).astimezone()
                    lock_str += f" until {dt_local.strftime('%b %d %I:%M %p %Z')}"
                except ValueError:
                    pass
        else:
            lock_str = "-"
        bucket_label = "TOTAL (all)" if entry["bucket"] == "total" else entry["bucket"]
        rows.append(
            (
                bucket_label,
                str(entry["used"]),
                lim_str,
                rem_str,
                pct_str,
                next_slot,
                lock_str,
            )
        )
    _emit_table(
        f"Rolling 24h Local API Budget ({report['db_path']})",
        ("Bucket", "24h Used", "Limit", "Remaining", "Used %", "Oldest Slot Frees", "Server 429 Lockout"),
        rows,
    )


@cli.group(
    "budget",
    invoke_without_command=True,
    help="Inspect or configure the persistent rolling 24-hour API call budget (0 API calls).",
)
@click.pass_context
def budget_group(ctx: click.Context) -> None:
    if ctx.invoked_subcommand is None:
        _emit_budget_status(ctx.obj)


@budget_group.command("status", help="Show rolling 24-hour API call usage and active 429 lockouts.")
@click.pass_obj
def budget_status_cmd(ctx_obj: CLIContext) -> None:
    _emit_budget_status(ctx_obj)


@budget_group.command("set", help="Set a persistent 24-hour ceiling for a bucket or 'total' (0 = unlimited).")
@click.argument(
    "bucket",
    type=click.Choice([*ALL_BUDGET_BUCKETS, "total"], case_sensitive=False),
)
@click.argument("limit", type=int)
@click.pass_obj
def budget_set_cmd(ctx_obj: CLIContext, bucket: str, limit: int) -> None:
    if limit < 0:
        raise click.BadParameter("Limit must be >= 0 (use 0 for unlimited).")
    with DailyBudgetLedger(ctx_obj.budget_db) as ledger:
        ledger.set_limit(bucket, limit)
        info = ledger.bucket_summary(bucket)
    if ctx_obj.as_json:
        _emit_json(info)
        return
    lim_desc = str(limit) if limit > 0 else "unlimited"
    click.echo(
        f"Updated 24h daily budget for '{bucket.lower()}' to {lim_desc} "
        f"(currently {info['used']} used in last 24h)."
    )


@budget_group.command("reset", help="Clear persisted 429 lockouts and/or recorded 24h call counts.")
@click.option(
    "--bucket",
    default=None,
    type=click.Choice(list(ALL_BUDGET_BUCKETS), case_sensitive=False),
    help="Limit reset to a single bucket (default: all buckets).",
)
@click.option(
    "--lockouts-only",
    is_flag=True,
    default=False,
    help="Only clear persisted server 429 lockouts (keep 24h call history).",
)
@click.pass_obj
def budget_reset_cmd(ctx_obj: CLIContext, bucket: str | None, lockouts_only: bool) -> None:
    with DailyBudgetLedger(ctx_obj.budget_db) as ledger:
        cleared_locks = ledger.clear_lockouts(bucket)
        cleared_calls = 0 if lockouts_only else ledger.reset_usage(bucket)
    payload = {
        "bucket": bucket or "all",
        "cleared_lockouts": cleared_locks,
        "cleared_calls": cleared_calls,
    }
    if ctx_obj.as_json:
        _emit_json(payload)
        return
    scope = f"bucket '{bucket}'" if bucket else "all buckets"
    click.echo(
        f"Cleared {cleared_locks} persisted lockout(s) and {cleared_calls} recorded call(s) for {scope}."
    )


# ---------------------------------------------------------------------------
# Tracks (Liked Songs)
# ---------------------------------------------------------------------------


@cli.group("tracks", help="View and modify Saved Tracks (Liked Songs).")
def tracks_group() -> None:
    pass


@tracks_group.command("list", help="List saved tracks.")
@click.option("--limit", type=int, default=50, show_default=True, help="Max tracks to show (0 for all).")
@click.option("--query", default=None, help="Filter by track, artist, or album substring.")
@click.option("--artist", default=None, shell_complete=_complete_artist_name, help="Filter by artist substring.")
@click.option("--album", default=None, shell_complete=_complete_album_name, help="Filter by album substring.")
@click.option(
    "--sort-by",
    type=click.Choice(["added_at", "name", "artist", "album", "duration", "popularity", "release_date"]),
    default=None,
)
@click.option("--reverse", is_flag=True, default=False)
@click.pass_obj
def tracks_list(
    ctx_obj: CLIContext,
    limit: int,
    query: str | None,
    artist: str | None,
    album: str | None,
    sort_by: str | None,
    reverse: bool,
) -> None:
    lib = ctx_obj.get_library()
    items = lib.tracks.list(
        limit=None if limit <= 0 else limit,
        query=query,
        artist=artist,
        album=album,
        sort_by=sort_by,
        reverse=reverse,
    )
    if ctx_obj.as_json:
        _emit_json([st.to_dict() for st in items])
        return
    rows = [
        (
            st.track.id,
            _truncate(st.track.name, 36),
            _truncate(st.track.artists_display, 28),
            _truncate(st.track.album_name or "", 28),
            format_duration(st.track.duration_ms),
        )
        for st in items
    ]
    _emit_table(
        f"Saved Tracks ({len(items)})",
        ("ID", "Track", "Artists", "Album", "Duration"),
        rows,
    )


@tracks_group.command("add", help="Save one or more tracks (IDs, URIs, or URLs).")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def tracks_add(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    res = ctx_obj.get_library().tracks.add(refs)
    _emit_result(ctx_obj, res)


@tracks_group.command("remove", help="Remove one or more tracks from Liked Songs.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def tracks_remove(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    res = ctx_obj.get_library().tracks.remove(refs)
    _emit_result(ctx_obj, res)


@tracks_group.command("export-csv", help="Export all saved tracks to CSV.")
@click.argument("output_path", type=click.Path(dir_okay=False))
@click.pass_obj
def tracks_export_csv(ctx_obj: CLIContext, output_path: str) -> None:
    out = ctx_obj.get_library().backup.export_tracks_csv(output_path)
    if ctx_obj.as_json:
        _emit_json({"exported_to": str(out)})
    else:
        click.echo(f"Exported saved tracks to {out}")


# ---------------------------------------------------------------------------
# Albums
# ---------------------------------------------------------------------------


@cli.group("albums", help="View and modify Saved Albums.")
def albums_group() -> None:
    pass


@albums_group.command("list", help="List saved albums.")
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--query", default=None)
@click.option("--artist", default=None, shell_complete=_complete_artist_name)
@click.option("--sort-by", type=click.Choice(["added_at", "name", "artist", "release_date", "total_tracks"]), default=None)
@click.option("--reverse", is_flag=True, default=False)
@click.pass_obj
def albums_list(
    ctx_obj: CLIContext,
    limit: int,
    query: str | None,
    artist: str | None,
    sort_by: str | None,
    reverse: bool,
) -> None:
    lib = ctx_obj.get_library()
    items = lib.albums.list(
        limit=None if limit <= 0 else limit,
        query=query,
        artist=artist,
        sort_by=sort_by,
        reverse=reverse,
    )
    if ctx_obj.as_json:
        _emit_json([sa.to_dict() for sa in items])
        return
    rows = [
        (
            sa.album.id,
            _truncate(sa.album.name, 38),
            _truncate(sa.album.artists_display, 28),
            sa.album.release_date or "",
            str(sa.album.total_tracks),
        )
        for sa in items
    ]
    _emit_table(
        f"Saved Albums ({len(items)})",
        ("ID", "Album", "Artists", "Released", "Tracks"),
        rows,
    )


@albums_group.command("tracks", help="List all tracks inside an album.")
@click.argument("album_ref")
@click.option("--limit", type=int, default=0, show_default=True)
@click.pass_obj
def albums_tracks(ctx_obj: CLIContext, album_ref: str, limit: int) -> None:
    items = ctx_obj.get_library().albums.tracks(
        album_ref, limit=None if limit <= 0 else limit
    )
    if ctx_obj.as_json:
        _emit_json([t.to_dict() for t in items])
        return
    rows = [
        (t.id, _truncate(t.name, 40), _truncate(t.artists_display, 28), format_duration(t.duration_ms))
        for t in items
    ]
    _emit_table(f"Album Tracks ({len(items)})", ("ID", "Track", "Artists", "Duration"), rows)


@albums_group.command("add", help="Save one or more albums.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def albums_add(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().albums.add(refs))


@albums_group.command("remove", help="Remove one or more albums.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def albums_remove(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().albums.remove(refs))


# ---------------------------------------------------------------------------
# Artists
# ---------------------------------------------------------------------------


@cli.group("artists", help="View, follow, and unfollow Artists.")
def artists_group() -> None:
    pass


@artists_group.command("list", help="List followed artists.")
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--query", default=None)
@click.option("--genre", default=None)
@click.option("--sort-by", type=click.Choice(["name", "popularity", "followers"]), default=None)
@click.option("--reverse", is_flag=True, default=False)
@click.pass_obj
def artists_list(
    ctx_obj: CLIContext,
    limit: int,
    query: str | None,
    genre: str | None,
    sort_by: str | None,
    reverse: bool,
) -> None:
    lib = ctx_obj.get_library()
    items = lib.artists.list(
        limit=None if limit <= 0 else limit,
        query=query,
        genre=genre,
        sort_by=sort_by,
        reverse=reverse,
    )
    if ctx_obj.as_json:
        _emit_json([a.to_dict() for a in items])
        return
    rows = [
        (
            a.id,
            _truncate(a.name, 34),
            _truncate(", ".join(a.genres[:3]), 36),
            str(a.popularity if a.popularity is not None else "-"),
        )
        for a in items
    ]
    _emit_table(
        f"Followed Artists ({len(items)})",
        ("ID", "Artist", "Genres", "Popularity"),
        rows,
    )


@artists_group.command("follow", help="Follow one or more artists.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def artists_follow(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().artists.follow(refs))


@artists_group.command("unfollow", help="Unfollow one or more artists.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def artists_unfollow(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().artists.unfollow(refs))


# ---------------------------------------------------------------------------
# Shows, Episodes, Audiobooks
# ---------------------------------------------------------------------------


@cli.group("shows", help="View and modify Saved Shows (Podcasts).")
def shows_group() -> None:
    pass


@shows_group.command("list", help="List saved podcast shows.")
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--query", default=None)
@click.pass_obj
def shows_list(ctx_obj: CLIContext, limit: int, query: str | None) -> None:
    items = ctx_obj.get_library().shows.list(
        limit=None if limit <= 0 else limit, query=query
    )
    if ctx_obj.as_json:
        _emit_json([s.to_dict() for s in items])
        return
    rows = [
        (s.show.id, _truncate(s.show.name, 38), _truncate(s.show.publisher, 28), str(s.show.total_episodes))
        for s in items
    ]
    _emit_table(f"Saved Shows ({len(items)})", ("ID", "Show", "Publisher", "Episodes"), rows)


@shows_group.command("add", help="Save one or more shows.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def shows_add(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().shows.add(refs))


@shows_group.command("remove", help="Remove one or more shows.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def shows_remove(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().shows.remove(refs))


@cli.group("episodes", help="View and modify Saved Episodes.")
def episodes_group() -> None:
    pass


@episodes_group.command("list", help="List saved episodes.")
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--query", default=None)
@click.pass_obj
def episodes_list(ctx_obj: CLIContext, limit: int, query: str | None) -> None:
    items = ctx_obj.get_library().episodes.list(
        limit=None if limit <= 0 else limit, query=query
    )
    if ctx_obj.as_json:
        _emit_json([e.to_dict() for e in items])
        return
    rows = [
        (
            e.episode.id,
            _truncate(e.episode.name, 38),
            _truncate(e.episode.show_name or "", 26),
            format_duration(e.episode.duration_ms),
        )
        for e in items
    ]
    _emit_table(f"Saved Episodes ({len(items)})", ("ID", "Episode", "Show", "Duration"), rows)


@episodes_group.command("add", help="Save one or more episodes.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def episodes_add(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().episodes.add(refs))


@episodes_group.command("remove", help="Remove one or more episodes.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def episodes_remove(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().episodes.remove(refs))


@cli.group("audiobooks", help="View and modify Saved Audiobooks.")
def audiobooks_group() -> None:
    pass


@audiobooks_group.command("list", help="List saved audiobooks.")
@click.option("--limit", type=int, default=50, show_default=True)
@click.option("--query", default=None)
@click.pass_obj
def audiobooks_list(ctx_obj: CLIContext, limit: int, query: str | None) -> None:
    items = ctx_obj.get_library().audiobooks.list(
        limit=None if limit <= 0 else limit, query=query
    )
    if ctx_obj.as_json:
        _emit_json([b.to_dict() for b in items])
        return
    rows = [
        (b.id, _truncate(b.name, 38), _truncate(", ".join(b.authors), 28), str(b.total_chapters))
        for b in items
    ]
    _emit_table(f"Saved Audiobooks ({len(items)})", ("ID", "Title", "Authors", "Chapters"), rows)


@audiobooks_group.command("add", help="Save one or more audiobooks.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def audiobooks_add(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().audiobooks.add(refs))


@audiobooks_group.command("remove", help="Remove one or more audiobooks.")
@click.argument("refs", nargs=-1, required=True)
@click.pass_obj
def audiobooks_remove(ctx_obj: CLIContext, refs: tuple[str, ...]) -> None:
    _emit_result(ctx_obj, ctx_obj.get_library().audiobooks.remove(refs))


# ---------------------------------------------------------------------------
# Playlists
# ---------------------------------------------------------------------------


@cli.group("playlists", help="View, create, modify, sort, deduplicate, and merge Playlists.")
def playlists_group() -> None:
    pass


@playlists_group.command("list", help="List all playlists in your library.")
@click.option("--limit", type=int, default=0, show_default=True, help="Max playlists (0 for all).")
@click.option("--owned-only", is_flag=True, default=False)
@click.option("--query", default=None)
@click.option("--sort-by", type=click.Choice(["name", "total_tracks", "owner"]), default=None)
@click.option("--reverse", is_flag=True, default=False)
@click.pass_obj
def playlists_list(
    ctx_obj: CLIContext,
    limit: int,
    owned_only: bool,
    query: str | None,
    sort_by: str | None,
    reverse: bool,
) -> None:
    lib = ctx_obj.get_library()
    items = lib.playlists.list(
        limit=None if limit <= 0 else limit,
        owned_only=owned_only,
        query=query,
        sort_by=sort_by,
        reverse=reverse,
    )
    if ctx_obj.as_json:
        _emit_json([p.to_dict() for p in items])
        return
    rows = [
        (
            p.id,
            _truncate(p.name, 36),
            _truncate(p.owner_name or "", 20),
            str(p.total_tracks),
            "public" if p.public else "private",
        )
        for p in items
    ]
    _emit_table(
        f"Playlists ({len(items)})",
        ("ID", "Name", "Owner", "Tracks", "Visibility"),
        rows,
    )


@playlists_group.command("show", help="Show items inside a playlist (by ID, URI, URL, or exact name).")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option("--limit", type=int, default=100, show_default=True)
@click.pass_obj
def playlists_show(ctx_obj: CLIContext, playlist_ref: str, limit: int) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    items = lib.playlists.items(pl.id, limit=None if limit <= 0 else limit)
    if ctx_obj.as_json:
        _emit_json({"playlist": pl.to_dict(), "items": [i.to_dict() for i in items]})
        return
    rows = []
    for item in items:
        creator = (
            item.track.artists_display
            if item.track
            else (item.episode.show_name or "")
            if item.episode
            else ""
        )
        duration = format_duration(
            item.track.duration_ms
            if item.track
            else item.episode.duration_ms
            if item.episode
            else 0
        )
        rows.append(
            (
                str(item.position),
                item.id,
                _truncate(item.name or "(removed)", 38),
                _truncate(creator, 28),
                duration,
                item.added_at or "",
                item.status_label,
            )
        )
    _emit_table(
        f"Playlist: {pl.name} ({len(items)} shown / {pl.total_tracks} total)",
        ("#", "ID", "Title", "Artist / Show", "Duration", "Added At", "Status"),
        rows,
    )


@playlists_group.command("create", help="Create a new playlist.")
@click.argument("name")
@click.option("--description", default="", help="Playlist description.")
@click.option("--public/--private", default=False, show_default=True)
@click.option("--collaborative", is_flag=True, default=False)
@click.pass_obj
def playlists_create(
    ctx_obj: CLIContext,
    name: str,
    description: str,
    public: bool,
    collaborative: bool,
) -> None:
    pl = ctx_obj.get_library().playlists.create(
        name, description=description, public=public, collaborative=collaborative
    )
    if ctx_obj.as_json:
        _emit_json(pl.to_dict())
    else:
        click.echo(f"Created playlist '{pl.name}' (ID: {pl.id})")


@playlists_group.command("update", help="Update playlist metadata.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option("--name", default=None)
@click.option("--description", default=None)
@click.option("--public/--private", default=None)
@click.pass_obj
def playlists_update(
    ctx_obj: CLIContext,
    playlist_ref: str,
    name: str | None,
    description: str | None,
    public: bool | None,
) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    res = lib.playlists.update_details(
        pl.id, name=name, description=description, public=public
    )
    _emit_result(ctx_obj, res)


@playlists_group.command("add-items", help="Add tracks or episodes to a playlist.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.argument("item_refs", nargs=-1, required=True)
@click.option("--skip-duplicates", is_flag=True, default=False)
@click.option("--position", type=int, default=None)
@click.pass_obj
def playlists_add_items(
    ctx_obj: CLIContext,
    playlist_ref: str,
    item_refs: tuple[str, ...],
    skip_duplicates: bool,
    position: int | None,
) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    res = lib.playlists.add_items(
        pl.id, item_refs, position=position, skip_duplicates=skip_duplicates
    )
    _emit_result(ctx_obj, res)


@playlists_group.command("remove-items", help="Remove tracks or episodes from a playlist.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.argument("item_refs", nargs=-1, required=True)
@click.pass_obj
def playlists_remove_items(
    ctx_obj: CLIContext, playlist_ref: str, item_refs: tuple[str, ...]
) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    res = lib.playlists.remove_items(pl.id, item_refs)
    _emit_result(ctx_obj, res)


@playlists_group.command("deduplicate", help="Remove duplicate tracks from a playlist.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option(
    "--keep",
    type=click.Choice(["first", "last", "oldest", "newest"]),
    default="first",
    show_default=True,
    help="Which duplicate copy to keep ('oldest'/'newest' compare added_at timestamps).",
)
@click.pass_obj
def playlists_deduplicate(ctx_obj: CLIContext, playlist_ref: str, keep: str) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    res = lib.playlists.deduplicate(pl.id, keep=keep)
    _emit_result(ctx_obj, res)


@playlists_group.command("sort", help="Sort a playlist in place.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option(
    "--sort-by",
    type=click.Choice(["name", "artist", "album", "added_at", "duration", "popularity", "release_date"]),
    default="artist",
    show_default=True,
)
@click.option("--reverse", is_flag=True, default=False)
@click.option(
    "--allow-drop-unwritable",
    is_flag=True,
    default=False,
    help="Allow sorting even if local files or purged/null items would be dropped by Spotify's replace API.",
)
@click.pass_obj
def playlists_sort(
    ctx_obj: CLIContext,
    playlist_ref: str,
    sort_by: str,
    reverse: bool,
    allow_drop_unwritable: bool,
) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    res = lib.playlists.sort(
        pl.id,
        sort_by=sort_by,
        reverse=reverse,
        allow_drop_unwritable=allow_drop_unwritable,
    )
    _emit_result(ctx_obj, res)


@playlists_group.command(
    "unavailable",
    help="Audit, remove, or replace unlisted/removed tracks in one or all playlists.",
)
@click.argument(
    "playlist_ref",
    required=False,
    default=None,
    shell_complete=_complete_playlist_ref,
)
@click.option("--owned-only", is_flag=True, default=False, help="Only audit playlists you own.")
@click.option("--include-local", is_flag=True, default=False, help="Include local files in the audit.")
@click.option(
    "--find-replacements",
    is_flag=True,
    default=False,
    help="Search for playable re-uploaded replacements for each unavailable track.",
)
@click.option(
    "--remove",
    is_flag=True,
    default=False,
    help="Remove unavailable tracks from the target playlist (requires PLAYLIST_REF).",
)
@click.option(
    "--replace",
    is_flag=True,
    default=False,
    help="Swap unavailable tracks with playable replacements in place (requires PLAYLIST_REF).",
)
@click.pass_obj
def playlists_unavailable(
    ctx_obj: CLIContext,
    playlist_ref: str | None,
    owned_only: bool,
    include_local: bool,
    find_replacements: bool,
    remove: bool,
    replace: bool,
) -> None:
    if remove and replace:
        raise click.UsageError("Choose either --remove or --replace, not both.")
    if (remove or replace) and not playlist_ref:
        raise click.UsageError("PLAYLIST_REF is required when using --remove or --replace.")

    lib = ctx_obj.get_library()
    resolved_id = (
        lib.playlists.resolve_playlist(playlist_ref).id if playlist_ref else None
    )

    if remove:
        res = lib.playlists.remove_unavailable(
            resolved_id, include_local=include_local
        )
        _emit_result(ctx_obj, res)
        return

    if replace:
        res = lib.playlists.replace_unavailable(resolved_id)
        _emit_result(ctx_obj, res)
        return

    findings = lib.playlists.find_unavailable(
        resolved_id,
        owned_only=owned_only,
        include_local=include_local,
        find_replacements=find_replacements,
    )
    if ctx_obj.as_json:
        _emit_json([f.to_dict() for f in findings])
        return

    columns: list[str] = ["Playlist", "#", "Title", "Artist / Show", "Reason", "Added At"]
    if find_replacements:
        columns.append("Replacement")

    rows: list[list[str]] = []
    for entry in findings:
        item = entry.item
        creator = (
            item.track.artists_display
            if item.track
            else (item.episode.show_name or "")
            if item.episode
            else ""
        )
        row = [
            _truncate(entry.playlist_name, 26),
            str(entry.position),
            _truncate(item.name or "(removed)", 32),
            _truncate(creator, 24),
            entry.reason,
            item.added_at or "",
        ]
        if find_replacements:
            row.append(
                f"{_truncate(entry.replacement.name, 24)} ({entry.replacement.id})"
                if entry.replacement
                else "-"
            )
        rows.append(row)

    _emit_table(f"Unavailable Playlist Items ({len(findings)})", columns, rows)


@playlists_group.command("merge", help="Merge two or more playlists into a target or new playlist.")
@click.argument("source_refs", nargs=-1, required=True, shell_complete=_complete_playlist_ref)
@click.option(
    "--target",
    default=None,
    shell_complete=_complete_playlist_ref,
    help="Existing target playlist ID/URI/name.",
)
@click.option("--new-name", default=None, help="Create a new target playlist with this name.")
@click.option("--keep-duplicates", is_flag=True, default=False)
@click.option(
    "--sort-by-oldest-added",
    is_flag=True,
    default=False,
    help="Order merged tracks chronologically by oldest added_at across source playlists.",
)
@click.pass_obj
def playlists_merge(
    ctx_obj: CLIContext,
    source_refs: tuple[str, ...],
    target: str | None,
    new_name: str | None,
    keep_duplicates: bool,
    sort_by_oldest_added: bool,
) -> None:
    if target and new_name:
        raise click.UsageError("Choose either --target or --new-name, not both.")
    if not target and not new_name:
        raise click.UsageError("Provide either --target PLAYLIST or --new-name NAME.")
    lib = ctx_obj.get_library()
    resolved_sources = [lib.playlists.resolve_playlist(s).id for s in source_refs]
    resolved_target = lib.playlists.resolve_playlist(target).id if target else None
    res = lib.playlists.merge(
        resolved_sources,
        target_ref=resolved_target,
        new_name=new_name,
        deduplicate=not keep_duplicates,
        sort_by_oldest_added=sort_by_oldest_added,
    )
    _emit_result(ctx_obj, res)


@playlists_group.command(
    "upgrade-albums",
    help="Replace each song in a playlist with the instance on the largest matching album.",
)
@click.argument(
    "playlist_ref",
    required=False,
    default=None,
    shell_complete=_complete_playlist_ref,
)
@click.option(
    "--max-diff-ms",
    type=int,
    default=1000,
    show_default=True,
    help="Maximum duration difference (ms) for automatic replacement without prompting.",
)
@click.option(
    "--min-similarity",
    type=float,
    default=0.85,
    show_default=True,
    help="Minimum track name similarity ratio (0.0-1.0).",
)
@click.option(
    "--exclude-compilations/--include-compilations",
    default=True,
    show_default=True,
    help="Exclude Spotify compilation albums (album_type=compilation) as upgrade sources.",
)
@click.option(
    "--search-limit",
    type=int,
    default=10,
    show_default=True,
    help="Number of Spotify search results to inspect per track (paginated in pages of 10).",
)
@click.option(
    "--check-artist-albums/--no-check-artist-albums",
    default=True,
    show_default=True,
    help="Also inspect the primary artist's larger albums directly (cached per artist/album).",
)
@click.option(
    "--allow-different-artists",
    is_flag=True,
    default=False,
    help="Allow candidates with extra/different credited artists (e.g. featured-artist remixes).",
)
@click.option(
    "--ignore-explicit",
    is_flag=True,
    default=False,
    help="Allow swapping explicit tracks for clean/censored versions (and vice versa).",
)
@click.option(
    "--max-current-tracks",
    type=int,
    default=None,
    help="Only scan tracks currently on albums with <= N tracks (e.g. 6 for singles/EPs only).",
)
@click.option(
    "--max-api-calls",
    type=int,
    default=None,
    help="Stop scanning cleanly after N live API calls (pair with --save-review and --resume for multi-day scans).",
)
@click.option(
    "--resume",
    is_flag=True,
    default=False,
    help="Resume an unfinished --save-review scan from where it stopped, appending new findings.",
)
@click.option(
    "--playlist-from-backup",
    is_flag=True,
    default=False,
    help="Read the playlist's track list from local JSON backup (0 API calls) while searching live Spotify.",
)
@click.option(
    "--cache/--no-cache",
    "use_cache",
    default=True,
    show_default=True,
    help="Persist Spotify search/artist/album lookups in a local SQLite cache across runs and days.",
)
@click.option(
    "--cache-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Custom SQLite cache path (default: ~/.cache/spotify-library/upgrade_cache.sqlite).",
)
@click.option(
    "--save-review",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Scan all songs unattended and save automatic + review-needed proposals to a JSON file without prompting.",
)
@click.option(
    "--from-review",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Load a previously saved review JSON file (0 search API calls), review pending items, and apply.",
)
@click.option(
    "--isrc/--no-isrc",
    "use_isrc",
    default=True,
    show_default=True,
    help="Search by track ISRC first for exact studio-master album matches in 1 API call (falls back to title+artist search).",
)
@click.option(
    "--no-prompt",
    is_flag=True,
    default=False,
    help="Never prompt on duration mismatches; only apply <= max-diff-ms matches.",
)
@click.option(
    "--yes",
    "auto_yes",
    is_flag=True,
    default=False,
    help="Automatically accept duration-mismatch candidates without prompting.",
)
@click.option(
    "--decisions/--no-decisions",
    "use_decisions",
    default=True,
    show_default=True,
    help="Use and update persistent upgrade decision memory across playlists (pass --no-decisions to ignore saved choices).",
)
@click.option(
    "--decisions-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Custom path to the persistent upgrade decisions JSON file.",
)
@click.pass_obj
def playlists_upgrade_albums(
    ctx_obj: CLIContext,
    playlist_ref: str | None,
    max_diff_ms: int,
    min_similarity: float,
    exclude_compilations: bool,
    search_limit: int,
    check_artist_albums: bool,
    allow_different_artists: bool,
    ignore_explicit: bool,
    max_current_tracks: int | None,
    max_api_calls: int | None,
    resume: bool,
    playlist_from_backup: bool,
    use_cache: bool,
    cache_file: Path | None,
    save_review: Path | None,
    from_review: Path | None,
    use_isrc: bool,
    no_prompt: bool,
    auto_yes: bool,
    use_decisions: bool,
    decisions_file: Path | None,
) -> None:
    if save_review is not None:
        save_review = save_review.expanduser()
    if from_review is not None:
        from_review = from_review.expanduser()
    if no_prompt and auto_yes:
        raise click.UsageError("Choose either --no-prompt or --yes, not both.")
    if save_review and from_review:
        raise click.UsageError("Choose either --save-review or --from-review, not both.")
    if resume and not save_review:
        raise click.UsageError("--resume requires --save-review FILE.")
    if max_current_tracks is not None and max_current_tracks < 1:
        raise click.UsageError("--max-current-tracks must be >= 1.")
    if max_api_calls is not None and max_api_calls < 1:
        raise click.UsageError("--max-api-calls must be >= 1.")
    if not playlist_ref and not from_review and not (resume and save_review and save_review.exists()):
        raise click.UsageError("Provide PLAYLIST_REF (or pass --from-review FILE).")

    was_injected = ctx_obj.library is not None
    lib = ctx_obj.get_library()

    def _load_playlist_from_backup(
        ref_or_id: str,
    ) -> tuple[str, str, list[PlaylistItem]]:
        backup_lib = SpotifyLibrary.from_backup(ctx_obj.backup_path)
        bpl = backup_lib.playlists.resolve_playlist(ref_or_id)
        items = backup_lib.playlists.items(bpl.id)
        has_items_map = getattr(backup_lib.sp, "_playlist_has_items", None)
        if (
            isinstance(has_items_map, dict) and has_items_map.get(bpl.id) is False
        ) or (not items and bpl.total_tracks > 0):
            raise SpotifyLibraryError(
                f"Backup playlist '{bpl.name}' ({bpl.id}) has no saved track items "
                f"(backup reports {bpl.total_tracks} tracks — was it exported with "
                "--no-playlist-items?)."
            )
        return bpl.id, bpl.name, items

    def _emit_review_preview_table(
        review_props: list[AlbumUpgradeProposal], title: str
    ) -> None:
        if not review_props:
            return
        preview_rows = []
        for idx, prop in enumerate(review_props, start=1):
            orig = prop.current_item.track
            cand = prop.candidate
            orig_ms = orig.duration_ms if orig else 0
            signed_diff = (cand.duration_ms - orig_ms) / 1000.0
            sign = "+" if signed_diff >= 0 else ""
            preview_rows.append(
                (
                    str(idx),
                    f"#{prop.position}",
                    _truncate(orig.name if orig else "", 26),
                    f"{_truncate((orig.album_name or '') if orig else '', 18)} ({prop.current_album_tracks})",
                    f"{_truncate(cand.album_name or '', 18)} ({prop.candidate_album_tracks})",
                    f"{sign}{signed_diff:.1f}s",
                )
            )
        _emit_table(
            title,
            ("#", "Pos", "Track", "Current Album", "Candidate Album", "Diff"),
            preview_rows,
        )

    lookup_cache: UpgradeLookupCache | None = None
    if use_cache and not ctx_obj.offline and (cache_file is not None or not was_injected):
        lookup_cache = UpgradeLookupCache(cache_file)

    review_lock_stack = ExitStack()
    try:
        if save_review is not None:
            review_lock_stack.enter_context(_acquire_review_lock(save_review))
            prior_proposals: list[AlbumUpgradeProposal] = []
            start_after_pos: int | None = None
            prev_total_items: int | None = None
            saved_pl_id: str | None = None
            saved_pl_name: str | None = None

            if resume and save_review.exists():
                saved_pl_id, prior_proposals, prev_meta = lib.playlists.load_upgrade_review(
                    save_review
                )
                saved_pl_name = prev_meta.get("playlist_name")
                if prev_meta.get("scan_complete"):
                    if playlist_ref and saved_pl_id is not None:
                        raw_ref = playlist_ref.strip()
                        matched_fast = raw_ref == saved_pl_id or (
                            bool(saved_pl_name)
                            and raw_ref.lower() == str(saved_pl_name).strip().lower()
                        )
                        if not matched_fast:
                            if playlist_from_backup:
                                check_id, check_name, _ = _load_playlist_from_backup(
                                    playlist_ref
                                )
                            else:
                                check_pl = lib.playlists.resolve_playlist(playlist_ref)
                                check_id, check_name = check_pl.id, check_pl.name
                            if check_id != saved_pl_id:
                                raise click.UsageError(
                                    f"Review file {save_review} is for playlist {saved_pl_id!r}, "
                                    f"not {check_name!r} ({check_id!r})."
                                )
                    if ctx_obj.as_json:
                        _emit_json(
                            {
                                "already_complete": True,
                                "review_file": str(save_review),
                                **prev_meta,
                            }
                        )
                        return
                    click.echo(
                        f"Scan in {save_review} for '{saved_pl_name or saved_pl_id}' is already complete "
                        f"({prev_meta['auto_count']} automatic, {prev_meta['review_count']} to review)."
                    )
                    mode_flag = "--online " if not ctx_obj.offline else ""
                    click.echo(
                        f"Review & apply with: spotify-lib {mode_flag}playlists upgrade-albums --from-review {save_review}"
                    )
                    return
                start_after_pos = prev_meta.get("last_scanned_position")
                prev_total_items = prev_meta.get("total_playlist_items")

            preloaded_items: list[PlaylistItem] | None = None
            target_ref = playlist_ref or saved_pl_id
            assert target_ref is not None
            if playlist_from_backup:
                pl_id, pl_name, preloaded_items = _load_playlist_from_backup(target_ref)
            else:
                pl = lib.playlists.resolve_playlist(target_ref)
                pl_id, pl_name = pl.id, pl.name

            if saved_pl_id is not None and pl_id != saved_pl_id:
                raise click.UsageError(
                    f"Review file {save_review} is for playlist {saved_pl_id!r}, "
                    f"not {pl_name!r} ({pl_id!r})."
                )

            partial: list[AlbumUpgradeProposal] = []
            scan_state: dict[str, Any] = {}
            try:
                new_proposals = lib.playlists.find_album_upgrades(
                    pl_id,
                    max_duration_diff_ms=max_diff_ms,
                    min_name_similarity=min_similarity,
                    exclude_compilations=exclude_compilations,
                    exact_artists=not allow_different_artists,
                    match_explicit=not ignore_explicit,
                    search_limit=search_limit,
                    use_isrc=use_isrc,
                    check_artist_albums=check_artist_albums,
                    max_current_album_tracks=max_current_tracks,
                    start_after_position=start_after_pos,
                    max_api_calls=max_api_calls,
                    items=preloaded_items,
                    lookup_cache=lookup_cache,
                    partial_out=partial,
                    scan_state=scan_state,
                )
            except (RateLimitError, KeyboardInterrupt) as exc:
                last_pos = scan_state.get("last_scanned_position", start_after_pos)
                total_items_cp = scan_state.get("total_playlist_items", prev_total_items)
                made_progress = bool(partial) or (
                    last_pos is not None and last_pos != start_after_pos
                )
                if made_progress:
                    combined = prior_proposals + partial
                    lib.playlists.save_upgrade_review(
                        save_review,
                        pl_id,
                        combined,
                        playlist_name=pl_name,
                        last_scanned_position=last_pos,
                        total_playlist_items=total_items_cp,
                        scan_complete=False,
                    )
                    label = "Rate limit hit" if isinstance(exc, RateLimitError) else "Interrupted"
                    click.echo(
                        f"\n{label} mid-scan — saved checkpoint at position "
                        f"#{last_pos} "
                        f"({len(combined)} total proposal(s)) to {save_review}. "
                        "Re-run with --resume to continue.",
                        err=True,
                    )
                raise
            except Exception as exc:
                last_pos = scan_state.get("last_scanned_position", start_after_pos)
                total_items_cp = scan_state.get("total_playlist_items", prev_total_items)
                made_progress = bool(partial) or (
                    last_pos is not None and last_pos != start_after_pos
                )
                if made_progress:
                    combined = prior_proposals + partial
                    lib.playlists.save_upgrade_review(
                        save_review,
                        pl_id,
                        combined,
                        playlist_name=pl_name,
                        last_scanned_position=last_pos,
                        total_playlist_items=total_items_cp,
                        scan_complete=False,
                    )
                    click.echo(
                        f"\nScan error ({exc}) mid-scan — saved checkpoint at position "
                        f"#{last_pos} ({len(combined)} total proposal(s)) to {save_review}. "
                        "Re-run with --resume to continue.",
                        err=True,
                    )
                raise

            all_proposals = prior_proposals + new_proposals
            scan_complete = bool(scan_state.get("scan_complete", True))
            payload = lib.playlists.save_upgrade_review(
                save_review,
                pl_id,
                all_proposals,
                playlist_name=pl_name,
                last_scanned_position=scan_state.get("last_scanned_position"),
                total_playlist_items=scan_state.get("total_playlist_items"),
                scan_complete=scan_complete,
            )
            if ctx_obj.as_json:
                payload["scan_state"] = scan_state
                if lookup_cache is not None:
                    payload["cache_hits"] = lookup_cache.hits
                    payload["cache_misses"] = lookup_cache.misses
                _emit_json(payload)
                return

            auto_count = payload["auto_count"]
            review_props = [
                AlbumUpgradeProposal.from_dict(r) for r in payload["needs_review"]
            ]
            click.echo("")
            total_items = scan_state.get("total_playlist_items") or 0
            last_pos = scan_state.get("last_scanned_position")
            cache_note = (
                f" | cache hits: {lookup_cache.hits}" if lookup_cache is not None else ""
            )
            skipped_note = (
                f" | skipped (>{max_current_tracks} tracks): {scan_state.get('skipped_by_size', 0)}"
                if max_current_tracks is not None
                else ""
            )
            if scan_complete:
                click.echo(
                    f"Scan complete for '{pl_name}': "
                    f"{auto_count} automatic upgrade(s) ready, "
                    f"{len(review_props)} track(s) need your review."
                )
            else:
                done_count = (last_pos + 1) if isinstance(last_pos, int) and last_pos >= 0 else 0
                pct = (done_count / total_items * 100.0) if total_items else 0.0
                click.echo(
                    f"Scan paused for '{pl_name}' at position {done_count}/{total_items} ({pct:.1f}%): "
                    f"{scan_state.get('stop_reason') or 'stopped early'}."
                )
                click.echo(
                    f"Accumulated so far: {auto_count} automatic upgrade(s), "
                    f"{len(review_props)} track(s) to review."
                )
            click.echo(
                f"Stats this run: scanned {scan_state.get('tracks_scanned_this_run', 0)} track(s), "
                f"API calls: {scan_state.get('api_calls_used', 0)}{cache_note}{skipped_note}"
            )
            if scan_complete:
                _emit_review_preview_table(
                    review_props,
                    f"Saved Review Queue for '{pl_name}' ({len(review_props)})",
                )
            mode_flag = "--online " if not ctx_obj.offline else ""
            click.echo(f"Saved review file to: {save_review}")
            if scan_complete:
                click.echo(
                    f"Review & apply with: spotify-lib {mode_flag}playlists upgrade-albums --from-review {save_review}"
                )
            else:
                click.echo("Resume next batch by re-running the same command with --resume.")
            return

        loaded_proposals: list[AlbumUpgradeProposal] | None = None
        preloaded_items = None
        if from_review is not None:
            saved_pl_id, loaded_proposals, meta = lib.playlists.load_upgrade_review(
                from_review
            )
            if playlist_ref is not None:
                pl = lib.playlists.resolve_playlist(playlist_ref)
                if pl.id != saved_pl_id:
                    raise click.UsageError(
                        f"Review file {from_review} is for playlist {saved_pl_id!r}, "
                        f"not {pl.name!r} ({pl.id!r})."
                    )
                playlist_id = pl.id
                playlist_name = pl.name
            else:
                playlist_id = saved_pl_id
                playlist_name = str(meta.get("playlist_name") or saved_pl_id)
        else:
            assert playlist_ref is not None
            if playlist_from_backup:
                playlist_id, playlist_name, preloaded_items = _load_playlist_from_backup(
                    playlist_ref
                )
            else:
                pl = lib.playlists.resolve_playlist(playlist_ref)
                playlist_id = pl.id
                playlist_name = pl.name

        review_state: dict[str, Any] = {
            "total": 0,
            "index": 0,
            "skip_remaining": False,
            "declined_keys": set(),
        }

        def _prop_key(prop: AlbumUpgradeProposal) -> tuple[int, str]:
            return (prop.position, prop.current_item.uri or prop.current_item.id or "")

        def _dict_prop_key(raw_prop: dict[str, Any]) -> tuple[int, str]:
            track = raw_prop.get("current_track") or {}
            uri = track.get("uri") or track.get("id") or ""
            return (int(raw_prop["position"]), uri)

        def _on_scan_complete(
            auto_props: list[AlbumUpgradeProposal],
            review_props: list[AlbumUpgradeProposal],
        ) -> None:
            review_state["total"] = len(review_props)
            if ctx_obj.as_json:
                return
            prefix = "Loaded review file" if from_review is not None else "Scan complete"
            click.echo("")
            click.echo(
                f"{prefix} for '{playlist_name}': "
                f"{len(auto_props)} automatic upgrade(s) ready, "
                f"{len(review_props)} track(s) to review."
            )
            if (
                from_review is not None
                and exclude_compilations
                and loaded_proposals is not None
            ):
                dropped_comp_count = len(loaded_proposals) - (
                    len(auto_props) + len(review_props)
                )
                if dropped_comp_count > 0:
                    click.echo(
                        f"Excluded {dropped_comp_count} compilation candidate(s) from "
                        f"{from_review.name} (pass --include-compilations to allow compilations)."
                    )
            if review_props and not no_prompt and not auto_yes:
                _emit_review_preview_table(
                    review_props,
                    f"Tracks Queued for Review ({len(review_props)})",
                )

        def _prompt_user(prop: AlbumUpgradeProposal) -> Track | bool | None:
            if review_state["skip_remaining"]:
                return False
            review_state["index"] += 1
            idx = review_state["index"]
            total = review_state["total"]
            orig = prop.current_item.track
            assert orig is not None
            cand = prop.candidate
            signed_diff = (cand.duration_ms - orig.duration_ms) / 1000.0
            sign = "+" if signed_diff >= 0 else ""

            click.echo("")
            click.echo(
                f"[{idx}/{total}] Duration differs at position #{prop.position}: "
                f'"{orig.name}" — {orig.artists_display}'
            )
            click.echo(
                f"  Current:   {orig.album_name or '(unknown)'} "
                f"({prop.current_album_tracks} tracks) | "
                f"{format_duration(orig.duration_ms)} ({orig.duration_ms / 1000:.1f}s)"
            )

            if prop.exact_duration_alternative is not None:
                alt = prop.exact_duration_alternative
                alt_diff = (alt.duration_ms - orig.duration_ms) / 1000.0
                alt_sign = "+" if alt_diff >= 0 else ""
                click.echo(
                    f"  [1] Largest: {cand.name} :: {cand.album_name or '(unknown)'} "
                    f"({prop.candidate_album_tracks} tracks) | "
                    f"{format_duration(cand.duration_ms)} ({cand.duration_ms / 1000:.1f}s) "
                    f"[{sign}{signed_diff:.1f}s, match {prop.name_similarity * 100:.0f}%]"
                )
                click.echo(
                    f"  [2] Exact:   {alt.name} :: {alt.album_name or '(unknown)'} "
                    f"({prop.exact_duration_alternative_tracks} tracks) | "
                    f"{format_duration(alt.duration_ms)} ({alt.duration_ms / 1000:.1f}s) "
                    f"[{alt_sign}{alt_diff:.1f}s]"
                )
                click.echo("  [s] Skip     (keep current track)")
                click.echo("  [q] Defer remaining review prompts to later")
                choice = click.prompt(
                    "Choose replacement",
                    type=click.Choice(["1", "2", "s", "q"], case_sensitive=False),
                    default="2",
                ).lower()
                if choice == "q":
                    review_state["skip_remaining"] = True
                    return DEFER_UPGRADE_REVIEW
                if choice == "1":
                    return cand
                if choice == "2":
                    return alt
                review_state["declined_keys"].add(_prop_key(prop))
                return False

            click.echo(
                f"  Candidate: {cand.name} :: {cand.album_name or '(unknown)'} "
                f"({prop.candidate_album_tracks} tracks) | "
                f"{format_duration(cand.duration_ms)} ({cand.duration_ms / 1000:.1f}s) "
                f"[{sign}{signed_diff:.1f}s, match {prop.name_similarity * 100:.0f}%]"
            )
            choice = click.prompt(
                "Replace with this larger-album version? [y/n/q=defer remaining]",
                type=click.Choice(["y", "n", "q"], case_sensitive=False),
                default="n",
            ).lower()
            if choice == "q":
                review_state["skip_remaining"] = True
                return DEFER_UPGRADE_REVIEW
            if choice == "y":
                return True
            review_state["declined_keys"].add(_prop_key(prop))
            return False

        interactive_cb = (
            None if (no_prompt or auto_yes or ctx_obj.as_json) else _prompt_user
        )
        decision_store: UpgradeDecisionStore | None = None
        if use_decisions and (decisions_file is not None or ctx_obj._owns_library):
            decision_store = UpgradeDecisionStore(decisions_file)

        completed_props: list[AlbumUpgradeProposal] = []
        recalled_skipped_props: list[AlbumUpgradeProposal] = []
        prune_info: dict[str, Any] | None = None
        try:
            res = lib.playlists.upgrade_to_largest_albums(
                playlist_id,
                max_duration_diff_ms=max_diff_ms,
                min_name_similarity=min_similarity,
                exclude_compilations=exclude_compilations,
                exact_artists=not allow_different_artists,
                match_explicit=not ignore_explicit,
                search_limit=search_limit,
                use_isrc=use_isrc,
                check_artist_albums=check_artist_albums,
                max_current_album_tracks=max_current_tracks,
                max_api_calls=max_api_calls,
                items=preloaded_items,
                lookup_cache=lookup_cache,
                proposals=loaded_proposals,
                on_scan_complete=_on_scan_complete,
                confirm_callback=interactive_cb,
                auto_approve_duration_mismatch=auto_yes,
                completed_out=completed_props,
                recalled_skipped_out=recalled_skipped_props,
                decision_store=decision_store,
                use_decisions=use_decisions,
                record_decisions=use_decisions,
                source_playlist_name=playlist_name,
            )
        except (RateLimitError, KeyboardInterrupt, Exception) as exc:
            if from_review is not None and not ctx_obj.dry_run:
                partial_keys = (
                    {_prop_key(p) for p in completed_props}
                    | {_prop_key(p) for p in recalled_skipped_props}
                    | review_state["declined_keys"]
                )
                if partial_keys:
                    prune_info = lib.playlists.prune_upgrade_review(
                        from_review, partial_keys
                    )
                    if isinstance(exc, RateLimitError):
                        label = f"Rate limit hit during apply ({exc})"
                    elif isinstance(exc, (KeyboardInterrupt, click.Abort)):
                        label = "Interrupted during apply"
                    else:
                        label = f"Error during apply ({exc})"
                    skipped_count = len(review_state["declined_keys"]) + len(
                        recalled_skipped_props
                    )
                    click.echo(
                        f"\n{label} — pruned {prune_info['removed']} resolved "
                        f"item(s) ({len(completed_props)} completed, "
                        f"{skipped_count} skipped) from {from_review}.",
                        err=True,
                    )
            raise

        if from_review is not None and not res.dry_run:
            resolved_keys = {_prop_key(p) for p in completed_props} | review_state[
                "declined_keys"
            ]
            for recalled_skip in res.details.get("recalled_skipped") or []:
                resolved_keys.add(_dict_prop_key(recalled_skip))
            for stale_entry in res.details.get("skipped_stale") or []:
                resolved_keys.add(_dict_prop_key(stale_entry))
            for fc in res.details.get("filtered_compilations") or []:
                resolved_keys.add(_dict_prop_key(fc))
            if resolved_keys:
                prune_info = lib.playlists.prune_upgrade_review(
                    from_review, resolved_keys
                )
                res.details["review_file_pruned"] = prune_info
    finally:
        review_lock_stack.close()
        if lookup_cache is not None:
            lookup_cache.close()

    if ctx_obj.as_json:
        _emit_json(res.to_dict())
        return

    upgraded = res.details.get("upgraded") or []
    if upgraded:
        rows = [
            (
                str(r["position"]),
                _truncate(r["old_name"], 28),
                f"{_truncate(r['old_album'] or '', 22)} ({r['old_album_tracks']})",
                f"{_truncate(r['new_album'] or '', 22)} ({r['new_album_tracks']})",
                f"{r['duration_diff_ms'] / 1000:.1f}s",
                "recalled"
                if r.get("recalled")
                else ("auto" if r["auto_matched"] else "confirmed"),
            )
            for r in upgraded
        ]
        title_prefix = "[DRY RUN] " if res.dry_run else ""
        _emit_table(
            f"{title_prefix}Album Upgrades for '{playlist_name}' ({len(upgraded)})",
            ("#", "Track", "Old Album (tracks)", "New Album (tracks)", "Diff", "Mode"),
            rows,
        )

    _emit_result(ctx_obj, res)
    recalled_app = int(res.details.get("recalled_approved_count") or 0)
    recalled_skp = int(res.details.get("recalled_skipped_count") or 0)
    if recalled_app or recalled_skp:
        click.echo(
            f"Decision memory: recalled {recalled_app} approval(s) and "
            f"{recalled_skp} skip(s) (pass --no-decisions to ignore saved choices)."
        )
    if prune_info is not None:
        cp_note = ""
        if prune_info.get("last_scanned_position") is not None:
            tot = prune_info.get("total_playlist_items")
            tot_part = f"/{tot}" if tot else ""
            cp_note = f" (scan checkpoint preserved at #{prune_info['last_scanned_position']}{tot_part})"
        click.echo(
            f"Updated {from_review}: pruned {prune_info['removed']} resolved item(s), "
            f"{prune_info['remaining_auto']} auto and {prune_info['remaining_review']} review "
            f"remaining{cp_note}."
        )
    needs_conf = res.details.get("needs_confirmation") or []
    if needs_conf:
        click.echo(
            f"Skipped {len(needs_conf)} duration-mismatch candidate(s) (run without --no-prompt to choose interactively)."
        )


@playlists_group.command(
    "sync-upgrades",
    help=(
        "Propagate album upgrades to a playlist with 0 search API calls using saved "
        "decision memory and/or an already-upgraded reference playlist (e.g. --from 'MASTER 1')."
    ),
)
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option(
    "--from",
    "reference_playlist",
    default=None,
    shell_complete=_complete_playlist_ref,
    help="Optional reference playlist (e.g. 'MASTER 1') whose upgraded tracks will also be matched.",
)
@click.option(
    "--decisions/--no-decisions",
    "use_decisions",
    default=True,
    show_default=True,
    help="Use and update persistent upgrade decision memory across playlists.",
)
@click.option(
    "--decisions-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Custom path to the persistent upgrade decisions JSON file.",
)
@click.option(
    "--exclude-compilations/--include-compilations",
    default=True,
    show_default=True,
    help="Ignore Spotify compilation albums when syncing upgrades.",
)
@click.option(
    "--max-diff-ms",
    type=int,
    default=1000,
    show_default=True,
    help="Auto-upgrade --from matches whose duration differs by at most this many ms.",
)
@click.option(
    "--min-similarity",
    type=float,
    default=0.85,
    show_default=True,
    help="Minimum track title similarity (0.0-1.0) for --from reference matching.",
)
@click.option(
    "--allow-different-artists",
    is_flag=True,
    default=False,
    help="Allow --from matches when artist lists overlap rather than match identically.",
)
@click.option(
    "--ignore-explicit",
    is_flag=True,
    default=False,
    help="Allow matching clean <-> explicit tracks when syncing from --from.",
)
@click.option(
    "--no-prompt",
    is_flag=True,
    default=False,
    help="Never prompt on duration mismatches from --from; only apply exact matches and recalled decisions.",
)
@click.option(
    "--yes",
    "auto_yes",
    is_flag=True,
    default=False,
    help="Automatically accept duration-mismatch matches from --from without prompting.",
)
@click.pass_obj
def playlists_sync_upgrades(
    ctx_obj: CLIContext,
    playlist_ref: str,
    reference_playlist: str | None,
    use_decisions: bool,
    decisions_file: Path | None,
    exclude_compilations: bool,
    max_diff_ms: int,
    min_similarity: float,
    allow_different_artists: bool,
    ignore_explicit: bool,
    no_prompt: bool,
    auto_yes: bool,
) -> None:
    if no_prompt and auto_yes:
        raise click.UsageError("Choose either --no-prompt or --yes, not both.")
    if not use_decisions and not reference_playlist:
        raise click.UsageError(
            "Provide --from REFERENCE_PLAYLIST or leave --decisions enabled."
        )

    lib = ctx_obj.get_library()
    decision_store: UpgradeDecisionStore | None = None
    if use_decisions and (decisions_file is not None or ctx_obj._owns_library):
        decision_store = UpgradeDecisionStore(decisions_file)

    review_state: dict[str, Any] = {"total": 0, "index": 0}

    def _on_sync_scan(
        auto_props: list[AlbumUpgradeProposal],
        review_props: list[AlbumUpgradeProposal],
    ) -> None:
        review_state["total"] = len(review_props)
        if ctx_obj.as_json:
            return
        click.echo(
            f"Sync matches found: {len(auto_props)} automatic, "
            f"{len(review_props)} needing duration confirmation."
        )

    def _prompt_sync(prop: AlbumUpgradeProposal) -> Any:
        review_state["index"] += 1
        orig = prop.current_item.track
        assert orig is not None
        cand = prop.candidate
        signed_diff = (cand.duration_ms - orig.duration_ms) / 1000.0
        sign = "+" if signed_diff >= 0 else ""
        click.echo("")
        click.echo(
            f"[{review_state['index']}/{review_state['total']}] Position #{prop.position}: "
            f'"{orig.name}" — {orig.artists_display}'
        )
        click.echo(
            f"  Current:   {orig.album_name or '(unknown)'} ({prop.current_album_tracks} tracks) | "
            f"{format_duration(orig.duration_ms)}"
        )
        click.echo(
            f"  Reference: {cand.name} :: {cand.album_name or '(unknown)'} "
            f"({prop.candidate_album_tracks} tracks) | "
            f"{format_duration(cand.duration_ms)} [{sign}{signed_diff:.1f}s]"
        )
        choice = click.prompt(
            "Replace with reference playlist version? [y/n/q=defer remaining]",
            type=click.Choice(["y", "n", "q"], case_sensitive=False),
            default="n",
        ).lower()
        if choice == "q":
            return DEFER_UPGRADE_REVIEW
        return True if choice == "y" else False

    interactive_cb = (
        None if (no_prompt or auto_yes or ctx_obj.as_json) else _prompt_sync
    )
    res = lib.playlists.sync_upgrades(
        playlist_ref,
        reference_playlist_ref=reference_playlist,
        decision_store=decision_store,
        use_decisions=use_decisions,
        record_decisions=use_decisions,
        exclude_compilations=exclude_compilations,
        max_duration_diff_ms=max_diff_ms,
        min_name_similarity=min_similarity,
        exact_artists=not allow_different_artists,
        match_explicit=not ignore_explicit,
        on_scan_complete=_on_sync_scan,
        confirm_callback=interactive_cb,
        auto_approve_duration_mismatch=auto_yes,
    )

    if ctx_obj.as_json:
        _emit_json(res.to_dict())
        return

    upgraded = res.details.get("upgraded") or []
    if upgraded:
        rows = [
            (
                str(r["position"]),
                _truncate(r["old_name"], 28),
                f"{_truncate(r['old_album'] or '', 22)} ({r['old_album_tracks']})",
                f"{_truncate(r['new_album'] or '', 22)} ({r['new_album_tracks']})",
                f"{r['duration_diff_ms'] / 1000:.1f}s",
                "decision" if r.get("recalled") else "reference",
            )
            for r in upgraded
        ]
        title_prefix = "[DRY RUN] " if res.dry_run else ""
        _emit_table(
            f"{title_prefix}Synced Album Upgrades ({len(upgraded)})",
            ("#", "Track", "Old Album (tracks)", "New Album (tracks)", "Diff", "Source"),
            rows,
        )
    click.echo(
        f"Matched {res.details.get('from_decisions_count', 0)} from decision memory"
        + (
            f" and {res.details.get('from_reference_count', 0)} from '{res.details['reference_playlist_name']}'"
            if res.details.get("reference_playlist_name")
            else ""
        )
        + "."
    )
    _emit_result(ctx_obj, res)


@playlists_group.command(
    "seed-upgrade-decisions",
    help=(
        "Recover already-completed upgrade selections by diffing a pre-upgrade backup "
        "(e.g. backups/library_copy.json) against your current backup and saving them to decision memory."
    ),
)
@click.option(
    "--before",
    "before_backup",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Pre-upgrade backup JSON file (e.g. backups/library_copy.json).",
)
@click.option(
    "--after",
    "after_backup",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Post-upgrade backup JSON file (defaults to your current active backup / --backup).",
)
@click.option(
    "--playlist",
    "playlist_ref",
    default=None,
    shell_complete=_complete_playlist_ref,
    help="Optional single playlist name or ID to diff (e.g. 'MASTER 1'). Defaults to all shared playlists.",
)
@click.option(
    "--decisions-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Custom path to the persistent upgrade decisions JSON file.",
)
@click.pass_obj
def playlists_seed_upgrade_decisions(
    ctx_obj: CLIContext,
    before_backup: Path,
    after_backup: Path | None,
    playlist_ref: str | None,
    decisions_file: Path | None,
) -> None:
    lib = ctx_obj.get_library()
    res = lib.playlists.seed_upgrade_decisions(
        before_backup,
        after_backup_path=after_backup,
        playlist_ref=playlist_ref,
        decisions_path=decisions_file,
    )
    if ctx_obj.as_json:
        _emit_json(res.to_dict())
        return

    d = res.details
    prefix = "[DRY RUN] " if res.dry_run else ""
    swaps = d.get("sample_swaps") or []
    if swaps:
        rows = [
            (
                _truncate(s["playlist"], 20),
                _truncate(s["old_name"], 26),
                _truncate(s["old_album"] or "-", 20),
                _truncate(s["new_album"] or ("(stub)" if s["is_stub"] else "-"), 20),
            )
            for s in swaps
        ]
        _emit_table(
            f"{prefix}Recovered Upgrade Swaps (showing {len(swaps)} of {d['swaps_recovered']})",
            ("Playlist", "Track", "Old Album", "New Album"),
            rows,
        )
    click.echo(
        f"{prefix}Inspected {d['playlists_inspected']} playlist(s): recovered "
        f"{d['swaps_recovered']} swap(s), "
        f"{'would record' if res.dry_run else 'saved'} {d['decisions_added_or_updated']} "
        f"decision(s) to {d['decisions_file']}."
    )
    if d.get("stub_metadata_count"):
        click.echo(
            f"  Note: {d['stub_metadata_count']} recovered track(s) currently have offline stub metadata "
            "(re-run this command after `spotify-lib --online backup refresh-playlist` to fill in full album metadata)."
        )


@playlists_group.command(
    "upgrade-decisions",
    help="Inspect or clear the persistent album-upgrade decision memory.",
)
@click.option(
    "--decisions-file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Custom path to the persistent upgrade decisions JSON file.",
)
@click.option(
    "--limit",
    type=int,
    default=20,
    show_default=True,
    help="Maximum saved approvals to preview in the table.",
)
@click.option(
    "--clear",
    "do_clear",
    is_flag=True,
    default=False,
    help="Clear all saved upgrade approvals and declines.",
)
@click.option("--yes", is_flag=True, default=False, help="Skip confirmation prompt when using --clear.")
@click.pass_obj
def playlists_upgrade_decisions(
    ctx_obj: CLIContext,
    decisions_file: Path | None,
    limit: int,
    do_clear: bool,
    yes: bool,
) -> None:
    store = UpgradeDecisionStore(decisions_file)
    if do_clear:
        if ctx_obj.dry_run:
            summary = store.summary()
            if ctx_obj.as_json:
                _emit_json({"dry_run": True, "would_clear": summary})
            else:
                click.echo(
                    f"[DRY RUN] Would clear {summary['approvals']} approval(s) and "
                    f"{summary['declined_pairs']} declined pair(s) from {summary['path']}."
                )
            return
        if not yes and not ctx_obj.as_json:
            if not click.confirm(
                f"Clear all saved upgrade decisions in {store.path}?", default=False
            ):
                click.echo("Aborted.")
                return
        prev = store.clear()
        if ctx_obj.as_json:
            _emit_json({"cleared": prev})
        else:
            click.echo(
                f"Cleared {prev['approvals']} approval(s) and "
                f"{prev['declined_pairs']} declined pair(s) from {store.path}."
            )
        return

    summary = store.summary()
    approvals = store.iter_approvals()
    if ctx_obj.as_json:
        _emit_json({**summary, "sample_approvals": approvals[: max(0, limit)]})
        return

    click.echo(
        f"Upgrade decisions ({summary['path']}): "
        f"{summary['approvals']} approval(s), "
        f"{summary['declined_pairs']} declined candidate pair(s) across "
        f"{summary['declined_tracks']} track(s)."
    )
    if approvals and limit > 0:
        rows = []
        for entry in approvals[:limit]:
            old_t = entry.get("old_track") or {}
            new_t = entry.get("chosen_track") or {}
            rows.append(
                (
                    _truncate(str(old_t.get("name") or entry["old_uri"]), 26),
                    _truncate(str(old_t.get("album_name") or "-"), 20),
                    _truncate(str(new_t.get("album_name") or entry["chosen_uri"]), 20),
                    str(entry.get("source") or "-"),
                    _truncate(str(entry.get("source_playlist") or "-"), 18),
                )
            )
        _emit_table(
            f"Saved Upgrade Approvals (showing {len(rows)} of {len(approvals)})",
            ("Track", "Old Album", "Chosen Album", "Source", "Playlist"),
            rows,
        )


@playlists_group.command("follow", help="Follow an existing playlist by ID, URI, or URL.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option("--public/--private", default=True, show_default=True)
@click.pass_obj
def playlists_follow(ctx_obj: CLIContext, playlist_ref: str, public: bool) -> None:
    res = ctx_obj.get_library().playlists.follow(playlist_ref, public=public)
    _emit_result(ctx_obj, res)


@playlists_group.command("unfollow", help="Unfollow (or delete, if owned) a playlist.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.pass_obj
def playlists_unfollow(ctx_obj: CLIContext, playlist_ref: str) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    res = lib.playlists.unfollow(pl.id)
    _emit_result(ctx_obj, res)


@playlists_group.command("copy-liked", help="Copy (filtered) Liked Songs into a playlist.")
@click.option(
    "--target",
    default=None,
    shell_complete=_complete_playlist_ref,
    help="Existing target playlist ID/URI/name.",
)
@click.option("--new-name", default=None, help="Create a new target playlist with this name.")
@click.option("--query", default=None)
@click.option("--artist", default=None, shell_complete=_complete_artist_name)
@click.option("--album", default=None, shell_complete=_complete_album_name)
@click.option("--limit", type=int, default=0, show_default=True)
@click.option("--public/--private", default=False, show_default=True)
@click.pass_obj
def playlists_copy_liked(
    ctx_obj: CLIContext,
    target: str | None,
    new_name: str | None,
    query: str | None,
    artist: str | None,
    album: str | None,
    limit: int,
    public: bool,
) -> None:
    if target and new_name:
        raise click.UsageError("Choose either --target or --new-name, not both.")
    if not target and not new_name:
        raise click.UsageError("Provide either --target PLAYLIST or --new-name NAME.")
    lib = ctx_obj.get_library()
    resolved_target = lib.playlists.resolve_playlist(target).id if target else None
    res = lib.playlists.copy_saved_tracks(
        target_ref=resolved_target,
        new_name=new_name,
        query=query,
        artist=artist,
        album=album,
        limit=None if limit <= 0 else limit,
        public=public,
    )
    _emit_result(ctx_obj, res)


@playlists_group.command("export-csv", help="Export all items in a playlist to CSV.")
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.argument("output_path", type=click.Path(dir_okay=False))
@click.pass_obj
def playlists_export_csv(
    ctx_obj: CLIContext, playlist_ref: str, output_path: str
) -> None:
    lib = ctx_obj.get_library()
    pl = lib.playlists.resolve_playlist(playlist_ref)
    out = lib.backup.export_playlist_csv(pl.id, output_path)
    if ctx_obj.as_json:
        _emit_json({"exported_to": str(out)})
    else:
        click.echo(f"Exported playlist '{pl.name}' to {out}")


@playlists_group.command(
    "diff",
    help="Show a table of items in PLAYLIST1 that are NOT in PLAYLIST2 (set difference: playlist1 - playlist2).",
)
@click.argument("playlist1", shell_complete=_complete_playlist_ref)
@click.argument("playlist2", shell_complete=_complete_playlist_ref)
@click.option(
    "--match-by",
    type=click.Choice(["uri", "isrc", "name"], case_sensitive=False),
    default="uri",
    show_default=True,
    help="How to match identical items across the two playlists.",
)
@click.option(
    "--limit",
    type=int,
    default=100,
    show_default=True,
    help="Max diff rows to display (0 for all).",
)
@click.pass_obj
def playlists_diff(
    ctx_obj: CLIContext,
    playlist1: str,
    playlist2: str,
    match_by: str,
    limit: int,
) -> None:
    lib = ctx_obj.get_library()
    diff = lib.playlists.diff(playlist1, playlist2, match_by=match_by)
    pl1 = diff["playlist1"]
    pl2 = diff["playlist2"]
    all_only = diff["only_in_playlist1"]
    shown = all_only if limit <= 0 else all_only[:limit]

    if ctx_obj.as_json:
        _emit_json(
            {
                "playlist1": pl1.to_dict(),
                "playlist2": pl2.to_dict(),
                "match_by": diff["match_by"],
                "playlist1_total": diff["playlist1_total"],
                "playlist2_total": diff["playlist2_total"],
                "playlist1_unique": diff["playlist1_unique"],
                "playlist2_unique": diff["playlist2_unique"],
                "in_both_count": diff["in_both_count"],
                "only_in_playlist1_count": len(all_only),
                "items": [i.to_dict() for i in shown],
            }
        )
        return

    rows = []
    for item in shown:
        creator = (
            item.track.artists_display
            if item.track
            else (item.episode.show_name or "")
            if item.episode
            else ""
        )
        duration = format_duration(
            item.track.duration_ms
            if item.track
            else item.episode.duration_ms
            if item.episode
            else 0
        )
        rows.append(
            (
                str(item.position),
                item.id,
                _truncate(item.name or "(removed)", 38),
                _truncate(creator, 28),
                duration,
                item.added_at or "",
                item.status_label,
            )
        )
    _emit_table(
        f"Playlist Diff: '{pl1.name}' - '{pl2.name}' "
        f"({len(shown)} shown / {len(all_only)} only in '{pl1.name}', "
        f"{diff['in_both_count']} in both, match={diff['match_by']})",
        ("#", "ID", "Title", "Artist / Show", "Duration", "Added At", "Status"),
        rows,
    )


@playlists_group.command(
    "push",
    help="Upload a single playlist from your local JSON backup to Spotify online (pre-checks 24h budget).",
)
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option(
    "--backup",
    "source_backup",
    type=click.Path(exists=True),
    default=None,
    help="Specific backup JSON file or directory (defaults to latest backup).",
)
@click.option(
    "--create-new",
    is_flag=True,
    default=False,
    help="Always create a brand-new Spotify playlist even if this playlist already has a live ID.",
)
@click.option(
    "--replace-existing",
    is_flag=True,
    default=False,
    help="Overwrite an existing live Spotify playlist's metadata and tracks with the backup copy.",
)
@click.option("--name", default=None, help="Optional override for the playlist name on Spotify.")
@click.option("--description", default=None, help="Optional override for the playlist description.")
@click.option(
    "--public/--private",
    default=None,
    help="Optional visibility override (defaults to the backup playlist's visibility).",
)
@click.pass_obj
def playlists_push(
    ctx_obj: CLIContext,
    playlist_ref: str,
    source_backup: str | None,
    create_new: bool,
    replace_existing: bool,
    name: str | None,
    description: str | None,
    public: bool | None,
) -> None:
    lib = ctx_obj.get_library()
    res = lib.playlists.push_from_backup(
        playlist_ref,
        backup_path=source_backup or ctx_obj.backup_path,
        create_new=create_new,
        replace_existing=replace_existing,
        name=name,
        description=description,
        public=public,
    )
    if ctx_obj.as_json:
        _emit_json(res.to_dict())
        return
    d = res.details
    prefix = "[DRY RUN] " if res.dry_run else ""
    calls_desc = ", ".join(f"{k}={v}" for k, v in (d.get("planned_api_calls") or {}).items())
    verb = "Would upload" if res.dry_run else "Uploaded"
    click.echo(
        f"{prefix}{verb} '{d['playlist_name']}' ({d['mode']} -> ID: {d['target_playlist_id']}): "
        f"{d['valid_items']} item(s) across {res.batches} batch(es) "
        f"(API calls: {d['total_planned_api_calls']} [{calls_desc}])."
    )
    if d.get("skipped_local") or d.get("skipped_unavailable"):
        click.echo(
            f"  Skipped {d.get('skipped_local', 0)} local and "
            f"{d.get('skipped_unavailable', 0)} unavailable/purged item(s)."
        )
    if d.get("backup_updated"):
        click.echo(
            f"  Updated local backup {d['backup_path']}: "
            f"{d['source_playlist_id']} -> {d['target_playlist_id']}."
        )


@playlists_group.command(
    "split",
    help=(
        "Divide a playlist into sub-playlists by artist, genre, subgenre, mood, "
        "decade, year, age, added date, popularity, duration, explicit, album type, "
        "or custom JSON rules (runs offline on your backup by default)."
    ),
)
@click.argument("playlist_ref", required=False, shell_complete=_complete_playlist_ref)
@click.option(
    "--by",
    type=click.Choice(list(SPLIT_MODES), case_sensitive=False),
    default="genre",
    show_default=True,
    help="Category to split tracks by.",
)
@click.option(
    "--min-tracks",
    type=int,
    default=1,
    show_default=True,
    help="Minimum tracks required for a category to get its own playlist.",
)
@click.option(
    "--max-playlists",
    type=int,
    default=None,
    help="Keep at most the top N largest categories (remaining go to --other-bucket if set).",
)
@click.option(
    "--other-bucket",
    default=None,
    help="Optional catch-all category name for buckets below --min-tracks or beyond --max-playlists (e.g. 'Other').",
)
@click.option(
    "--only",
    "only_raw",
    default=None,
    help="Comma-separated category names to include (case-insensitive, e.g. 'Drum & Bass,Rock').",
)
@click.option(
    "--exclude",
    "exclude_raw",
    default=None,
    help="Comma-separated category names to skip (case-insensitive, e.g. 'Unknown').",
)
@click.option(
    "--include-unknown/--exclude-unknown",
    default=True,
    show_default=True,
    help="Include or skip tracks whose category could not be determined.",
)
@click.option(
    "--all-artists",
    is_flag=True,
    default=False,
    help="With --by artist, include tracks under every featured artist (not just primary artist).",
)
@click.option(
    "--multi-assign/--primary-only",
    default=False,
    show_default=True,
    help="Allow a track to appear in every matching bucket instead of only its primary match.",
)
@click.option(
    "--name-template",
    default="{source} - {category}",
    show_default=True,
    help="Output playlist naming template (placeholders: {source}, {category}, {by}).",
)
@click.option(
    "--existing",
    "existing_policy",
    type=click.Choice(list(EXISTING_POLICIES), case_sensitive=False),
    default="skip",
    show_default=True,
    help="Behavior when an owned playlist with the target name already exists.",
)
@click.option(
    "--sort-by",
    type=click.Choice(
        ["name", "artist", "album", "added_at", "duration", "popularity", "release_date"]
    ),
    default=None,
    help="Optional sort order inside each generated sub-playlist.",
)
@click.option("--reverse", is_flag=True, default=False, help="Reverse track order inside each sub-playlist.")
@click.option("--public/--private", default=False, show_default=True, help="Visibility for newly created sub-playlists.")
@click.option(
    "--rules",
    "rules_path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Custom JSON rules file (implies --by rules when provided).",
)
@click.option(
    "--write-sample-rules",
    type=click.Path(path_type=Path),
    default=None,
    help="Write a starter custom rules JSON template to PATH and exit.",
)
@click.option(
    "--metadata-csv",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Optional CSV with genres/moods/audio features (e.g. Exportify CSV with Energy, Valence, Danceability, Tempo).",
)
@click.option(
    "--fetch-artist-genres/--no-fetch-artist-genres",
    default=False,
    show_default=True,
    help="When --online, fetch missing artist genres via GET /artists/{id} and save them to the SQLite cache.",
)
@click.option(
    "--max-api-calls",
    type=int,
    default=None,
    help="Max artist-genre API calls to spend when --fetch-artist-genres is enabled.",
)
@click.option(
    "--cache/--no-cache",
    "use_cache",
    default=True,
    show_default=True,
    help="Read/write artist genres in the persistent SQLite lookup cache (works offline too).",
)
@click.option(
    "--cache-db",
    type=click.Path(path_type=Path),
    default=None,
    help="Custom path to the SQLite lookup cache file.",
)
@click.option(
    "--preserve-timestamps/--no-preserve-timestamps",
    default=True,
    show_default=True,
    help="Preserve original Date Added timestamps from the source playlist in offline backups.",
)
@click.option(
    "--reference-year",
    type=int,
    default=None,
    help="Reference year for --by age buckets (defaults to current UTC year).",
)
@click.pass_obj
def playlists_split(
    ctx_obj: CLIContext,
    playlist_ref: str | None,
    by: str,
    min_tracks: int,
    max_playlists: int | None,
    other_bucket: str | None,
    only_raw: str | None,
    exclude_raw: str | None,
    include_unknown: bool,
    all_artists: bool,
    multi_assign: bool,
    name_template: str,
    existing_policy: str,
    sort_by: str | None,
    reverse: bool,
    public: bool,
    rules_path: Path | None,
    write_sample_rules: Path | None,
    metadata_csv: Path | None,
    fetch_artist_genres: bool,
    max_api_calls: int | None,
    use_cache: bool,
    cache_db: Path | None,
    preserve_timestamps: bool,
    reference_year: int | None,
) -> None:
    if write_sample_rules is not None:
        target = write_sample_rules.expanduser()
        atomic_write_text(
            target, json.dumps(sample_rules_template(), indent=2, ensure_ascii=False) + "\n"
        )
        if ctx_obj.as_json:
            _emit_json({"sample_rules_path": str(target)})
        else:
            click.echo(f"Wrote starter split rules template to {target}")
        return

    if not playlist_ref:
        raise click.UsageError("Provide PLAYLIST_REF (or use --write-sample-rules PATH).")

    effective_by = "rules" if rules_path is not None else by.lower()
    only_list = [s.strip() for s in only_raw.split(",") if s.strip()] if only_raw else None
    exclude_list = (
        [s.strip() for s in exclude_raw.split(",") if s.strip()] if exclude_raw else None
    )

    lib = ctx_obj.get_library()
    lookup_cache: UpgradeLookupCache | None = None
    if use_cache and effective_by in ("genre", "subgenre", "mood", "rules"):
        lookup_cache = UpgradeLookupCache(cache_db)

    try:
        res = lib.playlists.split(
            playlist_ref,
            by=effective_by,
            all_artists=all_artists,
            multi_assign=multi_assign,
            min_tracks=min_tracks,
            max_playlists=max_playlists,
            other_bucket=other_bucket,
            only=only_list,
            exclude=exclude_list,
            include_unknown=include_unknown,
            name_template=name_template,
            rules_path=rules_path,
            metadata_csv=metadata_csv,
            lookup_cache=lookup_cache,
            fetch_artist_genres=fetch_artist_genres,
            max_api_calls=max_api_calls,
            reference_year=reference_year,
            existing_policy=existing_policy,
            sort_by=sort_by,
            reverse=reverse,
            public=public,
            preserve_timestamps=preserve_timestamps,
        )
    finally:
        if lookup_cache is not None:
            lookup_cache.close()

    if ctx_obj.as_json:
        _emit_json(res.to_dict())
        return

    plan = res.details["plan"]
    buckets = plan.get("buckets") or []
    action_by_cat: dict[str, str] = {}
    for bucket_list_key, label in (
        ("created", "would create" if res.dry_run else "created"),
        ("replaced", "would replace" if res.dry_run else "replaced"),
        ("appended", "would append" if res.dry_run else "appended"),
        ("skipped_existing", "skipped (exists)"),
    ):
        for rec in res.details.get(bucket_list_key) or []:
            action_by_cat[rec["category"]] = label

    eligible = max(1, int(plan.get("eligible_items") or 0))
    rows = [
        (
            b["category"],
            _truncate(b["playlist_name"], 38),
            str(b["count"]),
            f"{(b['count'] / eligible) * 100:.1f}%",
            action_by_cat.get(b["category"], "-"),
            _truncate("; ".join(b.get("sample_tracks") or []), 48),
        )
        for b in buckets
    ]
    prefix = "[DRY RUN] " if res.dry_run else ""
    _emit_table(
        f"{prefix}Split '{plan['source_playlist_name']}' by {plan['by']} "
        f"({len(buckets)} playlist(s), {plan['eligible_items']} eligible tracks)",
        ("Category", "Target Playlist", "Tracks", "Share", "Action", "Sample Tracks"),
        rows,
    )
    if effective_by in ("genre", "subgenre", "mood", "rules") and plan.get("unique_artists"):
        cov_pct = (plan["artists_with_genres"] / plan["unique_artists"]) * 100.0
        fetched_note = (
            f" ({plan['artist_genres_fetched']} newly fetched & cached)"
            if plan.get("artist_genres_fetched")
            else ""
        )
        click.echo(
            f"Genre coverage: {plan['artists_with_genres']}/{plan['unique_artists']} "
            f"unique artists ({cov_pct:.1f}%){fetched_note}."
        )
        if plan.get("artist_genres_stopped_early"):
            click.echo(
                f"  Stopped artist-genre enrichment early: {plan.get('artist_genres_stop_reason')} "
                "(already-fetched genres are cached — re-run later to continue)."
            )
        elif plan["artists_with_genres"] < plan["unique_artists"] and not fetch_artist_genres:
            click.echo(
                "  Tip: run with --online --fetch-artist-genres --max-api-calls 500 "
                "(or pass an Exportify --metadata-csv) to enrich uncached artist genres."
            )
    if plan.get("skipped_local") or plan.get("skipped_episodes") or plan.get("unassigned_count"):
        click.echo(
            f"Notes: skipped_local={plan['skipped_local']}, "
            f"skipped_episodes={plan['skipped_episodes']}, "
            f"unassigned={plan['unassigned_count']}, "
            f"filtered_out_buckets={plan['filtered_out_buckets']}."
        )
    _emit_result(ctx_obj, res)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@cli.command("search", help="Search the Spotify catalog.")
@click.argument(
    "entity_type",
    type=click.Choice(["track", "album", "artist", "playlist", "show", "episode", "audiobook"]),
)
@click.argument("query")
@click.option("--limit", type=int, default=10, show_default=True)
@click.pass_obj
def search_cmd(ctx_obj: CLIContext, entity_type: str, query: str, limit: int) -> None:
    lib = ctx_obj.get_library()
    method_name = f"{entity_type}s"
    results = getattr(lib.search, method_name)(query, limit=limit)
    if ctx_obj.as_json:
        _emit_json([item.to_dict() for item in results])
        return
    rows = [(item.id, _truncate(item.name, 42), item.uri) for item in results]
    _emit_table(
        f"Search {entity_type}s: '{query}' ({len(results)})",
        ("ID", "Name", "URI"),
        rows,
    )


# ---------------------------------------------------------------------------
# Backup & Restore
# ---------------------------------------------------------------------------


@cli.group("backup", help="Snapshot, diff, and restore your entire Spotify library.")
def backup_group() -> None:
    pass


@backup_group.command("export", help="Export your entire library to a JSON snapshot.")
@click.argument("output_path", type=click.Path(dir_okay=False))
@click.option("--no-playlist-items", is_flag=True, default=False)
@click.pass_obj
def backup_export(
    ctx_obj: CLIContext, output_path: str, no_playlist_items: bool
) -> None:
    lib = ctx_obj.get_library()
    if lib.is_offline:
        same_file = (
            lib.backup_path is not None
            and lib.backup_path.resolve() == Path(output_path).expanduser().resolve()
        )
        if ctx_obj.backup_path is None or same_file:
            raise SpotifyLibraryError(
                "backup export snapshots your live Spotify library; "
                "re-run with --online (or pass --backup <source.json> with a different "
                "output path to export a copy from a local backup)."
            )
    out = lib.backup.export_json(
        output_path, include_playlist_items=not no_playlist_items
    )
    if ctx_obj.as_json:
        _emit_json({"exported_to": str(out)})
    else:
        click.echo(f"Library snapshot saved to {out}")


@backup_group.command(
    "refresh-playlist",
    help="Refresh a single playlist (including track ISRCs) in-place inside an existing JSON backup.",
)
@click.argument("playlist_ref", shell_complete=_complete_playlist_ref)
@click.option(
    "--backup",
    "target_backup",
    type=click.Path(exists=True),
    default=None,
    help="Specific backup JSON file or directory (defaults to latest backup).",
)
@click.pass_obj
def backup_refresh_playlist(
    ctx_obj: CLIContext, playlist_ref: str, target_backup: str | None
) -> None:
    info = ctx_obj.get_library().backup.refresh_playlist(
        playlist_ref, backup_path=target_backup or ctx_obj.backup_path
    )
    if ctx_obj.as_json:
        _emit_json(info)
    else:
        click.echo(
            f"Refreshed '{info['playlist_name']}' ({info['item_count']} items, "
            f"{info['isrc_count']} with ISRC) in {info['backup_path']}"
        )


def _guard_online_backup_cmd(
    ctx_obj: CLIContext, command_name: str, snapshot_path: str
) -> SpotifyLibrary:
    lib = ctx_obj.get_library()
    if lib.is_offline:
        same_file = (
            lib.backup_path is not None
            and lib.backup_path.resolve() == Path(snapshot_path).resolve()
        )
        if ctx_obj.backup_path is None or same_file:
            raise SpotifyLibraryError(
                f"backup {command_name} operates against your live Spotify library; "
                f"re-run with --online (or pass --backup <other.json> to {command_name} "
                "against a different local backup)."
            )
    return lib


@backup_group.command("diff", help="Compare your live library against a saved snapshot JSON.")
@click.argument("snapshot_path", type=click.Path(exists=True, dir_okay=False))
@click.pass_obj
def backup_diff(ctx_obj: CLIContext, snapshot_path: str) -> None:
    lib = _guard_online_backup_cmd(ctx_obj, "diff", snapshot_path)
    diff = lib.backup.diff_snapshot(snapshot_path)
    if ctx_obj.as_json:
        _emit_json(diff.to_dict())
        return
    rows = [
        ("Tracks", f"+{len(diff.tracks_added)}", f"-{len(diff.tracks_removed)}"),
        ("Albums", f"+{len(diff.albums_added)}", f"-{len(diff.albums_removed)}"),
        ("Artists", f"+{len(diff.artists_followed)}", f"-{len(diff.artists_unfollowed)}"),
        ("Shows", f"+{len(diff.shows_added)}", f"-{len(diff.shows_removed)}"),
        ("Episodes", f"+{len(diff.episodes_added)}", f"-{len(diff.episodes_removed)}"),
        ("Audiobooks", f"+{len(diff.audiobooks_added)}", f"-{len(diff.audiobooks_removed)}"),
        ("Playlists", f"+{len(diff.playlists_added)}", f"-{len(diff.playlists_removed)}"),
    ]
    _emit_table("Library Diff vs Snapshot", ("Resource", "Added Live", "Missing Live"), rows)


@backup_group.command("restore", help="Restore missing items from a saved snapshot JSON.")
@click.argument("snapshot_path", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--sync-removals",
    is_flag=True,
    default=False,
    help="Also remove items added since the snapshot was taken.",
)
@click.option(
    "--restore-playlists",
    is_flag=True,
    default=False,
    help="Recreate missing owned playlists and re-follow missing followed playlists.",
)
@click.pass_obj
def backup_restore(
    ctx_obj: CLIContext,
    snapshot_path: str,
    sync_removals: bool,
    restore_playlists: bool,
) -> None:
    lib = _guard_online_backup_cmd(ctx_obj, "restore", snapshot_path)
    results = lib.backup.restore_snapshot(
        snapshot_path,
        sync_removals=sync_removals,
        restore_playlists=restore_playlists,
    )
    if ctx_obj.as_json:
        _emit_json([r.to_dict() for r in results])
        return
    if not results:
        click.echo("Library already matches snapshot — nothing to restore.")
        return
    for res in results:
        _emit_result(ctx_obj, res)


_BASH_COMPLETION_SCRIPT = r"""_spotify_lib_completion() {
    local IFS=$'\n'
    local response
    local cur="${COMP_WORDS[$COMP_CWORD]}"

    response=$(COMP_WORDS="${COMP_WORDS[*]}" COMP_CWORD=$COMP_CWORD _SPOTIFY_LIB_COMPLETE=bash_complete __PYTHON_BIN__ -m spotify_library 2>/dev/null)

    COMPREPLY=()
    for completion in $response; do
        local type="${completion%%,*}"
        local value="${completion#*,}"

        if [[ $type == 'dir' ]]; then
            COMPREPLY=()
            compopt -o dirnames
        elif [[ $type == 'file' ]]; then
            COMPREPLY=()
            compopt -o default
        elif [[ $type == 'plain' ]]; then
            if [[ "$cur" == \"* || "$cur" == \'* ]]; then
                COMPREPLY+=("${cur:0:1}${value}")
            else
                COMPREPLY+=("$(printf '%q' "$value")")
            fi
        fi
    done

    return 0
}

complete -o nosort -F _spotify_lib_completion spotify-lib
"""

_ZSH_COMPLETION_SCRIPT = r"""#compdef spotify-lib

_spotify_lib_completion() {
    local -a completions
    local -a completions_with_descriptions
    local -a response
    command -v __PYTHON_BIN__ >/dev/null 2>&1 || return 1

    response=("${(@f)$(COMP_WORDS="${words[*]}" COMP_CWORD=$((CURRENT-1)) _SPOTIFY_LIB_COMPLETE=zsh_complete __PYTHON_BIN__ -m spotify_library 2>/dev/null)}")

    for type key descr in ${response}; do
        if [[ "$type" == "plain" ]]; then
            if [[ "$descr" == "_" ]]; then
                completions+=("$key")
            else
                completions_with_descriptions+=("$key":"$descr")
            fi
        elif [[ "$type" == "dir" ]]; then
            _path_files -/
        elif [[ "$type" == "file" ]]; then
            _path_files -f
        fi
    done

    if [ -n "$completions_with_descriptions" ]; then
        _describe -V unsorted completions_with_descriptions -U
    fi

    if [ -n "$completions" ]; then
        compadd -U -V unsorted -a completions
    fi
}

compdef _spotify_lib_completion spotify-lib
"""


@cli.command(
    "completion",
    help="Print shell tab-completion script for bash or zsh (works with alias or installed script).",
)
@click.argument("shell", type=click.Choice(["bash", "zsh"]), default="bash")
@click.option(
    "--python",
    "python_bin",
    default=None,
    help="Python interpreter path to invoke in the completion hook (defaults to current sys.executable).",
)
def completion_cmd(shell: str, python_bin: str | None) -> None:
    resolved_py = shlex.quote(python_bin or sys.executable or "python3")
    template = _BASH_COMPLETION_SCRIPT if shell == "bash" else _ZSH_COMPLETION_SCRIPT
    click.echo(template.replace("__PYTHON_BIN__", resolved_py).rstrip())


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``spotify-lib`` console script."""
    if "_SPOTIFY_LIB_COMPLETE" in os.environ:
        try:
            cli.main(args=argv, prog_name="spotify-lib", standalone_mode=True)
            return 0
        except SystemExit as exc:
            return int(exc.code) if isinstance(exc.code, int) else 0

    try:
        cli.main(args=argv, prog_name="spotify-lib", standalone_mode=False)
        return 0
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except click.Abort:
        click.echo("Aborted!", err=True)
        return 1
    except KeyboardInterrupt:
        click.echo("Aborted!", err=True)
        return 130
    except SpotifyLibraryError as exc:
        click.echo(f"Error: {exc}", err=True)
        return 1
    except Exception as exc:  # pragma: no cover - defensive top-level handler
        if "invalid_grant" in str(exc).lower():
            click.echo(
                "Authentication error (invalid_grant): Your Spotify OAuth refresh token has "
                "expired or been revoked (Spotify Personal tier refresh tokens expire after 180 days).\n"
                "Delete your cached token file (default: .spotify_cache) and re-run with --online to re-authorize.",
                err=True,
            )
            return 1
        click.echo(f"Unexpected error: {exc}", err=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
