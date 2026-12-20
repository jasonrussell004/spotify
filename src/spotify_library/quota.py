"""Rolling-window Spotify API call tracker and quota printer.

Spotify's Web API enforces rate limits using a rolling 30-second sliding window
without returning numeric ``X-RateLimit-Remaining`` headers on 200 responses
(it only sends ``Retry-After`` on HTTP 429). This module tracks every live
Spotipy API call against a configurable rolling-window soft quota (and optional
session budget), prints usage relative to the quota after each call, and
captures server ``Retry-After`` headers whenever HTTP 429 is returned.
"""

from __future__ import annotations

import math
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from .budget import DailyBudgetLedger, classify_endpoint_bucket
from .exceptions import DailyBudgetExceededError, RateLimitError

DEFAULT_QUOTA_WINDOW_SECONDS = 30.0
DEFAULT_QUOTA_WINDOW_LIMIT = 60
DEFAULT_MIN_CALL_INTERVAL_SECONDS = 0.4
DEFAULT_MAX_RETRY_AFTER_SECONDS = 60.0
DEFAULT_MAX_RATE_LIMIT_RETRIES = 3


def _format_retry_after(seconds: int | float) -> str:
    secs = max(0, int(round(seconds)))
    if secs >= 3600:
        hours, rem = divmod(secs, 3600)
        mins = rem // 60
        return f"{secs}s (~{hours}h {mins}m)"
    if secs >= 60:
        mins, rem_s = divmod(secs, 60)
        return f"{secs}s (~{mins}m {rem_s}s)"
    return f"{secs}s"


@dataclass(slots=True)
class QuotaStatus:
    """Snapshot of API call usage relative to rolling-window, session, and 24h quotas."""

    endpoint: str
    window_calls: int
    window_limit: int
    window_seconds: float
    remaining_in_window: int
    window_utilization_pct: float
    session_calls: int
    session_limit: int | None = None
    remaining_in_session: int | None = None
    retry_after: int | None = None
    rate_limited: bool = False
    reason: str | None = None
    elapsed_ms: float = 0.0
    daily_bucket: str | None = None
    daily_used: int | None = None
    daily_limit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_line(self) -> str:
        """Format a compact single-line summary for terminal output."""
        window_str = f"{int(self.window_seconds)}s" if float(self.window_seconds).is_integer() else f"{self.window_seconds:g}s"
        if self.rate_limited:
            retry_info = (
                f" | Retry-After: {_format_retry_after(self.retry_after)}"
                if self.retry_after is not None
                else ""
            )
            label = (
                self.reason.upper()
                if self.reason
                else "RATE LIMITED"
            )
            prefix = f"[API 429 {label}{retry_info}]"
        else:
            warn = "!" if self.window_utilization_pct >= 80.0 else ""
            prefix = (
                f"[API{warn} {self.window_calls}/{self.window_limit} in {window_str} "
                f"| {self.remaining_in_window} left ({self.window_utilization_pct:.0f}%)]"
            )

        session_part = (
            f"session {self.session_calls}/{self.session_limit} ({self.remaining_in_session} left)"
            if self.session_limit is not None
            else f"session total: {self.session_calls}"
        )
        if self.daily_used is not None and self.daily_bucket:
            limit_str = str(self.daily_limit) if (self.daily_limit and self.daily_limit > 0) else "inf"
            daily_part = f" | 24h {self.daily_bucket}: {self.daily_used}/{limit_str}"
        else:
            daily_part = ""
        return f"{prefix} {self.endpoint} ({session_part}{daily_part})"


class QuotaTracker:
    """Tracks and proactively throttles live Spotify API calls against rolling 30s and 24h windows."""

    def __init__(
        self,
        *,
        window_limit: int = DEFAULT_QUOTA_WINDOW_LIMIT,
        window_seconds: float = DEFAULT_QUOTA_WINDOW_SECONDS,
        session_limit: int | None = None,
        print_each_call: bool = False,
        throttle: bool = True,
        min_interval_seconds: float = 0.0,
        max_retry_after_seconds: float = DEFAULT_MAX_RETRY_AFTER_SECONDS,
        max_rate_limit_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
        max_server_error_retries: int = 2,
        daily_budget: DailyBudgetLedger | None = None,
        enforce_daily_budget: bool = True,
        log_fn: Callable[[str], None] | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if window_limit <= 0:
            raise ValueError("window_limit must be a positive integer.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        if session_limit is not None and session_limit <= 0:
            raise ValueError("session_limit must be a positive integer.")
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds cannot be negative.")
        if max_retry_after_seconds < 0:
            raise ValueError("max_retry_after_seconds cannot be negative.")
        if max_rate_limit_retries < 0:
            raise ValueError("max_rate_limit_retries cannot be negative.")
        if max_server_error_retries < 0:
            raise ValueError("max_server_error_retries cannot be negative.")

        self.window_limit = window_limit
        self.window_seconds = float(window_seconds)
        self.session_limit = session_limit
        self.print_each_call = print_each_call
        self.throttle = throttle
        self.min_interval_seconds = float(min_interval_seconds)
        self.max_retry_after_seconds = float(max_retry_after_seconds)
        self.max_rate_limit_retries = int(max_rate_limit_retries)
        self.max_server_error_retries = int(max_server_error_retries)
        self.daily_budget: DailyBudgetLedger | None = daily_budget
        self.enforce_daily_budget: bool = bool(enforce_daily_budget)
        self.bypass_lockouts: bool = False
        self._log_fn = log_fn or self._default_log
        self._clock = clock or time.monotonic
        self._sleep = sleeper or time.sleep

        self._timestamps: deque[float] = deque()
        self._cooldown_until_by_endpoint: dict[str, float] = {}
        self._quota_blocked_endpoints: dict[str, tuple[float, str]] = {}
        self.session_calls: int = 0
        self.rate_limit_hits: int = 0
        self.last_retry_after: int | None = None
        self.last_rate_limit_reason: str | None = None
        self.throttle_events: int = 0
        self.total_throttle_wait_seconds: float = 0.0
        self.history: list[QuotaStatus] = []

    @staticmethod
    def _default_log(message: str) -> None:
        try:
            sys.stderr.write(message + "\n")
            sys.stderr.flush()
        except OSError:
            pass

    @staticmethod
    def _lockout_key(endpoint: str) -> str:
        """Normalize resource IDs and API host prefix in endpoint paths so lockouts apply across IDs and pagination URLs."""
        import re

        cleaned = re.sub(
            r"https?://api\.spotify\.com/(?:v1/)?",
            "",
            endpoint.strip(),
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            r"\b(playlists|albums|artists|tracks|shows|episodes|audiobooks|users)/[^/\s?]+",
            r"\1/{id}",
            cleaned,
        )
        return normalized or endpoint

    def set_logger(self, log_fn: Callable[[str], None]) -> None:
        self._log_fn = log_fn

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def wait_if_needed(self, endpoint: str) -> float:
        """Proactively pause before an API call to avoid exceeding rate limits.

        Enforces:
        1. Session call budget (``session_limit``) if configured.
        2. Persistent cross-process 24-hour per-bucket/total budget & 429 lockout check.
        3. Per-bucket ``QUOTA_EXCEEDED`` or long ``Retry-After`` lockout checks
           (immediately raises :class:`RateLimitError` instead of hanging).
        4. Short per-bucket ``Retry-After`` cooldown after burst HTTP 429.
        5. Sliding-window quota gate (pauses when ``window_calls >= window_limit``
           until the oldest call ages out of ``window_seconds``).
        6. Minimum per-call spacing (``min_interval_seconds``) to smooth bursts.
        """
        if (
            not self.bypass_lockouts
            and self.session_limit is not None
            and self.session_calls >= self.session_limit
        ):
            raise DailyBudgetExceededError(
                f"Session API call limit reached ({self.session_calls}/{self.session_limit} calls). "
                "Stopping before exceeding --session-quota.",
                bucket="session",
                used=self.session_calls,
                limit=self.session_limit,
                endpoint=endpoint,
            )

        if self.daily_budget is not None and self.enforce_daily_budget:
            self.daily_budget.check_can_call(endpoint, bypass_lockouts=self.bypass_lockouts)

        now = self._clock()
        lock_key = self._lockout_key(endpoint)

        if not self.bypass_lockouts:
            blocked = self._quota_blocked_endpoints.get(lock_key)
            if blocked is not None:
                until_ts, block_reason = blocked
                if until_ts > now:
                    remaining = until_ts - now
                    raise RateLimitError(
                        f"Spotify quota exhausted on {endpoint} ({block_reason}): "
                        f"Retry-After {_format_retry_after(remaining)} remaining. "
                        "Aborting calls to this endpoint instead of retrying.",
                        retry_after=int(round(remaining)),
                        endpoint=endpoint,
                        reason=block_reason,
                    )
                self._quota_blocked_endpoints.pop(lock_key, None)

            ep_cooldown = self._cooldown_until_by_endpoint.get(lock_key, 0.0)
            if ep_cooldown > now:
                cooldown_wait = ep_cooldown - now
                if cooldown_wait > self.max_retry_after_seconds:
                    raise RateLimitError(
                        f"Spotify rate limit active on {endpoint}: Retry-After is "
                        f"{_format_retry_after(cooldown_wait)} (exceeds max wait of "
                        f"{int(self.max_retry_after_seconds)}s). Aborting instead of waiting — "
                        "Spotify's long-window/daily Personal tier quota has been hit.",
                        retry_after=int(round(cooldown_wait)),
                        endpoint=endpoint,
                    )
        else:
            ep_cooldown = 0.0

        if not self.throttle:
            return 0.0

        total_waited = 0.0

        # 1. Respect any short server-mandated 429 Retry-After cooldown for this bucket
        if ep_cooldown > now:
            cooldown_wait = ep_cooldown - now
            if self.print_each_call:
                self._log_fn(
                    f"[API throttle] Respecting 429 Retry-After cooldown — "
                    f"waiting {cooldown_wait:.1f}s before {endpoint}..."
                )
            self._sleep(cooldown_wait)
            self._cooldown_until_by_endpoint.pop(lock_key, None)
            total_waited += cooldown_wait
            self.throttle_events += 1
            self.total_throttle_wait_seconds += cooldown_wait

        # 2. Sliding-window gate: wait until a slot opens in the rolling window
        while True:
            now = self._clock()
            self._prune(now)
            if len(self._timestamps) < self.window_limit:
                break
            oldest = self._timestamps[0]
            wait_s = max(0.01, (oldest + self.window_seconds) - now + 0.05)
            window_str = (
                f"{int(self.window_seconds)}s"
                if self.window_seconds.is_integer()
                else f"{self.window_seconds:g}s"
            )
            if self.print_each_call:
                self._log_fn(
                    f"[API throttle] Reached {len(self._timestamps)}/{self.window_limit} "
                    f"calls in {window_str} window — waiting {wait_s:.1f}s before {endpoint}..."
                )
            self._sleep(wait_s)
            total_waited += wait_s
            self.throttle_events += 1
            self.total_throttle_wait_seconds += wait_s

        # 3. Minimum spacing between consecutive API calls to prevent burst spikes
        if self.min_interval_seconds > 0 and self._timestamps:
            now = self._clock()
            since_last = now - self._timestamps[-1]
            if since_last < self.min_interval_seconds:
                gap = self.min_interval_seconds - since_last
                self._sleep(gap)
                total_waited += gap
                self.total_throttle_wait_seconds += gap

        return total_waited

    def _build_status(
        self,
        endpoint: str,
        *,
        elapsed_ms: float = 0.0,
        retry_after: int | None = None,
        rate_limited: bool = False,
        reason: str | None = None,
        daily_bucket: str | None = None,
        daily_used: int | None = None,
        daily_limit: int | None = None,
    ) -> QuotaStatus:
        window_calls = len(self._timestamps)
        remaining_window = max(0, self.window_limit - window_calls)
        pct = min(999.0, (window_calls / self.window_limit) * 100.0)
        remaining_session = (
            max(0, self.session_limit - self.session_calls)
            if self.session_limit is not None
            else None
        )
        return QuotaStatus(
            endpoint=endpoint,
            window_calls=window_calls,
            window_limit=self.window_limit,
            window_seconds=self.window_seconds,
            remaining_in_window=remaining_window,
            window_utilization_pct=pct,
            session_calls=self.session_calls,
            session_limit=self.session_limit,
            remaining_in_session=remaining_session,
            retry_after=retry_after,
            rate_limited=rate_limited,
            reason=reason,
            elapsed_ms=elapsed_ms,
            daily_bucket=daily_bucket,
            daily_used=daily_used,
            daily_limit=daily_limit,
        )

    def record_call(
        self,
        endpoint: str,
        *,
        elapsed_ms: float = 0.0,
        http_status: int = 200,
        retry_after: int | None = None,
        rate_limited: bool = False,
        reason: str | None = None,
    ) -> QuotaStatus:
        """Record a single Spotify API request and optionally print quota usage."""
        now = self._clock()
        self._prune(now)
        self._timestamps.append(now)
        self.session_calls += 1
        lock_key = self._lockout_key(endpoint)
        is_rate_limited = bool(rate_limited) or int(http_status) == 429
        if is_rate_limited:
            self.rate_limit_hits += 1
            self.last_retry_after = retry_after
            self.last_rate_limit_reason = reason
            reason_upper = (reason or "").upper()
            is_hard_reason = (
                reason_upper == "QUOTA_EXCEEDED" or "TOO MANY 429" in reason_upper
            )
            if retry_after is not None and retry_after > 0:
                until_ts = now + float(retry_after)
                self._cooldown_until_by_endpoint[lock_key] = until_ts
                if is_hard_reason:
                    self._quota_blocked_endpoints[lock_key] = (
                        until_ts,
                        "QUOTA_EXCEEDED" if reason_upper == "QUOTA_EXCEEDED" else (reason or "429_LOCKOUT"),
                    )
                elif lock_key in self._quota_blocked_endpoints:
                    if retry_after <= self.max_retry_after_seconds:
                        self._quota_blocked_endpoints.pop(lock_key, None)
                    else:
                        prev_until, prev_reason = self._quota_blocked_endpoints[lock_key]
                        self._quota_blocked_endpoints[lock_key] = (
                            min(prev_until, until_ts),
                            prev_reason,
                        )
            elif is_hard_reason:
                self._quota_blocked_endpoints[lock_key] = (
                    now + 3600.0,
                    "QUOTA_EXCEEDED" if reason_upper == "QUOTA_EXCEEDED" else (reason or "429_LOCKOUT"),
                )
        elif 200 <= int(http_status) < 300:
            self._quota_blocked_endpoints.pop(lock_key, None)
            self._cooldown_until_by_endpoint.pop(lock_key, None)

        daily_bucket: str | None = None
        daily_used: int | None = None
        daily_limit: int | None = None
        if self.daily_budget is not None:
            effective_status = 429 if is_rate_limited else int(http_status)
            daily_bucket = self.daily_budget.record_call(
                endpoint,
                http_status=effective_status,
                retry_after=retry_after,
                reason=reason,
                lockout_threshold=self.max_retry_after_seconds,
            )
            b_summary = self.daily_budget.bucket_summary(daily_bucket)
            daily_used = int(b_summary["used"])
            daily_limit = int(b_summary["limit"])

        status = self._build_status(
            endpoint,
            elapsed_ms=elapsed_ms,
            retry_after=retry_after,
            rate_limited=is_rate_limited,
            reason=reason,
            daily_bucket=daily_bucket,
            daily_used=daily_used,
            daily_limit=daily_limit,
        )
        self.history.append(status)
        if self.print_each_call:
            self._log_fn(status.format_line())
        return status

    def status(self) -> QuotaStatus:
        """Inspect current quota utilization without recording a new call."""
        self._prune(self._clock())
        last_endpoint = self.history[-1].endpoint if self.history else "idle"
        daily_bucket: str | None = None
        daily_used: int | None = None
        daily_limit: int | None = None
        if self.daily_budget is not None and last_endpoint != "idle":
            daily_bucket = classify_endpoint_bucket(last_endpoint)
            b_summary = self.daily_budget.bucket_summary(daily_bucket)
            daily_used = int(b_summary["used"])
            daily_limit = int(b_summary["limit"])
        return self._build_status(
            last_endpoint,
            retry_after=self.last_retry_after,
            rate_limited=False,
            reason=self.last_rate_limit_reason,
            daily_bucket=daily_bucket,
            daily_used=daily_used,
            daily_limit=daily_limit,
        )


def _extract_rate_limit_info(exc: Exception) -> tuple[bool, int | None, str | None]:
    """Detect HTTP 429 SpotifyException and extract ``Retry-After`` and error ``reason``.

    Per Spotify's Personal Web API docs:
    - ``reason == "QUOTA_EXCEEDED"`` indicates an account/bucket quota lockout (do not retry).
    - ``reason is None`` indicates a short-term rolling-window burst rate limit (wait & retry).
    """
    http_status = getattr(exc, "http_status", None)
    if http_status != 429:
        return False, None, None
    headers = getattr(exc, "headers", None) or {}
    retry_val: int | None = None
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if str(key).lower() == "retry-after":
                try:
                    parsed_num = float(value)
                except (TypeError, ValueError):
                    try:
                        dt = parsedate_to_datetime(str(value).strip())
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        delta = (dt - datetime.now(timezone.utc)).total_seconds()
                        retry_val = max(0, int(math.ceil(delta)))
                    except (TypeError, ValueError, OverflowError):
                        retry_val = None
                else:
                    if math.isfinite(parsed_num):
                        retry_val = max(0, int(math.ceil(parsed_num)))
                    else:
                        retry_val = None
                break

    raw_reason = getattr(exc, "reason", None)
    reason: str | None = str(raw_reason).strip() if raw_reason else None
    if not reason:
        msg_blob = f"{getattr(exc, 'msg', '')} {exc}"
        if "QUOTA_EXCEEDED" in msg_blob.upper():
            reason = "QUOTA_EXCEEDED"
    return True, retry_val, reason


# Spotipy methods that execute a real Spotify Web API HTTP request.
_TRACKED_METHODS = frozenset(
    {
        "current_user",
        "track",
        "tracks",
        "current_user_saved_tracks",
        "current_user_saved_tracks_contains",
        "current_user_saved_tracks_add",
        "current_user_saved_tracks_delete",
        "album",
        "albums",
        "album_tracks",
        "current_user_saved_albums",
        "current_user_saved_albums_contains",
        "current_user_saved_albums_add",
        "current_user_saved_albums_delete",
        "artist",
        "artists",
        "artist_albums",
        "current_user_followed_artists",
        "current_user_following_artists",
        "user_follow_artists",
        "user_unfollow_artists",
        "show",
        "shows",
        "show_episodes",
        "current_user_saved_shows",
        "current_user_saved_shows_contains",
        "current_user_saved_shows_add",
        "current_user_saved_shows_delete",
        "episode",
        "episodes",
        "current_user_saved_episodes",
        "current_user_saved_episodes_contains",
        "current_user_saved_episodes_add",
        "current_user_saved_episodes_delete",
        "get_audiobook",
        "get_audiobooks",
        "current_user_saved_audiobooks",
        "current_user_saved_audiobooks_contains",
        "current_user_saved_audiobooks_add",
        "current_user_saved_audiobooks_delete",
        "current_user_playlists",
        "playlist",
        "playlist_items",
        "user_playlist_create",
        "playlist_change_details",
        "current_user_follow_playlist",
        "current_user_unfollow_playlist",
        "playlist_is_following",
        "playlist_add_items",
        "playlist_remove_all_occurrences_of_items",
        "playlist_remove_specific_occurrences_of_items",
        "playlist_replace_items",
        "playlist_reorder_items",
        "search",
        "next",
        "previous",
        "_get",
        "_post",
        "_put",
        "_delete",
    }
)

# Non-idempotent POST/mutating methods that must NEVER be auto-retried on 5xx
# (per Spotify's API Calls guide, the first request may have already succeeded
# and retrying risks duplicating tracks or creating duplicate playlists).
_NON_IDEMPOTENT_METHODS = frozenset(
    {
        "playlist_add_items",
        "playlist_reorder_items",
        "playlist_remove_specific_occurrences_of_items",
        "user_playlist_create",
        "add_to_queue",
        "next_track",
        "previous_track",
        "_post",
    }
)


def _is_non_idempotent_call(
    name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> bool:
    """Return True if retrying the request after a 5xx risks duplicate/shifted playlist edits."""
    if name in _NON_IDEMPOTENT_METHODS:
        return True
    payload = kwargs.get("payload")
    if payload is None and len(args) >= 3:
        payload = args[2]
    if isinstance(payload, dict):
        if name == "_put" and "range_start" in payload:
            return True
        if name == "_delete":
            items = payload.get("items")
            if isinstance(items, list) and any(
                isinstance(it, dict) and "positions" in it for it in items
            ):
                return True
    return False


class QuotaTrackingProxy:
    """Transparent wrapper around a Spotipy client that throttles and records each API call."""

    def __init__(self, client: Any, tracker: QuotaTracker) -> None:
        self._client = client
        self._tracker = tracker

    @property
    def unwrapped(self) -> Any:
        return self._client

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if not callable(attr) or name not in _TRACKED_METHODS:
            return attr

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            endpoint = name
            if name in ("_get", "_post", "_put", "_delete"):
                raw_url = args[0] if args else kwargs.get("url")
                if raw_url:
                    endpoint = f"{name.lstrip('_').upper()} {str(raw_url).split('?', 1)[0]}"
            elif name in ("next", "previous"):
                page_obj = args[0] if args else kwargs.get("result")
                if isinstance(page_obj, dict):
                    page_url = page_obj.get(name)
                    if not isinstance(page_url, str) or not page_url.strip():
                        # Spotipy's next()/previous() is a local no-op returning None when no URL exists.
                        return attr(*args, **kwargs)
                    endpoint = f"GET {page_url.split('?', 1)[0]}"

            server_error_attempt = 0
            rate_limit_attempt = 0
            non_idempotent = _is_non_idempotent_call(name, args, kwargs)

            while True:
                self._tracker.wait_if_needed(endpoint)
                started = time.monotonic()
                try:
                    result = attr(*args, **kwargs)
                except Exception as exc:
                    elapsed_ms = (time.monotonic() - started) * 1000.0
                    is_429, retry_after, reason = _extract_rate_limit_info(exc)
                    err_status = getattr(exc, "http_status", None)
                    self._tracker.record_call(
                        endpoint,
                        elapsed_ms=elapsed_ms,
                        http_status=429 if is_429 else (int(err_status) if isinstance(err_status, int) else 500),
                        retry_after=retry_after,
                        rate_limited=is_429,
                        reason=reason,
                    )
                    if is_429:
                        reason_upper = (reason or "").upper()
                        is_quota = reason_upper == "QUOTA_EXCEEDED"
                        is_urllib3_max_retry = (
                            retry_after is None
                            and "TOO MANY 429" in reason_upper
                        )
                        too_long = (
                            retry_after is not None
                            and retry_after > self._tracker.max_retry_after_seconds
                        )
                        if is_quota or too_long or is_urllib3_max_retry:
                            wait_desc = (
                                _format_retry_after(retry_after)
                                if retry_after is not None
                                else "unknown duration"
                            )
                            if is_quota:
                                cause = "QUOTA_EXCEEDED (Personal tier account/bucket quota exhausted)"
                            elif is_urllib3_max_retry:
                                cause = "Spotipy/urllib3 max 429 retries reached (Retry-After stripped by urllib3)"
                            else:
                                cause = f"Retry-After exceeds max wait of {int(self._tracker.max_retry_after_seconds)}s"
                            raise RateLimitError(
                                f"Spotify 429 on {endpoint}: {cause}; Retry-After is {wait_desc}. "
                                "Aborting instead of hanging.",
                                retry_after=retry_after,
                                endpoint=endpoint,
                                reason="QUOTA_EXCEEDED" if is_quota else reason,
                            ) from exc

                        # Short-term burst rate limit (no QUOTA_EXCEEDED): wait Retry-After and retry
                        if (
                            self._tracker.throttle
                            and rate_limit_attempt < self._tracker.max_rate_limit_retries
                        ):
                            wait_s = (
                                float(retry_after)
                                if (retry_after is not None and retry_after > 0)
                                else 1.0
                            )
                            rate_limit_attempt += 1
                            if self._tracker.print_each_call:
                                self._tracker._log_fn(
                                    f"[API 429] Burst rate limit on {endpoint} — "
                                    f"waiting {wait_s:.1f}s before retry "
                                    f"{rate_limit_attempt}/{self._tracker.max_rate_limit_retries}..."
                                )
                            self._tracker._sleep(wait_s)
                            lock_key = self._tracker._lockout_key(endpoint)
                            self._tracker._cooldown_until_by_endpoint.pop(lock_key, None)
                            self._tracker.throttle_events += 1
                            self._tracker.total_throttle_wait_seconds += wait_s
                            continue
                        if (
                            self._tracker.throttle
                            and self._tracker.max_rate_limit_retries > 0
                        ):
                            wait_desc = (
                                _format_retry_after(retry_after)
                                if retry_after is not None
                                else "unknown duration"
                            )
                            raise RateLimitError(
                                f"Spotify 429 burst rate limit on {endpoint} persisted after "
                                f"{rate_limit_attempt} retry attempt(s); Retry-After is {wait_desc}.",
                                retry_after=retry_after,
                                endpoint=endpoint,
                                reason=reason or "RATE_LIMITED",
                            ) from exc
                        raise

                    http_status = getattr(exc, "http_status", None)
                    if (
                        http_status in (500, 502, 503, 504)
                        and not non_idempotent
                        and server_error_attempt < self._tracker.max_server_error_retries
                    ):
                        server_error_attempt += 1
                        backoff = 0.5 * server_error_attempt
                        self._tracker._sleep(backoff)
                        continue
                    raise

                elapsed_ms = (time.monotonic() - started) * 1000.0
                self._tracker.record_call(endpoint, elapsed_ms=elapsed_ms)
                return result

        return wrapped
