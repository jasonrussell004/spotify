"""Custom exception hierarchy for the spotify_library framework."""

from __future__ import annotations


class SpotifyLibraryError(Exception):
    """Base exception for all spotify_library errors."""


class AuthenticationError(SpotifyLibraryError):
    """Raised when Spotify credentials are missing or authentication fails."""


class DependencyError(SpotifyLibraryError):
    """Raised when an optional or required runtime dependency is missing."""


class InvalidSpotifyIDError(SpotifyLibraryError):
    """Raised when a Spotify ID, URI, or URL cannot be parsed or mismatches type."""


class ResourceNotFoundError(SpotifyLibraryError):
    """Raised when a requested Spotify resource cannot be found."""


class ReadOnlyModeError(SpotifyLibraryError):
    """Raised when attempting a write operation on a read-only library client."""


class RateLimitError(SpotifyLibraryError):
    """Raised when Spotify returns HTTP 429 due to QUOTA_EXCEEDED or excessive Retry-After."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: int | None = None,
        endpoint: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.endpoint = endpoint
        self.reason = reason

    @property
    def is_quota_exceeded(self) -> bool:
        return (self.reason or "").upper() == "QUOTA_EXCEEDED"


class DailyBudgetExceededError(RateLimitError):
    """Raised before sending a live request when the local 24-hour bucket/total budget is reached."""

    def __init__(
        self,
        message: str,
        *,
        bucket: str,
        used: int,
        limit: int,
        retry_after: int | None = None,
        endpoint: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retry_after=retry_after,
            endpoint=endpoint,
            reason="LOCAL_DAILY_BUDGET",
        )
        self.bucket = bucket
        self.used = used
        self.limit = limit

