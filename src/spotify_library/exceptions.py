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
