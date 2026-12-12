"""Resource managers for the Spotify library framework."""

from .albums import AlbumsManager
from .artists import ArtistsManager
from .audiobooks import AudiobooksManager
from .backup import BackupManager
from .base import BaseManager
from .episodes import EpisodesManager
from .playlists import PlaylistsManager
from .search import SearchManager
from .shows import ShowsManager
from .tracks import TracksManager

__all__ = [
    "AlbumsManager",
    "ArtistsManager",
    "AudiobooksManager",
    "BackupManager",
    "BaseManager",
    "EpisodesManager",
    "PlaylistsManager",
    "SearchManager",
    "ShowsManager",
    "TracksManager",
]
