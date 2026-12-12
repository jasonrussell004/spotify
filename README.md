# spotify-library

A modular Python framework and CLI built on top of [Spotipy](https://spotipy.readthedocs.io/) for viewing, organizing, backing up, and modifying **every section of your Spotify library**.

## Features

- **Full Library Coverage**
  - **Saved Tracks (Liked Songs)**: stream, list, filter, sort, check membership, batch add/remove, remove matching
  - **Saved Albums**: list, filter, inspect album tracks, check membership, batch add/remove (respects Spotify's 20-item limit)
  - **Followed Artists**: cursor-paginated listing, genre/query filtering, batch follow/unfollow
  - **Playlists**: list, resolve by name or URI/URL, create, update details, follow/unfollow, batch add/remove/replace (>100 items), reorder, **deduplicate**, **sort**, **merge**, and **copy Liked Songs to playlists**
  - **Saved Shows (Podcasts)** & **Saved Episodes**: list, inspect show episodes, batch add/remove
  - **Saved Audiobooks**: list, inspect, batch add/remove (compatible across Spotipy versions)
  - **Catalog Search**: typed search across tracks, albums, artists, playlists, shows, and episodes
  - **Backup, Diff & Restore**: export complete library snapshots to JSON, export tracks/playlists to CSV, diff live library against snapshots, and restore missing items
- **Built-in Ergonomics & Safety**
  - Accepts raw IDs, `spotify:<type>:<id>` URIs, `https://open.spotify.com/...` URLs, or framework dataclass models interchangeably
  - Automatic pagination and API batch chunking (`50` / `20` / `100` limits)
  - **`dry_run=True`** mode (global, per-call, or `with lib.dry_run_mode():`) to preview changes without mutating Spotify
  - **`read_only=True`** mode with read-only OAuth scopes and hard write guards
- **Dual Interface**: clean Python SDK (`SpotifyLibrary`) **and** full-featured CLI (`spotify-lib` / `python -m spotify_library`) with `--json` output and optional Rich tables.

---

## Setup

### 1. Create a Spotify Developer App
1. Go to the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and create an app.
2. Add a Redirect URI (for example, `http://127.0.0.1:8888/callback`).
3. Copy your **Client ID** and **Client Secret**.

### 2. Install the Package
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 3. Configure Credentials
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```

```env
SPOTIPY_CLIENT_ID=your_spotify_client_id
SPOTIPY_CLIENT_SECRET=your_spotify_client_secret
SPOTIPY_REDIRECT_URI=http://127.0.0.1:8888/callback
```

The first time you run a command or script, Spotipy will open your browser to authorize access and cache the OAuth token locally in `.spotify_cache`.

---

## Python SDK Usage

```python
from spotify_library import SpotifyLibrary

# Authenticate from .env / environment variables
lib = SpotifyLibrary.from_env()

# Or wrap an existing spotipy.Spotify client:
# lib = SpotifyLibrary(sp)

# 1. Overview of your entire library
print(lib.summary())

# 2. View, filter, and modify Saved Tracks (Liked Songs)
daft_tracks = lib.tracks.list(artist="Daft Punk", sort_by="name")
lib.tracks.add(["https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT"])
lib.tracks.remove_matching(artist="Some Artist", dry_run=True)  # preview first!

# 3. Saved Albums, Followed Artists, Podcasts, Episodes & Audiobooks
albums = lib.albums.list(sort_by="release_date", reverse=True)
artists = lib.artists.list(genre="electronic")
lib.artists.follow(["spotify:artist:4tZwfgrHOc3mvqYlEYSvVi"])
shows = lib.shows.list()
episodes = lib.episodes.list()
books = lib.audiobooks.list()

# 4. Playlist management & power workflows
pl = lib.playlists.create("Deep Focus", description="Instrumental vibes", public=False)
lib.playlists.add_items(pl.id, daft_tracks, skip_duplicates=True)
lib.playlists.deduplicate(pl.id, keep="first")
lib.playlists.sort(pl.id, sort_by="artist")
lib.playlists.merge(["Workout", "Running"], new_name="All Cardio", deduplicate=True)
lib.playlists.copy_saved_tracks(new_name="Liked — Daft Punk", artist="Daft Punk")

# 5. Safe dry-run block
with lib.dry_run_mode():
    preview = lib.tracks.remove(daft_tracks)
    print(f"Would remove {preview.count} tracks")

# 6. Full library backup, diff, and restore
lib.backup.export_json("backups/library.json")
lib.backup.export_tracks_csv("backups/liked_songs.csv")
diff = lib.backup.diff_snapshot("backups/library.json")
if diff.has_changes:
    lib.backup.restore_snapshot("backups/library.json", dry_run=True)
```

See [examples/quickstart.py](examples/quickstart.py) and [examples/playlist_cleanup.py](examples/playlist_cleanup.py) for complete runnable scripts.

---

## CLI Usage

Once installed, use `spotify-lib` (or `python -m spotify_library`):

```bash
# View entire library summary
spotify-lib summary

# Saved tracks
spotify-lib tracks list --artist "Daft Punk" --sort-by name
spotify-lib --dry-run tracks add https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT
spotify-lib tracks export-csv liked_songs.csv

# Albums, Artists, Shows, Episodes, Audiobooks
spotify-lib albums list
spotify-lib albums tracks <album_id_or_url>
spotify-lib artists list --genre jazz
spotify-lib artists follow <artist_uri>
spotify-lib shows list
spotify-lib episodes list
spotify-lib audiobooks list

# Playlists
spotify-lib playlists list --owned-only
spotify-lib playlists show "My Playlist"
spotify-lib playlists create "Road Trip" --private
spotify-lib playlists deduplicate "My Playlist" --keep first
spotify-lib playlists sort "My Playlist" --sort-by artist
spotify-lib playlists merge "Mix A" "Mix B" --new-name "Combined Mix"
spotify-lib playlists copy-liked --artist "Daft Punk" --new-name "Liked Daft Punk"

# Search Spotify catalog
spotify-lib search track "Around the World" --limit 5

# Full library backup, diff, and restore
spotify-lib backup export backups/library.json
spotify-lib backup diff backups/library.json
spotify-lib --dry-run backup restore backups/library.json --restore-playlists

# JSON output for scripting / jq
spotify-lib --json summary | jq .
```

---

## Running Tests

Tests run completely offline against an in-memory `FakeSpotipy` client that enforces Spotify's pagination and batch-size rules:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Or with `pytest`:

```bash
pytest -v
```
