# spotify-library (`spotify-lib`)

An **offline-first**, rate-limit-safe Python framework and CLI built on [Spotipy](https://spotipy.readthedocs.io/) for managing, auditing, upgrading, splitting, and backing up your Spotify library without tripping Spotify's Personal API daily quotas.

- **Offline by default (0 API calls):** Commands read and edit your local `backups/library.json` snapshot automatically. Pass `--online` only when syncing with Spotify.
- **Built for huge playlists (5,000+ tracks):** Resumable batch scans, SQLite catalog caching, calibrated 5-bucket rolling-24h budget protection, persistent upgrade decision memory, and one-shot playlist pushes.

---

## Most Common Commands (Quick Reference)

### 1. Daily Offline Browsing & Playlist Cleanup (0 API Calls)
```bash
# Library overview & playlist inspection
spotify-lib summary
spotify-lib playlists list --owned-only
spotify-lib playlists show "MASTER 1"

# Compare two playlists (tracks in A that are not in B)
spotify-lib playlists diff "MASTER 1" "Workout" --match-by isrc

# Organize playlists offline (preserves original Date Added timestamps)
spotify-lib --dry-run playlists deduplicate "MASTER 1" --keep oldest
spotify-lib playlists deduplicate "MASTER 1" --keep oldest
spotify-lib playlists sort "My Playlist" --sort-by added_at
spotify-lib playlists merge "Mix A" "Mix B" --new-name "Combined" --sort-by-oldest-added
spotify-lib playlists copy-liked --artist "Fox Stevenson" --new-name "Liked - Fox Stevenson"
```

### 2. Sync With Live Spotify (`--online`)
```bash
# Export a full library snapshot from Spotify
spotify-lib --online backup export backups/library.json

# Push one locally edited/created playlist to Spotify in one shot (~50 calls for 5k tracks)
spotify-lib --online --dry-run playlists push "MASTER 1"
spotify-lib --online playlists push "MASTER 1"

# Refresh a single playlist's metadata & ISRCs in-place inside backups/library.json
spotify-lib --online backup refresh-playlist "MASTER 1"

# Compare local backup against live Spotify
spotify-lib --online backup diff backups/library.json
```

### 3. Album Upgrades (Singles/EPs → Full Studio Albums)
```bash
# Unattended daily batch scan for huge playlists (reads playlist from backup, uses SQLite cache)
PYTHONPATH=src python3 scripts/upgrade_playlist_batch.py \
  --playlist "MASTER 1" \
  --review-file reviews/master1_pass1.json \
  --min-hours-between-runs 25 \
  --max-api-calls 650 \
  --max-current-tracks 6 \
  --no-check-artist-albums

# Review & apply a saved review file OFFLINE (0 API calls; auto-prunes decided items)
spotify-lib playlists upgrade-albums --from-review reviews/master1_pass1.json

# Ignore saved decision memory for a single run if you want to re-review everything
spotify-lib playlists upgrade-albums --from-review reviews/master1_pass1.json --no-decisions
```

### 4. Reuse Upgrade Decisions Across Smaller Subset Playlists (0 API Calls)
```bash
# One-time: recover already-completed swaps by diffing pre-upgrade backup vs current backup
spotify-lib --dry-run playlists seed-upgrade-decisions --before backups/library_copy.json --playlist "MASTER 1"
spotify-lib playlists seed-upgrade-decisions --before backups/library_copy.json --playlist "MASTER 1"

# Inspect saved decision memory
spotify-lib playlists upgrade-decisions

# Upgrade any smaller subset playlist offline using saved decisions + MASTER 1 as reference
spotify-lib --dry-run playlists sync-upgrades "Smaller Playlist" --from "MASTER 1"
spotify-lib playlists sync-upgrades "Smaller Playlist" --from "MASTER 1"
```

### 5. Split a Large Playlist Into Sub-Playlists (0 API Calls Offline)
```bash
# Preview splitting by release decade, artist, macro-genre, or mood
spotify-lib --dry-run playlists split "MASTER 1" --by decade
spotify-lib --dry-run playlists split "MASTER 1" --by artist --min-tracks 15 --other-bucket "Other Artists"
spotify-lib --dry-run playlists split "MASTER 1" --by genre --min-tracks 20
spotify-lib --dry-run playlists split "MASTER 1" --by mood

# Optional: enrich uncached artist genres safely online (top-frequency artists first, cached in SQLite)
spotify-lib --online --dry-run playlists split "MASTER 1" --by genre --fetch-artist-genres --max-api-calls 500

# Optional: use real audio features (Energy, Valence, BPM) from an Exportify CSV
spotify-lib --dry-run playlists split "MASTER 1" --by mood --metadata-csv exportify.csv

# Custom multi-criteria JSON rules (generate template, edit, then split offline)
spotify-lib playlists split --write-sample-rules reviews/master1_rules.json
spotify-lib playlists split "MASTER 1" --rules reviews/master1_rules.json --existing replace
```

### 6. Check Live API Health & Rolling 24h Budget
```bash
# Check local rolling-24h API call usage & active lockouts (0 API calls)
spotify-lib budget status

# Live-probe every Spotify bucket (1 call each, no retries) to check for 429 lockouts
spotify-lib --online api-status

# Adjust or reset local budget ceilings
spotify-lib budget set search 680
spotify-lib budget reset --lockouts-only
```

---

## Setup

### 1. Create a Spotify Developer App
1. Open the [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) and create an app.
2. Add a Redirect URI (e.g., `http://127.0.0.1:8888/callback`).
3. Copy your **Client ID** and **Client Secret**.

### 2. Configure Credentials
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```
```env
SPOTIPY_CLIENT_ID=your_spotify_client_id
SPOTIPY_CLIENT_SECRET=your_spotify_client_secret
SPOTIPY_REDIRECT_URI=http://127.0.0.1:8888/callback

# Optional overrides
# SPOTIFY_CACHE_PATH=.spotify_cache
# SPOTIFY_MARKET=US
```
On your first `--online` command, Spotipy opens a browser window for OAuth authorization and saves the token in `.spotify_cache` (gitignored).

### 3. Run Without Installing (Zero-Install) or Install Editable
Dependencies: Python 3.10+, `spotipy`, `click`, `python-dotenv` (optional: `rich` for styled tables & progress bars).

**Zero-install (recommended for WSL2 / conda / direct checkout):**
```bash
export PYTHONPATH="/path/to/spotify/src"
alias spotify-lib='python3 -m spotify_library'
```

**Or install in a virtualenv:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 4. Shell Tab Completion (Bash / Zsh)
Autocompletes commands, flags, **and playlist / artist / album names directly from your offline backup with 0 API calls**:
```bash
# Add to ~/.bashrc (after PYTHONPATH / alias lines):
eval "$(python3 -m spotify_library completion bash)"

# Or for zsh (~/.zshrc):
eval "$(python3 -m spotify_library completion zsh)"
```

---

## Offline Mode & Local State Files

All commands default to **offline mode** against the newest snapshot in `./backups/` (e.g., `backups/library.json`). Pass `--backup PATH` to target a specific file, `--dry-run` to preview without writing, or `--online` (or `SPOTIFY_OFFLINE=0`) to talk to live Spotify.

| Path | Purpose | Override Env Var / Flag |
|---|---|---|
| `backups/library.json` | Offline library snapshot (gitignored) | `SPOTIFY_BACKUP_PATH`, `SPOTIFY_BACKUP_DIR`, `--backup` |
| `reviews/*.json` | Saved album-upgrade scan checkpoints & review queues (gitignored) | `--save-review`, `--from-review` |
| `~/.cache/spotify-library/api_budget.sqlite` | Persistent rolling-24h API budget & 429 lockout ledger | `SPOTIFY_BUDGET_DB`, `--budget-db` |
| `~/.cache/spotify-library/upgrade_cache.sqlite` | 30-day SQLite cache for searches, artist albums, album tracks, and artist genres | `--cache-file` / `--cache-db` |
| `~/.cache/spotify-library/upgrade_decisions.json` | Persistent global album-upgrade approvals & declines | `SPOTIFY_UPGRADE_DECISIONS_PATH`, `--decisions-file` |
| `~/.cache/spotify-library/completion_index.json` | Lightweight cache for instant shell tab completion | `SPOTIFY_COMPLETION_CACHE` |

---

## Spotify Personal API Limits & Quota Protection

Spotify's Personal Web API enforces both a **30-second sliding burst window** and **independent rolling 24-hour per-bucket quotas**. `spotify-lib` protects your account with two layers:

1. **Per-session throttling (`--throttle`, `--min-interval 0.4`, `--quota-limit 60`):** Smooths burst traffic, retries short burst 429s up to 3 times, and aborts immediately on `QUOTA_EXCEEDED` or `Retry-After > 60s` without hanging.
2. **Cross-process rolling-24h SQLite ledger (`budget.py`):** Tracks every live call across CLI runs and scheduled scripts against empirically calibrated safe defaults (~95% of measured Spotify Personal API ceilings):

| Bucket | Endpoints Covered | Measured 24h Ceiling | Default Safe Limit |
|---|---|---:|---:|
| `artist_albums` | `GET /artists/{id}/albums` | 100 | **95** |
| `catalog` | `GET /albums/{id}/tracks`, `/albums/{id}`, `/artists/{id}`, `/tracks/{id}` | 600 | **580** |
| `search` | `GET /search` | 700 | **680** |
| `playlists` | `GET/POST/PUT/DELETE /me/playlists`, `/playlists/{id}/items` | 800 | **780** |
| `library` | `GET/PUT/DELETE /me/tracks`, `/me/library`, `/me` | 800 | **780** |
| `other` | Any other endpoint | — | **200** |

To re-measure limits on your own account, use `scripts/calibrate_api_buckets.py` (always supports `--dry-run`):
```bash
PYTHONPATH=src python3 scripts/calibrate_api_buckets.py --dry-run --bucket playlists
```

---

## Scheduled Batch Scanning (`scripts/upgrade_playlist_batch.py`)

For multi-thousand-track playlists, run `scripts/upgrade_playlist_batch.py` hourly via cron or Windows Task Scheduler (WSL2). It uses a non-blocking `.lock` file, a `.cooldown.json` 429 backoff file, a `.lastrun.json` spacing gate, and saves checkpoints atomically after every run (or on 429 / Ctrl-C):

```bash
# Example hourly cron / Task Scheduler command (runs at most once every 25h, max 650 calls/run):
PYTHONPATH=/path/to/spotify/src /home/jrr/anaconda3/bin/python \
  /path/to/spotify/scripts/upgrade_playlist_batch.py \
  --playlist "MASTER 1" \
  --review-file /path/to/spotify/reviews/master1_pass1.json \
  --min-hours-between-runs 25 \
  --max-api-calls 650 \
  --max-current-tracks 6 \
  --no-check-artist-albums
```

Once a batch completes (or during scanning), apply proposals offline:
```bash
spotify-lib playlists upgrade-albums --from-review reviews/master1_pass1.json
```

---

## CLI Command Reference

Global options (place **before** the subcommand):
`--offline / --online`, `--backup PATH`, `--dry-run`, `--read-only`, `--json`, `--market CODE`, `--env-file PATH`, `--no-progress`, `--quota / --no-quota`, `--throttle / --no-throttle`, `--min-interval FLOAT`, `--session-quota INT`, `--daily-budget / --no-daily-budget`, `--budget-db PATH`.

- **Overview & Quota:** `summary`, `api-status`, `budget status`, `budget set <bucket> <limit>`, `budget reset`
- **Playlists:** `playlists list`, `show`, `create`, `update`, `add-items`, `remove-items`, `deduplicate`, `sort`, `merge`, `diff`, `unavailable`, `upgrade-albums`, `sync-upgrades`, `seed-upgrade-decisions`, `upgrade-decisions`, `split`, `push`, `copy-liked`, `follow`, `unfollow`, `export-csv`
- **Library Items:** `tracks list|add|remove|export-csv`, `albums list|tracks|add|remove`, `artists list|follow|unfollow`, `shows list|add|remove`, `episodes list|add|remove`, `audiobooks list|add|remove`
- **Search & Backup:** `search <type> <query>`, `backup export <path>`, `backup refresh-playlist <playlist>`, `backup diff <path>`, `backup restore <path>`, `completion bash|zsh`

---

## Python SDK Quickstart

```python
from spotify_library import SpotifyLibrary

# Offline (0 API calls, atomically persists mutations to backups/library.json)
with SpotifyLibrary.from_backup() as lib:
    print(lib.summary())
    lib.playlists.deduplicate("MASTER 1", keep="oldest")
    lib.playlists.split("MASTER 1", by="decade", dry_run=True)

# Live Spotify API (uses .env credentials + rolling 24h budget ledger)
with SpotifyLibrary.from_env(progress=True) as live:
    live.backup.export_json("backups/library.json")
    live.playlists.push_from_backup("MASTER 1")
```

See [examples/quickstart.py](examples/quickstart.py) and [examples/playlist_cleanup.py](examples/playlist_cleanup.py) for runnable examples.

---

## Running Tests

All unit tests run completely offline against an in-memory `FakeSpotipy` client:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -q
```
