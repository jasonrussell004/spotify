# AGENTS.md — Guidelines for AI Coding Agents

This file captures the workflow rules, architectural invariants, API constraints, and UI conventions for `jasonrussell004/spotify` (`spotify-library`). Follow these rules on every change.

---

## 1. Git Branch & Workflow Rules (STRICT)

- **Branch convention:** Always work on, commit to, and push **only** to **`feature/dev`** (`origin/feature/dev`).
- **NEVER push to `master`:** The repository owner works on `master` and merges manually via `git fetch && git merge origin/feature/dev`.
- **Sync first:** Before starting new work, verify `git branch --show-current` is `feature/dev` and sync cleanly with `origin/feature/dev` (or `origin/master` if ahead).
- **Test before pushing:** Never commit or push until the full unit test suite and syntax check pass:
  ```bash
  PYTHONPATH=src python3 -m unittest discover -s tests -q
  python3 -m py_compile $(git diff --name-only -- '*.py')
  ```
- **Never commit secrets or user data:** `.env`, `.spotify_cache*`, `backups/`, `reviews/`, and `*.backup.json` are gitignored and must stay out of git.

---

## 2. Environment & Zero-Install Conventions

- **Zero-install repository:** The repo is regularly run directly from the source tree without `pip install` (e.g., via `PYTHONPATH=src` on WSL2 / conda). Keep imports relative inside `src/spotify_library/` and keep `scripts/*.py` bootstrapping `_REPO_ROOT / "src"` onto `sys.path`.
- **Minimal runtime dependencies:** Core dependencies are strictly `spotipy`, `click`, and `python-dotenv` (Python >= 3.10). Do **not** introduce new third-party dependencies for stdlib-solvable problems (`sqlite3`, `json`, `csv`, `fcntl`, `urllib.parse`, `datetime`, `email.utils`, etc.).
- **Optional `rich`:** `rich` is optional and may not be installed in test or user environments (`tests/test_progress.py` skips 1 rich-only test when absent). Every table and progress reporter must have a clean plain-text fallback.

---

## 3. Codebase Map

| Path | Responsibility |
|---|---|
| `src/spotify_library/auth.py` | `.env` loader (dotenv + stdlib fallback), `SpotifyAuthConfig`, OAuth scopes, Spotipy client builder |
| `src/spotify_library/budget.py` | Rolling-24h per-bucket SQLite `DailyBudgetLedger` + cross-process 429 lockout store |
| `src/spotify_library/quota.py` | 30s sliding-window `QuotaTracker`, `QuotaTrackingProxy`, Retry-After parsing, 429/5xx retry policy |
| `src/spotify_library/cache.py` | 30-day SQLite `UpgradeLookupCache` (searches, artist albums, album tracks, artist genres) |
| `src/spotify_library/decisions.py` | Persistent file-locked JSON `UpgradeDecisionStore` + pre/post-backup diff swap extractor |
| `src/spotify_library/splitter.py` | Offline-first playlist splitting/categorization engine (15 modes, macro-genres, moods, CSV & JSON rules) |
| `src/spotify_library/offline.py` | `OfflineSpotipyClient` operating on `backups/library.json` (with `deferred_save`, `register_track`, `replace_playlist_item_at`, `preserve_playlist_timestamps`, Personal API routing) |
| `src/spotify_library/client.py` | `SpotifyLibrary` facade, resource ownership + `close()` / context manager, `api_status()` |
| `src/spotify_library/models.py` | Typed dataclasses (`Track`, `Album`, `Artist`, `Playlist`, `PlaylistItem`, `AlbumUpgradeProposal`, etc.) |
| `src/spotify_library/utils.py` | ID/URI/URL parsing, batch chunking, `atomic_write_text`, track name normalization & edition stripping |
| `src/spotify_library/progress.py` | `RichProgressReporter`, `PlainProgressReporter`, `NullProgressReporter` (all output on `stderr`) |
| `src/spotify_library/cli.py` | `spotify-lib` Click CLI, `CLIContext` (auto-closes owned library via `ctx.call_on_close`), shell tab completion |
| `src/spotify_library/managers/` | Domain managers inheriting from `BaseManager` (`playlists.py`, `backup.py`, `tracks.py`, `albums.py`, `artists.py`, `shows.py`, `episodes.py`, `audiobooks.py`, `search.py`) |
| `scripts/upgrade_playlist_batch.py` | Scheduled rate-limit-safe batch scanner/applier for huge playlists |
| `scripts/calibrate_api_buckets.py` | Safe empirical Spotify Personal API 24h bucket calibrator |
| `tests/` | Offline `unittest` suite using `FakeSpotipy` (`tests/fake_spotipy.py`) |

---

## 4. Spotify Personal API Constraints & Calibrated Quotas

Respect these real-world Spotify Personal API rules in all code and defaults:

1. **5 real rolling-24h server buckets** (enforced in `src/spotify_library/budget.py`):
   - `artist_albums`: 100/24h measured → **95** safe default (`GET /artists/{id}/albums`)
   - `catalog`: 600/24h measured → **580** safe default (shared across `/albums/{id}/tracks`, `/albums/{id}`, `/artists/{id}`, `/tracks/{id}`)
   - `search`: 700/24h measured → **680** safe default (`GET /search`)
   - `playlists`: 800/24h measured → **780** safe default (shared across `/me/playlists`, `/playlists/{id}/items`)
   - `library`: 800/24h measured → **780** safe default (shared across `/me/tracks`, `/me/library`, `/me`)
   - Legacy aliases (`playlist_items`, `profile`, `saved_tracks`, `album_tracks`) normalize via `BUCKET_ALIASES`.
2. **`api-status` defaults:** Artist Fox Stevenson (`2BQWHuvxG4kMYnfghdaCIy`), playlist Fox Stevenson Complete Collection (`5598jjd11zLOzDSs95F4Ws`), with `artist_albums` enabled by default. Probes must run with `max_server_error_retries = 0`, `throttle = False`, `bypass_lockouts = True`, and always restore tracker settings in `finally:`.
3. **Never auto-retry non-idempotent writes on 5xx:** `playlist_add_items`, `playlist_reorder_items`, `playlist_remove_specific_occurrences_of_items`, `user_playlist_create`, `_post`, reorder `_put` (`range_start`), and position-based `_delete` must never retry on 5xx (risk of duplicating or shifting tracks).
4. **Restricted / editorial endpoints:**
   - `/audio-features` returns HTTP 403 on Personal/Dev-mode apps — never depend on it for core workflows; use offline cues or user-supplied CSVs (e.g., Exportify).
   - Spotify editorial playlists (e.g., Discover Weekly) return HTTP 404 on Personal tier item reads — skip gracefully and preserve `total_tracks` + `items_unavailable_reason` across offline round-trips.
5. **Offline parity:** Any new Personal API endpoint routed through `self._sp._get/_post/_put/_delete` must also be handled in `OfflineSpotipyClient` (`offline.py`) so offline mode and `SpotifyLibrary(..., personal_api=True)` stay in sync.

---

## 5. Code Stability, Data Safety & Backward Compatibility

- **Backward compatibility is mandatory:** Existing `backups/library.json`, `reviews/*.json`, `api_budget.sqlite`, `upgrade_cache.sqlite`, `upgrade_decisions.json`, and `completion_index.json` files must keep loading cleanly without destructive migrations.
- **Atomic writes & locking:**
  - Persist JSON/text files via `atomic_write_text()` (temp file in same directory + `os.replace`) so crashes/Ctrl-C never leave truncated files.
  - Use advisory `fcntl.flock` locks (gracefully degraded to `None` when `fcntl` is unavailable) on files shared between interactive CLI runs and scheduled batch runs (`reviews/*.json.lock`, `upgrade_decisions.json.lock`).
- **SQLite discipline:**
  - Always wrap writes in `with self._conn:` transactions so failed writes roll back cleanly.
  - Set `PRAGMA busy_timeout=5000` and wrap `PRAGMA journal_mode=WAL` in `try/except sqlite3.OperationalError` (WSL2 `/mnt/c` DrvFs does not support WAL).
  - Close SQLite connections on `__init__` failure and on exit (`SpotifyLibrary.close()`, `CLIContext.close()` via `ctx.call_on_close`, `ExitStack` / `try...finally` in scripts). Only close resources owned by the instance — never close caller-injected `DailyBudgetLedger` or `SpotifyLibrary` objects.
- **Offline performance & metadata fidelity:**
  - Wrap multi-step offline mutations in `with self._library.deferred_save():` so hundreds of edits trigger a single `library.json` write, and keep `_pending_save = True` until `atomic_write_text` actually succeeds.
  - Preserve full track metadata (`register_track()` / `replace_playlist_item_at()`) and original `added_at` timestamps (`preserve_playlist_timestamps()`) during offline swaps/splits/merges.
- **Timestamp handling:** Always compare/sort ISO-8601 timestamps with `BaseManager._timestamp_sort_key` (instant-aware `datetime.fromisoformat`), never naive string comparisons (backups mix Spotify `...Z` and offline `...+00:00` microsecond timestamps).
- **Fail fast before API calls:** Validate arguments (`sort_by`, `keep`, `existing_policy`, `min_tracks`, negative positions, `limit <= 0`, mismatched `--playlist` vs review file) **before** issuing any Spotify API call.
- **Error propagation & cache hygiene:**
  - Never swallow `AuthenticationError`, `RateLimitError`, or `DailyBudgetExceededError` in fallback loops.
  - Never cache empty/zero results on transient HTTP/network failures in `UpgradeLookupCache` or in-memory caches.
  - Guard all cursor/offset pagination loops against cyclic cursors (`seen_cursors`) and stalled offsets.
- **Test isolation:** Never let unit tests touch the developer's real `~/.cache/spotify-library/` files. When `CLIContext` receives an injected `library` (or batch script receives an injected `live_lib`), do not open default user cache/decision files unless an explicit path flag (`--cache-file`, `--decisions-file`, etc.) was passed. Always add regression tests in `tests/` for every new feature or bug fix.

---

## 6. User Interface & CLI Conventions

- **Offline by default:** Every CLI command operates on `backups/library.json` unless `--online` is passed.
- **Safe previews & scripting:**
  - Every mutating command must support `--dry-run` (showing exact planned actions with 0 writes).
  - Every command must support `--json` (emitting clean JSON on `stdout`, suppressing progress bars, quota lines, and interactive prompts).
  - Send progress bars, quota lines, and warnings to `stderr`, never polluting `stdout`.
- **Rich table safety:** Always instantiate `Console(markup=False)` when printing Rich tables so square brackets in track/album/playlist names (e.g., `Song [VIP Mix]`) render literally instead of being parsed as Rich markup tags.
- **Path handling:** Always call `.expanduser()` on user-provided file/directory paths so `~` works consistently.
- **Album-upgrade UX invariants:**
  - Exclude compilation albums (`--exclude-compilations`) by default across scans, `--from-review`, decision recall, and `sync-upgrades`.
  - Display `::` between track title and album name in review prompts (`Track Name :: Album Name`).
  - Support `[q]` in interactive prompts to defer remaining items (`DEFER_UPGRADE_REVIEW`) without recording them as declined or pruning them from review files.
  - Auto-prune resolved items (completed, explicitly declined, recalled skips, stale, filtered compilations) from `--from-review` JSONs while preserving scan checkpoints (`last_scanned_position`, `total_playlist_items`, `scan_complete`).
  - Persistent decision memory (`--decisions` / `--no-decisions`) is **enabled by default** and always manually toggleable off.
