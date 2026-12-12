"""Quickstart example demonstrating viewing and modifying your Spotify library."""

from spotify_library import SpotifyLibrary


def main() -> None:
    # Loads SPOTIPY_CLIENT_ID, SPOTIPY_CLIENT_SECRET, SPOTIPY_REDIRECT_URI from .env
    lib = SpotifyLibrary.from_env()

    # 1. Inspect high-level library overview
    summary = lib.summary()
    print(f"Signed in as: {summary.user.display_name} ({summary.user.id})")
    print(
        f"Liked Songs: {summary.saved_tracks} | Albums: {summary.saved_albums} | "
        f"Artists: {summary.followed_artists} | Playlists: {summary.playlists}"
    )

    # 2. View & filter saved tracks
    recent_tracks = lib.tracks.list(limit=10)
    print("\nMost recent Liked Songs:")
    for saved in recent_tracks:
        print(f"  - {saved.track.name} — {saved.track.artists_display}")

    # 3. Search Spotify and preview adding a track (dry-run mode makes zero changes)
    matches = lib.search.tracks("Daft Punk Around the World", limit=3)
    if matches:
        with lib.dry_run_mode():
            preview = lib.tracks.add([matches[0]])
            print(f"\nDry-run preview: {preview}")

    # 4. List your playlists
    print("\nYour owned playlists:")
    for pl in lib.playlists.list(owned_only=True):
        print(f"  - {pl.name} ({pl.total_tracks} tracks) [{pl.id}]")


if __name__ == "__main__":
    main()
