"""Example workflow: back up your library, deduplicate owned playlists, and build an artist playlist."""

from spotify_library import SpotifyLibrary


def main() -> None:
    # Start with dry_run=True to preview all changes safely; set dry_run=False to apply.
    lib = SpotifyLibrary.from_env(dry_run=True)

    # 1. Take a full JSON backup before modifying anything
    backup_path = lib.backup.export_json("backups/library_snapshot.json")
    print(f"Saved backup to {backup_path}")

    # 2. Deduplicate every playlist you own
    for playlist in lib.playlists.list(owned_only=True):
        result = lib.playlists.deduplicate(playlist.id, keep="first")
        if result.count:
            print(
                f"{'[DRY RUN] ' if result.dry_run else ''}"
                f"Removed {result.count} duplicate(s) from '{playlist.name}'"
            )

    # 3. Copy Liked Songs matching an artist into a brand-new playlist
    result = lib.playlists.copy_saved_tracks(
        new_name="Liked Songs — Daft Punk",
        artist="Daft Punk",
        public=False,
    )
    print(f"Copy result: {result}")


if __name__ == "__main__":
    main()
