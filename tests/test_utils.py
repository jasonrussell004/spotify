"""Unit tests for Spotify ID/URI/URL parsing, chunking, and formatting utilities."""

from __future__ import annotations

import unittest

from spotify_library.exceptions import InvalidSpotifyIDError
from spotify_library.models import SavedTrack, Track
from spotify_library.utils import (
    chunked,
    format_duration,
    normalize_id,
    normalize_ids,
    normalize_uri,
    parse_spotify_ref,
)


class TestUtils(unittest.TestCase):
    def test_parse_raw_id(self) -> None:
        entity, sid = parse_spotify_ref("4cOdK2wGLETKBW3PvgPWqT", expected_type="track")
        self.assertEqual(entity, "track")
        self.assertEqual(sid, "4cOdK2wGLETKBW3PvgPWqT")

    def test_parse_uri_and_legacy_playlist_uri(self) -> None:
        self.assertEqual(
            parse_spotify_ref("spotify:album:1ATL5GLyefJaxhQzSPVrLX"),
            ("album", "1ATL5GLyefJaxhQzSPVrLX"),
        )
        self.assertEqual(
            parse_spotify_ref("spotify:user:someone:playlist:37i9dQZF1DXcBWIGoYBM5M"),
            ("playlist", "37i9dQZF1DXcBWIGoYBM5M"),
        )

    def test_parse_urls_with_locale_and_query(self) -> None:
        url = "https://open.spotify.com/intl-en/track/4cOdK2wGLETKBW3PvgPWqT?si=abc123"
        self.assertEqual(normalize_id(url, expected_type="track"), "4cOdK2wGLETKBW3PvgPWqT")

        embed_url = "https://open.spotify.com/embed/playlist/37i9dQZF1DXcBWIGoYBM5M"
        self.assertEqual(
            normalize_id(embed_url, expected_type="playlist"),
            "37i9dQZF1DXcBWIGoYBM5M",
        )

    def test_parse_model_objects(self) -> None:
        track = Track(id="t123", name="Song", uri="spotify:track:t123")
        saved = SavedTrack(added_at="2026-01-01", track=track)
        self.assertEqual(normalize_id(track, expected_type="track"), "t123")
        self.assertEqual(normalize_id(saved, expected_type="track"), "t123")
        self.assertEqual(normalize_uri(saved, default_type="track"), "spotify:track:t123")

    def test_type_mismatch_raises(self) -> None:
        with self.assertRaises(InvalidSpotifyIDError):
            normalize_id("spotify:album:abc123", expected_type="track")

    def test_invalid_inputs_raise(self) -> None:
        for bad in ("", "   ", None, "https://example.com/track/abc", "spotify:local:a:b:c:12"):
            with self.assertRaises(InvalidSpotifyIDError):
                normalize_id(bad)

    def test_normalize_ids_deduplicates_preserving_order(self) -> None:
        refs = [
            "spotify:track:id1",
            "https://open.spotify.com/track/id2?si=xyz",
            "id1",
            "id3",
        ]
        self.assertEqual(normalize_ids(refs, expected_type="track"), ["id1", "id2", "id3"])

    def test_chunked(self) -> None:
        self.assertEqual(list(chunked([1, 2, 3, 4, 5], 2)), [[1, 2], [3, 4], [5]])
        with self.assertRaises(ValueError):
            list(chunked([1], 0))

    def test_format_duration(self) -> None:
        self.assertEqual(format_duration(0), "0:00")
        self.assertEqual(format_duration(65_000), "1:05")
        self.assertEqual(format_duration(3_661_000), "1:01:01")


if __name__ == "__main__":
    unittest.main()
