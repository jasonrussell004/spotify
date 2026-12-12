"""Tests for ShowsManager, EpisodesManager, and AudiobooksManager."""

from __future__ import annotations

import unittest

from spotify_library import SpotifyLibrary
from tests.fake_spotipy import FakeSpotipy, make_audiobook, make_episode, make_show


class TestShowsEpisodesAudiobooks(unittest.TestCase):
    def setUp(self) -> None:
        self.sp = FakeSpotipy()
        self.lib = SpotifyLibrary(self.sp)

    def test_shows_lifecycle(self) -> None:
        self.sp.catalog_shows["s1"] = make_show("s1", name="Tech Talk", publisher="Acme")
        self.sp.catalog_shows["s2"] = make_show("s2", name="History Hour", publisher="BBC")
        self.sp.catalog_show_episodes["s1"] = [
            make_episode("ep_a", name="Pilot", show_name="Tech Talk", show_id="s1")
        ]

        self.lib.shows.add(["s1", "spotify:show:s2"])
        self.assertEqual(self.lib.shows.count(), 2)
        self.assertTrue(self.lib.shows.is_saved("s1"))

        filtered = self.lib.shows.list(publisher="bbc")
        self.assertEqual([s.show.id for s in filtered], ["s2"])

        eps = self.lib.shows.episodes("s1")
        self.assertEqual([e.id for e in eps], ["ep_a"])

        self.lib.shows.remove(["s2"])
        self.assertFalse(self.lib.shows.is_saved("s2"))

    def test_episodes_lifecycle(self) -> None:
        self.sp.catalog_episodes["e1"] = make_episode("e1", name="AI Systems", show_name="Tech Talk")
        self.sp.catalog_episodes["e2"] = make_episode("e2", name="Roman Empire", show_name="History Hour")

        self.lib.episodes.add(["e1", "https://open.spotify.com/episode/e2"])
        self.assertEqual(self.lib.episodes.count(), 2)
        self.assertTrue(self.lib.episodes.is_saved("e2"))

        found = self.lib.episodes.list(show="history")
        self.assertEqual([e.episode.id for e in found], ["e2"])

        self.lib.episodes.remove(["e1"])
        self.assertEqual(self.lib.episodes.count(), 1)

    def test_audiobooks_fallback_lifecycle(self) -> None:
        self.sp.catalog_audiobooks["b1"] = make_audiobook("b1", name="Dune", author="Frank Herbert")
        self.sp.catalog_audiobooks["b2"] = make_audiobook("b2", name="Foundation", author="Isaac Asimov")

        self.lib.audiobooks.add(["b1", "spotify:audiobook:b2"])
        self.assertEqual(self.lib.audiobooks.count(), 2)
        self.assertTrue(self.lib.audiobooks.is_saved("b1"))

        by_author = self.lib.audiobooks.list(author="asimov")
        self.assertEqual([b.name for b in by_author], ["Foundation"])

        fetched = self.lib.audiobooks.get("b1")
        self.assertEqual(fetched.name, "Dune")

        self.lib.audiobooks.remove(["b1"])
        self.assertFalse(self.lib.audiobooks.is_saved("b1"))
        self.assertEqual(self.lib.audiobooks.count(), 1)


if __name__ == "__main__":
    unittest.main()
