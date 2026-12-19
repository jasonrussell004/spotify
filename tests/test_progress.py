"""Tests for progress bars across paginated API calls, batch mutations, backups, offline mode, and CLI."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from click.testing import CliRunner

from spotify_library import (
    NullProgressReporter,
    PlainProgressReporter,
    SpotifyLibrary,
    create_progress_reporter,
)
from spotify_library.cli import cli
from tests.cli_helpers import capture_cli_tables
from tests.fake_spotipy import FakeSpotipy, make_artist, make_track


@dataclass
class RecordedTask:
    description: str
    total: int | None
    completed: int = 0

    def advance(self, amount: int = 1) -> None:
        self.completed += amount

    def update(
        self,
        *,
        completed: int | None = None,
        total: int | None = None,
        description: str | None = None,
    ) -> None:
        if completed is not None:
            self.completed = completed
        if total is not None:
            self.total = total
        if description is not None:
            self.description = description


class RecordingProgressReporter:
    def __init__(self) -> None:
        self.tasks: list[RecordedTask] = []

    @contextmanager
    def task(
        self,
        description: str,
        *,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[RecordedTask]:
        rec = RecordedTask(description=description, total=total)
        self.tasks.append(rec)
        yield rec


class TestProgressReporting(unittest.TestCase):
    def test_plain_progress_reporter_renders_bar(self) -> None:
        buf = io.StringIO()
        reporter = create_progress_reporter(True, stream=buf)
        self.assertIsInstance(reporter, PlainProgressReporter)

        with reporter.task("Syncing tracks", total=4, unit="tracks") as task:
            for _ in range(4):
                task.advance(1)

        output = buf.getvalue()
        self.assertIn("Syncing tracks", output)
        self.assertIn("4/4 tracks (100%)", output)
        self.assertIsInstance(create_progress_reporter(False), NullProgressReporter)

    def test_progress_tracks_pagination_batches_backup_and_offline(self) -> None:
        sp = FakeSpotipy()
        recorder = RecordingProgressReporter()
        lib = SpotifyLibrary(sp, progress=recorder)

        track_ids = [f"t{i:03d}" for i in range(65)]
        for tid in track_ids:
            sp.catalog_tracks[tid] = make_track(tid, name=f"Track {tid}", artist="Artist")
        artist_ids = [f"a{i:03d}" for i in range(15)]
        for aid in artist_ids:
            sp.catalog_artists[aid] = make_artist(aid, name=f"Artist {aid}")

        # Batched mutations
        lib.tracks.add(track_ids)
        lib.artists.follow(artist_ids)

        # Paginated reads
        fetched_tracks = lib.tracks.list()
        fetched_artists = lib.artists.list()
        self.assertEqual(len(fetched_tracks), 65)
        self.assertEqual(len(fetched_artists), 15)

        pl = lib.playlists.create("Long Mix")
        lib.playlists.add_items(pl.id, track_ids[:20])

        # Verify tracked tasks and exact discovered totals
        by_desc = {t.description: t for t in recorder.tasks}
        self.assertIn("Add saved tracks", by_desc)
        self.assertEqual(by_desc["Add saved tracks"].completed, 65)
        self.assertIn("Fetching saved tracks", by_desc)
        self.assertEqual(by_desc["Fetching saved tracks"].total, 65)
        self.assertEqual(by_desc["Fetching saved tracks"].completed, 65)
        self.assertIn("Fetching followed artists", by_desc)
        self.assertEqual(by_desc["Fetching followed artists"].total, 15)
        self.assertEqual(by_desc["Fetching followed artists"].completed, 15)
        self.assertIn("Adding playlist items", by_desc)
        self.assertEqual(by_desc["Adding playlist items"].completed, 20)

        # Backup JSON + CSV + Offline load & save progress
        with tempfile.TemporaryDirectory() as tmp:
            snap_path = Path(tmp) / "library.json"
            csv_path = Path(tmp) / "tracks.csv"
            recorder.tasks.clear()

            lib.backup.export_json(snap_path)
            lib.backup.export_tracks_csv(csv_path)

            descriptions = [t.description for t in recorder.tasks]
            self.assertTrue(any("Writing snapshot" in d for d in descriptions))
            self.assertTrue(any("Writing tracks CSV" in d for d in descriptions))

            offline_recorder = RecordingProgressReporter()
            offline = SpotifyLibrary.from_backup(snap_path, progress=offline_recorder)
            offline.tracks.remove(["t000"])
            offline_descs = [t.description for t in offline_recorder.tasks]
            self.assertTrue(any("Loading offline backup" in d for d in offline_descs))
            self.assertTrue(any("Saving offline backup" in d for d in offline_descs))

    def test_cli_json_stays_clean_and_no_progress_flag_works(self) -> None:
        sp = FakeSpotipy()
        sp.catalog_tracks["t1"] = make_track("t1", name="Song 1", artist="Daft Punk")
        live = SpotifyLibrary(sp)
        live.tracks.add(["t1"])

        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            snap = live.backup.export_json(Path(tmp) / "library.json")

            # --json disables progress by default so stdout is pure JSON
            res_json = runner.invoke(
                cli,
                ["--json", "--backup", str(snap), "tracks", "list"],
                catch_exceptions=False,
            )
            self.assertEqual(res_json.exit_code, 0)
            parsed = json.loads(res_json.output)
            self.assertEqual(len(parsed), 1)

            # --no-progress works cleanly for non-JSON commands
            with capture_cli_tables() as tables:
                res_plain = runner.invoke(
                    cli,
                    ["--no-progress", "--backup", str(snap), "summary"],
                    catch_exceptions=False,
                )
            self.assertEqual(res_plain.exit_code, 0)
            self.assertEqual(len(tables), 1)
            summary_rows = dict(
                zip(tables[0].column_values("Section"), tables[0].column_values("Count"))
            )
            self.assertEqual(summary_rows.get("Saved Tracks (Liked Songs)"), "1")

    def test_rich_progress_removes_completed_nested_tasks(self) -> None:
        try:
            from rich.console import Console
        except ImportError:
            self.skipTest("rich is not installed")

        from spotify_library.progress import RichProgressReporter

        reporter = RichProgressReporter()
        reporter._console = Console(file=io.StringIO(), force_terminal=True, width=100)

        max_live_tasks = 0
        with reporter.task("Outer loop", total=50) as outer:
            assert reporter._active_progress is not None
            self.assertEqual(len(reporter._active_progress.tasks), 1)
            for _ in range(50):
                with reporter.task("Inner step A", total=1) as inner_a:
                    max_live_tasks = max(max_live_tasks, len(reporter._active_progress.tasks))
                    inner_a.advance(1)
                self.assertEqual(len(reporter._active_progress.tasks), 1)
                with reporter.task("Inner step B", total=1) as inner_b:
                    max_live_tasks = max(max_live_tasks, len(reporter._active_progress.tasks))
                    inner_b.advance(1)
                self.assertEqual(len(reporter._active_progress.tasks), 1)
                outer.advance(1)

        self.assertEqual(max_live_tasks, 2)
        self.assertIsNone(reporter._active_progress)


if __name__ == "__main__":
    unittest.main()
