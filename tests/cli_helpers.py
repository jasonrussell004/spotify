"""Helpers for inspecting structured CLI table output without fragile string matching."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from unittest import mock

import spotify_library.cli as cli_mod


@dataclass(frozen=True)
class CapturedTable:
    """Structured arguments passed to ``spotify_library.cli._emit_table``."""

    title: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def column_values(self, column_name: str) -> list[str]:
        idx = self.columns.index(column_name)
        return [row[idx] for row in self.rows]

    def row_dicts(self) -> list[dict[str, str]]:
        return [dict(zip(self.columns, row)) for row in self.rows]


@contextmanager
def capture_cli_tables() -> Iterator[list[CapturedTable]]:
    """Capture ``_emit_table`` calls while still executing real Rich table rendering."""
    captured: list[CapturedTable] = []
    real_emit = cli_mod._emit_table

    def _recording_emit(
        title: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[str]],
    ) -> None:
        captured.append(
            CapturedTable(
                title=title,
                columns=tuple(columns),
                rows=tuple(tuple(row) for row in rows),
            )
        )
        real_emit(title, columns, rows)

    with mock.patch.object(cli_mod, "_emit_table", side_effect=_recording_emit):
        yield captured
