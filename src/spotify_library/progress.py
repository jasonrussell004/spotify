"""Progress bar abstractions with Rich support, plain-text fallback, and a no-op reporter."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol, TextIO, runtime_checkable


@runtime_checkable
class ProgressTask(Protocol):
    """Handle for updating a single active progress bar."""

    def advance(self, amount: int = 1) -> None: ...

    def update(
        self,
        *,
        completed: int | None = None,
        total: int | None = None,
        description: str | None = None,
    ) -> None: ...


@runtime_checkable
class ProgressReporter(Protocol):
    """Interface for reporting progress across long API and local operations."""

    @contextmanager
    def task(
        self,
        description: str,
        *,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[ProgressTask]: ...


class _NullTask:
    def advance(self, amount: int = 1) -> None:
        return None

    def update(
        self,
        *,
        completed: int | None = None,
        total: int | None = None,
        description: str | None = None,
    ) -> None:
        return None


class NullProgressReporter:
    """No-op progress reporter used when progress output is disabled."""

    @contextmanager
    def task(
        self,
        description: str,
        *,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[ProgressTask]:
        yield _NullTask()

    def log(self, message: str) -> None:
        try:
            sys.stderr.write(message + "\n")
            sys.stderr.flush()
        except OSError:
            pass


class _PlainTask:
    def __init__(
        self,
        description: str,
        *,
        total: int | None,
        unit: str,
        stream: TextIO,
        bar_width: int = 24,
    ) -> None:
        self.description = description
        self.total = total
        self.unit = unit
        self.completed = 0
        self._stream = stream
        self._bar_width = bar_width
        self._started = time.monotonic()
        self._last_render = 0.0
        self._last_len = 0
        self._render(force=True)

    def advance(self, amount: int = 1) -> None:
        self.completed += amount
        self._render()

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
        self._render()

    def _render(self, *, force: bool = False, final: bool = False) -> None:
        now = time.monotonic()
        if not force and not final and (now - self._last_render) < 0.05:
            return
        self._last_render = now
        elapsed = max(0.0, now - self._started)

        if self.total is not None and self.total > 0:
            ratio = min(1.0, max(0.0, self.completed / self.total))
            filled = int(round(ratio * self._bar_width))
            bar = "#" * filled + "-" * (self._bar_width - filled)
            pct = int(round(ratio * 100))
            body = (
                f"{self.description} [{bar}] "
                f"{self.completed}/{self.total} {self.unit} ({pct:3d}%) [{elapsed:0.1f}s]"
            )
        else:
            body = f"{self.description} ... {self.completed} {self.unit} [{elapsed:0.1f}s]"

        pad = " " * max(0, self._last_len - len(body))
        self._last_len = 0 if final else len(body)
        end = "\n" if final else ""
        try:
            self._stream.write(f"\r{body}{pad}{end}")
            self._stream.flush()
        except OSError:
            pass

    def finish(self) -> None:
        self._render(force=True, final=True)


class PlainProgressReporter:
    """Zero-dependency terminal progress bar rendered to stderr."""

    def __init__(self, stream: TextIO | None = None, *, bar_width: int = 24) -> None:
        self._stream = stream or sys.stderr
        self._bar_width = bar_width
        self._active_task: _PlainTask | None = None

    @contextmanager
    def task(
        self,
        description: str,
        *,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[ProgressTask]:
        previous = self._active_task
        if previous is not None:
            try:
                self._stream.write("\n")
                self._stream.flush()
            except OSError:
                pass
        task = _PlainTask(
            description,
            total=total,
            unit=unit,
            stream=self._stream,
            bar_width=self._bar_width,
        )
        self._active_task = task
        try:
            yield task
        finally:
            task.finish()
            self._active_task = previous
            if previous is not None:
                previous._render(force=True)

    def log(self, message: str) -> None:
        try:
            prefix = "\n" if self._active_task is not None else ""
            self._stream.write(f"{prefix}{message}\n")
            self._stream.flush()
            if self._active_task is not None:
                self._active_task._render(force=True)
        except OSError:
            pass


class _RichTaskAdapter:
    def __init__(self, progress: Any, task_id: Any) -> None:
        self._progress = progress
        self._task_id = task_id

    def advance(self, amount: int = 1) -> None:
        self._progress.advance(self._task_id, amount)

    def update(
        self,
        *,
        completed: int | None = None,
        total: int | None = None,
        description: str | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if completed is not None:
            kwargs["completed"] = completed
        if total is not None:
            kwargs["total"] = total
        if description is not None:
            kwargs["description"] = description
        if kwargs:
            self._progress.update(self._task_id, **kwargs)


class RichProgressReporter:
    """Rich-powered live progress bars rendered cleanly to stderr.

    Supports nested tasks (e.g. a full backup running inner paginated fetches)
    by sharing a single live ``rich.progress.Progress`` instance while active.
    """

    def __init__(self, *, transient: bool = False) -> None:
        from rich.console import Console  # type: ignore[import-not-found]
        from rich.progress import (  # type: ignore[import-not-found]
            BarColumn,
            MofNCompleteColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        self._console = Console(stderr=True)
        self._transient = transient
        self._progress_cls = Progress
        self._columns = (
            SpinnerColumn(),
            TextColumn("{task.description}", style="progress.description", markup=False),
            BarColumn(),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
        )
        self._active_progress: Any = None
        self._depth = 0

    @contextmanager
    def task(
        self,
        description: str,
        *,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[ProgressTask]:
        started_progress = False
        task_id: Any = None
        self._depth += 1
        try:
            if self._active_progress is None:
                progress = self._progress_cls(
                    *self._columns,
                    console=self._console,
                    transient=self._transient,
                )
                progress.start()
                self._active_progress = progress
                started_progress = True

            task_id = self._active_progress.add_task(description, total=total)
            adapter = _RichTaskAdapter(self._active_progress, task_id)
            yield adapter
        finally:
            self._depth = max(0, self._depth - 1)
            if self._depth > 0 and self._active_progress is not None and task_id is not None:
                # Remove completed nested child tasks so long outer loops
                # (e.g. hundreds of playlist swaps) don't accumulate hundreds
                # of finished bars and cause quadratic Rich redraws.
                self._active_progress.remove_task(task_id)
            elif (self._depth == 0 or started_progress) and self._active_progress is not None:
                self._active_progress.stop()
                self._active_progress = None

    def log(self, message: str) -> None:
        if self._active_progress is not None:
            self._active_progress.console.print(message, markup=False)
        else:
            self._console.print(message, markup=False)


def create_progress_reporter(
    progress: bool | ProgressReporter = True,
    *,
    stream: TextIO | None = None,
) -> ProgressReporter:
    """Resolve a bool or custom reporter into a concrete ``ProgressReporter``.

    Uses ``RichProgressReporter`` when ``rich`` is installed and no custom
    ``stream`` is forced, falling back to ``PlainProgressReporter``.
    """
    if isinstance(progress, ProgressReporter):
        return progress
    if not progress:
        return NullProgressReporter()
    if stream is None:
        try:
            return RichProgressReporter()
        except ImportError:
            pass
    return PlainProgressReporter(stream=stream)
