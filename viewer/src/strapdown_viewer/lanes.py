"""Which state something is in over time, and when nothing was heard of it."""

from collections.abc import Sequence

import numpy as np

from strapdown_viewer.geometry import Array

SILENT = "silent"
"""The state of a lane of which nothing is heard."""

LEARNED_FROM = 50
"""From how many messages a lane learns how often they come."""

SILENT_AFTER = 3.5
"""A lane is silent when nothing has come for this many of the usual intervals. One or two lost messages are common."""


class Lane:
    """Turns states at many times into the few changes between them."""

    def __init__(self) -> None:
        self._state: str | None = None
        self._last: float | None = None
        self._intervals: list[float] = []

    def add(self, times: Array, states: Sequence[str | None]) -> list[tuple[float, str | None]]:
        """The changes that these states make."""
        changes = []
        for time, state in zip(times.tolist(), states, strict=True):
            changes += self.wait_until(time)
            if self._last is None or state != self._state:
                changes.append((time, state))
            if self._last is not None and len(self._intervals) < LEARNED_FROM and time > self._last:
                self._intervals.append(time - self._last)
            self._state, self._last = state, time
        return changes

    def wait_until(self, now: float) -> list[tuple[float, str | None]]:
        """The change to `SILENT`, if by `now` nothing has come for too long. It counts from the last message on."""
        if self._last is None or self._state == SILENT or len(self._intervals) < 2:
            return []
        usual = float(np.median(self._intervals))
        if now - self._last <= SILENT_AFTER * usual:
            return []
        self._state = SILENT
        return [(self._last + usual, SILENT)]
