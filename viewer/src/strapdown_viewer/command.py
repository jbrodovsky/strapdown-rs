"""The command `strapdown-view`, which another package can build on with a `Dashboard` of its own."""

import argparse
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import chain, islice
from pathlib import Path
from typing import BinaryIO

import rerun as rr

from strapdown_viewer.layout import Part, blueprint
from strapdown_viewer.log import POLL_SECONDS, CutShortError, LogError, being_written, check, is_local, read_batches
from strapdown_viewer.scene import Handler, Scene, Vehicle

CHUNKS_AT_ONCE = 256
"""How many chunks of a complete log are shown at once. That is 16 MiB."""


@dataclass(frozen=True)
class Dashboard:
    """What a program adds to the standard tabs, for the things that it logs itself."""

    name: str = "strapdown"
    """What the viewer calls the recordings."""
    handlers: Mapping[str, Handler] = field(default_factory=dict)
    """How to show a channel, such as `/extra/path`, better than as plots of its numbers."""
    tabs: Callable[[Vehicle], list[Part]] = lambda _: []
    """Tabs that come before the standard ones."""


def show(file: BinaryIO, recording: rr.RecordingStream, dashboard: Dashboard, *, follow: bool = False) -> None:
    """Send the log in `file` to `recording`, with a layout for what is in it.

    Raises a `LogError` if the file isn't a log, and a `CutShortError` if it isn't complete. All that
    could be read is shown.
    """
    scene = Scene(recording, dashboard.handlers, is_growing=follow, is_local=is_local(file, follow=follow))
    arranged: dict[int, set[str]] = {}
    batches = read_batches(file, follow=follow)
    at_once = 1 if follow else CHUNKS_AT_ONCE
    cut_short = None
    while cut_short is None:
        chunks = []
        try:
            # One by one, so that those before an error aren't lost.
            for chunk in islice(batches, at_once):
                chunks.append(chunk)
        except CutShortError as error:
            cut_short = error
        if not chunks:
            break
        scene.add(list(chain.from_iterable(chunks)))
        shown = {number: set(vehicle.shown) for number, vehicle in scene.vehicles.items()}
        # A new layout throws away what the user has arranged, so there is one only for something new.
        if shown != arranged:
            tabs = {number: dashboard.tabs(vehicle) for number, vehicle in scene.vehicles.items()}
            recording.send_blueprint(blueprint(scene, tabs))
            arranged = shown
    recording.flush()
    if cut_short is not None:
        raise cut_short
    if not scene.vehicles:
        raise LogError(f"{file.name}: the log has no start, so there is nothing to show")


def wait_for(path: Path) -> BinaryIO:
    """Wait until a log is being written that will be at `path`, and open it."""
    file = being_written(path)
    if file is None:
        print(f"Waiting for a program that writes {path}", file=sys.stderr)
    while file is None:
        time.sleep(POLL_SECONDS)
        file = being_written(path)
    return file


def run(dashboard: Dashboard, program: str, arguments: Sequence[str] | None = None) -> int:
    """Do what the command line says. Returns the exit code."""
    options = _parser(program).parse_args(arguments)
    recording = rr.RecordingStream(dashboard.name, recording_id=None)
    recording.send_recording_name(options.log.name)
    try:
        if options.follow:
            _open_viewer(recording, options)
            log = wait_for(options.log)
        else:
            log = _open_log(options.log)
            _open_viewer(recording, options)
        with log:
            show(log, recording, dashboard, follow=options.follow)
    except CutShortError as error:
        hint = "" if options.follow else " To follow a log that is still being written, add --follow."
        print(f"warning: {error}. All that comes before is shown.{hint}", file=sys.stderr)
    except LogError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        recording.flush()
    return 0


def main() -> None:
    """Run `strapdown-view`."""
    sys.exit(run(Dashboard(), "strapdown-view"))


def _open_log(path: Path) -> BinaryIO:
    """Open a log, or raise a `LogError` before there is a viewer for something that isn't one."""
    if not path.is_file():
        raise LogError(f"{path}: there is no such file")
    file = path.open("rb")
    try:
        check(file)
    except LogError:
        file.close()
        raise
    return file


def _open_viewer(recording: rr.RecordingStream, options: argparse.Namespace) -> None:
    if options.save:
        recording.save(options.save)
    elif options.connect:
        recording.connect_grpc(options.connect)
    else:
        recording.spawn()


def _parser(program: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(program, description="Show a log in the Rerun viewer.")
    parser.add_argument("log", type=Path, help="the log, such as flight.mcap")
    parser.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="wait for a program that writes this log, and show it while it is written",
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "-s", "--save", type=Path, metavar="FILE.rrd", help="write a file for the viewer, and don't open it"
    )
    where.add_argument("-c", "--connect", metavar="URL", help="show it in a viewer on another computer")
    return parser
