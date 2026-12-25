"""Reads a log of strapdown, whole or while it is still being written.

`strapdown_cli::log` describes the format. Nothing in here depends on the viewer.
"""

import glob
import json
import os
import struct
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any, NamedTuple

from mcap.exceptions import McapError
from mcap.records import Channel, Chunk, Message, Metadata
from mcap.stream_reader import StreamReader, breakup_chunk

FORMAT = "2"
"""The format of the logs that this version reads."""

POLL_SECONDS = 0.1
"""How long to wait before looking whether a log has grown."""

MAGIC = b"\x89MCAP0\r\n"
"""The first and the last bytes of a complete MCAP file."""

ABANDONED_SECONDS = 30.0
"""A log that isn't complete and hasn't changed for this long isn't being written any more."""


class Entry(NamedTuple):
    """One message of a log."""

    channel: str
    fields: dict[str, Any]


class LogError(Exception):
    """A file isn't a log that this version can read."""


class CutShortError(LogError):
    """A log ends in the middle, or a part of it is damaged. What came before the error is good."""


class _Growing:
    """A file that is still being written. To read past its end is to wait until that has been written."""

    def __init__(self, file: IO[bytes]) -> None:
        self._file = file

    def read(self, size: int) -> bytes:
        parts = []
        while size > 0:
            part = self._file.read(size)
            if not part:
                time.sleep(POLL_SECONDS)
                continue
            parts.append(part)
            size -= len(part)
        return b"".join(parts)


def being_written(path: Path) -> Path | None:
    """The file in which a log is being written that will be at `path` once it is complete.

    Strapdown and Brant write to `flight.mcap.partial`, or `flight.mcap.partial-1` if there is one already. Another
    program may write to `path` itself.
    """
    files = [file for file in path.parent.glob(f"{glob.escape(path.name)}*") if _is_growing(file, path)]
    return max(files, key=lambda file: file.stat().st_mtime, default=None)


def _is_growing(file: Path, path: Path) -> bool:
    if file != path and not file.name.startswith(f"{path.name}.partial"):
        return False
    try:
        with file.open("rb") as content:
            size = content.seek(0, os.SEEK_END)
            content.seek(max(0, size - len(MAGIC)))
            is_complete = size > len(MAGIC) and content.read() == MAGIC
        return not is_complete and time.time() - file.stat().st_mtime < ABANDONED_SECONDS
    except FileNotFoundError:
        # It has just been given its name.
        return False


def read_batches(path: Path, *, follow: bool = False) -> Iterator[list[Entry]]:
    """Give the messages of the log at `path` in their order, one chunk of the file at a time.

    With `follow`, this waits for more at the end of a file that isn't complete, until the program that writes it ends
    the log. A chunk has 64 KiB, so what is shown is behind by the time that it takes to fill one.

    Raises a `LogError` if the file isn't a log, and a `CutShortError` if it isn't complete.
    """
    with path.open("rb") as file:
        stream = _Growing(file) if follow else file
        reader = StreamReader(stream, emit_chunks=True, validate_crcs=True)
        channels: dict[int, str] = {}
        is_log = False
        try:
            for record in reader.records:
                if isinstance(record, Metadata) and record.name == "strapdown":
                    _check_format(path, record.metadata.get("format"))
                    is_log = True
                elif isinstance(record, Chunk):
                    if not is_log:
                        raise LogError(f"{path}: this isn't a log of strapdown")
                    yield _entries(record, channels)
        except (McapError, EOFError, ValueError, struct.error) as error:
            if not is_log:
                raise LogError(f"{path}: this isn't a log of strapdown: {error or 'it ends too early'}") from error
            raise CutShortError(f"{path}: the log is cut short, damaged or still being written") from error


def _check_format(path: Path, found: str | None) -> None:
    if found != FORMAT:
        raise LogError(f"{path}: the log has format {found}, and this version reads format {FORMAT}")


def _entries(chunk: Chunk, channels: dict[int, str]) -> list[Entry]:
    entries = []
    for record in breakup_chunk(chunk, validate_crc=True):
        if isinstance(record, Channel):
            channels[record.id] = record.topic
        elif isinstance(record, Message):
            entries.append(Entry(channels[record.channel_id], json.loads(record.data)))
    return entries
