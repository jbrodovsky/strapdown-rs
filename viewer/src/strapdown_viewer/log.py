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
from typing import Any, BinaryIO, NamedTuple

from mcap.exceptions import McapError
from mcap.records import Channel, Chunk, McapRecord, Message, Metadata
from mcap.stream_reader import StreamReader, breakup_chunk

FORMAT = "2"
"""The format of the logs that this version reads."""

LOCAL_FRAME = "local"
"""What a log says of its frame if its vehicles are nowhere on the Earth. The others say nothing."""

POLL_SECONDS = 0.1
"""How long to wait before looking whether a log has grown."""

MAGIC = b"\x89MCAP0\r\n"
"""The first and the last bytes of a complete MCAP file."""

ABANDONED_SECONDS = 30.0
"""A log that isn't complete and hasn't changed for this long isn't being written any more."""

GROUP_BYTES = 64 * 1024
"""How much of the messages outside of the chunks is given at once."""

DAMAGE = (McapError, EOFError, ValueError, struct.error)
"""What the reader of MCAP raises for a file that isn't whole."""


class Entry(NamedTuple):
    """One message of a log."""

    channel: str
    fields: dict[str, Any]


class LogError(Exception):
    """A file isn't a log that this version can read."""


class CutShortError(LogError):
    """A log ends in the middle, or a part of it is damaged. What came before the error is good."""


class _Growing:
    """A file that is still being written. To read past its end is to wait until that has been written.

    Raises an `EOFError` if that takes too long: the program that wrote it has been stopped.
    """

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        self._grew_at = time.monotonic()

    def read(self, size: int) -> bytes:
        parts = []
        while size > 0:
            part = self._file.read(size)
            if not part:
                if time.monotonic() - self._grew_at > ABANDONED_SECONDS:
                    raise EOFError
                time.sleep(POLL_SECONDS)
                continue
            self._grew_at = time.monotonic()
            parts.append(part)
            size -= len(part)
        return b"".join(parts)


def being_written(path: Path) -> BinaryIO | None:
    """Open the file in which a log is being written that will be at `path` once it is complete.

    Strapdown and Brant write to `flight.mcap.partial`, or `flight.mcap.partial-1` if there is one already. Another
    program may write to `path` itself. The file is given open, as it can get its final name at any time.
    """
    newest = None
    for candidate in path.parent.glob(f"{glob.escape(path.name)}*"):
        if candidate != path and not candidate.name.startswith(f"{path.name}.partial"):
            continue
        try:
            file = candidate.open("rb")
        except FileNotFoundError:
            # It has just been given its name.
            continue
        if _is_growing(file) and (newest is None or _changed_at(file) > _changed_at(newest)):
            file, newest = newest, file
        if file is not None:
            file.close()
    return newest


def _is_growing(file: BinaryIO) -> bool:
    size = file.seek(0, os.SEEK_END)
    file.seek(max(0, size - len(MAGIC)))
    is_complete = size > len(MAGIC) and file.read() == MAGIC
    file.seek(0)
    return not is_complete and time.time() - _changed_at(file) < ABANDONED_SECONDS


def _changed_at(file: BinaryIO) -> float:
    return os.fstat(file.fileno()).st_mtime


def check(file: BinaryIO) -> None:
    """Raise a `LogError` if `file` doesn't begin like a log."""
    _read_beginning(file.name, StreamReader(file, emit_chunks=True).records)
    file.seek(0)


def is_local(file: BinaryIO, *, follow: bool = False) -> bool:
    """Whether the vehicles of a log are nowhere on the Earth. If so, its `ecef` fields have the axes of a local plane.

    With `follow`, this waits until that has been written. Raises a `LogError` if the file isn't a log.
    """
    stream = _Growing(file) if follow else file
    beginning = _read_beginning(file.name, StreamReader(stream, emit_chunks=True).records)
    file.seek(0)
    return beginning.is_local


def read_batches(file: BinaryIO, *, follow: bool = False) -> Iterator[list[Entry]]:
    """Give the messages of a log in their order, one chunk of the file at a time.

    Messages outside of the chunks, as another program may write them, come in groups of about the size of a chunk.

    With `follow`, this waits for more at the end of a file that isn't complete, until the program that writes it ends
    the log, or has written nothing for `ABANDONED_SECONDS`. A chunk has 64 KiB, so what is shown is behind by the time
    that it takes to fill one.

    Raises a `LogError` if the file isn't a log, and a `CutShortError` if it isn't complete.
    """
    stream = _Growing(file) if follow else file
    records = StreamReader(stream, emit_chunks=True, validate_crcs=True).records
    channels = _read_beginning(file.name, records).channels
    loose: list[Entry] = []
    loose_bytes = 0
    try:
        for record in records:
            if isinstance(record, Channel):
                channels[record.id] = record.topic
            elif isinstance(record, Message):
                loose.append(_entry(record, channels))
                loose_bytes += len(record.data)
            is_chunk = isinstance(record, Chunk)
            if loose and (is_chunk or loose_bytes >= GROUP_BYTES):
                yield loose
                loose, loose_bytes = [], 0
            if is_chunk:
                yield _entries(record, channels)
        if loose:
            yield loose
    except (*DAMAGE, KeyError) as error:
        if loose:
            yield loose
        raise CutShortError(f"{file.name}: the log is cut short, damaged or still being written") from error


class _Beginning(NamedTuple):
    """What a log says before its messages."""

    channels: dict[int, str]
    """The channels that come before the record that says that this is a log."""
    is_local: bool


def _read_beginning(name: str, records: Iterator[McapRecord]) -> _Beginning:
    """Read up to the record that says that this is a log."""
    channels: dict[int, str] = {}
    try:
        for record in records:
            if isinstance(record, Metadata) and record.name == "strapdown":
                _check_format(name, record.metadata.get("format"))
                return _Beginning(channels, _is_local_frame(name, record.metadata.get("frame")))
            if isinstance(record, Channel):
                channels[record.id] = record.topic
            elif isinstance(record, Chunk):
                break
    except DAMAGE as error:
        raise LogError(f"{name}: this isn't a log of strapdown: {error or 'it ends too early'}") from error
    raise LogError(f"{name}: this isn't a log of strapdown")


def _check_format(name: str, found: str | None) -> None:
    if found != FORMAT:
        raise LogError(f"{name}: the log has format {found}, and this version reads format {FORMAT}")


def _is_local_frame(name: str, found: str | None) -> bool:
    if found not in (None, LOCAL_FRAME):
        raise LogError(f"{name}: the positions of the log are in the frame `{found}`, which this version doesn't know")
    return found == LOCAL_FRAME


def _entries(chunk: Chunk, channels: dict[int, str]) -> list[Entry]:
    entries = []
    for record in breakup_chunk(chunk, validate_crc=True):
        if isinstance(record, Channel):
            channels[record.id] = record.topic
        elif isinstance(record, Message):
            entries.append(_entry(record, channels))
    return entries


def _entry(message: Message, channels: dict[int, str]) -> Entry:
    return Entry(channels[message.channel_id], json.loads(message.data))
