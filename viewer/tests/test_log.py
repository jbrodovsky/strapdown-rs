import threading
import time
import zlib
from pathlib import Path

import pytest
from helpers import start, truth, write_log
from mcap.data_stream import RecordBuilder
from mcap.records import Channel, Chunk, DataEnd, Footer, Header, Message, Metadata

from strapdown_viewer.log import MAGIC, CutShortError, LogError, being_written, check, read_batches


def read(path, *, follow=False):
    with path.open("rb") as file:
        yield from read_batches(file, follow=follow)


def messages(count: int) -> list:
    return [start(), *(truth(number, [6_378_137.0, 0.0, float(number)]) for number in range(count))]


def channels(batches) -> list[str]:
    return [entry.channel for batch in batches for entry in batch]


def test_every_message_is_read_in_its_order(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(50))
    batches = list(read(log))
    assert len(batches) > 5
    assert channels(batches) == ["/start"] + ["/truth"] * 50
    times = [entry.fields["time_us"] for batch in batches for entry in batch]
    assert times[1:] == [number * 1_000_000 for number in range(50)]


def test_another_format_is_refused(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(1), log_format="3")
    with pytest.raises(LogError, match="format 3, and this version reads format 2"):
        list(read(log))


def test_another_file_is_refused(tmp_path):
    for name, content in [("text", b"this is only some text"), ("empty", b"")]:
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(LogError, match="isn't a log of strapdown"):
            list(read(path))


def test_a_log_that_is_cut_short_gives_what_it_has(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(50))
    log.write_bytes(log.read_bytes()[: log.stat().st_size // 3])
    read = []
    with pytest.raises(CutShortError):
        read_into(read, log)
    assert 5 < len(channels(read)) < 50


def read_into(target: list, log) -> None:
    """Keep what comes before an error."""
    for batch in read(log):
        target.append(batch)


def test_a_damaged_chunk_is_not_shown(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(50))
    content = log.read_bytes()
    log.write_bytes(content.replace(b'"time_us": 25000000', b'"time_us": 95000000', 1))
    read = []
    with pytest.raises(CutShortError):
        read_into(read, log)
    assert all(entry.fields["time_us"] < 25_000_000 for batch in read for entry in batch)


def test_a_growing_log_is_followed_to_its_end(tmp_path):
    whole = write_log(tmp_path / "whole.mcap", messages(50))
    content = whole.read_bytes()
    growing = tmp_path / "flight.mcap.partial"
    growing.write_bytes(content[:1500])

    def write_the_rest():
        with growing.open("ab") as file:
            for begin in range(1500, len(content), 1000):
                time.sleep(0.02)
                file.write(content[begin : begin + 1000])
                file.flush()

    writer = threading.Thread(target=write_the_rest)
    writer.start()
    followed = list(read(growing, follow=True))
    writer.join()
    assert followed == list(read(whole))


def test_the_file_that_is_being_written_is_found(tmp_path):
    path = tmp_path / "flight.mcap"
    assert being_written(path) is None
    write_log(path, messages(3))
    # That is the log of an older flight.
    assert being_written(path) is None
    partial = tmp_path / "flight.mcap.partial"
    partial.write_bytes(path.read_bytes()[:500])
    (tmp_path / "flight.mcap.old").write_bytes(b"something else")
    assert name_of(being_written(path)) == partial
    path.write_bytes(path.read_bytes()[:500])
    partial.unlink()
    assert name_of(being_written(path)) == path


def name_of(file) -> Path:
    with file:
        assert file.tell() == 0
        return Path(file.name)


def test_a_file_that_gets_its_name_is_still_read(tmp_path):
    whole = write_log(tmp_path / "whole.mcap", messages(50))
    content = whole.read_bytes()
    partial = tmp_path / "flight.mcap.partial"
    partial.write_bytes(content[:1500])
    file = being_written(tmp_path / "flight.mcap")
    with partial.open("ab") as rest:
        rest.write(content[1500:])
    partial.rename(tmp_path / "flight.mcap")
    with file:
        assert list(read_batches(file, follow=True)) == list(read(whole))


@pytest.mark.parametrize("before", [True, False])
def test_channels_outside_of_the_chunks_are_known(tmp_path, before):
    channel = Channel(id=7, topic="/truth", message_encoding="json", metadata={}, schema_id=0)
    about = Metadata(name="strapdown", metadata={"format": "2"})
    message = Message(channel_id=7, sequence=0, log_time=0, publish_time=0, data=b'{"vehicle": 0}')
    data = records_of(message)
    chunk = Chunk(
        compression="",
        data=data,
        message_start_time=0,
        message_end_time=0,
        uncompressed_crc=zlib.crc32(data),
        uncompressed_size=len(data),
    )
    beginning = [channel, about] if before else [about, channel]
    end = [DataEnd(data_section_crc=0), Footer(summary_start=0, summary_offset_start=0, summary_crc=0)]
    log = tmp_path / "a.mcap"
    log.write_bytes(MAGIC + records_of(Header(profile="", library=""), *beginning, chunk, *end) + MAGIC)
    with log.open("rb") as file:
        check(file)
    assert list(read(log)) == [[("/truth", {"vehicle": 0})]]


def records_of(*records) -> bytes:
    builder = RecordBuilder()
    for record in records:
        record.write(builder)
    return builder.end()
