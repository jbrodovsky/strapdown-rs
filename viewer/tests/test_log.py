import threading
import time

import pytest
from helpers import start, truth, write_log

from strapdown_viewer.log import CutShortError, LogError, being_written, read_batches


def messages(count: int) -> list:
    return [start(), *(truth(number, [6_378_137.0, 0.0, float(number)]) for number in range(count))]


def channels(batches) -> list[str]:
    return [entry.channel for batch in batches for entry in batch]


def test_every_message_is_read_in_its_order(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(50))
    batches = list(read_batches(log))
    assert len(batches) > 5
    assert channels(batches) == ["/start"] + ["/truth"] * 50
    times = [entry.fields["time_us"] for batch in batches for entry in batch]
    assert times[1:] == [number * 1_000_000 for number in range(50)]


def test_another_format_is_refused(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(1), log_format="3")
    with pytest.raises(LogError, match="format 3, and this version reads format 2"):
        list(read_batches(log))


def test_another_file_is_refused(tmp_path):
    for name, content in [("text", b"this is only some text"), ("empty", b"")]:
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(LogError, match="isn't a log of strapdown"):
            list(read_batches(path))


def test_a_log_that_is_cut_short_gives_what_it_has(tmp_path):
    log = write_log(tmp_path / "a.mcap", messages(50))
    log.write_bytes(log.read_bytes()[: log.stat().st_size // 3])
    read = []
    with pytest.raises(CutShortError):
        read_into(read, log)
    assert 5 < len(channels(read)) < 50


def read_into(target: list, log) -> None:
    """Keep what comes before an error."""
    for batch in read_batches(log):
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
    followed = list(read_batches(growing, follow=True))
    writer.join()
    assert followed == list(read_batches(whole))


def test_the_file_that_is_being_written_is_found(tmp_path):
    path = tmp_path / "flight.mcap"
    assert being_written(path) is None
    write_log(path, messages(3))
    # That is the log of an older flight.
    assert being_written(path) is None
    partial = tmp_path / "flight.mcap.partial"
    partial.write_bytes(path.read_bytes()[:500])
    (tmp_path / "flight.mcap.old").write_bytes(b"something else")
    assert being_written(path) == partial
    path.write_bytes(path.read_bytes()[:500])
    partial.unlink()
    assert being_written(path) == path
