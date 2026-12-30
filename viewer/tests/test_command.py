from pathlib import Path

import numpy as np
from helpers import Shown, ecef, show_log, solution, start, write_log

from strapdown_viewer.command import Dashboard, run

REPLAY = Path(__file__).parents[2] / "target/replay/replay.mcap"
"""`just viewer` makes this log with the `strapdown` command, so a change of the format there fails here."""


def test_a_log_of_the_strapdown_command_is_shown():
    assert REPLAY.is_file(), "run `just viewer`, which makes the log"
    shown = show_log(REPLAY)
    for estimator in ("ekf", "ukf"):
        for kind in ("gnss_position", "gnss_velocity"):
            times, ratio = shown.numbers(f"vehicle_0/estimate/{estimator}/consistency/{kind}")
            assert len(times) > 1000
            assert 0.5 < ratio.mean() < 2.0
        assert np.all(shown.numbers(f"vehicle_0/estimate/{estimator}/sigma/position")[1] > 0.0)
    assert {"vehicle_0/sensors/imu/rate", "vehicle_0/sensors/gnss/heard"} <= shown.names


def test_a_file_for_the_viewer_is_written(tmp_path):
    log = write_log(tmp_path / "a.mcap", [start(), solution(1.0, ecef(0, 0, 0))])
    output = tmp_path / "a.rrd"
    assert run(Dashboard(), "test", [str(log), "--save", str(output)]) == 0
    assert "vehicle_0/estimate/ekf/height" in Shown(output).names


def test_what_cannot_be_shown_is_an_error(tmp_path, capsys):
    text = tmp_path / "text.mcap"
    text.write_text("no log")
    empty = write_log(tmp_path / "empty.mcap", [("/extra/a", {"time_us": 1})])
    for log, message in [(text, "isn't a log"), (tmp_path / "none", "no such file"), (empty, "has no start")]:
        assert run(Dashboard(), "test", [str(log), "--save", str(tmp_path / "a.rrd")]) == 1
        assert message in capsys.readouterr().err


def test_nothing_is_written_for_what_is_no_log(tmp_path):
    text = tmp_path / "text.mcap"
    text.write_text("no log")
    assert run(Dashboard(), "test", [str(text), "--save", str(tmp_path / "a.rrd")]) == 1
    assert not (tmp_path / "a.rrd").exists()


def test_a_log_that_is_cut_short_is_shown_with_a_warning(tmp_path, capsys):
    messages = [start(), *(solution(second, ecef(0, 0, 0)) for second in range(1, 40))]
    log = write_log(tmp_path / "a.mcap", messages)
    log.write_bytes(log.read_bytes()[: log.stat().st_size // 2])
    output = tmp_path / "a.rrd"
    assert run(Dashboard(), "test", [str(log), "--save", str(output)]) == 0
    assert "cut short" in capsys.readouterr().err
    assert len(Shown(output).numbers("vehicle_0/estimate/ekf/height")[0]) > 5


def test_a_dashboard_adds_its_own(tmp_path):
    def handler(vehicle, rows):
        vehicle.scalars("mine", np.array([2.0]), np.array([[len(rows)]]), ["rows"])

    log = write_log(tmp_path / "a.mcap", [start(), ("/extra/a", {"time_us": 1, "number": 5})])
    seen = []
    dashboard = Dashboard(handlers={"/extra/a": handler}, tabs=lambda vehicle: seen.append(vehicle.shown) or [])
    assert show_log(log, dashboard).names == {"vehicle_0/mine"}
    assert seen == [{"mine"}]
