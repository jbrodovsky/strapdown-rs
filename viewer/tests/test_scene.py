import numpy as np
import pytest
import rerun as rr
from helpers import ORIGIN, diagonal, ecef, show_log, solution, start, truth, write_log
from rerun.chunk import RrdReader

from strapdown_viewer.command import Dashboard, show
from strapdown_viewer.geometry import Plane
from strapdown_viewer.scene import KEPT_TRUTHS, TIMELINE, Vehicle


def flight(seconds: int = 30) -> list:
    """The estimate is 10 m north, 20 m west and 5 m above of the truth."""
    messages = [start()]
    for second in range(1, seconds + 1):
        messages.append(solution(second, ecef(2.0 * second + 10.0, -20.0, -5.0)))
        messages.append(truth(second, ecef(2.0 * second, 0.0, 0.0)))
    return messages


# With small chunks, a solution and its truth are often in two of them, and following shows each by itself.
@pytest.mark.parametrize("follow", [False, True])
def test_errors_are_shown_with_what_the_estimator_says_about_them(tmp_path, follow):
    shown = show_log(write_log(tmp_path / "a.mcap", flight(), chunk_size=500), follow=follow)
    for axis, error in [("north", 10.0), ("east", -20.0), ("down", -5.0)]:
        times, values = shown.numbers(f"vehicle_0/estimate/ekf/error/position/{axis}")
        np.testing.assert_allclose(times, np.arange(1, 31))
        np.testing.assert_allclose(values, [[error, 12.0, -12.0]] * 30, atol=1e-3)
    _, velocity = shown.numbers("vehicle_0/estimate/ekf/error/velocity/north")
    np.testing.assert_allclose(velocity, [[0.5, 1.5, -1.5]] * 30, atol=1e-4)
    _, attitude = shown.numbers("vehicle_0/estimate/ekf/error/attitude/down")
    np.testing.assert_allclose(attitude, [[0.0, *np.degrees([0.03, -0.03])]] * 30, atol=1e-4)


def test_the_motion_is_shown(tmp_path):
    shown = show_log(write_log(tmp_path / "a.mcap", flight()))
    for name, value in [("ground_speed", 2.0), ("climb_rate", 0.0), ("course", 0.0), ("roll", 0.0), ("airspeed", 3.0)]:
        _, values = shown.numbers(f"vehicle_0/truth/{name}")
        np.testing.assert_allclose(values, [[value]] * 30, atol=1e-3)
    _, height = shown.numbers("vehicle_0/estimate/ekf/height")
    np.testing.assert_allclose(height[0], 5.0, atol=1e-3)


def test_without_a_truth_there_are_deviations_and_no_errors(tmp_path):
    messages = [message for message in flight() if message[0] != "/truth"]
    shown = show_log(write_log(tmp_path / "a.mcap", messages))
    _, sigma = shown.numbers("vehicle_0/estimate/ekf/sigma/position")
    np.testing.assert_allclose(sigma, [[4.0] * 3] * 30)
    assert not any("/error/" in name for name in shown.names)


def report(seconds: float, outcome: str, kind: object = "gnss_position", nis: float | None = 6.0) -> tuple[str, dict]:
    fields = {"measured_at_us": round(seconds * 1e6), "kind": kind, "nis": nis, "degrees_of_freedom": 3}
    return "/report/ekf", fields | {"outcome": outcome}


def test_the_outcomes_of_measurements_are_lanes(tmp_path):
    outcomes = ["accepted"] * 5 + ["rejected", "forced"]
    reports = [report(second, outcome) for second, outcome in enumerate(outcomes)]
    unused = report(7, "unused", {"position": 7}, nis=None)
    # Nothing is shown before the start.
    shown = show_log(write_log(tmp_path / "a.mcap", [start(), *reports, unused]))
    lane = shown.states("vehicle_0/estimate/ekf/use/gnss_position")
    assert lane == [(0.0, "used"), (5.0, "rejected"), (6.0, "used although it didn't fit")]
    assert shown.states("vehicle_0/estimate/ekf/use/position_7") == [(7.0, "not used")]
    _, ratio = shown.numbers("vehicle_0/estimate/ekf/consistency/gnss_position")
    np.testing.assert_allclose(ratio, [[2.0]] * 7)
    assert "vehicle_0/estimate/ekf/consistency/position_7" not in shown.names


def test_a_sensor_that_falls_silent_is_seen(tmp_path):
    def baro(seconds: float) -> tuple[str, dict]:
        measured = round(seconds * 1e6)
        return "/baro", {"measured_at_us": measured, "available_at_us": measured + 20_000, "pressure_pa": 1e5}

    seconds = [*range(10), *range(30, 40)]
    shown = show_log(write_log(tmp_path / "a.mcap", [start(), *map(baro, seconds)]))
    assert shown.states("vehicle_0/sensors/baro/heard") == [(0.0, "heard"), (10.0, "silent"), (30.0, "heard")]
    _, delay = shown.numbers("vehicle_0/sensors/baro/delay")
    np.testing.assert_allclose(delay, [[20.0]] * 20, atol=1e-6)


def test_the_messages_of_another_program_are_shown_without_any_code(tmp_path):
    fields = {"speeds_rad_s": [1.0, 2.0], "mode": "land", "is_armed": True, "battery": {"voltage": 12}, "empty": []}
    messages = [start(), *(("/extra/motor/left", {"time_us": 1_000_000 * second} | fields) for second in (1, 2))]
    shown = show_log(write_log(tmp_path / "a.mcap", messages))
    base = "vehicle_0/extra/motor_left"
    assert shown.names == {f"{base}/{name}" for name in ("speeds_rad_s", "mode", "is_armed", "battery/voltage")}
    np.testing.assert_allclose(shown.numbers(f"{base}/speeds_rad_s")[1], [[1.0, 2.0]] * 2)
    np.testing.assert_allclose(shown.numbers(f"{base}/battery/voltage")[1], [[12.0]] * 2)
    assert shown.states(f"{base}/mode") == [(1.0, "land")]
    assert shown.states(f"{base}/is_armed") == [(1.0, "yes")]


def test_a_handler_can_show_anything_that_rerun_draws(tmp_path):
    corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    def add_wall(vehicle, rows):
        vehicle.show("world/hull", None, rr.Mesh3D(vertex_positions=corners))
        for row in rows:
            vehicle.show(
                "world/wall", row["time_us"] / 1e6, rr.Mesh3D(vertex_positions=np.array(corners) * row["size_m"])
            )

    messages = [start(), *(("/extra/wall", {"time_us": 1_000_000 * second, "size_m": second}) for second in (1, 2))]
    log, output = write_log(tmp_path / "a.mcap", messages), tmp_path / "a.rrd"
    recording = rr.RecordingStream("test")
    recording.save(output)
    with log.open("rb") as file:
        show(file, recording, Dashboard("test", {"/extra/wall": add_wall}))
    recording.disconnect()
    walls, hulls = {}, []
    for chunk in RrdReader(output).stream().to_chunks():
        batch = chunk.to_record_batch()
        if str(chunk.entity_path) == "/world/vehicle_0/hull":
            hulls.append(chunk.is_static)
        if str(chunk.entity_path) == "/world/vehicle_0/wall":
            times = batch.column(TIMELINE).to_pylist()
            walls |= dict(zip(times, batch.column("Mesh3D:vertex_positions").to_pylist(), strict=True))
    assert [time.total_seconds() for time in sorted(walls)] == [1.0, 2.0]
    assert walls[max(walls)][1] == [2.0, 0.0, 0.0]
    assert hulls and all(hulls), "it is there all along"


def test_each_vehicle_is_shown_by_itself(tmp_path):
    first = flight(3)
    second = [(channel, fields | {"vehicle": 5}) for channel, fields in first]
    shown = show_log(write_log(tmp_path / "a.mcap", first + second))
    assert {name.split("/")[0] for name in shown.names} == {"vehicle_0", "vehicle_5"}


def test_every_sensor_that_strapdown_logs_is_shown(tmp_path):
    reading = {"value": 1.0, "sigma": 0.1}
    position = {"source": 4, "position_ecef_m": ecef(1, 2, 3), "covariance_ned_m2": diagonal(1.0)}
    samples = {
        "imu": {"interval_us": 10_000, "angle_rad": [0.01, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, -0.0981]},
        "spare_imu": {
            "imu": 1,
            "interval_us": 10_000,
            "angle_rad": [0.0, 0.01, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
        },
        "gnss": {"position_ecef_m": ecef(1, 2, 3)},
        "mag": {"field_body_t": [2e-5, 0.0, 4e-5]},
        "airspeed": {"dynamic_pressure_pa": 100.0},
        "range": {"distance_m": 3.0},
        "position": position,
        "odometry": {"source": 1, "forward_m_s": reading},
        "water_speed": {"source": 1, "right_m_s": reading},
        "heading": {"source": 2, "heading_rad": 1.5},
        "velocity": {"source": 3, "velocity_ned_m_s": [1.0, 0.0, 0.0]},
        "imu_gap": {"until_us": 2_000_000},
    }
    times = {"measured_at_us": 1_000_000, "available_at_us": 1_000_000}
    messages = [start(), *((f"/{sensor}", times | sample) for sensor, sample in samples.items())]
    shown = show_log(write_log(tmp_path / "a.mcap", messages))
    heard = {name.split("/")[2] for name in shown.names if name.endswith("/heard")}
    assert heard == {
        *("imu", "gnss", "mag", "airspeed", "range", "imu_gap"),
        *("spare_imu_1", "position_4", "odometry_1", "water_speed_1", "heading_2", "velocity_3"),
    }
    np.testing.assert_allclose(shown.numbers("vehicle_0/sensors/imu/rate")[1], [np.degrees([1.0, 0.0, 0.0])])
    np.testing.assert_allclose(shown.numbers("vehicle_0/sensors/spare_imu_1/rate")[1], [np.degrees([0.0, 1.0, 0.0])])
    np.testing.assert_allclose(shown.numbers("vehicle_0/sensors/imu/specific_force")[1], [[0.0, 0.0, -9.81]])
    np.testing.assert_allclose(shown.numbers("vehicle_0/sensors/odometry_1/forward_m_s")[1], [[1.0]])
    np.testing.assert_allclose(shown.numbers("vehicle_0/sensors/water_speed_1/right_m_s")[1], [[1.0]])
    np.testing.assert_allclose(shown.numbers("vehicle_0/sensors/velocity_3/velocity")[1], [[1.0, 0.0, 0.0]])


def test_a_long_log_that_is_shown_at_once_has_all_its_errors(tmp_path):
    shown = show_log(write_log(tmp_path / "a.mcap", flight(3 * KEPT_TRUTHS), chunk_size=65536))
    times, _ = shown.numbers("vehicle_0/estimate/ekf/error/position/north")
    np.testing.assert_allclose(times, np.arange(1, 3 * KEPT_TRUTHS + 1))


def test_all_darts_grow_with_the_track(tmp_path):
    recording = rr.RecordingStream("test")
    recording.save(tmp_path / "a.rrd")
    vehicle = Vehicle(0, recording, Plane.at(ORIGIN), is_growing=True)
    attitude = np.array([np.eye(3)])
    for north in (0.0, 1000.0):
        vehicle.track("world/track", np.array([north]), np.array([[0.0, 0.0, 0.0], [north, 0.0, 0.0]])[-1:], 0)
        for name in ("world/truth", "world/estimate/ekf"):
            vehicle.pose(name, np.array([north]), np.zeros((1, 3)), attitude, 0)
    sizes = vehicle._dart_sizes
    assert sizes["world/truth"] == sizes["world/estimate/ekf"] == pytest.approx(30.0)


HEADING_EAST = [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]
"""The attitude of a level vehicle whose nose points along the second axis of its plane."""


def local_drive(corner: list[float]) -> list:
    """To the east, 0.2 m above the floor of a room with this corner. The estimate is 0.1 m too far north."""
    motion = {"velocity_ecef_m_s": [0.0, 1.5, 0.0], "attitude_body_to_ecef_wxyz": HEADING_EAST}
    messages = [("/start", {"time_us": 0, "position_ecef_m": corner})]
    for second in (1, 2):
        for message, north in [(solution, 0.1), (truth, 0.0)]:
            place = np.array(corner) + np.array([north, 1.5 * second, -0.2])
            channel, fields = message(second, place.tolist())
            messages.append((channel, fields | motion))
    return messages


# The second is so far from the origin that it could be a place on the Earth.
@pytest.mark.parametrize("corner", [[0.0, 0.0, 0.0], [500e3, 4600e3, 0.0]])
@pytest.mark.parametrize("follow", [False, True])
def test_a_drive_that_is_nowhere_on_the_earth_is_shown_along_its_own_axes(tmp_path, corner, follow):
    log = write_log(tmp_path / "a.mcap", local_drive(corner), frame="local")
    shown = show_log(log, follow=follow)
    expected = [("height", 0.2), ("ground_speed", 1.5), ("climb_rate", 0.0), ("course", 90.0)]
    for name, value in [*expected, ("roll", 0.0), ("pitch", 0.0), ("heading", 90.0)]:
        _, values = shown.numbers(f"vehicle_0/truth/{name}")
        np.testing.assert_allclose(values, [[value]] * 2, atol=1e-6)
    for axis, error in [("north", 0.1), ("east", 0.0), ("down", 0.0)]:
        _, values = shown.numbers(f"vehicle_0/estimate/ekf/error/position/{axis}")
        np.testing.assert_allclose(values[:, 0], [error] * 2, atol=1e-6)
