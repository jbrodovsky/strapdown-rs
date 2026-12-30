"""Turns the messages of a log into what the viewer shows.

`Scene.add` can be called again and again, with a whole log or with what has just been written. All positions are in
metres north, east and down of the first start in the log, which is the origin of the 3D view. In a log that is
nowhere on the Earth, those are the axes of its own frame.
"""

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import rerun as rr

from strapdown_viewer import geometry, style
from strapdown_viewer.geometry import Array, Plane
from strapdown_viewer.lanes import SILENT, Lane
from strapdown_viewer.log import Entry

TIMELINE = "time"
"""The time of the log, in seconds."""

WORLD = "world"
"""Everything in the 3D view is under this."""

SIGMAS = 3.0
"""How many standard deviations the bands and the ellipsoids show."""

TRACK_POINTS = 20
"""How many points of a track are joined into one piece."""

LONGEST_JOIN = 5.0
"""A track is broken where the log says nothing for longer than this, in seconds."""

SLOWEST_COURSE = 1.0
"""Below this speed over the ground, in m/s, a course is nothing but noise."""

KEPT_TRUTHS = 2000
"""How many true states are kept until the solution of the same time comes, and the other way round."""

NED = ["north", "east", "down"]
BODY = ["forward", "right", "down"]
ANGLES = ["roll", "pitch", "heading"]

Row = dict[str, Any]
Handler = Callable[["Vehicle", list[Row]], None]
"""Shows the messages of one channel, which are all of one vehicle and in the order of the log."""


class Vehicle:
    """One vehicle of a log. Its methods put things into the viewer, under names of their own."""

    def __init__(self, number: int, recording: rr.RecordingStream, plane: Plane, is_growing: bool = False) -> None:
        self.number = number
        self.is_growing = is_growing
        """Whether the log is still being written."""
        self.plane = plane
        self.shown: set[str] = set()
        """The names of all that has been shown so far. In the 3D view, they begin with `world/`."""
        self.newest = 0.0
        self.estimators: list[str] = []
        """The names of the estimators, in the order in which they came."""
        self._recording = recording
        self._colours: dict[str, int] = {}
        self._looks: dict[str, dict[str, int]] = {}
        self._truths: dict[int, Row] = {}
        self._unmatched: dict[str, list[Row]] = defaultdict(list)
        self.lanes: dict[str, Lane] = {}
        """What is shown as a lane, by its name."""
        self._track_ends: dict[str, tuple[float, Array]] = {}
        self.box: tuple[Array, Array] | None = None
        """The lowest and the highest coordinates of the tracks."""
        self._dart_sizes: dict[str, float] = {}

    @property
    def name(self) -> str:
        """The name that all its paths begin with."""
        return f"vehicle_{self.number}"

    def path(self, name: str) -> str:
        """The path in the viewer of what this vehicle shows as `name`."""
        if name.startswith(f"{WORLD}/"):
            return f"{WORLD}/{self.name}/{name.removeprefix(f'{WORLD}/')}"
        return f"{self.name}/{name}"

    def colour_of(self, name: str) -> int:
        """A colour for `name`, which is always the same one, and another than those of the names before it."""
        return self._colours.setdefault(name, style.SERIES[len(self._colours) % len(style.SERIES)])

    def scalars(
        self,
        name: str,
        times: Array,
        values: Array,
        labels: Sequence[str],
        colours: Sequence[int] = tuple(style.SERIES),
    ) -> None:
        """Plot lines over time. `values` has one column for each of `labels`."""
        lines = rr.SeriesLines(names=list(labels), colors=_colours(colours[: len(labels)]), widths=[1.5] * len(labels))
        self._first(name, lines)
        self._columns(name, times, rr.Scalars.columns(scalars=np.asarray(values, dtype=np.float64)))

    def dots(self, name: str, times: Array, values: Array, label: str, colour: int) -> None:
        """Plot single values over time, without a line between them."""
        self._first(name, rr.SeriesPoints(names=label, colors=colour, marker_sizes=2.0))
        self._columns(name, times, rr.Scalars.columns(scalars=np.asarray(values, dtype=np.float64)))

    def states(
        self, name: str, times: Array, states: Sequence[str | None], known: Mapping[str, int] | None = None
    ) -> None:
        """Show which state something is in as a lane over time.

        `known` has the colours of some states. The others get calm ones. If the log says nothing for much longer than
        usual, the lane says so.
        """
        looks = self._looks.setdefault(name, {SILENT: style.WARNING})
        count = len(looks)
        looks.update(known or {})
        for state in dict.fromkeys(states):
            if state is not None and state not in looks:
                looks[state] = style.CALM[len(looks) % len(style.CALM)]
        if len(looks) != count or name not in self.shown:
            look = rr.StateConfiguration(values=list(looks), labels=list(looks), colors=_colours(list(looks.values())))
            rr.log(self.path(name), look, static=True, recording=self._recording)
        lane = self.lanes.setdefault(name, Lane())
        self._changes(name, lane.add(times, states))

    def points(self, name: str, times: Array, positions: Array, colour: int) -> None:
        """Show points in the 3D view that stay there."""
        self._first(name, rr.Points3D.from_fields(colors=colour, radii=rr.Radius.ui_points(2.0)))
        self._columns(name, times, rr.Points3D.columns(positions=positions))

    def track(self, name: str, times: Array, positions: Array, colour: int, longest_step: float = float("inf")) -> None:
        """Show a line in the 3D view. It is broken where one step is longer than `longest_step`, in metres."""
        self._first(name, rr.LineStrips3D.from_fields(colors=colour, radii=rr.Radius.ui_points(1.5)))
        if name in self._track_ends:
            last_time, last = self._track_ends[name]
            times, positions = np.concatenate([[last_time], times]), np.concatenate([[last], positions])
        self._track_ends[name] = times[-1], positions[-1]
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        breaks = np.flatnonzero((np.diff(times) > LONGEST_JOIN) | (steps > longest_step)) + 1
        pieces = [
            (run_times[begin + 1 : begin + TRACK_POINTS + 1][-1], run[begin : begin + TRACK_POINTS + 1])
            for run_times, run in zip(np.split(times, breaks), np.split(positions, breaks), strict=True)
            for begin in range(0, len(run) - 1, TRACK_POINTS)
        ]
        if pieces:
            ends, strips = zip(*pieces, strict=True)
            self._columns(name, np.array(ends), rr.LineStrips3D.columns(strips=list(strips)))
        low, high = positions.min(axis=0), positions.max(axis=0)
        self.box = (low, high) if self.box is None else (np.minimum(self.box[0], low), np.maximum(self.box[1], high))

    def pose(self, name: str, times: Array, positions: Array, body_to_ned: Array, colour: int) -> None:
        """Show a dart in the 3D view that points forward."""
        self._draw_dart(name, colour)
        self._columns(name, times, rr.Transform3D.columns(translation=positions, mat3x3=body_to_ned))

    def show(self, name: str, time: float | None, what: rr.AsComponents) -> None:
        """Show anything that Rerun can draw, such as a mesh, from `time` on, in the place of what `name` showed before.

        Without a time, it is there all along, such as the hull of a vehicle.

        In the 3D view, it is in metres north, east and down of the origin of `plane`. Under that of a vehicle, such as
        `world/truth/hull`, it moves with that, in metres ahead, to the right and down of it.
        """
        if time is not None:
            rr.set_time(TIMELINE, duration=time, recording=self._recording)
            self.newest = max(self.newest, float(time))
        rr.log(self.path(name), what, static=time is None, recording=self._recording)
        self.shown.add(name)

    def show_silences(self) -> None:
        """Say of each lane that has stopped, that it has."""
        for name, lane in self.lanes.items():
            self._changes(name, lane.wait_until(self.newest))

    # ---- What strapdown logs ----

    def add_truths(self, rows: list[Row]) -> None:
        """Show what a simulated vehicle truly did."""
        times, _ = self._show_motion("truth", rows, style.TRUTH)
        airspeed = column(rows, "airspeed_m_s")
        self.scalars("truth/airspeed", times, airspeed[:, None], ["true airspeed"], [style.TRUTH])
        self._truths.update((row["time_us"], row) for row in rows)

    def add_solutions(self, name: str, rows: list[Row]) -> None:
        """Show what the estimator called `name` said."""
        base = f"estimate/{name}"
        if name not in self.estimators:
            self.estimators.append(name)
        colour = style.ESTIMATES[self.estimators.index(name) % len(style.ESTIMATES)]
        times, position = self._show_motion(base, rows, colour, label=name)
        for quantity, field, unit, scale in COVARIANCES:
            sigmas = scale * np.sqrt(np.maximum(np.diagonal(column(rows, field), axis1=1, axis2=2), 0.0))
            self.scalars(f"{base}/sigma/{quantity}", times, sigmas, [f"{axis} ({unit})" for axis in NED])
        gyro_bias = np.degrees(column(rows, "gyro_bias_rad_s"))
        self.scalars(f"{base}/gyro_bias", times, gyro_bias, [f"{axis} (deg/s)" for axis in BODY])
        self.scalars(f"{base}/accel_bias", times, column(rows, "accel_bias_m_s2"), [f"{axis} (m/s²)" for axis in BODY])
        self._show_ellipsoids(f"{WORLD}/{base}_uncertainty", times, position, rows, colour)
        self._unmatched[name].extend(rows)

    def match_truths(self) -> None:
        """Show the errors of the solutions whose true state has come, and forget what is too old for that."""
        for name, rows in self._unmatched.items():
            matched = [row for row in rows if row["time_us"] in self._truths]
            if matched:
                self._show_errors(f"estimate/{name}", matched, [self._truths[row["time_us"]] for row in matched])
                newest = matched[-1]["time_us"]
                rows[:] = [row for row in rows if row["time_us"] > newest]
            del rows[:-KEPT_TRUTHS]
        for time in list(self._truths)[:-KEPT_TRUTHS]:
            del self._truths[time]

    def add_reports(self, name: str, rows: list[Row]) -> None:
        """Show what the estimator called `name` did with each measurement."""
        kinds = defaultdict(list)
        for row in rows:
            kinds[_kind(row["kind"])].append(row)
        for kind, reports in kinds.items():
            times = times_of(reports, "measured_at_us")
            words = [style.OUTCOMES.get(report["outcome"], (report["outcome"], 0))[0] for report in reports]
            self.states(f"estimate/{name}/use/{kind}", times, words, dict(style.OUTCOMES.values()))
            judged = [report for report in reports if report["nis"] is not None and report["degrees_of_freedom"]]
            if judged:
                ratio = column(judged, "nis") / column(judged, "degrees_of_freedom")
                times = times_of(judged, "measured_at_us")
                colour = self.colour_of(kind)
                label = f"{kind.replace('_', ' ')}"
                self.dots(f"estimate/{name}/consistency/{kind}", times, ratio, label, colour)

    def add_events(self, sensor: str, rows: list[Row]) -> None:
        """Show what a sensor measured, how old that was when it came, and when the sensor was silent."""
        sources = defaultdict(list)
        for row in rows:
            sources[row.get("source", row.get("imu"))].append(row)
        for source, samples in sources.items():
            name = sensor if source is None else f"{sensor}_{source}"
            times = times_of(samples, "measured_at_us")
            self.states(f"sensors/{name}/heard", times, ["heard"] * len(samples), {"heard": style.GOOD})
            delay = times_of(samples, "available_at_us") - times
            self.scalars(
                f"sensors/{name}/delay",
                times,
                1e3 * delay[:, None],
                [f"{name.replace('_', ' ')} (ms)"],
                [self.colour_of(name)],
            )
            show = SENSORS.get(sensor)
            if show is not None:
                show(self, name, times, samples)

    def add_extras(self, name: str, rows: list[Row]) -> None:
        """Show the numbers of another program's messages as plots, and its words as lanes."""
        fields = defaultdict(list)
        for row in rows:
            for field, value in _flat(row):
                fields[field].append((row["time_us"] / 1e6, value))
        for field, samples in fields.items():
            self._show_extra(f"extra/{name}/{field}", field, samples)

    # ---- How that is shown ----

    def _show_extra(self, name: str, label: str, samples: list[tuple[float, Any]]) -> None:
        times = np.array([time for time, _ in samples])
        values = [value for _, value in samples]
        if all(value is None or isinstance(value, str | bool) for value in values):
            self.states(name, times, [_word(value) for value in values])
            return
        numbers = [index for index, value in enumerate(values) if _is_numeric(value)]
        shapes = {np.shape(values[index]) for index in numbers}
        if len(shapes) != 1:
            return
        array = np.array([values[index] for index in numbers], dtype=np.float64).reshape(len(numbers), -1)
        count = array.shape[1]
        labels = [titled(label)] if count == 1 else [f"{titled(label)} {number}" for number in range(1, count + 1)]
        if count > 0:
            colours = [style.SERIES[index % len(style.SERIES)] for index in range(count)]
            self.scalars(name, times[numbers], array, labels, colours)

    def _show_motion(self, name: str, rows: list[Row], colour: int, label: str = "truth") -> tuple[Array, Array]:
        times = times_of(rows, "time_us")
        ecef = column(rows, "position_ecef_m")
        body_to_ecef = geometry.matrices(column(rows, "attitude_body_to_ecef_wxyz"))
        to_ned = self.plane.ned_axes(ecef)
        velocity = geometry.rotate(to_ned, column(rows, "velocity_ecef_m_s"))
        position, body_to_ned = self.plane.positions(ecef), self.plane.attitudes(body_to_ecef)
        self.track(f"{WORLD}/{name}_track", times, position, colour)
        self.pose(f"{WORLD}/{name}", times, position, body_to_ned, colour)
        numbers = {
            "height": self.plane.heights(ecef),
            "ground_speed": np.hypot(velocity[:, 0], velocity[:, 1]),
            "climb_rate": -velocity[:, 2],
            "course": _courses(velocity),
        }
        angles = geometry.roll_pitch_heading(to_ned @ body_to_ecef)
        numbers |= {angle: angles[:, index] for index, angle in enumerate(ANGLES)}
        for quantity, values in numbers.items():
            self.scalars(f"{name}/{quantity}", times, values[:, None], [label], [colour])
        return times, position

    def _show_ellipsoids(self, name: str, times: Array, position: Array, rows: list[Row], colour: int) -> None:
        half_axes, rotations = geometry.ellipsoids(column(rows, "position_covariance_ned_m2"))
        self._first(name, rr.Ellipsoids3D.from_fields(colors=colour, line_radii=rr.Radius.ui_points(0.5)))
        self._columns(name, times, rr.Transform3D.columns(translation=position, mat3x3=rotations))
        self._columns(name, times, rr.Ellipsoids3D.columns(half_sizes=SIGMAS * half_axes))

    def _show_errors(self, name: str, rows: list[Row], truths: list[Row]) -> None:
        times = times_of(rows, "time_us")
        true_position = column(truths, "position_ecef_m")
        to_ned = self.plane.ned_axes(true_position)
        turned = geometry.matrices(column(rows, "attitude_body_to_ecef_wxyz")) @ np.swapaxes(
            geometry.matrices(column(truths, "attitude_body_to_ecef_wxyz")), 1, 2
        )
        errors = {
            "position": column(rows, "position_ecef_m") - true_position,
            "velocity": column(rows, "velocity_ecef_m_s") - column(truths, "velocity_ecef_m_s"),
            "attitude": geometry.small_rotation_vectors(turned),
        }
        for quantity, field, unit, scale in COVARIANCES:
            error = scale * geometry.rotate(to_ned, errors[quantity])
            band = SIGMAS * scale * np.sqrt(np.maximum(np.diagonal(column(rows, field), axis1=1, axis2=2), 0.0))
            for index, axis in enumerate(NED):
                values = np.stack([error[:, index], band[:, index], -band[:, index]], axis=1)
                labels = [f"{axis} ({unit})", f"+{SIGMAS:.0f} sigma", f"-{SIGMAS:.0f} sigma"]
                colours = [style.TRUTH, style.BAND, style.BAND]
                self.scalars(f"{name}/error/{quantity}/{axis}", times, values, labels, colours)

    def _draw_dart(self, name: str, colour: int) -> None:
        """Draw the vehicle larger than it is, so that it can be seen beside its track."""
        extent = 0.0 if self.box is None else float(np.linalg.norm(self.box[1] - self.box[0]))
        wanted = max(0.3, 0.03 * extent)
        if name in self._dart_sizes and wanted < 1.5 * self._dart_sizes[name]:
            return
        self._dart_sizes[name] = wanted
        corners = wanted * np.array(
            [[1.0, 0.0, 0.0], [-0.6, 0.5, 0.0], [-0.3, 0.0, 0.0], [-0.6, -0.5, 0.0], [-0.4, 0.0, -0.3]]
        )
        triangles = [[0, 1, 2], [0, 2, 3], [0, 1, 4], [0, 4, 3], [1, 2, 4], [2, 3, 4]]
        dart = rr.Mesh3D(
            vertex_positions=corners, triangle_indices=triangles, vertex_colors=_colours([colour] * len(corners))
        )
        rr.log(self.path(name), dart, static=True, recording=self._recording)

    def _changes(self, name: str, changes: list[tuple[float, str | None]]) -> None:
        if changes:
            times, states = zip(*changes, strict=True)
            self._columns(name, np.array(times), rr.StateChange.columns(state=list(states)))

    def _first(self, name: str, look: rr.AsComponents) -> None:
        """Say once how something looks."""
        if name not in self.shown:
            rr.log(self.path(name), look, static=True, recording=self._recording)

    def _columns(self, name: str, times: Array, columns: rr.ComponentColumnList) -> None:
        if len(times) == 0:
            return
        self.newest = max(self.newest, float(times.max()))
        index = rr.TimeColumn(TIMELINE, duration=times)
        rr.send_columns(self.path(name), indexes=[index], columns=columns, recording=self._recording)
        self.shown.add(name)


class Scene:
    """All vehicles of a log. `handlers` say how to show channels that begin with `/extra/` better than as plots.

    `is_local` is what `strapdown_viewer.log.is_local` says of the log.
    """

    def __init__(
        self,
        recording: rr.RecordingStream,
        handlers: Mapping[str, Handler] | None = None,
        is_growing: bool = False,
        is_local: bool = False,
    ) -> None:
        self._is_growing = is_growing
        self._plane_at = Plane.local_at if is_local else Plane.at
        self.vehicles: dict[int, Vehicle] = {}
        self._recording = recording
        self._handlers = dict(handlers or {})
        self._plane: Plane | None = None
        rr.log(WORLD, rr.ViewCoordinates.FRD, static=True, recording=recording)

    def add(self, entries: list[Entry]) -> None:
        """Show more messages of the log. They come after those that were added before."""
        channels: dict[tuple[int, str], list[Row]] = defaultdict(list)
        for channel, fields in entries:
            if channel == "/start" and self._plane is None:
                self._plane = self._plane_at(np.array(fields["position_ecef_m"], dtype=np.float64))
            channels[fields["vehicle"], channel].append(fields)
        if self._plane is None:
            return
        for (number, channel), rows in channels.items():
            if number not in self.vehicles:
                self.vehicles[number] = Vehicle(number, self._recording, self._plane, self._is_growing)
            self._show(self.vehicles[number], channel, rows)
        for vehicle in self.vehicles.values():
            vehicle.match_truths()
            vehicle.show_silences()

    def _show(self, vehicle: Vehicle, channel: str, rows: list[Row]) -> None:
        _, kind, *rest = channel.split("/", 2)
        name = _safe("".join(rest))
        if channel in self._handlers:
            self._handlers[channel](vehicle, rows)
        elif kind == "extra":
            vehicle.add_extras(name, rows)
        elif kind == "truth":
            vehicle.add_truths(rows)
        elif kind == "solution":
            vehicle.add_solutions(name, rows)
        elif kind == "report":
            vehicle.add_reports(name, rows)
        elif kind != "start" and "measured_at_us" in rows[0]:
            vehicle.add_events(kind, rows)


COVARIANCES = [
    ("position", "position_covariance_ned_m2", "m", 1.0),
    ("velocity", "velocity_covariance_ned_m2_s2", "m/s", 1.0),
    ("attitude", "attitude_covariance_ned_rad2", "deg", float(np.degrees(1.0))),
]
"""What a solution says about its own errors: the quantity, the field, the unit in the plots, and how many of these the
unit of the field has."""


UNITS = {
    "_m_s2": "m/s²",
    "_m_s": "m/s",
    "_rad_s": "rad/s",
    "_deg_s": "deg/s",
    "_m": "m",
    "_rad": "rad",
    "_deg": "deg",
    "_us": "us",
    "_s": "s",
    "_pa": "Pa",
}
"""The units at the end of the fields' names, longer ones first."""


def _show_imu(vehicle: Vehicle, name: str, times: Array, rows: list[Row]) -> None:
    interval = column(rows, "interval_us")[:, None] / 1e6
    rate = np.degrees(column(rows, "angle_rad") / interval)
    force = column(rows, "velocity_m_s") / interval
    vehicle.scalars(f"sensors/{name}/rate", times, rate, [f"{axis} (deg/s)" for axis in BODY])
    vehicle.scalars(f"sensors/{name}/specific_force", times, force, [f"{axis} (m/s²)" for axis in BODY])


def _show_positions(vehicle: Vehicle, name: str, times: Array, rows: list[Row]) -> None:
    positions = vehicle.plane.positions(column(rows, "position_ecef_m"))
    colour = style.FIX if name == "gnss" else vehicle.colour_of(name)
    vehicle.points(f"{WORLD}/fixes/{name}", times, positions, colour)


def _show_mag(vehicle: Vehicle, name: str, times: Array, rows: list[Row]) -> None:
    field = 1e6 * column(rows, "field_body_t")
    vehicle.scalars(f"sensors/{name}/field", times, field, [f"{axis} (uT)" for axis in BODY])


def _show_number(field: str, quantity: str, label: str) -> Callable[[Vehicle, str, Array, list[Row]], None]:
    def show(vehicle: Vehicle, name: str, times: Array, rows: list[Row]) -> None:
        vehicle.scalars(f"sensors/{name}/{quantity}", times, column(rows, field)[:, None], [label])

    return show


def _show_odometry(vehicle: Vehicle, name: str, times: Array, rows: list[Row]) -> None:
    for field in ("forward_m_s", "right_m_s", "turn_rate_rad_s"):
        measured = [index for index, row in enumerate(rows) if row.get(field)]
        if measured:
            values = np.array([[rows[index][field]["value"]] for index in measured])
            vehicle.scalars(f"sensors/{name}/{field}", times[measured], values, [titled(field)])


def _show_velocity(vehicle: Vehicle, name: str, times: Array, rows: list[Row]) -> None:
    velocity = column(rows, "velocity_ned_m_s")
    vehicle.scalars(f"sensors/{name}/velocity", times, velocity, [f"{axis} (m/s)" for axis in NED])


SENSORS: dict[str, Callable[[Vehicle, str, Array, list[Row]], None]] = {
    "imu": _show_imu,
    "spare_imu": _show_imu,
    "gnss": _show_positions,
    "position": _show_positions,
    "velocity": _show_velocity,
    "mag": _show_mag,
    "baro": _show_number("pressure_pa", "pressure", "pressure (Pa)"),
    "airspeed": _show_number("dynamic_pressure_pa", "dynamic_pressure", "dynamic pressure (Pa)"),
    "range": _show_number("distance_m", "distance", "distance (m)"),
    "odometry": _show_odometry,
    "water_speed": _show_odometry,
    "heading": _show_number("heading_rad", "heading", "heading (rad)"),
}


def _courses(velocity: Array) -> Array:
    """The compass courses in degrees, from 0 to 360, with gaps while the vehicle hardly moves."""
    courses = np.degrees(np.arctan2(velocity[:, 1], velocity[:, 0])) % 360.0
    return np.where(np.hypot(velocity[:, 0], velocity[:, 1]) < SLOWEST_COURSE, np.nan, courses)


def _colours(colours: Sequence[int]) -> np.ndarray:
    return np.array(colours, dtype=np.uint32)


def column(rows: list[Row], field: str) -> Array:
    """The numbers that a field has, one row for each message."""
    return np.array([row[field] for row in rows], dtype=np.float64)


def times_of(rows: list[Row], field: str = "time_us") -> Array:
    """The times in seconds that are in a field."""
    return column(rows, field) / 1e6


def _kind(kind: str | dict[str, int]) -> str:
    """The name of a kind of measurement, such as `gnss_position`, or `position_7` for one of source 7."""
    if isinstance(kind, str):
        return kind
    [(name, source)] = kind.items()
    return f"{name}_{source}"


def titled(field: str) -> str:
    """The name of a field in words, with its unit in brackets: `speed_m_s` becomes `speed (m/s)`."""
    for suffix, unit in UNITS.items():
        if field.endswith(suffix):
            return f"{field.removesuffix(suffix).replace('_', ' ')} ({unit})"
    return field.replace("_", " ")


def _flat(row: Row, prefix: str = "") -> list[tuple[str, Any]]:
    """The fields of a message, and those of the objects in it."""
    flat = []
    for field, value in row.items():
        if prefix or field not in ("vehicle", "time_us"):
            name = f"{prefix}{_safe(field)}"
            flat += _flat(value, f"{name}/") if isinstance(value, dict) else [(name, value)]
    return flat


def _is_numeric(value: Any) -> bool:
    if isinstance(value, list):
        return len(value) > 0 and all(_is_numeric(part) and not isinstance(part, list) for part in value)
    return isinstance(value, int | float) and not isinstance(value, bool)


def _word(value: str | bool | None) -> str | None:
    return {True: "yes", False: "no", None: None}.get(value, value) if not isinstance(value, str) else value


def _safe(name: str) -> str:
    """A name that can be a part of a path in the viewer."""
    return re.sub(r"[^\w-]+", "_", name) or "_"
