"""Arranges what a log has into tabs. A view for which the log has nothing is left out."""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from strapdown_viewer.scene import ANGLES, NED, SIGMAS, TIMELINE, WORLD, Scene, Vehicle, titled

Part = rrb.View | rrb.Container

EVERYTHING = rr.TimeRange(start=rr.TimeRangeBoundary.infinite(), end=rr.TimeRangeBoundary.infinite())
"""The whole log."""

QUANTITIES = {"height": "m", "ground_speed": "m/s", "climb_rate": "m/s", "course": "deg"} | dict.fromkeys(ANGLES, "deg")
"""The numbers that the truth and every estimator have, with their units."""


def blueprint(scene: Scene, tabs_of: dict[int, list[Part]] | None = None) -> rrb.Blueprint:
    """The layout for all vehicles of `scene`. `tabs_of` has more tabs for a vehicle, which come first."""
    tabs_of = tabs_of or {}
    pages = [
        rrb.Tabs(*tabs_of.get(number, []), *standard_tabs(vehicle), name=f"Vehicle {number}")
        for number, vehicle in sorted(scene.vehicles.items())
    ]
    if len(pages) == 1:
        body: Part = pages[0]
    else:
        body = rrb.Tabs(map_view(list(scene.vehicles.values()), "All vehicles"), *pages)
    time = rrb.TimePanel(state="collapsed", timeline=TIMELINE)
    return rrb.Blueprint(body, time, rrb.BlueprintPanel(state="collapsed"), rrb.SelectionPanel(state="collapsed"))


def standard_tabs(vehicle: Vehicle) -> list[Part]:
    """The tabs for what strapdown logs."""
    tabs = [overview(vehicle)]
    tabs += [navigation(vehicle, estimator) for estimator in vehicle.estimators]
    tabs += [motion(vehicle), sensors(vehicle)]
    tabs += [extra(vehicle, name) for name in names_under(vehicle, "extra")]
    return [tab for tab in tabs if tab is not None]


def overview(vehicle: Vehicle) -> Part | None:
    """Where the vehicle is, what its estimators do with the measurements, and how uncertain they are."""
    plots: list[Part | None] = [
        lanes(vehicle, "What the estimator does with each measurement", *_under(vehicle, r"estimate/", "/use/")),
    ]
    for estimator in vehicle.estimators:
        base = f"estimate/{estimator}"
        errors = [f"{base}/error/position/{axis}" for axis in NED]
        if errors[0] in vehicle.shown:
            plots += [
                plot(vehicle, _error_title(estimator, "position", axis), name)
                for axis, name in zip(NED, errors, strict=True)
            ]
        else:
            plots.append(plot(vehicle, f"{estimator}: standard deviation of the position", f"{base}/sigma/position"))
    column = stack(*plots, name="Health")
    space = map_view([vehicle])
    return rrb.Horizontal(space, column, name="Overview") if column else space


def navigation(vehicle: Vehicle, estimator: str) -> Part | None:
    """The errors of an estimator against what it says about them, and how well the measurements fit."""
    base = f"estimate/{estimator}"
    columns = []
    for quantity in ("position", "velocity", "attitude"):
        errors = [
            plot(vehicle, _error_title(estimator, quantity, axis), f"{base}/error/{quantity}/{axis}") for axis in NED
        ]
        sigma = plot(vehicle, f"Standard deviation: {quantity}", f"{base}/sigma/{quantity}")
        columns.append(stack(*errors) or sigma)
    consistency = plot(
        vehicle, "NIS per degree of freedom: about 1 on average", *_under(vehicle, base, "/consistency/")
    )
    biases = [plot(vehicle, f"Bias: {name}", f"{base}/{name}_bias") for name in ("gyro", "accel")]
    row = rrb.Horizontal(*[column for column in columns if column])
    below = [part for part in (consistency, *biases) if part]
    return rrb.Vertical(row, rrb.Horizontal(*below), row_shares=[3, 1], name=f"Navigation: {estimator}")


def motion(vehicle: Vehicle) -> Part | None:
    """The height, the speeds and the attitude, true and estimated."""
    bases = ["truth", *(f"estimate/{estimator}" for estimator in vehicle.estimators)]
    plots = [
        plot(vehicle, f"{quantity.replace('_', ' ').capitalize()} ({unit})", *(f"{base}/{quantity}" for base in bases))
        for quantity, unit in QUANTITIES.items()
    ]
    return grid(*plots, columns=2, name="Motion")


def sensors(vehicle: Vehicle) -> Part | None:
    """When each sensor was heard, how old its samples were, and what it measured."""
    heard = lanes(vehicle, "Heard", *_under(vehicle, "sensors/", "/heard"))
    delay = plot(vehicle, "Age of the samples when they came (ms)", *_under(vehicle, "sensors/", "/delay"))
    measured = [
        plot(vehicle, name.removeprefix("sensors/").replace("/", ": ").replace("_", " "), name)
        for name in _under(vehicle, "sensors/", "")
        if not name.endswith(("/heard", "/delay"))
    ]
    health = stack(heard, delay)
    readings = grid(*measured, columns=2)
    parts = [part for part in (health, readings) if part]
    return rrb.Horizontal(*parts, column_shares=[1, 2][: len(parts)], name="Sensors") if parts else None


def extra(vehicle: Vehicle, name: str) -> Part | None:
    """All that another program has logged on one channel."""
    fields = _under(vehicle, f"extra/{name}/", "")
    words = [field for field in fields if field in vehicle.lanes]
    numbers = [
        plot(vehicle, titled(field.removeprefix(f"extra/{name}/")), field) for field in fields if field not in words
    ]
    parts = [part for part in (lanes(vehicle, "States", *words), grid(*numbers, columns=2)) if part]
    return rrb.Vertical(*parts, name=name.replace("_", " ").capitalize()) if parts else None


# ---- Parts for the tabs of any dashboard ----


def map_view(vehicles: list[Vehicle], name: str = "Tracks") -> rrb.Spatial3DView:
    """The 3D view: whole tracks and all fixes, and where the vehicle is at the chosen time and how sure of that.

    The eye sees all tracks. While a log is still growing, the viewer places it itself.
    """
    whole_log = rrb.VisibleTimeRanges(rrb.VisibleTimeRange(TIMELINE, range=EVERYTHING))
    overrides = {
        f"/{vehicle.path(shown)}": whole_log
        for vehicle in vehicles
        for shown in vehicle.shown
        if shown.startswith(f"{WORLD}/fixes/") or (shown.startswith(f"{WORLD}/") and shown.endswith("_track"))
    }
    contents = [f"+ /{WORLD}/{vehicle.name}/**" for vehicle in vehicles]
    return rrb.Spatial3DView(
        origin=f"/{WORLD}", contents=contents, name=name, overrides=overrides, eye_controls=_eye(vehicles)
    )


def plot(vehicle: Vehicle, title: str, *names: str) -> rrb.TimeSeriesView | None:
    """A plot over time of those of `names` that the log has."""
    contents = [f"+ /{vehicle.path(name)}" for name in names if name in vehicle.shown]
    if not contents:
        return None
    axis = rrb.TimeAxis(view_range=EVERYTHING)
    return rrb.TimeSeriesView(
        origin="/", contents=contents, name=title, axis_x=axis, plot_legend=rrb.PlotLegend(corner="LeftTop")
    )


def lanes(vehicle: Vehicle, title: str, *names: str) -> rrb.StateTimelineView | None:
    """The lanes of those of `names` that the log has."""
    contents = [f"+ /{vehicle.path(name)}" for name in names if name in vehicle.shown]
    if not contents:
        return None
    axis = rrb.TimeAxis(view_range=EVERYTHING)
    return rrb.StateTimelineView(origin=f"/{vehicle.name}", contents=contents, name=title, time_view=axis)


def stack(*parts: Part | None, name: str | None = None) -> Part | None:
    """Those parts that there are, one under the other."""
    there = [part for part in parts if part]
    return rrb.Vertical(*there, name=name) if there else None


def grid(*parts: Part | None, columns: int, name: str | None = None) -> Part | None:
    """Those parts that there are, in rows."""
    there = [part for part in parts if part]
    return rrb.Grid(*there, grid_columns=min(columns, len(there)), name=name) if there else None


def names_under(vehicle: Vehicle, folder: str) -> list[str]:
    """The first parts of the names in a folder, such as those of the channels in `extra`."""
    return sorted({name.split("/")[1] for name in vehicle.shown if name.startswith(f"{folder}/")})


def _eye(vehicles: list[Vehicle]) -> rrb.EyeControls3D | None:
    """An eye in the south and above, that sees all tracks. `None` while these are still growing."""
    if any(vehicle.is_growing for vehicle in vehicles):
        return None
    boxes = np.array([vehicle.box for vehicle in vehicles if vehicle.box is not None])
    if len(boxes) == 0:
        return None
    lowest, highest = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
    middle, size = (lowest + highest) / 2.0, max(float(np.linalg.norm(highest - lowest)), 3.0)
    position = middle + size * np.array([-0.9, -0.35, -0.95])
    return rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital, position=position, look_target=middle, eye_up=[0, 0, -1])


def _under(vehicle: Vehicle, begin: str, part: str) -> list[str]:
    return sorted(name for name in vehicle.shown if name.startswith(begin) and part in name)


def _error_title(estimator: str, quantity: str, axis: str) -> str:
    return f"{estimator}: {quantity} error, {axis}, within {SIGMAS:.0f} sigma"
