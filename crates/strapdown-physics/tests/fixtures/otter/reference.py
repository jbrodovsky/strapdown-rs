"""Makes the reference for `tests/boat.rs` with the Otter of T. I. Fossen's Python Vehicle Simulator.

    git clone https://github.com/cybergalactic/PythonVehicleSimulator
    python reference.py PythonVehicleSimulator

It needs numpy only, and writes `turn.csv`, `zigzag.csv` and `drift.csv` beside itself. Those here are from its commit
85a47da8d861f715e217d1803539b8eb7fcfe5b6.

Its boat counts the load twice: in the mass, and as a weight that pulls on it. The reference is without the second, which
otherwise pulls the boat ahead with its propellers stopped. `--as-published` prints how far that takes it.
"""

import math
import sys
import types
from pathlib import Path

import numpy as np

# With 1 ms, Euler's method of the published model would still turn round up to a step late in the zigzag.
STEP = 0.00025


def load(root: Path):
    """The boat and the kinematics, without the packages' own `__init__`, which import the plots."""
    package = root / "src" / "python_vehicle_simulator"
    for name in ("", ".lib", ".vehicles"):
        module = types.ModuleType("python_vehicle_simulator" + name)
        module.__path__ = [str(package / name.strip("."))]
        sys.modules[module.__name__] = module
    from python_vehicle_simulator.lib.gnc import attitudeEuler
    from python_vehicle_simulator.vehicles.otter import otter

    return otter, attitudeEuler


def turn(_yaw, _state):
    """The left propeller is the faster one."""
    return 100.0, 60.0


def zigzag(yaw, state):
    """The same, but the other way round whenever the boat has turned by 20 degrees."""
    side = state.get("side", 1)
    if side * math.degrees(yaw) >= 20:
        side = state["side"] = -side
    return (100.0, 60.0) if side > 0 else (60.0, 100.0)


def stopped(_yaw, _state):
    return 0.0, 0.0


def run(otter, attitude_euler, control, seconds, current=0.0, as_published=False):
    """One row per second: time, north, east, yaw, the velocity forward and to the right, and the yaw rate."""
    boat = otter("stepInput", 0, current, 90)
    if not as_published:
        # By now, this is only used for the weight that pulls on the boat.
        boat.mp = 0.0
    eta, nu, propellers, state, rows = np.zeros(6), np.zeros(6), np.zeros(2), {}, []
    each = round(1 / STEP)
    for step in range(seconds * each + 1):
        if step % each == 0:
            rows.append((step // each, eta[0], eta[1], eta[5], nu[0], nu[1], nu[5]))
        asked = np.array(control(eta[5], state))
        nu, propellers = boat.dynamics(eta, nu, propellers, asked, STEP)
        eta = attitude_euler(eta, nu, STEP)
    return rows


def main():
    model = load(Path(sys.argv[1]))
    runs = {"turn": (turn, 40, 0.0), "zigzag": (zigzag, 40, 0.0), "drift": (stopped, 20, 0.5)}
    if "--as-published" in sys.argv:
        for name, arguments in {**runs, "still": (stopped, 20, 0.0), "ahead": (lambda *_: (90.0, 90.0), 20, 0.0)}.items():
            for as_published in (True, False):
                print(name, as_published, *(f"{number:.3f}" for number in run(*model, *arguments, as_published)[-1]))
        return
    for name, arguments in runs.items():
        lines = [",".join([str(row[0]), *(f"{number:.5f}" for number in row[1:])]) for row in run(*model, *arguments)]
        header = "seconds,north,east,yaw,forward,right,yaw_rate"
        (Path(__file__).parent / f"{name}.csv").write_text("\n".join([header, *lines]) + "\n")


if __name__ == "__main__":
    main()
