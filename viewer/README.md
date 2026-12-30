# strapdown-viewer

`strapdown-view` shows a log of strapdown in the [Rerun](https://rerun.io) viewer: the track in 3D, the estimates and what
the filter says about them, their errors if the log has the truth, and which sensors are heard and used.

```bash
uv run --project viewer strapdown-view target/replay/replay.mcap            # a log
uv run --project viewer strapdown-view --follow flight.mcap                 # a log that is being written
uv run --project viewer strapdown-view flight.mcap --save flight.rrd        # a file for the viewer
uv run --project viewer strapdown-view flight.mcap --connect rerun+http://192.168.1.5:9876/proxy
```

[uv](https://docs.astral.sh/uv/) installs what it needs, the viewer included. The guide has [a page about it](https://jbrodovsky.github.io/strapdown-rs/tool/view/).

This is a Python package beside the Rust crates, and no crate depends on it. Rerun's Rust library needs a C compiler and
several hundred crates, which strapdown does without. Only `log.py` reads the log, and it knows nothing of Rerun, so
another viewer can take the place of this one. [The log format](https://jbrodovsky.github.io/strapdown-rs/tool/log-format/) has a page too.

## A dashboard of your own

A program can log messages of its own on channels that begin with `/extra/`. Their numbers are plots, and their words are
lanes, without any code. To show one better, write a handler, and give it to `run`:

```python
import sys

from strapdown_viewer import Dashboard, run
from strapdown_viewer.layout import plot
from strapdown_viewer.scene import column, times_of


def add_battery(vehicle, rows):
    vehicle.scalars("battery/voltage", times_of(rows), column(rows, "voltage_v")[:, None], ["voltage (V)"])


def tabs(vehicle):
    return [plot(vehicle, "Battery (V)", "battery/voltage")] if "battery/voltage" in vehicle.shown else []


sys.exit(run(Dashboard("robot", {"/extra/battery": add_battery}, tabs), "robot-view"))
```

A handler gets the new messages of its channel, each time that there are some. `Vehicle` has methods for plots, dots,
lanes, tracks and points in 3D, and `show` takes anything else that Rerun can draw.

## Working on it

`just viewer` in the repository makes a log, and then checks the format, the lints, the licenses and the tests.

## License

Licensed under either the Apache License, Version 2.0 or the MIT license, at your option.
