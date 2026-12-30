# Look at a log

`strapdown-view` shows a log in the [Rerun](https://rerun.io) viewer. It needs [uv](https://docs.astral.sh/uv/), which
downloads the rest, the viewer included. That takes about 800 MB on the disk. From the repository, with the log of
[a replay](replay.md):

```bash
uv run --project viewer strapdown-view target/replay/replay.mcap
```

![The navigation tab for a replay of the recording that is here, from before its ends were cut off. The standard deviations of position, velocity and attitude fall at the start, and have short peaks where fixes are missing. Below them are the NIS and the biases.](../figures/view_replay.png)

| Tab | What it shows |
|---|---|
| Overview | the tracks in 3D, which measurements each estimator used, and the height and the speed |
| Navigation | for each estimator, its errors between the bounds of 3 standard deviations, the NIS and the biases |
| Motion | roll, pitch, heading, course and velocities |
| Sensors | which sensors are heard, and what they measure |

**A replay of a recording has no truth**, so its navigation tab shows the standard deviations alone. The log of a
simulated flight has one, and then there are errors.

- The dart is the vehicle at the time of the cursor, and the ellipsoid round it is 3 standard deviations of its position.
- A lane says `silent` when a sensor hasn't been heard for more than about three of its usual intervals.
- The NIS per degree of freedom should be about 1 on average. If it is much larger, the filter is too sure of itself.
- A log with several vehicles has tabs for each.
- The height is above the ellipsoid. If the log is [nowhere on the Earth](log-format.md), it is above the origin of its own
  frame.

## While it is flown

```bash
uv run --project viewer strapdown-view --follow flight.mcap
```

This waits for a program that writes the log, such as a simulation that is started next, and shows it until the program
ends it, or has written nothing for 30 s. Programs write a log in pieces of 64 KiB, so the view is behind by the time that it takes to fill one: less than
a second with an IMU at 250 Hz, and longer with fewer messages.

## On another computer

`--save flight.rrd` writes a file that the viewer opens anywhere, and opens nothing itself. `--connect` sends the log to a
viewer that already runs on another computer. Start that one first:

```bash
uvx --from rerun-sdk==0.47.0 rerun --bind 0.0.0.0      # on the other computer, here 192.168.1.5
uv run --project viewer strapdown-view --follow flight.mcap --connect rerun+http://192.168.1.5:9876/proxy
```

The connection isn't encrypted, anyone in the network can reach that viewer, and the log has places in it. Do this only in
a network that you trust.

The Rerun viewer sends anonymous statistics about its use to its makers. `uv run --project viewer rerun analytics disable`
turns that off.

## Something else than Rerun

The log is a file of its own, which knows nothing about Rerun. [Its format](log-format.md) is on the next page. To add
plots for what your program logs, see the
[README of the viewer](https://github.com/jbrodovsky/strapdown-rs/blob/main/viewer/README.md).
