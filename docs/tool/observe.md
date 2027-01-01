# What a flight can't show

A scale error of the accelerometer can't be found in level, steady flight. The heading can't be found without an acceleration or a magnetometer.
A filter that has states for them doesn't say so: it just never gets better. `strapdown observe` says it before you build the filter, from the same
scenario as [`simulate`](simulate.md):

```bash
cargo run --release -p strapdown-cli -- observe examples/observe.toml
```

That vehicle flies straight on, makes two circles, flies on, and turns to the left. Its filter has a [state](states.md) for every scale error and misalignment of a cheap IMU, 33 in
all. These are some of them:

```text
state                                         at the start        is left  times better         shown the most by
position north                                      2.00 m        0.389 m          5.14    straight on, 0 to 25 s
attitude north                                    1.00 deg      0.153 deg          6.54    straight on, 0 to 25 s
attitude down                                     2.00 deg      0.426 deg          4.70       turning, 75 to 85 s
accelerometer bias down                       0.0643 m/s^2   0.0138 m/s^2          4.64    straight on, 0 to 25 s
gyroscope bias down                            0.224 deg/s  0.00840 deg/s          26.6       turning, 25 to 65 s
accelerometer calibration down by down             0.300 %        0.131 %          2.29       turning, 25 to 65 s
gyroscope calibration right by right               0.500 %       0.0585 %          8.55       turning, 25 to 65 s
```

Each row has one standard deviation: the one that the filter is told at the start, and the one that is left if all measurements are used. The
last column is the part of the way that showed the most. A state counts as shown if more than half of its uncertainty is gone.

This is the same without the turns, for `legs = [{ for_s = 100.0 }]`:

```text
state                                         at the start        is left  times better        shown the most by
position north                                      2.00 m        0.383 m          5.22  straight on, 0 to 100 s
attitude north                                    1.00 deg      0.382 deg          2.62  straight on, 0 to 100 s
attitude down                                     2.00 deg       2.00 deg          1.00                not shown
accelerometer bias down                       0.0643 m/s^2   0.0268 m/s^2          2.40  straight on, 0 to 100 s
gyroscope bias down                            0.224 deg/s    0.180 deg/s          1.24                not shown
accelerometer calibration down by down             0.300 %        0.273 %          1.10                not shown
gyroscope calibration right by right               0.500 %        0.500 %          1.00                not shown
```

Now nothing shows the heading or the vertical scale error. Below the table is what the measurements can't tell apart, such as:

```text
- accelerometer bias right with attitude north: 100 % is left
- accelerometer calibration down by down with accelerometer bias down: 100 % is left
```

In level flight the accelerometer always reads the same along down. A scale error and a bias look alike then, so only their sum is known. A turn in
which the vehicle leans makes the reading larger, and that tells them apart. In the same way, a tilt looks like a sideways bias.

`--json FILE.json` writes how much is left after every second, and all parts of the way.

## What a log shows

`strapdown observe` also takes the config of a [replay](replay.md). It then says the same of the way in that log: of a real drive or flight, or of a
simulated vehicle that something commands. Of a log with several runs, it takes the first.

```bash
strapdown observe replay.toml
```

The log of a simulation has the true motion, by which the parts of the way are named. A real one doesn't, so all of it is one part, called `moving`; how
much is left over time is in the JSON file all the same.

A program of yours can call `observability_of_log` for this, and `error_budget_of_log` for the [budget](budget.md) of the way in a log.

## Blocks that you choose

The filter can have the blocks of [`[estimator.blocks]`](states.md#a-filter-with-a-list-of-blocks), or
[states of your own](../extending/measurements.md#in-a-program-with-configs). Ask this first after you add a state: if the way doesn't show it, the filter
can't learn it. A car that turns half way round shows where its antenna sits, but not how high, with `gnss_lever_arm = { start_m = 0.5 }`:

```text
state                       at the start        is left  times better       shown the most by
GNSS lever arm forward           0.500 m        0.108 m          4.61     turning, 20 to 40 s
GNSS lever arm right             0.500 m       0.0401 m          12.5     turning, 20 to 40 s
GNSS lever arm down              0.500 m        0.485 m          1.03               not shown
```

A block that is left out isn't in the table. One that is only considered is, with what the filter could learn if it estimated it.

## What to do with a state that isn't shown

- Fly so that it is. For the heading that is an acceleration, and another one if the gyroscope's bias isn't known, because a single one doesn't say whether the heading was wrong
  from the start or has drifted since.
- Add a sensor. A magnetometer shows the heading at once, as well as its own bias is known.
- Leave the state out. Then the filter knows nothing of that error, and [`strapdown budget`](budget.md) says what it costs.

## What it doesn't show

- **It is about the start.** The numbers say how well the measurements of the whole way pin down the states at its beginning. How large the errors are
  at some later time is a matter for [`budget`](budget.md).
- **It is a bound.** The noise of the IMU and the walk of its biases aren't in it, so a filter always learns less.
- **It depends on what was known before.** A state that the config says is known well has little left to show. The deviations at the start are those of `[start]` and of the IMU.
- **It is linear.** What only a large error would show isn't there.
- Only an estimator of the kind `ekf` can do it, and in a scenario only on a vehicle that needs no commands, without faults other than an `outage`.

`estimate::observability` has the mathematics, for a filter of your own.
