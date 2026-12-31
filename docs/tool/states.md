# What a filter estimates

The keys of an estimator decide which states its filter has: `baro` and `mag` add the biases of a barometer and a magnetometer, `airspeed` adds
the wind, and `imu_calibration` the scale errors and the misalignment of the IMU. `strapdown states` lists them in the order of the filter's
covariance, and says which of them each measurement shows:

```bash
cargo run --release -p strapdown-cli -- states my-replay.toml
```

It takes a config for `replay` or a scenario for `simulate`, and describes the filter of each estimator in it. No recording is read. This
is an EKF with `baro = true`, `mag = true`, `standstill = true` and `gnss_lever_arm_m = [0.4, 0.0, -0.2]`:

```text
ekf: 19 states

state                        index   unit      needed by
position, x                      0      m              -
position, y                      1      m              -
position, z                      2      m              -
velocity, x                      3    m/s              -
velocity, y                      4    m/s              -
velocity, z                      5    m/s              -
attitude, x                      6    rad              -
attitude, y                      7    rad              -
attitude, z                      8    rad              -
accelerometer bias, forward      9  m/s^2  accelerometer
accelerometer bias, right       10  m/s^2  accelerometer
accelerometer bias, down        11  m/s^2  accelerometer
gyroscope bias, forward         12  rad/s      gyroscope
gyroscope bias, right           13  rad/s      gyroscope
gyroscope bias, down            14  rad/s      gyroscope
barometer bias, up              15      m      barometer
magnetometer bias, forward      16      T   magnetometer
magnetometer bias, right        17      T   magnetometer
magnetometer bias, down         18      T   magnetometer

measurement          shows        given by
gnss_position     0-2, 6-8   GNSS receiver
gnss_velocity   3-8, 12-14   GNSS receiver
baro_height        0-2, 15       barometer
mag_heading     6-8, 16-18    magnetometer
standing_still         3-5   an assumption
imu_at_rest           6-14   an assumption
position               0-2  another source
velocity               3-5  another source
odometry               3-8  another source
```

Position, velocity and attitude are along the [Earth-fixed axes](../concepts/frames-and-units.md), and the biases along those of the body. A
measurement shows a state if that state changes what the sensor should read. Here, the GNSS velocity shows the attitude and the gyroscope's
bias only because the antenna is beside the IMU. Without the lever arm, it shows 3-5 alone.

**"Shows" is what the filter's model knows,** not all of the physics. With a lever arm and `imu_calibration`, the turn rate that moves
the antenna depends on the gyroscope's calibration too, but the model of the GNSS velocity leaves that out, and so does the list.

**A state that no measurement shows isn't lost.** A filter finds the bias of a gyroscope from how the velocity goes wrong over time. But it
takes longer, and the vehicle has to move for it. A line under the tables names those states, if there are any. It also shows a state that nothing
measures at all: with `mag = true` alone, the filter has a state for the barometer's bias, but gets no height from one.

**"Given by" says what a measurement needs**: a sensor, another source than a GNSS receiver, or only an assumption about the
vehicle, such as that it stands still. For a scenario there is one column more, "in the scenario", which says whether its simulated vehicle
has the sensor. An assumption has a dash there: it needs no sensor, and nobody checks it against the vehicle. If an estimator
counts on a sensor that the vehicle doesn't have, a line under the table names it:

```text
The vehicle of the scenario has no barometer or magnetometer, so nothing gives this estimator baro_height or mag_heading.
```

For a replay there is no such column, because the recording isn't read.

`position` and `velocity` are those of [a source other than GNSS](../extending/measurements.md). Each such fix brings its own lever arm, which
isn't in the list. A measurement of your own isn't in it either.

## For a program

`--json states.json` writes a list with an object for each estimator. `shows` has the places of the states:

```json
{
  "name": "ekf",
  "states": [
    { "index": 0, "block": "position", "component": "x", "unit": "m", "needed_by": null }
  ],
  "measurements": [
    { "name": "gnss_position", "shows": [0, 1, 2, 6, 7, 8], "given_by": "GNSS receiver", "in_scenario": null }
  ]
}
```

The names of the measurements are those of the reports in [a log](log-format.md). The unit of a ratio is empty. `in_scenario` is
`true` or `false` for a sensor in a scenario, and `null` for an assumption and for a replay.

## A filter with a list of blocks

Each sensor brings the states that it needs. `[estimator.blocks]` in a config chooses otherwise, for an EKF:

```toml
[[estimator]]
kind = "ekf"
baro = true

[estimator.blocks]
accel_bias = { role = "considered" }
mag_bias = { role = "left_out" }
gnss_lever_arm = { start_m = 0.3 }
gnss_error = { deviation_m = 3.0, time_constant_s = 100.0 }
```

- **`estimated`**, the default, is what a filter does with any state.
- **`considered`** is for a parameter that the drive shows too weakly: the filter counts with how uncertain it is, and never
  corrects it.
- **`left_out`** counts it as zero, and as sure.

A block that isn't named is as without the section, and without the section the filter is the same bit for bit. `strapdown setup`
prints all 14 with their defaults. What doesn't go together is refused before the replay, such as a barometer without a state for its bias.
Under the tables, a line names the states that are only considered, and the JSON has `"considered": true` for each.

[`examples/simulate-blocks.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/simulate-blocks.toml) simulates a
receiver that is off by 3 m for some 100 s and by 1 m anew in each fix. In its 60 runs, a filter without states for that error was
too sure of its position (a NEES per axis of 17 to 24, where 1 is right) and 3.3 m off (the median of the runs, over the ground).
One with them was as wrong as it said (1.0 to 1.3) and 2.3 m off. A third one only considers the bias of its gyroscope: its
heading is worse (0.41° instead of 0.26°), and it says so.

Such a filter has room for more states than it uses. The run above takes twice as long with it, so it is for replays and simulations. **For a vehicle,
build one with exactly its states:** a program that uses the library names a [list of blocks](../navigation/index.md), such as the
bias of the gyroscope and that of a magnetometer alone. `--blocks` describes such a filter with the settings of the config, in
place of the states that the config asks for:

```console
$ strapdown states examples/replay.toml --blocks gyro_bias,mag_bias
ekf with gyroscope bias, magnetometer bias: 15 states

state                       index   unit     needed by
position, x                     0      m             -
...
gyroscope bias, forward         9  rad/s     gyroscope
gyroscope bias, right          10  rad/s     gyroscope
gyroscope bias, down           11  rad/s     gyroscope
magnetometer bias, forward     12      T  magnetometer
magnetometer bias, right       13      T  magnetometer
magnetometer bias, down        14      T  magnetometer
```

The heading names the blocks, and the JSON has them under `blocks`, so that nobody takes the list for the states that the
estimator runs with. A list also decides the measurements: with `--blocks none`, a config with a barometer shows no
`baro_height`, because a filter without a state for the barometer's bias doesn't use it. Blocks that don't go together in one
filter are refused.

The blocks are `accel_bias`, `gyro_bias`, `baro_bias`, `mag_bias`, `wind` and `imu_calibration`, and `none` is position,
velocity and attitude alone. In place of `imu_calibration`, any of its four parts can be named: `accel_scale`,
`accel_misalignment`, `gyro_scale` and `gyro_misalignment`. `gnss_lever_arm` is the error of the lever arm to the
GNSS antenna, `gnss_error` the error of the receiver that lasts from fix to fix, `odometer_scale` the scale error of an odometer, `water_current` the current of the water, and `gnss_delay` the delay of the GNSS receiver. The config still has to be one that the tool can run: its own states decide whether a setting
is refused. In Rust, `StateLayout::of_blocks(list)` gives the states
of a list that is known only when the program runs.

## Other navigators

`--navigator local` describes the filter for [a room](../navigation/room.md), and `--navigator planar` the one for [flat
ground](../navigation/flat-ground.md), which no config can ask for.

In Rust, `NavState::layout`, `LocalNavigator::layout` and `PlanarNavigator::layout` have the states, and `observations` of each navigator's settings
has the measurements. With [several IMUs](../navigation/several-imus.md) there is a filter for each, and `RedundantIns::states` goes through
all of them.
