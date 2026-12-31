# The log format

This is what another program needs to read a log or to write one. In Rust, `strapdown_cli::log` does both. In Python,
[`log.py`](https://github.com/jbrodovsky/strapdown-rs/blob/main/viewer/src/strapdown_viewer/log.py) reads one.

A log is an [MCAP](https://mcap.dev) file, for which there are libraries in many languages. It isn't compressed. A metadata
record with the name `strapdown` comes first, and says `"format": "2"`. Refuse any other number.

If the vehicles are nowhere on the Earth, such as a robot in a room, that record also says `"frame": "local"`. A field with
`ecef` in its name then has the axes of the room, of which the third points down, and `ned` has the same axes. Refuse any other
frame. Without `frame`, the log is on the Earth. `strapdown replay` refuses a local log, because an INS needs a place on the
Earth.

Each message is a JSON object on the channel of its kind. The first field is always `vehicle`, a number that is 0 if there
is only one.

## Conventions

- Names end in their unit. Times are whole microseconds, on one clock for the whole log.
- `ecef` is the Earth-fixed frame of WGS 84. `ned` is north, east and down at the vehicle. `body` is forward, right and
  down.
- Three numbers are a list, a matrix is a list of rows, and a quaternion is `[w, x, y, z]`.
- A sensor event has `measured_at_us`, and `available_at_us`, which is when the estimator got it. Events are in the order
  of the second one.
- `sigma` is a standard deviation.

## Sensor events

All of them have the two times as well.

| Channel | Fields |
|---|---|
| `/imu` | `interval_us`, and over that interval the integrated rate `angle_rad` and specific force `velocity_m_s`, both in body axes |
| `/spare_imu` | the same from another IMU of the vehicle, with its number `imu`, from 1 on |
| `/imu_gap` | `until_us`: there is no data of the first IMU until then |
| `/gnss` | `position_ecef_m`, `position_covariance_ned_m2`, `has_height` (if false, the height in the two before it only stands in for one; without this field, it is true), and `velocity`, whose `kind` is `none`, `ground` (with `north_east_m_s` and `covariance_ne_m2_s2`) or `full` (with `velocity_ecef_m_s` and `covariance_ned_m2_s2`) |
| `/baro` | `pressure_pa`, `sigma_pa` |
| `/mag` | `field_body_t`, `sigma_t` |
| `/airspeed` | `dynamic_pressure_pa`, `sigma_pa` |
| `/range` | `distance_m`, `sigma_m` |
| `/position` | `source`, `position_ecef_m`, `covariance_ned_m2`, `has_height` (if false, the third numbers in the two before it only stand in for a height; without this field, it is true), `lever_arm_body_m`, `is_reference` |
| `/velocity` | `source`, `velocity_ned_m_s`, `covariance_ned_m2_s2`, `lever_arm_body_m` |
| `/water_speed` | `source`, and `forward_m_s` and `right_m_s`, each with a `value` and a `sigma` if it was measured |
| `/odometry` | `source`, and `forward_m_s`, `right_m_s` and `turn_rate_rad_s`, each with a `value` and a `sigma` if it was measured |
| `/heading` | `source`, `heading_rad`, `sigma_rad` |
| `/custom` | `source`, and up to eight `values` of a sensor that strapdown doesn't know. Its driver says what they are |

`source` is a number that tells sensors of one kind apart.

## What the estimators say

| Channel | Fields |
|---|---|
| `/start` | `time_us`, `position_ecef_m`, `velocity_ecef_m_s`, `attitude_body_to_ecef_wxyz`, `sigmas`, and `biases` if any are known |
| `/solution/<name>` | `time_us`, position, velocity and attitude as in `/start`, `accel_bias_m_s2`, `gyro_bias_rad_s`, `position_covariance_ned_m2`, `velocity_covariance_ned_m2_s2`, `attitude_covariance_ned_rad2` |
| `/report/<name>` | what was done with a measurement: `measured_at_us`, `kind`, `nis`, `degrees_of_freedom`, `outcome` |
| `/truth` | in a simulation: `time_us`, position, velocity and attitude as in `/start`, `rate_rad_s`, `airspeed_m_s` |

`<name>` is that of the estimator. The `outcome` is `accepted`, `rejected`, `forced` or `unused`, and `nis` is `null` if
there is none. The attitude's covariance is that of a small rotation about north, east and down.

There is a new `/start` wherever an estimator starts again, such as after a long gap in the IMU data.

## Messages of your own

A program can add channels that begin with `/extra/`. Their messages have a `vehicle` and a `time_us`, and any other fields.
A replay passes over them.

`strapdown replay` writes one itself if its config [withholds or corrupts fixes](replay.md#with-fewer-and-worse-fixes).
`/extra/recorded_fix` has each fix that the estimators didn't get as it was recorded: `withheld`, which is `true` or
`false`, and the recorded `position_ecef_m`.

A reader should pass over a channel that it doesn't know if it only shows the log. `strapdown replay` refuses one that
doesn't begin with `/extra/`, as it could be a sensor that the result depends on.

## While it is written

A program writes to `flight.mcap.partial`, and gives the file its name once it is complete. If there is such a file already,
it writes to `flight.mcap.partial-1`. The messages come in chunks of 64 KiB, and each has a checksum. To follow a log, read
one whole chunk after the other. A program that is stopped leaves a file without an end, whose complete chunks are good.
[`strapdown repair`](replay.md#a-log-that-was-cut-short) makes a whole log of those that can be read.

MCAP allows messages outside of chunks too. The viewer reads them, but they have no checksum.
