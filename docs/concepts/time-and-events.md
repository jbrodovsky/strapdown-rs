# Time and sensor events

## Time

Time is a whole number of microseconds, `Micros(u64)`, from a start that you choose. All events of one run must come from
the same clock. Whole numbers don't lose digits in a long flight, and the same run gives the same bits again.

## Events

A `SensorEvent` has the time of the measurement, `measured_at`, and a sample:

| `SensorSample` | What it is | What an `Ins` does with it |
|---|---|---|
| `Imu` | how much the vehicle turned and how much its velocity changed since the last sample | moves the state on |
| a gap | a time without IMU data | bridges it, and trusts the result less |
| `Gnss` | a fix: position, and velocity if the receiver gives it, with their standard deviations | corrects the state |
| `Baro` | air pressure | corrects the height, if the state has a bias for it |
| `Mag` | the magnetic field along the axes of the body | corrects the heading, if the state has a bias for it |
| `Airspeed` | the dynamic pressure of the air that comes from ahead | shows the wind, or the velocity without GNSS, if the state has the wind |
| `Position` | a position from something other than GNSS, such as a map, and which source it is from | corrects the state |
| `Velocity` | the same for a velocity | corrects the state |
| `Odometry` | the speed along the axes of the vehicle and its turn rate, or some of these | corrects the velocity with each speed, and leaves the turn rate |
| `WaterSpeed` | the speed of a boat through the water, along its axes | shows the current, or the velocity without GNSS, if the state has the current |
| `Heading` | where the vehicle points, from something other than a magnetometer | reports it as `Unused` |

| `Range` | how far it is to the ground along an axis of the vehicle | nothing: it is for an autopilot |

A [`PlanarNavigator`](../navigation/flat-ground.md) uses all of an `Odometry` sample. `Range` is for a [`LocalNavigator`](../navigation/room.md), and
`Heading` is for these two.

A sensor that none of these fits can still take part, as a [measurement of your own](../extending/measurements.md).

## IMU samples are increments

An `ImuIncrement` has the *change* of the angle and of the velocity over an interval, not a rate and an acceleration. An
interval has no holes, so nothing is lost between two samples. If your IMU gives rates, multiply them by the interval,
and stamp the event with the end of it.

An accelerometer doesn't measure gravity. One that lies still on a table measures the push of the table, 9.8 m/s²
upwards. That is called the specific force.

## Fixes between two IMU samples

A fix hardly ever comes at the time of an IMU sample. An `Ins` cuts the IMU sample in two at the time of the fix. To use
the state of the nearest sample instead would be wrong: at 25 m/s and 10 ms, the vehicle has moved on by 0.25 m.

A fix can arrive a little before the IMU sample that goes past its time. It then waits for it, and up to four can wait.
A fix that is older than the state of the filter isn't used, and is reported as `Unused`, unless you choose one of two ways
to use [late fixes](../navigation/late-fixes.md).

## Reports

`handle` also takes a closure, and calls it with a `MeasurementReport` for each measurement that it decided about: what
it was, how far it was from what the filter expected (the NIS), and the `Outcome`. The outcome is `Accepted`, `Rejected`,
`Forced` or `Unused`. [Gates and wrong fixes](../navigation/gates.md) explains them.
