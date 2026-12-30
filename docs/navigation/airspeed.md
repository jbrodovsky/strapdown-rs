# Airspeed and wind

An airspeed sensor measures how fast the vehicle moves through the air. The air moves too. So the filter estimates the wind
as a part of its state, along north and east:

$$
z = \lVert v - w \rVert + \text{noise}.
$$

While there is GNSS, the velocity $v$ over the ground is known and the airspeed shows the wind $w$. When GNSS is lost, the wind
is still known, and now the airspeed keeps the velocity from drifting off.

An airspeed has no direction. **An aircraft that flies on its wings** turns its nose into the air that comes at it, so there
the heading says in which direction it moves through the air. The filter can use that as a second measurement: the velocity
through the air to the right is zero, give or take a sideslip.

!!! warning "Not for a multirotor"
    It flies sideways as well as ahead, and a sideslip of zero is wrong for it. That is why this is off until you set it.

## What it is worth

A simulated aircraft weaves with 25 m/s in a wind of 8.5 m/s, with gusts of 1 m/s. It has GNSS for a minute and then none for
another. This is how far off the position was at the end, as the RMS of 40 flights:

| IMU | Without airspeed | With it | And with the sideslip |
|---|---|---|---|
| a BMI088, shaken to 5 times its noise | 128 m | 57 m | 57 m |
| the same, shaken to 25 times | 302 m | 71 m | 66 m |

The better the IMU, the less there is to win. And over a longer time the wind changes: what is left of its error moves the
position by that many metres each second.

## In strapdown

Take a state that has the wind, such as `NavState21`, and give the `Ins` the events of the sensor. Without that state it reports them
as `Unused`, as it does with those below the least airspeed.

- `InsConfig::least_airspeed`, 8 m/s by default, is the airspeed from which on the sensor is used. A slow vehicle has next to no
  dynamic pressure, and the sensor only reads what comes from ahead.
- `InsConfig::sideslip` is how far the nose is off from where the aircraft flies to through the air, as a standard deviation.
  PX4 takes 0.3 rad, about 17°.
- `InsNoise::wind` is how fast the wind changes. **Rather too much than too little:** with 0.05 m/s/√s, the simulated filter was
  3 to 4 times as wrong as it said. `WindWalk::LIGHT_TURBULENCE`, 0.4 m/s/√s, is what gusts of 1 m/s that last for 12.5 s are, and
  `WindWalk::of_gusts` calculates others.

The wind starts at zero, with a standard deviation of 10 m/s along each axis. `NavState21` also has the biases
of a [barometer and a magnetometer](barometer-magnetometer.md), and works without these sensors. `NavState<f64, 2, 17>` has the wind alone.

In the config of a [replay](../tool/replay.md):

```toml
[[estimator]]
kind = "ekf"
airspeed = true
sideslip_deg = 17.0   # only for an aircraft that flies on its wings
```

## Next

- [Wheels and other odometry](odometry.md): a speed over the ground.
- [Scale errors and misalignment](imu-calibration.md): the errors of the IMU that show when the vehicle turns.
- [Alignment at rest](alignment.md): how all of this starts.
