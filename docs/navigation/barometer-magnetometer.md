# Barometer and magnetometer

Both sensors have little noise and a bias that doesn't average out. So the filter estimates the bias as a part of its
state.

## The barometer

A pressure becomes a height with the standard atmosphere. The weather and the sea level make that height wrong by up to a
hundred metres or more, but the error changes slowly:

$$
z = h + b_{\text{baro}} + \text{noise}.
$$

GNSS shows how large $b_{\text{baro}}$ is. What the barometer adds is how the height *changes* between the fixes.

A change of the height is off too if the air is warmer or colder than on a standard day: by 3.5 % for 10 °C, which is
3.5 m over a climb of 100 m.

## The magnetometer

The measured field is levelled with the attitude of the filter. If its horizontal part points elsewhere than that of the
Earth's field, the vehicle is turned about the vertical by the angle between them. That angle is the measurement. The tilt
isn't corrected with it, because the field on board changes with the current in the motors, and that shouldn't tip the
vehicle.

Iron on board turns with the vehicle and is the bias. 1 µT across a horizontal field of 21 µT, as at 45° north, is 2.7°
of heading.

!!! warning "A field that comes on board in a hover isn't noticed"
    After 5 minutes with 5 µT more across the Earth's field, the heading was 13° off in simulation, and the filter stated
    1.75°. Calibrate the magnetometer on the vehicle, keep it away from the motor wires, and look at how the first dash
    after a long hover goes.

## In strapdown

Take the state that has the biases, and state the Earth's magnetic field where you are:

```rust
--8<-- "crates/strapdown-examples/src/hover.rs:filter"
```

Here `magnetic_field()` is 21 µT to the north, 1.5 to the east and 43 down, which is about right for 45° north, 10° east.

- `StartSigmas::baro_bias` and `mag_bias` say how large the biases can be. `InsNoise::baro_bias` and `mag_bias` say how
  quickly they walk.
- `InsConfig::unmodeled_magnetic_field`, 5 µT by default, allows for what isn't a bias. With zero, a filter was soon so
  sure of a wrong heading that it rejected good fixes.
- **With that allowance, the NIS of the heading is far below 1, and without it above 1.** The model leaves out that an
  error of the tilt turns the measured field, by the tangent of the field's dip. In simulated weaves with a noise of
  0.25 µT and no allowance, the NIS was about 1.0 at the magnetic equator, 1.03 at 45° north and 1.1 at 65° north. Another
  motion moves these in the second decimal. So in `strapdown simulate`, neither number says that the magnetometer is wrong.
- **With a `Ukf`, state less than 41° for the heading at the start.** Otherwise some of the states that it tries are more than half
  a turn away. An EKF has no such limit.

The [vehicle that hovers](../simulator.md#a-closed-loop) has both sensors.

## A phone in a car

The [import of a phone recording](../tool/replay.md#import-a-recording-of-your-own) keeps both sensors. Here is what they did
on real drives in 60 s without fixes, after each 120 s with them. Every line is a drive:

![With a barometer the height was better on all 25 drives. With a magnetometer the position was worse on all 5](../figures/phone_sensors.svg)

**Use the barometer.** Its config is

```toml
baro = true
baro_bias_walk_m_per_sqrt_h = 30.0
```

- Without fixes, the typical error of the height was about half as large, and the largest ones about a third. The horizontal
  position hardly changed.
- The bias walks faster than in the weather alone, for which the default of 6 is meant. With 6, the height between fixes that
  came every 5 s was about twice as far from the receiver's. With 30, it was 10 % farther than without a barometer, so there
  the barometer doesn't pay.
- An iPhone in a car can get fixes from the car's receiver, which [have no height](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown/src/gnss.rs).
  Then only their place is fused, and the barometer holds the height until one with a height comes: for 90 minutes in one drive.

**Leave the magnetometer out**, as is the default. The iron of the car was 14 to 206 µT strong at the phone, against 19 µT of
the Earth's horizontal field, and it changed during a drive. With the default settings the heading went wrong, and the
position with it. With settings that let the bias change quickly, the filter all but ignored the sensor, and was no better
than without it.

If you do use it, as on a walk, take an EKF. The import states 100 µT for the bias at the start, and with that a UKF
corrects the bias [in the wrong direction](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown/src/mag.rs).

The drives are private recordings of Android phones and iPhones. The noise that the import states and the walk of 30 were
chosen on five of them.

## Next

- [Airspeed and wind](airspeed.md): a sensor for what flies.
