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
- **With a `Ukf`, state less than 41° for the heading at the start.** Otherwise some of the states that it tries are more than half
  a turn away. An EKF has no such limit.

The [vehicle that hovers](../simulator.md#a-closed-loop) has both sensors.

## Next

- [Alignment at rest](alignment.md): how all of this starts.
