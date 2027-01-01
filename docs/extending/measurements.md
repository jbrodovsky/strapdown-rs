# Measurements of your own

An `Ins` knows GNSS, a barometer and a magnetometer. Other things can show where a vehicle is: a camera that recognises a
place, a match with a map, beacons. There are two ways to use them, and neither changes strapdown:

| What you have | What to give the `Ins` | What it takes |
|---|---|---|
| a whole position or velocity | a `PositionFix` or a `VelocityFix`, as a sensor event | nothing more: every `Estimator` can take one, and a log can hold it |
| anything else, such as a distance or a direction | a `CustomMeasurement` | a model: what the filter should expect to measure |

## A position from another source

```rust
--8<-- "crates/strapdown-examples/src/beacon.rs:position"
```

`source` is a number that you choose. The reports give it back, as `MeasurementKind::Position(source)`, so you see which
source fits and which doesn't.

**Don't pass such a position off as a GNSS fix.** The reports then couldn't tell the two apart.

`is_reference` says whom to believe if the source and the filter disagree. Without it, a position that looks wrong is only
dropped, and changes nothing. With it, the fifth in a row is [fused all the same](../navigation/gates.md), as with GNSS. A
vehicle in a hall with motion capture needs that, because nothing else can bring its filter back. But a wrong match with a
map would then pull the filter away, so set it only for the source that you trust most.

In this example, GNSS leads a filter 30 m astray within a minute. Then a better source takes over, good to 2 m along each axis:

```bash
cargo run --release -p strapdown-examples --example led_astray
```

```text
20 flights, as a reference:
  largest error from 10 s after the change on: 3.6 m (best) 4.6 m (median) 10.5 m (worst)
  fixes rejected: 5 of 91 at most
20 flights, as any other source:
  largest error from 10 s after the change on: 19.1 m (best) 45.3 m (median) 1095.6 m (worst)
  fixes rejected: 87 of 91 at most
```

![The first flight. As a reference, the source brings the error from 27 m down to 1 m within 3 s. As any other source it is rejected for 19 s](../figures/led_astray.svg)

In other flights it is worse. A filter that rejects its only source drifts away with the IMU, until it is unsure enough to believe the source again.

## A model of your own

The distance to a beacon says less than a position. It needs a model, which has three parts: what the filter should
expect to measure in a given state, how uncertain the measurement is, and for an EKF how the expected number changes with
the state.

```rust
--8<-- "crates/strapdown-examples/src/beacon.rs:model"
```

These are traits of [estimate](https://jbrodovsky.github.io/estimate/). A fourth one tells the `Ins` what to call the
measurement and how to fuse it:

```rust
--8<-- "crates/strapdown-examples/src/beacon.rs:custom"
```

`Ins::with_custom` makes an `Ins` that takes them, and `handle_custom` gives it one:

```rust
--8<-- "crates/strapdown-examples/src/beacon.rs:hand_in"
```

It is fused at its own time, passes the gate and has a report, as all others do. For several sensors, make an enum of their
measurements.

An autopilot, a wrapper such as a `HeadingSearch` and a log only know sensor events. For those, put the numbers of your sensor into
a `CustomSample`, which is an event like any other, and write `from_sample` for your measurement. The `Ins` then reads it in
`handle`. An estimator that doesn't know it reports it as unused.

## A state for an error of the sensor

A sonar that takes the wrong speed of sound measures every distance too long, or every one too short. That isn't noise. A filter
with a state for the scale error can learn it, as it learns the biases of the IMU. strapdown doesn't know such a state, so
you bring it as an `OutsideBlock`: its name, how uncertain it is at the start, and how it changes in a step:

```rust
--8<-- "crates/strapdown-examples/examples/own_states.rs:block"
```

A block may have up to 31 states, with several quantities in it. `transition` gives the matrix that takes them through a step.
Without one, as here, they stay what they were but for the noise.

`blocks::outside(1)` in the [list of blocks](../navigation/index.md#which-state-to-choose) makes room for one state, after all others.
`WithOutside` wraps the filter so that each step moves it:

```rust
--8<-- "crates/strapdown-examples/examples/own_states.rs:filter"
```

The model of the measurement sees the state with `outside`. In the Jacobian it is the last column:

```rust
--8<-- "crates/strapdown-examples/examples/own_states.rs:model"
```

An `Ins` takes that filter like any other, and the distances with `with_custom` and `handle_custom` as above. If a table of the
states is to name yours, tell the layout:

```rust
--8<-- "crates/strapdown-examples/examples/own_states.rs:layout"
```

```bash
cargo run --release -p strapdown-examples --example own_states
```

GNSS is lost after a minute, and a distance to one of three beacons comes every second from the start on. The scale error is another in each of the 20
simulated flights, with a standard deviation of 2 %, or 60 m at 3 km:

```text
state 15: sonar scale, error
after 2 minutes        off (m)  stated (m)    ranges fused  mean NIS        scale off by
15 states               1772.3       170.2            24 %     372.7              1.52 %
15, and 2 % as noise      69.5        30.6           100 %       0.5              1.52 %
and the sonar scale        2.8         3.3           100 %       1.0              0.04 %
```

The first filter takes the sonar for right, and its gate throws most of the distances away. The second is told that each distance may be off by
2 %. It takes them all, but an error that is the same every time doesn't average out, so it is twice as wrong as it says. Only
the third finds out what is wrong, while it still has GNSS.

![The error over the ground in the first flight, with the scale error as noise and with a state for it](../figures/own_states.svg)

**The filter has to be able to see the state.** Here GNSS shows the position while the filter learns the scale. States that change with the
motion of the vehicle, or that move it, don't fit in an `OutsideBlock`. They need a [filter of your own](parts.md#bring-a-filter).

### In a program with configs

The estimators of a config get such states too, from a program that builds on `strapdown-cli`. An `OwnBlock` names the measurement
that belongs to an `OutsideBlock`, and `OwnStates::new(block)` goes into `own_states` of the `EstimatorConfig`. A replay, the late
measurements and `strapdown states` work with it as with the blocks of `[estimator.blocks]`, and `observability_of_log` says whether a
way [shows the states](../tool/observe.md). It has room for one to six states, and only an EKF can have them. An
[error budget](../tool/budget.md) refuses such a filter, because nothing says how large the real error is.

## Example

```bash
cargo run --release -p strapdown-examples --example beacon
```

GNSS is lost after a minute. A second later comes either nothing, a position from a map that is good to 10 m along each
axis, or the distance to one of three beacons, good to 2 m. Each comes once a second:

```text
Error over the ground, and what the INS stated for it, in metres:
time (s)           nothing               map           beacons
      60      0.4 (   0.6)      0.4 (   0.6)      0.4 (   0.6)
      80      6.9 (  12.1)      4.8 (   6.6)      5.0 (   2.8)
     100     59.4 (  58.8)      7.9 (   7.0)      3.1 (   2.7)
     120    187.0 ( 160.1)     10.0 (   7.0)      2.4 (   2.6)
     140    448.3 ( 334.9)     11.1 (   7.0)      4.9 (   2.7)
     160    916.6 ( 601.4)      3.7 (   7.0)      2.2 (   2.5)
     180   1645.0 ( 978.4)      7.6 (   7.0)      0.9 (   2.8)
```

![The error stays below 12 m with positions from a map, and below 7 m with distances to beacons](../figures/beacon.svg)

## What to look out for

- **The errors must be independent from one measurement to the next.** Those of a map often aren't: if it is wrong here, it
  is as wrong a metre further on. The filter then becomes too sure of itself. Give it [a state for the
  error](#a-state-for-an-error-of-the-sensor), state a larger uncertainty, or measure less often. The errors in the example are independent, so expect less from a real map.
- **No gate finds a source that drifts away slowly.** It pulls the solution along, and good GNSS fixes can then be the
  ones that look wrong. In simulated flights, a second position that drifted by 0.1 m/s took the vehicle 12 m off in two
  minutes, although GNSS was good all the time.
- **So decide which source goes first.** While GNSS is good, only compare the other one with the solution, and don't give
  it to the `Ins`.
- **Don't count the IMU twice.** If a source has smoothed its positions with data of the same IMU, give the filter what
  they were worked out from instead. The solution of another INS goes in as [a `KnownSolution`](../navigation/cascade.md).
- **Only the present state can be measured.** How far a camera moved between two images goes in as the mean velocity between
  them, if they are close together.
- **What comes too late isn't used.** A measurement from before the last IMU sample is reported as `Unused`, unless the
  `Ins` stores enough steps for [late ones](../navigation/late-fixes.md).
- **A `NavHealth` counts only positions and velocities.** If distances are all that you have, it says that the position
  isn't measured. A measurement that shows the whole position can call itself `MeasurementKind::Position`.
