# The error state and the filter

## Theory

The filter doesn't estimate the state itself but its **error**: 15 numbers for the position, the velocity, the attitude
and the biases of the accelerometers and gyroscopes. An attitude has only three numbers of error, although a quaternion has
four. The error is a small turn $\psi$ about the axes of the Earth, and is put right with a product, not a sum:

$$
q_+ = \operatorname{Exp}(\psi)\, q .
$$

From one IMU sample to the next, the mechanization moves the state, and the filter moves the covariance $P$ of the
error:

$$
P_+ = \Phi\, P\, \Phi^\top + Q .
$$

$\Phi$ says how errors become other errors, such as a tilt an acceleration and that a velocity. So the filter knows that
these belong together. When a fix shows that the position is off by $z - H \hat{x}$, the gain

$$
K = P H^\top (H P H^\top + R)^{-1}
$$

corrects the tilt and the biases too, although no fix measures them. $Q$ is the noise of the IMU, and $R$ that of the fix.

## In strapdown

The mathematics of the filter are in `estimate`. An `Ins` takes any Gaussian filter from there:

```rust
let filter: Ekf<NavState15<f64>> = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
let mut ins = Ins::new(filter, start.time, InsConfig::new(noise))?;
```

For an unscented filter, write `Ukf` in the place of `Ekf`. It needs more time for each step, and no Jacobians. On the
recording that is [shipped here](../tool/replay.md), both do about equally well.

`NavSolution` has the state, and the covariances of position, velocity and attitude along north, east and down.

**The errors of a real GNSS receiver last from one fix to the next**, and the filter takes them for independent. So the solution
adds what the receiver states of its fixes to the uncertainty of the position. If you know the receiver better than it does itself, set
`InsConfig::lasting_gnss_error`. [Simulated runs](../tool/simulate.md#errors-of-a-receiver-that-last) show how much that is.

**A receiver's velocity is not as good as it says while the vehicle turns and accelerates.** It comes a few hundredths of a second
late, and the antenna is not where the IMU is. `InsConfig::unmodeled_gnss_velocity` adds an error for that. It is zero until you
set it, and 0.3 m/s is a good start for an aircraft.

### An aircraft with a small IMU

Four settings were found on public recordings of multirotors and fixed-wing aircraft. None of them is a default, because they don't suit
a car or a ship. For a rover or a boat, there is [another one](outages.md#rovers-and-boats) to go with the third:

| Setting | In a [replay](../tool/replay.md) | Good start | Why |
|---|---|---|---|
| `InsConfig::unmodeled_gnss_velocity` | `gnss_unmodeled_velocity_m_s` | 0.3 m/s | see above |
| `InsConfig::gnss_timing_error` | `gnss_timing_error_s` | 0.03 s | an RTK receiver states 1 cm, but its fix doesn't say to the millisecond when it was valid, and the vehicle moves |
| `InsConfig::unaided_acceleration` | `unaided_acceleration_m_s2` | 0.3 m/s² | [levels the state](outages.md#levelling-on-gravity) without fixes |
| `InsNoise::gyro_bias` | `gyro_bias_walk_rad_s_per_sqrt_s` | 1e-4 rad/s/√s | the IMU warms up in flight. In one log, the bias of a gyroscope went from 3 to 26 mrad/s in 9 minutes |

### The noise of the sensors

`InsNoise` is what the filter believes about the IMU. The units are those of a data sheet:

| Field | What it is | Example, a Bosch BMI088 on a vehicle that shakes |
|---|---|---|
| `accel` | noise density of the accelerometers | 8.6e-3 m/s²/√Hz |
| `gyro` | noise density of the gyroscopes | 1.2e-3 rad/s/√Hz |
| `accel_bias` | how quickly their bias walks | 1e-4 m/s²/√s |
| `gyro_bias` | the same for the gyroscopes | 1e-6 rad/s/√s |
| `baro_bias`, `mag_bias` | the same for a barometer and a magnetometer | see [there](barometer-magnetometer.md) |
| `wind` | how fast the wind changes, for an airspeed sensor | see [there](airspeed.md) |

**The numbers of a data sheet are for a sensor on a table.** In flight, vibration makes the noise several times as
large, here five times. If the filter believes in too little noise, it is too sure of itself and rejects good fixes.

**A small IMU warms up in flight, and its bias moves with that.** On recorded flights of drones, a gyroscope bias that walks by 1e-4 rad/s/√s
did better than 1e-5, and 3e-4 worse again. The gyroscope of one of them went from 3 to 26 mrad/s in 9 minutes. A
recording at rest, in which the IMU is already warm, doesn't show it.

[`strapdown noise`](../tool/noise.md) finds the numbers of a sensor of your own, from a recording in which it lies still.
A [config](../tool/replay.md#the-config) can name an IMU of the [catalogue](../simulator.md#sensors-that-can-be-bought) and that factor:

```toml
[[estimator]]
kind = "ekf"
imu = "bmi088"
imu_noise_scale = 5.0
```

### The antenna

A receiver measures where its antenna is. `InsConfig::gnss_lever_arm` says where that is from the point that you
navigate. Then a turn of the vehicle doesn't look like a motion.

If nobody has measured that place well, a filter can find it. A state that [lists its blocks](index.md#which-state-to-choose) can
have `blocks::GNSS_LEVER_ARM`: three states for what the antenna is farther from the IMU than the settings say, along the axes
of the body. `BlockSigmas::gnss_lever_arm` says how wrong the settings may be, 10 cm unless you say otherwise:

```rust
use strapdown::{NavState, blocks};

const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM;
type State = NavState<f64, { blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>;
```

The filter learns it while the vehicle turns, and only then. In a simulated flight that turns about all three axes, with settings
that are off by 0.3 to 0.5 m on each axis, it is sure of each to within a centimetre or two after two minutes, and right within that. On a steady circle with the nose along the
path it doesn't find the part along forward: an antenna farther ahead looks like a vehicle farther along the circle.

### A receiver whose fixes are late

A fix that is older than its stamp puts the vehicle behind where it is: at 10 m/s, 80 ms are 0.8 m. If you know the delay, take it out of
`measured_at`, and the filter [goes back](late-fixes.md) that far. For what you don't know, a state that [lists its
blocks](index.md#which-state-to-choose) can have `blocks::GNSS_DELAY`: one state for how much older the positions and velocities are than
their stamps. `BlockSigmas::gnss_delay` says how much that may be, 0.05 s unless you say otherwise.

The filter learns it while the acceleration changes. In a simulated flight of two minutes that weaves from side to side, without noise,
with fixes that are 80 ms late, it found 79.8 ms and stated 1.4 ms. At a constant velocity a delay looks like an error of the position, and
on a steady circle like one of the heading, so there it stays as unsure as it was, or nearly. The state counts for the GNSS
receiver alone. It takes the acceleration for constant during the delay, so it is for a rest of up to about 0.2 s.

### An error of the receiver that lasts

The air above and the orbits of the satellites shift every fix of some minutes alike. By default the solution only states that
error: the filter itself still takes the fixes for independent. A state that [lists its blocks](index.md#which-state-to-choose)
can have `blocks::GNSS_ERROR` instead: three states for the part of the receiver's error that lasts, along north, east and down.
The filter lets it wander about zero as a first-order Gauss-Markov process, and `BlockNoise::gnss_error` in the noise says how
large it is in the long run and after what time 37 % of it are left:

```rust
use strapdown::uom::si::f64::{Length, Time};
use strapdown::uom::si::{length, time};
use strapdown::{BlockNoise, GaussMarkov, NavState, blocks};

const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GNSS_ERROR;
type State = NavState<f64, { blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>;

let noise = BlockNoise {
    gnss_error: GaussMarkov {
        deviation: Length::new::<length::meter>(3.0),
        time_constant: Time::new::<time::second>(100.0),
    },
    ..BlockNoise::DEFAULT
};
```

In a config of the tool, that is `gnss_error = { deviation_m = 3.0, time_constant_s = 100.0 }` in
[`[estimator.blocks]`](../tool/states.md#a-filter-with-a-list-of-blocks).

A receiver states all of its error, so such a filter takes the part that its states account for out of what each fix states,
and never more than 15/16 of it. Its solution adds nothing for `InsConfig::lasting_gnss_error`, because its own covariance
already counts the error.

That needs a receiver that states more than the lasting error of each fix. One that changes between metres and centimetres, as with
RTK, has no one deviation that is right, and the filter then holds its best fixes to be much worse than they are.
`GnssFix::states_less_than` says which fixes these are. For such a receiver, leave the block out.

A run that starts at the position of a fix starts with the lasting error in it. Say so with `BlockSigmas::starts_from_a_fix`, or the
filter takes its start and the next fix for two opinions that agree, and is too sure of its position. In 60 simulated flights that
started from a fix, a filter that wasn't told had a NEES of 5.7 after ten more fixes, where 3 is right. One that was told had 3.1.

**It makes the filter honest. It makes it more accurate only over times much longer than the error lasts.** Fixes alone can't tell
this error from an error of the position. The filter only knows that the error wanders about zero, so it can average some of it out
over several time constants. In 60 simulated flights of five minutes, with a receiver that is off by 3 m for some 100 s and by 1 m
anew in each fix, a filter of 15 states was 4 times as wrong about its position as its own covariance said (a NEES of 48 where
3 is right). With the three states it was as wrong as it said (3.0), and its fixes were as far off as it expected (a NIS of 3.0).
The numbers have to be about right: they were the simulated ones here. On recordings of phones, an earlier filter with such
states did worse than one without, so try it on your own data first.

### What fixes can't show

**The heading shows only when the vehicle accelerates.** A filter whose heading is off expects the velocity to change in the wrong
direction, and a fix shows that. In a steady flight or a hover, nothing does. A vehicle that hovers needs a
[magnetometer](barometer-magnetometer.md).

If the heading at the start is far off, a single filter may never find it. [A start without a heading](unknown-heading.md) has
the way out.

## Example

The program in [Getting started](../getting-started.md#write-a-program) is this filter, complete.

## Next

- [GNSS outages](outages.md): the same filter without its fixes.
- [Gates and wrong fixes](gates.md): when a fix is too far off to be believed.
- [A filter on the full state](full-state.md): the other form, to compare with.
- [estimate's guide](https://jbrodovsky.github.io/estimate/) for how an EKF and a UKF work.
