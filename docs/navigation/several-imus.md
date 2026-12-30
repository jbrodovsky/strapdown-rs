# Several IMUs

## Theory

An INS can lose its GNSS receiver for a while, and its barometer for good. It can't lose its IMU: that carries the state from
one fix to the next. So many boards have two or three, and there are two ways to use them:

- **One filter, on the average of the IMUs.** That costs no more time than with one, and its noise is lower. But whatever one
  of them does wrong gets into the only filter there is, and it has to be found before that.
- **A filter for each, and a choice between them.** A filter whose IMU fails is left, and the next one has never seen
  anything of that IMU. This costs as many times the time. PX4 does this, and so does `RedundantIns`.

## Example

```rust
--8<-- "crates/strapdown-examples/examples/several_imus.rs:redundant"
```

A `RedundantIns` is an `Estimator` as an `Ins` is. The samples of the first IMU are `SensorSample::Imu`, and those of the
others `SensorSample::SpareImu` with a number. So a vehicle with one IMU needs nothing of this.

```bash
cargo run --release -p strapdown-examples --example several_imus
```

A vehicle weaves for two minutes, and after one of them, its first IMU fails. The numbers are the largest errors over the
ground from then on, and how long after the failure another INS took over:

```text
the first IMU                        one INS   three INS  switches         after
nothing fails                          1.3 m       1.3 m         0             -
stops                                 1.5 km       1.5 m         1        0.02 s
sticks                               471.4 m       1.5 m         1        0.17 s
jumps by 6 deg/s                     240.0 m       1.5 m         1        0.77 s
drifts by 0.1 deg/s each second      160.9 m       3.4 m         1       14.00 s
```

![The error of one INS whose gyroscope drifts is above 20 m for long. With three it stays under 4 m](../figures/several_imus.svg)

## One set of axes

**The samples of every IMU have to be along the axes of the vehicle**: forward, right and down. Boards often have an IMU that is
turned by 90° or upside down. Turn its samples before they go into the alignment or the INS, as
[`SpareImuSample`](https://github.com/jbrodovsky/strapdown-rs/blob/main/crates/strapdown/src/events.rs) shows. Nothing here
knows how an IMU is mounted.

If you forget it, a healthy IMU counts as one that has failed. One that is turned about the vertical even passes the alignment,
because it measures the same gravity, and is found only when the vehicle rolls or pitches.

## The start

Every filter has to start with the bias of its own gyroscope. [At rest](alignment.md), a `RedundantAlignment` measures them all:
it has an `Alignment` for each IMU, and its start has a `StartState` for each. Don't copy the start of one IMU to the others.
An alignment knows the bias of its gyroscope to about 0.02°/s, and that of the next one can be off by 1°/s.

It also finds an IMU that has failed before the vehicle moves. There is no start while one is silent, seems to move while another
stands, or measures another gravity than the others. `Missing::Imu` names it. With two IMUs that measure a different gravity,
nobody knows which is wrong, and it names the spare one.

## How a failure is found in flight

| What is looked at | Finds | Needs |
|---|---|---|
| Is there still data? | an IMU that stops, after 20 ms | two IMUs |
| Is one far from the median of all, over the last second? | one that sticks or jumps, within a second | three |
| Does a filter fit the fixes far worse than another, over the last 10 s? | one that drifts slowly, after some seconds | two |

**Two IMUs are worth less than three.** If they contradict each other, nobody can say which one is wrong before the next fixes
do. A gyroscope that jumps by 1 rad/s turns the attitude by some 30° in that time, and by 3° with three.

`RedundancyConfig` has the limits of the first two. `trouble` says what is wrong with an IMU, and `switches` how often another
INS took over. Tell the operator: the vehicle flies on as if nothing had happened, but with one IMU less.

**The solution doesn't jump.** Two filters are never at quite the same place. After a switch, the difference fades away over
a second or so, and the stated covariance includes what is left of it.

**What all IMUs have in common isn't found**, such as vibration that is too strong for them, or heat. It helps if they aren't all
of the same type. A wrong GNSS fix isn't found either, since all filters get it. That is what [the gates](gates.md) are for.

## What it costs

Each INS takes as much time and memory as one on its own. [Firmware](../extending/firmware.md#what-it-costs) has the
numbers of one, two and three on a Cortex-M7.

A `RedundantIns` can own its INS, as in the example, or borrow them: `RedundantIns<&mut I, 2>`. On a microcontroller,
[borrow them](../extending/firmware.md#where-each-ins-stays), or the start needs the stack for all of them several times
over.

### The longest step

A GNSS fix is what an INS needs the longest for, and all of them fuse it in the same step. Three with `f64` then need
49 % of the 1.92 million cycles that an STM32H7 at 480 MHz has in 4 ms, though a mean step needs an eighth of them.

```rust
let config = RedundancyConfig {
    spread_fixes: true,
    ..RedundancyConfig::default()
};
```

With this, only the selected INS takes in each event as it comes. The second one runs one sample of its IMU behind, and
the third one two, and each takes in a fix only when one sample more than that has come after it. So the longest step
comes down to 20 %. That holds for INS with a [delayed horizon](late-fixes.md) too, which fuse a fix some time after it
came.

- **No other INS fuses a fix in the same turn of the loop as the selected one,** whether your loop hands over its fix
  before the samples of a turn or after them. With three, the two spares are a turn apart as well if the loop keeps to
  one order. They can meet only if a fix is handed over between the samples of their two IMUs.
- **Each INS calculates the same as without this,** bit for bit, only a few steps later: it gets the same events in
  the same order.
- **A failure is found as fast.** The IMUs are compared as their samples come, before an INS takes them in.
- **An INS that takes over catches up** with its next event. Until then, its solution is carried on with the last sample
  of its IMU.
- **How well two INS fit the measurements** is compared at the time of the one that is behind, where both have had the
  same measurements.
- **Eight events can wait for an INS,** which takes 1.8 kB for each. If more come while it waits, it takes in the
  oldest ones early.

A desktop computer has no use for this, so it is off by default.
