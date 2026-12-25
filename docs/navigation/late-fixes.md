# Late fixes

## Theory

A GNSS receiver needs time to work out a fix. When it arrives, the vehicle is already somewhere else: at 25 m/s and with
200 ms, 5 m further on. The fix says where the vehicle *was*, and must be compared with the state of that time. There are
two ways:

- **Rollback.** Store the last states of the filter and the IMU data between them. When a late fix comes, go back to its
  time, fuse it, and calculate all that came after it anew.
- **Delayed horizon.** Let the filter run behind the present by the longest delay, so that every fix is there when it needs
  it. The IMU data since then take its state to the present, without a covariance.

## Example

```bash
cargo run --release -p strapdown-examples --example late_fixes
```

By default, an `Ins` reports a late fix as `Unused`. One line changes that, and says how many steps of the filter are
stored:

```rust
--8<-- "crates/strapdown-examples/examples/late_fixes.rs:late"
```

A vehicle weaves for two minutes, and every fix comes 200 ms late:

```text
fixes                   used    error, RMS (m)
on time                  238              0.64
rollback                 238              0.65
delayed horizon          238              0.65
not used                   0            484.47
taken for new            238              5.64
```

![Late fixes that are taken for new make an error of 4 to 8 m, and with a rollback it is under 2 m, as on
time](../figures/late_fixes.svg)

**The worst choice that looks right is to stamp a fix with its arrival.** The filter then believes a position that is 5 m
behind, and is just as sure of itself. If your receiver driver has no other time, ask the receiver for its time pulse, or
subtract the delay that its data sheet states.

## Which one to take

| | Rollback | Delayed horizon |
|---|---|---|
| Good for | a computer | a microcontroller |
| A late fix costs | up to as many steps of the filter as are stored, all in one call | the same as one on time |
| Stated uncertainty | that of the present | that of the delayed filter, so a little too small |
| Size with 19 states in `f64` | 153 kB for 40 steps | 20 kB for 30 steps and 8 waiting measurements |

A step is one `InsConfig::filter_interval`, 10 ms by default. Store as many as the longest delay has, and more
for the measurements in that time, because each splits a step: two for each with a rollback, one with a delayed horizon.

This is not only for GNSS. A barometer, a magnetometer and a [measurement of your own](../extending/measurements.md) can be
late too.

## Reports come late as well

A late measurement can change what the filter thinks of those after it. So each one is reported once, when it is too
old for that. `measured_at` in the report says which one it was. At the end of a run, `finish` gives the reports that a
rollback still holds back:

```rust
--8<-- "crates/strapdown-examples/examples/late_fixes.rs:finish"
```

An `Estimator` of your own that wraps an `Ins` must pass `finish` on.

## Next

- [Gates and wrong fixes](gates.md): when fixes come, but aren't right.
