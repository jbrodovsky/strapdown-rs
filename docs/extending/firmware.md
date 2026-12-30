# Firmware

!!! warning "No board has run this yet"
    With every change, the crates are built for a Cortex-M4F and run on an emulated Cortex-M7. They have never run on a
    real one.

`strapdown` and `strapdown-physics` are `no_std` and never allocate. CI builds them for this target:

```bash
cargo build -p strapdown -p strapdown-physics --target thumbv7em-none-eabihf
```

A firmware has to do two things for the navigation: turn what the drivers read into `SensorEvent`s, and pass each one to the
`Ins`. That is a plain function call without threads, a clock or I/O.

**Take a chip with an FPU for `f64`,** such as an STM32H7, and compile for it with `-C target-cpu=cortex-m7`. A Cortex-M4F
doesn't have one, and calculates `f64` in software.

## The same bits

What was simulated on a desktop is what flies, down to the last bit. CI checks it: an x500 flies for 10 s in gusts, with an
IMU, a GNSS receiver, a barometer and a magnetometer, and an EKF and a UKF navigate it. The flight runs on x86-64 and on a
Cortex-M7 that QEMU emulates, with `f64` calculated by its floating-point unit and in software. All three give the
same bits for the true state, both solutions and their covariances. The check also
fails if a filter fuses nothing of one of the sensors.

```bash
crates/strapdown-firmware/same-bits.sh
```

Two things can change that:

- **The `std` feature of `num-traits`,** if a crate in the desktop's build turns it on. The noise of the simulated sensors
  and the gusts may then differ.
- **The hardware.** An emulator follows the standard for floating-point numbers. That a real chip does too hasn't been
  tried.

The Aerosonde isn't in this flight.

## The same bits of your own INS

The check takes any program that prints its states, so it can prove the same of an INS that you put together.
[`examples/own-ins`](https://github.com/jbrodovsky/strapdown-rs/tree/main/examples/own-ins) is such a crate, outside of
strapdown's workspace: an EKF whose error state and covariance are `f32`, with an IMU and a GNSS receiver.

```rust
--8<-- "examples/own-ins/src/run.rs:ins"
```

**Print a line for each step:** what the step is called, then a name and the bits of each state, with two spaces
between them.

```rust
--8<-- "examples/own-ins/src/run.rs:line"
```

**Make it a firmware too.** Copy `build.rs` and `memory.x` of the example, its dependencies for `target_os = "none"`,
and its `main.rs`, which writes the lines over semihosting on the microcontroller and to the standard output on the
desktop.

**Run the check** from a checkout of strapdown, with what cargo needs to find your program:

```bash
crates/strapdown-firmware/same-bits.sh --manifest-path examples/own-ins/Cargo.toml
```

```text
step 1250  position_x 4150f95dc6c65cad  position_y 4127f1a4df32554e  position_z 41511edde54b5b8c  ...
Cortex-M7, f64 in software: the same bits
Cortex-M7, f64 by the floating-point unit: the same bits
```

If a bit differs, the check fails and names the first step and the first state. Here the last bit of one number of the
desktop's run was changed by hand, to show it:

```text
The first difference is at "step 0900", in "velocity_y":
  here:  3f82899e7975a8e6
  there: 3f82899e7975a8e7
Also different at that step: attitude_w
```

Both runs stay in `target/same-bits`, as `host.txt`, `software.txt` and `hardware.txt`. The check needs
`qemu-system-arm` and `python3`. It builds the Cortex-M7 with `-C target-cpu=cortex-m7` and the flags of strapdown's
`.cargo/config.toml`: flags of your own `build.rustflags` don't reach that build.

**Build what you fly with the same flags.** One of strapdown's, `-C llvm-args=-enable-dfa-jump-thread=false`, keeps the
compiler from an optimisation that has compiled this code wrongly. A firmware that is built in a folder of your own
doesn't get it, and is then not compiled like the program that was checked. Copy the `rustflags` of strapdown's
`.cargo/config.toml` into your own.

## What it costs

CI measures the navigation alone, without the simulator, on the same emulated Cortex-M7. A vehicle stands still for 5 s
with a GNSS receiver at 5 Hz, a barometer at 25 Hz and a magnetometer at 10 Hz. Each INS is an EKF with 19 states, and one
step is all that the sensors measured in 4 ms. With two or three IMUs, a `RedundantIns` runs an INS for each, and they
fuse a fix all at once or spread over as many steps.

```bash
crates/strapdown-footprint/measure.sh
```

That builds a firmware for each row, runs it, and writes `footprint.md` and `footprint.json` into `target/footprint`. CI
keeps both as the artifact `footprint` of the job "Cost on a Cortex-M7".

The job fails if a row is over the budget, and also if a number is off
`crates/strapdown-footprint/baseline.json`, in either direction, by more than 1 % for a count of instructions and 3 % for a
size: a change that costs has to say so, and one that saves
has to move the baseline, or the next one could spend the saving unseen. `just footprint-baseline` writes the baseline
anew. The counts of instructions are the same on every computer, and the sizes nearly so.

These are the numbers of 30 December 2026:

| INS | Error state | Late measurements | Fixes | Mean step, million instructions | Worst step | Of 1.92 million | Flash, kB | Navigation, kB | Held, kB | Stack to start, kB | Stack to step, kB | RAM of 512 kB |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `f64` | on time |  | 0.06 | 0.56 | 29 % | 190 | 11 | 11 | 25 | 49 | 12 % |
| 1 | `f64` | delayed horizon |  | 0.06 | 0.58 | 30 % | 206 | 22 | 22 | 32 | 61 | 16 % |
| 1 | `f32` | on time |  | 0.04 | 0.39 | 20 % | 185 | 10 | 10 | 17 | 35 | 9 % |
| 1 | `f32` | delayed horizon |  | 0.05 | 0.41 | 21 % | 200 | 19 | 19 | 22 | 41 | 12 % |
| 2 | `f64` | on time | at once | 0.13 | 1.17 | 61 % | 204 | 27 | 30 | 24 | 52 | 16 % |
| 2 | `f64` | on time | spread | 0.13 | 0.68 | 35 % | 204 | 27 | 30 | 24 | 53 | 16 % |
| 2 | `f64` | delayed horizon | at once | 0.14 | 1.18 | 61 % | 220 | 48 | 51 | 32 | 65 | 23 % |
| 2 | `f64` | delayed horizon | spread | 0.14 | 0.71 | 37 % | 220 | 48 | 51 | 32 | 66 | 23 % |
| 2 | `f32` | on time | at once | 0.09 | 0.85 | 44 % | 200 | 23 | 26 | 17 | 38 | 13 % |
| 2 | `f32` | on time | spread | 0.09 | 0.50 | 26 % | 200 | 23 | 26 | 17 | 39 | 13 % |
| 2 | `f32` | delayed horizon | at once | 0.10 | 0.85 | 44 % | 216 | 43 | 46 | 24 | 45 | 18 % |
| 2 | `f32` | delayed horizon | spread | 0.11 | 0.52 | 27 % | 216 | 43 | 46 | 24 | 46 | 18 % |
| 3 | `f64` | on time | at once | 0.19 | 1.75 | 91 % | 205 | 40 | 45 | 24 | 52 | 19 % |
| 3 | `f64` | on time | spread | 0.19 | 0.69 | 36 % | 205 | 40 | 45 | 24 | 53 | 19 % |
| 3 | `f64` | delayed horizon | at once | 0.20 | 1.77 | 92 % | 222 | 72 | 77 | 32 | 65 | 28 % |
| 3 | `f64` | delayed horizon | spread | 0.21 | 0.72 | 37 % | 222 | 72 | 77 | 32 | 66 | 28 % |
| 3 | `f32` | on time | at once | 0.14 | 1.27 | 66 % | 202 | 35 | 40 | 17 | 38 | 15 % |
| 3 | `f32` | on time | spread | 0.14 | 0.51 | 26 % | 202 | 35 | 40 | 17 | 39 | 16 % |
| 3 | `f32` | delayed horizon | at once | 0.16 | 1.27 | 66 % | 218 | 64 | 69 | 24 | 45 | 22 % |
| 3 | `f32` | delayed horizon | spread | 0.16 | 0.53 | 27 % | 218 | 64 | 69 | 24 | 46 | 22 % |

- **The worst step** is the one with a fix, a pressure and a magnetic field at once. An STM32H7 at 480 MHz has 1.92 million
  cycles for a step of 4 ms. QEMU counts instructions and not cycles: a Cortex-M7 does up to two instructions in a cycle,
  and takes many cycles for a division or for memory that isn't in its cache. So this is a comparison and no promise.
- **The flash** is that of the firmware less the 18 kB of one that makes the same measurements and doesn't navigate.
  It is built as fast code (`opt-level = 3` with link-time optimisation, the profile `firmware` of the workspace).
- **The navigation** is `size_of` all INS together, and what chooses between them: what a firmware keeps in statics.
  More than half of an INS without a history is room for [measurements that wait](../navigation/late-fixes.md): 6.1 of
  11.2 kB, for four of each sensor. Where the IMU is much faster than every other sensor, two are enough:
  `ins.with_room_ahead::<2>(|_| {})` gives 3 kB of it back for each INS.
- **The stack** is what was used beyond that, found by painting it. A step needs the same for one INS as for three, as
  they take turns. About 42 kB of a step with `f64` are the update of the filter in `estimate`.
- **The start needs the stack for one INS,** however many there are, [if each stays where it was
  built](#where-each-ins-stays).
- **Held** is the stack of the function that keeps the slots, less that of the firmware without navigation: the
  navigation as this firmware really holds it. The RAM of the budget is that and the deeper of the two stacks.
- **These counts are lower than those of a simulated flight** with the same filters. Here the vehicle stands still, no
  gate refuses a measurement and no IMU is switched. Why the difference is as large as it is wasn't found.
- **`f32` for the error state** saves a third of the instructions and more of the stack of a step, and little of the
  flash and of the navigation itself.
- **A delayed horizon** doubles the bytes of an INS. It moves the cost of a fix to a later step and doesn't raise the worst
  one.
- **Fixes that are spread** ([`RedundancyConfig::spread_fixes`](../navigation/several-imus.md#the-longest-step)) bring the
  worst step of three INS down from 92 % of the budget to 37 %, a little more than that of one. The mean step is
  1 % longer, for the events that wait.

The report also lists the flash by crate and the ten largest symbols of the smallest and the largest firmware.

### Where each INS stays

A `RedundantIns` that owns its INS has to be given them by value, and Rust then builds each on the stack and moves it,
several times over. Three INS with a delayed horizon needed 399 kB of stack for that, and 148 kB more for the two
copies that the function which built them held: more than the 512 kB of the largest block of RAM of an STM32H743. A borrowed estimator is an estimator too, so each INS can stay where it was built:

```rust
fn navigation<'a, I: Estimator>(slots: &'a mut [Option<I>; 3]) -> Result<RedundantIns<&'a mut I, 2>, NavError> {
    let missing = NavError::Invalid { what: "an INS" };
    let [first, second, third] = slots;
    let spares = [second.as_mut().ok_or(missing)?, third.as_mut().ok_or(missing)?];
    RedundantIns::new(first.as_mut().ok_or(missing)?, spares, RedundancyConfig::default())
}
```

The slots are a static of the firmware, and each is filled with `*slot = Some(ins)`. The start then needs 32 kB of stack,
whether for one INS or for three. The firmware that is measured above does it this way.
