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

## What it costs

CI measures the navigation alone, without the simulator, on the same emulated Cortex-M7. A vehicle stands still for 5 s
with a GNSS receiver at 5 Hz, a barometer at 25 Hz and a magnetometer at 10 Hz. Each INS is an EKF with 19 states, and one
step is all that the sensors measured in 4 ms. With two or three IMUs, a `RedundantIns` runs an INS for each, and they
fuse a fix all at once or spread over as many steps.

```bash
crates/strapdown-footprint/measure.sh
```

That builds a firmware for each row, runs it, and writes `footprint.md` and `footprint.json` into `target/footprint`. CI
keeps both as the artifact `footprint` of the job "Cost on a Cortex-M7". These are the numbers of 30 December 2026:

| INS | Error state | Late measurements | Fixes | Mean step, million instructions | Worst step | Of 1.92 million | Flash, kB | Navigation, kB | Held, kB | Stack to start, kB | Stack to step, kB | RAM of 512 kB |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `f64` | on time |  | 0.06 | 0.56 | 29 % | 187 | 11 | 21 | 21 | 71 | 18 % |
| 1 | `f64` | delayed horizon |  | 0.06 | 0.58 | 30 % | 204 | 23 | 44 | 32 | 83 | 25 % |
| 1 | `f32` | on time |  | 0.04 | 0.39 | 20 % | 182 | 10 | 18 | 15 | 43 | 12 % |
| 1 | `f32` | delayed horizon |  | 0.05 | 0.41 | 21 % | 198 | 20 | 39 | 22 | 48 | 17 % |
| 2 | `f64` | on time | at once | 0.13 | 1.17 | 61 % | 206 | 26 | 52 | 118 | 72 | 33 % |
| 2 | `f64` | on time | spread | 0.14 | 0.71 | 37 % | 206 | 26 | 52 | 118 | 73 | 33 % |
| 2 | `f64` | delayed horizon | at once | 0.14 | 1.18 | 61 % | 224 | 50 | 98 | 219 | 83 | 62 % |
| 2 | `f64` | delayed horizon | spread | 0.15 | 0.72 | 38 % | 224 | 50 | 98 | 219 | 85 | 62 % |
| 2 | `f32` | on time | at once | 0.09 | 0.85 | 44 % | 203 | 23 | 45 | 109 | 45 | 30 % |
| 2 | `f32` | on time | spread | 0.11 | 0.52 | 27 % | 203 | 23 | 45 | 109 | 46 | 30 % |
| 2 | `f32` | delayed horizon | at once | 0.11 | 0.85 | 44 % | 220 | 44 | 88 | 200 | 50 | 56 % |
| 2 | `f32` | delayed horizon | spread | 0.12 | 0.53 | 28 % | 220 | 44 | 88 | 200 | 51 | 56 % |
| 3 | `f64` | on time | at once | 0.19 | 1.75 | 91 % | 208 | 40 | 78 | 204 | 72 | 55 % |
| 3 | `f64` | on time | spread | 0.21 | 0.73 | 38 % | 208 | 40 | 78 | 204 | 73 | 55 % |
| 3 | `f64` | delayed horizon | at once | 0.21 | 1.77 | 92 % | 226 | 74 | 148 | 399 | 83 | 107 % |
| 3 | `f64` | delayed horizon | spread | 0.23 | 0.74 | 38 % | 226 | 74 | 148 | 399 | 85 | 107 % |
| 3 | `f32` | on time | at once | 0.14 | 1.28 | 67 % | 205 | 35 | 69 | 182 | 45 | 49 % |
| 3 | `f32` | on time | spread | 0.16 | 0.54 | 28 % | 205 | 35 | 69 | 182 | 46 | 49 % |
| 3 | `f32` | delayed horizon | at once | 0.16 | 1.28 | 66 % | 222 | 66 | 132 | 356 | 50 | 95 % |
| 3 | `f32` | delayed horizon | spread | 0.18 | 0.55 | 28 % | 222 | 66 | 132 | 356 | 51 | 95 % |

- **The worst step** is the one with a fix, a pressure and a magnetic field at once. An STM32H7 at 480 MHz has 1.92 million
  cycles for a step of 4 ms. QEMU counts instructions and not cycles: a Cortex-M7 does up to two instructions in a cycle,
  and takes many cycles for a division or for memory that isn't in its cache. So this is a comparison and no promise.
- **The flash** is that of the firmware less the 17 kB of one that makes the same measurements and doesn't navigate.
  It is built as fast code (`opt-level = 3` with link-time optimisation, the profile `firmware` of the workspace).
- **The navigation** is `size_of` all INS together: what a firmware keeps in a static.
- **The stack** is what was used beyond that, found by painting it. A step needs the same for one INS as for three, as
  they take turns. **The start needs more than a step once there are several,** because each INS is built on the stack and
  moved into the `RedundantIns`. With three INS and a delayed horizon that is 399 kB.
- **The function that builds the navigation holds it twice:** once where it is returned to, and once where it is kept.
  The report calls that "held". For three INS with a delayed horizon it is 148 kB, so the deepest stack in all is 547 kB.
  **That doesn't fit the 512 kB of the largest block of RAM of an STM32H743,** as this firmware is built. All other rows
  fit.
- **These counts are lower than those of a simulated flight** with the same filters. Here the vehicle stands still, no
  gate refuses a measurement and no IMU is switched. Why the difference is as large as it is wasn't found.
- **`f32` for the error state** saves a third of the instructions and more of the stack of a step, and little of the
  flash and of the navigation itself.
- **A delayed horizon** doubles the bytes of an INS. It moves the cost of a fix to a later step and doesn't raise the worst
  one.
- **Fixes that are spread** ([`RedundancyConfig::spread_fixes`](../navigation/several-imus.md#the-longest-step)) bring the
  worst step of three INS down from 92 % of the budget to 38 %, a little more than that of one. The mean step is a tenth
  longer, for the events that wait.

The report also lists the flash by crate and the ten largest symbols of the smallest and the largest firmware.
