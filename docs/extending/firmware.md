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
