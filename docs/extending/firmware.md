# Firmware

!!! warning "No board has run this yet"
    The crates are built for a Cortex-M4F with every change. They have never run on one.

`strapdown` and `strapdown-physics` are `no_std` and never allocate. CI builds them for this target:

```bash
cargo build -p strapdown -p strapdown-physics --target thumbv7em-none-eabihf
```

A firmware has to do two things for the navigation: turn what the drivers read into `SensorEvent`s, and pass each one to the
`Ins`. That is a plain function call without threads, a clock or I/O.

**Take a chip with an FPU for `f64`,** such as an STM32H7, and compile for it with `-C target-cpu=cortex-m7`. A Cortex-M4F
doesn't have one, and calculates `f64` in software.
