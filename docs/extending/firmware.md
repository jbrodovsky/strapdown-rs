# Firmware and messages

!!! warning "No board has run this yet"
    The crates are built for a Cortex-M4F with every change. They have never run on one.

## On a microcontroller

`strapdown`, `strapdown-autopilot`, `strapdown-msgs` and `strapdown-physics` are `no_std` and never allocate. CI builds
them for this target:

```bash
cargo build -p strapdown -p strapdown-autopilot -p strapdown-msgs --target thumbv7em-none-eabihf
```

A firmware has to do three things: turn what the drivers read into `SensorEvent`s, call `step` at a fixed rate, and write
the actuators. `step` is a plain function without threads, a clock or I/O.

The whole of a `Commander` for the x500, with an EKF of 19 error states, takes this much:

| | Built for speed | Built for size |
|---|---|---|
| Code | 300 kB | 180 kB |
| `Commander` in memory | 22.8 kB | 22.8 kB |
| Stack at most | 63 kB | 84 kB |

These are from the machine code, and include the arithmetic for `f64`, which a Cortex-M4F doesn't have. **Take a chip
with an FPU for `f64`,** such as an STM32H7, and compile for it with `-C target-cpu=cortex-m7`. Otherwise it calculates
`f64` in software, too.

## With a second computer

A vehicle often has a Linux computer beside its microcontroller, for route planning. `strapdown-msgs` has the messages
between the two:

- **Linux asks, and the vehicle decides.** Linux sends missions and requests, never an actuator setting.
- **The vehicle flies on without Linux.** The mission is stored in the vehicle.
- **Damage is noticed.** Each frame has a checksum, and after a broken one the next can be read again.

| From Linux | From the vehicle |
|---|---|
| sign of life, request, mission item | answer, status, solution |

`VehicleEnd` does the vehicle's side. The crate makes and reads bytes. To move them over a serial line is up to your program.

In `strapdown fly`, a mission already goes through these bytes, although both sides run in one program.
[The README](https://github.com/jbrodovsky/strapdown-rs/blob/v2/crates/strapdown-msgs/README.md) has the frame and the size of each message.
