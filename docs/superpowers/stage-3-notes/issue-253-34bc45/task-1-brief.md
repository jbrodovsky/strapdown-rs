# Stage 3, Task 1: ground and launcher in the simulator (#454)

**Goal:** both vehicles can stand, land and slide on flat ground, and a launcher brings the fixed-wing to flying speed. Only `strapdown-physics` changes. Take-off, landing and touchdown detection are later tasks; they need a simulator that they can trust.

**Global constraints:** those of the stage 2 plan, `docs/superpowers/plans/2026-12-22-strapdown-v2-stage-2-simulator-and-basic-control.md`, and of the plans that it names. Above all: the code is easy to follow, one idea per file; everything is `f64`; `no_std`, no allocation, no panic, `libm` for transcendental functions; the simulator is deterministic; public interfaces say their units and frames; limits in tests come from the design or from a stated calculation; nothing is ported from GPL code, and PX4 is BSD-3, so a port names its file and keeps its notice.

## Ground

- **Flat ground at one height above the ellipsoid,** as `SimulatorConfig::ground_height` has it already. Up is the ellipsoid's normal where the vehicle is. Ground is optional: without it, a vehicle falls through as it does now, and every existing result stays the same, bit for bit.
- **Contact points,** fixed to the body: each vehicle has a few, at its feet, or at its belly and wing tips. They belong to the airframe.
- **Across the ground:** a spring and a damper that push and never pull.
- **Along the ground:** friction that holds a point where it touched down, up to the friction coefficient times the pushing force, and lets it slide beyond that. A force that only grows with the speed of sliding would let a vehicle creep in the wind, and "stands still" is what alignment needs. A spring between the point and the place where it holds, with the place dragged along once the limit is reached, is the usual way; use it or something simpler that passes the tests.
- **What an IMU measures** follows as before: at rest, gravity's reaction and the Earth's rate, nothing else.

## Launcher

- A rail with an elevation, a compass course, a length and the speed at its end. The aircraft lies on it at rest until the launch, is accelerated evenly along it without turning, and is let go at its end. While it lies there and while it moves along the rail, its IMU measures what a real one would.
- The launch has a time in the config, or a call sets it off. Choose what reads best for a program that flies a mission: the aircraft first aligns, then arms, and only then is it launched.
- Forces of motor and air on the rail are taken up by the rail.

## Numbers

- x500: its feet from PX4's model (`x500_base/model.sdf`, BSD-3), named in the code. Aerosonde: no source gives its belly; choose points that fit its published size, and say that they are ours.
- Stiffness and damping from something that can be reasoned: how far the vehicle sinks in at rest, and how much of its speed it keeps after a bounce. A coefficient of friction for grass with its source.

## Tests first

1. Both vehicles stand still for an hour in simulated time, or for as long as the test may take, with their motors off and in 5 m/s of wind: they drift by less than 1 mm and don't bounce, and the IMU's sum is gravity's reaction and the Earth's rate to rounding.
2. A vehicle that is dropped from 1 m, level and tilted, comes to rest. Its energy, with the springs', never grows from step to step by more than the integration's error.
3. An aircraft that touches down at 20 m/s stops where friction says, `v^2 / (2 * coefficient * g)`, within a limit that you calculate from the drag of the air and the sinking in.
4. On a slope of force, it holds: a horizontal force just below the friction's limit moves it by less than its spring gives; one just above it makes it slide with the acceleration that follows.
5. The launcher: speed and direction at the end of the rail, the time that it takes, what the IMU sums up on the way, and a flight that goes on without a jump.
6. Steps of 1 ms, 0.5 ms and 0.25 ms give the same landing: say how much differs, and what that means for the default of 1 ms. Check that the contact is far from too stiff for the step.
7. What exists stays: NASA's cases, the flights of both vehicles, and all hashes.
8. Bad numbers are refused by name: a stiffness, damping or friction below zero, a rail without length, a NaN.

Also: what happens to a vehicle that starts below the ground, one that lies on its back, and one that hits the ground at 50 m/s. It must not become a NaN or gain energy; the docs say what it means.

Commit: "Give the simulator ground to stand on" and "Launch a fixed-wing from a rail", one after the other.
