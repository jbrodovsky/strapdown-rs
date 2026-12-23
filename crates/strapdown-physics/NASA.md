# The simulator against NASA's reference cases

NASA's Engineering and Safety Center (NESC) has published what several of its flight simulators compute
for the same set of simple flights. Ten of them drop or throw a ball or a brick and follow it for 30 s.
strapdown's simulator, `FlightDynamics`, does all ten, and stays within 1.4 mm of NASA's simulator 04.

Each number is the largest difference from simulator 04 at any whole second:

| Case | What happens | Height, ft | Position, ft | Velocity, ft/s | Attitude, deg |
|---|---|---|---|---|---|
| 1 | A ball without drag falls | 6.1e-5 | 8.9e-5 | 4.1e-6 | 7.0e-13 |
| 2 | A brick tumbles as it falls | 6.1e-5 | 8.9e-5 | 4.1e-6 | 5.2e-9 |
| 3 | The same, and the air stops the tumbling | 6.1e-5 | 8.9e-5 | 4.1e-6 | 4.6e-5 |
| 4 | A turning ball with drag falls on a round Earth that stands still | 8.3e-5 | 1.2e-4 | 6.2e-6 | 8.2e-9 |
| 5 | The same on a round Earth that turns | 8.2e-5 | 1.1e-4 | 6.2e-6 | 8.2e-9 |
| 6 | A ball with drag falls on the real Earth | 1.4e-4 | 1.6e-4 | 9.0e-6 | 1.0e-12 |
| 7 | The same in a steady west wind of 20 ft/s | 1.4e-4 | 1.6e-4 | 9.0e-6 | 1.3e-11 |
| 8 | The same in a wind that changes with the height | 1.4e-4 | 1.8e-4 | 9.1e-6 | 4.7e-11 |
| 9 | A ball is thrown up and to the east at 1414 ft/s | 2.9e-3 | 4.5e-3 | 1.8e-4 | 1.1e-7 |
| 10 | A ball is thrown up and to the north at 1414 ft/s | 2.8e-3 | 4.5e-3 | 1.8e-4 | 1.0e-8 |
| | **Limit of the test** | 0.01 | 0.01 | 0.001 | 0.005 |

The position is compared as a distance along axes that don't turn with the Earth, the velocity as the length
of the difference, and the attitude as the one angle that turns the one into the other. The simulator takes
steps of 1 ms, like in a flight. Steps of 10 ms are as good.

To run them:

```bash
cargo test -p strapdown-physics --release --test nasa -- --nocapture --test-threads 1
```

[`tests/nasa.rs`](tests/nasa.rs) reads like the table.

## How close NASA's simulators are to each other

NASA sets no limits: its report shows how far apart the simulators are and explains why. The limits above are
strapdown's own. For comparison, this is how far the height of NASA's other simulators is from that of 04 in
the same files, from the nearest one to the farthest:

| Cases | Height, ft |
|---|---|
| 1, 2, 3 | 3.5e-7 to 1.6e-3 |
| 4, 5 | 9.8e-4 to 18 |
| 6, 7, 8 | 9.8e-4 to 0.62 |
| 9, 10 | 0.010 to 4.3 |

The 18 ft are simulator 02's, whose gravity on the round Earth was too weak.

So the choice of the simulator matters. Simulator 04 has results for all ten cases, and it was picked before
strapdown's was written, because a separate calculation came closer to it than to 06. In cases 4 to 10,
strapdown is closer to 04 than to any other, and in cases 1 to 3 as close to it as to 05 and 06. NASA doesn't say
which program it is.

## Why there is a difference at all

Two constants differ, and they explain nearly all of it:

- **How flat the Earth is.** strapdown takes J2 = 1.082627e-3 from Groves' textbook, and NASA 1.08262982e-3.
  That makes the 6e-5 ft of cases 1 to 3.
- **The air.** Simulator 04 has 0.001 % more pressure at sea level than the U.S. Standard Atmosphere of 1976, and
  a density that is up to 0.00009 % off. strapdown uses the standard's equations. That makes the rest, and most
  of all in cases 9 and 10, where the ball is fastest in the densest air.

With simulator 04's two in place of strapdown's, all ten cases agree within 3e-7 ft in height, 2e-9 ft/s and
2e-7 degrees. The positions then agree within 5e-5 ft, which is how far NASA's files round them.

## Where the numbers come from

- **The definitions** are in volume II of NASA's report, *Check-Cases for Verification of
  6-Degree-of-Freedom Flight Vehicle Simulations*, NASA/TM-2015-218675
  ([volume I](https://ntrs.nasa.gov/citations/20150001263), [volume II](https://ntrs.nasa.gov/citations/20150001264)),
  and in the spreadsheet of initial conditions on
  [NASA's page about the cases](https://nescacademy.nasa.gov/flightsim/2015). NASA lists both volumes as cleared for
  public use. Nothing comes from the code of another simulator.
- **The results of simulator 04** are the files `Atmos_01_sim_04.csv` to `Atmos_10_sim_04.csv` in
  `Atmospheric_checkcases.zip` from the same page, which names no licence for them. Of their 301 rows and 32
  columns, [`tests/fixtures/nasa`](tests/fixtures/nasa) holds the 31 rows at whole seconds and the 11 columns that are
  compared, unchanged.

In four places the report leaves something open or contradicts itself, and the test follows the files:

- **The brick's size.** The report rounds its reference area and lengths to five digits. The torques in the file
  are those of 2/9 ft², 1/3 ft and 2/3 ft. With the rounded numbers, the attitude in case 3 would be 0.003 degrees
  off.
- **The ball's size.** The forces in the files are those of π/16 ft², a circle of 6 in, which the report rounds to
  0.1963495 ft². With that, the positions in cases 9 and 10 would be 0.006 ft off.
- **What the damping of the brick acts against.** The report doesn't say. In simulator 04 it is the rate
  relative to the stars, and so it is in the test. Simulators 05 and 06 take the rate relative to the
  Earth, and their brick gets 0.1 degrees away from that of 04.
- **Where the brick starts.** The report's text says at 30 000 ft, its tables 26 and 27 and the spreadsheet at zero.
  All simulators start at 30 000 ft.
