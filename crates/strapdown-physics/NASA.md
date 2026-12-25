# The simulator against NASA's reference cases

NASA's Engineering and Safety Center (NESC) has published what six flight simulators compute for the same set
of simple flights. Ten of them drop or throw a ball or a brick and follow it for 30 s. strapdown's simulator,
`FlightDynamics`, does all ten, and stays within 1.4 mm of the one that it agrees with best, simulator 04.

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
| 10 | A ball is thrown up and to the north at 1414 ft/s | 2.8e-3 | 4.5e-3 | 1.8e-4 | 9.7e-9 |
| | **Limit of the test** | 0.01 | 0.01 | 0.001 | 0.005 |

The position is compared as a distance along axes that don't turn with the Earth, the velocity as the length
of the difference, and the attitude as the one angle that turns the one into the other. The simulator takes
steps of 1 ms, like in a flight. Steps of 10 ms are as good. The attitude is so far inside its limit that the test
allows only a tenth of that, 0.0005°, to notice sooner if it gets worse.

To run them, in the repository:

```bash
cargo test -p strapdown-physics --release --test nasa -- --nocapture --test-threads 1
```

[`tests/nasa.rs`](tests/nasa.rs) reads like the table. The published crate has neither the test nor NASA's results,
because NASA's page names no licence for them.

## What this doesn't show

**The other simulators are further away.** NASA sets no limits and doesn't say which simulator is right. The limits
above are strapdown's own. They were set after a first prototype had flown six of the cases and stayed within a
third of them, in height and attitude, against 04. Only against 04 are they met in all ten cases:

| Simulator | Cases it ran | Cases that miss a limit | Height, up to | Attitude, up to |
|---|---|---|---|---|
| 04 | 1 to 10 | none | 0.0029 ft | 0.00005° |
| 05 | 1 to 10 | 3, 9, 10 | 0.013 ft | 0.10° |
| 06 | 1 to 10 | 2 to 10 | 0.42 ft | 0.10° |
| 01 | 1 to 3, 6 to 10 | 3, 6 to 10 | 4.2 ft | 0.30° |
| 03 | 1, 6 to 10 | 6 to 10 | 4.3 ft | not in its files |
| 02 | 1 to 10 | 2 to 10; its files have no position | 18 ft | 4.9° |

Simulator 02 is that far off in cases 4 and 5. The report finds its gravity too weak there, which explains the height,
and puts the attitude down to its integration. In case 2 its attitude is 3.7° away.

**04 was our choice.** It was picked before strapdown's simulator was written, because our own prototype of the same
equations came closer to it than to 06. We didn't look at 05 then. NASA's report supports the choice to a degree: it
finds that 04, 05 and 06 agree closely, and in case 9 it measures the others against these three, but adds that this
is no endorsement. In cases 4 to 10, strapdown is closer to 04 than to any other in height, position and velocity. In
cases 1 to 3, 05 and 06 are as close in these, and so are the height and velocity of 03 in case 1.

**04 may not be NASA's.** The simulators are NASA's own and the open-source JSBSim, and the report hides which is
which.

**The cases are simple.** All ten start on the equator. NASA has more atmospheric cases, 11 to 17, with an F-16 and
a rocket, and strapdown hasn't run them.

## Why there is a difference at all

Two constants differ, and they explain nearly all of it:

- **How flat the Earth is.** strapdown takes J2 = 1.082627e-3 from Groves' textbook, and NASA 1.08262982e-3.
  That makes the 6e-5 ft of cases 1 to 3.
- **The air.** Simulator 04 has 0.001 % more pressure at sea level than the U.S. Standard Atmosphere of 1976, and
  a density that is up to 0.00009 % off. strapdown uses the standard's equations. That makes the rest, and most
  of all in cases 9 and 10, where the ball is fastest in the densest air.

With simulator 04's two in place of strapdown's, all ten cases agree within 3e-7 ft in height, 2e-9 ft/s and
2e-7 degrees. The positions then agree within 5e-5 ft, which is how far NASA's files round them. That was an
experiment and isn't among the tests, and its density was fitted to the one in 04's files.

## Where the numbers come from

- **The definitions** are in volume II of NASA's report, *Check-Cases for Verification of
  6-Degree-of-Freedom Flight Vehicle Simulations*, NASA/TM-2015-218675
  ([volume I](https://ntrs.nasa.gov/citations/20150001263), [volume II](https://ntrs.nasa.gov/citations/20150001264)).
  NASA lists both volumes as cleared for public use. Nothing comes from the code of another simulator.
- **The results of simulator 04** are the files `Atmos_01_sim_04.csv` to `Atmos_10_sim_04.csv` in
  `Atmospheric_checkcases.zip` from [NASA's page about the cases](https://nescacademy.nasa.gov/flightsim/2015). Of
  their 301 rows and 32 columns, [`tests/fixtures/nasa`](tests/fixtures/nasa) holds the 31 rows at whole seconds and
  the 11 columns that are compared, unchanged.

The page also has a spreadsheet of the initial conditions. Where it differs from the report, the test goes by the
report, and so do the files. Its radii, gravitational constant and rate of the Earth aren't those of table 73 in volume
II: the equatorial radius alone is 0.67 ft larger. And it starts the brick at height zero. So do tables 26 and 27 of
volume II, but the errata at its front correct them to 30 000 ft, where all simulators start.

In three places the report isn't exact enough:

- **The brick's size.** The report rounds its reference area and lengths to five digits. The torques in 04's file are
  those of 2/9 ft², 1/3 ft and 2/3 ft, which is a brick of 8 in by 4 in, as NASA's model of it says. With the rounded
  numbers, the attitude in case 3 would be 0.003 degrees off.
- **The ball's size.** The forces in the files are those of π/16 ft², a circle of 6 in, which the report rounds to
  0.1963495 ft². With that, the positions in cases 9 and 10 would be 0.006 ft off.
- **What the damping of the brick acts against.** The report doesn't say. NASA's model of the brick
  (`brick_aero.dml` in `Atmospheric_models.zip`, on the same page) calls the rate one "w.r.t. airmass", and 05 and 06
  seem to do that. In 04's file it is the rate relative to the stars, and so it is in the test. This is the one place
  where the test takes its physics from the file that it is compared with. With the rate relative to the air,
  strapdown would be 0.099° from 04 in case 3, 0.0032° from 05 and 0.0054° from 06.
