# Changelog

All notable changes to `strapdown`, `strapdown-physics` and `strapdown-cli` are documented in this file. They share one
version.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crates adhere to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version bump (0.x) may contain breaking
changes.

`strapdown-core`, `strapdown-geonav` and `strapdown-sim` are version 1, and not in here. `strapdown-core` ended at 0.6.0, so
these crates start at 0.7.0.

## [Unreleased]

## [0.9.0] - 2027-01-01

This release has breaking changes. [Coming from 0.8](#coming-from-08) says what to do about each.

### Added

- `strapdown observe` takes a filter whose blocks `[estimator.blocks]` chooses, and `observability_of_log` also one with an
  `OwnBlock`. So they say whether a way shows a state that somebody has added.
- `strapdown budget` takes chosen blocks, too: it says what it costs to leave a block out, or only to consider it.
- `WithOutside::filter` gives the filter inside.
- `stated_covariance` of `PositionModel` and `GroundPositionModel` is what the receiver states, whatever the filter makes of that. An
  error budget takes it for the noise of a receiver of which nothing else is known.
- A `PlanarNavigator` goes by a magnetometer, if its config has a `PlanarMagnetometer`. It estimates the bias of the
  magnetometer beside the heading.
- `PlanarConfig::gnss_error`: a `PlanarNavigator` knows that the error of a GNSS receiver lasts for minutes, and no longer averages
  it away.
- `LastingGnssError::AsStatedByMore`: an `Ins` that gets the positions of more receivers as `PositionFix`es takes its lasting error from
  them, too.
- `strapdown`: a `LocalNavigator` fuses the two speeds of an `OdometrySample`, each with a gate and a report of its own. Before, it
  reported odometry as unused.
- `FederatedIns::left_out_since` says since when a filter has been left out, and `AnyScheme::left_out_since` of `strapdown-cli` says it for
  a GNSS receiver.

### Changed

- The filter of a `PlanarNavigator` has 15 states in place of 11.

### Fixed

- `strapdown simulate` with a filter that leaves out `accel_bias` or `gyro_bias` ended every run with "not positive definite".
  Such a filter has no NEES for that bias now.
- Each navigator of a cascaded or federated estimator states the lasting error of its GNSS receivers, also if none of them is the first
  one. They left that out and were far too sure of their position.

### Coming from 0.8

In `strapdown`:

- `PlanarConfig` has the new fields `gnss_error` and `magnetometer`. Start from `PlanarConfig::new`, or set both to `None`.
- `LastingGnssError` has the new variant `AsStatedByMore`. A `match` on it needs an arm for that.
- A `LocalNavigator` now fuses the speeds of an `OdometrySample`, which it reported as unused before. A log with odometry gives
  other results. Whoever wants the old ones leaves these samples out.

In `strapdown-cli`, for programs that use it as a library. Config files of 0.8 still work:

- The `Measurement` of an `OwnBlock` has to be a `CustomMeasurement` for every filter `F`, as in the example, and not only for
  that of a replay.
- `MakesOwnIns` has the new method `observing`. `Own` implements it, so this changes nothing for whoever uses `OwnStates::new`.

## [0.8.0] - 2026-12-31

This release has breaking changes. [Coming from 0.7](#coming-from-07) says what to do about each.

### Added

- `strapdown-physics`: the ground below a vehicle can change its height and slope. `move_ground` of `FlightDynamics` and
  `Simulator` takes both, and a vehicle leans with the slope, rolls and slides down it. `ground_height` says how high it is.
- `StateLayout::rows` gives the rows of blocks of states, so that an `Ins` can consider a block without estimating it.
- An `Ins` fuses the speeds of an `OdometrySample`, with the new `BodySpeedModel`.
- `blocks::ODOMETER_SCALE`: a state for the scale error of an odometer.
- `SensorSample::WaterSpeed` for the speed of a boat through the water, and `blocks::WATER_CURRENT` for the current.
- `blocks::GNSS_DELAY`: a state for the delay of the GNSS receiver.
- `OutsideBlock` and `blocks::outside`: a crate can bring states of its own with its measurement.
- `SensorSample::Custom` for the numbers of a sensor that strapdown doesn't know. An `Ins` reads its `CustomMeasurement`
  from them, and a log keeps them.
- `strapdown_cli::replay::OwnBlock`: a program can put states of its own into the filter that a config asks for.
- `strapdown budget` says from one run how large the errors are and which source causes how much of them.
- `strapdown budget` finds the real error of an estimator that was told wrong numbers, and `--sweep` tries several
  values of one.
- A scenario can prescribe a path of legs, with `kind = "legs"`.
- `strapdown observe` says which states a flight can't show, and which part of the way shows the others.
- `FederatedIns`: a filter for each sensor, and one solution that leaves out a filter that goes wrong.
- `CascadedIns` and `KnownSolution`: an INS can go by the solution of another without counting anything twice.
- `scheme` in a config chooses a single, a federated or a cascaded INS. A simulated vehicle can have three GNSS
  receivers, and one of them can drift.
- `[estimator.blocks]` in a config chooses the blocks of states of an EKF: which it estimates, which it only considers and
  which it leaves out, how uncertain they are at the start and how they change. `strapdown states` lists the result.
- `strapdown observe` takes the config of a replay, too, and says what the way in its log shows. `observability_of_log`
  and `error_budget_of_log` do the analyses of a scenario for any log, such as that of a vehicle that something
  commands.
- `BlockSigmas::starts_from_a_fix`, for a start at the position of a GNSS fix.
- `HeadingOrigin::EarthRate`: an `Alignment` finds north from the rotation of the Earth, if the gyroscope is good enough, and
  says so if it isn't.
- `PositionOrigin::Stated`: an `Alignment` takes the place from the caller, for a vehicle that has nothing to measure it.
- `MovingAlignment`: the start of a vehicle that moves, from GNSS velocities and the IMU. It needs no first guess of the
  roll, the pitch or the heading.
- `TransferAlignment`: the start of a vehicle on a carrier, from the carrier's `NavSolution` and a `Mount`. It finds out
  how the vehicle really sits while the carrier manoeuvres.
- `SelfAlignment`: an `Alignment` and a `MovingAlignment` in one, for a vehicle that may stand or move.
- `settings::EstimatorSettings` has every number that the filter of a config works with, defaults and data sheets
  included, for a program that builds the same filter on a vehicle.

### Changed

- The crates use `estimate` 0.6.2. The longest step of the navigation takes about half the instructions and half the
  stack.
- An `Ins` with a history needs less memory: a kept step holds no random walks any more.
- `gnss_scale` in a config also scales the positions and velocities of the sources 1 and 2, which are further receivers.
- An `Ins` is 2.8 kB smaller, because measurements that wait have slots of their own size.

### Coming from 0.7

In `strapdown`:

- An `Ins` now fuses the speeds of an `OdometrySample`, which it reported as unused before. A log with odometry gives other
  results. Whoever wants the old ones leaves these samples out.
- `BlockNoise` has the new field `water_current`, and `BlockSigmas` has `starts_from_a_fix`, `odometer_scale`,
  `water_current` and `gnss_delay`. End a literal with `..BlockNoise::DEFAULT` or `..BlockSigmas::default()`.
- `HeadingOrigin` has the new variant `EarthRate`, `PositionOrigin` has `Stated`, and `SensorProblem` has
  `DisagreesOnVelocity`. A `match` on one of them needs an arm for it.
- `PositionOrigin` is no longer `Eq`, because a stated place holds floating-point numbers. `PartialEq` is still there.
- `StateBlock` can't be cast to a number any more, because `StateBlock::Outside` holds a name.
- The crates need exactly `estimate` 0.6.2. A program that names `estimate` itself has to take that version, or use
  `strapdown::estimate`.

In `strapdown-physics`:

- `SensorErrors` has the new field `more_gnss`. End a literal with `..SensorErrors::new(imu)`.

In `strapdown-cli`, for programs that use it as a library. Config files of 0.7 still work:

- `EstimatorConfig` has the new fields `scheme`, `blocks` and `own_states`. `Scheme::default()`,
  `BlocksConfig::default()` and `None` are what 0.7 did.
- `GnssSensor` has `receivers`. End a literal with `..GnssSensor::default()`. `StateReport` has `considered`.
- `Vehicle` of a scenario has the new variant `Legs`, and `Fault` has `GnssDrift`.
- `Vehicle` is no longer `Copy`. Clone it, or borrow it.

## [0.7.1] - 2026-12-30

No change to the code.

### Changed

- The crates link the [user guide](https://jbrodovsky.github.io/strapdown-rs/) as their homepage, and docs.rs as their
  documentation.
- Their READMEs no longer say that they are in development on a branch.

## [0.7.0] - 2026-12-30

The first release of the rewrite. [What changed since
`strapdown-core`](crates/strapdown/README.md#coming-from-strapdown-core) is in the README of `strapdown`.

### Added

- `strapdown`: an inertial navigation system for microcontrollers and computers. It mechanizes in ECEF and fuses GNSS, a
  barometer and a magnetometer with an EKF or a UKF from `estimate`, or with measurements of your own. Measurements that
  come late can be fused at their own time. A start whose heading isn't known gets a search for it. A vehicle on the road
  can make use of its stops. A filter with states for them learns the scale errors and the misalignment of its IMU.
- `strapdown-physics`: simulated vehicles, and the IMU, GNSS, barometer and magnetometer that they carry, with the numbers
  of some that can be bought and of five typical grades of IMU. The errors of a fix can come from the satellites over the
  receiver and the houses around it. `AddedGnssErrors` makes the fixes of a recording worse.
- `strapdown-cli`: the `strapdown` command, which imports and replays recordings, finds the noise of an IMU that lies still,
  and makes many simulated runs of a scenario to say how large the errors are and whether the estimators know: of which
  states they are too sure, and of which sensors. From a
  phone's folder it reads the IMU, the fixes, the barometer and the magnetometer. A replay can withhold some of the fixes or
  make them worse, and says how far the estimators were from them.

[Unreleased]: https://github.com/jbrodovsky/strapdown-rs/compare/v0.9.0...main
[0.9.0]: https://github.com/jbrodovsky/strapdown-rs/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/jbrodovsky/strapdown-rs/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/jbrodovsky/strapdown-rs/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/jbrodovsky/strapdown-rs/releases/tag/v0.7.0
