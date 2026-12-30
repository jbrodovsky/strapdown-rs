# Changelog

All notable changes to `strapdown`, `strapdown-physics` and `strapdown-cli` are documented in this file. They share one
version.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crates adhere to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor version bump (0.x) may contain breaking
changes.

`strapdown-core`, `strapdown-geonav` and `strapdown-sim` are v1, and not in here.

## [Unreleased]

The first release of the rewrite. [What changed since
`strapdown-core`](crates/strapdown/README.md#coming-from-strapdown-core) is in the README of `strapdown`.

### Added

- `strapdown`: an inertial navigation system for microcontrollers and computers. It mechanizes in ECEF and fuses GNSS, a
  barometer, a magnetometer, the speed of wheels and that of a boat through the water with an EKF or a UKF from `estimate`, or with measurements of your own, which can bring states of their own. Several of them can run side by side or one after another. Measurements that
  come late can be fused at their own time. A start whose heading isn't known gets a search for it. A vehicle on the road
  can make use of its stops. A filter with states for them learns the scale errors and the misalignment of its IMU.
- `strapdown-physics`: simulated vehicles, and the IMU, GNSS, barometer and magnetometer that they carry, with the numbers
  of some that can be bought and of five typical grades of IMU. The errors of a fix can come from the satellites over the
  receiver and the houses around it. `AddedGnssErrors` makes the fixes of a recording worse.
- `strapdown-cli`: the `strapdown` command, which imports and replays recordings, finds the noise of an IMU that lies still,
  and makes many simulated runs of a scenario to say how large the errors are and whether the estimators know: of which
  states they are too sure, and of which sensors. `strapdown budget` says from one run which source causes how much of the errors, how
  wrong an estimator is that was told wrong numbers, and which value of a number is best. `strapdown observe`
  says which states a flight can't show, and which part of the way shows the others. From a
  phone's folder it reads the IMU, the fixes, the barometer and the magnetometer. A simulated vehicle can have three GNSS
  receivers, and an estimator an INS for each. A replay can withhold some of the fixes or make them worse,
  and says how far the estimators were from them.

[Unreleased]: https://github.com/jbrodovsky/strapdown-rs/commits/v2
