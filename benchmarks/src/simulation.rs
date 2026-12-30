//! Simulated drives, where the truth is known, as a phone in a car would record them.
//!
//! A score on a recording is a distance from fixes that the filter was not given. The error of a receiver
//! lasts, so those fixes share most of theirs with the fixes that the filter was given: a filter that
//! follows every error of the receiver looks good. Here each filter is scored twice at the same moments,
//! once like that and once by its distance from the truth, which shows how much of a score is due to it.
//!
//! The numbers of the sensors were chosen before any filter was run with them. Each constant says where it
//! is from. "The tuning recordings" are the five of `recordings.toml` that no filter is scored on. The route,
//! in `route.rs`, is made up.

use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::process;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::{Matrix3, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, Covariance, Ecef, FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise,
    LatitudeLongitude, LinearVelocity, Micros, NavState15, Ned, Position, Rot, SensorEvent, SensorSample, SensorSource,
    StartBiases, StartSigmas, StartState, Vec3,
};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, VehicleId};

use crate::comparison::{Field, Outcome, Settings};
use crate::contenders::Contender;
use crate::harness::{SCHEDULES, Schedule, in_parallel, is_withheld, score, with_causes};
use crate::route::City;
use strapdown_cli::score::Withholding;

/// How long each drive takes, in seconds: long enough for six outages.
pub const SECONDS: u64 = 1200;
/// How many drives there are. They have the same route and differ in every error.
pub const DRIVES: u64 = 20;

/// Between IMU samples: 100 Hz, as in 22 of the recordings. The older ones have 55 to 60 Hz.
const IMU_INTERVAL: Micros = Micros(10_000);

/// How much a phone in a car shakes, as a factor on the noise of its IMU at rest. **An assumption**, which
/// the tuning recordings bear out. The differences of neighbouring samples there amount to noise densities of
/// 0.008 to 0.054 m/s^2 and 1.6e-4 to 5.8e-3 rad/s per root hertz while the car drives faster than 8 m/s, with
/// 0.015 and 1.4e-3 in the middle. With this factor they are 0.020 and 1.2e-3 here.
pub(crate) const VIBRATION: f64 = 5.0;

/// The IMU of a phone.
///
/// - **Noise:** the most that Android allows a phone that claims high-fidelity sensors, 400 ug and
///   0.014 deg/s per root hertz (Android 11 Compatibility Definition, section 7.3.9, C-2-1 and C-2-3, which
///   say "MUST"). It is then multiplied by [`VIBRATION`].
/// - **Random walks:** what the same section recommends to stay below, 30 ug and 0.001 deg/s times root
///   hertz. It says "SHOULD", so a phone may have more.
/// - **Biases at the start:** what the log of every recording states as their uncertainty: see [`sigmas`].
pub(crate) fn imu() -> ImuErrors {
    ImuErrors {
        accel_noise: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(400e-6),
        gyro_noise: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(0.014),
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::standard_gravity>(30e-6),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::degree_per_second>(0.001),
        accel_turn_on: sigmas().accel_bias,
        gyro_turn_on: sigmas().gyro_bias,
        ..ImuErrors::perfect()
    }
    .with_vibration(VIBRATION)
}

/// How uncertain a start states to be: the numbers that `strapdown import` gives the start of every phone
/// recording, but for the position, which is as uncertain as the first fix.
pub(crate) fn sigmas() -> StartSigmas {
    StartSigmas {
        // One number holds for every direction, so it is that of the worst.
        position: Length::new::<length::meter>(WHITE[2].hypot(LASTING[2])),
        velocity: Velocity::new::<velocity::meter_per_second>(1.0),
        tilt: Angle::new::<angle::radian>(0.3),
        heading: Angle::new::<angle::radian>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(3.2e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

/// How far off the tilt of a start really is, in rad: 2 degrees. **An assumption.** A phone finds its tilt
/// far better than [`sigmas`] states. The heading is as far off as it states, 57 degrees: that of the
/// recordings was measured at 40 to 66 degrees RMS.
const TILT_ERROR: f64 = 0.035;

/// The error of a position that is new at each fix, along north, east and down, in metres.
///
/// On the tuning recordings, the change of the position from one fix to the next, less what the receiver's
/// own velocity says, is 0.24 to 0.29 m along each axis on the four Android phones and 1.25 m on the
/// iPhone. If all of it were new at each fix, that would be errors of 0.2 m and 0.9 m. This is between the two.
/// Down is **an assumption**: 1.5 times the horizontal.
pub(crate) const WHITE: [f64; 3] = [0.5, 0.5, 0.75];

/// The error of a position that lasts, along north, east and down, in metres. It fades with [`LASTS`].
///
/// 3.5 m along each axis is 4.9 m in the plane, which GPS.gov gives as typical of a phone under an open
/// sky (its page "GPS Accuracy", from the Institute of Navigation), taken as the root mean square. Down is **an
/// assumption**: 1.5 times the horizontal.
pub(crate) const LASTING: [f64; 3] = [3.5, 3.5, 5.25];

/// The time after which 1/e of the lasting error is left, in seconds, as a first-order Gauss-Markov process.
///
/// No published number was found for a phone in a car. The tuning recordings give a rough one: over 5, 10, 20 and
/// 30 s, the change of the position less the integral of the receiver's velocity is 0.8, 1.4, 2.2 and 3.1 m
/// along each axis on the recording in the middle. With 3.5 m of lasting error that takes a time of 175, 130,
/// 90 and 60 s. The errors of the velocity add to the longer ones.
pub(crate) const LASTS: f64 = 100.0;

/// The error of a velocity along north and along east, in m/s: the middle one of what the five tuning
/// recordings state. That it is new at each fix is **an assumption**.
const VELOCITY: f64 = 0.2;

/// The random stream of the start and of the lasting error. `strapdown-physics` uses 0 to 2 and 4 to 7, and leaves
/// this one free.
const STREAM: u64 = 3;

/// The numbers of the receiver that `strapdown-physics` simulates. It knows of no lasting error.
fn receiver() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: WHITE.map(Length::new::<length::meter>),
        velocity_ned: [VELOCITY, VELOCITY, VELOCITY].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(1_000_000),
        // A fix rarely comes just when an IMU sample does.
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    }
}

/// The latitude at which the drives start, in degrees. It has no meaning, but EKF2's error in the radius of the
/// Earth depends on it: see the documentation of its contender.
pub(crate) const LATITUDE: f64 = 45.0;

/// Where the drives start.
fn origin() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(LATITUDE),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )
    .expect("the constants above are a place on the Earth")
}

/// The part of the errors that `strapdown-physics` does not simulate: that of the start, and the lasting one
/// of the receiver.
struct Errors {
    rng: ChaCha12Rng,
    /// The lasting error of the receiver, along north, east and down, in metres, and when that was.
    lasting: Vector3<f64>,
    time: Micros,
}

impl Errors {
    fn new(seed: u64) -> Self {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        rng.set_stream(STREAM);
        let lasting = draws(&mut rng, LASTING);
        Self {
            rng,
            lasting,
            time: Micros(0),
        }
    }

    /// The lasting error at `time`, which must not be before the last.
    fn lasting_at(&mut self, time: Micros) -> Vec3<Ned, Position> {
        let since = time.since(self.time).unwrap_or_default().as_seconds();
        let left = (-since / LASTS).exp();
        let new = draws(&mut self.rng, LASTING);
        self.lasting = self.lasting * left + new * (1.0 - left * left).sqrt();
        self.time = time;
        Vec3::from_si(self.lasting)
    }

    /// A start as a phone gives it: at its first fix, with the attitude of its compass and its gyroscope.
    fn start(&mut self, truth: &NavState15<f64>) -> StartState {
        let to_ecef = origin().ned_to_ecef();
        let new = draws(&mut self.rng, WHITE);
        let position = self.lasting_at(Micros(0)) + Vec3::from_si(new);
        // A phone gives no vertical velocity, and an import then takes it to be zero.
        let speed = draws(&mut self.rng, [VELOCITY, VELOCITY, 0.0]);
        let tilt = draws(&mut self.rng, [TILT_ERROR, TILT_ERROR, 0.0]);
        let heading = draws(&mut self.rng, [0.0, 0.0, sigmas().heading.get::<angle::radian>()]);
        let turn = UnitQuaternion::from_scaled_axis(tilt) * UnitQuaternion::from_scaled_axis(heading);
        let turn: Rot<Ned, Ned> = Rot::from_raw(turn);
        StartState {
            time: Micros(0),
            position: truth.position + to_ecef * position,
            velocity: truth.velocity + to_ecef * Vec3::<Ned, LinearVelocity>::from_si(speed),
            attitude: to_ecef * turn * to_ecef.inverse() * truth.attitude,
            biases: StartBiases::default(),
            sigmas: sigmas(),
        }
    }

    /// `fix`, measured at `time` with new errors only, as a phone gives it: with the lasting error, with
    /// accuracies that count that in, and without a vertical velocity.
    fn phones_fix(&mut self, time: Micros, fix: &GnssFix) -> GnssFix {
        let to_ecef = origin().ned_to_ecef();
        let variance = |axis: usize| WHITE[axis].powi(2) + LASTING[axis].powi(2);
        let velocity = match &fix.velocity {
            FixVelocity::Full { velocity, .. } => {
                let velocity = (to_ecef.inverse() * *velocity).get::<velocity::meter_per_second>();
                FixVelocity::Ground {
                    north: Velocity::new::<velocity::meter_per_second>(velocity.x),
                    east: Velocity::new::<velocity::meter_per_second>(velocity.y),
                    covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([VELOCITY; 2]),
                }
            }
            other => *other,
        };
        GnssFix {
            position: fix.position + to_ecef * self.lasting_at(time),
            position_covariance: Covariance::from_si(Matrix3::from_diagonal(&Vector3::from_fn(|axis, _| {
                variance(axis)
            }))),
            has_height: true,
            velocity,
        }
    }
}

/// Three independent draws from normal distributions with these standard deviations.
fn draws(rng: &mut ChaCha12Rng, deviations: [f64; 3]) -> Vector3<f64> {
    Vector3::from(deviations).map(|deviation| {
        let draw: f64 = StandardNormal.sample(rng);
        deviation * draw
    })
}

/// One drive through the [`City`]: the truth, and what a phone would record of it.
#[derive(Debug)]
pub struct SimulatedDrive {
    motion: PrescribedMotion<City>,
    start: StartState,
    events: Vec<SensorEvent>,
}

impl SimulatedDrive {
    /// A drive of `seconds` with the errors that `seed` gives.
    pub fn new(seconds: u64, seed: u64) -> Self {
        let motion = PrescribedMotion::new(origin(), City::new(seconds));
        let duration = Micros(seconds * 1_000_000);
        let mut sensors = SimulatedSensors::new(
            motion.clone(),
            imu(),
            IMU_INTERVAL,
            Some(receiver()),
            duration,
            Seed::single(seed),
        )
        .expect("the constants above can be used");
        let mut errors = Errors::new(seed);
        let start = errors.start(&motion.truth(Micros(0)));
        let mut events = Vec::new();
        while let Ok(Some(mut event)) = sensors.next() {
            if let SensorSample::Gnss(fix) = &mut event.sample {
                *fix = errors.phones_fix(event.measured_at, fix);
            }
            events.push(event);
        }
        Self { motion, start, events }
    }

    /// Where the phone was at `time`.
    pub fn position(&self, time: Micros) -> Vec3<Ecef, Position> {
        self.motion.truth(time).position
    }

    /// Writes what the phone recorded to a log.
    ///
    /// # Errors
    ///
    /// Returns why the log could not be written.
    pub fn write(&self, log: &Path) -> Result<(), String> {
        self.write_changed(log, |event| event)
    }

    /// The same, but the fixes that `schedule` withholds say where the phone really was. A filter is not
    /// given them, so it does the same as with the other log, and its score is its distance from the truth.
    ///
    /// # Errors
    ///
    /// Returns why the log could not be written.
    pub fn write_with_truth(&self, log: &Path, schedule: &Schedule) -> Result<(), String> {
        let mut withholding = Withholding::new(schedule.withhold);
        self.write_changed(log, |mut event| {
            let time = event.measured_at;
            if let SensorSample::Gnss(fix) = &mut event.sample
                && is_withheld(&mut withholding, self.start.time, time)
            {
                fix.position = self.position(time);
            }
            event
        })
    }

    fn write_changed(&self, log: &Path, mut change: impl FnMut(SensorEvent) -> SensorEvent) -> Result<(), String> {
        let mut write = || {
            let mut writer = LogWriter::create(log)?;
            writer.write(VehicleId(0), &LogItem::Start(self.start))?;
            for event in &self.events {
                writer.write(VehicleId(0), &LogItem::Event(change(*event)))?;
            }
            writer.finish()
        };
        write().map_err(|error| with_causes(&error))
    }
}

/// Runs each of `contenders` with each of `settings` under both [`SCHEDULES`] on `drives` drives of `seconds`.
///
/// The logs are in a folder of this process in `folder` while they are needed, so two runs at once do not
/// disturb each other.
///
/// # Errors
///
/// Returns why a log could not be written or removed.
pub fn simulate(
    contenders: &[Contender],
    settings: &[Settings],
    (drives, seconds): (u64, u64),
    folder: &Path,
    threads: NonZeroUsize,
) -> Result<Vec<Simulated>, String> {
    let folder = folder.join(format!("simulated-{}", process::id()));
    let results = simulate_in(&folder, contenders, settings, (drives, seconds), threads);
    let removed = remove(&folder);
    results.and_then(|results| removed.map(|()| results))
}

/// Removes `folder` with everything in it.
fn remove(folder: &Path) -> Result<(), String> {
    fs::remove_dir_all(folder).map_err(|error| format!("{}: {error}", folder.display()))
}

/// Does the work of [`simulate`] with the logs in `folder`.
fn simulate_in(
    folder: &Path,
    contenders: &[Contender],
    settings: &[Settings],
    (drives, seconds): (u64, u64),
    threads: NonZeroUsize,
) -> Result<Vec<Simulated>, String> {
    let seeds: Vec<u64> = (1..=drives).collect();
    // Of each drive, the outcomes of every run in the order of the fields and, in each, of the contenders.
    let of_drives = in_parallel(&seeds, threads, |seed| {
        let folder = folder.join(format!("drive-{seed}"));
        let outcomes = run_drive(contenders, settings, &SimulatedDrive::new(seconds, *seed), &folder);
        // The logs are large, and the next drive needs the space.
        let removed = remove(&folder);
        outcomes.and_then(|outcomes| removed.map(|()| outcomes))
    });
    let of_drives = of_drives.into_iter().collect::<Result<Vec<_>, String>>()?;
    let mut fields = Vec::new();
    for schedule in SCHEDULES {
        for settings in settings {
            let field = |of: fn(&(Outcome, Outcome)) -> &Outcome| {
                let first = fields.len() * contenders.len();
                let of_contender = |contender| {
                    of_drives
                        .iter()
                        .map(|runs| of(&runs[first + contender]).clone())
                        .collect()
                };
                Field {
                    schedule,
                    noise: settings.noise,
                    drives: seeds.iter().map(|seed| format!("drive {seed}")).collect(),
                    outcomes: (0..contenders.len()).map(of_contender).collect(),
                }
            };
            let (from_truth, from_fixes) = (field(|(truth, _)| truth), field(|(_, fixes)| fixes));
            fields.push(Simulated { from_truth, from_fixes });
        }
    }
    Ok(fields)
}

/// Writes the logs of `drive` to `folder` and scores every contender on them, first from the truth and then
/// from the fixes.
fn run_drive(
    contenders: &[Contender],
    settings: &[Settings],
    drive: &SimulatedDrive,
    folder: &Path,
) -> Result<Vec<(Outcome, Outcome)>, String> {
    fs::create_dir_all(folder).map_err(|error| format!("{}: {error}", folder.display()))?;
    let recorded = folder.join("recorded.mcap");
    let with_truth = folder.join("with-truth.mcap");
    drive.write(&recorded)?;
    let mut outcomes = Vec::new();
    for schedule in SCHEDULES {
        drive.write_with_truth(&with_truth, &schedule)?;
        for settings in settings {
            for (contender, tuning) in contenders.iter().zip(&settings.tunings) {
                let score = |log| score(contender, tuning, log, schedule.withhold);
                outcomes.push((score(&with_truth), score(&recorded)));
            }
        }
    }
    Ok(outcomes)
}

/// How every contender did on the simulated drives, under one schedule and with one kind of noise settings.
#[derive(Clone, Debug)]
pub struct Simulated {
    /// By the distances from the truth at the times of the withheld fixes.
    pub from_truth: Field,
    /// By the distances from the withheld fixes themselves, which is how a recording is scored.
    pub from_fixes: Field,
}

#[cfg(test)]
mod tests {
    use strapdown::Body;
    use strapdown::nalgebra::{Matrix2, SMatrix, Vector2};

    use super::*;

    /// The published results of the simulated drives rest on these numbers, to the last bit.
    #[test]
    fn the_imu_has_the_numbers_that_its_documentation_states() {
        let imu = imu();
        let found = [
            imu.accel_noise.si(),
            imu.gyro_noise.si(),
            imu.accel_bias_walk.si(),
            imu.gyro_bias_walk.si(),
            imu.accel_turn_on.value,
            imu.gyro_turn_on.value,
        ];
        let expected = [
            400e-6 * 9.806_65 * 5.0,
            0.014_f64.to_radians() * 5.0,
            30e-6 * 9.806_65,
            0.001_f64.to_radians(),
            0.1,
            3.2e-3,
        ];
        assert_eq!(found.map(f64::to_bits), expected.map(f64::to_bits));
    }

    /// The bits of the numbers that `matrix` holds, column by column.
    fn bits<const R: usize, const C: usize>(matrix: &SMatrix<f64, R, C>) -> Vec<u64> {
        matrix.iter().map(|element| element.to_bits()).collect()
    }

    /// The published results rest on these numbers too, also to the last bit.
    #[test]
    fn a_start_and_a_fix_state_the_numbers_that_the_constants_give() {
        let sigmas = SimulatedDrive::new(1, 1).start.sigmas;
        let found = [
            sigmas.position.value,
            sigmas.velocity.value,
            sigmas.tilt.value,
            sigmas.heading.value,
            sigmas.accel_bias.value,
            sigmas.gyro_bias.value,
        ];
        let expected = [0.75_f64.hypot(5.25), 1.0, 0.3, 1.0, 0.1, 3.2e-3];
        assert_eq!(found.map(f64::to_bits), expected.map(f64::to_bits));

        let full = Vector3::new(-3.1, 7.3, 0.4);
        let fix = GnssFix {
            position: origin().to_ecef(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>(WHITE),
            has_height: true,
            velocity: FixVelocity::Full {
                velocity: Vec3::from_si(full),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([VELOCITY; 3]),
            },
        };
        let fix = Errors::new(1).phones_fix(Micros(1_004_000), &fix);
        let variances = Vector3::new(0.25 + 12.25, 0.25 + 12.25, 0.5625 + 27.5625);
        let expected = Matrix3::from_diagonal(&variances);
        assert_eq!(bits(fix.position_covariance.si()), bits(&expected));
        let FixVelocity::Ground {
            north,
            east,
            covariance,
        } = fix.velocity
        else {
            panic!("a phone gives no vertical velocity: {:?}", fix.velocity)
        };
        let along_ned = origin().ned_to_ecef().raw().inverse() * full;
        assert_eq!(bits(&Vector2::new(north.value, east.value)), bits(&along_ned.xy()));
        let expected = Matrix2::from_diagonal_element(0.2 * 0.2);
        assert_eq!(bits(covariance.si()), bits(&expected));
    }

    /// The errors of the fixes of a drive, along north, east and down.
    fn errors_of_fixes(drive: &SimulatedDrive) -> Vec<Vector3<f64>> {
        let fixes = drive.events.iter().filter_map(|event| match event.sample {
            SensorSample::Gnss(fix) => Some((event.measured_at, fix)),
            _ => None,
        });
        let to_ned = origin().ned_to_ecef().inverse();
        fixes
            .map(|(time, fix)| (to_ned * (fix.position - drive.position(time))).get::<length::meter>())
            .collect()
    }

    fn root_mean_square(values: impl Iterator<Item = f64>) -> f64 {
        let (sum, count) = values.fold((0.0, 0.0), |(sum, count), value| (sum + value * value, count + 1.0));
        (sum / count).sqrt()
    }

    #[test]
    fn the_errors_of_the_fixes_are_as_large_as_stated_and_last() {
        let drives: Vec<Vec<Vector3<f64>>> = (0..40)
            .map(|seed| errors_of_fixes(&SimulatedDrive::new(600, seed)))
            .collect();
        let horizontal = || {
            drives
                .iter()
                .map(|errors| errors.iter().flat_map(|error| [error.x, error.y]))
        };
        let size = root_mean_square(horizontal().flatten());
        let stated = WHITE[0].hypot(LASTING[0]);
        assert!((size / stated - 1.0).abs() < 0.1, "{size} m, not {stated} m");
        for lag in [1_usize, 10, 100] {
            let change = root_mean_square(drives.iter().flat_map(|errors| {
                errors
                    .iter()
                    .zip(&errors[lag..])
                    .flat_map(|(before, after)| [after.x - before.x, after.y - before.y])
            }));
            let left = (-(lag as f64) / LASTS).exp();
            let expected = (2.0 * WHITE[0].powi(2) + 2.0 * LASTING[0].powi(2) * (1.0 - left)).sqrt();
            assert!(
                (change / expected - 1.0).abs() < 0.1,
                "over {lag} s: {change} m, not {expected} m"
            );
        }
    }

    #[test]
    fn a_fix_is_like_a_phones_and_states_all_of_its_error() {
        let drive = SimulatedDrive::new(30, 1);
        let Some(SensorSample::Gnss(fix)) = drive
            .events
            .iter()
            .map(|event| event.sample)
            .find(|sample| matches!(sample, SensorSample::Gnss(_)))
        else {
            panic!("no fix")
        };
        let variance = WHITE[0].powi(2) + LASTING[0].powi(2);
        assert!((fix.position_covariance.si()[(0, 0)] - variance).abs() < 1e-12);
        let FixVelocity::Ground { covariance, .. } = fix.velocity else {
            panic!("a phone gives no vertical velocity: {:?}", fix.velocity)
        };
        assert!((covariance.si()[(1, 1)] - VELOCITY * VELOCITY).abs() < 1e-12);
    }

    #[test]
    fn a_start_is_off_by_about_what_the_constants_say() {
        let starts: Vec<(f64, f64)> = (0..200)
            .map(|seed| {
                let drive = SimulatedDrive::new(1, seed);
                let to_ned = origin().ned_to_ecef().inverse();
                let truth = to_ned * drive.motion.truth(Micros(0)).attitude;
                let error = (to_ned * drive.start.attitude) * truth.inverse();
                // The error is a turn about the axes north, east and down, which reads like an attitude.
                let angles = Rot::<Body, Ned>::from_raw(*error.raw()).roll_pitch_heading();
                (
                    angles.roll.get::<angle::radian>(),
                    angles.heading.get::<angle::radian>(),
                )
            })
            .collect();
        let tilt = root_mean_square(starts.iter().map(|(tilt, _)| *tilt));
        let heading = root_mean_square(starts.iter().map(|(_, heading)| *heading));
        assert!((tilt / TILT_ERROR - 1.0).abs() < 0.15, "{tilt}");
        assert!(
            (heading / sigmas().heading.get::<angle::radian>() - 1.0).abs() < 0.15,
            "{heading}"
        );
    }
}
