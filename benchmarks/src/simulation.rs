//! Simulated drives, where the truth is known, as a phone in a car would record them.
//!
//! A score on a recording is a distance from fixes that the filter was not given. The error of a receiver
//! lasts, so those fixes share most of theirs with the fixes that the filter was given: a filter that
//! follows every error of the receiver looks good. Here each filter is scored twice at the same moments,
//! once like that and once by its distance from the truth, which shows how much of a score is due to it.
//!
//! The numbers of the sensors were chosen before any filter was run with them. Each constant says where it
//! is from. "The tuning recordings" are the five of `recordings.toml` that no filter is scored on.

use std::f64::consts::{FRAC_PI_2, PI};
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::{Matrix2, Matrix3, UnitQuaternion, Vector2, Vector3};
use strapdown::{
    Ecef, FixVelocity, Geodetic, GnssFix, Micros, NavState15, Ned, Rot, SensorEvent, SensorSample, SensorSource,
    StartSigmas, StartState, Vec3,
};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_physics::{GnssErrors, ImuErrors, LocalMotion, PrescribedMotion, SimulatedSensors, Trajectory};

use crate::comparison::{Field, Outcome, Settings};
use crate::contenders::Contender;
use crate::harness::{SCHEDULES, Schedule, in_parallel, is_withheld, score, with_causes};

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
const VIBRATION: f64 = 5.0;

/// The IMU of a phone.
///
/// - **Noise and random walks:** the most that Android allows a phone that claims high-fidelity sensors
///   (Android 11 Compatibility Definition, section 7.3.9, C-2-1 and C-2-3): 400 ug and 0.014 deg/s per root
///   hertz, and 30 ug and 0.001 deg/s times root hertz. The noise is then multiplied by [`VIBRATION`].
/// - **Biases at the start:** what the log of every recording states as their uncertainty: see [`SIGMAS`].
const IMU: ImuErrors = ImuErrors {
    accel_noise: 400e-6 * GRAVITY,
    gyro_noise: 0.014_f64.to_radians(),
    accel_bias_walk: 30e-6 * GRAVITY,
    gyro_bias_walk: 0.001_f64.to_radians(),
    accel_turn_on: SIGMAS.accel_bias,
    gyro_turn_on: SIGMAS.gyro_bias,
    ..ImuErrors::PERFECT
}
.with_vibration(VIBRATION);

/// Standard gravity, in m/s^2.
const GRAVITY: f64 = 9.806_65;

/// How uncertain a start states to be: the numbers that `strapdown import` gives the start of every phone
/// recording, but for the position, which is as uncertain as the first fix.
const SIGMAS: StartSigmas = StartSigmas {
    position: 0.0,
    velocity: 1.0,
    tilt: 0.3,
    heading: 1.0,
    accel_bias: 0.1,
    gyro_bias: 3.2e-3,
};

/// How far off the tilt of a start really is, in rad: 2 degrees. **An assumption.** A phone finds its tilt
/// far better than [`SIGMAS`] states. The heading is as far off as it states, 57 degrees: that of the
/// recordings was measured at 40 to 66 degrees RMS.
const TILT_ERROR: f64 = 0.035;

/// The error of a position that is new at each fix, along north, east and down, in metres.
///
/// On the tuning recordings, the change of the position from one fix to the next, less what the receiver's
/// own velocity says, is 0.24 to 0.29 m along each axis on the four Android phones and 1.25 m on the
/// iPhone. If all of it were new at each fix, that would be errors of 0.2 m and 0.9 m. This is between the two.
/// Down is **an assumption**: 1.5 times the horizontal.
const WHITE: [f64; 3] = [0.5, 0.5, 0.75];

/// The error of a position that lasts, along north, east and down, in metres. It fades with [`LASTS`].
///
/// 3.5 m along each axis is 4.9 m in the plane, which GPS.gov gives as typical of a phone under an open
/// sky (its page "GPS Accuracy", from the Institute of Navigation), taken as the root mean square. Down is **an
/// assumption**: 1.5 times the horizontal.
const LASTING: [f64; 3] = [3.5, 3.5, 5.25];

/// The time after which 1/e of the lasting error is left, in seconds, as a first-order Gauss-Markov process.
///
/// No published number was found for a phone in a car. The tuning recordings give a rough one: over 5, 10, 20 and
/// 30 s, the change of the position less the integral of the receiver's velocity is 0.8, 1.4, 2.2 and 3.1 m
/// along each axis on the recording in the middle. With 3.5 m of lasting error that takes a time of 175, 130,
/// 90 and 60 s. The errors of the velocity add to the longer ones.
const LASTS: f64 = 100.0;

/// The error of a velocity along north and along east, in m/s: the middle one of what the five tuning
/// recordings state. That it is new at each fix is **an assumption**.
const VELOCITY: f64 = 0.2;

/// The random stream of the start and of the lasting error. `strapdown-physics` uses 1 and 2.
const STREAM: u64 = 3;

/// The numbers of the receiver that `strapdown-physics` simulates. It knows of no lasting error.
const RECEIVER: GnssErrors = GnssErrors {
    position_ned: WHITE,
    velocity_ned: [VELOCITY, VELOCITY, VELOCITY],
    interval: Micros(1_000_000),
    // A fix rarely comes just when an IMU sample does.
    first_at: Micros(1_004_000),
    lever_arm: Vec3::new(0.0, 0.0, 0.0),
};

/// Where the drives start. It has no meaning, but EKF2's error in the radius of the Earth depends on the
/// latitude: see the documentation of its contender.
const fn origin() -> Geodetic {
    Geodetic::from_degrees(45.0, 10.0, 100.0)
}

/// A smooth change of a number, by half a wave of a cosine.
struct Ramp {
    from: f64,
    length: f64,
    by: f64,
}

impl Ramp {
    /// How much of the change is done at `time`, and how fast it goes on then.
    fn at(&self, time: f64) -> (f64, f64) {
        let done = (time - self.from) / self.length;
        if done <= 0.0 {
            return (0.0, 0.0);
        }
        if done >= 1.0 {
            return (self.by, 0.0);
        }
        let (sin, cos) = (PI * done).sin_cos();
        (self.by * (1.0 - cos) / 2.0, self.by * PI / self.length * sin / 2.0)
    }
}

/// How long the car stands before it sets off, in seconds.
const FIRST_STOP: f64 = 12.0;
/// The time from one start to the next, in seconds. An outage begins every 180 s, and this makes each
/// begin at another place in a block: standing, in a straight or near a turn.
const BLOCK: f64 = 67.0;
/// The changes of the speed in a block, in m/s: up to 13, down to 6 for the turn, up to 10, and to a stop.
const SPEED: [Ramp; 4] = [
    Ramp {
        from: 0.0,
        length: 8.0,
        by: 13.0,
    },
    Ramp {
        from: 18.0,
        length: 5.0,
        by: -7.0,
    },
    Ramp {
        from: 29.0,
        length: 4.0,
        by: 4.0,
    },
    Ramp {
        from: 39.0,
        length: 3.0,
        by: -10.0,
    },
];
/// The turn at the corner of a block, in rad.
const TURN: Ramp = Ramp {
    from: 24.0,
    length: 4.5,
    by: FRAC_PI_2,
};
/// The direction in which it sets off, in rad from north.
const FIRST_COURSE: f64 = 0.7;

/// How the car goes at one time.
struct Going {
    /// In m/s.
    speed: f64,
    /// Along the road, in m/s^2.
    acceleration: f64,
    /// In rad from north towards east.
    course: f64,
    /// In rad/s.
    turning: f64,
}

impl Going {
    /// How it goes `seconds` after the beginning of the drive.
    fn at(seconds: f64) -> Self {
        let since = seconds - FIRST_STOP;
        let block = (since / BLOCK).floor().max(0.0);
        let time = since - block * BLOCK;
        let changes = SPEED.map(|ramp| ramp.at(time));
        let (turned, turning) = TURN.at(time);
        // Right, right, left, left: the turns before this block, and the direction of the one in it.
        let (before, direction) = [(0.0, 1.0), (1.0, 1.0), (2.0, -1.0), (1.0, -1.0)][block as usize % 4];
        Self {
            speed: changes.iter().map(|(speed, _)| speed).sum(),
            acceleration: changes.iter().map(|(_, rate)| rate).sum(),
            course: FIRST_COURSE + before * FRAC_PI_2 + direction * turned,
            turning: direction * turning,
        }
    }

    /// Its velocity towards north and east.
    fn velocity(&self) -> Vector2<f64> {
        let (sin, cos) = self.course.sin_cos();
        Vector2::new(cos, sin) * self.speed
    }
}

/// How far the car goes from one time to another, by Simpson's rule: both must be close.
fn travelled(from: f64, to: f64) -> Vector2<f64> {
    let velocity = |time| Going::at(time).velocity();
    (velocity(from) + velocity(f64::midpoint(from, to)) * 4.0 + velocity(to)) * ((to - from) / 6.0)
}

/// Through a city, block by block: from a stop up to speed, round a corner, on, and to a stop at a light.
/// The corners go right, right, left, left. It is the "city" on which the adapters were tried.
#[derive(Clone, Debug)]
pub struct City {
    /// Where it is every [`City::STEP`] seconds, in metres north and east of the start.
    places: Arc<[Vector2<f64>]>,
}

impl City {
    const STEP: f64 = 0.01;

    /// A drive that lasts `seconds`.
    pub fn new(seconds: u64) -> Self {
        let steps = (seconds as f64 / Self::STEP).round() as u32;
        let mut place = Vector2::zeros();
        let mut places = vec![place];
        for step in 0..steps {
            let from = f64::from(step) * Self::STEP;
            place += travelled(from, from + Self::STEP);
            places.push(place);
        }
        Self { places: places.into() }
    }
}

impl Trajectory for City {
    fn at(&self, seconds: f64) -> LocalMotion {
        let step = ((seconds / Self::STEP) as usize).min(self.places.len() - 1);
        let place = self.places[step] + travelled(step as f64 * Self::STEP, seconds);
        let going = Going::at(seconds);
        let velocity = going.velocity();
        let (sin, cos) = going.course.sin_cos();
        let acceleration =
            Vector2::new(cos, sin) * going.acceleration + Vector2::new(-velocity.y, velocity.x) * going.turning;
        let level = |vector: Vector2<f64>| Vec3::new(vector.x, vector.y, 0.0);
        LocalMotion {
            position: level(place),
            velocity: level(velocity),
            acceleration: level(acceleration),
            euler: Vector3::new(0.0, 0.0, going.course),
            euler_rate: Vector3::new(0.0, 0.0, going.turning),
        }
    }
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
    fn lasting_at(&mut self, time: Micros) -> Vec3<Ned> {
        let since = time.since(self.time).unwrap_or_default().as_seconds();
        let left = (-since / LASTS).exp();
        let new = draws(&mut self.rng, LASTING);
        self.lasting = self.lasting * left + new * (1.0 - left * left).sqrt();
        self.time = time;
        Vec3::from_raw(self.lasting)
    }

    /// A start as a phone gives it: at its first fix, with the attitude of its compass and its gyroscope.
    fn start(&mut self, truth: &NavState15<f64>) -> StartState {
        let to_ecef = origin().ned_to_ecef();
        let new = draws(&mut self.rng, WHITE);
        let position = self.lasting_at(Micros(0)) + Vec3::from_raw(new);
        // A phone gives no vertical velocity, and an import then takes it to be zero.
        let speed = draws(&mut self.rng, [VELOCITY, VELOCITY, 0.0]);
        let tilt = draws(&mut self.rng, [TILT_ERROR, TILT_ERROR, 0.0]);
        let heading = draws(&mut self.rng, [0.0, 0.0, SIGMAS.heading]);
        let turn = UnitQuaternion::from_scaled_axis(tilt) * UnitQuaternion::from_scaled_axis(heading);
        let turn: Rot<Ned, Ned> = Rot::from_raw(turn);
        StartState {
            time: Micros(0),
            position: truth.position + to_ecef * position,
            velocity: truth.velocity + to_ecef * Vec3::<Ned>::from_raw(speed),
            attitude: to_ecef * turn * to_ecef.inverse() * truth.attitude,
            sigmas: StartSigmas {
                // One number holds for every direction, so it is that of the worst.
                position: WHITE[2].hypot(LASTING[2]),
                ..SIGMAS
            },
        }
    }

    /// `fix`, measured at `time` with new errors only, as a phone gives it: with the lasting error, with
    /// accuracies that count that in, and without a vertical velocity.
    fn phones_fix(&mut self, time: Micros, fix: &GnssFix) -> GnssFix {
        let to_ecef = origin().ned_to_ecef();
        let variance = |axis: usize| WHITE[axis].powi(2) + LASTING[axis].powi(2);
        let velocity = match &fix.velocity {
            FixVelocity::Full { velocity, .. } => FixVelocity::Ground {
                north_east: (to_ecef.inverse() * *velocity).raw().xy(),
                covariance: Matrix2::from_diagonal_element(VELOCITY * VELOCITY),
            },
            other => *other,
        };
        GnssFix {
            position: fix.position + to_ecef * self.lasting_at(time),
            position_covariance: Matrix3::from_diagonal(&Vector3::from_fn(|axis, _| variance(axis))),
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
pub struct Drive {
    motion: PrescribedMotion<City>,
    start: StartState,
    events: Vec<SensorEvent>,
}

impl Drive {
    /// A drive of `seconds` with the errors that `seed` gives.
    pub fn new(seconds: u64, seed: u64) -> Self {
        let motion = PrescribedMotion::new(origin(), City::new(seconds));
        let duration = Micros(seconds * 1_000_000);
        let mut sensors = SimulatedSensors::new(motion.clone(), IMU, IMU_INTERVAL, Some(RECEIVER), duration, seed)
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
    pub fn position(&self, time: Micros) -> Vec3<Ecef> {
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
        self.write_changed(log, |mut event| {
            let time = event.measured_at;
            if let SensorSample::Gnss(fix) = &mut event.sample
                && is_withheld(schedule.withhold, self.start.time, time)
            {
                fix.position = self.position(time);
            }
            event
        })
    }

    fn write_changed(&self, log: &Path, change: impl Fn(SensorEvent) -> SensorEvent) -> Result<(), String> {
        let write = || {
            let mut writer = LogWriter::create(log)?;
            writer.write(&LogItem::Start(self.start))?;
            for event in &self.events {
                writer.write(&LogItem::Event(change(*event)))?;
            }
            writer.finish()
        };
        write().map_err(|error| with_causes(&error))
    }
}

/// Runs each of `contenders` with each of `settings` under both [`SCHEDULES`] on `drives` drives of `seconds`.
///
/// `folder` holds the logs while they are needed.
///
/// # Errors
///
/// Returns why a log could not be written.
pub fn simulate(
    contenders: &[Contender],
    settings: &[Settings],
    (drives, seconds): (u64, u64),
    folder: &Path,
    threads: NonZeroUsize,
) -> Result<Vec<Simulated>, String> {
    let seeds: Vec<u64> = (1..=drives).collect();
    // Of each drive, the outcomes of every run in the order of the fields and, in each, of the contenders.
    let of_drives = in_parallel(&seeds, threads, |seed| {
        let folder = folder.join(format!("drive-{seed}"));
        let outcomes = run_drive(contenders, settings, &Drive::new(seconds, *seed), &folder);
        // The logs are large, and the next drive needs the space.
        let removed = fs::remove_dir_all(&folder).map_err(|error| format!("{}: {error}", folder.display()));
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
                    drives: seeds.iter().map(ToString::to_string).collect(),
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
    drive: &Drive,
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

/// What the drives are, for the results page.
pub fn description() -> String {
    format!(
        "{DRIVES} drives of {} minutes through the same simulated city, with stops, straights and right-angled turns, up \
         to 13 m/s, each with other errors. The IMU and the receiver are like a phone's. The error of a fix along north \
         and along east has two parts: one of {} m that lasts for some {} s, and one of {} m that is new at each fix. \
         `benchmarks/src/simulation.rs` says where each number is from, and which are assumptions. Here the truth is \
         known. The errors are distances from it at the times of the withheld fixes, and one column has the distances \
         from those fixes, which is how the recordings are scored. Each number is the median over the drives. The \
         brackets have the lowest and the highest of the medians of single drives. The noise settings are the same as \
         above: none was tuned on these drives.",
        SECONDS / 60,
        LASTING[0],
        LASTS,
        WHITE[0]
    )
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
    use strapdown_physics::Trajectory;

    use super::*;

    #[test]
    fn the_drive_is_what_its_derivatives_say() {
        const H: f64 = 1e-4;
        let city = City::new(300);
        // In a stop, in each change of speed, in a turn each way, at a change of the table, and far on.
        for time in [5.0, 15.3, 31.2, 38.1, 43.7, 52.6, 60.0, 172.57, 239.123, 290.0] {
            let (before, now, after) = (city.at(time - H), city.at(time), city.at(time + H));
            let velocity = (after.position - before.position) / (2.0 * H);
            assert!((velocity - now.velocity).norm() < 1e-6, "velocity at {time} s");
            let acceleration = (after.velocity - before.velocity) / (2.0 * H);
            assert!(
                (acceleration - now.acceleration).norm() < 1e-6,
                "acceleration at {time} s"
            );
            let turning = (after.euler - before.euler) / (2.0 * H);
            assert!((turning - now.euler_rate).norm() < 1e-6, "yaw rate at {time} s");
        }
    }

    #[test]
    fn the_drive_stops_goes_straight_and_turns_right_twice_then_left_twice() {
        let city = City::new(400);
        let speed = |time| city.at(time).velocity.norm();
        let course = |time: f64| (city.at(time).euler.z - FIRST_COURSE) / FRAC_PI_2;
        for block in 0..5 {
            let begins = FIRST_STOP + BLOCK * f64::from(block);
            assert!(
                speed(begins).abs() < 1e-12 && speed(begins + 60.0).abs() < 1e-12,
                "block {block}"
            );
            assert!((speed(begins + 12.0) - 13.0).abs() < 1e-12, "block {block}");
            assert!((speed(begins + 26.0) - 6.0).abs() < 1e-12, "block {block}");
            // It goes where it looks.
            let motion = city.at(begins + 25.0);
            let across =
                motion.velocity.raw().y * motion.euler.z.cos() - motion.velocity.raw().x * motion.euler.z.sin();
            assert!(across.abs() < 1e-12, "block {block}");
        }
        let courses = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0];
        for (block, quarter_turns) in (0..).zip(courses) {
            let begins = FIRST_STOP + BLOCK * f64::from(block);
            assert!((course(begins) - quarter_turns).abs() < 1e-12, "block {block}");
            // The one before ends as this one begins.
            assert!((course(begins - 1.0) - quarter_turns).abs() < 1e-12, "block {block}");
        }
    }

    /// The errors of the fixes of a drive, along north, east and down.
    fn errors_of_fixes(drive: &Drive) -> Vec<Vector3<f64>> {
        let fixes = drive.events.iter().filter_map(|event| match event.sample {
            SensorSample::Gnss(fix) => Some((event.measured_at, fix)),
            _ => None,
        });
        let to_ned = origin().ned_to_ecef().inverse();
        fixes
            .map(|(time, fix)| *(to_ned * (fix.position - drive.position(time))).raw())
            .collect()
    }

    fn root_mean_square(values: impl Iterator<Item = f64>) -> f64 {
        let (sum, count) = values.fold((0.0, 0.0), |(sum, count), value| (sum + value * value, count + 1.0));
        (sum / count).sqrt()
    }

    #[test]
    fn the_errors_of_the_fixes_are_as_large_as_stated_and_last() {
        let drives: Vec<Vec<Vector3<f64>>> = (0..40).map(|seed| errors_of_fixes(&Drive::new(600, seed))).collect();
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
        let drive = Drive::new(30, 1);
        let Some(SensorSample::Gnss(fix)) = drive
            .events
            .iter()
            .map(|event| event.sample)
            .find(|sample| matches!(sample, SensorSample::Gnss(_)))
        else {
            panic!("no fix")
        };
        let variance = WHITE[0].powi(2) + LASTING[0].powi(2);
        assert!((fix.position_covariance[(0, 0)] - variance).abs() < 1e-12);
        let FixVelocity::Ground { covariance, .. } = fix.velocity else {
            panic!("a phone gives no vertical velocity: {:?}", fix.velocity)
        };
        assert!((covariance[(1, 1)] - VELOCITY * VELOCITY).abs() < 1e-12);
    }

    #[test]
    fn a_start_is_off_by_about_what_the_constants_say() {
        let starts: Vec<(f64, f64)> = (0..200)
            .map(|seed| {
                let drive = Drive::new(1, seed);
                let to_ned = origin().ned_to_ecef().inverse();
                let truth = to_ned * drive.motion.truth(Micros(0)).attitude;
                let error = (to_ned * drive.start.attitude) * truth.inverse();
                let (tilt, _, heading) = error.raw().euler_angles();
                (tilt, heading)
            })
            .collect();
        let tilt = root_mean_square(starts.iter().map(|(tilt, _)| *tilt));
        let heading = root_mean_square(starts.iter().map(|(_, heading)| *heading));
        assert!((tilt / TILT_ERROR - 1.0).abs() < 0.15, "{tilt}");
        assert!((heading / SIGMAS.heading - 1.0).abs() < 0.15, "{heading}");
    }
}
