//! Scores every contender in the same way, on the same data.

use std::cell::Cell;
use std::error::Error;
use std::f64::consts::PI;
use std::num::NonZeroUsize;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::length;
use strapdown::{
    AngularRate, Body, Estimator, FixVelocity, Geodetic, GnssFix, LinearVelocity, MeasurementReport, Micros, NavError,
    NavSolution, Position, Rot, SensorEvent, SensorSample, SensorSource, StartState, Vec3,
};
use strapdown_cli::log::{LogError, LogReader};
use strapdown_cli::score::{ErrorSummary, Withhold, Withholding, score_estimator};

use crate::contenders::{Contender, Navigator, Tuning};
use crate::degradation::Degraded;

/// How long at the beginning of each run a contender gets every fix and nothing counts. PX4's EKF2 needs
/// this to check the receiver and to find its heading, which it often can't from a fix every few seconds.
pub const SETTLING: Micros = Micros(120_000_000);

/// A way to withhold fixes in the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    /// What the results call it.
    pub name: &'static str,
    /// Which fixes a contender is not given.
    pub withhold: Withhold,
}

/// Both ways in which fixes are withheld in the comparison.
pub const SCHEDULES: [Schedule; 2] = [
    Schedule {
        name: "a fix every 5 s",
        withhold: Withhold::KeepEvery(Micros(5_000_000)),
    },
    Schedule {
        name: "120 s with fixes, 60 s without",
        withhold: Withhold::Outage {
            on: Micros(120_000_000),
            off: Micros(60_000_000),
        },
    },
];

/// Whether `withholding` keeps back a fix measured at `time` in a run that starts at `start`. During the first
/// [`SETTLING`] nothing is kept back. Ask once for each fix of a run, in the order of time.
pub(crate) fn is_withheld(withholding: &mut Withholding, start: Micros, time: Micros) -> bool {
    let since_settled = time.since(start).and_then(|since| since.since(SETTLING));
    since_settled.is_some_and(|since| !withholding.keeps(since))
}

/// How many fixes each of the [`SCHEDULES`] keeps back in `log`, of those that the IMU data reach. A
/// recording for which that is 0 has no score under that schedule, whatever the filter.
///
/// # Errors
///
/// Returns why the log cannot be read.
pub fn withheld_fixes(log: &Path) -> Result<[usize; 2], String> {
    count_withheld(log).map_err(|error| with_causes(&error))
}

fn count_withheld(log: &Path) -> Result<[usize; 2], LogError> {
    let mut reader = LogReader::open(log)?;
    let mut counts = [0; 2];
    while let Some((start, mut events)) = reader.next_segment()? {
        let mut fixes = Vec::new();
        let mut imu_until = start.time;
        while let Some(event) = events.next()? {
            match event.sample {
                SensorSample::Imu(_) => imu_until = event.measured_at,
                SensorSample::Gnss(_) => fixes.push(event.measured_at),
                _ => {}
            }
        }
        for (count, schedule) in counts.iter_mut().zip(SCHEDULES) {
            let mut withholding = Withholding::new(schedule.withhold);
            let withheld = |time: &&Micros| **time <= imu_until && is_withheld(&mut withholding, start.time, **time);
            *count += fixes.iter().filter(withheld).count();
        }
    }
    Ok(counts)
}

/// The sensors besides the IMU and GNSS that a contender may use, and how often each measures in `log`: the
/// number of its samples over the time for which there are IMU data. 0 stands for one that isn't there.
///
/// # Errors
///
/// Returns why the log cannot be read.
pub fn sensor_rates(log: &Path) -> Result<[(&'static str, f64); 3], String> {
    count_samples(log).map_err(|error| with_causes(&error))
}

fn count_samples(log: &Path) -> Result<[(&'static str, f64); 3], LogError> {
    let mut reader = LogReader::open(log)?;
    let (mut counts, mut seconds) = ([0_usize; 3], 0.0);
    while let Some((_, mut events)) = reader.next_segment()? {
        while let Some(event) = events.next()? {
            match event.sample {
                SensorSample::Imu(increment) => seconds += increment.interval.as_seconds(),
                SensorSample::Baro(_) => counts[0] += 1,
                SensorSample::Mag(_) => counts[1] += 1,
                SensorSample::Airspeed(_) => counts[2] += 1,
                _ => {}
            }
        }
    }
    let rate = |count| if count == 0 { 0.0 } else { count as f64 / seconds };
    let [baro, mag, airspeed] = counts.map(rate);
    Ok([("barometer", baro), ("magnetometer", mag), ("airspeed", airspeed)])
}

/// Does `run` for each of `jobs` on at most `threads` threads, and returns the results in the order of the
/// jobs.
pub(crate) fn in_parallel<Job: Sync, Done: Send>(
    jobs: &[Job],
    threads: NonZeroUsize,
    run: impl Fn(&Job) -> Done + Sync,
) -> Vec<Done> {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let number = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(number) else { return done };
            done.push((number, run(job)));
        }
    };
    let mut done = thread::scope(|scope| {
        let workers: Vec<_> = (0..threads.get().min(jobs.len())).map(|_| scope.spawn(work)).collect();
        let results = workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("a job panicked"));
        results.collect::<Vec<_>>()
    });
    done.sort_by_key(|(number, _)| *number);
    done.into_iter().map(|(_, result)| result).collect()
}

/// An [`ErrorSummary`] as plain numbers. The distances are in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorsInMetres {
    /// How many distances there are.
    pub count: usize,
    /// The root of their mean square.
    pub rms: f64,
    /// The one in the middle, or the mean of the two there.
    pub median: f64,
    /// The 95th percentile, on a straight line between the two distances around it.
    pub p95: f64,
    /// The largest.
    pub max: f64,
}

impl From<ErrorSummary> for ErrorsInMetres {
    fn from(errors: ErrorSummary) -> Self {
        Self {
            count: errors.count,
            rms: errors.rms.get::<length::meter>(),
            median: errors.median.get::<length::meter>(),
            p95: errors.p95.get::<length::meter>(),
            max: errors.max.get::<length::meter>(),
        }
    }
}

/// How a contender did on one recording, without the first [`SETTLING`] of each run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// The horizontal errors at the fixes that were withheld.
    pub errors: ErrorsInMetres,
    /// The normalised innovation squared per degree of freedom of the positions that it was given, by
    /// its own account, or NaN if it gave none.
    pub nis_per_degree: f64,
    /// How many solutions it gave: one after each IMU sample.
    pub solutions: usize,
    /// How many of them it said not to use. They count in the errors all the same.
    pub not_valid: usize,
}

impl Score {
    /// The share of its solutions that the contender said not to use, from 0 to 1. NaN if it gave none.
    pub fn share_not_valid(&self) -> f64 {
        self.not_valid as f64 / self.solutions as f64
    }
}

/// Runs `contender` with `tuning` over `log` without the fixes that `withhold` keeps back, and compares
/// its track with those. The schedule begins after the first [`SETTLING`] of each run.
///
/// The antenna is taken to be where the IMU is. Each run starts a new filter. The body axes of each run
/// are first turned so that the vehicle is level at its start, for every contender alike: other filters
/// expect axes that point about forward, right and down, and a phone can be mounted in any way.
///
/// # Errors
///
/// Returns what went wrong, with the name of the contender, if its filter refuses to start, fails, or
/// gives a position that is not finite. It also fails if the log cannot be read or has no run.
pub fn score(contender: &Contender, tuning: &Tuning, log: &Path, withhold: Withhold) -> Result<Score, String> {
    let validity = Rc::new(Cell::new(Validity::default()));
    let scored = score_estimator(contender.name, log, withhold, SETTLING, Vec3::zeros(), |start| {
        Ok(Box::new(Entrant::start(contender, tuning, start, &validity)?))
    });
    let scored = scored.map_err(|error| with_causes(&error))?;
    let Validity { solutions, not_valid } = validity.get();
    Ok(Score {
        errors: scored.errors.into(),
        nis_per_degree: scored.position_nis_per_degree_of_freedom,
        solutions,
        not_valid,
    })
}

/// `error` and what caused it, in one line.
pub(crate) fn with_causes(error: &dyn Error) -> String {
    let mut text = error.to_string();
    let mut cause = error.source();
    while let Some(error) = cause {
        text = format!("{text}: {error}");
        cause = error.source();
    }
    text
}

/// How often a contender said that its solution was not valid.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Validity {
    solutions: usize,
    not_valid: usize,
}

/// A contender during one run, in body axes that are level at its start.
pub(crate) struct Entrant {
    navigator: Box<dyn Navigator>,
    sensors: Degraded,
    /// From the body axes of the recording to those that the navigator gets.
    level: Rot<Body, Body>,
    /// When the solutions begin to count.
    settled_at: Micros,
    validity: Rc<Cell<Validity>>,
    /// From the IMU to the antenna, in the body axes of the recording, if the two are apart.
    lever_arm: Option<Vec3<Body, Position>>,
    /// How fast the vehicle turned in the newest IMU sample, in the same axes.
    turning: Vec3<Body, AngularRate>,
}

impl Entrant {
    /// The same, for fixes of an antenna that is not where the IMU is.
    pub(crate) fn with_lever_arm(self, lever_arm: Vec3<Body, Position>) -> Self {
        Self {
            lever_arm: Some(lever_arm),
            ..self
        }
    }

    /// Moves `fix` from the antenna to the IMU, with the attitude that the contender has now.
    fn move_to_imu(&self, fix: &mut GnssFix) {
        let Some(lever_arm) = self.lever_arm else { return };
        let attitude = self.solution().attitude;
        fix.position = fix.position - attitude * lever_arm;
        if let FixVelocity::Full { velocity, .. } = &mut fix.velocity {
            let around = self.turning.si().cross(lever_arm.si());
            *velocity = *velocity - attitude * Vec3::<Body, LinearVelocity>::from_si(around);
        }
    }

    pub(crate) fn start(
        contender: &Contender,
        tuning: &Tuning,
        start: &StartState,
        validity: &Rc<Cell<Validity>>,
    ) -> Result<Self, NavError> {
        let level = to_level_axes(start)?;
        let levelled = StartState {
            attitude: start.attitude * level.inverse(),
            ..*start
        };
        Ok(Self {
            navigator: (contender.start)(&levelled, tuning)?,
            sensors: Degraded::new(tuning.degradation),
            level,
            settled_at: Micros(start.time.0.saturating_add(SETTLING.0)),
            validity: Rc::clone(validity),
            lever_arm: None,
            turning: Vec3::zeros(),
        })
    }

    /// Checks the navigator's newest solution, and counts it if the filter has settled.
    fn check_solution(&self) -> Result<(), NavError> {
        let solution = self.navigator.solution();
        if !solution.position.si().iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "its position" });
        }
        if solution.time >= self.settled_at {
            let mut validity = self.validity.get();
            validity.solutions += 1;
            validity.not_valid += usize::from(!self.navigator.is_valid());
            self.validity.set(validity);
        }
        Ok(())
    }

    /// Gives the navigator what it gets of `event`, in its own axes.
    fn hand_over(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let mut levelled = *event;
        match &mut levelled.sample {
            SensorSample::Imu(increment) => {
                self.turning = Vec3::from_si(increment.angle.si() / increment.interval.as_seconds());
                increment.angle = self.level * increment.angle;
                increment.velocity = self.level * increment.velocity;
            }
            SensorSample::Gnss(fix) => self.move_to_imu(fix),
            SensorSample::Mag(mag) => mag.field = self.level * mag.field,
            _ => {}
        }
        self.navigator.handle(&levelled, report)?;
        if matches!(event.sample, SensorSample::Imu(_)) {
            self.check_solution()?;
        }
        Ok(())
    }
}

impl Estimator for Entrant {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        for event in self.sensors.pass(event) {
            self.hand_over(&event, report)?;
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        let solution = self.navigator.solution();
        let to_recorded = self.level.inverse();
        NavSolution {
            attitude: solution.attitude * self.level,
            accel_bias: to_recorded * solution.accel_bias,
            gyro_bias: to_recorded * solution.gyro_bias,
            ..solution
        }
    }
}

/// The smallest turn of the body axes after which the vehicle is level in `start`.
fn to_level_axes(start: &StartState) -> Result<Rot<Body, Body>, NavError> {
    let to_ned = Geodetic::from_ecef(&start.position)?.ned_to_ecef().inverse();
    let down = (to_ned * start.attitude).inverse().raw() * Vector3::z();
    let turn = UnitQuaternion::rotation_between(&down, &Vector3::z())
        // Of an IMU that is upside down, which way to turn it over is a matter of choice.
        .unwrap_or_else(|| UnitQuaternion::from_axis_angle(&Vector3::x_axis(), PI));
    Ok(Rot::from_raw(turn))
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
    use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
    use strapdown::{Covariance, FixVelocity, GnssFix, ImuIncrement, LatitudeLongitude, StartBiases, StartSigmas};
    use strapdown_cli::log::{LogItem, LogWriter};
    use strapdown_physics::VehicleId;

    use super::*;

    #[test]
    fn a_fix_is_withheld_only_after_the_settling_time() {
        let [every_5_s, outages] = SCHEDULES.map(|schedule| schedule.withhold);
        let second = |second: u64| Micros(7 + second * 1_000_000);
        let withheld = |withhold, seconds: std::ops::Range<u64>| {
            let mut withholding = Withholding::new(withhold);
            let withheld = seconds.filter(|time| is_withheld(&mut withholding, Micros(7), second(*time)));
            withheld.collect::<Vec<_>>()
        };
        assert_eq!(withheld(every_5_s, 0..131), [121, 122, 123, 124, 126, 127, 128, 129]);
        assert_eq!(withheld(outages, 0..421), (240..300).chain([420]).collect::<Vec<_>>());
        assert!(!is_withheld(&mut Withholding::new(every_5_s), Micros(7), Micros(0)));
    }

    /// The track of a filter ends with the IMU data, so a fix after that has no error.
    #[test]
    fn only_withheld_fixes_that_the_imu_data_reach_are_counted() {
        let place = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(10.0),
            },
            Length::new::<length::meter>(100.0),
        )
        .unwrap();
        let sigmas = StartSigmas {
            position: Length::new::<length::meter>(1.0),
            velocity: Velocity::new::<velocity::meter_per_second>(1.0),
            tilt: Angle::new::<angle::radian>(0.1),
            heading: Angle::new::<angle::radian>(1.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        };
        let start = StartState {
            time: Micros(0),
            position: place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude: Rot::from_raw(*place.ned_to_ecef().raw()),
            biases: StartBiases::default(),
            sigmas,
        };
        let event = |second: u64, sample| {
            let time = Micros(second * 1_000_000);
            LogItem::Event(SensorEvent {
                measured_at: time,
                available_at: time,
                sample,
            })
        };
        let fix = SensorSample::Gnss(GnssFix {
            position: start.position,
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
            has_height: true,
            velocity: FixVelocity::None,
        });
        let imu = SensorSample::Imu(ImuIncrement {
            angle: Vec3::zeros(),
            velocity: Vec3::zeros(),
            interval: Micros(1_000_000),
        });
        let path = std::env::temp_dir().join(format!("strapdown-benchmarks-{}-counted.mcap", std::process::id()));
        let mut log = LogWriter::create(&path).unwrap();
        // The first run is over before anything is withheld. In the second, the IMU stops at 243 s.
        for ends in [100, 243] {
            log.write(VehicleId(0), &LogItem::Start(start)).unwrap();
            for second in 1..=ends + 5 {
                if second <= ends {
                    log.write(VehicleId(0), &event(second, imu)).unwrap();
                }
                log.write(VehicleId(0), &event(second, fix)).unwrap();
            }
        }
        log.finish().unwrap();
        // From 120 to 243 s without the 25 at 120, 125 and so on, and from 240 to 243 s.
        assert_eq!(withheld_fixes(&path).unwrap(), [124 - 25, 4]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn jobs_in_parallel_give_their_results_in_order() {
        let jobs: Vec<u64> = (0..200).collect();
        for threads in [1, 3, 500] {
            let threads = NonZeroUsize::new(threads).unwrap();
            let results = in_parallel(&jobs, threads, |job| {
                thread::sleep(std::time::Duration::from_micros(job * 37 % 100));
                job * job
            });
            assert_eq!(results, jobs.iter().map(|job| job * job).collect::<Vec<_>>());
        }
        assert!(in_parallel(&[], NonZeroUsize::MIN, |(): &()| ()).is_empty());
    }
}
