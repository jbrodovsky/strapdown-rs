//! Fixes that come late to a [`LocalNavigator`]: they have to teach it as much as they can, and no more.
//!
//! A level vehicle goes north and south. Everything is drawn from what the filter is told: the start, the biases, the
//! noise of the IMU and that of the fixes. So the normalised estimation error squared (NEES) of the position and the
//! velocity has to follow a chi-squared distribution with 6 degrees of freedom, however late the fixes are.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::chi_squared_bounds;
use strapdown::estimate::manifold::Manifold;
use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, Covariance, Estimator, GyroBiasWalk, GyroNoise, ImuIncrement, InsNoise,
    LocalConfig, LocalNavigator, MagBiasWalk, Micros, NavState16, Outcome, PositionFix, Rot, SensorEvent, SensorSample,
    SourceId, StartBiases, StartSigmas, StartState, Vec3, WindWalk,
};

const GRAVITY: f64 = 9.806_65;
const ACCEL_NOISE: f64 = 0.02;
const GYRO_NOISE: f64 = 3e-4;

/// A flight, and what sees it.
#[derive(Clone, Copy, Debug)]
struct Case {
    runs: u64,
    end: u64,
    /// From one IMU sample to the next, in microseconds.
    step: u64,
    /// The deviation of the fixes in m.
    fix: f64,
    /// From one fix to the next, in microseconds.
    interval: u64,
    late: u64,
    /// How late the fixes of a second source are, which measures at the same times.
    second: Option<u64>,
    /// How wrong the biases are at the start, in m/s^2 and rad/s.
    biases: (f64, f64),
    /// The acceleration to the north from this time to that one, in m/s^2. It goes back as fast later.
    push: Option<(u64, u64)>,
    gap: Option<Gap>,
}

/// A time in which the computer gets nothing done. What has come until then is handled afterwards.
#[derive(Clone, Copy, Debug)]
struct Gap {
    start: u64,
    end: u64,
    /// Whether the fixes from inside the gap are there, too, and not only those from before it.
    has_fixes: bool,
}

const LATE: Case = Case {
    runs: 200,
    end: 6_000_000,
    step: 5_000,
    fix: 0.002,
    interval: 10_000,
    late: 0,
    second: None,
    biases: (0.05, 1e-3),
    push: None,
    gap: None,
};

fn sigmas(case: &Case) -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(0.05),
        velocity: Velocity::new::<velocity::meter_per_second>(0.05),
        tilt: Angle::new::<angle::degree>(0.5),
        heading: Angle::new::<angle::degree>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(case.biases.0),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(case.biases.1),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

fn config() -> LocalConfig {
    LocalConfig::new(InsNoise {
        accel: AccelNoise::from_si(ACCEL_NOISE),
        gyro: GyroNoise::from_si(GYRO_NOISE),
        // The biases stay as they are, but for the filter's rounding.
        accel_bias: AccelBiasWalk::from_si(1e-6),
        gyro_bias: GyroBiasWalk::from_si(1e-8),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
        blocks: strapdown::BlockNoise::DEFAULT,
    })
}

impl Case {
    fn acceleration(&self, from: u64) -> f64 {
        match self.push {
            Some((start, end)) if (start..end).contains(&from) => 4.0,
            _ => 0.0,
        }
    }

    /// North and how fast, at the end of each step from the start on.
    fn way(&self) -> Vec<(f64, f64)> {
        let (mut north, mut speed) = (0.0, 0.0);
        let mut way = vec![(north, speed)];
        for from in (0..self.end).step_by(usize::try_from(self.step).unwrap()) {
            let seconds = Micros(self.step).as_seconds();
            let faster = speed + self.acceleration(from) * seconds;
            north += f64::midpoint(speed, faster) * seconds;
            speed = faster;
            way.push((north, speed));
        }
        way
    }
}

/// One moment of a flight.
#[derive(Clone, Copy, Debug)]
struct Moment {
    time: u64,
    /// Of the position and the velocity.
    nees: f64,
    /// In m.
    off: f64,
}

struct Flight {
    moments: Vec<Moment>,
    /// Of each fix.
    outcomes: Vec<Outcome>,
}

fn event(at: u64, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at: Micros(at),
        available_at: Micros(at),
        sample,
    }
}

fn fly(case: &Case, seed: u64) -> Flight {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut draw = |sigma: f64| Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng)) * sigma;
    let way = case.way();
    let at = |time: u64| way[usize::try_from(time.checked_div(case.step).unwrap()).unwrap()];
    let truth = |time: u64| (Vector3::x() * at(time).0, Vector3::x() * at(time).1);

    let sigmas = sigmas(case);
    let turn = draw(1.0).component_mul(&Vector3::new(
        sigmas.tilt.value,
        sigmas.tilt.value,
        sigmas.heading.value,
    ));
    let start = StartState {
        time: Micros(0),
        position: Vec3::from_si(draw(sigmas.position.value)),
        velocity: Vec3::from_si(draw(sigmas.velocity.value)),
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn)),
        biases: StartBiases::default(),
        sigmas,
    };
    let mut navigator = LocalNavigator::new(config(), start).unwrap();
    let (accel_bias, gyro_bias) = (draw(case.biases.0), draw(case.biases.1));

    let mut flight = Flight {
        moments: Vec::new(),
        outcomes: Vec::new(),
    };
    // How late the fixes of each source are, and when it measures the next one.
    let mut sources = vec![(case.late, case.interval)];
    sources.extend(case.second.map(|late| (late, case.interval)));
    for end in (case.step..=case.end).step_by(usize::try_from(case.step).unwrap()) {
        let begin = end.saturating_sub(case.step);
        if let Some(gap) = case.gap {
            if (gap.start..gap.end).contains(&begin) {
                continue;
            }
            if begin == gap.end {
                let until = Micros(gap.end);
                let sample = SensorSample::ImuGap { until };
                navigator.handle(&event(gap.start, sample), &mut |_| {}).unwrap();
            }
        }
        let seconds = Micros(case.step).as_seconds();
        let force = Vector3::new(case.acceleration(begin), 0.0, -GRAVITY) + accel_bias;
        let sample = ImuIncrement {
            angle: Vec3::from_si(gyro_bias * seconds + draw(GYRO_NOISE * seconds.sqrt())),
            velocity: Vec3::from_si(force * seconds + draw(ACCEL_NOISE * seconds.sqrt())),
            interval: Micros(case.step),
        };
        navigator
            .handle(&event(end, SensorSample::Imu(sample)), &mut |_| {})
            .unwrap();
        for (source, (late, next_fix)) in (1..).zip(&mut sources) {
            while next_fix.saturating_add(*late) <= end {
                let measured_at = *next_fix;
                *next_fix = next_fix.saturating_add(case.interval);
                if case
                    .gap
                    .is_some_and(|gap| !gap.has_fixes && measured_at > gap.start && measured_at <= gap.end)
                {
                    continue;
                }
                let fix = PositionFix {
                    source: SourceId(source),
                    position: Vec3::from_si(truth(measured_at).0 + draw(case.fix)),
                    covariance: Covariance::from_standard_deviations::<length::meter>([case.fix; 3]),
                    lever_arm: Vec3::zeros(),
                    is_reference: false,
                };
                navigator
                    .handle(&event(measured_at, SensorSample::Position(fix)), &mut |report| {
                        assert_ne!(report.outcome, Outcome::Unused, "{case:?}, at {end}");
                        flight.outcomes.push(report.outcome);
                    })
                    .unwrap();
            }
        }
        let (position, velocity) = truth(end);
        let state = navigator.state();
        let truth = NavState16::new(Vec3::from_si(position), Vec3::from_si(velocity), state.attitude);
        let error = truth.boxminus(&state).fixed_rows::<6>(0).into_owned();
        let covariance = navigator.covariance().fixed_view::<6, 6>(0, 0).into_owned();
        flight.moments.push(Moment {
            time: end,
            nees: error.dot(&(covariance.cholesky().unwrap().inverse() * error)),
            off: error.fixed_rows::<3>(0).norm(),
        });
    }
    flight
}

/// The flights with every seed, on several threads.
fn fly_all(case: &Case) -> Vec<Flight> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            workers.push(scope.spawn(move || {
                let seeds = (1..=case.runs).skip(first).step_by(threads);
                seeds.map(|seed| fly(case, seed)).collect::<Vec<_>>()
            }));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

fn share(part: usize, whole: usize) -> f64 {
    f64::from(u32::try_from(part).unwrap()) / f64::from(u32::try_from(whole).unwrap())
}

/// The mean NEES and the largest error in m of all flights at `time`.
fn at(flights: &[Flight], time: u64) -> (f64, f64) {
    let moments = || {
        flights
            .iter()
            .map(|flight| *flight.moments.iter().find(|moment| moment.time == time).unwrap())
    };
    let sum: f64 = moments().map(|moment| moment.nees).sum();
    (
        sum * share(1, flights.len()),
        moments().map(|moment| moment.off).fold(0.0, f64::max),
    )
}

/// The share of the fixes that was rejected.
fn rejected(flights: &[Flight]) -> f64 {
    let outcomes = || flights.iter().flat_map(|flight| &flight.outcomes);
    let rejected = outcomes().filter(|outcome| **outcome == Outcome::Rejected);
    share(rejected.count(), outcomes().count())
}

/// Checks that the errors are as large as the filter says at these times, and that 1 of 1000 fixes is rejected.
fn assert_consistent(case: &Case, times: &[u64]) {
    let flights = fly_all(case);
    let (low, high) = chi_squared_bounds(u32::try_from(case.runs).unwrap(), 6, 0.999).unwrap();
    let nees: Vec<_> = times.iter().map(|time| at(&flights, *time).0).collect();
    let rejected = rejected(&flights);
    println!("{} ms late: NEES {nees:.2?}, {rejected:.5} rejected", case.late / 1_000);
    assert!(
        nees.iter().all(|nees| (low..high).contains(nees)),
        "{nees:?}, not {low} to {high}"
    );
    assert!(rejected < 0.002, "{rejected} were rejected");
}

#[test]
fn late_fixes_leave_the_filter_as_sure_as_it_may_be() {
    for late in [0, 60_000, 200_000, 500_000] {
        assert_consistent(&Case { late, ..LATE }, &[1_000_000, 3_000_000, 6_000_000]);
    }
}

/// So the filter never has to step by itself: each fix takes it to the present.
#[test]
fn late_fixes_can_come_faster_than_the_filter_steps() {
    // The IMU's interval, that of the fixes, and how late one source is, and the other.
    for (step, interval, late, second) in [
        (2_500, 5_000, 60_000, None),
        (1_000, 5_000, 400_000, None),
        (1_000, 8_000, 200_000, None),
        (1_000, 5_000, 60_000, Some(150_000)),
    ] {
        let case = Case {
            runs: 48,
            end: 2_000_000,
            step,
            interval,
            late,
            second,
            ..LATE
        };
        assert_consistent(&case, &[1_000_000, 2_000_000]);
    }
}

#[test]
fn late_fixes_find_large_biases() {
    let case = Case {
        fix: 0.01,
        late: 400_000,
        biases: (0.3, 0.02),
        end: 8_000_000,
        ..LATE
    };
    assert_consistent(&case, &[1_000_000, 4_000_000, 8_000_000]);
}

/// The vehicle stops speeding up inside the gap, which nobody can know. The filter allows for that, so its errors are
/// smaller than it says, and the fixes from before the gap mustn't take that from it.
#[test]
fn fixes_from_before_a_gap_do_not_make_it_too_sure() {
    for has_fixes in [false, true] {
        let case = Case {
            runs: 300,
            interval: 20_000,
            late: 60_000,
            push: Some((2_500_000, 3_100_000)),
            gap: Some(Gap {
                start: 3_000_000,
                end: 3_200_000,
                has_fixes,
            }),
            ..LATE
        };
        let flights = fly_all(&case);
        let around = [3_205_000, 3_260_000, 3_400_000, 5_700_000].map(|time| at(&flights, time));
        let rejected = rejected(&flights);
        println!("fixes from inside: {has_fixes}. NEES and error {around:.3?}, {rejected:.5} rejected");
        assert!(around.iter().all(|(nees, _)| *nees < 7.0), "{around:?}");
        assert!(rejected < 0.002, "{rejected} were rejected");
        let (_, worst) = around[3];
        assert!(worst < 0.01, "{worst} m");
    }
}
