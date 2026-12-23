//! The barometer and the magnetometer in the filter, checked against the truth of simulated flights.
//!
//! Each of the two sensors is wrong by something that stays about the same, and the filter has a state for each: the
//! bias of the barometer, and the turn by which the magnetometer is off.
//!
//! # Why the weave has a noisier magnetometer than there is
//!
//! A real magnetometer has a noise of about 0.5 uT, as in the hovers here. The weaves have 2 uT. **That is on
//! purpose.** An error in the filter's tilt turns the heading that it measures by the tangent of the field's dip times
//! that error, here by twice as much, and the model leaves this out (see `strapdown::mag`). In the weave this error
//! changes all the time, so that no constant turn stands for it. With little noise, the filter becomes surer of its
//! heading than its tilt allows. The mean NEES of the 17 states, where chance allows 15.9 to 18.2:
//!
//! | Noise | NEES |
//! |---|---|
//! | 0.5 uT | 24.0 |
//! | 1 uT | 20.0 |
//! | 1.5 uT | 18.6 |
//! | 2 uT | 18.0 |
//! | 0.5 uT, in a field without dip | 17.3 |
//! | 0.5 uT, and a walk of 0.2 degrees per root second for the magnetometer's turn | 17.8 |

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector2, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise, LatitudeLongitude,
    MagneticField, MeasurementKind, MeasurementReport, Micros, NavState17, Ned, Outcome, RollPitchHeading, Rot,
    StartSigmas, StartState, Vec3, pressure_height, standard_atmosphere,
};
use strapdown_physics::{
    AirRelative, BaroErrors, BodyState, GnssErrors, ImuErrors, MagErrors, PrescribedMotion, SensorErrors, SensorSuite,
    Stationary, Trajectory, Truth, Weave,
};

/// The time between two looks at the sensors. The IMU measures at every second one, and the others between them.
const TICK: Micros = Micros(5_000);
const IMU_INTERVAL: Micros = Micros(10_000);

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn pascals(number: f64) -> Pressure {
    Pressure::new::<pressure::pascal>(number)
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn origin() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        meters(100.0),
    )
    .unwrap()
}

/// The Earth's field at [`origin`], about: 21 uT along the ground, and a dip of 64 degrees.
fn earth_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

/// How far the turn of a magnetometer goes if `error` of the field is across the Earth's, along the ground.
fn turn_across(error: MagneticFluxDensity) -> Angle {
    let field = earth_field();
    Angle::new::<angle::radian>(error.value / field.si().xy().norm())
}

/// The uncertainty of the starting state, from which its errors are drawn. Those of the two extra states aren't here:
/// [`baro_errors`] has that of the barometer's bias, and each test says how far its magnetometer may be off.
fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: Angle::new::<angle::degree>(1.0),
        heading: Angle::new::<angle::degree>(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
    }
}

/// A barometer that is off by the weather: by 5 hPa, which are 42 m, with a day in which it changes.
fn baro_errors() -> BaroErrors {
    BaroErrors {
        noise: pascals(2.0),
        bias: pascals(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: pascals(125_000.0),
        interval: Micros(40_000),
        first_at: TICK,
        delay: Micros(0),
    }
}

/// A magnetometer whose bias stays the same throughout a flight.
fn mag_errors(noise: MagneticFluxDensity, bias: MagneticFluxDensity) -> MagErrors {
    MagErrors {
        noise,
        bias,
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: microteslas(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(15_000),
        delay: Micros(0),
    }
}

fn sensor_errors(mag: MagErrors) -> SensorErrors {
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: Micros(1_000_000),
            first_at: Micros(1_005_000),
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        }),
        baro: Some(baro_errors()),
        mag: Some(mag),
        ..SensorErrors::new(ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            accel_turn_on: start_sigmas().accel_bias,
            gyro_turn_on: start_sigmas().gyro_bias,
            ..ImuErrors::bmi088().with_vibration(5.0)
        })
    }
}

/// How far the height that a barometer gives at [`origin`] is off if its pressure is off by `bias`, in metres. A
/// pressure that is too high gives a height that is too low.
fn height_bias(bias: Pressure) -> f64 {
    let truth = standard_atmosphere(origin().height()).unwrap().pressure;
    (pressure_height(truth + bias).unwrap() - origin().height()).get::<length::meter>()
}

/// The deviation of the barometer's bias at the start, in metres.
fn start_height_bias() -> f64 {
    height_bias(-baro_errors().bias)
}

/// The filter's settings: what was simulated. The noise of the magnetometer isn't among them, since each sample
/// states it.
fn config() -> InsConfig<2> {
    let SensorErrors { imu, gnss, .. } = sensor_errors(mag_errors(microteslas(0.0), microteslas(0.0)));
    // What the documentation of `ReadingErrors` says about a bias that a filter takes for a random walk.
    let baro_walk = start_height_bias() * (2.0 / baro_errors().bias_time_constant.value).sqrt();
    InsConfig {
        gnss_lever_arm: gnss.unwrap().lever_arm,
        magnetic_field: Some(earth_field()),
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            // Nothing changes the turn of the magnetometer in these flights.
            extra: [baro_walk, 0.0],
        })
    }
}

/// Draws numbers with a mean of 0 and a deviation of 1, for the errors of a start.
fn start_errors(seed: u64) -> impl FnMut() -> f64 {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
    rng.set_stream(3);
    move || StandardNormal.sample(&mut rng)
}

/// A vehicle in the air with its sensors.
struct Flight<M: Trajectory> {
    motion: PrescribedMotion<M>,
    sensors: SensorSuite,
    /// How much further to the right the magnetometer shows the heading than it is, because the Earth's field isn't
    /// where the filter expects it. The bias of the magnetometer comes on top.
    mag_turn: Angle,
}

impl<M: Trajectory> Flight<M> {
    fn new(motion: M, errors: &SensorErrors, mag_turn: Angle, seed: u64) -> Self {
        Self {
            motion: PrescribedMotion::new(origin(), motion),
            sensors: SensorSuite::new(*errors, seed).unwrap(),
            mag_turn,
        }
    }

    /// The field at the vehicle. If it points further to the left than expected, the vehicle seems to have turned to
    /// the right.
    fn magnetic_field(&self) -> Vec3<Ned, MagneticField> {
        let to_the_left = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -self.mag_turn.value);
        Vec3::from_si(to_the_left * earth_field().si())
    }

    /// What the sensors see at `time`, on a day without wind.
    fn seen(&self, time: Micros) -> Truth {
        let state = self.motion.truth(time);
        let height = Geodetic::from_ecef(&state.position).unwrap().height();
        Truth {
            state: BodyState {
                position: state.position,
                velocity: state.velocity,
                attitude: state.attitude,
                rate: self.motion.angular_rate(time),
            },
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: standard_atmosphere(height).unwrap(),
            },
            magnetic_field: self.magnetic_field(),
            height_above_ground: height,
        }
    }

    /// What a filter without errors would have as its state at `time`, that of the last measurements.
    fn state(&self, time: Micros) -> NavState17<f64> {
        let truth = self.motion.truth(time);
        let (accel_bias, gyro_bias) = self.sensors.imu_biases();
        let mut state =
            NavState17::new(truth.position, truth.velocity, truth.attitude).with_biases(accel_bias, gyro_bias);
        state.extra = Vector2::new(height_bias(self.sensors.baro_bias().unwrap()), self.mag_turn.value);
        state
    }

    /// The true state at the start, moved by errors with the deviations of [`start_sigmas`].
    fn start(&self, mut error: impl FnMut() -> f64) -> StartState {
        let mut draw = || Vector3::from_fn(|_, _| error());
        let (truth, sigmas) = (self.state(Micros(0)), start_sigmas());
        let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
        let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
        let deviations = Vector3::new(sigmas.tilt.value, sigmas.tilt.value, sigmas.heading.value);
        let turn = origin().ned_to_ecef().raw() * draw().component_mul(&deviations);
        StartState {
            time: Micros(0),
            position,
            velocity,
            attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * truth.attitude.raw()),
            sigmas,
        }
    }

    /// Gives `ins` everything that the sensors measure from the start until `end`, and calls `look` after each IMU
    /// sample.
    fn fly<F: InsFilter<f64, 2, 17>>(
        &mut self,
        ins: &mut Ins<F, f64, 2, 17>,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
        mut look: impl FnMut(&Ins<F, f64, 2, 17>),
    ) {
        for time in (TICK.0..=end.0).step_by(5_000).map(Micros) {
            let from = time
                .since(IMU_INTERVAL)
                .filter(|_| time.0.is_multiple_of(IMU_INTERVAL.0));
            let increment = from.map(|from| self.motion.increment(from, time));
            let seen = self.seen(time);
            self.sensors.sample(time, &seen, increment).unwrap();
            for event in &mut self.sensors {
                ins.handle(&event, report).unwrap();
            }
            if increment.is_some() {
                look(ins);
            }
        }
    }
}

type Matrix17 = SMatrix<f64, 17, 17>;

fn ekf(mean: NavState17<f64>, covariance: &Matrix17) -> Ekf<NavState17<f64>> {
    Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

fn ukf(mean: NavState17<f64>, covariance: &Matrix17) -> Ukf<NavState17<f64>> {
    Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

/// The INS that starts `flight` with the filter that `filter` makes. It is told that the magnetometer may be off by
/// `mag_turn_sigma`.
fn ins_for<M: Trajectory, F: InsFilter<f64, 2, 17>>(
    flight: &Flight<M>,
    start_error: impl FnMut() -> f64,
    mag_turn_sigma: Angle,
    filter: fn(NavState17<f64>, &Matrix17) -> F,
    config: InsConfig<2>,
) -> Ins<F, f64, 2, 17> {
    let start = flight.start(start_error);
    let covariance = start
        .covariance([start_height_bias(), mag_turn_sigma.get::<angle::radian>()])
        .unwrap();
    Ins::new(filter(start.mean(), &covariance), start.time, config).unwrap()
}

/// Leaning into the wind, with the nose to the south-east.
fn leaning() -> Stationary {
    Stationary {
        attitude: RollPitchHeading {
            roll: Angle::new::<angle::degree>(3.0),
            pitch: Angle::new::<angle::degree>(-5.0),
            heading: Angle::new::<angle::degree>(130.0),
        },
    }
}

/// The error of the heading at one time, and what the filter says of it.
#[derive(Clone, Copy, Debug)]
struct Heading {
    /// The turn about the down axis from the truth to the estimate, from -180 to 180 degrees.
    error: f64,
    /// The stated standard deviation, in degrees.
    sigma: f64,
}

const TEN_MINUTES: Micros = Micros(600_000_000);
/// The IMU samples of a minute.
const PER_MINUTE: usize = 6_000;

/// The heading after each IMU sample of a hover of ten minutes in `flight`.
fn hover(seed: u64, mut flight: Flight<Stationary>, mag_turn_sigma: Angle, config: InsConfig<2>) -> Vec<Heading> {
    let mut ins = ins_for(&flight, start_errors(seed), mag_turn_sigma, ekf, config);
    let truth = flight.state(Micros(0)).attitude;
    let to_ned = origin().ned_to_ecef().inverse();
    let mut headings = Vec::new();
    flight.fly(&mut ins, TEN_MINUTES, &mut |_| {}, |ins| {
        let solution = ins.solution();
        let turn = (solution.attitude.raw() * truth.raw().inverse()).scaled_axis();
        let variance = solution.attitude_covariance.si()[(2, 2)];
        headings.push(Heading {
            error: (to_ned.raw() * turn).z.to_degrees(),
            sigma: variance.sqrt().to_degrees(),
        });
    });
    headings
}

/// How far each test tells the filter that its magnetometer may be off: by an error of 1 uT across the Earth's field,
/// which is 2.7 degrees.
fn mag_turn_sigma() -> Angle {
    turn_across(microteslas(1.0))
}

const HOVERS: u32 = 50;
/// How many of [`HOVERS`] may leave their limits.
///
/// Even a filter that is right leaves three standard deviations now and then: at a given moment in 0.27 % of all
/// hovers, and at one or another of the 60,000 moments of a hover in 0.9 %. It isn't more because most of the error is
/// that of the magnetometer, which stays the same. The 0.9 % come from a simulation of the heading alone, with the
/// uncertainties here: 2 degrees for the heading at the start and 2.7 for the turn of the magnetometer, a gyroscope
/// that drifts by 0.07 degrees in 1 s, and noise of 1.4 degrees at 10 Hz. Five degrees are more than three standard
/// deviations, so they add nothing.
///
/// Of 50 such hovers, more than 3 leave their limits with a probability of 0.1 %, and more than 2 with 1 %.
const MOST_OUTSIDE: usize = 3;

/// Whether the heading was ever more than three standard deviations off, or 5 degrees after the first minute. Before
/// that, the start can be further off than 5 degrees.
fn leaves_its_limits(headings: &[Heading]) -> bool {
    headings.iter().enumerate().any(|(index, heading)| {
        let error = heading.error.abs();
        error > 3.0 * heading.sigma || (index >= PER_MINUTE && error > 5.0)
    })
}

/// A real magnetometer, which has noise and a bias of 0.5 uT each. The filter is told of twice that bias, to allow for
/// the tilt too.
#[test]
fn a_magnetometer_holds_the_heading_of_a_hover() {
    let errors = sensor_errors(mag_errors(microteslas(0.5), microteslas(0.5)));
    let outside = every_seed(HOVERS, |seed| {
        let flight = Flight::new(leaning(), &errors, Angle::default(), seed);
        let headings = hover(seed, flight, mag_turn_sigma(), config());
        assert_eq!(headings.len(), 10 * PER_MINUTE);
        leaves_its_limits(&headings).then_some(seed)
    });
    let outside: Vec<_> = outside.into_iter().flatten().collect();
    assert!(outside.len() <= MOST_OUTSIDE, "seeds {outside:?} leave their limits");
}

/// The stated uncertainty grows, though by far less than the error does: `Ins` describes that under "Standing still".
#[test]
fn without_a_magnetometer_the_heading_of_a_hover_gets_lost() {
    let without_field = InsConfig {
        magnetic_field: None,
        ..config()
    };
    let errors = sensor_errors(mag_errors(microteslas(0.5), microteslas(0.5)));
    let flight = Flight::new(leaning(), &errors, Angle::default(), 0);
    let headings = hover(0, flight, mag_turn_sigma(), without_field);
    assert!((headings[0].sigma - 2.0).abs() < 0.01);
    // The noise of the gyroscope alone, 0.07 degrees after 1 s and 1.71 after 600 s, takes 2 degrees to 2.6.
    let last = headings.last().unwrap();
    assert!(last.sigma > 2.6 && last.error.abs() > 5.0, "{last:?}");
}

/// Two microteslas along the ground, across the Earth's field. A filter that is told of such an error knows how little
/// it knows. One that is told of none follows the magnetometer and is sure of it.
#[test]
fn a_constant_error_of_the_field_has_to_be_in_the_uncertainty_of_the_start() {
    let turn = turn_across(microteslas(2.0));
    let settled = |mag_turn_sigma| {
        let errors = sensor_errors(mag_errors(microteslas(0.5), microteslas(0.0)));
        let flight = Flight::new(leaning(), &errors, turn, 0);
        hover(0, flight, mag_turn_sigma, config()).split_off(PER_MINUTE)
    };
    for heading in settled(turn) {
        assert!(heading.error.abs() < 3.0 * heading.sigma, "{heading:?}");
    }
    let turn = turn.get::<angle::degree>();
    assert!((5.4..5.5).contains(&turn));
    // The error in tilt turns the heading too, with a deviation of 0.36 degrees, and four of those are 1.5.
    for heading in settled(Angle::default()) {
        assert!((heading.error - turn).abs() < 1.5, "{heading:?}, not {turn}");
        assert!(heading.error > 3.0 * heading.sigma, "{heading:?}");
    }
}

const RUNS: u32 = 100;
const ONE_MINUTE: Micros = Micros(60_000_000);
/// The mean of `n` normalised innovations squared of one number is 1, with a deviation of `sqrt(2 / n)`: 0.004 for the
/// 150,000 heights.
const NIS_HEIGHT: core::ops::Range<f64> = 0.98..1.02;
/// The deviation is 0.006 for the 60,000 headings, and their mean is a little above 1. Noise of 2 uT across a field of
/// 21 makes an angle whose variance is 1.4 % larger than the model has it, since an angle isn't quite proportional to
/// the noise. The error in tilt, which the model leaves out, adds about 1 %.
const NIS_HEADING: core::ops::Range<f64> = 0.98..1.05;
/// The default gate rejects one good measurement in 1,000.
const REJECTED: core::ops::Range<f64> = 0.0005..0.002;

/// What one flight along the weave gives.
struct Run {
    /// At the end.
    nees: f64,
    reports: Vec<MeasurementReport>,
}

/// One minute along the weave, with the filter that `filter` makes and the default gate. The magnetometer is off by a
/// turn that is drawn from what the filter is told.
fn weave<F: InsFilter<f64, 2, 17>>(seed: u64, filter: fn(NavState17<f64>, &Matrix17) -> F) -> Run {
    let errors = sensor_errors(mag_errors(microteslas(2.0), microteslas(0.0)));
    let mut start_error = start_errors(seed);
    let mut flight = Flight::new(Weave::default(), &errors, mag_turn_sigma() * start_error(), seed);
    let mut ins = ins_for(&flight, start_error, mag_turn_sigma(), filter, config());
    let mut reports = Vec::new();
    flight.fly(&mut ins, ONE_MINUTE, &mut |report| reports.push(report), |_| {});
    assert_eq!(
        ins.filter_time(),
        ONE_MINUTE,
        "seed {seed}: the filter is behind the truth"
    );
    let truth = flight.state(ONE_MINUTE);
    Run {
        nees: consistency::nees(&ins.state(), &ins.covariance(), &truth).unwrap(),
        reports,
    }
}

/// The result of `run` for each seed below `runs`, on as many threads as the machine has.
fn every_seed<R: Send>(runs: u32, run: impl Fn(u64) -> R + Sync) -> Vec<R> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            let seeds = (0..u64::from(runs)).skip(first).step_by(threads);
            workers.push(scope.spawn(move || seeds.map(run).collect::<Vec<_>>()));
        }
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    })
}

fn mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    values.iter().sum::<f64>() / values.len() as f64
}

/// Checks that the errors of 100 flights are as large as the filter that `filter` makes says.
fn assert_consistent<F: InsFilter<f64, 2, 17>>(filter: fn(NavState17<f64>, &Matrix17) -> F) {
    let runs = every_seed(RUNS, |seed| weave(seed, filter));
    // Where the mean of all runs lies with a probability of 95 %, if the filter is consistent.
    let (low, high) = chi_squared_bounds(RUNS, 17, 0.95).unwrap();
    let nees = mean(runs.iter().map(|run| run.nees));
    assert!((low..=high).contains(&nees), "NEES {nees}, not in {low}..{high}");

    let reports: Vec<_> = runs.iter().flat_map(|run| &run.reports).collect();
    let nis = |kind| {
        mean(
            reports
                .iter()
                .filter(|report| report.kind == kind)
                .filter_map(|report| report.nis),
        )
    };
    let (height, heading) = (nis(MeasurementKind::BaroHeight), nis(MeasurementKind::MagHeading));
    assert!(NIS_HEIGHT.contains(&height), "NIS of the heights: {height}");
    assert!(NIS_HEADING.contains(&heading), "NIS of the headings: {heading}");

    let rejected = mean(reports.iter().map(|report| match report.outcome {
        Outcome::Accepted => 0.0,
        Outcome::Rejected => 1.0,
        Outcome::Forced | Outcome::Unused => panic!("{report:?}"),
    }));
    assert!(
        REJECTED.contains(&rejected),
        "{rejected} of all measurements were rejected"
    );
}

#[test]
fn the_uncertainty_is_right_with_an_ekf() {
    assert_consistent(ekf);
}

/// The UKF never uses the Jacobians of the models, but only what they predict.
#[test]
fn the_uncertainty_is_right_with_a_ukf() {
    assert_consistent(ukf);
}
