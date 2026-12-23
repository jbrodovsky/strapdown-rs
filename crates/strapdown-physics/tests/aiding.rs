//! The barometer and the magnetometer in the filter, checked against the truth of simulated flights.
//!
//! The filter is told exactly the noise that is simulated. So the magnetometer has white noise only: the filter has
//! no state for a bias of it.
//!
//! # Why the magnetometer is this noisy
//!
//! A magnetometer alone has a noise of about 0.5 uT, but the flights here have 2 and 5 uT. **That is on purpose.** An
//! error in the filter's tilt turns the heading that it measures by the tangent of the field's dip times that error,
//! here by twice as much, and the model leaves this out (see `strapdown::mag`). The filter averages the noise of many
//! samples, but it can't average this. If the noise is small, the filter soon becomes surer of its heading than its
//! tilt allows.
//!
//! In the weave, the turns show the filter its tilt, and 2 uT is enough. In a hover, a bias of the accelerometer
//! looks just like a tilt: 0.03 m/s^2 is 0.18 degrees, which turn the heading by 0.36. It takes 5 uT to cover that.
//! With 0.5 uT the mean NEES of the weave is 19, where 17.1 is the most that chance allows.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector1, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise, LatitudeLongitude,
    MagneticField, MeasurementKind, MeasurementReport, Micros, NavState16, Ned, Outcome, RollPitchHeading, Rot,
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

/// The uncertainty of the starting state, from which its errors are drawn. That of the barometer's bias isn't here:
/// it is the bias of [`baro_errors`].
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

/// A magnetometer with white noise only.
fn mag_errors(noise: MagneticFluxDensity) -> MagErrors {
    MagErrors {
        noise,
        bias: microteslas(0.0),
        bias_time_constant: Time::new::<time::hour>(1.0),
        limit: microteslas(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(15_000),
        delay: Micros(0),
    }
}

fn sensor_errors(mag_noise: MagneticFluxDensity) -> SensorErrors {
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: Micros(1_000_000),
            first_at: Micros(1_005_000),
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        }),
        baro: Some(baro_errors()),
        mag: Some(mag_errors(mag_noise)),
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
fn config() -> InsConfig<1> {
    let SensorErrors { imu, gnss, .. } = sensor_errors(microteslas(0.0));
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
            extra: [baro_walk],
        })
    }
}

/// A vehicle in the air with its sensors.
struct Flight<M: Trajectory> {
    motion: PrescribedMotion<M>,
    sensors: SensorSuite,
    /// What the magnetometer sees.
    magnetic_field: Vec3<Ned, MagneticField>,
}

impl<M: Trajectory> Flight<M> {
    fn new(motion: M, errors: &SensorErrors, seed: u64) -> Self {
        Self {
            motion: PrescribedMotion::new(origin(), motion),
            sensors: SensorSuite::new(*errors, seed).unwrap(),
            magnetic_field: earth_field(),
        }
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
            magnetic_field: self.magnetic_field,
            height_above_ground: height,
        }
    }

    /// What a filter without errors would have as its state at `time`, that of the last measurements.
    fn state(&self, time: Micros) -> NavState16<f64> {
        let truth = self.motion.truth(time);
        let (accel_bias, gyro_bias) = self.sensors.imu_biases();
        let mut state =
            NavState16::new(truth.position, truth.velocity, truth.attitude).with_biases(accel_bias, gyro_bias);
        state.extra = Vector1::new(height_bias(self.sensors.baro_bias().unwrap()));
        state
    }

    /// The true state at the start, moved by errors with the deviations of [`start_sigmas`].
    fn start(&self, seed: u64) -> StartState {
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        // The simulation uses streams 0 to 2 and 4 to 7 of the same seed, and leaves this one to the start.
        rng.set_stream(3);
        let mut draw = || Vector3::from_fn(|_, _| StandardNormal.sample(&mut rng));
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
    fn fly<F: InsFilter<f64, 1, 16>>(
        &mut self,
        ins: &mut Ins<F, f64, 1, 16>,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
        mut look: impl FnMut(&Ins<F, f64, 1, 16>),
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

type Matrix16 = SMatrix<f64, 16, 16>;

fn ekf(mean: NavState16<f64>, covariance: &Matrix16) -> Ekf<NavState16<f64>> {
    Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

fn ukf(mean: NavState16<f64>, covariance: &Matrix16) -> Ukf<NavState16<f64>> {
    Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

/// The INS that starts `flight` with the filter that `filter` makes.
fn ins_for<M: Trajectory, F: InsFilter<f64, 1, 16>>(
    flight: &Flight<M>,
    seed: u64,
    filter: fn(NavState16<f64>, &Matrix16) -> F,
    config: InsConfig<1>,
) -> Ins<F, f64, 1, 16> {
    let start = flight.start(seed);
    let covariance = start.covariance([start_height_bias()]).unwrap();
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
/// The IMU samples of half of that.
const FIVE_MINUTES: usize = 30_000;

/// The heading after each IMU sample of a hover of ten minutes, where the magnetometer sees `seen_field`.
fn hover(config: InsConfig<1>, seen_field: Vec3<Ned, MagneticField>) -> Vec<Heading> {
    let seed = 0;
    let mut flight = Flight::new(leaning(), &sensor_errors(microteslas(5.0)), seed);
    flight.magnetic_field = seen_field;
    let mut ins = ins_for(&flight, seed, ekf, config);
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

/// Even a filter that is right leaves its three standard deviations at one or another of the 60,000 moments in about
/// one hover of four. So this is one hover, with the first seed, and
/// [`the_uncertainty_is_right_with_an_ekf`] is there for the statistics.
#[test]
fn a_magnetometer_holds_the_heading_of_a_hover() {
    let headings = hover(config(), earth_field());
    assert_eq!(headings.len(), 60_000);
    for (index, heading) in headings.iter().enumerate() {
        let largest = (3.0 * heading.sigma).min(5.0);
        assert!(heading.error.abs() < largest, "IMU sample {index}: {heading:?}");
    }
}

/// The stated uncertainty grows, though by far less than the error does: `Ins` describes that under "Standing still".
#[test]
fn without_a_magnetometer_the_heading_of_a_hover_gets_lost() {
    let without_field = InsConfig {
        magnetic_field: None,
        ..config()
    };
    let headings = hover(without_field, earth_field());
    assert!((headings[0].sigma - 2.0).abs() < 0.01);
    // The noise of the gyroscope alone, 0.07 degrees after 1 s and 1.71 after 600 s, takes 2 degrees to 2.6.
    let last = headings.last().unwrap();
    assert!(last.sigma > 2.6 && last.error.abs() > 5.0, "{last:?}");
}

/// What the documentation of `InsConfig::magnetic_field` says about an error that stays the same: the filter follows
/// it, and doesn't know.
#[test]
fn a_constant_error_of_the_field_turns_the_heading() {
    let (north, east) = (earth_field().si().x, earth_field().si().y);
    let strength = north.hypot(east);
    // 2 uT along the ground, to the right of the Earth's field.
    let disturbance = microteslas(2.0).value / strength;
    let disturbed = earth_field() + Vec3::from_si(Vector3::new(-east, north, 0.0) * disturbance);
    let headings = hover(config(), disturbed);
    let settled = &headings[FIVE_MINUTES..];
    let mean = |number: fn(&Heading) -> f64| settled.iter().map(number).sum::<f64>() / settled.len() as f64;
    let (error, sigma) = (mean(|heading| heading.error), mean(|heading| heading.sigma));
    // The field seems to have turned to the right, so the vehicle seems to have turned to the left.
    let expected = -disturbance.atan().to_degrees();
    assert!((-5.5..-5.3).contains(&expected));
    assert!((error - expected).abs() < 1.0, "{error} degrees, not {expected}");
    assert!(
        3.0 * sigma < error.abs(),
        "{error} degrees, and the filter states {sigma}"
    );
}

const RUNS: u32 = 100;
const ONE_MINUTE: Micros = Micros(60_000_000);
/// The mean of `n` normalised innovations squared of one number is 1, with a deviation of `sqrt(2 / n)`: 0.004 for the
/// 150,000 heights.
const NIS_HEIGHT: core::ops::Range<f64> = 0.98..1.02;
/// The deviation is 0.006 for the 60,000 headings, and their mean is a little above 1. Noise of 2 uT across a field of
/// 21 makes an angle whose variance is 1.4 % larger than the model has it, since an angle isn't quite proportional to
/// the noise. The tilt that the filter doesn't know yet in the first seconds adds about as much.
const NIS_HEADING: core::ops::Range<f64> = 0.98..1.05;
/// The default gate rejects one good measurement in 1,000.
const REJECTED: core::ops::Range<f64> = 0.0005..0.002;

/// What one flight along the weave gives.
struct Run {
    /// At the end.
    nees: f64,
    reports: Vec<MeasurementReport>,
}

/// One minute along the weave, with the filter that `filter` makes and the default gate.
fn weave<F: InsFilter<f64, 1, 16>>(seed: u64, filter: fn(NavState16<f64>, &Matrix16) -> F) -> Run {
    let mut flight = Flight::new(Weave::default(), &sensor_errors(microteslas(2.0)), seed);
    let mut ins = ins_for(&flight, seed, filter, config());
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

/// The result of `run` for every seed, on as many threads as the machine has.
fn every_seed(run: impl Fn(u64) -> Run + Sync) -> Vec<Run> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let run = &run;
    thread::scope(|scope| {
        // Every worker is started before the first is waited for.
        let mut workers = Vec::new();
        for first in 0..threads {
            let seeds = (0..u64::from(RUNS)).skip(first).step_by(threads);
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
fn assert_consistent<F: InsFilter<f64, 1, 16>>(filter: fn(NavState16<f64>, &Matrix16) -> F) {
    let runs = every_seed(|seed| weave(seed, filter));
    // Where the mean of all runs lies with a probability of 95 %, if the filter is consistent.
    let (low, high) = chi_squared_bounds(RUNS, 16, 0.95).unwrap();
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
