//! The barometer and the magnetometer in the filter, checked against the truth of simulated flights.
//!
//! Each of the two sensors is wrong by something that stays the same, and the filter has states for it: the bias of the
//! barometer, and that of the magnetometer along each axis of the vehicle.
//!
//! The sensors and settings are the same in all flights but one pair. The magnetometer has a noise of 0.5 uT, as real
//! ones do, and the filter allows for the 5 uT that `InsConfig::new` sets for everything else. The pair is there to
//! look at the magnetometer more closely: [`noisy_magnetometer`] says why.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::f64::consts::PI;
use std::ops::Range;
use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Frequency, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, frequency, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Body, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise,
    LatitudeLongitude, MagBiasWalk, MagneticField, MeasurementKind, MeasurementReport, Micros, NavState19, Ned,
    Outcome, RollPitchHeading, Rot, StartBiases, StartSigmas, StartState, Vec3, pressure_height, standard_atmosphere,
};
use strapdown_physics::{
    AirRelative, BaroErrors, BodyState, GnssErrors, ImuErrors, LocalMotion, MagErrors, PrescribedMotion,
    RollPitchHeadingRate, SensorErrors, SensorSuite, Stationary, Trajectory, Truth, Weave,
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

/// The bias of the magnetometer on each axis, as a standard deviation: what a calibration leaves of the field on board.
/// Across the Earth's field it turns the heading by 2.7 degrees. The filter is told of it.
fn mag_bias() -> MagneticFluxDensity {
    microteslas(1.0)
}

/// The uncertainty of the starting state. The errors of its navigation states are drawn from this, and those of its
/// biases from [`sensor_errors`], which has the same numbers.
fn start_sigmas() -> StartSigmas {
    StartSigmas {
        position: meters(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: Angle::new::<angle::degree>(1.0),
        heading: Angle::new::<angle::degree>(2.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: height_bias(-baro_errors().bias),
        mag_bias: mag_bias(),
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
fn mag_errors() -> MagErrors {
    MagErrors {
        noise: microteslas(0.5),
        bias: mag_bias(),
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: microteslas(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(15_000),
        delay: Micros(0),
    }
}

fn sensor_errors() -> SensorErrors {
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.5, 1.5, 3.0].map(meters),
            velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>),
            interval: Micros(1_000_000),
            first_at: Micros(1_005_000),
            lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        }),
        baro: Some(baro_errors()),
        mag: Some(mag_errors()),
        ..SensorErrors::new(ImuErrors {
            accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            accel_turn_on: start_sigmas().accel_bias,
            gyro_turn_on: start_sigmas().gyro_bias,
            ..ImuErrors::bmi088().with_vibration(5.0)
        })
    }
}

/// How far the height that a barometer gives at [`origin`] is off if its pressure is off by `bias`. A pressure that is
/// too high gives a height that is too low.
fn height_bias(bias: Pressure) -> Length {
    let truth = standard_atmosphere(origin().height()).unwrap().pressure;
    pressure_height(truth + bias).unwrap() - origin().height()
}

/// The filter's settings: what was simulated, and the defaults for the rest.
fn config() -> InsConfig {
    let SensorErrors { imu, gnss, .. } = sensor_errors();
    // What the documentation of `ReadingErrors` says about a bias that a filter takes for a random walk.
    let per_root_second = (2.0 / baro_errors().bias_time_constant.get::<time::second>()).sqrt();
    let baro_walk = start_sigmas().baro_bias.get::<length::meter>() * per_root_second;
    InsConfig {
        gnss_lever_arm: gnss.unwrap().lever_arm,
        magnetic_field: Some(earth_field()),
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::per_root_second::<length::meter>(baro_walk),
            // Nothing changes the bias of the magnetometer in these flights.
            mag_bias: MagBiasWalk::from_si(0.0),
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

/// What disturbs the sensors for a part of a flight, although the filter isn't told of it.
#[derive(Clone, Debug)]
struct Disturbance {
    during: Range<Micros>,
    /// A field that is added to the Earth's and turns with the vehicle, as that of a motor does.
    field: Vec3<Body, MagneticField>,
    /// How much too high the barometer is, as in a stream of air.
    height: Length,
}

impl Disturbance {
    fn none() -> Self {
        Self {
            during: Micros(0)..Micros(0),
            field: Vec3::zeros(),
            height: meters(0.0),
        }
    }
}

/// A vehicle in the air with its sensors.
struct Flight<M: Trajectory> {
    motion: PrescribedMotion<M>,
    sensors: SensorSuite,
    disturbance: Disturbance,
}

impl<M: Trajectory> Flight<M> {
    fn new(motion: M, seed: u64) -> Self {
        Self::with_sensors(motion, &sensor_errors(), seed)
    }

    fn with_sensors(motion: M, errors: &SensorErrors, seed: u64) -> Self {
        Self {
            motion: PrescribedMotion::new(origin(), motion),
            sensors: SensorSuite::new(*errors, seed).unwrap(),
            disturbance: Disturbance::none(),
        }
    }

    /// What the sensors see at `time`, on a day without wind.
    fn seen(&self, time: Micros) -> Truth {
        let state = self.motion.truth(time);
        let place = Geodetic::from_ecef(&state.position).unwrap();
        let disturbance = if self.disturbance.during.contains(&time) {
            self.disturbance.clone()
        } else {
            Disturbance::none()
        };
        Truth {
            state: BodyState {
                position: state.position,
                velocity: state.velocity,
                attitude: state.attitude,
                rate: self.motion.angular_rate(time),
            },
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: standard_atmosphere(place.height() + disturbance.height).unwrap(),
            },
            magnetic_field: earth_field() + place.ned_to_ecef().inverse() * (state.attitude * disturbance.field),
            height_above_ground: place.height(),
        }
    }

    /// What a filter without errors would have as its state at `time`, that of the last measurements.
    fn state(&self, time: Micros) -> NavState19<f64> {
        let truth = self.motion.truth(time);
        let (accel_bias, gyro_bias) = self.sensors.imu_biases();
        NavState19::new(truth.position, truth.velocity, truth.attitude)
            .with_biases(accel_bias, gyro_bias)
            .with_baro_bias(height_bias(self.sensors.baro_bias().unwrap()))
            .with_mag_bias(self.sensors.mag_bias().unwrap())
    }

    /// The true state at the start, moved by errors with the deviations of [`start_sigmas`].
    fn start(&self, seed: u64) -> StartState {
        let mut error = start_errors(seed);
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
            biases: StartBiases::default(),
            sigmas,
        }
    }

    /// Gives `ins` everything that the sensors measure from where it is until `end`, and calls `look` after each IMU
    /// sample.
    fn fly<F: InsFilter<f64, 4, 19>>(
        &mut self,
        ins: &mut Ins<F, f64, 4, 19>,
        end: Micros,
        report: &mut dyn FnMut(MeasurementReport),
        mut look: impl FnMut(&Ins<F, f64, 4, 19>),
    ) {
        let start = ins.solution().time.0;
        for time in (start..=end.0).step_by(5_000).skip(1).map(Micros) {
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

type Matrix19 = SMatrix<f64, 19, 19>;

fn ekf(mean: NavState19<f64>, covariance: &Matrix19) -> Ekf<NavState19<f64>> {
    Ekf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

fn ukf(mean: NavState19<f64>, covariance: &Matrix19) -> Ukf<NavState19<f64>> {
    Ukf::new(mean, Dense::new(*covariance).unwrap()).unwrap()
}

/// The INS that begins at `start` with the filter that `filter` makes.
fn ins_from<F: InsFilter<f64, 4, 19>>(
    start: &StartState,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
    config: InsConfig,
) -> Ins<F, f64, 4, 19> {
    Ins::new(filter(start.mean(), &start.covariance().unwrap()), start.time, config).unwrap()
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

/// The error of the attitude at one time, and what the filter says of the heading.
#[derive(Clone, Copy, Debug)]
struct Attitude {
    /// The turn from the truth to the estimate about north, east and down, in degrees.
    error: Vector3<f64>,
    /// The stated standard deviation of the heading, in degrees.
    heading_sigma: f64,
    /// Where the filter has down, along the axes of the vehicle. If this is wrong, a multirotor drifts. A turn about
    /// the vertical doesn't change it.
    down: Vector3<f64>,
}

impl Attitude {
    /// How many of the stated standard deviations the heading is off.
    fn heading_deviations(&self) -> f64 {
        self.error.z.abs() / self.heading_sigma
    }
}

const FIVE_MINUTES: Micros = Micros(300_000_000);
const TEN_MINUTES: Micros = Micros(600_000_000);
/// The IMU samples of a minute.
const PER_MINUTE: usize = 6_000;

/// The attitude after each IMU sample of a hover of ten minutes, for a filter that is told that the magnetometer has a
/// bias with the deviation `told` on each axis.
fn hover(
    seed: u64,
    disturbance: Vec3<Ned, MagneticField>,
    told: MagneticFluxDensity,
    config: InsConfig,
) -> Vec<Attitude> {
    let mut flight = Flight::new(leaning(), seed);
    flight.disturbance = Disturbance {
        during: FIVE_MINUTES..Micros(u64::MAX),
        field: Rot::<Body, Ned>::from_roll_pitch_heading(leaning().attitude).inverse() * disturbance,
        ..Disturbance::none()
    };
    let mut start = flight.start(seed);
    start.sigmas.mag_bias = told;
    let mut ins = ins_from(&start, ekf, config);
    let truth = flight.state(Micros(0)).attitude;
    let to_ned = origin().ned_to_ecef().inverse();
    let mut attitudes = Vec::new();
    flight.fly(&mut ins, TEN_MINUTES, &mut |_| {}, |ins| {
        let solution = ins.solution();
        let turn = (solution.attitude.raw() * truth.raw().inverse()).scaled_axis();
        let variance = solution.attitude_covariance.si()[(2, 2)];
        attitudes.push(Attitude {
            error: (to_ned.raw() * turn).map(f64::to_degrees),
            heading_sigma: variance.sqrt().to_degrees(),
            down: solution.attitude.raw().inverse() * (to_ned.raw().inverse() * Vector3::z()),
        });
    });
    assert_eq!(attitudes.len(), 10 * PER_MINUTE);
    attitudes
}

const HOVERS: u32 = 50;
/// How many of [`HOVERS`] may leave their limits.
///
/// Even a filter that is right leaves three standard deviations now and then: at a given moment in 0.27 % of all
/// hovers, and at one or another of the 60,000 moments of a hover in 1.1 %. It isn't more because most of the error is
/// that of the magnetometer, which stays the same. The 1.1 % come from a linear simulation with the uncertainties here.
/// It has the heading, the bias of the magnetometer across the Earth's field, the tilt that turns the heading, and what
/// shows that tilt: the velocity and the bias of the accelerometer. 5 degrees after the first minute are left in 0.6 %
/// of the hovers, all of them among those.
///
/// Of 50 such hovers, more than 3 leave their limits with a probability of 0.2 %, and more than 2 with 2 %.
///
/// This filter isn't quite right: of 2,000 hovers, 2.9 % leave their limits. **So this test doesn't say that the filter
/// is right, but that it hasn't become worse.** Of 50 hovers, each of which leaves its limits with that probability,
/// more than 5 do so with one of 0.3 %.
const MOST_OUTSIDE: usize = 5;

/// Whether the heading was ever more than three standard deviations off, or 5 degrees after the first minute. Before
/// that, the start can be further off than 5 degrees.
fn leaves_its_limits(attitudes: &[Attitude]) -> bool {
    attitudes.iter().enumerate().any(|(index, attitude)| {
        attitude.heading_deviations() > 3.0 || (index >= PER_MINUTE && attitude.error.z.abs() > 5.0)
    })
}

#[test]
fn a_magnetometer_holds_the_heading_of_a_hover() {
    let outside = every_seed(HOVERS, |seed| {
        let attitudes = hover(seed, Vec3::zeros(), mag_bias(), config());
        leaves_its_limits(&attitudes).then_some(seed)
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
    let attitudes = hover(0, Vec3::zeros(), mag_bias(), without_field);
    assert!((attitudes[0].heading_sigma - 2.0).abs() < 0.01);
    // The noise of the gyroscope alone, 0.07 degrees after 1 s and 1.71 after 600 s, takes 2 degrees to 2.6.
    let last = attitudes.last().unwrap();
    assert!(last.heading_sigma > 2.6 && last.error.z.abs() > 5.0, "{last:?}");
}

/// A bias doesn't average out. A filter that is told of none is sure of the heading that the magnetometer shows it, and
/// that is wrong by a deviation of 2.7 degrees.
#[test]
fn a_filter_that_is_not_told_of_the_bias_is_sure_of_a_wrong_heading() {
    let deviations = |told| {
        mean(every_seed(8, |seed| {
            let last = *hover(seed, Vec3::zeros(), told, config()).last().unwrap();
            last.heading_deviations().powi(2)
        }))
    };
    // The mean of 8 squares is 1 for a filter that is right, and over 3 with a probability of 0.2 %.
    let (told, not_told) = (deviations(mag_bias()), deviations(microteslas(0.0)));
    assert!(told < 3.0, "{told}");
    assert!(not_told > 3.0, "{not_told}");
}

/// A multirotor drifts with the acceleration of gravity times the error of its tilt. For 0.3 degrees that is
/// 0.05 m/s^2, which its position controller can hold against.
const MOST_TILT: f64 = 0.3;

/// How far a field that is added on board after five minutes moves the tilt, at most, in degrees.
///
/// This compares where down is, and not the horizontal parts of the two errors in attitude. Those also change if a
/// filter whose tilt is a degree off only turns about the vertical: by 0.3 degrees for a turn of 35.
fn tilt_moved(seed: u64, disturbance: Vec3<Ned, MagneticField>) -> f64 {
    let hover = |disturbance| hover(seed, disturbance, mag_bias(), config());
    let pairs = hover(disturbance).into_iter().zip(hover(Vec3::zeros()));
    pairs
        .map(|(disturbed, undisturbed)| disturbed.down.angle(&undisturbed.down).to_degrees())
        .fold(0.0, f64::max)
}

/// Checks that `size` in microteslas along `direction` doesn't tilt the vehicle, on average over 12 hovers. From one
/// hover to another the tilt differs by about 0.05 degrees, so the mean is good to 0.015.
fn assert_does_not_tilt(size: f64, direction: Vector3<f64>) {
    let disturbance = Vec3::from_si(direction.normalize() * microteslas(size).value);
    let moved = mean(every_seed(12, |seed| tilt_moved(seed, disturbance)));
    assert!(moved < MOST_TILT, "{size} uT: {moved} degrees");
}

/// Along the ground, across the Earth's field. This is where a disturbance turns the measured heading the most.
fn across_the_field() -> Vector3<f64> {
    Vector3::z().cross(earth_field().si())
}

#[test]
fn a_disturbance_of_5_microteslas_does_not_tilt_the_vehicle() {
    assert_does_not_tilt(5.0, across_the_field());
}

/// The heading is about 26 degrees off by then.
#[test]
fn a_disturbance_of_20_microteslas_does_not_tilt_the_vehicle() {
    assert_does_not_tilt(20.0, across_the_field());
}

#[test]
fn a_disturbance_along_down_does_not_tilt_the_vehicle() {
    assert_does_not_tilt(20.0, Vector3::z());
}

const ONE_MINUTE: Micros = Micros(60_000_000);
const THREE_MINUTES: Micros = Micros(180_000_000);
/// The errors that are allowed along the ground and in the height, in metres: three deviations of the receiver. The
/// filter averages many fixes, so it should never be as far off as one fix can be.
const MOST_ERRORS: [f64; 2] = [3.0 * 1.5, 3.0 * 3.0];

/// Flies along `motion` with the filter that `filter` makes. Returns how far the position is off along the ground and
/// in height, in metres, after each IMU sample in `during`.
fn position_errors<M: Trajectory + Copy, F: InsFilter<f64, 4, 19>>(
    motion: M,
    seed: u64,
    disturbance: &Disturbance,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
    during: Range<Micros>,
) -> Vec<[f64; 2]> {
    let mut flight = Flight::new(motion, seed);
    flight.disturbance = disturbance.clone();
    let mut ins = ins_from(&flight.start(seed), filter, config());
    flight.fly(&mut ins, during.start, &mut |_| {}, |_| {});
    let to_ned = origin().ned_to_ecef().inverse();
    let truth = PrescribedMotion::new(origin(), motion);
    let mut errors = Vec::new();
    flight.fly(&mut ins, during.end, &mut |_| {}, |ins| {
        let solution = ins.solution();
        let error = to_ned * (solution.position - truth.truth(solution.time).position);
        errors.push([error.si().xy().norm(), error.si().z.abs()]);
    });
    errors
}

fn largest(numbers: impl IntoIterator<Item = f64>) -> f64 {
    numbers.into_iter().fold(0.0, f64::max)
}

/// Flies the default weave for three minutes. The disturbance comes after the first, and from then on the position has
/// to stay good.
fn assert_keeps_its_position<F: InsFilter<f64, 4, 19>>(
    seed: u64,
    disturbance: &Disturbance,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
) {
    let errors = position_errors(Weave::default(), seed, disturbance, filter, ONE_MINUTE..THREE_MINUTES);
    let [ground, height] = [0, 1].map(|index| largest(errors.iter().map(|error| error[index])));
    assert!(
        ground < MOST_ERRORS[0] && height < MOST_ERRORS[1],
        "seed {seed}, {disturbance:?}: {ground} m along the ground, {height} m in height"
    );
}

/// Checks eight weaves with an EKF and four with a UKF, with the disturbance for good and for five seconds only.
fn assert_costs_no_position(field: Vec3<Body, MagneticField>, height: Length) {
    for until in [Micros(65_000_000), Micros(u64::MAX)] {
        let disturbance = Disturbance {
            during: ONE_MINUTE..until,
            field,
            height,
        };
        every_seed(8, |seed| assert_keeps_its_position(seed, &disturbance, ekf));
        every_seed(4, |seed| assert_keeps_its_position(seed, &disturbance, ukf));
    }
}

/// A field of `size` in microteslas on board, along the right axis.
fn to_the_right(size: f64) -> Vec3<Body, MagneticField> {
    Vec3::forward_right_down::<magnetic_flux_density::microtesla>(0.0, size, 0.0)
}

/// Added along the right axis, 5 uT turn the heading that the magnetometer shows by 13 degrees. The gate lets that
/// pass, and most of what 20 uT do.
///
/// The default weave is fast, and turns hard. The two flights below are not, and there a field does cost position.
#[test]
fn a_field_on_board_costs_no_position_in_a_fast_weave() {
    for size in [2.5, 5.0, 10.0, 20.0] {
        assert_costs_no_position(to_the_right(size), meters(0.0));
    }
}

const TWO_MINUTES: Micros = Micros(120_000_000);

/// A hover of two minutes, and then a dash straight ahead that reaches 10 m/s within 4 s. The vehicle keeps the
/// attitude of [`leaning`].
#[derive(Clone, Copy)]
struct Dash;

impl Trajectory for Dash {
    fn at(&self, time: Time) -> LocalMotion {
        // All in SI units. The speed grows as half a swing of a cosine, so that the acceleration doesn't jump.
        let (speed, duration) = (10.0, 4.0);
        let since = (time.get::<time::second>() - TWO_MINUTES.as_seconds()).max(0.0);
        let pushed = since.min(duration);
        let (sin, cos) = (PI * pushed / duration).sin_cos();
        let attitude = leaning().attitude;
        let (east, north) = attitude.heading.get::<angle::radian>().sin_cos();
        let ahead = Vector3::new(north, east, 0.0) * speed;
        LocalMotion {
            position: Vec3::from_si(ahead * ((pushed - duration / PI * sin) / 2.0 + since - pushed)),
            velocity: Vec3::from_si(ahead * ((1.0 - cos) / 2.0)),
            acceleration: Vec3::from_si(ahead * (PI / duration * sin / 2.0)),
            attitude,
            attitude_rate: RollPitchHeadingRate::default(),
        }
    }
}

/// A flight with a field on board that costs position, though only for a while.
///
/// **`most` and `again` are no promise.** They are a little over what the worst of 1,000 flights with an EKF had, and
/// guard against getting worse.
struct Upset<M> {
    motion: M,
    /// The field, which comes after a minute.
    field: Vec3<Body, MagneticField>,
    /// The largest error along the ground, in metres.
    most: f64,
    /// From when on the position is right again: within [`MOST_ERRORS`], as it always is without the field.
    again: Micros,
    end: Micros,
}

fn assert_comes_right<M: Trajectory + Copy, F: InsFilter<f64, 4, 19>>(
    seed: u64,
    upset: &Upset<M>,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
) {
    let disturbance = Disturbance {
        during: ONE_MINUTE..Micros(u64::MAX),
        field: upset.field,
        ..Disturbance::none()
    };
    let errors = position_errors(upset.motion, seed, &disturbance, filter, ONE_MINUTE..upset.end);
    let until_again = usize::try_from(upset.again.since(ONE_MINUTE).unwrap().0 / IMU_INTERVAL.0).unwrap();
    let [all, later] = [&errors[..], &errors[until_again..]].map(|errors| largest(errors.iter().map(|error| error[0])));
    assert!(
        all < upset.most,
        "seed {seed}, {:?}: {all} m along the ground",
        upset.field
    );
    assert!(
        later < MOST_ERRORS[0],
        "seed {seed}, {:?}: still {later} m",
        upset.field
    );
}

/// Checks 24 flights with an EKF and four with a UKF.
fn assert_all_come_right<M: Trajectory + Copy + Sync>(upset: &Upset<M>) {
    every_seed(24, |seed| assert_comes_right(seed, upset, ekf));
    every_seed(4, |seed| assert_comes_right(seed, upset, ukf));
}

/// While the vehicle hovers, the filter takes the field for a turn, and is sure of it. When the vehicle accelerates,
/// the velocities of GNSS don't fit to the wrong heading, and the filter rejects some. The documentation of
/// `InsConfig::unmodeled_magnetic_field` says so.
#[test]
fn a_dash_after_a_hover_with_a_field_on_board_comes_right() {
    for (size, most) in [(5.0, 5.5), (10.0, 9.5), (15.0, 14.5)] {
        assert_all_come_right(&Upset {
            motion: Dash,
            field: to_the_right(size),
            most,
            // 15 s after the dash began.
            again: Micros(135_000_000),
            end: THREE_MINUTES,
        });
    }
}

/// These turns are so gentle that the filter doesn't see at once that its heading is wrong. Each can cost position
/// again, for some seconds, until the filter has learnt what the field is.
#[test]
fn a_gentle_weave_with_a_field_on_board_comes_right() {
    let motion = Weave::new(
        Velocity::new::<velocity::meter_per_second>(10.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(1.5),
        Time::new::<time::second>(30.0),
        AngularVelocity::new::<angular_velocity::radian_per_second>(0.6),
        Frequency::new::<frequency::hertz>(2.0),
    );
    assert_all_come_right(&Upset {
        motion: motion.unwrap(),
        field: to_the_right(-20.0),
        most: 14.5,
        // Five minutes after the field came.
        again: Micros(360_000_000),
        end: Micros(420_000_000),
    });
}

#[test]
fn a_barometer_that_is_30_m_off_costs_no_position() {
    assert_costs_no_position(Vec3::zeros(), meters(30.0));
}

/// Checks that a filter whose heading is off by `error` at the start, and which is told `told`, both in degrees, is
/// right after 10 seconds along the weave: from then on, it is never more than 5 degrees off, as in a hover.
fn assert_finds_its_heading<F: InsFilter<f64, 4, 19>>(
    seed: u64,
    error: f64,
    told: f64,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
) {
    let mut flight = Flight::new(Weave::default(), seed);
    let mut start = flight.start(seed);
    let turn = origin().ned_to_ecef().raw() * Vector3::new(0.0, 0.0, error.to_radians());
    start.attitude = Rot::from_raw(UnitQuaternion::from_scaled_axis(turn) * start.attitude.raw());
    start.sigmas.heading = Angle::new::<angle::degree>(told);
    let mut ins = ins_from(&start, filter, config());
    flight.fly(&mut ins, Micros(10_000_000), &mut |_| {}, |_| {});
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let to_ned = origin().ned_to_ecef().inverse();
    let mut largest = 0.0_f64;
    flight.fly(&mut ins, ONE_MINUTE, &mut |_| {}, |ins| {
        let solution = ins.solution();
        let truth = motion.truth(solution.time).attitude;
        let turn = (solution.attitude.raw() * truth.raw().inverse()).scaled_axis();
        largest = largest.max((to_ned.raw() * turn).z.to_degrees().abs());
    });
    assert!(largest < 5.0, "seed {seed}: still {largest} degrees off after 10 s");
}

/// The documentation of `StartSigmas::heading` says so.
#[test]
fn a_start_that_is_told_how_wrong_it_is_finds_its_heading() {
    every_seed(24, |seed| {
        assert_finds_its_heading(seed, 179.0, 60.0, ekf);
        // The sigma points of a UKF go round the circle from 41 degrees on.
        assert_finds_its_heading(seed, 90.0, 30.0, ukf);
    });
}

const RUNS: u32 = 100;
/// The mean of `n` normalised innovations squared of one number is 1, with a deviation of `sqrt(2 / n)`: 0.004 for the
/// 150,000 heights.
const NIS_HEIGHT: core::ops::Range<f64> = 0.98..1.02;
/// The default gate rejects one good measurement in 1,000. The headings aren't counted: the filter allows for more than
/// there is, so that their gate lets every good one pass.
const REJECTED: core::ops::Range<f64> = 0.0005..0.002;

/// The mean normalised innovation squared of the headings with a [`noisy_magnetometer`].
///
/// It would be 1 if the noise were one of the angle. But it is one of the field, along two axes, and is 0.237 of the
/// Earth's horizontal field. That makes 1.069 for the angle between the two. The bias along the field, which the
/// prediction leaves out, takes it to 1.078. The mean of 60,000 headings in 100 flights has a deviation of 0.013, most
/// of it from those biases. The range is four of them to either side.
const NIS_NOISY_HEADING: Range<f64> = 1.026..1.130;

/// What one flight along the weave gives.
struct Run {
    /// That of all states but the magnetometer's bias, at the end.
    nees: f64,
    /// That of the magnetometer's bias, at the end.
    nees_of_mag_bias: f64,
    reports: Vec<MeasurementReport>,
}

/// One minute along the weave, with the filter that `filter` makes and the default gate.
fn weave<F: InsFilter<f64, 4, 19>>(
    seed: u64,
    errors: &SensorErrors,
    config: InsConfig,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
) -> Run {
    let mut flight = Flight::with_sensors(Weave::default(), errors, seed);
    let mut ins = ins_from(&flight.start(seed), filter, config);
    let mut reports = Vec::new();
    flight.fly(&mut ins, ONE_MINUTE, &mut |report| reports.push(report), |_| {});
    assert_eq!(
        ins.filter_time(),
        ONE_MINUTE,
        "seed {seed}: the filter is behind the truth"
    );
    let (state, covariance, truth) = (ins.state(), ins.covariance(), flight.state(ONE_MINUTE));
    let first = SMatrix::<f64, 16, 19>::identity();
    let mut last = SMatrix::<f64, 3, 19>::zeros();
    last.fixed_columns_mut::<3>(16).fill_with_identity();
    Run {
        nees: consistency::projected_nees(&first, &state, &covariance, &truth).unwrap(),
        nees_of_mag_bias: consistency::projected_nees(&last, &state, &covariance, &truth).unwrap(),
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

/// Checks that the mean of `nees`, one number for each of [`RUNS`] flights, is what chance allows for `states` states:
/// where it lies with a probability of 95 %, if the filter is consistent.
fn assert_is_chance(nees: impl Iterator<Item = f64>, states: u32) {
    let (low, high) = chi_squared_bounds(RUNS, states, 0.95).unwrap();
    let nees = mean(nees);
    assert!(
        (low..=high).contains(&nees),
        "NEES {nees} of {states} states, not in {low}..{high}"
    );
}

/// The reports of all `runs`, those on headings first.
fn reports(runs: &[Run]) -> (Vec<&MeasurementReport>, Vec<&MeasurementReport>) {
    let reports = runs.iter().flat_map(|run| &run.reports);
    reports.partition(|report| report.kind == MeasurementKind::MagHeading)
}

fn mean_nis(reports: &[&MeasurementReport]) -> f64 {
    mean(reports.iter().filter_map(|report| report.nis))
}

/// Checks that the errors of 100 flights are as large as the filter that `filter` makes says.
///
/// Only the bias of the magnetometer is known better than that. The filter averages 600 samples, each of which it takes
/// to be off by 5 uT, and arrives at 0.2 uT. In these flights they are only off by the noise of 0.5 uT. **If the 5 uT
/// are real and last, it is the other way round:** they don't average out, and the filter is far too sure. `InsConfig`
/// says so.
fn assert_consistent<F: InsFilter<f64, 4, 19>>(filter: fn(NavState19<f64>, &Matrix19) -> F) {
    let runs = every_seed(RUNS, |seed| weave(seed, &sensor_errors(), config(), filter));
    assert_is_chance(runs.iter().map(|run| run.nees), 16);
    let (_, high) = chi_squared_bounds(RUNS, 3, 0.95).unwrap();
    let nees = mean(runs.iter().map(|run| run.nees_of_mag_bias));
    assert!(nees <= high, "NEES of the magnetometer's bias {nees}, over {high}");

    let (headings, others) = reports(&runs);
    assert_eq!(share_rejected(&headings), 0.0);
    let rejected = share_rejected(&others);
    assert!(REJECTED.contains(&rejected), "{rejected} of the others were rejected");
    let heights: Vec<_> = others
        .into_iter()
        .filter(|report| report.kind == MeasurementKind::BaroHeight)
        .collect();
    let nis = mean_nis(&heights);
    assert!(NIS_HEIGHT.contains(&nis), "NIS of the heights: {nis}");
}

/// A magnetometer that is off by 5 uT from one sample to the next, and a filter that allows for nothing but this noise.
///
/// The filter weighs the samples as in all other flights, but here it is right about them. So these flights show an
/// error in how it uses the magnetometer, which the allowance hides in the others.
///
/// It is a little too sure of the bias of the magnetometer: with 400 flights, the mean normalised error squared is
/// 3.41, and chance allows 3.24.
fn noisy_magnetometer() -> (SensorErrors, InsConfig) {
    let errors = SensorErrors {
        mag: Some(MagErrors {
            noise: microteslas(5.0),
            ..mag_errors()
        }),
        ..sensor_errors()
    };
    let config = InsConfig {
        unmodeled_magnetic_field: microteslas(0.0),
        ..config()
    };
    (errors, config)
}

/// Checks that the filter that `filter` makes is right about all its states and about the headings, if it knows the
/// [`noisy_magnetometer`].
fn assert_consistent_with_a_noisy_magnetometer<F: InsFilter<f64, 4, 19>>(filter: fn(NavState19<f64>, &Matrix19) -> F) {
    let (errors, config) = noisy_magnetometer();
    let runs = every_seed(RUNS, |seed| weave(seed, &errors, config, filter));
    assert_is_chance(runs.iter().map(|run| run.nees), 16);
    assert_is_chance(runs.iter().map(|run| run.nees_of_mag_bias), 3);
    let nis = mean_nis(&reports(&runs).0);
    assert!(NIS_NOISY_HEADING.contains(&nis), "NIS of the headings: {nis}");
}

fn share_rejected(reports: &[&MeasurementReport]) -> f64 {
    mean(reports.iter().map(|report| match report.outcome {
        Outcome::Accepted => 0.0,
        Outcome::Rejected => 1.0,
        Outcome::Forced | Outcome::Unused => panic!("{report:?}"),
    }))
}

#[test]
fn the_uncertainty_is_right_with_an_ekf() {
    assert_consistent(ekf);
    assert_consistent_with_a_noisy_magnetometer(ekf);
}

/// The UKF never uses the Jacobians of the models, but only what they predict.
#[test]
fn the_uncertainty_is_right_with_a_ukf() {
    assert_consistent(ukf);
    assert_consistent_with_a_noisy_magnetometer(ukf);
}
