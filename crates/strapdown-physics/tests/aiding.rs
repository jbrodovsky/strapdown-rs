//! The barometer and the magnetometer in the filter, checked against the truth of simulated flights.
//!
//! Each of the two sensors is wrong by something that stays the same, and the filter has states for it: the bias of the
//! barometer, and that of the magnetometer along each axis of the vehicle.
//!
//! All flights have the same sensors and settings. The magnetometer has a noise of 0.5 uT, as real ones do, and the
//! filter allows for the 5 uT that `InsConfig::new` sets for everything else.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::ops::Range;
use std::thread;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::estimate::consistency::{self, chi_squared_bounds};
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::{Ekf, Ukf};
use strapdown::nalgebra::{SMatrix, UnitQuaternion, Vector3, Vector4};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity,
};
use strapdown::{
    AccelBiasWalk, Body, Estimator, Geodetic, GyroBiasWalk, Ins, InsConfig, InsFilter, InsNoise, LatitudeLongitude,
    MagneticField, MeasurementKind, MeasurementReport, Micros, NavState19, Ned, Outcome, RollPitchHeading, Rot,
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

/// The bias of the magnetometer on each axis, as a standard deviation: what a calibration leaves of the field on board.
/// Across the Earth's field it turns the heading by 2.7 degrees. The filter is told of it.
fn mag_bias() -> MagneticFluxDensity {
    microteslas(1.0)
}

/// The uncertainty of the starting state, from which its errors are drawn. Those of the extra states aren't here:
/// [`baro_errors`] and [`mag_bias`] have them.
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

/// The filter's settings: what was simulated, and the defaults for the rest.
fn config() -> InsConfig<4> {
    let SensorErrors { imu, gnss, .. } = sensor_errors();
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
            // Nothing changes the bias of the magnetometer in these flights.
            extra: [baro_walk, 0.0, 0.0, 0.0],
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
        Self {
            motion: PrescribedMotion::new(origin(), motion),
            sensors: SensorSuite::new(sensor_errors(), seed).unwrap(),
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
        let mut state =
            NavState19::new(truth.position, truth.velocity, truth.attitude).with_biases(accel_bias, gyro_bias);
        let mag_bias = self.sensors.mag_bias().unwrap();
        let [forward, right, down] = (*mag_bias.si()).into();
        state.extra = Vector4::new(height_bias(self.sensors.baro_bias().unwrap()), forward, right, down);
        state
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

/// The INS that begins at `start` with the filter that `filter` makes. It is told that the magnetometer has a bias with
/// the deviation `mag_bias` on each axis.
fn ins_from<F: InsFilter<f64, 4, 19>>(
    start: &StartState,
    mag_bias: MagneticFluxDensity,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
    config: InsConfig<4>,
) -> Ins<F, f64, 4, 19> {
    let mag_bias = mag_bias.get::<magnetic_flux_density::tesla>();
    let covariance = start
        .covariance([start_height_bias(), mag_bias, mag_bias, mag_bias])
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

/// The attitude after each IMU sample of a hover of ten minutes, for a filter that is told of `mag_bias`.
fn hover(
    seed: u64,
    disturbance: Vec3<Ned, MagneticField>,
    mag_bias: MagneticFluxDensity,
    config: InsConfig<4>,
) -> Vec<Attitude> {
    let mut flight = Flight::new(leaning(), seed);
    flight.disturbance = Disturbance {
        during: FIVE_MINUTES..Micros(u64::MAX),
        field: Rot::<Body, Ned>::from_roll_pitch_heading(leaning().attitude).inverse() * disturbance,
        ..Disturbance::none()
    };
    let mut ins = ins_from(&flight.start(seed), mag_bias, ekf, config);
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

/// Flies a weave of three minutes with the filter that `filter` makes. The disturbance comes after the first
/// minute, and from then on the position has to stay good.
fn assert_keeps_its_position<F: InsFilter<f64, 4, 19>>(
    seed: u64,
    disturbance: &Disturbance,
    filter: fn(NavState19<f64>, &Matrix19) -> F,
) {
    let mut flight = Flight::new(Weave::default(), seed);
    flight.disturbance = disturbance.clone();
    let mut ins = ins_from(&flight.start(seed), mag_bias(), filter, config());
    flight.fly(&mut ins, ONE_MINUTE, &mut |_| {}, |_| {});
    let to_ned = origin().ned_to_ecef().inverse();
    let motion = PrescribedMotion::new(origin(), Weave::default());
    let mut largest = [0.0_f64; 2];
    flight.fly(&mut ins, THREE_MINUTES, &mut |_| {}, |ins| {
        let solution = ins.solution();
        let error = to_ned * (solution.position - motion.truth(solution.time).position);
        largest[0] = largest[0].max(error.si().xy().norm());
        largest[1] = largest[1].max(error.si().z.abs());
    });
    let [ground, height] = largest;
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

/// Added along the right axis, 5 uT turn the heading that the magnetometer shows by 13 degrees. The gate lets that
/// pass, and most of what 20 uT do.
#[test]
fn a_field_on_board_costs_no_position() {
    for size in [2.5, 5.0, 10.0, 20.0] {
        let field = Vec3::forward_right_down::<magnetic_flux_density::microtesla>(0.0, size, 0.0);
        assert_costs_no_position(field, meters(0.0));
    }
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
    let mut ins = ins_from(&start, mag_bias(), filter, config());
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

/// What one flight along the weave gives.
struct Run {
    /// That of all states but the magnetometer's bias, at the end.
    nees: f64,
    /// That of the magnetometer's bias, at the end.
    nees_of_mag_bias: f64,
    reports: Vec<MeasurementReport>,
}

/// One minute along the weave, with the filter that `filter` makes and the default gate.
fn weave<F: InsFilter<f64, 4, 19>>(seed: u64, filter: fn(NavState19<f64>, &Matrix19) -> F) -> Run {
    let mut flight = Flight::new(Weave::default(), seed);
    let mut ins = ins_from(&flight.start(seed), mag_bias(), filter, config());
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

/// Checks that the errors of 100 flights are as large as the filter that `filter` makes says.
///
/// Only the bias of the magnetometer is known better than that. The filter averages 600 samples, each of which it takes
/// to be off by 5 uT, and arrives at 0.2 uT. In these flights they are only off by the noise of 0.5 uT.
fn assert_consistent<F: InsFilter<f64, 4, 19>>(filter: fn(NavState19<f64>, &Matrix19) -> F) {
    let runs = every_seed(RUNS, |seed| weave(seed, filter));
    // Where the mean of all runs lies with a probability of 95 %, if the filter is consistent.
    let (low, high) = chi_squared_bounds(RUNS, 16, 0.95).unwrap();
    let nees = mean(runs.iter().map(|run| run.nees));
    assert!((low..=high).contains(&nees), "NEES {nees}, not in {low}..{high}");
    let (_, high) = chi_squared_bounds(RUNS, 3, 0.95).unwrap();
    let nees = mean(runs.iter().map(|run| run.nees_of_mag_bias));
    assert!(nees <= high, "NEES of the magnetometer's bias {nees}, over {high}");

    let reports = runs.iter().flat_map(|run| &run.reports);
    let (headings, others): (Vec<_>, Vec<_>) = reports.partition(|report| report.kind == MeasurementKind::MagHeading);
    assert_eq!(share_rejected(&headings), 0.0);
    let rejected = share_rejected(&others);
    assert!(REJECTED.contains(&rejected), "{rejected} of the others were rejected");

    let heights = others
        .iter()
        .filter(|report| report.kind == MeasurementKind::BaroHeight);
    let nis = mean(heights.filter_map(|report| report.nis));
    assert!(NIS_HEIGHT.contains(&nis), "NIS of the heights: {nis}");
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
}

/// The UKF never uses the Jacobians of the models, but only what they predict.
#[test]
fn the_uncertainty_is_right_with_a_ukf() {
    assert_consistent(ukf);
}
