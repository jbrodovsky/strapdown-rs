//! Three GNSS receivers, an INS for each and their joint solution, beside a single INS with all three. One receiver drifts
//! off slowly.

#![cfg(test)]

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    AccelBiasWalk, BaroBiasWalk, Estimator, FederatedIns, FederationConfig, FixVelocity, Geodetic, GnssFix,
    GyroBiasWalk, HeardBy, Ins, InsConfig, InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, Micros,
    NavState15, Position, PositionFix, Sensor, SensorEvent, SensorSample, SensorSource, SourceId, StartBiases,
    StartSigmas, StartState, Vec3, VelocityFix, WindWalk,
};
use strapdown_physics::{GnssErrors, ImuErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

type Nav = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;
type Federation = FederatedIns<Nav, fn(Sensor) -> HeardBy, 3>;

const FAILS_AT: Micros = Micros(60_000_000);
const DURATION: Micros = Micros(180_000_000);
const RUNS: u64 = 8;

fn sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(1.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.1),
        tilt: Angle::new::<angle::degree>(0.5),
        heading: Angle::new::<angle::degree>(1.0),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_turn_on: sigmas().accel_bias,
        gyro_turn_on: sigmas().gyro_bias,
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    }
}

/// The sensors of a weave. Two with other seeds have other noise.
fn sensors(seed: u64) -> SimulatedSensors<Weave> {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let place = Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap();
    let motion = PrescribedMotion::new(place, Weave::default());
    let gnss = GnssErrors {
        sky: None,
        position_ned: [1.0; 3].map(Length::new::<length::meter>),
        velocity_ned: [0.1; 3].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(200_000),
        first_at: Micros(200_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    };
    SimulatedSensors::new(
        motion,
        imu_errors(),
        Micros(10_000),
        Some(gnss),
        DURATION,
        Seed::single(seed),
    )
    .unwrap()
}

/// One of `sharing` filters that go by the same IMU and start.
fn ins(truth: &NavState15<f64>, sharing: u8) -> Nav {
    let imu = imu_errors();
    let config = InsConfig {
        lasting_gnss_error: LastingGnssError::NONE,
        ..InsConfig::new(InsNoise {
            accel: imu.accel_noise,
            gyro: imu.gyro_noise,
            accel_bias: imu.accel_bias_walk,
            gyro_bias: imu.gyro_bias_walk,
            baro_bias: BaroBiasWalk::from_si(0.0),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: strapdown::BlockNoise::DEFAULT,
        })
    };
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: sigmas().shared_among(sharing),
    };
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap();
    Ins::new(filter, start.time, config.shared_among(sharing).unwrap()).unwrap()
}

fn heard_by(sensor: Sensor) -> HeardBy {
    match sensor {
        Sensor::Gnss => HeardBy::Local(0),
        Sensor::Position(source) | Sensor::Velocity(source) => HeardBy::Local(usize::from(source.0)),
        _ => HeardBy::Nobody,
    }
}

fn federation(truth: &NavState15<f64>, config: FederationConfig) -> Federation {
    let locals = [(); 3].map(|()| ins(truth, 3));
    FederatedIns::new(locals, heard_by as fn(Sensor) -> HeardBy, config).unwrap()
}

/// What a further receiver sends: a position and a velocity with a source of their own. `off` is an error along north,
/// east and down that it doesn't know of.
fn from_receiver(source: u8, fix: &GnssFix, off: Vec3<strapdown::Ned, Position>) -> [SensorSample; 2] {
    let source = SourceId(source);
    let place = Geodetic::from_ecef(&fix.position).unwrap();
    let FixVelocity::Full { velocity, covariance } = fix.velocity else {
        panic!("the receiver gives a whole velocity");
    };
    [
        SensorSample::Position(PositionFix {
            source,
            position: fix.position + place.ned_to_ecef() * off,
            covariance: fix.position_covariance,
            lever_arm: Vec3::zeros(),
            is_reference: true,
        }),
        SensorSample::Velocity(VelocityFix {
            source,
            velocity: place.ned_to_ecef().inverse() * velocity,
            covariance,
            lever_arm: Vec3::zeros(),
        }),
    ]
}

/// What an estimator showed on a flight.
#[derive(Clone, Copy, Debug, Default)]
struct Score {
    /// The largest error of the position after the failure, in metres.
    worst: f64,
    /// The mean normalised squared error of the position, velocity and attitude, before the failure, for each second.
    nees: f64,
    /// The mean square of the position error before the failure.
    square: f64,
}

impl Score {
    fn note(&mut self, estimator: &impl Estimator, truth: &NavState15<f64>, now: Micros) {
        let solution = estimator.solution();
        let to_ned = Geodetic::from_ecef(&truth.position).unwrap().ned_to_ecef().inverse();
        let position = to_ned * (solution.position - truth.position);
        if now > FAILS_AT {
            self.worst = self.worst.max(position.si().norm());
            return;
        }
        let velocity = to_ned * (solution.velocity - truth.velocity);
        let turn = solution.attitude.raw() * truth.attitude.raw().inverse();
        let turn: Vector3<f64> = to_ned.raw() * turn.scaled_axis();
        let mut error = SVector::<f64, 9>::zeros();
        error.fixed_rows_mut::<3>(0).copy_from(position.si());
        error.fixed_rows_mut::<3>(3).copy_from(velocity.si());
        error.fixed_rows_mut::<3>(6).copy_from(&turn);
        let information = estimator.joint_covariance().cholesky().unwrap();
        let seconds = FAILS_AT.as_seconds();
        self.nees += error.dot(&information.solve(&error)) / seconds;
        self.square += position.si().norm_squared() / seconds;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Flight {
    alone: Score,
    joined: Score,
    /// When the third receiver's INS was left out, in seconds.
    left_out_at: Option<f64>,
    /// Whether another one was at any time.
    false_alarm: bool,
    /// In how many seconds not all took part, or they were split.
    alarms: u32,
}

/// Flies with a third receiver whose position drifts to the north-east by `drift` along each, in m/s, from [`FAILS_AT`] on.
fn fly(seed: u64, drift: f64, config: FederationConfig) -> Flight {
    let mut receivers = [0, 1, 2].map(|receiver: u64| sensors(seed.saturating_mul(10).saturating_add(receiver)));
    let truth = receivers[0].truth();
    let (mut alone, mut joined) = (ins(&truth, 1), federation(&truth, config));
    let mut flight = Flight::default();
    let [first, others @ ..] = &mut receivers;
    while let Some(event) = first.next().unwrap() {
        let mut give = |sample| {
            let event = SensorEvent { sample, ..event };
            alone.handle(&event, &mut |_| {}).unwrap();
            joined.handle(&event, &mut |_| {}).unwrap();
        };
        give(event.sample);
        let failed_for = event.measured_at.since(FAILS_AT).map_or(0.0, Micros::as_seconds);
        for (source, other) in (1..).zip(others.iter_mut()) {
            let SensorSample::Gnss(fix) = other.next().unwrap().unwrap().sample else {
                continue;
            };
            let off = if source == 2 { drift * failed_for } else { 0.0 };
            let off = Vec3::north_east_down::<length::meter>(off, off, 0.0);
            from_receiver(source, &fix, off).into_iter().for_each(&mut give);
        }
        if !event.measured_at.0.is_multiple_of(1_000_000) || !matches!(event.sample, SensorSample::Imu(_)) {
            continue;
        }
        let (truth, now) = (first.truth(), event.measured_at);
        flight.alone.note(&alone, &truth, now);
        flight.joined.note(&joined, &truth, now);
        flight.false_alarm |= !joined.takes_part(0) || !joined.takes_part(1);
        let is_alarm = joined.is_split() || (0..3).any(|local| !joined.takes_part(local));
        flight.alarms = flight.alarms.saturating_add(u32::from(is_alarm));
        if !joined.takes_part(2) && flight.left_out_at.is_none() {
            flight.left_out_at = Some(now.as_seconds());
        }
    }
    flight
}

/// The mean of a number of these flights.
fn mean(flights: &[Flight], of: impl Fn(&Flight) -> f64) -> f64 {
    flights.iter().map(of).sum::<f64>() / flights.len() as f64
}

/// Flights with the default settings.
fn flights(drift: f64) -> Vec<Flight> {
    (1..=RUNS)
        .map(|seed| fly(seed, drift, FederationConfig::default()))
        .collect()
}

#[test]
fn three_filters_together_are_as_good_as_one_with_all_receivers_and_as_sure() {
    let flights = flights(0.0);
    let square = |score: fn(&Flight) -> Score| mean(&flights, |flight| score(flight).square);
    let ratio = square(|flight| flight.joined) / square(|flight| flight.alone);
    assert!((0.8..1.1).contains(&ratio), "{ratio}");
    // Of nine states.
    let nees = mean(&flights, |flight| flight.joined.nees);
    assert!((8.0..10.0).contains(&nees), "{nees}");
    assert!(
        flights
            .iter()
            .all(|flight| flight.left_out_at.is_none() && !flight.false_alarm)
    );
}

#[test]
fn a_receiver_that_drifts_off_slowly_is_left_out() {
    // 7 cm/s, far below the noise of its fixes.
    for flight in flights(0.05) {
        assert!(flight.left_out_at.is_some_and(|at| at < 100.0), "{flight:?}");
        assert!(flight.joined.worst < 1.0, "{flight:?}");
        // The single filter follows it by a third of its way.
        assert!(flight.alone.worst > 1.9, "{flight:?}");
    }
}

#[test]
fn there_are_no_more_false_alarms_than_configured() {
    let config = FederationConfig {
        false_alarm_rate: 0.05,
        probation: Micros(0),
        ..FederationConfig::default()
    };
    let alarms = (1..=RUNS).map(|seed| fly(seed, 0.0, config).alarms).sum::<u32>();
    let checks = RUNS as f64 * DURATION.as_seconds();
    let rate = f64::from(alarms) / checks;
    assert!(rate > 0.0 && rate < 0.06, "{rate}");
}
