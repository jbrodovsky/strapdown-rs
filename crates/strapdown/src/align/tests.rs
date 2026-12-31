//! The tests of the alignment.

mod noisy;

use std::string::ToString;
use std::vec::Vec;

use nalgebra::Vector3;
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};

use super::{
    Aligner, Alignment, AlignmentConfig, HeadingOrigin, HiddenMovement, Missing, PositionOrigin, RedundantAlignment,
    SensorProblem, StatedHeading, StatedPosition,
};
use crate::units::degree_per_hour;
use crate::{
    AccelBiasWalk, AccelNoise, AngularRate, BaroBiasWalk, BaroSample, BiasSigmas, Body, Covariance, FixVelocity,
    Geodetic, GnssFix, GyroBiasWalk, GyroNoise, HeadingFix, ImuId, ImuIncrement, ImuTrouble, InsConfig, InsNoise,
    LatitudeLongitude, LinearAcceleration, MagBiasWalk, MagSample, MagneticField, Micros, NavError, NavSolution, Ned,
    Position, PositionFix, RollPitchHeading, Rot, SensorEvent, SensorSample, SourceId, SpareImuSample, StartState,
    Vec3, WindWalk, earth_rate, gravity, standard_atmosphere,
};

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn place() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Geodetic::new(below, meters(100.0)).unwrap()
}

fn field(north: f64, east: f64, down: f64) -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(north, east, down)
}

/// The Earth's field at [`place`], about.
fn earth_field() -> Vec3<Ned, MagneticField> {
    field(21.0, 1.5, 43.0)
}

fn ins() -> InsConfig {
    InsConfig {
        magnetic_field: Some(earth_field()),
        gnss_lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        ..InsConfig::new(InsNoise {
            accel: AccelNoise::from_si(1e-2),
            gyro: GyroNoise::from_si(1e-3),
            accel_bias: AccelBiasWalk::from_si(1e-4),
            gyro_bias: GyroBiasWalk::from_si(1e-5),
            baro_bias: BaroBiasWalk::from_si(0.1),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: crate::BlockNoise::DEFAULT,
        })
    }
}

fn config() -> AlignmentConfig {
    let biases = BiasSigmas {
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro: meters(100.0),
        mag: microteslas(1.0),
    };
    AlignmentConfig::new(&ins().noise, biases)
}

fn event(measured_at: Micros, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at,
        available_at: measured_at,
        sample,
    }
}

/// The velocity of a fix, in m/s along north, east and down.
fn moving_at(north: f64, east: f64, down: f64) -> FixVelocity {
    FixVelocity::Full {
        velocity: place().ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(north, east, down),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1, 0.2]),
    }
}

/// Says of a sample whether its sensor works.
type Works = fn(&SensorSample) -> bool;

/// A vehicle at [`place`] whose sensors have no noise.
#[derive(Clone, Copy)]
struct Vehicle {
    attitude: RollPitchHeading,
    gyro_bias: Vec3<Body, AngularRate>,
    /// How much too high the barometer is.
    baro_bias: Length,
    baro_sigma: Pressure,
    /// The field that is there, which the alignment may not know of.
    field: Vec3<Ned, MagneticField>,
    /// What moves it.
    push: Vec3<Body, LinearAcceleration>,
    /// How far its fixes are from [`place`].
    offset: Vec3<Ned, Position>,
    fix_velocity: FixVelocity,
    /// Whether its fixes have a height.
    has_height: bool,
    /// Which sensors work.
    works: Works,
    time: Micros,
}

impl Vehicle {
    fn with_attitude(roll: f64, pitch: f64, heading: f64) -> Self {
        Self {
            attitude: RollPitchHeading {
                roll: degrees(roll),
                pitch: degrees(pitch),
                heading: degrees(heading),
            },
            gyro_bias: Vec3::forward_right_down::<angular_velocity::radian_per_second>(1e-3, -2e-3, 5e-4),
            baro_bias: meters(30.0),
            baro_sigma: Pressure::new::<pressure::pascal>(2.0),
            field: earth_field(),
            push: Vec3::zeros(),
            offset: Vec3::zeros(),
            fix_velocity: moving_at(0.0, 0.0, 0.0),
            has_height: true,
            works: |_| true,
            time: Micros(0),
        }
    }

    fn leaning() -> Self {
        Self::with_attitude(8.5, -3.0, 130.0)
    }

    fn to_ned(self) -> Rot<Body, Ned> {
        Rot::from_roll_pitch_heading(self.attitude)
    }

    /// What the IMU measures over the 10 ms until now.
    fn increment(&self) -> ImuIncrement {
        let to_body = (place().ned_to_ecef() * self.to_ned()).inverse();
        let interval = Micros(10_000);
        let force = self.push - to_body * gravity(&place().to_ecef());
        ImuIncrement {
            angle: (to_body * earth_rate() + self.gyro_bias) * interval.as_time(),
            velocity: force * interval.as_time(),
            interval,
        }
    }

    fn fix(&self) -> GnssFix {
        let attitude = place().ned_to_ecef() * self.to_ned();
        GnssFix {
            position: place().to_ecef() + place().ned_to_ecef() * self.offset + attitude * ins().gnss_lever_arm,
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5, 1.0, 3.0]),
            has_height: self.has_height,
            velocity: self.fix_velocity,
        }
    }

    fn baro(&self) -> BaroSample {
        BaroSample {
            pressure: standard_atmosphere(place().height() + self.baro_bias).unwrap().pressure,
            sigma: self.baro_sigma,
        }
    }

    fn mag(&self) -> MagSample {
        MagSample {
            field: self.to_ned().inverse() * self.field,
            sigma: microteslas(0.5),
        }
    }

    /// Lets the 10 ms until the next IMU sample pass.
    const fn go_on(&mut self) {
        self.time = Micros(self.time.0.saturating_add(10_000));
    }

    /// Lets `alignment` measure for `seconds`: the IMU at 100 Hz, and the others once a second.
    fn measure(&mut self, alignment: &mut Alignment, seconds: u32) {
        for sample in 1..=seconds.checked_mul(100).unwrap() {
            self.go_on();
            let handle = |sample| alignment.handle(&event(self.time, sample)).unwrap();
            [
                Some(SensorSample::Imu(self.increment())),
                sample.is_multiple_of(100).then(|| SensorSample::Gnss(self.fix())),
                sample.is_multiple_of(100).then(|| SensorSample::Baro(self.baro())),
                sample.is_multiple_of(100).then(|| SensorSample::Mag(self.mag())),
            ]
            .into_iter()
            .flatten()
            .filter(self.works)
            .for_each(handle);
        }
    }
}

fn alignment() -> Alignment {
    Alignment::new(ins(), config()).unwrap()
}

fn aligned(mut vehicle: Vehicle, config: AlignmentConfig) -> Result<StartState, Vec<Missing>> {
    let mut alignment = Alignment::new(ins(), config).unwrap();
    vehicle.measure(&mut alignment, 20);
    alignment
        .start(vehicle.time)
        .map_err(|missing| missing.reasons().collect())
}

/// What is missing now.
fn reasons(alignment: &Alignment, vehicle: &Vehicle) -> Vec<Missing> {
    let start = alignment.start(vehicle.time);
    start.map_or_else(|missing| missing.reasons().collect(), |_| Vec::new())
}

/// How far the attitude is off, in radians.
fn turned(start: &StartState, vehicle: &Vehicle) -> f64 {
    let truth = place().ned_to_ecef() * vehicle.to_ned();
    (truth.inverse() * start.attitude).raw().angle()
}

#[test]
fn it_finds_the_state_of_a_vehicle_at_rest() {
    for [roll, pitch, heading] in [
        [0.0, 0.0, 0.0],
        [8.5, 0.0, -110.0],
        [0.0, 15.0, 60.0],
        [-20.0, -30.0, 179.0],
        // On its tail, and on its back.
        [10.0, 89.0, 30.0],
        [180.0, 0.0, 90.0],
    ] {
        let vehicle = Vehicle::with_attitude(roll, pitch, heading);
        let start = aligned(vehicle, config()).unwrap();
        let pose = [roll, pitch, heading];
        assert_eq!(start.time, Micros(20_000_000));
        // Gravity isn't quite square to the ellipsoid.
        assert!(turned(&start, &vehicle) < 1e-5, "{pose:?}: {start:?}");
        let off = (start.position - place().to_ecef()).norm();
        assert!(off < meters(1e-5), "{pose:?}: {off:?}");
        assert_eq!(start.velocity, Vec3::zeros());
        let gyro = (start.biases.gyro - vehicle.gyro_bias).norm().value;
        assert!(gyro < 1e-9, "{pose:?}: {gyro} rad/s");
        let baro = (start.biases.baro - vehicle.baro_bias).abs();
        assert!(baro < meters(1e-3), "{pose:?}: {baro:?}");
        assert_eq!(start.biases.accel, Vec3::zeros());
        assert_eq!(start.biases.mag, Vec3::zeros());
    }
}

fn assert_near(found: f64, expected: f64) {
    assert!((found / expected - 1.0).abs() < 2e-3, "{found:e} is not {expected:e}");
}

/// Worked out by hand. The newest 10 s are averaged, in which each of the slow sensors measured 11 times.
#[test]
fn every_deviation_is_the_one_of_the_table() {
    let start = aligned(Vehicle::with_attitude(0.0, 0.0, 0.0), config()).unwrap();
    let sigmas = start.sigmas;
    // 1e-2 / sqrt(10) = 3.16e-3 of noise, and 1e-4 * sqrt(10 / 3) = 1.8e-4 of the walk, over 9.806 m/s^2.
    assert_near(sigmas.tilt.value, 0.030_17 / 9.806);
    // sqrt(1^2 + 5^2 + 0.5^2 / 11 + (3.08e-3 * 43)^2) uT over 21.05.
    assert_near(sigmas.heading.value, 5.103 / 21.053);
    assert_near(sigmas.position.value, 3.0);
    assert_near(sigmas.velocity.value, 0.1);
    // The noise and the walk.
    assert_near(sigmas.gyro_bias.value, (1e-6_f64 / 10.0 + 1e-10 * 10.0 / 3.0).sqrt());
    // 2 Pa are 0.168 m, and the walk is 0.1 * sqrt(10 / 3).
    assert_near(
        sigmas.baro_bias.value,
        (9.0 + 0.168_f64.powi(2) / 11.0 + 0.01 * 10.0 / 3.0).sqrt(),
    );
    assert_near(sigmas.accel_bias.value, 0.03);
    assert_near(sigmas.mag_bias.value, 1e-6);
}

/// The settings for an accelerometer with this bias in m/s^2, and a magnetometer with that one in microteslas.
fn with_biases(accel: f64, mag: f64) -> AlignmentConfig {
    let biases = BiasSigmas {
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(accel),
        mag: microteslas(mag),
        ..config().biases
    };
    AlignmentConfig::new(&ins().noise, biases)
}

/// With this bias of the accelerometer the tilt may be off by 0.051 radians, which move 2.19 uT of the field along
/// down into the one along the ground, and 1.07 uT the other way round.
#[test]
fn a_tilt_that_is_off_makes_the_field_uncertain_too() {
    let config = with_biases(0.5, 1.0);
    let nearby = |down| {
        let vehicle = Vehicle {
            field: earth_field() + field(0.0, 0.0, down),
            ..Vehicle::with_attitude(0.0, 0.0, 0.0)
        };
        aligned(vehicle, config)
    };
    let heading = nearby(0.0).unwrap().sigmas.heading;
    assert_near(heading.value, (1.0_f64 + 25.0 + 0.023 + 2.194 * 2.194).sqrt() / 21.053);
    // The square root of 9.21 times 1.012 and 1.074, squared and added.
    assert!(nearby(4.4).is_ok());
    assert!(nearby(4.6).is_err());
}

/// A heading that is off by 0.24 radians turns 1.25e-5 rad/s of the Earth's rate, more than the noise of this one.
#[test]
fn a_good_gyroscope_is_only_as_good_as_the_heading() {
    let mut ins = ins();
    ins.noise.gyro = GyroNoise::from_si(1e-6);
    ins.noise.gyro_bias = GyroBiasWalk::from_si(1e-8);
    let mut alignment = Alignment::new(ins, config()).unwrap();
    let mut vehicle = Vehicle::with_attitude(0.0, 0.0, 0.0);
    vehicle.measure(&mut alignment, 20);
    let sigma = alignment.start(vehicle.time).unwrap().sigmas.gyro_bias;
    assert_near(sigma.value, 5.103 / 21.053 * 5.156e-5);
}

/// The mean over 10 s is as old as their middle, and a bias has gone on since. Its walk over 10 s, times the root of
/// a third, is more than all else here.
#[test]
fn a_bias_that_walks_fast_is_less_certain() {
    let mut ins = ins();
    ins.noise.accel_bias = AccelBiasWalk::from_si(0.05);
    ins.noise.gyro_bias = GyroBiasWalk::from_si(0.01);
    ins.noise.baro_bias = BaroBiasWalk::from_si(5.0);
    let mut alignment = Alignment::new(ins, config()).unwrap();
    let mut vehicle = Vehicle::with_attitude(0.0, 0.0, 0.0);
    vehicle.measure(&mut alignment, 20);
    let sigmas = alignment.start(vehicle.time).unwrap().sigmas;
    let walked = (10.01_f64 / 3.0).sqrt();
    assert_near(sigmas.gyro_bias.value, 0.01 * walked);
    assert_near(sigmas.tilt.value, (0.05 * walked).hypot(0.030_17) / 9.806);
    // The fix is good to 3 m.
    assert_near(sigmas.baro_bias.value, (5.0 * walked).hypot(3.0));
}

#[test]
fn it_says_all_that_is_missing_at_every_stage() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
    vehicle.measure(&mut alignment, 1);
    // The vehicle isn't said to stand yet, so nothing else counts.
    assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
    vehicle.measure(&mut alignment, 2);
    let time = |stood| Missing::Time {
        stood: Micros(stood),
        after: None,
    };
    assert_eq!(reasons(&alignment, &vehicle), [time(1_010_000)]);
    vehicle.measure(&mut alignment, 8);
    assert_eq!(reasons(&alignment, &vehicle), [time(9_010_000)]);
    vehicle.measure(&mut alignment, 1);
    assert_eq!(reasons(&alignment, &vehicle), []);
}

#[test]
fn it_names_the_sensors_once_they_had_the_time_to_be_heard() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.works = |sample| matches!(sample, SensorSample::Imu(_));
    vehicle.measure(&mut alignment, 6);
    let time = |stood| Missing::Time {
        stood: Micros(stood),
        after: None,
    };
    assert_eq!(reasons(&alignment, &vehicle), [time(4_010_000)]);
    vehicle.measure(&mut alignment, 1);
    let everything = [
        time(5_010_000),
        Missing::Fixes(SensorProblem::Silent),
        Missing::MagSamples(SensorProblem::Silent),
        Missing::BaroSamples(SensorProblem::Silent),
    ];
    assert_eq!(reasons(&alignment, &vehicle), everything);
}

#[test]
fn a_vehicle_that_is_pushed_starts_over_and_says_so() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 20);
    assert!(alignment.start(vehicle.time).is_ok());
    vehicle.push = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, 0.0, 0.0);
    vehicle.measure(&mut alignment, 1);
    vehicle.push = Vec3::zeros();
    let [Missing::Moving(movement)] = reasons(&alignment, &vehicle)[..] else {
        panic!("{:?}", alignment.start(vehicle.time));
    };
    assert!(movement.accel_spread > config().limits.accel_spread);
    vehicle.measure(&mut alignment, 5);
    let time = Missing::Time {
        stood: Micros(3_010_000),
        after: None,
    };
    assert_eq!(reasons(&alignment, &vehicle), [time]);
    vehicle.measure(&mut alignment, 7);
    assert_eq!(reasons(&alignment, &vehicle), []);
}

/// Smooth, straight flight, which no IMU can tell from standing.
#[test]
fn a_fix_that_moves_starts_it_over() {
    let north = |speed| Velocity::new::<velocity::meter_per_second>(speed);
    let ground = |speed| FixVelocity::Ground {
        north: north(speed),
        east: north(0.0),
        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1]),
    };
    let rising = |speed: f64| moving_at(0.0, 0.0, -speed);
    let missing_after = |before, fix_velocity, seconds| {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, before);
        vehicle.fix_velocity = fix_velocity;
        vehicle.measure(&mut alignment, seconds);
        reasons(&alignment, &vehicle)
    };
    let moves = |missing: Vec<Missing>| matches!(missing[..], [Missing::HiddenMovement(HiddenMovement::Speed(_))]);
    // Of one fix, 5.5 deviations are beyond doubt. Down, the receiver is less certain.
    assert!(moves(missing_after(20, ground(0.6), 1)));
    assert!(moves(missing_after(20, rising(1.2), 1)));
    // Of ten, a third of that is enough.
    assert!(moves(missing_after(0, ground(0.18), 12)));
    assert!(moves(missing_after(0, rising(0.36), 12)));
    assert_eq!(missing_after(0, ground(0.17), 30), []);
    assert_eq!(missing_after(0, rising(0.34), 30), []);
}

/// Only the velocity of a fix without a height counts, and that as much as any other.
#[test]
fn a_fix_without_a_height_is_no_position_but_shows_a_movement() {
    let without_height = Vehicle {
        has_height: false,
        ..Vehicle::leaning()
    };
    let missing = aligned(without_height, config()).unwrap_err();
    assert_eq!(missing, [Missing::Fixes(SensorProblem::Silent)]);

    // One fix shows the first beyond doubt, and it takes ten for the second.
    for (north, seconds) in [(0.6, 1), (0.18, 12)] {
        let (mut alignment, mut vehicle) = (alignment(), without_height);
        if seconds == 1 {
            vehicle.measure(&mut alignment, 20);
        }
        vehicle.fix_velocity = moving_at(north, 0.0, 0.0);
        vehicle.measure(&mut alignment, seconds);
        let missing = reasons(&alignment, &vehicle);
        assert!(
            matches!(missing[..], [Missing::HiddenMovement(HiddenMovement::Speed(_))]),
            "{north}: {missing:?}"
        );
    }
}

#[test]
fn a_receiver_that_gives_no_velocity_is_enough() {
    let vehicle = Vehicle {
        fix_velocity: FixVelocity::None,
        ..Vehicle::leaning()
    };
    assert!(aligned(vehicle, config()).is_ok());
}

/// Lets `vehicle` measure until something is missing, for at most a minute, and changes it by `change` each second.
/// Returns what is missing, and when.
fn first_missing(
    alignment: &mut Alignment,
    vehicle: &mut Vehicle,
    change: impl Fn(&mut Vehicle),
) -> (Vec<Missing>, Micros) {
    for _ in 0..60 {
        change(vehicle);
        vehicle.measure(alignment, 1);
        let missing = reasons(alignment, vehicle);
        if !missing.is_empty() {
            return (missing, vehicle.time);
        }
    }
    (Vec::new(), vehicle.time)
}

/// The IMU finds none of these, since each step is within its noise. The clock has run for 11 days, which mustn't
/// matter to the walks of the biases.
#[test]
fn a_vehicle_that_moves_slowly_starts_over_and_says_so() {
    let creeps = |fix_velocity, change: fn(&mut Vehicle)| {
        let vehicle = Vehicle {
            fix_velocity,
            time: Micros(1_000_000_000_000),
            ..Vehicle::leaning()
        };
        let (mut alignment, mut vehicle) = (alignment(), vehicle);
        vehicle.measure(&mut alignment, 20);
        assert_eq!(reasons(&alignment, &vehicle), []);
        let began = vehicle.time;
        let (missing, at) = first_missing(&mut alignment, &mut vehicle, change);
        (missing, at.since(began).unwrap())
    };
    // 0.1 degrees per second. Means over 5 s differ by 0.2 degrees at most by chance.
    let (missing, after) = creeps(FixVelocity::None, |vehicle| vehicle.attitude.roll += degrees(0.1));
    assert!(
        matches!(missing[..], [Missing::HiddenMovement(HiddenMovement::Tilt(angle))] if angle > degrees(0.2) && angle < degrees(0.35)),
        "{missing:?}"
    );
    assert!(after <= Micros(6_000_000), "{after:?}");
    // One fix may be off by 1.5 m along north, and the differences of two by 12 at most by chance.
    let north = |vehicle: &mut Vehicle| {
        vehicle.offset = vehicle.offset + Vec3::north_east_down::<length::meter>(1.0, 0.0, 0.0);
    };
    let (missing, after) = creeps(FixVelocity::None, north);
    assert!(
        matches!(missing[..], [Missing::HiddenMovement(HiddenMovement::Distance(distance))] if distance > meters(11.7) && distance < meters(13.0)),
        "{missing:?}"
    );
    assert!(after <= Micros(16_000_000), "{after:?}");
    // The means of five samples of 0.5 uT differ by 0.32 uT along each axis, and by 1.75 at most by chance.
    let nearby = |vehicle: &mut Vehicle| vehicle.field = earth_field() + field(0.0, 4.0, 0.0);
    let (missing, after) = creeps(moving_at(0.0, 0.0, 0.0), nearby);
    assert!(
        matches!(missing[..], [Missing::HiddenMovement(HiddenMovement::FieldChange(change))] if change > microteslas(1.75)),
        "{missing:?}"
    );
    assert!(after <= Micros(4_000_000), "{after:?}");
}

/// Whoever asks now and then has to learn why there is no start.
#[test]
fn it_says_why_it_started_over_until_ten_seconds_are_over() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 20);
    let tilts = |vehicle: &mut Vehicle| vehicle.attitude.roll += degrees(0.1);
    let (missing, at) = first_missing(&mut alignment, &mut vehicle, tilts);
    let [Missing::HiddenMovement(tilt @ HiddenMovement::Tilt(_))] = missing[..] else {
        panic!("{missing:?}");
    };
    vehicle.measure(&mut alignment, 1);
    assert_eq!(reasons(&alignment, &vehicle), missing);
    // It is found to stand after two seconds.
    let rested = |now: Micros| now.since(Micros(at.0 + 1_980_000)).unwrap();
    for _ in 0..10 {
        vehicle.measure(&mut alignment, 1);
        let time = Missing::Time {
            stood: rested(vehicle.time),
            after: Some(tilt),
        };
        assert_eq!(reasons(&alignment, &vehicle), [time]);
    }
    vehicle.measure(&mut alignment, 1);
    assert_eq!(reasons(&alignment, &vehicle), []);
    // What comes next has other reasons.
    vehicle.works = |sample| !matches!(sample, SensorSample::Gnss(_));
    vehicle.measure(&mut alignment, 6);
    assert_eq!(reasons(&alignment, &vehicle), [Missing::Fixes(SensorProblem::Silent)]);
}

/// Whoever has sensors that warm up states a larger walk, so that they don't start it over.
#[test]
fn the_walk_of_a_bias_explains_a_change() {
    let changes = |ins| {
        let mut alignment = Alignment::new(ins, config()).unwrap();
        let mut vehicle = Vehicle::leaning();
        vehicle.measure(&mut alignment, 20);
        // As much as 0.5 degrees of tilt, and 2 uT.
        vehicle.push = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.0, 0.085, 0.0);
        vehicle.field = earth_field() + field(0.0, 2.0, 0.0);
        first_missing(&mut alignment, &mut vehicle, |_| {}).0
    };
    let mut warms_up = ins();
    assert!(matches!(
        changes(warms_up)[..],
        [Missing::HiddenMovement(HiddenMovement::Tilt(_))]
    ));
    warms_up.noise.accel_bias = AccelBiasWalk::from_si(0.01);
    assert!(matches!(
        changes(warms_up)[..],
        [Missing::HiddenMovement(HiddenMovement::FieldChange(_))]
    ));
    warms_up.noise.mag_bias = MagBiasWalk::from_si(1e-7);
    assert_eq!(changes(warms_up), []);
}

/// A receiver may take minutes to its first fix. What it says then is compared with that.
#[test]
fn a_sensor_that_begins_late_shows_a_movement_too() {
    let drifts = |vehicle: &mut Vehicle| {
        vehicle.offset = vehicle.offset + Vec3::north_east_down::<length::meter>(0.5, 0.0, 0.0);
    };
    let turns = |vehicle: &mut Vehicle| vehicle.attitude.heading += degrees(0.2);
    for (creeps, displaced) in [(drifts as fn(&mut Vehicle), true), (turns, false)] {
        let vehicle = Vehicle {
            fix_velocity: FixVelocity::None,
            works: |sample| matches!(sample, SensorSample::Imu(_)),
            ..Vehicle::leaning()
        };
        let (mut alignment, mut vehicle) = (alignment(), vehicle);
        vehicle.measure(&mut alignment, 60);
        vehicle.works = |_| true;
        vehicle.measure(&mut alignment, 12);
        let (missing, _) = first_missing(&mut alignment, &mut vehicle, creeps);
        let named = match missing[..] {
            [Missing::HiddenMovement(HiddenMovement::Distance(_))] => displaced,
            [Missing::HiddenMovement(HiddenMovement::FieldChange(_))] => !displaced,
            _ => false,
        };
        assert!(named, "{missing:?}");
    }
}

/// Nothing is said to have moved, so the alignment goes on. But what is long past doesn't count.
#[test]
fn the_newest_ten_seconds_count() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 60);
    vehicle.baro_bias = meters(-10.0);
    vehicle.measure(&mut alignment, 11);
    let bias = alignment.start(vehicle.time).unwrap().biases.baro;
    assert!((bias - vehicle.baro_bias).abs() < meters(1e-3), "{bias:?}");
}

#[test]
fn a_fix_that_is_far_off_holds_it_back_for_ten_seconds() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    for (before, long_enough) in [(5, false), (15, true)] {
        vehicle.measure(&mut alignment, before);
        vehicle.offset = Vec3::north_east_down::<length::meter>(0.0, -1_000.0, 0.0);
        vehicle.measure(&mut alignment, 1);
        vehicle.offset = Vec3::zeros();
        if long_enough {
            assert!(matches!(
                reasons(&alignment, &vehicle)[..],
                [Missing::Fixes(SensorProblem::Disagrees(_))]
            ));
        }
        vehicle.measure(&mut alignment, 9);
        let missing = reasons(&alignment, &vehicle);
        assert!(
            matches!(missing[..], [Missing::Fixes(SensorProblem::Disagrees(off))] if (off - meters(1_000.0)).abs() < meters(1.0)),
            "{missing:?}"
        );
        vehicle.measure(&mut alignment, 2);
        let start = alignment.start(vehicle.time).unwrap();
        let off = (start.position - place().to_ecef()).norm();
        assert!(off < meters(1e-5), "{off:?}");
    }
}

/// Smooth, straight flight again, but the receiver gives no velocity.
#[test]
fn fixes_that_are_far_apart_are_no_start() {
    let vehicle = Vehicle {
        fix_velocity: FixVelocity::None,
        ..Vehicle::leaning()
    };
    let (mut alignment, mut vehicle) = (alignment(), vehicle);
    for _ in 0..60 {
        vehicle.offset = vehicle.offset + Vec3::north_east_down::<length::meter>(20.0, 0.0, 0.0);
        vehicle.measure(&mut alignment, 1);
        assert!(!reasons(&alignment, &vehicle).is_empty(), "{:?}", vehicle.time);
    }
    assert!(matches!(
        reasons(&alignment, &vehicle)[..],
        [Missing::Fixes(SensorProblem::Disagrees(_))]
    ));
}

/// Whether it is the first sample or comes in the middle of a rest.
#[test]
fn a_pressure_that_is_far_off_gives_no_wrong_start() {
    for good_before in [false, true] {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        if good_before {
            vehicle.measure(&mut alignment, 20);
        } else {
            vehicle.works = |sample| !matches!(sample, SensorSample::Baro(_));
            vehicle.measure(&mut alignment, 20);
            vehicle.works = |_| true;
        }
        let truth = vehicle.baro_bias;
        vehicle.baro_bias = truth + meters(100.0);
        vehicle.measure(&mut alignment, 1);
        vehicle.baro_bias = truth;
        for second in 1..20 {
            if let Ok(start) = alignment.start(vehicle.time) {
                let off = (start.biases.baro - truth).abs();
                assert!(
                    off < meters(3.0),
                    "after {second} s: {off:?}, good before: {good_before}"
                );
            }
            vehicle.measure(&mut alignment, 1);
        }
        assert!(alignment.start(vehicle.time).is_ok());
    }
}

#[test]
fn a_pressure_that_has_no_height_is_left_out() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 20);
    let before = alignment.start(vehicle.time);
    assert!(before.is_ok());
    for pascals in [-1.0, 0.0, 5_000.0, 120_000.0] {
        let sample = BaroSample {
            pressure: Pressure::new::<pressure::pascal>(pascals),
            ..vehicle.baro()
        };
        let handled = alignment.handle(&event(vehicle.time, SensorSample::Baro(sample)));
        assert_eq!(handled, Ok(()));
        assert_eq!(alignment.start(vehicle.time), before, "{pascals} Pa");
    }
}

/// It holds the start back for as long as it is among the newest, but only if somebody needs the barometer.
#[test]
fn a_pressure_that_is_far_off_is_named() {
    for needs_barometer in [true, false] {
        let config = AlignmentConfig {
            needs_barometer,
            ..config()
        };
        let (mut alignment, mut vehicle) = (Alignment::new(ins(), config).unwrap(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        let truth = vehicle.baro_bias;
        vehicle.baro_bias = truth + meters(24.0);
        vehicle.measure(&mut alignment, 1);
        vehicle.baro_bias = truth;
        for _ in 0..11 {
            match (alignment.start(vehicle.time), needs_barometer) {
                (Err(missing), true) => assert!(
                    matches!(missing.reasons().collect::<Vec<_>>()[..],
                        [Missing::BaroSamples(SensorProblem::Disagrees(off))] if (off - meters(24.0)).abs() < meters(0.1)),
                    "{missing}"
                ),
                (Ok(start), false) => assert_eq!(start.sigmas.baro_bias, meters(100.0)),
                (start, _) => panic!("{start:?}"),
            }
            vehicle.measure(&mut alignment, 1);
        }
        assert!(alignment.start(vehicle.time).unwrap().sigmas.baro_bias < meters(4.0));
    }
}

/// One second of a storm, and then a door that lets the pressure of a room go. The start must not wait for that.
#[test]
fn a_pressure_that_changes_with_the_wind_and_with_doors_is_good() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 20);
    let calm = vehicle.baro_bias;
    // By 250 Pa for a second, and by 100 Pa for good.
    for (change, seconds) in [(21.0, 1), (0.0, 12), (-8.4, 12)] {
        vehicle.baro_bias = calm + meters(change);
        for _ in 0..seconds {
            vehicle.measure(&mut alignment, 1);
            assert_eq!(reasons(&alignment, &vehicle), [], "{change} m");
        }
    }
}

/// The same 24 m that a good barometer is held back for.
#[test]
fn a_noisy_barometer_may_vary_more() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    // 5 m.
    vehicle.baro_sigma = Pressure::new::<pressure::pascal>(60.0);
    vehicle.measure(&mut alignment, 20);
    vehicle.baro_bias += meters(24.0);
    vehicle.measure(&mut alignment, 1);
    assert_eq!(reasons(&alignment, &vehicle), []);
}

/// What is missing if a sensor has this problem.
type MissingFrom = fn(SensorProblem) -> Missing;

/// Which sensors work if one doesn't, and whose problem that is.
fn without_a_sensor() -> [(Works, MissingFrom); 3] {
    [
        (|sample| !matches!(sample, SensorSample::Gnss(_)), Missing::Fixes),
        (|sample| !matches!(sample, SensorSample::Baro(_)), Missing::BaroSamples),
        (|sample| !matches!(sample, SensorSample::Mag(_)), Missing::MagSamples),
    ]
}

/// Whether it begins late or was out for a while, its first measurement is no start.
#[test]
fn every_sensor_has_to_be_heard_for_five_seconds() {
    for (works, problem) in without_a_sensor() {
        for heard_before in [false, true] {
            let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
            if heard_before {
                vehicle.measure(&mut alignment, 20);
            }
            vehicle.works = works;
            vehicle.measure(&mut alignment, 30);
            assert_eq!(reasons(&alignment, &vehicle), [problem(SensorProblem::Silent)]);
            vehicle.works = |_| true;
            // It measures at the beginning of a second, and only the full ones after that count.
            for heard in [0, 0, 1_000_000, 2_000_000, 3_000_000, 4_000_000] {
                vehicle.measure(&mut alignment, 1);
                assert_eq!(
                    reasons(&alignment, &vehicle),
                    [problem(SensorProblem::HeardFor(Micros(heard)))]
                );
            }
            vehicle.measure(&mut alignment, 1);
            assert_eq!(reasons(&alignment, &vehicle), []);
        }
    }
}

/// Then it can't be told from one that isn't there.
#[test]
fn a_barometer_that_nobody_needs_has_to_be_heard_as_long() {
    let config = AlignmentConfig {
        needs_barometer: false,
        ..config()
    };
    let mut alignment = Alignment::new(ins(), config).unwrap();
    let mut vehicle = Vehicle::leaning();
    let [_, (without_barometer, _), _] = without_a_sensor();
    vehicle.works = without_barometer;
    vehicle.measure(&mut alignment, 20);
    vehicle.works = |_| true;
    vehicle.measure(&mut alignment, 3);
    assert_eq!(alignment.start(vehicle.time).unwrap().sigmas.baro_bias, meters(100.0));
    vehicle.measure(&mut alignment, 5);
    assert!(alignment.start(vehicle.time).unwrap().sigmas.baro_bias < meters(4.0));
}

#[test]
fn a_sensor_that_stops_is_named() {
    let after_it_stopped = |works, seconds| {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        vehicle.works = works;
        vehicle.measure(&mut alignment, seconds);
        reasons(&alignment, &vehicle)
    };
    // The newest measurement may be 5 s old.
    for (works, problem) in without_a_sensor() {
        assert_eq!(after_it_stopped(works, 4), []);
        assert_eq!(after_it_stopped(works, 6), [problem(SensorProblem::Silent)]);
    }
    let since = Micros(20_000_000);
    let without_imu = |sample: &SensorSample| !matches!(sample, SensorSample::Imu(_));
    assert_eq!(after_it_stopped(without_imu, 1), [Missing::ImuSilent { since }]);
}

#[test]
fn a_vehicle_without_a_barometer_aligns_if_nobody_needs_one() {
    let start = |needs_barometer| {
        let config = AlignmentConfig {
            needs_barometer,
            ..config()
        };
        let vehicle = Vehicle {
            works: |sample| !matches!(sample, SensorSample::Baro(_)),
            ..Vehicle::leaning()
        };
        aligned(vehicle, config)
    };
    let silent = Missing::BaroSamples(SensorProblem::Silent);
    assert_eq!(start(true), Err([silent].to_vec()));
    let start = start(false).unwrap();
    assert_eq!(start.biases.baro, meters(0.0));
    assert_eq!(start.sigmas.baro_bias, meters(100.0));
}

#[test]
fn there_is_no_heading_without_a_magnetometer_unless_it_is_stated() {
    let without_field = InsConfig {
        magnetic_field: None,
        ..ins()
    };
    let stated = StatedHeading {
        heading: degrees(131.0),
        sigma: degrees(4.0),
    };
    for (heading_from, expected) in [
        (HeadingOrigin::Magnetometer, Err([Missing::MagneticModel].to_vec())),
        (HeadingOrigin::Stated(stated), Ok(stated.sigma)),
    ] {
        let config = AlignmentConfig {
            heading_from,
            ..config()
        };
        let mut vehicle = Vehicle::leaning();
        let mut alignment = Alignment::new(without_field, config).unwrap();
        vehicle.measure(&mut alignment, 600);
        let start = alignment
            .start(vehicle.time)
            .map_err(|missing| missing.reasons().collect());
        assert_eq!(start.clone().map(|start| start.sigmas.heading), expected);
        if let Ok(start) = start {
            assert!((turned(&start, &vehicle) - 1.0_f64.to_radians()).abs() < 1e-5);
        }
    }
}

/// The settings of a vehicle whose gyroscope may be off by `bias` in degrees per hour and has hardly any noise.
fn with_gyroscope(bias: f64) -> (InsConfig, AlignmentConfig) {
    let mut ins = ins();
    ins.noise.gyro = GyroNoise::from_si(1e-9);
    ins.noise.gyro_bias = GyroBiasWalk::from_si(1e-12);
    let biases = BiasSigmas {
        gyro: AngularVelocity::new::<degree_per_hour>(bias),
        ..config().biases
    };
    // The vehicle stands as ever, whatever its gyroscope is like.
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::EarthRate,
        limits: config().limits,
        ..AlignmentConfig::new(&ins.noise, biases)
    };
    (ins, config)
}

/// A vehicle without a magnetometer, whose gyroscope is off by this much along north, east and down.
fn turning_with_the_earth(heading: f64, off: [f64; 3]) -> Vehicle {
    let vehicle = Vehicle {
        works: |sample| !matches!(sample, SensorSample::Mag(_)),
        ..Vehicle::with_attitude(8.5, -3.0, heading)
    };
    let [north, east, down] = off;
    let off = Vec3::<Ned, AngularRate>::north_east_down::<degree_per_hour>(north, east, down);
    Vehicle {
        gyro_bias: vehicle.to_ned().inverse() * off,
        ..vehicle
    }
}

fn aligned_by_the_earth(mut vehicle: Vehicle, bias: f64) -> Result<StartState, Vec<Missing>> {
    let (ins, config) = with_gyroscope(bias);
    let mut alignment = Alignment::new(ins, config).unwrap();
    vehicle.measure(&mut alignment, 20);
    let start = alignment.start(vehicle.time);
    start.map_err(|missing| missing.reasons().collect())
}

#[test]
fn a_good_gyroscope_finds_north() {
    for heading in [0.0, 60.0, 130.0, -110.0, 179.0] {
        let vehicle = turning_with_the_earth(heading, [0.0; 3]);
        let start = aligned_by_the_earth(vehicle, 0.1).unwrap();
        assert!(turned(&start, &vehicle) < 1e-4, "{heading}: {start:?}");
    }
}

/// Along the ground, 10.636 degrees per hour point north. A bias along east turns them, and stays hidden.
#[test]
fn a_bias_of_the_gyroscope_turns_north_and_the_deviations_say_so() {
    let start = aligned_by_the_earth(turning_with_the_earth(60.0, [0.0, 1.0, 0.0]), 1.0).unwrap();
    let heading = (place().ned_to_ecef().inverse() * start.attitude)
        .roll_pitch_heading()
        .heading;
    let off = (heading - degrees(60.0)).value.abs();
    assert!((off - (1.0_f64 / 10.636).atan()).abs() < 1e-4, "{off}");
    // The tilt is good to 3.2e-3, and the Earth turns as fast about the vertical as along the ground here.
    assert_near(start.sigmas.heading.value, (1.0_f64 / 10.636).hypot(3.17e-3));
    let bias = start.sigmas.gyro_bias.get::<degree_per_hour>();
    assert!((1.0..1.01).contains(&bias), "{bias}");
}

#[test]
fn a_coarse_gyroscope_shows_no_north_and_neither_does_one_that_turns() {
    let reason = |bias, off| {
        let missing = aligned_by_the_earth(turning_with_the_earth(60.0, off), bias).unwrap_err();
        let [reason] = missing.try_into().unwrap();
        reason
    };
    // 30 degrees are 5.57 degrees per hour of 10.636.
    assert!(aligned_by_the_earth(turning_with_the_earth(60.0, [0.0; 3]), 5.5).is_ok());
    let Missing::GyroTooCoarse { sigma } = reason(5.6, [0.0; 3]) else {
        panic!("it is too coarse");
    };
    assert_near(sigma.value, 5.6 / 10.636);
    // The square root of 9.21 is 3.03.
    for off in [[3.0, 0.0, 0.0], [0.0, 0.0, 3.0]] {
        assert!(aligned_by_the_earth(turning_with_the_earth(60.0, off), 1.0).is_ok());
    }
    for (off, expected) in [([3.1, 0.0, 0.0], [3.1, 0.0]), ([0.0, 0.0, -3.1], [0.0, -3.1])] {
        let Missing::NotTheEarthRate { horizontal, vertical } = reason(1.0, off) else {
            panic!("it turns");
        };
        for (found, expected) in [horizontal, vertical].into_iter().zip(expected) {
            assert!((found.get::<degree_per_hour>() - expected).abs() < 1e-2, "{found:?}");
        }
    }
}

/// All that lacks is the position, without which nobody knows how the Earth turns here.
#[test]
fn north_needs_the_latitude_and_says_only_that() {
    let vehicle = Vehicle {
        works: |sample| matches!(sample, SensorSample::Imu(_) | SensorSample::Baro(_)),
        ..turning_with_the_earth(60.0, [0.0; 3])
    };
    let missing = aligned_by_the_earth(vehicle, 0.1).unwrap_err();
    assert_eq!(missing, [Missing::Fixes(SensorProblem::Silent)]);
}

/// 1e-5 rad/s per root hertz leave 3.2e-6 rad/s after 10 s, and 1e-6 after 100, of 5.156e-5 along the ground.
#[test]
fn more_time_at_rest_makes_north_better() {
    let (mut ins, config) = with_gyroscope(0.0);
    ins.noise.gyro = GyroNoise::from_si(1e-5);
    let mut alignment = Alignment::new(ins, config).unwrap();
    let mut vehicle = turning_with_the_earth(60.0, [0.0; 3]);
    let mut sigma_after = |seconds| {
        vehicle.measure(&mut alignment, seconds);
        alignment.start(vehicle.time).unwrap().sigmas.heading.value
    };
    let tilt = 3.09e-3;
    // It takes 2 s until the vehicle is found to stand.
    assert_near(sigma_after(12), (1e-5 / 10.01_f64.sqrt() / 5.156e-5).hypot(tilt));
    assert_near(sigma_after(90), (1e-5 / 100.01_f64.sqrt() / 5.156e-5).hypot(tilt));
}

#[test]
fn a_stated_heading_beats_the_magnetometer() {
    let stated = StatedHeading {
        heading: degrees(10.0),
        sigma: degrees(4.0),
    };
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::Stated(stated),
        ..config()
    };
    let mut vehicle = Vehicle::leaning();
    let mut alignment = Alignment::new(ins(), config).unwrap();
    vehicle.measure(&mut alignment, 20);
    // Nobody asks it now, so it doesn't matter what comes near.
    vehicle.field = field(-60.0, 0.0, 0.0);
    let missing = first_missing(&mut alignment, &mut vehicle, |_| {}).0;
    assert_eq!(missing, []);
    let start = alignment.start(vehicle.time).unwrap();
    let heading = (place().ned_to_ecef().inverse() * start.attitude)
        .roll_pitch_heading()
        .heading;
    assert!((heading - stated.heading).abs() < degrees(1e-4), "{heading:?}");
}

/// What is missing, or the deviation of the heading, where `north` microteslas are along the ground.
fn heading_with(north: f64, config: AlignmentConfig) -> Result<Angle, Vec<Missing>> {
    let ins = InsConfig {
        magnetic_field: Some(field(north, 0.0, 58.0)),
        ..ins()
    };
    let mut vehicle = Vehicle {
        field: field(north, 0.0, 58.0),
        ..Vehicle::leaning()
    };
    let mut alignment = Alignment::new(ins, config).unwrap();
    vehicle.measure(&mut alignment, 15);
    let start = alignment.start(vehicle.time);
    start
        .map(|start| start.sigmas.heading)
        .map_err(|missing| missing.reasons().collect())
}

#[test]
fn there_is_no_heading_near_a_magnetic_pole() {
    // 5.1 uT over 9.6 and over 9.8 are 30.4 and 29.8 degrees, and 5 uT over 9.6 are 29.8.
    for north in [0.0, 1.0, 9.4] {
        let missing = heading_with(north, config()).unwrap_err();
        assert!(
            matches!(missing[..], [Missing::FieldTooWeak { .. }]),
            "{north}: {missing:?}"
        );
    }
    assert!(heading_with(9.8, config()).unwrap() < degrees(30.0));
    // The tilt alone may be off by 0.051 radians here, which turn 3 uT of the field along down.
    let missing = heading_with(10.5, with_biases(0.5, 1.0)).unwrap_err();
    assert!(matches!(missing[..], [Missing::FieldTooWeak { .. }]), "{missing:?}");
}

#[test]
fn a_magnetometer_that_may_be_far_off_shows_no_heading_and_that_is_the_reason() {
    // sqrt(5^2 + 10^2) uT over 21 are 30.5 degrees.
    let missing = heading_with(21.0, with_biases(0.03, 10.0)).unwrap_err();
    let [Missing::MagBiasTooLarge { sigma }] = missing[..] else {
        panic!("{missing:?}");
    };
    assert!((sigma - degrees(30.5)).abs() < degrees(0.05), "{sigma:?}");
    assert!(heading_with(21.0, with_biases(0.03, 9.7)).is_ok());
    // Here the field is weak too, but with a better magnetometer there would be a heading.
    let missing = heading_with(9.8, with_biases(0.03, 3.0)).unwrap_err();
    assert!(matches!(missing[..], [Missing::MagBiasTooLarge { .. }]), "{missing:?}");
}

#[test]
fn a_field_that_is_too_strong_or_too_weak_gives_no_heading() {
    let nearby = |north, east, down| {
        let vehicle = Vehicle {
            field: earth_field() + field(north, east, down),
            ..Vehicle::leaning()
        };
        aligned(vehicle, config()).map_err(|missing| match missing[..] {
            [Missing::Disturbed { horizontal, vertical }] => [horizontal, vertical]
                .map(|strength| (strength.get::<magnetic_flux_density::microtesla>() * 10.0).round() / 10.0),
            _ => panic!("{missing:?}"),
        })
    };
    // The limit is three deviations of 1 uT. The 5 uT that aren't modeled don't widen it.
    assert_eq!(nearby(0.0, 0.0, 3.2).unwrap_err(), [0.0, 3.2]);
    assert_eq!(nearby(0.0, 0.0, -3.2).unwrap_err(), [0.0, -3.2]);
    assert_eq!(nearby(3.2, 0.0, 0.0).unwrap_err(), [3.2, 0.0]);
    assert_eq!(nearby(-3.2, 0.0, 0.0).unwrap_err(), [-3.2, 0.0]);
    assert_eq!(nearby(2.5, 0.0, 2.5).unwrap_err(), [2.5, 2.5]);
    assert!(nearby(0.0, 0.0, 2.9).is_ok());
    // Across the Earth's field, 10 uT turn it by 25 degrees, and make it stronger by 2.9.
    assert!(nearby(0.0, 10.0, 0.0).is_ok());
    assert_eq!(nearby(0.0, 16.0, 0.0).unwrap_err(), [6.3, 0.0]);
}

/// The field that is left shows no direction, though its strength is within the limit of a bad magnetometer.
#[test]
fn a_field_that_is_cancelled_gives_no_heading() {
    let ins = InsConfig {
        magnetic_field: Some(field(14.0, 0.0, 50.0)),
        ..ins()
    };
    let mut config = config();
    config.biases.mag = microteslas(5.0);
    let missing = |north| {
        let mut vehicle = Vehicle {
            field: field(north, 0.0, 50.0),
            ..Vehicle::leaning()
        };
        let mut alignment = Alignment::new(ins, config).unwrap();
        vehicle.measure(&mut alignment, 15);
        alignment
            .start(vehicle.time)
            .map(|_| ())
            .map_err(|missing| missing.reasons().collect::<Vec<_>>())
    };
    assert_eq!(missing(2.1), Ok(()));
    assert!(matches!(missing(1.9).unwrap_err()[..], [Missing::Disturbed { .. }]));
}

#[test]
fn a_measurement_from_before_it_stood_is_left_out() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 2);
    let late = Vehicle {
        baro_bias: meters(500.0),
        ..vehicle
    };
    let sample = SensorSample::Baro(late.baro());
    alignment.handle(&event(Micros(1_900_000), sample)).unwrap();
    // The first start, for which everything still counts.
    vehicle.measure(&mut alignment, 10);
    let bias = alignment.start(vehicle.time).unwrap().biases.baro;
    assert!((bias - vehicle.baro_bias).abs() < meters(1e-3), "{bias:?}");
}

#[test]
fn it_starts_over_when_it_is_told_to_and_after_a_gap_in_the_imu_data() {
    const UNTIL: Micros = Micros(25_000_000);
    let gap = |alignment: &mut Alignment| {
        let gap = event(Micros(20_000_000), SensorSample::ImuGap { until: UNTIL });
        alignment.handle(&gap).unwrap();
    };
    for start_over in [gap, Alignment::start_over] {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        start_over(&mut alignment);
        assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
        vehicle.time = UNTIL;
        vehicle.measure(&mut alignment, 13);
        assert_eq!(alignment.start(vehicle.time).unwrap().time, Micros(38_000_000));
    }
}

/// The same as a gap, but nobody said that there is one. This also has times that go backwards.
#[test]
fn imu_data_that_do_not_follow_on_start_it_over_and_it_comes_back() {
    for jump in [25_000_000, 3_000_000] {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        let refused = event(Micros(jump), SensorSample::Imu(vehicle.increment()));
        let error = NavError::TimeMismatch {
            expected: Micros(20_010_000),
            found: Micros(jump),
        };
        assert_eq!(alignment.handle(&refused), Err(error));
        vehicle.time = Micros(jump);
        assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
        vehicle.measure(&mut alignment, 13);
        assert_eq!(alignment.start(vehicle.time).unwrap().time, Micros(jump + 13_000_000));
    }
}

#[test]
fn a_number_that_cannot_be_used_is_refused_and_does_no_harm() {
    let vehicle = Vehicle::leaning();
    let nan = Vector3::repeat(f64::NAN);
    let cases = [
        (
            SensorSample::Gnss(GnssFix {
                position: Vec3::from_si(nan),
                ..vehicle.fix()
            }),
            "gnss position",
        ),
        (
            SensorSample::Baro(BaroSample {
                pressure: Pressure::new::<pressure::pascal>(f64::NAN),
                ..vehicle.baro()
            }),
            "barometer pressure",
        ),
        (
            SensorSample::Mag(MagSample {
                field: Vec3::from_si(nan),
                ..vehicle.mag()
            }),
            "magnetometer field",
        ),
    ];
    let (mut alignment, mut vehicle) = (alignment(), vehicle);
    vehicle.measure(&mut alignment, 20);
    let before = alignment.start(vehicle.time);
    for (sample, what) in cases {
        let error = alignment.handle(&event(vehicle.time, sample)).unwrap_err();
        assert_eq!(error, NavError::NonFinite { what });
        assert_eq!(alignment.start(vehicle.time), before);
    }

    // Nobody knows what the vehicle did during an IMU sample that is lost.
    let lost = ImuIncrement {
        angle: Vec3::from_si(nan),
        ..vehicle.increment()
    };
    let lost = event(Micros(20_010_000), SensorSample::Imu(lost));
    assert_eq!(alignment.handle(&lost), Err(NavError::NonFinite { what: "imu" }));
    assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
    vehicle.time = Micros(20_010_000);
    vehicle.measure(&mut alignment, 13);
    assert!(alignment.start(vehicle.time).is_ok());
}

#[test]
fn a_setting_that_cannot_be_used_is_refused_by_name() {
    let refusal = |ins, config| Alignment::new(ins, config).map(|_| ()).unwrap_err();
    let unmodeled = InsConfig {
        unmodeled_magnetic_field: microteslas(-1.0),
        ..ins()
    };
    let what = "unmodeled magnetic field";
    assert_eq!(refusal(unmodeled, config()), NavError::Invalid { what });
    let bias = AlignmentConfig {
        biases: BiasSigmas {
            mag: microteslas(f64::NAN),
            ..config().biases
        },
        ..config()
    };
    let what = "magnetometer bias sigma";
    assert_eq!(refusal(ins(), bias), NavError::NonFinite { what });
    let stated = |heading, sigma| AlignmentConfig {
        heading_from: HeadingOrigin::Stated(StatedHeading { heading, sigma }),
        ..config()
    };
    let what = "stated heading";
    let error = refusal(ins(), stated(degrees(f64::NAN), degrees(1.0)));
    assert_eq!(error, NavError::NonFinite { what });
    let what = "stated heading sigma";
    let error = refusal(ins(), stated(degrees(1.0), degrees(-1.0)));
    assert_eq!(error, NavError::Invalid { what });
    let limits = AlignmentConfig {
        limits: crate::Movement {
            gyro_mean: AngularVelocity::new::<angular_velocity::radian_per_second>(-1.0),
            ..config().limits
        },
        ..config()
    };
    let what = "standstill gyroscope mean";
    assert_eq!(refusal(ins(), limits), NavError::Invalid { what });
}

const MOTION_CAPTURE: SourceId = SourceId(7);

/// What motion capture says of `vehicle`, whose markers aren't where the antenna is.
fn motion_capture(vehicle: &Vehicle, offset: Vec3<Ned, Position>) -> PositionFix {
    let lever_arm = Vec3::forward_right_down::<length::meter>(-0.2, 0.05, -0.1);
    PositionFix {
        source: MOTION_CAPTURE,
        position: place().to_ecef()
            + place().ned_to_ecef() * offset
            + place().ned_to_ecef() * vehicle.to_ned() * lever_arm,
        covariance: Covariance::from_standard_deviations::<length::meter>([0.02, 0.02, 0.03]),
        lever_arm,
        is_reference: false,
    }
}

/// Lets `alignment` measure for `seconds`, with motion capture that drifts to the north by `drift` in m/s.
fn measure_with_motion_capture(alignment: &mut Alignment, vehicle: &mut Vehicle, seconds: u32, drift: f64) {
    for second in 1..=seconds {
        vehicle.measure(alignment, 1);
        let offset = Vec3::north_east_down::<length::meter>(drift * f64::from(second), 0.0, 0.0);
        let sample = SensorSample::Position(motion_capture(vehicle, offset));
        alignment.handle(&event(vehicle.time, sample)).unwrap();
    }
}

fn with_motion_capture() -> Alignment {
    let config = AlignmentConfig {
        position_from: PositionOrigin::Other(MOTION_CAPTURE),
        ..config()
    };
    Alignment::new(ins(), config).unwrap()
}

#[test]
fn another_source_can_take_the_place_of_gnss() {
    // GNSS is far off, and says that the vehicle moves. Nobody asks it.
    let wrong = Vehicle {
        offset: Vec3::north_east_down::<length::meter>(500.0, 0.0, 0.0),
        fix_velocity: moving_at(5.0, 0.0, 0.0),
        ..Vehicle::leaning()
    };
    let without: Works = |sample| !matches!(sample, SensorSample::Gnss(_));
    for mut vehicle in [
        wrong,
        Vehicle {
            works: without,
            ..Vehicle::leaning()
        },
    ] {
        let mut alignment = with_motion_capture();
        measure_with_motion_capture(&mut alignment, &mut vehicle, 20, 0.0);
        let start = alignment.start(vehicle.time).unwrap();
        assert!((start.position - place().to_ecef()).si().norm() < 1e-3, "{start:?}");
        assert_near(start.sigmas.position.value, 0.03);
        assert!((start.biases.baro - meters(30.0)).value.abs() < 1e-3, "{start:?}");
    }
}

#[test]
fn a_source_that_nobody_named_is_not_asked() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.works = |sample| !matches!(sample, SensorSample::Gnss(_));
    measure_with_motion_capture(&mut alignment, &mut vehicle, 20, 0.0);
    assert_eq!(reasons(&alignment, &vehicle), [Missing::Fixes(SensorProblem::Silent)]);
}

/// The movement that the IMU didn't show, which is the first thing missing.
fn hidden_in(missing: &[Missing]) -> HiddenMovement {
    match missing.first() {
        Some(
            Missing::HiddenMovement(movement)
            | Missing::Time {
                after: Some(movement), ..
            },
        ) => *movement,
        _ => panic!("{missing:?}"),
    }
}

#[test]
fn another_source_that_moves_starts_it_over() {
    let (mut alignment, mut vehicle) = (with_motion_capture(), Vehicle::leaning());
    measure_with_motion_capture(&mut alignment, &mut vehicle, 40, 0.015);
    let found = reasons(&alignment, &vehicle);
    let (HiddenMovement::Distance(distance), 1) = (hidden_in(&found), found.len()) else {
        panic!("{found:?}");
    };
    assert!(distance < meters(0.4), "{distance:?}");
}

#[test]
fn a_change_of_the_source_only_forgets_the_fixes() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.offset = Vec3::north_east_down::<length::meter>(500.0, 0.0, 0.0);
    vehicle.measure(&mut alignment, 20);
    assert!(alignment.start(vehicle.time).is_ok());
    alignment.take_positions_from(PositionOrigin::Gnss);
    assert!(alignment.start(vehicle.time).is_ok(), "that was no change");

    alignment.take_positions_from(PositionOrigin::Other(MOTION_CAPTURE));
    let problem = SensorProblem::Silent;
    let source = MOTION_CAPTURE;
    assert_eq!(reasons(&alignment, &vehicle), [Missing::Positions { source, problem }]);
    let silent = alignment.start(vehicle.time).unwrap_err();
    assert_eq!(silent.to_string(), "nothing from position source 7 in the last 5 s");

    measure_with_motion_capture(&mut alignment, &mut vehicle, 7, 0.0);
    let start = alignment.start(vehicle.time).unwrap();
    assert!((start.position - place().to_ecef()).si().norm() < 1e-3, "{start:?}");
}

/// Lets `alignment` measure for `seconds`, with a heading once a second from motion capture, good to 1 degree.
fn measure_with_headings(alignment: &mut Alignment, vehicle: &mut Vehicle, seconds: u32) {
    for _ in 0..seconds {
        vehicle.measure(alignment, 1);
        let fix = heading_event(vehicle, vehicle.attitude.heading, degrees(1.0));
        alignment.handle(&fix).unwrap();
    }
}

fn heading_event(vehicle: &Vehicle, heading: Angle, sigma: Angle) -> SensorEvent {
    let source = MOTION_CAPTURE;
    event(
        vehicle.time,
        SensorSample::Heading(HeadingFix { source, heading, sigma }),
    )
}

fn with_outside_heading() -> Alignment {
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::Other(MOTION_CAPTURE),
        ..config()
    };
    let without_field = InsConfig {
        magnetic_field: None,
        ..ins()
    };
    Alignment::new(without_field, config).unwrap()
}

#[test]
fn another_source_can_give_the_heading() {
    // Around 180 degrees, the headings jump to -180.
    for heading in [130.0, 179.9, -179.9] {
        let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::with_attitude(8.5, -3.0, heading));
        // Nobody asks the magnetometer, so it doesn't matter what comes near.
        for (second, off) in (1..=20_u32).zip([-0.3, 0.3].into_iter().cycle()) {
            vehicle.field = field(f64::from(second), 0.0, 0.0);
            vehicle.measure(&mut alignment, 1);
            let measured = degrees((heading + off + 180.0).rem_euclid(360.0) - 180.0);
            alignment
                .handle(&heading_event(&vehicle, measured, degrees(1.0)))
                .unwrap();
        }
        let start = alignment.start(vehicle.time).unwrap();
        assert!(turned(&start, &vehicle) < 1e-3, "{start:?}");
        assert_near(start.sigmas.heading.value, 1.0_f64.to_radians());
    }
}

#[test]
fn a_heading_that_cannot_be_used_is_refused_and_does_no_harm() {
    let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::leaning());
    measure_with_headings(&mut alignment, &mut vehicle, 20);
    let before = alignment.start(vehicle.time);
    assert!(before.is_ok());
    let sigma_must_be = |what| NavError::Invalid { what };
    for (heading, sigma, error) in [
        (f64::NAN, 1.0, NavError::NonFinite { what: "heading fix" }),
        (f64::INFINITY, 1.0, NavError::NonFinite { what: "heading fix" }),
        (10.0, 0.0, sigma_must_be("heading fix sigma")),
        (10.0, -1.0, sigma_must_be("heading fix sigma")),
        (
            10.0,
            f64::NAN,
            NavError::NonFinite {
                what: "heading fix sigma",
            },
        ),
    ] {
        let refused = alignment.handle(&heading_event(&vehicle, degrees(heading), degrees(sigma)));
        assert_eq!(refused, Err(error));
        assert_eq!(alignment.start(vehicle.time), before);
    }
}

#[test]
fn a_heading_source_that_is_silent_or_unsure_holds_it_back() {
    let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::leaning());
    let source = MOTION_CAPTURE;
    vehicle.measure(&mut alignment, 20);
    let silent = Missing::Headings {
        source,
        problem: SensorProblem::Silent,
    };
    assert_eq!(reasons(&alignment, &vehicle), [silent]);
    assert_eq!(
        silent.to_string(),
        "no heading: nothing from heading source 7 in the last 5 s"
    );
    // Those of a source that nobody named don't help.
    let other = SensorSample::Heading(HeadingFix {
        source: SourceId(8),
        heading: vehicle.attitude.heading,
        sigma: degrees(1.0),
    });
    alignment.handle(&event(vehicle.time, other)).unwrap();
    assert_eq!(reasons(&alignment, &vehicle), [silent]);

    measure_with_headings(&mut alignment, &mut vehicle, 7);
    assert_eq!(reasons(&alignment, &vehicle), []);
    vehicle.measure(&mut alignment, 7);
    assert_eq!(reasons(&alignment, &vehicle), [silent]);

    for _ in 0..20 {
        vehicle.measure(&mut alignment, 1);
        let unsure = heading_event(&vehicle, vehicle.attitude.heading, degrees(31.0));
        alignment.handle(&unsure).unwrap();
    }
    let missing = alignment.start(vehicle.time).unwrap_err();
    assert!(matches!(
        missing.reasons().collect::<Vec<_>>()[..],
        [Missing::HeadingTooUncertain { .. }]
    ));
    assert_eq!(
        missing.to_string(),
        "no heading: heading source 7 says that it is uncertain by 31 deg"
    );
}

/// Whether the only thing that `alignment` lacks is that the headings disagree, and by how much then.
fn disagreement(alignment: &Alignment, vehicle: &Vehicle) -> Option<Angle> {
    match reasons(alignment, vehicle)[..] {
        [
            Missing::Headings {
                source: MOTION_CAPTURE,
                problem: SensorProblem::DisagreesOnHeading(angle),
            },
        ] => Some(angle),
        _ => None,
    }
}

#[test]
fn one_heading_that_is_far_off_holds_it_back() {
    for off in [10.0, -20.0, 90.0, 180.0] {
        let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::leaning());
        measure_with_headings(&mut alignment, &mut vehicle, 20);
        vehicle.measure(&mut alignment, 1);
        let wrong = vehicle.attitude.heading + degrees(off);
        alignment.handle(&heading_event(&vehicle, wrong, degrees(1.0))).unwrap();
        for _ in 0..10 {
            let angle = disagreement(&alignment, &vehicle).unwrap();
            assert!((angle - degrees(off).abs()).abs() < degrees(0.01), "{off}: {angle:?}");
            measure_with_headings(&mut alignment, &mut vehicle, 1);
        }
        measure_with_headings(&mut alignment, &mut vehicle, 1);
        let start = alignment.start(vehicle.time).unwrap();
        assert!(turned(&start, &vehicle) < 1e-4, "{start:?}");
    }
    let problem = SensorProblem::DisagreesOnHeading(degrees(20.4));
    let source = MOTION_CAPTURE;
    assert_eq!(
        Missing::Headings { source, problem }.to_string(),
        "no heading: heading source 7 disagrees with itself: for a moment it was 20 deg off the rest of the last 10 s"
    );
}

/// It comes while the vehicle has just come to stand, so it is among what later headings are compared with.
#[test]
fn an_early_heading_that_is_far_off_is_no_turn() {
    for off in [10.0, -20.0, 90.0, 180.0] {
        let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::leaning());
        measure_with_headings(&mut alignment, &mut vehicle, 5);
        vehicle.measure(&mut alignment, 1);
        let wrong = vehicle.attitude.heading + degrees(off);
        alignment.handle(&heading_event(&vehicle, wrong, degrees(1.0))).unwrap();
        let mut disagreed = 0;
        for _ in 0..30 {
            measure_with_headings(&mut alignment, &mut vehicle, 1);
            disagreed += u32::from(disagreement(&alignment, &vehicle).is_some());
            let missing = alignment.start(vehicle.time).err();
            let moved = missing.is_some_and(|missing| missing.to_string().contains("seem"));
            assert!(!moved, "{off}");
        }
        assert!((4..=10).contains(&disagreed), "{off}: {disagreed}");
        assert!(alignment.start(vehicle.time).is_ok(), "{off}");
    }
}

/// The mean of such headings has a direction, but it says nothing.
#[test]
fn headings_that_contradict_each_other_within_a_second_hold_it_back() {
    let halves = |a, b| [a, b, a, b, a, b, a, b, a, b];
    let mostly = [0.0, 0.0, 0.0, 0.0, 180.0, 0.0, 0.0, 0.0, 0.0, 180.0];
    let half_wrong = [halves(90.0, -90.0), halves(0.0, 180.0), halves(0.0, 179.0)];
    // Among headings that are as uncertain as 25 degrees, a few that are wrong aren't noticed.
    for (sigma, cases) in [(1.0, &[mostly][..]), (1.0, &half_wrong), (25.0, &half_wrong)] {
        for offs in cases {
            let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::leaning());
            for _ in 0..20 {
                vehicle.measure(&mut alignment, 1);
                for off in *offs {
                    let heading = vehicle.attitude.heading + degrees(off);
                    let fix = heading_event(&vehicle, heading, degrees(sigma));
                    alignment.handle(&fix).unwrap();
                }
            }
            let angle = disagreement(&alignment, &vehicle).unwrap_or_else(|| panic!("{offs:?} {sigma}"));
            assert!(angle > degrees(45.0) && angle < degrees(90.1), "{offs:?}: {angle:?}");
        }
    }
}

#[test]
fn a_slow_turn_that_another_source_sees_starts_it_over() {
    let (mut alignment, mut vehicle) = (with_outside_heading(), Vehicle::leaning());
    let turn = (1..=40).find_map(|second| {
        vehicle.measure(&mut alignment, 1);
        let heading = vehicle.attitude.heading + degrees(0.2 * f64::from(second));
        alignment
            .handle(&heading_event(&vehicle, heading, degrees(1.0)))
            .unwrap();
        match reasons(&alignment, &vehicle)[..] {
            [Missing::HiddenMovement(HiddenMovement::Turn(turn))] => Some(turn),
            _ => None,
        }
    });
    let turn = turn.unwrap();
    assert!(turn > degrees(3.0) && turn < degrees(4.0), "{turn:?}");
    assert_eq!(
        HiddenMovement::Turn(degrees(3.42)).to_string(),
        "its heading has turned by 3.4 deg since it came to stand"
    );
}

#[test]
fn a_change_of_where_the_heading_comes_from_only_forgets_the_headings() {
    let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
    vehicle.measure(&mut alignment, 20);
    assert_eq!(alignment.heading_from(), HeadingOrigin::Magnetometer);
    alignment.take_heading_from(HeadingOrigin::Magnetometer).unwrap();
    assert_eq!(reasons(&alignment, &vehicle), [], "that was no change");

    let stated = |heading| {
        HeadingOrigin::Stated(StatedHeading {
            heading,
            sigma: degrees(2.0),
        })
    };
    let what = "stated heading";
    let refused = alignment.take_heading_from(stated(degrees(f64::NAN)));
    assert_eq!(refused, Err(NavError::NonFinite { what }));
    assert_eq!(alignment.heading_from(), HeadingOrigin::Magnetometer);
    alignment.take_heading_from(stated(vehicle.attitude.heading)).unwrap();
    let start = alignment.start(vehicle.time).unwrap();
    assert_near(start.sigmas.heading.value, 2.0_f64.to_radians());

    let origin = HeadingOrigin::Other(MOTION_CAPTURE);
    alignment.take_heading_from(origin).unwrap();
    let problem = SensorProblem::Silent;
    let source = MOTION_CAPTURE;
    assert_eq!(reasons(&alignment, &vehicle), [Missing::Headings { source, problem }]);
    measure_with_headings(&mut alignment, &mut vehicle, 7);
    assert_eq!(reasons(&alignment, &vehicle), []);

    alignment.take_heading_from(HeadingOrigin::Magnetometer).unwrap();
    let forgotten = Missing::MagSamples(SensorProblem::Silent);
    assert_eq!(reasons(&alignment, &vehicle), [forgotten]);
}

#[test]
fn what_is_missing_prints_as_sentences() {
    let vehicle = Vehicle {
        field: earth_field() + field(0.0, 0.0, 20.0),
        ..Vehicle::leaning()
    };
    let (mut alignment, mut vehicle) = (alignment(), vehicle);
    let print = |alignment: &Alignment, now| alignment.start(now).unwrap_err().to_string();
    vehicle.measure(&mut alignment, 9);
    assert_eq!(
        print(&alignment, vehicle.time),
        "the vehicle has stood for only 7 s, and has to for 10 s; no heading: the magnetic field is +0.0 uT too strong along the ground \
         and +20.0 uT along down, so something nearby disturbs it, or the magnetometer needs a calibration"
    );
    let (mut alignment, mut vehicle) = (self::alignment(), Vehicle::leaning());
    vehicle.works = |sample| matches!(sample, SensorSample::Imu(_) | SensorSample::Baro(_));
    vehicle.measure(&mut alignment, 20);
    vehicle.works = |sample| !matches!(sample, SensorSample::Mag(_));
    vehicle.measure(&mut alignment, 3);
    vehicle.baro_bias += meters(150.0);
    vehicle.measure(&mut alignment, 1);
    assert_eq!(
        print(&alignment, vehicle.time),
        "GNSS has been heard for only 2 s, and has to be for 5 s, at least once every 5 s; no heading: nothing from \
         the magnetometer in the last 5 s; the barometer disagrees with itself: for a moment it was 150 m off the rest \
         of the last 10 s"
    );
    let time = Missing::Time {
        stood: Micros(3_990_000),
        after: Some(HiddenMovement::FieldChange(microteslas(1.52))),
    };
    assert_eq!(
        time.to_string(),
        "the vehicle has stood for only 3 s, and has to for 10 s, after it seemed to move: the magnetic field has \
         changed by 1.5 uT since it came to stand, so it turns, or something nearby has moved"
    );
}

// ---- Several IMUs ----

/// What the IMUs of one vehicle get wrong.
#[derive(Clone, Copy)]
struct ImuFault {
    gyro_bias: Vec3<Body, AngularRate>,
    /// In m/s^2, to the right.
    accel_bias: f64,
    /// Whether it sends anything after so many seconds.
    sends_after: fn(u64) -> bool,
}

/// An IMU with a gyroscope that is off by this many radians per second about the nose.
fn imu(gyro_bias: f64) -> ImuFault {
    ImuFault {
        gyro_bias: Vec3::forward_right_down::<angular_velocity::radian_per_second>(gyro_bias, 0.0, 0.0),
        accel_bias: 0.0,
        sends_after: |_| true,
    }
}

fn redundant<const SPARES: usize>() -> RedundantAlignment<SPARES> {
    let one = Alignment::new(ins(), config()).unwrap();
    RedundantAlignment::new(one.clone(), [(); SPARES].map(|()| one.clone()))
}

/// Lets a vehicle that leans stand for `seconds` more, with an IMU for each of `imus`.
fn stand(vehicle: &mut Vehicle, alignment: &mut impl Aligner, imus: &[ImuFault], seconds: u32) {
    for sample in 1..=seconds.checked_mul(100).unwrap() {
        vehicle.go_on();
        let now = vehicle.time;
        let mut handle = |sample| alignment.handle(&event(now, sample)).unwrap();
        for (number, fault) in (0_u8..).zip(imus) {
            let wrong = Vehicle {
                gyro_bias: fault.gyro_bias,
                push: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.0, fault.accel_bias, 0.0),
                ..*vehicle
            };
            if (fault.sends_after)(now.0 / 1_000_000) {
                let increment = wrong.increment();
                handle(match number {
                    0 => SensorSample::Imu(increment),
                    _ => SensorSample::SpareImu(SpareImuSample {
                        imu: ImuId(number),
                        increment,
                    }),
                });
            }
        }
        if sample % 100 == 0 {
            handle(SensorSample::Gnss(vehicle.fix()));
            handle(SensorSample::Baro(vehicle.baro()));
            handle(SensorSample::Mag(vehicle.mag()));
        }
    }
}

/// What keeps a vehicle with these IMUs from a start after 15 s.
fn obstacles<const SPARES: usize>(imus: &[ImuFault]) -> Vec<Missing> {
    let (mut vehicle, mut alignment) = (Vehicle::leaning(), redundant::<SPARES>());
    stand(&mut vehicle, &mut alignment, imus, 15);
    match alignment.start(vehicle.time) {
        Ok(_) => Vec::new(),
        Err(missing) => missing.reasons().collect(),
    }
}

#[test]
fn each_imu_gets_the_bias_of_its_own_gyroscope() {
    let (mut vehicle, mut alignment) = (Vehicle::leaning(), redundant::<2>());
    let biases = [1e-3, -2e-3, 3e-3];
    stand(&mut vehicle, &mut alignment, &biases.map(imu), 15);
    let start = alignment.start(vehicle.time).unwrap();
    assert_eq!(start.as_ref(), &start.first);
    let [second, third] = start.spares;
    for (start, bias) in [start.first, second, third].iter().zip(biases) {
        let wrong = (start.biases.gyro - imu(bias).gyro_bias).norm();
        assert!(
            wrong < start.sigmas.gyro_bias,
            "{:?} instead of {bias}",
            start.biases.gyro
        );
        assert_eq!(start.time, vehicle.time);
    }
    alignment.start_over();
    assert!(alignment.start(vehicle.time).is_err());
}

#[test]
fn an_imu_that_contradicts_the_others_holds_the_start_back() {
    let good = imu(1e-3);
    let silent = ImuFault {
        sends_after: |second| second < 8,
        ..good
    };
    let never_heard = ImuFault {
        sends_after: |_| false,
        ..good
    };
    // The gyroscope is off by 6 degrees per second, or the accelerometer by 0.5 m/s^2.
    let turning = imu(0.1);
    let leaning = ImuFault {
        accel_bias: 0.5,
        ..good
    };
    for (faulty, trouble) in [
        (silent, ImuTrouble::Silent),
        (never_heard, ImuTrouble::Silent),
        (turning, ImuTrouble::Disagrees),
        (leaning, ImuTrouble::Disagrees),
    ] {
        for number in 0..3_u8 {
            let mut imus = [good; 3];
            imus[usize::from(number)] = faulty;
            let expected = Missing::Imu {
                imu: ImuId(number),
                trouble,
            };
            assert_eq!(obstacles::<2>(&imus), [expected]);
        }
        // With two, a silent or a turning one shows, but not which of two forces is wrong.
        let expected = Missing::Imu { imu: ImuId(1), trouble };
        assert_eq!(obstacles::<1>(&[good, faulty]), [expected]);
    }
    assert_eq!(obstacles::<2>(&[good; 3]), []);
}

#[test]
fn what_all_imus_lack_is_said_as_for_one() {
    let silent = ImuFault {
        sends_after: |_| false,
        ..imu(0.0)
    };
    assert_eq!(obstacles::<2>(&[silent; 3]), [Missing::ImuData]);
    let turning = obstacles::<2>(&[imu(0.1); 3]);
    assert!(matches!(turning[..], [Missing::Moving(_)]), "{turning:?}");
}

#[test]
fn an_imu_without_an_alignment_is_refused() {
    let mut alignment = redundant::<1>();
    for number in [0, 2] {
        let sample = SpareImuSample {
            imu: ImuId(number),
            increment: Vehicle::leaning().increment(),
        };
        let refused = alignment.handle(&event(Micros(10_000), SensorSample::SpareImu(sample)));
        assert_eq!(refused, Err(NavError::Invalid { what: "imu number" }));
    }
}

#[test]
fn exact_horizontal_rate_does_not_hide_vertical_motion() {
    let earth = nalgebra::Vector3::new(7.29e-5, 0.0, 0.0);
    let turning = nalgebra::Vector3::new(earth.x, 0.0, 1e-4);
    assert!(matches!(
        super::heading_from_rate(turning, earth, 0.0, 0.0),
        Err(Missing::NotTheEarthRate { .. })
    ));
}

/// As in a building, or under water.
fn told_where_it_is(sigma: f64) -> PositionOrigin {
    PositionOrigin::Stated(StatedPosition {
        place: place(),
        sigma: meters(sigma),
    })
}

#[test]
fn a_vehicle_without_any_source_of_positions_starts_where_it_is_said_to_be() {
    let mut vehicle = Vehicle::leaning();
    vehicle.works = |sample| !matches!(sample, SensorSample::Gnss(_));
    let config = AlignmentConfig {
        position_from: told_where_it_is(0.5),
        ..config()
    };
    let mut alignment = Alignment::new(ins(), config).unwrap();
    vehicle.measure(&mut alignment, 13);
    let start = alignment.start(vehicle.time).unwrap();
    assert!((start.position - place().to_ecef()).si().norm() < 1e-6, "{start:?}");
    assert_near(start.sigmas.position.value, 0.5);
    assert!((start.biases.baro - meters(30.0)).value.abs() < 1e-3, "{start:?}");
}

#[test]
fn a_stated_place_has_to_have_a_deviation() {
    let config = AlignmentConfig {
        position_from: told_where_it_is(-1.0),
        ..config()
    };
    let error = Alignment::new(ins(), config).unwrap_err();
    assert!(error.to_string().contains("stated position sigma"), "{error}");
}

/// Nobody has said anew where it is, so the end of the run is all that is known.
#[test]
fn after_a_run_what_was_stated_goes_on_from_its_end() {
    let heading = StatedHeading {
        heading: degrees(10.0),
        sigma: degrees(2.0),
    };
    let config = AlignmentConfig {
        position_from: told_where_it_is(0.5),
        heading_from: HeadingOrigin::Stated(heading),
        ..config()
    };
    let mut alignment = Alignment::new(ins(), config).unwrap();
    let mut vehicle = Vehicle::leaning();
    let ended_at = place().to_ecef() + place().ned_to_ecef() * Vec3::north_east_down::<length::meter>(300.0, 0.0, 0.0);
    let mut end = NavSolution {
        time: Micros(0),
        position: ended_at,
        velocity: Vec3::zeros(),
        attitude: place().ned_to_ecef() * Rot::from_roll_pitch_heading(vehicle.attitude),
        accel_bias: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([3.0, 4.0, 2.0]),
        velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
        attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.5, 0.5, 6.0]),
    };
    alignment.start_over_after(&end);
    vehicle.measure(&mut alignment, 13);
    let start = alignment.start(vehicle.time).unwrap();
    assert!((start.position - ended_at).si().norm() < 1e-3, "{start:?}");
    assert_near(start.sigmas.position.value, 4.0);
    assert!((start.sigmas.heading - degrees(6.0)).value.abs() < 1e-9, "{start:?}");

    end.position_covariance = Covariance::from_standard_deviations::<length::meter>([f64::INFINITY; 3]);
    alignment.start_over_after(&end);
    vehicle.measure(&mut alignment, 13);
    let missing = alignment.start(vehicle.time).unwrap_err();
    assert_eq!(missing.reasons().collect::<Vec<_>>(), [Missing::RestartUncertainty]);
    alignment.take_positions_from(told_where_it_is(4.0));
    let start = alignment.start(vehicle.time).unwrap();
    assert!(start.covariance::<f64, 15>().is_ok());
}
