use std::format;
use std::vec::Vec;

use nalgebra::Vector3;
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

use super::super::{Aligner, AlignmentConfig, HeadingOrigin, SelfAlignment};
use super::{MovingAlignment, MovingAlignmentConfig};
use crate::{
    AccelBiasWalk, AccelNoise, BaroBiasWalk, BiasSigmas, BlockNoise, Body, Covariance, Ecef, FixVelocity, Geodetic,
    GnssFix, GyroBiasWalk, GyroNoise, ImuIncrement, InsConfig, InsNoise, LatitudeLongitude, MagBiasWalk, Micros,
    Missing, NavError, Ned, Position, PositionFix, PositionOrigin, RollPitchHeading, Rot, SensorEvent, SensorProblem,
    SensorSample, SourceId, Vec3, VelocityFix, WindWalk, earth_rate, gravity,
};

const STEP: Micros = Micros(10_000);
const CAMERA: SourceId = SourceId(4);

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn seconds(number: u32) -> Micros {
    Micros(u64::from(number) * 1_000_000)
}

fn place() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Geodetic::new(below, Length::new::<length::meter>(100.0)).unwrap()
}

fn biases() -> BiasSigmas {
    BiasSigmas {
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro: Length::new::<length::meter>(100.0),
        mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
    }
}

fn ins() -> InsConfig {
    InsConfig::new(InsNoise {
        accel: AccelNoise::from_si(1e-2),
        gyro: GyroNoise::from_si(1e-3),
        accel_bias: AccelBiasWalk::from_si(1e-4),
        gyro_bias: GyroBiasWalk::from_si(1e-5),
        baro_bias: BaroBiasWalk::from_si(0.1),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::LIGHT_TURBULENCE,
        blocks: BlockNoise::DEFAULT,
    })
}

fn alignment() -> MovingAlignment {
    MovingAlignment::new(ins(), MovingAlignmentConfig::new(biases())).unwrap()
}

fn event(measured_at: Micros, sample: SensorSample) -> SensorEvent {
    SensorEvent {
        measured_at,
        available_at: measured_at,
        sample,
    }
}

/// How the vehicle leans and where it points. It keeps that all the time.
fn attitude() -> RollPitchHeading {
    RollPitchHeading {
        roll: degrees(10.0),
        pitch: degrees(-5.0),
        heading: degrees(130.0),
    }
}

/// The acceleration towards the north in m/s^2, from the third second on.
type Push = f64;

fn speed(time: Micros, push: Push) -> Vector3<f64> {
    Vector3::new(push * (time.as_seconds() - 3.0).max(0.0), 0.0, 0.0)
}

fn position(time: Micros, push: Push) -> Vec3<Ecef, Position> {
    let since = (time.as_seconds() - 3.0).max(0.0);
    let way = Vec3::<Ned, Position>::from_si(Vector3::new(push * since * since / 2.0, 0.0, 0.0));
    place().to_ecef() + place().ned_to_ecef() * way
}

/// What sensors without noise measure at [`place`]. It is so near that the Earth is flat, and a push is short enough for that.
fn imu(end: Micros, push: Push) -> SensorEvent {
    let to_ned = Rot::from_roll_pitch_heading(attitude());
    let to_ecef = place().ned_to_ecef() * to_ned;
    let start = Micros(end.0.saturating_sub(STEP.0));
    let gained = speed(end, push) - speed(start, push);
    // Along the ground, the Coriolis force of a moving vehicle.
    let turning = place().ned_to_ecef().inverse().raw() * earth_rate().si();
    let coriolis = turning.cross(&speed(end, push)) * 2.0;
    let pull = place().ned_to_ecef().inverse().raw() * gravity(&place().to_ecef()).si();
    let force = gained + (coriolis - pull) * STEP.as_seconds();
    event(
        end,
        SensorSample::Imu(ImuIncrement {
            angle: Vec3::from_si(to_ecef.inverse().raw() * (earth_rate().si() * STEP.as_seconds())),
            velocity: Vec3::from_si(to_ned.inverse().raw() * force),
            interval: STEP,
        }),
    )
}

fn fix(position: Vec3<Ecef, Position>, velocity: Vector3<f64>) -> GnssFix {
    GnssFix {
        position,
        position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5, 1.5, 3.0]),
        has_height: true,
        velocity: FixVelocity::Full {
            velocity: place().ned_to_ecef() * Vec3::from_si(velocity),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1, 0.2]),
        },
    }
}

/// All events of a run up to `end`, with a fix every second that `change` makes something else of. What makes `None` never comes.
fn events(end: Micros, push: Push, change: impl Fn(Micros, GnssFix) -> Option<SensorSample>) -> Vec<SensorEvent> {
    let mut events = Vec::new();
    for step in 1..=end.0 / STEP.0 {
        let time = Micros(step.saturating_mul(STEP.0));
        events.push(imu(time, push));
        if time.0.is_multiple_of(1_000_000)
            && let Some(sample) = change(time, fix(position(time, push), speed(time, push)))
        {
            events.push(event(time, sample));
        }
    }
    events
}

/// The same with every fix as it is.
fn all_events(end: Micros, push: Push) -> Vec<SensorEvent> {
    events(end, push, |_, fix| Some(SensorSample::Gnss(fix)))
}

fn hear(alignment: &mut impl Aligner, events: &[SensorEvent]) {
    for event in events {
        alignment.handle(event).unwrap();
    }
}

fn reasons(alignment: &MovingAlignment, now: Micros) -> Vec<Missing> {
    alignment.start(now).unwrap_err().reasons().collect()
}

/// What is missing after these.
fn missing_after(events: &[SensorEvent], now: Micros) -> Vec<Missing> {
    let mut alignment = alignment();
    hear(&mut alignment, events);
    reasons(&alignment, now)
}

/// Asserts that the start at `time` is the state of the vehicle.
fn assert_is_right(alignment: &impl Aligner, time: Micros, push: Push) {
    let start = *alignment
        .start(time)
        .map_err(|missing| format!("{missing}"))
        .unwrap()
        .as_ref();
    let to_ned = place().ned_to_ecef().inverse();
    let truth: Rot<Body, Ned> = Rot::from_roll_pitch_heading(attitude());
    let off = (to_ned * start.attitude).raw().angle_to(truth.raw()).to_degrees();
    assert!(off < 0.1, "{off} degrees");
    let velocity = (to_ned * start.velocity).si() - speed(time, push);
    assert!(velocity.norm() < 0.02, "{velocity:?}");
    assert!((start.position - position(time, push)).si().norm() < 1.0);
    assert_eq!(start.time, time);
    assert!(start.sigmas.heading < degrees(10.0));
}

#[test]
fn a_push_shows_the_whole_attitude() {
    let mut alignment = alignment();
    hear(&mut alignment, &all_events(seconds(10), 2.0));
    assert_is_right(&alignment, seconds(10), 2.0);
}

#[test]
fn without_a_push_the_heading_is_hidden() {
    let missing = missing_after(&all_events(seconds(20), 0.0), seconds(20));
    assert!(
        matches!(missing[..], [Missing::HeadingHidden { sigma }] if sigma > degrees(45.0)),
        "{missing:?}"
    );
}

/// A fix is used once the IMU data have reached it, and may come later than those.
#[test]
fn a_fix_may_be_late_but_not_too_late() {
    for (late, used) in [(20, true), (60, true), (100, false)] {
        let mut waiting = None;
        let mut alignment = alignment();
        for event in all_events(seconds(10), 2.0) {
            if matches!(event.sample, SensorSample::Gnss(_)) {
                waiting = Some((event, late));
                continue;
            }
            alignment.handle(&event).unwrap();
            waiting = match waiting {
                Some((fix, 1)) => {
                    alignment.handle(&fix).unwrap();
                    None
                }
                Some((fix, left)) => Some((fix, left - 1)),
                None => None,
            };
        }
        if used {
            assert_is_right(&alignment, seconds(10), 2.0);
        } else {
            assert_eq!(
                reasons(&alignment, seconds(10)),
                [Missing::Fixes(SensorProblem::Silent)]
            );
        }
    }
}

#[test]
fn it_says_what_is_wrong_with_the_fixes() {
    let end = seconds(10);
    assert_eq!(
        missing_after(&events(end, 2.0, |_, _| None), end),
        [Missing::Fixes(SensorProblem::Silent)]
    );
    let without_velocity = |_, fix| {
        Some(SensorSample::Gnss(GnssFix {
            velocity: FixVelocity::None,
            ..fix
        }))
    };
    assert_eq!(
        missing_after(&events(end, 2.0, without_velocity), end),
        [Missing::Velocities]
    );
    let without_height = |_, fix| {
        Some(SensorSample::Gnss(GnssFix {
            has_height: false,
            ..fix
        }))
    };
    assert_eq!(
        missing_after(&events(end, 2.0, without_height), end),
        [Missing::Fixes(SensorProblem::Silent)]
    );
    let begins_late = |time, fix| (time >= seconds(7)).then_some(SensorSample::Gnss(fix));
    assert_eq!(
        missing_after(&events(end, 2.0, begins_late), end),
        [Missing::Fixes(SensorProblem::HeardFor(seconds(3)))]
    );
}

#[test]
fn one_wrong_velocity_holds_the_start_back() {
    let wrong = |time, right: GnssFix| {
        let velocity = speed(time, 2.0) + Vector3::new(0.0, 3.0, 0.0);
        Some(SensorSample::Gnss(if time == seconds(8) {
            fix(right.position, velocity)
        } else {
            right
        }))
    };
    let missing = missing_after(&events(seconds(12), 2.0, wrong), seconds(12));
    let [Missing::Fixes(SensorProblem::DisagreesOnVelocity(off))] = missing[..] else {
        panic!("{missing:?}");
    };
    assert!((off.value - 3.0).abs() < 1.0, "{off:?}");
}

/// The speed over the ground is enough. Many receivers give no more.
#[test]
fn a_velocity_without_a_climb_is_enough() {
    let along_the_ground = |time, fix| {
        let speed = speed(time, 2.0);
        Some(SensorSample::Gnss(GnssFix {
            velocity: FixVelocity::Ground {
                north: Velocity::new::<velocity::meter_per_second>(speed.x),
                east: Velocity::new::<velocity::meter_per_second>(speed.y),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1]),
            },
            ..fix
        }))
    };
    let mut alignment = alignment();
    hear(&mut alignment, &events(seconds(10), 2.0, along_the_ground));
    assert_is_right(&alignment, seconds(10), 2.0);
}

#[test]
fn another_source_takes_the_place_of_gnss() {
    let mut alignment = alignment();
    alignment.take_positions_from(PositionOrigin::Other(CAMERA));
    for heard in all_events(seconds(10), 2.0) {
        alignment.handle(&heard).unwrap();
        let time = heard.measured_at;
        if matches!(heard.sample, SensorSample::Gnss(_)) {
            let place = PositionFix {
                source: CAMERA,
                position: position(time, 2.0),
                covariance: Covariance::from_standard_deviations::<length::meter>([0.1; 3]),
                lever_arm: Vec3::zeros(),
                is_reference: true,
            };
            let velocity = VelocityFix {
                source: CAMERA,
                velocity: Vec3::from_si(speed(time, 2.0)),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
                lever_arm: Vec3::zeros(),
            };
            alignment.handle(&event(time, SensorSample::Position(place))).unwrap();
            alignment
                .handle(&event(time, SensorSample::Velocity(velocity)))
                .unwrap();
        }
    }
    assert_is_right(&alignment, seconds(10), 2.0);
    // Without GNSS having been asked, it has to be heard anew.
    alignment.take_positions_from(PositionOrigin::Gnss);
    assert_eq!(
        reasons(&alignment, seconds(10)),
        [Missing::Fixes(SensorProblem::Silent)]
    );
}

#[test]
fn a_gap_in_the_imu_data_starts_it_over() {
    let mut alignment = alignment();
    assert_eq!(reasons(&alignment, Micros(0)), [Missing::ImuData]);
    let events = all_events(seconds(10), 2.0);
    hear(&mut alignment, &events);
    let silent = Missing::ImuSilent { since: seconds(10) };
    assert_eq!(reasons(&alignment, seconds(11)), [silent]);
    // The next sample ends a second too late.
    let late = imu(seconds(11), 2.0);
    assert!(matches!(alignment.handle(&late), Err(NavError::TimeMismatch { .. })));
    assert_eq!(
        reasons(&alignment, seconds(11)),
        [Missing::Fixes(SensorProblem::Silent)]
    );
}

#[test]
fn numbers_that_cannot_be_are_refused() {
    let good = MovingAlignmentConfig::new(biases());
    for limit in [0.0, -1.0, 10.1, f64::NAN] {
        let bad = MovingAlignmentConfig {
            heading_limit: degrees(limit),
            ..good
        };
        assert!(MovingAlignment::<8>::new(ins(), bad).is_err(), "{limit}");
    }
    let bad = MovingAlignmentConfig::new(BiasSigmas {
        baro: Length::new::<length::meter>(-1.0),
        ..biases()
    });
    assert!(MovingAlignment::<8>::new(ins(), bad).is_err());
}

/// Nothing shows its heading at rest, and then it moves.
#[test]
fn both_in_one_start_as_soon_as_the_vehicle_moves() {
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::EarthRate,
        needs_barometer: false,
        ..AlignmentConfig::new(&ins().noise, biases())
    };
    let mut both = SelfAlignment::<32>::new(ins(), config).unwrap();
    let events = all_events(seconds(33), 0.0);
    hear(&mut both, &events);
    let missing: Vec<_> = both.start(seconds(33)).unwrap_err().reasons().collect();
    assert!(matches!(missing[..], [Missing::GyroTooCoarse { .. }]), "{missing:?}");
    both.start_over();
    hear(&mut both, &all_events(seconds(4), 2.0));
    let missing: Vec<_> = both.start(seconds(4)).unwrap_err().reasons().collect();
    assert_eq!(missing, [Missing::Fixes(SensorProblem::HeardFor(seconds(3)))]);
    both.start_over();
    hear(&mut both, &all_events(seconds(10), 2.0));
    assert_is_right(&both, seconds(10), 2.0);
}

/// At rest, with a good gyroscope.
#[test]
fn both_in_one_start_at_rest_too() {
    let good = BiasSigmas {
        gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-7),
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(1e-3),
        ..biases()
    };
    let quiet = InsConfig::new(InsNoise {
        gyro: GyroNoise::from_si(1e-6),
        ..ins().noise
    });
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::EarthRate,
        needs_barometer: false,
        ..AlignmentConfig::new(&quiet.noise, good)
    };
    let mut both = SelfAlignment::<32>::new(quiet, config).unwrap();
    hear(&mut both, &all_events(seconds(20), 0.0));
    assert_is_right(&both, seconds(20), 0.0);
    assert_eq!(both.position_from(), PositionOrigin::Gnss);
    assert!(both.excess_noise().is_none());
}

#[test]
fn future_baro_does_not_change_start() {
    let mut alignment = alignment();
    let now = seconds(10);
    hear(&mut alignment, &all_events(now, 2.0));
    let before = alignment.start(now).unwrap();
    let sample = crate::BaroSample {
        pressure: crate::uom::si::f64::Pressure::new::<crate::uom::si::pressure::pascal>(90_000.0),
        sigma: crate::uom::si::f64::Pressure::new::<crate::uom::si::pressure::pascal>(1.0),
    };
    let baro_time = Micros(now.0 + 100_000);
    alignment.handle(&event(baro_time, SensorSample::Baro(sample))).unwrap();
    assert_eq!(before.biases.baro, alignment.start(baro_time).unwrap().biases.baro);
}
