//! From the types of `strapdown` and `strapdown-autopilot` to those of the line, and back.

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
use strapdown::{
    Covariance, Geodetic, HiddenMovement, LatitudeLongitude, Micros, Missing, Movement, NavError, NavSolution,
    RollPitchHeading, Rot, SensorProblem, Vec3,
};
use strapdown_autopilot::{ControlFault, Failsafe, Mode, Obstacle, Refusal};
use strapdown_msgs::message;

use crate::samples;

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// Every reason of an alignment.
fn all_missing() -> Vec<Missing> {
    let microteslas = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>;
    let turn = AngularVelocity::new::<angular_velocity::degree_per_second>;
    let push = Acceleration::new::<acceleration::meter_per_second_squared>;
    let movements = [
        HiddenMovement::Speed(Velocity::new::<velocity::meter_per_second>(1.23)),
        HiddenMovement::Tilt(degrees(4.56)),
        HiddenMovement::Distance(meters(78.9)),
        HiddenMovement::FieldChange(microteslas(-10.11)),
    ];
    let problems = [
        SensorProblem::Silent,
        SensorProblem::HeardFor(Micros(3_000_000)),
        SensorProblem::Disagrees(meters(40.4)),
    ];
    let time = |after| Missing::Time {
        stood: Micros(7_654_321),
        after,
    };
    let mut all = vec![
        Missing::ImuData,
        Missing::Moving(Movement {
            accel_spread: push(0.123),
            accel_offset: push(4.567),
            gyro_spread: turn(8.912),
            gyro_mean: turn(3.456),
        }),
        Missing::ImuSilent {
            since: Micros(12_345_678),
        },
        time(None),
        Missing::MagneticModel,
        Missing::FieldTooWeak { sigma: degrees(41.0) },
        Missing::MagBiasTooLarge { sigma: degrees(23.0) },
        Missing::Disturbed {
            horizontal: microteslas(3.25),
            vertical: microteslas(-2.72),
        },
    ];
    all.extend(movements.map(|movement| time(Some(movement))));
    all.extend(movements.map(Missing::HiddenMovement));
    all.extend(problems.map(Missing::Fixes));
    all.extend(problems.map(Missing::BaroSamples));
    all.extend(problems.map(Missing::MagSamples));
    all
}

#[test]
fn what_an_alignment_lacks_reads_the_same_on_the_other_side() {
    let all = all_missing();
    // Those of the samples are all that the line knows, and one of them is `Other`.
    assert_eq!(all.len() + 1, samples::all_missing().len());
    for missing in all {
        assert_eq!(message::Missing::from(missing).to_string(), missing.to_string());
    }
    let unknown = message::Missing::Other.to_string();
    assert_eq!(
        unknown,
        "something is missing that this version of the protocol has no word for"
    );
}

#[test]
fn requests_come_back_as_they_were() {
    for request in samples::REQUESTS {
        let there = strapdown_autopilot::Request::from(request);
        assert_eq!(format!("{there:?}"), format!("{request:?}"));
        assert_eq!(message::Request::from(there), request);
    }
}

#[test]
fn a_refusal_reads_the_same_on_the_other_side() {
    let modes = [
        Mode::TakeOff,
        Mode::Mission,
        Mode::Hold,
        Mode::Return,
        Mode::Land,
        Mode::Descend,
    ];
    let mut refusals = vec![
        Refusal::Disarmed,
        Refusal::Armed,
        Refusal::OnTheGround,
        Refusal::InTheAir,
        Refusal::Committed,
        Refusal::NothingHeld,
        Refusal::OutsideFence,
    ];
    refusals.extend(modes.map(Refusal::Already));
    for refusal in refusals {
        assert_eq!(message::Refusal::from(refusal).to_string(), refusal.to_string());
    }
}

#[test]
fn a_fence_reads_the_same_on_the_other_side() {
    let obstacle = Obstacle::CrossesFence { item: 3, fence: 2 };
    assert_eq!(message::Obstacle::from(obstacle).to_string(), obstacle.to_string());
    for failsafe in [Failsafe::OutsideFence { fence: 2 }, Failsafe::LosesHeight] {
        assert_eq!(message::Failsafe::from(failsafe).to_string(), failsafe.to_string());
    }
}

/// The text of a fault stays behind, and its kind is what is said instead.
#[test]
fn a_fault_goes_as_its_kind() {
    let refusal = message::Refusal::from(Refusal::Fault(ControlFault::Setting("mass isn't a positive number")));
    assert_eq!(refusal, message::Refusal::Fault(message::Fault::Setting));
    assert_eq!(refusal.to_string(), "the vehicle can't start: a setting can't work");
    let faults = [
        (ControlFault::Path("there is no leg to follow"), message::Fault::Path),
        (NavError::NearEarthCentre.into(), message::Fault::Navigation),
        (
            strapdown_autopilot::regulate::ControlError::NonFinite.into(),
            message::Fault::Control,
        ),
        (
            strapdown_autopilot::orientate::GuidanceError::NonFinite.into(),
            message::Fault::Guidance,
        ),
        (ControlFault::AirspeedMissing, message::Fault::AirspeedMissing),
        (ControlFault::AirspeedNotBelieved, message::Fault::AirspeedNotBelieved),
    ];
    for (fault, kind) in faults {
        assert_eq!(message::Fault::from(fault), kind);
    }
    assert_eq!(
        message::Obstacle::from(Obstacle::NoMission),
        message::Obstacle::NoMission
    );
}

#[test]
fn a_solution_is_along_north_east_and_down() {
    let place = Geodetic::new(
        LatitudeLongitude {
            latitude: degrees(40.0),
            longitude: degrees(-75.0),
        },
        meters(123.5),
    )
    .unwrap();
    let attitude = RollPitchHeading {
        roll: degrees(10.0),
        pitch: degrees(-20.0),
        heading: degrees(130.0),
    };
    let solution = NavSolution {
        time: Micros(42),
        position: place.to_ecef(),
        velocity: place.ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.5),
        attitude: place.ned_to_ecef() * Rot::from_roll_pitch_heading(attitude),
        accel_bias: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0, 2.0, 3.0]),
        velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.2, 0.3]),
        attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.4, 0.5, 6.0]),
    };
    let sent = message::Solution::try_from(&solution).unwrap();
    // 1e-9 degrees are 0.1 mm.
    assert!((sent.latitude_deg - 40.0).abs() < 1e-9);
    assert!((sent.longitude_deg + 75.0).abs() < 1e-9);
    let numbers = [
        [sent.height_m, sent.roll_deg, sent.pitch_deg],
        [sent.heading_deg, 0.0, 0.0],
        sent.velocity_ned_m_s,
        sent.position_sigma_ned_m,
        sent.velocity_sigma_ned_m_s,
        sent.attitude_sigma_ned_deg,
    ];
    let expected = [
        [123.5, 10.0, -20.0],
        [130.0, 0.0, 0.0],
        [3.0, -4.0, 0.5],
        [1.0, 2.0, 3.0],
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 6.0],
    ];
    for (number, expected) in numbers.iter().flatten().zip(expected.iter().flatten()) {
        assert!((number - expected).abs() < 2e-5_f32, "{numbers:?}");
    }
    assert_eq!(sent.time_us, 42);

    let nowhere = NavSolution {
        position: Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0),
        ..solution
    };
    let refused = message::Solution::try_from(&nowhere);
    assert_eq!(refused, Err(NavError::NonFinite { what: "position" }));
}
