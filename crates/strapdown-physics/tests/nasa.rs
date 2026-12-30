//! NASA's reference cases for simulators with six degrees of freedom: the atmospheric check cases 1 to 10 of
//! the NASA Engineering and Safety Center.
//!
//! In each case, a ball or a brick is dropped or thrown and moves for 30 s. The test compares it every second
//! with what NASA's simulator 04 computed: the height, the position, the velocity and the attitude. `NASA.md` has
//! the sources and the results.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

mod nasa_cases;

use nasa_cases::{
    Case, ball, brick, degrees_per_second, earths_turn, feet, feet_per_second, round_earth, round_earth_at_rest,
};
use strapdown::Vec3;
use strapdown::uom::si::angle;
use strapdown::uom::si::f64::Angle;
use strapdown_physics::{Earth, Wind};

/// What most cases have in common: a ball with drag is let go 30 000 ft above the place where the equator
/// crosses the prime meridian. It is level with its nose to the north, and doesn't turn relative to the stars.
/// The Earth is the real one, and there is no wind.
fn dropped_ball() -> Case {
    Case {
        body: ball(0.1),
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        height: feet(30_000.0),
        velocity: Vec3::zeros(),
        heading: Angle::new::<angle::degree>(0.0),
        rate: Vec3::zeros(),
    }
}

#[test]
fn case_01_a_ball_without_drag_falls() {
    let case = Case {
        body: ball(0.0),
        ..dropped_ball()
    };
    case.check(1);
}

#[test]
fn case_02_a_brick_tumbles() {
    let case = Case {
        body: brick(0.0),
        rate: degrees_per_second(10.0, 20.0, 30.0),
        ..dropped_ball()
    };
    case.check(2);
}

#[test]
fn case_03_the_air_stops_the_tumbling_of_a_brick() {
    let case = Case {
        body: brick(-1.0),
        rate: degrees_per_second(10.0, 20.0, 30.0),
        ..dropped_ball()
    };
    case.check(3);
}

#[test]
fn case_04_a_turning_ball_falls_on_a_round_earth_that_does_not_turn() {
    let case = Case {
        earth: round_earth_at_rest(),
        rate: degrees_per_second(10.0, 20.0, 30.0),
        ..dropped_ball()
    };
    case.check(4);
}

#[test]
fn case_05_a_turning_ball_falls_on_a_round_earth_that_turns() {
    let case = Case {
        earth: round_earth(),
        rate: degrees_per_second(10.0, 20.0, 30.0),
        ..dropped_ball()
    };
    case.check(5);
}

#[test]
fn case_06_a_ball_with_drag_falls() {
    dropped_ball().check(6);
}

#[test]
fn case_07_a_ball_falls_through_a_steady_west_wind() {
    let case = Case {
        wind: Wind::Steady(feet_per_second(0.0, 20.0, 0.0)),
        ..dropped_ball()
    };
    case.check(7);
}

#[test]
fn case_08_a_ball_falls_through_a_wind_that_changes_with_the_height() {
    let case = Case {
        wind: Wind::Shear {
            ground: feet_per_second(0.0, -20.0, 0.0),
            aloft: feet_per_second(0.0, 70.0, 0.0),
            height: feet(30_000.0),
        },
        ..dropped_ball()
    };
    case.check(8);
}

#[test]
fn case_09_a_ball_is_thrown_up_and_to_the_east() {
    let case = Case {
        height: feet(0.0),
        velocity: feet_per_second(0.0, 1_000.0, -1_000.0),
        heading: Angle::new::<angle::degree>(90.0),
        // It turns with the Earth, whose axis is to the left of a ball that heads east.
        rate: degrees_per_second(0.0, -earths_turn(), 0.0),
        ..dropped_ball()
    };
    case.check(9);
}

#[test]
fn case_10_a_ball_is_thrown_up_and_to_the_north() {
    let case = Case {
        height: feet(0.0),
        velocity: feet_per_second(1_000.0, 0.0, -1_000.0),
        // It turns with the Earth, whose axis is ahead of a ball that heads north.
        rate: degrees_per_second(earths_turn(), 0.0, 0.0),
        ..dropped_ball()
    };
    case.check(10);
}
