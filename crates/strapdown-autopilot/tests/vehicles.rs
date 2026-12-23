//! The settings of the x500 and of the Aerosonde, against the airframes of the simulator that they are for.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::uom::si::f64::{AngularVelocity, Velocity};
use strapdown::uom::si::{angular_velocity, velocity};
use strapdown_autopilot::{
    ControlFault, FixedWing, LevelFlight, Multirotor, MultirotorProperties, PathLaws, aerosonde, x500,
};
use strapdown_physics as physics;
use strapdown_physics::Airframe;

#[test]
fn the_x500_has_the_numbers_of_its_airframe() {
    let physics::Multirotor { mass, rotors } = physics::Multirotor::x500().unwrap();
    let of_the_airframe = MultirotorProperties {
        mass: mass.mass(),
        rotor_offset: rotors.offset,
        max_rotor_speed: rotors.max_speed,
        max_rotor_thrust: rotors.max_thrust,
        torque_per_thrust: rotors.torque_per_thrust,
        max_drag_per_airspeed: rotors.max_drag_per_airspeed,
    };
    assert_eq!(x500::properties(), of_the_airframe);
    assert_eq!(x500::inertia_kg_m2(), *mass.inertia_kg_m2());
}

#[test]
fn the_aerosonde_has_the_mass_and_the_inertia_of_its_airframe() {
    let airframe = physics::Aerosonde::new().unwrap();
    assert_eq!(aerosonde::properties().mass, airframe.mass().mass());
    assert_eq!(aerosonde::inertia_kg_m2(), *airframe.mass().inertia_kg_m2());
}

/// Four rotors at this speed carry 2 kg.
#[test]
fn the_x500_hovers_at_its_hover_speed() {
    let properties = x500::properties();
    let part = (x500::hover_speed() / properties.max_rotor_speed).value;
    let thrust = 4.0 * properties.max_rotor_thrust.value * part * part;
    let weight = properties.mass.value * 9.806_65;
    assert!((thrust / weight - 1.0).abs() < 1e-3, "{thrust} N for {weight} N");
}

#[test]
fn the_cruise_of_the_aerosonde_has_the_same_elevator_and_throttle_everywhere() {
    let LevelFlight { elevator, throttle, .. } = aerosonde::properties().cruise;
    let actuators = aerosonde::cruise_actuators();
    assert_eq!((actuators.elevator, actuators.throttle), (elevator, throttle));
}

#[test]
fn every_part_can_be_made() {
    Multirotor::new(&x500::properties(), &x500::response()).unwrap();
    x500::geometric().unwrap();
    x500::pid().unwrap();
    FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
    aerosonde::geometric().unwrap();
    aerosonde::pid().unwrap();
}

/// At twice the speed, the vehicle gets twice as far in the same time.
#[test]
fn the_path_laws_grow_with_the_speed() {
    let vehicles: [fn(Velocity) -> Result<PathLaws, ControlFault>; 2] = [x500::path_laws, aerosonde::path_laws];
    for path_laws in vehicles {
        let speed = Velocity::new::<velocity::meter_per_second>(10.0);
        let (slow, fast) = (path_laws(speed).unwrap(), path_laws(speed * 2.0).unwrap());
        let lengths = |laws: PathLaws| {
            [
                laws.line_of_sight.lookahead(),
                laws.integral_line_of_sight.lookahead(),
                laws.integral_line_of_sight.integral_gain(),
                1.0 / laws.vector_field.gain(),
                laws.pure_pursuit.lookahead(),
            ]
        };
        for (slow, fast) in lengths(slow).into_iter().zip(lengths(fast)) {
            assert!((fast / slow - 2.0).abs() < 1e-12, "{fast} m and {slow} m");
        }
        assert_eq!(slow.vector_field.approach_angle(), fast.vector_field.approach_angle());
        assert!(matches!(path_laws(speed * 0.0), Err(ControlFault::Guidance(_))));
    }
}

/// The path follower of the closed-loop tests lets an x500 turn at 1 rad/s at 5 m/s.
#[test]
fn the_x500_can_turn_faster_than_the_tests_ask_for() {
    let x500 = Multirotor::new(&x500::properties(), &x500::response()).unwrap();
    let most = x500.max_course_rate(Velocity::new::<velocity::meter_per_second>(5.0));
    assert!(most * 0.8 > AngularVelocity::new::<angular_velocity::radian_per_second>(1.0));
}
