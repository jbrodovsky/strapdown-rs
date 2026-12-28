//! An aircraft that takes off and lands vertically: the [`Aerosonde`], with four rotors that lift it.
//!
//! In a hover, the four rotors carry it. Its propeller then speeds it up until the wing does. PX4 calls this kind a standard
//! VTOL, and others a quadplane.
//!
//! # Equations
//!
//! The wing, the tail, the surfaces and the propeller are those of the [Aerosonde](crate::fixed_wing), as long as the air
//! comes from ahead. Each rotor is the same propeller on the same motor, with its axis up. The air that it flies through is
//! that at its own place, so the rotors slow a body that rolls or pitches.
//!
//! In a hover, the air can come from anywhere. For that, three things differ from the Aerosonde:
//!
//! - Lift, drag and pitching torque follow the part of the airspeed in the plane of symmetry, and not the whole one. Wind
//!   straight from the side has no angle of attack, and so it has no lift either.
//! - The surfaces lose their effect where the wing stalls, and have none past that, nor in air from the side or from behind.
//! - Behind a stall the wing is a flat plate, as with the Aerosonde. That holds for all angles.
//!
//! The coefficients of the side are linear in the sideslip up to 90 degrees. Linear, they give a side force like that of a
//! plate of 0.72 m^2, which is more than a real one has. So in wind from the side, it needs more tilt than a real one.
//!
//! **A rotor doesn't notice that the aircraft sinks.** Air that comes from below, against its push, counts as still, because the
//! propeller has no measured numbers for that. So in a descent a rotor lifts as in a hover, while it loses lift in a climb. A real one
//! changes its lift there, and one that sinks into its own wash loses some and shakes. Don't judge from this how fast an aircraft can
//! come down.
//!
//! **Left out** are also the air that the rotors blow over the wing and the tail, the drag of the booms and of rotors that stand
//! still, and what the wind across a rotor does to it. The centre of mass stays where the Aerosonde has it, though the rotors on top would
//! lift it by 2 cm.
//!
//! # Where the numbers come from
//!
//! Those of the wing, the motors and the propellers are [the Aerosonde's](crate::fixed_wing#where-the-numbers-come-from),
//! from Beard and McLain, *Small Unmanned Aircraft: Theory and Practice*. **What the four rotors add is ours**: 750 g each
//! with the motor and its part of the boom, 75 cm ahead of the centre of mass or behind it, and 60 cm to the side. No real
//! aircraft was measured for it. It has 14 kg.
//!
//! The rotors have the order of the [`Multirotor`](crate::multirotor).
//!
//! # How it flies
//!
//! | At 100 m above sea level | |
//! |---|---|
//! | Rotors in a hover | throttle at 0.64 |
//! | All rotors at full throttle | lift 2.4 times the weight |
//!
//! It stands on four feet below its rotors.
//!
//! # Examples
//!
//! In a hover for a second, without control:
//!
//! ```
//! use strapdown::uom::si::f64::{Angle, Length};
//! use strapdown::uom::si::{angle, length, velocity};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, Rot, Vec3, earth_rate, gravity, standard_atmosphere};
//! use strapdown_physics::{
//!     BodyState, Earth, Environment, FixedWingActuators, FlightDynamics, QuadPlane, QuadPlaneActuators, Wind,
//! };
//!
//! let degrees = Angle::new::<angle::degree>;
//! let below = LatitudeLongitude { latitude: degrees(45.0), longitude: degrees(10.0) };
//! let height = Length::new::<length::meter>(100.0);
//! let place = Geodetic::new(below, height)?;
//! let attitude = place.ned_to_ecef() * Rot::level_north();
//! let start = BodyState {
//!     position: place.to_ecef(),
//!     velocity: Vec3::zeros(),
//!     attitude,
//!     rate: attitude.inverse() * earth_rate(),
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//!
//! let aircraft = QuadPlane::new()?;
//! let weight = aircraft.weight(&start.position);
//! let throttle = QuadPlane::rotor_throttle(weight / 4.0, standard_atmosphere(height)?.density);
//! let hover = QuadPlaneActuators { rotors: [throttle; 4], wing: FixedWingActuators::default() };
//!
//! let mut flight = FlightDynamics::new(aircraft, calm, start, QuadPlane::settled(&hover), Micros(0));
//! for _ in 0..1000 {
//!     flight.step(&hover, Micros(1_000))?;
//! }
//! assert!(flight.state().velocity.norm().get::<velocity::meter_per_second>() < 0.01);
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::{Matrix3, SVector, Vector3};
use strapdown::uom::si::f64::{Force, Length, Mass, MassDensity};
use strapdown::uom::si::{force, length, mass};
use strapdown::{Ecef, NavError, Position, Vec3, gravity};

use crate::fixed_wing::{self, Airflow, Propeller, WING_SPAN, stalled};
use crate::limits::command_within;
use crate::multirotor::PLACES;
use crate::{Aerosonde, Airframe, Conditions, ContactPoint, FixedWingActuators, Loads, MassProperties};

/// Of each rotor with its motor and its part of the boom, in kg.
const ROTOR_MASS: f64 = 0.75;
/// How far the rotors are ahead of the centre of mass or behind it, to the side of it, and above it, in m.
const ROTOR_PLACE: [f64; 3] = [0.75, 0.6, 0.1];
/// How far the feet are below the centre of mass, in m.
const FEET_BELOW: f64 = 0.3;

/// What the rotors and the wing of a [`QuadPlane`] are told to do.
///
/// All zero is a glide with all motors off. A number past a limit has the effect of the limit.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QuadPlaneActuators {
    /// How much of the battery's voltage the motor of each lifting rotor gets, from 0 to 1, in the order of the
    /// [`Multirotor`](crate::multirotor): front right, back left, front left, back right.
    pub rotors: [f64; 4],
    /// The surfaces, and the propeller that drives it forward.
    pub wing: FixedWingActuators,
}

/// An aircraft with a wing, a propeller and four rotors that lift it. The [module](self) has its equations, the source of
/// its numbers and an example.
///
/// While it sinks, its rotors lift as in a hover, however fast that is.
///
/// Eight numbers lag behind its [`QuadPlaneActuators`]: the throttles of the four rotors, and then the four of the
/// [`Aerosonde`]. [`settled`](Self::settled) gives them for a start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadPlane {
    mass: MassProperties,
}

impl QuadPlane {
    /// The Aerosonde with four rotors.
    ///
    /// # Errors
    ///
    /// None in practice: [`MassProperties::new`] checks the mass and the inertia, which are always the same here.
    pub fn new() -> Result<Self, NavError> {
        let mut inertia = Matrix3::from_diagonal(&fixed_wing::INERTIA.into());
        inertia.m13 = -fixed_wing::INERTIA_FORWARD_DOWN;
        inertia.m31 = -fixed_wing::INERTIA_FORWARD_DOWN;
        for place in rotor_places() {
            // Each is a point.
            inertia += (Matrix3::identity() * place.norm_squared() - place * place.transpose()) * ROTOR_MASS;
        }
        Ok(Self {
            mass: MassProperties::new(
                Mass::new::<mass::kilogram>(fixed_wing::MASS + 4.0 * ROTOR_MASS),
                inertia,
            )?,
        })
    }

    /// Its states after `actuators` have been held for a while. A demand past a limit ends at the limit, and one that isn't
    /// finite is a NaN.
    pub fn settled(actuators: &QuadPlaneActuators) -> SVector<f64, 8> {
        let [front_right, back_left, front_left, back_right] =
            actuators.rotors.map(|throttle| command_within(throttle, 0.0, 1.0));
        let [elevator, aileron, rudder, throttle] = Aerosonde::settled(&actuators.wing).into();
        SVector::from([
            front_right,
            back_left,
            front_left,
            back_right,
            elevator,
            aileron,
            rudder,
            throttle,
        ])
    }

    /// Its weight at a place on the Earth.
    pub fn weight(&self, position: &Vec3<Ecef, Position>) -> Force {
        self.mass.mass() * gravity(position).norm()
    }

    /// The throttle at which one rotor lifts with `thrust` in a hover, in air of this density, which has to be more than zero. More than
    /// 1 is more than it can.
    pub fn rotor_throttle(thrust: Force, density: MassDensity) -> f64 {
        Propeller::throttle_at_rest(thrust.get::<force::newton>(), density)
    }
}

/// Where the rotors are, forward, right and down from the centre of mass, in m.
fn rotor_places() -> impl Iterator<Item = Vector3<f64>> {
    let [front, side, above] = ROTOR_PLACE;
    PLACES
        .iter()
        .map(move |place| Vector3::new(place.front * front, place.right * side, -above))
}

/// The wing, the tail, the surfaces and the propeller.
fn loads_of_the_wing([elevator, aileron, rudder, throttle]: [f64; 4], conditions: &Conditions) -> Loads {
    let Conditions { body, air, .. } = conditions;
    let [roll_rate, pitch_rate, yaw_rate] = (*body.rate.si()).into();
    let density = air.air.density;
    let [forward, _, down] = (*air.velocity.si()).into();
    let along = Airflow::new(&Vec3::from_si(Vector3::new(forward, 0.0, down)), density);
    let across = Airflow::new(&air.velocity, density);
    // The dynamic pressure of the air from ahead, as a part of the whole.
    let from_ahead = libm::cos(across.sideslip);
    let attached = 1.0 - stalled(along.angle_of_attack);
    let sideways = attached * from_ahead * from_ahead;
    let propeller = Propeller::new(throttle, forward, density);
    along.sum(
        &along.longitudinal(pitch_rate, attached * elevator),
        &across.lateral_loads([roll_rate, yaw_rate], [sideways * aileron, sideways * rudder]),
        &propeller,
    )
}

impl Airframe<8> for QuadPlane {
    type Actuators = QuadPlaneActuators;

    fn mass(&self, _states: &SVector<f64, 8>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(
        &self,
        states: &SVector<f64, 8>,
        actuators: &QuadPlaneActuators,
        _conditions: &Conditions,
    ) -> SVector<f64, 8> {
        let [elevator, aileron, rudder, motor] = fixed_wing::TIME_CONSTANTS.into();
        let times = SVector::from([motor, motor, motor, motor, elevator, aileron, rudder, motor]);
        (Self::settled(actuators) - states).component_div(&times)
    }

    fn loads(&self, states: &SVector<f64, 8>, conditions: &Conditions) -> Loads {
        let states: [f64; 8] = (*states).into();
        let [rotors @ .., elevator, aileron, rudder, throttle] = states;
        let Loads { mut force, mut torque } = loads_of_the_wing([elevator, aileron, rudder, throttle], conditions);
        let (velocity, rate) = (conditions.air.velocity.si(), conditions.body.rate.si());
        for ((place, row), throttle) in rotor_places().zip(&PLACES).zip(rotors) {
            let climb = -(velocity + rate.cross(&place)).z;
            let rotor = Propeller::new(throttle, climb, conditions.air.air.density);
            let push = Vector3::new(0.0, 0.0, -rotor.thrust);
            force = force + Vec3::from_si(push);
            torque = torque + Vec3::from_si(place.cross(&push) + Vector3::z() * (row.turns * rotor.torque));
        }
        Loads { force, torque }
    }

    /// Four feet below the rotors, the tips of the wing, the nose and the tail.
    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        let load = self.mass.mass() / 4.0;
        let feet = rotor_places().map(|place| [place.x, place.y, FEET_BELOW]);
        let ends = [
            [0.0, -WING_SPAN / 2.0, -0.1],
            [0.0, WING_SPAN / 2.0, -0.1],
            [0.55, 0.0, 0.0],
            [-1.19, 0.0, -0.1],
        ];
        feet.chain(ends).map(move |[front, right, down]| {
            let place = Vec3::forward_right_down::<length::meter>(front, right, down);
            ContactPoint::new(place, load, Length::new::<length::millimeter>(5.0))
        })
    }
}

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::{SVector, UnitQuaternion, Vector3};
    use strapdown::uom::si::f64::{Angle, Force, Length};
    use strapdown::uom::si::{angle, force, length, velocity};
    use strapdown::{Rot, Vec3, standard_atmosphere};

    use super::{QuadPlane, QuadPlaneActuators};
    use crate::{Aerosonde, AirRelative, Airframe, BodyState, Conditions, FixedWingActuators, Loads};

    /// Moving through the air at sea level at this velocity, in m/s, and turning at this rate, in rad/s.
    fn conditions(velocity: Vector3<f64>, rate: Vector3<f64>) -> Conditions {
        Conditions {
            body: BodyState {
                position: Vec3::zeros(),
                velocity: Vec3::zeros(),
                attitude: Rot::from_raw(UnitQuaternion::identity()),
                rate: Vec3::from_si(rate),
            },
            air: AirRelative {
                velocity: Vec3::forward_right_down::<velocity::meter_per_second>(velocity.x, velocity.y, velocity.z),
                air: standard_atmosphere(Length::default()).unwrap(),
            },
            ground: None,
            water: None,
        }
    }

    fn loads(actuators: &QuadPlaneActuators, velocity: Vector3<f64>) -> Loads {
        let states = QuadPlane::settled(actuators);
        QuadPlane::new()
            .unwrap()
            .loads(&states, &conditions(velocity, Vector3::zeros()))
    }

    fn surfaces(number: f64) -> FixedWingActuators {
        let degrees = |number| Angle::new::<angle::degree>(number);
        FixedWingActuators {
            elevator: degrees(-number),
            aileron: degrees(number / 2.0),
            rudder: degrees(number / 3.0),
            throttle: 0.7,
        }
    }

    /// The largest number of a force in N and a torque in N m.
    fn largest(loads: &Loads) -> f64 {
        loads.force.si().amax().max(loads.torque.si().amax())
    }

    fn difference(one: &Loads, other: &Loads) -> f64 {
        largest(&Loads {
            force: one.force - other.force,
            torque: one.torque - other.torque,
        })
    }

    /// With the rotors off, it is the Aerosonde with a heavier body, whose stall hardly shows at 5 degrees.
    #[test]
    fn it_flies_on_its_wing_as_the_aerosonde_does() {
        let wing = surfaces(6.0);
        let velocity = Vector3::new(25.0, 0.0, 2.2);
        let found = loads(&QuadPlaneActuators { rotors: [0.0; 4], wing }, velocity);
        let expected = Aerosonde::new()
            .unwrap()
            .loads(&Aerosonde::settled(&wing), &conditions(velocity, Vector3::zeros()));
        assert!(difference(&found, &expected) < 1e-6, "{found:?} and not {expected:?}");
    }

    /// The front right one lifts the nose and rolls to the left. Its drag yaws to the right.
    #[test]
    fn each_rotor_is_where_the_multirotor_has_it() {
        let places = [
            ("front right", [-1.0, 1.0, 1.0]),
            ("back left", [1.0, -1.0, 1.0]),
            ("front left", [1.0, 1.0, -1.0]),
            ("back right", [-1.0, -1.0, -1.0]),
        ];
        for (motor, (place, signs)) in places.into_iter().enumerate() {
            let mut rotors = [0.0; 4];
            rotors[motor] = 0.5;
            let wing = FixedWingActuators::default();
            let found = loads(&QuadPlaneActuators { rotors, wing }, Vector3::zeros());
            let lift = -found.force.si().z;
            assert!(lift > 20.0, "{place}: {lift}");
            // On arms of 0.6 and 0.75 m.
            let expected = [signs[0] * 0.6 * lift, signs[1] * 0.75 * lift];
            let torque = found.torque.si();
            assert!((torque.x - expected[0]).abs() < 1e-9, "{place}: {torque}");
            assert!((torque.y - expected[1]).abs() < 1e-9, "{place}: {torque}");
            assert!(torque.z * signs[2] > 0.5, "{place}: {torque}");
        }
    }

    #[test]
    fn the_throttle_for_a_thrust_gives_that_thrust() {
        let density = standard_atmosphere(Length::new::<length::meter>(0.0)).unwrap().density;
        for newtons in [1.0, 34.0, 80.0] {
            let throttle = QuadPlane::rotor_throttle(Force::new::<force::newton>(newtons), density);
            assert!((0.0..1.0).contains(&throttle), "{throttle}");
            let hover = QuadPlaneActuators {
                rotors: [throttle; 4],
                wing: FixedWingActuators::default(),
            };
            let lift = -loads(&hover, Vector3::zeros()).force.si().z;
            assert!((lift - 4.0 * newtons).abs() < 1e-9, "{lift}");
        }
        assert!(QuadPlane::rotor_throttle(Force::new::<force::newton>(200.0), density) > 1.0);
    }

    /// There are no numbers for a propeller that is pushed backwards through the air, so the documentation has to say this.
    #[test]
    fn a_rotor_that_sinks_lifts_as_in_a_hover_and_one_that_climbs_lifts_less() {
        let rotors_alone = |down: f64| {
            let lift = |rotors| {
                let wing = FixedWingActuators::default();
                -loads(&QuadPlaneActuators { rotors, wing }, Vector3::new(0.0, 0.0, down))
                    .force
                    .si()
                    .z
            };
            lift([0.64; 4]) - lift([0.0; 4])
        };
        let hover = rotors_alone(0.0);
        assert!((hover - 137.1).abs() < 0.1, "{hover}");
        for down in [0.1, 5.0, 10.0] {
            assert!((rotors_alone(down) - hover).abs() < 1e-9, "{down} m/s");
        }
        assert!(rotors_alone(-10.0) < 0.85 * hover, "{}", rotors_alone(-10.0));
    }

    /// Air from every direction, at the speeds of a change from one kind of flight to the other. A small turn of the air may
    /// only change the forces a little.
    #[test]
    fn no_direction_of_the_air_makes_the_forces_jump() {
        let actuators = QuadPlaneActuators {
            rotors: [0.4; 4],
            wing: surfaces(20.0),
        };
        for speed in [0.5, 5.0, 12.0, 20.0] {
            // The dynamic pressure on the wing, in N, for the scale.
            let scale = 0.5 * 1.225 * speed * speed * 0.55;
            let turn = 0.001;
            for up in -90..=90 {
                for around in 0..360 {
                    let velocity = |up: f64, around: f64| {
                        let (side, ahead) = around.sin_cos();
                        Vector3::new(up.cos() * ahead, up.cos() * side, up.sin()) * speed
                    };
                    let (up, around) = (f64::from(up).to_radians(), f64::from(around).to_radians());
                    let here = loads(&actuators, velocity(up, around));
                    for (more_up, more_around) in [(turn, 0.0), (0.0, turn)] {
                        let there = loads(&actuators, velocity(up + more_up, around + more_around));
                        let change = difference(&here, &there);
                        assert!(
                            change < 40.0 * scale * turn + 0.1 * turn * speed * 40.0,
                            "{speed} {up} {around}: {change}"
                        );
                    }
                }
            }
        }
    }

    /// The air can't drive it: whatever it does without its motors, it loses energy.
    #[test]
    fn the_air_only_takes_energy() {
        let glide = QuadPlaneActuators::default();
        for up in -18..=18 {
            for around in 0..36 {
                let (up, around) = (f64::from(up * 5).to_radians(), f64::from(around * 10).to_radians());
                let velocity = Vector3::new(up.cos() * around.cos(), up.cos() * around.sin(), up.sin()) * 10.0;
                let power = loads(&glide, velocity).force.si().dot(&velocity);
                assert!(power < 0.0, "{up} {around}: {power}");
            }
        }
    }

    #[test]
    fn the_rotors_slow_a_body_that_rolls() {
        let states = QuadPlane::settled(&QuadPlaneActuators {
            rotors: [0.4; 4],
            wing: FixedWingActuators::default(),
        });
        let aircraft = QuadPlane::new().unwrap();
        for axis in [Vector3::x(), Vector3::y()] {
            let rolling = aircraft.loads(&states, &conditions(Vector3::new(0.0, 0.0, -2.0), axis));
            assert!(rolling.torque.si().dot(&axis) < -0.5, "{rolling:?}");
        }
    }

    #[test]
    fn throttles_and_surfaces_lag_and_have_limits() {
        let aircraft = QuadPlane::new().unwrap();
        let far = QuadPlaneActuators {
            rotors: [2.0, -1.0, 0.5, 1.0],
            wing: surfaces(90.0),
        };
        let rate = aircraft.state_rate(&SVector::zeros(), &far, &conditions(Vector3::zeros(), Vector3::zeros()));
        let throw = 30.0_f64.to_radians() / 0.02;
        let expected = SVector::from([10.0, 0.0, 5.0, 10.0, -throw, throw, throw, 7.0]);
        assert!((rate - expected).amax() < 1e-9, "{rate}");
    }
}
