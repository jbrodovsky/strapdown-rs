//! A multirotor with four rotors.
//!
//! Each rotor pushes the vehicle up, and that is all it does on purpose. The vehicle climbs with all four, tilts with
//! the two of one side, and turns with the drag of the two that turn the same way:
//!
//! | Motor | Where it is | Its rotor turns, seen from above | Its drag turns the vehicle |
//! |---|---|---|---|
//! | 0 | front right | counterclockwise | right |
//! | 1 | back left | counterclockwise | right |
//! | 2 | front left | clockwise | left |
//! | 3 | back right | clockwise | left |
//!
//! This is the order of PX4 for a quadrotor in an X.
//!
//! # Equations
//!
//! With the speed `w` of a rotor, its commanded speed `c`, and the velocity `v` of the vehicle through the air:
//!
//! ```text
//! w' = (c - w) / T              T is shorter upwards than downwards
//! thrust = k w^2                upwards along the body
//! torque = m k w^2              about the down axis, against the way the rotor turns
//! drag = -d w v                 only from the v across the rotor, not along its axis
//! ```
//!
//! Thrust and drag act at the rotor, which is above the centre of mass, so drag tilts the vehicle too. Left out are:
//!
//! - the drag of the body, and the density of the air,
//! - what the vehicle's own turning adds to the air at a rotor, so nothing slows a vehicle that spins,
//! - the torque that air across a rotor has on it (`rollingMomentCoefficient` in PX4's model),
//! - the gyroscopic torque of the turning rotors.
//!
//! # On the ground
//!
//! It stands on its four [`Feet`], and lies on its four rotors if it is on its back. Each foot and each rotor sinks in
//! by 5 mm when it carries a quarter of the weight. This is our choice: the softer the ground, the longer the steps can
//! be that the simulator takes.
//!
//! # Where the numbers come from
//!
//! [`Multirotor::x500`] has those of PX4's x500, out of the files `models/x500_base/model.sdf` (mass, inertia, places
//! of the rotors and the feet) and `models/x500/model.sdf` (motors) of
//! [PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models). Copyright (c) 2022, PX4 Autopilot for Drones,
//! under the BSD 3-Clause License. Only the numbers are from there.
//!
//! # Examples
//!
//! An x500 in the air, whose rotors just carry its weight:
//!
//! ```
//! use strapdown::nalgebra::SVector;
//! use strapdown::uom::si::f64::{Angle, Length};
//! use strapdown::uom::si::{acceleration, angle, angular_velocity, force, length, mass, velocity};
//! use strapdown::{Geodetic, LatitudeLongitude, Micros, Rot, Vec3, earth_rate, gravity};
//! use strapdown_physics::{BodyState, Earth, Environment, FlightDynamics, Multirotor, Wind};
//!
//! let place = Geodetic::new(
//!     LatitudeLongitude {
//!         latitude: Angle::new::<angle::degree>(45.0),
//!         longitude: Angle::new::<angle::degree>(10.0),
//!     },
//!     Length::new::<length::meter>(100.0),
//! )?;
//! let attitude = place.ned_to_ecef() * Rot::level_north();
//! let start = BodyState {
//!     position: place.to_ecef(),
//!     velocity: Vec3::zeros(),
//!     attitude,
//!     rate: attitude.inverse() * earth_rate(),
//! };
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//!
//! let x500 = Multirotor::x500()?;
//! let weight = x500.mass.mass() * gravity(&start.position).norm();
//! let hover = x500.rotors.max_speed * (weight / (x500.rotors.max_thrust * 4.0)).value.sqrt();
//! let turning = SVector::repeat(hover.get::<angular_velocity::radian_per_second>());
//!
//! let mut flight = FlightDynamics::new(x500, calm, start, turning, Micros(0));
//! for _ in 0..1000 {
//!     flight.step(&[hover; 4], Micros(1_000))?;
//! }
//! assert!(flight.state().velocity.norm().get::<velocity::meter_per_second>() < 1e-3);
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::{Matrix3, SVector, Vector3};
use strapdown::uom::si::f64::{AngularVelocity, Force, Length, Mass, MassRate, Time};
use strapdown::uom::si::{angular_velocity, force, length, mass, mass_rate, time};
use strapdown::{NavError, Vec3};

use crate::{Airframe, Conditions, ContactPoint, Loads, MassProperties};

/// A multirotor with four rotors in an X. The [module](self) says which motor is where, and has the equations.
///
/// Its actuators are the commanded speeds of the four rotors. A command beyond what a motor can do counts as the
/// closest one that it can. Its own states, which
/// [`FlightDynamics::new`](crate::FlightDynamics::new) asks for, are the speeds that the rotors have, in rad/s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Multirotor {
    /// The mass and the inertia of the whole vehicle.
    pub mass: MassProperties,
    /// The rotors, which are all alike.
    pub rotors: Rotors,
    /// What it stands on.
    pub feet: Feet,
}

/// Where the four rotors of a [`Multirotor`] are, and what each of them does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rotors {
    /// How far each rotor is in front of or behind the centre of mass, and just as far to its right or left.
    pub offset: Length,
    /// How far the rotors are above the centre of mass.
    pub height: Length,
    /// The highest speed.
    pub max_speed: AngularVelocity,
    /// The thrust of one rotor at the highest speed.
    pub max_thrust: Force,
    /// The torque of a rotor about its axis, over its thrust.
    pub torque_per_thrust: Length,
    /// The drag of one rotor at the highest speed, over the speed of the air across it. The unit kg/s is N per m/s.
    pub max_drag_per_airspeed: MassRate,
    /// The time constant with which a rotor gets up to a higher speed.
    pub speed_up_time: Time,
    /// The time constant with which it gets down to a lower one.
    pub slow_down_time: Time,
}

/// Where the four feet of a [`Multirotor`] are. They are the corners of a rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Feet {
    /// How far each foot is in front of or behind the centre of mass.
    pub front: Length,
    /// How far each foot is to the right or left of it.
    pub side: Length,
    /// How far the feet are below it.
    pub below: Length,
}

impl Multirotor {
    /// PX4's x500, a quadrotor of 2 kg. The [module](self) names the source of the numbers.
    ///
    /// The mass is the one that PX4 gives for the frame. The model there has 16 g more for each rotor.
    ///
    /// # Errors
    ///
    /// None in practice: the numbers pass the checks of [`MassProperties::new`].
    pub fn x500() -> Result<Self, NavError> {
        let inertia_kg_m2 = Matrix3::from_diagonal(&Vector3::new(0.0217, 0.0217, 0.0400));
        Ok(Self {
            mass: MassProperties::new(Mass::new::<mass::kilogram>(2.0), inertia_kg_m2)?,
            rotors: Rotors {
                offset: Length::new::<length::meter>(0.174),
                height: Length::new::<length::meter>(0.06),
                max_speed: AngularVelocity::new::<angular_velocity::radian_per_second>(1000.0),
                // 8.549e-6 N/(rad/s)^2, times the square of the highest speed.
                max_thrust: Force::new::<force::newton>(8.549),
                torque_per_thrust: Length::new::<length::meter>(0.016),
                // 8.06428e-5 N/(rad/s)/(m/s), times the highest speed.
                max_drag_per_airspeed: MassRate::new::<mass_rate::kilogram_per_second>(0.080_642_8),
                speed_up_time: Time::new::<time::millisecond>(12.5),
                slow_down_time: Time::new::<time::millisecond>(25.0),
            },
            // The ends of two skids along the forward axis, at their lower edges. Each skid is a bar 250 mm long and
            // 15 mm thick, with its middle 132 mm to the side and 219.5 mm down.
            feet: Feet {
                front: Length::new::<length::millimeter>(125.0),
                side: Length::new::<length::millimeter>(132.0),
                below: Length::new::<length::millimeter>(227.0),
            },
        })
    }
}

/// Where a rotor is, and which way it turns the vehicle. Each number is 1 or -1.
pub(crate) struct Place {
    /// 1 in front of the centre of mass.
    pub(crate) front: f64,
    /// 1 to the right of it.
    pub(crate) right: f64,
    /// 1 if the drag of the rotor turns the vehicle to the right.
    pub(crate) turns: f64,
}

pub(crate) const PLACES: [Place; 4] = [
    Place {
        front: 1.0,
        right: 1.0,
        turns: 1.0,
    },
    Place {
        front: -1.0,
        right: -1.0,
        turns: 1.0,
    },
    Place {
        front: 1.0,
        right: -1.0,
        turns: -1.0,
    },
    Place {
        front: -1.0,
        right: 1.0,
        turns: -1.0,
    },
];

impl Airframe<4> for Multirotor {
    /// The commanded speed of each rotor, in the order of the [module](self).
    type Actuators = [AngularVelocity; 4];

    fn mass(&self, _speeds: &SVector<f64, 4>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(
        &self,
        speeds: &SVector<f64, 4>,
        commands: &[AngularVelocity; 4],
        _conditions: &Conditions,
    ) -> SVector<f64, 4> {
        let highest = self.rotors.max_speed.value;
        // Not with `clamp`, which panics when the highest speed is negative or a NaN.
        let commands = SVector::from(commands.map(|command| match command.value {
            backwards if backwards < 0.0 => 0.0,
            too_fast if too_fast > highest => highest,
            speed => speed,
        }));
        commands.zip_map(speeds, |command, speed| {
            let time = if command > speed {
                self.rotors.speed_up_time
            } else {
                self.rotors.slow_down_time
            };
            (command - speed) / time.value
        })
    }

    fn loads(&self, speeds: &SVector<f64, 4>, conditions: &Conditions) -> Loads {
        let Rotors { offset, height, .. } = self.rotors;
        let through_air = conditions.air.velocity.si();
        let mut force = Vector3::zeros();
        let mut torque = Vector3::zeros();
        for (Place { front, right, turns }, speed) in PLACES.iter().zip(speeds) {
            let share = speed / self.rotors.max_speed.value;
            let thrust = self.rotors.max_thrust.value * share * share;
            let drag = self.rotors.max_drag_per_airspeed.value * share;
            let place = Vector3::new(front * offset.value, right * offset.value, -height.value);
            let push = Vector3::new(-drag * through_air.x, -drag * through_air.y, -thrust);
            force += push;
            torque += place.cross(&push);
            torque.z += turns * self.rotors.torque_per_thrust.value * thrust;
        }
        Loads {
            force: Vec3::from_si(force),
            torque: Vec3::from_si(torque),
        }
    }

    /// Four feet, and the four rotors for a vehicle on its back.
    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        let Feet { front, side, below } = self.feet;
        let Rotors { offset, height, .. } = self.rotors;
        let feet = (front.value, side.value, below.value);
        let rotors = (offset.value, offset.value, -height.value);
        let load = self.mass.mass() / 4.0;
        let sink = Length::new::<length::millimeter>(5.0);
        [feet, rotors].into_iter().flat_map(move |(front, right, down)| {
            PLACES.iter().map(move |place| {
                let place = Vec3::forward_right_down::<length::meter>(place.front * front, place.right * right, down);
                ContactPoint::new(place, load, sink)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::{SVector, UnitQuaternion, Vector3};
    use strapdown::uom::si::f64::{AngularVelocity, Force, Length};
    use strapdown::uom::si::{angular_velocity, force, length, torque, velocity};
    use strapdown::{Rot, Vec3, standard_atmosphere};

    use super::Multirotor;
    use crate::{AirRelative, Airframe, BodyState, Conditions, Loads};

    /// The loads on an x500 that moves through the air at this velocity, in m/s, with rotors at these speeds, in
    /// rad/s.
    fn loads(rotor_speeds: [f64; 4], velocity: [f64; 3]) -> Loads {
        let [forward, right, down] = velocity;
        let air = AirRelative {
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(forward, right, down),
            air: standard_atmosphere(Length::new::<length::meter>(0.0)).unwrap(),
        };
        let conditions = Conditions { air, ..at_rest() };
        Multirotor::x500()
            .unwrap()
            .loads(&SVector::from(rotor_speeds), &conditions)
    }

    /// At rest at sea level, far from any ground.
    fn at_rest() -> Conditions {
        Conditions {
            body: BodyState {
                position: Vec3::zeros(),
                velocity: Vec3::zeros(),
                attitude: Rot::from_raw(UnitQuaternion::identity()),
                rate: Vec3::zeros(),
            },
            air: AirRelative {
                velocity: Vec3::zeros(),
                air: standard_atmosphere(Length::default()).unwrap(),
            },
            ground: None,
            water: None,
        }
    }

    fn assert_near(found: Vector3<f64>, expected: [f64; 3]) {
        assert!(
            (found - Vector3::from(expected)).amax() < 1e-3,
            "{found:?} and not {expected:?}"
        );
    }

    #[test]
    fn at_full_speed_the_rotors_lift_1_7_times_the_weight() {
        let Loads { force, torque } = loads([1000.0; 4], [0.0; 3]);
        // Four times 8.549e-6 N/(rad/s)^2 * (1000 rad/s)^2, and 2 kg weigh 19.6 N.
        assert_near(force.get::<force::newton>(), [0.0, 0.0, -4.0 * 8.549]);
        assert_near(torque.get::<torque::newton_meter>(), [0.0; 3]);
        let half = loads([500.0; 4], [0.0; 3]);
        assert_near(half.force.get::<force::newton>(), [0.0, 0.0, -8.549]);
    }

    /// One rotor pushes with 8.549 N on an arm of 0.174 m, and its drag turns the vehicle with 0.016 N m per newton.
    #[test]
    fn each_rotor_is_where_the_table_says() {
        let (tilt, turn) = (8.549 * 0.174, 8.549 * 0.016);
        // Roll is positive to the right, pitch with the nose up, and yaw to the right.
        let torques = [
            ("front right", [-tilt, tilt, turn]),
            ("back left", [tilt, -tilt, turn]),
            ("front left", [tilt, tilt, -turn]),
            ("back right", [-tilt, -tilt, -turn]),
        ];
        for (motor, (place, expected)) in torques.into_iter().enumerate() {
            let mut speeds = [0.0; 4];
            speeds[motor] = 1000.0;
            let found = loads(speeds, [0.0; 3]).torque.get::<torque::newton_meter>();
            assert!((found - Vector3::from(expected)).amax() < 1e-3, "{place}: {found:?}");
        }
    }

    /// In a hover each rotor turns at `sqrt(19.6 N / 4 / 8.549e-6)` = 757 rad/s. Its drag is 8.064e-5 times that
    /// times the speed of the air, so 0.244 N per m/s for all four.
    #[test]
    fn the_rotors_drag_against_the_air_that_crosses_them() {
        let hover = [757.0; 4];
        let still = loads(hover, [0.0; 3]);
        let moving = loads(hover, [3.0, -4.0, 2.0]);
        let drag = moving.force - still.force;
        assert_near(drag.get::<force::newton>(), [-0.7325, 0.9767, 0.0]);
        assert!((drag.norm() - Force::new::<force::newton>(1.221)).abs() < Force::new::<force::newton>(1e-3));
        // It acts 6 cm above the centre of mass: flying forward lifts the nose, and flying left the left side.
        assert_near(moving.torque.get::<torque::newton_meter>(), [0.0586, 0.0439, 0.0]);
    }

    /// Such numbers make no sense, but they must not stop the program. A NaN goes on, so that the simulation ends with
    /// an error.
    #[test]
    fn commands_and_limits_that_make_no_sense_do_not_panic() {
        let number = |number| AngularVelocity::new::<angular_velocity::radian_per_second>(number);
        let mut x500 = Multirotor::x500().unwrap();
        let rate = x500.state_rate(&SVector::zeros(), &[number(f64::NAN); 4], &at_rest());
        assert!(rate.iter().all(|rate| rate.is_nan()), "{rate:?}");
        for highest in [-1.0, f64::NAN] {
            x500.rotors.max_speed = number(highest);
            x500.state_rate(&SVector::zeros(), &[number(500.0); 4], &at_rest());
        }
    }

    #[test]
    fn the_rotors_follow_their_commands_faster_upwards_than_downwards() {
        let command = |number| AngularVelocity::new::<angular_velocity::radian_per_second>(number);
        let speeds = SVector::from([600.0; 4]);
        // The last two are beyond what a motor can do, so they count as 1000 and as 0.
        let commands = [700.0, 500.0, 2000.0, -500.0].map(command);
        let rate = Multirotor::x500().unwrap().state_rate(&speeds, &commands, &at_rest());
        let expected = SVector::from([100.0 / 0.0125, -100.0 / 0.025, 400.0 / 0.0125, -600.0 / 0.025]);
        assert!((rate - expected).amax() < 1e-9, "{rate:?}");
    }
}
