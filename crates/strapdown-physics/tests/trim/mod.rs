//! Steady flight of the Aerosonde: how it sits in the air and what its controls are set to.
//!
//! [`trim`] finds it for a wanted airspeed, climb and turn. A controller starts from these numbers.

use strapdown::nalgebra::{Matrix6, UnitQuaternion, Vector3, Vector4, Vector6};
use strapdown::uom::si::f64::{Angle, Length, Velocity};
use strapdown::uom::si::{acceleration, angle, length, velocity};
use strapdown::{
    AngularRate, Body, Ecef, Geodetic, LinearAcceleration, LinearVelocity, Ned, Rot, Vec3, standard_atmosphere,
};
use strapdown_physics::{Aerosonde, AirRelative, Airframe, BodyState, Conditions, Earth, FixedWingActuators, Loads};

/// The flight is this high above sea level, in m. It sets the density of the air.
pub(crate) const HEIGHT: f64 = 100.0;
/// In m/s^2.
pub(crate) const GRAVITY: f64 = 9.806_65;

/// A flight in which nothing changes but the place and the heading. At this moment, it goes north.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Trim {
    /// From the body's axes to north, east and down.
    pub(crate) attitude: Rot<Body, Ned>,
    /// Relative to the ground, and to the air, since there is no wind.
    pub(crate) velocity: Vec3<Ned, LinearVelocity>,
    /// Relative to the ground.
    pub(crate) rate: Vec3<Body, AngularRate>,
    /// The lagging numbers of the [`Aerosonde`]. They have caught up with the actuators.
    pub(crate) lag: Vector4<f64>,
    /// These can be past the limits of the aircraft. Then it can't fly like this.
    pub(crate) actuators: FixedWingActuators,
}

/// The steady flight at `airspeed` that climbs at `climb_angle` and turns with `turn_radius`: to the right if
/// that is positive, to the left if it is negative. The air comes from straight ahead, without sideslip.
///
/// This is Newton's method on the six accelerations. A step that makes them larger is halved.
pub(crate) fn trim(airspeed: Velocity, climb_angle: Angle, turn_radius: Option<Length>) -> Trim {
    let speed = airspeed.value;
    let course_rate = turn_radius.map_or(0.0, |radius| speed * climb_angle.value.cos() / radius.value);
    let flight = |unknowns: &Vector6<f64>| Trim::new(speed, climb_angle.value, course_rate, unknowns);

    // The bank that turns the lift far enough, and a guess at the rest.
    let bank = (speed * course_rate / GRAVITY).atan();
    let mut unknowns = Vector6::new(0.05, bank, 0.0, 0.0, 0.0, 0.7);
    for _ in 0..50 {
        let off = flight(&unknowns).accelerations();
        if off.amax() < 1e-11 {
            return flight(&unknowns);
        }
        let slopes = Matrix6::from_fn(|row, column| {
            let nudge = Vector6::ith(column, 1e-6);
            let (more, less) = (flight(&(unknowns + nudge)), flight(&(unknowns - nudge)));
            (more.accelerations()[row] - less.accelerations()[row]) / 2e-6
        });
        let mut step = slopes.lu().solve(&off).unwrap();
        while flight(&(unknowns - step)).accelerations().norm() > off.norm() && step.amax() > 1e-9 {
            step /= 2.0;
        }
        unknowns -= step;
    }
    panic!("no steady flight at {speed} m/s with a climb of {climb_angle:?} and a turn of {turn_radius:?}");
}

impl Trim {
    /// The flight with these six numbers: angle of attack, bank, elevator, aileron, rudder and throttle, all but
    /// the last in rad.
    fn new(speed: f64, climb_angle: f64, course_rate: f64, unknowns: &Vector6<f64>) -> Self {
        let [angle_of_attack, bank, elevator, aileron, rudder, throttle] = (*unknowns).into();
        // First along the path and banked about it, then the nose up by the angle of attack.
        let path = UnitQuaternion::from_euler_angles(bank, climb_angle, 0.0);
        let nose_up = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), angle_of_attack);
        let attitude = Rot::from_raw(path * nose_up);
        let turn = Vec3::<Ned, AngularRate>::from_si(Vector3::new(0.0, 0.0, course_rate));
        let radians = Angle::new::<angle::radian>;
        Self {
            attitude,
            velocity: Vec3::from_si(Vector3::new(climb_angle.cos(), 0.0, -climb_angle.sin()) * speed),
            rate: attitude.inverse() * turn,
            lag: Vector4::new(elevator, aileron, rudder, throttle),
            actuators: FixedWingActuators {
                elevator: radians(elevator),
                aileron: radians(aileron),
                rudder: radians(rudder),
                throttle,
            },
        }
    }

    /// How fast the velocity along the body's axes and the rate change, in m/s^2 and rad/s^2, over a flat Earth
    /// that stands still. In steady flight, that is zero.
    fn accelerations(&self) -> Vector6<f64> {
        let aircraft = Aerosonde::new().unwrap();
        let properties = aircraft.mass(&self.lag).unwrap();
        let (mass, inertia) = (properties.mass().value, properties.inertia_kg_m2());
        let height = Length::new::<length::meter>(HEIGHT);
        let through_air = AirRelative {
            velocity: self.attitude.inverse() * self.velocity,
            air: standard_atmosphere(height).unwrap(),
        };
        let conditions = Conditions {
            // An airframe that needs more than the rate would have to be told where it is.
            body: BodyState {
                position: Vec3::zeros(),
                velocity: Vec3::zeros(),
                attitude: Rot::from_raw(UnitQuaternion::identity()),
                rate: self.rate,
            },
            air: through_air,
            ground: None,
            water: None,
        };
        let Loads { force, torque } = aircraft.loads(&self.lag, &conditions);
        let down = Vec3::<Ned, LinearAcceleration>::north_east_down::<acceleration::meter_per_second_squared>(
            0.0, 0.0, GRAVITY,
        );
        let gravity = self.attitude.inverse() * down;
        let (rate, velocity) = (self.rate.si(), through_air.velocity.si());
        let linear = force.si() / mass + gravity.si() - rate.cross(velocity);
        let angular = inertia
            .lu()
            .solve(&(torque.si() - rate.cross(&(inertia * rate))))
            .unwrap();
        Vector6::new(linear.x, linear.y, linear.z, angular.x, angular.y, angular.z)
    }

    /// The angle between the nose and the air that comes at it, seen from the side.
    pub(crate) fn angle_of_attack(&self) -> Angle {
        let velocity = (self.attitude.inverse() * self.velocity).get::<velocity::meter_per_second>();
        Angle::new::<angle::radian>(velocity.z.atan2(velocity.x))
    }

    /// This flight over `place`, turned to the right by `course`, on an Earth that may turn.
    pub(crate) fn start(&self, place: &Geodetic, course: Angle, earth: &Earth) -> BodyState {
        let turned = Rot::<Ned, Ned>::from_raw(UnitQuaternion::from_axis_angle(&Vector3::z_axis(), course.value));
        let to_ecef = place.ned_to_ecef() * turned;
        let attitude = to_ecef * self.attitude;
        let earth_rate = Vec3::<Ecef, AngularRate>::from_si(Vector3::new(0.0, 0.0, earth.rate.value));
        BodyState {
            position: place.to_ecef(),
            velocity: to_ecef * self.velocity,
            attitude,
            rate: self.rate + attitude.inverse() * earth_rate,
        }
    }
}
