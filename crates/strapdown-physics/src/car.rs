//! A car that steers its front wheels, and whose tyres can slide.
//!
//! It is an [`Airframe`] that stays on the ground: [`FlightDynamics`](crate::FlightDynamics) moves it by the forces on it, and a
//! [`Simulator`](crate::Simulator) puts the same sensors on board as on an aircraft. If all that matters is where the wheels
//! roll, the [`DifferentialRover`](crate::DifferentialRover) is simpler.
//!
//! # Equations
//!
//! Each of the four wheels is a [`ContactPoint`], which the ground pushes up with the load `N`. A wheel that points along
//! the ground at the angle `d` to the car, and that moves with the speed `u` in that direction and `v` to its right, has
//! these forces from its tyre, where `mu` is the friction of the [`Ground`](crate::Ground):
//!
//! ```text
//! along  = drive - brake tanh(u / 5 cm/s)           never more than mu N
//! slip   = atan(v / |u|)                            |u| counts as 0.5 m/s if it is less
//! across = -sqrt((mu N)^2 - along^2) tanh(C slip)   to the right
//! ```
//!
//! So a tyre has only one grip for both directions, and what the brakes take is missing in a turn. A wheel that is braked
//! with more than its grip locks. Then it slides against the way that it moves, wherever it points. At small slips the
//! force across is `C mu N slip`, as in the usual linear model of a tyre, and at large ones it stays at the grip.
//!
//! The front wheels don't steer by the same angle. With the wheelbase `L`, all four roll about one point if the wheel that
//! is `y` to the right of the middle steers by
//!
//! ```text
//! d = atan(L tan(steering) / (L - y tan(steering)))
//! ```
//!
//! and the middle of the rear axle then goes round a circle with the radius `L / tan(steering)`. This holds while the car
//! is slow. Below 0.5 m/s, a tyre resists a push from the side more than a real one, as its slip counts as smaller than it is only
//! above that. The faster it turns, the more its tyres slip. A car whose rear tyres are the stiffer ones goes wide.
//!
//! The steering and the forces follow their commands with a lag.
//!
//! # What is left out
//!
//! - The drag of the air, and what it takes to roll. A car that isn't braked goes on for ever.
//! - The speeds of the wheels. A wheel that is driven with more than its grip pushes with that grip, but it doesn't spin
//!   up first.
//! - Springs between the wheels and the body. The tyres give, by 5 mm under the car's own weight.
//!
//! # Examples
//!
//! A small car that turns to the right:
//!
//! ```
//! use strapdown::nalgebra::SVector;
//! use strapdown::uom::si::f64::{Angle, Force, Length};
//! use strapdown::uom::si::{angle, force, length, velocity};
//! use strapdown::{LatitudeLongitude, Micros, Vec3};
//! use strapdown_physics::{Car, CarActuators, Earth, Environment, FlightDynamics, Ground, Wind};
//!
//! let below = LatitudeLongitude {
//!     latitude: Angle::new::<angle::degree>(45.0),
//!     longitude: Angle::new::<angle::degree>(10.0),
//! };
//! let grass = Ground::grass(Length::new::<length::meter>(100.0));
//! let calm = Environment { earth: Earth::wgs84(), wind: Wind::Calm, magnetic_field: Vec3::zeros() };
//! let north = Angle::default();
//!
//! let mut car = FlightDynamics::on_ground(Car::f1tenth()?, calm, grass, below, north, SVector::zeros(), Micros(0))?;
//! let command = CarActuators {
//!     steering: Angle::new::<angle::degree>(10.0),
//!     drive: Force::new::<force::newton>(2.0),
//!     brake: Force::default(),
//! };
//! for _ in 0..2_000 {
//!     car.step(&command, Micros(1_000))?;
//! }
//! // 2 N push 3.74 kg for 2 s.
//! let speed = car.state().velocity.norm().get::<velocity::meter_per_second>();
//! assert!((0.95..1.07).contains(&speed), "{speed}");
//! assert!(car.state().rate.si().z > 0.0, "it turns to the right");
//! # Ok::<(), strapdown::NavError>(())
//! ```

use strapdown::nalgebra::{Matrix3, SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, Power, Time};
use strapdown::uom::si::{angle, angular_velocity, force, length, mass, power, time};
use strapdown::{NavError, Ned, Position, Vec3};

use crate::{Airframe, Conditions, Contact, ContactPoint, Loads, MassProperties};

/// A tyre that rolls slower than this, in m/s, slips as if it rolled this fast. A car that stands still would otherwise
/// have a slip of 90 degrees at the slightest move.
const SLOWEST_SLIP: f64 = 0.5;

/// The brakes grip with most of their force from this speed on, in m/s. Below, they grip less, so that a braked car stops
/// and doesn't go to and fro.
const BRAKE_SPEED: f64 = 0.05;

/// How far a wheel sinks in when it carries a quarter of the weight, in mm.
const SINK_MM: f64 = 5.0;

/// A car with four wheels that steers those in front. The [module](self) has the equations.
///
/// Its actuators are [`CarActuators`]. Its own states, which [`FlightDynamics::new`](crate::FlightDynamics::new) asks for, are
/// the angle that it steers, in rad, and the forces of the motor and of the brakes, in N.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Car {
    /// The mass and the inertia of the whole car.
    pub mass: MassProperties,
    /// How far the front axle is in front of the centre of mass.
    pub to_front_axle: Length,
    /// How far the rear axle is behind the centre of mass.
    pub to_rear_axle: Length,
    /// From the middle of a left wheel to the middle of the right one.
    pub track: Length,
    /// How high the centre of mass is above the ground when the car stands.
    pub height: Length,
    /// How far the roof is above the centre of mass. A car on its back lies on it.
    pub roof: Length,
    /// The tyres.
    pub tyres: Tyres,
    /// The largest angle that it steers, to either side.
    pub max_steering: Angle,
    /// How fast it can steer.
    pub max_steering_rate: AngularVelocity,
    /// The largest force of the motor, forwards or backwards.
    pub max_drive: Force,
    /// The largest power of the motor. From `max_power / max_drive` on, the force gets smaller the faster the car is. That goes by its whole
    /// speed, so a car that slides sideways has less force than its wheels could take.
    pub max_power: Power,
    /// The share of the motor's force that goes to the front wheels: 0 for a car with rear-wheel drive, 1 for one with
    /// front-wheel drive.
    pub front_drive: f64,
    /// The largest force of the brakes, all wheels together. Each wheel gets as large a part of it as it carries of the
    /// load, so all four lock at once if the motor is off. Where it pushes, a wheel locks later.
    pub max_brake: Force,
    /// The time constant with which the steering, the motor and the brakes follow their commands.
    pub lag: Time,
}

/// How stiff the tyres of a [`Car`] are.
///
/// Each number is `C` in the equations of the [module](self): the force across the tyre for each radian of slip, over the
/// largest force that it can have.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tyres {
    /// Those in front.
    pub front: f64,
    /// Those at the back. If they are less stiff than those in front, the car can spin.
    pub rear: f64,
}

/// What a [`Car`] is told to do. A command beyond what it can do counts as the closest one that it can.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CarActuators {
    /// The angle of the front wheels, positive to the right.
    pub steering: Angle,
    /// The force of the motor, negative to go backwards.
    pub drive: Force,
    /// The force of the brakes on all wheels together. They hold against either direction.
    pub brake: Force,
}

impl Car {
    /// A racing car at a tenth of the size of a real one, with the numbers of the F1TENTH simulator.
    ///
    /// From the [documentation](https://f1tenth-gym.readthedocs.io/en/stable/customized_usage.html) of that simulator are the
    /// mass, the inertia about the down axis, the places of the axles, the height of the centre of mass, the tyres, and the
    /// limits of the steering. The largest force and power of the motor are from its largest acceleration, and from the speed
    /// up to which it has that. Its tyres were measured on ground with a friction of 1.0489.
    ///
    /// The rest is our guess: the track is 5 cm less than the width of the car, the inertia about the other two axes is that
    /// of a box, made smaller as the known one is, the roof is 8 cm up, all four wheels drive, the brakes are as strong as the
    /// motor, and the lag is 20 ms.
    ///
    /// # Errors
    ///
    /// None in practice: the numbers pass the checks of [`MassProperties::new`].
    pub fn f1tenth() -> Result<Self, NavError> {
        let kilograms = 3.74;
        let inertia_kg_m2 = Matrix3::from_diagonal(&Vector3::new(0.013, 0.039, 0.047_12));
        let meters = Length::new::<length::meter>;
        let largest_force = Force::new::<force::newton>(kilograms * 9.51);
        Ok(Self {
            mass: MassProperties::new(Mass::new::<mass::kilogram>(kilograms), inertia_kg_m2)?,
            to_front_axle: meters(0.158_75),
            to_rear_axle: meters(0.171_45),
            track: meters(0.26),
            height: meters(0.074),
            roof: meters(0.08),
            tyres: Tyres {
                front: 4.718,
                rear: 5.4562,
            },
            max_steering: Angle::new::<angle::radian>(0.4189),
            max_steering_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(3.2),
            max_drive: largest_force,
            max_power: Power::new::<power::watt>(largest_force.value * 7.319),
            front_drive: 0.5,
            max_brake: largest_force,
            lag: Time::new::<time::millisecond>(20.0),
        })
    }

    /// From the rear axle to the front axle.
    pub fn wheelbase(&self) -> Length {
        self.to_front_axle + self.to_rear_axle
    }

    /// The radius of the circle that the middle of the rear axle goes round while the car is slow and steers by `steering`.
    /// It is infinite for a car that goes straight.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown::uom::si::f64::Angle;
    /// use strapdown::uom::si::{angle, length};
    /// use strapdown_physics::Car;
    ///
    /// let radius = Car::f1tenth()?.turning_radius(Angle::new::<angle::degree>(20.0));
    /// assert!((radius.get::<length::meter>() - 0.907).abs() < 1e-3);
    /// # Ok::<(), strapdown::NavError>(())
    /// ```
    pub fn turning_radius(&self, steering: Angle) -> Length {
        self.wheelbase() / libm::fabs(libm::tan(steering.value))
    }

    /// Its wheels: front left, front right, rear left, rear right.
    fn wheels(&self) -> [Wheel; 4] {
        let (front, rear) = (self.to_front_axle.value, -self.to_rear_axle.value);
        let side = self.track.value / 2.0;
        [(front, -side), (front, side), (rear, -side), (rear, side)].map(|(forward, right)| {
            let is_front = forward > 0.0;
            let share = if is_front {
                self.front_drive
            } else {
                1.0 - self.front_drive
            };
            Wheel {
                point: self.contact_point(
                    forward,
                    right,
                    self.height.value + SINK_MM / 1_000.0,
                    ContactPoint::wheel,
                ),
                is_front,
                right,
                drive: share / 2.0,
                stiffness: if is_front { self.tyres.front } else { self.tyres.rear },
            }
        })
    }

    /// The point at this place, in m, made by `new`.
    fn contact_point(
        &self,
        forward: f64,
        right: f64,
        down: f64,
        new: fn(Vec3<strapdown::Body, Position>, Mass, Length) -> ContactPoint,
    ) -> ContactPoint {
        new(
            Vec3::forward_right_down::<length::meter>(forward, right, down),
            self.mass.mass() / 4.0,
            Length::new::<length::millimeter>(SINK_MM),
        )
    }

    /// The angle by which the wheel that is `right` of the middle steers, in rad, while the car steers by `steering`.
    fn wheel_angle(&self, steering: f64, right: f64) -> f64 {
        let wheelbase = self.wheelbase().value;
        let across = wheelbase * libm::tan(steering);
        libm::atan2(across, wheelbase - right * libm::tan(steering))
    }
}

/// A wheel of a car.
struct Wheel {
    point: ContactPoint,
    is_front: bool,
    /// How far it is to the right of the middle, in m.
    right: f64,
    /// Its share of the motor's force.
    drive: f64,
    /// Of its tyre.
    stiffness: f64,
}

impl Wheel {
    /// The force of the tyre along the ground, in N along north, east and down. The wheel is pushed forward with
    /// `drive` and held with `brake`, both in N, and points along `forward`, which has the length 1.
    fn grip(&self, contact: &Contact, friction: f64, forward: Vector3<f64>, drive: f64, brake: f64) -> Vector3<f64> {
        let right = Vector3::z().cross(&forward);
        let velocity = contact.velocity.si();
        let (rolling, sliding) = (velocity.dot(&forward), velocity.dot(&right));

        let most = friction * contact.push.value;
        let is_locked = brake - libm::fabs(drive) > most;
        if is_locked {
            let along_path = Vector3::new(velocity.x, velocity.y, 0.0);
            let speed = along_path.norm();
            return along_path * (-most * libm::tanh(speed / BRAKE_SPEED) / speed.max(f64::MIN_POSITIVE));
        }
        let along = limited(drive - brake * libm::tanh(rolling / BRAKE_SPEED), most);
        let slip = libm::atan(sliding / libm::fabs(rolling).max(SLOWEST_SLIP));
        let left_over = libm::sqrt((most * most - along * along).max(0.0));
        forward * along - right * (left_over * libm::tanh(self.stiffness * slip))
    }
}

impl Airframe<3> for Car {
    type Actuators = CarActuators;

    fn mass(&self, _states: &SVector<f64, 3>) -> Result<MassProperties, NavError> {
        Ok(self.mass)
    }

    fn state_rate(
        &self,
        states: &SVector<f64, 3>,
        actuators: &CarActuators,
        _conditions: &Conditions,
    ) -> SVector<f64, 3> {
        let CarActuators { steering, drive, brake } = *actuators;
        let asked = SVector::from([
            limited(steering.value, self.max_steering.value),
            limited(drive.value, self.max_drive.value),
            limited(brake.value, self.max_brake.value).max(0.0),
        ]);
        let mut rate = (asked - states) / self.lag.value;
        rate.x = limited(rate.x, self.max_steering_rate.value);
        rate
    }

    fn loads(&self, states: &SVector<f64, 3>, conditions: &Conditions) -> Loads {
        let mut loads = Loads {
            force: Vec3::zeros(),
            torque: Vec3::zeros(),
        };
        let Some(ground) = conditions.ground else { return loads };
        let [steering, drive, brake] = (*states).into();
        let speed = conditions.body.velocity.norm().value;
        let drive = limited(drive, self.max_power.value / speed.max(f64::MIN_POSITIVE));
        let wheels = self.wheels().map(|wheel| {
            let contact = wheel.point.touch(conditions);
            (wheel, contact)
        });
        let load = wheels
            .iter()
            .filter_map(|(_, contact)| contact.as_ref())
            .map(|contact| contact.push.value)
            .sum::<f64>()
            .max(f64::MIN_POSITIVE);
        for (wheel, contact) in wheels {
            let Some(contact) = contact else { continue };
            let angle = if wheel.is_front {
                self.wheel_angle(steering, wheel.right)
            } else {
                0.0
            };
            let pointing = Vec3::forward_right_down::<length::meter>(libm::cos(angle), libm::sin(angle), 0.0);
            let Some(forward) = along_ground(ground.attitude * pointing) else {
                continue;
            };
            let grip = wheel.grip(
                &contact,
                ground.friction,
                forward,
                drive * wheel.drive,
                brake * contact.push.value / load,
            );
            let force = ground.attitude.inverse() * Vec3::from_si(grip);
            loads.force = loads.force + force;
            loads.torque = loads.torque + wheel.point.place.cross(force);
        }
        loads
    }

    /// The four wheels, and the corners of the roof for a car on its back.
    fn contact_points(&self) -> impl Iterator<Item = ContactPoint> {
        let car = *self;
        let wheels = self.wheels().map(|wheel| wheel.point);
        let roof = wheels.map(move |wheel| {
            let place = wheel.place.si();
            car.contact_point(place.x, place.y, -car.roof.value, ContactPoint::new)
        });
        wheels.into_iter().chain(roof)
    }
}

/// The direction of `pointing` along the ground, with the length 1. `None` if it points straight up or down.
fn along_ground(pointing: Vec3<Ned, Position>) -> Option<Vector3<f64>> {
    let pointing = pointing.si();
    Vector3::new(pointing.x, pointing.y, 0.0).try_normalize(1e-6)
}

/// `number`, or `most` with its sign if it is larger than that. Not with `clamp`, which panics if `most` is negative or a
/// NaN.
const fn limited(number: f64, most: f64) -> f64 {
    if number > most {
        most
    } else if number < -most {
        -most
    } else {
        number
    }
}
