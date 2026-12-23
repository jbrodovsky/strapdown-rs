//! The fixed-wing aircraft: from a course, an airspeed and a height to its control surfaces and its throttle.
//!
//! A fixed-wing gets everything from its airspeed: the wing carries it, and the surfaces turn it, only as long as it is
//! fast enough. [`FixedWing`] gets from its command to the actuators in these steps, and each has a file of its own:
//!
//! 1. **Course to bank**, in `turn.rs`. The aircraft leans its lift to the side to turn. It banks only as far as the
//!    wing can carry it.
//! 2. **Height and airspeed to pitch and thrust**, in `energy.rs`. The thrust sets how much power there is for climbing
//!    and getting faster together, and the pitch how they share it. The airspeed comes first.
//! 3. **Torque to surfaces**, in `surfaces.rs`. An attitude controller has made a torque of the attitude.
//!    [`weighted_least_squares`](regulate::allocation::weighted_least_squares) shares it out among the ailerons, the
//!    elevator and the rudder. The throttle follows from the thrust.
//!
//! The first two are [`Vehicle::attitude_and_thrust`], and the last is [`Vehicle::allocate`].
//!
//! # Airspeeds and height
//!
//! The airspeed of a [`CourseSpeedHeight`] is the true one: how fast the aircraft moves through the air. It is worked
//! out from the dynamic pressure and the density of the standard atmosphere at [`FlightState::height`].
//!
//! The numbers that describe the aircraft, in [`FixedWingProperties`], are **for the air at sea level**, and the
//! control works out what they are higher up. The wing, the surfaces and the drag depend on the dynamic pressure, so an
//! aircraft that stalls at 17.5 m/s at sea level stalls at 18.4 m/s in 1 km. The thrust falls with the density of the
//! air.
//!
//! The standard atmosphere goes from -1 km to 20 km. Outside of that, both steps return an error, and there are no
//! settings for the actuators.
//!
//! # Without an airspeed sensor
//!
//! Without a reading, the aircraft counts as flying at its cruise airspeed, and the airspeed isn't controlled. Course
//! and height are, with a bank of up to 30 degrees. The thrust is the one that the climb needs at that airspeed, so the
//! aircraft settles near it.
//!
//! **With that bank, it can't hold a tight orbit.** The radius has to be at least v^2 / (g * tan 30 degrees), with the
//! speed v over the ground. At 25 m/s, that is 110 m in still air. In a wind of a quarter of that, it is 172 m:
//! [`PathFollower::start`](crate::PathFollower::start) says why. In such a wind, an Aerosonde got up to 131 m off an
//! orbit of 120 m, and up to 8 m off one of 175 m.
//!
//! **[`Status::airspeed`](crate::Status::airspeed) says that readings are missing or not believed.** All other parts
//! are healthy all the time, also that far off the orbit.
//!
//! What the control has learned of the drag counts only with a reading, because the sensor may have been wrong for long
//! before it was found out.
//!
//! **A reading below 60 % of the stall speed isn't believed, and counts as none.** So the status shows a failure until
//! the aircraft is fast enough in its take-off. In the air, such a reading means either that the sensor is dead, or
//! that the aircraft has stopped flying. The same is right for both. A simulated Aerosonde that is let go at rest flies
//! again after it has lost 40 m, with a sensor that works and with one that is stuck at zero.
//!
//! **A reading that is higher than any steady flight can reach isn't believed either.** The fastest one goes down the
//! steepest path that the control asks for, 30 degrees, with full throttle: the drag is then as large as the thrust and
//! the pull of the weight together. In thin air the motor has less thrust, so the limit is lower. For an Aerosonde, it
//! is 1192 Pa at sea level, which is 44 m/s, and 970 Pa in 4 km. In level flight at sea level it reaches 32 m/s, which
//! leaves room for gusts.
//!
//! A pitot tube gives such a reading when water or ice blocks it in a climb: it keeps its pressure, while that of the
//! air around it falls. In simulated climbs that began at up to 5 km, in still air and in moderate gusts, an Aerosonde
//! got up to 80 m too low. The slower the climb, the later it is noticed: after some minutes at 0.5 m/s or less.
//!
//! **A wrong reading between these limits isn't noticed, and the status shows nothing.** The sensor of an Aerosonde was
//! stuck for 150 s at 250 m in still air, in level flight and in a climb of 2.5 m/s, with either attitude controller
//! and with 25 m/s asked for:
//!
//! - With a reading that is too high, the aircraft flies up to 30 m too low, and mostly slower too, down to 18 m/s.
//!   **With 22 m/s asked for, it got slower than its stall speed.**
//! - With one that is too low, it flies too fast, at up to 33 m/s, and up to 30 m too high.
//! - **In the climb, a reading from 19 to 24 m/s leaves it no power to climb as it should.** It then falls behind by up
//!   to 2.4 m in each second, for as long as the climb goes on. Just below the upper limit it falls behind too, until
//!   the limit has come down to the reading. If the climb begins high up, that can be hundreds of metres.
//!
//! So a [`Commander`](crate::Commander) also watches the height. If the aircraft is more than 20 m below its leg and
//! doesn't come closer for 10 s, it goes on without its airspeed sensor. In simulated climbs with a reading that stuck
//! at 22 m/s, that was found out some 60 m below the leg, and each mission went on to its landing.
//!
//! # When the motor fails
//!
//! **The aircraft doesn't notice that the motor is gone, and gets slower than its stall speed.** It goes on holding its
//! height with a thrust that isn't there. An Aerosonde falls to 14 or 15 m/s within 6 s, and then glides at 16 m/s. It
//! can't turn, because it doesn't bank below the stall speed.
//!
//! What a [`Commander`](crate::Commander) notices is the height. It first suspects the airspeed sensor, as above. Another
//! 10 s later it lets the aircraft [glide](FixedWingCommand::Glide) to the ground at the airspeed of a landing, with
//! level wings. All that took less than 40 s in simulation, and some 80 m of height. **Lower down, the aircraft reaches
//! the ground first.**
//!
//! # The attitude controller
//!
//! Any [`AttitudeLaw`](crate::AttitudeLaw) works. It needs no integral, since the elevator that holds the nose up in
//! steady flight is added in the third step. But it has to be about as strong as the aircraft's own stability, which
//! turns the nose back into the air. The two level flights of [`FixedWingProperties`] give that stability, in N m/rad:
//!
//! ```text
//! elevator_torque / surface_limit * (change of the elevator / change of the pitch)
//! ```
//!
//! For an Aerosonde, that is 20.7 N m / 0.524 * (4.7 degrees / 1.7 degrees) = 109 N m/rad. With 100 N m/rad, it loses
//! 1.8 m in a turn at 47 degrees of bank, and with 20 N m/rad 6 m. In `regulate`'s `AttitudeController`, this is the
//! attitude gain. In [`PidAttitude`](crate::PidAttitude), it is the proportional gain over the attitude's time.
//!
//! **About the yaw axis, leave the integral out**, also in a controller that has one about the other axes. The fin
//! turns the nose into the air, and an integral works against it: [`aerosonde::pid`](crate::aerosonde::pid) says what
//! that costs.
//!
//! # Examples
//!
//! One round of control for an Aerosonde that flies north at 25 m/s, and should turn to the east and climb:
//!
//! ```
//! use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
//! use strapdown_autopilot::strapdown::nalgebra::{Matrix3, Vector3};
//! use strapdown_autopilot::strapdown::uom::si::f64::{
//!     Angle, AngularVelocity, Force, Length, Mass, Pressure, Time, Velocity,
//! };
//! use strapdown_autopilot::strapdown::uom::si::{
//!     angle, angular_velocity, force, length, mass, pressure, time, torque, velocity,
//! };
//! use strapdown_autopilot::strapdown::{Micros, RollPitchHeading, Rot, Vec3};
//! use strapdown_autopilot::{
//!     CourseSpeedHeight, FixedWing, FixedWingProperties, FixedWingResponse, FlightState, LevelFlight, Vehicle,
//!     torque_and_thrust, torque_limits,
//! };
//!
//! let degrees = Angle::new::<angle::degree>;
//! let meters = Length::new::<length::meter>;
//! let meters_per_second = Velocity::new::<velocity::meter_per_second>;
//! let seconds = Time::new::<time::second>;
//!
//! let properties = FixedWingProperties {
//!     mass: Mass::new::<mass::kilogram>(11.0),
//!     stall_speed: meters_per_second(17.5),
//!     cruise: LevelFlight {
//!         airspeed: meters_per_second(25.0),
//!         pitch: degrees(3.1),
//!         elevator: degrees(-7.8),
//!         throttle: 0.78,
//!     },
//!     fast: LevelFlight {
//!         airspeed: meters_per_second(30.0),
//!         pitch: degrees(1.4),
//!         elevator: degrees(-3.0),
//!         throttle: 0.93,
//!     },
//!     static_thrust: Force::new::<force::newton>(66.0),
//!     surface_limit: degrees(30.0),
//!     aileron_torque: Vec3::forward_right_down::<torque::newton_meter>(54.3, 0.0, -3.5),
//!     elevator_torque: Vec3::forward_right_down::<torque::newton_meter>(0.0, -20.7, 0.0),
//!     rudder_torque: Vec3::forward_right_down::<torque::newton_meter>(0.8, 0.0, -22.0),
//! };
//! let response = FixedWingResponse {
//!     course_time: seconds(2.0),
//!     height_time: seconds(4.0),
//!     airspeed_time: seconds(3.0),
//!     learning_time: seconds(6.0),
//!     climb_gain: 2.0,
//! };
//! let mut vehicle = FixedWing::new(&properties, &response)?;
//! let limits = torque_limits(Vec3::forward_right_down::<torque::newton_meter>(54.0, 20.0, 22.0))?;
//! let inertia = Matrix3::from_diagonal(&Vector3::new(0.8244, 1.135, 1.759));
//! let mut law = AttitudeController::new(AttitudeGains { attitude: 100.0, rate: 10.0 }, inertia, limits)?;
//!
//! let command = CourseSpeedHeight {
//!     course: degrees(90.0),
//!     course_rate: AngularVelocity::new::<angular_velocity::degree_per_second>(0.0),
//!     airspeed: meters_per_second(25.0),
//!     height: meters(150.0),
//!     climb_rate: meters_per_second(0.0),
//! };
//! let now = FlightState {
//!     time: Micros(0),
//!     position: Vec3::zeros(),
//!     velocity: Vec3::north_east_down::<velocity::meter_per_second>(25.0, 0.0, 0.0),
//!     attitude: Rot::from_roll_pitch_heading(RollPitchHeading { pitch: degrees(3.1), ..RollPitchHeading::default() }),
//!     rate: Vec3::zeros(),
//!     height: meters(100.0),
//!     dynamic_pressure: Some(Pressure::new::<pressure::pascal>(379.0)),
//! };
//! let elapsed = seconds(0.02);
//! let wanted = vehicle.attitude_and_thrust(&command, &now, elapsed)?;
//! let angles = wanted.attitude.roll_pitch_heading();
//! assert!(angles.roll > degrees(45.0) && angles.pitch > degrees(10.0));
//!
//! let demand = torque_and_thrust(&mut law, &wanted, &now, elapsed)?;
//! let actuators = vehicle.allocate(&demand, &now)?.actuators;
//! assert!(actuators.aileron > degrees(10.0) && actuators.elevator < degrees(-10.0));
//! assert!(actuators.throttle > 0.99);
//! # Ok::<(), strapdown_autopilot::ControlFault>(())
//! ```

mod commands;
mod energy;
pub mod landing;
pub mod manoeuvres;
pub mod procedures;
mod surfaces;
mod turn;
pub mod wind;

use regulate::ControlError;
use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Mass, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, force, time, velocity};
use strapdown::{AngularRate, Body, Ltp, RollPitchHeading, Rot, TorqueVector, Vec3, standard_atmosphere};

use crate::vehicle::PART_OF_COURSE_RATE;
use crate::{Allocated, AttitudeThrust, ControlFault, FlightState, FromPath, PathSetpoint, TorqueThrust, Vehicle};
pub use commands::FixedWingCommand;
use energy::EnergyControl;
pub use manoeuvres::{FixedWingMemory, FixedWingPilot};
pub use procedures::{FixedWingProcedures, LandingProcedure};
use surfaces::Surfaces;
use turn::TurnControl;

/// The acceleration of a falling body, in m/s^2.
const GRAVITY: f64 = 9.806_65;

/// The density of the air at sea level in the standard atmosphere, in kg/m^3.
const SEA_LEVEL_DENSITY: f64 = 1.225;

/// The least airspeed that the aircraft is flown at, in stall speeds. It can still bank by 46 degrees there.
const LEAST_AIRSPEED: f64 = 1.2;

/// The least airspeed that is believed, in stall speeds.
const LEAST_READING: f64 = 0.6;

/// Where to go, and how fast.
///
/// The course and its rate are both followed: the aircraft turns at the rate, and faster or slower by as much as its
/// course is off. The height and the climb rate go together in the same way. So a guidance law that steers through the
/// rate alone works as well as one that gives a course alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CourseSpeedHeight {
    /// The direction over the ground, clockwise from north. In wind, the nose points beside it.
    ///
    /// If the wind is faster than the aircraft, it can't fly every course. Where it can't, it keeps its airspeed and
    /// its height, and may circle.
    pub course: Angle,
    /// How fast the course turns, positive to the right. The aircraft can follow up to its
    /// [`max_course_rate`](Vehicle::max_course_rate), and a little more.
    pub course_rate: AngularVelocity,
    /// The true airspeed. One below 1.2 times the stall speed counts as that. One that the motor can't give is flown as
    /// closely as the motor allows, at the wanted height.
    ///
    /// In gusts and in rising air, the aircraft flies faster than this. For an Aerosonde in air that rises at 4 m/s, it
    /// is up to 2.4 m/s, and 5 m/s without an airspeed sensor.
    ///
    /// Ask for no more than [`FixedWing::max_airspeed`]. With more, a steep descent gets so fast that the reading of
    /// the airspeed is believed and not believed in turn, and the aircraft pulls up each time, with several g.
    pub airspeed: Velocity,
    /// The height above the ellipsoid, as in [`FlightState::height`].
    pub height: Length,
    /// How fast `height` itself goes up: zero for level flight. The aircraft climbs no faster than the motor allows.
    pub climb_rate: Velocity,
}

impl FromPath for CourseSpeedHeight {
    /// The aircraft steers the course of the law, at the height of the leg where it is closest. So **the path law is
    /// what brings a fixed-wing to its leg and holds it there**, unlike with a multirotor.
    ///
    /// The speed of the leg is the airspeed, because that is what keeps the aircraft flying. In wind it is faster or
    /// slower over the ground, and it climbs with the leg as fast as it gets ahead on it there.
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self {
        let leg_course = setpoint.leg_course.value;
        let along_the_leg = Vector2::new(libm::cos(leg_course), libm::sin(leg_course));
        let ground_speed_along_the_leg = now.velocity.si().xy().dot(&along_the_leg);
        Self {
            course: setpoint.course,
            course_rate: setpoint.course_rate,
            airspeed: setpoint.speed,
            height: setpoint.closest.height,
            climb_rate: setpoint.climb_rate * (ground_speed_along_the_leg / setpoint.speed.value),
        }
    }
}

/// The settings of a fixed-wing's control surfaces and motor.
///
/// The signs are those of the airframe in `strapdown-physics`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FixedWingActuators {
    /// The elevator. **Positive is down, which pushes the nose down.**
    pub elevator: Angle,
    /// The ailerons. **Positive rolls the aircraft to the right.** The left one goes down and the right one up, each by
    /// this angle.
    pub aileron: Angle,
    /// The rudder. **Positive is to the left, which yaws the nose to the left.**
    pub rudder: Angle,
    /// How much of its voltage the motor gets, from 0 to 1.
    pub throttle: f64,
}

/// A steady flight, straight and level.
///
/// Two of these at different airspeeds are all that the control has to know about the wing. In steady flight, the lift
/// is the weight, or more in a turn. The angle of attack changes evenly with that lift over the dynamic pressure, so
/// two flights give it for every airspeed and bank.
///
/// The elevator does too, but only nearly in a turn, since the turn itself also holds the nose down. For an Aerosonde
/// at 47 degrees of bank, the two flights give -15.3 degrees, and it takes -16.8 degrees. The control learns the rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelFlight {
    /// The airspeed, for the air at sea level.
    pub airspeed: Velocity,
    /// How far the nose is above the horizon.
    pub pitch: Angle,
    /// Where the elevator is, with the sign of [`FixedWingActuators::elevator`].
    ///
    /// With an attitude controller that has no integral, it should be right to a degree or so. With 3 degrees too much,
    /// an Aerosonde flies an orbit in wind 5 m off instead of 1.5 m.
    pub elevator: Angle,
    /// The throttle, from 0 to 1.
    pub throttle: f64,
}

/// What the control of a [`FixedWing`] knows about the aircraft.
///
/// The numbers don't have to be exact: the control learns up to 5 degrees of pitch, and a drag of up to a quarter of
/// the static thrust, while it flies.
///
/// All of them are for the air at sea level. Those that were measured higher up have to be converted, with the density
/// of the air there over the 1.225 kg/m^3 at sea level:
///
/// - Multiply the true airspeeds and the throttles by the square root of that ratio. An indicated airspeed is one for
///   sea level already.
/// - Divide `static_thrust` by the ratio.
/// - The angles and the torques stay as they are.
///
/// In 1 km, the ratio is 0.91 and its root 0.95.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedWingProperties {
    /// The mass of the whole aircraft.
    pub mass: Mass,
    /// The slowest airspeed at which the wing can carry the weight, for the air at sea level. It sets the largest bank.
    ///
    /// Take the one at which the elevator is all the way up, if that is higher than the one of the wing. In a turn it
    /// takes more elevator than in straight flight, so add a tenth: an Aerosonde can fly straight at 16 m/s, and 17.5
    /// m/s is right for its turns.
    pub stall_speed: Velocity,
    /// Level flight at the usual airspeed, which is at least 1.2 times the stall speed.
    pub cruise: LevelFlight,
    /// Level flight at a higher airspeed, by a fifth or more. The nose is lower than in cruise, and the elevator
    /// further down, or in the same place if the aircraft is only just stable. If the elevator is further up, it may
    /// have the wrong sign, or the aircraft isn't stable.
    ///
    /// The closer the two flights are, the more an error in reading this one counts. In a turn at 60 degrees of bank,
    /// it counts 3 times if this flight is a fifth faster, and 6 times if it is a tenth faster.
    pub fast: LevelFlight,
    /// The thrust with full throttle, for the air at sea level. With less throttle, it is `static_thrust * throttle^2`.
    ///
    /// This is the thrust of a propeller that isn't moving through the air. In flight it pulls less, and what is
    /// missing counts as drag.
    ///
    /// It is found best in a steady climb at the cruise airspeed with full throttle, as
    /// `weight * climb rate / airspeed / (1 - cruise throttle^2)`. The thrust of the aircraft held still on the ground
    /// is a first guess. An Aerosonde's is 82 N, and 66 N fits its flight.
    ///
    /// If in doubt, take less. With too much, the aircraft climbs too steeply at first, and gets slower than it should
    /// until it has learned that.
    pub static_thrust: Force,
    /// How far each control surface goes to either side.
    pub surface_limit: Angle,
    /// The torque of the ailerons at `surface_limit`, at the cruise airspeed. It rolls the aircraft to the right.
    ///
    /// All three torques can be taken from a model of the aircraft, or from a flight: the inertia times the change of
    /// the angular acceleration right after the surface has moved.
    pub aileron_torque: Vec3<Body, TorqueVector>,
    /// The torque of the elevator at `surface_limit`, at the cruise airspeed. It pushes the nose down, so its second
    /// number is negative.
    pub elevator_torque: Vec3<Body, TorqueVector>,
    /// The torque of the rudder at `surface_limit`, at the cruise airspeed. It yaws the nose to the left, so its third
    /// number is negative.
    pub rudder_torque: Vec3<Body, TorqueVector>,
}

/// How quickly a [`FixedWing`] gets to where it should be.
///
/// The attitude controller has to be faster than all of these: the aircraft must bank before it can turn, and lift its
/// nose before it can climb. An Aerosonde flies well with 2, 4, 3 and 6 s. Shorter times make it quicker, and let noise
/// in the airspeed and the height move the throttle and the elevator more: twice as much with half the time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedWingResponse {
    /// An error of the course shrinks to about a third in this time. The distance to an orbit grows with it.
    pub course_time: Time,
    /// An error of the height shrinks to about a third in this time, if the motor has the power.
    pub height_time: Time,
    /// An error of the airspeed shrinks to about a third in this time, if the motor has the power.
    pub airspeed_time: Time,
    /// The time over which the aircraft learns its drag and its pitch, where they aren't as its properties say.
    pub learning_time: Time,
    /// How much more climb is asked for at once, for each m/s that was asked for before and didn't come. Zero or more.
    ///
    /// With zero, the aircraft goes up and down with the air, and only makes up for the height that this costs. The
    /// larger the number, the better it holds its climb rate in gusts, until the nose begins to swing.
    pub climb_gain: f64,
}

/// The control of a fixed-wing aircraft with ailerons, an elevator, a rudder and one propeller. The [module](self) has
/// the steps and an example.
///
/// It keeps its airspeed first. Asked to climb faster than the motor allows, or to turn tighter than the wing can carry
/// it, it climbs and turns as well as it can without getting too slow. That takes a motor that works.
///
/// The thrust in its [`AttitudeThrust`] is that of a propeller standing still. For an Aerosonde in cruise it is 40 N,
/// of which the aircraft feels 11 N.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixedWing {
    /// The dynamic pressure at the cruise airspeed, in Pa.
    cruise_pressure: f64,
    /// The dynamic pressure at the least airspeed that is believed, in Pa.
    least_reading: f64,
    turn: TurnControl,
    energy: EnergyControl,
    surfaces: Surfaces,
}

impl FixedWing {
    /// The control of an aircraft with these `properties`, which gets to where it should be as `response` says.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Setting`] that names the number that can't work:
    ///
    /// - one that is not finite, or not more than zero where it has to be,
    /// - a cruise airspeed below 1.2 times the stall speed,
    /// - a throttle above 1 in level flight,
    /// - a `fast` flight that isn't faster than the one in cruise, or in which the nose isn't lower, or in which the
    ///   elevator is further up,
    /// - a surface that turns the aircraft the other way than [`FixedWingActuators`] says.
    pub fn new(properties: &FixedWingProperties, response: &FixedWingResponse) -> Result<Self, ControlFault> {
        check_that_all_are_usable(properties, response)?;
        check_that_it_can_fly(properties)?;
        check_that_the_surfaces_turn_it_the_right_way(properties)?;
        let stall_pressure = sea_level_pressure(properties.stall_speed);
        Ok(Self {
            cruise_pressure: sea_level_pressure(properties.cruise.airspeed),
            least_reading: LEAST_READING * LEAST_READING * stall_pressure,
            turn: TurnControl::new(stall_pressure, response),
            energy: EnergyControl::new(properties, response)?,
            surfaces: Surfaces::new(properties)?,
        })
    }

    /// The least airspeed that the aircraft is flown at in the air at this `height`: 1.2 times the stall speed there. A
    /// command with a lower one is flown at this one.
    ///
    /// The thinner the air, the faster the aircraft must fly: an Aerosonde at 21.0 m/s at sea level, and at 25.7 m/s
    /// at a height of 4 km.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault::Navigation`] for a height that the [`standard_atmosphere`] doesn't have. The three
    /// methods below do too.
    pub fn min_airspeed(&self, height: Length) -> Result<Velocity, ControlFault> {
        Ok(meters_per_second(self.energy.least_airspeed(density_at(height)?)))
    }

    /// The highest airspeed that the motor can hold in level flight at this `height`, with a twentieth of its thrust to
    /// spare. A command with a higher one is flown as fast as the motor can.
    ///
    /// Where this is less than [`min_airspeed`](Self::min_airspeed), the air is too thin for the aircraft.
    ///
    /// # Errors
    ///
    /// Those of [`min_airspeed`](Self::min_airspeed).
    pub fn max_airspeed(&self, height: Length) -> Result<Velocity, ControlFault> {
        Ok(meters_per_second(self.energy.highest_airspeed(density_at(height)?)))
    }

    /// How fast the aircraft can climb at this `airspeed` and `height` for as long as it likes, with a twentieth of its
    /// thrust to spare. It is below zero for an airspeed that the motor can't hold.
    ///
    /// On a steeper path, the aircraft keeps its airspeed and falls behind the height.
    ///
    /// # Errors
    ///
    /// Those of [`min_airspeed`](Self::min_airspeed).
    pub fn max_climb_rate(&self, airspeed: Velocity, height: Length) -> Result<Velocity, ControlFault> {
        let climb_rate = self.energy.highest_climb_rate(airspeed.value, density_at(height)?);
        Ok(meters_per_second(climb_rate))
    }

    /// How fast the aircraft can descend at this `airspeed` and `height` without getting faster. It is a positive
    /// number.
    ///
    /// It descends with the throttle closed then, and counts on 80 % of the drag that its properties give, since a real
    /// propeller may brake less.
    ///
    /// # Errors
    ///
    /// Those of [`min_airspeed`](Self::min_airspeed).
    pub fn max_descent_rate(&self, airspeed: Velocity, height: Length) -> Result<Velocity, ControlFault> {
        let descent_rate = self.energy.highest_descent_rate(airspeed.value, density_at(height)?);
        Ok(meters_per_second(descent_rate))
    }

    /// Straight and level flight at this `airspeed`, for the air at sea level, as the two flights in the properties give
    /// it. A flight that starts in the air can start like this.
    ///
    /// Above the airspeed that the motor can hold, the throttle is 1.
    pub fn level_flight(&self, airspeed: Velocity) -> LevelFlight {
        let dynamic_pressure = sea_level_pressure(airspeed);
        let (pitch, throttle) = self.energy.level_flight(dynamic_pressure);
        LevelFlight {
            airspeed,
            pitch: Angle::new::<angle::radian>(pitch),
            elevator: Angle::new::<angle::radian>(self.surfaces.level_elevator(dynamic_pressure)),
            throttle,
        }
    }

    /// How the air comes at the aircraft, as its sensor says, or as in cruise without a reading.
    fn airflow(&self, now: &FlightState) -> Result<Airflow, ControlFault> {
        let density = density_at(now.height)?;
        let believed = self.believed_reading(now, density);
        let dynamic_pressure = believed.unwrap_or(self.cruise_pressure);
        Ok(Airflow {
            density,
            dynamic_pressure,
            airspeed: airspeed_at(dynamic_pressure, density),
            is_measured: believed.is_ok(),
        })
    }

    /// The dynamic pressure that the airspeed sensor read, in Pa, if the aircraft can fly like that in air of this
    /// `density`.
    fn believed_reading(&self, now: &FlightState, density: f64) -> Result<f64, ControlFault> {
        let reading = now.dynamic_pressure.ok_or(ControlFault::AirspeedMissing)?.value;
        let highest_reading = self.energy.pressure_in_the_fastest_dive(density);
        if reading.is_finite() && (self.least_reading..=highest_reading).contains(&reading) {
            Ok(reading)
        } else {
            Err(ControlFault::AirspeedNotBelieved)
        }
    }

    /// What the attitude controller should do for a bank and a pitch in rad and a thrust in N. `elapsed` is the time until
    /// the next call, in s.
    fn with_this_attitude(
        &self,
        bank: f64,
        pitch: f64,
        thrust: f64,
        now: &FlightState,
        air: &Airflow,
        elapsed: f64,
    ) -> AttitudeThrust {
        // The aircraft turns with the bank that it has, and not yet with the one that it should have.
        let heading_rate = turn::heading_rate(self.present_bank(now, air), air);
        // An aircraft has no heading of its own to want, so it gets the present one. The attitude is held until the
        // next call, though, and the aircraft turns on. So it is the heading in the middle of that time: with the one
        // at its start, the rudder would hold the turn back.
        let heading = now.attitude.roll_pitch_heading().heading.value + heading_rate * elapsed / 2.0;
        let attitude = Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::new::<angle::radian>(bank),
            pitch: Angle::new::<angle::radian>(pitch),
            heading: Angle::new::<angle::radian>(heading),
        });
        let turning =
            Vec3::<Ltp, AngularRate>::north_east_down::<angular_velocity::radian_per_second>(0.0, 0.0, heading_rate);
        AttitudeThrust {
            attitude,
            rate: attitude.inverse() * turning,
            thrust: Force::new::<force::newton>(thrust),
        }
    }

    /// The bank that the aircraft has now, in rad, but no more than the largest in which the wing can carry it. Beyond
    /// that it sinks and hardly turns faster, so more bank needs no more elevator and rudder.
    fn present_bank(&self, now: &FlightState, air: &Airflow) -> f64 {
        let most = self.turn.most_bank(air);
        now.attitude.roll_pitch_heading().roll.value.clamp(-most, most)
    }
}

impl Vehicle for FixedWing {
    type Command = CourseSpeedHeight;
    type Actuators = FixedWingActuators;

    fn attitude_and_thrust(
        &mut self,
        command: &CourseSpeedHeight,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        check_that_all_are_finite(command, now)?;
        let elapsed = elapsed.get::<time::second>();
        let air = self.airflow(now)?;
        let bank = self.turn.bank(command, now, &air);
        // On a copy, since a vehicle that fails must stay as it was.
        let mut energy = self.energy;
        let most_thrust = energy.full_thrust(air.density);
        let (pitch, thrust) = energy.pitch_and_thrust(command, now, &air, bank, most_thrust, elapsed)?;
        self.energy = energy;

        Ok(self.with_this_attitude(bank, pitch, thrust, now, &air, elapsed))
    }

    fn allocate(
        &mut self,
        demand: &TorqueThrust,
        now: &FlightState,
    ) -> Result<Allocated<FixedWingActuators>, ControlFault> {
        let air = self.airflow(now)?;
        let load = 1.0 / libm::cos(self.present_bank(now, &air));
        let (angles, missing_torque) = self.surfaces.allocate(demand.torque.si(), load, &air)?;
        let throttle = self.energy.throttle(demand.thrust.get::<force::newton>(), &air)?;
        let [aileron, elevator, rudder] = angles.map(Angle::new::<angle::radian>).into();
        Ok(Allocated {
            actuators: FixedWingActuators {
                elevator,
                aileron,
                rudder,
                throttle,
            },
            missing_torque: Vec3::from_si(missing_torque),
        })
    }

    /// 80 % of what the aircraft can do in steady flight at this `airspeed` and `height`, in still air. It is zero
    /// below the stall speed there, and for an airspeed that is negative or not a number.
    ///
    /// Higher up the wing carries less: in 1 km, an Aerosonde at 25 m/s turns 12 % slower than at sea level.
    ///
    /// **An orbit that takes this whole rate can be flown, but not exactly**, because little is left to correct the
    /// course with, above all on the way into the circle. The status shows no failure. So give an orbit more room.
    ///
    /// A simulated Aerosonde flew one turn at sea level in still air, after a line that leads onto the circle, with
    /// each path law and attitude controller. At its cruise speed of 25 m/s, it was off the smallest orbit by up to
    /// 11 m RMS, and by up to 3 m with twice the radius. The turns after the first are closer. Faster, it needs more
    /// room: at 31.5 m/s, it was off the smallest orbit by up to 24 m.
    fn max_course_rate(&self, airspeed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        let density = density_at(height)?;
        // An airspeed that is negative or not a number becomes zero here.
        let dynamic_pressure = pressure_at(airspeed.value.max(0.0), density).max(self.least_reading);
        let air = Airflow {
            density,
            dynamic_pressure,
            airspeed: airspeed_at(dynamic_pressure, density),
            is_measured: true,
        };
        let most = turn::heading_rate(self.turn.most_bank(&air), &air);
        Ok(AngularVelocity::new::<angular_velocity::radian_per_second>(
            PART_OF_COURSE_RATE * most,
        ))
    }

    fn check_airspeed(&self, now: &FlightState) -> Result<(), ControlFault> {
        let density = density_at(now.height)?;
        self.believed_reading(now, density).map(|_| ())
    }
}

/// How the air comes at the aircraft.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Airflow {
    /// In kg/m^3.
    density: f64,
    /// In Pa, never zero.
    dynamic_pressure: f64,
    /// The true airspeed, in m/s.
    airspeed: f64,
    /// Whether the sensor says so. If not, this is the airflow in cruise.
    is_measured: bool,
}

/// The density of the air at `height`, in kg/m^3.
fn density_at(height: Length) -> Result<f64, ControlFault> {
    Ok(standard_atmosphere(height)?.density.value)
}

/// The true airspeed that has this `dynamic_pressure` in Pa in air of this `density`, in m/s.
fn airspeed_at(dynamic_pressure: f64, density: f64) -> f64 {
    libm::sqrt(2.0 * dynamic_pressure / density)
}

/// The dynamic pressure at this `airspeed` in air of this `density`, in Pa.
fn pressure_at(airspeed: f64, density: f64) -> f64 {
    density * airspeed * airspeed / 2.0
}

/// The dynamic pressure at this `airspeed` at sea level, in Pa.
fn sea_level_pressure(airspeed: Velocity) -> f64 {
    pressure_at(airspeed.value, SEA_LEVEL_DENSITY)
}

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

/// A number that changes evenly with another one.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Line {
    at_zero: f64,
    slope: f64,
}

impl Line {
    /// The line through two points, each with the number that it depends on first.
    fn through([first_x, first_y]: [f64; 2], [second_x, second_y]: [f64; 2]) -> Self {
        let slope = (second_y - first_y) / (second_x - first_x);
        Self {
            at_zero: first_y - slope * first_x,
            slope,
        }
    }

    fn at(&self, x: f64) -> f64 {
        self.at_zero + self.slope * x
    }
}

/// Refuses a number that isn't finite, and one that isn't more than zero where it has to be.
fn check_that_all_are_usable(
    properties: &FixedWingProperties,
    response: &FixedWingResponse,
) -> Result<(), ControlFault> {
    let FixedWingProperties {
        mass,
        stall_speed,
        cruise,
        fast,
        static_thrust,
        surface_limit,
        aileron_torque,
        elevator_torque,
        rudder_torque,
    } = properties;
    let FixedWingResponse {
        course_time,
        height_time,
        airspeed_time,
        learning_time,
        climb_gain,
    } = response;
    for (number, reason) in [
        (mass.value, "mass isn't a positive number"),
        (stall_speed.value, "stall_speed isn't a positive number"),
        (cruise.airspeed.value, "cruise.airspeed isn't a positive number"),
        (cruise.throttle, "cruise.throttle isn't a positive number"),
        (fast.airspeed.value, "fast.airspeed isn't a positive number"),
        (fast.throttle, "fast.throttle isn't a positive number"),
        (static_thrust.value, "static_thrust isn't a positive number"),
        (surface_limit.value, "surface_limit isn't a positive number"),
        (course_time.value, "course_time isn't a positive number"),
        (height_time.value, "height_time isn't a positive number"),
        (airspeed_time.value, "airspeed_time isn't a positive number"),
        (learning_time.value, "learning_time isn't a positive number"),
    ] {
        if !number.is_finite() || number <= 0.0 {
            return Err(ControlFault::Setting(reason));
        }
    }
    for (number, reason) in [
        (cruise.pitch.value, "cruise.pitch isn't finite"),
        (cruise.elevator.value, "cruise.elevator isn't finite"),
        (fast.pitch.value, "fast.pitch isn't finite"),
        (fast.elevator.value, "fast.elevator isn't finite"),
        (aileron_torque.si().sum(), "aileron_torque isn't finite"),
        (elevator_torque.si().sum(), "elevator_torque isn't finite"),
        (rudder_torque.si().sum(), "rudder_torque isn't finite"),
    ] {
        if !number.is_finite() {
            return Err(ControlFault::Setting(reason));
        }
    }
    if !climb_gain.is_finite() || *climb_gain < 0.0 {
        return Err(ControlFault::Setting("climb_gain isn't zero or more"));
    }
    Ok(())
}

/// Refuses level flights that no aircraft can fly, or none that is stable.
fn check_that_it_can_fly(properties: &FixedWingProperties) -> Result<(), ControlFault> {
    let FixedWingProperties {
        stall_speed,
        cruise,
        fast,
        ..
    } = properties;
    let reason = if cruise.airspeed < *stall_speed * LEAST_AIRSPEED {
        "cruise.airspeed is less than 1.2 times stall_speed"
    } else if fast.airspeed <= cruise.airspeed {
        "fast.airspeed isn't more than cruise.airspeed"
    } else if cruise.throttle > 1.0 {
        "cruise.throttle is more than 1"
    } else if fast.throttle > 1.0 {
        "fast.throttle is more than 1"
    } else if fast.pitch >= cruise.pitch {
        // The faster the air, the smaller the angle at which the wing carries the weight.
        "fast.pitch isn't less than cruise.pitch"
    } else if fast.elevator < cruise.elevator {
        // A stable aircraft lifts its nose if it gets faster, and the elevator has to go down to hold it. If it is only
        // just stable, both readings may be the same.
        "fast.elevator is less than cruise.elevator: check its sign, positive is down"
    } else {
        return Ok(());
    };
    Err(ControlFault::Setting(reason))
}

/// Refuses surfaces with another sign than [`FixedWingActuators`] says: the aircraft would turn away from where it
/// should.
fn check_that_the_surfaces_turn_it_the_right_way(properties: &FixedWingProperties) -> Result<(), ControlFault> {
    let reason = if properties.aileron_torque.si().x <= 0.0 {
        "aileron_torque doesn't roll the aircraft to the right"
    } else if properties.elevator_torque.si().y >= 0.0 {
        "elevator_torque doesn't push the nose down"
    } else if properties.rudder_torque.si().z >= 0.0 {
        "rudder_torque doesn't yaw the nose to the left"
    } else {
        return Ok(());
    };
    Err(ControlFault::Setting(reason))
}

/// Refuses a command or a state that isn't finite. The limits would otherwise turn it into a climb or a bank that looks
/// normal.
fn check_that_all_are_finite(command: &CourseSpeedHeight, now: &FlightState) -> Result<(), ControlError> {
    let command_is_finite = command.course.is_finite()
        && command.course_rate.is_finite()
        && command.airspeed.is_finite()
        && command.height.is_finite()
        && command.climb_rate.is_finite();
    let (velocity, attitude) = (now.velocity.si(), now.attitude.raw().coords);
    let state_is_finite = velocity.iter().chain(&attitude).all(|number| number.is_finite());
    if command_is_finite && state_is_finite {
        Ok(())
    } else {
        Err(ControlError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::{CourseSpeedHeight, FixedWing, FixedWingProperties, FixedWingResponse, GRAVITY, sea_level_pressure};
    use crate::aerosonde::{properties, response};
    use crate::{ControlFault, FlightState, TorqueThrust, Vehicle};
    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Pressure, Time, Velocity};
    use strapdown::uom::si::{angle, angular_velocity, force, length, pressure, time, torque, velocity};
    use strapdown::{Body, Ltp, Micros, RollPitchHeading, Rot, TorqueVector, Vec3, standard_atmosphere};

    /// The standard atmosphere works out a density for sea level that is 7 parts in 10^7 from 1.225 kg/m^3. That
    /// changes the thrust of the control by 3e-5 N, and all else by less.
    const ROUNDING: f64 = 1e-4;

    fn degrees(number: f64) -> Angle {
        Angle::new::<angle::degree>(number)
    }

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    fn seconds(number: f64) -> Time {
        Time::new::<time::second>(number)
    }

    fn newton_meters(roll: f64, pitch: f64, yaw: f64) -> Vec3<Body, TorqueVector> {
        Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw)
    }

    fn vehicle() -> FixedWing {
        FixedWing::new(&properties(), &response()).unwrap()
    }

    /// Straight on to the north, at sea level.
    fn straight() -> CourseSpeedHeight {
        CourseSpeedHeight {
            course: degrees(0.0),
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
            airspeed: meters_per_second(25.0),
            height: Length::new::<length::meter>(0.0),
            climb_rate: meters_per_second(0.0),
        }
    }

    /// Flight to the north at sea level through still air.
    fn flying(airspeed: f64) -> FlightState {
        FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(airspeed, 0.0, 0.0),
            attitude: Rot::from_roll_pitch_heading(RollPitchHeading {
                pitch: degrees(3.09),
                ..RollPitchHeading::default()
            }),
            rate: Vec3::zeros(),
            height: Length::new::<length::meter>(0.0),
            dynamic_pressure: Some(Pressure::new::<pressure::pascal>(sea_level_pressure(
                meters_per_second(airspeed),
            ))),
        }
    }

    fn banked(now: &FlightState, bank: f64) -> FlightState {
        let attitude: Rot<Body, Ltp> = Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: degrees(bank),
            ..now.attitude.roll_pitch_heading()
        });
        FlightState { attitude, ..*now }
    }

    /// The first command after the start: roll and pitch in degrees, and the thrust in N.
    fn first(command: &CourseSpeedHeight, now: &FlightState) -> [f64; 3] {
        let wanted = vehicle().attitude_and_thrust(command, now, seconds(0.02)).unwrap();
        let RollPitchHeading { roll, pitch, .. } = wanted.attitude.roll_pitch_heading();
        [
            roll.get::<angle::degree>(),
            pitch.get::<angle::degree>(),
            wanted.thrust.get::<force::newton>(),
        ]
    }

    /// Between the two and beyond them, the lift stays the weight: the nose is lower the faster it flies.
    #[test]
    fn it_knows_level_flight_at_any_airspeed_from_two() {
        let level = |airspeed| vehicle().level_flight(meters_per_second(airspeed));
        for known in [properties().cruise, properties().fast] {
            let found = vehicle().level_flight(known.airspeed);
            assert!((found.pitch - known.pitch).value.abs() < 1e-12);
            assert!((found.elevator - known.elevator).value.abs() < 1e-12);
            assert!((found.throttle - known.throttle).abs() < 1e-12);
        }
        let [slow, cruise, between, fast] = [21.0, 25.0, 27.0, 30.0].map(level);
        assert!(slow.pitch > cruise.pitch && cruise.pitch > between.pitch && between.pitch > fast.pitch);
        assert!(cruise.throttle < between.throttle && between.throttle < fast.throttle);
        // Faster than its motor can fly it.
        assert_eq!(level(60.0).throttle, 1.0);
    }

    /// In thin air, the wing needs more airspeed for the same lift, and the propeller pulls less. The numbers are
    /// worked out by hand from the settings and the density: 1.225 kg/m^3 at sea level, and 0.81935 at 4000 m.
    #[test]
    fn its_airspeeds_depend_on_the_height() {
        for (height, least, most) in [(0.0, 21.0, 31.579), (4_000.0, 25.677, 31.242)] {
            let height = Length::new::<length::meter>(height);
            let slowest = vehicle().min_airspeed(height).unwrap();
            let fastest = vehicle().max_airspeed(height).unwrap();
            assert!((slowest - meters_per_second(least)).value.abs() < 1e-3, "{slowest:?}");
            assert!((fastest - meters_per_second(most)).value.abs() < 1e-3, "{fastest:?}");
        }
    }

    /// Worked out in the same way. At 25 m/s and sea level, the drag is 40.26 N and 95 % of the thrust 62.7 N. The
    /// difference lifts 107.87 N at 5.20 m/s, and 80 % of the drag lets them down at 7.46 m/s.
    #[test]
    fn it_climbs_with_the_thrust_and_descends_with_the_drag() {
        for (airspeed, height, up, down) in [
            (25.0, 0.0, 5.201, 7.464),
            (28.0, 0.0, 3.337, 10.350),
            (28.0, 4_000.0, 2.011, 7.100),
        ] {
            let (airspeed, height) = (meters_per_second(airspeed), Length::new::<length::meter>(height));
            let climb = vehicle().max_climb_rate(airspeed, height).unwrap();
            let descent = vehicle().max_descent_rate(airspeed, height).unwrap();
            assert!((climb - meters_per_second(up)).value.abs() < 1e-3, "{climb:?}");
            assert!((descent - meters_per_second(down)).value.abs() < 1e-3, "{descent:?}");
        }
    }

    /// At its fastest, the motor has nothing left to climb with. Faster than that, the aircraft would sink.
    #[test]
    fn it_does_not_climb_at_its_fastest() {
        let height = Length::new::<length::meter>(1_000.0);
        let fastest = vehicle().max_airspeed(height).unwrap();
        let climb = |airspeed| vehicle().max_climb_rate(airspeed, height).unwrap().value;
        assert!(climb(fastest).abs() < 1e-9);
        assert!(climb(fastest + meters_per_second(1.0)) < 0.0);
    }

    /// A strong motor could pull it up more steeply than the control ever asks for.
    #[test]
    fn it_never_climbs_or_descends_more_steeply_than_30_degrees() {
        let strong = FixedWingProperties {
            static_thrust: Force::new::<force::newton>(660.0),
            ..properties()
        };
        let vehicle = FixedWing::new(&strong, &response()).unwrap();
        let (airspeed, height) = (meters_per_second(25.0), Length::default());
        assert_eq!(vehicle.max_climb_rate(airspeed, height), Ok(airspeed * 0.5));
        assert_eq!(vehicle.max_descent_rate(airspeed, height), Ok(airspeed * 0.5));
    }

    #[test]
    fn it_knows_nothing_of_a_height_without_air() {
        let (airspeed, space) = (meters_per_second(25.0), Length::new::<length::kilometer>(100.0));
        let vehicle = vehicle();
        for answer in [
            vehicle.min_airspeed(space),
            vehicle.max_airspeed(space),
            vehicle.max_climb_rate(airspeed, space),
            vehicle.max_descent_rate(airspeed, space),
        ] {
            assert!(matches!(answer, Err(ControlFault::Navigation(_))), "{answer:?}");
        }
        let course_rate = vehicle.max_course_rate(airspeed, space);
        assert!(
            matches!(course_rate, Err(ControlFault::Navigation(_))),
            "{course_rate:?}"
        );
    }

    #[test]
    fn a_level_flight_gives_its_own_numbers_back() {
        for (airspeed, flight) in [(25.0, properties().cruise), (30.0, properties().fast)] {
            let command = CourseSpeedHeight {
                airspeed: meters_per_second(airspeed),
                ..straight()
            };
            let now = flying(airspeed);
            let mut vehicle = vehicle();
            let wanted = vehicle.attitude_and_thrust(&command, &now, seconds(0.02)).unwrap();
            let demand = TorqueThrust {
                torque: Vec3::zeros(),
                thrust: wanted.thrust,
            };
            let actuators = vehicle.allocate(&demand, &now).unwrap().actuators;
            let pitch = wanted.attitude.roll_pitch_heading().pitch;
            assert!((pitch - flight.pitch).abs() < degrees(1e-9));
            // To 1 part in 500 000, as `DEMAND_OVER_EFFORT` says.
            assert!((actuators.elevator - flight.elevator).abs() < degrees(1e-4));
            assert!((actuators.throttle - flight.throttle).abs() < ROUNDING);
        }
    }

    #[test]
    fn it_banks_for_the_course_and_for_its_rate() {
        // 10 degrees off with a `course_time` of 2 s is 5 degrees/s.
        let rate = AngularVelocity::new::<angular_velocity::degree_per_second>(5.0);
        let expected = libm::atan(25.0 * rate.value / GRAVITY).to_degrees();
        let turning = CourseSpeedHeight {
            course_rate: rate,
            ..straight()
        };
        let to_the_right = CourseSpeedHeight {
            course: degrees(10.0),
            ..straight()
        };
        // The short way round is to the left.
        let to_the_left = CourseSpeedHeight {
            course: degrees(350.0),
            ..straight()
        };
        assert!((first(&turning, &flying(25.0))[0] - expected).abs() < ROUNDING);
        assert!((first(&to_the_right, &flying(25.0))[0] - expected).abs() < ROUNDING);
        assert!((first(&to_the_left, &flying(25.0))[0] + expected).abs() < ROUNDING);
    }

    #[test]
    fn it_banks_more_if_the_nose_points_beside_the_course() {
        let rate = AngularVelocity::new::<angular_velocity::degree_per_second>(5.0);
        let turning = CourseSpeedHeight {
            course_rate: rate,
            ..straight()
        };
        // From 60 degrees on, it counts as 60 degrees.
        for (heading, across) in [(30.0, libm::cos(30.0_f64.to_radians())), (60.0, 0.5), (100.0, 0.5)] {
            let now = FlightState {
                attitude: Rot::from_roll_pitch_heading(RollPitchHeading {
                    heading: degrees(heading),
                    ..RollPitchHeading::default()
                }),
                ..flying(25.0)
            };
            let expected = libm::atan(25.0 * rate.value / (GRAVITY * across)).to_degrees();
            assert!(
                (first(&turning, &now)[0] - expected).abs() < ROUNDING,
                "{heading} degrees"
            );
        }
    }

    #[test]
    fn it_banks_no_further_than_the_wing_can_carry_it() {
        let turning = CourseSpeedHeight {
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(10.0),
            ..straight()
        };
        // At 25 m/s the wing carries (25 / 17.5)^2 = 2.04 times the weight, at its stall speed once, and below that
        // less.
        let most = libm::acos((17.5_f64 / 25.0).powi(2)).to_degrees();
        assert!((first(&turning, &flying(25.0))[0] - most).abs() < ROUNDING);
        assert!(first(&turning, &flying(17.5))[0].abs() < 1e-5);
        assert_eq!(first(&turning, &flying(15.0))[0], 0.0);
        // A path gets 80 % of that.
        let expected = 0.8 * GRAVITY * libm::tan(most.to_radians()) / 25.0;
        assert!((max_course_rate(25.0, 0.0) - expected).abs() < ROUNDING);
        for airspeed in [0.0, 17.0, -25.0, f64::NAN] {
            assert_eq!(max_course_rate(airspeed, 0.0), 0.0, "{airspeed} m/s");
        }
    }

    /// In rad/s, at an airspeed in m/s and a height in metres.
    fn max_course_rate(airspeed: f64, height: f64) -> f64 {
        let height = Length::new::<length::meter>(height);
        let rate = vehicle().max_course_rate(meters_per_second(airspeed), height);
        rate.unwrap().get::<angular_velocity::radian_per_second>()
    }

    /// In 4 km, the air has a density of 0.8191 kg/m^3. So at 28 m/s, the wing carries 28^2 * 0.8191 / (17.5^2 * 1.225)
    /// = 1.712 times the weight, and the tightest turn has a radius of 28^2 / (g * sqrt(1.712^2 - 1)) = 57.5 m. At sea
    /// level, it is 33.9 m.
    #[test]
    fn it_turns_slower_in_thin_air() {
        for (height, tightest) in [(0.0, 33.9), (4_000.0, 57.5)] {
            let radius = 28.0 / (max_course_rate(28.0, height) / 0.8);
            assert!((radius - tightest).abs() < 0.05, "{radius} m at {height} m");
        }
        // It stalls at 21.4 m/s there.
        assert_eq!(max_course_rate(21.0, 4_000.0), 0.0);
        assert!(max_course_rate(21.0, 0.0) > 0.0);
    }

    #[test]
    fn it_climbs_for_the_height_and_for_the_climb_rate() {
        // 8 m too low with a `height_time` of 4 s is 2 m/s.
        let expected = 3.09 + libm::asin(2.0 / 25.0).to_degrees();
        let climbing = CourseSpeedHeight {
            climb_rate: meters_per_second(2.0),
            ..straight()
        };
        let higher = CourseSpeedHeight {
            height: Length::new::<length::meter>(8.0),
            ..straight()
        };
        assert!((first(&climbing, &flying(25.0))[1] - expected).abs() < ROUNDING);
        assert!((first(&higher, &flying(25.0))[1] - expected).abs() < ROUNDING);
    }

    #[test]
    fn it_gets_the_power_that_the_airspeed_takes() {
        let faster = CourseSpeedHeight {
            airspeed: meters_per_second(26.0),
            ..straight()
        };
        // The power over the weight is the change of V^2 / 2g over the `airspeed_time` of 3 s. As a thrust, it is that
        // times weight / airspeed.
        let power = (26.0_f64.powi(2) - 25.0_f64.powi(2)) / (2.0 * GRAVITY * 3.0);
        let more = first(&faster, &flying(25.0))[2] - first(&straight(), &flying(25.0))[2];
        assert!((more - 11.0 * GRAVITY / 25.0 * power).abs() < ROUNDING, "{more}");
    }

    /// The nose is still up from a climb at 3 m/s, though level flight is asked for.
    fn still_climbing() -> FlightState {
        FlightState {
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(25.0, 0.0, -3.0),
            ..flying(25.0)
        }
    }

    #[test]
    fn the_climb_that_is_left_gets_its_power_with_and_without_a_reading() {
        // As a thrust, a climb rate is that times weight / airspeed.
        let expected = 11.0 * GRAVITY / 25.0 * 3.0;
        for dynamic_pressure in [flying(25.0).dynamic_pressure, None] {
            let [climbing, level] = [still_climbing(), flying(25.0)].map(|now| FlightState {
                dynamic_pressure,
                ..now
            });
            let more = first(&straight(), &climbing)[2] - first(&straight(), &level)[2];
            assert!((more - expected).abs() < ROUNDING, "{dynamic_pressure:?}: {more}");
        }
    }

    /// The aircraft climbs on with just the power that it got for that, so there is no more drag than it thought.
    #[test]
    fn the_power_for_the_climb_that_is_left_teaches_no_drag() {
        let mut vehicle = vehicle();
        let mut next_thrust = || {
            let wanted = vehicle.attitude_and_thrust(&straight(), &still_climbing(), seconds(0.02));
            wanted.unwrap().thrust.value
        };
        let (before, after) = (next_thrust(), next_thrust());
        assert!((after - before).abs() < ROUNDING, "{before} and then {after}");
    }

    #[test]
    fn it_climbs_through_the_air_and_not_over_the_ground() {
        // 25 m/s through the air, with a wind of 6.25 m/s from behind.
        let now = FlightState {
            velocity: flying(31.25).velocity,
            ..flying(25.0)
        };
        let climbing = CourseSpeedHeight {
            climb_rate: meters_per_second(2.0),
            ..straight()
        };
        let [_, level_pitch, level_thrust] = first(&straight(), &now);
        let [_, pitch, thrust] = first(&climbing, &now);
        assert!((pitch - level_pitch - libm::asin(2.0 / 25.0).to_degrees()).abs() < ROUNDING);
        assert!((thrust - level_thrust - 11.0 * GRAVITY / 25.0 * 2.0).abs() < ROUNDING);
    }

    /// The drag, the least airspeed and the torque of the surfaces are those of the dynamic pressure. The true airspeed
    /// is 16 % higher in 3 km than at sea level.
    #[test]
    fn the_same_dynamic_pressure_is_the_same_flight_at_any_height() {
        let [low, high] = [0.0, 3_000.0].map(|height| {
            let height = Length::new::<length::meter>(height);
            let now = FlightState { height, ..flying(21.0) };
            // At 1.2 times the stall speed, which is the least airspeed that is flown, there is nothing to speed up.
            let command = CourseSpeedHeight {
                airspeed: meters_per_second(0.0),
                height,
                ..straight()
            };
            let demand = TorqueThrust {
                torque: newton_meters(5.0, 1.0, 1.0),
                thrust: Force::new::<force::newton>(0.0),
            };
            let actuators = vehicle().allocate(&demand, &now).unwrap().actuators;
            let angles = [actuators.aileron, actuators.elevator, actuators.rudder];
            (
                first(&command, &now)[2],
                angles.map(|angle| angle.get::<angle::degree>()),
            )
        });
        assert!((low.0 - high.0).abs() < ROUNDING, "{low:?} and {high:?}");
        for (low, high) in low.1.into_iter().zip(high.1) {
            assert!((low - high).abs() < ROUNDING, "{low} and {high} degrees");
        }
    }

    #[test]
    fn it_takes_more_throttle_in_thinner_air() {
        let throttle = |height| {
            let demand = TorqueThrust {
                torque: Vec3::zeros(),
                thrust: Force::new::<force::newton>(33.0),
            };
            let now = FlightState { height, ..flying(25.0) };
            vehicle().allocate(&demand, &now).unwrap().actuators.throttle
        };
        let [low, high] = [0.0, 3_000.0].map(Length::new::<length::meter>);
        let density = standard_atmosphere(high).unwrap().density.value;
        // Half of the 66 N of full throttle, and more than that where the air is thinner.
        assert!((throttle(low) - 0.5_f64.sqrt()).abs() < ROUNDING);
        assert!((throttle(high) - (0.5 * 1.225 / density).sqrt()).abs() < ROUNDING);
    }

    #[test]
    fn it_dives_no_steeper_than_30_degrees() {
        let far_below = CourseSpeedHeight {
            airspeed: meters_per_second(40.0),
            height: Length::new::<length::meter>(-1_000.0),
            ..straight()
        };
        // The nose is above the path by the angle of attack.
        assert!((first(&far_below, &flying(25.0))[1] - (3.09 - 30.0)).abs() < ROUNDING);
    }

    #[test]
    fn it_does_not_climb_to_get_slower() {
        let slower = CourseSpeedHeight {
            airspeed: meters_per_second(21.0),
            ..straight()
        };
        // So quick that the closed throttle alone can't do it.
        let response = FixedWingResponse {
            airspeed_time: seconds(1.0),
            ..response()
        };
        let mut vehicle = FixedWing::new(&properties(), &response).unwrap();
        let wanted = vehicle
            .attitude_and_thrust(&slower, &flying(30.0), seconds(0.02))
            .unwrap();
        let pitch = wanted.attitude.roll_pitch_heading().pitch;
        assert!((pitch - properties().fast.pitch).abs() < degrees(ROUNDING), "{pitch:?}");
    }

    #[test]
    fn it_lifts_its_nose_in_a_turn() {
        let turning = CourseSpeedHeight {
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(GRAVITY / 25.0),
            ..straight()
        };
        // At 30 m/s, the wing needs (25 / 30)^2 of the angle for the same lift. At 25 m/s, one weight more takes this:
        let for_one_weight = (3.09 - 1.38) / (1.0 - (25.0_f64 / 30.0).powi(2));
        // At 45 degrees it carries 1.41 weights, and the angle of attack is tilted by 45 degrees.
        let angle_of_attack = 3.09 + for_one_weight * (2.0_f64.sqrt() - 1.0);
        let expected = angle_of_attack / 2.0_f64.sqrt();
        let [bank, pitch, _] = first(&turning, &flying(25.0));
        assert!((bank - 45.0).abs() < ROUNDING);
        assert!((pitch - expected).abs() < ROUNDING, "{pitch} instead of {expected}");
    }

    /// The aircraft is asked to climb at 3 m/s, and doesn't climb at all. With a gain of 2, the next call asks for a path
    /// that climbs at 3 + 2 * 3 = 9 m/s.
    #[test]
    fn it_answers_a_climb_that_did_not_come_at_once() {
        let climbing = CourseSpeedHeight {
            climb_rate: meters_per_second(3.0),
            ..straight()
        };
        let mut vehicle = vehicle();
        let mut pitch = || {
            let wanted = vehicle.attitude_and_thrust(&climbing, &flying(25.0), seconds(0.02));
            let angles = wanted.unwrap().attitude.roll_pitch_heading();
            angles.pitch.get::<angle::degree>()
        };
        let path = |climb: f64| 3.09 + libm::asin(climb / 25.0).to_degrees();
        assert!((pitch() - path(3.0)).abs() < ROUNDING);
        // It has begun to learn, too: up to 0.023 degrees in a step, as below.
        assert!((pitch() - path(9.0)).abs() < 0.03);
    }

    /// For a minute, the aircraft is asked to climb and stays where it is, as in a strong downdraught.
    #[test]
    fn it_learns_only_so_much() {
        let climbing = CourseSpeedHeight {
            climb_rate: meters_per_second(3.0),
            ..straight()
        };
        // What it has learned shows alone if it doesn't answer the last call at once.
        let response = FixedWingResponse {
            climb_gain: 0.0,
            ..response()
        };
        let mut vehicle = FixedWing::new(&properties(), &response).unwrap();
        for _ in 0..3_000 {
            vehicle
                .attitude_and_thrust(&climbing, &flying(25.0), seconds(0.02))
                .unwrap();
        }
        let level = vehicle
            .attitude_and_thrust(&straight(), &flying(25.0), seconds(0.02))
            .unwrap();
        // With 5 degrees and a quarter of the static thrust learned, the motor can still hold the height. An integral
        // stops before the step that would take it past its limit. A step is no more than
        // 3 m/s / 25 m/s * 0.02 s / 6 s = 0.023 degrees, and 3 m/s * 107.9 N / 25 m/s * 0.02 s / 6 s = 0.043 N.
        let pitch = level.attitude.roll_pitch_heading().pitch;
        assert!((pitch - degrees(3.09 + 5.0)).abs() < degrees(0.023), "{pitch:?}");
        let expected = 66.0 * (0.781_f64.powi(2) + 0.25);
        assert!((level.thrust.value - expected).abs() < 0.043, "{:?}", level.thrust);
    }

    #[test]
    fn a_reading_that_is_too_low_counts_as_none() {
        let turning = CourseSpeedHeight {
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(10.0),
            airspeed: meters_per_second(30.0),
            ..straight()
        };
        let without = FlightState {
            dynamic_pressure: None,
            ..flying(25.0)
        };
        let [bank, _, thrust] = first(&turning, &without);
        assert!((bank - 30.0).abs() < ROUNDING);
        // It holds the power of cruise, and doesn't try to get faster.
        let in_cruise = first(&straight(), &flying(25.0))[2];
        assert!((thrust - in_cruise).abs() < ROUNDING);
        // 60 % of the stall speed is 10.5 m/s.
        for reading in [0.0, 10.4, f64::NAN] {
            let now = FlightState {
                dynamic_pressure: flying(reading).dynamic_pressure,
                ..without
            };
            assert_eq!(first(&turning, &now), first(&turning, &without), "{reading} m/s");
        }
        let slow = FlightState {
            dynamic_pressure: flying(10.6).dynamic_pressure,
            ..without
        };
        assert_eq!(first(&turning, &slow)[0], 0.0);
    }

    /// It believes 60 % of the stall speed and more, which is 10.5 m/s, and up to 44.1 m/s. The drag of the two flights
    /// is 66 N * 0.781^2 = 40.3 N at 383 Pa and 66 N * 0.928^2 = 56.8 N at 551 Pa. So it grows by 0.0984 N for each Pa,
    /// and at 1192 Pa it is 119.9 N: the thrust of 66 N, and half the weight of 107.9 N.
    #[test]
    fn it_says_why_it_flies_without_a_reading() {
        let check = |dynamic_pressure| {
            vehicle().check_airspeed(&FlightState {
                dynamic_pressure,
                ..flying(25.0)
            })
        };
        assert_eq!(check(None), Err(ControlFault::AirspeedMissing));
        for (airspeed, expected) in [
            (0.0, Err(ControlFault::AirspeedNotBelieved)),
            (10.4, Err(ControlFault::AirspeedNotBelieved)),
            (f64::NAN, Err(ControlFault::AirspeedNotBelieved)),
            (10.6, Ok(())),
            (25.0, Ok(())),
            (44.0, Ok(())),
            (44.2, Err(ControlFault::AirspeedNotBelieved)),
            (f64::INFINITY, Err(ControlFault::AirspeedNotBelieved)),
        ] {
            assert_eq!(check(flying(airspeed).dynamic_pressure), expected, "{airspeed} m/s");
        }
    }

    /// In 4 km, the thrust is 66 N * 0.8194 / 1.225 = 44.1 N, and half the weight 53.9 N. The drag is 98.1 N at 970 Pa.
    #[test]
    fn it_believes_less_dynamic_pressure_in_thin_air() {
        let check = |dynamic_pressure| {
            vehicle().check_airspeed(&FlightState {
                height: Length::new::<length::meter>(4_000.0),
                dynamic_pressure: Some(Pressure::new::<pressure::pascal>(dynamic_pressure)),
                ..flying(25.0)
            })
        };
        assert_eq!(check(965.0), Ok(()));
        assert_eq!(check(975.0), Err(ControlFault::AirspeedNotBelieved));
    }

    /// If the drag doesn't grow with the airspeed, there is no fastest dive.
    #[test]
    fn it_believes_any_high_reading_if_it_knows_of_no_fastest_flight() {
        let mut properties = properties();
        properties.fast.throttle = properties.cruise.throttle;
        let vehicle = FixedWing::new(&properties, &response()).unwrap();
        assert_eq!(vehicle.check_airspeed(&flying(200.0)), Ok(()));
    }

    #[test]
    fn it_wants_the_attitude_and_the_rate_of_a_coordinated_turn() {
        // The same true airspeed is a lower dynamic pressure higher up.
        for height in [0.0, 3_000.0].map(Length::new::<length::meter>) {
            let speed = meters_per_second(25.0);
            let now = FlightState {
                height,
                dynamic_pressure: Some(standard_atmosphere(height).unwrap().density * speed * speed / 2.0),
                ..banked(&flying(25.0), 30.0)
            };
            let command = CourseSpeedHeight { height, ..straight() };
            let wanted = vehicle().attitude_and_thrust(&command, &now, seconds(0.02)).unwrap();
            let expected = GRAVITY * libm::tan(30.0_f64.to_radians()) / 25.0;
            let rate = *(wanted.attitude * wanted.rate).si();
            assert!((rate - Vector3::new(0.0, 0.0, expected)).amax() < ROUNDING, "{rate:?}");
            // The heading in the middle of the 20 ms until the next command.
            let heading = wanted.attitude.roll_pitch_heading().heading.value;
            assert!((heading - 0.01 * expected).abs() < 1e-6, "{heading}");
        }
    }

    #[test]
    fn a_surface_goes_further_at_a_lower_airspeed() {
        let aileron = |airspeed| {
            let demand = TorqueThrust {
                torque: newton_meters(5.0, 0.0, 0.0),
                thrust: Force::new::<force::newton>(0.0),
            };
            let allocated = vehicle().allocate(&demand, &flying(airspeed)).unwrap();
            allocated.actuators.aileron.get::<angle::degree>()
        };
        // At half the airspeed, a surface has a quarter of the torque.
        assert!((aileron(12.5) - 4.0 * aileron(25.0)).abs() < 1e-3);
        // Below 60 % of the stall speed, the control counts on the torque that it has in cruise.
        assert_eq!(aileron(10.0), aileron(0.0));
        assert!((aileron(10.0) - aileron(25.0)).abs() < 1e-3);
    }

    #[test]
    fn a_bank_in_which_the_wing_cannot_carry_it_turns_it_no_faster() {
        let now = banked(&flying(25.0), 85.0);
        let wanted = vehicle().attitude_and_thrust(&straight(), &now, seconds(0.02)).unwrap();
        let rate = (wanted.attitude * wanted.rate).si().z;
        let most = max_course_rate(25.0, 0.0) / 0.8;
        assert!((rate - most).abs() < ROUNDING, "{rate}");
    }

    /// Without a reading, the airspeed counts as that of cruise. When the sensor comes back with another one, the
    /// aircraft hasn't slowed down in that moment, so it must not take that for drag.
    #[test]
    fn a_sensor_that_comes_back_teaches_no_drag() {
        let without = FlightState {
            dynamic_pressure: None,
            ..flying(22.0)
        };
        let mut vehicle = vehicle();
        vehicle
            .attitude_and_thrust(&straight(), &without, seconds(0.02))
            .unwrap();
        let wanted = vehicle
            .attitude_and_thrust(&straight(), &flying(22.0), seconds(0.02))
            .unwrap();
        let expected = first(&straight(), &flying(22.0))[2];
        assert!((wanted.thrust.value - expected).abs() < ROUNDING, "{:?}", wanted.thrust);
    }

    #[test]
    fn only_a_torque_that_matters_is_missing() {
        let missing = |torque| {
            let demand = TorqueThrust {
                torque,
                thrust: Force::new::<force::newton>(10.0),
            };
            vehicle().allocate(&demand, &flying(25.0)).unwrap().missing_torque
        };
        assert_eq!(missing(newton_meters(20.0, 5.0, -5.0)), Vec3::zeros());
        let much = missing(newton_meters(100.0, 0.0, 0.0));
        assert!(much.si().x > 40.0, "{much:?}");
    }

    #[test]
    fn the_throttle_stays_between_closed_and_full() {
        let throttle = |thrust| {
            let demand = TorqueThrust {
                torque: Vec3::zeros(),
                thrust: Force::new::<force::newton>(thrust),
            };
            vehicle().allocate(&demand, &flying(25.0)).unwrap().actuators.throttle
        };
        // The thrust goes from zero to 66 N.
        assert_eq!([-10.0, 80.0].map(throttle), [0.0, 1.0]);
    }

    #[test]
    fn a_number_that_is_not_finite_is_refused_and_changes_nothing() {
        let nan = f64::NAN;
        let mut vehicle = vehicle();
        vehicle
            .attitude_and_thrust(&straight(), &flying(24.0), seconds(0.02))
            .unwrap();
        let before = vehicle;
        for command in [
            CourseSpeedHeight {
                course: degrees(nan),
                ..straight()
            },
            CourseSpeedHeight {
                airspeed: meters_per_second(nan),
                ..straight()
            },
            CourseSpeedHeight {
                height: Length::new::<length::meter>(nan),
                ..straight()
            },
            CourseSpeedHeight {
                climb_rate: meters_per_second(f64::INFINITY),
                ..straight()
            },
        ] {
            assert!(
                vehicle
                    .attitude_and_thrust(&command, &flying(25.0), seconds(0.02))
                    .is_err()
            );
        }
        let lost = FlightState {
            velocity: flying(nan).velocity,
            ..flying(25.0)
        };
        let [nowhere, too_low, too_high] = [nan, -1_001.0, 20_001.0].map(|height| FlightState {
            height: Length::new::<length::meter>(height),
            ..flying(25.0)
        });
        for now in [lost, nowhere, too_low, too_high] {
            assert!(vehicle.attitude_and_thrust(&straight(), &now, seconds(0.02)).is_err());
        }
        for elapsed in [0.0, -0.02, nan] {
            assert!(
                vehicle
                    .attitude_and_thrust(&straight(), &flying(25.0), seconds(elapsed))
                    .is_err()
            );
        }
        for (torque, thrust) in [(newton_meters(nan, 0.0, 0.0), 0.0), (Vec3::zeros(), nan)] {
            let demand = TorqueThrust {
                torque,
                thrust: Force::new::<force::newton>(thrust),
            };
            assert!(vehicle.allocate(&demand, &flying(25.0)).is_err());
        }
        assert_eq!(vehicle, before);
    }

    /// If an aircraft is only just stable, its elevator hardly moves between the two flights.
    #[test]
    fn the_same_elevator_in_both_level_flights_is_accepted() {
        let mut properties = properties();
        properties.fast.elevator = properties.cruise.elevator;
        assert!(FixedWing::new(&properties, &response()).is_ok());
    }

    #[test]
    fn a_setting_that_cannot_work_is_refused_by_name() {
        type Change = fn(&mut FixedWingProperties, &mut FixedWingResponse);
        let cases: [(Change, &str); 18] = [
            (|aircraft, _| aircraft.mass = -aircraft.mass, "mass"),
            (
                |aircraft, _| aircraft.stall_speed = meters_per_second(0.0),
                "stall_speed",
            ),
            (
                |aircraft, _| aircraft.stall_speed = meters_per_second(21.0),
                "cruise.airspeed",
            ),
            (
                |aircraft, _| aircraft.fast.airspeed = aircraft.cruise.airspeed,
                "fast.airspeed",
            ),
            (|aircraft, _| aircraft.cruise.pitch = degrees(f64::NAN), "cruise.pitch"),
            (|aircraft, _| aircraft.fast.throttle = 1.1, "fast.throttle"),
            (|aircraft, _| aircraft.fast.pitch = aircraft.cruise.pitch, "fast.pitch"),
            (
                |aircraft, _| aircraft.fast.elevator = aircraft.cruise.elevator - degrees(1.0),
                "fast.elevator",
            ),
            // Both with the sign of an elevator that is positive when it is up.
            (
                |aircraft, _| {
                    aircraft.cruise.elevator = -aircraft.cruise.elevator;
                    aircraft.fast.elevator = -aircraft.fast.elevator;
                },
                "fast.elevator",
            ),
            (|aircraft, _| aircraft.static_thrust *= f64::INFINITY, "static_thrust"),
            (|aircraft, _| aircraft.surface_limit = degrees(0.0), "surface_limit"),
            (
                |aircraft, _| aircraft.aileron_torque = newton_meters(-54.3, 0.0, 0.0),
                "aileron_torque",
            ),
            (
                |aircraft, _| aircraft.elevator_torque = newton_meters(0.0, 20.7, 0.0),
                "elevator_torque",
            ),
            (
                |aircraft, _| aircraft.rudder_torque = newton_meters(0.0, 0.0, 22.0),
                "rudder_torque",
            ),
            (|_, response| response.course_time = seconds(0.0), "course_time"),
            (
                |_, response| response.learning_time = seconds(f64::NAN),
                "learning_time",
            ),
            (|_, response| response.climb_gain = -1.0, "climb_gain"),
            (|_, response| response.climb_gain = f64::NAN, "climb_gain"),
        ];
        for (change, name) in cases {
            let (mut properties, mut response) = (properties(), response());
            change(&mut properties, &mut response);
            let refused = FixedWing::new(&properties, &response);
            assert!(
                matches!(refused, Err(ControlFault::Setting(reason)) if reason.contains(name)),
                "{name}: {refused:?}"
            );
        }
    }
}
