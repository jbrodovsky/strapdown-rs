//! What a vehicle can be told to fly, one manoeuvre at a time, and how it flies it.
//!
//! A [`Manoeuvre`] is the same for all vehicles, and says nothing of how it is done. A vehicle that implements
//! [`Manoeuvres`] knows how: with every step it looks at its [`Situation`], gives the autopilot an [`Instruction`], and
//! says how far it has got.

use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};

use crate::{ControlFault, FlightState, Leg, PathPoint, PathSetpoint, Vehicle};

/// One part of a flight, such as a climb or a line. Heights are above the ellipsoid, as those of every [`PathPoint`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Manoeuvre {
    /// Stand on the ground, armed and ready to take off. The motors are idle or off, and the vehicle doesn't move.
    ///
    /// This isn't over when the vehicle says so, but when its navigation can be trusted.
    Wait,
    /// Leave the ground, and climb to a place above the start.
    TakeOff {
        /// The place.
        to: PathPoint,
    },
    /// Fly straight from one place to another. The height changes evenly on the way.
    ///
    /// The vehicle can be anywhere when this begins, as after a [`Hold`](crate::Mode::Hold) or when it turns back in
    /// the middle of a line.
    Line {
        /// Where the line starts.
        from: PathPoint,
        /// Where it ends.
        to: PathPoint,
    },
    /// Stay at a place: hover there, or circle round it.
    Loiter {
        /// The place. For a vehicle that is told to hold, this is where it is at that moment, however fast it flies.
        center: PathPoint,
        /// The radius of the circle. With `None`, the vehicle takes one that suits it.
        radius: Option<Length>,
        /// For how long. `None` is until the vehicle is told something else.
        duration: Option<Time>,
    },
    /// Climb to a place straight above. A vehicle that can't goes up in circles.
    Climb {
        /// The place.
        to: PathPoint,
    },
    /// Land at a place on the ground, and stand still there.
    ///
    /// The height of the place is that of the start, so it is a guess for any other place, and is as good as the
    /// alignment for the start itself. [`Situation::height_above_ground`] is better, if there is one.
    Land {
        /// The place.
        place: PathPoint,
    },
    /// Come down level to the ground, wherever that is, without a position.
    Descend,
}

/// What a vehicle tells the autopilot to do for a manoeuvre. `C` is its [command](Vehicle::Command), and `A` is what
/// its [actuators](Vehicle::Actuators) are set to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Instruction<C, A> {
    /// Follow this leg.
    ///
    /// Give the same leg and speed again for as long as the vehicle should stay on it. It is started once, when it
    /// differs from the last one, or when a manoeuvre begins.
    Follow {
        /// The leg.
        leg: Leg,
        /// The speed: over the ground for a multirotor, and through the air for a fixed-wing.
        speed: Velocity,
    },
    /// Hold this command.
    Command(C),
    /// Set the actuators to this, with no control at all: for motors that are off or idle on the ground.
    Actuators(A),
}

/// How far a vehicle has got with its manoeuvre.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    /// It is under way, and stands on the ground: it hasn't lifted off yet, or has just touched down. So it can be
    /// disarmed.
    OnTheGround,
    /// It is under way in the air.
    InTheAir,
    /// It is under way in the air, and can't be broken off now. Until the vehicle says something else, it
    /// [refuses](crate::Refusal::Committed) every request.
    ///
    /// An aircraft can say this while it flares, because it is slow then and close to the ground, and for the first
    /// seconds after its launch. A vehicle that can always stop, as a multirotor can, never needs it.
    Committed,
    /// The manoeuvre is over, and the next one can begin. After a landing, the vehicle is disarmed.
    Done,
}

/// All that a vehicle can go by when it flies a manoeuvre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Situation {
    /// Where the vehicle is and how it moves. This is from the step before, one IMU sample ago.
    pub state: FlightState,
    /// What the path asked for last, with the way that is left. `None` until the leg that was given last in this
    /// manoeuvre has been worked out, for as long as that leg [can't be followed](crate::Armed::refused_leg), and while
    /// the vehicle holds a command.
    pub setpoint: Option<PathSetpoint>,
    /// How uncertain the height of the state is: one standard deviation, as the estimator states it.
    pub height_deviation: Length,
    /// The height above the ground that the range finder shows. `None` without a reading from the last 0.3 s, or while
    /// it doesn't look down.
    pub height_above_ground: Option<Length>,
    /// Where the vehicle stood when it was armed.
    pub start: PathPoint,
    /// Where its nose pointed then, from north towards east. For an aircraft on its launcher, that is the way in which
    /// it is launched.
    pub start_heading: Angle,
    /// For how long the manoeuvre has been going on. The time for which it was held isn't counted, and a landing that
    /// was held begins at zero again.
    pub elapsed: Time,
}

/// How a class of vehicle flies each [`Manoeuvre`].
///
/// This is all that a [`Commander`](crate::Commander) needs to know of a vehicle beyond [`Vehicle`].
///
/// # Examples
///
/// A vehicle that only pretends to fly. This crate's tests send this very code through whole missions:
///
/// ```
#[doc = include_str!("../tests/commander/stand_in.rs")]
/// ```
pub trait Manoeuvres: Vehicle {
    /// What the vehicle has to remember while it flies a manoeuvre, such as since when it has been touching the ground.
    /// Use `()` for nothing.
    ///
    /// Every manoeuvre begins with a new one. One that goes on after a hold has the one from before, as it has the time
    /// in [`Situation::elapsed`]. **Only a landing begins anew after a hold,** with a new memory and at the time zero,
    /// because the vehicle has to line up again.
    type Memory: Default;

    /// What to do now for `manoeuvre`, and how far the vehicle has got with it.
    ///
    /// This is called with every IMU sample, as long as there is a state for the present time.
    ///
    /// It is called on the vehicle that the autopilot flies. So what [`Vehicle::attitude_and_thrust`] and the other
    /// functions of [`Vehicle`] have kept in it is there to be read, such as the thrust that was wanted last.
    /// [`check`](Self::check) is asked of another copy, the one that was given to
    /// [`Commander::new`](crate::Commander::new) and has never flown.
    fn fly(
        &self,
        manoeuvre: &Manoeuvre,
        now: &Situation,
        memory: &mut Self::Memory,
    ) -> (Instruction<Self::Command, Self::Actuators>, Progress);

    /// Says whether the vehicle can fly `manoeuvre`. Before it is armed, it is asked for each one of the mission and of
    /// the way back. This happens with every step on the ground, so it should be quick.
    ///
    /// # Errors
    ///
    /// Returns a [`ControlFault`] that says what it can't do, such as a line that is too steep or a circle that is too
    /// tight.
    fn check(&self, manoeuvre: &Manoeuvre) -> Result<(), ControlFault>;
}
