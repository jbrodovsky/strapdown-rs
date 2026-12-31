//! The start state of a vehicle that a carrier takes along.
//!
//! A drone under the wing of an aircraft, a glider on a ship or a robot on a truck can't see much of its own, but the carrier knows
//! where it is, how fast it goes and how it lies. A [`TransferAlignment`] takes that over. It needs the IMU of the vehicle, the
//! [solution](NavSolution) of the carrier's navigation, and a [`Mount`] that says how the vehicle sits on the carrier.
//!
//! # How it works
//!
//! 1. **At once:** the attitude is that of the carrier, turned as the mount says. The velocity is that of the carrier where the vehicle
//!    is, which moves faster than the carrier's middle when that turns. One solution of the carrier is enough for a start.
//! 2. **While the carrier flies on:** the IMU adds up how the velocity changes, and the carrier says how it really did. If the
//!    vehicle doesn't sit exactly as the mount says, the two differ. This is called velocity matching. It finds the error of the
//!    mount, and the biases of the IMU, with the same equations as a [`MovingAlignment`].
//!
//! | Part | From | Its deviation at first |
//! |---|---|---|
//! | Attitude | the carrier and the mount | that of both together |
//! | Velocity | the carrier, and how the vehicle turns | that of the carrier |
//! | Position | the carrier and the mount | that of the carrier |
//! | Biases of the IMU | nothing at first | as told |
//!
//! # What the carrier has to do
//!
//! Nothing, if the mount is known well enough. Otherwise it should **speed up, brake or turn**. Gravity shows the roll and the pitch of
//! the vehicle within seconds, but only as well as the bias of its accelerometer allows. A push along the ground shows its heading, as
//! [for a vehicle on its own](crate::align::moving#what-the-vehicle-has-to-do).
//!
//! # What it doesn't see
//!
//! - **What the carrier has wrong for longer**, such as its position or a steady error of its velocity. The start has that error,
//!   too, and its deviation says so.
//! - **A mount that is off about the vertical**, until the carrier has been pushed. In simulation, 90 of 100 mounts that were some 10
//!   degrees off about each axis, but said to be good to half a degree, were found within 6 s, because most of them leaned, too.
//! - **Scale errors and misalignment of a cheap IMU.** The velocities of a carrier are so exact that they show. In simulated slaloms of
//!   40 s with a consumer IMU, the tilt was off by up to 1.6 times its deviation. A larger [`Mount::flutter`] makes up for them.
//! - **A wing that bends.** Say how fast the vehicle swings with it, in [`Mount::flutter`]. A slow bend is a part of
//!   [`Mount::sigma`].

use nalgebra::Matrix3;
use uom::si::f64::{Angle, Velocity};
use uom::si::velocity::meter_per_second;

use super::moving::{Aid, MovingAlignment, MovingAlignmentConfig, Needs};
use super::{Aligner, ExcessNoise, Missing, NotAligned, PositionOrigin, SensorProblem};
use crate::error::check_zero_or_more;
use crate::events::{check_covariance, check_finite};
use crate::gnss::is_finite;
use crate::{
    BiasSigmas, Body, Geodetic, ImuId, InsConfig, Micros, NavError, NavSolution, Position, Rot, SensorEvent,
    SensorSample, StartState, Vec3,
};

/// One solution of the carrier will do.
const ONE: Needs = Needs {
    heard: Micros(0),
    fixes: 1,
};

/// How a vehicle sits on its carrier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mount {
    /// From the body axes of the vehicle to those of the carrier. It is the identity if both point the same way.
    pub attitude: Rot<Body, Body>,
    /// From the point that the solution of the carrier describes to the one that that of the vehicle will, along the carrier's
    /// axes.
    pub position: Vec3<Body, Position>,
    /// How far off the `attitude` may be about each axis, as a standard deviation. It has to cover whatever bends.
    pub sigma: Angle,
    /// How fast the vehicle swings against the carrier, along each axis and as a standard deviation. Zero if the two are stiff.
    pub flutter: Velocity,
}

impl Mount {
    fn check(&self) -> Result<(), NavError> {
        if !is_finite(&self.attitude.raw().coords) {
            return Err(NavError::NonFinite { what: "mount attitude" });
        }
        check_finite(self.position, "mount position")?;
        check_zero_or_more(self.sigma.value, "mount sigma")?;
        check_zero_or_more(self.flutter.value, "mount flutter")
    }

    /// What the `carrier` says of the vehicle.
    fn aid(&self, carrier: &NavSolution) -> Result<Aid, NavError> {
        let to_ecef = Geodetic::from_ecef(&carrier.position)?.ned_to_ecef();
        let turn = to_ecef.raw().to_rotation_matrix().into_inner();
        let same = |sigma: f64| Matrix3::from_diagonal_element(sigma * sigma);
        let attitude = turn * carrier.attitude_covariance.si() * turn.transpose() + same(self.sigma.value);
        let to_carrier = -(self.attitude.inverse() * self.position).si();
        Ok(Aid {
            time: carrier.time,
            position: carrier.position,
            position_covariance: *carrier.position_covariance.si(),
            velocity: carrier.velocity,
            velocity_covariance: carrier.velocity_covariance.si() + same(self.flutter.value),
            lever_arms: [to_carrier; 2],
            // A mount that is turned turns the way to the carrier, too.
            lever_sigma: self.sigma.value * to_carrier.norm(),
            attitude: Some((*(carrier.attitude * self.attitude).raw(), attitude)),
        })
    }
}

/// Finds the start state of a vehicle on a carrier. The [module](self) says how.
///
/// Give it every [`SensorEvent`] of the vehicle, and with [`take_carrier`](Self::take_carrier) what the carrier's navigation says, at
/// least once a second. Ask for the [`start`](Self::start) when the vehicle is let go, or before. Then make a filter from it, and give
/// that the events. The first IMU interval of the filter has to follow on from the last one here.
///
/// Only the IMU and the barometer of the vehicle are used. `FIXES` is how many solutions of the carrier it looks at, which are at least
/// a second apart. It takes as much memory as a [`MovingAlignment`].
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Velocity};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{BiasSigmas, InsConfig, Mount, NavError, NavSolution, Rot, SensorEvent, StartState, TransferAlignment, Vec3};
///
/// /// For a drone under the left wing of an aircraft.
/// fn alignment(ins: InsConfig, biases: BiasSigmas) -> Result<TransferAlignment, NavError> {
///     let mount = Mount {
///         attitude: Rot::identity(),
///         position: Vec3::forward_right_down::<length::meter>(0.5, -3.0, 0.8),
///         sigma: Angle::new::<angle::degree>(2.0),
///         flutter: Velocity::new::<velocity::meter_per_second>(0.05),
///     };
///     TransferAlignment::new(ins, biases, mount)
/// }
///
/// fn listen(alignment: &mut TransferAlignment, event: &SensorEvent, carrier: &NavSolution) -> Result<Option<StartState>, NavError> {
///     alignment.handle(event)?;
///     alignment.take_carrier(carrier)?;
///     Ok(alignment.start(event.available_at).ok())
/// }
/// ```
#[derive(Clone, Debug)]
pub struct TransferAlignment<const FIXES: usize = 32> {
    /// Its fixes are the solutions of the carrier. It never gets any others.
    moving: MovingAlignment<FIXES>,
    mount: Mount,
    /// The largest deviation of the carrier's velocity along any axis, by its newest solution.
    carrier_speed: Velocity,
    /// Where whoever flies the vehicle later wants the position from.
    position_from: PositionOrigin,
}

impl<const FIXES: usize> TransferAlignment<FIXES> {
    /// An alignment for a vehicle that sits on its carrier as `mount` says, whose filter will have the settings `ins`, and whose
    /// sensors have `biases`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number can't be used, and says which one.
    pub fn new(ins: InsConfig, biases: BiasSigmas, mount: Mount) -> Result<Self, NavError> {
        mount.check()?;
        Ok(Self {
            moving: MovingAlignment::new(ins, MovingAlignmentConfig::new(biases))?,
            mount,
            carrier_speed: Velocity::default(),
            position_from: PositionOrigin::default(),
        })
    }

    /// Takes in one event of the vehicle's own sensors. Only those of the IMU and the barometer change anything.
    ///
    /// # Errors
    ///
    /// Those of [`MovingAlignment::handle`].
    pub fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(_) | SensorSample::ImuGap { .. } | SensorSample::Baro(_) => self.moving.handle(event),
            _ => Ok(()),
        }
    }

    /// Takes in what the carrier's navigation says. Its time is on the clock of the vehicle's events, and may be up to 0.64 s before the
    /// newest one. The biases in it don't matter.
    ///
    /// # Errors
    ///
    /// Returns an error if a number isn't finite, if a covariance can't be one, or if the position is within 50 km of the Earth's
    /// centre. The solution then changes nothing.
    pub fn take_carrier(&mut self, carrier: &NavSolution) -> Result<(), NavError> {
        check_carrier(carrier)?;
        let aid = self.mount.aid(carrier)?;
        let largest = carrier.velocity_covariance.si().diagonal().max();
        self.carrier_speed = Velocity::new::<meter_per_second>(libm::sqrt(largest));
        self.moving.wait_for_imu(aid);
        Ok(())
    }

    /// Forgets all measurements. The next IMU sample may begin at any time.
    pub fn start_over(&mut self) {
        self.moving.start_over();
    }

    /// The state of the vehicle at the end of the newest IMU data. `now` is the present time on the clock of the events.
    ///
    /// # Errors
    ///
    /// Returns what is still missing for it: [`Missing::ImuData`] or [`Missing::ImuSilent`] without an IMU, and [`Missing::Carrier`] if
    /// there was no solution of the carrier for 5 s, or if its velocities don't fit [what the IMU
    /// feels](SensorProblem::DisagreesOnVelocity). Then the vehicle doesn't sit as the [`Mount`] says.
    pub fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        let mut start = self.moving.search(now, &ONE).map_err(of_carrier)?;
        // Averaging doesn't help against an error that the carrier has all the time.
        let speed = libm::hypot(start.sigmas.velocity.value, self.carrier_speed.value);
        start.sigmas.velocity = Velocity::new::<meter_per_second>(speed);
        Ok(start)
    }
}

fn check_carrier(carrier: &NavSolution) -> Result<(), NavError> {
    check_finite(carrier.position, "carrier position")?;
    check_finite(carrier.velocity, "carrier velocity")?;
    if !is_finite(&carrier.attitude.raw().coords) {
        return Err(NavError::NonFinite {
            what: "carrier attitude",
        });
    }
    check_covariance(&carrier.position_covariance, "carrier position covariance")?;
    check_covariance(&carrier.velocity_covariance, "carrier velocity covariance")?;
    check_covariance(&carrier.attitude_covariance, "carrier attitude covariance")
}

/// The same with the name of who the fixes are from.
const fn of_carrier(missing: Missing) -> NotAligned {
    NotAligned::because(match missing {
        Missing::Fixes(problem) => Missing::Carrier(problem),
        // A solution without a velocity never gets here.
        Missing::Velocities => Missing::Carrier(SensorProblem::Silent),
        other => other,
    })
}

impl<const FIXES: usize> Aligner for TransferAlignment<FIXES> {
    type Start = StartState;

    fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        Self::handle(self, event)
    }

    fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        Self::start(self, now)
    }

    fn start_over(&mut self) {
        Self::start_over(self);
    }

    /// Only remembers it: on the carrier, the position is always the carrier's.
    fn take_positions_from(&mut self, origin: PositionOrigin) {
        self.position_from = origin;
    }

    fn position_from(&self) -> PositionOrigin {
        self.position_from
    }

    /// None: a vehicle has to stand for its noise to be measured.
    fn excess_noise(&self) -> Option<(ImuId, ExcessNoise)> {
        None
    }
}

#[cfg(test)]
mod tests;
