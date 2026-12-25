//! How far an estimator is from the truth, and whether it says so.

use strapdown::estimate::consistency;
use strapdown::nalgebra::{SMatrix, Vector3};
use strapdown::uom::si::f64::{Angle, Length, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{Geodetic, NavError, NavSolution};
use strapdown_physics::BodyState;

/// The errors of a solution at one moment, along north, east and down, in SI units. That of the attitude is the rotation
/// about these axes that is left.
#[derive(Clone, Copy, Debug)]
pub(super) struct Offsets {
    position: Vector3<f64>,
    velocity: Vector3<f64>,
    attitude: Vector3<f64>,
}

impl Offsets {
    pub(super) fn new(solution: &NavSolution, truth: &BodyState) -> Result<Self, NavError> {
        let to_ned = Geodetic::from_ecef(&solution.position)?.ned_to_ecef().inverse();
        let turn = (to_ned * truth.attitude) * (to_ned * solution.attitude).inverse();
        Ok(Self {
            position: *(to_ned * (truth.position - solution.position)).si(),
            velocity: *(to_ned * (truth.velocity - solution.velocity)).si(),
            attitude: turn.raw().scaled_axis(),
        })
    }

    /// The squares of the errors by the uncertainties that `solution` states: the normalised estimation error squared
    /// (NEES).
    pub(super) fn nees(&self, solution: &NavSolution) -> Result<Nees, NavError> {
        let nees = |error: &Vector3<f64>, covariance: &SMatrix<f64, 3, 3>| {
            consistency::nees(&Vector3::zeros(), covariance, error)
        };
        Ok(Nees {
            position: nees(&self.position, solution.position_covariance.si())?,
            velocity: nees(&self.velocity, solution.velocity_covariance.si())?,
            attitude: nees(&self.attitude, solution.attitude_covariance.si())?,
        })
    }
}

/// The normalised estimation error squared of three parts of a solution. Each has three degrees of freedom: over many runs
/// of an estimator that is as wrong as it says, it averages 3.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nees {
    /// Of the position.
    pub position: f64,
    /// Of the velocity.
    pub velocity: f64,
    /// Of the attitude.
    pub attitude: f64,
}

/// What an error was over a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErrorOverRun<Q> {
    /// Its root mean square.
    pub rms: Q,
    /// Its largest size.
    pub largest: Q,
}

/// The errors of an estimator over a run, at the times when it was scored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunErrors {
    /// Of the position in the plane.
    pub horizontal: ErrorOverRun<Length>,
    /// Of the height.
    pub height: ErrorOverRun<Length>,
    /// Of the velocity, in space.
    pub velocity: ErrorOverRun<Velocity>,
    /// Of the direction of down.
    pub tilt: ErrorOverRun<Angle>,
    /// Of the heading.
    pub heading: ErrorOverRun<Angle>,
}

/// The squares of an error, summed up.
#[derive(Clone, Copy, Debug, Default)]
struct Squares {
    sum: f64,
    largest: f64,
}

impl Squares {
    fn add(&mut self, square: f64) {
        self.sum += square;
        self.largest = self.largest.max(square);
    }

    fn error<Q>(self, count: f64, quantity: impl Fn(f64) -> Q) -> ErrorOverRun<Q> {
        ErrorOverRun {
            rms: quantity((self.sum / count).sqrt()),
            largest: quantity(self.largest.sqrt()),
        }
    }
}

/// The errors of a run so far.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Collected {
    count: f64,
    horizontal: Squares,
    height: Squares,
    velocity: Squares,
    tilt: Squares,
    heading: Squares,
}

impl Collected {
    pub(super) fn add(&mut self, offsets: &Offsets) {
        let Offsets {
            position,
            velocity,
            attitude,
        } = offsets;
        self.count += 1.0;
        self.horizontal.add(position.xy().norm_squared());
        self.height.add(position.z * position.z);
        self.velocity.add(velocity.norm_squared());
        self.tilt.add(attitude.xy().norm_squared());
        self.heading.add(attitude.z * attitude.z);
    }

    pub(super) fn errors(&self) -> RunErrors {
        let meters = Length::new::<length::meter>;
        let radians = Angle::new::<angle::radian>;
        RunErrors {
            horizontal: self.horizontal.error(self.count, meters),
            height: self.height.error(self.count, meters),
            velocity: self
                .velocity
                .error(self.count, Velocity::new::<velocity::meter_per_second>),
            tilt: self.tilt.error(self.count, radians),
            heading: self.heading.error(self.count, radians),
        }
    }
}
