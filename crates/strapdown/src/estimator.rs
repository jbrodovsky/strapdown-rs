//! What an estimator is, and what it gives out.

use nalgebra::SMatrix;
use uom::si::f64::Length;

use crate::{
    AngularRate, Body, Covariance, Ecef, LinearAcceleration, LinearVelocity, Micros, NavError, Ned, Position, Rot,
    RotationVector, SensorEvent, SourceId, Vec3,
};

/// Turns sensor events into a navigation solution.
///
/// [`Ins`](crate::Ins) is the implementation in this library, and has an example.
///
/// # An estimator of one's own
///
/// How much of an [`Ins`](crate::Ins) can stay depends on what should be different:
///
/// - **What goes in or comes out**, such as IMU samples with a known scale error, or a position without jumps: wrap an
///   `Ins`, or any other estimator, in a type that implements this trait.
/// - **How the state and its uncertainty change with time:** write a filter with a process model of its own, and let an
///   `Ins` run it. [`InsFilter`](crate::InsFilter) says how.
/// - **What is fused:** give an `Ins` a [`CustomMeasurement`](crate::CustomMeasurement), with a model of its own.
/// - **The states themselves**, or everything: implement this trait from scratch. Two of its functions have no default.
///
/// `examples/own_estimators.rs` in `strapdown-examples` has one of each of the first two, and `examples/beacon.rs` one of the third.
///
/// # IMU data without holes
///
/// Whoever flies with an estimator has to fill the holes that lost IMU samples leave, and must know where they are. So
/// an estimator of one's own that goes by an IMU has to keep these rules:
///
/// - The IMU data begin at the time of its first [`solution`](Self::solution), and each
///   [sample](crate::SensorSample::Imu) or [gap](crate::SensorSample::ImuGap) has to start where the last one ended. It
///   takes in both.
/// - It refuses one that starts elsewhere with a [`NavError::TimeMismatch`]. There, `expected` is the
///   [`measured_at`](SensorEvent::measured_at) that would have fitted.
/// - If it has taken in a sample but a step of its filter failed, it returns the error, and the time of its solution
///   moves on all the same.
/// - After a gap, its solution may stay where the gap began until the next sample comes.
pub trait Estimator {
    /// Takes in one event. Events are handled in the order in which they are given.
    ///
    /// `report` is called once for each measurement when the estimator has finished with it. That
    /// can be during the call for a later event. A sample that no [`MeasurementKind`] stands for gets no
    /// report.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if the event cannot be used, or if a filter step that it called for
    /// failed.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError>;

    /// The newest navigation solution.
    fn solution(&self) -> NavSolution;

    /// The covariance of the errors of the position, velocity and attitude of [`solution`](Self::solution) together: three
    /// states each, in this order, along north, east and down, and in SI units.
    ///
    /// The blocks on its diagonal are the covariances of the solution. The others say how these errors go together, which
    /// whoever joins several solutions, as a [`FederatedIns`](crate::FederatedIns) does, can make use of. The
    /// default leaves them at zero. **A type that wraps another estimator should pass this on.**
    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        let solution = self.solution();
        let mut joint = SMatrix::<f64, 9, 9>::zeros();
        let blocks = [
            solution.position_covariance.si(),
            solution.velocity_covariance.si(),
            solution.attitude_covariance.si(),
        ];
        for (start, block) in (0..).step_by(3).zip(blocks) {
            joint.fixed_view_mut::<3, 3>(start, start).copy_from(block);
        }
        joint
    }

    /// Moves the solution on to `now`, if this estimator can do that without a new event.
    ///
    /// One that goes by an IMU can't: its solution is for the end of the newest sample, and this does nothing. That is
    /// the default. A [`PlanarNavigator`](crate::PlanarNavigator) can, because it knows how the vehicle moved last. Whoever
    /// controls a vehicle calls this before [`solution`](Self::solution), at each step.
    ///
    /// **A type that wraps another estimator must pass this on to it**, and [`rate`](Self::rate) too.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NoMotion`] if no sensor has shown for too long how the vehicle moves. The solution is then no
    /// base for control.
    fn advance(&mut self, _now: Micros) -> Result<(), NavError> {
        Ok(())
    }

    /// Gives the reports that the estimator still holds back, at the end of a run.
    ///
    /// Some hold back the report on a measurement until no late one can change it, as an `Ins` [with a
    /// rollback](crate::Ins::with_rollback) does. The default does nothing. **A type that wraps another estimator must
    /// pass this on to it.**
    ///
    /// # Errors
    ///
    /// Returns the first error of fusing one of these measurements, which [`handle`](Self::handle) would have returned
    /// later. All the reports are given even so.
    fn finish(&mut self, _report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        Ok(())
    }

    /// How much of the uncertainty of the position in [`solution`](Self::solution) stands for errors of the receiver that
    /// last, as standard deviations along north, east and down.
    ///
    /// Two estimators that are given the same fixes share these errors. So a [`HeadingSearch`](crate::HeadingSearch)
    /// leaves them out when it asks whether two have come to the same position. The default is zero. **A type that wraps
    /// another estimator should pass this on.**
    fn lasting_position_error(&self) -> [Length; 3] {
        [Length::default(); 3]
    }

    /// How fast the vehicle turns relative to the Earth, for an estimator that knows it without an IMU.
    ///
    /// The default is `None`: ask the gyroscope. An estimator that gives a rate here needs no IMU samples, and its
    /// solution follows [`advance`](Self::advance).
    fn rate(&self) -> Option<Vec3<Body, AngularRate>> {
        None
    }

    /// Whether the motion comes from one or several IMUs. An estimator that goes by one IMU needs all of its samples, and
    /// has no [`rate`](Self::rate). A [`RedundantIns`](crate::RedundantIns) goes by IMUs and has a rate all the same. The
    /// default is right for all others.
    fn goes_by_imu(&self) -> bool {
        self.rate().is_none()
    }
}

/// A borrowed estimator is one too. So each INS of a [`RedundantIns`](crate::RedundantIns) can stay where it was built,
/// such as in a static of its own, and only references go into the `RedundantIns`. Building it then never needs the
/// stack for more than one INS.
///
/// # Examples
///
/// ```
/// use strapdown::{Estimator, NavError, RedundancyConfig, RedundantIns};
///
/// fn navigation<'a, I: Estimator>(slots: &'a mut [Option<I>; 3]) -> Result<RedundantIns<&'a mut I, 2>, NavError> {
///     let missing = NavError::Invalid { what: "an INS" };
///     let [first, second, third] = slots;
///     let spares = [second.as_mut().ok_or(missing)?, third.as_mut().ok_or(missing)?];
///     RedundantIns::new(first.as_mut().ok_or(missing)?, spares, RedundancyConfig::default())
/// }
/// ```
impl<I: Estimator + ?Sized> Estimator for &mut I {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        (**self).handle(event, report)
    }

    fn solution(&self) -> NavSolution {
        (**self).solution()
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        (**self).joint_covariance()
    }

    fn advance(&mut self, now: Micros) -> Result<(), NavError> {
        (**self).advance(now)
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        (**self).finish(report)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        (**self).lasting_position_error()
    }

    fn rate(&self) -> Option<Vec3<Body, AngularRate>> {
        (**self).rate()
    }

    fn goes_by_imu(&self) -> bool {
        (**self).goes_by_imu()
    }
}

/// What became of one measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeasurementReport {
    /// When the measurement was valid.
    pub measured_at: Micros,
    /// What was measured.
    pub kind: MeasurementKind,
    /// The normalised innovation squared (NIS), also of a measurement that was rejected. `None` if the
    /// measurement never reached the filter or the filter failed on it.
    ///
    /// This is the whole NIS, **not** divided by the degrees of freedom: its mean in a consistent filter
    /// is [`degrees_of_freedom`](Self::degrees_of_freedom).
    pub nis: Option<f64>,
    /// How many numbers the measurement has. The position of a fix has two instead of three if the fix has no height,
    /// [from GNSS](crate::GnssFix::has_height) or [from another source](crate::PositionFix::has_height).
    pub degrees_of_freedom: u8,
    /// What was done with the measurement.
    pub outcome: Outcome,
}

impl MeasurementReport {
    /// The report on a measurement that never reached the filter.
    pub(crate) const fn unused(measured_at: Micros, kind: MeasurementKind, degrees_of_freedom: u8) -> Self {
        Self {
            measured_at,
            kind,
            nis: None,
            degrees_of_freedom,
            outcome: Outcome::Unused,
        }
    }
}

/// The kinds of measurement that a filter can fuse.
///
/// The enum is `#[non_exhaustive]`: later versions may add kinds without a breaking change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MeasurementKind {
    /// The position of a GNSS fix.
    GnssPosition,
    /// The velocity of a GNSS fix.
    GnssVelocity,
    /// The height that a barometer's pressure gives.
    BaroHeight,
    /// The distance to the floor that a [range finder](crate::RangeSample) shows.
    Range,
    /// The turn about the vertical that a magnetometer shows.
    MagHeading,
    /// How fast the vehicle moves through the air, by its airspeed sensor.
    Airspeed,
    /// That the vehicle [doesn't slip sideways](crate::InsConfig::sideslip) through the air.
    Sideslip,
    /// A position from this source, which is no GNSS receiver: a [`PositionFix`](crate::PositionFix), or a
    /// [`CustomMeasurement`](crate::CustomMeasurement) that shows as much.
    Position(SourceId),
    /// A velocity from this source, which is no GNSS receiver: a [`VelocityFix`](crate::VelocityFix), or a
    /// [`CustomMeasurement`](crate::CustomMeasurement) that shows as much.
    Velocity(SourceId),
    /// How the vehicle moves along its own axes, from this source: an [`OdometrySample`](crate::OdometrySample).
    Odometry(SourceId),
    /// How fast the vehicle moves through the water, from this source: a [`WaterSpeedSample`](crate::WaterSpeedSample).
    WaterSpeed(SourceId),
    /// Which way the vehicle points, from this source: a [`HeadingFix`](crate::HeadingFix).
    Heading(SourceId),
    /// That a vehicle on the ground [stands still](crate::InsConfig::standstill), so that its velocity is zero.
    StandingStill,
    /// What the gyroscope and the accelerometer read of a vehicle that [stands still](crate::InsConfig::standstill).
    ImuAtRest,
    /// The mean specific force of a vehicle that is taken not to accelerate, while nothing else shows its
    /// velocity: see [`InsConfig::unaided_acceleration`](crate::InsConfig::unaided_acceleration).
    Gravity,
    /// Another [`CustomMeasurement`](crate::CustomMeasurement) from this source.
    Custom(SourceId),
}

/// What an [`Estimator`] did with a measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// It was fused.
    Accepted,
    /// It was fused although it looked wrong, because too many before it had been rejected. This only happens to the
    /// position and velocity of a GNSS fix, to a [`PositionFix`](crate::PositionFix) that is a
    /// [reference](crate::PositionFix::is_reference), and to what [`PlanarNavigator`](crate::PlanarNavigator#wrong-fixes) and
    /// [`LocalNavigator`](crate::LocalNavigator) let force its way in.
    Forced,
    /// It was not fused, because it looked wrong.
    Rejected,
    /// It was not fused for another reason: it came too late, too many others were waiting, the filter
    /// failed on it, its pressure has no height, or the estimator can't use its kind.
    Unused,
}

/// Position, velocity, attitude and sensor biases at one time, with their uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavSolution {
    /// The time that the solution is for.
    pub time: Micros,
    /// Position.
    pub position: Vec3<Ecef, Position>,
    /// Velocity relative to the Earth.
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// Accelerometer bias: what the sensor reads above the truth.
    pub accel_bias: Vec3<Body, LinearAcceleration>,
    /// Gyroscope bias: what the sensor reads above the truth.
    pub gyro_bias: Vec3<Body, AngularRate>,
    /// The covariance of the position along north, east and down.
    pub position_covariance: Covariance<Ned, Position>,
    /// The covariance of the velocity along north, east and down.
    pub velocity_covariance: Covariance<Ned, LinearVelocity>,
    /// The covariance of the attitude error about the north, east and down axes: tilt about the first
    /// two and heading about the third.
    ///
    /// **The heading can be wrong by far more than this says while the vehicle hovers or stands still.** With a
    /// magnetometer, that is so if the field on board changes: in simulated hovers with an [`Ins`](crate::Ins),
    /// 5 uT that were added left the heading 13 degrees off, and this stated 1.75. No sample was rejected, so the
    /// [`MeasurementReport`]s don't show it either. Without a magnetometer, see [what `Ins` says about standing
    /// still](crate::Ins#standing-still). Don't let a failsafe rely on this alone. A [`NavHealth`](crate::NavHealth)
    /// finds the second case, though [not the first](crate::health).
    pub attitude_covariance: Covariance<Ned, RotationVector>,
}
