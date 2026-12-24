//! What the filter expects each reading to be. The derivatives are taken numerically.

use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, Matrix2, Vector1, Vector2};

use super::state::{PlanarState, StateVector};

/// What a sensor with a single number shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Shown {
    /// The speeds along the body axes.
    Forward,
    Right,
    /// The turn rate, without a bias.
    TurnRate,
    /// What the gyroscope reads about the down axis.
    Gyro,
    /// What the accelerometer reads along the body axes.
    ForwardForce,
    RightForce,
    /// The heading, which hasn't been wrapped.
    Heading,
}

/// A reading of one number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NumberModel {
    pub(super) shown: Shown,
    pub(super) variance: f64,
}

impl MeasurementModel<StateVector> for NumberModel {
    type Z = Vector1<f64>;
}

impl GaussianMeasurement<StateVector> for NumberModel {
    fn observe(&self, state: &StateVector) -> Vector1<f64> {
        let state = PlanarState::from_vector(state);
        Vector1::new(match self.shown {
            Shown::Forward => state.forward,
            Shown::Right => state.right,
            Shown::TurnRate => state.turn_rate,
            Shown::Gyro => state.turn_rate + state.gyro_bias,
            // In a turn, the body axes turn away from the velocity.
            Shown::ForwardForce => state.forward_change - state.turn_rate * state.right + state.forward_bias,
            Shown::RightForce => state.right_change + state.turn_rate * state.forward + state.right_bias,
            Shown::Heading => state.heading,
        })
    }

    fn measurement_noise(&self, _: &StateVector) -> Matrix1<f64> {
        Matrix1::new(self.variance)
    }
}

impl LinearizeMeasurement<StateVector> for NumberModel {}

/// What a sensor with two numbers, along north and east, shows of a point that turns with the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Point {
    Position,
    Velocity,
}

/// The position or the velocity of a point that turns with the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PointModel {
    pub(super) shown: Point,
    /// Where the point is, forward and to the right of the vehicle.
    pub(super) lever_arm: Vector2<f64>,
    pub(super) covariance: Matrix2<f64>,
}

impl MeasurementModel<StateVector> for PointModel {
    type Z = Vector2<f64>;
}

impl GaussianMeasurement<StateVector> for PointModel {
    fn observe(&self, state: &StateVector) -> Vector2<f64> {
        let state = PlanarState::from_vector(state);
        let arm = self.lever_arm;
        match self.shown {
            Point::Position => state.position() + state.to_plane() * arm,
            Point::Velocity => state.velocity() + state.to_plane() * Vector2::new(-arm.y, arm.x) * state.turn_rate,
        }
    }

    fn measurement_noise(&self, _: &StateVector) -> Matrix2<f64> {
        self.covariance
    }
}

impl LinearizeMeasurement<StateVector> for PointModel {}

#[cfg(test)]
mod tests {
    use super::{NumberModel, Point, PointModel, Shown};
    use crate::planar::state::PlanarState;
    use estimate::model::GaussianMeasurement;
    use nalgebra::{Matrix2, Vector2};

    /// The accelerometer of a vehicle that speeds up on an arc, against the change of its velocity along north and east.
    #[test]
    fn the_accelerometer_reads_how_the_velocity_changes() {
        let state = PlanarState {
            heading: 0.4,
            forward: 2.0,
            right: 0.3,
            turn_rate: 0.9,
            forward_change: 0.5,
            right_change: -0.2,
            ..PlanarState::default()
        };
        let short = 1e-6;
        let after = state.after(short, 1.0);
        let change = (after.velocity() - state.velocity()) / short;
        let read = |shown| NumberModel { shown, variance: 1.0 }.observe(&state.to_vector()).x;
        let force = Vector2::new(read(Shown::ForwardForce), read(Shown::RightForce));
        assert!((state.to_plane() * force - change).norm() < 1e-5);
    }

    #[test]
    fn a_point_ahead_swings_around_the_vehicle() {
        let state = PlanarState {
            heading: 1.0,
            forward: 1.0,
            turn_rate: 2.0,
            ..PlanarState::default()
        };
        let model = |shown| PointModel {
            shown,
            lever_arm: Vector2::new(0.5, -0.2),
            covariance: Matrix2::identity(),
        };
        let position = |state: &PlanarState| model(Point::Position).observe(&state.to_vector());
        let short = 1e-6;
        let moved = (position(&state.after(short, 1.0)) - position(&state)) / short;
        assert!((moved - model(Point::Velocity).observe(&state.to_vector())).norm() < 1e-5);
    }
}
