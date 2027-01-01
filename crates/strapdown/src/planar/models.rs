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
    /// A position that is off by the lasting error of the GNSS receiver.
    GnssPosition {
        /// Which part of today's error the receiver had when it measured, on average.
        kept: f64,
    },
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
            Point::GnssPosition { kept } => state.position() + state.to_plane() * arm + state.gnss_error() * kept,
            Point::Velocity => state.velocity() + state.to_plane() * Vector2::new(-arm.y, arm.x) * state.turn_rate,
        }
    }

    fn measurement_noise(&self, _: &StateVector) -> Matrix2<f64> {
        self.covariance
    }
}

impl LinearizeMeasurement<StateVector> for PointModel {}

/// The magnetic field along the body axes, forward and right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FieldModel {
    /// The Earth's field along north and east, in teslas.
    pub(super) field: Vector2<f64>,
    pub(super) variance: f64,
}

impl MeasurementModel<StateVector> for FieldModel {
    type Z = Vector2<f64>;
}

impl GaussianMeasurement<StateVector> for FieldModel {
    fn observe(&self, state: &StateVector) -> Vector2<f64> {
        let state = PlanarState::from_vector(state);
        state.to_plane().inverse() * self.field + Vector2::new(state.forward_mag_bias, state.right_mag_bias)
    }

    fn measurement_noise(&self, _: &StateVector) -> Matrix2<f64> {
        Matrix2::identity() * self.variance
    }
}

impl LinearizeMeasurement<StateVector> for FieldModel {}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use super::{FieldModel, NumberModel, Point, PointModel, Shown};
    use crate::planar::state::{PlanarState, STATES, StateVector};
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

    /// Which states each measurement depends on, against [`PlanarConfig::observations`](crate::PlanarConfig::observations).
    #[test]
    fn each_measurement_depends_on_the_states_that_it_shows() {
        use crate::{MeasurementKind, Observer, PlanarConfig, PlanarMagnetometer, PlanarNavigator, TangentPlane, Vec3};
        use nalgebra::Vector3;

        assert_eq!(PlanarNavigator::layout().states().count(), STATES);
        let state = PlanarState {
            heading: 0.4,
            forward: 2.0,
            right: 0.3,
            turn_rate: 0.9,
            ..PlanarState::default()
        }
        .to_vector();
        let is_shown = |index: usize, observe: &dyn Fn(&StateVector) -> Vec<f64>| {
            let mut moved = state;
            moved[index] += 1e-3;
            let both = observe(&moved).into_iter().zip(observe(&state));
            both.into_iter().any(|(after, before)| (after - before).abs() > 1e-10)
        };
        let number = |shown: &[Shown], state: &StateVector| {
            let read = |shown: &Shown| {
                NumberModel {
                    shown: *shown,
                    variance: 1.0,
                }
                .observe(state)
                .x
            };
            shown.iter().map(read).collect::<Vec<_>>()
        };
        for arm in [Vector2::zeros(), Vector2::new(0.5, -0.2)] {
            let mut config = PlanarConfig::new(TangentPlane::local());
            assert_eq!(config.observations().count(), 6);
            config.plane =
                TangentPlane::new(crate::Geodetic::from_ecef(&crate::process::sample_state().position).unwrap());
            config.gnss_lever_arm = Vec3::from_si(Vector3::new(arm.x, arm.y, 0.0));
            let point = |shown, lever_arm, state: &StateVector| {
                let model = PointModel {
                    shown,
                    lever_arm,
                    covariance: Matrix2::identity(),
                };
                model.observe(state).iter().copied().collect::<Vec<_>>()
            };
            assert_eq!(config.observations().count(), 8);
            config.magnetometer = Some(PlanarMagnetometer::new(Vec3::from_si(Vector3::new(2e-5, 2e-6, 4e-5))));
            assert_eq!(config.observations().count(), 9);
            config.gnss_error = Some(crate::BlockNoise::DEFAULT.gnss_error);
            for seen in config.observations() {
                let observe = |state: &StateVector| match seen.observer {
                    Observer::Gyroscope => number(&[Shown::Gyro], state),
                    Observer::Accelerometer => number(&[Shown::ForwardForce, Shown::RightForce], state),
                    Observer::Measurement(kind) => match kind {
                        MeasurementKind::Odometry(_) => number(&[Shown::Forward, Shown::Right, Shown::TurnRate], state),
                        MeasurementKind::Heading(_) => number(&[Shown::Heading], state),
                        MeasurementKind::Position(_) => point(Point::Position, Vector2::zeros(), state),
                        MeasurementKind::Velocity(_) => point(Point::Velocity, Vector2::zeros(), state),
                        MeasurementKind::GnssPosition => point(Point::GnssPosition { kept: 1.0 }, arm, state),
                        MeasurementKind::GnssVelocity => point(Point::Velocity, arm, state),
                        MeasurementKind::MagHeading => {
                            let model = FieldModel {
                                field: Vector2::new(2e-5, 2e-6),
                                variance: 1.0,
                            };
                            model.observe(state).iter().copied().collect()
                        }
                        other => panic!("{other:?} has no model here"),
                    },
                };
                for row in PlanarNavigator::layout().states() {
                    let expected = seen.states.contains(row.index);
                    assert_eq!(is_shown(row.index, &observe), expected, "{seen:?} {row:?} {arm}");
                }
            }
        }
    }

    /// The names of the states, against the fields that the numbers go to.
    #[test]
    fn each_state_is_where_the_list_says() {
        use crate::StateBlock::{
            AccelBias, GnssError, GyroBias, Heading, MagBias, Position, SpeedChange, TurnRate, Velocity,
        };

        let state = PlanarState::from_vector(&StateVector::from_fn(|row, _| row as f64));
        for row in crate::PlanarNavigator::layout().states() {
            let found = match (row.block, row.component) {
                (Position, "north") => state.north,
                (Position, "east") => state.east,
                (Heading, _) => state.heading,
                (Velocity, "forward") => state.forward,
                (Velocity, "right") => state.right,
                (TurnRate, _) => state.turn_rate,
                (SpeedChange, "forward") => state.forward_change,
                (SpeedChange, "right") => state.right_change,
                (GyroBias, _) => state.gyro_bias,
                (AccelBias, "forward") => state.forward_bias,
                (AccelBias, "right") => state.right_bias,
                (MagBias, "forward") => state.forward_mag_bias,
                (MagBias, "right") => state.right_mag_bias,
                (GnssError, "north") => state.gnss_north,
                (GnssError, "east") => state.gnss_east,
                other => panic!("{other:?}"),
            };
            assert_eq!(found, row.index as f64, "{row:?}");
        }
    }
}
