//! What the filter expects of each measurement.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, Matrix2, Matrix3, SMatrix, Vector1, Vector2, Vector3};

use super::State;
use crate::process::attitude_matrix;

/// The cosine of 60 degrees. A vehicle that is tilted by more has its range finder off the floor beside it, and its
/// heading hardly has a meaning.
const STEEPEST: f64 = 0.5;

/// What a sensor with three numbers, along north, east and down, shows of a point that turns with the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Point {
    Position,
    Velocity,
}

/// The position or the velocity of such a point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PointModel {
    pub(super) shown: Point,
    /// What the gyroscope reads, with its bias, in rad/s.
    pub(super) gyro: Vector3<f64>,
    /// Forward, right and down of the vehicle.
    pub(super) lever_arm: Vector3<f64>,
    pub(super) covariance: Matrix3<f64>,
}

impl PointModel {
    /// How the lever arm makes the point move, along the axes of the body.
    fn swing(&self, state: &State) -> Vector3<f64> {
        (self.gyro - state.gyro_bias().si()).cross(&self.lever_arm)
    }
}

impl MeasurementModel<State> for PointModel {
    type Z = Vector3<f64>;
}

impl GaussianMeasurement<State> for PointModel {
    fn observe(&self, state: &State) -> Vector3<f64> {
        match self.shown {
            Point::Position => state.position.si() + state.attitude.raw() * self.lever_arm,
            Point::Velocity => state.velocity.si() + state.attitude.raw() * self.swing(state),
        }
    }

    fn measurement_noise(&self, _: &State) -> Matrix3<f64> {
        self.covariance
    }
}

impl LinearizeMeasurement<State> for PointModel {
    fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f64, 3, 16>, FilterError> {
        let attitude = attitude_matrix(state);
        let mut jacobian = SMatrix::<f64, 3, 16>::zeros();
        let (first, beside) = match self.shown {
            Point::Position => (0, self.lever_arm),
            Point::Velocity => {
                let of_bias = attitude * self.lever_arm.cross_matrix();
                jacobian.fixed_view_mut::<3, 3>(0, 12).copy_from(&of_bias);
                (3, self.swing(state))
            }
        };
        jacobian.fixed_view_mut::<3, 3>(0, first).fill_with_identity();
        let of_attitude = -(attitude * beside).cross_matrix();
        jacobian.fixed_view_mut::<3, 3>(0, 6).copy_from(&of_attitude);
        Ok(jacobian)
    }
}

/// The same without its third number, for a sensor that finds no height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct GroundModel(pub(super) PointModel);

impl MeasurementModel<State> for GroundModel {
    type Z = Vector2<f64>;
}

impl GaussianMeasurement<State> for GroundModel {
    fn observe(&self, state: &State) -> Vector2<f64> {
        self.0.observe(state).xy()
    }

    fn measurement_noise(&self, _: &State) -> Matrix2<f64> {
        self.0.covariance.fixed_view::<2, 2>(0, 0).into_owned()
    }
}

impl LinearizeMeasurement<State> for GroundModel {
    fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f64, 2, 16>, FilterError> {
        Ok(self.0.observation_jacobian(state)?.fixed_rows::<2>(0).into_owned())
    }
}

/// What a sensor with a single number shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Number {
    /// The height above the origin, with the bias of the barometer.
    BaroHeight,
    /// The distance to a level floor at this height above the origin, along the down axis of the body.
    Range { floor: f64 },
    /// Where the forward axis of the body points, from north towards east, in rad.
    Heading,
}

/// The number that such a sensor should show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NumberModel {
    pub(super) shown: Number,
    pub(super) variance: f64,
}

impl NumberModel {
    /// Whether the vehicle is upright enough for the sensor to show anything.
    pub(super) fn is_upright(&self, state: &State) -> bool {
        let attitude = attitude_matrix(state);
        match self.shown {
            Number::BaroHeight => true,
            Number::Range { .. } => attitude.m33 > STEEPEST,
            Number::Heading => libm::hypot(attitude.m11, attitude.m21) > STEEPEST,
        }
    }

    /// The number that the sensor should show in this state.
    pub(super) fn expected(&self, state: &State) -> f64 {
        let height = -state.position.si().z;
        let attitude = attitude_matrix(state);
        match self.shown {
            Number::BaroHeight => height + state.baro_bias().unwrap_or_default().value,
            Number::Range { floor } => (height - floor) / attitude.m33,
            Number::Heading => libm::atan2(attitude.m21, attitude.m11),
        }
    }

    /// How [`expected`](Self::expected) changes with the state.
    pub(super) fn expected_change(&self, state: &State) -> SMatrix<f64, 1, 16> {
        let attitude = attitude_matrix(state);
        let (of_height, of_attitude, of_bias) = match self.shown {
            Number::BaroHeight => (1.0, Vector3::zeros(), 1.0),
            Number::Range { .. } => {
                let cosine = attitude.m33;
                let slope = -self.expected(state) / cosine;
                let of_attitude = Vector3::new(attitude.m23, -attitude.m13, 0.0) * slope;
                (1.0 / cosine, of_attitude, 0.0)
            }
            Number::Heading => {
                let nose = attitude.column(0);
                let slope = -nose.z / (nose.x * nose.x + nose.y * nose.y);
                (0.0, Vector3::new(nose.x * slope, nose.y * slope, 1.0), 0.0)
            }
        };
        let mut row = SMatrix::<f64, 1, 16>::zeros();
        row.fixed_view_mut::<1, 1>(0, 2).fill(-of_height);
        row.fixed_view_mut::<1, 3>(0, 6).copy_from(&of_attitude.transpose());
        row.fixed_view_mut::<1, 1>(0, 15).fill(of_bias);
        row
    }
}

impl MeasurementModel<State> for NumberModel {
    type Z = Vector1<f64>;
}

impl GaussianMeasurement<State> for NumberModel {
    fn observe(&self, state: &State) -> Vector1<f64> {
        Vector1::new(self.expected(state))
    }

    fn measurement_noise(&self, _: &State) -> Matrix1<f64> {
        Matrix1::new(self.variance)
    }
}

impl LinearizeMeasurement<State> for NumberModel {
    fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f64, 1, 16>, FilterError> {
        Ok(self.expected_change(state))
    }
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use estimate::model::{GaussianMeasurement, LinearizeMeasurement};
    use nalgebra::{Const, Matrix3, SMatrix, SVector, UnitQuaternion, Vector3};
    use uom::si::f64::{Length, Velocity};
    use uom::si::length::meter;
    use uom::si::velocity::meter_per_second;

    use super::{GroundModel, Number, NumberModel, Point, PointModel, State};
    use crate::{Rot, Vec3};

    fn state(tilt: Vector3<f64>) -> State {
        State::new(
            Vec3::from_si(Vector3::new(2.0, -3.0, -4.0)),
            Vec3::from_si(Vector3::new(1.0, 2.0, 0.5)),
            Rot::from_raw(UnitQuaternion::from_scaled_axis(tilt)),
        )
        .with_biases(Vec3::zeros(), Vec3::from_si(Vector3::new(0.1, -0.2, 0.05)))
        .with_baro_bias(Length::new::<meter>(12.0))
    }

    fn point(shown: Point, lever_arm: Vector3<f64>) -> PointModel {
        PointModel {
            shown,
            gyro: Vector3::new(1.0, -2.0, 0.5),
            lever_arm,
            covariance: Matrix3::identity(),
        }
    }

    fn assert_jacobian_matches<M, const R: usize>(name: &str, model: &M, state: &State)
    where
        M: LinearizeMeasurement<State>,
        M::Z: Manifold<Scalar = f64, Dim = Const<R>>,
    {
        let mut numerical = SMatrix::<f64, R, 16>::zeros();
        for (index, mut column) in numerical.column_iter_mut().enumerate() {
            let mut step = SVector::<f64, 16>::zeros();
            step[index] = 1e-4;
            let [ahead, behind] = [step, -step].map(|step| model.observe(&state.boxplus(&step)));
            column.copy_from(&(ahead.boxminus(&behind) / 2e-4));
        }
        let error = (model.observation_jacobian(state).unwrap() - numerical).amax();
        assert!(error < 1e-6, "{name}: largest difference {error:e}");
    }

    #[test]
    fn the_jacobians_match_differences() {
        for tilt in [Vector3::new(0.3, -0.4, 1.7), Vector3::new(-0.5, 0.2, -2.5)] {
            let state = state(tilt);
            for shown in [Point::Position, Point::Velocity] {
                let model = point(shown, Vector3::new(0.3, -0.1, 0.2));
                assert_jacobian_matches("point", &model, &state);
                assert_jacobian_matches("along the ground", &GroundModel(model), &state);
            }
            for shown in [Number::BaroHeight, Number::Range { floor: -1.0 }, Number::Heading] {
                let model = NumberModel { shown, variance: 1.0 };
                assert_jacobian_matches("number", &model, &state);
            }
        }
    }

    fn number(shown: Number, state: &State) -> f64 {
        let model = NumberModel { shown, variance: 1.0 };
        model.expected(state)
    }

    #[test]
    fn each_number_is_what_the_sensor_shows() {
        let level = state(Vector3::new(0.0, 0.0, 1.0));
        assert_eq!(number(Number::BaroHeight, &level), 16.0);
        assert_eq!(number(Number::Range { floor: 0.0 }, &level), 4.0);
        assert_eq!(number(Number::Range { floor: 1.5 }, &level), 2.5);
        assert!((number(Number::Heading, &level) - 1.0).abs() < 1e-12);
        // At 60 degrees, the floor is twice as far away as it is below.
        let tilted = state(Vector3::new(60_f64.to_radians(), 0.0, 0.0));
        assert!((number(Number::Range { floor: 0.0 }, &tilted) - 8.0).abs() < 1e-9);
    }

    #[test]
    fn a_sensor_shows_nothing_of_a_vehicle_on_its_side() {
        let is_upright = |shown, tilt: Vector3<f64>| {
            let model = NumberModel { shown, variance: 1.0 };
            model.is_upright(&state(tilt))
        };
        let (roll, pitch) = (Vector3::x() * 1.2, Vector3::y() * 1.2);
        for (shown, rolled, pitched) in [
            (Number::BaroHeight, true, true),
            (Number::Range { floor: 0.0 }, false, false),
            (Number::Heading, true, false),
        ] {
            assert!(is_upright(shown, Vector3::zeros()));
            assert_eq!(is_upright(shown, roll), rolled, "{shown:?}");
            assert_eq!(is_upright(shown, pitch), pitched, "{shown:?}");
        }
    }

    #[test]
    fn a_velocity_is_that_of_the_point_with_the_lever_arm() {
        let model = point(Point::Velocity, Vector3::x());
        let found = model.observe(&state(Vector3::zeros()));
        // It turns by (0.9, -1.8, 0.45) rad/s without the bias.
        assert!((found - Vector3::new(1.0, 2.45, 2.3)).norm() < 1e-12, "{found}");
    }

    /// What [`LocalConfig::observations`](crate::LocalConfig::observations) says, against the models.
    #[test]
    fn each_measurement_depends_on_the_states_that_it_shows() {
        use crate::layout::tests::{assert_shows, some_noise};
        use crate::{BodySpeedModel, LocalConfig, LocalNavigator, MeasurementKind, Observer};

        assert_eq!(LocalNavigator::layout().states().count(), 16);
        let config = LocalConfig::new(some_noise());
        let state = state(Vector3::new(0.3, -0.4, 1.7));
        let number = |shown| NumberModel { shown, variance: 1.0 }.expected_change(&state);
        let at_the_vehicle = |shown| point(shown, Vector3::zeros()).observation_jacobian(&state).unwrap();
        for seen in config.observations() {
            let (name, states) = (seen.observer.name(), seen.states);
            match seen.observer {
                Observer::Measurement(MeasurementKind::Position(_)) => {
                    assert_shows(name, states, &at_the_vehicle(Point::Position));
                }
                Observer::Measurement(MeasurementKind::Velocity(_)) => {
                    assert_shows(name, states, &at_the_vehicle(Point::Velocity));
                }
                Observer::Measurement(MeasurementKind::Heading(_)) => {
                    assert_shows(name, states, &number(Number::Heading));
                }
                Observer::Measurement(MeasurementKind::BaroHeight) => {
                    assert_shows(name, states, &number(Number::BaroHeight));
                }
                Observer::Measurement(MeasurementKind::Range) => {
                    assert_shows(name, states, &number(Number::Range { floor: 0.0 }));
                }
                Observer::Measurement(MeasurementKind::Odometry(_)) => {
                    let sigma = Velocity::new::<meter_per_second>(0.1);
                    let model = BodySpeedModel::forward(sigma).unwrap();
                    assert_shows(name, states, &model.observation_jacobian(&state).unwrap());
                }
                other => panic!("{other:?} has no model here"),
            }
        }
        let without_floor = LocalConfig { floor: None, ..config };
        assert_eq!(
            (config.observations().count(), without_floor.observations().count()),
            (6, 5)
        );
    }
}
