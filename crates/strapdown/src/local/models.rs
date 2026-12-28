//! What the filter expects of each measurement, now or a little while ago.

use estimate::FilterError;
use estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use nalgebra::{Matrix1, Matrix3, SMatrix, Vector1, Vector3};

use super::State;
use super::travel::Since;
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

/// The position or the velocity of such a point, when it was measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PointModel {
    pub(super) shown: Point,
    pub(super) since: Since,
    /// Forward, right and down of the vehicle.
    pub(super) lever_arm: Vector3<f64>,
    pub(super) covariance: Matrix3<f64>,
}

impl PointModel {
    /// How the lever arm makes the point move, along the axes of the body.
    fn swing(&self, state: &State) -> Vector3<f64> {
        (self.since.gyro - state.gyro_bias().si()).cross(&self.lever_arm)
    }
}

impl MeasurementModel<State> for PointModel {
    type Z = Vector3<f64>;
}

impl GaussianMeasurement<State> for PointModel {
    fn observe(&self, state: &State) -> Vector3<f64> {
        let then = self.since.state(state);
        match self.shown {
            Point::Position => then.position.si() + then.attitude.raw() * self.lever_arm,
            Point::Velocity => then.velocity.si() + then.attitude.raw() * self.swing(state),
        }
    }

    fn measurement_noise(&self, _: &State) -> Matrix3<f64> {
        self.covariance
    }
}

impl LinearizeMeasurement<State> for PointModel {
    fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f64, 3, 16>, FilterError> {
        let then = self.since.state(state);
        let attitude = attitude_matrix(&then);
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
        Ok(jacobian * self.since.jacobian(state))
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

/// The number that a sensor should have shown when it measured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct NumberModel {
    pub(super) shown: Number,
    pub(super) since: Since,
    pub(super) variance: f64,
}

impl NumberModel {
    /// Whether the vehicle was upright enough then for the sensor to show anything.
    pub(super) fn is_upright(&self, state: &State) -> bool {
        let attitude = attitude_matrix(&self.since.state(state));
        match self.shown {
            Number::BaroHeight => true,
            Number::Range { .. } => attitude.m33 > STEEPEST,
            Number::Heading => libm::hypot(attitude.m11, attitude.m21) > STEEPEST,
        }
    }

    /// The number that the sensor should have shown, if the state is `now` at present.
    pub(super) fn expected(&self, now: &State) -> f64 {
        self.number(&self.since.state(now))
    }

    /// How [`expected`](Self::expected) changes with the state.
    pub(super) fn expected_change(&self, now: &State) -> SMatrix<f64, 1, 16> {
        self.row(&self.since.state(now)) * self.since.jacobian(now)
    }

    /// The number for the state of the time of the measurement.
    fn number(&self, then: &State) -> f64 {
        let height = -then.position.si().z;
        let attitude = attitude_matrix(then);
        match self.shown {
            Number::BaroHeight => height + then.baro_bias().unwrap_or_default().value,
            Number::Range { floor } => (height - floor) / attitude.m33,
            Number::Heading => libm::atan2(attitude.m21, attitude.m11),
        }
    }

    /// How the number changes with the position, the attitude and the bias of the barometer of that state.
    fn row(&self, then: &State) -> SMatrix<f64, 1, 16> {
        let attitude = attitude_matrix(then);
        let (of_height, of_attitude, of_bias) = match self.shown {
            Number::BaroHeight => (1.0, Vector3::zeros(), 1.0),
            Number::Range { .. } => {
                let cosine = attitude.m33;
                let slope = -self.number(then) / cosine;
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
    use uom::si::f64::Length;
    use uom::si::length::meter;

    use super::super::travel::Travel;
    use super::{Number, NumberModel, Point, PointModel, Since, State};
    use crate::{Micros, Rot, Vec3};

    fn state(tilt: Vector3<f64>) -> State {
        State::new(
            Vec3::from_si(Vector3::new(2.0, -3.0, -4.0)),
            Vec3::from_si(Vector3::new(1.0, 2.0, 0.5)),
            Rot::from_raw(UnitQuaternion::from_scaled_axis(tilt)),
        )
        .with_biases(Vec3::zeros(), Vec3::from_si(Vector3::new(0.1, -0.2, 0.05)))
        .with_baro_bias(Length::new::<meter>(12.0))
    }

    /// A vehicle that turned at this rate for no time.
    fn now() -> Since {
        let mut travel = Travel::new(Micros(0));
        let gyro = Vector3::new(1.0, -2.0, 0.5);
        travel.go_on(Micros(0), Vec3::zeros(), Vec3::zeros(), gyro);
        travel.since(Micros(0)).unwrap()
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
                let model = PointModel {
                    shown,
                    since: now(),
                    lever_arm: Vector3::new(0.3, -0.1, 0.2),
                    covariance: Matrix3::identity(),
                };
                assert_jacobian_matches("point", &model, &state);
            }
            for shown in [Number::BaroHeight, Number::Range { floor: -1.0 }, Number::Heading] {
                let model = NumberModel {
                    shown,
                    since: now(),
                    variance: 1.0,
                };
                assert_jacobian_matches("number", &model, &state);
            }
        }
    }

    fn number(shown: Number, state: &State) -> f64 {
        let model = NumberModel {
            shown,
            since: now(),
            variance: 1.0,
        };
        model.number(state)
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
            let model = NumberModel {
                shown,
                since: now(),
                variance: 1.0,
            };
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
        let model = PointModel {
            shown: Point::Velocity,
            since: now(),
            lever_arm: Vector3::new(1.0, 0.0, 0.0),
            covariance: Matrix3::identity(),
        };
        let found = model.observe(&state(Vector3::zeros()));
        // It turns by (0.9, -1.8, 0.45) rad/s without the bias.
        assert!((found - Vector3::new(1.0, 2.45, 2.3)).norm() < 1e-12, "{found}");
    }
}
