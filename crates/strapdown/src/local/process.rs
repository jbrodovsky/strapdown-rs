//! How the state moves on a local plane, for the filter.

use estimate::FilterError;
use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
use nalgebra::SMatrix;

use super::State;
use crate::process::{ins_jacobian, noise_matrix};
use crate::state::mechanize_in;
use crate::surroundings::OnLocalPlane;
use crate::{InsNoise, Motion};

/// [`InsNoise`] where the ground doesn't turn and gravity is the same everywhere.
#[derive(Clone, Copy, Debug)]
pub(super) struct LocalProcess(pub(super) InsNoise);

impl ProcessModel<State> for LocalProcess {
    type Input = Motion;
}

impl GaussianProcess<State> for LocalProcess {
    fn transition(&self, state: &State, motion: &Motion) -> State {
        mechanize_in::<OnLocalPlane, _, _, _, _>(state, motion)
    }

    fn process_noise(&self, _: &State, motion: &Motion) -> SMatrix<f64, 16, 16> {
        noise_matrix::<16, { crate::blocks::STANDARD }>(&self.0, motion.duration.value)
    }
}

impl LinearizeProcess<State> for LocalProcess {
    fn transition_jacobian(&self, state: &State, motion: &Motion) -> Result<SMatrix<f64, 16, 16>, FilterError> {
        Ok(ins_jacobian::<OnLocalPlane, _, _, _, _>(state, motion))
    }
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use estimate::model::{GaussianProcess, LinearizeProcess};
    use nalgebra::{SMatrix, SVector, UnitQuaternion, Vector3};
    use uom::si::f64::Time;
    use uom::si::time::second;

    use super::{LocalProcess, State};
    use crate::local::tests::noise;
    use crate::{Motion, Rot, Vec3};

    fn state() -> State {
        State::new(
            Vec3::from_si(Vector3::new(4.0, -1.0, -2.0)),
            Vec3::from_si(Vector3::new(3.0, -2.0, 1.0)),
            Rot::from_raw(UnitQuaternion::from_scaled_axis(Vector3::new(0.3, -0.8, 1.7))),
        )
        .with_biases(
            Vec3::from_si(Vector3::new(0.05, 0.02, -0.1)),
            Vec3::from_si(Vector3::new(0.01, 0.002, -0.01)),
        )
    }

    fn motion(seconds: f64) -> Motion {
        Motion {
            rotation: Vec3::from_si(Vector3::new(1.0, -3.0, 2.0) * seconds),
            velocity: Vec3::from_si(Vector3::new(3.0, 5.0, -12.0) * seconds),
            duration: Time::new::<second>(seconds),
        }
    }

    #[test]
    fn without_a_force_it_falls_with_standard_gravity_and_does_not_turn() {
        let start = state().with_biases(Vec3::zeros(), Vec3::zeros());
        let falling = Motion {
            rotation: Vec3::zeros(),
            velocity: Vec3::zeros(),
            duration: Time::new::<second>(2.0),
        };
        let end = LocalProcess(noise()).transition(&start, &falling);
        let gravity = Vector3::new(0.0, 0.0, 9.806_65);
        assert!((end.velocity - start.velocity).si().metric_distance(&(gravity * 2.0)) < 1e-12);
        let expected = start.velocity.si() * 2.0 + gravity * 2.0;
        assert!((end.position - start.position).si().metric_distance(&expected) < 1e-12);
        assert_eq!(end.attitude, start.attitude);
    }

    #[test]
    fn the_jacobian_matches_differences() {
        let process = LocalProcess(noise());
        let motion = motion(0.01);
        let analytic = process.transition_jacobian(&state(), &motion).unwrap();
        let mut numerical = SMatrix::<f64, 16, 16>::zeros();
        for (index, mut column) in numerical.column_iter_mut().enumerate() {
            let mut step = SVector::<f64, 16>::zeros();
            step[index] = 1e-4;
            let [ahead, behind] = [step, -step].map(|step| process.transition(&state().boxplus(&step), &motion));
            column.copy_from(&(ahead.boxminus(&behind) / 2e-4));
        }
        let error = (analytic - numerical).amax();
        assert!(error < 2e-5, "largest difference {error:e}");
    }
}
