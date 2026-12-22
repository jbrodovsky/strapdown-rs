//! What a filter must be able to do for [`Ins`](crate::Ins) to run it.

use estimate::filter::{Predict, Update};
use estimate::gaussian::GaussianReport;
use nalgebra::{Const, RealField};

use crate::{Coast, GroundVelocityModel, InsNoise, PositionModel, VelocityModel};

/// A filter that [`Ins`](crate::Ins) can run.
///
/// These are the `estimate` filters whose state is a [`NavState`](crate::NavState), whose belief
/// is a [`Gaussian`](estimate::gaussian::Gaussian), and which accept the process models
/// [`InsNoise`] and [`Coast`] and the measurement models [`PositionModel`], [`VelocityModel`] and
/// [`GroundVelocityModel`]. Every such filter has this trait, and nothing else can.
pub trait InsFilter<T: RealField + Copy, const E: usize, const N: usize>:
    sealed::GaussianBelief<T, E, N>
    + Predict<InsNoise<E>>
    + Predict<Coast>
    + Update<PositionModel<T>, Report = GaussianReport<T, Const<3>>>
    + Update<VelocityModel<T>, Report = GaussianReport<T, Const<3>>>
    + Update<GroundVelocityModel<T>, Report = GaussianReport<T, Const<2>>>
{
}

impl<F, T: RealField + Copy, const E: usize, const N: usize> InsFilter<T, E, N> for F where
    F: sealed::GaussianBelief<T, E, N>
        + Predict<InsNoise<E>>
        + Predict<Coast>
        + Update<PositionModel<T>, Report = GaussianReport<T, Const<3>>>
        + Update<VelocityModel<T>, Report = GaussianReport<T, Const<3>>>
        + Update<GroundVelocityModel<T>, Report = GaussianReport<T, Const<2>>>
{
}

mod sealed {
    use estimate::covariance::Covariance;
    use estimate::filter::Filter;
    use estimate::gaussian::Gaussian;
    use nalgebra::{Const, RealField, SMatrix};

    use crate::NavState;

    /// Reads the belief of a filter without naming how it stores the covariance.
    pub trait GaussianBelief<T: RealField + Copy, const E: usize, const N: usize>:
        Filter<State = NavState<T, E, N>>
    {
        /// The mean of the belief.
        fn mean(&self) -> NavState<T, E, N>;

        /// The covariance of the belief.
        fn covariance(&self) -> SMatrix<T, N, N>;
    }

    impl<F, C, T: RealField + Copy, const E: usize, const N: usize> GaussianBelief<T, E, N> for F
    where
        F: Filter<State = NavState<T, E, N>, Belief = Gaussian<NavState<T, E, N>, C>>,
        C: Covariance<T, Const<N>>,
    {
        fn mean(&self) -> NavState<T, E, N> {
            *self.belief().mean()
        }

        fn covariance(&self) -> SMatrix<T, N, N> {
            self.belief().covariance().dense()
        }
    }
}
