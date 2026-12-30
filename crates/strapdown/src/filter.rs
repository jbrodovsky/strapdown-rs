//! What a filter must be able to do for [`Ins`](crate::Ins) to run it.

use estimate::filter::{InflateObserved, Predict, Update};
use estimate::gaussian::GaussianReport;
use nalgebra::{Const, RealField};

use crate::{
    AirspeedModel, BaroModel, BodySpeedModel, GravityModel, GroundPositionModel, GroundVelocityModel, InsNoise,
    MagModel, PositionModel, RestModel, SideslipModel, VelocityModel,
};

/// A filter that [`Ins`](crate::Ins) can run.
///
/// These are the `estimate` filters whose state is a [`NavState`](crate::NavState), whose belief
/// is a [`Gaussian`](estimate::gaussian::Gaussian), and which accept the process model
/// [`InsNoise`] and the measurement models [`PositionModel`], [`GroundPositionModel`], [`VelocityModel`],
/// [`GroundVelocityModel`], [`BaroModel`], [`MagModel`], [`AirspeedModel`], [`SideslipModel`], [`GravityModel`] and [`RestModel`]. Every such filter has this trait, and nothing else can.
///
/// **For a process model of one's own,** wrap one of `estimate`'s filters in a type that has the same traits. In its
/// `Predict<InsNoise>` it may do what it likes with the state. In all others it calls the filter inside. That takes
/// about 45 lines, and `examples/own_estimators.rs` in `strapdown-examples` has an example. For states of a sensor that only
/// change with the time, [`WithOutside`](crate::WithOutside) is such a type.
///
/// Two things are there for the gate that an INS puts before each measurement:
///
/// - `Clone`: an update is made on a copy, which replaces the filter if the measurement is accepted.
///   So each update with a gate needs memory for a second filter for a moment.
/// - [`InflateObserved`]: after a rejection, the filter grows less sure of what was measured.
pub trait InsFilter<T: RealField + Copy, const E: usize, const N: usize, const B: u32 = { crate::blocks::STANDARD }>:
    sealed::GaussianBelief<T, E, N, B>
    + Predict<InsNoise>
    + Update<PositionModel<T>, Report = GaussianReport<T, Const<3>>>
    + Update<GroundPositionModel<T>, Report = GaussianReport<T, Const<2>>>
    + Update<VelocityModel<T>, Report = GaussianReport<T, Const<3>>>
    + Update<GroundVelocityModel<T>, Report = GaussianReport<T, Const<2>>>
    + Update<BaroModel<T>, Report = GaussianReport<T, Const<1>>>
    + Update<MagModel<T>, Report = GaussianReport<T, Const<1>>>
    + Update<AirspeedModel<T>, Report = GaussianReport<T, Const<1>>>
    + Update<SideslipModel<T>, Report = GaussianReport<T, Const<1>>>
    + Update<BodySpeedModel<T>, Report = GaussianReport<T, Const<1>>>
    + Update<GravityModel<T>, Report = GaussianReport<T, Const<3>>>
    + Update<RestModel<T>, Report = GaussianReport<T, Const<6>>>
    + InflateObserved<PositionModel<T>>
    + InflateObserved<GroundPositionModel<T>>
    + InflateObserved<VelocityModel<T>>
    + InflateObserved<GroundVelocityModel<T>>
    + InflateObserved<BaroModel<T>>
    + InflateObserved<MagModel<T>>
    + InflateObserved<AirspeedModel<T>>
    + InflateObserved<SideslipModel<T>>
    + InflateObserved<BodySpeedModel<T>>
    + InflateObserved<GravityModel<T>>
    + InflateObserved<RestModel<T>>
    + Clone
{
}

impl<F, T: RealField + Copy, const E: usize, const N: usize, const B: u32> InsFilter<T, E, N, B> for F where
    F: sealed::GaussianBelief<T, E, N, B>
        + Predict<InsNoise>
        + Update<PositionModel<T>, Report = GaussianReport<T, Const<3>>>
        + Update<GroundPositionModel<T>, Report = GaussianReport<T, Const<2>>>
        + Update<VelocityModel<T>, Report = GaussianReport<T, Const<3>>>
        + Update<GroundVelocityModel<T>, Report = GaussianReport<T, Const<2>>>
        + Update<BaroModel<T>, Report = GaussianReport<T, Const<1>>>
        + Update<MagModel<T>, Report = GaussianReport<T, Const<1>>>
        + Update<AirspeedModel<T>, Report = GaussianReport<T, Const<1>>>
        + Update<SideslipModel<T>, Report = GaussianReport<T, Const<1>>>
        + Update<BodySpeedModel<T>, Report = GaussianReport<T, Const<1>>>
        + Update<GravityModel<T>, Report = GaussianReport<T, Const<3>>>
        + Update<RestModel<T>, Report = GaussianReport<T, Const<6>>>
        + InflateObserved<PositionModel<T>>
        + InflateObserved<GroundPositionModel<T>>
        + InflateObserved<VelocityModel<T>>
        + InflateObserved<GroundVelocityModel<T>>
        + InflateObserved<BaroModel<T>>
        + InflateObserved<MagModel<T>>
        + InflateObserved<AirspeedModel<T>>
        + InflateObserved<SideslipModel<T>>
        + InflateObserved<BodySpeedModel<T>>
        + InflateObserved<GravityModel<T>>
        + InflateObserved<RestModel<T>>
        + Clone
{
}

mod sealed {
    use estimate::covariance::Covariance;
    use estimate::filter::Filter;
    use estimate::gaussian::Gaussian;
    use nalgebra::{Const, RealField, SMatrix};

    use crate::NavState;

    /// Reads the belief of a filter without naming how it stores the covariance.
    pub trait GaussianBelief<
        T: RealField + Copy,
        const E: usize,
        const N: usize,
        const B: u32 = { crate::blocks::STANDARD },
    >: Filter<State = NavState<T, E, N, B>>
    {
        /// The mean of the belief.
        fn mean(&self) -> NavState<T, E, N, B>;

        /// The covariance of the belief.
        fn covariance(&self) -> SMatrix<T, N, N>;
    }

    impl<F, C, T: RealField + Copy, const E: usize, const N: usize, const B: u32> GaussianBelief<T, E, N, B> for F
    where
        F: Filter<State = NavState<T, E, N, B>, Belief = Gaussian<NavState<T, E, N, B>, C>>,
        C: Covariance<T, Const<N>>,
    {
        fn mean(&self) -> NavState<T, E, N, B> {
            *self.belief().mean()
        }

        fn covariance(&self) -> SMatrix<T, N, N> {
            self.belief().covariance().dense()
        }
    }
}

#[cfg(test)]
mod tests {
    use estimate::gaussian::{Ekf, Ukf};

    use super::InsFilter;
    use crate::blocks::{GYRO_BIAS, NONE, STANDARD, WIND};
    use crate::{NavState, NavState15, NavState16, NavState19, NavState21};

    /// This compiles only if they do.
    #[test]
    fn the_ekf_and_the_ukf_can_run_an_ins() {
        const fn check<
            F: InsFilter<T, E, N, B>,
            T: nalgebra::RealField + Copy,
            const E: usize,
            const N: usize,
            const B: u32,
        >() {
        }
        check::<Ekf<NavState15<f64>>, f64, 0, 15, STANDARD>();
        check::<Ekf<NavState15<f32>>, f32, 0, 15, STANDARD>();
        check::<Ukf<NavState15<f64>>, f64, 0, 15, STANDARD>();
        check::<Ukf<NavState15<f32>>, f32, 0, 15, STANDARD>();
        check::<Ekf<NavState16<f32>>, f32, 1, 16, STANDARD>();
        check::<Ukf<NavState16<f64>>, f64, 1, 16, STANDARD>();
        check::<Ekf<NavState19<f64>>, f64, 4, 19, STANDARD>();
        check::<Ukf<NavState19<f32>>, f32, 4, 19, STANDARD>();
        check::<Ekf<NavState21<f32>>, f32, 6, 21, STANDARD>();
        check::<Ukf<NavState21<f64>>, f64, 6, 21, STANDARD>();
        check::<Ekf<NavState<f64, 0, 9, NONE>>, f64, 0, 9, NONE>();
        check::<Ukf<NavState<f32, 2, 14, { GYRO_BIAS | WIND }>>, f32, 2, 14, { GYRO_BIAS | WIND }>();
    }
}
