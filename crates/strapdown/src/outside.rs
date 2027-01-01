//! States that a crate outside of this one brings.
//!
//! A sensor that this library doesn't know may have an error that lasts: a camera is mounted at an angle that nobody
//! has measured, or a sonar takes the wrong speed of sound. A filter with states for such an error learns it. Four things
//! make one:
//!
//! 1. An [`OutsideBlock`] says what the states are called, how uncertain they start, and how they change.
//! 2. A [`NavState`] has room for them with [`blocks::outside`](crate::blocks::outside) in its list.
//! 3. [`WithOutside`] wraps a filter of `estimate`, so that it moves these states along with the others.
//! 4. A [`CustomMeasurement`](crate::CustomMeasurement) sees them, by [`NavState::outside`].
//!
//! # Examples
//!
//! The scale error of a sonar, which drifts as the water gets warmer:
//!
//! ```
//! use strapdown::estimate::covariance::Dense;
//! use strapdown::estimate::gaussian::Ekf;
//! use strapdown::nalgebra::Matrix1;
//! use strapdown::uom::si::f64::Time;
//! use strapdown::{BlockSigmas, NavState, OutsideBlock, OutsideStates, StartState, WithOutside, blocks};
//!
//! #[derive(Clone, Copy, Debug)]
//! struct SonarScale;
//!
//! impl OutsideBlock<1> for SonarScale {
//!     const STATES: &'static OutsideStates = &OutsideStates {
//!         name: "sonar scale",
//!         states: &[("error", "")],
//!     };
//!
//!     fn start_covariance(&self) -> Matrix1<f64> {
//!         Matrix1::new(0.02 * 0.02)
//!     }
//!
//!     fn process_noise(&self, interval: Time) -> Matrix1<f64> {
//!         Matrix1::new(1e-5 * 1e-5 * interval.value)
//!     }
//! }
//!
//! const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::outside(1);
//! type State = NavState<f64, { blocks::extra_states(LIST) }, { blocks::error_states(LIST) }, LIST>;
//!
//! fn filter(start: &StartState) -> Result<WithOutside<Ekf<State>, SonarScale, 1>, Box<dyn std::error::Error>> {
//!     let covariance = start.covariance_with_outside::<f64, _, 1, 16, LIST>(&BlockSigmas::default(), &SonarScale)?;
//!     Ok(WithOutside::new(Ekf::new(start.mean_with_blocks(), Dense::new(covariance)?)?, SonarScale))
//! }
//!
//! let layout = State::layout().with_outside(SonarScale::STATES).unwrap();
//! assert_eq!(layout.states().last().unwrap().block.name(), "sonar scale");
//! ```

use estimate::FilterError;
use estimate::filter::{Filter, InflateObserved, Predict, Update, UpdateReport};
use estimate::model::{GaussianProcess, LinearizeProcess, MeasurementModel, ProcessModel};
use nalgebra::{RealField, SMatrix};
use uom::si::f64::Time;

use crate::state::{Groups, narrow};
use crate::{InsNoise, Motion, NavState};

/// What the states of an [`OutsideBlock`] are called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutsideStates {
    /// The name of the block for a table, such as `sonar scale`.
    pub name: &'static str,
    /// The name and the unit of each state, in their order. The unit of a ratio is empty.
    pub states: &'static [(&'static str, &'static str)],
}

/// `COUNT` states that this library doesn't know, and how they change.
///
/// **Each step is linear in the states and depends on nothing else but the time.** That is enough for a constant, a random
/// walk, a drift, and a [`GaussMarkov`](crate::GaussMarkov) process. States that change with the motion of the vehicle, or
/// that move it, need a [filter of your own](crate::InsFilter).
///
/// The numbers are in the units of [`STATES`](Self::STATES). The [module](self) has an example.
///
/// A program in which a block, its `COUNT` and the list of the state don't agree does not build:
///
/// ```compile_fail,E0080
/// use strapdown::nalgebra::Matrix1;
/// use strapdown::{BlockSigmas, NavError, OutsideBlock, OutsideStates, StartState, blocks};
///
/// struct Scale;
///
/// impl OutsideBlock<1> for Scale {
///     const STATES: &'static OutsideStates = &OutsideStates { name: "scale", states: &[("error", "")] };
///
///     fn start_covariance(&self) -> Matrix1<f64> {
///         Matrix1::new(1e-4)
///     }
/// }
///
/// // The list has room for two states, and the block has one.
/// fn covariance(start: &StartState) -> Result<strapdown::nalgebra::SMatrix<f64, 11, 11>, NavError> {
///     start.covariance_with_outside::<f64, _, 1, 11, { blocks::outside(2) }>(&BlockSigmas::default(), &Scale)
/// }
///
/// fn main() {
///     let _: fn(&StartState) -> _ = covariance;
/// }
/// ```
pub trait OutsideBlock<const COUNT: usize> {
    /// What the states are called. There have to be `COUNT` of them, or a program with a [`WithOutside`] does not build.
    const STATES: &'static OutsideStates;

    /// How uncertain the states are at the start. It has to be positive definite, as every covariance of a filter.
    fn start_covariance(&self) -> SMatrix<f64, COUNT, COUNT>;

    /// The matrix by which the states are multiplied in a step over `interval`. Constant states and random walks keep the
    /// identity, which is the default.
    fn transition(&self, interval: Time) -> SMatrix<f64, COUNT, COUNT> {
        let _ = interval;
        SMatrix::identity()
    }

    /// The covariance that a step over `interval` adds. The default is none, for constant states.
    ///
    /// **Steps have different lengths.** A random walk adds a variance in proportion to the time.
    fn process_noise(&self, interval: Time) -> SMatrix<f64, COUNT, COUNT> {
        let _ = interval;
        SMatrix::zeros()
    }
}

/// [`InsNoise`] with the states of an [`OutsideBlock`]: the process model that a [`WithOutside`] gives to its filter.
#[derive(Clone, Copy, Debug)]
pub struct NoiseWithOutside<P, const COUNT: usize> {
    /// How all other states change.
    pub noise: InsNoise,
    /// How the outside ones change.
    pub block: P,
}

impl<P: OutsideBlock<COUNT>, const COUNT: usize> NoiseWithOutside<P, COUNT> {
    /// Where the block begins in the error state. Fails the build if `N` and `B` have no outside block of `COUNT` states, or
    /// if the block names another number of them.
    pub(crate) const fn start<const N: usize, const B: u32>() -> usize {
        const {
            assert!(
                P::STATES.states.len() == COUNT,
                "an OutsideBlock has to name as many states as it has"
            );
            match Groups::chosen::<N, B>().outside {
                Some(start) if N.saturating_sub(start) == COUNT => start,
                _ => panic!(
                    "the list of blocks of the NavState needs blocks::outside with the COUNT of the OutsideBlock"
                ),
            }
        }
    }
}

impl<P, T, const COUNT: usize, const E: usize, const N: usize, const B: u32> ProcessModel<NavState<T, E, N, B>>
    for NoiseWithOutside<P, COUNT>
where
    P: OutsideBlock<COUNT>,
    T: RealField + Copy,
{
    type Input = Motion;
}

impl<P, T, const COUNT: usize, const E: usize, const N: usize, const B: u32> GaussianProcess<NavState<T, E, N, B>>
    for NoiseWithOutside<P, COUNT>
where
    P: OutsideBlock<COUNT>,
    T: RealField + Copy,
{
    fn transition(&self, state: &NavState<T, E, N, B>, motion: &Motion) -> NavState<T, E, N, B> {
        let _ = Self::start::<N, B>();
        let moved = self.noise.transition(state, motion);
        moved.outside::<COUNT>().map_or(moved, |states| {
            moved.with_outside(&(self.block.transition(motion.duration) * states))
        })
    }

    fn process_noise(&self, state: &NavState<T, E, N, B>, motion: &Motion) -> SMatrix<T, N, N> {
        let start = Self::start::<N, B>();
        let mut noise = self.noise.process_noise(state, motion);
        let added = self.block.process_noise(motion.duration).map(narrow);
        noise.fixed_view_mut::<COUNT, COUNT>(start, start).copy_from(&added);
        noise
    }
}

impl<P, T, const COUNT: usize, const E: usize, const N: usize, const B: u32> LinearizeProcess<NavState<T, E, N, B>>
    for NoiseWithOutside<P, COUNT>
where
    P: OutsideBlock<COUNT>,
    T: RealField + Copy,
{
    fn transition_jacobian(
        &self,
        state: &NavState<T, E, N, B>,
        motion: &Motion,
    ) -> Result<SMatrix<T, N, N>, FilterError> {
        let start = Self::start::<N, B>();
        let mut jacobian = self.noise.transition_jacobian(state, motion)?;
        let step = self.block.transition(motion.duration).map(narrow);
        jacobian.fixed_view_mut::<COUNT, COUNT>(start, start).copy_from(&step);
        Ok(jacobian)
    }
}

/// A filter of `estimate` that has the states of an [`OutsideBlock`], for an [`Ins`](crate::Ins).
///
/// Each step moves them as the block says. In all else this is the filter inside. Without this wrapper, an `Ins` takes the
/// states for constant.
#[derive(Clone, Copy, Debug)]
pub struct WithOutside<F, P, const COUNT: usize> {
    filter: F,
    block: P,
}

impl<F, P: OutsideBlock<COUNT>, const COUNT: usize> WithOutside<F, P, COUNT> {
    /// Wraps `filter`, whose state has [`blocks::outside(COUNT)`](crate::blocks::outside) in its list.
    /// [`StartState::covariance_with_outside`](crate::StartState::covariance_with_outside) gives the covariance to start from.
    pub const fn new(filter: F, block: P) -> Self {
        Self { filter, block }
    }

    /// The filter inside.
    pub const fn filter(&self) -> &F {
        &self.filter
    }
}

impl<F: Filter, P, const COUNT: usize> Filter for WithOutside<F, P, COUNT> {
    type State = F::State;
    type Belief = F::Belief;

    fn belief(&self) -> &Self::Belief {
        self.filter.belief()
    }
}

impl<F, P, const COUNT: usize> Predict<InsNoise> for WithOutside<F, P, COUNT>
where
    P: OutsideBlock<COUNT> + Clone,
    InsNoise: ProcessModel<F::State, Input = Motion>,
    NoiseWithOutside<P, COUNT>: ProcessModel<F::State, Input = Motion>,
    F: Predict<NoiseWithOutside<P, COUNT>>,
{
    fn predict(&mut self, noise: &InsNoise, motion: &Motion) -> Result<(), FilterError> {
        let model = NoiseWithOutside {
            noise: *noise,
            block: self.block.clone(),
        };
        self.filter.predict(&model, motion)
    }
}

impl<F: Update<H>, H: MeasurementModel<F::State>, P, const COUNT: usize> Update<H> for WithOutside<F, P, COUNT> {
    type Report = F::Report;

    fn update(&mut self, model: &H, measured: &H::Z) -> Result<Self::Report, FilterError> {
        self.filter.update(model, measured)
    }
}

impl<F: InflateObserved<H>, H: MeasurementModel<F::State>, P, const COUNT: usize> InflateObserved<H>
    for WithOutside<F, P, COUNT>
{
    fn inflate_observed(
        &mut self,
        model: &H,
        factor: <Self::Report as UpdateReport>::Scalar,
    ) -> Result<(), FilterError> {
        self.filter.inflate_observed(model, factor)
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use estimate::covariance::{Covariance as _, Dense};
    use estimate::gaussian::{Ekf, Ukf};
    use nalgebra::{Matrix2, RealField, SMatrix, SVector, Vector2};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::{OutsideBlock, OutsideStates, WithOutside};
    use crate::blocks::{ACCEL_BIAS, GNSS_DELAY, GYRO_BIAS, error_states, extra_states, outside};
    use crate::process::sample_state;
    use crate::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, BlockNoise, BlockSigmas, GyroBiasWalk, GyroNoise, ImuIncrement,
        InsFilter, InsNoise, MagBiasWalk, Micros, Motion, NavState, StartBiases, StartSigmas, StartState, StateBlock,
        StateLayout, Vec3, WindWalk,
    };

    /// An offset that drifts at a rate that wanders.
    #[derive(Clone, Copy, Debug)]
    struct Drift;

    impl OutsideBlock<2> for Drift {
        const STATES: &'static OutsideStates = &OutsideStates {
            name: "clock",
            states: &[("offset", "m"), ("drift", "m/s")],
        };

        fn start_covariance(&self) -> Matrix2<f64> {
            Matrix2::new(9.0, 0.6, 0.6, 0.25)
        }

        fn transition(&self, interval: Time) -> Matrix2<f64> {
            Matrix2::new(1.0, interval.value, 0.0, 1.0)
        }

        fn process_noise(&self, interval: Time) -> Matrix2<f64> {
            Matrix2::new(0.0, 0.0, 0.0, 0.04 * interval.value)
        }
    }

    const BIASES: u32 = ACCEL_BIAS | GYRO_BIAS;
    const LIST: u32 = BIASES | outside(2);
    type State<T> = NavState<T, 2, 17, LIST>;
    type Plain<T> = NavState<T, 0, 15, BIASES>;

    fn begin<T: RealField + Copy>() -> (State<T>, Dense<T, nalgebra::Const<17>>) {
        let covariance = start_state().covariance_with_outside::<T, _, 2, 17, LIST>(&BlockSigmas::default(), &Drift);
        let mean = start_state()
            .mean_with_blocks::<T, 2, 17, LIST>()
            .with_outside(&Vector2::new(5.0, 2.0));
        (mean, Dense::new(covariance.unwrap()).unwrap())
    }

    fn start_state() -> StartState {
        let state = sample_state();
        StartState {
            time: Micros(0),
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::radian>(0.01),
                heading: Angle::new::<angle::radian>(0.02),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
                baro_bias: Length::new::<length::meter>(1.0),
                mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
            },
        }
    }

    fn noise() -> InsNoise {
        InsNoise {
            accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(2e-3),
            gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-4),
            accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
            gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
            baro_bias: BaroBiasWalk::per_root_second::<length::meter>(0.0),
            mag_bias: MagBiasWalk::per_root_second::<magnetic_flux_density::tesla>(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: BlockNoise::DEFAULT,
        }
    }

    /// 10 ms of a turn.
    fn motion() -> Motion {
        let increment = ImuIncrement {
            interval: Micros(10_000),
            angle: Vec3::forward_right_down::<angle::radian>(0.002, -0.001, 0.003),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.02, 0.01, -0.098),
        };
        Motion::corrected(None, &increment)
    }

    /// Runs some steps and gives the mean and the covariance.
    fn step<F, T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        mut filter: F,
    ) -> (NavState<T, E, N, B>, SMatrix<T, N, N>)
    where
        F: InsFilter<T, E, N, B>,
    {
        for _ in 0..10 {
            filter.predict(&noise(), &motion()).unwrap();
        }
        (filter.mean(), filter.covariance())
    }

    /// The outside states go as the block says, and the others as if they weren't there.
    fn assert_steps<F: InsFilter<T, 2, 17, LIST>, T: RealField + Copy>(filter: F, tolerance: f64) {
        let (mean, covariance) = step(filter);
        let covariance = covariance.map(crate::state::wide);
        let states = mean.outside::<2>().unwrap();
        let interval = motion().duration;
        let elapsed = interval.value * 10.0;
        assert!((states - Vector2::new(5.0 + 2.0 * elapsed, 2.0)).amax() < tolerance);
        let mut expected = Drift.start_covariance();
        for _ in 0..10 {
            let transition = Drift.transition(interval);
            expected = transition * expected * transition.transpose() + Drift.process_noise(interval);
        }
        let block = covariance.fixed_view::<2, 2>(15, 15).into_owned();
        assert!((block - expected).amax() < tolerance, "{block} {expected}");
        assert!(covariance.fixed_view::<15, 2>(0, 15).amax() < tolerance);

        let plain = start_state();
        let dense = plain.covariance_with_blocks::<T, 15, BIASES>(&BlockSigmas::default());
        let plain = Ekf::<Plain<T>>::new(plain.mean_with_blocks(), Dense::new(dense.unwrap()).unwrap()).unwrap();
        let (_, alone) = step::<_, T, 0, 15, BIASES>(plain);
        let others = covariance.fixed_view::<15, 15>(0, 0).into_owned();
        let largest = (others - alone.map(crate::state::wide)).amax();
        assert!(largest < tolerance, "{largest:e}");
    }

    #[test]
    fn the_states_go_as_the_block_says() {
        let (mean, covariance) = begin::<f64>();
        assert_steps(WithOutside::new(Ekf::new(mean, covariance).unwrap(), Drift), 1e-9);
        let (mean, covariance) = begin::<f32>();
        assert_steps(WithOutside::new(Ekf::new(mean, covariance).unwrap(), Drift), 1e-3);
    }

    #[test]
    fn a_filter_with_sigma_points_moves_them_too() {
        let (mean, covariance) = begin::<f64>();
        // Its other states differ from those of an EKF by what isn't linear.
        assert_steps(WithOutside::new(Ukf::new(mean, covariance).unwrap(), Drift), 1e-2);
    }

    #[test]
    fn without_the_wrapper_they_are_constant() {
        let (mean, covariance) = begin::<f64>();
        let before = covariance.dense();
        let (after, covariance) = step(Ekf::new(mean, covariance).unwrap());
        assert_eq!(after.outside::<2>(), mean.outside::<2>());
        let change = covariance.fixed_view::<2, 2>(15, 15) - before.fixed_view::<2, 2>(15, 15);
        assert!(change.amax() < 1e-12);
    }

    #[test]
    fn only_a_state_with_as_many_has_them() {
        let numbers = Vector2::new(0.5, -1.5);
        let (mean, _) = begin::<f32>();
        let state = mean.with_outside(&numbers);
        assert_eq!(state.outside::<2>(), Some(numbers));
        assert_eq!(state.outside::<1>(), None);
        assert_eq!(state.with_outside(&SVector::<f64, 3>::repeat(1.0)), state);
        let plain = start_state().mean_with_blocks::<f64, 0, 15, BIASES>();
        assert_eq!(plain.outside::<2>(), None);
        assert_eq!(plain.outside::<0>(), None);
        assert_eq!(plain.with_outside(&numbers), plain);
    }

    #[test]
    fn they_come_after_every_other_block() {
        const MOST: u32 = BIASES | GNSS_DELAY | outside(31);
        type Largest = NavState<f64, { extra_states(MOST) }, { error_states(MOST) }, MOST>;
        let states = SVector::<f64, 31>::from_fn(|row, _| row as f64);
        let delay = Time::new::<uom::si::time::second>(0.1);
        let at = start_state();
        let state = Largest::new(at.position, at.velocity, at.attitude)
            .with_gnss_delay(delay)
            .with_outside(&states);
        assert_eq!((state.gnss_delay(), state.outside()), (Some(delay), Some(states)));
        assert_eq!(Largest::layout().states().count(), 47);
    }

    #[test]
    fn the_layout_has_the_names_of_the_block() {
        let layout = State::<f64>::layout();
        assert!(layout.has(StateBlock::Outside("")));
        let layout = layout.with_outside(Drift::STATES).unwrap();
        let last: Vec<_> = layout.states().skip(15).collect();
        let found: Vec<_> = last
            .iter()
            .map(|state| (state.index, state.block.name(), state.component, state.unit))
            .collect();
        assert_eq!(found, [(15, "clock", "offset", "m"), (16, "clock", "drift", "m/s")]);
        assert!(layout.has(StateBlock::Outside("clock")) && !layout.has(StateBlock::Outside("other")));
        assert_eq!(last[0].block.needed_by(), None);

        let plain = StateLayout::of_blocks(BIASES).unwrap();
        assert_eq!(plain.with_outside(Drift::STATES), None);
        assert!(!plain.has(StateBlock::Outside("clock")));
    }

    #[test]
    fn a_layout_takes_no_other_number_of_names_than_it_has_states() {
        static ONE: OutsideStates = OutsideStates {
            name: "one",
            states: &[("a", "")],
        };
        static THREE: OutsideStates = OutsideStates {
            name: "three",
            states: &[("a", ""), ("b", ""), ("c", "")],
        };
        let layout = StateLayout::of_blocks(BIASES | outside(2)).unwrap();
        assert_eq!((layout.with_outside(&ONE), layout.with_outside(&THREE)), (None, None));
        assert!(layout.with_outside(Drift::STATES).is_some());
    }
}
