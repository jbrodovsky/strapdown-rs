//! Measurements that this library doesn't know, from other crates.

use core::fmt::Debug;

use estimate::FilterError;
use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, InflateObserved, Update};
use estimate::gate::{Gate, GateRecovery};
use estimate::gaussian::{Ekf, GaussianReport};
use estimate::model::MeasurementModel;
use nalgebra::{Const, RealField, SMatrix, SVector};

use super::gates::{self, Decision};
use crate::cascade::Offset;
use crate::state::narrow;
use crate::{AngularRate, Body, CustomSample, InsFilter, MeasurementKind, NavError, NavState, Outcome, Vec3};

/// A measurement that an [`Ins`](crate::Ins) can fuse although this library doesn't know it: the bearing of a landmark
/// in a camera, the depth of the water, the distance to a beacon.
///
/// `F` is the filter that it can be fused with, and `T` the scalar of that. Implement it for one filter, such as
/// `Ekf<NavState15<f64>>`, or for all that can [`Update`] with the model.
///
/// If the sensor finds a whole position or velocity by itself, this isn't needed: a [`PositionFix`](crate::PositionFix)
/// and a [`VelocityFix`](crate::VelocityFix) are ordinary sensor events, and any [`Estimator`](crate::Estimator) can take them.
///
/// # How it is used
///
/// [`Ins::with_custom`](crate::Ins::with_custom) makes an INS that takes one type of these, and
/// [`Ins::handle_custom`](crate::Ins::handle_custom) gives it one. It is then treated as a sample of a barometer is:
///
/// - It is fused at its own time, and waits if the IMU data don't cover that yet. **Up to four wait**, whichever source
///   they are from. If one image shows several landmarks, put them into one measurement.
/// - The [gate](crate::GateConfig) judges it, and it has [no way back](crate::GateConfig#the-ways-back-for-a-reference).
/// - There is one [`MeasurementReport`](crate::MeasurementReport) on it.
///
/// For several sensors, make an enum with a variant for each, and pass each call on to what is inside.
///
/// # What it can't do
///
/// **The model sees the state at the time of the measurement and no earlier one.** So how far a camera moved since its
/// last image can't be fused as such. As the mean velocity between the two images it can, if they are so close
/// together that the velocity hardly changes. For a bias of the sensor, bring
/// [states of your own](crate::outside).
///
/// **The noise must be independent from one measurement to the next.** That of a position from a map often isn't: if the
/// map is wrong here, it is as wrong a metre further on. The filter then becomes too sure of itself. State a larger
/// noise, or measure less often. Don't give it what was itself worked out with the same IMU data, because the filter
/// would count those twice. For the solution of another navigator, there is [`KnownSolution`](crate::KnownSolution).
///
/// # Examples
///
/// The distance to a beacon at a known place:
///
/// ```
/// use strapdown::estimate::FilterError;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
/// use strapdown::nalgebra::{Matrix1, SMatrix, Vector1};
/// use strapdown::{CustomMeasurement, CustomUpdate, Ecef, Fused, MeasurementKind, NavError, NavState15, Position};
/// use strapdown::{SourceId, Vec3};
///
/// type State = NavState15<f64>;
///
/// /// In metres.
/// #[derive(Clone, Copy, Debug)]
/// struct BeaconRange {
///     beacon: Vec3<Ecef, Position>,
///     distance: f64,
///     sigma: f64,
/// }
///
/// impl MeasurementModel<State> for BeaconRange {
///     type Z = Vector1<f64>;
/// }
///
/// impl GaussianMeasurement<State> for BeaconRange {
///     fn observe(&self, state: &State) -> Vector1<f64> {
///         Vector1::new((state.position - self.beacon).si().norm())
///     }
///
///     fn measurement_noise(&self, _: &State) -> Matrix1<f64> {
///         Matrix1::new(self.sigma * self.sigma)
///     }
/// }
///
/// impl LinearizeMeasurement<State> for BeaconRange {
///     fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f64, 1, 15>, FilterError> {
///         let mut jacobian = SMatrix::<f64, 1, 15>::zeros();
///         let away = (state.position - self.beacon).si().normalize();
///         jacobian.fixed_view_mut::<1, 3>(0, 0).copy_from(&away.transpose());
///         Ok(jacobian)
///     }
/// }
///
/// impl CustomMeasurement<Ekf<State>, f64> for BeaconRange {
///     fn kind(&self) -> MeasurementKind {
///         MeasurementKind::Custom(SourceId(1))
///     }
///
///     fn degrees_of_freedom(&self) -> u8 {
///         1
///     }
///
///     fn check(&self) -> Result<(), NavError> {
///         if self.distance.is_finite() && self.sigma > 0.0 {
///             return Ok(());
///         }
///         Err(NavError::Invalid { what: "beacon range" })
///     }
///
///     fn fuse(&self, update: CustomUpdate<'_, Ekf<State>, f64>) -> Result<Fused, NavError> {
///         update.with(self, &Vector1::new(self.distance))
///     }
/// }
/// ```
///
/// `examples/beacon.rs` in `strapdown-examples` runs an INS with it.
pub trait CustomMeasurement<F, T: RealField + Copy>: Copy + Debug {
    /// What its [report](crate::MeasurementReport::kind) calls it.
    ///
    /// Use [`MeasurementKind::Custom`]. If it shows where the vehicle is along all axes, as three distances at once do,
    /// use [`MeasurementKind::Position`], and the same for [`MeasurementKind::Velocity`]: a
    /// [`NavHealth`](crate::NavHealth) then counts that as measured.
    fn kind(&self) -> MeasurementKind;

    /// How many numbers it has, from 1 to 6, or 9. It has to be the dimension of what [`fuse`](Self::fuse) gives the
    /// filter.
    fn degrees_of_freedom(&self) -> u8;

    /// Checks that its numbers can be used. It is called once, when the measurement comes.
    ///
    /// # Errors
    ///
    /// Returns the error that [`Ins::handle_custom`](crate::Ins::handle_custom) is to give back. The measurement then
    /// changes nothing and has no report.
    fn check(&self) -> Result<(), NavError>;

    /// The measurement in the numbers of a [`CustomSample`], or `None` if they aren't one. The default is `None`.
    ///
    /// With this, an [`Ins`](crate::Ins) takes the sensor by [`handle`](crate::Estimator::handle) too, as all others, and so
    /// does everything that is around one. A sample that isn't one of these is reported as
    /// [`Outcome::Unused`](crate::Outcome::Unused).
    fn from_sample(sample: &CustomSample) -> Option<Self> {
        let _ = sample;
        None
    }

    /// Fuses it, by calling [`CustomUpdate::with`] with a model and what was measured. The filter is at the time of the
    /// measurement then.
    ///
    /// # Errors
    ///
    /// Returns the error of [`CustomUpdate::with`], or one of its own if no model can be made. The measurement is then
    /// reported as [`Outcome::Unused`](crate::Outcome::Unused).
    fn fuse(&self, update: CustomUpdate<'_, F, T>) -> Result<Fused, NavError>;
}

/// No custom measurement: what an [`Ins`](crate::Ins) takes if nothing else is said. There is no value of this type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoCustom {}

impl<F, T: RealField + Copy> CustomMeasurement<F, T> for NoCustom {
    fn kind(&self) -> MeasurementKind {
        match *self {}
    }

    fn degrees_of_freedom(&self) -> u8 {
        match *self {}
    }

    fn check(&self) -> Result<(), NavError> {
        match *self {}
    }

    fn fuse(&self, _: CustomUpdate<'_, F, T>) -> Result<Fused, NavError> {
        match *self {}
    }
}

/// The one update of the filter that a [`CustomMeasurement`] may make.
#[derive(Debug)]
pub struct CustomUpdate<'a, F, T> {
    pub(super) filter: &'a mut F,
    pub(super) gates: Option<&'a mut PlainGates<T>>,
    pub(super) gyro_rate: Vec3<Body, AngularRate>,
    pub(super) degrees_of_freedom: u8,
}

impl<F, T: RealField + Copy> CustomUpdate<'_, F, T> {
    /// What the filter expects the state to be at the time of the measurement.
    pub fn state<const E: usize, const N: usize, const B: u32>(&self) -> NavState<T, E, N, B>
    where
        F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    {
        self.filter.mean()
    }

    /// What the gyroscope read over the newest IMU interval: relative to inertial space, with its bias. The velocity of a
    /// sensor that is off the centre of the vehicle depends on it.
    pub const fn gyro_rate(&self) -> Vec3<Body, AngularRate> {
        self.gyro_rate
    }

    /// Updates the filter with what was `measured`, unless the gate rejects it. `model` says what the filter should have
    /// expected, and how uncertain the measurement is.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the measurement stated other
    /// [degrees of freedom](CustomMeasurement::degrees_of_freedom) than it has, and [`NavError::Filter`] if the filter
    /// failed. Neither changes the filter.
    pub fn with<H, const M: usize>(self, model: &H, measured: &H::Z) -> Result<Fused, NavError>
    where
        F: Filter + Update<H, Report = GaussianReport<T, Const<M>>> + InflateObserved<H> + Clone,
        H: MeasurementModel<F::State>,
        Const<M>: GatedDimension,
    {
        if usize::from(self.degrees_of_freedom) != M {
            return Err(NavError::Invalid {
                what: "degrees of freedom of a custom measurement",
            });
        }
        let gate = self.gates.map(PlainGates::for_dimension);
        Ok(Fused(Some(gates::update(self.filter, gate, model, measured)?)))
    }

    /// Leaves the filter as it is, for a measurement that turns out to show nothing, such as one beyond the edge of a
    /// map. It is reported as [`Outcome::Unused`](crate::Outcome::Unused).
    pub const fn skip(self) -> Fused {
        Fused(None)
    }
}

impl<T, const E: usize, const N: usize, const B: u32> CustomUpdate<'_, Ekf<NavState<T, E, N, B>>, T>
where
    T: RealField + Copy,
{
    /// The covariance of the filter at the time of the measurement.
    pub(crate) fn covariance(&self) -> SMatrix<T, N, N> {
        self.filter.belief().covariance().dense()
    }

    /// As [`with`](Self::with), but the filter first keeps only this share of its own information. That makes room for
    /// errors that it has in common with the measurement. A measurement that is rejected leaves it as it was.
    pub(crate) fn with_share(
        self,
        kept: f64,
        model: &Offset<T, E, N, B>,
        measured: &SVector<T, 9>,
    ) -> Result<Fused, NavError> {
        let belief = self.filter.belief();
        let covariance = belief.covariance().dense() / narrow::<T>(kept);
        let mut wider =
            Ekf::new(*belief.mean(), Dense::new(covariance)?)?.with_covariance_reset(self.filter.covariance_reset());
        let update = CustomUpdate {
            filter: &mut wider,
            gates: self.gates,
            gyro_rate: self.gyro_rate,
            degrees_of_freedom: self.degrees_of_freedom,
        };
        let fused = update.with(model, measured)?;
        if fused.0.is_some_and(|decision| decision.outcome != Outcome::Rejected) {
            *self.filter = wider;
        }
        Ok(fused)
    }
}

/// What became of a [`CustomMeasurement`]. Only a [`CustomUpdate`] gives one.
#[derive(Clone, Copy, Debug)]
pub struct Fused(pub(super) Option<Decision>);

/// Gates that only reject, for all measurements that [aren't from
/// GNSS](crate::GateConfig#the-ways-back-for-a-reference) and that have one to six numbers, or nine.
///
/// The limit of a gate takes long to work out, so all are made at the start. As they have no way back, it doesn't matter
/// that several sources share one: it only counts what it rejects.
#[derive(Clone, Debug)]
pub struct PlainGates<T> {
    one: Gate<T, Const<1>>,
    two: Gate<T, Const<2>>,
    three: Gate<T, Const<3>>,
    four: Gate<T, Const<4>>,
    five: Gate<T, Const<5>>,
    six: Gate<T, Const<6>>,
    nine: Gate<T, Const<9>>,
}

impl<T: RealField + Copy> PlainGates<T> {
    pub(super) fn new(probability: T) -> Result<Self, FilterError> {
        let recovery = GateRecovery::none();
        Ok(Self {
            one: Gate::new(probability, recovery)?,
            two: Gate::new(probability, recovery)?,
            three: Gate::new(probability, recovery)?,
            four: Gate::new(probability, recovery)?,
            five: Gate::new(probability, recovery)?,
            six: Gate::new(probability, recovery)?,
            nine: Gate::new(probability, recovery)?,
        })
    }

    pub(super) fn for_dimension<const M: usize>(&mut self) -> &mut Gate<T, Const<M>>
    where
        Const<M>: GatedDimension,
    {
        GatedDimension::gate(self)
    }
}

/// A dimension that there is a gate for: 1 to 6, and 9.
#[diagnostic::on_unimplemented(
    message = "an `Ins` has no gate for a measurement of this dimension",
    note = "a custom measurement has 1 to 6 numbers, or 9"
)]
pub trait GatedDimension: Sized {
    /// Its gate.
    fn gate<T>(gates: &mut PlainGates<T>) -> &mut Gate<T, Self>;
}

/// Declares which gate is for which dimension.
macro_rules! gated_dimensions {
    ($($dimension:literal: $gate:ident,)*) => {$(
        impl GatedDimension for Const<$dimension> {
            fn gate<T>(gates: &mut PlainGates<T>) -> &mut Gate<T, Self> {
                &mut gates.$gate
            }
        }
    )*};
}

gated_dimensions! {
    1: one,
    2: two,
    3: three,
    4: four,
    5: five,
    6: six,
    9: nine,
}
