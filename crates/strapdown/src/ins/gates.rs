//! The gates that measurements pass on their way to the filter.
//!
//! The gating itself is [`estimate`]'s. This chooses its limits, and keeps a gate for each kind of
//! measurement.

use core::num::NonZeroU32;

use estimate::FilterError;
use estimate::filter::{InflateObserved, Update};
use estimate::gate::{Gate, GateOutcome, GateRecovery};
use estimate::gaussian::GaussianReport;
use estimate::model::MeasurementModel;
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, DimName, RealField};

use super::custom::PlainGates;
use crate::state::{narrow, wide};
use crate::{NavError, Outcome};

/// When a measurement counts as an outlier, and what is done about it.
///
/// A measurement is an outlier if its normalised innovation squared (NIS) is larger than chance
/// allows, given how sure the filter and the sensor are. An outlier isn't fused, unless it is from a reference and too
/// many of its kind came in a row.
///
/// # The ways back, for a reference
///
/// GNSS is a reference, and so is a [`PositionFix`](crate::PositionFix) that [says so](crate::PositionFix::is_reference).
/// The filter can also be the one that is wrong, so a fix from a reference has two ways back. By default, with each
/// rejection the filter becomes less sure of what the measurement observes, and the fifth failure in a row is
/// fused whatever its NIS. **So a receiver that is wrong for five fixes in a row has the fifth
/// fused.** How far that moves the estimate depends on how unsure the filter is: with an
/// [`inflation`](Self::inflation) of 1, a filter that is sure of itself hardly moves. The
/// [`estimate::gate`] module describes both steps.
///
/// Growing less sure is not enough by itself, because the gates share one filter. While one rejects,
/// the variance of what it observes grows, and with it the correlations with the rest of the state.
/// A measurement of another kind that is accepted then can throw what was rejected far off, and the
/// two gates can take turns at this until the filter is lost for good. A receiver that states
/// standard deviations much smaller than its errors can bring this about.
///
/// **A barometer and a magnetometer have no way back**, because they only help. A sample of
/// theirs that is rejected is dropped, and changes nothing. They take part again when they fit, or when the filter's
/// own uncertainty has grown enough. They are fast, so five bad samples can come within a fraction of a second. If the
/// fifth were forced, the filter would then reject good fixes, and the gates would take turns: in simulated flights, a
/// barometer that was 30 m off for 5 seconds then cost up to 236 m of height.
///
/// **The same goes for any other [`PositionFix`](crate::PositionFix), a [`VelocityFix`](crate::VelocityFix) and a
/// [`CustomMeasurement`](crate::CustomMeasurement)**, for
/// the same reason: with a way back, a map that is wrong could force out a receiver that is right. If GNSS is lost and
/// they are all that is left, the filter's uncertainty grows until they fit again.
///
/// **A [`LocalNavigator`](crate::LocalNavigator) differs in one thing:** each [`HeadingFix`](crate::HeadingFix) has a
/// way back there, whatever its source, because it has nothing else that could correct a heading that is far off.
///
/// The price is that a sensor can stay shut out for minutes or for good, if its bias at the start is further off than
/// the start says. With deviations that are right, this happened to the barometer in one simulated start of 1,000. The
/// filter then goes on without it.
///
/// # What a gate costs
///
/// A gate costs accuracy while the filter is surer of itself than it should be, for example after a
/// start with a badly wrong heading. It then rejects good measurements and drifts until its
/// uncertainty has caught up or a measurement is forced. A gate is on by default because, averaged
/// over five phone recordings, the errors were slightly smaller with it than without.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroU32;
/// use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, GateConfig, GyroBiasWalk, GyroNoise, InsConfig, InsNoise, MagBiasWalk, WindWalk,
/// };
///
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// };
/// let default = GateConfig { probability: 0.999, inflation: 4.0, forced_after: NonZeroU32::new(5) };
/// assert_eq!(InsConfig::new(noise).gate, Some(default));
/// let stricter = GateConfig { probability: 0.99, ..GateConfig::default() };
/// let config = InsConfig { gate: Some(stricter), ..InsConfig::new(noise) };
/// let without_a_gate = InsConfig { gate: None, ..config };
/// # assert_ne!(config, without_a_gate);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateConfig {
    /// The probability that a good measurement is accepted, if the filter's uncertainty is right:
    /// more than 0 and less than 1. The nearer to 1, the larger an outlier has to be.
    ///
    /// In `f32`, the limit on the NIS is only accurate to several percent for a probability much
    /// nearer to 1 than 0.999.
    pub probability: f64,
    /// The factor by which each rejection of a position or velocity multiplies the filter's variance of what was
    /// measured: 1 or more. It isn't for a height or a heading, which
    /// [have no way back](Self#the-ways-back-for-a-reference), but for a heading in a
    /// [`LocalNavigator`](crate::local#wrong-fixes). The larger it is, the sooner a filter that is wrong finds its way
    /// back, but also the sooner a run of bad measurements is believed. At 1, a filter that is wrong and sure of itself
    /// may reject every measurement until one is [forced](Self::forced_after).
    pub inflation: f64,
    /// Which failure in a row of a position or velocity is fused all the same, and reported as
    /// [`Outcome::Forced`]: with 5, four measurements are rejected and the fifth is fused. 1 fuses
    /// every measurement, and only reports the outliers as forced. `None` never forces one, and then
    /// a filter that is wrong may never find its way back.
    ///
    /// Each kind of measurement is counted by itself, and any that is accepted starts its count again. A height is never
    /// forced, and a heading only in a [`LocalNavigator`](crate::LocalNavigator).
    pub forced_after: Option<NonZeroU32>,
}

/// The failure in a row that the default gate fuses.
const DEFAULT_FORCED_AFTER: u32 = 5;

impl Default for GateConfig {
    /// A probability of 0.999. For a reference, after each rejection four times the variance, which is twice the
    /// standard deviation, and the fifth failure in a row forced.
    fn default() -> Self {
        Self {
            probability: 0.999,
            inflation: 4.0,
            forced_after: NonZeroU32::new(DEFAULT_FORCED_AFTER),
        }
    }
}

impl GateConfig {
    /// Checks the probability and the inflation; the error names the one that cannot be used.
    /// [`forced_after`](Self::forced_after) needs no check: its type holds only usable values.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        if !(self.probability > 0.0 && self.probability < 1.0) {
            return Err(BAD_PROBABILITY);
        }
        if !(self.inflation.is_finite() && self.inflation >= 1.0) {
            return Err(BAD_INFLATION);
        }
        Ok(())
    }

    /// A gate with the [ways back](Self#the-ways-back-for-a-reference) that this asks for. A probability that `T` cannot
    /// tell from 0 or 1 is refused.
    pub(crate) fn gate<T, M>(&self) -> Result<Gate<T, M>, NavError>
    where
        T: RealField + Copy,
        M: DimName,
        DefaultAllocator: Allocator<M> + Allocator<M, M>,
    {
        let mut recovery = GateRecovery::none()
            .with_inflation(narrow(self.inflation))
            .map_err(|_| BAD_INFLATION)?;
        if let Some(failure) = self.forced_after {
            // Only zero is refused, which the type rules out.
            recovery = recovery
                .with_forced_update(failure.get())
                .map_err(|_| BAD_FORCED_AFTER)?;
        }
        Gate::new(narrow(self.probability), recovery).map_err(|_| BAD_PROBABILITY)
    }
}

const BAD_PROBABILITY: NavError = NavError::Invalid {
    what: "gate probability",
};
const BAD_INFLATION: NavError = NavError::Invalid { what: "gate inflation" };
const BAD_FORCED_AFTER: NavError = NavError::Invalid {
    what: "gate forced after",
};

/// A gate for each kind of measurement, so that each kind is judged and counted by itself. Those of GNSS
/// share the filter: a rejection also makes it less sure of what is correlated with the measurement.
/// So does that of other references. Those of the other sensors only reject.
#[derive(Clone, Debug)]
pub(super) struct Gates<T> {
    pub(super) position: Gate<T, Const<3>>,
    /// For the fixes without a height.
    pub(super) ground_position: Gate<T, Const<2>>,
    pub(super) velocity: Gate<T, Const<3>>,
    pub(super) ground_velocity: Gate<T, Const<2>>,
    pub(super) height: Gate<T, Const<1>>,
    pub(super) heading: Gate<T, Const<1>>,
    pub(super) airspeed: Gate<T, Const<1>>,
    pub(super) sideslip: Gate<T, Const<1>>,
    /// For position fixes that are a reference, other than those of GNSS. All their sources share it.
    pub(super) reference: Gate<T, Const<3>>,
    /// For other fixes and custom measurements.
    pub(super) others: PlainGates<T>,
}

impl<T: RealField + Copy> Gates<T> {
    /// The gates that `config` asks for. A probability that `T` cannot tell from 0 or 1 is refused.
    pub(super) fn new(config: &GateConfig) -> Result<Self, NavError> {
        let probability = narrow(config.probability);
        let only_reject = GateRecovery::none();
        let refused = |_| BAD_PROBABILITY;
        Ok(Self {
            position: config.gate()?,
            ground_position: config.gate()?,
            velocity: config.gate()?,
            ground_velocity: config.gate()?,
            height: Gate::new(probability, only_reject).map_err(refused)?,
            heading: Gate::new(probability, only_reject).map_err(refused)?,
            airspeed: Gate::new(probability, only_reject).map_err(refused)?,
            sideslip: Gate::new(probability, only_reject).map_err(refused)?,
            reference: config.gate()?,
            others: PlainGates::new(probability).map_err(refused)?,
        })
    }
}

/// What became of a measurement that the filter could use.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decision {
    pub(crate) outcome: Outcome,
    /// The normalised innovation squared, also of a measurement that was rejected.
    pub(crate) nis: f64,
}

/// Updates `filter` with `measurement` if `gate` lets it through, or in any case without a gate.
#[inline(never)]
pub(crate) fn update<F, H, T, M>(
    filter: &mut F,
    gate: Option<&mut Gate<T, M>>,
    model: &H,
    measurement: &H::Z,
) -> Result<Decision, FilterError>
where
    F: InflateObserved<H> + Update<H, Report = GaussianReport<T, M>> + Clone,
    H: MeasurementModel<F::State>,
    T: RealField + Copy,
    M: DimName,
    DefaultAllocator: Allocator<M> + Allocator<M, M>,
{
    let (outcome, report) = match gate {
        None => (Outcome::Accepted, filter.update(model, measurement)?),
        Some(gate) => match gate.update(filter, model, measurement)? {
            GateOutcome::Accepted(report) => (Outcome::Accepted, report),
            GateOutcome::Forced(report) => (Outcome::Forced, report),
            GateOutcome::Rejected(report) => (Outcome::Rejected, report),
        },
    };
    let nis = wide(report.nis());
    Ok(Decision { outcome, nis })
}
