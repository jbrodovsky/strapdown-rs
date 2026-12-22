//! The gates that GNSS measurements pass on their way to the filter.
//!
//! The gating itself is [`estimate`]'s. This chooses its limits, and keeps a gate for each kind of
//! measurement.

use estimate::FilterError;
use estimate::filter::{InflateObserved, Update};
use estimate::gate::{Gate, GateOutcome, GateRecovery};
use estimate::gaussian::GaussianReport;
use estimate::model::MeasurementModel;
use nalgebra::allocator::Allocator;
use nalgebra::{Const, DefaultAllocator, DimName, RealField};

use crate::state::{narrow, wide};
use crate::{NavError, Outcome};

/// When a GNSS measurement counts as an outlier, and what is done about it.
///
/// A measurement is an outlier if its normalised innovation squared (NIS) is larger than chance
/// allows, given how sure the filter and the receiver are. An outlier isn't fused.
///
/// The filter can also be the one that is wrong. So with each outlier it becomes less sure of what
/// the measurement observes, until it accepts such measurements again. **A receiver that is wrong
/// for long enough is therefore believed in the end.** The [`estimate::gate`] module describes both
/// steps.
///
/// A gate costs accuracy while the filter is surer of itself than it should be, because it then
/// rejects good measurements and drifts until its uncertainty has caught up. On two of five phone
/// recordings, the default gate made an RMS error on withheld fixes 14% and 160% larger.
///
/// # Examples
///
/// ```
/// use strapdown::{GateConfig, InsConfig, InsNoise};
///
/// let noise = InsNoise { accel: 0.05, gyro: 1e-3, accel_bias: 1e-3, gyro_bias: 1e-5, extra: [] };
/// assert_eq!(InsConfig::new(noise).gate, Some(GateConfig { probability: 0.999, inflation: 4.0 }));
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
    /// The factor by which each rejection multiplies the filter's variance of what was measured: 1
    /// or more. The larger it is, the sooner a filter that is wrong finds its way back, and the fewer
    /// bad measurements in a row it takes until they are believed. At 1, a filter that is wrong and
    /// sure of itself may reject every measurement from then on.
    pub inflation: f64,
}

impl Default for GateConfig {
    /// A probability of 0.999, and after each rejection four times the variance, which is twice the
    /// standard deviation.
    ///
    /// Twice the variance was too slow a way back on phone recordings: some error on withheld fixes
    /// became more than 10% larger than without a gate on four of five, against two with four times.
    fn default() -> Self {
        Self {
            probability: 0.999,
            inflation: 4.0,
        }
    }
}

impl GateConfig {
    /// Checks both settings. The error names the one that cannot be used.
    pub(super) fn check(&self) -> Result<(), NavError> {
        if !(self.probability > 0.0 && self.probability < 1.0) {
            return Err(BAD_PROBABILITY);
        }
        if !(self.inflation.is_finite() && self.inflation >= 1.0) {
            return Err(BAD_INFLATION);
        }
        Ok(())
    }
}

const BAD_PROBABILITY: NavError = NavError::Invalid {
    what: "gate probability",
};
const BAD_INFLATION: NavError = NavError::Invalid { what: "gate inflation" };

/// A gate for each kind of GNSS measurement, so that each kind is judged and counted by itself. They
/// share the filter: a rejection also makes it less sure of what is correlated with the measurement.
#[derive(Clone, Debug)]
pub(super) struct Gates<T> {
    pub(super) position: Gate<T, Const<3>>,
    pub(super) velocity: Gate<T, Const<3>>,
    pub(super) ground_velocity: Gate<T, Const<2>>,
}

impl<T: RealField + Copy> Gates<T> {
    /// The gates that `config` asks for. A probability that `T` cannot tell from 0 or 1 is refused.
    pub(super) fn new(config: &GateConfig) -> Result<Self, NavError> {
        let recovery = GateRecovery::none()
            .with_inflation(narrow(config.inflation))
            .map_err(|_| BAD_INFLATION)?;
        let probability = narrow(config.probability);
        let refused = |_| BAD_PROBABILITY;
        Ok(Self {
            position: Gate::new(probability, recovery).map_err(refused)?,
            velocity: Gate::new(probability, recovery).map_err(refused)?,
            ground_velocity: Gate::new(probability, recovery).map_err(refused)?,
        })
    }
}

/// What became of a measurement that the filter could use.
#[derive(Clone, Copy, Debug)]
pub(super) struct Decision {
    pub(super) outcome: Outcome,
    /// The normalised innovation squared, also of a measurement that was rejected.
    pub(super) nis: f64,
}

/// Updates `filter` with `measurement` if `gate` lets it through, or in any case without a gate.
pub(super) fn update<F, H, T, M>(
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
