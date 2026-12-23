//! The estimators that a replay is given.

use strapdown::{Estimator, NavError, StartState};

use super::ReplayError;

/// What makes an estimator at the start state of a run.
type NewEstimator<'a> = dyn FnMut(&StartState) -> Result<Box<dyn Estimator>, NavError> + 'a;

/// An estimator for [`replay_estimators`](super::replay_estimators): what the output calls it, and what
/// makes a new one at the start state of each run.
pub struct NamedEstimator<'a> {
    pub(super) name: String,
    pub(super) new_estimator: Box<NewEstimator<'a>>,
}

impl<'a> NamedEstimator<'a> {
    /// The estimator that `new_estimator` makes, called `name`.
    ///
    /// # Examples
    ///
    /// An EKF with the settings of a config, to replay beside one of your own:
    ///
    /// ```
    /// use strapdown_cli::config::{EstimatorConfig, EstimatorKind};
    /// use strapdown_cli::replay::{AnyIns, NamedEstimator};
    ///
    /// let config = EstimatorConfig::new(EstimatorKind::Ekf);
    /// let ekf = NamedEstimator::new("ekf", |start| Ok(Box::new(AnyIns::new(&config, start, None)?)));
    /// ```
    pub fn new(
        name: impl Into<String>,
        new_estimator: impl FnMut(&StartState) -> Result<Box<dyn Estimator>, NavError> + 'a,
    ) -> Self {
        Self {
            name: name.into(),
            new_estimator: Box::new(new_estimator),
        }
    }
}

impl std::fmt::Debug for NamedEstimator<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamedEstimator")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// Checks that each of `estimators` has a name, and that no two have the same.
pub(super) fn check_names(estimators: &[NamedEstimator<'_>]) -> Result<(), ReplayError> {
    for (index, NamedEstimator { name, .. }) in estimators.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(ReplayError::EmptyName {
                number: index.saturating_add(1),
            });
        }
        if estimators.iter().take(index).any(|other| other.name == *name) {
            return Err(ReplayError::DuplicateName { name: name.clone() });
        }
    }
    Ok(())
}
