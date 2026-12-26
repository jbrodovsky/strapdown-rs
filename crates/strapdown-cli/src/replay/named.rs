//! The estimators that a replay is given.

use strapdown::{Body, Estimator, NavError, Position, StartState, Vec3};

use super::ReplayError;

/// What makes an estimator at the start state of a run.
type NewEstimator<'a> = dyn FnMut(&StartState) -> Result<Box<dyn Estimator>, NavError> + 'a;

/// An estimator for [`replay_estimators`](super::replay_estimators): what the output calls it, and what
/// makes a new one at the start state of each run.
pub struct NamedEstimator<'a> {
    pub(super) name: String,
    pub(super) new_estimator: Box<NewEstimator<'a>>,
    /// From the point that it navigates to the GNSS antenna, along the axes of the log's IMU data.
    pub(super) lever_arm: Vec3<Body, Position>,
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
            lever_arm: Vec3::zeros(),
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

/// Checks that each of the `names` of estimators is one, and that no two are the same.
pub(crate) fn check_names<'n>(names: &(impl Iterator<Item = &'n str> + Clone)) -> Result<(), ReplayError> {
    for (index, name) in names.clone().enumerate() {
        if name.trim().is_empty() {
            return Err(ReplayError::EmptyName {
                number: index.saturating_add(1),
            });
        }
        if names.clone().take(index).any(|other| other == name) {
            return Err(ReplayError::DuplicateName { name: name.to_owned() });
        }
    }
    Ok(())
}
