//! Counts of what became of measurements.

use strapdown::Outcome;

/// How many measurements had each [`Outcome`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutcomeCounts {
    /// How many were fused, not counting the forced ones.
    pub accepted: usize,
    /// How many were fused although they looked wrong, because too many of their kind before them had been rejected.
    pub forced: usize,
    /// How many a gate kept out.
    pub rejected: usize,
    /// How many were not fused for another reason, such as that the estimator doesn't use the sensor.
    pub unused: usize,
}

impl OutcomeCounts {
    /// Counts one more measurement.
    pub(crate) const fn add(&mut self, outcome: Outcome) {
        let count = match outcome {
            Outcome::Accepted => &mut self.accepted,
            Outcome::Forced => &mut self.forced,
            Outcome::Rejected => &mut self.rejected,
            Outcome::Unused => &mut self.unused,
        };
        *count = count.saturating_add(1);
    }

    /// How many measurements there were.
    pub(crate) fn total(&self) -> usize {
        [self.accepted, self.forced, self.rejected, self.unused]
            .into_iter()
            .fold(0, usize::saturating_add)
    }
}

#[cfg(test)]
mod tests {
    use strapdown::Outcome;

    use super::OutcomeCounts;

    #[test]
    fn each_outcome_has_its_count() {
        let counted = |outcomes: &[Outcome]| {
            let mut counts = OutcomeCounts::default();
            for outcome in outcomes {
                counts.add(*outcome);
            }
            assert_eq!(counts.total(), outcomes.len());
            [counts.accepted, counts.forced, counts.rejected, counts.unused]
        };
        assert_eq!(counted(&[Outcome::Accepted]), [1, 0, 0, 0]);
        assert_eq!(counted(&[Outcome::Forced]), [0, 1, 0, 0]);
        assert_eq!(counted(&[Outcome::Rejected]), [0, 0, 1, 0]);
        assert_eq!(counted(&[Outcome::Unused]), [0, 0, 0, 1]);
        let every = [Outcome::Accepted, Outcome::Forced, Outcome::Rejected, Outcome::Unused];
        assert_eq!(counted(&every), [1, 1, 1, 1]);
    }
}
