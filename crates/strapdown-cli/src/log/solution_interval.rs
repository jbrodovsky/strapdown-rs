//! Which solutions of an estimator go into a log.

use strapdown::{Micros, NavSolution};

/// Picks the solutions of one run that go into a log: those that are an interval apart or more, and the last one.
#[derive(Debug)]
pub(crate) struct SolutionInterval {
    least: Micros,
    /// The last solution in the log.
    written: Option<NavSolution>,
}

impl SolutionInterval {
    /// With at least so much time between two solutions, except before the last one.
    pub(crate) const fn new(least: Micros) -> Self {
        Self { least, written: None }
    }

    /// Whether `solution` goes into the log now. If so, it counts as written.
    pub(crate) fn is_due(&mut self, solution: &NavSolution) -> bool {
        let since_written = self.written.and_then(|written| solution.time.since(written.time));
        let is_due = since_written.is_none_or(|elapsed| elapsed >= self.least);
        if is_due {
            self.written = Some(*solution);
        }
        is_due
    }

    /// Whether the log lacks `solution`, which is the last one of the run.
    pub(crate) fn lacks(&self, solution: &NavSolution) -> bool {
        self.written.as_ref() != Some(solution)
    }
}
