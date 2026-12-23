//! Signs in the numbers of a replay that something is wrong with what it was given.

use super::Summary;

/// The share of an estimator's measurements above which its rejections are a sign, as one in so many.
const REJECTED_ONE_IN: usize = 4;
/// The NIS per degree of freedom above which it is one. In a consistent filter it averages 1.
const HIGHEST_NIS: f64 = 10.0;

impl Summary {
    /// One line that says which numbers show that something may be wrong with the recording, and what
    /// it is likely to be. `None` if they don't.
    ///
    /// They do if more than a quarter of the measurements were rejected, or if the position or velocity
    /// NIS per degree of freedom is above 10. With the default settings, the worst of five phone
    /// recordings had 5 % rejected and a NIS per degree of freedom of 3.1.
    pub fn warning(&self) -> Option<String> {
        let given = [self.accepted, self.forced, self.rejected, self.unused]
            .into_iter()
            .fold(0, usize::saturating_add);
        let mut signs = Vec::new();
        if self.rejected.saturating_mul(REJECTED_ONE_IN) > given {
            signs.push(format!("{} of its {given} measurements were rejected", self.rejected));
        }
        for (what, nis) in [
            ("position", self.position_nis_per_degree_of_freedom),
            ("velocity", self.velocity_nis_per_degree_of_freedom),
        ] {
            // Not true of a NaN, which stands for no NIS.
            if nis > HIGHEST_NIS {
                signs.push(format!("its {what} NIS per degree of freedom is {nis:.2}"));
            }
        }
        (!signs.is_empty()).then(|| {
            format!(
                "`{}`: {}. Check the units of the recording (they must be rad/s, m/s², degrees and m/s), its axes \
                 and the time of the fixes",
                self.name,
                signs.join(" and ")
            )
        })
    }
}
