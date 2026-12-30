//! Every contender on the same drives, and which of them did better.

use std::num::NonZeroUsize;
use std::path::PathBuf;

use crate::contenders::{Contender, Tuning};
use crate::harness::{ErrorsInMetres, SCHEDULES, Schedule, Score, in_parallel, score, withheld_fixes};

/// How a contender did on one drive, or how it failed.
pub type Outcome = Result<Score, String>;

/// Which noise settings the contenders have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// Those that their authors document.
    Documented,
    /// Those that the tuner chose.
    Tuned,
}

/// The noise settings of every contender.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Where they are from.
    pub noise: Noise,
    /// In the order of the contenders.
    pub tunings: Vec<Tuning>,
}

impl Settings {
    /// What the authors of each of `contenders` document.
    pub fn documented(contenders: &[Contender]) -> Self {
        Self {
            noise: Noise::Documented,
            tunings: contenders
                .iter()
                .map(|contender| contender.documented_defaults)
                .collect(),
        }
    }
}

/// A recording to compare the contenders on.
#[derive(Clone, Debug, PartialEq)]
pub struct Drive {
    /// What the results call it.
    pub name: String,
    /// Its log.
    pub log: PathBuf,
    /// How many fixes each of the [`SCHEDULES`] keeps back in it.
    pub withheld: [usize; 2],
}

impl Drive {
    /// The recording called `name` with this log, which is read to count the fixes.
    ///
    /// # Errors
    ///
    /// Returns why the log cannot be read.
    pub fn new(name: &str, log: PathBuf) -> Result<Self, String> {
        Ok(Self {
            name: name.to_owned(),
            withheld: withheld_fixes(&log)?,
            log,
        })
    }
}

/// How every contender did on the same drives, under one schedule and with one kind of noise settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    /// How the fixes were withheld.
    pub schedule: Schedule,
    /// Where the noise settings are from.
    pub noise: Noise,
    /// The names of the drives. One of which the schedule withholds nothing is not among them.
    pub drives: Vec<String>,
    /// Of each contender, how it did on each of the drives.
    pub outcomes: Vec<Vec<Outcome>>,
}

/// Runs each of `contenders` with each of `settings` under both [`SCHEDULES`] on `drives`.
///
/// # Errors
///
/// Returns that a contender was scored at other fixes than the schedule withholds, which would be a mistake
/// in this program. A contender that fails is not an error.
pub fn compare(
    contenders: &[Contender],
    settings: &[Settings],
    drives: &[Drive],
    threads: NonZeroUsize,
) -> Result<Vec<Field>, String> {
    // Every run of every field, in the order in which the fields hold them.
    let mut jobs = Vec::new();
    for (number, schedule) in SCHEDULES.iter().enumerate() {
        for settings in settings {
            for (contender, tuning) in contenders.iter().zip(&settings.tunings) {
                for drive in drives.iter().filter(|drive| drive.withheld[number] > 0) {
                    jobs.push((contender, tuning, drive, schedule, drive.withheld[number]));
                }
            }
        }
    }
    let run = |(contender, tuning, drive, schedule, withheld): &(&Contender, &Tuning, &Drive, &Schedule, usize)| {
        let outcome = score(contender, tuning, &drive.log, schedule.withhold);
        match &outcome {
            Ok(score) if score.errors.count != *withheld => Err(format!(
                "{} was scored at {} fixes of {}, but {} were withheld ({})",
                contender.name, score.errors.count, drive.name, withheld, schedule.name
            )),
            _ => Ok(outcome),
        }
    };
    let mut outcomes = in_parallel(&jobs, threads, run).into_iter();
    let mut fields = Vec::new();
    for (number, schedule) in SCHEDULES.into_iter().enumerate() {
        let scored = drives.iter().filter(|drive| drive.withheld[number] > 0);
        let names: Vec<String> = scored.map(|drive| drive.name.clone()).collect();
        for settings in settings {
            let of_each = contenders.iter().map(|_| outcomes.by_ref().take(names.len()).collect());
            fields.push(Field {
                schedule,
                noise: settings.noise,
                outcomes: of_each.collect::<Result<_, String>>()?,
                drives: names.clone(),
            });
        }
    }
    Ok(fields)
}

/// What a contender did over all drives of a [`Field`]: the median over the drives of each number, but for the
/// last two.
///
/// A drive on which it failed counts as an infinite error. It has no NIS and no share of solutions that are
/// not valid, so those are over the other drives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Overall {
    /// Of the median errors, in metres.
    pub median: f64,
    /// Of the root mean square errors, in metres.
    pub rms: f64,
    /// Of the 95th percentiles of the errors, in metres.
    pub p95: f64,
    /// Of the largest errors, in metres.
    pub max: f64,
    /// Of the normalised innovations squared per degree of freedom.
    pub nis: f64,
    /// Of the shares of solutions that the filter called not valid, from 0 to 1.
    pub not_valid: f64,
    /// The largest error on any of the drives on which it ran, in metres. NaN if it ran on none.
    pub largest: f64,
    /// On how many drives it failed.
    pub failed: usize,
}

/// A filter to beat. It can be among the contenders more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rival {
    /// What the results call it.
    pub name: &'static str,
    /// Its places among [`CONTENDERS`](crate::contenders::CONTENDERS). The one with the lowest median error over
    /// the drives of a [`Field`] stands for it there, and of equals the one that failed on fewer of them.
    pub entries: &'static [usize],
    /// By how many centimetres, under each of the [`SCHEDULES`], strapdown's median over the drives has to be
    /// lower than the rival's for strapdown to have the better errors. With 0 only the number of drives counts.
    pub margins_cm: [u32; 2],
}

impl Rival {
    /// The margin under `schedule`, in metres.
    ///
    /// # Panics
    ///
    /// Panics if `schedule` is not one of the [`SCHEDULES`], which would be a mistake in this program.
    pub fn margin(&self, schedule: &Schedule) -> f64 {
        let number = SCHEDULES.iter().position(|one| one == schedule);
        f64::from(self.margins_cm[number.expect("every field has one of the two schedules")]) / 100.0
    }
}

/// The place of strapdown among [`CONTENDERS`](crate::contenders::CONTENDERS).
pub const STRAPDOWN: usize = 0;

/// The filters that strapdown is measured against.
///
/// Only a lead of strapdown over EKF2 needs a margin. The `ekf2` crate has a copy of PX4 with an error in the
/// radius of the Earth along a meridian, which PX4 has since corrected. It makes EKF2 worse, so it can be why
/// strapdown leads by a little, and never why EKF2 leads.
///
/// - **0.2 m with a fix every 5 s:** the most that it adds to EKF2's median error there (see the documentation
///   of that contender).
/// - **2 m with outages:** without fixes the error grows with the way along the meridian. It is e^2 sin^2(latitude)
///   of that, which is 0.28 % at a latitude of 40 degrees. In the middle of an outage, after 30 s at 25 m/s due
///   north or south, it is 2.1 m.
pub const RIVALS: [Rival; 2] = [
    Rival {
        name: "fusion-nav",
        entries: &[1],
        margins_cm: [0, 0],
    },
    Rival {
        name: "EKF2",
        entries: &[2, 3],
        margins_cm: [20, 200],
    },
];

/// Who did better in some respect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Better {
    /// strapdown did.
    Strapdown,
    /// The rival did.
    Rival,
    /// Neither did on most drives, or strapdown did, but without the [`Rival::margins_cm`] that it needs.
    Neither,
}

/// On how many drives each side did better in some respect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Count {
    /// strapdown did.
    pub strapdown: usize,
    /// The rival did.
    pub rival: usize,
}

impl Count {
    /// On how many drives the number of each side is the smaller one.
    fn of(strapdown: &[f64], rival: &[f64]) -> Self {
        let smaller = |ours: &[f64], theirs: &[f64]| ours.iter().zip(theirs).filter(|(a, b)| a < b).count();
        Self {
            strapdown: smaller(strapdown, rival),
            rival: smaller(rival, strapdown),
        }
    }

    /// Who did better on more than half of `drives`.
    const fn on_most_of(self, drives: usize) -> Better {
        if 2 * self.strapdown > drives {
            Better::Strapdown
        } else if 2 * self.rival > drives {
            Better::Rival
        } else {
            Better::Neither
        }
    }
}

/// strapdown against one [`Rival`] in a [`Field`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Duel {
    /// Which contender stands for the rival.
    pub entry: usize,
    /// Over how many drives.
    pub drives: usize,
    /// The medians over the drives of the median errors of strapdown and of the rival, in metres.
    pub medians: [f64; 2],
    /// Who had the lower median error on how many of the drives.
    pub lower_error: Count,
    /// Who did better by its errors: whoever had the lower one on most drives. strapdown also needs the rival's
    /// margin between the medians.
    pub by_error: Better,
    /// Whose NIS was closer to 1 on how many of the drives.
    pub closer_nis: Count,
    /// Who did better by its NIS.
    pub by_nis: Better,
}

impl Field {
    /// What the contender in this place did over all drives.
    pub fn overall(&self, contender: usize) -> Overall {
        let outcomes = &self.outcomes[contender];
        let error = |of: fn(&ErrorsInMetres) -> f64| median(self.errors(contender, of));
        let of_those_that_ran = |of: fn(&Score) -> f64| {
            let numbers = outcomes.iter().flatten().map(of);
            median(numbers.filter(|number| !number.is_nan()).collect())
        };
        Overall {
            median: error(|errors| errors.median),
            rms: error(|errors| errors.rms),
            p95: error(|errors| errors.p95),
            max: error(|errors| errors.max),
            nis: of_those_that_ran(|score| score.nis_per_degree),
            not_valid: of_those_that_ran(Score::share_not_valid),
            largest: outcomes
                .iter()
                .flatten()
                .map(|score| score.errors.max)
                .fold(f64::NAN, f64::max),
            failed: outcomes.iter().filter(|outcome| outcome.is_err()).count(),
        }
    }

    /// This field without the drives whose names `leave_out` accepts, as if they had never been run.
    pub fn without(&self, leave_out: impl Fn(&str) -> bool) -> Self {
        let stays: Vec<bool> = self.drives.iter().map(|drive| !leave_out(drive)).collect();
        Self {
            schedule: self.schedule,
            noise: self.noise,
            drives: kept(&self.drives, &stays),
            outcomes: self.outcomes.iter().map(|outcomes| kept(outcomes, &stays)).collect(),
        }
    }

    /// A number of the errors of a contender on each drive, which is infinite where it failed.
    fn errors(&self, contender: usize, of: fn(&ErrorsInMetres) -> f64) -> Vec<f64> {
        let outcomes = self.outcomes[contender].iter();
        let error = |outcome: &Outcome| outcome.as_ref().map_or(f64::INFINITY, |score| of(&score.errors));
        outcomes.map(error).collect()
    }

    /// How far the NIS of a contender is from 1 on each drive, by its logarithm: half of 1 is as far as twice.
    /// It is infinite where the filter failed or gave no NIS.
    fn nis_errors(&self, contender: usize) -> Vec<f64> {
        let outcomes = self.outcomes[contender].iter();
        let distance = |outcome: &Outcome| {
            let nis = outcome.as_ref().map_or(f64::NAN, |score| score.nis_per_degree);
            if nis.is_nan() { f64::INFINITY } else { nis.ln().abs() }
        };
        outcomes.map(distance).collect()
    }

    /// On how many drives strapdown and `contender` each had the lower median error. On one where both
    /// failed neither had.
    pub fn lower_error(&self, contender: usize) -> Count {
        let median = |contender| self.errors(contender, |errors| errors.median);
        Count::of(&median(STRAPDOWN), &median(contender))
    }

    /// strapdown against `rival`.
    pub fn duel(&self, rival: &Rival) -> Duel {
        let over_drives = |contender: usize| self.overall(contender).median;
        // If both failed on most drives, both medians are infinite.
        let better = |a: &usize, b: &usize| {
            let (a, b) = (self.overall(*a), self.overall(*b));
            a.median.total_cmp(&b.median).then(a.failed.cmp(&b.failed))
        };
        let entry = rival.entries.iter().copied().min_by(better).unwrap_or(STRAPDOWN);
        let medians = [over_drives(STRAPDOWN), over_drives(entry)];
        let drives = self.drives.len();
        let lower_error = self.lower_error(entry);
        let closer_nis = Count::of(&self.nis_errors(STRAPDOWN), &self.nis_errors(entry));
        let margin = rival.margin(&self.schedule);
        let is_too_close = margin > 0.0 && medians[1] - medians[0] < margin;
        Duel {
            entry,
            drives,
            medians,
            lower_error,
            by_error: match lower_error.on_most_of(drives) {
                Better::Strapdown if is_too_close => Better::Neither,
                better => better,
            },
            closer_nis,
            by_nis: closer_nis.on_most_of(drives),
        }
    }
}

/// Those of `items` that stay.
fn kept<Item: Clone>(items: &[Item], stays: &[bool]) -> Vec<Item> {
    let items = items.iter().zip(stays).filter(|(_, stays)| **stays);
    items.map(|(item, _)| item.clone()).collect()
}

/// The middle one of `values`, or the mean of the two there. NaN if there are none.
pub(crate) fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    match values.get(middle) {
        None => f64::NAN,
        Some(above) if values.len().is_multiple_of(2) => f64::midpoint(values[middle - 1], *above),
        Some(value) => *value,
    }
}

/// The smallest count that is rare by chance: of two filters that are equally good, one or the other does
/// better on so many of `drives` in less than 5 % of cases, by a two-sided sign test. `None` if there are
/// too few drives for that.
pub fn smallest_rare_count(drives: usize) -> Option<usize> {
    // Each drive goes to either side with the same chance. Of the 2^drives cases, these many give one side
    // exactly `count`, and in `tail` that or more.
    let mut cases = 1.0;
    let mut tail = 0.0;
    let mut rare = None;
    for count in (0..=drives).rev() {
        tail += cases;
        if 2.0 * tail / 2_f64.powf(drives as f64) >= 0.05 {
            break;
        }
        rare = Some(count);
        cases *= count as f64 / (drives - count + 1) as f64;
    }
    rare
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::Length;
    use strapdown::uom::si::length;
    use strapdown_cli::score::ErrorSummary;

    use super::*;
    use crate::contenders::CONTENDERS;

    /// A score with this error at every fix and this NIS.
    fn scored(error: f64, nis: f64) -> Outcome {
        Ok(Score {
            errors: ErrorSummary::new(vec![Length::new::<length::meter>(error)]).into(),
            nis_per_degree: nis,
            solutions: 100,
            not_valid: 25,
        })
    }

    fn failed() -> Outcome {
        Err("lost".to_owned())
    }

    /// A field in which the contenders had these errors, and a NIS of 1.
    fn field(errors: &[&[Option<f64>]]) -> Field {
        let outcome = |error: &Option<f64>| error.map_or_else(failed, |error| scored(error, 1.0));
        Field {
            schedule: SCHEDULES[0],
            noise: Noise::Tuned,
            drives: (0..errors[0].len()).map(|drive| drive.to_string()).collect(),
            outcomes: errors
                .iter()
                .map(|errors| errors.iter().map(outcome).collect())
                .collect(),
        }
    }

    /// A rival of whom any lead counts, for both sides.
    const RIVAL: Rival = Rival {
        name: "it",
        entries: &[1],
        margins_cm: [0, 0],
    };

    /// The two values of the margin over EKF2 were fixed before any recording to score was opened for this
    /// comparison. A change here is a change of the rules.
    #[test]
    fn only_a_lead_over_ekf2_has_to_be_of_some_size() {
        let [fusion_nav, ekf2] = RIVALS;
        assert_eq!(
            (fusion_nav.name, fusion_nav.entries, fusion_nav.margins_cm),
            ("fusion-nav", [1].as_slice(), [0, 0])
        );
        assert_eq!(
            (ekf2.name, ekf2.entries, ekf2.margins_cm),
            ("EKF2", [2, 3].as_slice(), [20, 200])
        );
        assert_eq!(SCHEDULES.map(|schedule| ekf2.margin(&schedule)), [0.2, 2.0]);
        assert_eq!(SCHEDULES.map(|schedule| fusion_nav.margin(&schedule)), [0.0, 0.0]);
    }

    #[test]
    fn the_rivals_are_every_contender_but_strapdown() {
        assert_eq!(CONTENDERS[STRAPDOWN].name, "strapdown");
        let entries: Vec<usize> = RIVALS.iter().flat_map(|rival| rival.entries).copied().collect();
        assert_eq!(entries, (1..CONTENDERS.len()).collect::<Vec<_>>());
        for rival in RIVALS {
            assert!(
                rival
                    .entries
                    .iter()
                    .all(|entry| CONTENDERS[*entry].name.starts_with(rival.name)),
                "{rival:?}"
            );
        }
    }

    #[test]
    fn the_median_is_the_middle_also_if_some_are_infinite() {
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(median(vec![1.0, f64::INFINITY, 2.0]), 2.0);
        assert_eq!(median(vec![1.0, f64::INFINITY]), f64::INFINITY);
        assert_eq!(median(vec![f64::INFINITY, f64::INFINITY]), f64::INFINITY);
        assert!(median(Vec::new()).is_nan());
    }

    #[test]
    fn a_failure_counts_as_the_largest_error() {
        let some = |errors: [f64; 3]| errors.map(Some);
        let field = field(&[
            &some([1.0, 2.0, 3.0]),
            &[None, Some(1.0), None],
            &[None; 3],
            &some([1.0, 2.0, 3.0]),
        ]);
        let overall = field.overall(1);
        assert_eq!((overall.median, overall.failed), (f64::INFINITY, 2));
        assert_eq!((overall.nis, overall.not_valid), (1.0, 0.25));
        assert!(field.overall(2).nis.is_nan());
        assert_eq!(field.lower_error(1), Count { strapdown: 2, rival: 1 });
        // The same errors: neither is lower.
        assert_eq!(field.lower_error(3), Count { strapdown: 0, rival: 0 });
    }

    #[test]
    fn a_failure_of_strapdown_counts_too() {
        let field = field(&[&[None, None, Some(1.0)], &[Some(9.0), None, Some(2.0)]]);
        assert_eq!(field.lower_error(1), Count { strapdown: 1, rival: 1 });
        let duel = field.duel(&RIVAL);
        assert_eq!(duel.by_error, Better::Neither);
        assert_eq!(duel.closer_nis, Count { strapdown: 0, rival: 1 });
    }

    #[test]
    fn the_better_entry_stands_for_a_rival() {
        let (first, second) = ([Some(5.0), Some(6.0), Some(1.0)], [Some(4.0), Some(4.5), Some(9.0)]);
        let ours = [Some(3.0), Some(3.0), Some(3.0)];
        let rival = Rival {
            entries: &[1, 2],
            ..RIVAL
        };
        assert_eq!(field(&[&ours, &first, &second]).duel(&rival).entry, 2);
        assert_eq!(field(&[&ours, &second, &first]).duel(&rival).entry, 1);
    }

    /// With most drives lost, both medians are infinite.
    #[test]
    fn of_two_entries_that_mostly_fail_the_one_that_fails_less_stands_for_a_rival() {
        let ours = [Some(3.0); 4];
        let (three, all) = ([None, None, None, Some(9.0)], [None; 4]);
        let rival = Rival {
            entries: &[1, 2],
            ..RIVAL
        };
        assert_eq!(field(&[&ours, &all, &three]).duel(&rival).entry, 2);
        assert_eq!(field(&[&ours, &three, &all]).duel(&rival).entry, 1);
    }

    /// Worked out by hand. Of 22 drives, 17 or more go to one side in 26334 + 7315 + 1540 + 231 + 22 + 1 =
    /// 35443 of 2^22 cases, and to either in 1.7 %. With the 74613 for 16 that is 5.2 %. Of 5 drives, all 5 go to
    /// either side in 2 of 32 cases, 6.25 %, and of 6 in 2 of 64.
    #[test]
    fn a_count_is_rare_if_chance_gives_it_in_less_than_5_percent_of_cases() {
        let counts = [0, 1, 5, 6, 20, 21, 22].map(smallest_rare_count);
        assert_eq!(counts, [None, None, None, Some(6), Some(15), Some(16), Some(17)]);
    }

    /// By hand too. Of 19 drives, 15 or more go to one side in 3876 + 969 + 171 + 19 + 1 = 5036 of 2^19 cases,
    /// and to either in 1.9 %. With the 11628 for 14 that is 6.4 %. Of 18, 14 or more in 3060 + 816 + 153 + 18 + 1 =
    /// 4048 of 2^18, to either in 3.1 %, and with the 8568 for 13 in 9.6 %.
    #[test]
    fn a_rare_count_is_smaller_for_fewer_drives() {
        assert_eq!([18, 19].map(smallest_rare_count), [Some(14), Some(15)]);
    }

    #[test]
    fn a_field_without_some_drives_is_as_if_they_had_never_been_run() {
        let whole = field(&[
            &[Some(1.0), Some(2.0), None, Some(4.0)],
            &[Some(5.0), None, Some(7.0), Some(8.0)],
        ]);
        let mut left = field(&[&[Some(2.0), Some(4.0)], &[None, Some(8.0)]]);
        left.drives = vec!["1".to_owned(), "3".to_owned()];
        assert_eq!(whole.without(|drive| ["0", "2"].contains(&drive)), left);
        assert_eq!(whole.without(|_| false), whole);
    }

    #[test]
    fn each_number_over_all_drives_is_the_median_of_its_own_kind() {
        let mut field = field(&[&[Some(1.0); 3]]);
        // The four are 1, 4.31, 7.8 and 9 times the first number.
        for (outcome, size) in field.outcomes[0].iter_mut().zip([2.0, 1.0, 5.0]) {
            let errors = [1.0, 1.0, 1.0, 3.0, 9.0].map(|error| Length::new::<length::meter>(error * size));
            *outcome = outcome.clone().map(|score| Score {
                errors: ErrorSummary::new(errors.to_vec()).into(),
                ..score
            });
        }
        let overall = field.overall(0);
        for (number, expected) in [
            (overall.median, 2.0),
            (overall.rms, 2.0 * 18.6_f64.sqrt()),
            (overall.p95, 2.0 * 7.8),
            (overall.max, 18.0),
            (overall.largest, 45.0),
        ] {
            assert!((number - expected).abs() < 1e-12, "{overall:?}");
        }
    }

    #[test]
    fn the_largest_error_of_all_is_that_of_the_drives_on_which_it_ran() {
        let field = field(&[&[Some(4.0), None, Some(7.0), Some(5.0)], &[None; 4]]);
        assert_eq!((field.overall(0).largest, field.overall(0).max), (7.0, 6.0));
        assert!(field.overall(1).largest.is_nan());
    }

    /// Who had the better errors under this one of the [`SCHEDULES`], by the median error on each drive. An
    /// infinite one is a failure.
    fn better_errors(rival: Rival, schedule: usize, ours: [f64; 3], theirs: [f64; 3]) -> Better {
        let ran = |error: f64| error.is_finite().then_some(error);
        let field = Field {
            schedule: SCHEDULES[schedule],
            ..field(&[&ours.map(ran), &theirs.map(ran)])
        };
        field.duel(&rival).by_error
    }

    /// EKF2's margins, with one entry.
    fn like_ekf2() -> Rival {
        Rival {
            margins_cm: RIVALS[1].margins_cm,
            ..RIVAL
        }
    }

    #[test]
    fn strapdown_needs_a_lead_of_the_margin_over_ekf2() {
        for (schedule, theirs, expected) in [
            (0, 10.19, Better::Neither),
            (0, 10.21, Better::Strapdown),
            (1, 10.21, Better::Neither),
            (1, 11.99, Better::Neither),
            (1, 12.0, Better::Strapdown),
        ] {
            let better = better_errors(like_ekf2(), schedule, [10.0; 3], [theirs; 3]);
            assert_eq!(better, expected, "{schedule}: {theirs}");
        }
    }

    /// The error in the copy of PX4 makes EKF2 worse, so it can't be why EKF2 leads.
    #[test]
    fn any_lead_of_ekf2_counts() {
        for schedule in [0, 1] {
            let better = better_errors(like_ekf2(), schedule, [10.01; 3], [10.0; 3]);
            assert_eq!(better, Better::Rival, "{schedule}");
        }
    }

    /// Each has the lower error on two of the three drives, and the higher median over them.
    #[test]
    fn the_medians_over_the_drives_matter_only_where_strapdown_leads_ekf2() {
        let (mostly_lower, mostly_higher) = ([1.0, 5.0, 9.0], [2.0, 6.0, 3.0]);
        for schedule in [0, 1] {
            let better = |rival, ours, theirs| better_errors(rival, schedule, ours, theirs);
            assert_eq!(better(like_ekf2(), mostly_lower, mostly_higher), Better::Neither);
            assert_eq!(better(like_ekf2(), mostly_higher, mostly_lower), Better::Rival);
            assert_eq!(better(RIVAL, mostly_lower, mostly_higher), Better::Strapdown);
            assert_eq!(better(RIVAL, mostly_higher, mostly_lower), Better::Rival);
        }
    }

    #[test]
    fn a_rival_that_mostly_fails_is_behind_by_more_than_any_margin() {
        let (runs, lost) = ([10.0; 3], [10.0, f64::INFINITY, f64::INFINITY]);
        for schedule in [0, 1] {
            let better = |ours, theirs| better_errors(like_ekf2(), schedule, ours, theirs);
            assert_eq!(better(runs, lost), Better::Strapdown);
            assert_eq!(better(lost, runs), Better::Rival);
            assert_eq!(better(lost, lost), Better::Neither);
        }
    }

    /// strapdown did better on 2 of the 3 drives on which one of them did, which is not most of the 5.
    #[test]
    fn a_majority_is_one_of_all_drives() {
        // Each number is both the error and the NIS.
        let outcomes = |numbers: [f64; 4]| {
            let ran = numbers.into_iter().map(|number| scored(number, number));
            ran.chain([failed()]).collect()
        };
        let field = Field {
            outcomes: vec![outcomes([1.0, 1.0, 3.0, 2.0]), outcomes([2.0; 4])],
            ..field(&[&[None; 5]])
        };
        let duel = field.duel(&RIVAL);
        let two_to_one = Count { strapdown: 2, rival: 1 };
        assert_eq!((duel.lower_error, duel.by_error), (two_to_one, Better::Neither));
        assert_eq!((duel.closer_nis, duel.by_nis), (two_to_one, Better::Neither));
    }

    /// Lower on most drives, not by the median over them.
    #[test]
    fn the_errors_are_judged_by_the_number_of_drives() {
        let field = field(&[
            &[Some(1.0), Some(1.0), Some(9.0), Some(9.0)],
            &[Some(2.0), Some(2.0), Some(8.0), Some(8.0)],
        ]);
        assert_eq!(field.duel(&RIVAL).by_error, Better::Neither);
        let mut field = field;
        field.outcomes[0][2] = scored(7.0, 1.0);
        let duel = field.duel(&RIVAL);
        assert_eq!(
            (duel.by_error, duel.lower_error),
            (Better::Strapdown, Count { strapdown: 3, rival: 1 })
        );
    }

    /// 0.5 and 2 are equally far from 1.
    #[test]
    fn a_nis_is_judged_by_its_ratio_to_1() {
        let mut field = field(&[&[Some(1.0); 4], &[Some(1.0); 4]]);
        let nis = [(0.5, 1.9), (0.5, 2.1), (1.0, 0.0), (f64::NAN, 100.0)];
        for (drive, (ours, theirs)) in nis.into_iter().enumerate() {
            field.outcomes[0][drive] = scored(1.0, ours);
            field.outcomes[1][drive] = scored(1.0, theirs);
        }
        let duel = field.duel(&RIVAL);
        assert_eq!(
            (duel.closer_nis, duel.by_nis),
            (Count { strapdown: 2, rival: 2 }, Better::Neither)
        );
    }
}
