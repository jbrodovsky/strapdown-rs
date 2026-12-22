//! The results page: tables in Markdown that go between two marker comments. The text around those is
//! written by hand and stays as it is.
//!
//! The same results give the same tables, byte for byte.

use std::ops::RangeBounds;

use crate::comparison::{Better, Count, Duel, Field, Noise, Outcome, RIVALS, STRAPDOWN, not_valid};
use crate::contenders::{Contender, Tuning};
use crate::harness::SCHEDULES;
use crate::recordings::{Recording, Split, Use};
use crate::simulation::{DRIVES, LASTING, LASTS, SECONDS, Simulated, WHITE};
use crate::tune::{SAMPLES, Search};

/// The comment before the tables.
pub const BEGIN: &str = "<!-- tables: begin. The program writes what is between this and the end. -->";
/// The comment after the tables.
pub const END: &str = "<!-- tables: end -->";

/// What a page is that does not exist yet.
const EMPTY: &str = "# strapdown against other published filters\n\n";

/// Puts `tables` between the markers of `page`, instead of what is there. No page yet is one with nothing
/// but a title.
///
/// # Errors
///
/// Returns that `page` does not have each marker once, the first before the second.
pub fn insert(page: Option<&str>, tables: &str) -> Result<String, String> {
    let empty = format!("{EMPTY}{BEGIN}\n{END}\n");
    let page = page.unwrap_or(&empty);
    let parts = page.split_once(BEGIN).and_then(|(before, rest)| {
        let (_, after) = rest.split_once(END)?;
        let markers_left = [before, after]
            .iter()
            .any(|part| part.contains(BEGIN) || part.contains(END));
        (!markers_left && !rest.contains(BEGIN)).then_some((before, after))
    });
    let (before, after) =
        parts.ok_or_else(|| format!("the page needs these two lines, once each and in this order: {BEGIN} {END}"))?;
    Ok(format!("{before}{BEGIN}\n\n{}\n\n{END}{after}", tables.trim_end()))
}

/// A distance in metres with three digits. An infinite one is that of a filter that failed.
fn metres(value: f64) -> String {
    match value {
        _ if value.is_nan() => "–".to_owned(),
        _ if value.is_infinite() => "failed".to_owned(),
        _ if value < 9.995 => format!("{value:.2}"),
        _ if value < 99.95 => format!("{value:.1}"),
        _ => format!("{value:.0}"),
    }
}

/// A normalised innovation squared per degree of freedom.
fn nis(value: f64) -> String {
    if value.is_nan() {
        "–".to_owned()
    } else {
        format!("{value:.3}")
    }
}

/// A share as a percentage.
fn percent(share: f64) -> String {
    if share.is_nan() {
        "–".to_owned()
    } else {
        format!("{:.1} %", 100.0 * share)
    }
}

/// A table. The columns in `numbers` stand to the right.
fn table(numbers: impl RangeBounds<usize>, headings: &[&str], rows: impl IntoIterator<Item = Vec<String>>) -> String {
    let row = |cells: &[String]| format!("| {} |\n", cells.join(" | "));
    let headings: Vec<String> = headings.iter().map(|heading| (*heading).to_owned()).collect();
    let line = |column| if numbers.contains(&column) { "---:" } else { "---" }.to_owned();
    let lines: Vec<String> = (0..headings.len()).map(line).collect();
    let rows: String = rows.into_iter().map(|cells| row(&cells)).collect();
    format!("{}{}{rows}", row(&headings), row(&lines))
}

const fn noise_name(noise: Noise) -> &'static str {
    match noise {
        Noise::Documented => "documented",
        Noise::Tuned => "tuned",
    }
}

fn better_name(better: Better) -> String {
    match better {
        Better::Strapdown => "strapdown",
        Better::Rival => "rival",
        Better::Neither => "tie",
    }
    .to_owned()
}

/// Whether one of the two beat the other, for which it needs both the lower errors and the better NIS.
fn verdict(duel: &Duel) -> String {
    match (duel.by_error, duel.by_nis) {
        (Better::Strapdown, Better::Strapdown) => "strapdown beat it",
        (Better::Rival, Better::Rival) => "it beat strapdown",
        _ => "neither beat the other",
    }
    .to_owned()
}

/// Everything that the tables are made of.
#[derive(Clone, Copy, Debug)]
pub struct Results<'a> {
    /// The filters, in the order of everything else.
    pub contenders: &'a [Contender],
    /// What each recording is for.
    pub split: &'a Split,
    /// How many fixes each schedule withholds in each recording that was opened, by its name.
    pub withheld: &'a [(String, [usize; 2])],
    /// What the filters were compared on.
    pub compared_on: Use,
    /// How each filter was tuned.
    pub searches: &'a [Search],
    /// How they did on the recordings.
    pub fields: &'a [Field],
    /// How they did on the simulated drives.
    pub simulated: &'a [Simulated],
}

impl Results<'_> {
    /// The tables, each with a heading and with what a reader has to know to read it.
    pub fn tables(&self) -> String {
        let sections = [
            self.rehearsal(),
            self.against_each_rival(),
            self.over_all_recordings(),
            self.simulated_drives(),
            self.noise_settings(),
            self.each_recording(),
            self.recordings(),
        ];
        let sections: Vec<String> = sections.into_iter().filter(|section| !section.is_empty()).collect();
        sections.join("\n")
    }

    /// A warning, unless the filters were compared on the recordings for that.
    fn rehearsal(&self) -> String {
        if self.compared_on == Use::Score {
            return String::new();
        }
        "> **These are not results.** The filters were compared on the recordings that they were tuned on, to try \
         out the program.\n"
            .to_owned()
    }

    fn against_each_rival(&self) -> String {
        let headings = [
            "Schedule",
            "Noise",
            "Rival",
            "strapdown, m",
            "Rival, m",
            "Lower median error",
            "Better errors",
            "NIS closer to 1",
            "Better NIS",
            "Verdict",
        ];
        let row = |field: &Field, rival| {
            let duel = field.duel(rival);
            let count = |count: Count| format!("{} to {} of {}", count.strapdown, count.rival, duel.drives);
            let mut cells = vec![
                field.schedule.name.to_owned(),
                noise_name(field.noise).to_owned(),
                self.contenders[duel.entry].name.to_owned(),
                metres(duel.medians[0]),
                metres(duel.medians[1]),
                count(duel.lower_error),
                better_name(duel.by_error),
            ];
            cells.extend(match field.noise {
                Noise::Documented => ["–".to_owned(), "–".to_owned(), "not judged".to_owned()],
                Noise::Tuned => [count(duel.closer_nis), better_name(duel.by_nis), verdict(&duel)],
            });
            cells
        };
        let rows = self
            .fields
            .iter()
            .flat_map(|field| RIVALS.iter().map(move |rival| row(field, rival)));
        let margin = RIVALS.iter().map(|rival| rival.margin_cm).max().unwrap_or(0);
        format!(
            "### Against each rival\n\n\
             The two columns in metres are medians over the recordings of the median horizontal error at the \
             withheld fixes. \"14 to 8 of 22\" says that strapdown did better on 14 recordings and the rival on 8. \
             One of them has the better errors if its median error is lower on more than half of the recordings, and \
             the better NIS if that is closer to 1 on more than half, by its ratio to 1. It beat the other if it has \
             both. A filter that failed on a recording did worse there.\n\n\
             EKF2 ran in two ways. The one with the lower median over the recordings stands for it in each row. A \
             difference of less than {:.1} m to EKF2 is a tie, whoever leads: a known error in the copy of PX4 that \
             was used can add that much. The NIS is judged for the tuned noise only, because without tuning it says \
             more about the accuracies that a phone states than about a filter.\n\n{}",
            f64::from(margin) / 100.0,
            table(3..5, &headings, rows)
        )
    }

    fn over_all_recordings(&self) -> String {
        let mut text = "### Over all recordings\n\n\
             Each number is the median over the recordings of that number, so those in a row can come from different \
             recordings. One outage in which a filter gets lost can decide the root mean square (RMS) of a recording: \
             read it beside the median and the largest error. NIS/DOF is the normalised innovation squared per \
             degree of freedom, and should be 1. \"Not valid\" is the share of its solutions that the filter itself \
             said not to use, by its own idea of that. They count in the errors all the same. strapdown never says so.\n"
            .to_owned();
        let headings = [
            "Filter",
            "Noise",
            "Median, m",
            "RMS, m",
            "95th percentile, m",
            "Largest, m",
            "NIS/DOF",
            "Not valid",
            "Failed on",
            "strapdown's median is lower on",
        ];
        for schedule in SCHEDULES {
            let fields = || self.fields.iter().filter(move |field| field.schedule == schedule);
            let drives = fields().map(|field| field.drives.len()).max().unwrap_or(0);
            let rows = fields().flat_map(|field| {
                self.contenders.iter().enumerate().map(move |(number, contender)| {
                    let overall = field.overall(number);
                    vec![
                        contender.name.to_owned(),
                        noise_name(field.noise).to_owned(),
                        metres(overall.median),
                        metres(overall.rms),
                        metres(overall.p95),
                        metres(overall.max),
                        nis_if_tuned(field, overall.nis),
                        share_not_valid(number, overall.not_valid),
                        format!("{} of {drives}", overall.failed),
                        strapdown_lower_on(field, number),
                    ]
                })
            });
            text += &format!(
                "\n**{}**, {drives} recordings:\n\n{}",
                schedule.name,
                table(2.., &headings, rows)
            );
            let failures: String = fields().flat_map(|field| self.failures(field)).collect();
            if !failures.is_empty() {
                text += &format!("\n{failures}");
            }
        }
        text
    }

    /// A line for each run of `field` that failed, with the reason.
    fn failures(&self, field: &Field) -> Vec<String> {
        let mut lines = Vec::new();
        for (contender, outcomes) in self.contenders.iter().zip(&field.outcomes) {
            for (drive, outcome) in field.drives.iter().zip(outcomes) {
                if let Err(reason) = outcome {
                    let (name, schedule, noise) = (contender.name, field.schedule.name, noise_name(field.noise));
                    lines.push(format!(
                        "- {name} failed on {drive} ({schedule}, {noise} noise): {reason}\n"
                    ));
                }
            }
        }
        lines
    }

    fn simulated_drives(&self) -> String {
        let mut text = format!("### Simulated drives\n\n{}\n", description_of_drives());
        let headings = [
            "Filter",
            "Noise",
            "Median from the truth, m",
            "RMS, m",
            "95th percentile, m",
            "Largest, m",
            "Median from the fixes, m",
            "NIS/DOF",
            "Not valid",
            "strapdown's median is lower on",
        ];
        for schedule in SCHEDULES {
            let of_schedule = self
                .simulated
                .iter()
                .filter(|result| result.from_truth.schedule == schedule);
            let rows = of_schedule.flat_map(|result| {
                self.contenders.iter().enumerate().map(move |(number, contender)| {
                    let overall = result.from_truth.overall(number);
                    vec![
                        contender.name.to_owned(),
                        noise_name(result.from_truth.noise).to_owned(),
                        format!(
                            "{} ({})",
                            metres(overall.median),
                            span(&result.from_truth.outcomes[number])
                        ),
                        metres(overall.rms),
                        metres(overall.p95),
                        metres(overall.max),
                        metres(result.from_fixes.overall(number).median),
                        nis_if_tuned(&result.from_truth, overall.nis),
                        share_not_valid(number, overall.not_valid),
                        strapdown_lower_on(&result.from_truth, number),
                    ]
                })
            });
            text += &format!("\n**{}**:\n\n{}", schedule.name, table(2.., &headings, rows));
        }
        text
    }

    fn noise_settings(&self) -> String {
        let headings = [
            "Filter",
            "Noise",
            "Accelerometer",
            "Gyroscope",
            "Accelerometer bias",
            "Gyroscope bias",
            "GNSS",
            "Error, m",
        ];
        let rows = self
            .contenders
            .iter()
            .zip(self.searches)
            .flat_map(|(contender, search)| {
                let chosen = search.chosen();
                let documented = search.samples.iter().find(|sample| sample.number == 0);
                let error = |error: Option<&Result<f64, String>>| match error {
                    Some(Ok(error)) => format!("{error:.2}"),
                    _ => "failed".to_owned(),
                };
                let row = |noise: &str, numbers: Vec<String>, error: String| {
                    let mut cells = vec![contender.name.to_owned(), noise.to_owned()];
                    cells.extend(numbers);
                    cells.push(error);
                    cells
                };
                [
                    row(
                        "documented",
                        settings(&contender.documented_defaults),
                        error(documented.map(|sample| &sample.error)),
                    ),
                    row("tuned", settings(&chosen.tuning), error(Some(&chosen.error))),
                    row(
                        "tuned / documented",
                        chosen.factors.iter().map(|factor| format!("{factor:.2}")).collect(),
                        String::new(),
                    ),
                ]
            });
        format!(
            "### Noise settings\n\n\
             The noise densities of the accelerometer, in m/s²/√Hz, and of the gyroscope, in rad/s/√Hz, the random \
             walks of their biases, in m/s²/√s and rad/s/√s, and the factor on the accuracies that the receiver \
             states. Each filter was tried with the same {SAMPLES} sets of factors from 0.1 to 10 on its documented \
             settings, the first of which changes nothing. The error is the geometric mean of its median errors on \
             the tuning recordings under both schedules, and the set with the lowest was chosen.\n\n{}",
            table(2.., &headings, rows)
        )
    }

    fn each_recording(&self) -> String {
        let mut text = "### Each recording\n\n\
             The four distances are the median, the RMS, the 95th percentile and the largest error, in metres.\n"
            .to_owned();
        for field in self.fields {
            let names: Vec<&str> = self.contenders.iter().map(|contender| contender.name).collect();
            let rows = |cell: fn(&Field, usize, &Outcome) -> String| {
                field.drives.iter().enumerate().map(move |(number, drive)| {
                    let mut cells = vec![drive.clone(), self.fixes_withheld(field, drive)];
                    let outcomes = field.outcomes.iter().enumerate();
                    cells.extend(outcomes.map(|(contender, outcomes)| cell(field, contender, &outcomes[number])));
                    cells
                })
            };
            let headings = [&["Recording", "Fixes"], names.as_slice()].concat();
            let second = match field.noise {
                Noise::Documented => "The share of solutions that the filter called not valid:",
                Noise::Tuned => "NIS/DOF, and the share of solutions that the filter called not valid:",
            };
            text += &format!(
                "\n<details>\n<summary>{}, {} noise</summary>\n\n{}\n{second}\n\n{}\n</details>\n",
                field.schedule.name,
                noise_name(field.noise),
                table(1.., &headings, rows(four_distances)),
                table(1.., &headings, rows(consistency)),
            );
        }
        text
    }

    /// How many fixes the schedule of `field` withholds in `drive`.
    fn fixes_withheld(&self, field: &Field, drive: &str) -> String {
        let counts = self
            .withheld
            .iter()
            .find(|(name, _)| name == drive)
            .map(|(_, counts)| counts);
        let of_schedule = |counts: &[usize; 2]| {
            let schedules = SCHEDULES.iter().zip(counts);
            schedules
                .filter(|(schedule, _)| **schedule == field.schedule)
                .map(|(_, count)| *count)
                .sum::<usize>()
        };
        counts.map_or_else(|| "–".to_owned(), |counts| of_schedule(counts).to_string())
    }

    fn recordings(&self) -> String {
        let row = |recording: &Recording| {
            let used = match (&recording.reason, recording.purpose) {
                (_, Use::Tune) => "tuned on".to_owned(),
                (_, Use::Score) if self.compared_on == Use::Score => "scored".to_owned(),
                (_, Use::Score) => "to score, not opened".to_owned(),
                (Some(reason), Use::LeaveOut) => format!("left out: {reason}"),
                (None, Use::LeaveOut) => "left out".to_owned(),
            };
            let withheld = self.withheld.iter().find(|(name, _)| *name == recording.name);
            let counts = withheld.map_or_else(
                || ["–".to_owned(), "–".to_owned()],
                |(_, counts)| {
                    counts.map(|count| {
                        if count == 0 {
                            "none, left out".to_owned()
                        } else {
                            count.to_string()
                        }
                    })
                },
            );
            let mut cells = vec![recording.name.clone(), used, format!("{:.2}", recording.fix_offset_s)];
            cells.extend(counts);
            cells
        };
        let withheld = SCHEDULES.map(|schedule| format!("Withheld, {}", schedule.name));
        let headings = ["Recording", "Used", "Fixes moved by, s", &withheld[0], &withheld[1]];
        format!(
            "### The recordings\n\n\
             They are named by when they began. The last columns count the fixes that were withheld. A schedule that \
             withholds nothing gives no number for any filter, so that recording is left out of it for all of them. \
             That happens to one that is short, or whose gaps start the filters again.\n\n{}",
            table(2.., &headings, self.split.recordings.iter().map(row))
        )
    }
}

/// What the drives are, for the results page.
fn description_of_drives() -> String {
    format!(
        "{DRIVES} drives of {} minutes through the same simulated city, with stops, straights and right-angled turns, up \
         to 13 m/s, each with other errors. The IMU and the receiver are like a phone's. The error of a fix along north \
         and along east has two parts: one of {} m that lasts for some {} s, and one of {} m that is new at each fix. \
         `benchmarks/src/simulation.rs` says where each number is from, and which are assumptions. Here the truth is \
         known. The errors are distances from it at the times of the withheld fixes, and one column has the distances \
         from those fixes, which is how the recordings are scored. Each number is the median over the drives. The \
         brackets have the lowest and the highest of the medians of single drives. The noise settings are the same as \
         above: none was tuned on these drives.",
        SECONDS / 60,
        LASTING[0],
        LASTS,
        WHITE[0]
    )
}

/// The five numbers of `tuning` as text.
fn settings(tuning: &Tuning) -> Vec<String> {
    vec![
        format!("{:.2e}", tuning.accel_noise),
        format!("{:.2e}", tuning.gyro_noise),
        format!("{:.2e}", tuning.accel_bias_walk),
        format!("{:.2e}", tuning.gyro_bias_walk),
        format!("{:.2}", tuning.gnss_scale),
    ]
}

/// The share of its solutions that the filter in this place called not valid, and a dash for strapdown, which
/// never does.
fn share_not_valid(contender: usize, share: f64) -> String {
    if contender == STRAPDOWN {
        "–".to_owned()
    } else {
        percent(share)
    }
}

/// The NIS of a run with tuned noise, and a dash for one without.
fn nis_if_tuned(field: &Field, value: f64) -> String {
    match field.noise {
        Noise::Documented => "–".to_owned(),
        Noise::Tuned => nis(value),
    }
}

/// On how many drives of `field` strapdown has a lower median error than `contender`.
fn strapdown_lower_on(field: &Field, contender: usize) -> String {
    if contender == STRAPDOWN {
        return "–".to_owned();
    }
    format!("{} of {}", field.lower_error(contender).strapdown, field.drives.len())
}

/// The lowest and the highest median error in `outcomes`.
fn span(outcomes: &[Outcome]) -> String {
    let medians = outcomes
        .iter()
        .map(|outcome| outcome.as_ref().map_or(f64::INFINITY, |score| score.errors.median));
    let (lowest, highest) = medians.fold((f64::INFINITY, 0.0_f64), |(lowest, highest), median| {
        (lowest.min(median), highest.max(median))
    });
    format!("{} to {}", metres(lowest), metres(highest))
}

fn four_distances(_: &Field, _: usize, outcome: &Outcome) -> String {
    outcome.as_ref().map_or_else(
        |_| "failed".to_owned(),
        |score| {
            let errors = &score.errors;
            [errors.median, errors.rms, errors.p95, errors.max]
                .map(metres)
                .join(" / ")
        },
    )
}

fn consistency(field: &Field, contender: usize, outcome: &Outcome) -> String {
    let Ok(score) = outcome else {
        return "failed".to_owned();
    };
    let share = share_not_valid(contender, not_valid(score));
    match field.noise {
        Noise::Documented => share,
        Noise::Tuned if contender == STRAPDOWN => nis(score.nis_per_degree),
        Noise::Tuned => format!("{}, {share}", nis(score.nis_per_degree)),
    }
}

#[cfg(test)]
mod tests {
    use strapdown_cli::score::ErrorSummary;

    use super::*;
    use crate::contenders::CONTENDERS;
    use crate::harness::Score;
    use crate::tune::Sample;

    #[test]
    fn the_text_around_the_tables_stays() {
        let page = format!("# Title\n\nBefore.\n\n{BEGIN}\nold\n{END}\n\nAfter.\n");
        let written = insert(Some(&page), "new\n").unwrap();
        assert_eq!(
            written,
            format!("# Title\n\nBefore.\n\n{BEGIN}\n\nnew\n\n{END}\n\nAfter.\n")
        );
        assert_eq!(insert(Some(&written), "new\n").unwrap(), written);
        let new = insert(None, "new\n").unwrap();
        assert!(new.starts_with("# ") && new.contains("new"), "{new}");
        assert_eq!(insert(Some(&new), "new\n").unwrap(), new);
    }

    #[test]
    fn a_page_without_its_markers_is_refused() {
        for page in [
            "# Title\n".to_owned(),
            format!("{BEGIN}\n"),
            format!("{END}\n{BEGIN}\n"),
            format!("{BEGIN}\n{BEGIN}\n{END}\n"),
        ] {
            let refused = insert(Some(&page), "new").unwrap_err();
            assert!(refused.contains("tables: begin"), "{refused}");
        }
    }

    #[test]
    fn a_distance_has_three_digits_or_says_why_there_is_none() {
        let written = [0.123, 9.994, 12.34, 456.7, 5138.2, f64::INFINITY, f64::NAN].map(metres);
        assert_eq!(written, ["0.12", "9.99", "12.3", "457", "5138", "failed", "–"]);
    }

    fn scored(error: f64, nis: f64) -> Outcome {
        Ok(Score {
            errors: ErrorSummary::new(vec![error, error, 10.0 * error]),
            nis_per_degree: nis,
            solutions: 1000,
            not_valid: 125,
        })
    }

    /// The tables of results in which each contender has one error on every recording: strapdown 1 m,
    /// fusion-nav 2 m, and the two EKF2 3 m and 1.1 m. The second recording has no outages, and fusion-nav fails on the third.
    fn tables_of(compared_on: Use) -> String {
        let split = Split::new().unwrap();
        let recordings: Vec<&Recording> = split
            .recordings
            .iter()
            .filter(|recording| recording.purpose == compared_on)
            .collect();
        let withheld: Vec<(String, [usize; 2])> = recordings
            .iter()
            .enumerate()
            .map(|(number, recording)| (recording.name.clone(), [800, if number == 1 { 0 } else { 300 }]))
            .collect();
        let mut fields = Vec::new();
        let mut simulated = Vec::new();
        for (number, schedule) in SCHEDULES.into_iter().enumerate() {
            for noise in [Noise::Documented, Noise::Tuned] {
                let names = withheld
                    .iter()
                    .filter(|(_, withheld)| withheld[number] > 0)
                    .map(|(name, _)| name.clone());
                let drives: Vec<String> = names.collect();
                let of = |(contender, error): (usize, f64)| {
                    let mut outcomes = vec![scored(error, 0.5 + contender as f64); drives.len()];
                    if contender == 1 {
                        outcomes[2] = Err("estimator `fusion-nav`, at 12.000000 s: its position is lost".to_owned());
                    }
                    outcomes
                };
                let outcomes = [1.0, 2.0, 3.0, 1.1].into_iter().enumerate().map(of).collect();
                let field = Field {
                    schedule,
                    noise,
                    drives,
                    outcomes,
                };
                simulated.push(Simulated {
                    from_truth: field.clone(),
                    from_fixes: field.clone(),
                });
                fields.push(field);
            }
        }
        let searches = CONTENDERS.map(|contender| Search {
            contender: contender.name,
            samples: vec![
                Sample {
                    number: 5,
                    factors: [2.0; 5],
                    tuning: contender.documented_defaults,
                    error: Ok(3.21),
                },
                Sample {
                    number: 0,
                    factors: [1.0; 5],
                    tuning: contender.documented_defaults,
                    error: Ok(4.56),
                },
            ],
        });
        let results = Results {
            contenders: &CONTENDERS,
            split: &split,
            withheld: &withheld,
            compared_on,
            searches: &searches,
            fields: &fields,
            simulated: &simulated,
        };
        results.tables()
    }

    /// The first line of `tables` that has all of `parts`.
    fn line<'a>(tables: &'a str, parts: &[&str]) -> &'a str {
        let has_all = |line: &&str| parts.iter().all(|part| line.contains(part));
        tables
            .lines()
            .find(has_all)
            .unwrap_or_else(|| panic!("no line with {parts:?} in\n{tables}"))
    }

    #[test]
    fn each_verdict_says_who_did_better_and_on_how_many_recordings() {
        let tables = tables_of(Use::Score);
        let against_fusion = line(&tables, &["| a fix every 5 s | tuned | fusion-nav |"]);
        assert!(
            against_fusion.contains("| 1.00 | 2.00 | 22 to 0 of 22 |"),
            "{against_fusion}"
        );
        // 0.5 is farther from 1 than 1.5 is, but fusion-nav has no NIS where it failed.
        assert!(against_fusion.contains("| 1 to 21 of 22 |"), "{against_fusion}");
        assert!(against_fusion.contains("neither"), "{against_fusion}");
        // The better one of the two, 0.1 m behind.
        let against_ekf2 = line(&tables, &["| a fix every 5 s | documented | EKF2+heading |"]);
        assert!(
            against_ekf2.contains("| 1.00 | 1.10 | 22 to 0 of 22 | tie |"),
            "{against_ekf2}"
        );
        let in_outages = line(&tables, &["| 120 s with fixes, 60 s without | tuned | fusion-nav |"]);
        assert!(in_outages.contains("21 to 0 of 21"), "{in_outages}");
    }

    #[test]
    fn a_failure_and_a_recording_that_is_left_out_are_named() {
        let tables = tables_of(Use::Score);
        let failure = line(
            &tables,
            &["fusion-nav failed on 2023-08-09_12-47-42", "its position is lost"],
        );
        assert!(failure.contains("a fix every 5 s, documented"), "{failure}");
        let left_out = line(&tables, &["| 2023-08-06_14-48-05 | scored |"]);
        assert!(
            left_out.contains("| 800 | none, left out |") && left_out.contains("-0.60"),
            "{left_out}"
        );
        line(&tables, &["2025-06-13_14-55-15", "left out: it is empty"]);
    }

    /// strapdown always calls its solutions valid, so a share of 0 % would be no merit of its own.
    #[test]
    fn strapdown_has_no_share_of_solutions_that_are_not_valid() {
        let tables = tables_of(Use::Score);
        for row in tables.lines().filter(|line| line.starts_with("| strapdown | ")) {
            assert!(!row.contains('%'), "{row}");
        }
        assert!(tables.contains("| 0.500 | 1.500, 12.5 % |"), "{tables}");
    }

    #[test]
    fn nis_is_given_for_tuned_runs_only() {
        let tables = tables_of(Use::Score);
        let overall = &tables[tables.find("Over all recordings").unwrap()..];
        assert!(line(overall, &["| strapdown | tuned |"]).contains("| 0.500 |"));
        assert!(!line(overall, &["| strapdown | documented |"]).contains("0.500"));
        let simulated = &tables[tables.find("Simulated drives").unwrap()..];
        assert!(line(simulated, &["| strapdown | tuned |"]).contains("| 0.500 |"));
        assert!(!line(simulated, &["| strapdown | documented |"]).contains("0.500"));
    }

    #[test]
    fn the_same_results_give_the_same_tables_and_a_rehearsal_says_that_it_is_one() {
        let tables = tables_of(Use::Score);
        assert_eq!(tables, tables_of(Use::Score));
        assert!(!tables.contains("not results"), "{tables}");
        let rehearsal = tables_of(Use::Tune);
        assert!(rehearsal.contains("not results"));
        line(&rehearsal, &["| 2023-08-06_14-48-05 | to score, not opened |"]);
    }

    /// A table whose rows differ in their number of cells is not shown as a table.
    #[test]
    fn every_row_of_a_table_has_the_same_number_of_cells() {
        let tables = tables_of(Use::Score);
        let mut cells = None;
        for line in tables.lines() {
            if !line.starts_with('|') {
                cells = None;
                continue;
            }
            let here = line.matches('|').count();
            assert_eq!(*cells.get_or_insert(here), here, "{line}");
        }
    }
}
