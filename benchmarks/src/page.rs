//! The results page: tables in Markdown that go between two marker comments. The text around those is
//! written by hand and stays as it is.
//!
//! The same results give the same tables, byte for byte.

use std::ops::RangeBounds;

use strapdown::uom::si::angle;

use crate::comparison::{Better, Count, Duel, Field, Noise, Outcome, Overall, RIVALS, STRAPDOWN, smallest_rare_count};
use crate::contenders::{Contender, EKF2_STEP, Tuning, px4_settings};
use crate::harness::{SCHEDULES, Schedule};
use crate::recordings::{Recording, Split, Use};
use crate::simulation::{DRIVES, LASTING, LASTS, LATITUDE, SECONDS, Simulated, VIBRATION, WHITE, imu, sigmas};
use crate::tune::{SAMPLES, Search};

/// The comment before the tables.
pub const BEGIN: &str = "<!-- tables: begin. The program writes what is between this and the end. -->";
/// The comment after the tables.
pub const END: &str = "<!-- tables: end -->";

/// What was seen of the recordings before the tables were made. The head of `recordings.toml` says the same.
const SEEN_BEFORE: &str = "\
- A prototype of this version was scored before the recordings were split, on 2025-03-01_16-46-39, which is tuned \
on, and on three of those to score: 2023-08-04_21-47-58, 2025-07-04_17-24-46 and 2025-11-16_16-08-14. It was an EKF \
of the same library with the same 15 states in the same Earth-fixed frame, with its attitude error in other axes and \
without a gate. It ran on each of the four with every fix, with one fix every 5 s, and with 60 s without fixes after \
each 120 s with them, each time with two noise settings: those of v1, and another set. With one fix every 5 s, the \
times of the fixes were also shifted by up to 1 s either way. With every fix, it was also tried without the velocity \
of the fixes, and with fixes that came 0.2 s late. The errors and the NIS were seen, those with withheld fixes \
included.
- The other set became strapdown's default after that, which is its documented noise here.
- No error of this version at a withheld fix was computed on the other 19 before the first scored run, on 2026-12-22, nor on \
any of the 22 between the prototype and that run. No rival had been run on the 22.
- The gate of strapdown was chosen on the tuning recordings only.
- strapdown's EKF had been run on all 28 recordings that are not empty, with every fix given to it. Its NIS and its \
distance to each next fix were seen, and the NIS of its UKF, which is not compared here.
- Four values of the uncertainty of the starting heading were tried on the 28: 0.3, 0.6, 1 and 1.5 rad. By its NIS, 1 \
rad did no better than 0.3: over the first 5 minutes that of the velocity was no higher on only 13 of the 28. 1 rad is \
used because it is the size of the heading errors measured over the recordings, those to score included. strapdown, \
fusion-nav and EKF2+heading all get it.
- The velocity NIS of the six iPhone recordings, five of them to score, was compared for two readings of the phone's \
attitude. The one that is used gave the lower NIS on all six.
- How late the fixes come was measured on the recordings, by how far their course lags behind the turns of the \
gyroscope. The offsets of five of them, four to score, come from that.
- The version of strapdown before this one, v1, was run on 20 of the 22 for the author's papers \
(`papers/anom_combined`). Its errors at the recorded fixes were computed there, with every fix and with one fix a \
minute, to which errors had been added.
- In that first run every filter was scored on all 22. After it, 2025-08-03_18-15-59 and 2025-09-26_19-03-38 were \
examined, on which strapdown did worst. Its search for a heading and the import of an iPhone's altitude come from \
that, and were tried on these recordings. So the tables here are from recordings that had been seen.
";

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

    /// A row for each of `fields` and each rival, under [`DUEL_HEADINGS`].
    fn duels(&self, fields: &[Field]) -> Vec<Vec<String>> {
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
        let of_field = |field| RIVALS.iter().map(move |rival| row(field, rival));
        fields.iter().flat_map(of_field).collect()
    }

    fn against_each_rival(&self) -> String {
        let counts_in = |field: &Field| match field.noise {
            Noise::Documented => 1,
            Noise::Tuned => 2,
        };
        let counts = RIVALS.len() * self.fields.iter().map(counts_in).sum::<usize>();
        format!(
            "### Against each rival\n\n\
             An error on a recording is the horizontal distance from a fix that the filter was not given. That fix is \
             from the same receiver as those that it was given, so this is not the distance from the truth. The \
             simulated drives below show how much that can matter.\n\n\
             The two columns in metres are medians over the recordings of the median error on each. A count of \"6 to \
             3 of 10\", for example, would say that strapdown did better on 6 recordings of 10, the rival on 3, and \
             neither on 1. One of them has the better errors if its median error is lower on more than half of all \
             recordings. It has the better NIS, the normalised innovation squared per degree of freedom, if that is \
             closer to 1 on more than half, by its ratio to 1. It beat the other if it has both. A filter that failed \
             on a recording did worse there.\n\n\
             EKF2 ran in two ways. The one with the lower median over the recordings stands for it in each row. {}\n\n\
             The NIS is judged for the tuned noise only, because without tuning it says more about the accuracies \
             that a phone states than about a filter.\n\n\
             Two filters that are equally good still differ in these counts. For one of them to do better on so many \
             recordings by chance in less than 5 % of cases (a two-sided sign test), it takes {}. The verdict does \
             not ask for that many. The 5 % holds for one count. This table has {counts}, and among so many one can \
             reach it by chance.{}\n\n{}{}",
            margin_over_ekf2(),
            rare_counts(self.fields),
            self.pointer_to_the_second_table(),
            table_of_duels(self.duels(self.fields)),
            self.without_those_of_the_prototype()
        )
    }

    /// The recordings that the filters were compared on and that a prototype had been scored on.
    fn scored_with_the_prototype(&self) -> Vec<&str> {
        let compared = |name: &str| {
            self.fields
                .iter()
                .any(|field| field.drives.iter().any(|drive| drive == name))
        };
        let marked = self
            .split
            .recordings
            .iter()
            .filter(|recording| recording.prototype_was_scored);
        let names = marked.map(|recording| recording.name.as_str());
        names.filter(|name| compared(name)).collect()
    }

    fn pointer_to_the_second_table(&self) -> String {
        match self.scored_with_the_prototype().len() {
            0 => String::new(),
            count => format!(
                "\n\nThe table after this one leaves out {count} of the recordings, on which a prototype of strapdown \
                 had been scored before."
            ),
        }
    }

    /// Every verdict once more, over the recordings on which no prototype had been scored. Nothing if that is all
    /// of them.
    fn without_those_of_the_prototype(&self) -> String {
        let names = self.scored_with_the_prototype();
        let Some((last, others)) = names.split_last() else {
            return String::new();
        };
        let listed = match others {
            [] => (*last).to_owned(),
            _ => format!("{} and {last}", others.join(", ")),
        };
        let without = |field: &Field| field.without(|drive| names.contains(&drive));
        let fields: Vec<Field> = self.fields.iter().map(without).collect();
        let duels = self.duels(&fields);
        format!(
            "\n#### Without the recordings on which a prototype was scored\n\n\
             Before the recordings were split, a prototype of this version of strapdown was scored at withheld fixes \
             on {} of these recordings: {listed}. Its errors were seen, and the noise that became strapdown's default \
             after that is the documented noise of these tables, and the tuned noise was searched around it. That can \
             favour strapdown on them. So here is every row once more, without these recordings. The medians, the \
             better EKF2 and the lead over it are worked out afresh. To be rare by chance, a count has to be {} here. \
             \"The recordings\" below says what the prototype was.\n\n{}\n{}",
            names.len(),
            rare_counts(&fields),
            differences(&self.duels(self.fields), &duels),
            table_of_duels(duels)
        )
    }

    fn over_all_recordings(&self) -> String {
        let mut text = "### Over all recordings\n\n\
             \"Largest of all\" is the largest error at any withheld fix of any recording. Every other number is the \
             median over the recordings of that number on each, so those in a row can come from different recordings. \
             One outage in which a filter gets lost can decide the root mean square (RMS) of a recording: read it \
             beside the median and the largest errors. NIS/DOF is the normalised innovation squared per degree of \
             freedom, and should be 1. \"Not valid\" is the share of its solutions that the filter itself said not to \
             use, by its own idea of that. They count in the errors all the same. strapdown never says so.\n\n\
             \"Failed on\" counts the recordings on which the filter refused to start, stopped with an error, or gave \
             a position that is not a number. A filter that got lost and ran on did not fail: that shows only in its \
             errors. A failure counts as an infinite error in these medians, and is left out of NIS/DOF and \"Not \
             valid\". Beside it, \"Largest of all\" has the largest error on the recordings on which the filter \
             ran.\n"
            .to_owned();
        let headings = [
            "Filter",
            "Noise",
            "Median, m",
            "RMS, m",
            "95th percentile, m",
            "Median of the largest, m",
            "Largest of all, m",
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
                        largest_of_all(&overall),
                        nis_if_tuned(field, overall.nis),
                        share_not_valid(number, overall.not_valid),
                        format!("{} of {drives}", overall.failed),
                        strapdown_lower_on(field, number),
                    ]
                })
            });
            text += &format!(
                "\n**{}**, medians over {drives} recordings:\n\n{}",
                schedule.name,
                table(2.., &headings, rows)
            );
            text += &listed(fields().flat_map(|field| self.failures(field)));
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

    fn description_of_drives(&self) -> String {
        let [fusion_nav, ekf2] = RIVALS.map(|rival| rival.entries[0]);
        let documented = |contender: usize| self.contenders[contender].documented_defaults.accel_noise;
        let rare = rare_count(DRIVES as usize);
        format!(
            "{DRIVES} drives of {} minutes through the same simulated city, with stops, straights and right-angled \
             turns, up to 13 m/s, each with other errors. The route is made up: `benchmarks/src/route.rs` has it. The \
             IMU and the receiver are like a phone's. The error of a fix along north and along east has two parts: one \
             of {} m that lasts for some {LASTS} s, and one of {} m that is new at each fix. \
             `benchmarks/src/simulation.rs` says where each number of the sensors is from, and which are assumptions. \
             Here the truth is known. The errors are distances from it at the times of the withheld fixes, and one \
             column has the distances from those fixes, which is how the recordings are scored. The brackets have the \
             lowest and the highest of the medians of single drives. The other columns mean what they do above. The \
             noise settings are the same as on the recordings: none was tuned on these drives.\n\n\
             The heading that a drive starts with is off by {:.0} degrees RMS, about as much as was measured on the \
             recordings. strapdown, fusion-nav and EKF2+heading take it, so each of them can get lost on a drive. The \
             drives are at a latitude of {LATITUDE} degrees, where the error in the copy of PX4 that was used costs \
             EKF2 something too. Nothing makes up for that here, as the tie rule does above. Of two filters that are \
             equally good, one does better on {rare} or more of the {DRIVES} drives by chance in less than 5 % of \
             cases.\n\n\
             With documented noise, these drives favour strapdown and EKF2. The noise of the IMU is close to what \
             those are documented with, and far below what fusion-nav is: {:.3} m/s²/√Hz for the accelerometer, \
             against {} for strapdown, {} for EKF2 and {} for fusion-nav. The noise of the IMU rests on an assumption: \
             that in a car it is {VIBRATION} times what it is at rest.",
            SECONDS / 60,
            LASTING[0],
            WHITE[0],
            sigmas().heading.get::<angle::degree>(),
            imu().accel_noise.si(),
            three_digits(documented(STRAPDOWN)),
            three_digits(documented(ekf2)),
            three_digits(documented(fusion_nav)),
        )
    }

    fn simulated_drives(&self) -> String {
        let mut text = format!("### Simulated drives\n\n{}\n", self.description_of_drives());
        let headings = [
            "Filter",
            "Noise",
            "Median from the truth, m",
            "RMS, m",
            "95th percentile, m",
            "Median of the largest, m",
            "Largest of all, m",
            "Median from the fixes, m",
            "NIS/DOF",
            "Not valid",
            "Failed on",
            "strapdown's median is lower on",
        ];
        for schedule in SCHEDULES {
            let results = || {
                let all = self.simulated.iter();
                all.filter(move |result| result.from_truth.schedule == schedule)
            };
            let rows = results().flat_map(|result| {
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
                        largest_of_all(&overall),
                        metres(result.from_fixes.overall(number).median),
                        nis_if_tuned(&result.from_truth, overall.nis),
                        share_not_valid(number, overall.not_valid),
                        format!("{} of {}", overall.failed, result.from_truth.drives.len()),
                        strapdown_lower_on(&result.from_truth, number),
                    ]
                })
            });
            text += &format!(
                "\n**{}**, medians over {DRIVES} drives:\n\n{}",
                schedule.name,
                table(2.., &headings, rows)
            );
            // A filter that fails does so whatever its track is compared with.
            text += &listed(results().flat_map(|result| self.failures(&result.from_truth)));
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
             the tuning recordings under both schedules, and the set with the lowest was chosen. Nothing else was \
             looked at, not even the NIS.\n\n\
             fusion-nav and EKF2 take the receiver to be no more accurate than 0.5 m and 0.3 m/s along the ground, \
             whatever it states: fusion-nav because its authors tell callers to, and EKF2 by default. strapdown has \
             no such limit. So a GNSS factor below 1 does less for them than for strapdown.\n\n{}\n{}",
            table(2.., &headings, rows),
            self.settings_of_px4()
        )
    }

    /// The settings of EKF2 as PX4 has them, for a reader who wants to repeat this with PX4.
    fn settings_of_px4(&self) -> String {
        let [_, ekf2] = RIVALS;
        let first = self.contenders[ekf2.entries[0]].documented_defaults;
        let tuned = ekf2.entries.iter().map(|entry| self.searches[*entry].chosen().tuning);
        let columns: Vec<_> = [first]
            .into_iter()
            .chain(tuned)
            .map(|tuning| px4_settings(&tuning))
            .collect();
        let names = ekf2
            .entries
            .iter()
            .map(|entry| format!("{}, tuned", self.contenders[*entry].name));
        let headings: Vec<String> = ["PX4's parameter", "Documented"]
            .map(str::to_owned)
            .into_iter()
            .chain(names)
            .collect();
        let headings: Vec<&str> = headings.iter().map(String::as_str).collect();
        let rows = (0..columns[0].len()).map(|parameter| {
            let (name, unit, _) = columns[0][parameter];
            let numbers = columns
                .iter()
                .map(|settings| three_digits(f64::from(settings[parameter].2)));
            [format!("`{name}`, {unit}")].into_iter().chain(numbers).collect()
        });
        format!(
            "PX4 states the noise of EKF2 for one step of its prediction, which takes {} s: each number is the density \
             divided by the root of that step. In PX4's own numbers:\n\n{}",
            EKF2_STEP.as_seconds(),
            table(1.., &headings, rows)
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
            let headings = [&["Recording", "Withheld fixes"], names.as_slice()].concat();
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
                (_, Use::Score) if self.compared_on == Use::Score && recording.prototype_was_scored => {
                    "scored, and a prototype before".to_owned()
                }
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
             That happens to one that is short, or whose gaps start the filters again.\n\n\
             This is what was seen of them before these tables were made:\n\n\
             {SEEN_BEFORE}\n{}",
            table(2.., &headings, self.split.recordings.iter().map(row))
        )
    }
}

/// The headings of a table of duels.
const DUEL_HEADINGS: [&str; 10] = [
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

/// Under which of the [`DUEL_HEADINGS`] it says who did better.
const JUDGEMENTS: [usize; 3] = [6, 8, 9];

fn table_of_duels(rows: Vec<Vec<String>>) -> String {
    table(3..5, &DUEL_HEADINGS, rows)
}

/// What says something else in the rows `now` than in the same rows `before`, by name.
fn differences(before: &[Vec<String>], now: &[Vec<String>]) -> String {
    let rivals = RIVALS.iter().cycle();
    let lines = before.iter().zip(now).zip(rivals).filter_map(|((before, now), rival)| {
        let differ = JUDGEMENTS.into_iter().filter(|column| before[*column] != now[*column]);
        let changes: Vec<String> = differ
            .map(|column| {
                let heading = DUEL_HEADINGS[column];
                format!(
                    "\"{heading}\" is \"{}\" here and \"{}\" above",
                    now[column], before[column]
                )
            })
            .collect();
        let row = format!("{}, {}, {} noise", rival.name, now[0], now[1]);
        (!changes.is_empty()).then(|| format!("- {row}: {}\n", changes.join("; ")))
    });
    let lines: String = lines.collect();
    if lines.is_empty() {
        let [errors, nis, verdict] = JUDGEMENTS.map(|column| DUEL_HEADINGS[column]);
        return format!("Nothing in \"{errors}\", \"{nis}\" and \"{verdict}\" differs from the table above.\n");
    }
    format!("This differs from the table above:\n\n{lines}")
}

/// From which count on chance is unlikely in `fields`, for each schedule.
fn rare_counts(fields: &[Field]) -> String {
    let of_schedule = |schedule: Schedule| {
        let field = fields.iter().find(|field| field.schedule == schedule);
        let drives = field.map_or(0, |field| field.drives.len());
        format!("{} of {drives} ({})", rare_count(drives), schedule.name)
    };
    SCHEDULES.map(of_schedule).join(" and ")
}

/// From which count of `drives` on chance is unlikely.
fn rare_count(drives: usize) -> String {
    smallest_rare_count(drives).map_or_else(|| format!("more than {drives}"), |count| count.to_string())
}

/// What strapdown needs to have better errors than EKF2, and why.
fn margin_over_ekf2() -> String {
    let [_, ekf2] = RIVALS;
    let margins = SCHEDULES.map(|schedule| (three_digits(ekf2.margin(&schedule)), schedule.name));
    let [every_5_s, outages] = margins.map(|(margin, schedule)| format!("{margin} m ({schedule})"));
    format!(
        "For strapdown to have better errors than EKF2, more than half of the recordings are not enough: its median \
         over the recordings must also be lower than EKF2's by at least {every_5_s} or {outages}. Otherwise it is a \
         tie. EKF2 needs no such lead. The reason is a known error in the radius of the Earth in the copy of PX4 that \
         was used, which PX4 has since corrected. At 25 m/s due north or south it makes EKF2 worse by about that much. \
         So it can explain a small lead of strapdown, but never one of EKF2. This rule was fixed before any recording \
         to score was opened for this comparison, and it can only cost strapdown a win."
    )
}

/// `lines` below an empty one, or nothing if there are none.
fn listed(lines: impl Iterator<Item = String>) -> String {
    let lines: String = lines.collect();
    if lines.is_empty() { lines } else { format!("\n{lines}") }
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

/// `value` with three digits, without zeros at the end.
fn three_digits(value: f64) -> String {
    if value == 0.0 {
        return "0".to_owned();
    }
    let digits_after_the_point = (2.0 - value.abs().log10().floor()).max(0.0) as usize;
    let written = format!("{value:.digits_after_the_point$}");
    if written.contains('.') {
        written.trim_end_matches('0').trim_end_matches('.').to_owned()
    } else {
        written
    }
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

/// The largest error of a filter on any drive. If it failed on some, that is of the others.
fn largest_of_all(overall: &Overall) -> String {
    match overall.failed {
        0 => metres(overall.largest),
        _ if overall.largest.is_nan() => "failed".to_owned(),
        _ => format!("failed, else {}", metres(overall.largest)),
    }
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
    let share = share_not_valid(contender, score.share_not_valid());
    match field.noise {
        Noise::Documented => share,
        Noise::Tuned if contender == STRAPDOWN => nis(score.nis_per_degree),
        Noise::Tuned => format!("{}, {share}", nis(score.nis_per_degree)),
    }
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::Length;
    use strapdown::uom::si::length;
    use strapdown_cli::score::ErrorSummary;

    use super::*;
    use crate::contenders::CONTENDERS;
    use crate::harness::Score;
    use crate::tune::{Sample, scaled};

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

    /// A score with this median error. Its RMS, 95th percentile and largest error are 4.31, 7.8 and 9 times that.
    fn scored(median: f64, nis: f64) -> Outcome {
        let errors = [1.0, 1.0, 1.0, 3.0, 9.0].map(|error| Length::new::<length::meter>(error * median));
        Ok(Score {
            errors: ErrorSummary::new(errors.to_vec()).into(),
            nis_per_degree: nis,
            solutions: 1000,
            not_valid: 125,
        })
    }

    /// Results in which each contender has one median error and one NIS everywhere.
    ///
    /// The second recording has no outages. Of those of each schedule, fusion-nav fails on the third and strapdown
    /// on the fourth. Of the simulated drives, EKF2 fails on the fourth and strapdown on the sixth. The third of
    /// both has the largest error of strapdown, 512 m, and of EKF2, 640 m. From the fixes, the errors on the
    /// simulated drives are 7 times those from the truth.
    #[derive(Clone, Copy)]
    struct Scene {
        compared_on: Use,
        medians: [f64; 4],
        nis: [f64; 4],
    }

    const SCENE: Scene = Scene {
        compared_on: Use::Score,
        medians: [1.0, 2.0, 3.0, 1.1],
        nis: [0.5, 1.5, 2.5, 3.5],
    };

    impl Scene {
        fn field(&self, (schedule, noise): (Schedule, Noise), drives: Vec<String>, times: f64) -> Field {
            let of = |(median, nis)| vec![scored(median * times, nis); drives.len()];
            let mut outcomes: Vec<Vec<Outcome>> = self.medians.into_iter().zip(self.nis).map(of).collect();
            for (contender, largest) in [(STRAPDOWN, 512.0), (2, 640.0)] {
                if let Ok(score) = &mut outcomes[contender][2] {
                    score.errors.max = largest;
                }
            }
            Field {
                schedule,
                noise,
                outcomes,
                drives,
            }
        }

        fn tables(&self) -> String {
            self.tables_after(|_| ())
        }

        /// The tables, with `change` made to each field of the recordings.
        fn tables_after(&self, change: impl Fn(&mut Field)) -> String {
            let split = Split::new().unwrap();
            let recordings = split
                .recordings
                .iter()
                .filter(|recording| recording.purpose == self.compared_on);
            let outages = |number| if number == 1 { 0 } else { 300 };
            let withheld: Vec<(String, [usize; 2])> = recordings
                .enumerate()
                .map(|(number, recording)| (recording.name.clone(), [800, outages(number)]))
                .collect();
            let mut fields = Vec::new();
            let mut simulated = Vec::new();
            for (number, schedule) in SCHEDULES.into_iter().enumerate() {
                for noise in [Noise::Documented, Noise::Tuned] {
                    let scored = withheld.iter().filter(|(_, withheld)| withheld[number] > 0);
                    let mut field = self.field((schedule, noise), scored.map(|(name, _)| name.clone()).collect(), 1.0);
                    field.outcomes[1][2] =
                        Err("estimator `fusion-nav`, at 12.000000 s: its position is lost".to_owned());
                    field.outcomes[STRAPDOWN][3] =
                        Err("estimator `strapdown`, at 56.000000 s: its attitude is lost".to_owned());
                    change(&mut field);
                    fields.push(field);
                    let of_seeds = |times| {
                        let drives = (1..=20).map(|seed| format!("drive {seed}")).collect();
                        let mut field = self.field((schedule, noise), drives, times);
                        field.outcomes[2][3] = Err("estimator `EKF2`, at 34.000000 s: it gave up".to_owned());
                        field.outcomes[STRAPDOWN][5] =
                            Err("estimator `strapdown`, at 78.000000 s: it gave up".to_owned());
                        field
                    };
                    simulated.push(Simulated {
                        from_truth: of_seeds(1.0),
                        from_fixes: of_seeds(7.0),
                    });
                }
            }
            let sample = |contender: &Contender, number, factor, error| Sample {
                number,
                factors: [factor; 5],
                tuning: scaled(&contender.documented_defaults, &[factor; 5]),
                error: Ok(error),
            };
            let searches = CONTENDERS.map(|contender| Search {
                contender: contender.name,
                samples: vec![sample(&contender, 5, 2.0, 3.21), sample(&contender, 0, 1.0, 4.56)],
            });
            let results = Results {
                contenders: &CONTENDERS,
                split: &split,
                withheld: &withheld,
                compared_on: self.compared_on,
                searches: &searches,
                fields: &fields,
                simulated: &simulated,
            };
            results.tables()
        }
    }

    /// The first line of `tables` that has all of `parts`.
    fn line<'a>(tables: &'a str, parts: &[&str]) -> &'a str {
        let has_all = |line: &&str| parts.iter().all(|part| line.contains(part));
        tables
            .lines()
            .find(has_all)
            .unwrap_or_else(|| panic!("no line with {parts:?} in\n{tables}"))
    }

    /// The first table of `tables` after all of `headings`, which follow one another.
    fn table_after<'a>(tables: &'a str, headings: &[&str]) -> Vec<Vec<&'a str>> {
        let rest = headings.iter().fold(tables, |rest, heading| {
            rest.split_once(heading)
                .unwrap_or_else(|| panic!("no {heading} in\n{rest}"))
                .1
        });
        let lines = rest
            .lines()
            .skip_while(|line| !line.starts_with('|'))
            .take_while(|line| line.starts_with('|'));
        lines
            .map(|line| line.trim_matches('|').split('|').map(str::trim).collect())
            .collect()
    }

    /// The cells of the row of `table` that begins with `start`, under these headings.
    fn cells<'a, const COUNT: usize>(
        table: &[Vec<&'a str>],
        start: &[&str],
        headings: [&str; COUNT],
    ) -> [&'a str; COUNT] {
        let row = table
            .iter()
            .find(|row| row.starts_with(start))
            .unwrap_or_else(|| panic!("no {start:?} in {table:?}"));
        headings.map(|heading| {
            let column = table[0].iter().position(|name| *name == heading);
            row[column.unwrap_or_else(|| panic!("no {heading} in {:?}", table[0]))]
        })
    }

    const DISTANCES: [&str; 5] = [
        "Median, m",
        "RMS, m",
        "95th percentile, m",
        "Median of the largest, m",
        "Largest of all, m",
    ];

    #[test]
    fn each_number_over_all_recordings_stands_under_its_heading() {
        let tables = SCENE.tables();
        let table = table_after(&tables, &["### Over all recordings", "**a fix every 5 s**"]);
        for noise in ["documented", "tuned"] {
            assert_eq!(
                cells(&table, &["strapdown", noise], DISTANCES),
                ["1.00", "4.31", "7.80", "9.00", "failed, else 512"]
            );
            assert_eq!(
                cells(&table, &["fusion-nav", noise], DISTANCES),
                ["2.00", "8.63", "15.6", "18.0", "failed, else 18.0"]
            );
            assert_eq!(
                cells(&table, &["EKF2", noise], DISTANCES),
                ["3.00", "12.9", "23.4", "27.0", "640"]
            );
        }
        let others = ["NIS/DOF", "Not valid", "Failed on", "strapdown's median is lower on"];
        assert_eq!(
            cells(&table, &["strapdown", "tuned"], others),
            ["0.500", "–", "1 of 22", "–"]
        );
        assert_eq!(
            cells(&table, &["fusion-nav", "tuned"], others),
            ["1.500", "12.5 %", "1 of 22", "21 of 22"]
        );
        assert_eq!(
            cells(&table, &["EKF2", "documented"], others),
            ["–", "12.5 %", "0 of 22", "21 of 22"]
        );
        let outages = table_after(
            &tables,
            &["### Over all recordings", "**120 s with fixes, 60 s without**"],
        );
        for filter in ["strapdown", "fusion-nav"] {
            for noise in ["documented", "tuned"] {
                assert_eq!(
                    cells(&outages, &[filter, noise], ["Failed on"]),
                    ["1 of 21"],
                    "{filter}"
                );
            }
        }
    }

    #[test]
    fn each_number_of_the_simulated_drives_stands_under_its_heading() {
        let tables = SCENE.tables();
        let table = table_after(&tables, &["### Simulated drives", "**a fix every 5 s**"]);
        let headings = [
            "Median from the truth, m",
            "RMS, m",
            "95th percentile, m",
            "Median of the largest, m",
            "Largest of all, m",
            "Median from the fixes, m",
            "NIS/DOF",
            "Not valid",
            "Failed on",
            "strapdown's median is lower on",
        ];
        assert_eq!(
            cells(&table, &["strapdown", "tuned"], headings),
            [
                "1.00 (1.00 to failed)",
                "4.31",
                "7.80",
                "9.00",
                "failed, else 512",
                "7.00",
                "0.500",
                "–",
                "1 of 20",
                "–"
            ]
        );
        assert_eq!(
            cells(&table, &["EKF2", "documented"], headings),
            [
                "3.00 (3.00 to failed)",
                "12.9",
                "23.4",
                "27.0",
                "failed, else 640",
                "21.0",
                "–",
                "12.5 %",
                "1 of 20",
                "19 of 20"
            ]
        );
    }

    #[test]
    fn the_four_distances_of_a_recording_are_in_the_order_that_the_text_says() {
        let tables = SCENE.tables();
        line(
            &tables,
            &["The four distances are the median, the RMS, the 95th percentile and the largest error"],
        );
        for summary in [
            "a fix every 5 s, documented noise",
            "120 s with fixes, 60 s without, tuned noise",
        ] {
            let table = table_after(&tables, &["### Each recording", summary]);
            assert_eq!(
                cells(
                    &table,
                    &["2023-08-04_21-47-58"],
                    ["Withheld fixes", "strapdown", "fusion-nav", "EKF2", "EKF2+heading"]
                ),
                [
                    if summary.starts_with("a fix") { "800" } else { "300" },
                    "1.00 / 4.31 / 7.80 / 9.00",
                    "2.00 / 8.63 / 15.6 / 18.0",
                    "3.00 / 12.9 / 23.4 / 27.0",
                    "1.10 / 4.74 / 8.58 / 9.90"
                ]
            );
        }
    }

    const DUEL: [&str; 7] = [
        "strapdown, m",
        "Rival, m",
        "Lower median error",
        "Better errors",
        "NIS closer to 1",
        "Better NIS",
        "Verdict",
    ];

    #[test]
    fn each_verdict_says_who_did_better_and_on_how_many_recordings() {
        let tables = SCENE.tables();
        let duels = table_after(&tables, &["### Against each rival"]);
        // 0.5 is farther from 1 than 1.5 is, but fusion-nav has no NIS where it failed.
        assert_eq!(
            cells(&duels, &["a fix every 5 s", "tuned", "fusion-nav"], DUEL),
            [
                "1.00",
                "2.00",
                "21 to 1 of 22",
                "strapdown",
                "1 to 21 of 22",
                "rival",
                "neither beat the other"
            ]
        );
        // The better one of the two, 0.1 m behind.
        assert_eq!(
            cells(&duels, &["a fix every 5 s", "documented", "EKF2+heading"], DUEL),
            ["1.00", "1.10", "21 to 1 of 22", "tie", "–", "–", "not judged"]
        );
        let outages = ["120 s with fixes, 60 s without", "tuned", "fusion-nav"];
        assert_eq!(cells(&duels, &outages, ["Lower median error"]), ["20 to 1 of 21"]);
    }

    /// 1.5 m is more than strapdown needs over EKF2 with a fix every 5 s, and less than it needs with outages.
    #[test]
    fn only_strapdown_needs_a_margin_over_ekf2_and_a_larger_one_with_outages() {
        let better = |medians| {
            let tables = Scene { medians, ..SCENE }.tables();
            let duels = table_after(&tables, &["### Against each rival"]);
            let of = |schedule: Schedule, rival| cells(&duels, &[schedule.name, "tuned", rival], ["Better errors"])[0];
            SCHEDULES.map(|schedule| [of(schedule, "fusion-nav"), of(schedule, "EKF2")].map(str::to_owned))
        };
        assert_eq!(
            better([1.0, 1.1, 2.5, 9.0]),
            [["strapdown", "strapdown"], ["strapdown", "tie"]]
        );
        assert_eq!(better([1.0, 1.1, 3.0, 9.0]), [["strapdown", "strapdown"]; 2]);
        assert_eq!(better([1.0, 0.9, 0.9, 9.0]), [["rival", "rival"]; 2]);
    }

    #[test]
    fn the_page_says_by_how_much_strapdown_has_to_lead_ekf2() {
        says(
            &SCENE.tables(),
            "Against each rival",
            &[
                "its median over the recordings must also be lower than EKF2's by at least 0.2 m (a fix every 5 s) \
                 or 2 m (120 s with fixes, 60 s without)",
                "Otherwise it is a tie. EKF2 needs no such lead",
                "it can explain a small lead of strapdown, but never one of EKF2",
                "fixed before any recording to score was opened for this comparison",
                "can only cost strapdown a win",
            ],
        );
    }

    #[test]
    fn the_verdict_names_the_one_that_beat_the_other() {
        let verdicts = |medians, nis| {
            let tables = Scene { medians, nis, ..SCENE }.tables();
            let duels = table_after(&tables, &["### Against each rival"]);
            ["fusion-nav", "EKF2"].map(|rival| {
                let of_rival = |row: &&Vec<&str>| row[1] == "tuned" && row[2] == rival;
                duels.iter().find(of_rival).unwrap()[5..].join(" | ")
            })
        };
        assert_eq!(
            verdicts([1.0, 2.0, 3.0, 4.0], [1.1, 3.0, 0.2, 1.0]),
            [
                "21 to 1 of 22 | strapdown | 21 to 1 of 22 | strapdown | strapdown beat it",
                "21 to 1 of 22 | strapdown | 21 to 1 of 22 | strapdown | strapdown beat it"
            ]
        );
        assert_eq!(
            verdicts([3.0, 1.0, 2.0, 4.0], [3.0, 1.1, 0.9, 1.0]),
            [
                "1 to 21 of 22 | rival | 1 to 21 of 22 | rival | it beat strapdown",
                "0 to 22 of 22 | rival | 0 to 22 of 22 | rival | it beat strapdown"
            ]
        );
        // Each is better in one of the two.
        assert_eq!(
            verdicts([2.0, 1.0, 3.0, 4.0], [1.1, 3.0, 1.0, 1.0]),
            [
                "1 to 21 of 22 | rival | 21 to 1 of 22 | strapdown | neither beat the other",
                "21 to 1 of 22 | strapdown | 0 to 22 of 22 | rival | neither beat the other"
            ]
        );
    }

    const MARKED: [&str; 3] = ["2023-08-04_21-47-58", "2025-07-04_17-24-46", "2025-11-16_16-08-14"];
    const WITHOUT: &str = "#### Without the recordings on which a prototype was scored";

    /// Gives this contender an error of 1 m and a NIS of 1 on the three marked recordings of `field` and on nine
    /// others, and 50 of each on the rest. It is good on 12 of 22, and without the marked ones on 9 of 19.
    fn good_on_the_marked_and_nine_others(field: &mut Field, contender: usize) {
        let mut others = 0;
        for (drive, outcome) in field.drives.iter().zip(&mut field.outcomes[contender]) {
            let is_good = MARKED.contains(&drive.as_str()) || {
                others += 1;
                others <= 9
            };
            *outcome = if is_good { scored(1.0, 1.0) } else { scored(50.0, 50.0) };
        }
    }

    const FAR_APART: Scene = Scene {
        medians: [1.0, 20.0, 30.0, 40.0],
        nis: [1.0, 2.0, 2.0, 2.0],
        ..SCENE
    };

    #[test]
    fn every_verdict_is_given_again_without_the_marked_recordings() {
        let tables = FAR_APART.tables_after(|field| good_on_the_marked_and_nine_others(field, STRAPDOWN));
        let first = table_after(&tables, &["### Against each rival"]);
        let second = table_after(&tables, &["### Against each rival", WITHOUT]);
        assert_eq!((first[0].clone(), first.len()), (second[0].clone(), second.len()));
        let tuned = ["a fix every 5 s", "tuned", "fusion-nav"];
        let whole = "12 to 10 of 22";
        assert_eq!(
            cells(&first, &tuned, DUEL),
            [
                "1.00",
                "20.0",
                whole,
                "strapdown",
                whole,
                "strapdown",
                "strapdown beat it"
            ]
        );
        let left = "9 to 10 of 19";
        assert_eq!(
            cells(&second, &tuned, DUEL),
            ["50.0", "20.0", left, "rival", left, "rival", "it beat strapdown"]
        );
        let outages = ["120 s with fixes, 60 s without", "documented", "EKF2"];
        let of = |table| cells(table, &outages, ["Lower median error", "Better errors", "Verdict"]);
        assert_eq!(of(&first), ["12 to 9 of 21", "strapdown", "not judged"]);
        assert_eq!(of(&second), ["9 to 9 of 18", "tie", "not judged"]);
    }

    /// Here `EKF2` has the lower median over all of them, and `EKF2+heading` without the marked ones.
    #[test]
    fn the_better_ekf2_is_chosen_afresh_without_the_marked_recordings() {
        let scene = Scene {
            medians: [1.0, 20.0, 30.0, 22.0],
            ..FAR_APART
        };
        let tables = scene.tables_after(|field| good_on_the_marked_and_nine_others(field, 2));
        let first = table_after(&tables, &["### Against each rival"]);
        let second = table_after(&tables, &["### Against each rival", WITHOUT]);
        for (table, ekf2, median) in [(first, "EKF2", "1.00"), (second, "EKF2+heading", "22.0")] {
            for schedule in SCHEDULES {
                assert_eq!(
                    cells(&table, &[schedule.name, "tuned", ekf2], ["Rival, m"]),
                    [median],
                    "{ekf2}"
                );
            }
        }
    }

    #[test]
    fn the_page_names_each_judgement_that_differs_without_the_marked_recordings() {
        let tables = FAR_APART.tables_after(|field| good_on_the_marked_and_nine_others(field, STRAPDOWN));
        let text = text_of(&tables, "Against each rival");
        assert!(
            text.contains("This differs from the table above:") && !text.contains("Nothing in"),
            "{text}"
        );
        let differences: Vec<&str> = text.lines().filter(|line| line.starts_with("- ")).collect();
        let row = |rival, schedule, noise, change| format!("- {rival}, {schedule}, {noise} noise: {change}");
        let (every_5_s, outages) = (SCHEDULES[0].name, SCHEDULES[1].name);
        let to_rival = "\"Better errors\" is \"rival\" here and \"strapdown\" above";
        let to_tie = "\"Better errors\" is \"tie\" here and \"strapdown\" above";
        let beaten = format!(
            "{to_rival}; \"Better NIS\" is \"rival\" here and \"strapdown\" above; \"Verdict\" is \"it beat strapdown\" here \
             and \"strapdown beat it\" above"
        );
        let undecided = format!(
            "{to_tie}; \"Better NIS\" is \"tie\" here and \"strapdown\" above; \"Verdict\" is \"neither beat the other\" \
             here and \"strapdown beat it\" above"
        );
        let expected = [
            row("fusion-nav", every_5_s, "documented", to_rival),
            row("EKF2", every_5_s, "documented", to_rival),
            row("fusion-nav", every_5_s, "tuned", &beaten),
            row("EKF2", every_5_s, "tuned", &beaten),
            row("fusion-nav", outages, "documented", to_tie),
            row("EKF2", outages, "documented", to_tie),
            row("fusion-nav", outages, "tuned", &undecided),
            row("EKF2", outages, "tuned", &undecided),
        ];
        assert_eq!(differences, expected);
    }

    #[test]
    fn the_page_says_that_no_judgement_differs_without_the_marked_recordings() {
        let tables = SCENE.tables();
        let statements = [
            "The table after this one leaves out 3 of the recordings, on which a prototype of strapdown had been scored",
            "a prototype of this version of strapdown was scored at withheld fixes on 3 of these recordings: \
             2023-08-04_21-47-58, 2025-07-04_17-24-46 and 2025-11-16_16-08-14",
            "the noise that became strapdown's default after that is the documented noise of these tables, and the \
             tuned noise was searched around it",
            "15 of 19 (a fix every 5 s) and 14 of 18 (120 s with fixes, 60 s without)",
            "Nothing in \"Better errors\", \"Better NIS\" and \"Verdict\" differs from the table above",
        ];
        says(&tables, "Against each rival", &statements);
        let text = text_of(&tables, "Against each rival");
        assert!(!text.lines().any(|line| line.starts_with("- ")), "{text}");
        let second = table_after(&tables, &["### Against each rival", WITHOUT]);
        assert_eq!(
            cells(
                &second,
                &["a fix every 5 s", "tuned", "fusion-nav"],
                ["Lower median error"]
            ),
            ["18 to 1 of 19"]
        );
    }

    /// None of the recordings to tune on has the mark.
    #[test]
    fn a_rehearsal_has_no_second_table_of_verdicts() {
        let rehearsal = Scene {
            compared_on: Use::Tune,
            ..SCENE
        }
        .tables();
        let text = text_of(&rehearsal, "Against each rival");
        assert!(!text.contains("prototype") && !rehearsal.contains(WITHOUT), "{text}");
    }

    #[test]
    fn a_failure_and_a_recording_that_is_left_out_are_named() {
        let tables = SCENE.tables();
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

    /// Those of strapdown above all: this is its own page.
    #[test]
    fn every_failure_is_named_with_its_reason() {
        let tables = SCENE.tables();
        let (recordings, simulated) = tables.split_once("### Simulated drives").unwrap();
        let failed_on = ["2024-06-20_16-55-50", "2025-03-01_15-04-26"];
        for (schedule, failed_on) in SCHEDULES.into_iter().zip(failed_on) {
            for noise in ["documented", "tuned"] {
                let runs = format!("({}, {noise} noise)", schedule.name);
                let failure = format!("- strapdown failed on {failed_on} {runs}: ");
                line(recordings, &[&failure, "its attitude is lost"]);
                line(simulated, &["- strapdown failed on drive 6 ", &runs, "it gave up"]);
                line(simulated, &["- EKF2 failed on drive 4 ", &runs, "it gave up"]);
            }
        }
    }

    /// The text of the section with this heading, without the tables.
    fn text_of(tables: &str, heading: &str) -> String {
        let (_, section) = tables.split_once(&format!("### {heading}\n")).unwrap();
        let section = section.split("\n### ").next().unwrap();
        section
            .lines()
            .filter(|line| !line.starts_with('|'))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Checks that the section with this heading says each of `statements`.
    fn says(tables: &str, heading: &str, statements: &[&str]) {
        let text = text_of(tables, heading);
        for statement in statements {
            assert!(text.contains(statement), "{statement:?} is not in\n{text}");
        }
    }

    #[test]
    fn the_page_says_from_which_count_on_chance_is_unlikely() {
        let rare = "17 of 22 (a fix every 5 s) and 16 of 21 (120 s with fixes, 60 s without)";
        says(
            &SCENE.tables(),
            "Against each rival",
            &[rare, "sign test", "less than 5 %"],
        );
        let rehearsal = Scene {
            compared_on: Use::Tune,
            ..SCENE
        }
        .tables();
        let rare = "more than 5 of 5 (a fix every 5 s) and more than 4 of 4 (120 s with fixes, 60 s without)";
        says(&rehearsal, "Against each rival", &[rare]);
    }

    /// 4 rows of each of two rivals count errors, and the 2 with tuned noise count the NIS too.
    #[test]
    fn the_page_says_that_one_of_many_counts_can_be_rare_by_chance() {
        let statement = "The 5 % holds for one count. This table has 12, and among so many one can reach it by chance";
        says(&SCENE.tables(), "Against each rival", &[statement]);
    }

    #[test]
    fn the_page_says_what_an_error_is_and_what_a_count_means() {
        let statements = [
            "An error on a recording is the horizontal distance from a fix that the filter was not given",
            "the same receiver as those that it was given, so this is not the distance from the truth",
            "A count of \"6 to 3 of 10\", for example, would say",
            "more than half of all recordings",
        ];
        says(&SCENE.tables(), "Against each rival", &statements);
    }

    #[test]
    fn the_page_says_what_a_failure_is_and_what_it_counts_as() {
        let statements = [
            "\"Failed on\" counts the recordings on which the filter refused to start, stopped with an error, or gave \
            a position that is not a number",
            "A filter that got lost and ran on did not fail: that shows only in its errors",
            "A failure counts as an infinite error in these medians, and is left out of NIS/DOF and \"Not valid\"",
        ];
        says(&SCENE.tables(), "Over all recordings", &statements);
    }

    #[test]
    fn the_page_says_which_largest_error_is_which() {
        let statements = [
            "\"Largest of all\" is the largest error at any withheld fix of any recording",
            "Every other number is the median over the recordings",
            "**a fix every 5 s**, medians over 22 recordings:",
        ];
        says(&SCENE.tables(), "Over all recordings", &statements);
        says(
            &SCENE.tables(),
            "Simulated drives",
            &["**a fix every 5 s**, medians over 20 drives:"],
        );
    }

    #[test]
    fn the_page_says_whom_the_simulated_noise_favours() {
        let noise =
            "0.020 m/s²/√Hz for the accelerometer, against 0.05 for strapdown, 0.035 for EKF2 and 0.35 for fusion-nav";
        says(
            &SCENE.tables(),
            "Simulated drives",
            &[
                "With documented noise, these drives favour strapdown and EKF2",
                noise,
                "rests on an assumption: that in a car it is 5 times what it is at rest",
                "The noise settings are the same as on the recordings",
            ],
        );
    }

    #[test]
    fn the_page_says_what_else_decides_the_simulated_drives() {
        let statements = [
            "The heading that a drive starts with is off by 57 degrees RMS",
            "strapdown, fusion-nav and EKF2+heading take it, so each of them can get lost on a drive",
            "at a latitude of 45 degrees",
            "Nothing makes up for that here, as the tie rule does above",
            "15 or more of the 20 drives by chance in less than 5 % of cases",
            "The route is made up: `benchmarks/src/route.rs` has it",
            "`benchmarks/src/simulation.rs` says where each number of the sensors is from, and which are assumptions",
        ];
        says(&SCENE.tables(), "Simulated drives", &statements);
    }

    #[test]
    fn the_page_says_that_the_noise_was_chosen_by_errors_only() {
        let statement = "Nothing else was looked at, not even the NIS";
        says(&SCENE.tables(), "Noise settings", &[statement]);
    }

    #[test]
    fn the_page_says_what_limits_the_factor_on_the_accuracies() {
        let limits = "fusion-nav and EKF2 take the receiver to be no more accurate than 0.5 m and 0.3 m/s";
        says(
            &SCENE.tables(),
            "Noise settings",
            &[limits, "less for them than for strapdown"],
        );
    }

    /// PX4 documents 0.35, 0.015, 0.003 and 0.001. The tuned settings of the scene are twice that.
    #[test]
    fn ekf2_has_its_settings_in_px4s_own_numbers_too() {
        let tables = SCENE.tables();
        says(
            &tables,
            "Noise settings",
            &["the density divided by the root of that step"],
        );
        let table = table_after(&tables, &["### Noise settings", "In PX4's own numbers"]);
        let headings = ["Documented", "EKF2, tuned", "EKF2+heading, tuned"];
        for (parameter, expected) in [
            ("`EKF2_ACC_NOISE`, m/s²", ["0.35", "0.7", "0.7"]),
            ("`EKF2_GYR_NOISE`, rad/s", ["0.015", "0.03", "0.03"]),
            ("`EKF2_ACC_B_NOISE`, m/s³", ["0.003", "0.006", "0.006"]),
            ("`EKF2_GYR_B_NOISE`, rad/s²", ["0.001", "0.002", "0.002"]),
        ] {
            assert_eq!(cells(&table, &[parameter], headings), expected);
        }
    }

    #[test]
    fn a_setting_has_three_digits_without_zeros_at_the_end() {
        let written = [0.35, 0.124_96, 0.001, 0.000_154_1, 12.0, 0.0].map(three_digits);
        assert_eq!(written, ["0.35", "0.125", "0.001", "0.000154", "12", "0"]);
    }

    /// The split came after strapdown had been run on all of them, and a reader has to know.
    #[test]
    fn the_page_says_what_was_seen_of_the_recordings_before_the_split() {
        let statements = [
            "strapdown's EKF had been run on all 28 recordings that are not empty, with every fix given to it",
            "Its NIS and its distance to each next fix were seen, and the NIS of its UKF, which is not compared here",
            "Four values of the uncertainty of the starting heading were tried on the 28: 0.3, 0.6, 1 and 1.5 rad",
            "1 rad did no better than 0.3",
            "no higher on only 13 of the 28",
            "it is the size of the heading errors measured over the recordings, those to score included",
            "strapdown, fusion-nav and EKF2+heading all get it",
            "The velocity NIS of the six iPhone recordings, five of them to score, was compared for two readings of \
            the phone's attitude",
            "How late the fixes come was measured on the recordings",
            "The offsets of five of them, four to score, come from that",
            "A prototype of this version was scored before the recordings were split, on 2025-03-01_16-46-39, which is \
             tuned on, and on three of those to score: 2023-08-04_21-47-58, 2025-07-04_17-24-46 and \
             2025-11-16_16-08-14",
            "with every fix, with one fix every 5 s, and with 60 s without fixes after each 120 s with them",
            "It was an EKF of the same library with the same 15 states in the same Earth-fixed frame, with its attitude \
             error in other axes and without a gate",
            "with two noise settings: those of v1, and another set",
            "the times of the fixes were also shifted by up to 1 s either way",
            "it was also tried without the velocity of the fixes, and with fixes that came 0.2 s late",
            "The errors and the NIS were seen, those with withheld fixes included",
            "The other set became strapdown's default after that, which is its documented noise here",
            "No error of this version at a withheld fix was computed on the other 19 before the first scored run, on \
             2026-12-22, nor on any of the 22 between the prototype and that run",
            "After it, 2025-08-03_18-15-59 and 2025-09-26_19-03-38 were examined, on which strapdown did worst",
            "So the tables here are from recordings that had been seen",
            "No rival had been run on the 22",
            "The gate of strapdown was chosen on the tuning recordings only",
            "The version of strapdown before this one, v1, was run on 20 of the 22 for the author's papers",
            "with every fix and with one fix a minute, to which errors had been added",
        ];
        says(&SCENE.tables(), "The recordings", &statements);
        line(
            &SCENE.tables(),
            &["| 2025-07-04_17-24-46 | scored, and a prototype before |"],
        );
        // The file that fixes the split says the same.
        let file = include_str!("../recordings.toml").replace("\n#", "");
        let file = file.split_whitespace().collect::<Vec<_>>().join(" ");
        for statement in statements {
            assert!(file.contains(statement), "{statement:?} is not in recordings.toml");
        }
    }

    /// strapdown always calls its solutions valid, so a share of 0 % would be no merit of its own.
    #[test]
    fn strapdown_has_no_share_of_solutions_that_are_not_valid() {
        let tables = SCENE.tables();
        for row in tables.lines().filter(|line| line.starts_with("| strapdown | ")) {
            assert!(!row.contains('%'), "{row}");
        }
        assert!(tables.contains("| 0.500 | 1.500, 12.5 % |"), "{tables}");
    }

    #[test]
    fn nis_is_given_for_tuned_runs_only() {
        let tables = SCENE.tables();
        let overall = &tables[tables.find("Over all recordings").unwrap()..];
        assert!(line(overall, &["| strapdown | tuned |"]).contains("| 0.500 |"));
        assert!(!line(overall, &["| strapdown | documented |"]).contains("0.500"));
        let simulated = &tables[tables.find("Simulated drives").unwrap()..];
        assert!(line(simulated, &["| strapdown | tuned |"]).contains("| 0.500 |"));
        assert!(!line(simulated, &["| strapdown | documented |"]).contains("0.500"));
    }

    #[test]
    fn the_same_results_give_the_same_tables_and_a_rehearsal_says_that_it_is_one() {
        let tables = SCENE.tables();
        assert_eq!(tables, SCENE.tables());
        assert!(!tables.contains("not results"), "{tables}");
        let rehearsal = Scene {
            compared_on: Use::Tune,
            ..SCENE
        }
        .tables();
        assert!(rehearsal.contains("not results"));
        line(&rehearsal, &["| 2023-08-06_14-48-05 | to score, not opened |"]);
    }

    /// A table whose rows differ in their number of cells is not shown as a table.
    #[test]
    fn every_row_of_a_table_has_the_same_number_of_cells() {
        let tables = SCENE.tables();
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
