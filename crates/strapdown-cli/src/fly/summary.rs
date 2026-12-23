//! How a flight went: how close the vehicle stayed to its legs, and how well the estimator knew where it was.

use std::fmt;

use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Angle, Length, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{Geodetic, MeasurementKind, MeasurementReport, Micros, NavError, Outcome};
use strapdown_autopilot::{ControlFault, Failure, LegDistance, Status};

use super::recorder::Moment;
use crate::table::table;

/// How a flight went that came to the end of its last leg.
///
/// Its `Display` is what `strapdown fly` prints.
#[derive(Clone, Debug, PartialEq)]
pub struct FlightSummary {
    /// How long the flight took.
    pub duration: Micros,
    /// How close the vehicle was to each leg, in the order of the legs.
    pub legs: Vec<LegSummary>,
    /// How far the estimated position was from the true one.
    pub position_error: NavigationError<Length>,
    /// How far the estimated velocity was from the true one.
    pub velocity_error: NavigationError<Velocity>,
    /// How far the estimated attitude was turned from the true one.
    pub attitude_error: NavigationError<Angle>,
    /// What became of the measurements, for each kind that there was.
    pub measurements: Vec<MeasurementSummary>,
    /// The parts of the autopilot that failed, if any.
    pub failures: Vec<PartFailure>,
}

/// How large something was over a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Size<Q> {
    /// The root of the mean square.
    pub rms: Q,
    /// The largest value, without its sign.
    pub largest: Q,
}

/// How close the vehicle was to a leg. This is the true distance, not the one that the estimator believed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegSummary {
    /// When the leg ended.
    pub end: Micros,
    /// The distance from the leg over the ground.
    pub distance: Size<Length>,
    /// The distance from the height of the leg.
    pub height: Size<Length>,
}

/// How far an estimate was from the truth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavigationError<Q> {
    /// The length of the error in all three directions together.
    pub size: Size<Q>,
    /// The RMS of the error in each direction, in standard deviations that the estimator stated. It is about 1 if the
    /// estimator knows how wrong it is, and larger if it is too sure of itself.
    pub standard_deviations: f64,
}

/// What became of the measurements of one kind. A [`Summary`](crate::replay::Summary) of a replay has the same counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeasurementSummary {
    /// The kind.
    pub kind: MeasurementKind,
    /// How many were fused, not counting the forced ones.
    pub accepted: usize,
    /// How many were fused although they looked wrong.
    pub forced: usize,
    /// How many a gate kept out.
    pub rejected: usize,
    /// How many were not fused for another reason, such as that the estimator doesn't use the sensor.
    pub unused: usize,
}

/// A part of the autopilot that failed during the flight. The flight went on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartFailure {
    /// The part.
    pub part: &'static str,
    /// When it failed first.
    pub first: Micros,
    /// How often it failed after it had worked.
    pub times: usize,
    /// Why it failed last.
    pub fault: ControlFault,
}

/// Adds up numbers for a [`Size`].
#[derive(Clone, Copy, Debug, Default)]
struct SizeTotal {
    count: f64,
    squares: f64,
    largest: f64,
}

impl SizeTotal {
    fn add(&mut self, number: f64) {
        self.count += 1.0;
        self.squares += number * number;
        self.largest = self.largest.max(number.abs());
    }

    fn rms(&self) -> f64 {
        (self.squares / self.count).sqrt()
    }

    /// The size of numbers that `unit` gives their unit.
    fn size<Q>(&self, unit: impl Fn(f64) -> Q) -> Size<Q> {
        Size {
            rms: unit(self.rms()),
            largest: unit(self.largest),
        }
    }
}

/// Adds up the distances of one leg.
#[derive(Clone, Copy, Debug, Default)]
struct LegTotal {
    end: Micros,
    distance: SizeTotal,
    height: SizeTotal,
}

/// Adds up the errors of one estimate.
#[derive(Clone, Copy, Debug, Default)]
struct ErrorTotal {
    size: SizeTotal,
    /// The errors in standard deviations.
    normalized: SizeTotal,
}

impl ErrorTotal {
    /// Adds an `error` that the estimator took to have this `covariance`, both in SI units.
    fn add(&mut self, error: &Vector3<f64>, covariance: &Matrix3<f64>) {
        self.size.add(error.norm());
        // The square of a normalised error averages 1 for each of the three directions.
        let normalized = covariance
            .try_inverse()
            .map_or(f64::NAN, |inverse| (error.dot(&(inverse * error)) / 3.0).sqrt());
        self.normalized.add(normalized);
    }

    fn summary<Q>(&self, unit: impl Fn(f64) -> Q) -> NavigationError<Q> {
        NavigationError {
            size: self.size.size(unit),
            standard_deviations: self.normalized.rms(),
        }
    }
}

/// Adds up everything that a [`FlightSummary`] says, step by step.
#[derive(Clone, Debug, Default)]
pub(super) struct FlightTotal {
    legs: Vec<LegTotal>,
    position: ErrorTotal,
    velocity: ErrorTotal,
    attitude: ErrorTotal,
    measurements: Vec<MeasurementSummary>,
    failures: Vec<PartFailure>,
    /// Since when each part has failed that failed in the last step.
    failing: [Option<Micros>; 7],
}

impl FlightTotal {
    /// Adds what is true at `moment`, when the vehicle is so far from its leg.
    pub(super) fn add_moment(&mut self, moment: &Moment, from_leg: &LegDistance) -> Result<(), NavError> {
        self.legs.resize(moment.leg, LegTotal::default());
        if let Some(leg) = self.legs.last_mut() {
            leg.end = moment.truth.time;
            leg.distance.add(from_leg.cross_track.get::<length::meter>());
            leg.height.add(from_leg.above.get::<length::meter>());
        }

        let (truth, solution) = (&moment.truth.state, &moment.solution);
        let to_ned = Geodetic::from_ecef(&truth.position)?.ned_to_ecef().inverse();
        let position = to_ned * (solution.position - truth.position);
        let velocity = to_ned * (solution.velocity - truth.velocity);
        let turned = solution.attitude.raw() * truth.attitude.raw().inverse();
        let attitude = to_ned.raw() * turned.scaled_axis();
        self.position.add(position.si(), solution.position_covariance.si());
        self.velocity.add(velocity.si(), solution.velocity_covariance.si());
        self.attitude.add(&attitude, solution.attitude_covariance.si());
        Ok(())
    }

    /// Counts the measurement that `report` is about.
    pub(super) fn add_report(&mut self, report: &MeasurementReport) {
        let known = self.measurements.iter().any(|summary| summary.kind == report.kind);
        if !known {
            self.measurements.push(MeasurementSummary {
                kind: report.kind,
                accepted: 0,
                forced: 0,
                rejected: 0,
                unused: 0,
            });
        }
        let of_this_kind = self
            .measurements
            .iter_mut()
            .filter(|summary| summary.kind == report.kind);
        for summary in of_this_kind {
            let count = match report.outcome {
                Outcome::Accepted => &mut summary.accepted,
                Outcome::Forced => &mut summary.forced,
                Outcome::Rejected => &mut summary.rejected,
                Outcome::Unused => &mut summary.unused,
            };
            *count = count.saturating_add(1);
        }
    }

    /// Notes which parts have failed, by the `status` after a step.
    pub(super) fn add_status(&mut self, status: &Status) {
        let parts = [
            ("estimator", status.event),
            ("state", status.state),
            ("path law", status.path),
            ("command", status.command),
            ("attitude controller", status.attitude),
            ("allocation", status.allocation),
            ("airspeed", status.airspeed),
        ];
        for ((part, failure), failing) in parts.into_iter().zip(&mut self.failing) {
            let since = failure.map(|failure| failure.since);
            let is_new = *failing != since;
            *failing = since;
            if let Some(Failure { since, fault }) = failure {
                note_failure(&mut self.failures, part, since, is_new, fault);
            }
        }
    }

    pub(super) fn summary(&self) -> FlightSummary {
        let meters = |number| Length::new::<length::meter>(number);
        let legs = self.legs.iter().map(|leg| LegSummary {
            end: leg.end,
            distance: leg.distance.size(meters),
            height: leg.height.size(meters),
        });
        FlightSummary {
            duration: self.legs.last().map_or(Micros(0), |leg| leg.end),
            legs: legs.collect(),
            position_error: self.position.summary(meters),
            velocity_error: self.velocity.summary(Velocity::new::<velocity::meter_per_second>),
            attitude_error: self.attitude.summary(Angle::new::<angle::radian>),
            measurements: self.measurements.clone(),
            failures: self.failures.clone(),
        }
    }
}

/// Adds a failure of `part` to `failures`: a new one, or one that goes on with this `fault`.
fn note_failure(failures: &mut Vec<PartFailure>, part: &'static str, since: Micros, is_new: bool, fault: ControlFault) {
    if let Some(failure) = failures.iter_mut().find(|failure| failure.part == part) {
        failure.fault = fault;
        failure.times = failure.times.saturating_add(usize::from(is_new));
    } else {
        failures.push(PartFailure {
            part,
            first: since,
            times: 1,
            fault,
        });
    }
}

impl fmt::Display for FlightSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "The flight took {:.1} s.\n", self.duration.as_seconds())?;
        writeln!(f, "{}", self.legs_table())?;
        writeln!(f, "{}", self.errors_table())?;
        write!(f, "{}", self.measurements_table())?;
        for failure in &self.failures {
            let PartFailure {
                part,
                first,
                times,
                fault,
            } = failure;
            let first = first.as_seconds();
            if *times == 1 {
                write!(f, "\nThe {part} failed at {first:.3} s: {fault}")?;
            } else {
                write!(
                    f,
                    "\nThe {part} failed {times} times, first at {first:.3} s and last with: {fault}"
                )?;
            }
        }
        if self.failures.is_empty() {
            write!(f, "\nNo part of the autopilot failed.")?;
        }
        Ok(())
    }
}

impl FlightSummary {
    fn legs_table(&self) -> String {
        let meters = |distance: Length| format!("{:.2}", distance.get::<length::meter>());
        let rows: Vec<_> = self
            .legs
            .iter()
            .zip(1_usize..)
            .map(|(leg, number)| {
                [
                    number.to_string(),
                    format!("{:.1}", leg.end.as_seconds()),
                    meters(leg.distance.rms),
                    meters(leg.distance.largest),
                    meters(leg.height.rms),
                    meters(leg.height.largest),
                ]
            })
            .collect();
        let headings = [
            "leg",
            "until (s)",
            "off the leg, RMS (m)",
            "largest (m)",
            "off its height, RMS (m)",
            "largest (m)",
        ];
        table(headings, &rows)
    }

    fn errors_table(&self) -> String {
        fn row<Q: Copy>(name: &str, error: &NavigationError<Q>, number: impl Fn(Q) -> f64) -> [String; 4] {
            [
                name.to_owned(),
                format!("{:.3}", number(error.size.rms)),
                format!("{:.3}", number(error.size.largest)),
                format!("{:.2}", error.standard_deviations),
            ]
        }
        let rows = [
            row("position (m)", &self.position_error, |error| {
                error.get::<length::meter>()
            }),
            row("velocity (m/s)", &self.velocity_error, |error| {
                error.get::<velocity::meter_per_second>()
            }),
            row("attitude (degrees)", &self.attitude_error, |error| {
                error.get::<angle::degree>()
            }),
        ];
        let headings = ["navigation error", "RMS", "largest", "RMS in standard deviations"];
        table(headings, &rows)
    }

    fn measurements_table(&self) -> String {
        let rows: Vec<_> = self
            .measurements
            .iter()
            .map(|summary| {
                [
                    kind_name(summary.kind).to_owned(),
                    summary.accepted.to_string(),
                    summary.forced.to_string(),
                    summary.rejected.to_string(),
                    summary.unused.to_string(),
                ]
            })
            .collect();
        table(["measurements", "accepted", "forced", "rejected", "unused"], &rows)
    }
}

const fn kind_name(kind: MeasurementKind) -> &'static str {
    match kind {
        MeasurementKind::GnssPosition => "GNSS position",
        MeasurementKind::GnssVelocity => "GNSS velocity",
        MeasurementKind::BaroHeight => "barometer",
        MeasurementKind::MagHeading => "magnetometer",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The status of a step in which the path law has failed since `since`, in seconds, or hasn't failed.
    fn status(since: Option<u64>, reason: &'static str) -> Status {
        Status {
            path: since.map(|seconds| Failure {
                since: Micros(seconds.saturating_mul(1_000_000)),
                fault: ControlFault::Path(reason),
            }),
            ..Status::default()
        }
    }

    /// A failure that lasts for several steps counts once.
    #[test]
    fn a_failed_part_is_named_with_its_first_time_and_how_often_it_failed() {
        let mut total = FlightTotal::default();
        total.add_status(&status(None, ""));
        assert!(
            total
                .summary()
                .to_string()
                .ends_with("No part of the autopilot failed.")
        );

        for _ in 0..3 {
            total.add_status(&status(Some(2), "too far"));
        }
        let summary = total.summary().to_string();
        assert!(
            summary.ends_with("The path law failed at 2.000 s: path: too far"),
            "{summary}"
        );

        total.add_status(&status(None, ""));
        total.add_status(&status(Some(5), "too close"));
        let summary = total.summary();
        let [failure] = &summary.failures[..] else {
            panic!("{summary}");
        };
        assert_eq!(
            (failure.part, failure.first, failure.times),
            ("path law", Micros(2_000_000), 2)
        );
        let summary = summary.to_string();
        assert!(
            summary.ends_with("The path law failed 2 times, first at 2.000 s and last with: path: too close"),
            "{summary}"
        );
    }
}
