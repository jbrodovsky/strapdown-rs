//! How a mission went: how close the vehicle stayed to each part of it, and how it came down.

use std::fmt;

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, Length, Time, Velocity};
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{Ltp, Micros, Position, TangentPlane, Vec3};
use strapdown_autopilot::{Armed, ControlFault, Failsafe, Leg, LegDistance, Manoeuvre, Mode, PathPoint, Stage};
use strapdown_physics::Touchdown;

use super::summary::{Size, SizeTotal};
use super::world::Outage;
use crate::log::FlightTruth;
use crate::table::table;

/// A vehicle has reached a line as soon as it is closer to it than this, in metres, and moves along it.
const BESIDE: f64 = 5.0;
/// The largest angle between its way over the ground and a line that it moves along, in degrees.
const ALONG: f64 = 5.0;

/// How a mission went. All of it is by the truth, not by what the estimator believed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MissionSummary {
    /// Everything that the vehicle did, one after the other.
    pub stages: Vec<StageSummary>,
    /// How it came down, if it did.
    pub touchdown: Option<TouchdownSummary>,
    /// Whenever it did something else than its mission because of a problem: when that began, and why.
    pub failsafes: Vec<(Micros, Failsafe)>,
}

/// One part of a mission.
///
/// **The distances leave out the time without GNSS,** because there the vehicle can't know better. They are from the
/// place where it believes that it started, as its whole mission is. So an error of the start counts as one of the
/// landing only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageSummary {
    /// What the vehicle did, and for which item.
    pub stage: Stage,
    /// When it was over.
    pub end: Micros,
    /// The distance over the ground from the line, from the circle or, for a multirotor that hovers, from the place. **The
    /// way onto it doesn't count.** That ends when the vehicle is within 5 m of a line and 5 degrees of its
    /// course for the first time, and for the first time after an outage. For a loiter, it ends as long before the end as the loiter should take. `None` if
    /// nothing counts.
    pub distance: Option<Size<Length>>,
    /// The distance from the height of the line or the place.
    pub height: Option<Size<Length>>,
}

/// The first contact with the ground in a landing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TouchdownSummary {
    /// When that was.
    pub time: Micros,
    /// How far behind the place of the landing it was, seen along the way that the vehicle moved. The place is measured
    /// from where the vehicle truly started. `None` if it came down wherever it was.
    pub along: Option<Length>,
    /// How far to the right of the place.
    pub across: Option<Length>,
    /// How fast the vehicle came down.
    pub sink_rate: Velocity,
    /// How far it was rolled to the right.
    pub bank: Angle,
}

#[derive(Clone, Debug)]
struct StageTotal {
    stage: Stage,
    end: Micros,
    /// Whether the vehicle has reached its line, and hasn't been without GNSS since.
    is_on_the_line: bool,
    /// Those that count for a line, and all of a loiter. With the time of each.
    distances: Vec<(Micros, LegDistance)>,
}

/// Adds up everything that a [`MissionSummary`] says, step by step.
#[derive(Debug)]
pub(super) struct MissionTotal {
    /// Touches the Earth at the true start.
    true_plane: TangentPlane,
    /// Whether the vehicle circles round a place to stay there.
    circles: bool,
    outage: Option<Outage>,
    stages: Vec<StageTotal>,
    touchdown: Option<TouchdownSummary>,
    failsafes: Vec<(Micros, Failsafe)>,
    failsafe: Option<Failsafe>,
}

impl MissionTotal {
    pub(super) const fn new(true_plane: TangentPlane, circles: bool, outage: Option<Outage>) -> Self {
        Self {
            true_plane,
            circles,
            outage,
            stages: Vec::new(),
            touchdown: None,
            failsafes: Vec::new(),
            failsafe: None,
        }
    }

    /// How many parts there have been.
    pub(super) const fn count(&self) -> usize {
        self.stages.len()
    }

    /// Adds what is true after a step, when the vehicle is at `height` above the ellipsoid. The mission is on `plane`.
    pub(super) fn add(
        &mut self,
        plane: &TangentPlane,
        armed: &Armed,
        truth: &FlightTruth,
        height: Length,
    ) -> Result<(), ControlFault> {
        let time = truth.time;
        if armed.failsafe != self.failsafe {
            self.failsafe = armed.failsafe;
            self.failsafes.extend(armed.failsafe.map(|failsafe| (time, failsafe)));
        }
        if self.stages.last().is_none_or(|last| last.stage != armed.stage) {
            self.stages.push(StageTotal {
                stage: armed.stage,
                end: time,
                is_on_the_line: false,
                distances: Vec::new(),
            });
        }
        let place = plane.to_local(&truth.state.position);
        let distance = self.distance(&armed.stage.manoeuvre, &place, height)?;
        let is_blind = self.outage.is_some_and(|outage| outage.contains(time));
        if let Some(last) = self.stages.last_mut() {
            last.end = time;
            if is_blind {
                last.is_on_the_line = false;
            } else if let Some(distance) = distance {
                let velocity = plane.axes().inverse() * truth.state.velocity;
                last.add(time, distance, &velocity.si().xy());
            }
        }
        Ok(())
    }

    /// How far a vehicle at `place` and `height` is from what it should be close to in this `manoeuvre`.
    fn distance(
        &self,
        manoeuvre: &Manoeuvre,
        place: &Vec3<Ltp, Position>,
        height: Length,
    ) -> Result<Option<LegDistance>, ControlFault> {
        Ok(match *manoeuvre {
            Manoeuvre::Line { from, to } => Some(Leg::Line { from, to }.distance(place, height)?),
            Manoeuvre::Loiter { center, radius, .. } => {
                let radius = if self.circles { radius } else { Some(Length::default()) };
                let from_center = (place.get::<length::meter>().xy() - on_the_ground(&center)).norm();
                radius.map(|radius| LegDistance {
                    cross_track: Length::new::<length::meter>(from_center) - radius,
                    above: height - center.height,
                })
            }
            _ => None,
        })
    }

    /// Notes how the vehicle came down. It should have been at `place`, if it could choose.
    pub(super) fn touch(&mut self, touchdown: &Touchdown, place: Option<PathPoint>) {
        // Only the first contact counts, and not the hops after it.
        if self.touchdown.is_some() {
            return;
        }
        let state = &touchdown.state;
        let to_plane = self.true_plane.axes().inverse();
        let velocity = (to_plane * state.velocity).get::<velocity::meter_per_second>();
        let ahead = velocity.xy().try_normalize(1e-6).unwrap_or_else(Vector2::x);
        let here = self.true_plane.to_local(&state.position).get::<length::meter>().xy();
        let off = place.map(|place| here - on_the_ground(&place));
        let meters = |number| Length::new::<length::meter>(number);
        self.touchdown = Some(TouchdownSummary {
            time: touchdown.time,
            along: off.map(|off| meters(ahead.dot(&off))),
            across: off.map(|off| meters(ahead.perp(&off))),
            sink_rate: Velocity::new::<velocity::meter_per_second>(velocity.z),
            bank: (to_plane * state.attitude).roll_pitch_heading().roll,
        });
    }

    pub(super) fn summary(&self) -> MissionSummary {
        MissionSummary {
            stages: self.stages.iter().map(StageTotal::summary).collect(),
            touchdown: self.touchdown,
            failsafes: self.failsafes.clone(),
        }
    }
}

impl StageTotal {
    /// Adds a distance of a vehicle that moves with this `velocity`, if it isn't on the way onto a line.
    fn add(&mut self, time: Micros, distance: LegDistance, velocity: &Vector2<f64>) {
        if let Manoeuvre::Line { from, to } = self.stage.manoeuvre {
            let is_close = distance.cross_track.abs() < Length::new::<length::meter>(BESIDE);
            let line = on_the_ground(&to) - on_the_ground(&from);
            let angle = libm::atan2(line.perp(velocity), line.dot(velocity));
            self.is_on_the_line |= is_close && angle.abs() < ALONG.to_radians();
            if !self.is_on_the_line {
                return;
            }
        }
        self.distances.push((time, distance));
    }

    /// From when on the distances count. The way onto the circle of a loiter doesn't.
    fn counts_from(&self) -> Time {
        match self.stage.manoeuvre {
            Manoeuvre::Loiter {
                duration: Some(duration),
                ..
            } => self.end.as_time() - duration,
            _ => Time::default(),
        }
    }

    fn summary(&self) -> StageSummary {
        let counted = self.counts_from();
        let (mut distance, mut height) = (SizeTotal::default(), SizeTotal::default());
        for (_, from) in self.distances.iter().filter(|(time, _)| time.as_time() >= counted) {
            distance.add(from.cross_track.get::<length::meter>());
            height.add(from.above.get::<length::meter>());
        }
        let meters = |number| Length::new::<length::meter>(number);
        StageSummary {
            stage: self.stage,
            end: self.end,
            distance: distance.any_size(meters),
            height: height.any_size(meters),
        }
    }
}

/// A point as seen from above: north and east, in metres.
fn on_the_ground(point: &PathPoint) -> Vector2<f64> {
    Vector2::new(point.north.get::<length::meter>(), point.east.get::<length::meter>())
}

impl fmt::Display for MissionSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.stages_table())?;
        if let Some(touchdown) = &self.touchdown {
            write!(f, "\n{touchdown}")?;
        }
        for (time, failsafe) in &self.failsafes {
            write!(f, "\nA failsafe at {:.1} s: {failsafe}", time.as_seconds())?;
        }
        Ok(())
    }
}

impl MissionSummary {
    fn stages_table(&self) -> String {
        let meters = |size: Option<Size<Length>>, number: fn(&Size<Length>) -> Length| {
            size.map_or_else(
                || "-".to_owned(),
                |size| format!("{:.2}", number(&size).get::<length::meter>()),
            )
        };
        let rows: Vec<_> = self
            .stages
            .iter()
            .map(|summary| {
                [
                    summary.stage.item.to_string(),
                    what_it_does(&summary.stage).to_owned(),
                    format!("{:.1}", summary.end.as_seconds()),
                    meters(summary.distance, |size| size.rms),
                    meters(summary.distance, |size| size.largest),
                    meters(summary.height, |size| size.rms),
                    meters(summary.height, |size| size.largest),
                ]
            })
            .collect();
        let headings = [
            "item",
            "part",
            "until (s)",
            "off the way, RMS (m)",
            "largest (m)",
            "off its height, RMS (m)",
            "largest (m)",
        ];
        table(headings, &rows)
    }
}

/// A few words for the table.
const fn what_it_does(stage: &Stage) -> &'static str {
    match (stage.mode, stage.manoeuvre) {
        (_, Manoeuvre::Wait) => "waits",
        (_, Manoeuvre::TakeOff { .. }) => "takes off",
        (Mode::Return, Manoeuvre::Line { .. }) => "flies back",
        (_, Manoeuvre::Line { .. }) => "flies there",
        (Mode::Hold, _) => "holds",
        (_, Manoeuvre::Loiter { .. }) => "loiters",
        (_, Manoeuvre::Climb { .. }) => "climbs",
        (_, Manoeuvre::Land { .. }) => "lands",
        (_, Manoeuvre::Descend) => "comes down",
    }
}

impl fmt::Display for TouchdownSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let meters = |distance: Length| distance.get::<length::meter>();
        write!(f, "It touched the ground at {:.1} s", self.time.as_seconds())?;
        if let (Some(along), Some(across)) = (self.along, self.across) {
            let distance = libm::hypot(meters(along), meters(across));
            write!(
                f,
                ", {distance:.1} m from its place ({:.1} m along its way and {:.1} m across)",
                meters(along).abs(),
                meters(across).abs()
            )?;
        }
        write!(
            f,
            ", at {:.2} m/s down and with a bank of {:.0} degrees.",
            self.sink_rate.get::<velocity::meter_per_second>(),
            self.bank.get::<angle::degree>().abs()
        )
    }
}

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::UnitQuaternion;
    use strapdown::uom::si::time;
    use strapdown::{Micros, Rot};
    use strapdown_autopilot::{Doubts, Status};

    use super::super::made_up::{moment, plane};
    use super::*;

    fn point(north: f64, east: f64) -> PathPoint {
        let meters = |number| Length::new::<length::meter>(number);
        PathPoint {
            north: meters(north),
            east: meters(east),
            height: meters(250.0),
        }
    }

    /// The numbers that a flight over so many seconds gives, one place for each: north, east and above in metres. It
    /// moves with this velocity to the north and to the east.
    fn fly(total: &mut MissionTotal, begin: u64, stage: Stage, places: &[([f64; 3], [f64; 2])]) {
        for (([north, east, above], [to_north, to_east]), seconds) in places.iter().zip(begin..) {
            let mut truth = moment(seconds).truth;
            truth.state.position = plane().to_ecef(&Vec3::north_east_down::<length::meter>(*north, *east, 0.0));
            let velocity = Vec3::north_east_down::<velocity::meter_per_second>(*to_north, *to_east, 0.0);
            truth.state.velocity = plane().axes() * velocity;
            let armed = Armed {
                stage,
                held: None,
                failsafe: None,
                is_on_the_ground: false,
                is_committed: false,
                state: None,
                doubts: Doubts::default(),
                refused_leg: None,
                autopilot: Status::default(),
            };
            let height = Length::new::<length::meter>(250.0 + above);
            total.add(&plane(), &armed, &truth, height).unwrap();
        }
    }

    fn assert_size(size: Option<Size<Length>>, rms: f64, largest: f64) {
        let size = size.unwrap();
        let off = [(size.rms, rms), (size.largest, largest)].map(|(is, should)| (is.value - should).abs());
        assert!(off[0] < 1e-3 && off[1] < 1e-3, "{size:?}, and not {rms} and {largest}");
    }

    const LINE: Stage = Stage {
        mode: Mode::Mission,
        item: 2,
        manoeuvre: Manoeuvre::Descend,
    };

    /// The aircraft comes from the side, crosses the line to the north steeply, and then follows it. In between it has no
    /// GNSS, and has to find back.
    #[test]
    fn the_way_onto_a_line_does_not_count() {
        let outage = Outage {
            begin: Micros(4_000_000),
            end: Micros(6_000_000),
        };
        let mut total = MissionTotal::new(plane(), true, Some(outage));
        let stage = Stage {
            manoeuvre: Manoeuvre::Line {
                from: point(0.0, 0.0),
                to: point(1000.0, 0.0),
            },
            ..LINE
        };
        let along = [25.0, 0.0];
        let places = [
            ([0.0, -40.0, 9.0], [15.0, 20.0]),
            ([15.0, 1.0, 9.0], [15.0, 20.0]),
            ([30.0, 3.0, 1.0], along),
            ([60.0, -4.0, -1.0], along),
            ([90.0, 90.0, 9.0], along),
            ([120.0, 90.0, 9.0], along),
            ([150.0, 90.0, 9.0], along),
            ([180.0, 0.0, 0.0], along),
        ];
        fly(&mut total, 0, stage, &places);
        let summary = total.summary();
        let [line] = &summary.stages[..] else {
            panic!("{summary}");
        };
        assert_eq!(line.end, Micros(7_000_000));
        // The roots of (9 + 16 + 0) / 3 and of (1 + 1 + 0) / 3.
        assert_size(line.distance, 2.887, 4.0);
        assert_size(line.height, 0.816, 1.0);
    }

    /// The aircraft is on its circle for the last 2 s only.
    #[test]
    fn only_the_time_of_a_loiter_counts() {
        let stage = Stage {
            manoeuvre: Manoeuvre::Loiter {
                center: point(0.0, 0.0),
                radius: Some(Length::new::<length::meter>(200.0)),
                duration: Some(Time::new::<time::second>(2.0)),
            },
            ..LINE
        };
        let still = [0.0, 0.0];
        let places = [
            ([0.0, 0.0, 0.0], still),
            ([0.0, 230.0, 0.0], still),
            ([0.0, 203.0, 0.0], still),
            ([196.0, 0.0, 0.0], still),
            ([0.0, -200.0, 0.0], still),
        ];
        let mut circle = MissionTotal::new(plane(), true, None);
        fly(&mut circle, 0, stage, &places);
        assert_size(circle.summary().stages[0].distance, 2.887, 4.0);
        // A multirotor stays in the middle.
        let mut hover = MissionTotal::new(plane(), false, None);
        fly(&mut hover, 0, stage, &places[..1]);
        assert_size(hover.summary().stages[0].distance, 0.0, 0.0);
    }

    /// The aircraft lands to the east of its place, too far to the right of it.
    #[test]
    fn a_touchdown_is_seen_along_the_way() {
        let mut total = MissionTotal::new(plane(), true, None);
        let mut state = moment(0).truth.state;
        let axes = plane().axes();
        state.position = plane().to_ecef(&Vec3::north_east_down::<length::meter>(90.0, 30.0, 0.0));
        state.velocity = axes * Vec3::north_east_down::<velocity::meter_per_second>(0.0, 20.0, 0.75);
        let bank = UnitQuaternion::from_scaled_axis(strapdown::nalgebra::Vector3::x() * 4.0_f64.to_radians());
        state.attitude = axes * Rot::from_raw(bank);
        let touchdown = Touchdown {
            time: Micros(9_000_000),
            state,
        };
        total.touch(&touchdown, Some(point(100.0, 10.0)));
        // The second contact is a hop.
        total.touch(&touchdown, None);
        let summary = total.summary().touchdown.unwrap();
        assert_eq!(
            summary.to_string(),
            "It touched the ground at 9.0 s, 22.4 m from its place (20.0 m along its way and 10.0 m across), at 0.75 m/s \
             down and with a bank of 4 degrees."
        );
        assert!(summary.along.unwrap().value > 0.0 && summary.across.unwrap().value > 0.0);
    }
}
