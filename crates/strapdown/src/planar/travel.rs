//! How the vehicle has moved in the last while, so that a reading or a fix which comes late can still be used.

use nalgebra::{Rotation2, Vector2, Vector3};

use super::state::{PlanarState, way_along_arc};
use crate::Micros;

/// How late a reading or a fix may be.
pub(super) const LATEST: Micros = Micros(500_000);
/// The time from one remembered moment to the next.
const INTERVAL: Micros = Micros(20_000);
/// One more than [`LATEST`] needs, and one for the moment before that.
const LENGTH: usize = 27;

/// How far the vehicle had come at one moment. This is dead reckoning: unlike the estimated position, it doesn't jump
/// when a fix corrects that.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Moment {
    time: Micros,
    position: Vector2<f64>,
    heading: f64,
    /// How much the [rates](PlanarState::rates) had changed, without what late readings and fixes corrected.
    rates: Vector3<f64>,
}

/// What lies between an earlier moment and the present.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Since {
    /// Where the vehicle was then, along the axes that it has now: forward and right.
    pub(super) place: Vector2<f64>,
    /// How far it has turned since.
    pub(super) turn: f64,
    /// How much its [rates](PlanarState::rates) have changed since.
    pub(super) rates: Vector3<f64>,
}

/// The way of the last [`LATEST`].
#[derive(Clone, Debug)]
pub(super) struct Travel {
    moments: [Option<Moment>; LENGTH],
    /// Where the next moment goes, in the place of the oldest.
    next: usize,
    newest: Moment,
}

impl Travel {
    pub(super) fn new(time: Micros) -> Self {
        let mut travel = Self {
            moments: [None; LENGTH],
            next: 0,
            newest: Moment {
                time,
                position: Vector2::zeros(),
                heading: 0.0,
                rates: Vector3::zeros(),
            },
        };
        travel.keep();
        travel
    }

    fn keep(&mut self) {
        if let Some(place) = self.moments.get_mut(self.next) {
            *place = Some(self.newest);
        }
        self.next = self.next.saturating_add(1) % LENGTH;
    }

    /// Goes on to `time`, at which the vehicle has got from `before` to `after`.
    pub(super) fn go_on(&mut self, time: Micros, before: &PlanarState, after: &PlanarState) {
        self.keep_if_due();
        let along = before.to_plane().inverse() * (after.position() - before.position());
        self.newest = Moment {
            time,
            position: self.newest.position + Rotation2::new(self.newest.heading) * along,
            heading: self.newest.heading + after.heading - before.heading,
            rates: self.newest.rates + after.rates() - before.rates(),
        };
    }

    /// A sensor has just shown that the rates had changed by this much more until the newest moment.
    pub(super) fn show_change(&mut self, rates: Vector3<f64>) {
        self.newest.rates += rates;
    }

    /// Keeps the newest moment, of which nothing more will be shown, unless the last one that was kept is too close.
    fn keep_if_due(&mut self) {
        let kept = self.moments.iter().flatten().map(|moment| moment.time).max();
        let age = kept.and_then(|kept| self.newest.time.since(kept));
        if age.is_none_or(|age| age >= INTERVAL) {
            self.keep();
        }
    }

    /// What lies between `time` and the present, or `None` if that is too long ago or in the future.
    pub(super) fn since(&self, time: Micros) -> Option<Since> {
        let late_by = self.newest.time.since(time)?;
        if late_by > LATEST {
            return None;
        }
        let kept = || self.moments.iter().flatten();
        let before = kept()
            .filter(|moment| moment.time <= time)
            .max_by_key(|moment| moment.time)?;
        let after = kept()
            .filter(|moment| moment.time > time)
            .min_by_key(|moment| moment.time)
            .unwrap_or(&self.newest);
        let then = before.towards(after, time);
        Some(Since {
            place: Rotation2::new(-self.newest.heading) * (then.position - self.newest.position),
            turn: self.newest.heading - then.heading,
            rates: self.newest.rates - then.rates,
        })
    }
}

impl Moment {
    /// The moment at `time` on the arc from this one to a later one.
    fn towards(&self, later: &Self, time: Micros) -> Self {
        let whole = later.time.since(self.time).unwrap_or_default().as_seconds();
        let part = time.since(self.time).unwrap_or_default().as_seconds();
        if whole <= 0.0 {
            return *self;
        }
        let share = part / whole;
        let turn = later.heading - self.heading;
        let axes = Rotation2::new(self.heading);
        let chord = axes.inverse() * (later.position - self.position);
        // The way along the whole arc, whose chord is known, for the way along a part of it.
        let shrink = way_along_arc(Vector2::x(), turn).norm();
        let arc = Rotation2::new(-turn / 2.0) * chord / shrink.max(0.1);
        Self {
            time,
            position: self.position + axes * way_along_arc(arc * share, turn * share),
            heading: self.heading + turn * share,
            rates: self.rates.lerp(&later.rates, share),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LATEST, Travel};
    use crate::Micros;
    use crate::planar::state::PlanarState;
    use nalgebra::{Vector2, Vector3};

    const STEP: u64 = 4_000;
    /// 500 steps.
    const NOW: u64 = 2_000_000;

    /// On a circle, from `start` on, at 1 m/s and 2 rad/s, for this many steps of 4 ms.
    fn circling(steps: usize) -> (Travel, impl Fn(u64) -> PlanarState) {
        let start = PlanarState {
            north: 5.0,
            heading: 0.3,
            forward: 1.0,
            turn_rate: 2.0,
            ..PlanarState::default()
        };
        let at = move |micros: u64| start.after(Micros(micros).as_seconds(), 1.0);
        let mut travel = Travel::new(Micros(0));
        for end in (STEP..).step_by(4_000).take(steps) {
            travel.go_on(Micros(end), &at(end.saturating_sub(STEP)), &at(end));
        }
        (travel, at)
    }

    #[test]
    fn it_knows_where_the_vehicle_was_on_a_circle() {
        let (travel, at) = circling(500);
        let now = at(NOW);
        for late in [0, 1_000, 4_000, 33_333, 250_000, LATEST.0] {
            let then = at(NOW - late);
            let since = travel.since(Micros(NOW - late)).unwrap();
            let place = now.position() + now.to_plane() * since.place;
            assert!((place - then.position()).norm() < 1e-6, "{late}: {place:?}");
            assert!((since.turn - (now.heading - then.heading)).abs() < 1e-9);
        }
    }

    /// The turn rate grows by 1 rad/s in each second, which a sensor shows after every step.
    #[test]
    fn it_knows_how_the_rates_have_changed() {
        let mut travel = Travel::new(Micros(0));
        let state = PlanarState::default();
        for end in (STEP..=NOW).step_by(4_000) {
            travel.go_on(Micros(end), &state, &state);
            travel.show_change(Vector3::new(0.0, 0.0, Micros(STEP).as_seconds()));
        }
        for late in [0, 1_000, 4_000, 33_333, 250_000, LATEST.0] {
            let gained = travel.since(Micros(NOW - late)).unwrap().rates;
            assert!(
                (gained.z - Micros(late).as_seconds()).abs() < 1e-9,
                "{late}: {gained:?}"
            );
        }
    }

    #[test]
    fn it_forgets_what_is_too_old_and_refuses_the_future() {
        let (travel, _) = circling(500);
        assert_eq!(travel.since(Micros(NOW - LATEST.0 - 1)), None);
        assert_eq!(travel.since(Micros(NOW + 1)), None);
        // Nor does it know what was before the start.
        assert_eq!(Travel::new(Micros(100)).since(Micros(99)), None);
        assert_eq!(
            Travel::new(Micros(100)).since(Micros(100)).unwrap().place,
            Vector2::zeros()
        );
    }
}
