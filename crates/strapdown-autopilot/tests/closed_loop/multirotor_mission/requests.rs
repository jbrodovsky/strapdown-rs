//! What is asked of the x500 while it takes off and while it lands.

use strapdown_autopilot::Request;

use super::{BOTH, Landing, Moment, SEEDS, Trip, for_seeds, up};

/// How high the take-off goes, in metres.
const HEIGHT: f64 = 8.0;

/// A moment of a flight at which something is asked of the vehicle.
#[derive(Debug, Clone, Copy)]
enum When {
    /// The take-off has come to this height, in metres.
    Rising(f64),
    /// The landing has come down to this height.
    Sinking(f64),
    /// The landing has just touched the ground.
    Touching,
}

/// In the order of a flight.
const MOMENTS: [When; 6] = [
    When::Rising(0.3),
    When::Rising(3.0),
    When::Sinking(4.0),
    When::Sinking(1.0),
    When::Sinking(0.1),
    When::Touching,
];

impl When {
    fn is(self, moment: &Moment) -> bool {
        match self {
            Self::Rising(height) => !moment.is_landing() && moment.place.z > height,
            Self::Sinking(height) => moment.is_landing() && moment.place.z < height,
            Self::Touching => moment.is_landing() && moment.touches,
        }
    }
}

/// It is asked to hold at each moment, and to go on after ten seconds. While it holds, it hovers over the place where it
/// was asked. If that was close to the ground, it goes up to 3 m by what it knows.
#[test]
fn it_holds_and_goes_on_at_any_moment() {
    /// The least height of a hover in metres, if the height that it knows is off by 2 m.
    const LOWEST: f64 = 1.0;

    let fly = |knowledge, seed| {
        let mut trip = Trip::armed(knowledge, seed, &up(HEIGHT));
        for when in MOMENTS {
            trip.go_on_until(2, |moment| when.is(moment));
            let place = trip.last().place;
            trip.request(Request::Hold);
            trip.go_on(3.0);
            let begin = trip.moments.len();
            trip.go_on(7.0);
            for moment in &trip.moments[begin..] {
                let context = format!("{knowledge:?} {seed}, {when:?} at {place:.2?}: {moment:.2?}");
                assert!(moment.place.z > LOWEST, "{context}");
                assert!((moment.place - place).xy().norm() < 3.0, "{context}");
            }
            trip.request(Request::Continue);
            // A landing begins anew, so the ground that it touched before the hold doesn't count.
            trip.forget_touch();
        }
        trip.go_on_to_the_end()
    };
    for knowledge in BOTH {
        let landings = for_seeds(SEEDS, |seed| fly(knowledge, seed));
        for (seed, landing) in (1..).zip(&landings) {
            landing.check(&format!("{knowledge:?} {seed}: {landing:.3?}"));
        }
        Landing::print_worst(&format!("after six holds, {knowledge:?} state"), landings);
    }
}

fn check_that_it_lands_after(request: Request, when: When) {
    for knowledge in BOTH {
        let landings = for_seeds(SEEDS, |seed| {
            let mut trip = Trip::armed(knowledge, seed, &up(HEIGHT));
            trip.go_on_until(2, |moment| when.is(moment));
            trip.request(request);
            trip.go_on_to_the_end()
        });
        for (seed, landing) in (1..).zip(&landings) {
            landing.check(&format!("{request:?}, {when:?}, {knowledge:?} {seed}: {landing:.3?}"));
        }
        Landing::print_worst(&format!("{request:?}, {when:?}, {knowledge:?} state"), landings);
    }
}

#[test]
fn it_lands_out_of_a_take_off() {
    for when in [When::Rising(0.3), When::Rising(3.0)] {
        check_that_it_lands_after(Request::Land, when);
    }
}

/// Before the first waypoint, a return is a landing at the start.
#[test]
fn it_returns_at_any_moment() {
    for when in MOMENTS {
        check_that_it_lands_after(Request::Return, when);
    }
}

#[test]
fn scratch_hold() {
    super::trip::TRACE.with(|t| t.set(true));
    let mut trip = Trip::armed(super::Knowledge::Estimated, 1, &up(HEIGHT));
    for when in MOMENTS.into_iter().take(4) {
        trip.go_on_until(2, |moment| when.is(moment));
        trip.request(Request::Hold);
        trip.go_on(10.0);
        trip.request(Request::Continue);
    }
}
