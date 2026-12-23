//! Landings that don't go as they should: with a bad range finder, with a bounce, in an updraft, and without a position.

use strapdown_autopilot::Request;

use super::{BOTH, Knowledge, Landing, RangeFinder, SEEDS, Trip, for_seeds, up};

/// The weight of the vehicle, in N.
const WEIGHT: f64 = 19.6;

/// Flies each seed with both kinds of knowledge, and checks how it lands.
fn land_every_time(name: &str, fly: impl Fn(Knowledge, u64) -> Landing + Sync) {
    for knowledge in BOTH {
        let landings = for_seeds(SEEDS, |seed| fly(knowledge, seed));
        for (seed, landing) in (1..).zip(&landings) {
            landing.check(&format!("{name}, {knowledge:?} {seed}: {landing:.3?}"));
        }
        Landing::print_worst(&format!("{name}, {knowledge:?} state"), landings);
    }
}

#[test]
fn it_lands_whatever_its_range_finder_says() {
    for range_finder in [
        RangeFinder::Good,
        RangeFinder::None,
        RangeFinder::StopsBelow(5.0),
        RangeFinder::TooMuch(20.0),
        RangeFinder::TooMuch(-3.0),
        RangeFinder::Always(0.2),
        RangeFinder::Always(25.0),
    ] {
        land_every_time(&format!("{range_finder:?}"), |knowledge, seed| {
            let mut trip = Trip::armed(knowledge, seed, &up(10.0));
            trip.range_finder = range_finder;
            trip.go_on_to_the_end()
        });
    }
}

/// Whatever pushes the vehicle up after it has touched the ground, its motors go on until it stands there for good.
///
/// The first push is a hard bounce. The others are gusts that carry all of its weight, and more.
#[test]
fn it_goes_on_when_it_leaves_the_ground_again() {
    for (lift, seconds, least_height) in [(60.0, 0.1, 0.2), (20.0, 1.0, 0.3), (25.0, 1.0, 1.0)] {
        land_every_time(&format!("{lift} N for {seconds} s"), |knowledge, seed| {
            let mut trip = Trip::armed(knowledge, seed, &up(5.0));
            trip.go_on_until(2, |moment| moment.is_landing() && moment.touches);
            let touched = trip.moments.len();
            trip.push_up(lift, seconds);
            trip.forget_touch();
            assert!(
                trip.last().armed.is_some(),
                "{lift} N, {knowledge:?} {seed}: the motors stopped"
            );
            let landing = trip.go_on_to_the_end();
            let highest = trip.moments[touched..]
                .iter()
                .map(|moment| moment.place.z)
                .fold(0.0, f64::max);
            assert!(
                highest > least_height,
                "{lift} N, {knowledge:?} {seed}: it only rose to {highest} m"
            );
            landing
        });
    }
}

/// Something carries half of its weight for three seconds, close to the ground. That is no ground.
///
/// When that ends, half of its weight is missing at once, less than two metres above the ground. In the first moment
/// its thrust makes up for that only with a speed that is 0.2 s * 0.5 g = 1 m/s too high, and it takes 2 s to learn the
/// rest. So it may come down faster here than the design allows after a normal flight.
#[test]
fn an_updraft_is_no_ground() {
    /// In m/s: the 0.5 of the landing, and that 1 m/s.
    const FASTEST: f64 = 1.5;

    for knowledge in BOTH {
        let landings = for_seeds(SEEDS, |seed| {
            let mut trip = Trip::armed(knowledge, seed, &up(5.0));
            trip.go_on_until(2, |moment| moment.is_landing() && moment.place.z < 2.0);
            trip.push_up(0.5 * WEIGHT, 3.0);
            assert!(trip.last().armed.is_some(), "{knowledge:?} {seed}: the motors stopped");
            trip.go_on_to_the_end()
        });
        for (seed, landing) in (1..).zip(&landings) {
            landing.check_down_slower_than(FASTEST, &format!("{knowledge:?} {seed}: {landing:.3?}"));
        }
        Landing::print_worst(&format!("held up, {knowledge:?} state"), landings);
    }
}

/// GNSS fails in a hover, and 20 s later the vehicle comes down where it is. It drifts with the wind and slides over the
/// grass, but it doesn't turn over.
#[test]
fn it_comes_down_level_without_a_position() {
    /// The most that it may lean on the way, in degrees.
    const LEVEL: f64 = 10.0;
    /// How fast it may drift, in m/s: the wind of 6.25 m/s, and a gust of three standard deviations of 2.46 m/s.
    const DRIFT: f64 = 13.6;

    for knowledge in BOTH {
        let landings = for_seeds(SEEDS, |seed| {
            let mut trip = Trip::armed_to_descend(knowledge, seed, &up(20.0));
            trip.go_on_until(2, |moment| moment.known_height > 15.0);
            trip.request(Request::Hold);
            trip.gnss_fails = true;
            trip.go_on(20.0);
            trip.request(Request::Land);
            // Until then, it leaned against the wind.
            trip.go_on(1.0);
            let level_from = trip.moments.len();
            let landing = trip.go_on_to_the_end();
            let descent = trip.moments[level_from..].iter().take_while(|moment| !moment.touches);
            let most = descent.map(|moment| moment.tilt).fold(0.0, f64::max);
            assert!(most < LEVEL, "{knowledge:?} {seed}: it leaned by {most} degrees");
            landing
        });
        for (seed, landing) in (1..).zip(&landings) {
            let context = format!("{knowledge:?} {seed}: {landing:.3?}");
            assert!(landing.drift < DRIFT, "{context}");
            landing.check_down(&context);
        }
        let drift = landings.iter().map(|landing| landing.drift).fold(0.0, f64::max);
        println!("descend, {knowledge:?} state: it drifted with at most {drift:.1} m/s");
        Landing::print_worst(&format!("descend, {knowledge:?} state"), landings);
    }
}
