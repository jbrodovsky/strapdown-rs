//! What the x500 does by itself when something goes wrong.

use strapdown_autopilot::{Failsafe, Fences, Geofence, MissionItem, Mode, Place, Request};

use super::{Knowledge, Moment, SEEDS, Trip, for_seeds, up, waypoint};
use crate::flight::SAMPLES_PER_SECOND;
use crate::sensing::{meters, seconds};

/// Where the first of two lines ends, in metres to the north and up. The second goes to the east from there.
const CORNER: f64 = 100.0;
const HEIGHT: f64 = 40.0;

/// Around a corner, and back.
fn around_a_corner() -> [MissionItem; 5] {
    [
        MissionItem::TakeOff { height: meters(HEIGHT) },
        waypoint(CORNER, 0.0, HEIGHT),
        waypoint(CORNER, CORNER, HEIGHT),
        MissionItem::Return,
        MissionItem::Land,
    ]
}

fn estimated(seed: u64, items: &[MissionItem]) -> Trip {
    Trip::armed(Knowledge::Estimated, seed, items)
}

/// Whether it is on its way to this item of the mission.
fn is_at(moment: &Moment, item: usize) -> bool {
    moment.is_in(Mode::Mission) && moment.armed.is_some_and(|doing| doing.item == item)
}

/// The hardest moment for a gap is just after a corner, because the motors have just begun to turn the vehicle.
#[test]
fn it_flies_through_130_ms_without_imu_data() {
    let landings = for_seeds(SEEDS, |seed| {
        let mut trip = estimated(seed, &around_a_corner());
        trip.go_on_until(2, |moment| is_at(moment, 3));
        trip.go_on(0.012);
        trip.imu_fails = true;
        trip.go_on(0.13);
        trip.imu_fails = false;
        (trip.go_on_to_the_end(), trip.moments)
    });
    for (seed, (landing, moments)) in (1..).zip(landings) {
        let context = format!("{seed}: {landing:.2?}");
        assert!(moments.iter().all(|moment| moment.failsafe.is_none()), "{context}");
        landing.check(&context);
    }
}

#[test]
fn without_imu_data_its_motors_go_off() {
    for_seeds(SEEDS, |seed| {
        let mut trip = estimated(seed, &around_a_corner());
        trip.go_on_until(2, |moment| is_at(moment, 3));
        trip.imu_fails = true;
        let begin = trip.moments.len();
        trip.go_on_until(1, |moment| moment.armed.is_none());
        let steps = trip.moments.len().saturating_sub(begin);
        // At 250 per second.
        assert!((35..=37).contains(&steps), "{seed}: {steps}");
    });
}

/// 30 s without GNSS, as in the design's demo.
#[test]
fn it_flies_through_30_s_without_gnss() {
    let flights = for_seeds(SEEDS, |seed| {
        let mut trip = estimated(seed, &around_a_corner());
        trip.go_on_until(2, |moment| is_at(moment, 2));
        trip.gnss_fails = true;
        let begin = trip.moments.len();
        trip.go_on(30.0);
        let outage = begin..trip.moments.len();
        trip.gnss_fails = false;
        let landing = trip.go_on_to_the_end();
        let most = trip.moments[outage].iter().map(|moment| moment.off_by_sigmas);
        (landing, most.fold(0.0, f64::max), trip.moments)
    });
    for (seed, (landing, off_by_sigmas, moments)) in (1..).zip(flights) {
        let context = format!("{seed}: {off_by_sigmas:.1} sigmas, {landing:.2?}");
        assert!(moments.iter().all(|moment| moment.failsafe.is_none()), "{context}");
        assert!(off_by_sigmas < 3.0, "{context}");
        landing.check(&context);
    }
}

/// A vehicle that has hovered at [`HEIGHT`] without GNSS until it began to come down.
fn lost(seed: u64) -> Trip {
    let mut trip = estimated(seed, &up(HEIGHT));
    trip.go_on_until(2, |moment| moment.place.z > HEIGHT - 2.0);
    trip.request(Request::Hold);
    trip.gnss_fails = true;
    let begin = trip.moments.len();
    trip.go_on_until(3, |moment| moment.failsafe.is_some());
    let last = trip.last();
    let after = trip.moments.len().saturating_sub(begin) / SAMPLES_PER_SECOND;
    assert!(after > 30, "{seed}: {after} s");
    assert!(
        matches!(last.failsafe, Some(Failsafe::NavigationLost(_))),
        "{seed}: {last:?}"
    );
    assert!(last.is_in(Mode::Descend), "{seed}: {last:?}");
    trip
}

#[test]
fn when_its_position_is_lost_it_comes_down_level() {
    let flights = for_seeds(SEEDS, |seed| {
        let mut trip = lost(seed);
        let begin = trip.moments.len();
        let landing = trip.go_on_to_the_end();
        let descent = trip.moments[begin..].iter().skip(2 * SAMPLES_PER_SECOND);
        let tilt = descent.take_while(|moment| !moment.touches).map(|moment| moment.tilt);
        (landing, tilt.fold(0.0, f64::max))
    });
    for (seed, (landing, tilt)) in (1..).zip(flights) {
        let context = format!("{seed}: {tilt:.1} degrees, {landing:.2?}");
        assert!(tilt < 10.0, "{context}");
        landing.check_down(&context);
    }
}

/// It climbs again, goes on with its hover where that was, and lands at home later.
#[test]
fn when_gnss_comes_back_in_a_descent_it_goes_on() {
    let flights = for_seeds(SEEDS, |seed| {
        let mut trip = lost(seed);
        trip.go_on_until(2, |moment| moment.place.z < HEIGHT / 2.0);
        trip.gnss_fails = false;
        trip.go_on_until(1, |moment| moment.is_in(Mode::Hold));
        assert_eq!(trip.last().failsafe, None, "{seed}");
        // It was above the start when it was asked to hold.
        let hovers = |moment: &Moment| moment.place.xy().norm() < 3.0 && (moment.place.z - HEIGHT).abs() < 5.0;
        trip.go_on_until(4, hovers);
        assert!(trip.last().is_in(Mode::Hold), "{seed}");
        trip.forget_touch();
        trip.request(Request::Return);
        trip.go_on_to_the_end()
    });
    for (seed, landing) in (1..).zip(flights) {
        landing.check(&format!("{seed}: {landing:.2?}"));
    }
}

/// A line that leads across a fence keeps it from arming. So here the wind drives it over the fence: that is only 30 cm
/// from where it hovers.
#[test]
fn a_gust_takes_it_over_a_fence_and_it_turns_back() {
    let items = [
        MissionItem::TakeOff { height: meters(HEIGHT) },
        waypoint(CORNER, 0.0, HEIGHT),
        MissionItem::Loiter {
            duration: seconds(120.0),
            radius: meters(120.0),
        },
        MissionItem::Return,
        MissionItem::Land,
    ];
    let border = CORNER + 0.3;
    let corners = [[border, -50.0], [border, 50.0], [150.0, 50.0], [150.0, -50.0]].map(|[north, east]| Place {
        north: meters(north),
        east: meters(east),
    });
    let fences = Fences::new(&[Geofence::keep_out(&corners).unwrap()]).unwrap();
    let flights = for_seeds(SEEDS, |seed| {
        let mut trip = Trip::disarmed(Knowledge::Estimated, seed, &items)
            .with_fences(&fences)
            .arm();
        trip.go_on_until(4, |moment| moment.failsafe.is_some());
        let turned = trip.last();
        (turned, trip.go_on_to_the_end())
    });
    for (seed, (turned, landing)) in (1..).zip(flights) {
        assert_eq!(turned.failsafe, Some(Failsafe::OutsideFence { fence: 1 }), "{seed}");
        assert!(turned.is_in(Mode::Return), "{seed}: {turned:?}");
        landing.check(&format!("{seed}: {landing:.2?}"));
    }
}
