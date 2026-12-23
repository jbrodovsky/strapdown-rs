//! What the Aerosonde does by itself when something goes wrong.

use strapdown::uom::si::f64::Pressure;
use strapdown::uom::si::pressure;
use strapdown::{SensorEvent, SensorSample};
use strapdown_autopilot::{Failsafe, Fences, Geofence, MissionItem, Mode, Place};

use crate::flight::for_seeds;
use crate::sensing::{meters, moderate_gusts, seconds};
use crate::sortie::{End, Flight, Moment, Sortie};

const SEEDS: u64 = 12;

/// It has been launched and is on its mission at this time in each flight, in seconds.
const UNDER_WAY: f64 = 60.0;

/// Round the start for 150 s.
fn circles() -> Vec<MissionItem> {
    vec![
        MissionItem::TakeOff { height: meters(100.0) },
        MissionItem::Loiter {
            duration: seconds(150.0),
            radius: meters(200.0),
        },
        MissionItem::Land,
    ]
}

/// To 250 m, about as steeply as the motor can.
fn climb() -> Vec<MissionItem> {
    vec![
        MissionItem::TakeOff { height: meters(60.0) },
        MissionItem::Waypoint {
            north: meters(1500.0),
            east: meters(0.0),
            height: meters(250.0),
        },
        MissionItem::Return,
        MissionItem::Land,
    ]
}

/// In moderate gusts, with the wind from the left of the launch.
fn sortie(mission: Vec<MissionItem>, seed: u64) -> Sortie {
    Sortie::new(mission, moderate_gusts([0.0, 6.25], 25.0, seed), seed)
}

/// Flies `mission` once for each seed, with sensors that are changed by `disturbance`.
fn fly(mission: fn() -> Vec<MissionItem>, disturbance: fn(&mut Vec<SensorEvent>, &Moment)) -> Vec<Flight> {
    for_seeds(SEEDS, |seed| {
        let sortie = Sortie {
            disturbance,
            ..sortie(mission(), seed)
        };
        sortie.fly_on_the_estimate()
    })
}

fn drop_gnss(events: &mut Vec<SensorEvent>) {
    events.retain(|event| !matches!(event.sample, SensorSample::Gnss(_)));
}

fn drop_imu(events: &mut Vec<SensorEvent>) {
    events.retain(|event| !matches!(event.sample, SensorSample::Imu(_)));
}

/// The modes that were flown, one after the other, and the first failsafe.
fn story(flight: &Flight) -> (Vec<Mode>, Option<Failsafe>) {
    let mut modes: Vec<_> = flight.moments.iter().map(|moment| moment.stage.mode).collect();
    modes.dedup();
    (modes, flight.moments.iter().find_map(|moment| moment.failsafe))
}

/// It touched the ground with level wings. It may do that a bit harder than in a landing.
fn check_touchdown(flight: &Flight, context: &str) {
    assert_eq!(flight.end, End::Down, "{context}");
    let contact = flight.contact.unwrap();
    assert!(
        contact.sink_rate < 2.5 && contact.bank.abs() < 10.0,
        "{context}: {contact:.2?}"
    );
}

/// It is back at its start, within the limits of a landing without an airspeed sensor.
fn check_landing(flight: &Flight, context: &str) {
    check_touchdown(flight, context);
    let contact = flight.contact.unwrap();
    assert!(
        contact.along.abs() < 100.0 && contact.across.abs() < 10.0,
        "{context}: {contact:.2?}"
    );
}

const WHOLE_FLIGHT: [Mode; 3] = [Mode::TakeOff, Mode::Mission, Mode::Land];

/// In a turn, all the time.
#[test]
fn it_flies_through_130_ms_without_imu_data() {
    let flights = fly(circles, |events, now| {
        if (UNDER_WAY..UNDER_WAY + 0.128).contains(&now.time) {
            drop_imu(events);
        }
    });
    for (seed, flight) in (1..).zip(&flights) {
        assert_eq!(story(flight), (WHOLE_FLIGHT.to_vec(), None), "{seed}");
        check_landing(flight, &format!("{seed}"));
    }
}

#[test]
fn without_imu_data_its_motor_goes_off() {
    let flights = fly(circles, |events, now| {
        if now.time >= UNDER_WAY {
            drop_imu(events);
        }
    });
    for (seed, flight) in (1..).zip(&flights) {
        assert_eq!(flight.end, End::Failed, "{seed}");
        let flown = flight.moments.last().unwrap().time - UNDER_WAY;
        assert!((flown - 0.14).abs() < 0.01, "{seed}: {flown} s");
    }
}

#[test]
fn it_flies_through_30_s_without_gnss() {
    let flights = fly(circles, |events, now| {
        if (UNDER_WAY..UNDER_WAY + 30.0).contains(&now.time) {
            drop_gnss(events);
        }
    });
    for (seed, flight) in (1..).zip(&flights) {
        assert_eq!(story(flight), (WHOLE_FLIGHT.to_vec(), None), "{seed}");
        let outage = flight
            .moments
            .iter()
            .filter(|moment| moment.time > UNDER_WAY && moment.time < UNDER_WAY + 30.0);
        let off_by_sigmas = outage.map(|moment| moment.off_by_sigmas).fold(0.0, f64::max);
        assert!(off_by_sigmas < 3.0, "{seed}: {off_by_sigmas}");
        check_landing(flight, &format!("{seed}"));
    }
}

/// It glides with its motor off, and still flares above the ground.
#[test]
fn when_its_position_is_lost_it_comes_down_level() {
    let flights = fly(circles, |events, now| {
        if now.time >= UNDER_WAY {
            drop_gnss(events);
        }
    });
    for (seed, flight) in (1..).zip(&flights) {
        let context = format!("{seed}: {:.2?}", flight.contact);
        let (modes, failsafe) = story(flight);
        assert_eq!(modes, [Mode::TakeOff, Mode::Mission, Mode::Descend], "{context}");
        assert!(
            matches!(failsafe, Some(Failsafe::NavigationLost(_))),
            "{context}: {failsafe:?}"
        );
        let descent = flight
            .moments
            .iter()
            .filter(|moment| moment.stage.mode == Mode::Descend);
        // It gets a new command every fifth step.
        let throttles = descent.clone().skip(6).map(|moment| moment.actuators.throttle);
        let most = throttles.fold(0.0, f64::max);
        assert!(most < 1e-6, "{context}: {most}");
        let glide = descent
            .filter(|moment| moment.height > 10.0)
            .map(|moment| moment.airspeed);
        let slowest = glide.fold(f64::INFINITY, f64::min);
        assert!(slowest > 17.5, "{context}: {slowest} m/s");
        check_touchdown(flight, &context);
    }
}

#[test]
fn when_gnss_comes_back_in_a_descent_it_goes_on() {
    let flights = fly(circles, |events, now| {
        // The position is lost after 60 to 70 s.
        let is_low = now.stage.mode == Mode::Descend && now.height < 70.0;
        if (UNDER_WAY..UNDER_WAY + 80.0).contains(&now.time) && !is_low {
            drop_gnss(events);
        }
    });
    for (seed, flight) in (1..).zip(&flights) {
        let modes = [Mode::TakeOff, Mode::Mission, Mode::Descend, Mode::Mission, Mode::Land];
        assert_eq!(story(flight).0, modes, "{seed}");
        check_landing(flight, &format!("{seed}"));
    }
}

/// The aircraft is faster than it thinks, so it has no power left to climb. It falls behind its leg until it doesn't
/// believe the sensor any more.
#[test]
fn an_airspeed_sensor_that_sticks_in_a_climb_is_found_out() {
    let flights = fly(climb, |events, now| {
        if now.stage.mode == Mode::Mission {
            for event in events {
                if let SensorSample::Airspeed(airspeed) = &mut event.sample {
                    // About 22 m/s.
                    airspeed.dynamic_pressure = Pressure::new::<pressure::pascal>(300.0);
                }
            }
        }
    });
    for (seed, flight) in (1..).zip(&flights) {
        let modes = [Mode::TakeOff, Mode::Mission, Mode::Return, Mode::Land];
        assert_eq!(story(flight), (modes.to_vec(), None), "{seed}");
        check_landing(flight, &format!("{seed}"));
    }
}

/// It gets slower than its stall speed at first, because it counts on its motor.
#[test]
fn without_a_motor_it_glides_to_the_ground() {
    let flights = for_seeds(SEEDS, |seed| {
        let sortie = Sortie {
            motor_fails_at: 45.0,
            ..sortie(climb(), seed)
        };
        sortie.fly_on_the_estimate()
    });
    for (seed, flight) in (1..).zip(&flights) {
        let context = format!("{seed}: {:.2?}", flight.contact);
        let expected = vec![Mode::TakeOff, Mode::Mission, Mode::Descend];
        assert_eq!(story(flight), (expected, Some(Failsafe::LosesHeight)), "{context}");
        let noticed = flight.moments.iter().find(|moment| moment.failsafe.is_some()).unwrap();
        assert!(noticed.time < 85.0, "{context}: {noticed:.1?}");
        check_touchdown(flight, &context);
    }
}

/// Arming checks only the lines of a mission, and not its circles. There is no line to fly back here, so the return
/// begins with the landing.
#[test]
fn a_circle_takes_it_over_a_fence_and_it_turns_back() {
    let corners = [[100.0, 100.0], [100.0, 400.0], [-100.0, 400.0], [-100.0, 100.0]].map(|[north, east]| Place {
        north: meters(north),
        east: meters(east),
    });
    let fences = Fences::new(&[Geofence::keep_out(&corners).unwrap()]).unwrap();
    let flights = for_seeds(SEEDS, |seed| {
        let sortie = Sortie {
            fences,
            ..sortie(circles(), seed)
        };
        sortie.fly_on_the_estimate()
    });
    for (seed, flight) in (1..).zip(&flights) {
        let (modes, failsafe) = story(flight);
        assert_eq!(modes, WHOLE_FLIGHT, "{seed}");
        assert_eq!(failsafe, Some(Failsafe::OutsideFence { fence: 1 }), "{seed}");
        check_landing(flight, &format!("{seed}"));
    }
}
