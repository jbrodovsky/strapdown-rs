//! What a vehicle can just fly is flown well, and what it can't is refused.

use strapdown::uom::si::f64::{Length, Velocity};
use strapdown::uom::si::{length, velocity};
use strapdown_autopilot::{FixedWing, Multirotor, aerosonde, x500};
use strapdown_cli::config::{FlightConfig, LegConfig, OrbitDirection, VehicleKind, WindConfig};
use strapdown_cli::fly::{self, FlightError, FlightSummary};

use crate::common::{folder, one_line};

/// How long a leg takes. The vehicle starts in level flight, so the corner at the beginning of a climb counts too.
const SECONDS: f64 = 40.0;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// A flight in still air along one line to the north for [`SECONDS`], at `speed` and with this climb rate, both in m/s.
/// It starts at a height in metres, and is there already as fast as the leg asks for.
fn line(vehicle: VehicleKind, start_height: f64, speed: f64, climb_rate: f64) -> FlightConfig {
    let name = format!("limits_{vehicle:?}_{start_height}_{speed:.3}_{climb_rate:.3}");
    let mut config = one_line(vehicle, SECONDS, &folder(&name));
    config.source.start.height_m = start_height;
    config.source.start.speed_m_s = Some(speed);
    config.leg = vec![LegConfig::Line {
        north_m: SECONDS * speed,
        east_m: 0.0,
        height_m: start_height + SECONDS * climb_rate,
        speed_m_s: speed,
    }];
    config
}

/// Checks that the vehicle came to its end on the leg, as the design asks: within 3 m of it and 2 m of its height, RMS.
fn assert_on_its_legs(summary: &FlightSummary) {
    for leg in &summary.legs {
        assert!(leg.distance.rms < meters(3.0), "{summary}");
        assert!(leg.height.rms < meters(2.0), "{summary}");
    }
    assert!(summary.failures.is_empty(), "{summary}");
}

/// Checks that nothing flies as `config` says, because of the first leg's `key`.
fn assert_refused(config: &FlightConfig, key: &str) {
    match fly::run(config).unwrap_err() {
        FlightError::Setting { section, problem } => {
            assert_eq!(section, "`[[leg]]` number 1", "{problem}");
            assert!(problem.starts_with(key), "{problem}");
        }
        other => panic!("{other}"),
    }
}

/// The steepest climb and descent at `speed` from `start_height`, less and more by 2 %.
fn check_climbs(vehicle: VehicleKind, start_height: f64, speed: f64, up: Velocity, down: Velocity) {
    for climb_rate in [up, -down] {
        let climb_rate = climb_rate.get::<velocity::meter_per_second>();
        let possible = line(vehicle, start_height, speed, 0.98 * climb_rate);
        assert_on_its_legs(&fly::run(&possible).unwrap());
        let too_steep = line(vehicle, start_height, speed, 1.02 * climb_rate);
        assert_refused(&too_steep, "height_m: ");
    }
}

#[test]
fn a_multirotor_flies_the_steepest_climb_that_is_not_refused() {
    let control = Multirotor::new(&x500::properties(), &x500::response()).unwrap();
    // At 1 m/s, the leg is as steep as it may be.
    for speed in [1.0, 2.0, 5.0, 12.0] {
        let most = control.max_climb_rate(Velocity::new::<velocity::meter_per_second>(speed));
        check_climbs(VehicleKind::Multirotor, 250.0, speed, most, most);
    }
}

#[test]
fn an_aircraft_flies_the_steepest_climb_that_is_not_refused() {
    let control = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
    for (height, speed) in [(250.0, 23.0), (250.0, 25.0), (250.0, 28.0), (3000.0, 27.0)] {
        // What counts is the highest point of the leg. The climb goes up to it, and the descent starts there.
        let airspeed = Velocity::new::<velocity::meter_per_second>(speed);
        let up = |height| control.max_climb_rate(airspeed, meters(height)).unwrap();
        let top = height + SECONDS * up(height).get::<velocity::meter_per_second>();
        let down = control.max_descent_rate(airspeed, meters(height)).unwrap();
        check_climbs(VehicleKind::FixedWing, height, speed, up(top), down);
    }
}

#[test]
fn a_vehicle_flies_as_fast_and_as_slowly_as_is_not_refused() {
    let control = Multirotor::new(&x500::properties(), &x500::response()).unwrap();
    let fastest = control.max_airspeed().get::<velocity::meter_per_second>();
    assert_on_its_legs(&fly::run(&line(VehicleKind::Multirotor, 250.0, 0.99 * fastest, 0.0)).unwrap());

    let control = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
    for height in [250.0, 4000.0] {
        let slowest = control.min_airspeed(meters(height)).unwrap();
        let fastest = control.max_airspeed(meters(height)).unwrap();
        for speed in [1.01 * slowest, 0.99 * fastest] {
            let speed = speed.get::<velocity::meter_per_second>();
            let summary = fly::run(&line(VehicleKind::FixedWing, height, speed, 0.0)).unwrap();
            assert_on_its_legs(&summary);
        }
    }
}

/// Against a wind of 20 m/s, the aircraft makes about 5 m/s over the ground. So 1 km takes it about 200 s and not 40.
/// If the flight didn't count the wind, it would have only 110 s for it, which is twice 40 and 30 more, and would end
/// badly.
#[test]
fn a_flight_against_the_wind_may_take_its_time() {
    let mut config = one_line(VehicleKind::FixedWing, 40.0, &folder("against_the_wind"));
    config.source.wind = WindConfig::Steady {
        to_north_m_s: -20.0,
        to_east_m_s: 0.0,
    };
    let summary = fly::run(&config).unwrap();
    assert!(summary.duration.as_seconds() > 110.0, "{summary}");
    assert_on_its_legs(&summary);
}

/// The orbit is 480 m away, which takes 96 s at 5 m/s, and then one turn takes 25 s. If the flight didn't count the
/// way, it would have only 80 s for both, which is twice 25 and 30 more, and would end badly.
#[test]
fn a_flight_to_an_orbit_far_away_may_take_its_time() {
    let mut config = one_line(VehicleKind::Multirotor, 1.0, &folder("orbit_far_away"));
    config.leg = vec![LegConfig::Orbit {
        north_m: 500.0,
        east_m: 0.0,
        height_m: 250.0,
        speed_m_s: 5.0,
        radius_m: 20.0,
        direction: OrbitDirection::Right,
        turns: 1.0,
    }];
    let summary = fly::run(&config).unwrap();
    assert!(summary.duration.as_seconds() > 100.0, "{summary}");
    assert!(summary.failures.is_empty(), "{summary}");
}

/// The legs of [`orbit`], at `speed_m_s`.
fn orbit_and_line(center: [f64; 2], radius_m: f64, turns: f64, climb: f64, speed_m_s: f64) -> Vec<LegConfig> {
    let [north_m, east_m] = center;
    let height_m = 250.0 + climb;
    vec![
        LegConfig::Orbit {
            north_m,
            east_m,
            height_m,
            speed_m_s,
            radius_m,
            direction: OrbitDirection::Right,
            turns,
        },
        LegConfig::Line {
            north_m: north_m + 1500.0,
            east_m: 0.0,
            height_m,
            speed_m_s,
        },
    ]
}

/// A flight of the aircraft at 25 m/s from a height of 250 m, in a steady wind to the north in m/s. It has an orbit to
/// the right, whose `center` is given in metres to the north and to the east, at a height that is `climb` metres
/// higher. After it comes a level line.
fn orbit(name: &str, wind: f64, center: [f64; 2], radius_m: f64, turns: f64, climb: f64) -> FlightConfig {
    let mut config = one_line(VehicleKind::FixedWing, SECONDS, &folder(name));
    config.source.wind = WindConfig::Steady {
        to_north_m_s: wind,
        to_east_m_s: 0.0,
    };
    config.leg = orbit_and_line(center, radius_m, turns, climb, 25.0);
    config
}

/// A turn of 200 m radius takes 50 s in still air, and about 60 s in a wind of 12 m/s. But only for a part of it the
/// wind is against the vehicle, and it climbs no better in wind.
#[test]
fn an_orbit_in_wind_climbs_no_steeper_than_in_still_air() {
    // The start is on the circle.
    let one_turn = |wind, climb| orbit("one_turn", wind, [0.0, 200.0], 200.0, 1.0, climb);
    for wind in [0.0, 12.0] {
        assert_refused(&one_turn(wind, 400.0), "height_m: ");
        assert_refused(&one_turn(wind, -600.0), "height_m: ");
        // 4.4 m/s, and the aircraft can do 4.9 m/s.
        let summary = fly::run(&one_turn(wind, 220.0)).unwrap();
        // It is at the new height at the end of the orbit.
        assert!(summary.legs[1].height.rms < meters(2.0), "{summary}");
    }
}

/// The way of 1 km to the orbit takes 40 s in still air, and 27 s with a wind of 12 m/s from behind.
#[test]
fn the_way_to_an_orbit_may_be_with_the_wind() {
    let far = |wind| orbit("far_orbit", wind, [1400.0, 0.0], 400.0, 0.05, 190.0);
    let summary = fly::run(&far(0.0)).unwrap();
    assert!(summary.legs[1].height.rms < meters(2.0), "{summary}");
    assert_refused(&far(12.0), "height_m: ");
}

/// In a wind of 22 m/s, a turn at 25 m/s takes more than three times as long as the 100 s in still air. If the flight
/// didn't count the wind, it would have only 230 s for the orbit, and would end badly.
#[test]
fn an_orbit_in_wind_may_take_its_time() {
    let mut config = orbit("orbit_in_strong_wind", 22.0, [0.0, 400.0], 400.0, 1.0, 0.0);
    config.leg.truncate(1);
    let summary = fly::run(&config).unwrap();
    assert!(summary.duration.as_seconds() > 232.0, "{summary}");
}

/// Three turns take 377 s. On an orbit, a multirotor goes to the new height at its approach speed, 3 m/s.
#[test]
fn a_multirotor_climbs_on_an_orbit_no_faster_than_it_approaches() {
    let climbs = |climb| {
        let mut config = one_line(VehicleKind::Multirotor, SECONDS, &folder("multirotor_orbit"));
        config.leg = orbit_and_line([0.0, 200.0], 200.0, 3.0, climb, 10.0);
        config
    };
    assert_refused(&climbs(1240.0), "height_m: ");
    let summary = fly::run(&climbs(1100.0)).unwrap();
    assert!(summary.legs[1].height.rms < meters(2.0), "{summary}");
}

/// The number that a message gives is one that can be flown, also if it comes out a rounding error higher or lower.
#[test]
fn a_limit_itself_is_not_refused() {
    // The steepest slope, 3 m up for each metre along the leg, at many speeds.
    for tenths in 1..=10 {
        let speed = f64::from(tenths) / 10.0;
        let mut config = line(VehicleKind::Multirotor, 250.0, speed, 0.0);
        config.leg = vec![LegConfig::Line {
            north_m: 10.0,
            east_m: 0.0,
            height_m: 280.0,
            speed_m_s: speed,
        }];
        // This plans the flight and doesn't fly it.
        assert_eq!(fly::warning(&config).unwrap(), None);
    }
    // The wind blows at 22.9 m/s, and the aircraft must be 1 m/s faster.
    let mut config = line(VehicleKind::FixedWing, 250.0, 23.9, 0.0);
    config.source.wind = WindConfig::Steady {
        to_north_m_s: 6.0,
        to_east_m_s: 22.1,
    };
    assert_eq!(fly::warning(&config).unwrap(), None);
}
