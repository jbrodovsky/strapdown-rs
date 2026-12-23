//! Temporary measurements.
use strapdown::uom::si::angle;
use strapdown_autopilot::{FixedWingProcedures, LandingProcedure, MissionItem, Mode, Request, aerosonde};

use crate::fixed_wing::degrees;
use crate::sensing::{meters, meters_per_second, moderate_gusts, seconds, steady_wind};
use crate::sortie::{End, Flight, Sortie, When, every_seed};

fn env(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().map_or(default, |text| text.parse().unwrap())
}
fn word(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

fn procedures() -> FixedWingProcedures {
    let p = aerosonde::procedures();
    FixedWingProcedures {
        launch_speed: meters_per_second(env("LS", p.launch_speed.value)),
        turning_height: meters(env("TH", p.turning_height.value)),
        circle_radius: meters(env("CR", p.circle_radius.value)),
        room_to_circle: env("ROOM", p.room_to_circle),
        on_the_circle: meters(env("ON", p.on_the_circle.value)),
        along_the_circle: degrees(env("ALONG", p.along_the_circle.get::<angle::degree>())),
        landing: LandingProcedure {
            airspeed: meters_per_second(env("VA", p.landing.airspeed.value)),
            float: meters(env("FL", p.landing.float.value)),
            flare_time: seconds(env("TF", p.landing.flare_time.value)),
            latest_flare: meters(env("LF", p.landing.latest_flare.value)),
            touchdown_sink_rate: meters_per_second(env("TS", p.landing.touchdown_sink_rate.value)),
            least_wind: meters_per_second(env("LW", p.landing.least_wind.value)),
            ..p.landing
        },
        ..p
    }
}

fn mission() -> Vec<MissionItem> {
    let take_off = MissionItem::TakeOff { height: meters(60.0) };
    if word("SHORT") != "" {
        return vec![take_off, MissionItem::Land];
    }
    vec![
        take_off,
        MissionItem::Waypoint {
            north: meters(800.0),
            east: meters(300.0),
            height: meters(100.0),
        },
        MissionItem::Loiter {
            duration: seconds(60.0),
            radius: meters(env("R", 200.0)),
        },
        MissionItem::Return,
        MissionItem::Land,
    ]
}

/// REQ: e.g. "above:TakeOff:5:Hold,later:20:Continue"
fn requests() -> Vec<(When, Request)> {
    let text = word("REQ");
    let mode = |text: &str| match text {
        "TakeOff" => Mode::TakeOff,
        "Land" => Mode::Land,
        "Mission" => Mode::Mission,
        "Hold" => Mode::Hold,
        "Return" => Mode::Return,
        _ => panic!("{text}"),
    };
    let request = |text: &str| match text {
        "Hold" => Request::Hold,
        "Continue" => Request::Continue,
        "Return" => Request::Return,
        "Land" => Request::Land,
        _ => panic!("{text}"),
    };
    text.split(',')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let parts: Vec<&str> = part.split(':').collect();
            match parts[0] {
                "above" => (
                    When::Above(mode(parts[1]), parts[2].parse().unwrap()),
                    request(parts[3]),
                ),
                "below" => (
                    When::Below(mode(parts[1]), parts[2].parse().unwrap()),
                    request(parts[3]),
                ),
                _ => (When::Later(parts[1].parse().unwrap()), request(parts[2])),
            }
        })
        .collect()
}

fn summary(what: &str, mut numbers: Vec<f64>) {
    if numbers.is_empty() {
        return;
    }
    numbers.sort_by(f64::total_cmp);
    let at = |part: f64| numbers[((numbers.len() - 1) as f64 * part).round() as usize];
    println!(
        "  {what:9} min {:7.2} 5% {:7.2} median {:7.2} 95% {:7.2} max {:7.2}",
        at(0.0),
        at(0.05),
        at(0.5),
        at(0.95),
        at(1.0)
    );
}

fn print(flight: &Flight) {
    let mut last = None;
    for moment in &flight.moments {
        let stage = (moment.stage.mode, moment.stage.item);
        let is_new = last != Some(stage);
        last = Some(stage);
        if is_new || (moment.time * 250.0).round() as u64 % env("EVERY", 500.0) as u64 == 0 {
            println!(
                "{:7.2} {stage:?} n {:7.1} e {:7.1} h {:6.2} v {:5.1} {:5.1} {:5.2} air {:5.2} bank {:5.1} throttle {:.2} elev {:5.1} {}",
                moment.time,
                moment.place.x,
                moment.place.y,
                moment.height,
                moment.velocity.x,
                moment.velocity.y,
                moment.velocity.z,
                moment.airspeed,
                moment.bank,
                moment.actuators.throttle,
                moment.actuators.elevator.get::<angle::degree>(),
                if moment.is_on_the_ground { "ground" } else { "" }
            );
        }
    }
    let off: Vec<f64> = flight.moments.iter().filter_map(|m| m.off_the_circle()).collect();
    let off = &off[off.len().saturating_sub(15_000)..];
    println!("off the circle, each second: {:?}", off.iter().step_by(250).map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>());
    println!("{:?} {:?} {:?}", flight.contact, flight.answers, flight.end);
}

#[test]
fn trial() {
    let one = env("ONE", -1.0);
    let seeds: Vec<u64> = if one >= 0.0 {
        vec![one as u64]
    } else {
        (env("FIRST", 0.0) as u64..env("SEEDS", 8.0) as u64).collect()
    };
    let speed = env("LAUNCH", 24.0);
    let winds = [
        ("calm", [0.0, 0.0]),
        ("ahead", [-6.25, 0.0]),
        ("side", [0.0, 6.25]),
        ("behind", [6.25, 0.0]),
    ];
    for (name, mean) in winds {
        for gusty in [false, true] {
            let case = format!("{name}{gusty}");
            if !word("CASE").split(',').any(|part| case.contains(part))
                || (name == "behind" && !word("CASE").contains("behind"))
            {
                continue;
            }
            let seeds = if gusty {
                &seeds[..]
            } else {
                &seeds[..seeds.len().min(3)]
            };
            let flights = every_seed(seeds, |seed| {
                let wind = if gusty {
                    moderate_gusts(mean, 25.0, seed)
                } else {
                    steady_wind(mean)
                };
                let range = word("RANGE");
                let sortie = Sortie {
                    launch: Some(meters_per_second(speed)),
                    requests: requests(),
                    procedures: procedures(),
                    disturbance: match range.as_str() {
                        "missing" => {
                            |events, _| events.retain(|e| !matches!(e.sample, strapdown::SensorSample::Range(_)))
                        }
                        "stops" => |events, now| {
                            if now.height < 3.0 && now.stage.mode == Mode::Land {
                                events.retain(|e| !matches!(e.sample, strapdown::SensorSample::Range(_)))
                            }
                        },
                        "high" => |events, _| {
                            for e in events {
                                if let strapdown::SensorSample::Range(r) = &mut e.sample {
                                    r.distance += meters(1.0)
                                }
                            }
                        },
                        "low" => |events, _| {
                            for e in events {
                                if let strapdown::SensorSample::Range(r) = &mut e.sample {
                                    r.distance -= meters(1.0)
                                }
                            }
                        },
                        "airspeed" => {
                            |events, _| events.retain(|e| !matches!(e.sample, strapdown::SensorSample::Airspeed(_)))
                        }
                        _ => |_, _| {},
                    },
                    ..Sortie::new(mission(), wind, seed)
                };
                let flight = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| if word("EKF") == "" {
                    sortie.fly_on_the_true_state()
                } else {
                    sortie.fly_on_the_estimate()
                }));
                let Ok(flight) = flight else { return None };
                if one >= 0.0 {
                    print(&flight);
                }
                Some((seed, flight))
            });
            let flights: Vec<(u64, Flight)> = flights.into_iter().flatten().collect();
            println!("--- {case}: {:?} {} flights", flights[0].1.stages(), flights.len());
            let all = |number: &dyn Fn(&Flight) -> Option<f64>| {
                flights.iter().filter_map(|(_, f)| number(f)).collect::<Vec<_>>()
            };
            summary("along", all(&|f| Some(f.contact?.along)));
            summary("across", all(&|f| Some(f.contact?.across)));
            summary("sink", all(&|f| Some(f.contact?.sink_rate)));
            summary("bank", all(&|f| Some(f.contact?.bank)));
            summary("course", all(&|f| Some(f.contact?.course)));
            summary("slowest", all(&|f| Some(f.slowest())));
            summary("end", all(&|f| Some(f.moments.last()?.time)));
            if word("SHORT") == "" && word("REQ") == "" {
                summary("circle", all(&|f| Some(f.off_the_circle(60))));
            }
            if word("REQ") != "" {
                // What came after the first request.
                summary("lowest", all(&|f| f.lowest_after_first_request()));
                let after = |f: &Flight, number: &dyn Fn(&crate::sortie::Moment) -> f64| {
                    let first = f.first_asked?;
                    Some(f.moments[first..].iter().take(20 * 250).map(number).fold(f64::INFINITY, f64::min))
                };
                summary("slow20", all(&|f| after(f, &|m| m.airspeed)));
                summary("-bank20", all(&|f| after(f, &|m| -m.bank.abs())));
                let touched: Vec<f64> = flights
                    .iter()
                    .filter_map(|(_, f)| {
                        let (contact, asked) = (f.contact?, f.moments[f.first_asked?].time);
                        (contact.time < asked + 20.0).then_some(contact.sink_rate)
                    })
                    .collect();
                println!("  touched within 20 s of the request: {} of {}", touched.len(), flights.len());
                summary("sink then", touched);
                println!("  answers {:?}", flights[0].1.answers);
            }
            if word("SHORT") == "" && word("REQ") == "" {
                let mut far: Vec<(u64, f64)> = flights.iter().map(|(s, f)| (*s, (f.off_the_circle(60)*100.0).round()/100.0)).filter(|(_, f)| *f > 4.5).collect();
                far.sort_by(|a, b| b.1.total_cmp(&a.1));
                println!("  far from the circle: {far:?}");
            }
            let mut slow: Vec<(u64, f64)> = flights.iter().map(|(s, f)| (*s, (f.slowest()*100.0).round()/100.0)).collect();
            slow.sort_by(|a, b| a.1.total_cmp(&b.1));
            println!("  slowest: {:?}", &slow[..slow.len().min(3)]);
            let bad: Vec<u64> = flights
                .iter()
                .filter(|(_, f)| {
                    f.end != End::Down
                        || f.contact.is_none_or(|c| {
                            c.along.abs() > 60.0 || c.across.abs() > 10.0 || c.sink_rate > 1.5 || c.bank.abs() > 10.0
                        })
                })
                .map(|(seed, _)| *seed)
                .collect();
            println!("  outside of a limit: {} of {} {bad:?}", bad.len(), flights.len());
        }
    }
}
