//! What a flight writes and prints.

use std::fs;
use std::path::Path;
use std::process::{Command, Output as Printed};

use strapdown::uom::si::{length, velocity};
use strapdown::{Geodetic, LatitudeLongitude, MeasurementKind, Micros, NavSolution, SensorSample, TangentPlane};
use strapdown_cli::config::{FlightConfig, LegConfig, VehicleKind, WindConfig};
use strapdown_cli::fly::{self, BadEnd, FlightError};
use strapdown_cli::log::{ActuatorSettings, FlightTruth, LogItem};

use crate::common::{file, folder, names, one_line, read_log};

/// A flight that can't get to the end of its leg: the wind blows the x500 away.
fn blown_away(output: &Path) -> FlightConfig {
    let mut config = one_line(VehicleKind::Multirotor, 1.0, output);
    config.source.wind = WindConfig::Steady {
        to_north_m_s: -80.0,
        to_east_m_s: 0.0,
    };
    config
}

/// The truth and the solution at each time that the log has both for.
fn truth_and_solutions(items: &[LogItem]) -> Vec<(FlightTruth, NavSolution)> {
    let truth = items.iter().filter_map(|item| match item {
        LogItem::Truth(truth) => Some(*truth),
        _ => None,
    });
    let solutions = items.iter().filter_map(|item| match item {
        LogItem::Solution { solution, .. } => Some(*solution),
        _ => None,
    });
    truth.zip(solutions).collect()
}

/// The plane on which the legs of [`one_line`] lie.
fn plane() -> TangentPlane {
    use strapdown::uom::si::angle::degree;
    use strapdown::uom::si::f64::{Angle, Length};

    let place = LatitudeLongitude {
        latitude: Angle::new::<degree>(45.0),
        longitude: Angle::new::<degree>(10.0),
    };
    TangentPlane::new(Geodetic::new(place, Length::new::<length::meter>(250.0)).unwrap())
}

/// The RMS and the largest of `numbers`.
fn size(numbers: impl Iterator<Item = f64>) -> (f64, f64) {
    let numbers: Vec<f64> = numbers.collect();
    let squares: f64 = numbers.iter().map(|number| number * number).sum();
    let largest = numbers
        .iter()
        .fold(0.0_f64, |largest, number| largest.max(number.abs()));
    ((squares / numbers.len() as f64).sqrt(), largest)
}

fn assert_close(one: f64, other: f64) {
    assert!((one - other).abs() < 1e-6, "{one} and {other}");
}

/// The numbers of the summary come out of the log too, if it has every solution.
#[test]
fn the_summary_says_what_the_log_shows() {
    let folder = folder("summary");
    let mut config = one_line(VehicleKind::FixedWing, 5.0, &folder);
    config.output.solution_interval_s = 0.0;
    let summary = fly::run(&config).unwrap();
    let items = read_log(&folder.join("flight.mcap"));
    let moments = truth_and_solutions(&items);
    assert_eq!(moments.len() as u64 * 4_000, summary.duration.0);
    assert!(moments.iter().all(|(truth, solution)| truth.time == solution.time));

    let [leg] = &summary.legs[..] else {
        panic!("{} legs", summary.legs.len());
    };
    // The leg goes to the north at 250 m.
    let east = |truth: &FlightTruth| plane().to_local(&truth.state.position).get::<length::meter>().y;
    let (rms, largest) = size(moments.iter().map(|(truth, _)| east(truth)));
    assert_close(leg.distance.rms.get::<length::meter>(), rms);
    assert_close(leg.distance.largest.get::<length::meter>(), largest);
    let height = |truth: &FlightTruth| Geodetic::from_ecef(&truth.state.position).unwrap().height();
    let (rms, largest) = size(
        moments
            .iter()
            .map(|(truth, _)| height(truth).get::<length::meter>() - 250.0),
    );
    assert_close(leg.height.rms.get::<length::meter>(), rms);
    assert_close(leg.height.largest.get::<length::meter>(), largest);

    let off = |(truth, solution): &(FlightTruth, NavSolution)| (solution.position - truth.state.position).norm().value;
    let (rms, largest) = size(moments.iter().map(off));
    assert_close(summary.position_error.size.rms.get::<length::meter>(), rms);
    assert_close(summary.position_error.size.largest.get::<length::meter>(), largest);
    let off = |(truth, solution): &(FlightTruth, NavSolution)| (solution.velocity - truth.state.velocity).norm().value;
    let (rms, _) = size(moments.iter().map(off));
    assert_close(summary.velocity_error.size.rms.get::<velocity::meter_per_second>(), rms);

    let reported = |kind| {
        items
            .iter()
            .filter(|item| matches!(item, LogItem::Report { report, .. } if report.kind == kind))
            .count()
    };
    assert_eq!(summary.measurements.len(), 4);
    for summary in &summary.measurements {
        let count = summary.accepted + summary.forced + summary.rejected + summary.unused;
        assert_eq!(count, reported(summary.kind), "{summary:?}");
    }
    assert!(reported(MeasurementKind::BaroHeight) >= 120);
}

/// The estimator starts one standard deviation off in each direction, and the summary counts in those.
#[test]
fn an_error_is_also_given_in_standard_deviations() {
    let folder = folder("deviations");
    let mut config = one_line(VehicleKind::Multirotor, 0.2, &folder);
    // Without any measurement, the start's error stays.
    config.source.sensors.gnss = false;
    config.source.sensors.baro = false;
    config.source.sensors.mag = false;
    let summary = fly::run(&config).unwrap();
    let error = 12.0_f64.sqrt();
    assert!(
        (summary.position_error.size.rms.get::<length::meter>() - error).abs() < 0.5,
        "{summary}"
    );
    for deviations in [
        summary.position_error.standard_deviations,
        summary.velocity_error.standard_deviations,
        summary.attitude_error.standard_deviations,
    ] {
        assert!((deviations - 1.0).abs() < 0.2, "{summary}");
    }
    assert_eq!(summary.measurements, [] as [strapdown_cli::fly::MeasurementSummary; 0]);
}

/// The kinds of the actuators, and the legs that the path was on, in their order.
fn flown(items: &[LogItem]) -> (Vec<ActuatorSettings>, Vec<usize>) {
    let (mut actuators, mut legs) = (Vec::new(), Vec::new());
    for item in items {
        match item {
            LogItem::Actuators { settings, .. } => actuators.push(*settings),
            LogItem::Path { leg, .. } => legs.push(*leg),
            _ => {}
        }
    }
    legs.dedup();
    (actuators, legs)
}

#[test]
fn the_log_has_the_truth_the_actuators_the_path_and_every_event() {
    for (vehicle, airspeed) in [(VehicleKind::Multirotor, false), (VehicleKind::FixedWing, true)] {
        let folder = folder(&format!("log_{vehicle:?}"));
        let path = folder.join("flight.toml");
        fs::write(&path, file(vehicle, &folder.join("out"))).unwrap();
        let summary = fly::run(&FlightConfig::read(&path).unwrap()).unwrap();
        let items = read_log(&folder.join("out/flight.mcap"));

        let moments = truth_and_solutions(&items);
        assert!(moments.iter().all(|(truth, solution)| truth.time == solution.time));
        assert_eq!(moments.last().unwrap().0.time, summary.duration);
        let (actuators, legs) = flown(&items);
        assert_eq!(actuators.len(), moments.len());
        let is_right = |settings: &ActuatorSettings| match settings {
            ActuatorSettings::Multirotor(_) => vehicle == VehicleKind::Multirotor,
            ActuatorSettings::FixedWing(_) => vehicle == VehicleKind::FixedWing,
        };
        assert!(actuators.iter().all(is_right));
        assert_eq!(legs, [1, 2]);

        let events = |is_kind: fn(&SensorSample) -> bool| {
            let of_kind = |item: &&LogItem| matches!(item, LogItem::Event(event) if is_kind(&event.sample));
            items.iter().filter(of_kind).count()
        };
        let samples = summary.duration.0 / 4_000;
        assert_eq!(events(|sample| matches!(sample, SensorSample::Imu(_))) as u64, samples);
        assert!(events(|sample| matches!(sample, SensorSample::Gnss(_))) > 0);
        assert!(events(|sample| matches!(sample, SensorSample::Baro(_))) > 0);
        assert!(events(|sample| matches!(sample, SensorSample::Mag(_))) > 0);
        assert_eq!(
            events(|sample| matches!(sample, SensorSample::Airspeed(_))) > 0,
            airspeed
        );
    }
}

#[test]
fn a_flight_leaves_three_files_with_a_line_for_the_legs() {
    let folder = folder("files");
    fly::run(&one_line(VehicleKind::Multirotor, 2.0, &folder.join("new/out"))).unwrap();
    let out = folder.join("new/out");
    assert_eq!(names(&out), ["flight.mcap", "height-airspeed.svg", "track.svg"]);
    let track = fs::read_to_string(out.join("track.svg")).unwrap();
    for name in ["GNSS fixes", "truth", "legs", "ekf"] {
        assert!(track.contains(&format!(">{name}</text>")), "{name}");
    }
    // The leg is one straight line.
    let legs = track.split("<path d=\"").nth(2).unwrap().split('"').next().unwrap();
    assert_eq!(legs.split(' ').count(), 2, "{legs}");
    let over_time = fs::read_to_string(out.join("height-airspeed.svg")).unwrap();
    assert!(over_time.contains("Height above the ellipsoid (m)") && over_time.contains("Airspeed (m/s)"));
}

#[test]
fn a_flight_that_ends_badly_keeps_its_log_and_older_output() {
    let folder = folder("bad_end");
    fly::run(&one_line(VehicleKind::Multirotor, 1.0, &folder)).unwrap();
    let older = |name: &str| fs::read(folder.join(name)).unwrap();
    let before = ["flight.mcap", "height-airspeed.svg", "track.svg"].map(older);

    let error = fly::run(&blown_away(&folder)).unwrap_err();
    let FlightError::EndedBadly {
        leg: 1,
        time,
        cause: BadEnd::TooLate { .. },
        log,
    } = &error
    else {
        panic!("{error}");
    };
    // The leg takes 1 s.
    assert_eq!(*time, Micros(32_000_000));
    assert_eq!(*log, folder.join("failed-flight.mcap"));
    let message = error.to_string();
    for part in ["leg 1", "32.000 s", "failed-flight.mcap"] {
        assert!(message.contains(part), "{message}");
    }

    assert_eq!(
        names(&folder),
        ["failed-flight.mcap", "flight.mcap", "height-airspeed.svg", "track.svg"]
    );
    assert_eq!(["flight.mcap", "height-airspeed.svg", "track.svg"].map(older), before);
    let items = read_log(log);
    let (last, _) = truth_and_solutions(&items).pop().unwrap();
    assert_eq!(last.time, *time);
}

/// The atmosphere of the simulator ends 1 km below the ellipsoid, and this leg goes on below it.
#[test]
fn a_simulation_that_fails_is_a_bad_end_too() {
    let folder = folder("fallen");
    let mut config = one_line(VehicleKind::Multirotor, 1.0, &folder);
    config.source.start.height_m = -980.0;
    config.leg = vec![LegConfig::Line {
        north_m: 50.0,
        east_m: 0.0,
        height_m: -1020.0,
        speed_m_s: 5.0,
    }];
    let error = fly::run(&config).unwrap_err();
    println!("{error}");
    assert!(
        matches!(
            &error,
            FlightError::EndedBadly {
                cause: BadEnd::Simulation(_),
                ..
            }
        ),
        "{error}"
    );
    assert_eq!(names(&folder), ["failed-flight.mcap"]);
    assert_ne!(
        read_log(&folder.join("failed-flight.mcap")),
        [] as [strapdown_cli::log::LogItem; 0]
    );
}

#[test]
fn a_folder_in_the_place_of_an_output_is_refused_before_the_flight() {
    for name in ["flight.mcap", "failed-flight.mcap", "track.svg", "height-airspeed.svg"] {
        let folder = folder("folder_in_place");
        fs::create_dir(folder.join(name)).unwrap();
        let error = fly::run(&one_line(VehicleKind::Multirotor, 1.0, &folder)).unwrap_err();
        assert!(matches!(&error, FlightError::NotAFile { .. }), "{error}");
        assert!(error.to_string().contains(name), "{error}");
        assert_eq!(names(&folder), [name]);
    }
}

/// An aircraft needs its airspeed, and flies on without it. A multirotor doesn't ask for it.
#[test]
fn a_flight_without_an_airspeed_sensor_says_so_if_the_vehicle_needs_one() {
    for vehicle in [VehicleKind::FixedWing, VehicleKind::Multirotor] {
        let mut config = one_line(vehicle, 20.0, &folder("no_airspeed"));
        config.source.sensors.airspeed = Some(false);
        let printed = fly::run(&config).unwrap().to_string();
        let expected = match vehicle {
            VehicleKind::FixedWing => {
                "The airspeed failed at 0.004 s: airspeed: there is no reading, or only an old one"
            }
            VehicleKind::Multirotor => "No part of the autopilot failed.",
        };
        assert!(printed.contains(expected), "{printed}");
    }
}

/// Runs `strapdown fly flight.toml` in `folder`.
fn fly_command(folder: &Path) -> Printed {
    let mut command = Command::new(env!("CARGO_BIN_EXE_strapdown"));
    command.args(["fly", "flight.toml"]).current_dir(folder);
    command.output().unwrap()
}

#[test]
fn the_command_prints_the_summary_or_the_error() {
    let folder = folder("command");
    let toml = file(VehicleKind::Multirotor, Path::new("out"));
    fs::write(folder.join("flight.toml"), &toml).unwrap();
    let done = fly_command(&folder);
    let printed = String::from_utf8(done.stdout).unwrap();
    assert!(
        done.status.success() && done.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&done.stderr)
    );
    for part in [
        "The flight took",
        "off the leg",
        "position (m)",
        "GNSS position",
        "No part of the autopilot failed",
    ] {
        assert!(printed.contains(part), "no {part} in: {printed}");
    }
    assert_eq!(
        names(&folder.join("out")),
        ["flight.mcap", "height-airspeed.svg", "track.svg"]
    );

    fs::write(
        folder.join("flight.toml"),
        toml.replace("to_north_m_s = 1.5", "to_north_m_s = -80"),
    )
    .unwrap();
    let failed = fly_command(&folder);
    assert_eq!(failed.status.code(), Some(1));
    let message = String::from_utf8(failed.stderr).unwrap();
    assert!(
        message.starts_with("error: leg 1") && message.contains("out/failed-flight.mcap"),
        "{message}"
    );
}
