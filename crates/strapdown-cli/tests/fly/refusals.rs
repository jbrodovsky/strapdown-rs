//! What a flight refuses before its first step, and what it says then.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use strapdown_cli::config::{FlightConfig, LegConfig, ReplayConfig, VehicleKind};
use strapdown_cli::fly;

use crate::common::{file, folder, in_code};

/// Checks that the file of the vehicle's flight, after each of `changes` (what is replaced, and by what), is refused with a
/// message that has all of `parts`, and that nothing is written.
fn assert_refused(vehicle: VehicleKind, changes: &[(&str, &str)], parts: &[&str]) {
    static CHECKS: AtomicUsize = AtomicUsize::new(0);
    let folder = folder(&format!("refused_{}", CHECKS.fetch_add(1, Ordering::Relaxed)));
    let mut toml = file(vehicle, &folder.join("out"));
    for (from, to) in changes {
        assert!(toml.contains(from), "no {from}");
        toml = toml.replacen(from, to, 1);
    }
    let path = folder.join("flight.toml");
    fs::write(&path, toml).unwrap();
    let message = match FlightConfig::read(&path) {
        Err(error) => error.to_string(),
        Ok(config) => fly::run(&config).unwrap_err().to_string(),
    };
    println!("{message}\n");
    for part in parts {
        assert!(message.contains(part), "{changes:?}: no {part} in: {message}");
    }
    assert!(!folder.join("out").exists(), "{changes:?}");
}

/// [`assert_refused`] for the multirotor and one change.
fn refused(from: &str, to: &str, parts: &[&str]) {
    assert_refused(VehicleKind::Multirotor, &[(from, to)], parts);
}

#[test]
fn a_key_that_no_section_has() {
    for section in [
        "[source]",
        "[source.start]",
        "[source.wind]",
        "[source.sensors]",
        "[vehicle]",
        "[estimator]",
        "[guidance]",
        "[controller]",
        "[[leg]]",
        "[output]",
    ] {
        refused(
            &format!("{section}\n"),
            &format!("{section}\ncolour = \"red\"\n"),
            &["flight.toml", "unknown field `colour`"],
        );
    }
    refused("[vehicle]\n", "[weather]\n[vehicle]\n", &["unknown field `weather`"]);
}

#[test]
fn a_part_that_does_not_exist() {
    for (kind, part) in [
        ("multirotor", "fixed-wing"),
        ("ukf", "ekf"),
        ("vector-field", "integral-line-of-sight"),
        ("pid", "geometric"),
        ("gusts", "steady"),
        ("orbit", "line"),
        ("simulator", "simulator"),
    ] {
        refused(
            &format!("kind = \"{kind}\""),
            "kind = \"magic\"",
            &["unknown variant `magic`", part],
        );
    }
}

#[test]
fn the_file_of_another_command() {
    let folder = folder("other_command");
    let replay = "[source]\nkind = \"recording\"\npath = \"drive.mcap\"\n[[estimator]]\nkind = \"ekf\"\n\
                  [output]\nfolder = \"out\"\n";
    let path = folder.join("replay.toml");
    fs::write(&path, replay).unwrap();
    let message = FlightConfig::read(&path).unwrap_err().to_string();
    assert!(
        message.contains("recording") && message.contains("`strapdown replay`"),
        "{message}"
    );

    let path = folder.join("flight.toml");
    fs::write(&path, file(VehicleKind::Multirotor, &folder.join("out"))).unwrap();
    let message = ReplayConfig::read(&path).unwrap_err().to_string();
    assert!(
        message.contains("simulator") && message.contains("`strapdown fly`"),
        "{message}"
    );
}

#[test]
fn a_section_with_the_brackets_of_a_replay() {
    refused(
        "[estimator]",
        "[[estimator]]",
        &["write `[estimator]`, with single brackets"],
    );
}

#[test]
fn a_key_that_belongs_to_another_part() {
    refused(
        "approach_angle_deg = 50",
        "lookahead_m = 10",
        &["unknown field `lookahead_m`", "`approach_angle_deg`"],
    );
    refused(
        "turns = 0.1",
        "turns = 0.1\nto_north_m = 3",
        &["unknown field `to_north_m`"],
    );
    // A line has no radius.
    refused(
        "height_m = 252\n",
        "height_m = 252\nradius_m = 20\n",
        &["unknown field `radius_m`"],
    );
}

/// The message says where the wrong key is: which section, and for a leg which one.
#[test]
fn a_mistake_in_a_part_is_found_where_it_is() {
    let (first, second) = ("`[[leg]]` number 1:", "`[[leg]]` number 2:");
    for (from, to, section, key) in [
        (
            "height_m = 252\nspeed_m_s = 5",
            "height_m = 252\nspeed_m_s = \"5\"",
            first,
            "`speed_m_s`",
        ),
        ("height_m = 252\n", "", first, "`height_m`"),
        ("turns = 0.1", "turns = \"often\"", second, "`turns`"),
        ("turns = 0.1\n", "", second, "`turns`"),
        ("turns = 0.1", "turns = 0.1\ncolour = \"red\"", second, "`colour`"),
        ("direction = \"right\"", "direction = \"up\"", second, "`direction`"),
        ("kind = \"orbit\"", "kind = \"magic\"", second, "`magic`"),
        (
            "approach_angle_deg = 50",
            "approach_angle_deg = \"50\"",
            "[guidance]",
            "`approach_angle_deg`",
        ),
        (
            "to_north_m_s = 1.5",
            "to_north_m_s = \"1.5\"",
            "[source.wind]",
            "`to_north_m_s`",
        ),
    ] {
        refused(from, to, &[section, key]);
    }
}

/// The line that the message shows is that of the leg too, and not that of the first one.
#[test]
fn a_mistake_in_a_leg_is_shown_with_its_line() {
    let toml = file(VehicleKind::Multirotor, Path::new("out")).replace("turns = 0.1", "turns = \"often\"");
    let before = toml.split("[[leg]]\nkind = \"orbit\"").next().unwrap();
    let line = before.lines().count() + 1;
    let message = toml::from_str::<FlightConfig>(&toml).unwrap_err().to_string();
    assert!(message.contains(&format!("at line {line},")), "{message}");
}

#[test]
fn still_air_has_no_speed() {
    let gusts = "kind = \"gusts\"";
    refused(gusts, "kind = \"none\"", &["[source.wind]", "unknown field"]);
}

#[test]
fn a_leg_with_the_brackets_of_a_part() {
    let folder = folder("one_bracket");
    let toml = file(VehicleKind::Multirotor, &folder.join("out"));
    let (before, orbit) = toml.split_once("[[leg]]\nkind = \"orbit\"").unwrap();
    let (_, output) = orbit.split_once("[output]").unwrap();
    let path = folder.join("flight.toml");
    fs::write(&path, format!("{}[output]{output}", before.replace("[[leg]]", "[leg]"))).unwrap();
    let message = FlightConfig::read(&path).unwrap_err().to_string();
    assert!(message.contains("write `[[leg]]`, with two brackets"), "{message}");
}

#[test]
fn a_key_that_is_missing() {
    refused("height_m = 252\n", "", &["missing field `height_m`"]);
    refused("date = 2026-06-21\n", "", &["missing field `date`"]);
    refused("latitude_deg = 45\n", "", &["missing field `latitude_deg`"]);
    refused("turns = 0.1\n", "", &["missing field `turns`"]);
}

#[test]
fn a_flight_without_legs() {
    let (line, orbit) = (
        "[[leg]]\nkind = \"line\"\nnorth_m = 30\neast_m = 5\nheight_m = 252\nspeed_m_s = 5\n",
        "[[leg]]\nkind = \"orbit\"\nnorth_m = 30\neast_m = 20\nheight_m = 252\nradius_m = 20\n\
         direction = \"right\"\nturns = 0.1\nspeed_m_s = 5\n",
    );
    assert_refused(
        VehicleKind::Multirotor,
        &[(line, ""), (orbit, "")],
        &["[[leg]]", "at least one"],
    );
}

#[test]
fn a_date_that_the_magnetic_model_does_not_have() {
    refused("2026-06-21", "2031-06-21", &["[source]", "date", "2020 to 2029"]);
    refused("2026-06-21", "2019-12-31", &["[source]", "date", "2020 to 2029"]);
}

#[test]
fn a_speed_that_the_aircraft_can_not_fly() {
    let fixed_wing = |from, to, parts: &[&str]| assert_refused(VehicleKind::FixedWing, &[(from, to)], parts);
    let line = "height_m = 252\nspeed_m_s = 25";
    let slow = "height_m = 252\nspeed_m_s = 20.9";
    // 21.00 to 31.58 m/s at sea level.
    let range = "21.26 to 31.56 m/s";
    fixed_wing(line, slow, &["`[[leg]]` number 1", "speed_m_s", "20.90 m/s", range]);
    fixed_wing(
        line,
        "height_m = 252\nspeed_m_s = 45",
        &["`[[leg]]` number 1", "speed_m_s", "45.00 m/s", range],
    );
    let start = "course_deg = 10.5";
    fixed_wing(
        start,
        "course_deg = 10.5\nspeed_m_s = 15",
        &["[source.start]", "speed_m_s", "15.00 m/s", "21.25 to 31.56 m/s"],
    );
    let storm = "to_north_m_s = 25";
    fixed_wing("to_north_m_s = 1.5", storm, &["speed_m_s", "wind"]);
}

/// The higher it is, the faster the aircraft must fly, and the less its motor pulls.
#[test]
fn a_height_at_which_the_aircraft_can_not_fly_so_slowly() {
    let start = ("height_m = 250", "height_m = 4000");
    let parts = [
        "[source.start]",
        "speed_m_s",
        "25.00 m/s",
        "25.68 to 31.24 m/s",
        "4000 m",
    ];
    assert_refused(VehicleKind::FixedWing, &[start], &parts);
    let start = ("height_m = 250", "height_m = 4000\nspeed_m_s = 28");
    let leg = ("height_m = 252", "height_m = 4000");
    let parts = [
        "`[[leg]]` number 1",
        "speed_m_s",
        "25.00 m/s",
        "25.68 to 31.24 m/s",
        "4000 m",
    ];
    assert_refused(VehicleKind::FixedWing, &[start, leg], &parts);
    let start = ("height_m = 250", "height_m = 9000");
    assert_refused(
        VehicleKind::FixedWing,
        &[start],
        &["[source.start]", "9000 m", "at no speed"],
    );
}

#[test]
fn a_speed_that_the_multirotor_can_not_fly() {
    // The wind blows at 2.5 m/s, and the x500 flies at 20.07 m/s through the air.
    let fast = "height_m = 252\nspeed_m_s = 60";
    let parts = [
        "`[[leg]]` number 1",
        "speed_m_s",
        "60.00 m/s",
        "with the wind of 2.5 m/s counted as against it",
        "0.00 to 17.57 m/s",
    ];
    refused("height_m = 252\nspeed_m_s = 5", fast, &parts);
    refused(
        "to_north_m_s = 1.5",
        "to_north_m_s = 25",
        &["[source.start]", "at no speed", "wind"],
    );
}

/// The message has the climb that was asked for and the one that is possible.
#[test]
fn a_climb_that_the_vehicle_can_not_fly() {
    let (first, second) = ("`[[leg]]` number 1", "`[[leg]]` number 2");
    // The first leg takes 6.1 s for 30 m to the north and 5 m to the east.
    let height = "height_m = 252";
    let multirotor = |to, parts: &[&str]| assert_refused(VehicleKind::Multirotor, &[(height, to)], parts);
    multirotor("height_m = 1250", &[first, "height_m", "up at 164.40 m/s", "3.00 m/s"]);
    multirotor("height_m = 150", &[first, "height_m", "down at 16.44 m/s", "3.00 m/s"]);
    // However slowly, it goes up by no more than 3 m for each metre along the leg: here 150 m over 30.4 m.
    refused(
        "height_m = 252\nspeed_m_s = 5",
        "height_m = 400\nspeed_m_s = 0.5",
        &[first, "height_m", "up at 2.47 m/s", "flying at 0.50 m/s", "1.50 m/s"],
    );
    // The orbit takes 2.5 s, and the way to it is short.
    let on_the_orbit = "east_m = 20\nheight_m = 252";
    refused(
        on_the_orbit,
        "east_m = 20\nheight_m = 300",
        &[second, "height_m", "up at", "3.00 m/s"],
    );

    let steep = |to, parts: &[&str]| assert_refused(VehicleKind::FixedWing, &[(height, to)], parts);
    steep("height_m = 450", &[first, "height_m", "up at", "4.95 m/s"]);
    steep("height_m = 50", &[first, "height_m", "down at", "7.30 m/s"]);
}

#[test]
fn a_leg_that_the_vehicle_can_not_fly() {
    let tight = [("radius_m = 120", "radius_m = 30")];
    let parts = [
        "`[[leg]]` number 2",
        "radius_m",
        "tighter",
        "exact flight needs more room",
    ];
    assert_refused(VehicleKind::FixedWing, &tight, &parts);
    refused("radius_m = 20", "radius_m = 2", &parts);
    // Straight up.
    refused(
        "north_m = 30\neast_m = 5\n",
        "north_m = 0\neast_m = 0\n",
        &["`[[leg]]` number 1", "north_m, east_m", "1 m"],
    );
    // Around the end of the first leg.
    refused(
        "north_m = 30\neast_m = 20\n",
        "north_m = 30\neast_m = 5\n",
        &["`[[leg]]` number 2", "north_m, east_m", "around"],
    );
}

/// The x500 can push itself to the side with 0.8 g, or 7.845 m/s^2. At 4 m/s, that is an orbit of 16 / 7.845 = 2.04 m.
/// The first leg is flown at 12 m/s, where it would be 18.4 m.
#[test]
fn the_radius_in_the_message_is_one_that_the_vehicle_can_fly() {
    let line = ("height_m = 252\nspeed_m_s = 5", "height_m = 252\nspeed_m_s = 12");
    let orbit = ("turns = 0.1\nspeed_m_s = 5", "turns = 0.1\nspeed_m_s = 4");
    let radius = ("radius_m = 20", "radius_m = 2.0");
    let parts = ["`[[leg]]` number 2", "radius_m", "2.1 m is the least that can be flown"];
    assert_refused(VehicleKind::Multirotor, &[line, orbit, radius], &parts);

    let mut config = in_code(VehicleKind::Multirotor, &folder("least_radius").join("out"));
    for leg in &mut config.leg {
        match leg {
            LegConfig::Line { speed_m_s, .. } => *speed_m_s = 12.0,
            LegConfig::Orbit {
                speed_m_s, radius_m, ..
            } => (*speed_m_s, *radius_m) = (4.0, 2.1),
        }
    }
    fly::run(&config).unwrap();
}

/// In 4 km, the aircraft needs 57.5 m at 28 m/s for its tightest turn, and a path gets 80 % of that turn. At 250 m, it
/// would be 43.6 m.
#[test]
fn an_orbit_that_is_too_tight_for_the_thin_air() {
    let start = ("height_m = 250", "height_m = 4000\nspeed_m_s = 28");
    let line = ("height_m = 252\nspeed_m_s = 25", "height_m = 4000\nspeed_m_s = 28");
    let orbit = ("height_m = 252\nradius_m = 120", "height_m = 4000\nradius_m = 71.8");
    let speed = ("turns = 0.1\nspeed_m_s = 25", "turns = 0.1\nspeed_m_s = 28");
    let parts = [
        "`[[leg]]` number 2",
        "radius_m",
        "height",
        "71.9 m is the least that can be flown",
    ];
    assert_refused(VehicleKind::FixedWing, &[start, line, orbit, speed], &parts);
}

/// Checks that each of `changes`, which are what is replaced and by what, is refused with a message that names the
/// `section` and the last key of the new text.
fn assert_numbers_refused(section: &str, changes: &[(&str, &str)]) {
    for (from, to) in changes {
        let key = to.lines().last().unwrap().split(' ').next().unwrap();
        refused(from, to, &[section, key]);
    }
}

#[test]
fn a_number_that_can_not_be_used() {
    assert_numbers_refused(
        "[source.start]",
        &[
            ("latitude_deg = 45", "latitude_deg = 91"),
            ("latitude_deg = 45", "latitude_deg = nan"),
            ("longitude_deg = 10", "longitude_deg = inf"),
            ("longitude_deg = 10", "longitude_deg = 400"),
            ("height_m = 250", "height_m = nan"),
            ("height_m = 250", "height_m = 30000"),
            ("height_m = 250", "height_m = -2000"),
            ("height_m = 250", "height_m = -901"),
            ("course_deg = 10.5", "course_deg = nan"),
            ("course_deg = 10.5", "course_deg = 1e6"),
            ("course_deg = 10.5", "course_deg = 0\nspeed_m_s = -1"),
        ],
    );
    assert_numbers_refused(
        "[source.wind]",
        &[
            ("to_north_m_s = 1.5", "to_north_m_s = nan"),
            ("to_east_m_s = -2", "to_east_m_s = inf"),
            ("speed_at_20_feet_m_s = 2", "speed_at_20_feet_m_s = -2"),
            ("height_above_ground_m = 50", "height_above_ground_m = 0"),
            ("height_above_ground_m = 50", "height_above_ground_m = 305"),
            ("airspeed_m_s = 5", "airspeed_m_s = 0"),
        ],
    );
    assert_numbers_refused(
        "[source.sensors]",
        &[
            ("gnss_interval_s = 0.5", "gnss_interval_s = 0"),
            ("gnss_interval_s = 0.5", "gnss_interval_s = nan"),
            ("gnss_interval_s = 0.5", "gnss_interval_s = 1e30"),
            ("gnss_interval_s = 0.5", "gnss_position_m = [1, 0, 1]"),
            ("gnss_interval_s = 0.5", "gnss_velocity_m_s = [1, 1, -1]"),
            ("gnss_interval_s = 0.5", "gnss_lever_arm_m = [nan, 0, 0]"),
            ("gnss_interval_s = 0.5", "imu_vibration = -1"),
        ],
    );
    assert_numbers_refused(
        "[estimator]",
        &[
            ("mag = true", "mag = true\ngnss_scale = 0"),
            ("mag = true", "mag = false\nunmodeled_magnetic_field_ut = 3"),
            ("mag = true", "mag = true\nname = \" \""),
            // The plots have lines with these names.
            ("mag = true", "mag = true\nname = \"truth\""),
            ("mag = true", "mag = true\nname = \"legs\""),
        ],
    );
    assert_numbers_refused(
        "[guidance]",
        &[
            ("approach_angle_deg = 50", "approach_angle_deg = 91"),
            ("approach_angle_deg = 50", "gain_per_m = 0"),
        ],
    );
    assert_numbers_refused(
        "`[[leg]]` number 1",
        &[
            ("north_m = 30", "north_m = nan"),
            ("east_m = 5", "east_m = inf"),
            ("height_m = 252", "height_m = nan"),
            ("height_m = 252", "height_m = 1e160"),
            ("height_m = 252", "height_m = -901"),
            ("height_m = 252\nspeed_m_s = 5", "height_m = 252\nspeed_m_s = 0"),
        ],
    );
    assert_numbers_refused(
        "`[[leg]]` number 2",
        &[
            ("radius_m = 20", "radius_m = -20"),
            ("turns = 0.1", "turns = 0"),
            ("turns = 0.1", "turns = 1e308"),
        ],
    );
    assert_numbers_refused("[output]", &[("[output]", "[output]\nsolution_interval_s = -1")]);
}

/// The message has the largest number, and not only the smallest.
#[test]
fn the_message_about_a_number_out_of_a_range_has_the_range() {
    refused(
        "gnss_interval_s = 0.5",
        "gnss_interval_s = 1e30",
        &["from 0.001 to 1000000"],
    );
    refused("height_m = 250", "height_m = 30000", &["from -900 to 19900"]);
}

#[test]
fn an_estimator_that_waits_for_a_sensor_that_is_switched_off() {
    for sensor in ["baro", "mag"] {
        let off = format!("gnss_interval_s = 0.5\n{sensor} = false");
        let parts = ["[estimator]", &format!("{sensor}:"), "[source.sensors]"];
        refused("gnss_interval_s = 0.5", &off, &parts);
    }
}

/// A late fix can't be fused yet, so there is no key for it: issue #450 brings it back.
#[test]
fn a_delay_of_the_fixes() {
    let delay = "gnss_interval_s = 0.5\ngnss_delay_s = 0.1";
    refused("gnss_interval_s = 0.5", delay, &["unknown field `gnss_delay_s`"]);
}

#[test]
fn a_setting_of_each_law_that_can_not_be_used() {
    let law = "kind = \"vector-field\"\napproach_angle_deg = 50";
    assert_numbers_refused(
        "[guidance]",
        &[
            (law, "kind = \"line-of-sight\"\nlookahead_m = 0"),
            (law, "kind = \"integral-line-of-sight\"\nlookahead_m = nan"),
            (law, "kind = \"integral-line-of-sight\"\nintegral_gain_m_s = -1"),
            (law, "kind = \"pure-pursuit\"\nlookahead_m = inf"),
        ],
    );
}
