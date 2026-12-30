//! Parts from a file: that the built-in ones have the numbers of the catalogue, that a config can name one's own, and that nothing is
//! made up without a word.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use strapdown_cli::config::{ConfigError, ReplayConfig};
use strapdown_cli::parts::{ImuGaps, ImuPart, Parts};
use strapdown_cli::scenario::Scenario;
use strapdown_physics::{AllanTerm, BaroErrors, GnssErrors, ImuErrors, ImuGrade, ImuModel, MagErrors, Seed};

/// Parts of each kind. The IMU has the noise of an ADIS16470, and the others are ten times worse than those of the catalogue.
const PARTS: &str = r#"
[[imu]]
name = "my-imu"
grade = "industrial"
source = "data sheet rev. B, table 2"
accel = { range_g = 40, velocity_random_walk_m_s_per_sqrt_h = 0.037, bias_instability_ug = 13 }
gyro = { range_deg_s = 2000, angular_random_walk_deg_per_sqrt_h = 0.34, bias_instability_deg_h = 8 }

[[imu]]
name = "bare"
source = "a product page"
accel = { noise_ug_per_sqrt_hz = 80 }
gyro = { noise_mdeg_s_per_sqrt_hz = 3.8 }

[[imu]]
name = "silent"
source = "a product page"
accel = { range_g = 16 }
gyro = { noise_mdeg_s_per_sqrt_hz = 3.8 }

[[gnss]]
name = "my-receiver"
source = "a test on the roof"
rate_hz = 5
horizontal_cep_m = 0.1
vertical_median_m = 0.1
velocity_median_m_s = 0.5

[[baro]]
name = "my-baro"
source = "data sheet"
rate_hz = 25
range_hpa = [300, 1100]
noise_pa = 13
accuracy_pa = 100

[[mag]]
name = "my-mag"
source = "data sheet"
rate_hz = 50
noise_nt = 150
"#;

/// A new folder with the parts in it.
fn folder(name: &str) -> io::Result<PathBuf> {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("parts").join(name);
    fs::remove_dir_all(&folder).ok();
    fs::create_dir_all(&folder)?;
    fs::write(folder.join("parts.toml"), PARTS)?;
    Ok(folder)
}

/// A scenario with these `sensors` and this `imu` for the estimator, which can name the parts in `folder`.
fn scenario_text(folder: &Path, sensors: &str, imu: &str) -> String {
    format!(
        "parts = '{}'\n\
         runs = {{ count = 1, duration_s = 20.0 }}\n\
         vehicle = {{ kind = \"weave\" }}\n\
         sensors = {{ {sensors} }}\n\
         estimator = [{{ kind = \"ekf\", imu = \"{imu}\", gnss_lasting_error_ned_m = [0, 0, 0] }}]\n",
        folder.join("parts.toml").display()
    )
}

fn strapdown(arguments: &[&str]) -> io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_strapdown")).args(arguments).output()
}

fn assert_near(number: f64, expected: f64, what: &str) {
    let tolerance = 1e-9 * expected.abs();
    assert!(
        (number - expected).abs() <= tolerance,
        "{what}: {number} is not {expected}"
    );
}

#[test]
fn the_built_in_imus_have_the_numbers_of_the_catalogue() {
    let parts = Parts::built_in().unwrap();
    let names: Vec<_> = parts.imu.iter().map(|part| part.name.as_str()).collect();
    assert_eq!(names, ImuModel::ALL.map(ImuModel::name));
    for (part, model) in parts.imu.iter().zip(ImuModel::ALL) {
        let ImuPart::Own { errors, grade, .. } = part.part().unwrap() else {
            panic!("a section makes a part of one's own");
        };
        assert_eq!(grade, Some(model.grade()), "{model:?}");
        let (raw, name) = (model.uncalibrated(), model.name());
        for (number, expected) in [
            (errors.accel_noise.si(), raw.accel_noise.si()),
            (errors.gyro_noise.si(), raw.gyro_noise.si()),
            (errors.accel_limit.value, raw.accel_limit.value),
            (errors.gyro_limit.value, raw.gyro_limit.value),
            (errors.accel_bias_instability.value, raw.accel_bias_instability.value),
            (errors.gyro_bias_instability.value, raw.gyro_bias_instability.value),
            (errors.accel_bias_walk.si(), raw.accel_bias_walk.si()),
            (errors.gyro_bias_walk.si(), raw.gyro_bias_walk.si()),
            (part.accel.offset_mg.unwrap() * 9.806_65e-3, raw.accel_turn_on.value),
            (part.gyro.offset_deg_s.unwrap().to_radians(), raw.gyro_turn_on.value),
            (
                part.accel.scale_error_percent.unwrap_or(0.0) / 100.0,
                raw.accel_scale.value,
            ),
            (
                part.gyro.scale_error_percent.unwrap_or(0.0) / 100.0,
                raw.gyro_scale.value,
            ),
            (
                part.accel.cross_axis_percent.unwrap_or(0.0) / 100.0,
                raw.accel_misalignment.value,
            ),
            (
                part.gyro.cross_axis_percent.unwrap_or(0.0) / 100.0,
                raw.gyro_misalignment.value,
            ),
            (
                part.gyro.g_sensitivity_deg_s_per_g.unwrap_or(0.0).to_radians(),
                raw.gyro_per_g.value,
            ),
        ] {
            assert_near(number, expected, name);
        }
    }
}

#[test]
fn the_other_built_in_sensors_have_the_numbers_of_the_catalogue() {
    let parts = Parts::built_in().unwrap();
    let gnss = parts.gnss[0].part().unwrap();
    let expected = GnssErrors::zed_f9p_rtk();
    for (number, expected) in gnss.position_ned.iter().zip(expected.position_ned) {
        assert_near(number.value, expected.value, "position");
    }
    assert_near(gnss.velocity_ned[0].value, expected.velocity_ned[0].value, "velocity");
    assert_eq!((gnss.interval, gnss.first_at), (expected.interval, expected.first_at));

    let (baro, expected) = (parts.baro[0].part().unwrap(), BaroErrors::bmp388());
    assert_near(baro.noise.value, expected.noise.value, "baro noise");
    assert_near(baro.bias.value, expected.bias.value, "baro bias");
    assert_near(baro.limit.value, expected.limit.value, "baro limit");
    assert_eq!(baro.interval, expected.interval);

    let (mag, expected) = (parts.mag[0].part().unwrap(), MagErrors::rm3100());
    assert_near(mag.noise.value, expected.noise.value, "mag noise");
    assert_near(mag.limit.value, expected.limit.value, "mag limit");
    assert_eq!(mag.interval, expected.interval);
}

/// The file of the catalogue and the library say the same of what a datasheet states.
#[test]
fn the_catalogue_and_the_library_agree_on_what_a_datasheet_states() {
    let keys = [
        (AllanTerm::AccelNoise, "accel.noise_ug_per_sqrt_hz"),
        (AllanTerm::AccelBiasInstability, "accel.bias_instability_ug"),
        (AllanTerm::AccelBiasWalk, "accel.bias_walk_ug_per_sqrt_s"),
        (AllanTerm::GyroNoise, "gyro.noise_mdeg_s_per_sqrt_hz"),
        (AllanTerm::GyroBiasInstability, "gyro.bias_instability_deg_h"),
        (AllanTerm::GyroBiasWalk, "gyro.bias_walk_deg_h_per_sqrt_s"),
    ];
    let parts = Parts::built_in().unwrap();
    for (part, model) in parts.imu.iter().zip(ImuModel::ALL) {
        let not_stated = part.not_stated();
        for (term, key) in keys {
            assert_eq!(model.states(term), !not_stated.contains(&key), "{} {key}", part.name);
        }
        // What a simulation makes up for is what the listing calls not stated.
        let gaps = part.part().unwrap().gaps();
        let expected: Vec<_> = ImuPart::OPTIONAL
            .into_iter()
            .filter(|key| not_stated.contains(key))
            .collect();
        assert_eq!(gaps, expected, "{}", part.name);
    }
}

#[test]
fn a_number_that_a_file_states_as_zero_is_no_gap() {
    let text = r#"
[[imu]]
name = "steady"
source = "a test report"
accel = { noise_ug_per_sqrt_hz = 80, bias_walk_ug_per_sqrt_s = 0 }
gyro = { noise_mdeg_s_per_sqrt_hz = 3.8 }
"#;
    let parts = Parts::from_toml(Path::new("parts.toml"), text).unwrap();
    let gaps = parts.imu[0].part().unwrap().gaps();
    assert!(!gaps.contains(&"accel.bias_walk_ug_per_sqrt_s"), "{gaps:?}");
    assert!(gaps.contains(&"gyro.bias_walk_deg_h_per_sqrt_s"), "{gaps:?}");
}

#[test]
fn the_gaps_of_an_imu_are_asked_by_their_keys() {
    let gaps = ImuGaps::of(&["gyro.range_deg_s", "grade", "price"]);
    assert_eq!(gaps.keys(), ["grade", "gyro.range_deg_s"]);
    assert!(gaps.lacks("grade") && !gaps.lacks("accel.range_g") && !gaps.lacks("price"));
    assert_eq!(ImuGaps::default().keys(), Vec::<&str>::new());
    assert_eq!(ImuGaps::of(&ImuPart::OPTIONAL).keys(), ImuPart::OPTIONAL);
}

/// A stated zero is no gap of the file. But a filter still needs a walk for the gyroscope's bias, and takes one that nobody
/// stated: that is said, and in other words than for a file that is silent.
#[test]
fn an_estimator_says_so_when_it_does_not_take_a_stated_walk_of_zero() {
    let folder = folder("stated-zero").unwrap();
    let imu = |name: &str, gyro: &str| {
        format!(
            "[[imu]]\nname = \"{name}\"\nsource = \"a test report\"\ngrade = \"consumer\"\n\
             accel = {{ noise_ug_per_sqrt_hz = 80, range_g = 16, bias_instability_ug = 0, bias_walk_ug_per_sqrt_s = 0 }}\n\
             gyro = {{ noise_mdeg_s_per_sqrt_hz = 3.8, range_deg_s = 2000, {gyro} }}\n"
        )
    };
    let fixed = imu("fixed", "bias_instability_deg_h = 0, bias_walk_deg_h_per_sqrt_s = 0");
    let half = imu("half", "bias_instability_deg_h = 0, bias_walk_deg_h_per_sqrt_s = 2");
    let silent = imu("silent", "bias_instability_deg_h = 0");
    fs::write(folder.join("parts.toml"), [fixed, half, silent].concat()).unwrap();
    let gaps = |imu: &str| {
        let sensors = format!("imu = \"{imu}\"");
        Scenario::from_toml(&scenario_text(&folder, &sensors, imu))
            .unwrap()
            .gaps()
    };
    let fixed = gaps("fixed");
    assert_eq!(fixed.len(), 1, "{fixed:?}");
    assert!(
        fixed[0].contains("estimator `ekf`") && fixed[0].contains("states that the bias"),
        "{}",
        fixed[0]
    );
    // The accelerometer's walk of zero is taken as it is, so there is nothing to say.
    assert_eq!(gaps("half"), Vec::<String>::new());
    let silent = gaps("silent");
    assert_eq!(silent.len(), 2, "{silent:?}");
    assert!(silent[1].contains("doesn't state how the bias"), "{}", silent[1]);
}

/// Everything that a user needs to choose a part, or its key among those that aren't stated.
#[test]
fn every_built_in_part_says_where_it_is_from_and_what_it_lacks() {
    let parts = Parts::built_in().unwrap();
    for part in &parts.imu {
        assert!(!part.source.is_empty() && part.conditions.is_some(), "{}", part.name);
        let missing = part.not_stated();
        assert_eq!(part.accel.max_rate_hz.is_none(), missing.contains(&"accel.max_rate_hz"));
        assert_eq!(part.price.is_none(), missing.contains(&"price"));
        let is_typical = ImuGrade::from(part.grade.unwrap()).name() == part.name;
        assert_eq!(part.gyro.bandwidth_hz.is_none(), is_typical, "{}", part.name);
    }
    assert!(parts.baro[0].not_stated().contains(&"bandwidth_hz"));
}

#[test]
fn a_scenario_names_the_parts_of_a_file_as_those_of_the_catalogue() {
    let folder = folder("scenario").unwrap();
    let sensors = "imu = \"my-imu\", gnss = { model = \"my-receiver\" }, baro = { model = \"my-baro\" }, \
                   mag = { model = \"my-mag\", noise_ut = 0.2 }";
    let scenario = Scenario::from_toml(&scenario_text(&folder, sensors, "my-imu")).unwrap();
    let twin = ImuModel::Adis16470.errors();
    let own = scenario.sensors.imu.errors();
    assert_near(own.accel_noise.si(), twin.accel_noise.si(), "accel");
    assert_near(own.gyro_noise.si(), twin.gyro_noise.si(), "gyro");
    assert_eq!(own.gyro_bias_instability, twin.gyro_bias_instability);
    assert_eq!(scenario.estimator[0].imu, Some(scenario.sensors.imu));
    assert!(scenario.sensor_suite(Seed::single(1)).is_ok());

    let gnss = scenario.sensors.gnss.unwrap().model.unwrap();
    assert_near(
        gnss.position_ned[2].value,
        GnssErrors::zed_f9p_rtk().position_ned[2].value * 10.0,
        "gnss",
    );
    assert_near(scenario.sensors.baro.unwrap().model.unwrap().noise.value, 13.0, "baro");
    assert_near(scenario.sensors.mag.unwrap().model.unwrap().noise.value, 1.5e-7, "mag");
}

#[test]
fn the_built_in_receiver_barometer_and_magnetometer_have_names_too() {
    let scenario = |sensors: &str| {
        let folder = folder("built_in").unwrap();
        Scenario::from_toml(&scenario_text(&folder, sensors, "bmi088")).unwrap()
    };
    let named = scenario(
        "imu = \"bmi088\", gnss = { model = \"zedf9p-rtk\" }, baro = { model = \"bmp388\" }, mag = { model = \"rm3100\" }",
    );
    assert_eq!(named.sensors.imu, ImuPart::Model(ImuModel::Bmi088));
    assert_eq!(named.sensors.gnss.unwrap().model, Some(GnssErrors::zed_f9p_rtk()));
    assert_eq!(named.sensors.baro.unwrap().model, Some(BaroErrors::bmp388()));
    assert_eq!(named.sensors.mag.unwrap().model, Some(MagErrors::rm3100()));
}

/// A noise of zero is as little use as none.
#[test]
fn a_part_with_a_noise_of_zero_is_refused() {
    let folder = folder("zero").unwrap();
    let parts = "[[imu]]\nname = \"mute\"\nsource = \"nowhere\"\naccel = { noise_ug_per_sqrt_hz = 0 }\n\
                 gyro = { noise_mdeg_s_per_sqrt_hz = 3.8 }\n";
    fs::write(folder.join("parts.toml"), format!("{PARTS}{parts}")).unwrap();
    let error = Scenario::from_toml(&scenario_text(&folder, "imu = \"mute\"", "my-imu")).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("states `accel.noise_ug_per_sqrt_hz` as 0"),
        "{message}"
    );
}

#[test]
fn a_replay_names_the_parts_of_a_file() {
    let folder = folder("replay").unwrap();
    let config = folder.join("replay.toml");
    let text = format!(
        "parts = '{}'\n[source]\nkind = \"recording\"\npath = \"a.mcap\"\n[[estimator]]\nkind = \"ekf\"\nimu = \"my-imu\"\n\
         [output]\nfolder = \"out\"\n",
        folder.join("parts.toml").display()
    );
    fs::write(&config, text).unwrap();
    let config = ReplayConfig::read(&config).unwrap();
    let noise = config.estimator[0].ins_config().unwrap().noise;
    assert_near(noise.accel.si(), ImuModel::Adis16470.errors().accel_noise.si(), "accel");
}

/// The place in the message is that in the config, although the part is in another file.
#[test]
fn a_part_without_its_noise_is_refused_at_the_line_that_names_it() {
    let folder = folder("silent").unwrap();
    let error = Scenario::from_toml(&scenario_text(&folder, "imu = \"silent\"", "my-imu")).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("doesn't state `accel.noise_ug_per_sqrt_hz`"),
        "{message}"
    );
    assert!(message.contains("line 4"), "{message}");
    assert!(message.contains("imu = \"silent\""), "{message}");
}

#[test]
fn an_error_elsewhere_in_a_config_with_parts_shows_its_line() {
    let folder = folder("typo").unwrap();
    let error = Scenario::from_toml(&scenario_text(&folder, "imu = \"my-imu\", gnns = {}", "my-imu")).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("line 4") && message.contains("unknown field `gnns`"),
        "{message}"
    );
}

#[test]
fn a_name_that_no_file_and_no_catalogue_has_is_refused() {
    let folder = folder("unknown").unwrap();
    for (sensors, name) in [
        ("imu = \"mpu6000\"", "unknown IMU `mpu6000`"),
        ("imu = \"my-baro\"", "unknown IMU `my-baro`"),
        (
            "imu = \"bmi088\", baro = { model = \"ms5611\" }",
            "unknown barometer `ms5611`",
        ),
    ] {
        let error = Scenario::from_toml(&scenario_text(&folder, sensors, "my-imu")).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(name) && message.contains("that `parts` names"),
            "{message}"
        );
    }
}

#[test]
fn a_missing_file_of_parts_is_named() {
    let text = "parts = \"no/such/parts.toml\"\n";
    let error = Scenario::from_toml(text).unwrap_err();
    assert!(
        matches!(&error, ConfigError::Io { path, .. } if path == Path::new("no/such/parts.toml")),
        "{error}"
    );
}

#[test]
fn a_file_with_a_part_that_makes_no_sense_is_refused() {
    let imu = |keys: &str| format!("[[imu]]\nname = \"x\"\nsource = \"s\"\ngyro = {{}}\naccel = {{ {keys} }}\n");
    let twice = "[[baro]]\nname = \"x\"\nsource = \"s\"\n".repeat(2);
    for (parts, problem) in [
        (
            imu("noise_ug_per_sqrt_hz = -1"),
            "part `x`: `accel.noise_ug_per_sqrt_hz` must be finite and zero or more",
        ),
        (imu("range_g = nan"), "`accel.range_g` must be finite"),
        (
            imu("cross_axis_percent = 1, misalignment_deg = 1"),
            "are two ways to say the same",
        ),
        (imu("noise = 1"), "unknown field `noise`"),
        (imu("").replace("source = \"s\"\n", ""), "missing field `source`"),
        (
            imu("").replace("\"x\"", "\"bmi088\""),
            "a sensor of the catalogue has this name",
        ),
        (twice, "another part of its kind has the same name"),
        (
            "[[baro]]\nname = \"x\"\nsource = \"s\"\nrange_hpa = [1100, 300]\n".to_owned(),
            "the lowest and then the highest",
        ),
    ] {
        let message = Parts::from_toml(Path::new("parts.toml"), &parts)
            .unwrap_err()
            .to_string();
        assert!(message.contains("parts.toml") && message.contains(problem), "{message}");
    }
}

#[test]
fn a_receiver_has_either_a_model_or_a_sky() {
    let folder = folder("sky").unwrap();
    let sensors = "imu = \"bmi088\", gnss = { model = \"my-receiver\", sky = {} }";
    let scenario = Scenario::from_toml(&scenario_text(&folder, sensors, "my-imu")).unwrap();
    let error = scenario.sensor_suite(Seed::single(1)).unwrap_err().to_string();
    assert!(error.contains("`model` and `sky`"), "{error}");
}

#[test]
fn a_run_says_what_it_made_up_for() {
    let folder = folder("gaps").unwrap();
    let gaps = |sensors: &str, imu: &str| {
        Scenario::from_toml(&scenario_text(&folder, sensors, imu))
            .unwrap()
            .gaps()
    };
    assert_eq!(gaps("imu = \"bmi088\"", "bmi088"), Vec::<String>::new());
    let own = gaps("imu = \"bare\", mag = { model = \"my-mag\" }", "bare");
    assert_eq!(own.len(), 3, "{own:?}");
    assert!(
        own[0].contains("sensors.imu") && own[0].contains("`accel.range_g`"),
        "{}",
        own[0]
    );
    assert!(
        own[1].contains("sensors.mag") && own[1].contains("`range_ut`"),
        "{}",
        own[1]
    );
    assert!(
        own[2].contains("estimator `ekf`") && own[2].contains("0.001 m/s^2"),
        "{}",
        own[2]
    );

    let file = folder.join("scenario.toml");
    fs::write(&file, scenario_text(&folder, "imu = \"bare\"", "bare")).unwrap();
    let run = strapdown(&["simulate", file.to_str().unwrap()]).unwrap();
    let warnings = String::from_utf8(run.stderr).unwrap();
    assert!(run.status.success(), "{warnings}");
    assert_eq!(warnings.matches("warning: ").count(), 2, "{warnings}");
}

/// A part of one's own with the numbers of the catalogue flies the same run.
#[test]
fn a_copy_of_a_built_in_part_gives_the_same_errors() {
    let copy = ImuModel::Icm20689;
    let parts = "[[imu]]\nname = \"copy\"\nsource = \"s\"\n\
                 accel = { range_g = 16, noise_ug_per_sqrt_hz = 150 }\n\
                 gyro = { range_deg_s = 2000, noise_mdeg_s_per_sqrt_hz = 6 }\n";
    let parts = Parts::from_toml(Path::new("parts.toml"), parts).unwrap();
    let errors: ImuErrors = parts.imu[0].part().unwrap().errors();
    assert_eq!(errors, copy.errors());
}

#[test]
fn the_command_lists_all_parts_as_tables_and_as_json() {
    let folder = folder("command").unwrap();
    let (file, json) = (folder.join("parts.toml"), folder.join("parts.json"));
    let list = strapdown(&["parts", file.to_str().unwrap(), "--json", json.to_str().unwrap()]).unwrap();
    let text = String::from_utf8(list.stdout).unwrap();
    assert!(list.status.success(), "{}", String::from_utf8_lossy(&list.stderr));
    for name in [
        "adis16470",
        "strategic",
        "my-imu",
        "silent",
        "zedf9p-rtk",
        "my-baro",
        "rm3100",
        "TDK DS-000347",
    ] {
        assert!(text.contains(name), "{name} is not in {text}");
    }

    let report: serde_json::Value = serde_json::from_str(&fs::read_to_string(json).unwrap()).unwrap();
    let imus = report["imu"].as_array().unwrap();
    assert_eq!(imus.len(), ImuModel::ALL.len() + 3);
    let silent = imus.last().unwrap();
    assert_eq!(silent["name"], "silent");
    assert!(silent["accel"]["noise_ug_per_sqrt_hz"].is_null());
    let not_stated = silent["not_stated"].as_array().unwrap();
    assert!(not_stated.iter().any(|key| key == "accel.noise_ug_per_sqrt_hz"));
    assert!(!not_stated.iter().any(|key| key == "accel.range_g"));
    assert_eq!(report["mag"][0]["price"], "10_to_100_usd");

    let built_in = strapdown(&["parts"]).unwrap();
    assert!(!String::from_utf8(built_in.stdout).unwrap().contains("my-imu"));
}

/// It has every number, so that it shows every key.
#[test]
fn the_example_can_be_used_and_has_every_number() {
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/parts.toml");
    let parts = Parts::read(Path::new(example)).unwrap();
    assert_eq!(parts.imu[0].not_stated(), Vec::<&str>::new());
    let of_the_others = [
        parts.gnss[0].not_stated(),
        parts.baro[0].not_stated(),
        parts.mag[0].not_stated(),
    ];
    assert_eq!(of_the_others, [["conditions", "price"]; 3]);
    let sensors = "imu = \"my-imu\", gnss = { model = \"my-receiver\" }, baro = { model = \"my-baro\" }, mag = { model = \"my-mag\" }";
    let text = scenario_text(Path::new("elsewhere"), sensors, "my-imu").replace("elsewhere/parts.toml", example);
    let scenario = Scenario::from_toml(&text).unwrap();
    assert_eq!(scenario.gaps(), Vec::<String>::new());
    assert!(scenario.sensor_suite(Seed::single(1)).is_ok());
}
