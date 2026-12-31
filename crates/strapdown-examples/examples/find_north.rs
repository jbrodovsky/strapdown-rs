//! Vehicles at rest find north from the rotation of the Earth, with gyroscopes of three grades.

use std::error::Error;
use std::io::{Write, stdout};

use strapdown::uom::si::angle;
use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, HeadingOrigin, InsConfig, InsNoise, Micros, NavError, RollPitchHeading,
    SensorSource,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, degrees, gnss_errors, ins_config, place, start_sigmas};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{ImuGrade, ImuModel, PrescribedMotion, Seed, SimulatedSensors, Stationary};

const VEHICLES: u64 = 40;
/// How long they stand.
const REST: Micros = Micros(300_000_000);
/// The time between two looks at the start, in seconds.
const LOOK: u64 = 5;
const GRADES: [ImuGrade; 3] = [ImuGrade::Industrial, ImuGrade::Tactical, ImuGrade::Navigation];

/// An alignment for a vehicle with an IMU of this grade, and with neither a magnetometer nor a barometer.
fn alignment(grade: ImuGrade) -> Result<Alignment, NavError> {
    let imu = ImuModel::Typical(grade).errors().filter_noise();
    let ins = InsConfig::new(InsNoise {
        accel: imu.accel,
        gyro: imu.gyro,
        accel_bias: imu.accel_bias_walk,
        gyro_bias: imu.gyro_bias_walk,
        ..ins_config().noise
    });
    // --8<-- [start:alignment]
    // How far off the gyroscope may be decides how good north is.
    let biases = BiasSigmas {
        accel: imu.accel_bias,
        gyro: imu.gyro_bias,
        baro: start_sigmas().baro_bias,
        mag: start_sigmas().mag_bias,
    };
    let config = AlignmentConfig {
        heading_from: HeadingOrigin::EarthRate,
        needs_barometer: false,
        ..AlignmentConfig::new(&ins.noise, biases)
    };
    // --8<-- [end:alignment]
    Alignment::new(ins, config)
}

/// The time of each look that finds a start, how far off its heading is, and how far it says that it may be. In seconds and
/// degrees.
fn looks(grade: ImuGrade, number: u64) -> Result<Vec<[f64; 3]>, Box<dyn Error>> {
    let heading = number as f64 * 360.0 / VEHICLES as f64;
    let attitude = RollPitchHeading {
        heading: degrees(heading),
        ..RollPitchHeading::default()
    };
    let motion = PrescribedMotion::new(place()?, Stationary { attitude });
    let imu = ImuModel::Typical(grade).errors();
    let (gnss, seed) = (Some(gnss_errors()), Seed::single(number));
    let mut sensors = SimulatedSensors::new(motion, imu, IMU_INTERVAL, gnss, REST, seed)?;
    let mut alignment = alignment(grade)?;
    let mut looks = Vec::new();
    while let Some(event) = sensors.next()? {
        alignment.handle(&event)?;
        let now = event.measured_at;
        let is_look = matches!(event.sample, strapdown::SensorSample::Imu(_)) && now.0 % (LOOK * 1_000_000) == 0;
        if let Some(start) = is_look.then(|| alignment.start(now).ok()).flatten() {
            let angles = (place()?.ned_to_ecef().inverse() * start.attitude).roll_pitch_heading();
            let off = (angles.heading.get::<angle::degree>() - heading + 540.0).rem_euclid(360.0) - 180.0;
            looks.push([now.as_seconds(), off, start.sigmas.heading.get::<angle::degree>()]);
        }
    }
    Ok(looks)
}

/// At each time, the root mean square of the `part` of all looks.
fn over_time(looks: &[[f64; 3]], part: fn(&[f64; 3]) -> f64) -> Vec<(f64, f64)> {
    let times = (1..=REST.0 / 1_000_000 / LOOK).map(|look| look as f64 * LOOK as f64);
    let at = |time: f64| {
        let squares: Vec<f64> = looks
            .iter()
            .filter(|[at, ..]| (at - time).abs() < 0.5)
            .map(|look| part(look).powi(2))
            .collect();
        (!squares.is_empty()).then(|| (time, (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()))
    };
    times.filter_map(at).collect()
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    writeln!(out, "heading of {VEHICLES} vehicles at rest (RMS, in degrees):")?;
    writeln!(out, "{:<12}{:>8}{:>8}{:>8}", "IMU", "after", "off", "stated")?;
    let mut figure = Figure::new("time at rest (s)", "heading of a tactical IMU (degrees, RMS)");
    for grade in GRADES {
        let looks: Vec<_> = (0..VEHICLES)
            .map(|number| looks(grade, number))
            .collect::<Result<Vec<_>, _>>()?
            .concat();
        let (off, stated) = (over_time(&looks, |look| look[1]), over_time(&looks, |look| look[2]));
        if off.is_empty() {
            writeln!(out, "{:<12}{:>24}", grade.name(), "never finds north")?;
        }
        for ((time, off), (_, stated)) in off.iter().zip(&stated) {
            if [15.0, 60.0, 300.0].contains(time) {
                writeln!(out, "{:<12}{time:>6.0} s{off:>8.2}{stated:>8.2}", grade.name())?;
            }
        }
        if grade == ImuGrade::Tactical {
            figure = figure
                .line("how far it is off", Color::Blue, off)
                .dashed("what it states", Color::Orange, stated);
        }
    }
    if wants_figure() {
        writeln!(out, "wrote {}", figure.save("find_north")?.display())?;
    }
    Ok(())
}
