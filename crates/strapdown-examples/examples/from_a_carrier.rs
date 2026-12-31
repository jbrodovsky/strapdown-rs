//! Vehicles that take over the navigation of the aircraft that carries them, and find out how crooked they sit.

use std::error::Error;
use std::io::{Write, stdout};

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Frequency, Time};
use strapdown::uom::si::{acceleration, angle, angular_velocity, frequency, time};
use strapdown::{
    BiasSigmas, Estimator, Ins, InsConfig, InsNoise, Micros, Mount, NavError, NavState15, Rot, SensorSample,
    SensorSource, StartState, TransferAlignment, Vec3,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{
    IMU_INTERVAL, degrees, gnss_errors, heading_error, imu_errors, ins_config, meters_per_second, place, start_near,
    start_sigmas,
};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{ImuErrors, ImuGrade, ImuModel, PrescribedMotion, Seed, SimulatedSensors, Weave};

const VEHICLES: u32 = 40;
/// When the vehicles are switched on. The aircraft has found its own heading by then.
const SWITCHED_ON: Micros = Micros(120_000_000);
const END: Micros = Micros(160_000_000);
/// One a second from then on.
const LOOKS: u32 = 40;
/// How crooked they sit about each axis, in degrees.
const CROOKED: f64 = 2.0;

type Navigation = Ins<Ekf<NavState15<f64>>, f64, 0, 15>;

/// A solution of the aircraft as soon as there is one, and with it a start: the time in seconds since the vehicle was switched on, how
/// far off the heading of the start is, and how far it says that it may be, both in degrees.
type Look = [f64; 3];

/// The navigation of the aircraft, which has a tactical IMU.
fn aircraft(imu: &ImuErrors, start: &StartState) -> Result<Navigation, NavError> {
    let noise = imu.filter_noise();
    let config = InsConfig {
        noise: InsNoise {
            accel: noise.accel,
            gyro: noise.gyro,
            accel_bias: noise.accel_bias_walk,
            gyro_bias: noise.gyro_bias_walk,
            ..ins_config().noise
        },
        ..ins_config()
    };
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
    Ins::new(filter, start.time, config)
}

/// The alignment of a vehicle that points where the aircraft does, but for the angles `off` in degrees that nobody has measured.
fn alignment(off: Vector3<f64>) -> Result<TransferAlignment, NavError> {
    let sigmas = start_sigmas();
    let biases = BiasSigmas {
        accel: sigmas.accel_bias,
        gyro: sigmas.gyro_bias,
        baro: sigmas.baro_bias,
        mag: sigmas.mag_bias,
    };
    let as_measured = Rot::from_raw(UnitQuaternion::from_scaled_axis(off.map(f64::to_radians)));
    // --8<-- [start:alignment]
    let mount = Mount {
        attitude: as_measured,
        position: Vec3::zeros(),
        sigma: degrees(CROOKED),
        flutter: meters_per_second(0.0),
    };
    let alignment: TransferAlignment = TransferAlignment::new(ins_config(), biases, mount)?;
    // --8<-- [end:alignment]
    Ok(alignment)
}

/// The aircraft slaloms at 50 m/s, with a push to the side of 2 m/s^2 at most.
fn slalom() -> Result<Weave, NavError> {
    Weave::new(
        meters_per_second(50.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(2.0),
        Time::new::<time::second>(20.0),
        AngularVelocity::new::<angular_velocity::radian_per_second>(0.1),
        Frequency::new::<frequency::hertz>(0.2),
    )
}

fn run(number: u32) -> Result<Vec<Look>, Box<dyn Error>> {
    let motion = PrescribedMotion::new(place()?, slalom()?);
    let tactical = ImuModel::Typical(ImuGrade::Tactical).errors();
    let shared = u64::from(number);
    let [aircraft_seed, vehicle_seed] = [shared, shared.wrapping_add(1_000)].map(Seed::single);
    let mut on_aircraft =
        SimulatedSensors::new(motion, tactical, IMU_INTERVAL, Some(gnss_errors()), END, aircraft_seed)?;
    let mut on_vehicle = SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, None, END, vehicle_seed)?;
    // Spread evenly over a sphere, with the right deviation on each axis.
    let height = 1.0 - (2.0 * f64::from(number) + 1.0) / f64::from(VEHICLES);
    let (east, north) = (f64::from(number) * 2.4).sin_cos();
    let along = (1.0 - height * height).sqrt();
    let mut alignment = alignment(Vector3::new(along * north, along * east, height) * CROOKED * 3.0_f64.sqrt())?;
    let mut aircraft = aircraft(&tactical, &start_near(&on_aircraft.truth(), Micros(0))?)?;
    let mut looks = Vec::new();
    while let Some(event) = on_aircraft.next()? {
        aircraft.handle(&event, &mut |_| {})?;
        if !matches!(event.sample, SensorSample::Imu(_)) {
            continue;
        }
        let Some(event) = on_vehicle.next()? else { break };
        if event.measured_at <= SWITCHED_ON {
            continue;
        }
        let is_due = event.measured_at.0.is_multiple_of(1_000_000);
        // --8<-- [start:start]
        alignment.handle(&event)?;
        if is_due {
            alignment.take_carrier(&aircraft.solution())?;
        }
        // --8<-- [end:start]
        if let Some(start) = is_due.then(|| alignment.start(event.available_at).ok()).flatten() {
            let since = event.measured_at.as_seconds() - SWITCHED_ON.as_seconds();
            // Only for its solution.
            let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
            let navigation: Navigation = Ins::new(filter, start.time, ins_config())?;
            let off = heading_error(&navigation.solution(), &on_vehicle.truth());
            looks.push([since, off, start.sigmas.heading.get::<angle::degree>()]);
        }
    }
    Ok(looks)
}

/// At each second, the root mean square of the `part` of all looks.
fn over_time(looks: &[Look], part: fn(&Look) -> f64) -> Vec<(f64, f64)> {
    let at = |second: f64| {
        let squares: Vec<f64> = looks
            .iter()
            .filter(|[at, ..]| (at - second).abs() < 0.5)
            .map(|look| part(look).powi(2))
            .collect();
        (!squares.is_empty()).then(|| (second, (squares.iter().sum::<f64>() / squares.len() as f64).sqrt()))
    };
    (1..=LOOKS).map(f64::from).filter_map(at).collect()
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    let looks = (0..VEHICLES).map(run).collect::<Result<Vec<_>, _>>()?.concat();
    let (off, stated) = (over_time(&looks, |look| look[1]), over_time(&looks, |look| look[2]));
    writeln!(out, "heading of {VEHICLES} vehicles on an aircraft (RMS, in degrees):")?;
    writeln!(out, "switched on for     off  stated")?;
    for ((time, off), (_, stated)) in off.iter().zip(&stated) {
        if [1.0, 5.0, 10.0, 20.0, 40.0].contains(time) {
            writeln!(out, "{time:>13.0} s  {off:>6.2}  {stated:>6.2}")?;
        }
    }
    if wants_figure() {
        let figure = Figure::new(
            "time since it was switched on (s)",
            "heading of the start (degrees, RMS)",
        )
        .line("how far it is off", Color::Blue, off)
        .dashed("what it states", Color::Orange, stated);
        writeln!(out, "wrote {}", figure.save("from_a_carrier")?.display())?;
    }
    Ok(())
}
