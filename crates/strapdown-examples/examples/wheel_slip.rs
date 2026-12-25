//! The same ways driven with wheel encoders alone, with an IMU alone, and with both, on wheels that slip and were measured a
//! little wrong.

use std::error::Error;
use std::io::{Write, stdout};

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{
    DifferentialDrive, EncoderConfig, Estimator, Geodetic, LatitudeLongitude, Micros, NavError, PlanarConfig,
    PlanarNavigator, PlanarPose, PlanarStart, Plant, SensorSource, SourceId, TangentPlane,
};
use strapdown_examples::figure::{Color, Corner, Figure, save_panels};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{
    DifferentialRover, ImuErrors, RoverConfig, RoverEncoders, Seed, SensorErrors, SensorSuite, WheelSlip,
};

const RUNS: u32 = 60;
const DURATION: Micros = Micros(90_000_000);
const TICK: usize = 20_000;
/// The robot stands still at first.
const LEAVES_AT: f64 = 5.0;
/// When its left wheel is on a wet patch, in seconds.
const WET: std::ops::Range<f64> = 60.0..61.0;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn speed(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn turning(number: f64) -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

/// What a robot has on board.
struct Sensors {
    name: &'static str,
    has_encoders: bool,
    has_imu: bool,
}

const SETS: [Sensors; 3] = [
    Sensors {
        name: "encoders",
        has_encoders: true,
        has_imu: false,
    },
    Sensors {
        name: "IMU",
        has_encoders: false,
        has_imu: true,
    },
    Sensors {
        name: "both",
        has_encoders: true,
        has_imu: true,
    },
];

/// Squares at one moment: of the errors, and of the deviations that the navigator states.
#[derive(Clone, Copy, Default)]
struct Squares {
    position: f64,
    stated_position: f64,
    heading: f64,
    stated_heading: f64,
}

/// What the robot takes for its wheels.
fn stated_wheels() -> Result<DifferentialDrive, NavError> {
    DifferentialDrive::new(meters(0.033), meters(0.16))
}

/// The wheels that it truly has: typically off by 0.5% in their size and by 1% in their distance.
fn true_wheels(seed: Seed) -> Result<DifferentialDrive, NavError> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed.run);
    // Not the numbers of any sensor.
    rng.set_stream(200);
    let mut off = |deviation: f64| {
        let normal: f64 = StandardNormal.sample(&mut rng);
        normal.mul_add(deviation, 1.0)
    };
    DifferentialDrive::new(meters(0.033 * off(0.005)), meters(0.16 * off(0.01)))
}

/// A cheap IMU, with biases that nobody has measured.
fn imu() -> ImuErrors {
    ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.2),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.7),
        ..ImuErrors::bmi088()
    }
}

fn robot(sensors: &Sensors, plane: TangentPlane, seed: Seed) -> Result<DifferentialRover, NavError> {
    // --8<-- [start:encoders]
    let encoders = RoverEncoders {
        config: EncoderConfig {
            source: SourceId(1),
            drive: stated_wheels()?,
            ticks_per_turn: 4096,
            slip: Length::new::<length::millimeter>(5.0),
            turn: degrees(3.0),
            sideways: speed(0.01),
        },
        interval: Micros(20_000),
        first_at: Micros(0),
    };
    let slip = WheelSlip {
        deviation: 0.01,
        time_constant: Time::new::<time::second>(0.3),
    };
    let config = RoverConfig::new(plane, true_wheels(seed)?);
    let config = RoverConfig {
        imu_interval: config.imu_interval.filter(|_| sensors.has_imu),
        encoders: sensors.has_encoders.then_some(encoders),
        ..config
    };
    let suite = SensorSuite::new(SensorErrors::new(imu()), seed)?;
    DifferentialRover::new(config, suite, Micros(0), PlanarPose::default())?.with_slip(slip, seed)
    // --8<-- [end:encoders]
}

/// Drives one robot, and adds the squares of each half second to `rows`.
fn drive(sensors: &Sensors, run: u32, rows: &mut [Squares]) -> Result<(), NavError> {
    let place = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    let plane = TangentPlane::new(Geodetic::new(place, meters(100.0))?);
    let start = PlanarStart {
        time: Micros(0),
        pose: PlanarPose::default(),
        position_sigma: meters(0.01),
        heading_sigma: degrees(1.0),
    };
    let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane), start)?;
    let mut rover = robot(sensors, plane, Seed::single(u64::from(run)))?;
    let wheels = stated_wheels()?;
    let mut rows = rows.iter_mut();

    for now in (0..DURATION.0).step_by(TICK).map(Micros) {
        let seconds = now.as_seconds();
        let forward = if seconds < LEAVES_AT { 0.0 } else { 0.25 };
        // Curves to both sides, which begin at another place in each run.
        let turn = 3.2 * forward * (seconds * 0.6 + f64::from(run)).sin();
        rover.command(&wheels.wheel_rates(speed(forward), turning(turn)))?;
        rover.set_slip(if WET.contains(&seconds) { 0.3 } else { 0.0 }, 0.0)?;
        rover.advance(now)?;
        while let Some(event) = rover.next()? {
            navigator.handle(&event, &mut |_report| {})?;
        }
        navigator.advance(now)?;
        if now.0.is_multiple_of(500_000)
            && let Some(row) = rows.next()
        {
            add(row, &navigator, &rover.pose());
        }
    }
    Ok(())
}

/// Adds the squares of this moment, for a robot that is truly at `truth`.
fn add(row: &mut Squares, navigator: &PlanarNavigator, truth: &PlanarPose) {
    let (pose, solution) = (navigator.pose(), navigator.solution());
    let north = (pose.north - truth.north).get::<length::meter>();
    let east = (pose.east - truth.east).get::<length::meter>();
    // The true heading counts whole turns.
    let heading = (pose.heading - truth.heading).get::<angle::radian>();
    let heading = heading.sin().atan2(heading.cos()).to_degrees();
    row.position += north.mul_add(north, east * east);
    row.stated_position += solution.position_covariance.si().trace();
    row.heading += heading * heading;
    row.stated_heading += solution.attitude_covariance.si().m33.sqrt().to_degrees().powi(2);
}

/// The roots of the mean squares, with their times in seconds.
fn root(rows: &[Squares], part: fn(&Squares) -> f64) -> Vec<(f64, f64)> {
    (0_u32..)
        .zip(rows)
        .map(|(row, squares)| (f64::from(row) / 2.0, (part(squares) / f64::from(RUNS)).sqrt()))
        .collect()
}

fn write_table(out: &mut impl Write, all: &[Vec<Squares>]) -> Result<(), Box<dyn Error>> {
    writeln!(out, "Error over {RUNS} runs, and what the navigator states for it:")?;
    writeln!(out, "{:>10}{:>6}{:>18}{:>18}", "", "s", "position (m)", "heading (deg)")?;
    for (sensors, rows) in SETS.iter().zip(all) {
        let columns = [
            root(rows, |row| row.position),
            root(rows, |row| row.stated_position),
            root(rows, |row| row.heading),
            root(rows, |row| row.stated_heading),
        ];
        for second in [30_usize, 59, 89] {
            write!(out, "{:>10}{second:>6}", sensors.name)?;
            for column in &columns {
                let value = column
                    .get(second.saturating_mul(2))
                    .map_or(f64::NAN, |(_, value)| *value);
                write!(out, "{value:>9.2}")?;
            }
            writeln!(out)?;
        }
    }
    Ok(())
}

fn main() -> ExampleResult {
    let mut all = Vec::new();
    for sensors in &SETS {
        let mut rows = vec![Squares::default(); 180];
        for run in 0..RUNS {
            drive(sensors, run, &mut rows)?;
        }
        all.push(rows);
    }
    let mut out = stdout().lock();
    write_table(&mut out, &all)?;

    if wants_figure() {
        let mut position = Figure::new("time (s)", "position error (m)").legend(Corner::UpperLeft);
        let mut heading = Figure::new("time (s)", "heading error (deg)").legend(Corner::UpperLeft);
        for ((sensors, rows), color) in SETS.iter().zip(&all).zip([Color::Blue, Color::Orange, Color::Green]) {
            let stated = format!("{}, stated", sensors.name);
            // The IMU alone is 6 m off at the end, and the others wouldn't show beside it.
            if sensors.has_encoders {
                position = position
                    .line(sensors.name, color, root(rows, |row| row.position))
                    .dashed(&stated, color, root(rows, |row| row.stated_position));
            }
            heading = heading.line(sensors.name, color, root(rows, |row| row.heading)).dashed(
                &stated,
                color,
                root(rows, |row| row.stated_heading),
            );
        }
        writeln!(
            out,
            "wrote {}",
            save_panels("wheel_slip", &[position, heading])?.display()
        )?;
    }
    Ok(())
}
