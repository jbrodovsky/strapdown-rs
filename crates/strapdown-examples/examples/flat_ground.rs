//! One small robot on flat ground, driven the same way with six different sets of sensors.

use std::io::{Write, stdout};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    DifferentialDrive, Estimator, Geodetic, LatitudeLongitude, Micros, NavError, PlanarConfig, PlanarNavigator,
    PlanarPose, PlanarStart, Plant, SensorSource, SourceId, TangentPlane, Vec3,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{
    DifferentialRover, ImuErrors, OdometryErrors, PoseErrors, RoverConfig, Seed, SensorErrors, SensorSuite,
};

const DURATION: Micros = Micros(120_000_000);
const TICK: usize = 10_000;

/// What a robot has on board, and whether it has an IMU.
struct Sensors {
    name: &'static str,
    errors: SensorErrors,
    has_imu: bool,
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn speed(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn turning(number: f64) -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(number)
}

/// Encoders at 50 Hz, on wheels whose size and distance are known to 0.5%.
fn wheels() -> OdometryErrors {
    OdometryErrors {
        source: SourceId(1),
        forward: Some(speed(0.01)),
        right: Some(speed(0.01)),
        turn_rate: Some(turning(0.05)),
        speed_scale: 0.005,
        turn_scale: 0.005,
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(0),
    }
}

/// Visual odometry: 20 times a second, and 40 ms late. Only its result is simulated, speeds and a turn rate with noise. There
/// are no images.
fn visual_odometry() -> OdometryErrors {
    OdometryErrors {
        source: SourceId(2),
        forward: Some(speed(0.02)),
        right: Some(speed(0.02)),
        turn_rate: Some(turning(0.02)),
        interval: Micros(50_000),
        delay: Micros(40_000),
        ..wheels()
    }
}

/// A cheap IMU, with biases that nobody has measured.
fn imu() -> ImuErrors {
    ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.2),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.7),
        ..ImuErrors::bmi088()
    }
}

/// Motion capture at 50 Hz, 30 ms late.
fn motion_capture() -> PoseErrors {
    PoseErrors {
        source: SourceId(3),
        position: meters(0.002),
        heading: Some(Angle::new::<angle::degree>(0.5)),
        lever_arm: Vec3::zeros(),
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(30_000),
    }
}

/// A camera that sees a tag on the wall every two seconds, and needs 200 ms to find out where it was.
fn tags() -> PoseErrors {
    PoseErrors {
        position: meters(0.03),
        heading: Some(Angle::new::<angle::degree>(2.0)),
        interval: Micros(2_000_000),
        delay: Micros(200_000),
        ..motion_capture()
    }
}

fn sets() -> [Sensors; 6] {
    let imu = SensorErrors::new(imu());
    [
        Sensors {
            name: "wheels",
            errors: SensorErrors {
                odometry: [Some(wheels()), None],
                ..imu
            },
            has_imu: false,
        },
        Sensors {
            name: "visual odo.",
            errors: SensorErrors {
                odometry: [Some(visual_odometry()), None],
                ..imu
            },
            has_imu: false,
        },
        Sensors {
            name: "wheels+IMU",
            errors: SensorErrors {
                odometry: [Some(wheels()), None],
                ..imu
            },
            has_imu: true,
        },
        Sensors {
            name: "wheels+tags",
            errors: SensorErrors {
                odometry: [Some(wheels()), None],
                pose: Some(tags()),
                ..imu
            },
            has_imu: false,
        },
        Sensors {
            name: "IMU+mocap",
            errors: SensorErrors {
                pose: Some(motion_capture()),
                ..imu
            },
            has_imu: true,
        },
        Sensors {
            name: "mocap",
            errors: SensorErrors {
                pose: Some(motion_capture()),
                ..imu
            },
            has_imu: false,
        },
    ]
}

/// The error of the position in metres every 100 ms, with its time in seconds.
type Track = Vec<(f64, f64)>;

/// Drives a robot with these sensors, and lets a navigator find out where it is.
fn drive(sensors: &Sensors) -> Result<Track, NavError> {
    // --8<-- [start:navigator]
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    let plane = TangentPlane::new(Geodetic::new(place, meters(100.0))?);
    let start = PlanarStart {
        time: Micros(0),
        pose: PlanarPose::default(),
        position_sigma: meters(0.01),
        heading_sigma: Angle::new::<angle::degree>(1.0),
    };
    let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane), start)?;
    // --8<-- [end:navigator]

    let wheels = DifferentialDrive::new(meters(0.033), meters(0.16))?;
    let config = RoverConfig::new(plane, wheels);
    let config = RoverConfig {
        imu_interval: config.imu_interval.filter(|_| sensors.has_imu),
        ..config
    };
    let suite = SensorSuite::new(sensors.errors, Seed::single(4))?;
    let mut rover = DifferentialRover::new(config, suite, Micros(0), PlanarPose::default())?;

    let mut track = Track::new();
    for now in (0..=DURATION.0).step_by(TICK).map(Micros) {
        // Loops of about a metre, first to one side and then to the other.
        let turn_rate = 0.6 * (now.as_seconds() * 0.3).sin();
        rover.command(&wheels.wheel_rates(speed(0.3), turning(turn_rate)))?;
        rover.advance(now)?;
        // --8<-- [start:loop]
        // Whatever the robot has on board, this is all there is to do.
        while let Some(event) = rover.next()? {
            navigator.handle(&event, &mut |_report| {})?;
        }
        navigator.advance(now)?;
        let pose = navigator.pose();
        // --8<-- [end:loop]
        if now.0.is_multiple_of(100_000) {
            let truth = rover.pose();
            let north = (pose.north - truth.north).get::<length::meter>();
            let east = (pose.east - truth.east).get::<length::meter>();
            track.push((now.as_seconds(), north.hypot(east)));
        }
    }
    Ok(track)
}

fn main() -> ExampleResult {
    let sets = sets();
    let tracks = sets.iter().map(drive).collect::<Result<Vec<_>, _>>()?;

    let mut out = stdout().lock();
    writeln!(out, "Error of the position in centimetres:")?;
    write!(out, "{:>8}", "time (s)")?;
    for set in &sets {
        write!(out, "{:>13}", set.name)?;
    }
    writeln!(out)?;
    for row in (0..=1200).step_by(200).skip(1) {
        write!(out, "{:>8}", row / 10)?;
        for track in &tracks {
            let error = track.get(row).map_or(f64::NAN, |(_, error)| *error);
            write!(out, "{:>13.1}", error * 100.0)?;
        }
        writeln!(out)?;
    }

    if wants_figure() {
        let colors = [
            Color::Blue,
            Color::Orange,
            Color::Green,
            Color::Purple,
            Color::Black,
            Color::Red,
        ];
        let mut figure = Figure::new("time (s)", "error of the position (cm)");
        for ((set, track), color) in sets.iter().zip(&tracks).zip(colors) {
            let points: Vec<_> = track.iter().map(|(time, error)| (*time, error * 100.0)).collect();
            // It lies on the line of the one with an IMU.
            figure = if set.name == "mocap" {
                figure.dashed(set.name, color, points)
            } else {
                figure.line(set.name, color, points)
            };
        }
        writeln!(out, "wrote {}", figure.save("flat_ground")?.display())?;
    }
    Ok(())
}
