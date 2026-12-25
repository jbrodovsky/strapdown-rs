//! A robot that doesn't know where it is finds out from motion capture or from tags, and drives through an office by that.

use std::io::{Write, stdout};

use strapdown::nalgebra::{Rotation2, Vector2};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
use strapdown::{
    DifferentialDrive, EncoderConfig, Estimator, Geodetic, HeadingFix, LatitudeLongitude, Micros, NavError, Outcome,
    PlanarConfig, PlanarNavigator, PlanarPose, PlanarStart, Plant, PositionFix, SensorEvent, SensorSample,
    SensorSource, SourceId, TangentPlane, WheelRates,
};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{
    DifferentialRover, ImuErrors, RoverConfig, RoverEncoders, Seed, SensorErrors, SensorSuite, WheelSlip,
};
use strapdown_world::{
    FloorPlan, Footprint, Hiding, MotionCapture, MotionCaptureConfig, Scene, TagCamera, TagCameraConfig, WorldError,
};

const TICK: Micros = Micros(10_000);
/// Where the robot drives to: along the corridor and back.
const PLACES: [[f64; 2]; 2] = [[5.5, 14.0], [5.5, 2.0]];
/// It gives up after this time.
const LONGEST: Micros = Micros(180_000_000);

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn position(pose: &PlanarPose) -> Vector2<f64> {
    Vector2::new(pose.north.get::<length::meter>(), pose.east.get::<length::meter>())
}

/// What shows the robot where it is.
enum Eyes {
    Ceiling(Box<MotionCapture>),
    Tags(Box<TagCamera>),
}

impl Eyes {
    fn observe(&mut self, now: Micros, pose: &PlanarPose, scene: &Scene) -> Result<(), NavError> {
        match self {
            Self::Ceiling(cameras) => cameras.observe(now, pose),
            Self::Tags(camera) => camera.observe(now, pose, scene),
        }
    }

    fn next_event(&mut self) -> Option<SensorEvent> {
        match self {
            Self::Ceiling(cameras) => cameras.next_event(),
            Self::Tags(camera) => camera.next_event(),
        }
    }
}

/// Motion capture over the western 9 m of the corridor. Now and then somebody stands in the way.
fn ceiling(plane: TangentPlane) -> Result<Eyes, NavError> {
    // --8<-- [start:ceiling]
    let config = MotionCaptureConfig {
        hiding: Some(Hiding {
            seen_for: Time::new::<time::second>(5.0),
            hidden_for: Time::new::<time::second>(1.0),
        }),
        ..MotionCaptureConfig::new([meters(4.6), meters(0.0)], [meters(6.4), meters(9.0)])
    };
    let cameras = MotionCapture::new(config, plane, Seed::single(1))?;
    // --8<-- [end:ceiling]
    Ok(Eyes::Ceiling(Box::new(cameras)))
}

fn tags(plane: TangentPlane, plan: &FloorPlan, largest_ambiguity: f64) -> Result<Eyes, NavError> {
    // --8<-- [start:tags]
    let config = TagCameraConfig {
        largest_ambiguity,
        ..TagCameraConfig::small()
    };
    let camera = TagCamera::new(config, plane, plan.tags().to_vec(), Seed::single(1))?;
    // --8<-- [end:tags]
    Ok(Eyes::Tags(Box::new(camera)))
}

fn robot(plane: TangentPlane, wheels: DifferentialDrive, start: PlanarPose) -> Result<DifferentialRover, NavError> {
    let encoders = RoverEncoders {
        config: EncoderConfig {
            source: SourceId(1),
            drive: wheels,
            ticks_per_turn: 4096,
            slip: Length::new::<length::millimeter>(5.0),
            turn: Angle::new::<angle::degree>(3.0),
            sideways: Velocity::new::<velocity::meter_per_second>(0.01),
        },
        interval: Micros(20_000),
        first_at: Micros(0),
    };
    let config = RoverConfig {
        imu_interval: None,
        encoders: Some(encoders),
        ..RoverConfig::new(plane, wheels)
    };
    let slip = WheelSlip {
        deviation: 0.01,
        time_constant: Time::new::<time::second>(0.3),
    };
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::perfect()), Seed::single(1))?;
    DifferentialRover::new(config, sensors, Micros(0), start)?.with_slip(slip, Seed::single(1))
}

// --8<-- [start:start]
/// The first position and the first heading say where to begin.
fn begin(
    plane: TangentPlane,
    now: Micros,
    position: &PositionFix,
    heading: &HeadingFix,
) -> Result<PlanarNavigator, NavError> {
    let arm = Rotation2::new(heading.heading.get::<angle::radian>()) * position.lever_arm.si().xy();
    let place = plane.to_local(&position.position).si().xy() - arm;
    let variance = position
        .covariance
        .si()
        .fixed_view::<2, 2>(0, 0)
        .symmetric_eigenvalues()
        .max();
    let start = PlanarStart {
        time: now,
        pose: PlanarPose {
            north: meters(place.x),
            east: meters(place.y),
            heading: heading.heading,
        },
        position_sigma: meters(variance.sqrt()),
        heading_sigma: heading.sigma,
    };
    PlanarNavigator::new(PlanarConfig::new(plane), start)
}
// --8<-- [end:start]

/// How fast the wheels turn on the way to `place`, for a robot that takes itself to be at `pose`.
fn towards(place: Vector2<f64>, pose: &PlanarPose, drive: &DifferentialDrive) -> WheelRates {
    let way = Rotation2::new(-pose.heading.get::<angle::radian>()) * (place - position(pose));
    let angle = way.y.atan2(way.x);
    drive.wheel_rates(
        Velocity::new::<velocity::meter_per_second>(0.4 * (1.0 - angle.abs()).max(0.0)),
        AngularVelocity::new::<angular_velocity::radian_per_second>((2.0 * angle).clamp(-1.0, 1.0)),
    )
}

/// What is kept of a drive.
#[derive(Default)]
struct Drive {
    began_at: f64,
    ended_at: f64,
    /// The error of the position in metres, with its time in seconds.
    errors: Vec<(f64, f64)>,
    fixes: u32,
    rejected: u32,
    touched: bool,
}

fn drive(plane: TangentPlane, scene: &Scene, mut eyes: Eyes) -> Result<Drive, WorldError> {
    let wheels = DifferentialDrive::new(meters(0.033), meters(0.16))?;
    let mut rover = robot(plane, wheels, scene.plan().start())?;
    let outline = Footprint::Circle { radius: meters(0.15) };
    let mut navigator: Option<PlanarNavigator> = None;
    let mut first_position = None;
    let mut places = PLACES.map(Vector2::from).into_iter().peekable();
    let mut drive = Drive::default();
    let mut now = Micros(0);

    while let Some(place) = places.peek().filter(|_| now < LONGEST) {
        // Until something shows where it is, it looks around.
        let rates = navigator.as_ref().map_or_else(
            || {
                wheels.wheel_rates(
                    Velocity::default(),
                    AngularVelocity::new::<angular_velocity::radian_per_second>(0.5),
                )
            },
            |navigator| towards(*place, &navigator.pose(), &wheels),
        );
        rover.command(&rates)?;
        now = Micros(now.0.saturating_add(TICK.0));
        rover.advance(now)?;
        eyes.observe(now, &rover.pose(), scene)?;
        while let Some(event) = rover.next()?.or_else(|| eyes.next_event()) {
            match (&mut navigator, &event.sample) {
                (Some(navigator), sample) => {
                    let is_fix = !matches!(sample, SensorSample::Odometry(_));
                    navigator.handle(&event, &mut |report| {
                        drive.fixes = drive.fixes.saturating_add(u32::from(is_fix));
                        let is_rejected = report.outcome == Outcome::Rejected;
                        drive.rejected = drive.rejected.saturating_add(u32::from(is_rejected));
                    })?;
                }
                (None, SensorSample::Position(position)) => first_position = Some(*position),
                (None, SensorSample::Heading(heading)) => {
                    if let Some(position) = &first_position {
                        navigator = Some(begin(plane, now, position, heading)?);
                        drive.began_at = now.as_seconds();
                    }
                }
                (None, _) => {}
            }
        }
        if let Some(navigator) = &mut navigator {
            navigator.advance(now)?;
            let error = (position(&navigator.pose()) - position(&rover.pose())).norm();
            drive.errors.push((now.as_seconds(), error));
            if (position(&navigator.pose()) - place).norm() < 0.1 {
                places.next();
            }
        }
        drive.touched |= scene.is_touched_by(&outline, &rover.pose())?;
    }
    drive.ended_at = now.as_seconds();
    Ok(drive)
}

fn main() -> ExampleResult {
    let scene = Scene::new(FloorPlan::office()?);
    let equator = LatitudeLongitude {
        latitude: Angle::default(),
        longitude: Angle::default(),
    };
    let plane = TangentPlane::new(Geodetic::new(equator, meters(0.0))?);
    let sets = [
        ("motion capture", Color::Green, ceiling(plane)?),
        ("clear tags", Color::Blue, tags(plane, scene.plan(), 0.2)?),
        ("all tags", Color::Orange, tags(plane, scene.plan(), 1.0)?),
    ];
    let mut out = stdout().lock();
    writeln!(
        out,
        "{:>16}{:>10}{:>8}{:>8}{:>10}{:>12}{:>12}",
        "", "knows at", "ends at", "fixes", "rejected", "error (cm)", "worst (cm)"
    )?;
    let mut figure = Figure::new("time (s)", "error of the position (cm)").legend(Corner::UpperLeft);
    for (name, color, eyes) in sets {
        let drive = drive(plane, &scene, eyes)?;
        let squares: f64 = drive.errors.iter().map(|(_, error)| error * error).sum();
        let root = (squares / drive.errors.len() as f64).sqrt();
        let worst = drive.errors.iter().map(|(_, error)| *error).fold(0.0, f64::max);
        writeln!(
            out,
            "{name:>16}{:>8.2} s{:>6.0} s{:>8}{:>10}{:>12.1}{:>12.1}{}",
            drive.began_at,
            drive.ended_at,
            drive.fixes,
            drive.rejected,
            root * 100.0,
            worst * 100.0,
            if drive.touched { "  touched a wall" } else { "" },
        )?;
        let points = drive
            .errors
            .iter()
            .step_by(10)
            .map(|(time, error)| (*time, error * 100.0));
        figure = figure.line(name, color, points);
    }
    if wants_figure() {
        writeln!(out, "wrote {}", figure.save("without_gnss")?.display())?;
    }
    Ok(())
}
