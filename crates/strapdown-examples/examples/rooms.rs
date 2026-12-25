//! A robot drives through an office, and its lidar sees the walls.

use std::io::{Write, stdout};

use strapdown::nalgebra::{Rotation2, Vector2};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, velocity};
use strapdown::{
    DifferentialDrive, Geodetic, LatitudeLongitude, Micros, PlanarPose, Plant, SensorSource, TangentPlane, WheelRates,
};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{DifferentialRover, ImuErrors, RoverConfig, Seed, SensorErrors, SensorSuite};
use strapdown_world::{FloorPlan, Footprint, Lidar, LidarConfig, Scan, Scene};

const TICK: Micros = Micros(10_000);
/// Where the robot drives to, one after the other: along the corridor, into a room and out again, and into another one.
const PLACES: [[f64; 2]; 8] = [
    [5.5, 8.0],
    [3.8, 8.0],
    [3.8, 9.8],
    [3.8, 8.0],
    [5.5, 8.0],
    [5.5, 13.5],
    [3.0, 13.5],
    [2.0, 12.5],
];

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn position(pose: &PlanarPose) -> Vector2<f64> {
    Vector2::new(pose.north.get::<length::meter>(), pose.east.get::<length::meter>())
}

/// How fast the wheels turn on the way to `place`: the robot turns towards it, and drives on once it points there.
fn towards(place: Vector2<f64>, pose: &PlanarPose, drive: &DifferentialDrive) -> WheelRates {
    let way = Rotation2::new(-pose.heading.get::<angle::radian>()) * (place - position(pose));
    let angle = way.y.atan2(way.x);
    let speed = 0.5 * (1.0 - angle.abs()).max(0.0);
    drive.wheel_rates(
        Velocity::new::<velocity::meter_per_second>(speed),
        AngularVelocity::new::<angular_velocity::radian_per_second>((3.0 * angle).clamp(-1.5, 1.5)),
    )
}

/// Everything that is kept of the drive.
#[derive(Default)]
struct Drive {
    /// Where the robot was at the start of each scan, and the scan.
    scans: Vec<(PlanarPose, Scan)>,
    way: Vec<Vector2<f64>>,
    touched: bool,
    smallest_clearance: f64,
}

fn drive(scene: &Scene) -> Result<Drive, Box<dyn std::error::Error>> {
    let place = LatitudeLongitude {
        latitude: Angle::default(),
        longitude: Angle::default(),
    };
    let wheels = DifferentialDrive::new(meters(0.033), meters(0.16))?;
    let config = RoverConfig::new(TangentPlane::new(Geodetic::new(place, meters(0.0))?), wheels);
    let sensors = SensorSuite::new(SensorErrors::new(ImuErrors::bmi088()), Seed::single(1))?;
    let mut rover = DifferentialRover::new(config, sensors, Micros(0), scene.plan().start())?;

    // --8<-- [start:lidar]
    let mut lidar = Lidar::new(LidarConfig::small(), Seed::single(1))?;
    let outline = Footprint::Circle { radius: meters(0.15) };
    // --8<-- [end:lidar]
    let mut drive = Drive {
        smallest_clearance: f64::INFINITY,
        ..Drive::default()
    };
    let mut poses = Vec::new();
    let mut now = Micros(0);
    for place in PLACES.map(Vector2::from) {
        let is_far = |rover: &DifferentialRover| (position(&rover.pose()) - place).norm() > 0.1;
        while is_far(&rover) {
            rover.command(&towards(place, &rover.pose(), &wheels))?;
            now = Micros(now.0.saturating_add(TICK.0));
            // --8<-- [start:loop]
            rover.advance(now)?;
            let pose = rover.pose();
            lidar.observe(now, &pose, scene)?;
            while let Some(scan) = lidar.next_scan() {
                drive.scans.push((pose_at(&poses, scan.view().started_at), scan));
            }
            drive.touched |= scene.is_touched_by(&outline, &pose)?;
            // --8<-- [end:loop]
            while rover.next()?.is_some() {}
            poses.push((now, pose));
            drive.way.push(position(&pose));
            let clearance = scene.clearance(&pose).get::<length::meter>();
            drive.smallest_clearance = drive.smallest_clearance.min(clearance);
        }
    }
    Ok(drive)
}

/// Where the robot was at `time`. The poses are those of each tick.
fn pose_at(poses: &[(Micros, PlanarPose)], time: Micros) -> PlanarPose {
    let after = poses.iter().find(|(tick, _)| *tick >= time);
    after
        .or_else(|| poses.last())
        .map_or_else(PlanarPose::default, |(_, pose)| *pose)
}

/// The points of a scan, north and east, as if the robot had stood still at `pose` all the time.
fn points(pose: &PlanarPose, scan: &Scan) -> Vec<Vector2<f64>> {
    let axes = Rotation2::new(pose.heading.get::<angle::radian>());
    let view = scan.view();
    let points = view.beams().filter_map(|beam| beam.point());
    points.map(|point| position(pose) + axes * point).collect()
}

/// The scan during which the robot turned the most.
fn fastest_turn(scans: &[(PlanarPose, Scan)]) -> Option<&(PlanarPose, Scan)> {
    let pairs = scans.iter().zip(scans.iter().skip(1));
    let turns = pairs.map(|(scan, next)| (scan, (next.0.heading - scan.0.heading).abs()));
    turns
        .max_by(|(_, one), (_, other)| one.value.total_cmp(&other.value))
        .map(|(scan, _)| scan)
}

/// Draws the walls. Only the first is in the legend.
fn with_walls(figure: Figure, plan: &FloorPlan) -> Figure {
    let labels = std::iter::once("walls").chain(std::iter::repeat(""));
    plan.walls().iter().zip(labels).fold(figure, |figure, (wall, label)| {
        let ends = [wall.from, wall.to].map(|end| (end.y, end.x));
        figure.line(label, Color::Grey, ends)
    })
}

fn main() -> ExampleResult {
    let mut out = stdout().lock();
    // --8<-- [start:scene]
    let scene = Scene::new(FloorPlan::office()?);
    // --8<-- [end:scene]
    let drive = drive(&scene)?;
    writeln!(out, "{} scans of the {}", drive.scans.len(), scene.plan().name())?;
    let beams: usize = drive.scans.iter().map(|(_, scan)| scan.view().ranges.len()).sum();
    let seen: usize = drive
        .scans
        .iter()
        .map(|(_, scan)| scan.view().ranges.iter().flatten().count())
        .sum();
    writeln!(out, "{:.1}% of the beams came back", 100.0 * seen as f64 / beams as f64)?;
    writeln!(
        out,
        "the middle of the robot was never nearer to a wall than {:.2} m, and it touched {}",
        drive.smallest_clearance,
        if drive.touched { "one" } else { "none" }
    )?;
    let flat = |points: Vec<Vector2<f64>>| points.into_iter().map(|point| (point.y, point.x)).collect::<Vec<_>>();
    if wants_figure() {
        let figure = Figure::new("east (m)", "north (m)")
            .equal_axes()
            .legend(Corner::LowerRight);
        let mut figure =
            with_walls(figure, scene.plan()).line("way of the robot", Color::Blue, flat(drive.way.clone()));
        let scans = [
            ("a scan at the start", Color::Orange, drive.scans.first()),
            ("one while it turns", Color::Green, fastest_turn(&drive.scans)),
        ];
        for (label, color, scan) in scans {
            if let Some((pose, scan)) = scan {
                figure = figure.dots(label, color, flat(points(pose, scan)));
            }
        }
        writeln!(out, "wrote {}", figure.save("rooms")?.display())?;
    }
    Ok(())
}
