//! A robot stands in a corridor, and people walk past. Its lidar sees them.

use std::io::{Write, stdout};
use std::path::Path;

use strapdown::nalgebra::{Rotation2, Vector2};
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::{angle, length};
use strapdown::{Micros, PlanarPose};
use strapdown_examples::figure::{Color, Corner, Figure};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::Seed;
use strapdown_world::{Footprint, Lidar, LidarConfig, Scan, Scenario};

const TICK: Micros = Micros(10_000);
const DURATION: Micros = Micros(30_000_000);

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// The points of a scan as east and north, for a robot that stands still.
fn points(pose: &PlanarPose, scan: &Scan) -> Vec<(f64, f64)> {
    let place = Vector2::new(pose.north.get::<length::meter>(), pose.east.get::<length::meter>());
    let axes = Rotation2::new(pose.heading.get::<angle::radian>());
    let view = scan.view();
    let points = view.beams().filter_map(|beam| beam.point());
    points
        .map(|point| place + axes * point)
        .map(|point| (point.y, point.x))
        .collect()
}

fn main() -> ExampleResult {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/busy-office.toml");
    // --8<-- [start:scenario]
    let scenario = Scenario::load(file)?;
    let mut scene = scenario.scene(Seed::single(1))?;
    // --8<-- [end:scenario]
    let mut lidar = Lidar::new(LidarConfig::small(), Seed::single(1))?;
    let outline = Footprint::Circle { radius: meters(0.2) };
    let pose = PlanarPose {
        north: meters(5.5),
        east: meters(6.5),
        heading: Angle::default(),
    };

    let mut ways: Vec<Vec<(f64, f64)>> = scene.people().map(|_| Vec::new()).collect();
    let mut last_scan = None;
    let mut nearest = f64::INFINITY;
    let mut touches = 0_u32;
    for now in (TICK.0..=DURATION.0).step_by(10_000).map(Micros) {
        // --8<-- [start:step]
        scene.step(TICK, &outline, &pose)?;
        lidar.observe(now, &pose, &scene)?;
        let touched = scene.person_touched_by(&outline, &pose)?;
        // --8<-- [end:step]
        touches = touches.saturating_add(u32::from(touched.is_some()));
        while let Some(scan) = lidar.next_scan() {
            last_scan = Some(scan);
        }
        for (way, (place, radius)) in ways.iter_mut().zip(scene.people()) {
            way.push((place.y, place.x));
            let distance = (place - Vector2::new(5.5, 6.5)).norm() - radius.get::<length::meter>() - 0.2;
            nearest = nearest.min(distance);
        }
    }

    let mut out = stdout().lock();
    writeln!(
        out,
        "{} people for {:.0} s: the nearest came within {nearest:.2} m of the robot, and it was touched in {touches} steps",
        ways.len(),
        DURATION.as_seconds()
    )?;
    if wants_figure() {
        let mut figure = Figure::new("east (m)", "north (m)")
            .equal_axes()
            .legend(Corner::LowerRight);
        let labels = |label| std::iter::once(label).chain(std::iter::repeat(""));
        for (wall, label) in scene.plan().walls().iter().zip(labels("walls")) {
            figure = figure.line(label, Color::Grey, [wall.from, wall.to].map(|end| (end.y, end.x)));
        }
        for (way, label) in ways.into_iter().zip(labels("ways of the people")) {
            figure = figure.line(label, Color::Blue, way);
        }
        if let Some(scan) = &last_scan {
            figure = figure.dots("the last scan", Color::Orange, points(&pose, scan));
        }
        figure = figure.dots("the robot", Color::Red, [(6.5, 5.5)]);
        writeln!(out, "wrote {}", figure.save("people")?.display())?;
    }
    Ok(())
}
