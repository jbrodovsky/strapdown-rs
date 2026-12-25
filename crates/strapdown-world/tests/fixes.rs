//! Motion capture and tags against a robot whose pose is known.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, Length, Time};
use strapdown::uom::si::{angle, length, time};
use strapdown::{Geodetic, HeadingFix, LatitudeLongitude, Micros, PlanarPose, PositionFix, SensorSample, TangentPlane};
use strapdown_physics::Seed;
use strapdown_world::{
    FloorPlan, Hiding, MotionCapture, MotionCaptureConfig, Scene, Tag, TagCamera, TagCameraConfig, Wall,
};

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

/// Metres north and east, and degrees.
fn pose(north: f64, east: f64, heading: f64) -> PlanarPose {
    PlanarPose {
        north: meters(north),
        east: meters(east),
        heading: Angle::new::<angle::degree>(heading),
    }
}

fn plane() -> TangentPlane {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    TangentPlane::new(Geodetic::new(place, meters(100.0)).unwrap())
}

/// The position and the heading that a sensor gave at one time.
type Fix = (PositionFix, HeadingFix);

/// How far off the position is, north and east in metres, and the heading in degrees.
fn error((position, heading): &Fix, truth: &PlanarPose) -> (Vector2<f64>, f64) {
    let turned = strapdown::nalgebra::Rotation3::from_euler_angles(0.0, 0.0, truth.heading.value);
    let place = plane().to_local(&position.position).si() - turned * position.lever_arm.si();
    let off = heading.heading.value - truth.heading.value;
    (
        place.xy() - Vector2::new(truth.north.value, truth.east.value),
        off.sin().atan2(off.cos()).to_degrees(),
    )
}

// Tags.

/// In the origin, and faces north.
fn tag() -> Tag {
    Tag {
        place: PlanarPose::default(),
        size: meters(0.2),
    }
}

/// A wall from west to east with the tag in the middle.
fn wall() -> Scene {
    let wall = |from: [f64; 2], to: [f64; 2]| Wall {
        from: from.into(),
        to: to.into(),
    };
    let walls = vec![
        wall([0.0, -10.0], [0.0, 10.0]),
        // A pillar, which hides the tag from behind it.
        wall([1.0, 2.0], [1.0, 3.0]),
    ];
    Scene::new(FloorPlan::new("a wall", PlanarPose::default(), walls).unwrap())
}

/// Whatever is found, however ambiguous.
fn takes_all() -> TagCameraConfig {
    TagCameraConfig {
        largest_ambiguity: 1.0,
        delay: Micros(0),
        ..TagCameraConfig::small()
    }
}

/// What a camera that looks at the tag from the same place finds in `count` pictures.
fn look(config: TagCameraConfig, robot: &PlanarPose, count: u64, seed: u64) -> Vec<Fix> {
    let mut camera = TagCamera::new(config, plane(), vec![tag()], Seed::single(seed)).unwrap();
    let mut fixes = Vec::new();
    for picture in 0..count {
        camera
            .observe(Micros(picture.saturating_mul(100_000)), robot, &wall())
            .unwrap();
        while let Some(event) = camera.next_event() {
            let SensorSample::Position(position) = event.sample else {
                panic!("not a position")
            };
            let SensorSample::Heading(heading) = camera.next_event().unwrap().sample else {
                panic!("not a heading")
            };
            fixes.push((position, heading));
        }
    }
    fixes
}

/// A robot this far from the tag, seen at this angle from straight ahead of it, that looks at the tag.
fn robot_at(distance: f64, slant: f64) -> PlanarPose {
    let (sin, cos) = slant.to_radians().sin_cos();
    pose(distance * cos, distance * sin, 180.0 + slant)
}

#[test]
fn a_tag_gives_the_pose_and_says_how_good_it_is() {
    for (distance, slant) in [(1.0, 40.0), (1.5, -50.0), (2.0, 60.0)] {
        // The camera sits ahead of the middle of the robot, and looks a little to the left.
        let config = TagCameraConfig {
            mounting: pose(0.1, 0.05, -10.0),
            ..takes_all()
        };
        let robot = robot_at(distance, slant);
        let fixes = look(config, &robot, 2_000, 1);
        assert_eq!(fixes.len(), 2_000);
        let (mut place, mut turn) = (0.0, 0.0);
        for fix in &fixes {
            let (off, turned) = error(fix, &robot);
            let covariance = fix.0.covariance.si().fixed_view::<2, 2>(0, 0).into_owned();
            place += (off.transpose() * covariance.try_inverse().unwrap() * off).x / 2.0 / 2_000.0;
            turn += (turned / fix.1.sigma.get::<angle::degree>()).powi(2) / 2_000.0;
        }
        assert!(
            (place - 1.0).abs() < 0.1 && (turn - 1.0).abs() < 0.1,
            "{distance}: {place}, {turn}"
        );
    }
}

/// The root of the mean square of how far the position is off, in metres.
fn spread(distance: f64, slant: f64) -> f64 {
    let config = TagCameraConfig {
        smallest_tag: 4.0,
        ..takes_all()
    };
    let robot = robot_at(distance, slant);
    let mut squares: Vec<_> = look(config, &robot, 500, 2)
        .iter()
        .map(|fix| error(fix, &robot).0.norm_squared())
        .collect();
    // Without those that were taken the wrong way round.
    squares.sort_by(f64::total_cmp);
    let half = &squares[..squares.len() / 2];
    (half.iter().sum::<f64>() / half.len() as f64).sqrt()
}

#[test]
fn a_tag_gets_worse_with_the_distance() {
    let [near, middle, far] = [1.0, 2.0, 4.0].map(|distance| spread(distance, 50.0));
    assert!(middle > 2.5 * near && far > 2.5 * middle, "{near}, {middle}, {far}");
}

#[test]
fn a_tag_is_only_there_when_the_camera_sees_it() {
    let sees = |robot: PlanarPose| !look(takes_all(), &robot, 1, 1).is_empty();
    assert!(sees(robot_at(2.0, 0.0)));
    // Too small, nearly from the side, and from behind the wall.
    assert!(!sees(robot_at(9.0, 0.0)));
    assert!(!sees(robot_at(2.0, 80.0)));
    assert!(!sees(pose(-2.0, 0.0, 0.0)));
    // Beside the picture, and behind the robot.
    assert!(!sees(pose(2.0, 0.0, 150.0)));
    assert!(!sees(pose(2.0, 0.0, 0.0)));
    // Behind the pillar.
    let hidden = pose(2.0, 5.0, (-5.0_f64).atan2(-2.0).to_degrees());
    assert!(!sees(hidden));
    assert!(sees(pose(2.0, 1.0, 200.0)));
}

/// How many of 1000 fixes take the tag the wrong way round, and how many fixes there are.
fn count_wrong(largest_ambiguity: f64, distance: f64) -> (usize, usize) {
    let config = TagCameraConfig {
        largest_ambiguity,
        ..takes_all()
    };
    let robot = robot_at(distance, 25.0);
    let fixes = look(config, &robot, 1_000, 3);
    // The right explanation is off by a few degrees, and the wrong one by about 50.
    let is_wrong = |fix: &&Fix| error(fix, &robot).1.abs() > 30.0;
    (fixes.iter().filter(is_wrong).count(), fixes.len())
}

#[test]
fn a_flat_tag_is_now_and_then_taken_the_wrong_way_round() {
    let (near, _) = count_wrong(1.0, 1.0);
    let (far, all) = count_wrong(1.0, 4.0);
    assert_eq!((near, all), (0, 1_000));
    assert!((100..500).contains(&far), "{far}");
    // Those that are ambiguous can be dropped. That costs most of the right ones too.
    let (wrong, left) = count_wrong(0.2, 4.0);
    assert!(wrong * 5 < far && left < 700, "{wrong} of {left}");
}

#[test]
fn the_same_seed_gives_the_same_fixes() {
    let robot = robot_at(2.0, 30.0);
    assert_eq!(look(takes_all(), &robot, 5, 4), look(takes_all(), &robot, 5, 4));
    assert_ne!(look(takes_all(), &robot, 5, 4), look(takes_all(), &robot, 5, 5));
}

#[test]
fn unusable_cameras_and_tags_are_refused() {
    let refused = |change: fn(&mut TagCameraConfig, &mut Tag)| {
        let (mut config, mut tag) = (TagCameraConfig::small(), tag());
        change(&mut config, &mut tag);
        TagCamera::new(config, plane(), vec![tag], Seed::single(1)).is_err()
    };
    assert!(!refused(|_, _| {}));
    assert!(refused(|config, _| config.interval = Micros(0)));
    assert!(refused(|config, _| config.corner_noise = 0.0));
    assert!(refused(|config, _| config.largest_ambiguity = f64::NAN));
    assert!(refused(|config, _| config.mounting.north *= f64::NAN));
    assert!(refused(|_, tag| tag.size *= 0.0));
    assert!(refused(|_, tag| tag.place.heading *= f64::NAN));
}

// Motion capture.

/// Motion capture of a square of 4 m around the origin.
fn cameras(config: MotionCaptureConfig, seed: u64) -> MotionCapture {
    MotionCapture::new(config, plane(), Seed::single(seed)).unwrap()
}

fn volume() -> MotionCaptureConfig {
    MotionCaptureConfig::new([meters(-2.0); 2], [meters(2.0); 2])
}

/// The times in seconds at which something was seen of a robot that stands still.
fn seen_at(config: MotionCaptureConfig, robot: &PlanarPose, seconds: u64) -> Vec<f64> {
    let mut cameras = cameras(config, 1);
    let mut times = Vec::new();
    for step in 0..seconds.saturating_mul(100) {
        let now = Micros(step.saturating_mul(10_000));
        cameras.observe(now, robot).unwrap();
        while let Some(event) = cameras.next_event() {
            assert_eq!(event.available_at.since(event.measured_at), Some(config.delay));
            assert!(event.available_at <= now);
            if matches!(event.sample, SensorSample::Position(_)) {
                times.push(event.measured_at.as_seconds());
            }
        }
    }
    times
}

#[test]
fn motion_capture_has_its_pace_and_its_volume() {
    let config = MotionCaptureConfig {
        interval: Micros(20_000),
        delay: Micros(30_000),
        ..volume()
    };
    // The last one is still on its way.
    let times = seen_at(config, &pose(1.9, -1.9, 0.0), 10);
    assert_eq!(times.len(), 499);
    assert_eq!(seen_at(config, &pose(2.1, 0.0, 0.0), 1).len(), 0);
    assert_eq!(seen_at(config, &pose(0.0, -2.1, 0.0), 1).len(), 0);
    // It is the marker that has to be in the volume.
    let ahead = MotionCaptureConfig {
        mounting: pose(0.2, 0.0, 0.0),
        ..config
    };
    assert_eq!(seen_at(ahead, &pose(1.9, 0.0, 0.0), 1).len(), 0);
    assert_eq!(seen_at(ahead, &pose(2.1, 0.0, 180.0), 1).len(), 49);
}

#[test]
fn motion_capture_loses_a_hidden_robot_for_a_while() {
    let seconds = Time::new::<time::second>;
    let config = MotionCaptureConfig {
        hiding: Some(Hiding {
            seen_for: seconds(3.0),
            hidden_for: seconds(1.0),
        }),
        ..volume()
    };
    let times = seen_at(config, &pose(0.0, 0.0, 0.0), 4_000);
    // It is hidden for a quarter of the time.
    let share = times.len() as f64 / 400_000.0;
    assert!((share - 0.75).abs() < 0.03, "{share}");
    // Each time for a second on average.
    let gaps: Vec<_> = times
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .filter(|gap| *gap > 0.015)
        .collect();
    let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
    assert!((mean - 1.0).abs() < 0.12 && gaps.len() > 900, "{mean}, {}", gaps.len());
}

#[test]
fn unusable_motion_capture_is_refused() {
    let refused = |change: fn(&mut MotionCaptureConfig)| {
        let mut config = volume();
        change(&mut config);
        MotionCapture::new(config, plane(), Seed::single(1)).is_err()
    };
    assert!(!refused(|_| {}));
    assert!(refused(|config| config.interval = Micros(0)));
    assert!(refused(|config| config.position_noise *= 0.0));
    assert!(refused(|config| config.north_east = config.south_west));
    assert!(refused(|config| {
        config.hiding = Some(Hiding {
            seen_for: Time::default(),
            hidden_for: Time::default(),
        });
    }));
    let mut cameras = cameras(volume(), 1);
    assert!(cameras.observe(Micros(0), &pose(f64::NAN, 0.0, 0.0)).is_err());
}
