//! A robot on a plane that is nowhere on the Earth: what its sensors read, and how [`PlanarNavigator`] does with that.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, magnetic_flux_density, pressure, time, velocity};
use strapdown::{
    DifferentialDrive, Estimator, Geodetic, LatitudeLongitude, Micros, NavError, PlanarConfig, PlanarNavigator,
    PlanarPose, PlanarStart, Plant, SensorEvent, SensorSample, SensorSource, SourceId, TangentPlane, Vec3, earth_rate,
};
use strapdown_physics::{
    BaroErrors, DifferentialRover, GnssErrors, ImuErrors, MagErrors, OdometryErrors, PoseErrors, RangeErrors,
    ReadingErrors, RoverConfig, Seed, SensorErrors, SensorSuite, SimulatedPlant,
};

const TICK: Micros = Micros(10_000);
/// The standard gravity, in m/s^2.
const GRAVITY: f64 = 9.806_65;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn place(latitude: f64) -> TangentPlane {
    let place = LatitudeLongitude {
        latitude: degrees(latitude),
        longitude: degrees(0.0),
    };
    TangentPlane::new(Geodetic::new(place, meters(0.0)).unwrap())
}

fn drive() -> DifferentialDrive {
    DifferentialDrive::new(meters(0.033), meters(0.16)).unwrap()
}

/// A robot that points this many degrees to the right of the plane's first axis.
fn rover(plane: TangentPlane, errors: &SensorErrors, heading: f64) -> Result<DifferentialRover, NavError> {
    let config = RoverConfig {
        magnetic_field: Some(Vec3::north_east_down::<magnetic_flux_density::microtesla>(
            20.0, 0.0, 45.0,
        )),
        ..RoverConfig::new(plane, drive())
    };
    let pose = PlanarPose {
        heading: degrees(heading),
        ..PlanarPose::default()
    };
    DifferentialRover::new(config, SensorSuite::new(*errors, Seed::single(3))?, Micros(0), pose)
}

fn command(rover: &mut DifferentialRover, forward: f64, turn_rate: f64) {
    let forward = Velocity::new::<velocity::meter_per_second>(forward);
    let turn_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(turn_rate);
    rover.command(&drive().wheel_rates(forward, turn_rate)).unwrap();
}

fn events(rover: &mut DifferentialRover) -> Vec<SensorEvent> {
    std::iter::from_fn(|| rover.next().unwrap()).collect()
}

/// The turn rates and specific forces that an IMU without errors reads in the next second.
fn read_imu(rover: &mut DifferentialRover) -> Vec<(Vector3<f64>, Vector3<f64>)> {
    let mut read = Vec::new();
    for _ in 0..100 {
        rover.advance(Micros(rover.time().0.saturating_add(TICK.0))).unwrap();
        for event in events(rover) {
            if let SensorSample::Imu(sample) = event.sample {
                let seconds = sample.interval.as_seconds();
                read.push((sample.angle.si() / seconds, sample.velocity.si() / seconds));
            }
        }
    }
    assert_eq!(read.len(), 100);
    read
}

/// A sensor without errors that measures at every tick.
fn exact<Q: Default>(limit: Q) -> ReadingErrors<Q> {
    ReadingErrors {
        noise: Q::default(),
        bias: Q::default(),
        bias_time_constant: Time::new::<time::second>(1.0),
        limit,
        interval: TICK,
        first_at: Micros(0),
        delay: Micros(0),
    }
}

/// Planes at the origin of their frame, and far from it.
fn local_planes() -> [TangentPlane; 2] {
    let far = Vec3::earth_fixed::<length::kilometer>(500.0, 4_600.0, 0.1);
    [TangentPlane::local(), TangentPlane::local_at(far).unwrap()]
}

#[test]
fn an_imu_at_rest_feels_standard_gravity_and_no_turn() {
    for plane in local_planes() {
        for heading in [0.0, 130.0] {
            let mut rover = rover(plane, &SensorErrors::new(ImuErrors::perfect()), heading).unwrap();
            for (rate, force) in read_imu(&mut rover) {
                assert_eq!(rate, Vector3::zeros());
                assert!((force - Vector3::new(0.0, 0.0, -GRAVITY)).norm() < 1e-12, "{force}");
            }
        }
    }
}

#[test]
fn an_imu_that_drives_a_circle_feels_only_that() {
    let mut rover = rover(TangentPlane::local(), &SensorErrors::new(ImuErrors::perfect()), 0.0).unwrap();
    command(&mut rover, 0.4, 0.5);
    // The wheels need a while to get to their speed.
    let (rate, force) = [(); 5]
        .map(|()| read_imu(&mut rover))
        .last()
        .and_then(|second| second.last())
        .copied()
        .unwrap();
    assert!((rate - Vector3::new(0.0, 0.0, 0.5)).norm() < 1e-9, "{rate}");
    assert!((force - Vector3::new(0.0, 0.2, -GRAVITY)).norm() < 1e-9, "{force}");
}

/// Its axes can be those of a local plane, but it is a place on the Earth.
#[test]
fn the_south_pole_turns_with_the_earth() {
    let mut rover = rover(place(-90.0), &SensorErrors::new(ImuErrors::perfect()), 0.0).unwrap();
    let turning = earth_rate().si().z;
    for (rate, force) in read_imu(&mut rover) {
        assert!((rate - Vector3::new(0.0, 0.0, turning)).norm() < 1e-12, "{rate}");
        assert!((-9.84..-9.82).contains(&force.z), "{force}");
    }
}

#[test]
fn the_other_sensors_measure_along_the_axes_of_the_plane() {
    let microteslas = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>;
    let hectopascals = Pressure::new::<pressure::hectopascal>;
    let mag: MagErrors = exact(microteslas(200.0));
    let baro: BaroErrors = exact(hectopascals(1_250.0));
    let range: RangeErrors = exact(meters(10.0));
    let pose = PoseErrors {
        source: SourceId(1),
        position: meters(0.0),
        heading: Some(degrees(0.0)),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.5, 0.0, -0.3),
        interval: TICK,
        first_at: Micros(0),
        delay: Micros(0),
    };
    let errors = SensorErrors {
        mag: Some(mag),
        baro: Some(baro),
        range: Some(range),
        pose: Some(pose),
        ..SensorErrors::new(ImuErrors::perfect())
    };
    for plane in local_planes() {
        let mut rover = rover(plane, &errors, 90.0).unwrap();
        let mut seen = 0;
        for event in events(&mut rover) {
            seen += 1;
            match event.sample {
                SensorSample::Mag(sample) => {
                    let expected = Vector3::new(0.0, -20.0, 45.0) * 1e-6;
                    assert!((sample.field.si() - expected).norm() < 1e-15, "{sample:?}");
                }
                SensorSample::Baro(sample) => {
                    assert!(
                        (sample.pressure - hectopascals(1_013.25)).value.abs() < 1e-6,
                        "{sample:?}"
                    );
                }
                SensorSample::Range(sample) => assert_eq!(sample.distance, meters(0.0)),
                SensorSample::Heading(fix) => {
                    assert!((fix.heading - degrees(90.0)).value.abs() < 1e-12, "{fix:?}");
                }
                SensorSample::Position(fix) => {
                    let camera = plane.to_local(&fix.position).si() - Vector3::new(0.0, 0.5, -0.3);
                    assert!(camera.norm() < 1e-8, "{fix:?}");
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(seen, 5);
    }
}

#[test]
fn a_gnss_receiver_is_refused() {
    let errors = SensorErrors {
        gnss: Some(GnssErrors::single_frequency()),
        ..SensorErrors::new(ImuErrors::perfect())
    };
    assert!(rover(place(45.0), &errors, 0.0).is_ok());
    for plane in local_planes() {
        let what = "gnss receiver: the vehicle is nowhere on the Earth";
        assert_eq!(rover(plane, &errors, 0.0).err(), Some(NavError::Invalid { what }));
    }
}

fn wheels_and_ceiling() -> SensorErrors {
    let speed = Velocity::new::<velocity::meter_per_second>;
    SensorErrors {
        odometry: [
            Some(OdometryErrors {
                source: SourceId(1),
                forward: Some(speed(0.01)),
                right: Some(speed(0.01)),
                turn_rate: Some(AngularVelocity::new::<angular_velocity::radian_per_second>(0.05)),
                speed_scale: 0.005,
                turn_scale: 0.005,
                interval: Micros(20_000),
                first_at: Micros(0),
                delay: Micros(0),
            }),
            None,
        ],
        pose: Some(PoseErrors {
            source: SourceId(2),
            position: meters(0.005),
            heading: Some(degrees(0.5)),
            lever_arm: Vec3::zeros(),
            interval: Micros(100_000),
            first_at: Micros(0),
            delay: Micros(30_000),
        }),
        ..SensorErrors::new(ImuErrors::bmi088())
    }
}

/// Drives for 20 s with a navigator, and gives where the robot is and where the navigator says that it is.
fn navigate(plane: TangentPlane, errors: &SensorErrors, has_imu: bool) -> (PlanarPose, PlanarPose) {
    let mut rover = rover(plane, errors, 0.0).unwrap();
    let start = PlanarStart {
        time: Micros(0),
        pose: PlanarPose::default(),
        position_sigma: meters(0.01),
        heading_sigma: degrees(1.0),
    };
    let mut navigator = PlanarNavigator::new(PlanarConfig::new(plane), start).unwrap();
    for now in (0..=20_000_000).step_by(10_000).skip(1).map(Micros) {
        command(&mut rover, 0.4, 0.6 * (now.as_seconds() * 0.3).sin());
        rover.advance(now).unwrap();
        for event in events(&mut rover) {
            if matches!(event.sample, SensorSample::Imu(_)) && !has_imu {
                continue;
            }
            navigator.handle(&event, &mut |_| {}).unwrap();
        }
        navigator.advance(now).unwrap();
    }
    (rover.pose(), navigator.pose())
}

fn distance(first: PlanarPose, second: PlanarPose) -> f64 {
    (first.north - second.north)
        .value
        .hypot((first.east - second.east).value)
}

#[test]
fn a_robot_finds_its_way_without_the_earth() {
    for plane in local_planes() {
        let (truth, found) = navigate(plane, &wheels_and_ceiling(), true);
        assert!(distance(found, truth) < 0.01, "{found:?} {truth:?}");
    }
}

/// Without an IMU: that one feels the turning of the Earth.
#[test]
fn the_same_wheels_lead_to_the_same_place_as_on_the_earth() {
    let wheels = SensorErrors {
        pose: None,
        ..wheels_and_ceiling()
    };
    let (truth, on_earth) = navigate(place(45.0), &wheels, false);
    for plane in local_planes() {
        let (same_truth, found) = navigate(plane, &wheels, false);
        assert_eq!(same_truth, truth);
        assert!(distance(found, on_earth) < 1e-9, "{found:?} {on_earth:?}");
        assert!((found.heading - on_earth.heading).value.abs() < 1e-9);
    }
}
