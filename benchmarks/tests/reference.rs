//! Scores against a track that is known better than by the fixes.

use std::fs;
use std::path::{Path, PathBuf};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    Body, Covariance, FixVelocity, Geodetic, GnssFix, ImuIncrement, LatitudeLongitude, Micros, Ned, Position, Rot,
    SensorEvent, SensorSample, StartBiases, StartSigmas, StartState, Vec3,
};
use strapdown_benchmarks::contenders::CONTENDERS;
use strapdown_benchmarks::reference::{Reference, ReferenceScore, score_against};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_cli::score::Withhold;
use strapdown_physics::VehicleId;

const SECOND: u64 = 1_000_000;
/// How long the vehicle stands, in seconds.
const SECONDS: u64 = 200;

fn place(north: f64, east: f64) -> Geodetic {
    let origin = Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )
    .unwrap();
    let step = Vec3::<Ned, Position>::north_east_down::<length::meter>(north, east, 0.0);
    Geodetic::from_ecef(&(origin.to_ecef() + origin.ned_to_ecef() * step)).unwrap()
}

/// A log of a vehicle that stands level, with its nose to the north and the IMU at the origin. Its fixes are of
/// `antenna`, and `off` to the east of the truth, in metres.
fn write_log(name: &str, antenna: [f64; 2], off: f64) -> PathBuf {
    let origin = place(0.0, 0.0);
    let start = StartState {
        time: Micros(0),
        position: origin.to_ecef(),
        velocity: Vec3::zeros(),
        attitude: origin.ned_to_ecef() * Rot::<Body, Ned>::from_raw(Default::default()),
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(1.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1),
            tilt: Angle::new::<angle::radian>(0.02),
            heading: Angle::new::<angle::radian>(0.05),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(2e-3),
            baro_bias: Length::default(),
            mag_bias: MagneticFluxDensity::default(),
        },
    };
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("reference-{name}.mcap"));
    let mut log = LogWriter::create(&path).unwrap();
    log.write(VehicleId(0), &LogItem::Start(start)).unwrap();
    let mut write = |time: Micros, sample| {
        let event = SensorEvent {
            measured_at: time,
            available_at: time,
            sample,
        };
        log.write(VehicleId(0), &LogItem::Event(event)).unwrap();
    };
    for step in 1..=SECONDS * 100 {
        let time = Micros(step * SECOND / 100);
        write(
            time,
            SensorSample::Imu(ImuIncrement {
                angle: Vec3::zeros(),
                velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.098_062),
                interval: Micros(SECOND / 100),
            }),
        );
        if step % 100 == 0 {
            write(
                time,
                SensorSample::Gnss(GnssFix {
                    position: place(antenna[0], antenna[1] + off).to_ecef(),
                    has_height: true,
                    position_covariance: Covariance::from_standard_deviations::<length::meter>([0.5; 3]),
                    velocity: FixVelocity::Full {
                        velocity: Vec3::zeros(),
                        covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
                    },
                }),
            );
        }
    }
    log.finish().unwrap();
    path
}

/// The track of an antenna that stands at this place for the whole log, ten points a second.
fn write_track(name: &str, antenna: [f64; 2]) -> PathBuf {
    let place = place(antenna[0], antenna[1]);
    let latitude = place.latitude().get::<angle::degree>();
    let longitude = place.longitude().get::<angle::degree>();
    let mut table = "time_s,lat,lon,height\n".to_owned();
    for tenth in 0..SECONDS * 10 {
        table += &format!("{:.1},{latitude:.10},{longitude:.10},100.0\n", tenth as f64 / 10.0);
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("reference-{name}.csv"));
    fs::write(&path, table).unwrap();
    path
}

fn scores(name: &str, antenna: [f64; 2], off: f64, withhold: Withhold) -> Vec<(&'static str, ReferenceScore)> {
    let log = write_log(name, antenna, off);
    let lever_arm = Vec3::forward_right_down::<length::meter>(antenna[0], antenna[1], 0.0);
    let reference = Reference::read(&write_track(name, antenna), lever_arm).unwrap();
    let score = |contender: &strapdown_benchmarks::contenders::Contender| {
        let score = score_against(contender, &contender.documented_defaults, &log, withhold, &reference);
        (contender.name, score.unwrap())
    };
    CONTENDERS.iter().map(score).collect()
}

/// Fixes that are all 3 m off agree with each other, so a score by withheld fixes would be about zero.
#[test]
fn an_error_that_lasts_shows() {
    for (name, score) in scores("lasting", [0.0, 0.0], 3.0, Withhold::None) {
        assert_eq!((score.with_fixes.count, score.without_fixes.count), (800, 0), "{name}");
        if name != "EKF2" {
            assert!((score.with_fixes.median - 3.0).abs() < 0.3, "{name}: {score:?}");
        }
    }
}

/// EKF2 can't know its heading while it stands, so it is left out: with a wrong one, it turns the lever arm.
#[test]
fn the_antenna_may_be_away_from_the_imu() {
    for (name, score) in scores("lever-arm", [2.0, 1.0], 0.0, Withhold::None) {
        if name != "EKF2" {
            assert!(score.with_fixes.median < 0.3, "{name}: {score:?}");
        }
    }
}

#[test]
fn the_time_without_fixes_begins_a_second_after_the_last_one() {
    let withhold = Withhold::Outage {
        on: Micros(20 * SECOND),
        off: Micros(20 * SECOND),
    };
    // Withheld from 140 to 160 s and from 180 s on, and the last fixes before that are at 139 and 179 s. The point at
    // 160 s is compared before the fix of that time comes.
    let (_, score) = scores("outages", [0.0, 0.0], 0.0, withhold)[0];
    assert_eq!((score.with_fixes.count, score.without_fixes.count), (401, 399));
}

#[test]
fn a_table_that_makes_no_sense_is_refused() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reference-wrong.csv");
    for (table, why) in [
        ("time_s,lat,lon,height\n1.0,45.0,10.0\n", "not four numbers"),
        ("time_s,lat,lon,height\n-1.0,45.0,10.0,0.0\n", "not a time"),
        (
            "time_s,lat,lon,height\n2.0,45.0,10.0,0.0\n1.0,45.0,10.0,0.0\n",
            "order of time",
        ),
    ] {
        fs::write(&path, table).unwrap();
        let error = Reference::read(&path, Vec3::zeros()).unwrap_err();
        assert!(error.contains(why) && error.contains("reference-wrong.csv"), "{error}");
    }
}
