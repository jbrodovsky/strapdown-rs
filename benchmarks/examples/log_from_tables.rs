//! Makes a log from four CSV tables, for a flight whose track is known better than by the fixes that the filters get:
//!
//! - `imu.csv`: `time_s,gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z`, in rad/s and m/s^2, along the axes forward, right and down
//! - `fixes.csv`: `time_s,lat,lon,height,sigma_h,sigma_v,vn,ve,vd,sigma_vel`, in degrees, m and m/s
//! - `start.csv`: one row of `time_s,lat,lon,height,roll,pitch,heading`, in degrees and m, with the vehicle at rest
//!
//! The times are all in seconds on one clock. `cargo run --release --example log_from_tables -- <folder> <log.mcap>`

use std::error::Error;
use std::fs;
use std::path::Path;

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
use strapdown::{
    Body, Covariance, FixVelocity, Geodetic, GnssFix, ImuIncrement, LatitudeLongitude, Micros, Ned, RollPitchHeading,
    Rot, SensorEvent, SensorSample, StartBiases, StartSigmas, StartState, Vec3,
};
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_physics::VehicleId;

/// The longest time between two samples of the IMU that isn't a gap, in microseconds.
const LONGEST_STEP: u64 = 10_000;

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let (Some(folder), Some(output)) = (arguments.next(), arguments.next()) else {
        return Err("usage: log_from_tables <folder> <log.mcap>".into());
    };
    let folder = Path::new(&folder);
    let [row] = rows::<7>(&folder.join("start.csv"))?[..] else {
        return Err("start.csv needs one row".into());
    };
    let start = start(row)?;
    let mut events = imu(&rows(&folder.join("imu.csv"))?, start.time);
    for row in rows::<10>(&folder.join("fixes.csv"))? {
        events.push(fix(row)?);
    }
    events.retain(|event| event.measured_at > start.time);
    events.sort_by_key(|event| event.available_at);
    let mut log = LogWriter::create(Path::new(&output))?;
    log.write(VehicleId(0), &LogItem::Start(start))?;
    for event in events {
        log.write(VehicleId(0), &LogItem::Event(event))?;
    }
    log.finish()?;
    Ok(())
}

/// The numbers in the table at `path`, below its heading.
fn rows<const COLUMNS: usize>(path: &Path) -> Result<Vec<[f64; COLUMNS]>, Box<dyn Error>> {
    let text = fs::read_to_string(path)?;
    let row = |line: &str| {
        let numbers: Vec<f64> = line.split(',').map(str::parse).collect::<Result<_, _>>()?;
        numbers
            .try_into()
            .map_err(|_| format!("{}: not {COLUMNS} columns", path.display()).into())
    };
    text.lines().skip(1).map(row).collect()
}

fn micros(seconds: f64) -> Micros {
    Micros((seconds * 1e6).round() as u64)
}

fn place(latitude: f64, longitude: f64, height: f64) -> Result<Geodetic, strapdown::NavError> {
    let place = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(latitude),
        longitude: Angle::new::<angle::degree>(longitude),
    };
    Geodetic::new(place, Length::new::<length::meter>(height))
}

fn start([time, latitude, longitude, height, roll, pitch, heading]: [f64; 7]) -> Result<StartState, Box<dyn Error>> {
    let place = place(latitude, longitude, height)?;
    let [roll, pitch, heading] = [roll, pitch, heading].map(Angle::new::<angle::degree>);
    let attitude = Rot::<Body, Ned>::from_roll_pitch_heading(RollPitchHeading { roll, pitch, heading });
    Ok(StartState {
        time: micros(time),
        position: place.to_ecef(),
        velocity: Vec3::zeros(),
        attitude: place.ned_to_ecef() * attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: Length::new::<length::meter>(3.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.1),
            tilt: Angle::new::<angle::degree>(2.0),
            heading: Angle::new::<angle::degree>(6.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.3),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(0.01),
            // The log has neither sensor, but a filter that could use them asks for these.
            baro_bias: Length::new::<length::meter>(10.0),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(5.0),
        },
    })
}

/// What an IMU measured from one of the samples in `rows` to the next, from `start` on.
fn imu(rows: &[[f64; 7]], start: Micros) -> Vec<SensorEvent> {
    let mut events = Vec::new();
    let mut before = start;
    for [time, roll, pitch, yaw, forward, right, down] in rows {
        let time = micros(*time);
        let Some(interval) = time.since(before).filter(|interval| interval.0 > 0) else {
            continue;
        };
        let duration = interval.as_time();
        let sample = SensorSample::Imu(ImuIncrement {
            angle: Vec3::forward_right_down::<angular_velocity::radian_per_second>(*roll, *pitch, *yaw) * duration,
            velocity: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(*forward, *right, *down)
                * duration,
            interval,
        });
        let is_gap = interval.0 > LONGEST_STEP;
        events.push(SensorEvent {
            measured_at: if is_gap { before } else { time },
            available_at: time,
            sample: if is_gap {
                SensorSample::ImuGap { until: time }
            } else {
                sample
            },
        });
        before = time;
    }
    events
}

fn fix(row: [f64; 10]) -> Result<SensorEvent, Box<dyn Error>> {
    let [
        time,
        latitude,
        longitude,
        height,
        horizontal,
        vertical,
        north,
        east,
        down,
        speed,
    ] = row;
    let place = place(latitude, longitude, height)?;
    let time = micros(time);
    let velocity = Vec3::north_east_down::<velocity::meter_per_second>(north, east, down);
    Ok(SensorEvent {
        measured_at: time,
        available_at: time,
        sample: SensorSample::Gnss(GnssFix {
            position: place.to_ecef(),
            has_height: true,
            position_covariance: Covariance::from_standard_deviations::<length::meter>([
                horizontal, horizontal, vertical,
            ]),
            velocity: FixVelocity::Full {
                velocity: place.ned_to_ecef() * velocity,
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([speed; 3]),
            },
        }),
    })
}
