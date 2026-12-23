//! How an INS without any other sensor drifts, for one error at a time.

use std::io::{Write, stdout};

use strapdown::nalgebra::UnitQuaternion;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity};
use strapdown::uom::si::{acceleration, angular_velocity, length};
use strapdown::{
    AngularRate, Body, ImuIncrement, LinearAcceleration, Micros, Motion, Ned, RollPitchHeading, Rot, Vec3, gravity,
    mechanize,
};
use strapdown_examples::figure::{Color, Figure};
use strapdown_examples::setup::{IMU_INTERVAL, degrees, place};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{PrescribedMotion, Stationary};

const DURATION: Micros = Micros(60_000_000);

/// What is wrong with an otherwise perfect INS.
struct Fault {
    name: &'static str,
    color: Color,
    accel_bias: Vec3<Body, LinearAcceleration>,
    gyro_bias: Vec3<Body, AngularRate>,
    tilt: Rot<Ned, Ned>,
    /// The error that the textbook expects after so many seconds, in metres.
    expected: Box<dyn Fn(f64) -> f64>,
}

/// The three faults, on a vehicle where gravity is `g`, in m/s^2.
fn faults(g: f64) -> [Fault; 3] {
    let accel = Acceleration::new::<acceleration::meter_per_second_squared>(0.03).value;
    let gyro = AngularVelocity::new::<angular_velocity::degree_per_second>(100.0 / 3600.0).value;
    let tilt = degrees(0.1);
    let pitched = UnitQuaternion::from_euler_angles(0.0, tilt.value, 0.0);
    [
        Fault {
            name: "accelerometer bias, 0.03 m/s²",
            color: Color::Blue,
            accel_bias: Vec3::from_si([accel, 0.0, 0.0].into()),
            gyro_bias: Vec3::zeros(),
            tilt: Rot::identity(),
            expected: Box::new(move |t| accel * t * t / 2.0),
        },
        Fault {
            name: "tilt at the start, 0.1°",
            color: Color::Orange,
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            tilt: Rot::from_raw(pitched),
            expected: Box::new(move |t| g * tilt.value * t * t / 2.0),
        },
        Fault {
            name: "gyroscope bias, 100°/h",
            color: Color::Green,
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::from_si([0.0, gyro, 0.0].into()),
            tilt: Rot::identity(),
            expected: Box::new(move |t| g * gyro * t * t * t / 6.0),
        },
    ]
}

/// How far the INS is from a vehicle that stands still, after each half second, in metres.
fn drift(vehicle: &PrescribedMotion<Stationary>, fault: &Fault) -> Result<Vec<(f64, f64)>, strapdown::NavError> {
    let axes = place()?.ned_to_ecef();
    let mut errors = vec![(0.0, 0.0)];
    // --8<-- [start:coast]
    let truth = vehicle.truth(Micros(0));
    let mut state = truth;
    state.attitude = axes * (fault.tilt * (axes.inverse() * truth.attitude));
    let mut previous = None;
    let mut time = Micros(0);
    while time < DURATION {
        let end = Micros(time.0.saturating_add(IMU_INTERVAL.0));
        let perfect = vehicle.increment(time, end);
        let sample = ImuIncrement {
            angle: perfect.angle + fault.gyro_bias * perfect.interval.as_time(),
            velocity: perfect.velocity + fault.accel_bias * perfect.interval.as_time(),
            ..perfect
        };
        state = mechanize(&state, &Motion::corrected(previous.as_ref(), &sample));
        previous = Some(sample);
        time = end;
        // --8<-- [end:coast]
        if time.0.is_multiple_of(500_000) {
            let error = (state.position - truth.position).norm();
            errors.push((time.as_seconds(), error.get::<length::meter>()));
        }
    }
    Ok(errors)
}

fn main() -> ExampleResult {
    let place = place()?;
    let g = gravity(&place.to_ecef()).si().norm();
    let vehicle = PrescribedMotion::new(
        place,
        Stationary {
            attitude: RollPitchHeading::default(),
        },
    );
    let mut figure = Figure::new("time (s)", "position error (m)");
    let mut out = stdout().lock();
    writeln!(out, "{:<32}{:>20}{:>16}", "", "off after 60 s (m)", "expected (m)")?;
    for fault in faults(g) {
        let errors = drift(&vehicle, &fault)?;
        let (time, error) = errors.last().copied().unwrap_or_default();
        writeln!(out, "{:<32}{error:>20.1}{:>16.1}", fault.name, (fault.expected)(time))?;
        figure = figure.line(fault.name, fault.color, errors);
    }
    if wants_figure() {
        writeln!(out, "wrote {}", figure.save("coasting")?.display())?;
    }
    Ok(())
}
