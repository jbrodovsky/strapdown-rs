//! A simulated x500 that hovers on the state that an INS estimates, for the program that closes the loop.
//!
//! The controller is as simple as one can be that holds a quadrotor in the wind. It is here to show the loop, not to be
//! flown.

use std::error::Error;

use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{Matrix3, Rotation3, SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{AngularVelocity, Force, Length, MagneticFluxDensity, Pressure, Time};
use strapdown::uom::si::{angular_velocity, force, length, magnetic_flux_density, mass, pressure, time, velocity};
use strapdown::{
    Estimator, Ins, InsConfig, Ltp, MagneticField, Micros, NavError, NavSolution, NavState15, NavState19, Ned, Plant,
    Position, RollPitchHeading, Rot, SensorSample, SensorSource, StartSigmas, StartState, TangentPlane, Vec3,
    earth_rate, gravity,
};
use strapdown_physics::{
    BaroErrors, BodyState, Earth, Environment, FlightDynamics, GnssErrors, MagErrors, Multirotor, Seed, SensorErrors,
    SensorSuite, Simulator, SimulatorConfig, Wind,
};

use crate::setup::{gnss_errors, imu_errors, ins_config, meters, place, start_near, start_sigmas};

/// The time from one IMU sample to the next, and from one command to the next.
pub const SAMPLE: Micros = Micros(4_000);

/// The simulated world: an x500, its sensors and the wind.
pub type World = Simulator<Multirotor, 4>;

/// An INS that also uses a barometer and a magnetometer.
pub type Navigation = Ins<Ekf<NavState19<f64>>, f64, 4, 19>;

/// The commanded speeds of the four rotors.
pub type RotorSpeeds = [AngularVelocity; 4];

/// The plane above which the vehicle flies. It touches the Earth at the [`place`].
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn plane() -> Result<TangentPlane, NavError> {
    Ok(TangentPlane::new(place()?))
}

/// The place to hover at: 50 m above the [`place`].
pub fn target() -> Vec3<Ltp, Position> {
    Vec3::north_east_down::<length::meter>(0.0, 0.0, -50.0)
}

fn magnetic_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}

/// Usual sensors for a small multirotor.
fn sensor_errors() -> SensorErrors {
    let baro = BaroErrors {
        noise: Pressure::new::<pressure::pascal>(2.0),
        bias: Pressure::new::<pressure::pascal>(500.0),
        bias_time_constant: Time::new::<time::hour>(24.0),
        limit: Pressure::new::<pressure::pascal>(125_000.0),
        interval: Micros(40_000),
        first_at: Micros(1_000),
        delay: Micros(0),
    };
    let mag = MagErrors {
        noise: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.5),
        bias: start_sigmas().mag_bias,
        bias_time_constant: Time::new::<time::hour>(1_000.0),
        limit: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(4_900.0),
        interval: Micros(100_000),
        first_at: Micros(3_000),
        delay: Micros(0),
    };
    SensorErrors {
        gnss: Some(GnssErrors {
            first_at: Micros(1_002_000),
            ..gnss_errors()
        }),
        baro: Some(baro),
        mag: Some(mag),
        ..SensorErrors::new(imu_errors())
    }
}

// --8<-- [start:world]
/// An x500 in the air at the [`target`] with its nose to the north, in a wind of 5 m/s.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn world(seed: u64) -> Result<World, Box<dyn Error>> {
    let plane = plane()?;
    let attitude = plane.axes() * Rot::from_roll_pitch_heading(RollPitchHeading::default());
    let at_rest = BodyState {
        position: plane.to_ecef(&target()),
        velocity: Vec3::zeros(),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    };
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Steady(Vec3::north_east_down::<velocity::meter_per_second>(3.0, -4.0, 0.0)),
        magnetic_field: magnetic_field(),
    };
    let x500 = Multirotor::x500()?;
    let hover = hover_speed(&x500, &at_rest.position);
    let turning = SVector::repeat(hover.get::<angular_velocity::radian_per_second>());
    let dynamics = FlightDynamics::new(x500, environment, at_rest, turning, Micros(0));
    let sensors = SensorSuite::new(sensor_errors(), Seed::single(seed))?;
    Ok(Simulator::new(
        dynamics,
        sensors,
        [hover; 4],
        SimulatorConfig::default(),
    )?)
}
// --8<-- [end:world]

/// The speed at which the four rotors carry the weight of `vehicle` at `position`.
fn hover_speed(vehicle: &Multirotor, position: &Vec3<strapdown::Ecef, Position>) -> AngularVelocity {
    let weight = vehicle.mass.mass() * gravity(position).norm();
    vehicle.rotors.max_speed * (weight / (vehicle.rotors.max_thrust * 4.0)).value.sqrt()
}

/// An INS that starts a little beside the true state of `world`.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn navigation(world: &World) -> Result<Navigation, Box<dyn Error>> {
    let truth = world.state();
    let state = NavState15::new(truth.position, truth.velocity, truth.attitude);
    let start = StartState {
        // The bias of the barometer: 500 Pa.
        sigmas: StartSigmas {
            baro_bias: meters(42.0),
            ..start_sigmas()
        },
        ..start_near(&state, world.time())?
    };
    // --8<-- [start:filter]
    let filter: Ekf<NavState19<f64>> =
        Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
    let config = InsConfig {
        magnetic_field: Some(magnetic_field()),
        ..ins_config()
    };
    let ins = Ins::new(filter, start.time, config)?;
    // --8<-- [end:filter]
    Ok(ins)
}

/// Holds an x500 at the [`target`], with its nose to the north.
#[derive(Clone, Debug)]
pub struct HoverController {
    vehicle: Multirotor,
    plane: TangentPlane,
    /// How fast it turned during the last IMU sample, in rad/s along the axes of the body.
    rate: Vector3<f64>,
    /// The integral of the distance from the target, in m s. It carries the force against the wind.
    offset: Vector3<f64>,
}

impl HoverController {
    /// A controller for a vehicle that is at rest.
    ///
    /// # Errors
    ///
    /// None in practice: the numbers are good.
    pub fn new() -> Result<Self, NavError> {
        Ok(Self {
            vehicle: Multirotor::x500()?,
            plane: plane()?,
            rate: Vector3::zeros(),
            offset: Vector3::zeros(),
        })
    }

    /// The speeds of the rotors for the next [`SAMPLE`], from what the navigation makes of the sensors.
    pub fn step(&mut self, solution: &NavSolution, sample: &SensorSample) -> RotorSpeeds {
        if let SensorSample::Imu(increment) = sample {
            let bias = solution.gyro_bias.si();
            self.rate = increment.angle.si() / increment.interval.as_seconds() - bias;
        }
        let to_plane = self.plane.axes().inverse();
        let attitude = (to_plane * solution.attitude).raw().to_rotation_matrix();
        let force = self.force(solution);
        let up = -(attitude * Vector3::z());
        self.rotor_speeds(force.dot(&up), self.torque(&attitude, force))
    }

    /// The force that brings the vehicle to the target, in N to the north, to the east and down.
    fn force(&mut self, solution: &NavSolution) -> Vector3<f64> {
        let distance = target().si() - self.plane.to_local(&solution.position).si();
        let velocity = (self.plane.axes().inverse() * solution.velocity).si().to_owned();
        self.offset += distance * SAMPLE.as_seconds();
        let acceleration = distance.cap_magnitude(3.0) + self.offset.cap_magnitude(10.0) * 0.2 - velocity * 1.8;
        let weight = Vector3::z() * gravity(&solution.position).si().norm();
        (acceleration - weight) * self.vehicle.mass.mass().get::<mass::kilogram>()
    }

    /// The torque that turns the up axis of the body along `force`, and its nose to the north, in N m.
    fn torque(&self, attitude: &Rotation3<f64>, force: Vector3<f64>) -> Vector3<f64> {
        let down = -force.normalize();
        let right = down.cross(&Vector3::x()).normalize();
        let axes = Matrix3::from_columns(&[right.cross(&down), right, down]);
        let wanted = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(axes));
        let error = UnitQuaternion::from_rotation_matrix(attitude).inverse() * wanted;
        let turning = error.scaled_axis() * 64.0 - self.rate * 13.0;
        self.vehicle.mass.inertia_kg_m2() * turning
    }

    /// The speeds at which the rotors give `thrust` in N and `torque` in N m. The [`Multirotor`] says which one is where.
    fn rotor_speeds(&self, thrust: f64, torque: Vector3<f64>) -> RotorSpeeds {
        let rotors = &self.vehicle.rotors;
        let arm = rotors.offset.get::<length::meter>();
        let drag = rotors.torque_per_thrust.get::<length::meter>();
        // Front right, back left, front left, back right: 1 if it is in front, to the right, and turns the vehicle right.
        [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]].map(|[front, right, turns]| {
            let tilt = (front * torque.y - right * torque.x) / arm;
            let share = Force::new::<force::newton>((thrust + tilt + turns * torque.z / drag) / 4.0);
            rotors.max_speed * (share / rotors.max_thrust).value.clamp(0.0, 1.0).sqrt()
        })
    }
}

/// Lets the x500 of `world` hover for `duration`, and calls `each` with the world after every step.
///
/// # Errors
///
/// Returns an error if the simulation or the navigation fails, or if `each` returns one.
pub fn hover(
    world: &mut World,
    duration: Micros,
    mut each: impl FnMut(&World) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let mut ins = navigation(world)?;
    let mut controller = HoverController::new()?;
    // --8<-- [start:loop]
    while world.time() < duration {
        while let Some(event) = world.next()? {
            ins.handle(&event, &mut |_report| {})?;
            if matches!(event.sample, SensorSample::Imu(_)) {
                world.command(&controller.step(&ins.solution(), &event.sample))?;
            }
        }
        world.advance(Micros(world.time().0.saturating_add(SAMPLE.0)))?;
        each(world)?;
    }
    // --8<-- [end:loop]
    Ok(())
}

/// How far the vehicle of `world` is from the [`target`].
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn distance(world: &World) -> Result<Length, NavError> {
    Ok((plane()?.to_local(&world.state().position) - target()).norm())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything in the loop has to work for this: without control, the wind tips the vehicle over within seconds.
    #[test]
    fn the_vehicle_stays_at_its_place_on_the_state_that_it_estimates() {
        for seed in 1..=5 {
            let mut largest = meters(0.0);
            let mut world = world(seed).unwrap();
            hover(&mut world, Micros(60_000_000), |world| {
                largest = largest.max(distance(world)?);
                Ok(())
            })
            .unwrap();
            println!("seed {seed}: at most {:.2} m off", largest.get::<length::meter>());
            assert!(largest < meters(5.0), "seed {seed}: {largest:?}");
        }
    }
}
