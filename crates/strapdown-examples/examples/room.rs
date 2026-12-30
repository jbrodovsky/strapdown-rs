//! A quadrotor on the floor of a room, which is nowhere on the Earth. Cameras on the walls see it, and then lose it.

use std::io::{Write, stdout};

use strapdown::nalgebra::SVector;
use strapdown::uom::si::f64::AngularVelocity;
use strapdown::uom::si::length;
use strapdown::{
    Estimator, LocalConfig, LocalNavigator, Micros, NavError, Plant, SensorSample, SensorSource, SourceId, StartBiases,
    StartSigmas, StartState, TangentPlane, Vec3,
};
use strapdown_examples::ExampleResult;
use strapdown_examples::setup::{degrees, imu_errors, ins_config, meters, start_sigmas};
use strapdown_physics::{
    Earth, Environment, FlightDynamics, Ground, Multirotor, PoseErrors, Seed, SensorErrors, SensorSuite, Simulator,
    SimulatorConfig, StartPlace, Wind,
};

type World = Simulator<Multirotor, 4>;

/// From one step of the simulation to the next.
const STEP: u64 = 10_000;
/// The cameras see the vehicle for this long.
const SEEN: Micros = Micros(20_000_000);

/// The room, and an x500 that stands in it with its rotors off.
// --8<-- [start:world]
fn world() -> Result<World, NavError> {
    let environment = Environment {
        earth: Earth::local(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    let place = StartPlace::Local {
        north: meters(3.0),
        east: meters(-2.0),
    };
    let floor = Ground::grass(meters(0.0));
    let x500 = FlightDynamics::on_ground(
        Multirotor::x500()?,
        environment,
        floor,
        place,
        degrees(90.0),
        SVector::zeros(),
        Micros(0),
    )?;
    // --8<-- [end:world]
    let sensors = SensorSuite::new(sensors(), Seed::single(1))?;
    Simulator::new(
        x500,
        sensors,
        [AngularVelocity::default(); 4],
        SimulatorConfig::default(),
    )
}

/// The world on the heap: with the navigator beside it, it is too large for the stack.
fn boxed_world() -> Result<Box<World>, NavError> {
    world().map(Box::new)
}

/// A cheap IMU, and motion capture that is good to 2 mm and half a degree and 10 ms late.
fn sensors() -> SensorErrors {
    let cameras = PoseErrors {
        source: SourceId(1),
        position: meters(0.002),
        heading: Some(degrees(0.5)),
        lever_arm: Vec3::zeros(),
        interval: Micros(10_000),
        first_at: Micros(10_000),
        delay: Micros(10_000),
    };
    SensorErrors {
        pose: Some(cameras),
        ..SensorErrors::new(imu_errors())
    }
}

/// A navigator that has been put down 10 cm beside where it thinks it is.
// --8<-- [start:navigator]
fn navigator(world: &World) -> Result<LocalNavigator, NavError> {
    let truth = world.state();
    let start = StartState {
        time: world.time(),
        position: truth.position + TangentPlane::local().axes() * Vec3::north_east_down::<length::meter>(0.1, 0.0, 0.0),
        velocity: Vec3::zeros(),
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: StartSigmas {
            position: meters(0.1),
            ..start_sigmas()
        },
    };
    LocalNavigator::new(LocalConfig::new(ins_config().noise), start)
}
// --8<-- [end:navigator]

/// How far the navigator is off, and how far it says that it may be, in millimetres.
fn errors(navigator: &LocalNavigator, world: &World) -> [f64; 2] {
    let solution = navigator.solution();
    let error = solution.position - world.state().position;
    let deviations = solution.position_covariance.standard_deviations::<length::millimeter>();
    let stated = deviations.iter().map(|deviation| deviation * deviation).sum::<f64>();
    [error.get::<length::millimeter>().norm(), stated.sqrt()]
}

/// Goes on until `end`. The cameras see nothing after [`SEEN`].
// --8<-- [start:loop]
fn run(world: &mut World, navigator: &mut LocalNavigator, end: Micros) -> Result<(), NavError> {
    while world.time() < end {
        world.advance(Micros(world.time().0.saturating_add(STEP)))?;
        while let Some(event) = world.next()? {
            let is_imu = matches!(event.sample, SensorSample::Imu(_));
            if is_imu || event.measured_at <= SEEN {
                navigator.handle(&event, &mut |_| {})?;
            }
        }
    }
    Ok(())
}
// --8<-- [end:loop]

fn main() -> ExampleResult {
    let mut world = boxed_world()?;
    let mut navigator = navigator(&world)?;
    for seconds in [1_u64, 20, 21, 22, 25] {
        run(&mut world, &mut navigator, Micros(seconds.saturating_mul(1_000_000)))?;
        let [error, stated] = errors(&navigator, &world);
        writeln!(
            stdout(),
            "{seconds:>2} s: {error:>5.1} mm off, and states {stated:>5.1} mm"
        )?;
    }
    Ok(())
}
