//! Flights of a config beside flights whose parts are put together here, as a program without a config would do it. The
//! numbers are those of the autopilot's own tests in `strapdown-autopilot/tests/closed_loop`.

use strapdown::nalgebra::{SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::angle::{degree, radian};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::length::meter;
use strapdown::uom::si::magnetic_flux_density::microtesla;
use strapdown::uom::si::pressure::pascal;
use strapdown::uom::si::velocity::meter_per_second;
use strapdown::uom::si::{acceleration, angular_velocity, time};
use strapdown::{
    AccelBiasWalk, Estimator, Geodetic, GyroBiasWalk, LatitudeLongitude, Micros, Plant, RollPitchHeading, Rot,
    SensorSource, StartSigmas, StartState, TangentPlane, Vec3, earth_rate,
};
use strapdown_autopilot::{
    AttitudeLaw, Autopilot, AutopilotConfig, CourseLaw, FixedWing, FixedWingActuators, FromPath, Leg, Multirotor,
    PathFollower, PathPoint, Vehicle, aerosonde, x500,
};
use strapdown_cli::config::{ControllerKind, FlightConfig, GuidanceConfig, VehicleKind};
use strapdown_cli::fly;
use strapdown_cli::log::LogItem;
use strapdown_cli::magnetic_field::earth_magnetic_field;
use strapdown_cli::replay::AnyIns;
use strapdown_physics as physics;
use strapdown_physics::{
    Aerosonde, Airframe, AirspeedErrors, BaroErrors, BodyState, Earth, Environment, FlightDynamics, GnssErrors,
    ImuErrors, MagErrors, SensorErrors, SensorSuite, Simulator, SimulatorConfig, Wind,
};

use crate::common::{folder, one_line, read_log};

fn plane() -> TangentPlane {
    let origin = LatitudeLongitude {
        latitude: Angle::new::<degree>(45.0),
        longitude: Angle::new::<degree>(10.0),
    };
    TangentPlane::new(Geodetic::new(origin, Length::new::<meter>(250.0)).unwrap())
}

/// The state of a vehicle that flies to the north at `speed`, in m/s, with its nose up by `pitch`.
fn start(speed: f64, pitch: Angle) -> BodyState {
    let level = Rot::from_roll_pitch_heading(RollPitchHeading {
        pitch,
        ..RollPitchHeading::default()
    });
    let attitude = plane().axes() * level;
    BodyState {
        position: plane().to_ecef(&Vec3::zeros()),
        velocity: plane().axes() * Vec3::north_east_down::<meter_per_second>(speed, 0.0, 0.0),
        attitude,
        rate: attitude.inverse() * earth_rate(),
    }
}

/// The start of the estimator: one standard deviation off in each direction.
fn estimator_start(truth: &BodyState) -> StartState {
    let axes = plane().axes();
    let turn = Vector3::new(1.0, -1.0, 2.0).map(f64::to_radians);
    StartState {
        time: Micros(0),
        position: truth.position + axes * Vec3::north_east_down::<meter>(2.0, -2.0, 2.0),
        velocity: truth.velocity + axes * Vec3::north_east_down::<meter_per_second>(-0.2, 0.2, 0.2),
        attitude: Rot::from_raw(UnitQuaternion::from_scaled_axis(axes.raw() * turn) * truth.attitude.raw()),
        sigmas: StartSigmas {
            position: Length::new::<meter>(2.0),
            velocity: Velocity::new::<meter_per_second>(0.2),
            tilt: Angle::new::<degree>(1.0),
            heading: Angle::new::<degree>(2.0),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::new::<meter>(42.0),
            mag_bias: MagneticFluxDensity::new::<microtesla>(1.0),
        },
    }
}

fn sensor_errors() -> SensorErrors {
    let pascals = Pressure::new::<pascal>;
    let imu = ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro_turn_on: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        ..ImuErrors::bmi088().with_vibration(5.0)
    };
    SensorErrors {
        gnss: Some(GnssErrors {
            position_ned: [1.5, 1.5, 3.0].map(Length::new::<meter>),
            velocity_ned: [0.1, 0.1, 0.2].map(Velocity::new::<meter_per_second>),
            interval: Micros(1_000_000),
            first_at: Micros(1_002_000),
            lever_arm: Vec3::forward_right_down::<meter>(0.0, 0.0, -0.1),
        }),
        baro: Some(BaroErrors {
            noise: pascals(2.0),
            bias: pascals(500.0),
            bias_time_constant: Time::new::<time::hour>(24.0),
            limit: pascals(125_000.0),
            interval: Micros(40_000),
            first_at: Micros(1_000),
            delay: Micros(0),
        }),
        mag: Some(MagErrors {
            noise: MagneticFluxDensity::new::<microtesla>(0.5),
            bias: MagneticFluxDensity::new::<microtesla>(1.0),
            bias_time_constant: Time::new::<time::hour>(1_000.0),
            limit: MagneticFluxDensity::new::<microtesla>(4_900.0),
            interval: Micros(100_000),
            first_at: Micros(3_000),
            delay: Micros(0),
        }),
        ..SensorErrors::new(imu)
    }
}

/// Flies `config` as the command does. Then flies the same way in `world`, with an autopilot of these parts, and checks that
/// the vehicle and the estimate go exactly where they went before.
fn check<F, L, A, V>(
    config: &FlightConfig,
    world: (F, BodyState, SVector<f64, 4>, SensorErrors),
    parts: (PathFollower<L>, A, V, V::Actuators),
    for_airframe: fn(&V::Actuators) -> F::Actuators,
) where
    F: Airframe<4>,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Command: FromPath>,
{
    let summary = fly::run(config).unwrap();
    let items = read_log(&config.output.folder.join("flight.mcap"));
    let mut truths = items.iter().filter_map(|item| match item {
        LogItem::Truth(truth) => Some(truth),
        _ => None,
    });
    let mut solutions = items.iter().filter_map(|item| match item {
        LogItem::Solution { solution, .. } => Some(solution),
        _ => None,
    });

    let (airframe, state, lag, errors) = world;
    let (follower, attitude_law, vehicle, start_actuators) = parts;
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: earth_magnetic_field(&state.position, config.source.date).unwrap(),
    };
    let mut world = Simulator::new(
        FlightDynamics::new(airframe, environment, state, lag, Micros(0)),
        SensorSuite::new(errors, config.source.seed).unwrap(),
        for_airframe(&start_actuators),
        SimulatorConfig::default(),
    )
    .unwrap();
    let estimator = AnyIns::new(&config.estimator, &estimator_start(&state), Some(config.source.date)).unwrap();
    let settings = AutopilotConfig {
        plane: plane(),
        start_actuators,
        samples_per_command: 5,
    };
    let mut autopilot = Autopilot::new(estimator, follower, attitude_law, vehicle, settings).unwrap();
    let speed = Velocity::new::<meter_per_second>(if config.vehicle.kind == VehicleKind::Multirotor {
        5.0
    } else {
        25.0
    });
    let height = Length::new::<meter>(250.0);
    let from = PathPoint {
        north: Length::default(),
        east: Length::default(),
        height,
    };
    let to = PathPoint {
        north: speed * Time::new::<time::second>(5.0),
        ..from
    };
    autopilot.follow(Leg::Line { from, to }, speed).unwrap();

    while world.time() < summary.duration {
        let time = Micros(world.time().0.saturating_add(4_000));
        world.advance(time).unwrap();
        let mut events = Vec::new();
        while let Some(event) = world.next().unwrap() {
            events.push(event);
        }
        let output = autopilot.step(time, &events, &mut |_| {});
        assert_eq!(truths.next().unwrap().state, *world.state(), "{time:?}");
        assert_eq!(*solutions.next().unwrap(), autopilot.estimator().solution(), "{time:?}");
        world.command(&for_airframe(&output.actuators)).unwrap();
    }
    assert!(truths.next().is_none());
}

#[test]
fn a_multirotor() {
    let mut config = one_line(VehicleKind::Multirotor, 5.0, &folder("by_hand_multirotor"));
    config.output.solution_interval_s = 0.0;
    let speed = Velocity::new::<meter_per_second>(5.0);
    let vehicle = Multirotor::new(&x500::properties(), &x500::response()).unwrap();
    let law = x500::path_laws(speed).unwrap().line_of_sight;
    let follower = PathFollower::new(law, 0.8 * vehicle.max_course_rate(speed)).unwrap();
    let hover = x500::hover_speed();
    let lag = SVector::repeat(hover.get::<angular_velocity::radian_per_second>());
    check(
        &config,
        (
            physics::Multirotor::x500().unwrap(),
            start(0.0, Angle::default()),
            lag,
            sensor_errors(),
        ),
        (follower, x500::geometric().unwrap(), vehicle, [hover; 4]),
        |speeds| *speeds,
    );
}

fn for_airframe(actuators: &FixedWingActuators) -> physics::FixedWingActuators {
    physics::FixedWingActuators {
        elevator: actuators.elevator,
        aileron: actuators.aileron,
        rudder: actuators.rudder,
        throttle: actuators.throttle,
    }
}

#[test]
fn a_fixed_wing() {
    let mut config = one_line(VehicleKind::FixedWing, 5.0, &folder("by_hand_fixed_wing"));
    config.output.solution_interval_s = 0.0;
    config.guidance = GuidanceConfig::VectorField {
        approach_angle_deg: None,
        gain_per_m: None,
    };
    config.controller.kind = ControllerKind::Pid;
    let speed = Velocity::new::<meter_per_second>(25.0);
    let vehicle = FixedWing::new(&aerosonde::properties(), &aerosonde::response()).unwrap();
    let law = aerosonde::path_laws(speed).unwrap().vector_field;
    let follower = PathFollower::new(law, 0.8 * vehicle.max_course_rate(speed)).unwrap();
    let trim = vehicle.level_flight(speed);
    let actuators = FixedWingActuators {
        elevator: trim.elevator,
        throttle: trim.throttle,
        ..aerosonde::cruise_actuators()
    };
    let pascals = Pressure::new::<pascal>;
    let errors = SensorErrors {
        airspeed: Some(AirspeedErrors {
            noise: pascals(3.0),
            bias: pascals(5.0),
            bias_time_constant: Time::new::<time::second>(300.0),
            limit: pascals(4_000.0),
            interval: Micros(20_000),
            first_at: Micros(2_000),
            delay: Micros(0),
        }),
        ..sensor_errors()
    };
    assert!(trim.pitch.get::<radian>() > 0.0);
    check(
        &config,
        (
            Aerosonde::new().unwrap(),
            start(25.0, trim.pitch),
            Aerosonde::settled(&for_airframe(&actuators)),
            errors,
        ),
        (follower, aerosonde::pid().unwrap(), vehicle, actuators),
        for_airframe,
    );
}
