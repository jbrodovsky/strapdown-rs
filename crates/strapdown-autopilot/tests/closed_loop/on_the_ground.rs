//! A commander with the real parts, on an x500 that stands on the grass: it aligns, is armed, and waits until it could
//! take off.

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length};
use strapdown::{
    Alignment, AlignmentConfig, BiasSigmas, HealthLimits, Ins, LatitudeLongitude, Micros, NavError, Plant,
    SensorSource, StartState,
};
use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
use strapdown_autopilot::regulate::geometric::AttitudeController;
use strapdown_autopilot::{
    Allocated, Armed, AttitudeThrust, Commander, CommanderConfig, CommanderOutput, CommanderStatus, ControlFault,
    Disarmed, FlightState, Instruction, Manoeuvre, Manoeuvres, Mission, MissionItem, Mode, Multirotor, PathFollower,
    Progress, Request, Situation, TorqueThrust, TrajectoryPoint, Vehicle,
};
use strapdown_physics as physics;
use strapdown_physics::{Earth, Environment, FlightDynamics, Ground, SensorSuite, Simulator, SimulatorConfig};

use crate::flight::{SAMPLE, assert_healthy};
use crate::multirotor::{WIND, World, geometric, line_of_sight, x500};
use crate::sensing::{
    InsWith, State, ekf, ins_config, magnetic_field, meters, origin, plane, sensor_errors, start_sigmas, steady_wind,
};

type Motors = [AngularVelocity; 4];

fn off() -> Motors {
    [AngularVelocity::default(); 4]
}

/// The motors turn at a tenth of their highest speed, which gives a hundredth of their thrust.
fn idle() -> Motors {
    [AngularVelocity::new::<angular_velocity::radian_per_second>(100.0); 4]
}

/// An x500 that can do nothing but stand with its motors idle.
#[derive(Clone)]
struct Standing(Multirotor);

impl Vehicle for Standing {
    type Command = TrajectoryPoint;
    type Actuators = Motors;

    fn attitude_and_thrust(
        &mut self,
        command: &TrajectoryPoint,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        self.0.attitude_and_thrust(command, now, elapsed)
    }

    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<Motors>, ControlFault> {
        self.0.allocate(demand, now)
    }

    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.0.max_course_rate(speed, height)
    }
}

impl Manoeuvres for Standing {
    type Memory = ();

    fn fly(&self, _: &Manoeuvre, _: &Situation, (): &mut ()) -> (Instruction<TrajectoryPoint, Motors>, Progress) {
        (Instruction::Actuators(idle()), Progress::OnTheGround)
    }

    fn check(&self, _: &Manoeuvre) -> Result<(), ControlFault> {
        Ok(())
    }
}

/// An x500 on its feet in a wind of 5 m/s, with its motors off.
fn world(seed: u64) -> World {
    let environment = Environment {
        earth: Earth::wgs84(),
        wind: steady_wind(WIND),
        magnetic_field: magnetic_field(),
    };
    let below = LatitudeLongitude {
        latitude: origin().latitude(),
        longitude: origin().longitude(),
    };
    let dynamics = FlightDynamics::on_ground(
        physics::Multirotor::x500().unwrap(),
        environment,
        Ground::grass(origin().height()),
        below,
        Angle::new::<angle::degree>(40.0),
        SVector::zeros(),
        Micros(0),
    );
    let sensors = SensorSuite::new(sensor_errors(), seed).unwrap();
    Simulator::new(dynamics.unwrap(), sensors, off(), SimulatorConfig::default()).unwrap()
}

type Estimator = InsWith<Ekf<State>>;
type MakeEstimator = fn(&StartState) -> Result<Estimator, NavError>;

fn make_estimator(start: &StartState) -> Result<Estimator, NavError> {
    let filter = ekf(start.mean(), &start.covariance()?);
    Ins::new(filter, start.time, ins_config())
}

/// A vehicle that stands in a simulated world, and its commander.
struct Stand {
    world: World,
    commander: Commander<Estimator, LineOfSight<f64>, AttitudeController<f64>, Standing, MakeEstimator>,
}

impl Stand {
    fn new(seed: u64) -> Self {
        let sigmas = start_sigmas();
        let biases = BiasSigmas {
            accel: sigmas.accel_bias,
            gyro: sigmas.gyro_bias,
            baro: sigmas.baro_bias,
            mag: sigmas.mag_bias,
        };
        let ins = ins_config();
        let config = CommanderConfig {
            actuators_off: off(),
            samples_per_command: 5,
            health_limits: HealthLimits::default(),
            return_height: meters(30.0),
        };
        let mut commander = Commander::new(
            Alignment::new(ins, AlignmentConfig::new(&ins.noise, biases)).unwrap(),
            make_estimator as MakeEstimator,
            PathFollower::new(line_of_sight()),
            geometric(),
            Standing(x500()),
            config,
        )
        .unwrap();
        let up_and_down = [MissionItem::TakeOff { height: meters(20.0) }, MissionItem::Land];
        commander.load(Mission::new(&up_and_down).unwrap()).unwrap();
        Self {
            world: world(seed),
            commander,
        }
    }

    fn step(&mut self) -> CommanderOutput<Motors> {
        let mut events = Vec::new();
        while let Some(event) = self.world.next().unwrap() {
            events.push(event);
        }
        let output = self.commander.step(self.world.time(), &events, &mut |_| {});
        self.world.command(&output.actuators).unwrap();
        self.world.advance(self.time_after(SAMPLE)).unwrap();
        output
    }

    fn time_after(&self, later: Micros) -> Micros {
        Micros(self.world.time().0.saturating_add(later.0))
    }

    /// The next step of a vehicle that is armed and has its motors idle.
    fn step_armed(&mut self) -> Armed {
        let output = self.step();
        assert_eq!(output.actuators, idle());
        match output.status {
            CommanderStatus::Armed(armed) => armed,
            CommanderStatus::Disarmed(disarmed) => panic!("{disarmed:?}"),
        }
    }

    fn go_on(&mut self, seconds: f64) {
        let end = self.time_after(Micros::from_seconds(seconds).unwrap());
        while self.world.time() < end {
            self.step();
        }
    }

    /// Goes on until `reached`, and gives what came last. That may take a minute at most.
    fn go_on_until(&mut self, reached: impl Fn(&CommanderStatus) -> bool) -> CommanderOutput<Motors> {
        let end = self.time_after(Micros(60_000_000));
        loop {
            let output = self.step();
            if reached(&output.status) {
                return output;
            }
            assert!(self.world.time() < end, "{:?}", output.status);
        }
    }

    /// Where it is on the plane, in metres.
    fn position(&self) -> Vector3<f64> {
        let position = plane().to_local(&self.world.state().position);
        position.get::<length::meter>()
    }
}

/// At first, its position and height are known no better than with a single fix. With the third one after it was
/// armed, they can be trusted. A fix comes every second, and each time the vehicle is armed at another moment between
/// two of them.
#[test]
fn it_waits_with_idle_motors_until_its_navigation_can_be_trusted() {
    for (seed, later) in [(1, 0.0), (2, 0.3), (3, 0.6), (4, 0.9)] {
        let mut stand = Stand::new(seed);
        let ready =
            |status: &CommanderStatus| matches!(status, CommanderStatus::Disarmed(Disarmed { ready: Ok(()), .. }));
        assert_eq!(stand.go_on_until(ready).actuators, off());
        stand.go_on(later);

        let place = stand.position();
        let armed_at = stand.world.time();
        stand.commander.request(Request::Arm).unwrap();
        // The vehicle is asked for its first instruction once there is a state.
        assert_eq!(stand.step().actuators, off());
        // It goes on in the step after the last doubt.
        let mut is_doubted = true;
        loop {
            let armed = stand.step_armed();
            assert_healthy(&armed.autopilot);
            if armed.stage.manoeuvre != Manoeuvre::Wait {
                break;
            }
            assert!(is_doubted && armed.is_on_the_ground);
            is_doubted = armed.doubts.concern(Mode::TakeOff.needs());
        }
        assert!(!is_doubted);
        let waited = stand.world.time().since(armed_at).unwrap().as_seconds();
        println!("seed {seed}: it could take off {waited:.2} s after it was armed");
        assert!(waited > 2.0 && waited < 3.1, "{waited} s");

        stand.go_on(10.0);
        let armed = stand.step_armed();
        assert!(armed.is_on_the_ground, "{armed:?}");
        let moved = (stand.position() - place).norm();
        println!("seed {seed}: it moved by {:.2} mm", 1e3 * moved);
        assert!(moved < 1e-3, "{moved} m");

        // It can still be disarmed.
        stand.commander.request(Request::Disarm).unwrap();
        assert_eq!(stand.step().actuators, off());
    }
}
