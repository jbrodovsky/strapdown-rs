//! A commander on a bench: its sensors are at rest, and everything it says is taken down.

use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, time, velocity};
use strapdown::{
    AccelBiasWalk, AccelNoise, Alignment, AlignmentConfig, BaroBiasWalk, BiasSigmas, Covariance, Estimator,
    FixVelocity, Geodetic, GnssFix, GyroBiasWalk, GyroNoise, HealthLimits, ImuIncrement, InsConfig, InsNoise,
    LatitudeLongitude, MagBiasWalk, MeasurementKind, MeasurementReport, Micros, NavError, NavSolution, Outcome,
    SensorEvent, SensorSample, StartState, StatedHeading, Vec3,
};
use strapdown_autopilot::orientate::vehicle::path::LineOfSight;
use strapdown_autopilot::regulate::geometric::{AttitudeReference, AttitudeState};
use strapdown_autopilot::regulate::{ControlError, Controller};
use strapdown_autopilot::{
    Armed, AttitudeLaw, Commander, CommanderConfig, CommanderOutput, CommanderStatus, Disarmed, Manoeuvre, Manoeuvres,
    Mission, MissionItem, PathFollower, Vehicle, lost_limits,
};

use crate::stand_in::{StandIn, Word};

/// The time from one IMU sample to the next.
pub(crate) const SAMPLE: Micros = Micros(4_000);

pub(crate) const fn after(time: Micros, later: Micros) -> Micros {
    Micros(time.0.saturating_add(later.0))
}

pub(crate) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

pub(crate) fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

pub(crate) fn waypoint(north: f64, east: f64, height: f64) -> MissionItem {
    MissionItem::Waypoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

/// The mission of the design's demo, with this radius for its loiter.
pub(crate) fn demo_mission_with_radius(radius: f64) -> Mission {
    let items = [
        MissionItem::TakeOff { height: meters(60.0) },
        waypoint(800.0, 300.0, 100.0),
        MissionItem::Loiter {
            duration: seconds(60.0),
            radius: meters(radius),
        },
        MissionItem::Return,
        MissionItem::Land,
    ];
    Mission::new(&items).unwrap()
}

pub(crate) fn demo_mission() -> Mission {
    demo_mission_with_radius(120.0)
}

/// What an estimator that is sure makes of the vehicle, which stands still.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Belief {
    /// How far to the north of the start it has the vehicle, and how far up, in metres.
    pub(crate) north: f64,
    pub(crate) up: f64,
    /// The standard deviation of the position along each axis, in metres.
    pub(crate) sigma: f64,
}

/// An estimator that knows where it is, but isn't sure of it at first.
#[derive(Debug, Clone)]
pub(crate) struct Certain {
    solution: NavSolution,
    /// From when on it is sure of its position.
    sure_from: Micros,
    belief: Rc<Cell<Belief>>,
}

impl Certain {
    /// `sure_after` is the time that it takes to be sure.
    fn new(start: &StartState, sure_after: Micros, belief: Rc<Cell<Belief>>) -> Self {
        let sigma = if sure_after == Micros(0) { 0.1 } else { 10.0 };
        Self {
            solution: NavSolution {
                time: start.time,
                position: start.position,
                velocity: start.velocity,
                attitude: start.attitude,
                accel_bias: Vec3::zeros(),
                gyro_bias: Vec3::zeros(),
                position_covariance: Covariance::from_standard_deviations::<length::meter>([sigma; 3]),
                velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
                attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.1; 3]),
            },
            sure_from: after(start.time, sure_after),
            belief,
        }
    }
}

impl Estimator for Certain {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        match event.sample {
            SensorSample::Imu(_) => {
                self.solution.time = event.measured_at;
                if event.measured_at >= self.sure_from {
                    let Belief { north, up, sigma } = self.belief.get();
                    let place = place();
                    let offset = Vec3::north_east_down::<length::meter>(north, 0.0, -up);
                    self.solution.position = place.to_ecef() + place.ned_to_ecef() * offset;
                    self.solution.position_covariance =
                        Covariance::from_standard_deviations::<length::meter>([sigma; 3]);
                }
            }
            SensorSample::Gnss(_) => report(MeasurementReport {
                measured_at: event.measured_at,
                kind: MeasurementKind::GnssPosition,
                nis: Some(3.0),
                degrees_of_freedom: 3,
                outcome: Outcome::Accepted,
            }),
            _ => {}
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

/// An attitude controller that never asks for a torque.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoTorque;

impl Controller for NoTorque {
    type Scalar = f64;
    type Setpoint = AttitudeReference<f64>;
    type Measurement = AttitudeState<f64>;
    type Output = Vector3<f64>;

    fn update(
        &mut self,
        _: &AttitudeReference<f64>,
        _: &AttitudeState<f64>,
        _: f64,
    ) -> Result<Vector3<f64>, ControlError> {
        Ok(Vector3::zeros())
    }

    fn reset(&mut self) {}
}

impl AttitudeLaw for NoTorque {}

/// Makes an estimator from a start state.
pub(crate) type MakeEstimator = Box<dyn Fn(&StartState) -> Result<Certain, NavError>>;

/// A commander, and the sensors that it hears.
pub(crate) struct Bench<V: Manoeuvres = StandIn> {
    pub(crate) commander: Commander<Certain, LineOfSight<f64>, NoTorque, V, MakeEstimator>,
    pub(crate) time: Micros,
    /// While GNSS is silent.
    pub(crate) without_gnss: Range<Micros>,
    /// Whether the IMU is silent.
    pub(crate) without_imu: bool,
    pub(crate) belief: Rc<Cell<Belief>>,
    /// What comes with the next step beside the usual events, and how long before it was measured.
    pub(crate) late: Vec<(SensorSample, Micros)>,
}

impl Bench {
    pub(crate) fn new() -> Self {
        Self::with(StandIn::default(), Micros(500_000))
    }

    /// One that is ready to arm.
    pub(crate) fn ready() -> Self {
        let mut bench = Self::new();
        bench.commander.load(demo_mission()).unwrap();
        bench.get_ready();
        bench
    }
}

impl<V> Bench<V>
where
    V: Vehicle<Command = Word, Actuators = Word> + Manoeuvres + Clone,
{
    /// The estimator is sure of its position after `sure_after`.
    pub(crate) fn with(vehicle: V, sure_after: Micros) -> Self {
        let belief = Rc::new(Cell::new(Belief {
            north: 0.0,
            up: 0.0,
            sigma: 0.1,
        }));
        let believed = Rc::clone(&belief);
        let make_estimator: MakeEstimator =
            Box::new(move |start| Ok(Certain::new(start, sure_after, Rc::clone(&believed))));
        let follower = PathFollower::new(LineOfSight::new(20.0).unwrap());
        Self {
            commander: Commander::new(alignment(), make_estimator, follower, NoTorque, vehicle, config()).unwrap(),
            time: Micros(0),
            without_gnss: Micros(0)..Micros(0),
            without_imu: false,
            belief,
            late: Vec::new(),
        }
    }

    /// The step after the next IMU sample. A fix comes every second.
    pub(crate) fn step(&mut self) -> CommanderOutput<Word> {
        self.time = after(self.time, SAMPLE);
        let mut samples = Vec::new();
        if !self.without_imu {
            samples.push((imu_sample(), Micros(0)));
        }
        if self.time.0.is_multiple_of(1_000_000) && !self.without_gnss.contains(&self.time) {
            samples.push((fix(), Micros(0)));
        }
        samples.append(&mut self.late);
        let events: Vec<_> = samples
            .into_iter()
            .map(|(sample, age)| SensorEvent {
                measured_at: self.time.since(age).unwrap(),
                available_at: self.time,
                sample,
            })
            .collect();
        self.commander.step(self.time, &events, &mut |_| {})
    }

    /// Goes on for so many seconds, and returns what came last.
    pub(crate) fn go_on(&mut self, seconds: f64) -> CommanderOutput<Word> {
        let end = after(self.time, Micros::from_seconds(seconds).unwrap());
        let mut output = self.step();
        while self.time < end {
            output = self.step();
        }
        output
    }

    /// Goes on until `reached`, for a minute at most.
    pub(crate) fn go_on_until(&mut self, reached: impl Fn(&CommanderStatus) -> bool) -> CommanderOutput<Word> {
        let end = after(self.time, Micros(60_000_000));
        loop {
            let output = self.step();
            if reached(&output.status) {
                return output;
            }
            assert!(self.time < end, "{:?}", output.status);
        }
    }

    pub(crate) fn get_ready(&mut self) {
        self.go_on_until(|status| matches!(status, CommanderStatus::Disarmed(Disarmed { ready: Ok(()), .. })));
    }
}

pub(crate) fn armed(status: &CommanderStatus) -> &Armed {
    match status {
        CommanderStatus::Armed(armed) => armed,
        CommanderStatus::Disarmed(disarmed) => panic!("{disarmed:?}"),
    }
}

pub(crate) fn disarmed(status: &CommanderStatus) -> &Disarmed {
    match status {
        CommanderStatus::Disarmed(disarmed) => disarmed,
        CommanderStatus::Armed(armed) => panic!("{armed:?}"),
    }
}

pub(crate) fn is_disarmed(status: &CommanderStatus) -> bool {
    matches!(status, CommanderStatus::Disarmed(_))
}

/// Such as "Mission 2, line, in the air".
pub(crate) fn in_words(status: &CommanderStatus) -> String {
    let CommanderStatus::Armed(armed) = status else {
        return "disarmed".to_string();
    };
    let manoeuvre = match armed.stage.manoeuvre {
        Manoeuvre::Wait => "wait",
        Manoeuvre::TakeOff { .. } => "take off",
        Manoeuvre::Line { .. } => "line",
        Manoeuvre::Loiter { .. } => "loiter",
        Manoeuvre::Climb { .. } => "climb",
        Manoeuvre::Land { .. } => "land",
        Manoeuvre::Descend => "descend",
    };
    let whereabouts = if armed.is_on_the_ground {
        "on the ground"
    } else if armed.is_committed {
        "committed"
    } else {
        "in the air"
    };
    format!(
        "{:?} {}, {manoeuvre}, {whereabouts}",
        armed.stage.mode, armed.stage.item
    )
}

pub(crate) fn config() -> CommanderConfig<Word> {
    CommanderConfig {
        actuators_off: Word("off"),
        samples_per_command: 5,
        health_limits: HealthLimits::default(),
        lost_limits: lost_limits(),
        return_height: meters(80.0),
    }
}

/// What [`alignment`] is told of the sensors.
fn ins_config() -> InsConfig {
    InsConfig::new(InsNoise {
        accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.01),
        gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
        accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
        gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
        baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
        mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
    })
}

/// Where the nose of the vehicle points, in degrees.
pub(crate) const HEADING: f64 = 30.0;

/// For a vehicle whose heading is known, with nothing but an IMU and GNSS.
pub(crate) fn alignment() -> Alignment {
    let ins = ins_config();
    let biases = BiasSigmas {
        accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
        gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
        baro: meters(100.0),
        mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
    };
    let config = AlignmentConfig {
        heading: Some(StatedHeading {
            heading: Angle::new::<angle::degree>(HEADING),
            sigma: Angle::new::<angle::degree>(5.0),
        }),
        needs_barometer: false,
        ..AlignmentConfig::new(&ins.noise, biases)
    };
    Alignment::new(ins, config).unwrap()
}

/// Where the vehicle stands, 200 m above the ellipsoid.
pub(crate) fn place() -> Geodetic {
    let below = LatitudeLongitude {
        latitude: Angle::new::<angle::degree>(45.0),
        longitude: Angle::new::<angle::degree>(10.0),
    };
    Geodetic::new(below, meters(200.0)).unwrap()
}

/// The vehicle is level and at rest.
fn imu_sample() -> SensorSample {
    SensorSample::Imu(ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -9.806 * SAMPLE.as_seconds()),
        interval: SAMPLE,
    })
}

fn fix() -> SensorSample {
    SensorSample::Gnss(GnssFix {
        position: place().to_ecef(),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([3.0; 3]),
        velocity: FixVelocity::None,
    })
}
