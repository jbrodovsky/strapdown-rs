//! The estimator of a config with each [`Scheme`]: one INS, or several of them.

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::SMatrix;
use strapdown::uom::si::f64::Length;
use strapdown::{
    AngularRate, Body, CascadedIns, Covariance, Estimator, FederatedIns, FederationConfig, HeardBy, Ins, InsConfig,
    KnownSolution, LastingGnssError, LinearAcceleration, MeasurementReport, Micros, NavError, NavSolution, NavState15,
    Sensor, SensorEvent, SourceId, Stage, StartState,
};

use super::{AnyIns, ekf};
use crate::config::{Date, EstimatorConfig, Scheme};
use crate::scenario::MOST_RECEIVERS;

/// The number of receivers as a type wants it.
const RECEIVERS: usize = MOST_RECEIVERS as usize;
/// The first INS of a cascade, as a source of the second one.
const FIRST_INS: SourceId = SourceId(u8::MAX);
/// How often the second INS of a cascade gets the solution of the first.
const CASCADE_INTERVAL: Micros = Micros(1_000_000);

/// The second INS of a cascade.
type SecondIns = Ins<Ekf<NavState15<f64>>, f64, 0, 15, KnownSolution>;
/// Which INS of a federation has the measurements of a sensor.
type Hears = fn(Sensor) -> HeardBy;
/// An INS for each receiver.
type Federation = FederatedIns<AnyIns, Hears, RECEIVERS>;
/// Which INS of a cascade has the measurements of a sensor.
type Stages = fn(Sensor) -> Stage;
/// One INS that gives its solution to another.
type Cascade = CascadedIns<AnyIns, SecondIns, Stages>;

/// The estimator that an [`EstimatorConfig`] asks for, with any [`Scheme`].
#[derive(Clone, Debug)]
pub struct AnyScheme(Navigators);

#[derive(Clone, Debug)]
enum Navigators {
    Single(Box<AnyIns>),
    Federated(Box<Federation>),
    Cascaded(Box<Cascade>),
}

/// Each receiver has an INS for itself. The barometer, the magnetometer and the airspeed sensor are for all of them.
fn heard_by(sensor: Sensor) -> HeardBy {
    match sensor {
        Sensor::Gnss => HeardBy::Local(0),
        Sensor::Position(SourceId(source)) | Sensor::Velocity(SourceId(source)) if source < MOST_RECEIVERS => {
            HeardBy::Local(usize::from(source))
        }
        Sensor::Position(_) | Sensor::Velocity(_) => HeardBy::Nobody,
        _ => HeardBy::All,
    }
}

/// The first INS has the first receiver and all that isn't one, and the second has the other receivers.
const fn stage_of(sensor: Sensor) -> Stage {
    match sensor {
        Sensor::Position(_) | Sensor::Velocity(_) => Stage::Second,
        _ => Stage::First,
    }
}

impl AnyScheme {
    /// The estimator that `config` asks for, at `start`. `date` is the day of the start, which only a magnetometer
    /// needs.
    ///
    /// # Errors
    ///
    /// Those of [`AnyIns::new`], and [`NavError::Invalid`] if the scheme can't do what another setting asks for.
    pub fn new(config: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<Self, NavError> {
        config.check_scheme()?;
        // Several INS would each choose a heading of their own.
        let one = EstimatorConfig {
            scheme: Scheme::Single,
            heading_search: config.heading_search && config.scheme == Scheme::Single,
            ..config.clone()
        };
        Ok(Self(match config.scheme {
            Scheme::Single => Navigators::Single(Box::new(AnyIns::new(&one, start, date)?)),
            Scheme::Federated => Navigators::Federated(Box::new(federated(&one, start, date)?)),
            Scheme::Cascaded => Navigators::Cascaded(Box::new(cascaded(&one, start, date)?)),
        }))
    }

    const fn estimator(&self) -> &dyn Estimator {
        match &self.0 {
            Navigators::Single(ins) => &**ins,
            Navigators::Federated(ins) => &**ins,
            Navigators::Cascaded(ins) => &**ins,
        }
    }

    const fn estimator_mut(&mut self) -> &mut dyn Estimator {
        match &mut self.0 {
            Navigators::Single(ins) => &mut **ins,
            Navigators::Federated(ins) => &mut **ins,
            Navigators::Cascaded(ins) => &mut **ins,
        }
    }

    /// The covariances of the biases of the accelerometer and the gyroscope, as [`AnyIns::bias_covariances`] has them.
    /// `None` for a [federated](Scheme::Federated) INS, whose biases are an average that states no uncertainty.
    pub fn bias_covariances(&self) -> Option<(Covariance<Body, LinearAcceleration>, Covariance<Body, AngularRate>)> {
        match &self.0 {
            Navigators::Single(ins) => Some(ins.bias_covariances()),
            Navigators::Federated(_) => None,
            Navigators::Cascaded(ins) => {
                let covariance = ins.second().covariance();
                let [accel, gyro] = [9, 12].map(|first| covariance.fixed_view::<3, 3>(first, first).into_owned());
                Some((Covariance::from_si(accel), Covariance::from_si(gyro)))
            }
        }
    }
}

fn federated(config: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<Federation, NavError> {
    let local = AnyIns::shared_among(MOST_RECEIVERS, config, start, date)?;
    let locals = std::array::from_fn(|_| local.clone());
    FederatedIns::new(locals, heard_by as Hears, FederationConfig::default())
}

fn cascaded(config: &EstimatorConfig, start: &StartState, date: Option<Date>) -> Result<Cascade, NavError> {
    let first = AnyIns::new(config, start, date)?;
    let settings = InsConfig {
        // The solution of the first one has it already.
        lasting_gnss_error: LastingGnssError::NONE,
        ..config.ins_config()?
    };
    let second = Ins::with_custom(ekf(start, &config.calibration_sigmas())?, start.time, settings)?;
    CascadedIns::new(first, second, stage_of as Stages, FIRST_INS, CASCADE_INTERVAL)
}

impl Estimator for AnyScheme {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.estimator_mut().handle(event, report)
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.estimator_mut().finish(report)
    }

    fn lasting_position_error(&self) -> [Length; 3] {
        self.estimator().lasting_position_error()
    }

    fn solution(&self) -> NavSolution {
        self.estimator().solution()
    }

    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        self.estimator().joint_covariance()
    }
}
