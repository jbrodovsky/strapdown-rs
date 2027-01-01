//! The estimator of a config with each [`Scheme`]: one INS, or several of them.

use strapdown::estimate::gaussian::Ekf;
use strapdown::nalgebra::SMatrix;
use strapdown::uom::si::f64::Length;
use strapdown::{
    AngularRate, Body, CascadedIns, Covariance, Estimator, FederatedIns, FederationConfig, HeardBy, Ins, KnownSolution,
    LinearAcceleration, MeasurementReport, Micros, NavError, NavSolution, NavState15, Sensor, SensorEvent, SourceId,
    Stage, StartState,
};

use super::{AnyIns, ekf, receiver, with_more_receivers, with_scaled_fix};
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
pub struct AnyScheme {
    navigators: Navigators,
    /// That of the config. Each fix is scaled before any INS gets it, because the second one of a cascade is no [`AnyIns`].
    gnss_scale: f64,
}

#[derive(Clone, Debug)]
enum Navigators {
    Single(Box<AnyIns>),
    Federated(Box<Federation>),
    Cascaded(Box<Cascade>),
}

/// Each receiver has an INS for itself. The barometer, the magnetometer and the airspeed sensor are for all of them.
fn heard_by(sensor: Sensor) -> HeardBy {
    match (receiver(sensor), sensor) {
        (Some(number), _) => HeardBy::Local(usize::from(number)),
        (None, Sensor::Position(_) | Sensor::Velocity(_)) => HeardBy::Nobody,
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
        config.check()?;
        // Several INS would each choose a heading of their own.
        let one = EstimatorConfig {
            scheme: Scheme::Single,
            gnss_scale: 1.0,
            heading_search: config.heading_search && config.scheme == Scheme::Single,
            ..config.clone()
        };
        let navigators = match config.scheme {
            Scheme::Single => Navigators::Single(Box::new(AnyIns::new(&one, start, date)?)),
            Scheme::Federated => Navigators::Federated(Box::new(federated(&one, start, date)?)),
            Scheme::Cascaded => Navigators::Cascaded(Box::new(cascaded(&one, start, date)?)),
        };
        Ok(Self {
            navigators,
            gnss_scale: config.gnss_scale,
        })
    }

    const fn estimator(&self) -> &dyn Estimator {
        match &self.navigators {
            Navigators::Single(ins) => &**ins,
            Navigators::Federated(ins) => &**ins,
            Navigators::Cascaded(ins) => &**ins,
        }
    }

    const fn estimator_mut(&mut self) -> &mut dyn Estimator {
        match &mut self.navigators {
            Navigators::Single(ins) => &mut **ins,
            Navigators::Federated(ins) => &mut **ins,
            Navigators::Cascaded(ins) => &mut **ins,
        }
    }

    /// Since when the estimator of this receiver, counted from 0, has been left out. `None` if it hasn't been, or if there is no such receiver.
    /// Only a [federated](Scheme::Federated) INS leaves one out.
    ///
    /// Most often, the receiver contradicts the others. But its estimator is also left out if it can't process a sample of the IMU that
    /// another one can, or if its solution isn't finite. So this alone doesn't show that the receiver is at fault.
    pub fn left_out_since(&self, receiver: u8) -> Option<Micros> {
        match &self.navigators {
            Navigators::Federated(ins) => ins.left_out_since(usize::from(receiver)),
            Navigators::Single(_) | Navigators::Cascaded(_) => None,
        }
    }

    /// The covariances of the biases of the accelerometer and the gyroscope, as [`AnyIns::bias_covariances`] has them.
    /// `None` for a [federated](Scheme::Federated) INS, whose biases are an average that states no uncertainty.
    pub fn bias_covariances(&self) -> Option<(Covariance<Body, LinearAcceleration>, Covariance<Body, AngularRate>)> {
        match &self.navigators {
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
    // The second one has receivers of its own, so the lasting error counts there, too.
    let settings = with_more_receivers(config.ins_config()?);
    let second = Ins::with_custom(ekf(start, &config.calibration_sigmas())?, start.time, settings)?;
    CascadedIns::new(first, second, stage_of as Stages, FIRST_INS, CASCADE_INTERVAL)
}

impl Estimator for AnyScheme {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let event = with_scaled_fix(event, self.gnss_scale);
        self.estimator_mut().handle(&event, report)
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

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::Matrix3;
    use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Velocity};
    use strapdown::uom::si::{angle, length, velocity};
    use strapdown::{
        FixVelocity, Geodetic, GnssFix, ImuIncrement, LatitudeLongitude, PositionFix, Rot, SensorSample, StartBiases,
        StartSigmas, Vec3, VelocityFix, gravity,
    };

    use super::*;
    use crate::config::EstimatorKind;

    const STEP: Micros = Micros(10_000);

    fn place() -> Geodetic {
        let below = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        };
        Geodetic::new(below, Length::default()).unwrap()
    }

    fn start() -> StartState {
        StartState {
            time: Micros(0),
            position: place().to_ecef(),
            velocity: Vec3::zeros(),
            attitude: place().ned_to_ecef() * Rot::level_north(),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::degree>(1.0),
                heading: Angle::new::<angle::degree>(2.0),
                accel_bias: Acceleration::default(),
                gyro_bias: AngularVelocity::default(),
                baro_bias: Length::default(),
                mag_bias: strapdown::uom::si::f64::MagneticFluxDensity::default(),
            },
        }
    }

    /// Ten seconds at rest. Once a second, each of `sources` measures a position a metre off and a velocity, with this
    /// `deviation` in m and a tenth of that in m/s. Source 0 sends a fix.
    fn events(sources: &[u8], deviation: f64) -> Vec<SensorEvent> {
        let position =
            place().to_ecef() + place().ned_to_ecef() * Vec3::north_east_down::<length::meter>(1.0, 0.0, 0.0);
        let variance = deviation * deviation;
        let position_covariance = Covariance::from_si(Matrix3::identity() * variance);
        let velocity_covariance = Covariance::from_si(Matrix3::identity() * (variance * 0.01));
        let force = start().attitude.inverse() * -gravity(&start().position);
        let imu = SensorSample::Imu(ImuIncrement {
            angle: Vec3::zeros(),
            velocity: force * STEP.as_time(),
            interval: STEP,
        });
        let of_source = |source: u8| match source {
            0 => vec![SensorSample::Gnss(GnssFix {
                position,
                position_covariance,
                has_height: true,
                velocity: FixVelocity::Full {
                    velocity: Vec3::zeros(),
                    covariance: velocity_covariance,
                },
            })],
            _ => vec![
                SensorSample::Position(PositionFix {
                    source: SourceId(source),
                    position,
                    covariance: position_covariance,
                    lever_arm: Vec3::zeros(),
                    is_reference: false,
                }),
                SensorSample::Velocity(VelocityFix {
                    source: SourceId(source),
                    velocity: Vec3::zeros(),
                    covariance: velocity_covariance,
                    lever_arm: Vec3::zeros(),
                }),
            ],
        };
        let mut events = Vec::new();
        for step in 1..=1_000_u64 {
            let mut samples = vec![imu];
            if step.is_multiple_of(100) {
                samples.extend(sources.iter().flat_map(|source| of_source(*source)));
            }
            let time = Micros(step.saturating_mul(STEP.0));
            events.extend(samples.into_iter().map(|sample| SensorEvent {
                measured_at: time,
                available_at: time,
                sample,
            }));
        }
        events
    }

    /// The position and its covariance after `events`.
    fn end(scheme: Scheme, gnss_scale: f64, events: &[SensorEvent]) -> ([f64; 3], Matrix3<f64>) {
        let config = EstimatorConfig {
            scheme,
            gnss_scale,
            ..EstimatorConfig::new(EstimatorKind::Ekf)
        };
        let mut estimator = AnyScheme::new(&config, &start(), None).unwrap();
        for event in events {
            estimator.handle(event, &mut |_| {}).unwrap();
        }
        let solution = estimator.solution();
        ((*solution.position.si()).into(), *solution.position_covariance.si())
    }

    /// A scale of 2 is the same as twice the deviations, which are squared and doubled without a rounding.
    #[test]
    fn each_scheme_scales_every_receiver() {
        for scheme in [Scheme::Single, Scheme::Federated, Scheme::Cascaded] {
            for sources in [&[0_u8, 1, 2][..], &[0], &[1], &[2]] {
                let scaled = end(scheme, 2.0, &events(sources, 1.0));
                assert_eq!(
                    scaled,
                    end(scheme, 1.0, &events(sources, 2.0)),
                    "{scheme:?} {sources:?}"
                );
                assert_ne!(
                    scaled,
                    end(scheme, 1.0, &events(sources, 1.0)),
                    "{scheme:?} {sources:?}"
                );
            }
        }
    }

    /// No filter can average it away, however many fixes come.
    #[test]
    fn each_scheme_states_the_lasting_error() {
        for scheme in [Scheme::Single, Scheme::Federated, Scheme::Cascaded] {
            let config = EstimatorConfig {
                scheme,
                gnss_lasting_error_ned_m: Some([3.0; 3]),
                ..EstimatorConfig::new(EstimatorKind::Ekf)
            };
            let mut estimator = AnyScheme::new(&config, &start(), None).unwrap();
            for event in events(&[0, 1, 2], 0.5) {
                estimator.handle(&event, &mut |_| {}).unwrap();
            }
            let stated = estimator.solution().position_covariance.si().diagonal();
            // Those of a federation are independent, so their average is off by less.
            let least = if scheme == Scheme::Federated { 3.0 } else { 9.0 };
            assert!(stated.iter().all(|variance| *variance > least), "{scheme:?}: {stated}");
        }
    }

    /// Without a setting, it is what each receiver states of its fixes.
    #[test]
    fn each_scheme_takes_the_lasting_error_from_its_receivers() {
        for scheme in [Scheme::Single, Scheme::Federated, Scheme::Cascaded] {
            let (_, stated) = end(scheme, 1.0, &events(&[0, 1, 2], 0.5));
            let least = if scheme == Scheme::Federated { 0.07 } else { 0.21 };
            let stated = stated.diagonal();
            assert!(stated.iter().all(|variance| *variance > least), "{scheme:?}: {stated}");
        }
    }

    /// A map is off by another amount each time.
    #[test]
    fn the_second_ins_of_a_cascade_takes_no_lasting_error_from_a_map() {
        let (_, stated) = end(Scheme::Cascaded, 1.0, &events(&[7], 0.5));
        assert!(stated.diagonal().iter().all(|variance| *variance < 0.1), "{stated}");
    }

    /// Receiver 2 moves away to the east by 0.3 m in every second, and its velocity says so, too. Each fix fits the last.
    #[test]
    fn a_federation_says_which_receiver_it_left_out_and_since_when() {
        let speed = Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.3, 0.0);
        let drifting = events(&[0, 1, 2], 0.1).into_iter().map(|mut event| {
            match &mut event.sample {
                SensorSample::Position(fix) if fix.source == SourceId(2) => {
                    fix.position = fix.position + place().ned_to_ecef() * (speed * event.measured_at.as_time());
                }
                SensorSample::Velocity(fix) if fix.source == SourceId(2) => fix.velocity = speed,
                _ => {}
            }
            event
        });
        let drifting: Vec<_> = drifting.collect();
        for scheme in [Scheme::Single, Scheme::Federated, Scheme::Cascaded] {
            let config = EstimatorConfig {
                scheme,
                ..EstimatorConfig::new(EstimatorKind::Ekf)
            };
            let mut estimator = AnyScheme::new(&config, &start(), None).unwrap();
            for event in &drifting {
                estimator.handle(event, &mut |_| {}).unwrap();
            }
            let left_out = [0, 1, 2, 3].map(|receiver| estimator.left_out_since(receiver));
            assert_eq!(left_out[2].is_some(), scheme == Scheme::Federated, "{left_out:?}");
            assert_eq!([left_out[0], left_out[1], left_out[3]], [None; 3]);
        }
    }

    #[test]
    fn a_source_that_is_no_receiver_is_not_scaled() {
        for scheme in [Scheme::Single, Scheme::Federated, Scheme::Cascaded] {
            let map = events(&[7], 1.0);
            assert_eq!(end(scheme, 2.0, &map), end(scheme, 1.0, &map), "{scheme:?}");
        }
    }
}
