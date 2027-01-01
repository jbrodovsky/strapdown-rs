//! The filter behind its gates, and all that it needs to fuse a measurement of the present.
//!
//! This is what the [history](super::history) stores and goes back to. The gates count what they reject, so they belong
//! to it as much as the state does.

use estimate::FilterError;
use estimate::covariance::{Covariance as _, Dense};
use estimate::filter::{Filter, Predict};
use estimate::gate::{Gate, GateRecovery};
use estimate::gaussian::Ekf;
use nalgebra::{Const, SMatrix, Vector1};
use uom::si::angle::radian;
use uom::si::f64::Length;
use uom::si::length::meter;

use super::history::Step;
use super::models::{GroundModel, Number, NumberModel, Point, PointModel};
use super::process::LocalProcess;
use super::waiting::{Aid, Speed};
use super::{LocalConfig, State};
use crate::baro::height_deviation;
use crate::ins::{GateDecision, update_through_gate};
use crate::planar::wrapped;
use crate::{
    AngularRate, BaroSample, Body, BodySpeedModel, GateConfig, HeadingFix, InsNoise, NavError, Outcome, PositionFix,
    RangeSample, Vec3, VelocityFix, pressure_height,
};

type Matrix16 = SMatrix<f64, 16, 16>;

/// The gates, one for each kind of measurement.
#[derive(Clone, Debug)]
struct Gates {
    /// For the positions that are a reference.
    reference: Gate<f64, Const<3>>,
    position: Gate<f64, Const<3>>,
    /// The same two for the positions without a height.
    ground_reference: Gate<f64, Const<2>>,
    ground_position: Gate<f64, Const<2>>,
    velocity: Gate<f64, Const<3>>,
    heading: Gate<f64, Const<1>>,
    height: Gate<f64, Const<1>>,
    range: Gate<f64, Const<1>>,
    /// For both speeds of odometry.
    speed: Gate<f64, Const<1>>,
}

impl Gates {
    fn new(config: &GateConfig) -> Result<Self, NavError> {
        let probability = config.probability;
        let refused = |_| NavError::Invalid {
            what: "gate probability",
        };
        Ok(Self {
            reference: config.gate()?,
            position: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            ground_reference: config.gate()?,
            ground_position: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            velocity: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            heading: config.gate()?,
            height: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            range: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
            speed: Gate::new(probability, GateRecovery::none()).map_err(refused)?,
        })
    }
}

/// A filter behind its gates.
#[derive(Clone, Debug)]
pub(super) struct GatedFilter {
    filter: Ekf<State>,
    /// The noise outside of gaps.
    noise: InsNoise,
    gates: Option<Gates>,
    /// What the gyroscope read last, with its bias.
    gyro: Vec3<Body, AngularRate>,
    /// Whether the barometer has said how far it is off.
    knows_baro_bias: bool,
}

impl GatedFilter {
    pub(super) fn new(mean: State, covariance: &Matrix16, config: &LocalConfig) -> Result<Self, NavError> {
        Ok(Self {
            filter: filter(mean, covariance)?,
            noise: config.noise,
            gates: config.gate.as_ref().map(Gates::new).transpose()?,
            gyro: Vec3::zeros(),
            knows_baro_bias: false,
        })
    }

    pub(super) fn mean(&self) -> State {
        *self.filter.belief().mean()
    }

    pub(super) fn covariance(&self) -> Matrix16 {
        self.filter.belief().covariance().dense()
    }

    /// Predicts through `step`. If that fails, nothing has changed.
    pub(super) fn predict(&mut self, step: &Step) -> Result<(), FilterError> {
        let noise = self.noise.with_imu(step.noise);
        self.filter.predict(&LocalProcess(noise), &step.motion)?;
        self.gyro = step.gyro;
        Ok(())
    }

    /// Fuses a measurement of the present, with the floor at this height. `None` if it shows nothing now. If that
    /// fails, nothing has changed.
    pub(super) fn fuse(&mut self, aid: &Aid, floor: Option<Length>) -> Result<Option<GateDecision>, NavError> {
        match aid {
            Aid::Position(fix) => self.fuse_position(fix).map(Some),
            Aid::Velocity(fix) => self.fuse_velocity(fix).map(Some),
            Aid::Heading(fix) => self.fuse_heading(fix),
            Aid::Baro(sample) => self.fuse_height(sample).map(Some),
            Aid::Range(sample) => self.fuse_range(sample, floor),
            Aid::Speed(speed) => self.fuse_speed(speed).map(Some),
        }
    }

    fn fuse_position(&mut self, fix: &PositionFix) -> Result<GateDecision, NavError> {
        let model = PointModel {
            shown: Point::Position,
            gyro: *self.gyro.si(),
            lever_arm: *fix.lever_arm.si(),
            covariance: *fix.covariance.si(),
        };
        let position = fix.position.si();
        let gates = self.gates.as_mut();
        if fix.has_height() {
            let gate = gates.map(|gates| {
                if fix.is_reference {
                    &mut gates.reference
                } else {
                    &mut gates.position
                }
            });
            return Ok(update_through_gate(&mut self.filter, gate, &model, position)?);
        }
        let gate = gates.map(|gates| {
            if fix.is_reference {
                &mut gates.ground_reference
            } else {
                &mut gates.ground_position
            }
        });
        let model = GroundModel(model);
        Ok(update_through_gate(&mut self.filter, gate, &model, &position.xy())?)
    }

    fn fuse_velocity(&mut self, fix: &VelocityFix) -> Result<GateDecision, NavError> {
        let model = PointModel {
            shown: Point::Velocity,
            gyro: *self.gyro.si(),
            lever_arm: *fix.lever_arm.si(),
            covariance: *fix.covariance.si(),
        };
        let gate = self.gates.as_mut().map(|gates| &mut gates.velocity);
        Ok(update_through_gate(&mut self.filter, gate, &model, fix.velocity.si())?)
    }

    fn fuse_speed(&mut self, speed: &Speed) -> Result<GateDecision, NavError> {
        let along = if speed.is_to_the_right {
            BodySpeedModel::to_the_right
        } else {
            BodySpeedModel::forward
        };
        let model = along(speed.reading.sigma)?;
        let gate = self.gates.as_mut().map(|gates| &mut gates.speed);
        let measured = Vector1::new(speed.reading.value.value);
        Ok(update_through_gate(&mut self.filter, gate, &model, &measured)?)
    }

    /// `None` if the nose points so far up or down that there is no heading.
    fn fuse_heading(&mut self, fix: &HeadingFix) -> Result<Option<GateDecision>, NavError> {
        let sigma = fix.sigma.get::<radian>();
        let model = NumberModel {
            shown: Number::Heading,
            variance: sigma * sigma,
        };
        if !model.is_upright(&self.mean()) {
            return Ok(None);
        }
        // Of all the headings that mean the same, the nearest to what the filter expects.
        let expected = model.expected(&self.mean());
        let measured = expected + wrapped(fix.heading.get::<radian>() - expected).get::<radian>();
        let gate = self.gates.as_mut().map(|gates| &mut gates.heading);
        let decision = update_through_gate(&mut self.filter, gate, &model, &Vector1::new(measured))?;
        Ok(Some(decision))
    }

    /// `None` without a floor, or if the vehicle is tilted by so much that the sensor looks elsewhere.
    fn fuse_range(&mut self, sample: &RangeSample, floor: Option<Length>) -> Result<Option<GateDecision>, NavError> {
        let Some(floor) = floor else {
            return Ok(None);
        };
        let sigma = sample.sigma.get::<meter>();
        let model = NumberModel {
            shown: Number::Range {
                floor: floor.get::<meter>(),
            },
            variance: sigma * sigma,
        };
        if !model.is_upright(&self.mean()) {
            return Ok(None);
        }
        let gate = self.gates.as_mut().map(|gates| &mut gates.range);
        let measured = Vector1::new(sample.distance.get::<meter>());
        Ok(Some(update_through_gate(&mut self.filter, gate, &model, &measured)?))
    }

    fn fuse_height(&mut self, sample: &BaroSample) -> Result<GateDecision, NavError> {
        let height = pressure_height(sample.pressure)?;
        let sigma = height_deviation(height, sample.sigma)?.get::<meter>();
        let model = NumberModel {
            shown: Number::BaroHeight,
            variance: sigma * sigma,
        };
        if !self.knows_baro_bias {
            self.learn_baro_bias(height, &model)?;
            self.knows_baro_bias = true;
            return Ok(GateDecision {
                outcome: Outcome::Accepted,
                nis: 0.0,
            });
        }
        let gate = self.gates.as_mut().map(|gates| &mut gates.height);
        let measured = Vector1::new(height.get::<meter>());
        Ok(update_through_gate(&mut self.filter, gate, &model, &measured)?)
    }

    /// Takes the first reading of the barometer for the height that the filter has, and the rest for the bias. This is
    /// what an update does if nothing was known of the bias, but without the rounding that a huge variance would bring.
    fn learn_baro_bias(&mut self, height: Length, model: &NumberModel) -> Result<(), NavError> {
        const BIAS: usize = 15;
        let mean = self.mean().with_baro_bias(Length::default());
        let bias = height - Length::new::<meter>(model.expected(&mean));
        // The bias is wrong by the noise, and by as much as the height is wrong the other way.
        let mut errors = Matrix16::identity();
        let of_height = model.expected_change(&mean).map(|change| -change);
        errors.fixed_view_mut::<1, 16>(BIAS, 0).copy_from(&of_height);
        errors.fixed_view_mut::<1, 1>(BIAS, BIAS).fill(0.0);
        let mut covariance = errors * self.covariance() * errors.transpose();
        covariance
            .fixed_view_mut::<1, 1>(BIAS, BIAS)
            .add_scalar_mut(model.variance);
        let symmetric = (covariance + covariance.transpose()) * 0.5;
        self.filter = filter(mean.with_baro_bias(bias), &symmetric)?;
        Ok(())
    }
}

/// The filter with this belief.
fn filter(mean: State, covariance: &Matrix16) -> Result<Ekf<State>, NavError> {
    Ok(Ekf::new(mean, Dense::new(*covariance)?)?.with_covariance_reset(true))
}
