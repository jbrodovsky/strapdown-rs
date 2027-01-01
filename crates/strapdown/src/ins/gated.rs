//! A filter behind its gates, and what of the INS it needs to fuse a measurement.
//!
//! This is what a [history](super::late) stores and goes back to: the gates count what they reject, so they belong to
//! the state as much as the filter does.

use estimate::FilterError;
use estimate::filter::{Estimate, Filter};
use nalgebra::{Matrix3, RealField, SMatrix, Vector1, Vector2, Vector3};
use uom::si::f64::{Length, MagneticFluxDensity, Time, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::tesla;
use uom::si::time;

use super::custom::{CustomMeasurement, CustomUpdate, Fused};
use super::gates::{self, Decision, Gates};
use super::level::{GravityModel, MeanForce};
use super::rest::{ImuMeans, RestModel, standing_velocity};
use super::waiting::{Decisions, Measurement};
use super::{InsConfig, LastingGnssError, own_position_covariance};
use crate::airspeed::{has_airflow, true_airspeed};
use crate::process::ImuNoise;
use crate::state::{Groups, narrow, sensor_errors};
use crate::{
    AirspeedModel, AirspeedSample, AngularRate, BaroModel, BaroSample, Body, BodySpeedModel, Covariance, Ecef,
    EcefPoint, FixVelocity, Geodetic, GnssFix, GroundPositionModel, GroundVelocityModel, InsFilter, InsNoise,
    LinearAcceleration, LinearVelocity, MagModel, MagSample, Motion, NavError, NavState, Ned, Outcome, Position,
    PositionFix, PositionModel, Reading, SideslipModel, Vec3, VelocityFix, VelocityModel, earth_rate, gravity,
    pressure_height,
};

/// `fix` with a position that is less sure along the way of a vehicle that has this `velocity`, because the time of the fix
/// is off by `error`.
fn with_timing_error(fix: &GnssFix, error: Time, velocity: Vec3<Ecef, LinearVelocity>) -> Result<GnssFix, NavError> {
    if error.value == 0.0 {
        return Ok(*fix);
    }
    let to_ned = Geodetic::from_ecef(&fix.position)?.ned_to_ecef().inverse();
    let way = *(to_ned * velocity * error).si();
    let position_covariance = Covariance::from_si(fix.position_covariance.si() + way * way.transpose());
    Ok(GnssFix {
        position_covariance,
        ..*fix
    })
}

/// The `fix` with the part of its stated covariance that is new in each fix, for a filter with
/// [states](NavState::gnss_error) for an error that lasts and is `lasting` in the long run.
///
/// A receiver states all of its error. The states account for `lasting` squared of it, so that much is taken from what
/// is stated along each axis, and never more than 15/16 of the smallest variance: a fix stays at least a quarter as
/// uncertain as its receiver says. Of a fix without a height, only what is stated along north and east counts and changes.
pub(crate) fn new_in_each_fix(fix: &GnssFix, lasting: Length) -> GnssFix {
    let taken = taken_from(fix, lasting);
    if !(taken.is_finite() && taken > 0.0) {
        return *fix;
    }
    let along_down = if fix.has_height { taken } else { 0.0 };
    let taken = Matrix3::from_diagonal(&Vector3::new(taken, taken, along_down));
    GnssFix {
        position_covariance: Covariance::from_si(fix.position_covariance.si() - taken),
        ..*fix
    }
}

/// The variance that [`new_in_each_fix`] takes out along each axis.
fn taken_from(fix: &GnssFix, lasting: Length) -> f64 {
    let wanted = lasting.value * lasting.value;
    if wanted.is_finite() {
        wanted.min(fix.smallest_variance() * (15.0 / 16.0))
    } else {
        0.0
    }
}

/// The `covariance` that a receiver states of a velocity, with an error of `unmodeled` more along each axis.
fn with_unmodeled<const D: usize>(
    covariance: &Covariance<Ned, LinearVelocity, D>,
    unmodeled: Velocity,
) -> Covariance<Ned, LinearVelocity, D> {
    let variance = unmodeled.value * unmodeled.value;
    Covariance::from_si(covariance.si() + SMatrix::from_diagonal_element(variance))
}

/// The motion over one step of the filter.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub(super) motion: Motion,
    /// Of the samples that the motion is from. The random walks are the same in all steps, so a history needn't keep them
    /// with each.
    pub(super) noise: ImuNoise,
    /// What the gyroscope read in the newest of them.
    pub(super) gyro_rate: Vec3<Body, AngularRate>,
}

/// A filter behind its gates.
#[derive(Clone, Debug)]
pub struct GatedFilter<F, T, const E: usize, const N: usize> {
    pub(super) filter: F,
    pub(super) gates: Option<Gates<T>>,
    /// What the gyroscope read last.
    gyro_rate: Vec3<Body, AngularRate>,
    /// What the accelerometer read over the last step, or zero before the first one.
    specific_force: Vec3<Body, LinearAcceleration>,
    /// What the receiver stated of the fixes that the position follows, as standard deviations along north, east and down.
    pub(super) stated_by_receiver: [Length; 3],
}

impl<F, T, const E: usize, const N: usize, const B: u32> GatedFilter<F, T, E, N>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
{
    pub(super) fn new(filter: F, config: &InsConfig) -> Result<Self, NavError> {
        Ok(Self {
            filter,
            gates: config.gate.as_ref().map(Gates::new).transpose()?,
            gyro_rate: Vec3::zeros(),
            specific_force: Vec3::zeros(),
            stated_by_receiver: [Length::default(); 3],
        })
    }

    /// Predicts through `step`, with the random walks of `noise`. If that fails, nothing has changed.
    pub(super) fn predict(&mut self, noise: &InsNoise, step: &Step) -> Result<(), FilterError> {
        self.filter.predict(&noise.with_imu(step.noise), &step.motion)?;
        self.gyro_rate = step.gyro_rate;
        if step.motion.duration.value > 0.0 {
            self.specific_force = step.motion.velocity / step.motion.duration;
        }
        Ok(())
    }

    /// Updates the filter with each part of `measurement` and notes the decisions. If the position of a fix
    /// fails, its velocity is not tried; if it is only rejected, the velocity is.
    pub(super) fn update<X: CustomMeasurement<F, T>>(
        &mut self,
        config: &InsConfig,
        measurement: &Measurement<X>,
        decisions: &mut Decisions,
    ) -> Result<(), NavError> {
        let [first, second] = decisions;
        match measurement {
            Measurement::Gnss(fix) => {
                *first = Some(self.follow_position(config, fix)?);
                *second = self.update_velocity(config, fix)?;
            }
            Measurement::Baro(sample) => *first = Some(self.update_height(sample)?),
            Measurement::Mag(sample) => *first = self.update_heading(config, sample)?,
            Measurement::Airspeed { sample, .. } => *decisions = self.update_airspeed(config, sample)?,
            Measurement::Position(fix) => *first = Some(self.follow_other_position(config, fix)?),
            Measurement::Velocity(fix) => *first = Some(self.update_other_velocity(fix)?),
            Measurement::Odometry(sample) => {
                *decisions = self.update_speeds(sample.forward, sample.right, |model| model)?;
            }
            Measurement::WaterSpeed(sample) => {
                *decisions = self.update_speeds(sample.forward, sample.right, BodySpeedModel::through_the_water)?;
            }
            Measurement::Gravity(mean) => *first = Some(self.update_level(mean)?),
            Measurement::Standing(standing) => {
                let decision = self.update_standing()?;
                *first = Some(decision);
                if standing.are_news && decision.outcome == Outcome::Accepted {
                    *second = Some(self.update_at_rest(&standing.means)?);
                }
            }
            Measurement::Custom {
                measurement,
                degrees_of_freedom,
                ..
            } => *first = self.update_custom(measurement, *degrees_of_freedom)?,
        }
        Ok(())
    }

    /// [Updates](Self::update_position) the filter with the position of `fix`. If it is fused, the lasting error follows what
    /// the receiver states of it, by as much as the position does.
    fn follow_position(&mut self, config: &InsConfig, fix: &GnssFix) -> Result<Decision, NavError> {
        if matches!(config.lasting_gnss_error, LastingGnssError::NorthEastDown(_)) {
            return self.update_position(config, fix);
        }
        let own = own_position_covariance(&self.filter.mean(), &self.filter.covariance());
        let decision = self.update_position(config, fix)?;
        if decision.outcome != Outcome::Rejected {
            let known = if fix.has_height { 3 } else { 2 };
            self.follow_stated_error(&fix.position_covariance, known, &own);
        }
        Ok(decision)
    }

    /// The same for a position that isn't a fix, if its source is [one more receiver](LastingGnssError::AsStatedByMore).
    fn follow_other_position(&mut self, config: &InsConfig, fix: &PositionFix) -> Result<Decision, NavError> {
        if !config.lasting_gnss_error.is_stated_by(fix.source) {
            return self.update_other_position(fix);
        }
        let own = own_position_covariance(&self.filter.mean(), &self.filter.covariance());
        let decision = self.update_other_position(fix)?;
        if decision.outcome != Outcome::Rejected {
            self.follow_stated_error(&fix.covariance, 3, &own);
        }
        Ok(decision)
    }

    /// Moves the lasting error towards what a receiver has `stated` of a position, given the filter's `own` covariance before it. Only the
    /// first `known` axes count: a fix without a height says nothing about that.
    fn follow_stated_error(
        &mut self,
        stated: &Covariance<Ned, Position>,
        known: usize,
        own: &Covariance<Ned, Position>,
    ) {
        let own = own.si().diagonal();
        let stated = stated.si().diagonal();
        let deviations = self.stated_by_receiver.iter_mut().take(known);
        for (deviation, (own, stated)) in deviations.zip(own.iter().zip(&stated)) {
            let gain = own / (own + stated);
            // Not if the filter's covariance is lost: a NaN would stay for good.
            if gain.is_finite() {
                *deviation += (Length::new::<meter>(libm::sqrt(*stated)) - *deviation) * gain;
            }
        }
    }

    /// Updates the filter with the position of `fix`, or with its place alone if it has no height, unless the gate
    /// rejects that.
    fn update_position(&mut self, config: &InsConfig, fix: &GnssFix) -> Result<Decision, NavError> {
        let stated = fix.position_covariance;
        let fix = &with_timing_error(fix, config.gnss_timing_error, self.filter.mean().velocity)?;
        let has_states = Groups::chosen::<N, B>().gnss_error.is_some();
        let lasting = config.noise.blocks.gnss_error.deviation;
        let fix = &if has_states {
            new_in_each_fix(fix, lasting)
        } else {
            *fix
        };
        if !fix.has_height {
            let model = GroundPositionModel::new(fix, config.gnss_lever_arm)?.stated_as(stated);
            let gate = self.gates.as_mut().map(|gates| &mut gates.ground_position);
            return Ok(gates::update(&mut self.filter, gate, &model, &Vector2::zeros())?);
        }
        let model = PositionModel::new(fix, config.gnss_lever_arm)?.stated_as(stated);
        let gate = self.gates.as_mut().map(|gates| &mut gates.position);
        let measurement = EcefPoint::new(fix.position);
        Ok(gates::update(&mut self.filter, gate, &model, &measurement)?)
    }

    /// The acceleration of the vehicle relative to the Earth over the last step, with the errors of the IMU taken out as
    /// [`mechanize`](crate::mechanize) does. It is zero before the first step, and for a filter that has no use for it because
    /// it has no delay of the receiver.
    fn acceleration(&self) -> Vec3<Ecef, LinearAcceleration> {
        if Groups::chosen::<N, B>().gnss_delay.is_none() || self.specific_force == Vec3::zeros() {
            return Vec3::zeros();
        }
        let state = self.filter.mean();
        let coriolis = earth_rate().cross(state.velocity) * 2.0;
        let over_a_second = Motion {
            rotation: Vec3::zeros(),
            velocity: self.specific_force * Time::new::<time::second>(1.0),
            duration: Time::new::<time::second>(1.0),
        };
        let (_, error) = sensor_errors(&state, &over_a_second);
        state.attitude * ((over_a_second.velocity - error) / over_a_second.duration) + gravity(&state.position)
            - coriolis
    }

    /// Updates the filter with the velocity of `fix`, if it has one and its gate doesn't reject it.
    fn update_velocity(&mut self, config: &InsConfig, fix: &GnssFix) -> Result<Option<Decision>, NavError> {
        let lever_arm = config.gnss_lever_arm;
        let rate = self.gyro_rate;
        let unmodeled = config.unmodeled_gnss_velocity;
        let acceleration = self.acceleration();
        let decision = match &fix.velocity {
            FixVelocity::None => return Ok(None),
            FixVelocity::Ground {
                north,
                east,
                covariance,
            } => {
                let covariance = with_unmodeled(covariance, unmodeled);
                let model = GroundVelocityModel::new(&covariance, lever_arm, rate).with_acceleration(acceleration);
                let gate = self.gates.as_mut().map(|gates| &mut gates.ground_velocity);
                let measurement = Vector2::new(north.value, east.value).map(narrow);
                gates::update(&mut self.filter, gate, &model, &measurement)?
            }
            FixVelocity::Full { velocity, covariance } => {
                let covariance = with_unmodeled(covariance, unmodeled);
                let model =
                    VelocityModel::new(&fix.position, &covariance, lever_arm, rate)?.with_acceleration(acceleration);
                let gate = self.gates.as_mut().map(|gates| &mut gates.velocity);
                gates::update(&mut self.filter, gate, &model, &velocity.si().map(narrow))?
            }
        };
        Ok(Some(decision))
    }

    /// Updates the filter with the height that a barometer gives, unless its gate rejects that.
    fn update_height(&mut self, sample: &BaroSample) -> Result<Decision, NavError> {
        let height = pressure_height(sample.pressure)?;
        let model = BaroModel::new(height, sample.sigma)?;
        let gate = self.gates.as_mut().map(|gates| &mut gates.height);
        let measurement = Vector1::new(narrow(height.value));
        Ok(gates::update(&mut self.filter, gate, &model, &measurement)?)
    }

    /// Updates the filter with the turn that a magnetometer shows, if it shows one and its gate doesn't reject
    /// it.
    fn update_heading(&mut self, config: &InsConfig, sample: &MagSample) -> Result<Option<Decision>, NavError> {
        let Some(field) = config.magnetic_field else {
            return Ok(None);
        };
        let unmodeled = config.unmodeled_magnetic_field;
        let sigma = MagneticFluxDensity::new::<tesla>(libm::hypot(sample.sigma.value, unmodeled.value));
        let model = MagModel::new(&self.filter.mean(), field, sigma)?;
        let Some(turn) = model.measured_turn(sample.field) else {
            return Ok(None);
        };
        let gate = self.gates.as_mut().map(|gates| &mut gates.heading);
        Ok(Some(gates::update(&mut self.filter, gate, &model, &turn)?))
    }

    /// Updates the filter with a position that isn't from GNSS, unless its gate rejects that. Only the gate of a reference
    /// has a way back.
    fn update_other_position(&mut self, fix: &PositionFix) -> Result<Decision, NavError> {
        let model = PositionModel::of_other(fix)?;
        let gate = self.gates.as_mut().map(|gates| {
            if fix.is_reference {
                &mut gates.reference
            } else {
                gates.others.for_dimension::<3>()
            }
        });
        let measurement = EcefPoint::new(fix.position);
        Ok(gates::update(&mut self.filter, gate, &model, &measurement)?)
    }

    /// Fuses an airspeed, and then that the vehicle doesn't slip sideways, if the config asks for that. Neither is used below
    /// the [least airspeed](InsConfig::least_airspeed), where the standard atmosphere has no air, or while the filter takes the
    /// vehicle to stand still in the air.
    fn update_airspeed(&mut self, config: &InsConfig, sample: &AirspeedSample) -> Result<Decisions, NavError> {
        let height = Geodetic::from_ecef(&self.filter.mean().position)?.height();
        let Some([airspeed, sigma]) = true_airspeed(sample.dynamic_pressure, sample.sigma, height)
            .filter(|[airspeed, _]| *airspeed >= config.least_airspeed && has_airflow(&self.filter.mean()))
        else {
            return Ok([None; 2]);
        };
        let model = AirspeedModel::new(sigma)?;
        let gate = self.gates.as_mut().map(|gates| &mut gates.airspeed);
        let measurement = Vector1::new(narrow(airspeed.value));
        let on_airspeed = gates::update(&mut self.filter, gate, &model, &measurement)?;
        let Some(sideslip) = config.sideslip else {
            return Ok([Some(on_airspeed), None]);
        };
        let model = SideslipModel::new(airspeed, sideslip)?;
        let gate = self.gates.as_mut().map(|gates| &mut gates.sideslip);
        let on_sideslip = gates::update(&mut self.filter, gate, &model, &Vector1::zeros())?;
        Ok([Some(on_airspeed), Some(on_sideslip)])
    }

    /// Updates the filter with a velocity that isn't from GNSS, unless its gate rejects that.
    fn update_other_velocity(&mut self, fix: &VelocityFix) -> Result<Decision, NavError> {
        let place = self.filter.mean().position;
        let model = VelocityModel::of_other(&place, &fix.covariance, fix.lever_arm, self.gyro_rate)?;
        let velocity = Geodetic::from_ecef(&place)?.ned_to_ecef() * fix.velocity;
        let gate = self.gates.as_mut().map(|gates| gates.others.for_dimension::<3>());
        Ok(gates::update(
            &mut self.filter,
            gate,
            &model,
            &velocity.si().map(narrow),
        )?)
    }

    /// Updates the filter with each of two speeds along the axes of the vehicle by itself, unless its gate rejects that: first
    /// the one forward, then the one to the right. `against` says against what they were measured.
    fn update_speeds(
        &mut self,
        forward: Option<Reading<Velocity>>,
        right: Option<Reading<Velocity>>,
        against: impl Fn(BodySpeedModel<T>) -> BodySpeedModel<T>,
    ) -> Result<Decisions, NavError> {
        let mut decisions = [None; 2];
        let models = [
            forward.map(|speed| (speed.value, BodySpeedModel::forward(speed.sigma))),
            right.map(|speed| (speed.value, BodySpeedModel::to_the_right(speed.sigma))),
        ];
        for (decision, reading) in decisions.iter_mut().zip(models) {
            let Some((speed, model)) = reading else { continue };
            let gate = self.gates.as_mut().map(|gates| gates.others.for_dimension::<1>());
            let measurement = Vector1::new(narrow(speed.value));
            *decision = Some(gates::update(&mut self.filter, gate, &against(model?), &measurement)?);
        }
        Ok(decisions)
    }

    /// Updates the filter with a velocity of zero, unless its gate rejects that.
    fn update_standing(&mut self) -> Result<Decision, NavError> {
        let model = standing_velocity(&self.filter.mean())?;
        let gate = self.gates.as_mut().map(|gates| gates.others.for_dimension::<3>());
        Ok(gates::update(&mut self.filter, gate, &model, &Vector3::zeros())?)
    }

    /// Updates the filter with what its IMU reads at rest, unless its gate rejects that.
    fn update_at_rest(&mut self, means: &ImuMeans) -> Result<Decision, NavError> {
        let model = RestModel::new(means.by_filter);
        let gate = self.gates.as_mut().map(|gates| gates.others.for_dimension::<6>());
        Ok(gates::update(
            &mut self.filter,
            gate,
            &model,
            &means.values.map(narrow),
        )?)
    }

    /// Updates the filter with a mean specific force, as that of a vehicle that doesn't accelerate, unless its gate rejects that.
    fn update_level(&mut self, mean: &MeanForce) -> Result<Decision, NavError> {
        let model = GravityModel::new(mean);
        let gate = self.gates.as_mut().map(|gates| gates.others.for_dimension::<3>());
        let measurement = mean.force.si().map(narrow);
        Ok(gates::update(&mut self.filter, gate, &model, &measurement)?)
    }

    /// Lets a custom measurement update the filter, unless its gate rejects that or it shows nothing.
    fn update_custom<X: CustomMeasurement<F, T>>(
        &mut self,
        measurement: &X,
        degrees_of_freedom: u8,
    ) -> Result<Option<Decision>, NavError> {
        let update = CustomUpdate {
            gyro_rate: self.gyro_rate,
            filter: &mut self.filter,
            gates: self.gates.as_mut().map(|gates| &mut gates.others),
            degrees_of_freedom,
        };
        let Fused(decision) = measurement.fuse(update)?;
        Ok(decision)
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32> Filter for GatedFilter<F, T, E, N>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
{
    type State = NavState<T, E, N, B>;
    type Belief = F::Belief;

    fn belief(&self) -> &F::Belief {
        self.filter.belief()
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32> Estimate for GatedFilter<F, T, E, N>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
{
    fn estimate(&self) -> Result<NavState<T, E, N, B>, FilterError> {
        Ok(self.filter.mean())
    }
}

#[cfg(test)]
mod tests {
    use estimate::covariance::Dense;
    use estimate::gaussian::Ekf;
    use nalgebra::Matrix3;

    use super::super::tests::{STEP, config, rest, start};
    use super::*;
    use crate::{BlockSigmas, ImuCalibration, ImuIncrement, blocks};

    const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::IMU_CALIBRATION | blocks::GNSS_DELAY;
    type Calibrated = NavState<f64, 19, 34, LIST>;

    /// The errors of an IMU of which the filter knows all.
    fn calibration() -> ImuCalibration {
        let accel = Matrix3::new(0.02, 0.01, -0.03, 0.004, -0.01, 0.02, -0.01, 0.005, 0.03);
        ImuCalibration {
            accel,
            gyro: accel * -0.5,
        }
    }

    /// At rest, the accelerometer reads up to 0.3 m/s^2 too much, and none of that is an acceleration.
    #[test]
    fn a_vehicle_at_rest_does_not_accelerate_however_its_imu_is_scaled() {
        let mean: Calibrated = start().mean_with_blocks();
        let mean = mean.with_imu_calibration(&calibration());
        let covariance = start()
            .covariance_with_blocks::<f64, 34, LIST>(&BlockSigmas::default())
            .unwrap();
        let filter = Ekf::new(mean, Dense::new(covariance).unwrap()).unwrap();
        let mut gated = GatedFilter::new(filter, &config()).unwrap();
        assert_eq!(gated.acceleration(), Vec3::zeros());
        let true_motion = rest(STEP);
        let measured = ImuIncrement {
            angle: true_motion.angle + Vec3::from_si(calibration().gyro * true_motion.angle.si()),
            velocity: true_motion.velocity + Vec3::from_si(calibration().accel * true_motion.velocity.si()),
            interval: STEP,
        };
        let step = Step {
            motion: Motion::corrected(None, &measured),
            noise: (&config().noise).into(),
            gyro_rate: Vec3::zeros(),
        };
        gated.predict(&config().noise, &step).unwrap();
        // The matrices are taken for those of the measured motion, so their squares are left: 1.6e-3 of gravity at most.
        let acceleration = gated.acceleration().si().norm();
        assert!(acceleration < 0.02, "{acceleration} m/s^2");
    }
}
