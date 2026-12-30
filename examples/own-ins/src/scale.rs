//! The same INS with a state that strapdown doesn't know: the scale error of a sonar, which measures the distance to a
//! beacon.

use core::fmt::Write;

use strapdown::estimate::FilterError;
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use strapdown::nalgebra::{Matrix1, SMatrix, Vector1};
use strapdown::uom::si::f64::Time;
use strapdown::uom::si::length;
use strapdown::{
    BlockSigmas, CustomMeasurement, CustomUpdate, Ecef, Estimator, Fused, Ins, MeasurementKind, NavError, NavState,
    Ned, OutsideBlock, OutsideStates, Position, SensorSample, SourceId, Vec3, WithOutside, blocks,
};

use crate::run::{FIX_EVERY, Failure, Noise, STEPS, config, event, increment, place, start};

const LIST: u32 = blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::outside(1);
type State = NavState<f32, 1, 16, LIST>;
type Filter = WithOutside<Ekf<State>, SonarScale, 1>;

/// By how much the distances are too long, as a part of them.
#[derive(Clone, Copy, Debug)]
struct SonarScale;

impl OutsideBlock<1> for SonarScale {
    const STATES: &'static OutsideStates = &OutsideStates {
        name: "sonar scale",
        states: &[("error", "")],
    };

    fn start_covariance(&self) -> Matrix1<f64> {
        Matrix1::new(0.02 * 0.02)
    }

    fn process_noise(&self, interval: Time) -> Matrix1<f64> {
        Matrix1::new(1e-4 * 1e-4 * interval.value)
    }
}

/// The distance to a beacon, in metres, good to 1 m.
#[derive(Clone, Copy, Debug)]
struct Range {
    beacon: Vec3<Ecef, Position>,
    distance: f32,
}

impl MeasurementModel<State> for Range {
    type Z = Vector1<f32>;
}

impl GaussianMeasurement<State> for Range {
    fn observe(&self, state: &State) -> Vector1<f32> {
        let scale = state.outside::<1>().map_or(0.0, |scale| scale.x);
        Vector1::new(((state.position - self.beacon).si().norm() * (1.0 + scale)) as f32)
    }

    fn measurement_noise(&self, _: &State) -> Matrix1<f32> {
        Matrix1::new(1.0)
    }
}

impl LinearizeMeasurement<State> for Range {
    fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f32, 1, 16>, FilterError> {
        let away = (state.position - self.beacon).si().map(|along| along as f32);
        let mut jacobian = SMatrix::<f32, 1, 16>::zeros();
        jacobian
            .fixed_view_mut::<1, 3>(0, 0)
            .copy_from(&away.normalize().transpose());
        jacobian[(0, 15)] = away.norm();
        Ok(jacobian)
    }
}

impl CustomMeasurement<Filter, f32> for Range {
    fn kind(&self) -> MeasurementKind {
        MeasurementKind::Custom(SourceId(1))
    }

    fn degrees_of_freedom(&self) -> u8 {
        1
    }

    fn check(&self) -> Result<(), NavError> {
        if self.distance.is_finite() {
            return Ok(());
        }
        Err(NavError::Invalid { what: "range" })
    }

    fn fuse(&self, update: CustomUpdate<'_, Filter, f32>) -> Result<Fused, NavError> {
        update.with(self, &Vector1::new(self.distance))
    }
}

/// Navigates for 5 s with distances that are 1 % too long, and writes a line for each.
///
/// # Errors
///
/// Returns a [`Failure`] if the navigation fails or `out` can't be written to.
pub(crate) fn run(out: &mut impl Write) -> Result<(), Failure> {
    let place = place()?;
    let start = start(&place);
    let covariance = start.covariance_with_outside::<f32, _, 1, 16, LIST>(&BlockSigmas::default(), &SonarScale)?;
    let covariance = Dense::new(covariance).map_err(NavError::from)?;
    let filter = Ekf::new(start.mean_with_blocks(), covariance).map_err(NavError::from)?;
    let mut ins = Ins::with_custom(WithOutside::new(filter, SonarScale), start.time, config())?;
    let beside = Vec3::<Ned, _>::north_east_down::<length::meter>(800.0, 600.0, 0.0);
    let beacon = place.to_ecef() + place.ned_to_ecef() * beside;
    let mut noise = Noise::new(2);
    for step in 1..=STEPS {
        let sample = SensorSample::Imu(increment(&place, &start.attitude, &mut noise));
        ins.handle(&event(step, sample), &mut |_| {})?;
        if step.is_multiple_of(FIX_EVERY) {
            let [error, ..] = noise.three(1.0);
            let distance = (1_000.0 * 1.01 + error) as f32;
            ins.handle_custom(event(step, sample).measured_at, Range { beacon, distance }, &mut |_| {})?;
            let scale = ins.state().outside::<1>().map_or(0.0, |scale| scale.x);
            writeln!(out, "range {step:04}  sonar_scale {:016x}", scale.to_bits()).map_err(|_| Failure::Output)?;
        }
    }
    Ok(())
}
