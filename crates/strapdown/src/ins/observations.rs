//! Which measurements an INS can fuse, and which states each shows.

use super::InsConfig;
use crate::layout::{ANY, by};
use crate::mag::horizontal;
use crate::{MeasurementKind, Observation, StateBlock, StateLayout};

/// The lever arm of the antenna makes its position depend on the attitude, and its velocity on the attitude and on how fast the
/// vehicle turns, which is what the gyroscope reads without its bias.
fn of_gnss(config: &InsConfig, layout: &StateLayout) -> [Option<Observation>; 2] {
    use StateBlock::{Attitude, GnssLeverArm, GyroBias, Position, Velocity};
    // A filter with states for the error of the lever arm takes the antenna to be beside the IMU, wherever the settings put it.
    let is_beside = layout.has(GnssLeverArm) || config.gnss_lever_arm.si().iter().any(|along| *along != 0.0);
    let (position, velocity): (&[_], &[_]) = if is_beside {
        (
            &[Position, Attitude, GnssLeverArm],
            &[Velocity, Attitude, GyroBias, GnssLeverArm],
        )
    } else {
        (&[Position], &[Velocity])
    };
    [
        Some(by(MeasurementKind::GnssPosition, layout.select_blocks(position))),
        Some(by(MeasurementKind::GnssVelocity, layout.select_blocks(velocity))),
    ]
}

/// What the INS knows of a vehicle that stands, or that hardly accelerates.
fn of_rest(config: &InsConfig, layout: &StateLayout) -> [Option<Observation>; 3] {
    use StateBlock::{AccelBias, AccelCalibration, Attitude, GyroBias, GyroCalibration, Velocity};
    let blocks = |blocks: &[StateBlock]| layout.select_blocks(blocks);
    let at_rest = blocks(&[Attitude, AccelBias, GyroBias, AccelCalibration, GyroCalibration]);
    let level = if config.moves_nose_first {
        blocks(&[Velocity, Attitude, AccelBias])
    } else {
        blocks(&[Attitude, AccelBias])
    };
    let stands = config.standstill.is_some();
    [
        stands.then(|| by(MeasurementKind::StandingStill, blocks(&[Velocity]))),
        stands.then(|| by(MeasurementKind::ImuAtRest, at_rest)),
        config.unaided_acceleration.map(|_| by(MeasurementKind::Gravity, level)),
    ]
}

/// Those of the sensors that need states of their own.
fn of_other_sensors(config: &InsConfig, layout: &StateLayout) -> [Option<Observation>; 4] {
    use StateBlock::{Attitude, BaroBias, MagBias, Position, Velocity, Wind};
    let blocks = |blocks: &[StateBlock]| layout.select_blocks(blocks);
    // An INS refuses a magnetic field without the state for the magnetometer's bias.
    let field = config
        .magnetic_field
        .and_then(horizontal)
        .filter(|_| layout.has(MagBias));
    let through_air = layout.has(Wind);
    [
        layout
            .has(BaroBias)
            .then(|| by(MeasurementKind::BaroHeight, blocks(&[Position, BaroBias]))),
        field.map(|_| by(MeasurementKind::MagHeading, blocks(&[Attitude, MagBias]))),
        through_air.then(|| by(MeasurementKind::Airspeed, blocks(&[Velocity, Wind]))),
        config
            .sideslip
            .filter(|_| through_air)
            .map(|_| by(MeasurementKind::Sideslip, blocks(&[Velocity, Attitude, Wind]))),
    ]
}

/// All of them.
pub(super) fn of(config: &InsConfig, layout: &StateLayout) -> impl Iterator<Item = Observation> + use<> {
    let position = layout.select_blocks(&[StateBlock::Position]);
    let velocity = layout.select_blocks(&[StateBlock::Velocity]);
    let from_others = [
        by(MeasurementKind::Position(ANY), position),
        by(MeasurementKind::Velocity(ANY), velocity),
    ];
    let known = of_gnss(config, layout)
        .into_iter()
        .chain(of_other_sensors(config, layout))
        .chain(of_rest(config, layout));
    known.flatten().chain(from_others)
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use estimate::model::LinearizeMeasurement;
    use nalgebra::{Const, SMatrix, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Pressure, Velocity};

    use super::super::level::{GravityModel, MeanForce};
    use super::super::rest::{RestModel, standing_velocity};
    use super::*;
    use crate::layout::tests::{assert_shows, some_noise};
    use crate::process::sample_of;
    use crate::{
        AirspeedModel, BaroModel, Covariance, MagModel, Movement, NavState15, PositionModel, SideslipModel, Vec3,
        VelocityModel,
    };
    use crate::{FixVelocity, GnssFix};
    use crate::{NavState, blocks};

    /// Settings with which everything is used, and the antenna at `lever_arm`.
    fn everything(lever_arm: Vector3<f64>, moves_nose_first: bool) -> InsConfig {
        let noise = some_noise();
        let still = Movement {
            accel_spread: Acceleration::default(),
            accel_offset: Acceleration::default(),
            gyro_spread: AngularVelocity::default(),
            gyro_mean: AngularVelocity::default(),
        };
        InsConfig {
            gnss_lever_arm: Vec3::from_si(lever_arm),
            magnetic_field: Some(Vec3::from_si(Vector3::new(2e-5, 0.0, 4e-5))),
            unaided_acceleration: Some(Acceleration::default()),
            moves_nose_first,
            sideslip: Some(Angle::default()),
            standstill: Some(still),
            ..InsConfig::new(noise)
        }
    }

    /// Checks, for a state with a list of blocks, that each measurement depends on the states that it is said to show.
    macro_rules! each_measurement_shows {
        ($name:ident, $extra:literal, $states:literal, $blocks:expr, $count:literal) => {
            #[test]
            fn $name() {
                fn jacobian<M, const R: usize>(model: &M) -> SMatrix<f64, R, $states>
                where
                    M: LinearizeMeasurement<NavState<f64, $extra, $states, { $blocks }>>,
                    M::Z: estimate::manifold::Manifold<Scalar = f64, Dim = Const<R>>,
                {
                    model
                        .observation_jacobian(&sample_of::<$extra, $states, { $blocks }>())
                        .unwrap()
                }
                let state = sample_of::<$extra, $states, { $blocks }>();

                let rate = Vec3::from_si(Vector3::new(0.3, -0.2, 0.5));
                let one = Velocity::new::<uom::si::velocity::meter_per_second>(1.0);
                for (lever_arm, moves_nose_first) in [(Vector3::zeros(), false), (Vector3::new(0.4, -0.3, 0.2), true)] {
                    let config = everything(lever_arm, moves_nose_first);
                    let ned = Covariance::from_si(nalgebra::Matrix3::identity());
                    let velocity = |arm, rate| {
                        VelocityModel::<f64>::new(&state.position, &Covariance::from_si(*ned.si()), arm, rate).unwrap()
                    };
                    let mean = MeanForce {
                        force: Vec3::zeros(),
                        turn_rate: if moves_nose_first { rate } else { Vec3::zeros() },
                        sigma: Acceleration::new::<uom::si::acceleration::meter_per_second_squared>(1.0),
                    };
                    let fix = GnssFix {
                        position: state.position,
                        position_covariance: ned,
                        has_height: true,
                        velocity: FixVelocity::None,
                    };
                    let mut count = 0_usize;
                    for Observation { observer, states } in
                        config.observations(&NavState::<f64, $extra, $states, { $blocks }>::layout())
                    {
                        let crate::Observer::Measurement(kind) = observer else {
                            panic!("{observer:?}");
                        };
                        let name = observer.name();
                        match kind {
                            MeasurementKind::GnssPosition => {
                                let model = PositionModel::new(&fix, config.gnss_lever_arm).unwrap();
                                assert_shows(name, states, &jacobian(&model));
                            }
                            MeasurementKind::Position(_) => {
                                let other = crate::PositionFix {
                                    source: crate::SourceId(1),
                                    position: fix.position,
                                    covariance: fix.position_covariance,
                                    lever_arm: Vec3::zeros(),
                                    is_reference: false,
                                };
                                let model = PositionModel::of_other(&other).unwrap();
                                assert_shows(name, states, &jacobian(&model));
                            }
                            MeasurementKind::GnssVelocity => {
                                let model = velocity(config.gnss_lever_arm, rate).of_the_gnss_antenna();
                                assert_shows(name, states, &jacobian(&model));
                            }
                            MeasurementKind::Velocity(_) => {
                                assert_shows(name, states, &jacobian(&velocity(Vec3::zeros(), rate)));
                            }
                            MeasurementKind::BaroHeight => {
                                let sigma = Pressure::new::<uom::si::pressure::pascal>(1.0);
                                let model = BaroModel::new(Length::default(), sigma).unwrap();
                                assert_shows(name, states, &jacobian(&model));
                            }
                            MeasurementKind::MagHeading => {
                                let sigma = uom::si::f64::MagneticFluxDensity::new::<
                                    uom::si::magnetic_flux_density::tesla,
                                >(1e-6);
                                let model = MagModel::new(&state, config.magnetic_field.unwrap(), sigma).unwrap();
                                assert_shows(name, states, &jacobian(&model));
                            }
                            MeasurementKind::Airspeed => {
                                assert_shows(name, states, &jacobian(&AirspeedModel::new(one).unwrap()));
                            }
                            MeasurementKind::Sideslip => {
                                let angle = Angle::new::<uom::si::angle::radian>(0.1);
                                assert_shows(name, states, &jacobian(&SideslipModel::new(one, angle).unwrap()));
                            }
                            MeasurementKind::StandingStill => {
                                assert_shows(name, states, &jacobian(&standing_velocity(&state).unwrap()));
                            }
                            MeasurementKind::ImuAtRest => {
                                assert_shows(name, states, &jacobian(&RestModel::new([1.0, 1.0])));
                            }
                            MeasurementKind::Gravity => {
                                assert_shows(name, states, &jacobian(&GravityModel::new(&mean)));
                            }
                            other => panic!("{other:?} has no model here"),
                        }
                        count = count.saturating_add(1);
                    }
                    assert_eq!(count, $count);
                }
            }
        };
    }

    each_measurement_shows!(
        each_measurement_depends_on_the_states_that_it_shows,
        24,
        39,
        blocks::STANDARD,
        11
    );
    each_measurement_shows!(of_nine_states_each_measurement_shows_its_own, 0, 9, blocks::NONE, 7);
    each_measurement_shows!(
        with_the_lever_arm_each_measurement_shows_its_own,
        3,
        18,
        crate::process::WITH_THE_LEVER_ARM,
        7
    );
    each_measurement_shows!(
        with_a_magnetometer_alone_each_measurement_shows_its_own,
        3,
        18,
        blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::MAG_BIAS,
        8
    );
    each_measurement_shows!(
        with_wind_and_no_bias_each_measurement_shows_its_own,
        2,
        11,
        blocks::WIND,
        9
    );

    #[test]
    fn a_filter_without_states_for_a_sensor_does_not_use_it() {
        let noise = some_noise();
        let layout = NavState15::<f64>::layout();
        let config = InsConfig::new(noise);
        let names: Vec<_> = config.observations(&layout).map(|seen| seen.observer.name()).collect();
        assert_eq!(names, ["gnss_position", "gnss_velocity", "position", "velocity"]);
        let sideslip = InsConfig {
            sideslip: Some(Angle::default()),
            ..config
        };
        assert_eq!(sideslip.observations(&layout).count(), 4);
    }
}
