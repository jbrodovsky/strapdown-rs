//! Which measurements an INS can fuse, and which states each shows.

use super::InsConfig;
use crate::layout::{ANY, by};
use crate::mag::horizontal;
use crate::{MeasurementKind, Observation, StateBlock, StateLayout};

/// The lever arm of the antenna makes its position depend on the attitude, and its velocity on the attitude and on how fast the
/// vehicle turns, which is what the gyroscope reads without its bias.
fn of_gnss(config: &InsConfig, layout: &StateLayout) -> [Option<Observation>; 2] {
    use StateBlock::{Attitude, GnssDelay, GnssError, GnssLeverArm, GyroBias, Position, Velocity};
    // A filter with states for the error of the lever arm takes the antenna to be beside the IMU, wherever the settings put it.
    let is_beside = layout.has(GnssLeverArm) || config.gnss_lever_arm.si().iter().any(|along| *along != 0.0);
    // Blocks that the layout doesn't have are left out when they are selected.
    let (position, velocity): (&[_], &[_]) = match (is_beside, layout.has(GnssDelay)) {
        // A fix that is late is off by the velocity.
        (true, true) => (
            &[Position, Velocity, Attitude, GnssLeverArm, GnssError, GnssDelay],
            &[Velocity, Attitude, GyroBias, GnssLeverArm, GnssDelay],
        ),
        (true, false) => (
            &[Position, Attitude, GnssLeverArm, GnssError],
            &[Velocity, Attitude, GyroBias, GnssLeverArm],
        ),
        (false, true) => (&[Position, Velocity, GnssError, GnssDelay], &[Velocity, GnssDelay]),
        (false, false) => (&[Position, GnssError], &[Velocity]),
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
    let over_ground = layout.select_blocks(&[StateBlock::Velocity, StateBlock::Attitude, StateBlock::OdometerScale]);
    let through_water = layout.select_blocks(&[StateBlock::Velocity, StateBlock::Attitude, StateBlock::WaterCurrent]);
    let through_water = layout
        .has(StateBlock::WaterCurrent)
        .then(|| by(MeasurementKind::WaterSpeed(ANY), through_water));
    let from_others = [
        by(MeasurementKind::Position(ANY), position),
        by(MeasurementKind::Velocity(ANY), velocity),
        by(MeasurementKind::Odometry(ANY), over_ground),
    ];
    let known = of_gnss(config, layout)
        .into_iter()
        .chain(of_other_sensors(config, layout))
        .chain(of_rest(config, layout));
    known.flatten().chain(from_others).chain(through_water)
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
        AirspeedModel, BaroModel, BodySpeedModel, Covariance, MagModel, Movement, NavState15, PositionModel,
        SideslipModel, Vec3, VelocityModel,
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
    /// The Jacobian of a model at a state.
    fn jacobian<M, const R: usize, const E: usize, const N: usize, const B: u32>(
        model: &M,
        state: &NavState<f64, E, N, B>,
    ) -> SMatrix<f64, R, N>
    where
        M: LinearizeMeasurement<NavState<f64, E, N, B>>,
        M::Z: estimate::manifold::Manifold<Scalar = f64, Dim = Const<R>>,
    {
        model.observation_jacobian(state).unwrap()
    }

    /// Checks that each measurement of a config with everything depends on the states that it is said to show, for
    /// the state with these blocks, and that there are `count` of them.
    fn each_measurement_shows<const E: usize, const N: usize, const B: u32>(count: usize) {
        let state = sample_of::<E, N, B>();

        let rate = Vec3::from_si(Vector3::new(0.3, -0.2, 0.5));
        let one = Velocity::new::<uom::si::velocity::meter_per_second>(1.0);
        for (lever_arm, moves_nose_first) in [(Vector3::zeros(), false), (Vector3::new(0.4, -0.3, 0.2), true)] {
            let config = everything(lever_arm, moves_nose_first);
            let ned = Covariance::from_si(nalgebra::Matrix3::identity());
            let covariance = Covariance::from_si(*ned.si());
            let velocity = |arm, rate| {
                let model = VelocityModel::<f64>::new(&state.position, &covariance, arm, rate).unwrap();
                model.with_acceleration(Vec3::from_si(Vector3::new(1.0, 2.0, 3.0)))
            };
            let other_velocity =
                |rate| VelocityModel::<f64>::of_other(&state.position, &covariance, Vec3::zeros(), rate).unwrap();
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
            let speeds = |against: fn(BodySpeedModel<f64>) -> BodySpeedModel<f64>| {
                let one = Velocity::new::<uom::si::velocity::meter_per_second>(1.0);
                let forward = against(BodySpeedModel::forward(one).unwrap());
                let right = against(BodySpeedModel::to_the_right(one).unwrap());
                SMatrix::<f64, 2, N>::from_rows(&[jacobian(&forward, &state), jacobian(&right, &state)])
            };
            let mut found = 0_usize;
            for Observation { observer, states } in config.observations(&NavState::<f64, E, N, B>::layout()) {
                let crate::Observer::Measurement(kind) = observer else {
                    panic!("{observer:?}");
                };
                let name = observer.name();
                match kind {
                    MeasurementKind::GnssPosition => {
                        let model = PositionModel::new(&fix, config.gnss_lever_arm).unwrap();
                        assert_shows(name, states, &jacobian(&model, &state));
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
                        assert_shows(name, states, &jacobian(&model, &state));
                    }
                    MeasurementKind::GnssVelocity => {
                        let model = velocity(config.gnss_lever_arm, rate);
                        assert_shows(name, states, &jacobian(&model, &state));
                    }
                    MeasurementKind::Velocity(_) => {
                        assert_shows(name, states, &jacobian(&other_velocity(rate), &state));
                    }
                    MeasurementKind::BaroHeight => {
                        let sigma = Pressure::new::<uom::si::pressure::pascal>(1.0);
                        let model = BaroModel::new(Length::default(), sigma).unwrap();
                        assert_shows(name, states, &jacobian(&model, &state));
                    }
                    MeasurementKind::MagHeading => {
                        let sigma =
                            uom::si::f64::MagneticFluxDensity::new::<uom::si::magnetic_flux_density::tesla>(1e-6);
                        let model = MagModel::new(&state, config.magnetic_field.unwrap(), sigma).unwrap();
                        assert_shows(name, states, &jacobian(&model, &state));
                    }
                    MeasurementKind::Airspeed => {
                        assert_shows(name, states, &jacobian(&AirspeedModel::new(one).unwrap(), &state));
                    }
                    MeasurementKind::Sideslip => {
                        let angle = Angle::new::<uom::si::angle::radian>(0.1);
                        assert_shows(
                            name,
                            states,
                            &jacobian(&SideslipModel::new(one, angle).unwrap(), &state),
                        );
                    }
                    MeasurementKind::StandingStill => {
                        assert_shows(name, states, &jacobian(&standing_velocity(&state).unwrap(), &state));
                    }
                    MeasurementKind::ImuAtRest => {
                        assert_shows(name, states, &jacobian(&RestModel::new([1.0, 1.0]), &state));
                    }
                    MeasurementKind::Gravity => {
                        assert_shows(name, states, &jacobian(&GravityModel::new(&mean), &state));
                    }
                    MeasurementKind::Odometry(_) => assert_shows(name, states, &speeds(|model| model)),
                    MeasurementKind::WaterSpeed(_) => {
                        assert_shows(name, states, &speeds(BodySpeedModel::through_the_water));
                    }
                    other => panic!("{other:?} has no model here"),
                }
                found = found.saturating_add(1);
            }
            assert_eq!(found, count);
        }
    }

    #[test]
    fn each_measurement_depends_on_the_states_that_it_shows() {
        each_measurement_shows::<24, 39, { blocks::STANDARD }>(12);
    }

    #[test]
    fn of_nine_states_each_measurement_shows_its_own() {
        each_measurement_shows::<0, 9, { blocks::NONE }>(8);
    }

    #[test]
    fn with_the_lever_arm_each_measurement_shows_its_own() {
        each_measurement_shows::<3, 18, { crate::process::WITH_THE_LEVER_ARM }>(8);
    }

    #[test]
    fn with_the_lasting_gnss_error_each_measurement_shows_its_own() {
        each_measurement_shows::<6, 18, { crate::process::WITH_THE_GNSS_ERROR }>(8);
    }

    #[test]
    fn with_the_scale_of_an_odometer_each_measurement_shows_its_own() {
        each_measurement_shows::<4, 16, { crate::process::WITH_THE_ODOMETER_SCALE }>(8);
    }

    #[test]
    fn with_the_current_of_the_water_each_measurement_shows_its_own() {
        each_measurement_shows::<3, 15, { crate::process::WITH_THE_WATER_CURRENT }>(9);
    }

    #[test]
    fn with_the_delay_of_the_receiver_each_measurement_shows_its_own() {
        each_measurement_shows::<6, 18, { crate::process::WITH_THE_GNSS_DELAY }>(9);
        each_measurement_shows::<1, 10, { blocks::GNSS_DELAY }>(8);
    }

    #[test]
    fn with_a_magnetometer_alone_each_measurement_shows_its_own() {
        each_measurement_shows::<3, 18, { blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::MAG_BIAS }>(9);
    }

    #[test]
    fn with_wind_and_no_bias_each_measurement_shows_its_own() {
        each_measurement_shows::<2, 11, { blocks::WIND }>(10);
    }

    #[test]
    fn a_filter_without_states_for_a_sensor_does_not_use_it() {
        let noise = some_noise();
        let layout = NavState15::<f64>::layout();
        let config = InsConfig::new(noise);
        let names: Vec<_> = config.observations(&layout).map(|seen| seen.observer.name()).collect();
        assert_eq!(
            names,
            ["gnss_position", "gnss_velocity", "position", "velocity", "odometry"]
        );
        let sideslip = InsConfig {
            sideslip: Some(Angle::default()),
            ..config
        };
        assert_eq!(sideslip.observations(&layout).count(), 5);
        let with_a_field = InsConfig {
            magnetic_field: everything(Vector3::zeros(), false).magnetic_field,
            ..config
        };
        assert!(with_a_field.magnetic_field.is_some());
        assert_eq!(with_a_field.observations(&layout).count(), 5);
    }
}
