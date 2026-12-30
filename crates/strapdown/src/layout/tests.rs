//! The layouts against the filters themselves: each state is where the list says, and each measurement depends on the states that
//! it is said to show and on no other.

use estimate::manifold::Manifold;
use nalgebra::{Const, SVector};

use super::{StateBlock, StateLayout, StateSet};
use std::vec::Vec;

use crate::blocks;
use crate::process::sample_state;
use crate::{AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, InsNoise, MagBiasWalk, WindWalk};
use crate::{NavState, NavState15, NavState16, NavState19, NavState21, NavState33, NavState37, NavState39};

#[test]
fn a_layout_has_as_many_states_as_the_filter() {
    fn check<const E: usize, const N: usize>() {
        of::<E, N, { blocks::STANDARD }>();
    }
    fn of<const E: usize, const N: usize, const B: u32>() {
        let layout = NavState::<f64, E, N, B>::layout();
        assert_eq!(layout.states().count(), N);
        assert!(layout.states().enumerate().all(|(index, state)| state.index == index));
    }
    check::<0, 15>();
    check::<1, 16>();
    check::<2, 17>();
    check::<3, 18>();
    check::<4, 19>();
    check::<6, 21>();
    check::<18, 33>();
    check::<22, 37>();
    check::<24, 39>();
    of::<0, 9, { blocks::NONE }>();
    of::<0, 12, { blocks::GYRO_BIAS }>();
    of::<2, 14, { blocks::GYRO_BIAS | blocks::WIND }>();
    of::<3, 18, { blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::MAG_BIAS }>();
    of::<18, 27, { blocks::IMU_CALIBRATION }>();
    of::<3, 12, { blocks::ACCEL_SCALE }>();
    of::<9, 24, { blocks::ACCEL_BIAS | blocks::GYRO_BIAS | blocks::GYRO_SCALE | blocks::GYRO_MISALIGNMENT }>();
    let _: [fn() -> StateLayout; 7] = [
        NavState15::<f64>::layout,
        NavState16::<f64>::layout,
        NavState19::<f64>::layout,
        NavState21::<f64>::layout,
        NavState33::<f64>::layout,
        NavState37::<f64>::layout,
        NavState39::<f64>::layout,
    ];
}

/// The numbers of a state by the names of its blocks and components, as its getters give them.
fn named(state: &NavState<f64, 24, 39>, block: StateBlock, component: &str) -> f64 {
    let along = |axes: [&str; 3], numbers: [f64; 3]| {
        let place = axes.iter().position(|axis| *axis == component).unwrap();
        numbers[place]
    };
    let earth = ["x", "y", "z"];
    let body = ["forward", "right", "down"];
    let calibration = state.imu_calibration().unwrap();
    let element = |matrix: nalgebra::Matrix3<f64>| {
        let (row, column) = component.split_once(" by ").unwrap();
        let place = |axis| body.iter().position(|name| *name == axis).unwrap();
        matrix[(place(row), place(column))]
    };
    match block {
        StateBlock::Position => along(earth, (*state.position.si()).into()),
        StateBlock::Velocity => along(earth, (*state.velocity.si()).into()),
        StateBlock::Attitude => {
            let turn = state.attitude.raw() * sample_state().attitude.raw().inverse();
            along(earth, turn.scaled_axis().into())
        }
        StateBlock::AccelBias => along(body, (*state.accel_bias().si()).into()),
        StateBlock::GyroBias => along(body, (*state.gyro_bias().si()).into()),
        StateBlock::BaroBias => state.baro_bias().unwrap().value,
        StateBlock::MagBias => along(body, (*state.mag_bias().unwrap().si()).into()),
        StateBlock::Wind => along(["north", "east", "down"], (*state.wind().unwrap().si()).into()),
        StateBlock::AccelCalibration => element(calibration.accel),
        StateBlock::GyroCalibration => element(calibration.gyro),
        other => panic!("{other:?} is not of this state"),
    }
}

/// Moves the largest state along each dimension, and looks which number has changed.
#[test]
fn each_state_is_where_the_list_says() {
    let before = sample_state();
    let states = || NavState39::<f64>::layout().states();
    for moved in states() {
        let mut step = SVector::<f64, 39>::zeros();
        step[moved.index] = 0.01;
        let after = before.boxplus(&step);
        for state in states() {
            let change = named(&after, state.block, state.component) - named(&before, state.block, state.component);
            let expected = if state == moved { 0.01 } else { 0.0 };
            assert!(
                (change - expected).abs() < 1e-8,
                "{moved:?} changes {state:?} by {change}"
            );
        }
    }
}

/// Some noise, for the settings of a navigator.
pub(crate) fn some_noise() -> InsNoise {
    InsNoise {
        accel: AccelNoise::from_si(1e-3),
        gyro: GyroNoise::from_si(1e-4),
        accel_bias: AccelBiasWalk::from_si(0.0),
        gyro_bias: GyroBiasWalk::from_si(0.0),
        baro_bias: BaroBiasWalk::from_si(0.0),
        mag_bias: MagBiasWalk::from_si(0.0),
        wind: WindWalk::from_si(0.0),
        blocks: crate::BlockNoise::DEFAULT,
    }
}

/// Checks that the columns of a Jacobian that aren't zero are those of `states`.
pub(crate) fn assert_shows<const R: usize, const N: usize>(
    name: &str,
    states: StateSet,
    jacobian: &nalgebra::SMatrix<f64, R, N>,
) where
    Const<N>: nalgebra::DimName,
{
    let largest = jacobian.amax();
    for (index, column) in jacobian.column_iter().enumerate() {
        let is_shown = column.amax() > 1e-12 * largest;
        assert_eq!(states.contains(index), is_shown, "{name}: state {index} of {N}");
    }
}

#[test]
fn a_set_of_states_ignores_places_that_no_filter_has() {
    let layout = NavState15::<f64>::layout();
    let all = layout.select(|_| true);
    assert!(all.contains(14) && !all.contains(15) && !all.contains(64) && !all.contains(usize::MAX));
    assert!(!layout.has(StateBlock::Wind) && layout.has(StateBlock::GyroBias));
}

#[test]
fn a_layout_names_the_blocks_of_a_list_and_no_other() {
    use StateBlock::{AccelBias, Attitude, BaroBias, GyroBias, MagBias, Position, Velocity, Wind};
    let layout = NavState::<f64, 2, 14, { blocks::GYRO_BIAS | blocks::WIND }>::layout();
    let mut named = Vec::new();
    for state in layout.states() {
        if named.last() != Some(&state.block) {
            named.push(state.block);
        }
    }
    assert_eq!(named, [Position, Velocity, Attitude, GyroBias, Wind]);
    assert!(!layout.has(AccelBias) && !layout.has(BaroBias) && !layout.has(MagBias));
    let none = NavState::<f64, 0, 9, { blocks::NONE }>::layout();
    assert!(!none.has(GyroBias) && none.has(Attitude));
}

#[test]
fn the_error_of_the_lever_arm_is_named_in_metres() {
    let layout = NavState::<f64, 4, 13, { blocks::BARO_BIAS | blocks::GNSS_LEVER_ARM }>::layout();
    let of_arm: Vec<_> = layout
        .states()
        .filter(|state| state.block == StateBlock::GnssLeverArm)
        .collect();
    let named: Vec<_> = of_arm
        .iter()
        .map(|state| (state.index, state.component, state.unit))
        .collect();
    assert_eq!(named, [(10, "forward", "m"), (11, "right", "m"), (12, "down", "m")]);
    assert_eq!(StateBlock::GnssLeverArm.name(), "GNSS lever arm");
    assert_eq!(StateBlock::GnssLeverArm.needed_by(), Some("GNSS receiver"));
    assert!(!NavState15::<f64>::layout().has(StateBlock::GnssLeverArm));
}

#[test]
fn the_lasting_error_of_the_gnss_position_is_named_along_north_east_and_down() {
    let layout = NavState::<f64, 6, 15, { blocks::GNSS_LEVER_ARM | blocks::GNSS_ERROR }>::layout();
    let named: Vec<_> = layout
        .states()
        .filter(|state| state.block == StateBlock::GnssError)
        .map(|state| (state.index, state.component, state.unit))
        .collect();
    assert_eq!(named, [(12, "north", "m"), (13, "east", "m"), (14, "down", "m")]);
    assert_eq!(StateBlock::GnssError.name(), "GNSS error");
    assert_eq!(StateBlock::GnssError.needed_by(), Some("GNSS receiver"));
    assert!(!NavState15::<f64>::layout().has(StateBlock::GnssError));
}

#[test]
fn the_scale_error_of_an_odometer_is_one_state_without_a_unit() {
    let layout = NavState::<f64, 4, 13, { blocks::GNSS_ERROR | blocks::ODOMETER_SCALE }>::layout();
    let last = layout.states().last().unwrap();
    assert_eq!((last.index, last.block, last.unit), (12, StateBlock::OdometerScale, ""));
    assert_eq!(StateBlock::OdometerScale.name(), "odometer scale");
    assert_eq!(StateBlock::OdometerScale.needed_by(), Some("odometer"));
    assert!(!NavState15::<f64>::layout().has(StateBlock::OdometerScale));
}

#[test]
fn the_current_of_the_water_is_named_along_north_and_east() {
    let layout = NavState::<f64, 3, 12, { blocks::ODOMETER_SCALE | blocks::WATER_CURRENT }>::layout();
    let named: Vec<_> = layout
        .states()
        .filter(|state| state.block == StateBlock::WaterCurrent)
        .map(|state| (state.index, state.component, state.unit))
        .collect();
    assert_eq!(named, [(10, "north", "m/s"), (11, "east", "m/s")]);
    assert_eq!(StateBlock::WaterCurrent.name(), "water current");
    assert_eq!(StateBlock::WaterCurrent.needed_by(), Some("water speed sensor"));
    assert!(!NavState15::<f64>::layout().has(StateBlock::WaterCurrent));
}

#[test]
fn the_delay_of_the_gnss_receiver_is_one_state_in_seconds() {
    let layout = NavState::<f64, 3, 12, { blocks::WATER_CURRENT | blocks::GNSS_DELAY }>::layout();
    let last = layout.states().last().unwrap();
    assert_eq!((last.index, last.block, last.unit), (11, StateBlock::GnssDelay, "s"));
    assert_eq!(StateBlock::GnssDelay.name(), "GNSS delay");
    assert_eq!(StateBlock::GnssDelay.needed_by(), Some("GNSS receiver"));
    assert!(!NavState15::<f64>::layout().has(StateBlock::GnssDelay));
}

#[test]
fn a_part_of_the_calibration_names_its_numbers() {
    let layout = NavState::<f64, 9, 18, { blocks::GYRO_SCALE | blocks::ACCEL_MISALIGNMENT }>::layout();
    let named = |block| {
        let of_block = layout.states().filter(move |state| state.block == block);
        of_block.map(|state| (state.index, state.component)).collect::<Vec<_>>()
    };
    assert_eq!(
        named(StateBlock::AccelCalibration),
        [
            (9, "right by forward"),
            (10, "down by forward"),
            (11, "forward by right"),
            (12, "down by right"),
            (13, "forward by down"),
            (14, "right by down"),
        ]
    );
    assert_eq!(
        named(StateBlock::GyroCalibration),
        [(15, "forward by forward"), (16, "right by right"), (17, "down by down")]
    );
    assert!(!layout.has(StateBlock::GyroBias));
}

/// `estimate` and strapdown must agree on where each state is.
fn assert_blocks_match<const E: usize, const N: usize, const B: u32>() {
    use estimate::blocks::Layout;

    type State<const E: usize, const N: usize, const B: u32> = NavState<f64, E, N, B>;
    assert_eq!(State::<E, N, B>::blocks().count(), State::<E, N, B>::BLOCKS);
    let mut states = State::<E, N, B>::layout().states();
    for block in State::<E, N, B>::blocks() {
        for (offset, component) in block.components.iter().enumerate() {
            let state = states.next().unwrap();
            assert_eq!(state.index.checked_sub(block.start), Some(offset));
            assert_eq!(
                (state.block.name(), state.component, state.unit),
                (block.name, component.name, component.unit)
            );
        }
    }
    assert_eq!(states.next(), None);
}

#[test]
fn the_blocks_for_estimate_are_those_of_the_layout() {
    use crate::blocks::{ACCEL_MISALIGNMENT, GNSS_ERROR, GYRO_SCALE, STANDARD, WIND, outside};

    assert_blocks_match::<0, 15, STANDARD>();
    assert_blocks_match::<24, 39, STANDARD>();
    assert_blocks_match::<0, 9, 0>();
    assert_blocks_match::<14, 23, { WIND | ACCEL_MISALIGNMENT | GYRO_SCALE | GNSS_ERROR }>();
    assert_blocks_match::<5, 14, { GNSS_ERROR | outside(2) }>();
}
