//! The layouts against the filters themselves: each state is where the list says, and each measurement depends on the states that
//! it is said to show and on no other.

use estimate::manifold::Manifold;
use nalgebra::{Const, SVector};

use super::{StateBlock, StateLayout, StateSet};
use crate::process::sample_state;
use crate::{AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, InsNoise, MagBiasWalk, WindWalk};
use crate::{NavState, NavState15, NavState16, NavState19, NavState21, NavState33, NavState37, NavState39};

#[test]
fn a_layout_has_as_many_states_as_the_filter() {
    fn check<const E: usize, const N: usize>() {
        let layout = NavState::<f64, E, N>::layout();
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
