//! Estimators of one's own in the place of an [`Ins`](strapdown::Ins).
//!
//! There are three ways to one, and none needs anything but public items:
//!
//! - [`Truth`] has nothing to do with an INS. It has the two functions of an [`Estimator`].
//! - [`Smooth`] wraps an INS and changes what it gives out. The INS goes on keeping the rules about IMU data.
//! - [`NoisyInTurns`] is a filter with a process model of its own, and an INS runs it. The INS goes on with the rest:
//!   the split of an IMU sample at a fix, the gates, the gaps.

use std::cell::Cell;
use std::rc::Rc;

use strapdown::estimate::FilterError;
use strapdown::estimate::filter::{Filter, InflateObserved, Predict, Update, UpdateReport};
use strapdown::estimate::gaussian::Ekf;
use strapdown::estimate::model::MeasurementModel;
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    Coast, Covariance, Ecef, Estimator, GyroNoise, InsNoise, MeasurementReport, Micros, Motion, NavError, NavSolution,
    Position, SensorEvent, Vec3,
};
use strapdown_autopilot::Leg;
use strapdown_physics::BodyState;

use crate::flight::{assert_all_healthy, check_limits};
use crate::multirotor::{CROSS_TRACK_LIMIT, World, climb, flight, geometric, line_of_sight, world, x500};
use crate::sensing::{State, StateCovariance, ekf, ins};

/// Passes on what someone else knows: here, the simulator's truth.
pub(crate) struct Truth(pub(crate) Rc<Cell<NavSolution>>);

impl Estimator for Truth {
    fn handle(&mut self, _: &SensorEvent, _: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.0.get()
    }
}

/// Lets in what a fix changes about the position over a second, where the estimator that it wraps jumps.
struct Smooth<E> {
    wrapped: E,
    /// What is still to come: the position that this gives, minus that of the wrapped one.
    offset: Vec3<Ecef, Position>,
}

impl<E: Estimator> Estimator for Smooth<E> {
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let before = self.wrapped.solution();
        let handled = self.wrapped.handle(event, report);
        let after = self.wrapped.solution();
        let elapsed = after.time.since(before.time).unwrap_or_default();
        let jump = after.position - (before.position + before.velocity * elapsed.as_time());
        self.offset = self.offset * (1.0 - elapsed.as_seconds()) - jump;
        handled
    }

    fn solution(&self) -> NavSolution {
        let solution = self.wrapped.solution();
        NavSolution {
            position: solution.position + self.offset,
            ..solution
        }
    }
}

/// An EKF for a gyroscope whose scale isn't exact: the faster the vehicle turns, the more noise the process has.
#[derive(Clone)]
struct NoisyInTurns(Ekf<State>);

impl Predict<InsNoise> for NoisyInTurns {
    /// Any other model that `estimate` can take would do here too, with the states of the INS.
    fn predict(&mut self, noise: &InsNoise, motion: &Motion) -> Result<(), FilterError> {
        let rate = (motion.rotation / motion.duration).norm();
        let more = 0.001 * rate.get::<angular_velocity::radian_per_second>();
        let gyro = GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(noise.gyro.si() + more);
        self.0.predict(&InsNoise { gyro, ..*noise }, motion)
    }
}

impl Predict<Coast> for NoisyInTurns {
    fn predict(&mut self, coast: &Coast, gap: &Micros) -> Result<(), FilterError> {
        self.0.predict(coast, gap)
    }
}

impl Filter for NoisyInTurns {
    type State = State;
    type Belief = <Ekf<State> as Filter>::Belief;

    fn belief(&self) -> &Self::Belief {
        self.0.belief()
    }
}

impl<H: MeasurementModel<State>> Update<H> for NoisyInTurns
where
    Ekf<State>: Update<H>,
{
    type Report = <Ekf<State> as Update<H>>::Report;

    fn update(&mut self, model: &H, measured: &H::Z) -> Result<Self::Report, FilterError> {
        self.0.update(model, measured)
    }
}

impl<H: MeasurementModel<State>> InflateObserved<H> for NoisyInTurns
where
    Ekf<State>: InflateObserved<H>,
{
    fn inflate_observed(
        &mut self,
        model: &H,
        factor: <Self::Report as UpdateReport>::Scalar,
    ) -> Result<(), FilterError> {
        self.0.inflate_observed(model, factor)
    }
}

fn noisy_in_turns(mean: State, covariance: &StateCovariance) -> NoisyInTurns {
    NoisyInTurns(ekf(mean, covariance))
}

/// Flies an x500 up a line for 80 s, and checks the usual limits. `before_step` is called before each step.
fn check(name: &str, world: World, estimator: impl Estimator, before_step: impl Fn(&World)) -> Vec<NavSolution> {
    let leg: Leg = climb();
    let mut flight = flight(world, estimator, line_of_sight(), geometric(), x500());
    flight.follow(leg);
    let mut moments = Vec::new();
    let mut solutions = Vec::new();
    while flight.world.time() < Micros(80_000_000) {
        before_step(&flight.world);
        moments.push(flight.step());
        solutions.push(flight.autopilot.estimator().solution());
    }
    assert_all_healthy(&moments);
    check_limits(name, &moments, CROSS_TRACK_LIMIT, |_| leg);
    solutions
}

/// What an estimator says that knows the `state` exactly.
pub(crate) fn solution_of(time: Micros, state: &BodyState) -> NavSolution {
    NavSolution {
        time,
        position: state.position,
        velocity: state.velocity,
        attitude: state.attitude,
        accel_bias: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.0, 0.0, 0.0),
        gyro_bias: Vec3::zeros(),
        position_covariance: Covariance::from_standard_deviations::<length::meter>([0.0; 3]),
        velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.0; 3]),
        attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.0; 3]),
    }
}

#[test]
fn a_vehicle_flies_on_the_truth() {
    let world = world(1);
    let truth_of = |world: &World| solution_of(world.time(), world.state());
    let truth = Rc::new(Cell::new(truth_of(&world)));
    let estimator = Truth(Rc::clone(&truth));
    check("truth", world, estimator, |world| truth.set(truth_of(world)));
}

#[test]
fn a_vehicle_flies_on_an_ins_that_is_wrapped() {
    /// How far the position is from where the velocity before it leads, in metres.
    fn largest_jump(solutions: &[NavSolution]) -> f64 {
        let jumps = solutions.windows(2).map(|pair| {
            let elapsed = pair[1].time.since(pair[0].time).unwrap().as_time();
            let expected = pair[0].position + pair[0].velocity * elapsed;
            (pair[1].position - expected).norm().get::<length::meter>()
        });
        jumps.fold(0.0, f64::max)
    }
    let plain = check("INS", world(1), ins(ekf, &world(1)), |_| {});
    let smooth = Smooth {
        wrapped: ins(ekf, &world(1)),
        offset: Vec3::zeros(),
    };
    let smooth = check("smooth INS", world(1), smooth, |_| {});
    let (plain, smooth) = (largest_jump(&plain), largest_jump(&smooth));
    println!("{plain} m and {smooth} m");
    assert!(smooth < 0.1 * plain, "{smooth} m and {plain} m");
}

#[test]
fn a_vehicle_flies_on_an_ins_with_another_process_model() {
    let plain = check("INS", world(1), ins(ekf, &world(1)), |_| {});
    let own = check("own process model", world(1), ins(noisy_in_turns, &world(1)), |_| {});
    // It is less sure of its attitude.
    let variance = |solutions: &[NavSolution]| solutions.last().unwrap().attitude_covariance.si().trace();
    assert!(variance(&own) > variance(&plain));
}
