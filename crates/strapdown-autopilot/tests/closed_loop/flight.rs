//! A flight: an autopilot in a simulated world, and how well it flies there.

use std::ops::Range;
use std::thread;

use strapdown::nalgebra::{Vector2, Vector3};
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::{length, velocity};
use strapdown::{Estimator, Geodetic, Micros, Plant, SensorEvent, SensorSource};
use strapdown_autopilot::{
    AttitudeLaw, Autopilot, AutopilotConfig, CourseLaw, FromPath, Leg, Output, PathFollower, PathPoint, Status, Vehicle,
};
use strapdown_physics::{Airframe, Simulator};

use crate::sensing::{meters, plane};

/// The time from one IMU sample to the next.
pub(crate) const SAMPLE: Micros = Micros(4_000);
pub(crate) const SAMPLES_PER_SECOND: usize = 250;

/// The limit for the RMS error of the height, in metres.
///
/// The height starts with a standard deviation of 2 m, and each second there is a fix with one of 3 m. The barometer
/// holds what they average to, so after `t` seconds the variance is `1 / (1/4 + t/9)`. Its mean over a minute is 0.50
/// m^2, which is an RMS error of 0.71 m, and the limit is almost three times that.
pub(crate) const HEIGHT_LIMIT: f64 = 2.0;

/// A simulated world, and an autopilot that flies in it.
pub(crate) struct Flight<F: Airframe<4>, E, L, A, V: Vehicle> {
    pub(crate) world: Simulator<F, 4>,
    pub(crate) autopilot: Autopilot<E, L, A, V>,
    /// The speed on every leg.
    pub(crate) leg_speed: Velocity,
    /// Changes the events of the sensors before the autopilot gets them.
    pub(crate) disturbance: fn(&mut SensorEvent),
    /// What the airframe is told if the autopilot wants this. Each has a type of its own.
    for_airframe: fn(&V::Actuators) -> F::Actuators,
}

impl<F: Airframe<4>, E, L, A, V: Vehicle> Clone for Flight<F, E, L, A, V>
where
    Simulator<F, 4>: Clone,
    Autopilot<E, L, A, V>: Clone,
{
    fn clone(&self) -> Self {
        Self {
            world: self.world.clone(),
            autopilot: self.autopilot.clone(),
            ..*self
        }
    }
}

/// The parts of an autopilot.
pub(crate) struct Parts<E, L, A, V> {
    pub(crate) estimator: E,
    pub(crate) path_law: L,
    pub(crate) attitude_law: A,
    pub(crate) vehicle: V,
}

/// What is true at one moment of a flight, and what the autopilot makes of it. `A` are its actuators.
pub(crate) struct Moment<A> {
    pub(crate) time: Micros,
    /// North, east and down on the plane, in metres.
    pub(crate) position: Vector3<f64>,
    /// Over the ground to the north and east, in m/s.
    pub(crate) velocity: Vector2<f64>,
    /// Above the ellipsoid, in metres.
    pub(crate) height: f64,
    /// Through the air, in m/s.
    pub(crate) airspeed: f64,
    pub(crate) output: Output<A>,
}

impl<F, E, L, A, V> Flight<F, E, L, A, V>
where
    F: Airframe<4>,
    E: Estimator,
    L: CourseLaw,
    A: AttitudeLaw,
    V: Vehicle<Command: FromPath>,
{
    /// An autopilot of these `parts`, in `world`. Until its first command, the actuators stay at `start_actuators`.
    pub(crate) fn new(
        world: Simulator<F, 4>,
        parts: Parts<E, L, A, V>,
        start_actuators: V::Actuators,
        leg_speed: Velocity,
        for_airframe: fn(&V::Actuators) -> F::Actuators,
    ) -> Self {
        let Parts {
            estimator,
            path_law,
            attitude_law,
            vehicle,
        } = parts;
        let config = AutopilotConfig {
            plane: plane(),
            start_actuators,
            samples_per_command: 5,
        };
        let autopilot = Autopilot::new(estimator, PathFollower::new(path_law), attitude_law, vehicle, config).unwrap();
        Self {
            world,
            autopilot,
            leg_speed,
            disturbance: |_| {},
            for_airframe,
        }
    }

    pub(crate) fn follow(&mut self, leg: Leg) {
        self.autopilot.follow(leg, self.leg_speed).unwrap();
    }

    /// Flies until the next IMU sample. `change` may change the events of the sensors before the autopilot gets them.
    pub(crate) fn step_with(&mut self, change: impl FnOnce(&mut Vec<SensorEvent>)) -> Moment<V::Actuators> {
        let mut events = Vec::new();
        while let Some(mut event) = self.world.next().unwrap() {
            (self.disturbance)(&mut event);
            events.push(event);
        }
        change(&mut events);
        let time = self.world.time();
        let output = self.autopilot.step(time, &events, &mut |_| {});

        let state = self.world.state();
        let velocity = plane().axes().inverse() * state.velocity;
        let through_the_air = self.world.air().unwrap().velocity;
        let moment = Moment {
            time,
            position: plane().to_local(&state.position).get::<length::meter>(),
            velocity: velocity.get::<velocity::meter_per_second>().xy(),
            height: Geodetic::from_ecef(&state.position)
                .unwrap()
                .height()
                .get::<length::meter>(),
            airspeed: through_the_air.norm().get::<velocity::meter_per_second>(),
            output,
        };
        self.world.command(&(self.for_airframe)(&output.actuators)).unwrap();
        self.world.advance(Micros(time.0.saturating_add(SAMPLE.0))).unwrap();
        moment
    }

    pub(crate) fn step(&mut self) -> Moment<V::Actuators> {
        self.step_with(|_| {})
    }

    /// All moments of the next `duration` seconds.
    pub(crate) fn fly(&mut self, duration: usize) -> Vec<Moment<V::Actuators>> {
        let samples = duration.saturating_mul(SAMPLES_PER_SECOND);
        (0..samples).map(|_| self.step()).collect()
    }

    /// All moments until the end of the leg, which must come within 100 s.
    pub(crate) fn fly_to_the_end(&mut self) -> Vec<Moment<V::Actuators>> {
        let mut moments = Vec::new();
        loop {
            let moment = self.step();
            let remaining = moment.output.status.setpoint.and_then(|setpoint| setpoint.remaining);
            moments.push(moment);
            if remaining.is_some_and(|way| way <= meters(0.0)) {
                return moments;
            }
            assert!(moments.len() < 100 * SAMPLES_PER_SECOND, "the leg doesn't end");
        }
    }

    /// All moments until `end`. During `changed`, `change` changes the events of each step. No part may fail outside of
    /// that time.
    pub(crate) fn fly_with_changed_events(
        &mut self,
        changed: Range<Micros>,
        end: Micros,
        change: fn(&mut Vec<SensorEvent>),
    ) -> Vec<Moment<V::Actuators>> {
        let mut moments = Vec::new();
        while self.world.time() < end {
            let moment = if changed.contains(&self.world.time()) {
                self.step_with(change)
            } else {
                let moment = self.step();
                assert_healthy(&moment.output.status);
                moment
            };
            moments.push(moment);
        }
        moments
    }
}

/// Checks that the vehicle has stayed at its leg, `leg` being the one of each moment. Its RMS distance over the ground
/// must be below `cross_track_limit`, in metres.
pub(crate) fn check_limits<A>(
    name: &str,
    moments: &[Moment<A>],
    cross_track_limit: f64,
    leg: impl Fn(&Moment<A>) -> Leg,
) {
    let cross_track = rms(moments.iter().map(|moment| cross_track(&leg(moment), &moment.position)));
    let height = rms(moments
        .iter()
        .map(|moment| moment.height - height_of(&leg(moment), &moment.position)));
    println!("{name}: {cross_track:.2} m from the leg, {height:.2} m in height");
    assert!(cross_track < cross_track_limit, "{name}: {cross_track}");
    assert!(height < HEIGHT_LIMIT, "{name}: {height}");
}

pub(crate) fn assert_all_healthy<A>(moments: &[Moment<A>]) {
    for moment in moments {
        assert_healthy(&moment.output.status);
    }
}

/// No part fails. The data of the IMU may have holes.
pub(crate) fn assert_healthy(status: &Status) {
    let healthy = Status {
        setpoint: status.setpoint,
        without_imu_data: status.without_imu_data,
        ..Status::default()
    };
    assert_eq!(*status, healthy);
}

pub(crate) fn rms(numbers: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = numbers.len() as f64;
    (numbers.map(|number| number * number).sum::<f64>() / count).sqrt()
}

pub(crate) fn point(north: f64, east: f64, height: f64) -> PathPoint {
    PathPoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

/// North and east, in metres.
pub(crate) fn ground(point: &PathPoint) -> Vector2<f64> {
    Vector2::new(point.north.get::<length::meter>(), point.east.get::<length::meter>())
}

/// How far `position` is from `leg` over the ground, in metres.
pub(crate) fn cross_track(leg: &Leg, position: &Vector3<f64>) -> f64 {
    match leg {
        Leg::Line { from, to } => {
            let along = (ground(to) - ground(from)).normalize();
            along.perp(&(position.xy() - ground(from)))
        }
        Leg::Orbit { center, radius, .. } => (position.xy() - ground(center)).norm() - radius.get::<length::meter>(),
    }
}

/// The height that `leg` has beside `position`, in metres.
pub(crate) fn height_of(leg: &Leg, position: &Vector3<f64>) -> f64 {
    match leg {
        Leg::Line { from, to } => {
            let way = ground(to) - ground(from);
            let part = (position.xy() - ground(from)).dot(&way) / way.norm_squared();
            let climb = (to.height - from.height).get::<length::meter>();
            from.height.get::<length::meter>() + part.clamp(0.0, 1.0) * climb
        }
        Leg::Orbit { center, .. } => center.height.get::<length::meter>(),
    }
}

/// What `fly` gives for each seed from 1 on. The flights are shared out among all threads of the machine.
pub(crate) fn for_seeds<T: Send>(seeds: u64, fly: impl Fn(u64) -> T + Sync) -> Vec<T> {
    let threads = thread::available_parallelism().map_or(1, usize::from);
    let fly = &fly;
    let mut results = Vec::new();
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for first in 0..threads {
            let own = (1..=seeds).skip(first).step_by(threads);
            workers.push(scope.spawn(move || own.map(|seed| (seed, fly(seed))).collect::<Vec<_>>()));
        }
        for worker in workers {
            results.extend(worker.join().unwrap());
        }
    });
    results.sort_by_key(|(seed, _)| *seed);
    results.into_iter().map(|(_, result)| result).collect()
}
