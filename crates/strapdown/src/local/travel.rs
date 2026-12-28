//! How the vehicle has moved in the last while, so that a fix which comes late can still be used.
//!
//! This is kept as what the IMU has shown, without gravity and along axes of its own that nothing corrects. So a fix can
//! correct where the vehicle is and which way is up, and what is kept here stays right.

use nalgebra::{SMatrix, UnitQuaternion, Vector3};

use super::State;
use crate::process::attitude_matrix;
use crate::surroundings::{OnLocalPlane, Surroundings};
use crate::{Body, LinearVelocity, Micros, Rot, RotationVector, Vec3};

/// How late a fix may be.
pub(super) const LATEST: Micros = Micros(500_000);
/// The least time from one remembered moment to the next.
const INTERVAL: Micros = Micros(10_000);
/// One more than [`LATEST`] needs, and one for the moment before that.
const LENGTH: usize = 52;
/// Above this speed, in m/s, the counts start again. Without that, they would lose their last digits after days.
const FASTEST: f64 = 1_000.0;

/// How far the IMU had moved at one moment, along the axes that it had at the start. Because gravity is left out, a
/// vehicle at rest gets faster upwards all the time.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Moment {
    time: Micros,
    turn: UnitQuaternion<f64>,
    velocity: Vector3<f64>,
    way: Vector3<f64>,
    /// What the gyroscope read until then, with its bias.
    gyro: Vector3<f64>,
}

/// What lies between an earlier moment and the present, along the axes that the body has now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Since {
    seconds: f64,
    /// From the axes that the body had then to those that it has now.
    turn: UnitQuaternion<f64>,
    /// The specific force, integrated over the time.
    velocity: Vector3<f64>,
    /// How much farther back the vehicle would be now if it had gone on since then as fast as it is now, by the
    /// specific force alone.
    way: Vector3<f64>,
    /// What the gyroscope read then, with its bias.
    pub(super) gyro: Vector3<f64>,
}

impl Since {
    /// What the state was then, if it is `now` at present.
    pub(super) fn state(&self, now: &State) -> State {
        let attitude = now.attitude.raw();
        let gravity = *OnLocalPlane::gravity(&now.position).si();
        let seconds = self.seconds;
        let gained = attitude * self.velocity + gravity * seconds;
        let behind = attitude * self.way + gravity * (seconds * seconds / 2.0);
        let mut then = *now;
        then.position = now.position + Vec3::from_si(behind - now.velocity.si() * seconds);
        then.velocity = now.velocity - Vec3::from_si(gained);
        then.attitude = Rot::from_raw(attitude * self.turn);
        then
    }

    /// How an error of the state `now` shows in the state then. That is to first order, and without the noise of the
    /// IMU in between.
    pub(super) fn jacobian(&self, now: &State) -> SMatrix<f64, 16, 16> {
        let attitude = attitude_matrix(now);
        let seconds = self.seconds;
        let of_position = -(attitude * self.way).cross_matrix();
        let of_velocity = (attitude * self.velocity).cross_matrix();
        let mut jacobian = SMatrix::<f64, 16, 16>::identity();
        let mut put = |row, column, block| jacobian.fixed_view_mut::<3, 3>(row, column).copy_from(&block);
        put(0, 3, nalgebra::Matrix3::from_diagonal_element(-seconds));
        put(0, 6, of_position);
        put(0, 9, attitude * (-seconds * seconds / 2.0));
        // With a bias of the gyroscope, the attitude was off by more the longer ago it is. The fractions are those for a
        // constant force.
        put(0, 12, of_position * attitude * (seconds / 3.0));
        put(3, 6, of_velocity);
        put(3, 9, attitude * seconds);
        put(3, 12, of_velocity * attitude * (seconds / 2.0));
        put(6, 12, attitude * seconds);
        jacobian
    }
}

/// The way of the last [`LATEST`].
#[derive(Clone, Debug)]
pub(super) struct Travel {
    moments: [Option<Moment>; LENGTH],
    /// Where the next moment goes, in the place of the oldest.
    next: usize,
    newest: Moment,
}

impl Travel {
    pub(super) fn new(time: Micros) -> Self {
        let mut travel = Self {
            moments: [None; LENGTH],
            next: 0,
            newest: Moment {
                time,
                turn: UnitQuaternion::identity(),
                velocity: Vector3::zeros(),
                way: Vector3::zeros(),
                gyro: Vector3::zeros(),
            },
        };
        travel.keep();
        travel
    }

    fn keep(&mut self) {
        if let Some(place) = self.moments.get_mut(self.next) {
            *place = Some(self.newest);
        }
        self.next = self.next.saturating_add(1) % LENGTH;
    }

    /// Goes on to `time` with what the IMU has shown since, without its biases, but for `gyro`, which is what the gyroscope
    /// read.
    pub(super) fn go_on(
        &mut self,
        time: Micros,
        rotation: Vec3<Body, RotationVector>,
        velocity: Vec3<Body, LinearVelocity>,
        gyro: Vector3<f64>,
    ) {
        self.keep_if_due();
        let before = self.newest;
        let seconds = time.since(before.time).unwrap_or_default().as_seconds();
        let faster = before.velocity + before.turn * velocity.si();
        let turn = before.turn * UnitQuaternion::from_scaled_axis(*rotation.si());
        self.newest = Moment {
            time,
            turn: UnitQuaternion::new_normalize(turn.into_inner()),
            velocity: faster,
            way: before.way + (before.velocity + faster) * (seconds / 2.0),
            gyro,
        };
    }

    /// Keeps the newest moment, unless the last one that was kept is too close.
    fn keep_if_due(&mut self) {
        let kept = self.moments.iter().flatten().map(|moment| moment.time).max();
        let age = kept.and_then(|kept| self.newest.time.since(kept));
        if age.is_none_or(|age| age >= INTERVAL) {
            if self.newest.velocity.norm() > FASTEST {
                self.start_again();
            }
            self.keep();
        }
    }

    /// Counts the way and the velocity from the newest moment on. That changes nothing that [`since`](Self::since) gives.
    fn start_again(&mut self) {
        let zero = self.newest;
        let moments = self.moments.iter_mut().flatten();
        for moment in moments.chain([&mut self.newest]) {
            let before = zero.time.since(moment.time).unwrap_or_default().as_seconds();
            moment.way -= zero.way - zero.velocity * before;
            moment.velocity -= zero.velocity;
        }
    }

    /// What lies between `time` and the present, or `None` if that is too long ago or in the future.
    pub(super) fn since(&self, time: Micros) -> Option<Since> {
        let now = &self.newest;
        let late_by = now.time.since(time)?;
        if late_by > LATEST {
            return None;
        }
        let then = if late_by == Micros(0) { *now } else { self.at(time)? };
        let to_body = now.turn.inverse();
        let seconds = late_by.as_seconds();
        Some(Since {
            seconds,
            turn: to_body * then.turn,
            velocity: to_body * (now.velocity - then.velocity),
            way: to_body * (now.velocity * seconds - (now.way - then.way)),
            gyro: then.gyro,
        })
    }

    /// The moment at `time`, between two that are known.
    fn at(&self, time: Micros) -> Option<Moment> {
        let kept = || self.moments.iter().flatten();
        let before = kept()
            .filter(|moment| moment.time <= time)
            .max_by_key(|moment| moment.time)?;
        let after = kept()
            .filter(|moment| moment.time > time)
            .min_by_key(|moment| moment.time)
            .unwrap_or(&self.newest);
        Some(before.towards(after, time))
    }
}

impl Moment {
    /// The moment at `time` on the way from this one to a later one, with the same acceleration all the time.
    fn towards(&self, later: &Self, time: Micros) -> Self {
        let whole = later.time.since(self.time).unwrap_or_default().as_seconds();
        let part = time.since(self.time).unwrap_or_default().as_seconds();
        if whole <= 0.0 {
            return *self;
        }
        let share = part / whole;
        let way = |share: f64| (self.velocity + (later.velocity - self.velocity) * (share / 2.0)) * (share * whole);
        let missed = later.way - self.way - way(1.0);
        let turn = (self.turn.inverse() * later.turn).scaled_axis() * share;
        Self {
            time,
            turn: self.turn * UnitQuaternion::from_scaled_axis(turn),
            velocity: self.velocity.lerp(&later.velocity, share),
            way: self.way + way(share) + missed * share,
            gyro: later.gyro,
        }
    }
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use nalgebra::{SMatrix, SVector, UnitQuaternion, Vector3};
    use uom::si::f64::Time;
    use uom::si::time::second;

    use super::{LATEST, Since, State, Travel};
    use crate::state::{mechanize_in, remove_biases};
    use crate::surroundings::OnLocalPlane;
    use crate::{Micros, Motion, Rot, Vec3};

    const STEP: u64 = 4_000;

    /// The end of so many steps.
    const fn after(steps: u64) -> Micros {
        Micros(steps.saturating_mul(STEP))
    }

    fn start() -> State {
        State::new(
            Vec3::from_si(Vector3::new(3.0, -2.0, -1.5)),
            Vec3::from_si(Vector3::new(1.0, 0.5, -0.3)),
            Rot::from_raw(UnitQuaternion::from_scaled_axis(Vector3::new(0.2, -0.3, 1.1))),
        )
        .with_biases(
            Vec3::from_si(Vector3::new(0.1, -0.05, 0.2)),
            Vec3::from_si(Vector3::new(0.01, -0.02, 0.015)),
        )
    }

    /// A lively flight: what the IMU shows in the step that ends at `step`, with its errors.
    fn motion(step: u64) -> Motion {
        let time = after(step).as_seconds();
        let rate = Vector3::new((9.0 * time).sin(), 0.7 * (5.0 * time).cos(), 1.2);
        let force = Vector3::new(1.5 * (4.0 * time).cos(), 0.6, -9.8 + 3.0 * (7.0 * time).sin());
        let seconds = Micros(STEP).as_seconds();
        Motion {
            rotation: Vec3::from_si(rate * seconds),
            velocity: Vec3::from_si(force * seconds),
            duration: Time::new::<second>(seconds),
        }
    }

    /// Goes on from step `from` to step `to`.
    fn fly(state: State, from: u64, to: u64, travel: &mut Travel) -> State {
        (from..to).fold(state, |state, step| {
            let motion = motion(step);
            let (rotation, velocity) = remove_biases(&state, &motion);
            let gyro = motion.rotation.si() / motion.duration.value;
            travel.go_on(after(step.saturating_add(1)), rotation, velocity, gyro);
            mechanize_in::<OnLocalPlane, _, _, _>(&state, &motion)
        })
    }

    /// The largest difference in m, m/s and rad.
    fn difference(found: &State, expected: &State) -> f64 {
        found.boxminus(expected).fixed_rows::<9>(0).amax()
    }

    #[test]
    fn the_past_is_found_again_from_the_present() {
        let mut travel = Travel::new(Micros(0));
        let past = fly(start(), 0, 300, &mut travel);
        for (steps, limit) in [(0, 1e-12), (1, 1e-5), (25, 1e-5), (125, 1e-5)] {
            let mut travel = travel.clone();
            let present = fly(past, 300, 300_u64.saturating_add(steps), &mut travel);
            let since = travel.since(after(300)).unwrap();
            let error = difference(&since.state(&present), &past);
            assert!(error < limit, "{steps} steps: {error:e}");
        }
    }

    #[test]
    fn a_time_between_two_moments_is_between_them() {
        let mut travel = Travel::new(Micros(0));
        let before = fly(start(), 0, 300, &mut travel);
        let next = fly(before, 300, 301, &mut travel);
        let present = fly(next, 301, 320, &mut travel);
        let then = travel.since(Micros(300 * STEP + STEP / 2)).unwrap().state(&present);
        let middle = before.boxplus(&(next.boxminus(&before) * 0.5));
        let error = difference(&then, &middle);
        assert!(error < 2e-4, "{error:e}");
    }

    #[test]
    fn half_a_second_is_remembered_and_no_more() {
        let mut travel = Travel::new(Micros(0));
        fly(start(), 0, 1_000, &mut travel);
        let now = 1_000 * STEP;
        assert!(travel.since(Micros(now - LATEST.0)).is_some());
        assert_eq!(travel.since(Micros(now - LATEST.0 - 1)), None);
        assert_eq!(travel.since(Micros(now + 1)), None);
        // Nothing is known from before the start.
        let mut travel = Travel::new(Micros(1_000_000));
        travel.go_on(Micros(1_004_000), Vec3::zeros(), Vec3::zeros(), Vector3::zeros());
        assert!(travel.since(Micros(1_000_000)).is_some());
        assert_eq!(travel.since(Micros(999_999)), None);
    }

    /// Without this, the counts would be 35 km/s and 60 000 km after an hour.
    #[test]
    fn the_counts_stay_small() {
        let mut travel = Travel::new(Micros(0));
        let up = Vec3::from_si(Vector3::new(0.0, 0.0, -9.806_65 * 0.01));
        let still = |travel: &mut Travel, steps: core::ops::Range<u64>| {
            for step in steps {
                travel.go_on(
                    Micros(step.saturating_add(1).saturating_mul(10_000)),
                    Vec3::zeros(),
                    up,
                    Vector3::zeros(),
                );
            }
        };
        still(&mut travel, 0..9_990);
        let expected = travel.since(Micros(9_970 * 10_000)).unwrap();
        // It starts again after 10 197 steps, among the moments that are remembered.
        for end in [10_200, 10_230, 360_000] {
            let mut travel = travel.clone();
            still(&mut travel, 9_990..end);
            assert!(travel.newest.velocity.norm() < 1_100.0 && travel.newest.way.norm() < 1e6);
            let since = travel.since(Micros((end - 20) * 10_000)).unwrap();
            assert!((since.way - expected.way).norm() < 1e-9, "{since:?}");
            assert!((since.velocity - expected.velocity).norm() < 1e-9, "{since:?}");
        }
    }

    /// The derivative of the past with respect to the present, with the past got back by flying the same way backwards from
    /// a present that is a little different. Its biases are too, and so is what the IMU has shown by them.
    fn differences(past: &State, steps: u64) -> SMatrix<f64, 9, 16> {
        // How the present changes with the past, all biases included, is a square matrix to turn round.
        const SIZE: f64 = 1e-4;
        let present = |past: State| fly(past, 300, 300_u64.saturating_add(steps), &mut Travel::new(after(300)));
        let middle = present(*past);
        let mut forward = SMatrix::<f64, 16, 16>::zeros();
        for (index, mut column) in forward.column_iter_mut().enumerate() {
            let mut step = SVector::<f64, 16>::zeros();
            step[index] = SIZE;
            let [ahead, behind] = [step, -step].map(|step| present(past.boxplus(&step)).boxminus(&middle));
            column.copy_from(&((ahead - behind) / (2.0 * SIZE)));
        }
        let backward = forward.try_inverse().unwrap();
        backward.fixed_rows::<9>(0).into_owned()
    }

    #[test]
    fn the_jacobian_matches_differences() {
        for steps in [0, 25, 125] {
            let mut travel = Travel::new(Micros(0));
            let past = fly(start(), 0, 300, &mut travel);
            let present = fly(past, 300, 300_u64.saturating_add(steps), &mut travel);
            let since: Since = travel.since(after(300)).unwrap();
            let found = since.jacobian(&present);
            let expected = differences(&past, steps);
            for (columns, limit) in [(0..9, 1e-3), (9..16, 1e-9 + since.seconds * since.seconds)] {
                let error = columns
                    .clone()
                    .map(|column| (found.fixed_rows::<9>(0).column(column) - expected.column(column)).amax())
                    .fold(0.0, f64::max);
                assert!(error < limit, "{steps} steps, columns {columns:?}: {error}");
            }
            assert_eq!(found.fixed_view::<7, 7>(9, 9), SMatrix::<f64, 7, 7>::identity());
        }
    }
}
