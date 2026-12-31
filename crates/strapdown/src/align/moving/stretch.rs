//! What an IMU measured between two fixes, whatever the attitude was.

use nalgebra::{Matrix3, UnitQuaternion, Vector3};
use uom::si::time::second;

use crate::{Micros, Motion};

/// The IMU data are joined until they span this long.
const PIECE: Micros = Micros(20_000);
/// How many pieces are kept apart, so that a fix that comes late can still cut them where it was measured: 0.64 s.
const PIECES: usize = 32;

/// The turn and the velocity that an IMU measured over some time, along the axes of the body at its start, and how the two
/// change with the biases of the IMU. All in SI units.
///
/// This is known as preintegration. It needs no attitude, so what one finds out about that later changes nothing here.
#[derive(Clone, Copy, Debug)]
pub(super) struct Stretch {
    /// From the axes at the end to those at the start.
    turn: UnitQuaternion<f64>,
    velocity: Vector3<f64>,
    /// How the turn changes with the bias of the gyroscope, as a rotation vector along the axes at the end.
    turn_by_gyro: Matrix3<f64>,
    velocity_by_gyro: Matrix3<f64>,
    velocity_by_accel: Matrix3<f64>,
    pub(super) seconds: f64,
}

/// A [`Stretch`] of an IMU with known biases.
#[derive(Clone, Copy, Debug)]
pub(super) struct Corrected {
    /// From the axes at the end to those at the start.
    pub(super) turn: UnitQuaternion<f64>,
    pub(super) velocity: Vector3<f64>,
}

impl Stretch {
    /// No time at all.
    pub(super) fn empty() -> Self {
        Self {
            turn: UnitQuaternion::identity(),
            velocity: Vector3::zeros(),
            turn_by_gyro: Matrix3::zeros(),
            velocity_by_gyro: Matrix3::zeros(),
            velocity_by_accel: Matrix3::zeros(),
            seconds: 0.0,
        }
    }

    /// One short motion, over which the body hardly turns.
    fn of(motion: &Motion) -> Self {
        let seconds = motion.duration.get::<second>();
        let bias = Matrix3::from_diagonal_element(-seconds);
        Self {
            turn: UnitQuaternion::from_scaled_axis(*motion.rotation.si()),
            velocity: *motion.velocity.si(),
            turn_by_gyro: bias,
            velocity_by_gyro: Matrix3::zeros(),
            velocity_by_accel: bias,
            seconds,
        }
    }

    /// This and then `next`.
    fn then(&self, next: &Self) -> Self {
        let to_start = self.turn.to_rotation_matrix().into_inner();
        let to_next_start = next.turn.to_rotation_matrix().into_inner();
        let turned = next.velocity.cross_matrix() * self.turn_by_gyro;
        Self {
            turn: self.turn * next.turn,
            velocity: self.velocity + to_start * next.velocity,
            turn_by_gyro: to_next_start.transpose() * self.turn_by_gyro + next.turn_by_gyro,
            velocity_by_gyro: self.velocity_by_gyro + to_start * (next.velocity_by_gyro - turned),
            velocity_by_accel: self.velocity_by_accel + to_start * next.velocity_by_accel,
            seconds: self.seconds + next.seconds,
        }
    }

    /// What an IMU without these biases would have measured. They have to be so small that the turn that they make up over
    /// the stretch is.
    pub(super) fn without(&self, biases: &Biases) -> Corrected {
        let turn = UnitQuaternion::from_scaled_axis(self.turn_by_gyro * biases.gyro);
        Corrected {
            turn: self.turn * turn,
            velocity: self.velocity + self.velocity_by_gyro * biases.gyro + self.velocity_by_accel * biases.accel,
        }
    }

    /// How the [turn](Self::turn_by_gyro) changes with the bias of the gyroscope, and the velocity with the one of the
    /// gyroscope and with that of the accelerometer.
    pub(super) const fn slopes(&self) -> [&Matrix3<f64>; 3] {
        [&self.turn_by_gyro, &self.velocity_by_gyro, &self.velocity_by_accel]
    }
}

/// The biases of an IMU, in SI units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Biases {
    pub(super) gyro: Vector3<f64>,
    pub(super) accel: Vector3<f64>,
}

/// IMU data that span a known time.
#[derive(Clone, Copy, Debug)]
struct Piece {
    motion: Motion,
    length: Micros,
}

impl Piece {
    /// The mean rate of turn, in rad/s.
    fn rate(&self) -> Vector3<f64> {
        self.motion.rotation.si() / self.motion.duration.get::<second>()
    }
}

/// The IMU data since the last fix. The newest of them are kept apart, so that they can be cut at the time of a fix.
#[derive(Clone, Copy, Debug)]
pub(super) struct Recent {
    /// The end of the last cut, or the start of the first data.
    since: Micros,
    /// What is too old to be cut, and its length.
    older: Stretch,
    older_length: Micros,
    /// The oldest first. The empty ones are at the front.
    pieces: [Option<Piece>; PIECES],
    /// The one that isn't long enough yet.
    current: Option<Piece>,
}

impl Recent {
    /// Nothing yet, from `since` on.
    pub(super) fn new(since: Micros) -> Self {
        Self {
            since,
            older: Stretch::empty(),
            older_length: Micros(0),
            pieces: [None; PIECES],
            current: None,
        }
    }

    /// Adds what the IMU measured next.
    pub(super) fn add(&mut self, motion: &Motion, length: Micros) {
        let joined = self.current.map_or(
            Piece {
                motion: *motion,
                length,
            },
            |current| Piece {
                motion: current.motion.then(motion),
                length: later(current.length, length),
            },
        );
        self.current = Some(joined);
        if joined.length < PIECE {
            return;
        }
        self.current = None;
        self.pieces.rotate_left(1);
        let [.., newest] = &mut self.pieces;
        if let Some(oldest) = newest.replace(joined) {
            self.older = self.older.then(&Stretch::of(&oldest.motion));
            self.older_length = later(self.older_length, oldest.length);
        }
    }

    /// The first time at which it can be cut.
    pub(super) const fn first_cut(&self) -> Micros {
        later(self.since, self.older_length)
    }

    /// The last time at which it can be cut.
    pub(super) fn last_cut(&self) -> Micros {
        let pieces = self.pieces.iter().flatten();
        pieces.fold(self.first_cut(), |end, piece| later(end, piece.length))
    }

    /// Everything.
    pub(super) fn all(&self) -> Stretch {
        let pieces = self.pieces.iter().chain([&self.current]).flatten();
        pieces.fold(self.older, |all, piece| all.then(&Stretch::of(&piece.motion)))
    }

    /// Takes out what is from before `time`, and returns it with the rate of turn at that time in rad/s. `None` if it
    /// [can't be cut](Self::first_cut) there.
    pub(super) fn cut(&mut self, time: Micros) -> Option<(Stretch, Vector3<f64>)> {
        if time < self.first_cut() || time > self.last_cut() {
            return None;
        }
        let mut end = self.first_cut();
        let mut before = self.older;
        let mut rate = None;
        for slot in &mut self.pieces {
            let Some(piece) = *slot else { continue };
            let start = end;
            end = later(start, piece.length);
            if end <= time {
                rate = Some(piece.rate());
                before = before.then(&Stretch::of(&piece.motion));
                *slot = None;
                continue;
            }
            rate = Some(piece.rate());
            if let Some(length) = time.since(start).filter(|length| length.0 > 0) {
                let (sooner, rest) = piece.motion.split(length.as_seconds() / piece.length.as_seconds());
                before = before.then(&Stretch::of(&sooner));
                *slot = Some(Piece {
                    motion: rest,
                    length: Micros(piece.length.0.saturating_sub(length.0)),
                });
            }
            break;
        }
        self.since = time;
        self.older = Stretch::empty();
        self.older_length = Micros(0);
        Some((before, rate?))
    }
}

/// `length` after `time`.
const fn later(time: Micros, length: Micros) -> Micros {
    Micros(time.0.saturating_add(length.0))
}

#[cfg(test)]
mod tests {
    use nalgebra::{UnitQuaternion, Vector3};

    use super::{Biases, Recent, Stretch};
    use crate::{ImuIncrement, Micros, Motion, Vec3};

    const STEP: Micros = Micros(5_000);

    /// The motion of sample `index` of an IMU that turns and is pushed all the time, with these biases.
    fn motion(index: u32, biases: &Biases) -> Motion {
        let time = f64::from(index) * STEP.as_seconds();
        let rate = Vector3::new(0.4 * (2.0 * time).sin(), 0.3, -0.5 * time.cos()) + biases.gyro;
        let force = Vector3::new(2.0 * time.cos(), 1.0, -9.8 + time.sin()) + biases.accel;
        let increment = ImuIncrement {
            angle: Vec3::from_si(rate * STEP.as_seconds()),
            velocity: Vec3::from_si(force * STEP.as_seconds()),
            interval: STEP,
        };
        Motion::corrected(None, &increment)
    }

    fn none() -> Biases {
        Biases {
            gyro: Vector3::zeros(),
            accel: Vector3::zeros(),
        }
    }

    fn over(samples: u32, biases: &Biases) -> Recent {
        let mut recent = Recent::new(Micros(0));
        for index in 0..samples {
            recent.add(&motion(index, biases), STEP);
        }
        recent
    }

    fn assert_near(found: &Stretch, expected: &Stretch, most: f64) {
        let turn = found.turn.angle_to(&expected.turn);
        let velocity = (found.velocity - expected.velocity).norm();
        assert!(turn < most && velocity < most, "{turn} rad, {velocity} m/s");
        assert!((found.seconds - expected.seconds).abs() < 1e-12);
    }

    /// For small biases, taking them out is as good as never having had them.
    #[test]
    fn biases_can_be_taken_out_afterwards() {
        let biases = Biases {
            gyro: Vector3::new(1e-3, -2e-3, 1.5e-3),
            accel: Vector3::new(0.05, -0.03, 0.02),
        };
        let found = over(400, &biases).all().without(&biases);
        let truth = over(400, &none()).all().without(&none());
        let as_measured = over(400, &biases).all().without(&none());
        assert!((as_measured.velocity - truth.velocity).norm() > 0.05);
        let off = (found.velocity - truth.velocity).norm();
        assert!(off < 1e-3, "{off}");
        let off = found.turn.angle_to(&truth.turn);
        assert!(off < 1e-4, "{off}");
    }

    /// Wherever it is cut, the two parts together are the whole.
    #[test]
    fn a_cut_loses_nothing() {
        let whole = over(400, &none()).all();
        for time in [1_360_000, 1_500_000, 1_507_300, 1_999_999, 2_000_000] {
            let mut recent = over(400, &none());
            let (before, rate) = recent.cut(Micros(time)).unwrap();
            assert!((before.seconds - Micros(time).as_seconds()).abs() < 1e-12);
            assert_near(&before.then(&recent.all()), &whole, 1e-12);
            assert!((rate - Vector3::new(0.0, 0.3, 0.0)).norm() < 0.6);
            assert_eq!(recent.first_cut(), Micros(time));
        }
    }

    #[test]
    fn it_can_be_cut_where_the_pieces_are_kept_and_nowhere_else() {
        // Two samples are left over, which make no piece.
        let mut recent = over(402, &none());
        assert_eq!(recent.first_cut(), Micros(1_360_000));
        assert_eq!(recent.last_cut(), Micros(2_000_000));
        for time in [0, 1_359_999, 2_000_001] {
            assert!(recent.cut(Micros(time)).is_none());
        }
        assert!((recent.all().seconds - 2.01).abs() < 1e-12);
        // After a cut, it goes on from there.
        assert!(recent.cut(Micros(1_700_000)).is_some());
        assert!(recent.cut(Micros(1_699_999)).is_none());
        let (between, _) = recent.cut(Micros(1_900_000)).unwrap();
        assert!((between.seconds - 0.2).abs() < 1e-12);
    }

    #[test]
    fn an_empty_stretch_changes_nothing() {
        let some = over(100, &none()).all();
        assert_near(&Stretch::empty().then(&some), &some, 1e-15);
        assert!(some.turn.angle_to(&UnitQuaternion::identity()) > 0.1);
    }
}
