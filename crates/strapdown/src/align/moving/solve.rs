//! From fixes and the IMU data between them to the attitude, without a guess of it.
//!
//! All of this is along axes that don't turn, which are those of the Earth at the first fix. The body turns and speeds up as the
//! IMU measured, whatever its attitude was at the first fix. So the velocities of the fixes, less what gravity did, are the
//! ones that the IMU adds up to, but for one rotation and one velocity:
//!
//! 1. [`Fit`] finds the rotation that brings the two sets together best, which has a closed form (Kabsch's). This needs no guess.
//! 2. A Kalman filter goes through the fixes once along that solution, and finds how far it is off, with the noise and the biases
//!    of the IMU. It is so near by then that the errors are small, even if the heading was unknown.
//! 3. Both again, with the biases that it found.

use nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector3};

use super::stretch::{Biases, Stretch};
use crate::{BiasSigmas, Ecef, InsNoise, LinearVelocity, NavError, Ned, Position, Rot, Vec3, earth_rate, gravity};

/// How often the biases are found anew.
const PASSES: usize = 3;
/// The errors about which the filter knows nothing at first: of the attitude in rad, and of the velocity in m/s.
const UNKNOWN_ATTITUDE: f64 = 10.0;
const UNKNOWN_VELOCITY: f64 = 1e3;

/// Where the parts of the error state are.
const ATTITUDE: usize = 0;
const VELOCITY: usize = 3;
const GYRO_BIAS: usize = 6;
const ACCEL_BIAS: usize = 9;

type Square = SMatrix<f64, 12, 12>;

/// A fix, and what the IMU measured since the one before.
#[derive(Clone, Copy, Debug)]
pub(super) struct Station {
    pub(super) since_last: Stretch,
    /// The velocity of the antenna along the Earth-fixed axes, in m/s.
    pub(super) velocity: Vec3<Ecef, LinearVelocity>,
    /// Its covariance along the same axes.
    pub(super) covariance: Matrix3<f64>,
    /// Where the antenna was.
    pub(super) position: Vec3<Ecef, Position>,
    /// From the IMU to what the position is of, along the axes of the body, in m.
    pub(super) lever_arm: Vector3<f64>,
    /// How fast the antenna went round the IMU, along the axes of the body and in m/s.
    pub(super) swing: Vector3<f64>,
    /// The attitude there, if something else knows it.
    pub(super) attitude: Option<KnownAttitude>,
}

/// From the body axes to the Earth-fixed ones, and the covariance of its error along the latter in rad^2.
pub(in crate::align) type KnownAttitude = (UnitQuaternion<f64>, Matrix3<f64>);

/// A vehicle whose attitude has been found.
#[derive(Clone, Copy, Debug)]
pub(super) struct Solution {
    /// From the body axes to the Earth-fixed ones.
    pub(super) attitude: UnitQuaternion<f64>,
    /// Along the Earth-fixed axes, in m and m/s.
    pub(super) position: Vector3<f64>,
    pub(super) velocity: Vector3<f64>,
    pub(super) biases: Biases,
    /// Of the attitude, the velocity and the biases, with the first two along the Earth-fixed axes.
    covariance: Square,
    /// The largest [NIS](crate::MeasurementReport::nis) of a velocity, and how far that one was off in m/s.
    pub(super) worst: (f64, f64),
}

/// How uncertain the IMU is, in SI units.
#[derive(Clone, Copy, Debug)]
pub(super) struct Uncertain {
    noise: InsNoise,
    biases: BiasSigmas,
}

impl Uncertain {
    pub(super) const fn new(noise: InsNoise, biases: BiasSigmas) -> Self {
        Self { noise, biases }
    }

    /// What is known before the first fix about a solution with the attitude `turn` there and with these biases.
    fn at_first(&self, turn: &UnitQuaternion<f64>, known: Option<&KnownAttitude>, biases: &Biases) -> Errors {
        let mut mean = SVector::<f64, 12>::zeros();
        mean.fixed_rows_mut::<3>(GYRO_BIAS).copy_from(&-biases.gyro);
        mean.fixed_rows_mut::<3>(ACCEL_BIAS).copy_from(&-biases.accel);
        let deviations = [
            UNKNOWN_ATTITUDE,
            UNKNOWN_VELOCITY,
            self.biases.gyro.value,
            self.biases.accel.value,
        ];
        let variances = deviations.iter().flat_map(|sigma| [sigma * sigma; 3]);
        let mut covariance = Square::from_diagonal(&SVector::from_iterator(variances));
        if let Some((attitude, uncertain)) = known {
            mean.fixed_rows_mut::<3>(ATTITUDE)
                .copy_from(&(attitude * turn.inverse()).scaled_axis());
            covariance
                .fixed_view_mut::<3, 3>(ATTITUDE, ATTITUDE)
                .copy_from(uncertain);
        }
        Errors { mean, covariance }
    }
}

/// How far a solution is off, and how uncertain that is.
#[derive(Clone, Copy, Debug)]
struct Errors {
    mean: SVector<f64, 12>,
    covariance: Square,
}

impl Errors {
    /// Goes on over `stretch`, which starts with the attitude `before` and ends with `after`.
    fn go_on(
        &mut self,
        stretch: &Stretch,
        before: &Matrix3<f64>,
        after: &Matrix3<f64>,
        imu: &Uncertain,
        gained: &Vector3<f64>,
    ) {
        let [turn_by_gyro, velocity_by_gyro, velocity_by_accel] = stretch.slopes();
        // An attitude that is off turns what the IMU has gained.
        let by_attitude = -(before * gained).cross_matrix();
        let mut step = Square::identity();
        let mut set = |row, column, part: Matrix3<f64>| step.fixed_view_mut::<3, 3>(row, column).copy_from(&part);
        set(ATTITUDE, GYRO_BIAS, after * turn_by_gyro);
        set(VELOCITY, ATTITUDE, by_attitude);
        set(VELOCITY, GYRO_BIAS, before * velocity_by_gyro);
        set(VELOCITY, ACCEL_BIAS, before * velocity_by_accel);
        self.mean = step * self.mean;
        self.covariance =
            step * self.covariance * step.transpose() + noise_over(stretch.seconds, &by_attitude, &imu.noise);
    }

    /// Learns from a velocity that is `off` from the solution, and that the attitude changes by `by_attitude`. Returns its
    /// NIS, or `None` if its covariance can't be one.
    fn learn(&mut self, off: &Vector3<f64>, by_attitude: Matrix3<f64>, covariance: &Matrix3<f64>) -> Option<f64> {
        let mut shown = SMatrix::<f64, 3, 12>::zeros();
        shown.fixed_view_mut::<3, 3>(0, ATTITUDE).copy_from(&by_attitude);
        shown
            .fixed_view_mut::<3, 3>(0, VELOCITY)
            .copy_from(&Matrix3::identity());
        let innovation = off - shown * self.mean;
        let crossed = self.covariance * shown.transpose();
        let expected = (shown * crossed + covariance).cholesky()?;
        let gain = expected.solve(&crossed.transpose()).transpose();
        self.mean += gain * innovation;
        let kept = Square::identity() - gain * shown;
        // Joseph's form, which stays symmetric and positive.
        self.covariance = kept * self.covariance * kept.transpose() + gain * covariance * gain.transpose();
        Some(innovation.dot(&expected.solve(&innovation)))
    }

    fn part(&self, row: usize) -> Vector3<f64> {
        self.mean.fixed_rows::<3>(row).into_owned()
    }
}

/// What the noise of the IMU adds in this time. Within it, the attitude wanders off, and what the IMU gains goes with it.
fn noise_over(seconds: f64, by_attitude: &Matrix3<f64>, noise: &InsNoise) -> Square {
    let over = |density: f64| Matrix3::from_diagonal_element(density * density * seconds);
    let attitude = over(noise.gyro.si());
    let mut added = Square::zeros();
    let mut set = |row, column, part: Matrix3<f64>| added.fixed_view_mut::<3, 3>(row, column).copy_from(&part);
    set(ATTITUDE, ATTITUDE, attitude);
    set(VELOCITY, ATTITUDE, by_attitude * attitude / 2.0);
    set(ATTITUDE, VELOCITY, attitude * by_attitude.transpose() / 2.0);
    let through_attitude = by_attitude * attitude * by_attitude.transpose() / 3.0;
    set(VELOCITY, VELOCITY, over(noise.accel.si()) + through_attitude);
    set(GYRO_BIAS, GYRO_BIAS, over(noise.gyro_bias.si()));
    set(ACCEL_BIAS, ACCEL_BIAS, over(noise.accel_bias.si()));
    added
}

/// What the IMU adds up to from the first fix on, along the axes of the body at that fix, and what gravity does.
#[derive(Clone, Copy, Debug)]
struct Track {
    /// Since the first fix.
    seconds: f64,
    /// From the body axes to those at the first fix.
    turn: UnitQuaternion<f64>,
    gained: Vector3<f64>,
    /// What gravity adds to the velocity, along the axes that don't turn.
    fallen: Vector3<f64>,
    pull: Vector3<f64>,
}

impl Track {
    fn from(first: &Station) -> Self {
        Self {
            seconds: 0.0,
            turn: UnitQuaternion::identity(),
            gained: Vector3::zeros(),
            fallen: Vector3::zeros(),
            pull: attraction(first.position.si()),
        }
    }

    /// Goes on over `stretch`, which ends at `position`.
    fn go_on(&mut self, stretch: &Stretch, position: &Vector3<f64>, biases: &Biases) {
        let corrected = stretch.without(biases);
        self.gained += self.turn * corrected.velocity;
        self.turn *= corrected.turn;
        self.seconds += stretch.seconds;
        let pull = earth_since(self.seconds) * attraction(position);
        self.fallen += (self.pull + pull) * (stretch.seconds / 2.0);
        self.pull = pull;
    }

    /// What the IMU says of the antenna at `station`.
    fn of_antenna(&self, station: &Station) -> Vector3<f64> {
        self.gained + self.turn * station.swing
    }

    /// What the fix says of the antenna at `station`, without what gravity did.
    fn of_fix(&self, station: &Station) -> Vector3<f64> {
        let velocity = station.velocity.si() + carried(station.position.si());
        earth_since(self.seconds) * velocity - self.fallen
    }
}

/// How the Earth has turned after so many seconds.
fn earth_since(seconds: f64) -> UnitQuaternion<f64> {
    UnitQuaternion::from_scaled_axis(earth_rate().si() * seconds)
}

/// The velocity that the rotation of the Earth gives to a place.
fn carried(position: &Vector3<f64>) -> Vector3<f64> {
    earth_rate().si().cross(position)
}

/// Gravity without the centrifugal acceleration, which is only felt on axes that turn.
fn attraction(position: &Vector3<f64>) -> Vector3<f64> {
    gravity(&Vec3::from_si(*position)).si() + earth_rate().si().cross(&carried(position))
}

/// The rotation and the velocity that bring two sets of velocities together.
#[derive(Clone, Copy, Debug)]
struct Fit {
    turn: UnitQuaternion<f64>,
    velocity: Vector3<f64>,
}

impl Fit {
    /// The one with this rotation that fits the first station.
    fn about(turn: UnitQuaternion<f64>, first: &Station) -> Self {
        let track = Track::from(first);
        Self {
            turn,
            velocity: track.of_fix(first) - turn * track.of_antenna(first),
        }
    }

    /// The one with the least squares for `track` at each of the `stations`. `None` if there are none or they aren't finite.
    fn of(first: &Station, others: impl Iterator<Item = Station>, biases: &Biases) -> Option<Self> {
        let mut track = Track::from(first);
        let mut count = 1.0;
        let (mut by_imu, mut by_fix) = (track.of_antenna(first), track.of_fix(first));
        let mut products = Matrix3::zeros();
        for station in others {
            track.go_on(&station.since_last, station.position.si(), biases);
            let (imu, fix) = (track.of_antenna(&station), track.of_fix(&station));
            // The products about the mean so far, so that large numbers never cancel.
            count += 1.0;
            products += (fix - by_fix) * (imu - by_imu).transpose() * ((count - 1.0) / count);
            by_imu += (imu - by_imu) / count;
            by_fix += (fix - by_fix) / count;
        }
        let turn = nearest_rotation(&products)?;
        Some(Self {
            turn,
            velocity: by_fix - turn * by_imu,
        })
    }
}

/// The rotation for which the trace of its transpose times `products` is largest.
fn nearest_rotation(products: &Matrix3<f64>) -> Option<UnitQuaternion<f64>> {
    if !products.iter().all(|number| number.is_finite()) {
        return None;
    }
    let parts = products.try_svd(true, true, f64::EPSILON, 100)?;
    let (left, right) = (parts.u?, parts.v_t?);
    // The weakest direction is the last one. It is turned round if the two would make a mirror image.
    let hand = if (left * right).determinant() < 0.0 { -1.0 } else { 1.0 };
    let matrix = left * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, hand)) * right;
    Some(UnitQuaternion::from_rotation_matrix(
        &nalgebra::Rotation3::from_matrix_unchecked(matrix),
    ))
}

/// The state of the vehicle at the last of the stations.
pub(super) fn solve(
    first: &Station,
    others: &(impl Iterator<Item = Station> + Clone),
    imu: &Uncertain,
) -> Option<Solution> {
    // With an attitude that is known, there is no need to look for one, which a vehicle without a push couldn't find.
    let mut near = first.attitude.map(|(turn, _)| turn);
    let (mut solution, mut found) = refine(first, others, imu, near, zero_biases())?;
    for _ in 1..PASSES {
        near = near.and(Some(found));
        (solution, found) = refine(first, others, imu, near, solution.biases)?;
    }
    let last = others.clone().last();
    let known = last.and_then(|last| last.attitude);
    known.map_or(Some(solution), |known| solution.with_better_axes(&known).ok())
}

fn zero_biases() -> Biases {
    Biases {
        gyro: Vector3::zeros(),
        accel: Vector3::zeros(),
    }
}

/// One pass, about the solution for an IMU with these biases, which had the attitude `near` at the first fix if there is one. Returns
/// the attitude there, too.
fn refine(
    first: &Station,
    others: &(impl Iterator<Item = Station> + Clone),
    imu: &Uncertain,
    near: Option<UnitQuaternion<f64>>,
    biases: Biases,
) -> Option<(Solution, UnitQuaternion<f64>)> {
    let fit = match near {
        Some(turn) => Fit::about(turn, first),
        None => Fit::of(first, others.clone(), &biases)?,
    };
    let mut track = Track::from(first);
    let mut errors = imu.at_first(&fit.turn, first.attitude.as_ref(), &biases);
    let mut worst = (0.0, 0.0);
    let mut last = *first;
    learn_from(&mut errors, &track, &fit, first)?;
    for station in others.clone() {
        let before = (fit.turn * track.turn).to_rotation_matrix().into_inner();
        track.go_on(&station.since_last, station.position.si(), &biases);
        let after = (fit.turn * track.turn).to_rotation_matrix().into_inner();
        let gained = station.since_last.without(&biases).velocity;
        errors.go_on(&station.since_last, &before, &after, imu, &gained);
        let (nis, off) = learn_from(&mut errors, &track, &fit, &station)?;
        if nis > worst.0 {
            worst = (nis, off);
        }
        last = station;
    }
    let to_ecef = earth_since(track.seconds).inverse();
    let turn = UnitQuaternion::from_scaled_axis(errors.part(ATTITUDE)) * fit.turn * track.turn;
    let attitude = to_ecef * turn;
    let position = last.position.si() - attitude * last.lever_arm;
    let velocity = fit.velocity + fit.turn * track.gained + track.fallen + errors.part(VELOCITY);
    let solution = Solution {
        attitude,
        position,
        velocity: to_ecef * velocity - carried(&position),
        biases: Biases {
            gyro: biases.gyro + errors.part(GYRO_BIAS),
            accel: biases.accel + errors.part(ACCEL_BIAS),
        },
        covariance: along(&to_ecef, &errors.covariance),
        worst,
    };
    Some((solution, turn * track.turn.inverse()))
}

/// Learns from the velocity of `station`. Returns its NIS and how far it was off.
fn learn_from(errors: &mut Errors, track: &Track, fit: &Fit, station: &Station) -> Option<(f64, f64)> {
    let off = track.of_fix(station) - fit.velocity - fit.turn * track.of_antenna(station);
    let by_attitude = -(fit.turn * track.turn * station.swing).cross_matrix();
    let to_fixed = earth_since(track.seconds).to_rotation_matrix().into_inner();
    let covariance = to_fixed * station.covariance * to_fixed.transpose();
    let nis = errors.learn(&off, by_attitude, &covariance)?;
    Some((nis, off.norm()))
}

/// The covariance with its attitude and velocity along other axes.
fn along(turn: &UnitQuaternion<f64>, covariance: &Square) -> Square {
    let turn = turn.to_rotation_matrix().into_inner();
    let mut both = Square::identity();
    both.fixed_view_mut::<3, 3>(ATTITUDE, ATTITUDE).copy_from(&turn);
    both.fixed_view_mut::<3, 3>(VELOCITY, VELOCITY).copy_from(&turn);
    both * covariance * both.transpose()
}

impl Solution {
    /// The state after `stretch`.
    pub(super) fn after(&self, stretch: &Stretch, imu: &Uncertain) -> Self {
        let seconds = stretch.seconds;
        let corrected = stretch.without(&self.biases);
        // The Earth turns away below the axes that stay.
        let to_ecef = earth_since(seconds).inverse();
        let turn = self.attitude * corrected.turn;
        let gained = self.attitude * corrected.velocity;
        let inertial = self.velocity + carried(&self.position) + gained + attraction(&self.position) * seconds;
        // Good to a few centimetres within a second: the velocity is taken to change steadily.
        let middle = self.velocity + (gained + gravity(&Vec3::from_si(self.position)).si() * seconds) / 2.0;
        let position = self.position + middle * seconds;
        let matrix = |turn: &UnitQuaternion<f64>| turn.to_rotation_matrix().into_inner();
        let mut errors = Errors {
            mean: SVector::zeros(),
            covariance: self.covariance,
        };
        errors.go_on(
            stretch,
            &matrix(&self.attitude),
            &matrix(&turn),
            imu,
            &corrected.velocity,
        );
        Self {
            attitude: to_ecef * turn,
            position,
            velocity: to_ecef * inertial - carried(&position),
            covariance: along(&to_ecef, &errors.covariance),
            ..*self
        }
    }

    /// The same with what `known` says of the attitude about each of north, east and down on which it is more certain. The gyroscope may
    /// have lost the heading since the first fix, if nothing has shown it on the way.
    ///
    /// The two have an error in common, so they can't be averaged. But either is as good as it says.
    fn with_better_axes(&self, (attitude, uncertain): &KnownAttitude) -> Result<Self, NavError> {
        let to_ned = self.axes_to_ned()?;
        let turn = to_ned.to_rotation_matrix().into_inner();
        let known = (turn * uncertain * turn.transpose()).diagonal();
        let off = to_ned * (attitude * self.attitude.inverse()).scaled_axis();
        let mut covariance = along(&to_ned, &self.covariance);
        let mut taken = Vector3::zeros();
        for (axis, (variance, off)) in known.iter().zip(off.iter()).enumerate() {
            let is_better = covariance
                .get((axis, axis))
                .is_some_and(|variance_here| variance < variance_here);
            if is_better && let Some(taken) = taken.get_mut(axis) {
                *taken = *off;
                covariance.row_mut(axis).fill(0.0);
                covariance.column_mut(axis).fill(0.0);
                covariance.view_mut((axis, axis), (1, 1)).fill(*variance);
            }
        }
        let turned: UnitQuaternion<f64> = UnitQuaternion::from_scaled_axis(to_ned.inverse() * taken);
        Ok(Self {
            attitude: turned * self.attitude,
            covariance: along(&to_ned.inverse(), &covariance),
            ..*self
        })
    }

    /// From the Earth-fixed axes to north, east and down.
    fn axes_to_ned(&self) -> Result<UnitQuaternion<f64>, NavError> {
        let place = crate::Geodetic::from_ecef(&Vec3::from_si(self.position))?;
        let to_ned: Rot<Ecef, Ned> = place.ned_to_ecef().inverse();
        Ok(*to_ned.raw())
    }

    /// The covariances of the attitude and of the velocity, each along north, east and down.
    pub(super) fn covariances(&self) -> Result<[Matrix3<f64>; 2], NavError> {
        let turned = along(&self.axes_to_ned()?, &self.covariance);
        Ok([ATTITUDE, VELOCITY].map(|part| turned.fixed_view::<3, 3>(part, part).into_owned()))
    }

    /// The largest deviations of the biases of the gyroscope and the accelerometer along any axis of the body, in SI units.
    pub(super) fn bias_deviations(&self) -> [f64; 2] {
        [GYRO_BIAS, ACCEL_BIAS].map(|part| libm::sqrt(self.covariance.fixed_view::<3, 3>(part, part).diagonal().max()))
    }
}
