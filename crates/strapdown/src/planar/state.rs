//! What the filter of a [`PlanarNavigator`](super::PlanarNavigator) estimates, and how that goes on by itself.

use estimate::model::{GaussianProcess, LinearizeProcess, ProcessModel};
use nalgebra::{Rotation2, SMatrix, SVector, Vector2, Vector3};
use uom::si::f64::{Length, Time};
use uom::si::length::meter;
use uom::si::time::second;

use crate::GaussMarkov;

/// How many numbers a [`PlanarState`] has.
pub(super) const STATES: usize = 15;

/// The numbers of a [`PlanarState`] as the filter has them, in the order of its fields.
pub(super) type StateVector = SVector<f64, STATES>;

/// Where a vehicle is on the plane and how it moves. All numbers are in SI units.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct PlanarState {
    pub(super) north: f64,
    pub(super) east: f64,
    /// From north towards east. It isn't wrapped: after a full turn to the right it is larger by 2 pi. So it is an
    /// ordinary number for the filter.
    pub(super) heading: f64,
    /// The velocity along the body axes.
    pub(super) forward: f64,
    pub(super) right: f64,
    /// Positive to the right.
    pub(super) turn_rate: f64,
    /// How fast `forward` and `right` change. In a turn, that isn't what an accelerometer reads.
    pub(super) forward_change: f64,
    pub(super) right_change: f64,
    /// What the sensors of the IMU read above the truth.
    pub(super) gyro_bias: f64,
    pub(super) forward_bias: f64,
    pub(super) right_bias: f64,
    /// What a magnetometer reads above the truth along the body axes, in teslas.
    pub(super) forward_mag_bias: f64,
    pub(super) right_mag_bias: f64,
    /// How far the GNSS receiver is off to the north and to the east for longer than one fix.
    pub(super) gnss_north: f64,
    pub(super) gnss_east: f64,
}

impl PlanarState {
    pub(super) fn from_vector(numbers: &StateVector) -> Self {
        let [
            north,
            east,
            heading,
            forward,
            right,
            turn_rate,
            forward_change,
            right_change,
            gyro_bias,
            forward_bias,
            right_bias,
            forward_mag_bias,
            right_mag_bias,
            gnss_north,
            gnss_east,
        ] = (*numbers).into();
        Self {
            north,
            east,
            heading,
            forward,
            right,
            turn_rate,
            forward_change,
            right_change,
            gyro_bias,
            forward_bias,
            right_bias,
            forward_mag_bias,
            right_mag_bias,
            gnss_north,
            gnss_east,
        }
    }

    pub(super) fn to_vector(self) -> StateVector {
        StateVector::from([
            self.north,
            self.east,
            self.heading,
            self.forward,
            self.right,
            self.turn_rate,
            self.forward_change,
            self.right_change,
            self.gyro_bias,
            self.forward_bias,
            self.right_bias,
            self.forward_mag_bias,
            self.right_mag_bias,
            self.gnss_north,
            self.gnss_east,
        ])
    }

    /// The position along north and east.
    pub(super) const fn position(&self) -> Vector2<f64> {
        Vector2::new(self.north, self.east)
    }

    /// The lasting error of the GNSS receiver along north and east.
    pub(super) const fn gnss_error(&self) -> Vector2<f64> {
        Vector2::new(self.gnss_north, self.gnss_east)
    }

    /// The speeds ahead and to the right, and the turn rate.
    pub(super) const fn rates(&self) -> Vector3<f64> {
        Vector3::new(self.forward, self.right, self.turn_rate)
    }

    /// From the body axes to north and east.
    pub(super) fn to_plane(self) -> Rotation2<f64> {
        Rotation2::new(self.heading)
    }

    /// The velocity along north and east.
    pub(super) fn velocity(&self) -> Vector2<f64> {
        self.to_plane() * Vector2::new(self.forward, self.right)
    }

    /// This state after `seconds`, if the turn rate stays and the speeds change ever more slowly.
    pub(super) fn after(&self, seconds: f64, change_time: f64) -> Self {
        let kept = libm::exp(-seconds / change_time);
        // The integral of the change over the time, and the mean of that integral.
        let gained = change_time * (1.0 - kept);
        let mean_gained = if seconds > 0.0 {
            change_time * (1.0 - gained / seconds)
        } else {
            0.0
        };
        let mean = Vector2::new(
            self.forward + self.forward_change * mean_gained,
            self.right + self.right_change * mean_gained,
        );
        let way = way_along_arc(mean * seconds, self.turn_rate * seconds);
        let position = self.position() + self.to_plane() * way;
        Self {
            north: position.x,
            east: position.y,
            heading: self.heading + self.turn_rate * seconds,
            forward: self.forward + self.forward_change * gained,
            right: self.right + self.right_change * gained,
            forward_change: self.forward_change * kept,
            right_change: self.right_change * kept,
            ..*self
        }
    }
}

/// Where a vehicle ends up that goes the way `along` its own axes while it turns by `turn` at a steady rate. The result
/// is along the axes that it had at the start.
pub(super) fn way_along_arc(along: Vector2<f64>, turn: f64) -> Vector2<f64> {
    let half = turn / 2.0;
    // The chord is shorter than the arc, and points along the heading in the middle.
    let chord = if half.abs() < 1e-4 {
        1.0 - half * half / 6.0
    } else {
        libm::sin(half) / half
    };
    Rotation2::new(half) * along * chord
}

/// How the state goes on by itself, and how uncertain that makes it. The numbers are in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PlanarProcess {
    /// The standard deviation of how fast the speeds change.
    pub(super) acceleration: f64,
    /// How long such a change lasts, in seconds.
    pub(super) change_time: f64,
    /// The density of the white angular acceleration.
    pub(super) turn: f64,
    /// The standard deviations of the position and the heading after one metre.
    pub(super) drift: f64,
    pub(super) heading_drift: f64,
    /// The densities of the random walks of the biases.
    pub(super) gyro_bias: f64,
    pub(super) accel_bias: f64,
    pub(super) mag_bias: f64,
    /// How the lasting error of the GNSS receiver wanders, or `None` if it has none.
    pub(super) gnss_error: Option<GaussMarkov<Length>>,
}

impl ProcessModel<StateVector> for PlanarProcess {
    /// The time that passes, in seconds.
    type Input = f64;
}

impl GaussianProcess<StateVector> for PlanarProcess {
    fn transition(&self, state: &StateVector, seconds: &f64) -> StateVector {
        let (kept, _) = self.gnss_error_over(*seconds);
        let after = PlanarState::from_vector(state).after(*seconds, self.change_time);
        PlanarState {
            gnss_north: kept * after.gnss_north,
            gnss_east: kept * after.gnss_east,
            ..after
        }
        .to_vector()
    }

    fn process_noise(&self, state: &StateVector, seconds: &f64) -> SMatrix<f64, STATES, STATES> {
        let state = PlanarState::from_vector(state);
        let time = *seconds;
        let mut noise = self.speed_noise(&state, time);
        noise += self.turn_noise(time);
        let distance = libm::hypot(state.forward, state.right) * time;
        let (_, gnss_error) = self.gnss_error_over(time);
        let walks = PlanarState {
            north: self.drift * self.drift * distance,
            east: self.drift * self.drift * distance,
            heading: self.heading_drift * self.heading_drift * distance,
            gyro_bias: self.gyro_bias * self.gyro_bias * time,
            forward_bias: self.accel_bias * self.accel_bias * time,
            right_bias: self.accel_bias * self.accel_bias * time,
            forward_mag_bias: self.mag_bias * self.mag_bias * time,
            right_mag_bias: self.mag_bias * self.mag_bias * time,
            gnss_north: gnss_error,
            gnss_east: gnss_error,
            ..PlanarState::default()
        };
        noise + SMatrix::from_diagonal(&walks.to_vector())
    }
}

/// The derivatives are taken numerically.
impl LinearizeProcess<StateVector> for PlanarProcess {}

/// Which part of an `error` is left after `seconds`, and the variance in m² of what is new. Backwards in time, it is the same.
pub(super) fn error_over(error: &GaussMarkov<Length>, seconds: f64) -> (f64, f64) {
    let kept = error.kept_over(Time::new::<second>(seconds));
    let deviation = error.deviation.get::<meter>();
    (kept, deviation * deviation * (1.0 - kept * kept))
}

impl PlanarProcess {
    /// Which part of the lasting error of the GNSS receiver is left after `seconds`, and the variance of what is new.
    fn gnss_error_over(&self, seconds: f64) -> (f64, f64) {
        self.gnss_error.map_or((1.0, 0.0), |error| error_over(&error, seconds))
    }

    /// White noise on the change of each speed, integrated into the speed and the position. That leaves out that the
    /// change dies down, and so makes too much of it over times much longer than `change_time`.
    fn speed_noise(&self, state: &PlanarState, time: f64) -> SMatrix<f64, STATES, STATES> {
        let density = 2.0 * self.acceleration * self.acceleration / self.change_time;
        let ahead = state.to_plane() * Vector2::x();
        let aside = state.to_plane() * Vector2::y();
        let along = |direction: Vector2<f64>| PlanarState {
            north: direction.x,
            east: direction.y,
            ..PlanarState::default()
        };
        let forward = [
            along(ahead),
            PlanarState {
                forward: 1.0,
                ..PlanarState::default()
            },
            PlanarState {
                forward_change: 1.0,
                ..PlanarState::default()
            },
        ];
        let right = [
            along(aside),
            PlanarState {
                right: 1.0,
                ..PlanarState::default()
            },
            PlanarState {
                right_change: 1.0,
                ..PlanarState::default()
            },
        ];
        (integrated_twice(&forward, time) + integrated_twice(&right, time)) * density
    }

    /// White angular acceleration, integrated into the turn rate and the heading.
    fn turn_noise(&self, time: f64) -> SMatrix<f64, STATES, STATES> {
        let heading = PlanarState {
            heading: 1.0,
            ..PlanarState::default()
        }
        .to_vector();
        let rate = PlanarState {
            turn_rate: 1.0,
            ..PlanarState::default()
        }
        .to_vector();
        let both = heading * rate.transpose();
        (heading * heading.transpose() * (time * time * time / 3.0)
            + (both + both.transpose()) * (time * time / 2.0)
            + rate * rate.transpose() * time)
            * (self.turn * self.turn)
    }
}

/// The covariance after `time` of a quantity that white noise of density 1 drives, of its integral and of the integral
/// of that. `directions` says where each is in the state, the twice integrated one first.
fn integrated_twice(directions: &[PlanarState; 3], time: f64) -> SMatrix<f64, STATES, STATES> {
    let [twice, once, itself] = directions.each_ref().map(|direction| direction.to_vector());
    let (squared, cubed) = (time * time, time * time * time);
    let pair = |one: &StateVector, other: &StateVector| one * other.transpose() + other * one.transpose();
    twice * twice.transpose() * (squared * cubed / 20.0)
        + pair(&twice, &once) * (squared * squared / 8.0)
        + pair(&twice, &itself) * (cubed / 6.0)
        + once * once.transpose() * (cubed / 3.0)
        + pair(&once, &itself) * (squared / 2.0)
        + itself * itself.transpose() * time
}

#[cfg(test)]
mod tests {
    use super::{PlanarProcess, PlanarState, StateVector, way_along_arc};
    use estimate::model::GaussianProcess;
    use nalgebra::Vector2;
    use std::f64::consts::{FRAC_PI_2, PI};

    const PROCESS: PlanarProcess = PlanarProcess {
        acceleration: 1.0,
        change_time: 0.5,
        turn: 2.0,
        drift: 0.1,
        heading_drift: 0.05,
        gyro_bias: 1e-3,
        accel_bias: 1e-2,
        mag_bias: 1e-8,
        gnss_error: None,
    };

    fn turning() -> PlanarState {
        PlanarState {
            north: 3.0,
            east: -2.0,
            heading: 0.7,
            forward: 1.5,
            right: 0.2,
            turn_rate: -0.8,
            forward_change: 0.6,
            right_change: -0.3,
            gyro_bias: 0.01,
            forward_bias: 0.02,
            right_bias: 0.03,
            forward_mag_bias: 1e-6,
            right_mag_bias: -2e-6,
            gnss_north: 0.4,
            gnss_east: -0.3,
        }
    }

    #[test]
    fn half_a_circle_to_the_right_ends_a_diameter_away() {
        // With a radius of 2 m.
        let end = way_along_arc(Vector2::new(2.0 * PI, 0.0), PI);
        assert!((end - Vector2::new(0.0, 4.0)).norm() < 1e-12);
        let start = PlanarState {
            heading: FRAC_PI_2,
            forward: 2.0 * PI,
            turn_rate: PI,
            ..PlanarState::default()
        };
        let state = start.after(1.0, 0.5);
        // It drove east, and right of that is south.
        assert!((state.position() - Vector2::new(-4.0, 0.0)).norm() < 1e-12);
        assert!((state.heading - 1.5 * PI).abs() < 1e-12);
    }

    #[test]
    fn a_short_arc_and_a_straight_line_agree() {
        for turn in [0.0, 1e-9, 1.9e-4, 2.1e-4] {
            let exact = Vector2::new(f64::sin(turn), 1.0 - f64::cos(turn));
            let exact = if turn > 0.0 { exact / turn } else { Vector2::x() };
            assert!((way_along_arc(Vector2::x(), turn) - exact).norm() < 1e-7, "{turn}");
        }
    }

    #[test]
    fn many_short_steps_come_to_the_same_as_one() {
        let start = PlanarState {
            turn_rate: 0.0,
            ..turning()
        };
        let once = start.after(0.4, 0.5);
        let many = (0..100).fold(start, |state, _| state.after(0.004, 0.5));
        assert!((once.to_vector() - many.to_vector()).norm() < 1e-9);
    }

    #[test]
    fn no_time_changes_nothing() {
        assert_eq!(turning().after(0.0, 0.5), turning());
    }

    #[test]
    fn the_noise_is_a_covariance_for_short_and_long_times() {
        for seconds in [1e-6, 0.004, 0.1, 5.0] {
            let noise = PROCESS.process_noise(&turning().to_vector(), &seconds);
            assert!((noise - noise.transpose()).norm() < 1e-12 * noise.norm());
            assert!(noise.symmetric_eigenvalues().min() > -1e-12 * noise.norm(), "{seconds}");
        }
    }

    #[test]
    fn two_steps_have_the_noise_of_one() {
        let start = PlanarState {
            turn_rate: 0.0,
            forward: 0.0,
            right: 0.0,
            forward_change: 0.0,
            right_change: 0.0,
            ..turning()
        };
        let start: StateVector = start.to_vector();
        // Over these, the change hardly dies down.
        let (half, whole) = (0.001, 0.002);
        let jacobian = estimate::model::LinearizeProcess::transition_jacobian(&PROCESS, &start, &half).unwrap();
        let first = PROCESS.process_noise(&start, &half);
        let both = jacobian * first * jacobian.transpose() + first;
        let once = PROCESS.process_noise(&start, &whole);
        for (one, other) in both.iter().zip(&once) {
            assert!((one - other).abs() <= 0.01 * other.abs() + 1e-9, "{one} and {other}");
        }
    }
}
