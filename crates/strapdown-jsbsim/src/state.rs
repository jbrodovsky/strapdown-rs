//! The states that JSBSim sends, and what a perfect IMU reports between two of them.

use strapdown::nalgebra::{SVector, UnitQuaternion, Vector3};
use strapdown::{
    Body, Ecef, Geodetic, ImuIncrement, Micros, NavState, NavState15, Ned, Rot, Vec3, earth_rate, gravity,
};

use crate::JsbSimError;

/// The JSBSim properties of a state, in the order in which they are sent: position in feet and velocity
/// relative to the Earth in feet per second, both along the Earth-fixed axes, then roll, pitch and yaw
/// from the geodetic north, east and down.
pub(crate) const PROPERTIES: [&str; 9] = [
    "position/ecef-x-ft",
    "position/ecef-y-ft",
    "position/ecef-z-ft",
    "velocities/ecef-x-fps",
    "velocities/ecef-y-fps",
    "velocities/ecef-z-fps",
    "attitude/phi-rad",
    "attitude/theta-rad",
    "attitude/psi-rad",
];

/// What the line with the names of the columns starts with.
const LABELS: &str = "<LABELS>";

/// The length of a foot, in metres.
const FOOT: f64 = 0.3048;

/// A state and its time on JSBSim's clock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Report {
    /// The time in seconds.
    pub(crate) seconds: f64,
    /// The state. The sensor biases are zero.
    pub(crate) state: NavState15<f64>,
}

impl Report {
    /// Reads a line that JSBSim sent. `None` stands for the line with the names of the columns.
    pub(crate) fn parse(line: &str) -> Result<Option<Self>, JsbSimError> {
        if line.starts_with(LABELS) {
            return Ok(None);
        }
        let unreadable = || JsbSimError::Unreadable {
            line: line.trim().to_owned(),
        };
        let numbers: Vec<f64> = line
            .split(',')
            .map(|number| number.trim().parse())
            .collect::<Result<_, _>>()
            .map_err(|_| unreadable())?;
        let [seconds, px, py, pz, vx, vy, vz, roll, pitch, yaw] = numbers[..] else {
            return Err(unreadable());
        };
        if !numbers.iter().all(|number| number.is_finite()) {
            return Err(JsbSimError::NonFinite { what: "JSBSim's state" });
        }
        let position = Vec3::<Ecef>::new(px, py, pz) * FOOT;
        let to_ned: Rot<Body, Ned> = Rot::from_raw(UnitQuaternion::from_euler_angles(roll, pitch, yaw));
        let state = NavState {
            position,
            velocity: Vec3::new(vx, vy, vz) * FOOT,
            attitude: Geodetic::from_ecef(&position)?.ned_to_ecef() * to_ned,
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        };
        Ok(Some(Self { seconds, state }))
    }
}

/// What a perfect IMU at the centre of gravity reports while the state goes from `from` to `to`.
///
/// This inverts [`mechanize`](strapdown::mechanize) for one interval, to second order in the angle
/// turned. It uses strapdown's gravity and not JSBSim's, so that the increments fit the motion
/// that JSBSim reports.
pub(crate) fn increment(from: &NavState15<f64>, to: &NavState15<f64>, interval: Micros) -> ImuIncrement {
    let seconds = interval.as_seconds();
    let earth_turn = UnitQuaternion::from_scaled_axis(earth_rate().raw() * seconds);
    let to_body = from.attitude.inverse();
    let turn = to_body.raw() * earth_turn * to.attitude.raw();
    let angle: Vec3<Body> = Vec3::from_raw(turn.scaled_axis());

    let middle_position = from.position + from.velocity * (seconds / 2.0);
    let middle_velocity = (from.velocity + to.velocity) * 0.5;
    let free_fall = gravity(&middle_position) - earth_rate().cross(middle_velocity) * 2.0;
    let pushed = to.velocity - from.velocity - free_fall * seconds;
    let pushed_from_start = to_body * (pushed + earth_rate().cross(pushed) * (seconds / 2.0));
    // An IMU adds up the force in the axes of each moment, which turn during the interval. This undoes
    // what `Motion::corrected` does about that.
    let turned = angle.cross(pushed_from_start);
    ImuIncrement {
        angle,
        velocity: pushed_from_start - turned * 0.5 + angle.cross(turned) / 12.0,
        interval,
    }
}

#[cfg(test)]
mod tests {
    use strapdown::nalgebra::{SVector, UnitQuaternion, Vector3};
    use strapdown::{Geodetic, ImuIncrement, Micros, Motion, NavState, NavState15, Rot, Vec3, mechanize};

    use super::{FOOT, Report, increment};
    use crate::JsbSimError;

    fn state() -> NavState15<f64> {
        NavState {
            position: Geodetic::from_degrees(45.0, 10.0, 300.0).to_ecef(),
            velocity: Vec3::new(10.0, -12.0, 9.0),
            attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.4, -0.3, 2.0)),
            accel_bias: Vector3::zeros(),
            gyro_bias: Vector3::zeros(),
            extra: SVector::zeros(),
        }
    }

    #[test]
    fn increments_give_back_the_motion_they_came_from() {
        let interval = Micros(2_500);
        let sample = ImuIncrement {
            angle: Vec3::new(0.004, -0.003, 0.002),
            velocity: Vec3::new(0.01, 0.02, -0.03),
            interval,
        };
        let from = state();
        let found = increment(&from, &mechanize(&from, &Motion::corrected(None, &sample)), interval);
        assert!((found.angle - sample.angle).norm() < 1e-12);
        // Third order in the angle: 0.0054^3 * 0.037 m/s.
        assert!((found.velocity - sample.velocity).norm() < 5e-9);
        assert_eq!(found.interval, interval);
    }

    #[test]
    fn a_line_becomes_a_state_in_metres() {
        let height = 100.0;
        let x = (6_378_137.0 + height) / FOOT;
        let line = format!(" 0.5, {x}, 0, 0, 10, 0, -20, 0, 0, 0\n");
        let report = Report::parse(&line).unwrap().unwrap();
        assert!((report.seconds - 0.5).abs() < 1e-15);
        let place = Geodetic::from_ecef(&report.state.position).unwrap();
        assert!((place.height - height).abs() < 1e-6 && place.latitude.abs() < 1e-12);
        assert!((report.state.velocity - Vec3::new(3.048, 0.0, -6.096)).norm() < 1e-12);
        // On the equator at longitude zero, level and facing north, forward is along the Earth's axis.
        let forward = report.state.attitude * Vec3::new(1.0, 0.0, 0.0);
        assert!((forward - Vec3::new(0.0, 0.0, 1.0)).norm() < 1e-12);
    }

    #[test]
    fn lines_that_are_not_states_are_told_apart() {
        assert!(Report::parse("<LABELS> ,Time,ecef-x-ft\n").unwrap().is_none());
        for line in [
            "",
            "0.5, 1, 2",
            "0.5, a, 0, 0, 0, 0, 0, 0, 0, 0",
            "1,2,3,4,5,6,7,8,9,10,11",
        ] {
            assert!(
                matches!(Report::parse(line), Err(JsbSimError::Unreadable { .. })),
                "{line}"
            );
        }
        let nan = Report::parse("0.5, nan, 0, 0, 0, 0, 0, 0, 0, 0");
        assert!(matches!(nan, Err(JsbSimError::NonFinite { .. })));
    }
}
