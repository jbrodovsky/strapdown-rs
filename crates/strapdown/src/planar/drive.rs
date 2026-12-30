//! A robot that steers with two driven wheels, between the speeds of these and the motion of the whole.

use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{AngularVelocity, Length, Velocity};
use uom::si::length::meter;
use uom::si::velocity::meter_per_second;

use crate::error::check_more_than_zero;
use crate::{NavError, OdometrySample, Reading, SourceId};

/// How fast each driven wheel turns. Positive drives the robot forward.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelRates {
    /// The left wheel.
    pub left: AngularVelocity,
    /// The right wheel.
    pub right: AngularVelocity,
}

/// How far wheels that roll can be off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelNoise {
    /// The standard deviation of the rate of each wheel. **Put slip in it**, not just what the encoder can't resolve.
    pub rate: AngularVelocity,
    /// The standard deviation of the speed with which the wheels slide sideways. Their mean is taken to be zero.
    pub sideways: Velocity,
}

/// The geometry of a robot with one driven wheel on each side, such as a `TurtleBot`. The rest of its wheels only roll
/// along. Tracks work too, if the track width is the one that fits how it turns.
///
/// The point that moves is the one in the middle between the wheels.
///
/// # Examples
///
/// ```
/// use strapdown::DifferentialDrive;
/// use strapdown::uom::si::f64::{AngularVelocity, Length, Velocity};
/// use strapdown::uom::si::{angular_velocity, length, velocity};
///
/// let drive = DifferentialDrive::new(Length::new::<length::meter>(0.033), Length::new::<length::meter>(0.16))?;
/// let speed = Velocity::new::<velocity::meter_per_second>(0.2);
/// let turn = AngularVelocity::new::<angular_velocity::radian_per_second>(1.0);
/// let wheels = drive.wheel_rates(speed, turn);
/// // To the right, so the left wheel is the faster one.
/// assert!(wheels.left > wheels.right);
/// let (found, _) = drive.motion(wheels);
/// assert!((found - speed).get::<velocity::meter_per_second>().abs() < 1e-12);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialDrive {
    /// In metres.
    wheel_radius: f64,
    /// In metres.
    track_width: f64,
}

impl DifferentialDrive {
    /// A robot whose driven wheels have this radius, and are `track_width` apart.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if one of the two isn't a positive number.
    pub fn new(wheel_radius: Length, track_width: Length) -> Result<Self, NavError> {
        let (wheel_radius, track_width) = (wheel_radius.get::<meter>(), track_width.get::<meter>());
        check_more_than_zero(wheel_radius, "wheel radius")?;
        check_more_than_zero(track_width, "track width")?;
        Ok(Self {
            wheel_radius,
            track_width,
        })
    }

    /// In metres.
    pub(super) const fn wheel_radius(&self) -> f64 {
        self.wheel_radius
    }

    /// The speed ahead and the turn rate, positive to the right, of the robot when its wheels turn at these `rates`.
    pub fn motion(&self, rates: WheelRates) -> (Velocity, AngularVelocity) {
        let [left, right] = [rates.left, rates.right].map(|rate| rate.get::<radian_per_second>() * self.wheel_radius);
        (
            Velocity::new::<meter_per_second>(f64::midpoint(left, right)),
            AngularVelocity::new::<radian_per_second>((left - right) / self.track_width),
        )
    }

    /// How fast the wheels have to turn for this speed ahead and this turn rate, positive to the right.
    pub fn wheel_rates(&self, forward: Velocity, turn_rate: AngularVelocity) -> WheelRates {
        let forward = forward.get::<meter_per_second>();
        let aside = turn_rate.get::<radian_per_second>() * self.track_width / 2.0;
        let rate = |speed: f64| AngularVelocity::new::<radian_per_second>(speed / self.wheel_radius);
        WheelRates {
            left: rate(forward + aside),
            right: rate(forward - aside),
        }
    }

    /// What wheel encoders that read these `rates` show of the robot's motion.
    ///
    /// [`WheelEncoders`](crate::WheelEncoders) does it from the counts of the encoders, and finds out how far those may be
    /// off.
    pub fn odometry(&self, source: SourceId, rates: WheelRates, noise: WheelNoise) -> OdometrySample {
        let sigmas = WheelRates {
            left: noise.rate,
            right: noise.rate,
        };
        self.odometry_with(source, rates, sigmas, noise.sideways)
    }

    /// The same with a standard deviation for each wheel.
    ///
    /// The errors of the two wheels are independent. Those of their sum and their difference are too, if both wheels have
    /// the same deviation. If they haven't, that is left out, because a sample can't say it.
    pub(super) fn odometry_with(
        &self,
        source: SourceId,
        rates: WheelRates,
        sigmas: WheelRates,
        sideways: Velocity,
    ) -> OdometrySample {
        let (forward, turn_rate) = self.motion(rates);
        let [left, right] = [sigmas.left, sigmas.right].map(|sigma| sigma.get::<radian_per_second>());
        let both = libm::hypot(left, right) * self.wheel_radius;
        let forward_sigma = Velocity::new::<meter_per_second>(both / 2.0);
        let turn_sigma = both / self.track_width;
        OdometrySample {
            source,
            forward: Some(Reading {
                value: forward,
                sigma: forward_sigma,
            }),
            right: Some(Reading {
                value: Velocity::default(),
                sigma: sideways,
            }),
            turn_rate: Some(Reading {
                value: turn_rate,
                sigma: AngularVelocity::new::<radian_per_second>(turn_sigma),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DifferentialDrive, WheelNoise, WheelRates};
    use crate::{NavError, SourceId};
    use uom::si::angular_velocity::radian_per_second;
    use uom::si::f64::{AngularVelocity, Length, Velocity};
    use uom::si::length::meter;
    use uom::si::velocity::meter_per_second;

    fn drive() -> DifferentialDrive {
        DifferentialDrive::new(Length::new::<meter>(0.1), Length::new::<meter>(0.5)).unwrap()
    }

    fn rates(left: f64, right: f64) -> WheelRates {
        WheelRates {
            left: AngularVelocity::new::<radian_per_second>(left),
            right: AngularVelocity::new::<radian_per_second>(right),
        }
    }

    #[test]
    fn wheels_and_motion_are_two_ways_to_say_the_same() {
        for (left, right, forward, turn) in [(10.0, 10.0, 1.0, 0.0), (5.0, -5.0, 0.0, 2.0), (10.0, 5.0, 0.75, 1.0)] {
            let (found_forward, found_turn) = drive().motion(rates(left, right));
            assert!((found_forward.get::<meter_per_second>() - forward).abs() < 1e-12);
            assert!((found_turn.get::<radian_per_second>() - turn).abs() < 1e-12);
            let back = drive().wheel_rates(found_forward, found_turn);
            assert!((back.left.get::<radian_per_second>() - left).abs() < 1e-12);
            assert!((back.right.get::<radian_per_second>() - right).abs() < 1e-12);
        }
    }

    #[test]
    fn odometry_states_what_the_noise_of_two_wheels_does() {
        let noise = WheelNoise {
            rate: AngularVelocity::new::<radian_per_second>(0.2),
            sideways: Velocity::new::<meter_per_second>(0.01),
        };
        let sample = drive().odometry(SourceId(1), rates(10.0, 5.0), noise);
        let (forward, right, turn) = (
            sample.forward.unwrap(),
            sample.right.unwrap(),
            sample.turn_rate.unwrap(),
        );
        assert!((forward.value.value - 0.75).abs() < 1e-12);
        assert!((forward.sigma.value - 0.02 / 2.0_f64.sqrt()).abs() < 1e-12);
        assert!((turn.sigma.value - 0.02 * 2.0_f64.sqrt() / 0.5).abs() < 1e-12);
        assert_eq!((right.value.value, right.sigma), (0.0, noise.sideways));
    }

    #[test]
    fn a_robot_without_a_size_is_refused() {
        for bad in [0.0, -1.0, f64::NAN] {
            let (bad, good) = (Length::new::<meter>(bad), Length::new::<meter>(1.0));
            assert!(DifferentialDrive::new(bad, good).is_err());
            assert!(DifferentialDrive::new(good, bad).is_err());
        }
        let nothing = DifferentialDrive::new(Length::default(), Length::new::<meter>(1.0));
        assert_eq!(nothing, Err(NavError::Invalid { what: "wheel radius" }));
    }
}
