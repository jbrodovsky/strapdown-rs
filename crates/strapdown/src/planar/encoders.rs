//! From the counts of two wheel encoders to how the robot moves, and how far that may be off.

use uom::si::angle::radian;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Angle, AngularVelocity, Length, Velocity};
use uom::si::length::meter;

use super::drive::{DifferentialDrive, WheelRates};
use crate::error::{check_more_than_zero, check_zero_or_more};
use crate::{Micros, NavError, OdometrySample, SourceId};

/// What the counters of two wheel encoders show. Forward counts up.
///
/// A counter that is at its end goes on at its other end, and that is no trouble. Extend a counter with fewer bits to 32
/// first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WheelTicks {
    /// The left wheel.
    pub left: i32,
    /// The right wheel.
    pub right: i32,
}

/// What is known of a robot's wheel encoders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncoderConfig {
    /// Which sensor the samples say that they are from.
    pub source: SourceId,
    /// The wheels, as they were measured.
    pub drive: DifferentialDrive,
    /// How many ticks a whole turn of the wheel has. The gears between the encoder and the wheel count too.
    pub ticks_per_turn: u32,
    /// How far the way of one wheel is typically off after one metre, because it slips now and then. It grows with the root
    /// of the way, however often the counters are read. The better the
    /// wheels hold the floor, the smaller it is: find it by driving the robot along a way that you have measured.
    ///
    /// This is for slip that comes and goes. A wheel that is smaller than stated is for
    /// [`position_drift`](crate::PlanarConfig::position_drift).
    pub slip: Length,
    /// How far the heading is typically off after a whole turn, because the wheels are a little further apart than stated or
    /// touch the floor elsewhere: 3.6 degrees for each percent. It grows with the root of the angle, as it does for a robot that
    /// turns to both sides. **One that keeps turning the same way is further off than that.**
    pub turn: Angle,
    /// The standard deviation of the speed with which the wheels slide sideways. Their mean is taken to be zero.
    pub sideways: Velocity,
}

/// Turns the counts of two wheel encoders into [odometry](OdometrySample).
///
/// How unsure a sample is follows from the encoders. Each count is up to a tick behind the wheel, so a coarse encoder
/// that is read often gives a noisy speed. And the further a wheel goes, the more it may have slipped: in a turn, that is
/// the outer wheel. A robot that turns on the spot stands still, but its wheels go, so its turn is unsure all the same.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length, Velocity};
/// use strapdown::uom::si::{angle, length, velocity};
/// use strapdown::{DifferentialDrive, EncoderConfig, Micros, SourceId, WheelEncoders, WheelTicks};
///
/// let drive = DifferentialDrive::new(Length::new::<length::meter>(0.033), Length::new::<length::meter>(0.16))?;
/// let config = EncoderConfig {
///     source: SourceId(1),
///     drive,
///     ticks_per_turn: 4096,
///     slip: Length::new::<length::millimeter>(5.0),
///     turn: Angle::new::<angle::degree>(3.0),
///     sideways: Velocity::new::<velocity::meter_per_second>(0.01),
/// };
/// // The counters needn't start at zero.
/// let mut encoders = WheelEncoders::new(config, WheelTicks { left: 7, right: i32::MAX })?;
///
/// // Both wheels have gone on by 79 ticks in 20 ms, and one counter has gone over its end.
/// let ticks = WheelTicks { left: 86, right: i32::MIN + 78 };
/// let sample = encoders.step(ticks, Micros(20_000))?;
/// let forward = sample.forward.ok_or(strapdown::NavError::Invalid { what: "no speed" })?;
/// assert!((forward.value.get::<velocity::meter_per_second>() - 0.2).abs() < 1e-3);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelEncoders {
    config: EncoderConfig,
    /// The counts of the last step.
    last: WheelTicks,
}

impl WheelEncoders {
    /// Encoders whose counters are at `ticks` now.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if a turn has no ticks, the slip or the error of a turn is negative or the speed sideways isn't more than
    /// zero, and [`NavError::NonFinite`] if one of these is a NaN or an infinity.
    pub fn new(config: EncoderConfig, ticks: WheelTicks) -> Result<Self, NavError> {
        if config.ticks_per_turn == 0 {
            return Err(NavError::Invalid {
                what: "ticks per turn: none",
            });
        }
        check_zero_or_more(config.slip.value, "wheel slip")?;
        check_zero_or_more(config.turn.value, "wheel turn error")?;
        check_more_than_zero(config.sideways.value, "wheel speed sideways")?;
        Ok(Self { config, last: ticks })
    }

    /// The mean motion since the last step, which was `dt` ago, now that the counters are at `ticks`.
    ///
    /// Stamp the sample with the time at which the counters were read, and read them often: 50 times a second is good. A
    /// speed that changes shows late by half of `dt` then, but the way that the samples add up to is right. With the
    /// middle of the time as its stamp, a sample would be late for a [`PlanarNavigator`](crate::PlanarNavigator) that has an
    /// IMU too, and so count for much less.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if `dt` is zero. The counts are still those of the last step then.
    pub fn step(&mut self, ticks: WheelTicks, dt: Micros) -> Result<OdometrySample, NavError> {
        if dt == Micros(0) {
            return Err(NavError::Invalid {
                what: "time between two counts: zero",
            });
        }
        let per_tick = core::f64::consts::TAU / f64::from(self.config.ticks_per_turn) / dt.as_seconds();
        let gone = |now: i32, before: i32| f64::from(now.wrapping_sub(before)) * per_tick;
        let rates = [gone(ticks.left, self.last.left), gone(ticks.right, self.last.right)];
        self.last = ticks;
        // Each of the two counts is behind by up to a tick, evenly spread: their difference has a sixth of its square.
        let rounding = per_tick * per_tick / 6.0;
        // The variance of the way is `slip` squared for each metre.
        let slip = self.config.slip.get::<meter>();
        let slip = slip * slip / (self.config.drive.wheel_radius() * dt.as_seconds());
        let sigmas = rates.map(|rate| libm::sqrt(rounding + slip * rate.abs()));
        let wheels = |[left, right]: [f64; 2]| WheelRates {
            left: AngularVelocity::new::<radian_per_second>(left),
            right: AngularVelocity::new::<radian_per_second>(right),
        };
        let EncoderConfig {
            source,
            drive,
            sideways,
            ..
        } = self.config;
        let mut sample = drive.odometry_with(source, wheels(rates), wheels(sigmas), sideways);
        if let Some(turn_rate) = &mut sample.turn_rate {
            let off = self.turn_sigma(turn_rate.value, dt);
            turn_rate.sigma =
                AngularVelocity::new::<radian_per_second>(libm::hypot(turn_rate.sigma.get::<radian_per_second>(), off));
        }
        Ok(sample)
    }

    /// How far a turn rate over `dt` is off because the wheels aren't as far apart as stated.
    fn turn_sigma(&self, turn_rate: AngularVelocity, dt: Micros) -> f64 {
        let turns_per_second = turn_rate.get::<radian_per_second>().abs() / core::f64::consts::TAU;
        self.config.turn.get::<radian>() * libm::sqrt(turns_per_second / dt.as_seconds())
    }
}

#[cfg(test)]
mod tests {
    use super::{EncoderConfig, WheelEncoders, WheelTicks};
    use crate::{DifferentialDrive, Micros, NavError, SourceId};
    use uom::si::angle::radian;
    use uom::si::f64::{Angle, Length, Velocity};
    use uom::si::length::meter;
    use uom::si::velocity::meter_per_second;

    /// Wheels with a circumference of 2 m, 0.5 m apart, whose ticks are 1 mm.
    fn config(slip: Length) -> EncoderConfig {
        EncoderConfig {
            source: SourceId(3),
            drive: DifferentialDrive::new(
                Length::new::<meter>(1.0 / core::f64::consts::PI),
                Length::new::<meter>(0.5),
            )
            .unwrap(),
            ticks_per_turn: 2_000,
            slip,
            turn: Angle::default(),
            sideways: Velocity::new::<meter_per_second>(0.01),
        }
    }

    /// The speed, the turn rate and their deviations after these ticks in 0.1 s.
    fn step(slip: Length, left: i32, right: i32) -> [f64; 4] {
        let mut encoders = WheelEncoders::new(config(slip), WheelTicks::default()).unwrap();
        let sample = encoders.step(WheelTicks { left, right }, Micros(100_000)).unwrap();
        let (forward, turn) = (sample.forward.unwrap(), sample.turn_rate.unwrap());
        assert_eq!(sample.source, SourceId(3));
        assert_eq!(sample.right.unwrap().sigma, config(slip).sideways);
        [
            forward.value.value,
            turn.value.value,
            forward.sigma.value,
            turn.sigma.value,
        ]
    }

    fn assert_near(found: [f64; 4], expected: [f64; 4]) {
        for (found, expected) in found.iter().zip(expected) {
            assert!((found - expected).abs() < 1e-12, "{found} and {expected}");
        }
    }

    #[test]
    fn counts_become_speeds() {
        // Each wheel is off by sqrt(1/6) mm in 0.1 s, independently of the other.
        let wheel = 0.01 / 6.0_f64.sqrt();
        let (forward, turn) = (wheel / 2.0_f64.sqrt(), wheel * 2.0_f64.sqrt() / 0.5);
        assert_near(step(Length::default(), 60, 40), [0.5, 0.4, forward, turn]);
        assert_near(step(Length::default(), 0, 0), [0.0, 0.0, forward, turn]);
    }

    #[test]
    fn a_robot_that_turns_on_the_spot_is_unsure_of_its_turn() {
        // Each wheel goes 4 m one way or the other in 0.1 s, and so is off by 0.02 m.
        let [_, turn, forward_sigma, sigma] = step(Length::new::<meter>(0.01), 4_000, -4_000);
        assert!((turn * 0.1 - 16.0).abs() < 1e-9);
        assert!((sigma * 0.1 - 0.02 * 2.0_f64.sqrt() / 0.5).abs() < 1e-4);
        assert!((forward_sigma * 0.1 - 0.02 / 2.0_f64.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn a_whole_turn_is_off_by_what_is_stated() {
        let turn = Angle::new::<radian>(0.05);
        let config = EncoderConfig {
            turn,
            ..config(Length::default())
        };
        let mut encoders = WheelEncoders::new(config, WheelTicks::default()).unwrap();
        // Half a metre apart, so a whole turn is pi / 2 metres for each wheel: 1571 ticks. Ten steps of 0.1 s have it.
        let mut variance = 0.0;
        for step in 1..=10 {
            let ticks = WheelTicks {
                left: step * 157,
                right: -step * 157,
            };
            let sample = encoders.step(ticks, Micros(100_000)).unwrap();
            variance += (sample.turn_rate.unwrap().sigma.value * 0.1).powi(2);
        }
        // The ticks add a little.
        assert!((variance.sqrt() - 0.05).abs() < 1e-3, "{variance}");
    }

    #[test]
    fn a_counter_may_go_over_its_end() {
        let start = WheelTicks {
            left: i32::MAX,
            right: i32::MIN,
        };
        let mut encoders = WheelEncoders::new(config(Length::default()), start).unwrap();
        let ticks = WheelTicks {
            left: i32::MIN + 49,
            right: i32::MAX - 49,
        };
        let sample = encoders.step(ticks, Micros(100_000)).unwrap();
        assert!(sample.forward.unwrap().value.value.abs() < 1e-12);
        assert!((sample.turn_rate.unwrap().value.value - 2.0).abs() < 1e-12);
    }

    #[test]
    fn a_step_without_time_loses_no_ticks() {
        let mut encoders = WheelEncoders::new(config(Length::default()), WheelTicks::default()).unwrap();
        let ticks = WheelTicks { left: 50, right: 50 };
        assert!(encoders.step(ticks, Micros(0)).is_err());
        let sample = encoders.step(ticks, Micros(100_000)).unwrap();
        assert!((sample.forward.unwrap().value.value - 0.5).abs() < 1e-12);
    }

    #[test]
    fn unusable_encoders_are_refused() {
        let refused = |change: fn(&mut EncoderConfig)| {
            let mut config = config(Length::default());
            change(&mut config);
            WheelEncoders::new(config, WheelTicks::default()).err()
        };
        assert_eq!(refused(|_| {}), None);
        assert_eq!(
            refused(|config| config.ticks_per_turn = 0),
            Some(NavError::Invalid {
                what: "ticks per turn: none"
            })
        );
        assert!(refused(|config| config.slip = Length::new::<meter>(-0.1)).is_some());
        assert!(refused(|config| config.slip *= f64::NAN).is_some());
        assert!(refused(|config| config.turn *= f64::NAN).is_some());
        assert!(refused(|config| config.sideways *= 0.0).is_some());
    }
}
