//! The GNSS receiver, which measures the position and the velocity of its antenna.

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix3, Vector3};
use strapdown::uom::si::f64::{Length, Time, Velocity};
use strapdown::{
    Body, Covariance, Ecef, FixVelocity, Geodetic, GnssFix, LinearVelocity, Micros, NavError, Position, PositionFix,
    SensorEvent, SensorSample, SourceId, Vec3, VelocityFix, earth_rate,
};

use super::sky::{GnssSky, GnssSystems, Sky, SkyErrors};
use super::suite::{Scheduled, Sensor};
use super::{FIRST_RECEIVER, ReceiverStreams, Truth, check_interval, check_magnitudes, gauss_markov_step, normals};
use crate::{BodyState, Seed};

/// The errors of a simulated GNSS receiver, and when and where it measures.
///
/// There are two ways to say how large its errors are, which add up if both are used:
///
/// - as numbers along north, east and down: [`position_ned`](Self::position_ned), [`velocity_ned`](Self::velocity_ned) and
///   [`lasting`](Self::lasting). They are the same everywhere and at all times.
/// - as errors of the ranges to the satellites, with a [`sky`](Self::sky). **This is the more realistic one.**
///
/// Each fix states the covariance of all of its error, as far as the receiver knows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnssErrors {
    /// The standard deviations of the position noise along north, east and down. It is new in every fix.
    pub position_ned: [Length; 3],
    /// The standard deviations of the velocity noise along north, east and down. It is new in every fix.
    pub velocity_ned: [Velocity; 3],
    /// The errors that last from one fix to the next, which every real receiver has. `None` makes a filter look better
    /// than it is, because it can average the noise away.
    pub lasting: Option<GnssLastingErrors>,
    /// The satellites, and the errors of the ranges to them. `None` is a receiver whose errors don't depend on them.
    pub sky: Option<GnssSky>,
    /// The times without a fix.
    pub gaps: Option<GnssGaps>,
    /// The time from one fix to the next.
    pub interval: Micros,
    /// The time of the first fix.
    pub first_at: Micros,
    /// From the point the navigation state describes to the antenna, along the body axes: forward, right and
    /// down.
    pub lever_arm: Vec3<Body, Position>,
}

/// The errors of a GNSS receiver that last, as from the ionosphere and from reflected signals.
///
/// Each axis has a first-order Gauss-Markov process of its own. After its time constant, all but 1/e of an error is
/// forgotten, and new error has taken its place. How often the receiver measures changes nothing about that.
///
/// A filter that takes the errors of the fixes for independent, as [`Ins`](strapdown::Ins) does, becomes too sure of
/// itself with these. An [`InsConfig`](strapdown::InsConfig::lasting_gnss_error) can say how large they are.
///
/// # Examples
///
/// A phone under an open sky, with 3.5 m along each horizontal axis that change over some 100 s:
///
/// ```
/// use strapdown::uom::si::f64::{Length, Time, Velocity};
/// use strapdown::uom::si::{length, time};
/// use strapdown_physics::{GnssErrors, GnssLastingErrors};
///
/// let errors = GnssErrors {
///     lasting: Some(GnssLastingErrors {
///         position_ned: [3.5, 3.5, 5.25].map(Length::new::<length::meter>),
///         position_time_constant: Time::new::<time::second>(100.0),
///         velocity_ned: [Velocity::default(); 3],
///         velocity_time_constant: Time::new::<time::second>(10.0),
///     }),
///     ..GnssErrors::zed_f9p_rtk()
/// };
/// assert_eq!(errors.gaps, None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GnssLastingErrors {
    /// The standard deviations of the position along north, east and down.
    pub position_ned: [Length; 3],
    /// How long an error of the position lasts.
    pub position_time_constant: Time,
    /// The standard deviations of the velocity along north, east and down.
    pub velocity_ned: [Velocity; 3],
    /// How long an error of the velocity lasts.
    pub velocity_time_constant: Time,
}

impl GnssLastingErrors {
    /// Checks that the numbers can be used.
    pub(super) fn check(&self) -> Result<(), NavError> {
        check_magnitudes(
            "gnss lasting position error",
            &self.position_ned.map(|deviation| deviation.value),
        )?;
        check_magnitudes(
            "gnss lasting velocity error",
            &self.velocity_ned.map(|deviation| deviation.value),
        )?;
        let what = "gnss time constants";
        let times = [self.position_time_constant.value, self.velocity_time_constant.value];
        check_magnitudes(what, &times)?;
        if times.contains(&0.0) {
            return Err(NavError::Invalid { what });
        }
        Ok(())
    }
}

/// Times without a fix that come again and again, such as under bridges.
///
/// The fixes outside of them are the same as without gaps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GnssGaps {
    /// When the first one begins.
    pub first_at: Micros,
    /// How long each one takes, which must be more than zero and less than `every`. A fix at its end is there again.
    pub lasts: Micros,
    /// The time from the beginning of one to that of the next.
    pub every: Micros,
}

impl GnssGaps {
    /// Checks that the gaps take time, and that there is time between them.
    fn check(&self) -> Result<(), NavError> {
        check_interval("gnss gaps: how long each lasts", self.lasts)?;
        if self.lasts >= self.every {
            return Err(NavError::Invalid {
                what: "gnss gaps: each has to end before the next begins",
            });
        }
        Ok(())
    }

    /// Whether `time` is in one of them.
    fn contain(&self, time: Micros) -> bool {
        time.since(self.first_at)
            .and_then(|since| since.0.checked_rem(self.every.0))
            .is_some_and(|since_the_last_began| since_the_last_began < self.lasts.0)
    }
}

impl GnssErrors {
    /// The receiver of a small drone, without corrections from the ground: GPS and Galileo under an [open sky](GnssSky::open), 5 times a second,
    /// with its antenna at the point that is navigated.
    pub fn single_frequency() -> Self {
        Self {
            position_ned: [Length::default(); 3],
            velocity_ned: [Velocity::default(); 3],
            lasting: None,
            sky: Some(GnssSky::open(GnssSystems::GpsAndGalileo)),
            gaps: None,
            interval: Micros(200_000),
            first_at: Micros(200_000),
            lever_arm: Vec3::zeros(),
        }
    }

    /// Checks that the interval is not zero and that the numbers can be used.
    fn check(&self) -> Result<(), NavError> {
        check_interval("gnss interval", self.interval)?;
        if !self.lever_arm.si().iter().all(|component| component.is_finite()) {
            return Err(NavError::NonFinite { what: "gnss lever arm" });
        }
        check_magnitudes("gnss position noise", &self.position_deviations())?;
        check_magnitudes("gnss velocity noise", &self.velocity_deviations())?;
        self.lasting.map_or(Ok(()), |lasting| lasting.check())?;
        self.sky.map_or(Ok(()), |sky| sky.check())?;
        self.gaps.map_or(Ok(()), |gaps| gaps.check())
    }

    /// The standard deviations of the position noise, in metres.
    fn position_deviations(&self) -> [f64; 3] {
        self.position_ned.map(|deviation| deviation.value)
    }

    /// The standard deviations of the velocity noise, in m/s.
    fn velocity_deviations(&self) -> [f64; 3] {
        self.velocity_ned.map(|deviation| deviation.value)
    }
}

/// The lasting errors of a receiver as they change.
///
/// It draws from a stream of its own, so the noise is the same with it and without.
#[derive(Clone, Debug)]
pub(super) struct Lasting {
    /// The standard deviations, in metres and in m/s.
    deviations: [Vector3<f64>; 2],
    /// The time constants, in seconds.
    time_constants: [f64; 2],
    rng: ChaCha12Rng,
    /// The errors of the position and of the velocity along north, east and down, in standard deviations.
    now: [Vector3<f64>; 2],
    /// The time at which they were this.
    at: Micros,
}

impl Lasting {
    /// Errors that can be used, drawn from `rng`.
    pub(super) fn new(errors: GnssLastingErrors, mut rng: ChaCha12Rng) -> Self {
        Self {
            deviations: [
                errors.position_ned.map(|deviation| deviation.value).into(),
                errors.velocity_ned.map(|deviation| deviation.value).into(),
            ],
            time_constants: [errors.position_time_constant.value, errors.velocity_time_constant.value],
            now: [normals(&mut rng), normals(&mut rng)],
            rng,
            at: Micros(0),
        }
    }

    /// The standard deviations of the position, in metres, and of the velocity, in m/s.
    pub(super) const fn deviations(&self) -> [Vector3<f64>; 2] {
        self.deviations
    }

    /// The errors of the position, in metres, and of the velocity, in m/s, at `time`.
    pub(super) fn step_to(&mut self, time: Micros) -> [Vector3<f64>; 2] {
        let elapsed = time.since(self.at).unwrap_or_default().as_seconds();
        for (now, time_constant) in self.now.iter_mut().zip(self.time_constants) {
            let (kept, renewed) = gauss_markov_step(elapsed, time_constant);
            *now = *now * kept + normals::<3>(&mut self.rng) * libm::sqrt(renewed);
        }
        self.at = time;
        let [position, velocity] = self.now;
        let [position_deviations, velocity_deviations] = self.deviations;
        [
            position.component_mul(&position_deviations),
            velocity.component_mul(&velocity_deviations),
        ]
    }
}

/// The GNSS receiver as it runs.
#[derive(Clone, Debug)]
pub(super) struct Receiver {
    errors: GnssErrors,
    rng: ChaCha12Rng,
    lasting: Option<Lasting>,
    sky: Option<Sky>,
}

impl Receiver {
    /// A receiver that has just been turned on, if its errors can be used. Each of its fixes is available `delay`
    /// after it was measured.
    pub(super) fn scheduled(errors: GnssErrors, delay: Micros, seed: Seed) -> Result<Scheduled<Self>, NavError> {
        Self::with_streams(errors, delay, seed, FIRST_RECEIVER)
    }

    /// As [`scheduled`](Self::scheduled), for a receiver whose errors come from these `streams`.
    pub(super) fn with_streams(
        errors: GnssErrors,
        delay: Micros,
        seed: Seed,
        streams: ReceiverStreams,
    ) -> Result<Scheduled<Self>, NavError> {
        errors.check()?;
        Ok(Scheduled {
            sensor: Self {
                errors,
                rng: seed.generator(streams.noise),
                lasting: errors
                    .lasting
                    .map(|lasting| Lasting::new(lasting, seed.generator(streams.lasting))),
                sky: errors.sky.map(|sky| Sky::new(sky, seed.generator(streams.sky))),
            },
            next: Some(errors.first_at),
            interval: errors.interval,
            delay,
        })
    }

    /// The fix at `time` of a receiver on a body in this state, or `None` in a gap and with too few satellites.
    pub(super) fn fix(&mut self, time: Micros, body: &BodyState) -> Option<GnssFix> {
        let lever_arm = self.errors.lever_arm;
        // The antenna also moves as the body turns relative to the Earth.
        let turn_rate = body.rate - body.attitude.inverse() * earth_rate();
        let position = body.position + body.attitude * lever_arm;
        let velocity = body.velocity + body.attitude * turn_rate.cross(lever_arm);
        // A fix in a gap is made and thrown away, so that those after it are the same as without the gap.
        let fix = self.fix_at(time, position, velocity);
        let in_a_gap = self.errors.gaps.is_some_and(|gaps| gaps.contain(time));
        fix.filter(|_| !in_a_gap)
    }

    /// The standard deviations of a fix's error along north, east and down without that of the sky, in metres and in m/s.
    fn stated_deviations(&self) -> [[f64; 3]; 2] {
        let noise = [self.errors.position_deviations(), self.errors.velocity_deviations()];
        let Some(lasting) = &self.lasting else {
            return noise;
        };
        let [position, velocity] = noise.map(Vector3::from);
        let [lasting_position, lasting_velocity] = lasting.deviations;
        [
            position.zip_map(&lasting_position, libm::hypot).into(),
            velocity.zip_map(&lasting_velocity, libm::hypot).into(),
        ]
    }

    /// A fix at `time` of an antenna whose true position and velocity are `position` and `velocity`, with
    /// errors along north, east and down there.
    ///
    /// A position within 50 km of the Earth's centre, or not finite, has no north, east and down.
    /// The fix is then NaN, which an estimator refuses. There is none if the sky doesn't allow one.
    fn fix_at(
        &mut self,
        time: Micros,
        position: Vec3<Ecef, Position>,
        velocity: Vec3<Ecef, LinearVelocity>,
    ) -> Option<GnssFix> {
        let ned_to_ecef = Geodetic::from_ecef(&position).map_or_else(
            |_| Matrix3::repeat(f64::NAN),
            |place| place.ned_to_ecef().raw().to_rotation_matrix().into_inner(),
        );
        let [lasting_position, lasting_velocity] = self
            .lasting
            .as_mut()
            .map_or_else(|| [Vector3::zeros(); 2], |lasting| lasting.step_to(time));
        let (position_noise, velocity_noise) = (self.errors.position_deviations(), self.errors.velocity_deviations());
        let mut error = |noise: [f64; 3], lasting: Vector3<f64>| {
            normals::<3>(&mut self.rng).component_mul(&Vector3::from(noise)) + lasting
        };
        let position_error = error(position_noise, lasting_position);
        let velocity_error = error(velocity_noise, lasting_velocity);
        let sky = match &mut self.sky {
            // Without a sky, or without a north, the receiver gets a fix from no satellites.
            Some(sky) if ned_to_ecef.iter().all(|number| number.is_finite()) => {
                sky.errors(time, position.si(), &ned_to_ecef)?
            }
            _ => SkyErrors::none(),
        };
        let [position_covariance, velocity_covariance] = self.stated_deviations().map(|deviations| {
            Matrix3::from_diagonal(&Vector3::from(deviations).map(|deviation| deviation * deviation))
        });
        Some(GnssFix {
            position: position + Vec3::from_si(ned_to_ecef * (position_error + sky.position)),
            position_covariance: Covariance::from_si(position_covariance + sky.position_covariance),
            has_height: true,
            velocity: FixVelocity::Full {
                velocity: velocity + Vec3::from_si(ned_to_ecef * (velocity_error + sky.velocity)),
                covariance: Covariance::from_si(velocity_covariance + sky.velocity_covariance),
            },
        })
    }
}

impl Scheduled<Receiver> {
    /// What this receiver sends at `time` if it isn't the first one: a position and a velocity of `source`.
    pub(super) fn events_of(&mut self, source: SourceId, time: Micros, truth: &Truth) -> [Option<SensorEvent>; 2] {
        let lever_arm = self.sensor.errors.lever_arm;
        let Some(event) = self.event(time, truth) else {
            return [None; 2];
        };
        let samples = match event.sample {
            SensorSample::Gnss(fix) => split(&fix, source, lever_arm),
            _ => [None; 2],
        };
        samples.map(|sample| {
            Some(SensorEvent {
                sample: sample?,
                ..event
            })
        })
    }
}

/// `fix` as the position and the velocity of a `source`, for a receiver whose antenna is at `lever_arm`.
fn split(fix: &GnssFix, source: SourceId, lever_arm: Vec3<Body, Position>) -> [Option<SensorSample>; 2] {
    let position = PositionFix {
        source,
        position: fix.position,
        covariance: fix.position_covariance,
        lever_arm,
        is_reference: true,
    };
    let velocity = match fix.velocity {
        FixVelocity::Full { velocity, covariance } => {
            Geodetic::from_ecef(&fix.position).ok().map(|place| VelocityFix {
                source,
                velocity: place.ned_to_ecef().inverse() * velocity,
                covariance,
                lever_arm,
            })
        }
        _ => None,
    };
    [
        Some(SensorSample::Position(position)),
        velocity.map(SensorSample::Velocity),
    ]
}

impl Sensor for Receiver {
    fn measure(&mut self, time: Micros, truth: &Truth) -> Option<SensorSample> {
        self.fix(time, &truth.state).map(SensorSample::Gnss)
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use strapdown::nalgebra::Vector3;
    use strapdown::uom::si::f64::{Length, Time, Velocity};
    use strapdown::uom::si::time;
    use strapdown::{FixVelocity, Geodetic, Micros, NavError, Rot, Vec3};

    use super::{GnssErrors, GnssGaps, GnssLastingErrors, Receiver};
    use crate::{BodyState, Seed};

    const POSITION: [f64; 3] = [3.0, 4.0, 6.0];
    const VELOCITY: [f64; 3] = [0.3, 0.2, 0.1];

    fn seconds(count: f64) -> Time {
        Time::new::<time::second>(count)
    }

    fn only_noise(interval: Micros) -> GnssErrors {
        GnssErrors {
            position_ned: [0.5, 0.5, 1.0].map(Length::new::<strapdown::uom::si::length::meter>),
            interval,
            first_at: interval,
            ..GnssErrors::zed_f9p_rtk()
        }
    }

    fn only_lasting(interval: Micros) -> GnssErrors {
        GnssErrors {
            position_ned: [Length::default(); 3],
            velocity_ned: [Velocity::default(); 3],
            lasting: Some(lasting()),
            ..only_noise(interval)
        }
    }

    fn lasting() -> GnssLastingErrors {
        GnssLastingErrors {
            position_ned: POSITION.map(Length::new::<strapdown::uom::si::length::meter>),
            position_time_constant: seconds(100.0),
            velocity_ned: VELOCITY.map(Velocity::new::<strapdown::uom::si::velocity::meter_per_second>),
            velocity_time_constant: seconds(20.0),
        }
    }

    /// The errors of the position and of the velocity of `count` fixes along north, east and down, for a body at rest.
    /// `None` is a fix that didn't come.
    fn errors_of(errors: GnssErrors, count: u64, seed: u64) -> Vec<Option<[Vector3<f64>; 2]>> {
        let position = Vec3::earth_fixed::<strapdown::uom::si::length::meter>(6_378_137.0, 0.0, 0.0);
        let to_ecef = Geodetic::from_ecef(&position).unwrap().ned_to_ecef();
        let body = BodyState {
            position,
            velocity: Vec3::zeros(),
            attitude: to_ecef * Rot::level_north(),
            rate: Vec3::zeros(),
        };
        let mut receiver = Receiver::scheduled(errors, Micros(0), Seed::single(seed))
            .unwrap()
            .sensor;
        let error_at = |index: u64| {
            let time = Micros(
                index
                    .saturating_mul(errors.interval.0)
                    .saturating_add(errors.first_at.0),
            );
            let fix = receiver.fix(time, &body)?;
            let FixVelocity::Full { velocity, .. } = fix.velocity else {
                panic!("the receiver measures every component");
            };
            let from_ecef = to_ecef.inverse();
            Some([
                *(from_ecef * (fix.position - position)).si(),
                *(from_ecef * velocity).si(),
            ])
        };
        (0..count).map(error_at).collect()
    }

    /// The standard deviation of one kind of error along one axis, and the correlation of two that are `apart` fixes
    /// apart.
    fn statistics(errors: &[Option<[Vector3<f64>; 2]>], kind: usize, axis: usize, apart: usize) -> (f64, f64) {
        let along: Vec<f64> = errors.iter().map(|error| error.unwrap()[kind][axis]).collect();
        let variance = along.iter().map(|error| error * error).sum::<f64>() / along.len() as f64;
        let products = along.iter().zip(&along[apart..]).map(|(now, then)| now * then);
        let covariance = products.sum::<f64>() / along.len().saturating_sub(apart) as f64;
        (variance.sqrt(), covariance / variance)
    }

    /// v1 took a factor per fix, so a faster receiver had errors that lasted less long.
    #[test]
    fn a_lasting_error_lasts_as_long_whatever_the_interval() {
        // 1/e is left after 100 s for the position, and exp(-5) for the velocity, whose time constant is 20 s.
        for (interval, apart) in [(1_000_000, 100), (200_000, 500)] {
            // 2,000 time constants of the position, so its deviation is good to about 2 % and its correlation to 0.03.
            let count = 200_000 * 1_000_000 / interval;
            let errors = errors_of(only_lasting(Micros(interval)), count, 3);
            for axis in 0..3 {
                let (position, position_left) = statistics(&errors, 0, axis, apart);
                let (velocity, velocity_left) = statistics(&errors, 1, axis, apart);
                assert!((position / POSITION[axis] - 1.0).abs() < 0.08, "{axis}: {position}");
                assert!((velocity / VELOCITY[axis] - 1.0).abs() < 0.04, "{axis}: {velocity}");
                assert!(
                    (position_left - (-1.0_f64).exp()).abs() < 0.1,
                    "{axis}: {position_left}"
                );
                assert!(
                    (velocity_left - (-5.0_f64).exp()).abs() < 0.05,
                    "{axis}: {velocity_left}"
                );
            }
        }
    }

    #[test]
    fn lasting_errors_come_on_top_of_the_same_noise() {
        let interval = Micros(1_000_000);
        let both = GnssErrors {
            lasting: Some(lasting()),
            ..only_noise(interval)
        };
        let [noise, lasting, both] =
            [only_noise(interval), only_lasting(interval), both].map(|errors| errors_of(errors, 50, 7));
        for ((noise, lasting), both) in noise.iter().zip(&lasting).zip(&both) {
            let [noise, lasting, both] = [noise, lasting, both].map(|errors| errors.unwrap());
            for kind in [0, 1] {
                assert!((noise[kind] + lasting[kind] - both[kind]).norm() < 1e-8);
            }
        }
    }

    #[test]
    fn a_fix_states_all_of_its_error() {
        let errors = GnssErrors {
            position_ned: [4.0, 3.0, 8.0].map(Length::new::<strapdown::uom::si::length::meter>),
            ..only_lasting(Micros(1_000_000))
        };
        let receiver = Receiver::scheduled(errors, Micros(0), Seed::single(1)).unwrap().sensor;
        let [position, velocity] = receiver.stated_deviations();
        for (stated, expected) in position.iter().zip([5.0, 5.0, 10.0]) {
            assert!((stated - expected).abs() < 1e-12);
        }
        assert_eq!(velocity, VELOCITY);
    }

    #[test]
    fn a_gap_takes_fixes_away_and_changes_no_other() {
        let without = GnssErrors {
            lasting: Some(lasting()),
            ..only_noise(Micros(1_000_000))
        };
        let gaps = GnssGaps {
            first_at: Micros(5_000_000),
            lasts: Micros(3_000_000),
            every: Micros(10_000_000),
        };
        let with = GnssErrors {
            gaps: Some(gaps),
            ..without
        };
        let (without, with) = (errors_of(without, 30, 2), errors_of(with, 30, 2));
        // The first fix is at 1 s.
        for ((second, before), now) in (1_u64..).zip(&without).zip(&with) {
            let in_a_gap = [5, 6, 7, 15, 16, 17, 25, 26, 27].contains(&second);
            assert_eq!(*now, if in_a_gap { None } else { *before }, "at {second} s");
        }
    }

    #[test]
    fn numbers_that_cannot_be_used_are_refused() {
        let refused = |lasting, gaps| {
            let errors = GnssErrors {
                lasting,
                gaps,
                ..only_noise(Micros(1_000_000))
            };
            Receiver::scheduled(errors, Micros(0), Seed::single(1)).unwrap_err()
        };
        let no_time = GnssLastingErrors {
            velocity_time_constant: Time::default(),
            ..lasting()
        };
        assert!(matches!(refused(Some(no_time), None), NavError::Invalid { .. }));
        let mut negative = lasting();
        negative.position_ned[1] = -negative.position_ned[1];
        assert!(matches!(refused(Some(negative), None), NavError::Invalid { .. }));
        let endless = GnssLastingErrors {
            position_time_constant: seconds(f64::INFINITY),
            ..lasting()
        };
        assert!(matches!(refused(Some(endless), None), NavError::NonFinite { .. }));
        let always = GnssGaps {
            first_at: Micros(0),
            lasts: Micros(10),
            every: Micros(10),
        };
        assert!(matches!(refused(None, Some(always)), NavError::Invalid { .. }));
        let never = GnssGaps {
            lasts: Micros(0),
            ..always
        };
        assert!(matches!(refused(None, Some(never)), NavError::Invalid { .. }));
    }
}
