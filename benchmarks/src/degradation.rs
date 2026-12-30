//! Makes the sensors of a log worse, in the same way for every contender.

use std::collections::VecDeque;
use std::iter;

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::Vector3;
use strapdown::uom::si::{acceleration, angular_velocity};
use strapdown::{ImuIncrement, Micros, SensorEvent, SensorSample, Vec3};
use strapdown_physics::ImuGrade;

/// The seed of the errors that a noisy IMU gets.
const SEED: u64 = 1;
/// How many times the noise of a typical consumer IMU a noisy one gets, on top of its own.
const NOISE_FACTOR: f64 = 10.0;
/// How many times the constant bias of a typical consumer IMU a noisy one gets.
const BIAS_FACTOR: f64 = 3.0;

/// What is wrong with the sensors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Degradation {
    /// There is no magnetometer.
    pub without_mag: bool,
    /// The IMU has errors on top of its own: ten times the noise of a [typical consumer IMU](ImuGrade::Consumer), and a
    /// constant bias with three times the standard deviation of its bias. The filters aren't told.
    pub noisy_imu: bool,
    /// How long each fix is on its way. Its time is still that at which it was measured, and the filters are told how
    /// late the fixes come.
    pub gnss_delay: Micros,
}

impl Degradation {
    /// Nothing is wrong.
    pub const NONE: Self = Self {
        without_mag: false,
        noisy_imu: false,
        gnss_delay: Micros(0),
    };
}

/// The sensors of one run with a [`Degradation`].
pub(crate) struct Degraded {
    degradation: Degradation,
    noise: Option<ImuNoise>,
    /// The fixes that are on their way, the oldest first.
    on_their_way: VecDeque<SensorEvent>,
}

impl Degraded {
    pub(crate) fn new(degradation: Degradation) -> Self {
        Self {
            degradation,
            noise: degradation.noisy_imu.then(ImuNoise::new),
            on_their_way: VecDeque::new(),
        }
    }

    /// What a contender gets up to the time at which `event` is available, in this order. A fix that arrives together with
    /// another event comes after it.
    pub(crate) fn pass(&mut self, event: &SensorEvent) -> Vec<SensorEvent> {
        let now = event.available_at;
        let mut events = self.arrived(|due| due < now);
        events.extend(self.degrade(*event));
        events.extend(self.arrived(|due| due <= now));
        events
    }

    /// The `event` with the errors of its sensor, or `None` if there is no such sensor or the event is on its way for longer.
    fn degrade(&mut self, mut event: SensorEvent) -> Option<SensorEvent> {
        match &mut event.sample {
            SensorSample::Mag(_) if self.degradation.without_mag => return None,
            SensorSample::Gnss(_) if self.degradation.gnss_delay > Micros(0) => {
                event.available_at.0 += self.degradation.gnss_delay.0;
                self.on_their_way.push_back(event);
                return None;
            }
            SensorSample::Imu(increment) => {
                if let Some(noise) = &mut self.noise {
                    noise.add(increment);
                }
            }
            _ => {}
        }
        Some(event)
    }

    /// Takes out the fixes that were on their way and are due by now, as `is_due` tells from the time at which they arrive.
    fn arrived(&mut self, is_due: impl Fn(Micros) -> bool) -> Vec<SensorEvent> {
        iter::from_fn(|| self.on_their_way.pop_front_if(|fix| is_due(fix.available_at))).collect()
    }
}

/// The errors that are added to an IMU, in rad and m/s.
struct ImuNoise {
    random: ChaCha12Rng,
    /// Per square root of a second.
    gyro_noise: f64,
    accel_noise: f64,
    /// Per second.
    gyro_bias: Vector3<f64>,
    accel_bias: Vector3<f64>,
}

impl ImuNoise {
    fn new() -> Self {
        let errors = ImuGrade::Consumer.errors();
        let mut random = ChaCha12Rng::seed_from_u64(SEED);
        let gyro_bias = errors.gyro_turn_on.get::<angular_velocity::radian_per_second>();
        let accel_bias = errors.accel_turn_on.get::<acceleration::meter_per_second_squared>();
        Self {
            gyro_bias: normals(&mut random) * gyro_bias * BIAS_FACTOR,
            accel_bias: normals(&mut random) * accel_bias * BIAS_FACTOR,
            gyro_noise: errors.gyro_noise.si() * NOISE_FACTOR,
            accel_noise: errors.accel_noise.si() * NOISE_FACTOR,
            random,
        }
    }

    fn add(&mut self, increment: &mut ImuIncrement) {
        let seconds = increment.interval.as_seconds();
        let mut error =
            |bias: &Vector3<f64>, noise: f64| bias * seconds + normals(&mut self.random) * noise * seconds.sqrt();
        let (angle, velocity) = (
            error(&self.gyro_bias, self.gyro_noise),
            error(&self.accel_bias, self.accel_noise),
        );
        increment.angle = Vec3::from_si(increment.angle.si() + angle);
        increment.velocity = Vec3::from_si(increment.velocity.si() + velocity);
    }
}

fn normals(random: &mut ChaCha12Rng) -> Vector3<f64> {
    Vector3::from_fn(|_, _| StandardNormal.sample(random))
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::{Angle, Length, MagneticFluxDensity};
    use strapdown::uom::si::length;
    use strapdown::{Covariance, FixVelocity, Geodetic, GnssFix, LatitudeLongitude, MagSample};

    use super::*;

    const STEP: Micros = Micros(10_000);

    fn event(time: u64, sample: SensorSample) -> SensorEvent {
        SensorEvent {
            measured_at: Micros(time),
            available_at: Micros(time),
            sample,
        }
    }

    fn still(time: u64) -> SensorEvent {
        let sample = SensorSample::Imu(ImuIncrement {
            angle: Vec3::zeros(),
            velocity: Vec3::zeros(),
            interval: STEP,
        });
        event(time, sample)
    }

    fn fix(time: u64) -> SensorEvent {
        let place = LatitudeLongitude {
            latitude: Angle::default(),
            longitude: Angle::default(),
        };
        let sample = SensorSample::Gnss(GnssFix {
            position: Geodetic::new(place, Length::default()).unwrap().to_ecef(),
            has_height: true,
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
            velocity: FixVelocity::None,
        });
        event(time, sample)
    }

    #[test]
    fn nothing_changes_without_a_degradation() {
        let mut degraded = Degraded::new(Degradation::default());
        for event in [still(10_000), fix(10_000), still(20_000)] {
            assert_eq!(degraded.pass(&event), [event]);
        }
    }

    #[test]
    fn a_late_fix_comes_after_the_imu_data_of_its_delay_with_the_time_of_its_measurement() {
        let mut degraded = Degraded::new(Degradation {
            gnss_delay: Micros(20_000),
            ..Degradation::default()
        });
        assert_eq!(degraded.pass(&fix(10_000)), []);
        assert_eq!(degraded.pass(&still(20_000)), [still(20_000)]);
        let late = SensorEvent {
            available_at: Micros(30_000),
            ..fix(10_000)
        };
        assert_eq!(degraded.pass(&still(30_000)), [still(30_000), late]);
        assert_eq!(degraded.pass(&still(40_000)), [still(40_000)]);
    }

    /// Other data can be late, too, and the next fix can come before any other data do.
    #[test]
    fn a_late_fix_arrives_on_time_whatever_the_next_event_is() {
        let late = |time| SensorEvent {
            available_at: Micros(time + 20_000),
            ..fix(time)
        };
        let with_first_fix = || {
            let mut degraded = Degraded::new(Degradation {
                gnss_delay: Micros(20_000),
                ..Degradation::default()
            });
            assert_eq!(degraded.pass(&fix(0)), []);
            degraded
        };
        let measured_before = SensorEvent {
            available_at: Micros(20_000),
            ..still(15_000)
        };
        assert_eq!(with_first_fix().pass(&measured_before), [measured_before, late(0)]);
        assert_eq!(with_first_fix().pass(&fix(20_000)), [late(0)]);
        assert_eq!(with_first_fix().pass(&still(25_000)), [late(0), still(25_000)]);
    }

    #[test]
    fn a_magnetometer_is_left_out() {
        let mut degraded = Degraded::new(Degradation {
            without_mag: true,
            ..Degradation::default()
        });
        let field = SensorSample::Mag(MagSample {
            field: Vec3::zeros(),
            sigma: MagneticFluxDensity::default(),
        });
        assert_eq!(degraded.pass(&event(10_000, field)), []);
    }

    #[test]
    fn a_noisy_imu_has_the_noise_and_the_bias_that_the_factors_say() {
        let mut degraded = Degraded::new(Degradation {
            noisy_imu: true,
            ..Degradation::default()
        });
        let (mut sum, mut squares) = (Vector3::zeros(), Vector3::zeros());
        const SAMPLES: u64 = 20_000;
        for number in 1..=SAMPLES {
            let events = degraded.pass(&still(number * STEP.0));
            let SensorSample::Imu(increment) = events[0].sample else {
                panic!("not an IMU sample");
            };
            sum += increment.angle.si();
            squares += increment.angle.si().map(|angle| angle * angle);
        }
        let errors = ImuGrade::Consumer.errors();
        let noise = errors.gyro_noise.si() * 10.0 * 0.1;
        let mean = sum / SAMPLES as f64;
        let deviation = (squares / SAMPLES as f64 - mean.component_mul(&mean)).map(f64::sqrt);
        assert!(
            deviation.iter().all(|axis| (axis / noise - 1.0).abs() < 0.02),
            "{deviation}"
        );
        let bias = mean / STEP.as_seconds();
        assert!(
            bias.norm() > 1e-3 && bias.norm() < 5.0 * 3.0 * errors.gyro_turn_on.value,
            "{bias}"
        );
    }
}
