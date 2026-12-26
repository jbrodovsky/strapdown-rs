//! An IMU that is noisier than it is said to be, and what must not be taken for one.

use core::f64::consts::TAU;
use std::string::ToString;
use std::vec::Vec;

use nalgebra::Vector3;
use rand_chacha::ChaCha12Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

use super::{
    Aligner, Alignment, AlignmentConfig, Missing, RedundantAlignment, SpareImuSample, Vehicle, config, event, ins,
    reasons,
};
use crate::{ExcessNoise, ImuId, ImuIncrement, NavError, SensorSample, Vec3};

const SAMPLE: f64 = 0.01;

/// What an IMU measures besides the truth: specific force and rate of turn in SI units, after so many seconds.
type Added = fn(f64) -> (Vector3<f64>, Vector3<f64>);

const NOTHING: Added = |_| (Vector3::zeros(), Vector3::zeros());

/// An IMU, and what it gets wrong.
struct NoisyImu {
    random: ChaCha12Rng,
    /// How many times the noise that [`ins`] states each axis has.
    noise: [f64; 3],
    added: Added,
}

impl NoisyImu {
    fn new(seed: u64, noise: f64) -> Self {
        Self {
            random: ChaCha12Rng::seed_from_u64(seed),
            noise: [noise; 3],
            added: NOTHING,
        }
    }

    /// A number with a deviation of 1: the sum of twelve that are spread evenly.
    fn number(&mut self) -> f64 {
        let uniform = |_| f64::from(self.random.next_u32()) / f64::from(u32::MAX) - 0.5;
        (0..12).map(uniform).sum()
    }

    fn noise(&mut self, density: f64) -> Vector3<f64> {
        let deviation = density * SAMPLE.sqrt();
        Vector3::from(self.noise.map(|times| times * deviation * self.number()))
    }

    fn measure(&mut self, vehicle: &Vehicle) -> ImuIncrement {
        let truth = vehicle.increment();
        let (force, rate) = (self.added)(vehicle.time.as_seconds());
        let noise = ins().noise;
        ImuIncrement {
            angle: truth.angle + Vec3::from_si(rate * SAMPLE + self.noise(noise.gyro.si())),
            velocity: truth.velocity + Vec3::from_si(force * SAMPLE + self.noise(noise.accel.si())),
            interval: truth.interval,
        }
    }
}

fn allowing(most_noise: f64) -> AlignmentConfig {
    AlignmentConfig { most_noise, ..config() }
}

/// Lets the vehicle go on for `seconds`, with an IMU for each of `imus`.
fn go_on(vehicle: &mut Vehicle, alignment: &mut impl Aligner, imus: &mut [NoisyImu], seconds: u32) {
    for sample in 1..=seconds.checked_mul(100).unwrap() {
        vehicle.go_on();
        let now = vehicle.time;
        let mut handle = |sample| alignment.handle(&event(now, sample)).unwrap();
        for (number, imu) in (0..).map(ImuId).zip(&mut *imus) {
            let increment = imu.measure(vehicle);
            handle(match number {
                ImuId::FIRST => SensorSample::Imu(increment),
                imu => SensorSample::SpareImu(SpareImuSample { imu, increment }),
            });
        }
        if sample % 100 == 0 {
            handle(SensorSample::Gnss(vehicle.fix()));
            handle(SensorSample::Baro(vehicle.baro()));
            handle(SensorSample::Mag(vehicle.mag()));
        }
    }
}

/// An alignment that has listened to `imu` for 15 s, and the vehicle.
fn after(mut imu: NoisyImu, config: AlignmentConfig) -> (Alignment, Vehicle) {
    let (mut vehicle, mut alignment) = (Vehicle::leaning(), Alignment::new(ins(), config).unwrap());
    go_on(&mut vehicle, &mut alignment, core::slice::from_mut(&mut imu), 15);
    (alignment, vehicle)
}

fn assert_about(found: f64, expected: f64) {
    assert!((found / expected - 1.0).abs() < 0.2, "{found} is not about {expected}");
}

#[test]
fn an_imu_that_is_noisier_than_stated_aligns_if_that_is_allowed() {
    for seed in 0..20 {
        let (alignment, vehicle) = after(NoisyImu::new(seed, 4.0), allowing(5.0));
        let start = alignment.start(vehicle.time).unwrap();
        let excess = alignment.excess_noise().unwrap();
        for found in [excess.accel, excess.gyro] {
            assert!((found / 4.0 - 1.0).abs() < 0.12, "{excess:?}");
        }
        let (told, stated) = (alignment.noise(), ins().noise);
        assert_eq!(told.accel, stated.accel * excess.accel);
        assert_eq!(told.gyro, stated.gyro * excess.gyro);
        assert_eq!(told.gyro_bias, stated.gyro_bias);
        // The start is as uncertain as such an IMU makes it.
        assert!(start.sigmas.gyro_bias.value > 3.0 * stated.gyro.si() / 11.0_f64.sqrt());
        let wrong = (start.biases.gyro - vehicle.gyro_bias).norm();
        assert!(wrong < start.sigmas.gyro_bias * 4.0, "{wrong:?}");
    }
}

#[test]
fn nobody_allows_more_noise_unless_told_to() {
    assert_eq!(config().most_noise, 1.0);
    let (alignment, vehicle) = after(NoisyImu::new(1, 4.0), config());
    let reasons = reasons(&alignment, &vehicle);
    let [Missing::TooNoisy(excess)] = reasons[..] else {
        panic!("{reasons:?}");
    };
    assert_about(excess.gyro, 4.0);
    assert_eq!(alignment.excess_noise(), None);
    assert_eq!(alignment.noise(), ins().noise);
}

#[test]
fn an_imu_that_is_noisier_than_allowed_is_refused() {
    for seed in 0..20 {
        let (alignment, vehicle) = after(NoisyImu::new(seed, 7.0), allowing(5.0));
        let reasons = reasons(&alignment, &vehicle);
        assert!(matches!(reasons[..], [Missing::TooNoisy(_)]), "{reasons:?}");
    }
}

/// The usual limits of a movement have room for some more noise than stated, and that mustn't hide it.
#[test]
fn an_imu_that_is_noisier_than_allowed_is_refused_although_it_would_pass_for_standing() {
    let passes = |seed: &u64| after(NoisyImu::new(*seed, 1.3), config()).0.standstill.is_still();
    assert!((0..20).filter(passes).count() > 10);
    for seed in 0..20 {
        let (alignment, vehicle) = after(NoisyImu::new(seed, 1.3), allowing(1.1));
        let reasons = reasons(&alignment, &vehicle);
        let [Missing::TooNoisy(excess)] = reasons[..] else {
            panic!("{reasons:?}");
        };
        assert!(excess.largest() > 1.1, "{excess:?}");
        assert_eq!(alignment.excess_noise(), None);
    }
}

#[test]
fn an_imu_with_one_broken_axis_is_refused() {
    for axis in 0..3 {
        let mut imu = NoisyImu::new(3, 1.0);
        imu.noise[axis] = 30.0;
        let (alignment, vehicle) = after(imu, allowing(5.0));
        let reasons = reasons(&alignment, &vehicle);
        assert!(matches!(reasons[..], [Missing::TooNoisy(_)]), "{reasons:?}");
    }
}

/// Of a good IMU, nothing changes, so that a filter gets the noise that was stated.
#[test]
fn an_imu_that_is_as_good_as_stated_starts_as_if_nothing_else_was_allowed() {
    for noise in [0.0, 0.5, 1.0] {
        let (strict, vehicle) = after(NoisyImu::new(5, noise), config());
        let (alignment, _) = after(NoisyImu::new(5, noise), allowing(5.0));
        assert_eq!(alignment.excess_noise(), None);
        assert_eq!(alignment.noise(), ins().noise);
        assert_eq!(alignment.start(vehicle.time), strict.start(vehicle.time));
    }
}

/// Of a vehicle that moves, the noise is no more than before, and a noisy IMU doesn't hide it either.
#[test]
fn a_vehicle_that_moves_is_refused_however_noisy_the_imu_may_be() {
    let swaying: Added = |time| {
        (
            Vector3::y() * 0.5 * (TAU * 0.5 * time).sin(),
            Vector3::x() * 0.1 * (TAU * 0.5 * time).cos(),
        )
    };
    let shaken_by_hand: Added = |time| (Vector3::new(1.0, 0.5, 1.0) * (TAU * 2.0 * time).sin(), Vector3::zeros());
    let turning: Added = |_| (Vector3::zeros(), Vector3::z() * 0.05);
    let accelerating: Added = |_| (Vector3::x() * 3.0, Vector3::zeros());
    for added in [swaying, shaken_by_hand, turning, accelerating] {
        for (seed, noise) in [(1, 0.0), (2, 1.0), (3, 4.0)] {
            let imu = NoisyImu {
                added,
                ..NoisyImu::new(seed, noise)
            };
            let (alignment, vehicle) = after(imu, allowing(5.0));
            let reasons = reasons(&alignment, &vehicle);
            assert!(matches!(reasons[..], [Missing::Moving(_)]), "{reasons:?}");
        }
    }
}

/// A loose contact, or somebody who bumps into the vehicle now and then.
#[test]
fn spikes_are_no_noise() {
    let spikes: Added = |time| {
        let is_one = (time * 100.0).round() % 50.0 == 0.0;
        let height = if is_one { 10.0 } else { 0.0 };
        (Vector3::x() * height, Vector3::zeros())
    };
    let imu = NoisyImu {
        added: spikes,
        ..NoisyImu::new(1, 1.0)
    };
    let (alignment, vehicle) = after(imu, allowing(5.0));
    let reasons = reasons(&alignment, &vehicle);
    assert!(matches!(reasons[..], [Missing::Moving(_)]), "{reasons:?}");
}

#[test]
fn a_vehicle_with_a_noisy_imu_that_sets_off_is_found_and_the_noise_is_forgotten() {
    let mut imu = [NoisyImu::new(1, 4.0)];
    let (mut vehicle, mut alignment) = (Vehicle::leaning(), Alignment::new(ins(), allowing(5.0)).unwrap());
    go_on(&mut vehicle, &mut alignment, &mut imu, 15);
    assert!(alignment.start(vehicle.time).is_ok());
    imu[0].added = |_| (Vector3::x() * 2.0, Vector3::zeros());
    go_on(&mut vehicle, &mut alignment, &mut imu, 1);
    assert!(alignment.start(vehicle.time).is_err());
    imu[0].added = NOTHING;
    go_on(&mut vehicle, &mut alignment, &mut imu, 15);
    assert!(alignment.start(vehicle.time).is_ok());
    assert!(alignment.excess_noise().is_some());
    alignment.start_over();
    assert_eq!(alignment.excess_noise(), None);
    assert_eq!(alignment.noise(), ins().noise);
}

#[test]
fn each_of_several_imus_has_a_noise_of_its_own() {
    let one = Alignment::new(ins(), allowing(5.0)).unwrap();
    let mut alignment = RedundantAlignment::new(one.clone(), [(); 2].map(|()| one.clone()));
    let mut imus = [(1, 1.0), (2, 4.0), (3, 2.5)].map(|(seed, noise)| NoisyImu::new(seed, noise));
    let mut vehicle = Vehicle::leaning();
    go_on(&mut vehicle, &mut alignment, &mut imus, 15);
    assert!(alignment.start(vehicle.time).is_ok());
    let (noisiest, excess) = alignment.excess_noise().unwrap();
    assert_eq!(noisiest, ImuId(1));
    assert_about(excess.gyro, 4.0);
    let told: Vec<f64> = [0, 1, 2]
        .map(|imu| alignment.noise_of(ImuId(imu)).unwrap().gyro.si() / ins().noise.gyro.si())
        .to_vec();
    assert_eq!(told[0], 1.0);
    assert_about(told[1], 4.0);
    assert_about(told[2], 2.5);
    assert_eq!(alignment.noise_of(ImuId(3)), None);
}

#[test]
fn a_limit_that_cannot_be_is_refused_by_name() {
    let what = "most noise";
    for (limit, error) in [
        (f64::NAN, NavError::NonFinite { what }),
        (0.9, NavError::Invalid { what }),
    ] {
        assert_eq!(Alignment::new(ins(), allowing(limit)).unwrap_err(), error);
    }
}

#[test]
fn it_prints_how_much_noise_there_is() {
    let excess = ExcessNoise { accel: 1.0, gyro: 7.96 };
    assert_eq!(
        Missing::TooNoisy(excess).to_string(),
        "the IMU is too noisy: the noise of its gyroscope is 8.0 times and that of its accelerometer 1.0 times the \
         stated one"
    );
}
