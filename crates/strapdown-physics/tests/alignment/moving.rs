//! The start of a vehicle that moves.

use std::f64::consts::TAU;

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
use strapdown::{
    BiasSigmas, InsConfig, InsNoise, Micros, Missing, MovingAlignment, MovingAlignmentConfig, NavState15,
    RollPitchHeading, SensorSample, SensorSource, StartState, Vec3,
};
use strapdown_physics::{
    GnssErrors, GnssLastingErrors, ImuErrors, ImuGrade, ImuModel, LocalMotion, PrescribedMotion, RollPitchHeadingRate,
    Seed, SimulatedSensors, Trajectory,
};

use super::common::{IMU_INTERVAL, config, every_seed, mean, origin, sensor_errors, start_sigmas};
use super::seconds;

/// A vehicle that drifts and swings along the ground, up and down, and sways as it does. Its heading has nothing to do with
/// where it goes. All in SI units.
#[derive(Clone, Copy)]
pub(super) struct Swaying {
    /// Along north, east and down.
    drift: [f64; 3],
    /// How hard it swings, along the direction `towards`, and how long one swing takes.
    push: f64,
    towards: f64,
    period: f64,
    /// Roll, pitch and heading: in the middle, and how far they go.
    middle: [f64; 3],
    sway: [f64; 3],
}

impl Swaying {
    /// One of any heading, attitude and direction.
    pub(super) fn any(seed: u64, push: f64) -> Self {
        let turned = |step: f64| (seed as f64 * step).rem_euclid(1.0);
        Self {
            drift: [12.0 * turned(0.37) - 6.0, 12.0 * turned(0.73) - 6.0, turned(0.19) - 0.5],
            push,
            towards: TAU * turned(0.618_034),
            period: 8.0 + 8.0 * turned(0.271),
            middle: [turned(0.51) - 0.5, turned(0.91) - 0.5, TAU * turned(0.414_214)],
            sway: [0.1, 0.07, 0.3],
        }
    }

    pub(super) fn at_rest(seed: u64) -> Self {
        Self {
            drift: [0.0; 3],
            push: 0.0,
            sway: [0.0; 3],
            ..Self::any(seed, 0.0)
        }
    }
}

impl Trajectory for Swaying {
    fn at(&self, time: Time) -> LocalMotion {
        let seconds = time.get::<time::second>();
        let rate = TAU / self.period;
        let (sin, cos) = (rate * seconds).sin_cos();
        let along = Vector3::new(self.towards.cos(), self.towards.sin(), 0.2) * self.push;
        let to_plane = |ned: Vector3<f64>| Vector3::new(ned.y, ned.x, -ned.z);
        let drift = Vector3::from(self.drift);
        // The sway has a period of its own.
        let (sway_sin, sway_cos) = (1.7 * rate * seconds).sin_cos();
        let angle = |index: usize| Angle::new::<angle::radian>(self.middle[index] + self.sway[index] * sway_sin);
        let turning = |index: usize| {
            AngularVelocity::new::<angular_velocity::radian_per_second>(self.sway[index] * sway_cos * 1.7 * rate)
        };
        LocalMotion {
            position: Vec3::from_si(to_plane(drift * seconds + along * ((1.0 - cos) / rate / rate))),
            velocity: Vec3::from_si(to_plane(drift + along * (sin / rate))),
            acceleration: Vec3::from_si(to_plane(along * cos)),
            attitude: RollPitchHeading {
                roll: angle(0),
                pitch: angle(1),
                heading: angle(2),
            },
            attitude_rate: RollPitchHeadingRate {
                roll: turning(0),
                pitch: turning(1),
                heading: turning(2),
            },
        }
    }
}

/// How far a start is off, against its deviations.
#[derive(Debug)]
pub(super) struct Off {
    /// About north, east and down.
    pub(super) attitude: Vector3<f64>,
    pub(super) velocity: Vector3<f64>,
    pub(super) position: Vector3<f64>,
    pub(super) accel_bias: Vector3<f64>,
    pub(super) gyro_bias: Vector3<f64>,
    pub(super) heading_sigma: f64,
}

pub(super) fn off(start: &StartState, truth: &NavState15<f64>) -> Off {
    let to_ned = origin().ned_to_ecef().inverse();
    let sigmas = &start.sigmas;
    let turned = (start.attitude * truth.attitude.inverse()).raw().scaled_axis();
    let turned = to_ned.raw() * turned;
    let (tilt, heading) = (sigmas.tilt.value, sigmas.heading.value);
    Off {
        attitude: turned.component_div(&Vector3::new(tilt, tilt, heading)),
        velocity: (start.velocity.si() - truth.velocity.si()) / sigmas.velocity.value,
        position: (start.position.si() - truth.position.si()) / sigmas.position.value,
        accel_bias: (start.biases.accel.si() - truth.accel_bias().si()) / sigmas.accel_bias.value,
        gyro_bias: (start.biases.gyro.si() - truth.gyro_bias().si()) / sigmas.gyro_bias.value,
        heading_sigma: sigmas.heading.get::<angle::degree>(),
    }
}

/// The settings that know the noise and the biases of `imu`.
pub(super) fn settings(imu: &ImuErrors) -> (InsConfig, BiasSigmas) {
    let noise = imu.filter_noise();
    let ins = InsConfig {
        noise: InsNoise {
            accel: noise.accel,
            gyro: noise.gyro,
            accel_bias: noise.accel_bias_walk,
            gyro_bias: noise.gyro_bias_walk,
            ..config().noise
        },
        ..config()
    };
    let biases = BiasSigmas {
        accel: noise.accel_bias,
        gyro: noise.gyro_bias,
        baro: start_sigmas().baro_bias,
        mag: start_sigmas().mag_bias,
    };
    (ins, biases)
}

fn alignment(imu: &ImuErrors) -> MovingAlignment {
    let (ins, biases) = settings(imu);
    MovingAlignment::new(ins, MovingAlignmentConfig::new(biases)).unwrap()
}

/// What each second finds, up to `end`, if the fixes come `late`.
fn every_second(imu: ImuErrors, motion: Swaying, end: Micros, late: Micros, seed: u64) -> Vec<Result<Off, Missing>> {
    every_second_with(sensor_errors().gnss.unwrap(), imu, motion, end, late, seed)
}

fn every_second_with(
    gnss: GnssErrors,
    imu: ImuErrors,
    motion: Swaying,
    end: Micros,
    late: Micros,
    seed: u64,
) -> Vec<Result<Off, Missing>> {
    let motion = PrescribedMotion::new(origin(), motion);
    let gnss = Some(gnss);
    let mut sensors = SimulatedSensors::new(motion, imu, IMU_INTERVAL, gnss, end, Seed::single(seed)).unwrap();
    let mut alignment = alignment(&imu);
    let mut waiting = Vec::new();
    let mut found = Vec::new();
    while let Some(event) = sensors.next().unwrap() {
        if matches!(event.sample, SensorSample::Gnss(_)) {
            waiting.push(event);
            continue;
        }
        let now = event.measured_at;
        alignment.handle(&event).unwrap();
        if waiting
            .first()
            .is_some_and(|fix| now.since(fix.measured_at).is_some_and(|age| age >= late))
        {
            alignment.handle(&waiting.remove(0)).unwrap();
        }
        if now.0 % 1_000_000 == 0 {
            let start = alignment.start(now);
            found.push(
                start
                    .map(|start| off(&start, &sensors.truth()))
                    .map_err(|missing| missing.reasons().next().unwrap()),
            );
        }
    }
    found
}

pub(super) fn rms(numbers: &[Vector3<f64>], axis: usize) -> f64 {
    mean(numbers.iter().map(|number| number[axis] * number[axis])).sqrt()
}

/// Every start that these runs find, a second apart each.
fn starts(runs: &[Vec<Result<Off, Missing>>]) -> Vec<&Off> {
    runs.iter().flatten().flatten().collect()
}

/// Asserts that the errors are as large as the deviations say. Those of the velocity, the position and the biases are of the worst
/// axis, so the others are better.
fn assert_is_honest(what: &str, offs: &[&Off]) {
    let of = |part: fn(&Off) -> Vector3<f64>| {
        let numbers: Vec<_> = offs.iter().map(|off| part(off)).collect();
        [0, 1, 2].map(|axis| rms(&numbers, axis))
    };
    let attitude = of(|off| off.attitude);
    println!("{what}: attitude {attitude:?}");
    assert!(
        attitude.iter().all(|off| (0.8..1.25).contains(off)),
        "{what}: {attitude:?}"
    );
    let others = [
        of(|off| off.velocity),
        of(|off| off.position),
        of(|off| off.accel_bias),
        of(|off| off.gyro_bias),
    ];
    assert!(
        others.iter().flatten().all(|off| (0.2..1.25).contains(off)),
        "{what}: {others:?}"
    );
}

/// The IMUs that the tests of the uncertainty use.
fn imus() -> [(&'static str, ImuErrors); 4] {
    let typical = |grade| ImuModel::Typical(grade).errors();
    [
        ("BMI088", sensor_errors().imu),
        ("industrial", typical(ImuGrade::Industrial)),
        ("tactical", typical(ImuGrade::Tactical)),
        ("navigation", typical(ImuGrade::Navigation)),
    ]
}

/// From any attitude, any heading and any way that it goes.
#[test]
fn a_vehicle_that_moves_finds_its_start_and_says_how_good_it_is() {
    for (name, imu) in imus() {
        for (push, most) in [(0.3, 4.0), (2.0, 1.0)] {
            let runs = every_seed(100, |seed| {
                every_second(imu, Swaying::any(seed, push), seconds(45), Micros(0), seed)
            });
            assert!(
                runs.iter().all(|run| matches!(run.last(), Some(Ok(_)))),
                "{name}, {push}"
            );
            assert_is_honest(&format!("{name}, {push} m/s^2"), &starts(&runs));
            let last = mean(
                runs.iter()
                    .filter_map(|run| run.last())
                    .flatten()
                    .map(|off| off.heading_sigma),
            );
            assert!(last < most, "{name}, {push}: {last} degrees");
        }
    }
}

/// The documentation says from where on the biases of a cheap IMU that turns hard aren't honest. All else still is.
#[test]
fn scale_errors_only_spoil_the_biases() {
    let imu = ImuModel::Typical(ImuGrade::Consumer).errors();
    let runs = every_seed(100, |seed| {
        every_second(imu, Swaying::any(seed, 2.0), seconds(45), Micros(0), seed)
    });
    let attitudes: Vec<_> = starts(&runs).iter().map(|off| off.attitude).collect();
    let attitude = [0, 1, 2].map(|axis| rms(&attitudes, axis));
    assert!(attitude.iter().all(|off| (0.8..1.35).contains(off)), "{attitude:?}");
}

/// 0.1 m/s along the ground that last for 5 s, of which the alignment isn't told.
#[test]
fn errors_of_the_receiver_that_last_do_little_harm() {
    let per_axis = [0.1, 0.1, 0.2].map(Velocity::new::<velocity::meter_per_second>);
    let gnss = GnssErrors {
        lasting: Some(GnssLastingErrors {
            position_ned: [3.0; 3].map(Length::new::<length::meter>),
            position_time_constant: Time::new::<time::second>(100.0),
            velocity_ned: per_axis,
            velocity_time_constant: Time::new::<time::second>(5.0),
        }),
        ..sensor_errors().gnss.unwrap()
    };
    let imu = sensor_errors().imu;
    let runs = every_seed(100, |seed| {
        every_second_with(gnss, imu, Swaying::any(seed, 2.0), seconds(45), Micros(0), seed)
    });
    let starts = starts(&runs);
    let of = |part: fn(&Off) -> Vector3<f64>| rms(&starts.iter().map(|off| part(off)).collect::<Vec<_>>(), 0);
    let heading = rms(&starts.iter().map(|off| off.attitude).collect::<Vec<_>>(), 2);
    assert!((0.8..1.2).contains(&heading), "{heading}");
    let speed = of(|off| off.velocity);
    assert!((1.0..1.8).contains(&speed), "{speed}");
}

/// A fix that comes 0.2 s late gives the same start as one that comes at once, once both are there.
#[test]
fn late_fixes_change_nothing_but_the_time() {
    let run = |late| every_second(sensor_errors().imu, Swaying::any(3, 1.0), seconds(20), Micros(late), 3);
    let (soon, late) = (run(0), run(200_000));
    let (soon, late) = (soon.last().unwrap(), late.last().unwrap());
    assert_eq!(soon.as_ref().unwrap().attitude, late.as_ref().unwrap().attitude);
}

/// Noise looks like a push, too, but never like enough of one.
#[test]
fn a_vehicle_at_rest_never_claims_a_heading() {
    for (name, imu) in imus() {
        let runs = every_seed(200, |seed| {
            every_second(imu, Swaying::at_rest(seed), seconds(45), Micros(0), seed)
        });
        assert!(starts(&runs).is_empty(), "{name}");
        let is_hidden =
            |run: &Vec<Result<Off, Missing>>| matches!(run.last(), Some(Err(Missing::HeadingHidden { .. })));
        assert!(runs.iter().all(is_hidden), "{name}");
    }
}
