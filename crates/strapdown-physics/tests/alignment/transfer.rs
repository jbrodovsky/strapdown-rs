//! The start of a vehicle on a carrier.

use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::Velocity;
use strapdown::uom::si::{angle, length, velocity};
use strapdown::{
    Body, Covariance, Micros, Missing, Mount, NavSolution, Rot, SensorProblem, SensorSource, TransferAlignment, Vec3,
};
use strapdown_physics::{ImuErrors, ImuGrade, ImuModel, PrescribedMotion, Seed, SimulatedSensors};

use super::common::{IMU_INTERVAL, degrees, every_seed, mean, origin, sensor_errors};
use super::moving::{Off, Swaying, off, rms, settings};
use super::seconds;

/// Numbers with a normal distribution and a deviation of one, the same for each seed.
struct Chance(u64);

impl Chance {
    fn uniform(&mut self) -> f64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((mixed ^ (mixed >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn vector(&mut self) -> Vector3<f64> {
        Vector3::from_fn(|_, _| (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0)
    }
}

/// How large the errors of the carrier's navigation are. All of them last, but for a tenth of that of the velocity.
const CARRIER_SPEED: f64 = 0.05;
const CARRIER_TILT: f64 = 0.05;
const CARRIER_HEADING: f64 = 0.3;

fn mount(sigma: f64) -> Mount {
    Mount {
        attitude: Rot::from_raw(UnitQuaternion::from_euler_angles(0.1, -0.2, 1.5)),
        position: Vec3::forward_right_down::<length::meter>(0.5, -3.0, 0.8),
        sigma: degrees(sigma),
        flutter: Velocity::default(),
    }
}

/// A carrier whose navigation is a little off, and which has a vehicle on a mount that is, too.
struct Carrier {
    vehicle: PrescribedMotion<Swaying>,
    /// How the vehicle really sits.
    mount: Mount,
    position_off: Vector3<f64>,
    velocity_off: Vector3<f64>,
    attitude_off: UnitQuaternion<f64>,
    chance: Chance,
}

impl Carrier {
    fn new(motion: Swaying, mount: Mount, mount_off: f64, seed: u64) -> Self {
        let mut chance = Chance(seed);
        let turn = UnitQuaternion::from_scaled_axis(chance.vector() * mount_off.to_radians());
        let deviations = Vector3::new(CARRIER_TILT, CARRIER_TILT, CARRIER_HEADING).map(f64::to_radians);
        let to_ecef = *origin().ned_to_ecef().raw();
        Self {
            vehicle: PrescribedMotion::new(origin(), motion),
            mount: Mount {
                attitude: Rot::from_raw(turn * mount.attitude.raw()),
                ..mount
            },
            position_off: chance.vector() * 1.5,
            velocity_off: chance.vector() * CARRIER_SPEED,
            attitude_off: UnitQuaternion::from_scaled_axis(to_ecef * chance.vector().component_mul(&deviations)),
            chance,
        }
    }

    /// What its navigation says.
    fn says(&mut self, time: Micros) -> NavSolution {
        let truth = self.vehicle.truth(time);
        let attitude: Rot<Body, _> = truth.attitude * self.mount.attitude.inverse();
        let rate = self.mount.attitude * self.vehicle.angular_rate(time);
        let swing = attitude.raw() * rate.si().cross(self.mount.position.si());
        let noise = self.chance.vector() * CARRIER_SPEED * 0.1;
        let position = truth.position.si() - attitude.raw() * self.mount.position.si();
        NavSolution {
            time,
            position: Vec3::from_si(position + self.position_off),
            velocity: Vec3::from_si(truth.velocity.si() - swing + self.velocity_off + noise),
            attitude: Rot::from_raw(self.attitude_off * attitude.raw()),
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([CARRIER_SPEED; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([
                CARRIER_TILT,
                CARRIER_TILT,
                CARRIER_HEADING,
            ]),
        }
    }
}

/// What each second finds, up to `end`. The mount is said to be good to `sigma` degrees, and is off by about `mount_off`.
fn every_second(imu: ImuErrors, motion: Swaying, [sigma, mount_off]: [f64; 2], seed: u64) -> Vec<Result<Off, Missing>> {
    let end = seconds(40);
    let vehicle = PrescribedMotion::new(origin(), motion);
    let mut sensors = SimulatedSensors::new(vehicle, imu, IMU_INTERVAL, None, end, Seed::single(seed)).unwrap();
    let mut carrier = Carrier::new(motion, mount(sigma), mount_off, seed);
    let (ins, biases) = settings(&imu);
    let mut alignment: TransferAlignment = TransferAlignment::new(ins, biases, mount(sigma)).unwrap();
    let mut found = Vec::new();
    while let Some(event) = sensors.next().unwrap() {
        let now = event.measured_at;
        alignment.handle(&event).unwrap();
        // It comes 50 ms late.
        if now.0 % 200_000 == 50_000 {
            alignment
                .take_carrier(&carrier.says(Micros(now.0.saturating_sub(50_000))))
                .unwrap();
        }
        if now.0 % 1_000_000 == 100_000 {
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

/// The starts of 100 vehicles after so many seconds, on a carrier that is pushed this much.
fn after(imu: ImuErrors, push: f64, mount: [f64; 2], looks: [usize; 3]) -> [Vec<Result<Off, Missing>>; 3] {
    let mut runs = every_seed(100, |seed| {
        let motion = if push > 0.0 {
            Swaying::any(seed, push)
        } else {
            Swaying::at_rest(seed)
        };
        every_second(imu, motion, mount, seed)
    });
    looks.map(|look| runs.iter_mut().rev().map(|run| run.remove(look)).collect())
}

/// How large the errors of the attitude about north, east and down are against their deviations, and the deviation of the heading in
/// degrees.
fn attitudes(starts: &[Result<Off, Missing>]) -> ([f64; 3], f64) {
    let offs: Vec<&Off> = starts.iter().flatten().collect();
    assert_eq!(offs.len(), starts.len(), "some have no start");
    let attitudes: Vec<_> = offs.iter().map(|off| off.attitude).collect();
    let velocities: Vec<_> = offs.iter().map(|off| off.velocity).collect();
    let velocity = [0, 1, 2].map(|axis| rms(&velocities, axis));
    assert!(velocity.iter().all(|off| (0.6..1.25).contains(off)), "{velocity:?}");
    let sigma = mean(offs.iter().map(|off| off.heading_sigma));
    ([0, 1, 2].map(|axis| rms(&attitudes, axis)), sigma)
}

/// At once, the start is as good as the mount, and it gets better if the carrier shows more.
#[test]
fn a_carrier_shows_how_its_vehicle_sits() {
    let tactical = ImuModel::Typical(ImuGrade::Tactical).errors();
    for imu in [sensor_errors().imu, tactical] {
        for (push, at_the_end) in [(0.0, 1.9..2.1), (1.0, 0.2..1.0)] {
            // The later ones first, because each look takes its start out of the run.
            let [last, some, first] = after(imu, push, [2.0, 2.0], [39, 5, 0]);
            for starts in [&last, &some, &first] {
                let (attitude, sigma) = attitudes(starts);
                println!("push {push}: off by {attitude:?} deviations, {sigma} degrees");
                assert!(attitude.iter().all(|off| (0.5..1.3).contains(off)), "{attitude:?}");
            }
            assert!((1.9..2.1).contains(&attitudes(&first).1));
            assert!(at_the_end.contains(&attitudes(&last).1), "{push}");
        }
    }
}

/// The vehicles sit 10 degrees off about each axis and their mounts are said to be good to half a degree.
#[test]
fn a_wrong_mount_is_found() {
    let [last, some, _] = after(sensor_errors().imu, 1.0, [0.5, 10.0], [39, 5, 0]);
    for starts in [last, some] {
        let wrong = |start: &Result<Off, Missing>| {
            matches!(start, Err(Missing::Carrier(SensorProblem::DisagreesOnVelocity(_))))
        };
        let found = starts.iter().filter(|start| wrong(start)).count();
        assert!(found >= 90, "{found}");
    }
}
