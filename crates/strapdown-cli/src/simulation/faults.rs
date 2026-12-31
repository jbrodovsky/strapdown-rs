//! What a fault does to the events of a sensor.

use strapdown::uom::si::{acceleration, angular_velocity, length};
use strapdown::{Ecef, Geodetic, ImuIncrement, Micros, NavError, Position, SensorEvent, SensorSample, Vec3};

use super::motion::ImuBiases;
use crate::scenario::{Fault, SilentSensor};

/// A fault and the time that it lasts.
#[derive(Clone, Copy, Debug)]
pub(super) struct Lasting {
    fault: Fault,
    period: Period,
}

/// The time that something lasts, from the start of a run: after `from` and up to `until`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Period {
    from: Micros,
    until: Micros,
}

impl Period {
    /// `None` if one of the times can't be used, or it would end before it begins. Without an end, it lasts for ever.
    pub(crate) fn from_seconds(from: f64, until: Option<f64>) -> Option<Self> {
        let from = Micros::from_seconds(from)?;
        let until = until.map_or(Some(Micros(u64::MAX)), Micros::from_seconds)?;
        (from < until).then_some(Self { from, until })
    }

    /// Whether what was measured this long after the start belongs to it.
    pub(crate) fn contains(self, elapsed: Micros) -> bool {
        elapsed > self.from && elapsed <= self.until
    }
}

impl Lasting {
    /// `None` if the times of `fault` can't be used.
    pub(super) fn new(fault: Fault) -> Option<Self> {
        let period = fault.period()?;
        Some(Self { fault, period })
    }

    /// What is left of `event`, or `None` if the fault silences it.
    fn apply(&self, started: Micros, mut event: SensorEvent) -> Option<SensorEvent> {
        let elapsed = event.measured_at.since(started).unwrap_or_default();
        if !self.period.contains(elapsed) {
            return Some(event);
        }
        match (self.fault, &mut event.sample) {
            (Fault::Outage { sensor, .. }, sample) if is_from(sample, sensor) => return None,
            (Fault::GnssOffset { offset_ned_m, .. }, SensorSample::Gnss(fix)) => {
                move_by(&mut fix.position, offset_ned_m).ok()?;
            }
            (
                Fault::GnssDrift {
                    receiver,
                    drift_ned_m_s,
                    ..
                },
                sample,
            ) => {
                let seconds = elapsed.since(self.period.from).unwrap_or_default().as_seconds();
                if let Some(position) = position_of(sample, receiver) {
                    move_by(position, drift_ned_m_s.map(|speed| speed * seconds)).ok()?;
                }
            }
            (
                Fault::ImuBias {
                    accel_m_s2, gyro_rad_s, ..
                },
                SensorSample::Imu(increment),
            ) => add_bias(increment, accel_m_s2, gyro_rad_s),
            _ => {}
        }
        Some(event)
    }
}

const fn is_from(sample: &SensorSample, sensor: SilentSensor) -> bool {
    matches!(
        (sample, sensor),
        // The others are the further receivers: a simulated vehicle has no other source of these.
        (
            SensorSample::Gnss(_) | SensorSample::Position(_) | SensorSample::Velocity(_),
            SilentSensor::Gnss
        ) | (SensorSample::Baro(_), SilentSensor::Baro)
            | (SensorSample::Mag(_), SilentSensor::Mag)
    )
}

/// The position that `sample` states, if it is from the receiver with this number.
const fn position_of(sample: &mut SensorSample, receiver: u8) -> Option<&mut Vec3<Ecef, Position>> {
    match sample {
        SensorSample::Gnss(fix) if receiver == 0 => Some(&mut fix.position),
        SensorSample::Position(fix) if fix.source.0 == receiver => Some(&mut fix.position),
        _ => None,
    }
}

/// Moves `position` by so many metres north, east and down. It is an error within 50 km of the Earth's centre, where there are
/// no such directions.
pub(crate) fn move_by(position: &mut Vec3<Ecef, Position>, [north, east, down]: [f64; 3]) -> Result<(), NavError> {
    let place = Geodetic::from_ecef(position)?;
    *position = *position + place.ned_to_ecef() * Vec3::north_east_down::<length::meter>(north, east, down);
    Ok(())
}

/// `biases` of the IMU with those that `faults` add at `now`.
pub(super) fn biases_with(faults: &[Lasting], started: Micros, now: Micros, biases: ImuBiases) -> ImuBiases {
    let elapsed = now.since(started).unwrap_or_default();
    let lasting = faults.iter().filter(|fault| fault.period.contains(elapsed));
    lasting.fold(biases, |(accel, gyro), fault| match fault.fault {
        Fault::ImuBias {
            accel_m_s2, gyro_rad_s, ..
        } => {
            let (more_accel, more_gyro) = bias(accel_m_s2, gyro_rad_s);
            (accel + more_accel, gyro + more_gyro)
        }
        _ => (accel, gyro),
    })
}

fn bias([forward, right, down]: [f64; 3], [roll, pitch, yaw]: [f64; 3]) -> ImuBiases {
    (
        Vec3::forward_right_down::<acceleration::meter_per_second_squared>(forward, right, down),
        Vec3::forward_right_down::<angular_velocity::radian_per_second>(roll, pitch, yaw),
    )
}

/// Adds a bias in m/s^2 and one in rad/s to what the IMU has measured.
fn add_bias(increment: &mut ImuIncrement, accel_m_s2: [f64; 3], gyro_rad_s: [f64; 3]) {
    let (accel, gyro) = bias(accel_m_s2, gyro_rad_s);
    let interval = increment.interval.as_time();
    increment.velocity = increment.velocity + accel * interval;
    increment.angle = increment.angle + gyro * interval;
}

/// What is left of `event` after all of `faults`, or `None` if one of them silences it. The run began at `started`.
pub(super) fn apply(faults: &[Lasting], started: Micros, event: SensorEvent) -> Option<SensorEvent> {
    faults
        .iter()
        .try_fold(event, |event, fault| fault.apply(started, event))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a fault adds to a sample is what it adds to the truth, at the same times.
    #[test]
    fn a_bias_that_a_fault_adds_is_part_of_the_true_one() {
        let fault = Fault::ImuBias {
            from_s: 1.0,
            until_s: Some(2.0),
            accel_m_s2: [0.1, 0.2, 0.3],
            gyro_rad_s: [0.01, 0.02, 0.03],
        };
        let faults = [Lasting::new(fault).unwrap()];
        let started = Micros(5_000_000);
        let interval = Micros(10_000);
        for (now, is_there) in [
            (6_000_000, false),
            (6_010_000, true),
            (7_000_000, true),
            (7_010_000, false),
        ] {
            let now = Micros(now);
            let mut increment = ImuIncrement {
                velocity: Vec3::zeros(),
                angle: Vec3::zeros(),
                interval,
            };
            let event = SensorEvent {
                measured_at: now,
                available_at: now,
                sample: SensorSample::Imu(increment),
            };
            if let Some(SensorSample::Imu(after)) = apply(&faults, started, event).map(|event| event.sample) {
                increment = after;
            }
            let (accel, gyro) = biases_with(&faults, started, now, (Vec3::zeros(), Vec3::zeros()));
            assert_eq!(accel != Vec3::zeros(), is_there, "{now:?}");
            assert_eq!(increment.velocity, accel * interval.as_time());
            assert_eq!(increment.angle, gyro * interval.as_time());
        }
    }
}
