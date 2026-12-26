//! What a fault does to the events of a sensor.

use strapdown::uom::si::{acceleration, angular_velocity, length};
use strapdown::{Geodetic, GnssFix, ImuIncrement, Micros, NavError, SensorEvent, SensorSample, Vec3};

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
            (Fault::GnssOffset { offset_ned_m, .. }, SensorSample::Gnss(fix)) => move_by(fix, offset_ned_m).ok()?,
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
        (SensorSample::Gnss(_), SilentSensor::Gnss)
            | (SensorSample::Baro(_), SilentSensor::Baro)
            | (SensorSample::Mag(_), SilentSensor::Mag)
    )
}

/// Moves `fix` by so many metres north, east and down. It is an error within 50 km of the Earth's centre, where there are
/// no such directions.
pub(crate) fn move_by(fix: &mut GnssFix, [north, east, down]: [f64; 3]) -> Result<(), NavError> {
    let place = Geodetic::from_ecef(&fix.position)?;
    fix.position = fix.position + place.ned_to_ecef() * Vec3::north_east_down::<length::meter>(north, east, down);
    Ok(())
}

/// Adds a bias in m/s^2 and one in rad/s to what the IMU has measured.
fn add_bias(increment: &mut ImuIncrement, [forward, right, down]: [f64; 3], [roll, pitch, yaw]: [f64; 3]) {
    let accel = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(forward, right, down);
    let gyro = Vec3::forward_right_down::<angular_velocity::radian_per_second>(roll, pitch, yaw);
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
