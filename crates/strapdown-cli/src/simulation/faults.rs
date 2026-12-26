//! What a fault does to the events of a sensor.

use strapdown::uom::si::{acceleration, angular_velocity, length};
use strapdown::{Geodetic, GnssFix, ImuIncrement, Micros, SensorEvent, SensorSample, Vec3};

use crate::scenario::{Fault, SilentSensor};

/// A fault and the time that it lasts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lasting {
    fault: Fault,
    from: Micros,
    until: Micros,
}

impl Lasting {
    /// `None` if the times of `fault` can't be used.
    pub(crate) fn new(fault: Fault) -> Option<Self> {
        let (from, until) = fault.period()?;
        Some(Self { fault, from, until })
    }

    /// What is left of `event`, or `None` if the fault silences it.
    fn apply(&self, started: Micros, mut event: SensorEvent) -> Option<SensorEvent> {
        let elapsed = event.measured_at.since(started).unwrap_or_default();
        if elapsed <= self.from || elapsed > self.until {
            return Some(event);
        }
        match (self.fault, &mut event.sample) {
            (Fault::Outage { sensor, .. }, sample) if is_from(sample, sensor) => return None,
            (Fault::GnssOffset { offset_ned_m, .. }, SensorSample::Gnss(fix)) => move_by(fix, offset_ned_m)?,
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

/// Moves `fix` by so many metres north, east and down. `None` within 50 km of the Earth's centre, where there are no such
/// directions.
fn move_by(fix: &mut GnssFix, [north, east, down]: [f64; 3]) -> Option<()> {
    let place = Geodetic::from_ecef(&fix.position).ok()?;
    fix.position = fix.position + place.ned_to_ecef() * Vec3::north_east_down::<length::meter>(north, east, down);
    Some(())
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
pub(crate) fn apply(faults: &[Lasting], started: Micros, event: SensorEvent) -> Option<SensorEvent> {
    faults
        .iter()
        .try_fold(event, |event, fault| fault.apply(started, event))
}
