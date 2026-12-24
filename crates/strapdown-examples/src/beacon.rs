//! A flight that loses GNSS and goes on with what strapdown has no sensor for: positions from a map, or the distances to
//! three beacons.
//!
//! [`BeaconRange`] is what a crate outside strapdown has to write for a measurement of its own.

use std::error::Error;

use strapdown::estimate::FilterError;
use strapdown::estimate::covariance::Dense;
use strapdown::estimate::gaussian::Ekf;
use strapdown::estimate::model::{GaussianMeasurement, LinearizeMeasurement, MeasurementModel};
use strapdown::nalgebra::{Matrix1, SMatrix, Vector1};
use strapdown::uom::si::length;
use strapdown::{
    Covariance, CustomMeasurement, CustomUpdate, Ecef, Estimator, Fused, HealthLimits, Ins, MeasurementKind,
    MeasurementReport, Micros, NavError, NavHealth, NavQuantity, NavState15, Position, PositionFix, SensorEvent,
    SensorSample, SensorSource, SourceId, Vec3,
};
use strapdown_physics::{GnssErrors, PrescribedMotion, Seed, SimulatedSensors, Weave};

use crate::setup::{
    IMU_INTERVAL, gnss_errors, ground_error, imu_errors, ins_config, meters, place, start_near, stated_ground_error,
};

type State = NavState15<f64>;
/// A position and when the vehicle was there.
type Passed = (Micros, Vec3<Ecef, Position>);

/// When the last fix comes from GNSS.
pub const LOST: Micros = Micros(60_000_000);
/// When the flight ends.
pub const END: Micros = Micros(180_000_000);
/// The standard deviation of a position from the map along north, east and down, in metres.
pub const MAP_SIGMA: f64 = 10.0;
/// The standard deviation of a distance to a beacon, in metres.
pub const BEACON_SIGMA: f64 = 2.0;
/// How far north, east and down of the start each beacon is, in metres.
const BEACONS: [[f64; 3]; 3] = [[1500.0, 1500.0, 80.0], [3000.0, -1500.0, 90.0], [4500.0, 1000.0, 100.0]];

const MAP: SourceId = SourceId(1);
const BEACON: SourceId = SourceId(2);

// --8<-- [start:model]
/// The distance to a beacon, in metres.
#[derive(Clone, Copy, Debug)]
pub struct BeaconRange {
    /// Where the beacon is.
    pub beacon: Vec3<Ecef, Position>,
    /// What was measured.
    pub distance: f64,
    /// The standard deviation of that.
    pub sigma: f64,
}

impl MeasurementModel<State> for BeaconRange {
    type Z = Vector1<f64>;
}

impl GaussianMeasurement<State> for BeaconRange {
    /// What the filter should expect to measure.
    fn observe(&self, state: &State) -> Vector1<f64> {
        Vector1::new((state.position - self.beacon).si().norm())
    }

    /// How uncertain the measurement is, as a variance.
    fn measurement_noise(&self, _: &State) -> Matrix1<f64> {
        Matrix1::new(self.sigma * self.sigma)
    }
}

impl LinearizeMeasurement<State> for BeaconRange {
    /// How the distance changes with each state. The first three are the position. Only an EKF needs this.
    fn observation_jacobian(&self, state: &State) -> Result<SMatrix<f64, 1, 15>, FilterError> {
        let away = (state.position - self.beacon).si().normalize();
        let mut jacobian = SMatrix::<f64, 1, 15>::zeros();
        jacobian.fixed_view_mut::<1, 3>(0, 0).copy_from(&away.transpose());
        Ok(jacobian)
    }
}
// --8<-- [end:model]

// --8<-- [start:custom]
impl CustomMeasurement<Ekf<State>, f64> for BeaconRange {
    fn kind(&self) -> MeasurementKind {
        MeasurementKind::Custom(BEACON)
    }

    fn degrees_of_freedom(&self) -> u8 {
        1
    }

    fn check(&self) -> Result<(), NavError> {
        if self.distance.is_finite() && self.sigma.is_finite() && self.sigma > 0.0 {
            return Ok(());
        }
        Err(NavError::Invalid { what: "beacon range" })
    }

    fn fuse(&self, update: CustomUpdate<'_, Ekf<State>, f64>) -> Result<Fused, NavError> {
        update.with(self, &Vector1::new(self.distance))
    }
}
// --8<-- [end:custom]

/// What takes the place of GNSS when that is lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aid {
    /// Nothing.
    None,
    /// A position from a map every second.
    Map,
    /// The distance to one of three beacons every second, in turns.
    Beacons,
}

/// How a flight was doing at one time.
#[derive(Clone, Copy, Debug)]
pub struct Moment {
    /// The time in seconds.
    pub time: f64,
    /// How far the position was off over the ground, in metres.
    pub error: f64,
    /// The standard deviation that the solution stated for it.
    pub stated: f64,
    /// Whether a [`NavHealth`] with a limit of 15 m trusted the position.
    pub is_trusted: bool,
}

/// What a flight gave.
#[derive(Clone, Debug)]
pub struct Flight {
    /// Five times a second.
    pub moments: Vec<Moment>,
    /// The reports on what took the place of GNSS.
    pub reports: Vec<MeasurementReport>,
}

/// Flies for three minutes, two of them without GNSS.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn fly(aid: Aid, seed: u64) -> Result<Flight, Box<dyn Error>> {
    let mut sensors = sensors(gnss_errors(), seed)?;
    let start = start_near(&sensors.truth(), Micros(0))?;
    let filter = Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?;
    let mut ins = Ins::with_custom(filter, start.time, ins_config())?;
    let limits = HealthLimits {
        position: meters(15.0),
        ..HealthLimits::default()
    };
    let mut health = NavHealth::new(limits, &ins.solution())?;
    let mut positions = noisy_positions(aid, seed)?.into_iter().peekable();
    let mut beacons = beacons()?.into_iter().cycle();
    let (mut moments, mut reports) = (Vec::new(), Vec::new());
    while let Some(event) = sensors.next()? {
        let mut report = |report: MeasurementReport| {
            health.add_report(&report);
            if matches!(report.kind, MeasurementKind::Position(_) | MeasurementKind::Custom(_)) {
                reports.push(report);
            }
        };
        // What was measured before the end of this IMU sample waits in the INS for it.
        while let Some((time, position)) = positions.next_if(|(time, _)| *time <= event.measured_at) {
            if aid == Aid::Map {
                ins.handle(&map_event(time, position), &mut report)?;
            } else if let Some(beacon) = beacons.next() {
                // --8<-- [start:hand_in]
                let range = BeaconRange {
                    beacon,
                    distance: (position - beacon).norm().get::<length::meter>(),
                    sigma: BEACON_SIGMA,
                };
                ins.handle_custom(time, range, &mut report)?;
                // --8<-- [end:hand_in]
            }
        }
        let is_fix = matches!(event.sample, SensorSample::Gnss(_));
        if is_fix && event.measured_at > LOST {
            continue;
        }
        ins.handle(&event, &mut report)?;
        let (time, solution) = (event.measured_at, ins.solution());
        health.add_solution(&solution);
        if !is_fix && time.0.is_multiple_of(200_000) {
            moments.push(Moment {
                time: time.as_seconds(),
                error: ground_error(&solution, &sensors.truth())?,
                stated: stated_ground_error(&solution),
                is_trusted: health.check(NavQuantity::Position, time).is_ok(),
            });
        }
    }
    Ok(Flight { moments, reports })
}

// --8<-- [start:position]
/// A position that a match with a map gave, as an event that any estimator takes.
fn map_event(time: Micros, position: Vec3<Ecef, Position>) -> SensorEvent {
    SensorEvent {
        measured_at: time,
        available_at: time,
        sample: SensorSample::Position(PositionFix {
            source: MAP,
            position,
            covariance: Covariance::from_standard_deviations::<length::meter>([MAP_SIGMA; 3]),
            lever_arm: Vec3::zeros(),
            is_reference: false,
        }),
    }
}
// --8<-- [end:position]

fn sensors(gnss: GnssErrors, seed: u64) -> Result<SimulatedSensors<Weave>, NavError> {
    let motion = PrescribedMotion::new(place()?, Weave::default());
    SimulatedSensors::new(motion, imu_errors(), IMU_INTERVAL, Some(gnss), END, Seed::single(seed))
}

/// The places of the beacons.
fn beacons() -> Result<[Vec3<Ecef, Position>; 3], NavError> {
    let place = place()?;
    Ok(BEACONS.map(|[north, east, down]| {
        place.to_ecef() + place.ned_to_ecef() * Vec3::north_east_down::<length::meter>(north, east, down)
    }))
}

/// Where the vehicle is once a second after GNSS is lost, with the error of `aid`. They are the fixes of a second
/// receiver with that error. The error of a distance to a point is the part of it towards that point.
fn noisy_positions(aid: Aid, seed: u64) -> Result<Vec<Passed>, Box<dyn Error>> {
    let sigma = match aid {
        Aid::None => return Ok(Vec::new()),
        Aid::Map => MAP_SIGMA,
        Aid::Beacons => BEACON_SIGMA,
    };
    let errors = GnssErrors {
        position_ned: [sigma; 3].map(meters),
        // Between two IMU samples.
        first_at: Micros(1_004_000),
        ..gnss_errors()
    };
    // Other numbers than those of the vehicle's own sensors.
    let mut receiver = sensors(errors, seed.wrapping_add(1_000_000))?;
    let mut positions = Vec::new();
    while let Some(event) = receiver.next()? {
        if let SensorSample::Gnss(fix) = event.sample
            && event.measured_at > LOST
        {
            positions.push((event.measured_at, fix.position));
        }
    }
    Ok(positions)
}

#[cfg(test)]
mod tests {
    use strapdown::Outcome;

    use super::{Aid, Flight, LOST, fly};

    const SEEDS: u64 = 20;

    fn flights(aid: Aid) -> Vec<Flight> {
        (1..=SEEDS).map(|seed| fly(aid, seed).unwrap()).collect()
    }

    /// The largest error in the last minute of each flight, and how many of these moments were trusted.
    fn last_minutes(flights: &[Flight]) -> (f64, f64) {
        let moments = flights.iter().flat_map(|flight| &flight.moments);
        let last: Vec<_> = moments.filter(|moment| moment.time > 120.0).collect();
        let trusted = last.iter().filter(|moment| moment.is_trusted).count();
        let largest = last.iter().map(|moment| moment.error).fold(0.0, f64::max);
        (largest, trusted as f64 / last.len() as f64)
    }

    /// Checks that the filter is as sure of itself as it should be: the mean NIS, over all flights, is that of `numbers`
    /// numbers, within about four standard deviations of such a mean.
    fn assert_consistent(flights: &[Flight], numbers: f64) {
        let reports: Vec<_> = flights.iter().flat_map(|flight| &flight.reports).collect();
        let first = reports.iter().map(|report| report.measured_at).min();
        assert!(first.is_some_and(|first| first > LOST));
        let count = reports.len() as f64;
        assert!(count > 2300.0, "{count}");
        let mean = reports.iter().filter_map(|report| report.nis).sum::<f64>() / count;
        let margin = 4.0 * (2.0 * numbers / count).sqrt();
        println!("mean NIS {mean:.3} of {numbers} +- {margin:.3}, over {count} measurements");
        assert!((mean - numbers).abs() < margin, "{mean}");
        let accepted = reports.iter().filter(|report| report.outcome == Outcome::Accepted);
        assert!(accepted.count() as f64 > 0.99 * count);
    }

    #[test]
    fn positions_from_a_map_replace_gnss() {
        let flights = flights(Aid::Map);
        assert_consistent(&flights, 3.0);
        let (largest, trusted) = last_minutes(&flights);
        println!("largest error {largest:.1} m, trusted for {trusted:.3} of the time");
        assert!(largest < 25.0);
        assert!(trusted > 0.99);
    }

    #[test]
    fn distances_to_beacons_replace_gnss() {
        let flights = flights(Aid::Beacons);
        assert_consistent(&flights, 1.0);
        let (largest, trusted) = last_minutes(&flights);
        println!("largest error {largest:.1} m, trusted for {trusted:.3} of the time");
        assert!(largest < 25.0);
        // One distance is no position, so nothing says that the position is measured.
        assert!(trusted < 0.01);
    }

    #[test]
    fn without_either_the_position_is_lost() {
        let (largest, trusted) = last_minutes(&flights(Aid::None));
        println!("largest error {largest:.1} m");
        assert!(largest > 500.0);
        assert!(trusted < 0.01);
    }
}
