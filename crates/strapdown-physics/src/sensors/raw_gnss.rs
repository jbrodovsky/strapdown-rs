//! Raw, single-frequency GNSS signals, sampled once per requested epoch.
//!
//! This API runs beside a simulator: pass its current time and antenna state to
//! [`RawGnss::epoch`]. It allocates nothing and does not feed raw signals into the INS.
//! The circular constellations and atmosphere mappings are shared with [`super::GnssSky`].
//!
//! ```
//! use strapdown::{Geodetic, Micros, Rot, Vec3};
//! use strapdown::uom::si::{angle, length, time};
//! use strapdown::uom::si::f64::{Angle, Time};
//! use strapdown_physics::{BodyState, GnssSystems, Seed};
//! use strapdown_physics::sensors::raw_gnss::{RawGnss, SignalErrors, SimpleSignalModel};
//!
//! let seed = Seed::single(7);
//! let position = Vec3::earth_fixed::<length::meter>(6_378_137.0, 0.0, 0.0);
//! let antenna = BodyState {
//!     position, velocity: Vec3::zeros(),
//!     attitude: Geodetic::from_ecef(&position)?.ned_to_ecef() * Rot::level_north(),
//!     rate: Vec3::zeros(),
//! };
//! let model = SimpleSignalModel::new(SignalErrors::default(), seed)?;
//! let mut receiver = RawGnss::new(
//!     GnssSystems::GpsAndGalileo, Angle::new::<angle::degree>(10.0),
//!     Time::new::<time::second>(0.0), model, seed,
//! )?;
//! let epoch = receiver.epoch(Micros(0), &antenna, &[])?;
//! let fix = epoch.least_squares(position)?;
//! assert!((fix.position - position).norm().get::<length::meter>() < 20.0);
//! # Ok::<(), strapdown::NavError>(())
//! ```

use rand_chacha::ChaCha12Rng;
use strapdown::nalgebra::{Matrix3, Matrix4, Vector3, Vector4};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Frequency, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, frequency, length, velocity};
use strapdown::{Covariance, Ecef, FixVelocity, Geodetic, GnssFix, Micros, NavError, Position, Vec3};

use super::sky::{GnssSystems, LeastSquares, ionosphere_factor, satellites, troposphere_factor};
use super::{check_magnitudes, normals};
use crate::{BodyState, Seed};

/// Maximum number of satellites in the built-in constellations.
pub const MAX_SATELLITES: usize = 96;

/// A stable slot in the built-in sky: GPS 0–23, Galileo 24–47, GLONASS 48–71, BeiDou 72–95.
/// These are simulation identifiers, not broadcast PRNs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SatelliteId(pub usize);

/// Geometry delivered to a replaceable signal model, at reception time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalGeometry {
    /// Time since the simulation began.
    pub time: Micros,
    /// Orbit time since midnight at the start of 2017.
    pub orbit_time: Time,
    /// The satellite's slot.
    pub satellite: SatelliteId,
    /// Antenna position, for replacement models that need more than range and elevation.
    pub antenna_position: Vec3<Ecef, Position>,
    /// Antenna velocity relative to the Earth.
    pub antenna_velocity: Vec3<Ecef, strapdown::LinearVelocity>,
    /// Reception-time satellite position in the shared circular sky.
    pub satellite_position: Vec3<Ecef, Position>,
    /// Reception-time satellite velocity relative to the Earth.
    pub satellite_velocity: Vec3<Ecef, strapdown::LinearVelocity>,
    /// Antenna-to-satellite distance.
    pub range: Length,
    /// Positive when that distance increases.
    pub range_rate: Velocity,
    /// Angle above the local ellipsoid horizon.
    pub elevation: Angle,
    /// Rate of that angle, including motion of the receiver's local vertical.
    pub elevation_rate: AngularVelocity,
}

/// Code, Doppler and accumulated carrier phase, with marginal standard deviations.
///
/// Positive Doppler means approach: it is minus the rate of carrier phase in cycles/s.
/// Phase is an angle; use `angle::revolution` to read it in cycles. Noise is independent
/// between the three tracking channels. Clock and atmosphere errors are shared by them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalObservation {
    /// Code pseudorange.
    pub pseudorange: Length,
    /// Doppler shift of the carrier.
    pub doppler: Frequency,
    /// Accumulated carrier phase, including an unknown integer ambiguity.
    pub carrier_phase: Angle,
    /// Carrier wavelength.
    pub wavelength: Length,
    /// Standard deviation of pseudorange.
    pub code_sigma: Length,
    /// Standard deviation of Doppler.
    pub doppler_sigma: Frequency,
    /// Standard deviation of carrier phase, excluding the unknown integer ambiguity.
    pub phase_sigma: Angle,
}

impl SignalObservation {
    fn check(&self) -> Result<(), NavError> {
        check_magnitudes(
            "raw GNSS signal deviations",
            &[
                self.code_sigma.value,
                self.doppler_sigma.value,
                self.phase_sigma.value,
                self.wavelength.value,
            ],
        )?;
        if self.wavelength.value == 0.0
            || ![self.pseudorange.value, self.doppler.value, self.carrier_phase.value]
                .iter()
                .all(|value| value.is_finite())
        {
            return Err(NavError::Invalid {
                what: "raw GNSS signal",
            });
        }
        Ok(())
    }
}

/// Propagation and tracking between a satellite and the antenna.
///
/// An implementation owns its state and random streams. Calls are in slot order for every
/// visible satellite at each epoch, including during injected outages. Returning `None`
/// means no signal. A replacement may model a different propagation or tracking process.
pub trait GnssSignalModel {
    /// Predicts one satellite's observables.
    ///
    /// # Errors
    /// Returns an error if the model cannot produce this signal.
    fn observe(&mut self, geometry: &SignalGeometry) -> Result<Option<SignalObservation>, NavError>;
}

/// Parameters of the simple single-frequency signal model.
///
/// Clock values are expressed as equivalent range and range rate (seconds multiplied by
/// the speed of light). Satellite clock and zenith atmosphere residuals are drawn independently
/// per satellite at start and persist. This makes the marginal per-epoch uncertainties exact;
/// errors across epochs and between channels are correlated. Atmospheric means are assumed
/// corrected: these are the residual delays, not the entire propagation delay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalErrors {
    /// Receiver clock offset at simulation time zero; estimated by a position fix.
    pub receiver_clock: Length,
    /// Constant receiver clock drift; estimated by a velocity fix.
    pub receiver_clock_drift: Velocity,
    /// Standard deviation of each satellite's initial clock range error.
    pub satellite_clock: Length,
    /// Standard deviation of each satellite's constant clock range-rate error.
    pub satellite_clock_drift: Velocity,
    /// Standard deviation of each satellite's residual zenith ionosphere delay.
    pub ionosphere: Length,
    /// Standard deviation of each satellite's residual zenith troposphere delay.
    pub troposphere: Length,
    /// Independent code tracking noise at each epoch.
    pub code_noise: Length,
    /// Independent Doppler tracking noise at each epoch.
    pub doppler_noise: Frequency,
    /// Independent phase tracking noise at each epoch.
    pub phase_noise: Angle,
    /// Carrier wavelength, common to every slot (including the idealised GLONASS slots).
    pub wavelength: Length,
}

impl Default for SignalErrors {
    fn default() -> Self {
        Self {
            receiver_clock: Length::new::<length::meter>(30_000.0),
            receiver_clock_drift: Velocity::new::<velocity::meter_per_second>(10.0),
            satellite_clock: Length::new::<length::meter>(0.5),
            satellite_clock_drift: Velocity::new::<velocity::meter_per_second>(0.01),
            ionosphere: Length::new::<length::meter>(1.0),
            troposphere: Length::new::<length::meter>(0.12),
            code_noise: Length::new::<length::meter>(0.2),
            doppler_noise: Frequency::new::<frequency::hertz>(0.25),
            phase_noise: Angle::new::<angle::revolution>(0.005),
            wavelength: Length::new::<length::meter>(299_792_458.0 / 1_575_420_000.0),
        }
    }
}

/// Seeded clock, atmosphere, white tracking noise and persistent carrier ambiguities.
///
/// There is no cycle-slip or acquisition model. An ambiguity remains the same through
/// outages and setting/rising. Orbits are evaluated at reception time: signal transit,
/// Sagnac, relativity, antenna effects and multipath are outside this simple model.
#[derive(Debug, Clone)]
pub struct SimpleSignalModel {
    errors: SignalErrors,
    rng: ChaCha12Rng,
    // Clock offset, drift, ionosphere, troposphere and integer ambiguity, per slot.
    persistent: [[f64; 5]; MAX_SATELLITES],
}

impl SimpleSignalModel {
    /// Starts independent errors on random stream 25, separate from every existing sensor.
    ///
    /// # Errors
    /// Rejects nonfinite values, negative deviations and a nonpositive wavelength.
    pub fn new(errors: SignalErrors, seed: Seed) -> Result<Self, NavError> {
        check_magnitudes(
            "raw GNSS errors",
            &[
                errors.satellite_clock.value,
                errors.satellite_clock_drift.value,
                errors.ionosphere.value,
                errors.troposphere.value,
                errors.code_noise.value,
                errors.doppler_noise.value,
                errors.phase_noise.value,
                errors.wavelength.value,
            ],
        )?;
        if errors.wavelength.value == 0.0
            || ![errors.receiver_clock.value, errors.receiver_clock_drift.value]
                .iter()
                .all(|number| number.is_finite())
        {
            return Err(NavError::Invalid {
                what: "raw GNSS clock or wavelength",
            });
        }
        let mut rng = seed.generator(25);
        let persistent = core::array::from_fn(|_| {
            let [clock, drift, ionosphere, troposphere, ambiguity]: [f64; 5] = normals::<5>(&mut rng).into();
            [clock, drift, ionosphere, troposphere, libm::round(ambiguity * 100.0)]
        });
        Ok(Self {
            errors,
            rng,
            persistent,
        })
    }
}

/// Atmosphere mapping factors and their time derivatives.
fn atmosphere(geometry: &SignalGeometry) -> (f64, f64, f64, f64) {
    let elevation = geometry.elevation.value;
    let sine = libm::sin(elevation);
    // Derivatives of the shared thin-shell and RTCA mappings.
    let sine_rate = libm::cos(elevation) * geometry.elevation_rate.value;
    let ionosphere = ionosphere_factor(sine);
    let troposphere = troposphere_factor(sine);
    let shell_ratio = 6371.0 / 6721.0;
    let ionosphere_rate = -shell_ratio * shell_ratio * sine * sine_rate * libm::pow(ionosphere, 3.0);
    let troposphere_rate = -1.001 * sine * sine_rate / libm::pow(0.002_001 + sine * sine, 1.5);
    (ionosphere, troposphere, ionosphere_rate, troposphere_rate)
}

impl GnssSignalModel for SimpleSignalModel {
    fn observe(&mut self, geometry: &SignalGeometry) -> Result<Option<SignalObservation>, NavError> {
        let Some(&[clock, drift, ionosphere, troposphere, ambiguity]) = self.persistent.get(geometry.satellite.0)
        else {
            return Err(NavError::Invalid {
                what: "raw GNSS satellite slot",
            });
        };
        let errors = self.errors;
        let seconds = geometry.time.as_seconds();
        let (ion_map, trop_map, ion_rate, trop_rate) = atmosphere(geometry);
        let ion_sigma = errors.ionosphere.value * ion_map;
        let trop_sigma = errors.troposphere.value * trop_map;
        let ion_rate_sigma = errors.ionosphere.value * ion_rate;
        let trop_rate_sigma = errors.troposphere.value * trop_rate;
        let clock_sigma = errors.satellite_clock.value;
        let drift_sigma = errors.satellite_clock_drift.value;
        let common = geometry.range.value + errors.receiver_clock.value + errors.receiver_clock_drift.value * seconds
            - clock * clock_sigma
            - drift * drift_sigma * seconds
            + troposphere * trop_sigma;
        let clock_rate = errors.receiver_clock_drift.value - drift * drift_sigma;
        let atmosphere_rate = troposphere * trop_rate_sigma - ionosphere * ion_rate_sigma;
        let carrier_rate = geometry.range_rate.value + clock_rate + atmosphere_rate;
        let wavelength = errors.wavelength.value;
        let noise = normals::<3>(&mut self.rng);
        let common_variance =
            clock_sigma * clock_sigma + square(drift_sigma * seconds) + ion_sigma * ion_sigma + trop_sigma * trop_sigma;
        let rate_variance =
            drift_sigma * drift_sigma + ion_rate_sigma * ion_rate_sigma + trop_rate_sigma * trop_rate_sigma;
        Ok(Some(SignalObservation {
            pseudorange: Length::new::<length::meter>(
                common + ionosphere * ion_sigma + noise.x * errors.code_noise.value,
            ),
            doppler: Frequency::new::<frequency::hertz>(
                -carrier_rate / wavelength + noise.y * errors.doppler_noise.value,
            ),
            carrier_phase: Angle::new::<angle::revolution>(
                (common - ionosphere * ion_sigma) / wavelength
                    + ambiguity
                    + noise.z * errors.phase_noise.get::<angle::revolution>(),
            ),
            wavelength: errors.wavelength,
            code_sigma: Length::new::<length::meter>(libm::sqrt(common_variance + square(errors.code_noise.value))),
            doppler_sigma: Frequency::new::<frequency::hertz>(libm::sqrt(
                rate_variance / square(wavelength) + square(errors.doppler_noise.value),
            )),
            phase_sigma: Angle::new::<angle::revolution>(libm::sqrt(
                common_variance / square(wavelength) + square(errors.phase_noise.get::<angle::revolution>()),
            )),
        }))
    }
}

/// Offsets or standard deviations in the three tracking channels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SignalOffsets {
    /// Code offset or noise deviation.
    pub code: Length,
    /// Doppler offset or noise deviation.
    pub doppler: Frequency,
    /// Phase offset or noise deviation.
    pub phase: Angle,
}

/// A simple fault over a half-open simulation time interval `[start, end)`.
///
/// Noise faults add independent white noise and its variance to the reported uncertainty.
/// Bias faults are unreported, so consistency is not promised during a bias. Overlapping
/// faults add; an outage wins. The model is still called during an outage so removing one
/// cannot change its future random draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignalFault {
    /// First affected epoch.
    pub start: Micros,
    /// First unaffected epoch.
    pub end: Micros,
    /// A slot, or `None` for all satellites.
    pub satellite: Option<SatelliteId>,
    /// What happens to the channels.
    pub effect: SignalFaultEffect,
}

/// Supported signal faults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SignalFaultEffect {
    /// No measurement is delivered.
    Outage,
    /// Fixed, unreported channel offsets.
    Bias(SignalOffsets),
    /// Extra independent tracking noise, included in the stated deviations.
    Noise(SignalOffsets),
}

impl SignalFault {
    fn check(&self) -> Result<(), NavError> {
        if self.end <= self.start || self.satellite.is_some_and(|id| id.0 >= MAX_SATELLITES) {
            return Err(NavError::Invalid {
                what: "raw GNSS fault interval or satellite",
            });
        }
        let offsets = match self.effect {
            SignalFaultEffect::Outage => return Ok(()),
            SignalFaultEffect::Bias(offsets) | SignalFaultEffect::Noise(offsets) => offsets,
        };
        let values = [offsets.code.value, offsets.doppler.value, offsets.phase.value];
        if matches!(self.effect, SignalFaultEffect::Noise(_)) {
            check_magnitudes("raw GNSS fault noise", &values)
        } else if values.iter().all(|value| value.is_finite()) {
            Ok(())
        } else {
            Err(NavError::NonFinite {
                what: "raw GNSS fault bias",
            })
        }
    }
}

/// One satellite's raw observation and the known reception-time orbit used for its fix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SatelliteMeasurement {
    /// Stable simulation identifier.
    pub satellite: SatelliteId,
    /// Reception-time satellite position.
    pub position: Vec3<Ecef, Position>,
    /// Reception-time satellite velocity.
    pub velocity: Vec3<Ecef, strapdown::LinearVelocity>,
    /// Raw observables and their marginal deviations.
    pub signal: SignalObservation,
}

/// All visible signals at one time. Empty epochs represent receiver-wide outages.
#[derive(Debug, Clone, PartialEq)]
pub struct GnssEpoch {
    /// Time of measurement.
    pub time: Micros,
    measurements: [Option<SatelliteMeasurement>; MAX_SATELLITES],
}

impl GnssEpoch {
    /// Measurements in stable satellite-slot order.
    pub fn measurements(&self) -> impl Iterator<Item = &SatelliteMeasurement> {
        self.measurements.iter().flatten()
    }

    /// Solves code position/clock and Doppler velocity/clock drift separately.
    ///
    /// `initial_position` is an approximate receiver position; convergence is checked within
    /// 12 iterations. No truth or simulated error components are used. Carrier phase is not
    /// used because its integer ambiguities have not been resolved. Stated covariances assume
    /// independent satellite errors and describe a single epoch, not a sequence of fixes.
    /// Velocity uncertainty includes a conservative first-order bound for errors in the
    /// code-derived line-of-sight geometry, including code/Doppler correlation.
    /// Zero-noise signals can be generated, but a fix needs positive code and Doppler sigmas.
    ///
    /// # Errors
    /// Rejects invalid signals, fewer than four satellites, singular geometry and nonconvergence.
    pub fn least_squares(&self, initial_position: Vec3<Ecef, Position>) -> Result<GnssFix, NavError> {
        let invalid = || NavError::Invalid {
            what: "raw GNSS least-squares fix",
        };
        if self.measurements().count() < 4 || !initial_position.si().iter().all(|value| value.is_finite()) {
            return Err(invalid());
        }
        for measurement in self.measurements() {
            measurement.signal.check()?;
            if measurement.signal.code_sigma.value == 0.0 || measurement.signal.doppler_sigma.value == 0.0 {
                return Err(invalid());
            }
        }
        let mut state = Vector4::new(
            initial_position.si().x,
            initial_position.si().y,
            initial_position.si().z,
            0.0,
        );
        for _ in 0..12 {
            let (step, _) = self.position_step(&state).ok_or_else(invalid)?;
            state += step;
            if step.norm() < 1e-5 {
                return self.finish_fix(&state).ok_or_else(invalid);
            }
        }
        Err(invalid())
    }

    fn position_step(&self, state: &Vector4<f64>) -> Option<(Vector4<f64>, Matrix4<f64>)> {
        let mut sums = LeastSquares::new();
        for measurement in self.measurements() {
            let delta = measurement.position.si() - state.xyz();
            let range = delta.norm();
            sums.add(
                &(delta / range),
                measurement.signal.pseudorange.value - range - state.w,
                measurement.signal.code_sigma.value,
            );
        }
        sums.solve_full()
    }

    fn finish_fix(&self, state: &Vector4<f64>) -> Option<GnssFix> {
        let (_, position_covariance) = self.position_step(state)?;
        let mut sums = LeastSquares::new();
        for measurement in self.measurements() {
            let direction = (measurement.position.si() - state.xyz()).normalize();
            let signal = measurement.signal;
            let residual = -signal.doppler.value * signal.wavelength.value - direction.dot(measurement.velocity.si());
            sums.add(
                &direction,
                residual,
                signal.doppler_sigma.value * signal.wavelength.value,
            );
        }
        let (velocity, velocity_covariance) = sums.solve_full()?;
        let position = Vec3::from_si(state.xyz());
        let rotation = Geodetic::from_ecef(&position).ok()?.ned_to_ecef();
        let matrix = rotation.raw().to_rotation_matrix().into_inner();
        let position_covariance = position_covariance.fixed_view::<3, 3>(0, 0).into_owned();
        let velocity_covariance =
            self.velocity_covariance(state, &velocity, &position_covariance, &velocity_covariance)?;
        let to_ned = |covariance: Matrix3<f64>| matrix.transpose() * covariance * matrix;
        Some(GnssFix {
            position,
            position_covariance: Covariance::from_si(to_ned(position_covariance)),
            has_height: true,
            velocity: FixVelocity::Full {
                velocity: Vec3::from_si(velocity.xyz()),
                covariance: Covariance::from_si(to_ned(velocity_covariance)),
            },
        })
    }

    /// Code errors also change the directions used to interpret Doppler. Propagate that
    /// geometry error, allowing arbitrary correlation between code and Doppler errors.
    fn velocity_covariance(
        &self,
        position: &Vector4<f64>,
        velocity: &Vector4<f64>,
        position_covariance: &Matrix3<f64>,
        rate_covariance: &Matrix4<f64>,
    ) -> Option<Matrix3<f64>> {
        let mut sensitivity = Matrix3::zeros();
        for measurement in self.measurements() {
            let delta = measurement.position.si() - position.xyz();
            let range = delta.norm();
            let direction = delta / range;
            let row = Vector4::new(-direction.x, -direction.y, -direction.z, 1.0);
            let sigma = measurement.signal.doppler_sigma.value * measurement.signal.wavelength.value;
            let gain = (rate_covariance * row).xyz() / square(sigma);
            let relative_velocity = measurement.velocity.si() - velocity.xyz();
            let gradient = (Matrix3::identity() - direction * direction.transpose()) * relative_velocity / range;
            sensitivity += gain * gradient.transpose();
        }
        let propagated = sensitivity * position_covariance * sensitivity.transpose();
        let direct = rate_covariance.fixed_view::<3, 3>(0, 0).into_owned();
        // Young's inequality bounds the covariance of two correlated errors.
        // Choose its positive scale by the traces to minimise the trace of the bound.
        let ratio = libm::sqrt(propagated.trace().max(0.0) / direct.trace());
        let covariance = if ratio > 0.0 {
            direct * (1.0 + ratio) + propagated * (1.0 + 1.0 / ratio)
        } else {
            direct
        };
        covariance.iter().all(|number| number.is_finite()).then_some(covariance)
    }
}

/// A circular sky and replaceable raw-signal model, driven epoch by epoch.
///
/// Supply the antenna's state (including lever-arm motion, if any). Epochs must strictly
/// increase after the first. There is no hidden schedule or wall clock. No raw observation
/// is inserted into `SensorEvent`; callers own the raw epoch alongside the simulator's events.
#[derive(Debug, Clone)]
pub struct RawGnss<M> {
    systems: GnssSystems,
    mask: Angle,
    starts_at: Time,
    model: M,
    fault_rng: ChaCha12Rng,
    last_time: Option<Micros>,
}

impl<M: GnssSignalModel> RawGnss<M> {
    /// Builds a raw receiver with a fixed orbit epoch since the start of 2017.
    ///
    /// `seed` is for fault noise only; a signal model owns its own seed. Random stream 26
    /// is separate from all existing sensors and from the simple signal model.
    ///
    /// # Errors
    /// Rejects a nonfinite or out-of-range elevation mask or a negative/nonfinite start time.
    pub fn new(systems: GnssSystems, mask: Angle, starts_at: Time, model: M, seed: Seed) -> Result<Self, NavError> {
        check_magnitudes("raw GNSS sky", &[mask.value, starts_at.value])?;
        if mask.value > core::f64::consts::FRAC_PI_2 {
            return Err(NavError::Invalid {
                what: "raw GNSS elevation mask",
            });
        }
        Ok(Self {
            systems,
            mask,
            starts_at,
            model,
            fault_rng: seed.generator(26),
            last_time: None,
        })
    }

    /// Measures the antenna at this simulation time.
    ///
    /// # Errors
    /// Rejects repeated/decreasing time, nonfinite antenna position/velocity, invalid faults
    /// and positions for which a local horizon cannot be found. Propagates signal-model errors.
    /// A model error may advance the model; discard the receiver after such an error.
    pub fn epoch(&mut self, time: Micros, antenna: &BodyState, faults: &[SignalFault]) -> Result<GnssEpoch, NavError> {
        if self.last_time.is_some_and(|last| time <= last) {
            return Err(NavError::Invalid {
                what: "raw GNSS epochs must increase",
            });
        }
        for fault in faults {
            fault.check()?;
        }
        if !antenna.velocity.si().iter().all(|value| value.is_finite()) {
            return Err(NavError::NonFinite {
                what: "raw GNSS antenna velocity",
            });
        }
        let position = antenna.position.si();
        let rotation = Geodetic::from_ecef(&antenna.position)?
            .ned_to_ecef()
            .raw()
            .to_rotation_matrix();
        let before_position = Vec3::from_si(position - antenna.velocity.si() * 0.5);
        let after_position = Vec3::from_si(position + antenna.velocity.si() * 0.5);
        let before_rotation = Geodetic::from_ecef(&before_position)?
            .ned_to_ecef()
            .raw()
            .to_rotation_matrix();
        let after_rotation = Geodetic::from_ecef(&after_position)?
            .ned_to_ecef()
            .raw()
            .to_rotation_matrix();
        let seconds = self.starts_at.value + time.as_seconds();
        let mut epoch = GnssEpoch {
            time,
            measurements: [None; MAX_SATELLITES],
        };
        let orbits = satellites(seconds).zip(satellites(seconds - 0.5).zip(satellites(seconds + 0.5)));
        for (index, (satellite, (before, after))) in orbits.take(self.systems.count()).enumerate() {
            let delta = satellite - position;
            let direction = delta.normalize();
            let elevation = elevation(&rotation.inverse_transform_vector(&direction));
            if elevation <= 0.0 || elevation < self.mask.value {
                continue;
            }
            let satellite_velocity = after - before;
            let elevation_rate = elevation_at(&after_rotation, &(after - after_position.si()))
                - elevation_at(&before_rotation, &(before - before_position.si()));
            let geometry = SignalGeometry {
                time,
                orbit_time: Time::new::<strapdown::uom::si::time::second>(seconds),
                satellite: SatelliteId(index),
                antenna_position: antenna.position,
                antenna_velocity: antenna.velocity,
                satellite_position: Vec3::from_si(satellite),
                satellite_velocity: Vec3::from_si(satellite_velocity),
                range: Length::new::<length::meter>(delta.norm()),
                range_rate: Velocity::new::<velocity::meter_per_second>(
                    direction.dot(&(satellite_velocity - antenna.velocity.si())),
                ),
                elevation: Angle::new::<angle::radian>(elevation),
                elevation_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(elevation_rate),
            };
            let Some(mut signal) = self.model.observe(&geometry)? else {
                continue;
            };
            signal.check()?;
            let noise = normals::<3>(&mut self.fault_rng);
            if apply_faults(&mut signal, &geometry, faults, &noise) {
                continue;
            }
            signal.check()?;
            if let Some(slot) = epoch.measurements.get_mut(index) {
                *slot = Some(SatelliteMeasurement {
                    satellite: SatelliteId(index),
                    position: geometry.satellite_position,
                    velocity: geometry.satellite_velocity,
                    signal,
                });
            }
        }
        self.last_time = Some(time);
        Ok(epoch)
    }
}

fn elevation(direction: &Vector3<f64>) -> f64 {
    libm::asin((-direction.z).clamp(-1.0, 1.0))
}

fn elevation_at(rotation: &strapdown::nalgebra::Rotation3<f64>, delta: &Vector3<f64>) -> f64 {
    elevation(&rotation.inverse_transform_vector(&delta.normalize()))
}

fn apply_faults(
    signal: &mut SignalObservation,
    geometry: &SignalGeometry,
    faults: &[SignalFault],
    noise: &Vector3<f64>,
) -> bool {
    let mut outage = false;
    // Sum noise variances before drawing: overlapping noise faults remain independent in distribution.
    let mut variance = Vector3::zeros();
    for fault in faults.iter().filter(|fault| {
        fault.start <= geometry.time
            && geometry.time < fault.end
            && fault.satellite.is_none_or(|id| id == geometry.satellite)
    }) {
        match fault.effect {
            SignalFaultEffect::Outage => outage = true,
            SignalFaultEffect::Bias(offsets) => {
                signal.pseudorange += offsets.code;
                signal.doppler += offsets.doppler;
                signal.carrier_phase += offsets.phase;
            }
            SignalFaultEffect::Noise(offsets) => {
                variance += Vector3::new(
                    square(offsets.code.value),
                    square(offsets.doppler.value),
                    square(offsets.phase.value),
                );
            }
        }
    }
    signal.pseudorange.value += noise.x * libm::sqrt(variance.x);
    signal.doppler.value += noise.y * libm::sqrt(variance.y);
    signal.carrier_phase.value += noise.z * libm::sqrt(variance.z);
    signal.code_sigma.value = libm::sqrt(square(signal.code_sigma.value) + variance.x);
    signal.doppler_sigma.value = libm::sqrt(square(signal.doppler_sigma.value) + variance.y);
    signal.phase_sigma.value = libm::sqrt(square(signal.phase_sigma.value) + variance.z);
    outage
}

fn square(value: f64) -> f64 {
    value * value
}
