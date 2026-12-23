//! The start state of a vehicle at rest.
//!
//! A filter can't find its own start while the vehicle stands. Nothing that it measures shows the heading, and [it
//! grows sure of one all the same](crate::Ins#standing-still). An [`Alignment`] takes the filter's place until the
//! vehicle moves. It averages what the sensors measure and makes a [`StartState`] of it, or says what is missing.
//!
//! | Part | From | Its deviation |
//! |---|---|---|
//! | Tilt | the mean specific force | the accelerometer's bias, over gravity |
//! | Heading | the mean magnetic field, levelled with the tilt | see [below](#the-heading) |
//! | Position | the mean of the fixes | that of one fix, along the axis where it is largest |
//! | Velocity | zero | 0.05 m/s |
//! | Gyroscope's bias | the mean rate of turn less the Earth's | what is left of the noise, and the walk since |
//! | Barometer's bias | its mean height less that of the fixes | that of the height of one fix |
//! | Accelerometer's and magnetometer's bias | can't be seen at rest, so zero | as told |
//!
//! Some of these are larger than they seem to have to be, on purpose:
//!
//! - **The position isn't as good as the mean of so many fixes.** The errors of real fixes last for minutes, so that
//!   ten in ten seconds are hardly better than one.
//! - **The velocity isn't exactly zero**, because a UKF can't start from a deviation of zero.
//!
//! At rest, a tilt can't be told apart from a bias of the accelerometer, or a heading from one of the magnetometer. So
//! the errors of the two belong together, but the start state has them apart. That does no harm. In 1,600 simulated
//! flights, the mean normalised error squared of the 16 states besides the magnetometer's bias, which should be 16, was
//! 13.1 at the end of the rest and between 16.1 and 16.4 in the minute of flight after it.
//!
//! # The heading
//!
//! It is where the field along the ground points, against [that of the Earth](crate::InsConfig::magnetic_field). Its
//! deviation is what can turn the measured field, over the strength of the Earth's along the ground: the magnetometer's
//! bias and noise, the [field that isn't modeled](crate::InsConfig::unmodeled_magnetic_field), and the error of the tilt
//! times the field along down. With 1 uT of bias and the default of 5 uT for the rest, that is 14 degrees at 45 degrees
//! north, where 21 uT are along the ground.
//!
//! **Without a magnetometer there is no heading.** For a recording in which none was on board, a caller can
//! [state one](AlignmentConfig::heading).
//!
//! **Near a magnetic pole there is none either.** The limit is a deviation of 30 degrees, which is under 10 uT along
//! the ground with the numbers above. A UKF [has to know its heading to 40](crate::mag#with-an-unscented-filter), and
//! the deviation is worked out for small angles. In truth it is 37 degrees by then.
//!
//! # A disturbed field
//!
//! Before the field is believed, its strength along the ground and along down has to be that of the Earth's within what
//! the magnetometer's bias and noise and the tilt explain. That rejects one good field in 100. What isn't modeled
//! doesn't count here, because it is what this looks for: with 1 uT of bias, the limit is 3 uT.
//!
//! This finds the steel under a vehicle, but **not a field that lies across the Earth's**, which turns it more than it
//! makes it stronger. This is how often it found a field that was added nearby, in 1,000 simulated alignments each, and
//! how far the heading was off (RMS) in the others. The Earth's was 21 uT along the ground, and the stated deviation
//! 14 degrees.
//!
//! | Added | Along the Earth's field, against it, up or down | Across it | Across and along it | Across and against it |
//! |---|---|---|---|---|
//! | 5 uT | 98 %, else 3 degrees | 2 %, else 14 degrees | 81 %, else 8 degrees | 60 %, else 12 degrees |
//! | 10 uT | all | **28 %, else 26 degrees** | all | 99 %, else 26 degrees |
//! | 20 uT | all | all | all | 99 %, else 64 degrees |
//! | 50 uT | all | all | all | all |
//!
//! The way out is to move the vehicle away from whatever it is, or to state a heading. If a vehicle is refused wherever
//! it stands, its magnetometer is worse than [`BiasSigmas::mag`] says.

mod averages;
mod missing;

use core::f64::consts::FRAC_PI_6;

use nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3};
use uom::si::angle::radian;
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
use uom::si::length::meter;
use uom::si::magnetic_flux_density::tesla;
use uom::si::velocity::meter_per_second;

use crate::error::check_zero_or_more;
use crate::mag::horizontal;
use crate::{
    BiasSigmas, Body, FixVelocity, Geodetic, GnssFix, ImuIncrement, InsConfig, InsNoise, MagneticField, Micros,
    Movement, NavError, Ned, RollPitchHeading, Rot, SensorEvent, SensorSample, Standstill, StartBiases, StartSigmas,
    StartState, Vec3, earth_rate,
};
use averages::Averages;

pub use missing::{Missing, NotAligned};

/// How long a vehicle has to stand after it was found to. Then a receiver that measures once a second has ten fixes,
/// and the noise of a small gyroscope on a vehicle that shakes it is down to 0.02 degrees per second.
const LEAST_TIME: Micros = Micros(10_000_000);
/// The deviation of the velocity, in m/s.
const VELOCITY_SIGMA: f64 = 0.05;
/// The largest deviation of a heading, in radians: 30 degrees.
const MOST_UNCERTAIN_HEADING: f64 = FRAC_PI_6;
/// The squares of two independent numbers with a deviation of 1 add up to more than this with a probability of 1 %.
const MOST_OF_TWO: f64 = 9.210_34;
/// The squares of three independent numbers with a deviation of 1 add up to more than this with a probability of 1e-6,
/// and those of two do so less often.
const MOST_OF_THREE: f64 = 30.664_85;

/// A heading that the caller knows, and how well.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StatedHeading {
    /// The true heading.
    pub heading: Angle,
    /// Its standard deviation. [`StartSigmas::heading`] says what a filter does with one that is too small.
    pub sigma: Angle,
}

/// What an [`Alignment`] is told besides the [`InsConfig`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignmentConfig {
    /// How large the biases of the sensors can be. That of the barometer only matters if there is none.
    pub biases: BiasSigmas,
    /// What still counts as standing. If the vehicle isn't found to stand, [`Missing::Moving`] shows what it measured
    /// against these.
    pub limits: Movement,
    /// The heading, if it is known from elsewhere. The magnetometer isn't asked then.
    pub heading: Option<StatedHeading>,
    /// Whether to wait for the barometer. Without one, the start state has the deviation in `biases` for its bias.
    pub needs_barometer: bool,
}

impl AlignmentConfig {
    /// The settings for an IMU with `noise` and for sensors with `biases`: the [limits](Movement::limits) that follow
    /// from them, a heading from the magnetometer, and a barometer.
    pub fn new(noise: &InsNoise, biases: BiasSigmas) -> Self {
        Self {
            biases,
            limits: Movement::limits(noise, &biases),
            heading: None,
            needs_barometer: true,
        }
    }

    /// Checks that every number can be used but the limits, which [`Standstill::new`] checks.
    fn check(&self) -> Result<(), NavError> {
        let stated =
            |angle: fn(&StatedHeading) -> Angle| self.heading.as_ref().map_or(0.0, |stated| angle(stated).value);
        if !stated(|stated| stated.heading).is_finite() {
            return Err(NavError::NonFinite { what: "stated heading" });
        }
        let named = [
            (self.biases.accel.value, "accelerometer bias sigma"),
            (self.biases.gyro.value, "gyroscope bias sigma"),
            (self.biases.baro.value, "barometer bias sigma"),
            (self.biases.mag.value, "magnetometer bias sigma"),
            (stated(|stated| stated.sigma), "stated heading sigma"),
        ];
        named
            .into_iter()
            .try_for_each(|(deviation, what)| check_zero_or_more(deviation, what))
    }
}

/// Finds the start state of a vehicle at rest. The [module](self) says how.
///
/// Give it every [`SensorEvent`] until the vehicle is to move. Then make a filter from the state that
/// [`start`](Self::start) returns, and give that the events. The first IMU interval of the filter has to follow on from
/// the last one here.
///
/// **It starts over whenever the vehicle moves**, whether the IMU shows it or the velocity of a fix, and after a gap in
/// the IMU data. [`Standstill`] says which movements the IMU can't show. One that began less than 0.2 s ago hasn't been
/// noticed yet, so ask before the vehicle moves.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, Alignment, AlignmentConfig, BaroBiasWalk, BiasSigmas, Covariance, FixVelocity,
///     Geodetic, GnssFix, GyroBiasWalk, GyroNoise, ImuIncrement, InsConfig, InsNoise, LatitudeLongitude, MagBiasWalk,
///     Micros, Missing, SensorEvent, SensorSample, StatedHeading, Vec3, earth_rate,
/// };
///
/// let ins = InsConfig::new(InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.01),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
/// });
/// let biases = BiasSigmas {
///     accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///     gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///     baro: Length::new::<length::meter>(100.0),
///     mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
/// };
/// // This recording has neither a magnetometer nor a barometer, but somebody noted the heading.
/// let config = AlignmentConfig {
///     heading: Some(StatedHeading {
///         heading: Angle::new::<angle::degree>(90.0),
///         sigma: Angle::new::<angle::degree>(5.0),
///     }),
///     needs_barometer: false,
///     ..AlignmentConfig::new(&ins.noise, biases)
/// };
/// let mut alignment = Alignment::new(ins, config)?;
///
/// // The IMU of a level vehicle at rest, for 15 s.
/// let event = |measured_at, sample| SensorEvent { measured_at, available_at: measured_at, sample };
/// for sample in 1..=1_500 {
///     let increment = ImuIncrement {
///         angle: Vec3::zeros(),
///         velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.09806),
///         interval: Micros(10_000),
///     };
///     alignment.handle(&event(Micros(sample * 10_000), SensorSample::Imu(increment)))?;
/// }
/// let missing = alignment.start().unwrap_err();
/// assert_eq!(missing.reasons().collect::<Vec<_>>(), [Missing::Fix]);
/// assert_eq!(missing.to_string(), "no GNSS fix since the vehicle stands");
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(10.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let fix = GnssFix {
///     position: place.to_ecef(),
///     position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5, 1.5, 3.0]),
///     velocity: FixVelocity::None,
/// };
/// alignment.handle(&event(Micros(15_000_000), SensorSample::Gnss(fix)))?;
///
/// let start = alignment.start()?;
/// assert_eq!(start.time, Micros(15_000_000));
/// assert_eq!(start.sigmas.position, Length::new::<length::meter>(3.0));
/// let angles = (place.ned_to_ecef().inverse() * start.attitude).roll_pitch_heading();
/// assert!((angles.heading.get::<angle::degree>() - 90.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Alignment {
    ins: InsConfig,
    config: AlignmentConfig,
    standstill: Standstill,
    /// The end of the newest IMU data.
    time: Option<Micros>,
    /// What was measured since the vehicle stands, or why it isn't said to stand.
    standing: Result<Averages, Missing>,
}

impl Alignment {
    /// An alignment for a vehicle whose filter will have the settings `ins`. It uses the noise, the lever arm and the
    /// two settings of the magnetic field.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number can't be used, and says which one.
    pub fn new(ins: InsConfig, config: AlignmentConfig) -> Result<Self, NavError> {
        ins.check()?;
        config.check()?;
        Ok(Self {
            ins,
            standstill: Standstill::new(config.limits)?,
            config,
            time: None,
            standing: Err(Missing::ImuData),
        })
    }

    /// Takes in one event.
    ///
    /// Of the measurements, it uses those from after the vehicle was found to stand. Airspeeds and ranges change
    /// nothing.
    ///
    /// # Errors
    ///
    /// The next good event is accepted after all of these.
    ///
    /// - [`NavError::NonFinite`] if the event holds a NaN or an infinity.
    /// - [`NavError::TimeMismatch`] if IMU data don't follow on from those before.
    /// - [`NavError::Invalid`] if an IMU interval is empty, if a covariance of a fix can't be one, if a deviation is not
    ///   more than zero, or if a pressure belongs to a height below -1 km or above 20 km.
    /// - [`NavError::NearEarthCentre`] if a fix is within 50 km of the Earth's centre.
    ///
    /// If it was an IMU sample, the alignment also starts over, because nobody knows what the vehicle did meanwhile.
    /// Any other bad measurement is left out.
    pub fn handle(&mut self, event: &SensorEvent) -> Result<(), NavError> {
        match &event.sample {
            SensorSample::Imu(increment) => return self.handle_imu(event.measured_at, increment),
            SensorSample::ImuGap { .. } => {
                self.time = None;
                self.start_over(Missing::ImuData);
            }
            SensorSample::Gnss(fix) => return self.handle_fix(event.measured_at, fix),
            SensorSample::Baro(sample) => {
                sample.check()?;
                if let Some(averages) = self.averages_at(event.measured_at) {
                    averages.add_baro(sample)?;
                }
            }
            SensorSample::Mag(sample) => {
                sample.check()?;
                if let Some(averages) = self.averages_at(event.measured_at) {
                    averages.add_mag(sample);
                }
            }
            SensorSample::Airspeed(_) | SensorSample::Range(_) => {}
        }
        Ok(())
    }

    /// The state of the vehicle at the end of the newest IMU data.
    ///
    /// # Errors
    ///
    /// Returns all that is still missing for it, each with its reason.
    pub fn start(&self) -> Result<StartState, NotAligned> {
        let nothing = Averages::since(Micros(0));
        let (averages, standing) = match &self.standing {
            Ok(averages) => (averages, too_short(averages)),
            Err(reason) => (&nothing, Some(*reason)),
        };
        let tilt = self.tilt(averages);
        let antenna = Antenna::from_mean(averages);
        let heading = self.heading(averages, &tilt);
        let baro_height = self.baro_height(averages);
        match (standing, antenna, heading, baro_height) {
            (None, Some(antenna), Ok(heading), Ok(baro_height)) => {
                Ok(self.state(averages, &tilt, &antenna, heading, baro_height))
            }
            (standing, antenna, heading, baro_height) => Err(NotAligned {
                standing,
                fix: antenna.is_none(),
                heading: heading.err(),
                baro_sample: baro_height.is_err(),
            }),
        }
    }

    /// Looks whether the vehicle stands, and adds the increment to the averages if it does.
    fn handle_imu(&mut self, end: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        let follows = self.check_imu(end, increment);
        if follows.is_err() {
            self.start_over(Missing::ImuData);
        }
        self.time = None;
        self.standstill.update(increment)?;
        self.time = Some(end);
        if self.standstill.is_still() {
            if self.standing.is_err() {
                let since = Micros(end.0.saturating_sub(increment.interval.0));
                self.standing = Ok(Averages::since(since));
            }
            if let Ok(averages) = &mut self.standing {
                averages.add_increment(increment);
            }
        } else if let Some(movement) = self.standstill.movement() {
            self.standing = Err(Missing::Moving(movement));
        }
        follows
    }

    /// Checks the numbers of an IMU sample, and that it follows on from the one before.
    fn check_imu(&self, end: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        increment.check()?;
        let expected = |start: Micros| Micros(start.0.saturating_add(increment.interval.0));
        match self.time.map(expected) {
            Some(expected) if expected != end => Err(NavError::TimeMismatch { expected, found: end }),
            _ => Ok(()),
        }
    }

    /// Adds the position of a fix to the averages, unless its velocity says that the vehicle moves.
    fn handle_fix(&mut self, measured_at: Micros, fix: &GnssFix) -> Result<(), NavError> {
        fix.check()?;
        if let Some(speed) = speed_beyond_doubt(fix) {
            self.start_over(Missing::MovingByGnss(speed));
        } else if let Some(averages) = self.averages_at(measured_at) {
            averages.add_fix(fix);
        }
        Ok(())
    }

    fn start_over(&mut self, reason: Missing) {
        self.standstill.start_over();
        self.standing = Err(reason);
    }

    /// Where to put a measurement from `measured_at`: nowhere if the vehicle didn't stand then.
    fn averages_at(&mut self, measured_at: Micros) -> Option<&mut Averages> {
        self.standing
            .as_mut()
            .ok()
            .filter(|averages| measured_at >= averages.since)
    }

    /// Levels the vehicle with the mean specific force, which points up at rest (Groves section 5.6.3).
    fn tilt(&self, averages: &Averages) -> Tilt {
        let InsNoise { accel, accel_bias, .. } = self.ins.noise;
        let force = averages.imu.specific_force();
        let (forward, right, down) = (force.si().x, force.si().y, force.si().z);
        let levelled = Rot::from_roll_pitch_heading(RollPitchHeading {
            roll: Angle::new::<radian>(libm::atan2(-right, -down)),
            pitch: Angle::new::<radian>(libm::atan2(forward, libm::hypot(right, down))),
            heading: Angle::default(),
        });
        let averaged = libm::sqrt(averages.variance(accel.si(), accel_bias.si()));
        let sigma = libm::hypot(self.config.biases.accel.value, averaged) / force.si().norm();
        Tilt { levelled, sigma }
    }

    /// The heading that the caller stated, or else that of the magnetometer.
    fn heading(&self, averages: &Averages, tilt: &Tilt) -> Result<StatedHeading, Missing> {
        if let Some(stated) = self.config.heading {
            return Ok(stated);
        }
        let earth = self.ins.magnetic_field.ok_or(Missing::MagneticModel)?;
        let (measured, noise) = averages.field.get().ok_or(Missing::MagSample)?;
        let measured = tilt.levelled * Vec3::<Body, MagneticField>::from_si(measured);
        let noise = libm::sqrt(noise.m11 / averages.field.count);
        let off = FieldSigmas {
            sensor: libm::hypot(self.config.biases.mag.value, noise),
            unmodeled: self.ins.unmodeled_magnetic_field.value,
            tilt: tilt.sigma,
        };
        heading_of(measured, earth, &off)
    }

    /// The mean height that the barometer gives, with its variance. `None` if there is no barometer and none is needed.
    fn baro_height(&self, averages: &Averages) -> Result<Option<(f64, f64)>, Missing> {
        match averages.baro_height.get() {
            Some((height, noise)) => {
                let walked = averages.walked(self.ins.noise.baro_bias.si());
                Ok(Some((height.x, noise.x / averages.baro_height.count + walked)))
            }
            None if self.config.needs_barometer => Err(Missing::BaroSample),
            None => Ok(None),
        }
    }

    /// Puts the parts together.
    fn state(
        &self,
        averages: &Averages,
        tilt: &Tilt,
        antenna: &Antenna,
        heading: StatedHeading,
        baro_height: Option<(f64, f64)>,
    ) -> StartState {
        let AlignmentConfig { biases, .. } = self.config;
        let InsNoise { gyro, gyro_bias, .. } = self.ins.noise;
        let turn = Rot::<Ned, Ned>::from_raw(UnitQuaternion::from_axis_angle(
            &Vector3::z_axis(),
            heading.heading.value,
        ));
        let to_ned = turn * tilt.levelled;
        let attitude = antenna.place.ned_to_ecef() * to_ned;
        let lever_arm = self.ins.gnss_lever_arm;
        // The lever arm along down makes the antenna lower.
        let height = antenna.place.height().value + (to_ned * lever_arm).si().z;
        // A heading that is off turns the part of the Earth's rate that is along the ground.
        let earth_along_ground = earth_rate().norm().value * libm::cos(antenna.place.latitude().value);
        let turned = earth_along_ground * heading.sigma.value;
        let gyro_sigma = libm::hypot(libm::sqrt(averages.variance(gyro.si(), gyro_bias.si())), turned);
        let (baro, baro_sigma) = baro_height.map_or((0.0, biases.baro.value), |(baro_height, variance)| {
            (baro_height - height, libm::sqrt(antenna.covariance.m33 + variance))
        });
        StartState {
            time: averages.end(),
            position: antenna.place.to_ecef() - attitude * lever_arm,
            velocity: Vec3::zeros(),
            attitude,
            biases: StartBiases {
                gyro: averages.imu.rate() - attitude.inverse() * earth_rate(),
                baro: Length::new::<meter>(baro),
                ..StartBiases::default()
            },
            sigmas: StartSigmas {
                // One number holds for every direction, so it must cover the worst one.
                position: Length::new::<meter>(libm::sqrt(antenna.covariance.diagonal().max())),
                velocity: Velocity::new::<meter_per_second>(VELOCITY_SIGMA),
                tilt: Angle::new::<radian>(tilt.sigma),
                heading: heading.sigma,
                accel_bias: biases.accel,
                gyro_bias: AngularVelocity::new::<radian_per_second>(gyro_sigma),
                baro_bias: Length::new::<meter>(baro_sigma),
                mag_bias: biases.mag,
            },
        }
    }
}

/// How a vehicle leans.
struct Tilt {
    /// Its attitude if it headed north.
    levelled: Rot<Body, Ned>,
    /// The standard deviation about north and about east, in radians.
    sigma: f64,
}

/// Where the antenna is.
struct Antenna {
    place: Geodetic,
    /// That of one fix along north, east and down, in m^2.
    covariance: Matrix3<f64>,
}

impl Antenna {
    /// `None` if there was no fix.
    fn from_mean(averages: &Averages) -> Option<Self> {
        let (position, covariance) = averages.antenna.get()?;
        let place = Geodetic::from_ecef(&Vec3::from_si(position)).ok()?;
        Some(Self { place, covariance })
    }
}

/// Says since when the vehicle stands, if that isn't for long enough.
fn too_short(averages: &Averages) -> Option<Missing> {
    let since = averages.since;
    (averages.imu.duration < LEAST_TIME).then_some(Missing::Time { since })
}

/// How far a levelled magnetic field is off, as standard deviations.
struct FieldSigmas {
    /// By the magnetometer's bias and noise on each axis, in teslas.
    sensor: f64,
    /// By fields that aren't modeled, on each axis, in teslas.
    unmodeled: f64,
    /// By the levelling, in radians.
    tilt: f64,
}

/// The heading of a vehicle that would measure the field `levelled` if it headed north, where that of the Earth is
/// `earth`.
fn heading_of(
    levelled: Vec3<Ned, MagneticField>,
    earth: Vec3<Ned, MagneticField>,
    off: &FieldSigmas,
) -> Result<StatedHeading, Missing> {
    let (found, expected) = (levelled.si().xy(), earth.si().xy());
    // A tilt turns a part of the field along down into one along the ground, and the other way round.
    let off_horizontal = libm::hypot(off.sensor, off.tilt * earth.si().z);
    let off_vertical = libm::hypot(off.sensor, off.tilt * expected.norm());
    let sigma = Angle::new::<radian>(libm::hypot(off_horizontal, off.unmodeled) / expected.norm());
    if sigma.value > MOST_UNCERTAIN_HEADING {
        return Err(Missing::HeadingTooUncertain { sigma });
    }
    let stronger = found.norm() - expected.norm();
    let deeper = levelled.si().z - earth.si().z;
    let squares = Vector2::new(stronger / off_horizontal, deeper / off_vertical).norm_squared();
    if squares > MOST_OF_TWO || horizontal(levelled).is_none() {
        return Err(Missing::Disturbed {
            horizontal: MagneticFluxDensity::new::<tesla>(stronger),
            vertical: MagneticFluxDensity::new::<tesla>(deeper),
        });
    }
    // The further the vehicle has turned to the right, the further to the left the field seems to point.
    let heading = Angle::new::<radian>(libm::atan2(found.perp(&expected), found.dot(&expected)));
    Ok(StatedHeading { heading, sigma })
}

/// The speed that a fix gives, if it is more than the uncertainty of its velocity explains.
fn speed_beyond_doubt(fix: &GnssFix) -> Option<Velocity> {
    let (speed, squares) = match &fix.velocity {
        FixVelocity::None => return None,
        FixVelocity::Ground {
            north,
            east,
            covariance,
        } => speed_and_squares(Vector2::new(north.value, east.value), covariance.si())?,
        FixVelocity::Full { velocity, covariance } => {
            let to_ned = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef().inverse();
            speed_and_squares(*(to_ned * *velocity).si(), covariance.si())?
        }
    };
    (squares > MOST_OF_THREE).then(|| Velocity::new::<meter_per_second>(speed))
}

/// The length of `velocity`, and its square in standard deviations.
fn speed_and_squares<const D: usize>(velocity: SVector<f64, D>, covariance: &SMatrix<f64, D, D>) -> Option<(f64, f64)> {
    let whitened = covariance.cholesky()?.l().solve_lower_triangular(&velocity)?;
    Some((velocity.norm(), whitened.norm_squared()))
}

#[cfg(test)]
mod tests {
    use std::string::ToString;
    use std::vec::Vec;

    use nalgebra::Vector3;
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};

    use super::{Alignment, AlignmentConfig, Missing, StatedHeading};
    use crate::{
        AccelBiasWalk, AccelNoise, AngularRate, BaroBiasWalk, BaroSample, BiasSigmas, Body, Covariance, FixVelocity,
        Geodetic, GnssFix, GyroBiasWalk, GyroNoise, ImuIncrement, InsConfig, InsNoise, LatitudeLongitude,
        LinearAcceleration, MagBiasWalk, MagSample, MagneticField, Micros, NavError, Ned, RollPitchHeading, Rot,
        SensorEvent, SensorSample, StartState, Vec3, earth_rate, gravity, standard_atmosphere,
    };

    fn degrees(number: f64) -> Angle {
        Angle::new::<angle::degree>(number)
    }

    fn meters(number: f64) -> Length {
        Length::new::<length::meter>(number)
    }

    fn microteslas(number: f64) -> MagneticFluxDensity {
        MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
    }

    fn place() -> Geodetic {
        let below = LatitudeLongitude {
            latitude: degrees(45.0),
            longitude: degrees(10.0),
        };
        Geodetic::new(below, meters(100.0)).unwrap()
    }

    fn field(north: f64, east: f64, down: f64) -> Vec3<Ned, MagneticField> {
        Vec3::north_east_down::<magnetic_flux_density::microtesla>(north, east, down)
    }

    /// The Earth's field at [`place`], about.
    fn earth_field() -> Vec3<Ned, MagneticField> {
        field(21.0, 1.5, 43.0)
    }

    fn ins() -> InsConfig {
        InsConfig {
            magnetic_field: Some(earth_field()),
            gnss_lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
            ..InsConfig::new(InsNoise {
                accel: AccelNoise::from_si(1e-2),
                gyro: GyroNoise::from_si(1e-3),
                accel_bias: AccelBiasWalk::from_si(1e-4),
                gyro_bias: GyroBiasWalk::from_si(1e-5),
                baro_bias: BaroBiasWalk::from_si(0.1),
                mag_bias: MagBiasWalk::from_si(0.0),
            })
        }
    }

    fn config() -> AlignmentConfig {
        let biases = BiasSigmas {
            accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro: meters(100.0),
            mag: microteslas(1.0),
        };
        AlignmentConfig::new(&ins().noise, biases)
    }

    fn event(measured_at: Micros, sample: SensorSample) -> SensorEvent {
        SensorEvent {
            measured_at,
            available_at: measured_at,
            sample,
        }
    }

    /// A vehicle at [`place`] whose sensors have no noise.
    #[derive(Clone, Copy)]
    struct Vehicle {
        attitude: RollPitchHeading,
        gyro_bias: Vec3<Body, AngularRate>,
        /// How much too high the barometer is.
        baro_bias: Length,
        /// The field that is there, which the alignment may not know of.
        field: Vec3<Ned, MagneticField>,
        /// What moves it.
        push: Vec3<Body, LinearAcceleration>,
        fix_velocity: FixVelocity,
        time: Micros,
    }

    impl Vehicle {
        fn with_attitude(roll: f64, pitch: f64, heading: f64) -> Self {
            Self {
                attitude: RollPitchHeading {
                    roll: degrees(roll),
                    pitch: degrees(pitch),
                    heading: degrees(heading),
                },
                gyro_bias: Vec3::forward_right_down::<angular_velocity::radian_per_second>(1e-3, -2e-3, 5e-4),
                baro_bias: meters(30.0),
                field: earth_field(),
                push: Vec3::zeros(),
                fix_velocity: FixVelocity::Full {
                    velocity: Vec3::zeros(),
                    covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1, 0.2]),
                },
                time: Micros(0),
            }
        }

        fn leaning() -> Self {
            Self::with_attitude(8.5, -3.0, 130.0)
        }

        fn to_ned(self) -> Rot<Body, Ned> {
            Rot::from_roll_pitch_heading(self.attitude)
        }

        /// What the IMU measures over the 10 ms until now.
        fn increment(&self) -> ImuIncrement {
            let to_body = (place().ned_to_ecef() * self.to_ned()).inverse();
            let interval = Micros(10_000);
            let force = self.push - to_body * gravity(&place().to_ecef());
            ImuIncrement {
                angle: (to_body * earth_rate() + self.gyro_bias) * interval.as_time(),
                velocity: force * interval.as_time(),
                interval,
            }
        }

        fn fix(&self) -> GnssFix {
            let attitude = place().ned_to_ecef() * self.to_ned();
            GnssFix {
                position: place().to_ecef() + attitude * ins().gnss_lever_arm,
                position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5, 1.0, 3.0]),
                velocity: self.fix_velocity,
            }
        }

        fn baro(&self) -> BaroSample {
            BaroSample {
                pressure: standard_atmosphere(place().height() + self.baro_bias).unwrap().pressure,
                sigma: Pressure::new::<pressure::pascal>(2.0),
            }
        }

        fn mag(&self) -> MagSample {
            MagSample {
                field: self.to_ned().inverse() * self.field,
                sigma: microteslas(0.5),
            }
        }

        /// Lets the 10 ms until the next IMU sample pass.
        const fn go_on(&mut self) {
            self.time = Micros(self.time.0.saturating_add(10_000));
        }

        /// Lets `alignment` measure for `seconds`: the IMU at 100 Hz, and the others once a second.
        fn measure(&mut self, alignment: &mut Alignment, seconds: u32) {
            for sample in 1..=seconds.checked_mul(100).unwrap() {
                self.go_on();
                let handle = |sample| alignment.handle(&event(self.time, sample)).unwrap();
                [
                    Some(SensorSample::Imu(self.increment())),
                    sample.is_multiple_of(100).then(|| SensorSample::Gnss(self.fix())),
                    sample.is_multiple_of(100).then(|| SensorSample::Baro(self.baro())),
                    sample.is_multiple_of(100).then(|| SensorSample::Mag(self.mag())),
                ]
                .into_iter()
                .flatten()
                .for_each(handle);
            }
        }
    }

    fn alignment() -> Alignment {
        Alignment::new(ins(), config()).unwrap()
    }

    fn aligned(mut vehicle: Vehicle, config: AlignmentConfig) -> Result<StartState, Vec<Missing>> {
        let mut alignment = Alignment::new(ins(), config).unwrap();
        vehicle.measure(&mut alignment, 20);
        alignment.start().map_err(|missing| missing.reasons().collect())
    }

    fn reasons(alignment: &Alignment) -> Vec<Missing> {
        alignment.start().unwrap_err().reasons().collect()
    }

    /// How far the attitude is off, in radians.
    fn turned(start: &StartState, vehicle: &Vehicle) -> f64 {
        let truth = place().ned_to_ecef() * vehicle.to_ned();
        (truth.inverse() * start.attitude).raw().angle()
    }

    #[test]
    fn it_finds_the_state_of_a_vehicle_at_rest() {
        for [roll, pitch, heading] in [
            [0.0, 0.0, 0.0],
            [8.5, 0.0, -110.0],
            [0.0, 15.0, 60.0],
            [-20.0, -30.0, 179.0],
            // On its tail, and on its back.
            [10.0, 89.0, 30.0],
            [180.0, 0.0, 90.0],
        ] {
            let vehicle = Vehicle::with_attitude(roll, pitch, heading);
            let start = aligned(vehicle, config()).unwrap();
            let pose = [roll, pitch, heading];
            assert_eq!(start.time, Micros(20_000_000));
            // Gravity isn't quite square to the ellipsoid.
            assert!(turned(&start, &vehicle) < 1e-5, "{pose:?}: {start:?}");
            let off = (start.position - place().to_ecef()).norm();
            assert!(off < meters(1e-5), "{pose:?}: {off:?}");
            assert_eq!(start.velocity, Vec3::zeros());
            let gyro = (start.biases.gyro - vehicle.gyro_bias).norm().value;
            assert!(gyro < 1e-9, "{pose:?}: {gyro} rad/s");
            let baro = (start.biases.baro - vehicle.baro_bias).abs();
            assert!(baro < meters(1e-3), "{pose:?}: {baro:?}");
            assert_eq!(start.biases.accel, Vec3::zeros());
            assert_eq!(start.biases.mag, Vec3::zeros());
        }
    }

    fn assert_near(found: f64, expected: f64) {
        assert!((found / expected - 1.0).abs() < 2e-3, "{found:e} is not {expected:e}");
    }

    /// Worked out by hand. The vehicle was found to stand after 2 s, so that 18 s are averaged.
    #[test]
    fn every_deviation_is_the_one_of_the_table() {
        let start = aligned(Vehicle::with_attitude(0.0, 0.0, 0.0), config()).unwrap();
        let sigmas = start.sigmas;
        // 1e-2 / sqrt(18) = 2.36e-3 of noise, and 1e-4 * sqrt(18 / 3) = 2.4e-4 of the walk, over 9.806 m/s^2.
        assert_near(sigmas.tilt.value, 0.030_09 / 9.806);
        // sqrt(1^2 + 5^2 + 0.5^2 / 19 + (3.07e-3 * 43)^2) uT over 21.05.
        assert_near(sigmas.heading.value, 5.102 / 21.053);
        assert_near(sigmas.position.value, 3.0);
        assert_near(sigmas.velocity.value, 0.05);
        // The noise, the walk, and the heading's error that turns the Earth's rate of 5.16e-5 rad/s along the ground.
        let turned = 5.102 / 21.053 * 5.156e-5;
        assert_near(
            sigmas.gyro_bias.value,
            (1e-6_f64 / 18.0 + 1e-10 * 6.0 + turned * turned).sqrt(),
        );
        // 2 Pa are 0.168 m. The walk is 0.1 * sqrt(6).
        assert_near(sigmas.baro_bias.value, (9.0 + 0.168_f64.powi(2) / 19.0 + 0.06).sqrt());
        assert_near(sigmas.accel_bias.value, 0.03);
        assert_near(sigmas.mag_bias.value, 1e-6);
    }

    #[test]
    fn it_says_all_that_is_missing_at_every_stage() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        let nothing = [Missing::ImuData, Missing::Fix, Missing::MagSample, Missing::BaroSample];
        assert_eq!(reasons(&alignment), nothing);
        vehicle.measure(&mut alignment, 1);
        // The vehicle isn't said to stand yet, so nothing counts.
        assert_eq!(reasons(&alignment), nothing);
        vehicle.measure(&mut alignment, 2);
        let since = Micros(1_990_000);
        assert_eq!(reasons(&alignment), [Missing::Time { since }]);
        vehicle.measure(&mut alignment, 8);
        assert_eq!(reasons(&alignment), [Missing::Time { since }]);
        vehicle.measure(&mut alignment, 1);
        assert!(alignment.start().is_ok());
    }

    #[test]
    fn a_vehicle_that_is_pushed_starts_over_and_says_so() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        assert!(alignment.start().is_ok());
        vehicle.push = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, 0.0, 0.0);
        vehicle.measure(&mut alignment, 1);
        vehicle.push = Vec3::zeros();
        let [
            Missing::Moving(movement),
            Missing::Fix,
            Missing::MagSample,
            Missing::BaroSample,
        ] = reasons(&alignment)[..]
        else {
            panic!("{:?}", alignment.start());
        };
        assert!(movement.accel_spread > config().limits.accel_spread);
        vehicle.measure(&mut alignment, 5);
        let since = Micros(22_990_000);
        assert_eq!(reasons(&alignment), [Missing::Time { since }]);
        // What was measured before the push is forgotten.
        vehicle.baro_bias = meters(-10.0);
        vehicle.measure(&mut alignment, 1);
        let bias = |alignment: &Alignment| alignment.start().unwrap().biases.baro.value;
        vehicle.push = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, 0.0, 0.0);
        vehicle.measure(&mut alignment, 1);
        vehicle.push = Vec3::zeros();
        vehicle.measure(&mut alignment, 15);
        assert!((bias(&alignment) + 10.0).abs() < 1e-3, "{}", bias(&alignment));
    }

    /// Smooth, straight flight, which no IMU can tell from standing.
    #[test]
    fn a_fix_that_moves_starts_it_over() {
        let north = |speed| Velocity::new::<velocity::meter_per_second>(speed);
        let ground = |speed| FixVelocity::Ground {
            north: north(speed),
            east: north(0.0),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1]),
        };
        let full = |speed| FixVelocity::Full {
            velocity: place().ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(0.0, 0.0, speed),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1, 0.2]),
        };
        // Down, the receiver is less certain.
        for (moves, chance) in [(ground(0.6), ground(0.5)), (full(-1.2), full(-1.0))] {
            let found = aligned(
                Vehicle {
                    fix_velocity: moves,
                    ..Vehicle::leaning()
                },
                config(),
            );
            let missing = found.unwrap_err();
            assert!(matches!(missing[0], Missing::MovingByGnss(_)), "{missing:?}");
            let still = Vehicle {
                fix_velocity: chance,
                ..Vehicle::leaning()
            };
            assert!(aligned(still, config()).is_ok());
        }
    }

    #[test]
    fn a_receiver_that_gives_no_velocity_is_enough() {
        let vehicle = Vehicle {
            fix_velocity: FixVelocity::None,
            ..Vehicle::leaning()
        };
        assert!(aligned(vehicle, config()).is_ok());
    }

    #[test]
    fn a_vehicle_without_a_barometer_aligns_if_nobody_needs_one() {
        let start = |needs_barometer| {
            let config = AlignmentConfig {
                needs_barometer,
                ..config()
            };
            let (mut alignment, mut vehicle) = (Alignment::new(ins(), config).unwrap(), Vehicle::leaning());
            for _ in 0..1_500 {
                vehicle.go_on();
                let samples = [
                    SensorSample::Imu(vehicle.increment()),
                    SensorSample::Gnss(vehicle.fix()),
                    SensorSample::Mag(vehicle.mag()),
                ];
                for sample in samples {
                    alignment.handle(&event(vehicle.time, sample)).unwrap();
                }
            }
            alignment
                .start()
                .map_err(|missing| missing.reasons().collect::<Vec<_>>())
        };
        assert_eq!(start(true), Err([Missing::BaroSample].to_vec()));
        let start = start(false).unwrap();
        assert_eq!(start.biases.baro, meters(0.0));
        assert_eq!(start.sigmas.baro_bias, meters(100.0));
    }

    #[test]
    fn there_is_no_heading_without_a_magnetometer_unless_it_is_stated() {
        let without_field = InsConfig {
            magnetic_field: None,
            ..ins()
        };
        let stated = StatedHeading {
            heading: degrees(131.0),
            sigma: degrees(4.0),
        };
        for (heading, expected) in [
            (None, Err([Missing::MagneticModel].to_vec())),
            (Some(stated), Ok(stated.sigma)),
        ] {
            let config = AlignmentConfig { heading, ..config() };
            let mut vehicle = Vehicle::leaning();
            let mut alignment = Alignment::new(without_field, config).unwrap();
            vehicle.measure(&mut alignment, 600);
            let start = alignment.start().map_err(|missing| missing.reasons().collect());
            assert_eq!(start.clone().map(|start| start.sigmas.heading), expected);
            if let Ok(start) = start {
                assert!((turned(&start, &vehicle) - 1.0_f64.to_radians()).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_stated_heading_beats_the_magnetometer() {
        let stated = StatedHeading {
            heading: degrees(10.0),
            sigma: degrees(4.0),
        };
        let config = AlignmentConfig {
            heading: Some(stated),
            ..config()
        };
        let start = aligned(Vehicle::leaning(), config).unwrap();
        let heading = (place().ned_to_ecef().inverse() * start.attitude)
            .roll_pitch_heading()
            .heading;
        assert!((heading - stated.heading).abs() < degrees(1e-4), "{heading:?}");
    }

    #[test]
    fn there_is_no_heading_near_a_magnetic_pole() {
        let start = |north| {
            let ins = InsConfig {
                magnetic_field: Some(field(north, 0.0, 58.0)),
                ..ins()
            };
            let mut vehicle = Vehicle {
                field: field(north, 0.0, 58.0),
                ..Vehicle::leaning()
            };
            let mut alignment = Alignment::new(ins, config()).unwrap();
            vehicle.measure(&mut alignment, 15);
            alignment
                .start()
                .map_err(|missing| missing.reasons().collect::<Vec<_>>())
        };
        // 5.1 uT over 9.7 and over 9.8 are 30.1 and 29.8 degrees.
        let [Missing::HeadingTooUncertain { sigma }] = start(9.7).unwrap_err()[..] else {
            panic!("{:?}", start(9.7));
        };
        assert!((sigma - degrees(30.15)).abs() < degrees(0.05), "{sigma:?}");
        assert!(start(9.8).unwrap().sigmas.heading < degrees(30.0));
        // There is no direction at all, or none that anybody knows.
        for north in [0.0, 1.0] {
            assert!(matches!(
                start(north).unwrap_err()[..],
                [Missing::HeadingTooUncertain { .. }]
            ));
        }
    }

    #[test]
    fn a_field_that_is_too_strong_or_too_weak_gives_no_heading() {
        let nearby = |north, east, down| {
            let vehicle = Vehicle {
                field: earth_field() + field(north, east, down),
                ..Vehicle::leaning()
            };
            aligned(vehicle, config()).map_err(|missing| match missing[..] {
                [Missing::Disturbed { horizontal, vertical }] => [horizontal, vertical]
                    .map(|strength| (strength.get::<magnetic_flux_density::microtesla>() * 10.0).round() / 10.0),
                _ => panic!("{missing:?}"),
            })
        };
        // The limit is three deviations of 1 uT. The 5 uT that aren't modeled don't widen it.
        assert_eq!(nearby(0.0, 0.0, 3.2).unwrap_err(), [0.0, 3.2]);
        assert_eq!(nearby(0.0, 0.0, -3.2).unwrap_err(), [0.0, -3.2]);
        assert_eq!(nearby(3.2, 0.0, 0.0).unwrap_err(), [3.2, 0.0]);
        assert_eq!(nearby(-3.2, 0.0, 0.0).unwrap_err(), [-3.2, 0.0]);
        assert_eq!(nearby(2.5, 0.0, 2.5).unwrap_err(), [2.5, 2.5]);
        assert!(nearby(0.0, 0.0, 2.9).is_ok());
        // Across the Earth's field, 10 uT turn it by 25 degrees, and make it stronger by 2.9.
        assert!(nearby(0.0, 10.0, 0.0).is_ok());
        assert_eq!(nearby(0.0, 16.0, 0.0).unwrap_err(), [6.3, 0.0]);
    }

    /// The field that is left shows no direction, though its strength is within the limit of a bad magnetometer.
    #[test]
    fn a_field_that_is_cancelled_gives_no_heading() {
        let ins = InsConfig {
            magnetic_field: Some(field(14.0, 0.0, 50.0)),
            ..ins()
        };
        let mut config = config();
        config.biases.mag = microteslas(5.0);
        let missing = |north| {
            let mut vehicle = Vehicle {
                field: field(north, 0.0, 50.0),
                ..Vehicle::leaning()
            };
            let mut alignment = Alignment::new(ins, config).unwrap();
            vehicle.measure(&mut alignment, 15);
            alignment
                .start()
                .map(|_| ())
                .map_err(|missing| missing.reasons().collect::<Vec<_>>())
        };
        assert_eq!(missing(2.1), Ok(()));
        assert!(matches!(missing(1.9).unwrap_err()[..], [Missing::Disturbed { .. }]));
    }

    #[test]
    fn a_measurement_from_before_it_stood_is_left_out() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 2);
        let late = Vehicle {
            baro_bias: meters(500.0),
            ..vehicle
        };
        let sample = SensorSample::Baro(late.baro());
        alignment.handle(&event(Micros(1_900_000), sample)).unwrap();
        vehicle.measure(&mut alignment, 13);
        let bias = alignment.start().unwrap().biases.baro;
        assert!((bias - vehicle.baro_bias).abs() < meters(1e-3), "{bias:?}");
    }

    #[test]
    fn a_gap_in_the_imu_data_starts_it_over() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        let until = Micros(25_000_000);
        alignment
            .handle(&event(vehicle.time, SensorSample::ImuGap { until }))
            .unwrap();
        assert_eq!(reasons(&alignment)[0], Missing::ImuData);
        vehicle.time = until;
        vehicle.measure(&mut alignment, 13);
        assert_eq!(alignment.start().unwrap().time, Micros(38_000_000));
    }

    /// The same as a gap, but nobody said that there is one. This also has times that go backwards.
    #[test]
    fn imu_data_that_do_not_follow_on_start_it_over_and_it_comes_back() {
        for jump in [25_000_000, 3_000_000] {
            let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
            vehicle.measure(&mut alignment, 20);
            let refused = event(Micros(jump), SensorSample::Imu(vehicle.increment()));
            let error = NavError::TimeMismatch {
                expected: Micros(20_010_000),
                found: Micros(jump),
            };
            assert_eq!(alignment.handle(&refused), Err(error));
            assert_eq!(reasons(&alignment)[0], Missing::ImuData);
            vehicle.time = Micros(jump);
            vehicle.measure(&mut alignment, 13);
            assert_eq!(alignment.start().unwrap().time, Micros(jump + 13_000_000));
        }
    }

    #[test]
    fn a_number_that_cannot_be_used_is_refused_and_does_no_harm() {
        let vehicle = Vehicle::leaning();
        let nan = Vector3::repeat(f64::NAN);
        let cases = [
            (
                SensorSample::Gnss(GnssFix {
                    position: Vec3::from_si(nan),
                    ..vehicle.fix()
                }),
                "gnss position",
            ),
            (
                SensorSample::Baro(BaroSample {
                    pressure: Pressure::new::<pressure::pascal>(f64::NAN),
                    ..vehicle.baro()
                }),
                "pressure in the standard atmosphere",
            ),
            (
                SensorSample::Mag(MagSample {
                    field: Vec3::from_si(nan),
                    ..vehicle.mag()
                }),
                "magnetometer field",
            ),
        ];
        let (mut alignment, mut vehicle) = (alignment(), vehicle);
        vehicle.measure(&mut alignment, 20);
        let before = alignment.start();
        for (sample, what) in cases {
            let error = alignment.handle(&event(vehicle.time, sample)).unwrap_err();
            assert_eq!(error, NavError::NonFinite { what });
            assert_eq!(alignment.start(), before);
        }

        // Nobody knows what the vehicle did during an IMU sample that is lost.
        let lost = ImuIncrement {
            angle: Vec3::from_si(nan),
            ..vehicle.increment()
        };
        let lost = event(Micros(20_010_000), SensorSample::Imu(lost));
        assert_eq!(alignment.handle(&lost), Err(NavError::NonFinite { what: "imu" }));
        assert_eq!(reasons(&alignment)[0], Missing::ImuData);
        vehicle.time = Micros(20_010_000);
        vehicle.measure(&mut alignment, 13);
        assert!(alignment.start().is_ok());
    }

    #[test]
    fn a_setting_that_cannot_be_used_is_refused_by_name() {
        let refusal = |ins, config| Alignment::new(ins, config).map(|_| ()).unwrap_err();
        let unmodeled = InsConfig {
            unmodeled_magnetic_field: microteslas(-1.0),
            ..ins()
        };
        let what = "unmodeled magnetic field";
        assert_eq!(refusal(unmodeled, config()), NavError::Invalid { what });
        let bias = AlignmentConfig {
            biases: BiasSigmas {
                mag: microteslas(f64::NAN),
                ..config().biases
            },
            ..config()
        };
        let what = "magnetometer bias sigma";
        assert_eq!(refusal(ins(), bias), NavError::NonFinite { what });
        let stated = |heading, sigma| AlignmentConfig {
            heading: Some(StatedHeading { heading, sigma }),
            ..config()
        };
        let what = "stated heading";
        let error = refusal(ins(), stated(degrees(f64::NAN), degrees(1.0)));
        assert_eq!(error, NavError::NonFinite { what });
        let what = "stated heading sigma";
        let error = refusal(ins(), stated(degrees(1.0), degrees(-1.0)));
        assert_eq!(error, NavError::Invalid { what });
        let limits = AlignmentConfig {
            limits: crate::Movement {
                gyro_mean: AngularVelocity::new::<angular_velocity::radian_per_second>(-1.0),
                ..config().limits
            },
            ..config()
        };
        let what = "standstill gyroscope mean";
        assert_eq!(refusal(ins(), limits), NavError::Invalid { what });
    }

    #[test]
    fn what_is_missing_prints_as_sentences() {
        let vehicle = Vehicle {
            field: earth_field() + field(0.0, 0.0, 20.0),
            ..Vehicle::leaning()
        };
        let (mut alignment, mut vehicle) = (alignment(), vehicle);
        vehicle.measure(&mut alignment, 5);
        assert_eq!(
            alignment.start().unwrap_err().to_string(),
            "the vehicle stands only since 2.0 s; no heading: something nearby disturbs the magnetic field, which is \
             +0.0 uT too strong along the ground and +20.0 uT along down"
        );
    }
}
