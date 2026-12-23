//! The start state of a vehicle at rest.
//!
//! A filter can't find its own start while the vehicle stands. Nothing that it measures shows the heading, and [it
//! grows sure of one all the same](crate::Ins#standing-still). An [`Alignment`] takes the filter's place until the
//! vehicle moves. It averages what the sensors measured in the last 10 s and makes a [`StartState`] of it, or says what
//! is missing.
//!
//! | Part | From | Its deviation |
//! |---|---|---|
//! | Tilt | the mean specific force | the accelerometer's bias, over gravity |
//! | Heading | the mean magnetic field, levelled with the tilt | see [below](#the-heading) |
//! | Position | the mean of the fixes | that of one fix, along the axis where it is largest |
//! | Velocity | zero | 0.1 m/s |
//! | Gyroscope's bias | the mean rate of turn less the Earth's | what is left of the noise, and the walk since |
//! | Barometer's bias | its mean height less that of the fixes | that of the height of one fix |
//! | Accelerometer's and magnetometer's bias | can't be seen at rest, so zero | as told |
//!
//! Some of these are larger than they seem to have to be, on purpose:
//!
//! - **The position isn't as good as the mean of so many fixes.** The errors of real fixes last for minutes, so that
//!   ten in ten seconds are hardly better than one.
//! - **The velocity isn't exactly zero.** GNSS shows [no slower drift](#a-vehicle-that-moves-slowly) than about 0.2 m/s,
//!   and a UKF can't start from a deviation of zero.
//!
//! At rest, a tilt can't be told apart from a bias of the accelerometer, or a heading from one of the magnetometer. So
//! the errors of the two belong together, but the start state has them apart. That does no harm. In 1,600 simulated
//! flights, the mean normalised error squared of the 16 states besides the magnetometer's bias, which should be 16, was
//! 13.7 at the end of the rest and between 16.1 and 16.3 in the minute of flight after it.
//!
//! # A vehicle that moves slowly
//!
//! [`Standstill`] can't see a slow tilt, a slow turn or a drift at a constant speed. So once a second, the newest 5 s are
//! held against the first 5 s after the vehicle came to stand. If gravity, the magnetic field or the position has moved
//! by more than the noise, the walk of the biases and the errors of the fixes explain, or if the mean velocity of the
//! fixes isn't zero, the alignment starts over and [says what it was](Missing). Chance alone does that about once in 20
//! hours, and it costs 12 s.
//!
//! What counts is how far the vehicle has moved, so in the end nothing is too slow to be found. Until then, the start is
//! wrong. In simulation, with the sensors of a small vehicle that shakes, and for movements that began while it stood:
//!
//! | Movement | Found after | How wrong the start was by then |
//! |---|---|---|
//! | A tilt of 0.05 degrees per second | 6.5 s, 8 at most | the tilt by 0.3 degrees |
//! | A tilt of 0.2 degrees per second | 3.4 s, 4 at most | the tilt by 0.6 degrees |
//! | A turn about the vertical of 0.1 degrees per second | 18 s, 24 at most | the gyroscope's bias by 0.1 degrees per second |
//! | A turn about the vertical of 0.3 degrees per second | 7 s, 10 at most | the gyroscope's bias by 0.2 degrees per second |
//!
//! From the first start on, that is 10 s after the vehicle was found to stand, none was wrong because of a tilt that had
//! gone on since then at 0.05 degrees per second or more.
//!
//! **A drift** of 0.2 m/s along the ground, or of 0.4 m/s up or down, shows in the mean velocity of ten fixes in most
//! cases: vehicles that drifted so had a start for 5 % of the time. Half of that only shows when the vehicle is about
//! 12 m from where it came to stand, or 23 m above or below it, because two fixes may be off by as much. Until then the
//! start is wrong by that speed, and by the way that it makes in 5 s.
//!
//! **If the receiver gives no velocity**, only the way shows a drift: 3 m/s at once, 1 m/s after about 17 s and 0.5 m/s
//! after half a minute. If a vehicle could be drifting, let it wait for longer.
//!
//! A bias that changes faster than its [walk](crate::InsNoise) looks the same, as that of a sensor that warms up. If a
//! vehicle starts over again and again although nothing moves it, that walk is set too low.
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
//! [state one](AlignmentConfig::heading). The nose of the vehicle must not point up or down then, because the
//! error of the tilt turns the heading. In simulation, one that was stated without an error was 1 degree off (RMS) with
//! the nose 80 degrees up, 10 at 89 degrees, and useless at 90. The magnetometer doesn't mind.
//!
//! **Near a magnetic pole there is none either.** The limit is a deviation of 30 degrees, which is under 10 uT along
//! the ground with the numbers above. A UKF [has to know its heading to 40](crate::mag#with-an-unscented-filter), and
//! the deviation is worked out for small angles. In truth it is 37 degrees by then.
//!
//! # A disturbed field
//!
//! Before the field is believed, its strength along the ground and along down has to be that of the Earth's within what
//! the magnetometer's bias and noise and the tilt explain. That rejects one good magnetometer in 100. What isn't modeled
//! doesn't count here, because it is what this looks for: with 1 uT of bias, the limit is 3 uT.
//!
//! This finds the steel under a vehicle in most cases, but **not a field that turns the Earth's without making it
//! stronger or weaker.** For every added field up to twice as strong as the Earth's along the ground, there are two such
//! directions along the ground, one to each side. They lie across the Earth's field for a weak one, and more and more
//! against it for a strong one. In simulation, where the Earth's was 21 uT along the ground and the deviation that was stated 14 degrees,
//! this is how often an added field was found, and how far the heading was off (RMS) in the others:
//!
//! | Added | Along the Earth's field, up or down | Across it | In the hidden direction | Any direction along the ground | Any direction in space |
//! |---|---|---|---|---|---|
//! | 5 uT | 98 %, else 2 degrees | 3 %, else 14 | 1 %, else 14 (at 97 degrees to the Earth's) | 59 % | 78 % |
//! | 10 uT | all | 26 %, else 26 | 1 %, else 28 (at 104) | 81 % | 96 % |
//! | 20 uT | all | all | **1 %, else 57** (at 118) | 89 % | 98.7 % |
//! | 30 uT | all | all | **1 %, else 91** (at 135) | 91 % | 99.3 % |
//! | 40 uT | all | all | **1 %, else 144** (at 162, and 22 %, else 178, at 180) | 85 % | 99.1 % |
//! | 50 uT | all | all | there is none | all | all |
//!
//! A field that comes near while the vehicle stands always shows, as [a change](Missing::FieldChanged). But it does so
//! only once: 12 s later the new field is measured like any other.
//!
//! **At a place where the field is disturbed,** move the vehicle away from whatever it is, or state a heading. If neither
//! can be done, say that the magnetometer has a [larger bias](BiasSigmas::mag). That widens the check, and the deviation
//! of the heading with it, so that the start stays honest: where the Earth's field is 21 uT along the ground, a bias of
//! 1, 3, 5 or 8 uT lets 3, 9, 15 or 24 uT along down pass, and states a heading to 14, 16, 19 or 26 degrees. From 9.8 uT
//! on there [is none](Missing::MagBiasTooLarge). The same helps if a vehicle is refused wherever it stands. Then its
//! magnetometer is worse than it is said to be, and a calibration is better.

mod averages;
mod missing;
mod rest;

use core::f64::consts::FRAC_PI_6;

use nalgebra::{Matrix3, UnitQuaternion, Vector2, Vector3};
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
use rest::{Rest, beyond_doubt};

pub use missing::{Missing, NotAligned};

/// How old the newest IMU data may be, so that the vehicle is still said to stand.
const IMU_SILENCE: Micros = Micros(500_000);
/// The deviation of the velocity, in m/s.
const VELOCITY_SIGMA: f64 = 0.1;
/// The largest deviation of a heading, in radians: 30 degrees.
const MOST_UNCERTAIN_HEADING: f64 = FRAC_PI_6;
/// The squares of two independent numbers with a deviation of 1 add up to more than this with a probability of 1 %.
const MOST_OF_TWO: f64 = 9.210_34;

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
    /// How large the biases of the sensors can be. That of the barometer only matters if there is none. The one of the
    /// magnetometer also says how far the field may be off [at a disturbed place](self#a-disturbed-field).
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
/// **It starts over whenever the vehicle moves**, and after a gap in the IMU data. The [module](self#a-vehicle-that-moves-slowly)
/// says which slow movements it finds, and when.
///
/// It remembers one mean per second and sensor, which take about 6 kB, however many samples there are.
///
/// **Ask for the start before anything pushes the vehicle.** A push of 0.5 m/s^2 or more isn't noticed for 0.2 s, and a
/// gentle one for longer: one of 0.2 m/s^2 for up to 0.5 s, and one of 0.1 for up to 3, by when the vehicle goes at
/// 0.3 m/s. In a launch with 50 m/s^2, a start that is asked for after 0.19 s is wrong by 9.5 m/s and 5 degrees.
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
/// let missing = alignment.start(Micros(15_000_000)).unwrap_err();
/// assert_eq!(missing.reasons().collect::<Vec<_>>(), [Missing::Fix]);
/// assert_eq!(missing.to_string(), "no GNSS fix in the last 10 s of its rest");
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
/// let start = alignment.start(Micros(15_000_000))?;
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
    standing: Result<Rest, Missing>,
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
                if let Some(second) = self.second_of(event.measured_at) {
                    second.add_baro(sample)?;
                }
            }
            SensorSample::Mag(sample) => {
                sample.check()?;
                // A heading that is stated doesn't depend on the field, so that may change.
                let asked = self.config.heading.is_none();
                if let Some(second) = self.second_of(event.measured_at).filter(|_| asked) {
                    second.add_mag(sample);
                }
            }
            SensorSample::Airspeed(_) | SensorSample::Range(_) => {}
        }
        Ok(())
    }

    /// The state of the vehicle at the end of the newest IMU data. `now` is the present time on the clock of the events.
    /// It shows whether the IMU still measures. That is [missing](Missing::ImuSilent) after half a second without data,
    /// and any other sensor after 10 s.
    ///
    /// # Errors
    ///
    /// Returns all that is still missing for it, each with its reason. While the vehicle doesn't stand, that is the only
    /// one.
    pub fn start(&self, now: Micros) -> Result<StartState, NotAligned> {
        let rest = self.rest(now).map_err(NotAligned::because)?;
        let averages = rest.newest();
        let tilt = self.tilt(&averages);
        let antenna = Antenna::from_mean(&averages);
        let heading = self.heading(&averages, &tilt);
        let baro_height = self.baro_height(&averages);
        match (rest.doubt(), antenna, heading, baro_height) {
            (None, Some(antenna), Ok(heading), Ok(baro_height)) => {
                Ok(self.state(&averages, &tilt, &antenna, heading, baro_height))
            }
            (standing, antenna, heading, baro_height) => Err(NotAligned {
                standing,
                fix: antenna.is_none(),
                heading: heading.err(),
                baro_sample: baro_height.is_err(),
            }),
        }
    }

    /// What was measured since the vehicle stands, or why it isn't said to stand `now`.
    fn rest(&self, now: Micros) -> Result<&Rest, Missing> {
        let silent = |since: &Micros| now.since(*since).is_some_and(|silence| silence > IMU_SILENCE);
        if let Some(since) = self.time.filter(silent) {
            return Err(Missing::ImuSilent { since });
        }
        self.standing.as_ref().map_err(|reason| *reason)
    }

    /// Looks whether the vehicle stands, and adds the increment to what was measured at rest if it does.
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
                self.standing = Ok(Rest::since(since));
            }
            let rest = self.standing.as_mut().ok();
            if let Some(moved) = rest.and_then(|rest| rest.add_increment(increment, &self.ins.noise)) {
                self.start_over(moved);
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

    /// Adds a fix to what was measured at rest, unless its velocity says that the vehicle moves.
    fn handle_fix(&mut self, measured_at: Micros, fix: &GnssFix) -> Result<(), NavError> {
        fix.check()?;
        let velocity = velocity_along_ned(fix);
        let speed = velocity.and_then(|(velocity, covariance)| beyond_doubt(&velocity, &covariance));
        if let Some(speed) = speed {
            self.start_over(Missing::MovingByGnss(Velocity::new::<meter_per_second>(speed)));
        } else if let Some(second) = self.second_of(measured_at) {
            second.add_fix(fix, velocity);
        }
        Ok(())
    }

    fn start_over(&mut self, reason: Missing) {
        self.standstill.start_over();
        self.standing = Err(reason);
    }

    /// Where to put a measurement from `measured_at`: nowhere if the vehicle didn't stand then.
    fn second_of(&mut self, measured_at: Micros) -> Option<&mut Averages> {
        self.standing.as_mut().ok()?.second_of(measured_at)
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
        let uncertain = libm::sqrt(averages.averaged(accel.si()) + averages.walked(accel_bias.si()));
        let sigma = libm::hypot(self.config.biases.accel.value, uncertain) / force.si().norm();
        Tilt { levelled, sigma }
    }

    /// The heading that the caller stated, or else that of the magnetometer.
    fn heading(&self, averages: &Averages, tilt: &Tilt) -> Result<StatedHeading, Missing> {
        if let Some(stated) = self.config.heading {
            return Ok(stated);
        }
        let earth = self.ins.magnetic_field.ok_or(Missing::MagneticModel)?;
        let (measured, noise) = averages.field.with_covariance().ok_or(Missing::MagSample)?;
        let measured = tilt.levelled * Vec3::<Body, MagneticField>::from_si(measured);
        let off = FieldSigmas {
            sensor: libm::hypot(self.config.biases.mag.value, libm::sqrt(noise.m11)),
            unmodeled: self.ins.unmodeled_magnetic_field.value,
            tilt: tilt.sigma,
        };
        heading_of(measured, earth, &off)
    }

    /// The mean height that the barometer gives, with its variance. `None` if there is no barometer and none is needed.
    fn baro_height(&self, averages: &Averages) -> Result<Option<(f64, f64)>, Missing> {
        match averages.baro_height.with_covariance() {
            Some((height, noise)) => {
                let walked = averages.walked(self.ins.noise.baro_bias.si());
                Ok(Some((height.x, noise.x + walked)))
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
        let gyro_variance = averages.averaged(gyro.si()) + averages.walked(gyro_bias.si()) + turned * turned;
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
                gyro_bias: AngularVelocity::new::<radian_per_second>(libm::sqrt(gyro_variance)),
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
        let (position, covariance) = averages.antenna.with_covariance_of_one()?;
        let place = Geodetic::from_ecef(&Vec3::from_si(position)).ok()?;
        Some(Self { place, covariance })
    }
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
        let with_a_perfect_sensor = libm::hypot(off.tilt * earth.si().z, off.unmodeled) / expected.norm();
        return Err(if with_a_perfect_sensor > MOST_UNCERTAIN_HEADING {
            Missing::FieldTooWeak { sigma }
        } else {
            Missing::MagBiasTooLarge { sigma }
        });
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

/// The velocity of a fix along north, east and down in m/s, with its covariance. `None` if it has none.
fn velocity_along_ned(fix: &GnssFix) -> Option<(Vector3<f64>, Matrix3<f64>)> {
    match &fix.velocity {
        FixVelocity::None => None,
        FixVelocity::Ground {
            north,
            east,
            covariance,
        } => {
            // Down isn't known. As a zero it says nothing, whatever its variance is.
            let mut padded = Matrix3::identity();
            padded.fixed_view_mut::<2, 2>(0, 0).copy_from(covariance.si());
            Some((Vector3::new(north.value, east.value, 0.0), padded))
        }
        FixVelocity::Full { velocity, covariance } => {
            let to_ned = Geodetic::from_ecef(&fix.position).ok()?.ned_to_ecef().inverse();
            Some((*(to_ned * *velocity).si(), *covariance.si()))
        }
    }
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
        LinearAcceleration, MagBiasWalk, MagSample, MagneticField, Micros, NavError, Ned, Position, RollPitchHeading,
        Rot, SensorEvent, SensorSample, StartState, Vec3, earth_rate, gravity, standard_atmosphere,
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

    /// The velocity of a fix, in m/s along north, east and down.
    fn moving_at(north: f64, east: f64, down: f64) -> FixVelocity {
        FixVelocity::Full {
            velocity: place().ned_to_ecef() * Vec3::north_east_down::<velocity::meter_per_second>(north, east, down),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1, 0.2]),
        }
    }

    /// Says of a sample whether its sensor works.
    type Works = fn(&SensorSample) -> bool;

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
        /// How far its fixes are from [`place`].
        offset: Vec3<Ned, Position>,
        fix_velocity: FixVelocity,
        /// Which sensors work.
        works: Works,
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
                offset: Vec3::zeros(),
                fix_velocity: moving_at(0.0, 0.0, 0.0),
                works: |_| true,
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
                position: place().to_ecef() + place().ned_to_ecef() * self.offset + attitude * ins().gnss_lever_arm,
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
                .filter(self.works)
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
        alignment
            .start(vehicle.time)
            .map_err(|missing| missing.reasons().collect())
    }

    /// What is missing now.
    fn reasons(alignment: &Alignment, vehicle: &Vehicle) -> Vec<Missing> {
        let start = alignment.start(vehicle.time);
        start.map_or_else(|missing| missing.reasons().collect(), |_| Vec::new())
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

    /// Worked out by hand. The newest 10 s are averaged, in which each of the slow sensors measured 11 times.
    #[test]
    fn every_deviation_is_the_one_of_the_table() {
        let start = aligned(Vehicle::with_attitude(0.0, 0.0, 0.0), config()).unwrap();
        let sigmas = start.sigmas;
        // 1e-2 / sqrt(10) = 3.16e-3 of noise, and 1e-4 * sqrt(10 / 3) = 1.8e-4 of the walk, over 9.806 m/s^2.
        assert_near(sigmas.tilt.value, 0.030_17 / 9.806);
        // sqrt(1^2 + 5^2 + 0.5^2 / 11 + (3.08e-3 * 43)^2) uT over 21.05.
        assert_near(sigmas.heading.value, 5.103 / 21.053);
        assert_near(sigmas.position.value, 3.0);
        assert_near(sigmas.velocity.value, 0.1);
        // The noise and the walk.
        assert_near(sigmas.gyro_bias.value, (1e-6_f64 / 10.0 + 1e-10 * 10.0 / 3.0).sqrt());
        // 2 Pa are 0.168 m, and the walk is 0.1 * sqrt(10 / 3).
        assert_near(
            sigmas.baro_bias.value,
            (9.0 + 0.168_f64.powi(2) / 11.0 + 0.01 * 10.0 / 3.0).sqrt(),
        );
        assert_near(sigmas.accel_bias.value, 0.03);
        assert_near(sigmas.mag_bias.value, 1e-6);
    }

    /// The settings for an accelerometer with this bias in m/s^2, and a magnetometer with that one in microteslas.
    fn with_biases(accel: f64, mag: f64) -> AlignmentConfig {
        let biases = BiasSigmas {
            accel: Acceleration::new::<acceleration::meter_per_second_squared>(accel),
            mag: microteslas(mag),
            ..config().biases
        };
        AlignmentConfig::new(&ins().noise, biases)
    }

    /// With this bias of the accelerometer the tilt may be off by 0.051 radians, which move 2.19 uT of the field along
    /// down into the one along the ground, and 1.07 uT the other way round.
    #[test]
    fn a_tilt_that_is_off_makes_the_field_uncertain_too() {
        let config = with_biases(0.5, 1.0);
        let nearby = |down| {
            let vehicle = Vehicle {
                field: earth_field() + field(0.0, 0.0, down),
                ..Vehicle::with_attitude(0.0, 0.0, 0.0)
            };
            aligned(vehicle, config)
        };
        let heading = nearby(0.0).unwrap().sigmas.heading;
        assert_near(heading.value, (1.0_f64 + 25.0 + 0.023 + 2.194 * 2.194).sqrt() / 21.053);
        // The square root of 9.21 times 1.012 and 1.074, squared and added.
        assert!(nearby(4.4).is_ok());
        assert!(nearby(4.6).is_err());
    }

    /// A heading that is off by 0.24 radians turns 1.25e-5 rad/s of the Earth's rate, more than the noise of this one.
    #[test]
    fn a_good_gyroscope_is_only_as_good_as_the_heading() {
        let mut ins = ins();
        ins.noise.gyro = GyroNoise::from_si(1e-6);
        ins.noise.gyro_bias = GyroBiasWalk::from_si(1e-8);
        let mut alignment = Alignment::new(ins, config()).unwrap();
        let mut vehicle = Vehicle::with_attitude(0.0, 0.0, 0.0);
        vehicle.measure(&mut alignment, 20);
        let sigma = alignment.start(vehicle.time).unwrap().sigmas.gyro_bias;
        assert_near(sigma.value, 5.103 / 21.053 * 5.156e-5);
    }

    /// The mean over 10 s is as old as their middle, and a bias has gone on since. Its walk over 10 s, times the root of
    /// a third, is more than all else here.
    #[test]
    fn a_bias_that_walks_fast_is_less_certain() {
        let mut ins = ins();
        ins.noise.accel_bias = AccelBiasWalk::from_si(0.05);
        ins.noise.gyro_bias = GyroBiasWalk::from_si(0.01);
        let mut alignment = Alignment::new(ins, config()).unwrap();
        let mut vehicle = Vehicle::with_attitude(0.0, 0.0, 0.0);
        vehicle.measure(&mut alignment, 20);
        let sigmas = alignment.start(vehicle.time).unwrap().sigmas;
        let walked = (10.01_f64 / 3.0).sqrt();
        assert_near(sigmas.gyro_bias.value, 0.01 * walked);
        assert_near(sigmas.tilt.value, (0.05 * walked).hypot(0.030_17) / 9.806);
    }

    #[test]
    fn it_says_all_that_is_missing_at_every_stage() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
        vehicle.measure(&mut alignment, 1);
        // The vehicle isn't said to stand yet, so nothing else counts.
        assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
        vehicle.works = |sample| matches!(sample, SensorSample::Imu(_));
        vehicle.measure(&mut alignment, 2);
        let since = Micros(1_990_000);
        let nothing = [
            Missing::Time { since },
            Missing::Fix,
            Missing::MagSample,
            Missing::BaroSample,
        ];
        assert_eq!(reasons(&alignment, &vehicle), nothing);
        vehicle.works = |_| true;
        vehicle.measure(&mut alignment, 8);
        assert_eq!(reasons(&alignment, &vehicle), [Missing::Time { since }]);
        vehicle.measure(&mut alignment, 1);
        assert!(alignment.start(vehicle.time).is_ok());
    }

    #[test]
    fn a_vehicle_that_is_pushed_starts_over_and_says_so() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 20);
        assert!(alignment.start(vehicle.time).is_ok());
        vehicle.push = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.5, 0.0, 0.0);
        vehicle.measure(&mut alignment, 1);
        vehicle.push = Vec3::zeros();
        let [Missing::Moving(movement)] = reasons(&alignment, &vehicle)[..] else {
            panic!("{:?}", alignment.start(vehicle.time));
        };
        assert!(movement.accel_spread > config().limits.accel_spread);
        vehicle.measure(&mut alignment, 5);
        let since = Micros(22_990_000);
        assert_eq!(reasons(&alignment, &vehicle), [Missing::Time { since }]);
        vehicle.measure(&mut alignment, 7);
        assert_eq!(reasons(&alignment, &vehicle), []);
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
        let rising = |speed: f64| moving_at(0.0, 0.0, -speed);
        let missing_after = |before, fix_velocity, seconds| {
            let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
            vehicle.measure(&mut alignment, before);
            vehicle.fix_velocity = fix_velocity;
            vehicle.measure(&mut alignment, seconds);
            reasons(&alignment, &vehicle)
        };
        let moves = |missing: Vec<Missing>| matches!(missing[..], [Missing::MovingByGnss(_)]);
        // Of one fix, 5.5 deviations are beyond doubt. Down, the receiver is less certain.
        assert!(moves(missing_after(20, ground(0.6), 1)));
        assert!(moves(missing_after(20, rising(1.2), 1)));
        // Of ten, a third of that is enough.
        assert!(moves(missing_after(0, ground(0.18), 12)));
        assert!(moves(missing_after(0, rising(0.36), 12)));
        assert_eq!(missing_after(0, ground(0.17), 30), []);
        assert_eq!(missing_after(0, rising(0.34), 30), []);
    }

    #[test]
    fn a_receiver_that_gives_no_velocity_is_enough() {
        let vehicle = Vehicle {
            fix_velocity: FixVelocity::None,
            ..Vehicle::leaning()
        };
        assert!(aligned(vehicle, config()).is_ok());
    }

    /// Lets `vehicle` measure until something is missing, for at most a minute, and changes it by `change` each second.
    /// Returns what is missing, and when.
    fn first_missing(
        alignment: &mut Alignment,
        vehicle: &mut Vehicle,
        change: impl Fn(&mut Vehicle),
    ) -> (Vec<Missing>, Micros) {
        for _ in 0..60 {
            change(vehicle);
            vehicle.measure(alignment, 1);
            let missing = reasons(alignment, vehicle);
            if !missing.is_empty() {
                return (missing, vehicle.time);
            }
        }
        (Vec::new(), vehicle.time)
    }

    /// The IMU finds none of these, since each step is within its noise. The clock has run for 11 days, which mustn't
    /// matter to the walks of the biases.
    #[test]
    fn a_vehicle_that_moves_slowly_starts_over_and_says_so() {
        let creeps = |fix_velocity, change: fn(&mut Vehicle)| {
            let vehicle = Vehicle {
                fix_velocity,
                time: Micros(1_000_000_000_000),
                ..Vehicle::leaning()
            };
            let (mut alignment, mut vehicle) = (alignment(), vehicle);
            vehicle.measure(&mut alignment, 20);
            assert_eq!(reasons(&alignment, &vehicle), []);
            let began = vehicle.time;
            let (missing, at) = first_missing(&mut alignment, &mut vehicle, change);
            (missing, at.since(began).unwrap())
        };
        // 0.1 degrees per second. Means over 5 s differ by 0.2 degrees at most by chance.
        let (missing, after) = creeps(FixVelocity::None, |vehicle| vehicle.attitude.roll += degrees(0.1));
        assert!(
            matches!(missing[..], [Missing::Tilted(angle)] if angle > degrees(0.2) && angle < degrees(0.35)),
            "{missing:?}"
        );
        assert!(after <= Micros(6_000_000), "{after:?}");
        // One fix may be off by 1.5 m along north, and the differences of two by 12 at most by chance.
        let north = |vehicle: &mut Vehicle| {
            vehicle.offset = vehicle.offset + Vec3::north_east_down::<length::meter>(1.0, 0.0, 0.0);
        };
        let (missing, after) = creeps(FixVelocity::None, north);
        assert!(
            matches!(missing[..], [Missing::Displaced(distance)] if distance > meters(11.7) && distance < meters(13.0)),
            "{missing:?}"
        );
        assert!(after <= Micros(16_000_000), "{after:?}");
        // The means of five samples of 0.5 uT differ by 0.32 uT along each axis, and by 1.75 at most by chance.
        let nearby = |vehicle: &mut Vehicle| vehicle.field = earth_field() + field(0.0, 4.0, 0.0);
        let (missing, after) = creeps(moving_at(0.0, 0.0, 0.0), nearby);
        assert!(
            matches!(missing[..], [Missing::FieldChanged(change)] if change > microteslas(1.75)),
            "{missing:?}"
        );
        assert!(after <= Micros(4_000_000), "{after:?}");
    }

    /// Whoever has sensors that warm up states a larger walk, so that they don't start it over.
    #[test]
    fn the_walk_of_a_bias_explains_a_change() {
        let changes = |ins| {
            let mut alignment = Alignment::new(ins, config()).unwrap();
            let mut vehicle = Vehicle::leaning();
            vehicle.measure(&mut alignment, 20);
            // As much as 0.5 degrees of tilt, and 2 uT.
            vehicle.push = Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.0, 0.085, 0.0);
            vehicle.field = earth_field() + field(0.0, 2.0, 0.0);
            first_missing(&mut alignment, &mut vehicle, |_| {}).0
        };
        let mut warms_up = ins();
        assert!(matches!(changes(warms_up)[..], [Missing::Tilted(_)]));
        warms_up.noise.accel_bias = AccelBiasWalk::from_si(0.01);
        assert!(matches!(changes(warms_up)[..], [Missing::FieldChanged(_)]));
        warms_up.noise.mag_bias = MagBiasWalk::from_si(1e-7);
        assert_eq!(changes(warms_up), []);
    }

    /// A receiver may take minutes to its first fix. What it says then is compared with that.
    #[test]
    fn a_sensor_that_begins_late_shows_a_movement_too() {
        let drifts = |vehicle: &mut Vehicle| {
            vehicle.offset = vehicle.offset + Vec3::north_east_down::<length::meter>(0.5, 0.0, 0.0);
        };
        let turns = |vehicle: &mut Vehicle| vehicle.attitude.heading += degrees(0.2);
        for (creeps, displaced) in [(drifts as fn(&mut Vehicle), true), (turns, false)] {
            let vehicle = Vehicle {
                fix_velocity: FixVelocity::None,
                works: |sample| matches!(sample, SensorSample::Imu(_)),
                ..Vehicle::leaning()
            };
            let (mut alignment, mut vehicle) = (alignment(), vehicle);
            vehicle.measure(&mut alignment, 60);
            vehicle.works = |_| true;
            vehicle.measure(&mut alignment, 12);
            let (missing, _) = first_missing(&mut alignment, &mut vehicle, creeps);
            let named = match missing[..] {
                [Missing::Displaced(_)] => displaced,
                [Missing::FieldChanged(_)] => !displaced,
                _ => false,
            };
            assert!(named, "{missing:?}");
        }
    }

    /// Nothing is said to have moved, so the alignment goes on. But what is long past doesn't count.
    #[test]
    fn the_newest_ten_seconds_count() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        vehicle.measure(&mut alignment, 60);
        vehicle.baro_bias = meters(-10.0);
        vehicle.measure(&mut alignment, 11);
        let bias = alignment.start(vehicle.time).unwrap().biases.baro;
        assert!((bias - vehicle.baro_bias).abs() < meters(1e-3), "{bias:?}");
    }

    #[test]
    fn a_fix_that_is_far_off_holds_it_back_for_ten_seconds() {
        let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
        for (before, long_enough) in [(5, false), (15, true)] {
            vehicle.measure(&mut alignment, before);
            vehicle.offset = Vec3::north_east_down::<length::meter>(0.0, -1_000.0, 0.0);
            vehicle.measure(&mut alignment, 1);
            vehicle.offset = Vec3::zeros();
            if long_enough {
                assert!(matches!(reasons(&alignment, &vehicle)[..], [Missing::FixesDisagree(_)]));
            }
            vehicle.measure(&mut alignment, 9);
            let missing = reasons(&alignment, &vehicle);
            assert!(
                matches!(missing[..], [Missing::FixesDisagree(off)] if (off - meters(1_000.0)).abs() < meters(1.0)),
                "{missing:?}"
            );
            vehicle.measure(&mut alignment, 2);
            let start = alignment.start(vehicle.time).unwrap();
            let off = (start.position - place().to_ecef()).norm();
            assert!(off < meters(1e-5), "{off:?}");
        }
    }

    /// Smooth, straight flight again, but the receiver gives no velocity.
    #[test]
    fn fixes_that_are_far_apart_are_no_start() {
        let vehicle = Vehicle {
            fix_velocity: FixVelocity::None,
            ..Vehicle::leaning()
        };
        let (mut alignment, mut vehicle) = (alignment(), vehicle);
        for _ in 0..60 {
            vehicle.offset = vehicle.offset + Vec3::north_east_down::<length::meter>(20.0, 0.0, 0.0);
            vehicle.measure(&mut alignment, 1);
            assert!(!reasons(&alignment, &vehicle).is_empty(), "{:?}", vehicle.time);
        }
        assert!(matches!(reasons(&alignment, &vehicle)[..], [Missing::FixesDisagree(_)]));
    }

    #[test]
    fn a_sensor_that_stops_is_named() {
        let after_it_stopped = |works, seconds| {
            let (mut alignment, mut vehicle) = (alignment(), Vehicle::leaning());
            vehicle.measure(&mut alignment, 20);
            vehicle.works = works;
            vehicle.measure(&mut alignment, seconds);
            reasons(&alignment, &vehicle)
        };
        let without: [(Works, Missing); 3] = [
            (|sample| !matches!(sample, SensorSample::Gnss(_)), Missing::Fix),
            (|sample| !matches!(sample, SensorSample::Baro(_)), Missing::BaroSample),
            (|sample| !matches!(sample, SensorSample::Mag(_)), Missing::MagSample),
        ];
        for (works, missing) in without {
            assert_eq!(after_it_stopped(works, 9), []);
            assert_eq!(after_it_stopped(works, 12), [missing]);
        }
        let since = Micros(20_000_000);
        let without_imu = |sample: &SensorSample| !matches!(sample, SensorSample::Imu(_));
        assert_eq!(after_it_stopped(without_imu, 1), [Missing::ImuSilent { since }]);
    }

    #[test]
    fn a_vehicle_without_a_barometer_aligns_if_nobody_needs_one() {
        let start = |needs_barometer| {
            let config = AlignmentConfig {
                needs_barometer,
                ..config()
            };
            let vehicle = Vehicle {
                works: |sample| !matches!(sample, SensorSample::Baro(_)),
                ..Vehicle::leaning()
            };
            aligned(vehicle, config)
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
            let start = alignment
                .start(vehicle.time)
                .map_err(|missing| missing.reasons().collect());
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
        let mut vehicle = Vehicle::leaning();
        let mut alignment = Alignment::new(ins(), config).unwrap();
        vehicle.measure(&mut alignment, 20);
        // Nobody asks it now, so it doesn't matter what comes near.
        vehicle.field = field(-60.0, 0.0, 0.0);
        let missing = first_missing(&mut alignment, &mut vehicle, |_| {}).0;
        assert_eq!(missing, []);
        let start = alignment.start(vehicle.time).unwrap();
        let heading = (place().ned_to_ecef().inverse() * start.attitude)
            .roll_pitch_heading()
            .heading;
        assert!((heading - stated.heading).abs() < degrees(1e-4), "{heading:?}");
    }

    /// What is missing, or the deviation of the heading, where `north` microteslas are along the ground.
    fn heading_with(north: f64, config: AlignmentConfig) -> Result<Angle, Vec<Missing>> {
        let ins = InsConfig {
            magnetic_field: Some(field(north, 0.0, 58.0)),
            ..ins()
        };
        let mut vehicle = Vehicle {
            field: field(north, 0.0, 58.0),
            ..Vehicle::leaning()
        };
        let mut alignment = Alignment::new(ins, config).unwrap();
        vehicle.measure(&mut alignment, 15);
        let start = alignment.start(vehicle.time);
        start
            .map(|start| start.sigmas.heading)
            .map_err(|missing| missing.reasons().collect())
    }

    #[test]
    fn there_is_no_heading_near_a_magnetic_pole() {
        // 5.1 uT over 9.6 and over 9.8 are 30.4 and 29.8 degrees, and 5 uT over 9.6 are 29.8.
        for north in [0.0, 1.0, 9.4] {
            let missing = heading_with(north, config()).unwrap_err();
            assert!(
                matches!(missing[..], [Missing::FieldTooWeak { .. }]),
                "{north}: {missing:?}"
            );
        }
        assert!(heading_with(9.8, config()).unwrap() < degrees(30.0));
        // The tilt alone may be off by 0.051 radians here, which turn 3 uT of the field along down.
        let missing = heading_with(10.5, with_biases(0.5, 1.0)).unwrap_err();
        assert!(matches!(missing[..], [Missing::FieldTooWeak { .. }]), "{missing:?}");
    }

    #[test]
    fn a_magnetometer_that_may_be_far_off_shows_no_heading_and_that_is_the_reason() {
        // sqrt(5^2 + 10^2) uT over 21 are 30.5 degrees.
        let missing = heading_with(21.0, with_biases(0.03, 10.0)).unwrap_err();
        let [Missing::MagBiasTooLarge { sigma }] = missing[..] else {
            panic!("{missing:?}");
        };
        assert!((sigma - degrees(30.5)).abs() < degrees(0.05), "{sigma:?}");
        assert!(heading_with(21.0, with_biases(0.03, 9.7)).is_ok());
        // Here the field is weak too, but with a better magnetometer there would be a heading.
        let missing = heading_with(9.8, with_biases(0.03, 3.0)).unwrap_err();
        assert!(matches!(missing[..], [Missing::MagBiasTooLarge { .. }]), "{missing:?}");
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
                .start(vehicle.time)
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
        // The first start, for which everything still counts.
        vehicle.measure(&mut alignment, 10);
        let bias = alignment.start(vehicle.time).unwrap().biases.baro;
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
        assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
        vehicle.time = until;
        vehicle.measure(&mut alignment, 13);
        assert_eq!(alignment.start(vehicle.time).unwrap().time, Micros(38_000_000));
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
            vehicle.time = Micros(jump);
            assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
            vehicle.measure(&mut alignment, 13);
            assert_eq!(alignment.start(vehicle.time).unwrap().time, Micros(jump + 13_000_000));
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
        let before = alignment.start(vehicle.time);
        for (sample, what) in cases {
            let error = alignment.handle(&event(vehicle.time, sample)).unwrap_err();
            assert_eq!(error, NavError::NonFinite { what });
            assert_eq!(alignment.start(vehicle.time), before);
        }

        // Nobody knows what the vehicle did during an IMU sample that is lost.
        let lost = ImuIncrement {
            angle: Vec3::from_si(nan),
            ..vehicle.increment()
        };
        let lost = event(Micros(20_010_000), SensorSample::Imu(lost));
        assert_eq!(alignment.handle(&lost), Err(NavError::NonFinite { what: "imu" }));
        assert_eq!(reasons(&alignment, &vehicle), [Missing::ImuData]);
        vehicle.time = Micros(20_010_000);
        vehicle.measure(&mut alignment, 13);
        assert!(alignment.start(vehicle.time).is_ok());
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
            alignment.start(vehicle.time).unwrap_err().to_string(),
            "the vehicle stands only since 2.0 s; no heading: the magnetic field is +0.0 uT too strong along the ground \
             and +20.0 uT along down, so something nearby disturbs it, or the magnetometer needs a calibration"
        );
    }
}
