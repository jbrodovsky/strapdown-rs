//! What sensors report, as time-stamped events, and where the events come from.
//!
//! Every source of sensor data, whether a recording, a simulator or real hardware, produces
//! [`SensorEvent`]s. Nothing after it needs to know which one it was.
//!
//! One that also takes commands is a [`Plant`]. A control loop needs that, and so can't be closed around a
//! recording.

use nalgebra::Matrix3;
use uom::si::f64::{Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};

use crate::error::check_more_than_zero;
use crate::gnss::{is_covariance, is_finite};
use crate::{
    Body, Covariance, Ecef, Frame, Geodetic, GnssFix, ImuIncrement, LinearVelocity, MagneticField, MeasurementKind,
    MeasurementReport, Micros, NavError, Ned, Position, Quantity, Vec3, pressure_height,
};

/// One sensor report and its times.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::velocity;
/// use strapdown::{ImuIncrement, Micros, SensorEvent, SensorSample, Vec3};
///
/// // The first 10 ms of data from an IMU at rest, stamped at the end of the interval.
/// let event = SensorEvent {
///     measured_at: Micros(10_000),
///     available_at: Micros(10_000),
///     sample: SensorSample::Imu(ImuIncrement {
///         angle: Vec3::zeros(),
///         velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.0981),
///         interval: Micros(10_000),
///     }),
/// };
/// assert!(matches!(event.sample, SensorSample::Imu(_)));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorEvent {
    /// When the measurement was valid. An IMU increment is stamped at the end of its interval, and
    /// a gap at its start.
    pub measured_at: Micros,
    /// When the measurement could first be used.
    pub available_at: Micros,
    /// What was measured.
    pub sample: SensorSample,
}

/// What a [`SensorEvent`] carries.
///
/// The enum is `#[non_exhaustive]`: later versions add other sensors.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum SensorSample {
    /// The motion that the IMU measured over an interval.
    Imu(ImuIncrement),
    /// The same from one more IMU of the vehicle, along the axes of the [body](crate::Body) and not
    /// [its own](SpareImuSample#axes).
    ///
    /// A [`RedundantIns`](crate::RedundantIns) navigates by all of them. Any other estimator goes by
    /// [`Imu`](Self::Imu) alone, and leaves this out.
    SpareImu(SpareImuSample),
    /// There are no IMU data from the time of the event until `until`. This is about the IMU of [`Imu`](Self::Imu), not
    /// about a spare one.
    ImuGap {
        /// When the IMU data resume.
        until: Micros,
    },
    /// A GNSS fix.
    Gnss(GnssFix),
    /// What a barometer read.
    Baro(BaroSample),
    /// What a magnetometer read.
    Mag(MagSample),
    /// What an airspeed sensor read.
    Airspeed(AirspeedSample),
    /// What a downward range finder read.
    Range(RangeSample),
    /// A position from something other than a GNSS receiver.
    Position(PositionFix),
    /// A velocity from something other than a GNSS receiver.
    Velocity(VelocityFix),
    /// How the vehicle moves along its own axes.
    Odometry(OdometrySample),
    /// How fast the vehicle moves through the water.
    WaterSpeed(WaterSpeedSample),
    /// Which way the vehicle points.
    Heading(HeadingFix),
    /// Numbers from a sensor that this library doesn't know.
    Custom(CustomSample),
}

/// Which IMU of a vehicle a sample is from.
///
/// The IMU whose samples come as [`SensorSample::Imu`] is number 0, [`ImuId::FIRST`]. The spare ones have the numbers from
/// 1 on, without holes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ImuId(pub u8);

impl ImuId {
    /// The IMU whose samples come as [`SensorSample::Imu`].
    pub const FIRST: Self = Self(0);
}

/// The motion that a spare IMU measured over an interval.
///
/// # Axes
///
/// **Every IMU of a vehicle has to give its samples along the same axes**, those of the [body](crate::Body). If one is
/// mounted another way round on the board, turn its samples before they go into an estimator or an alignment. Nothing here
/// knows how an IMU is mounted, and a [`RedundantIns`](crate::RedundantIns) takes a healthy one whose axes differ for one
/// that has failed:
///
/// ```
/// use strapdown::uom::si::{angle, velocity};
/// use strapdown::{Body, Frame, ImuId, ImuIncrement, LinearVelocity, Micros, Rot, RotationVector};
/// use strapdown::{SpareImuSample, Vec3};
/// # use strapdown::nalgebra::{UnitQuaternion, Vector3};
///
/// /// The axes of the second IMU, as its data sheet draws them.
/// struct SecondImu;
/// impl Frame for SecondImu {}
///
/// fn second_imu(
///     mounting: Rot<SecondImu, Body>,
///     angle: Vec3<SecondImu, RotationVector>,
///     velocity: Vec3<SecondImu, LinearVelocity>,
///     interval: Micros,
/// ) -> SpareImuSample {
///     let increment = ImuIncrement {
///         angle: mounting * angle,
///         velocity: mounting * velocity,
///         interval,
///     };
///     SpareImuSample { imu: ImuId(1), increment }
/// }
/// # // Its x axis points to the right of the vehicle.
/// # let quarter_turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), core::f64::consts::FRAC_PI_2);
/// # let mounting = Rot::from_raw(quarter_turn);
/// # let angle = Vec3::from_si(Vector3::new(0.0, -0.001, 0.0));
/// # let velocity = Vec3::from_si(Vector3::new(0.0, 0.0, -0.098));
/// # let sample = second_imu(mounting, angle, velocity, Micros(10_000)).increment;
/// # let roll = Vec3::forward_right_down::<angle::radian>(0.001, 0.0, 0.0);
/// # assert!((sample.angle - roll).si().norm() < 1e-12);
/// # let up = Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.098);
/// # assert!((sample.velocity - up).si().norm() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpareImuSample {
    /// Which of them it was: 1 or more.
    pub imu: ImuId,
    /// What it measured, along the axes of the [body](crate::Body).
    pub increment: ImuIncrement,
}

/// The pressure that a barometer read.
///
/// `sigma` in this and the other samples is that of the noise alone, which is independent from one sample to the
/// next. **It leaves out a bias, also one that drifts**: averaging doesn't make that smaller, so a filter has to
/// estimate it or allow for it. An [`Ins`](crate::Ins) estimates those of a barometer and a magnetometer, as
/// [extra states](crate::NavState#extra-states).
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::Pressure;
/// use strapdown::uom::si::{length, pressure};
/// use strapdown::{BaroSample, pressure_height};
///
/// let sample = BaroSample {
///     pressure: Pressure::new::<pressure::hectopascal>(1001.29),
///     sigma: Pressure::new::<pressure::pascal>(1.5),
/// };
/// let height = pressure_height(sample.pressure)?;
/// assert_eq!(height.get::<length::meter>().round(), 100.0);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaroSample {
    /// The static pressure of the air.
    pub pressure: Pressure,
    /// The standard deviation of the noise.
    pub sigma: Pressure,
}

impl BaroSample {
    /// Checks that the pressure is finite, and that the deviation can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        if !self.pressure.is_finite() {
            return Err(NavError::NonFinite {
                what: "barometer pressure",
            });
        }
        check_more_than_zero(self.sigma.value, "barometer sigma")
    }

    /// Whether the pressure is one of the [standard atmosphere](crate::standard_atmosphere), and so has a height.
    pub(crate) fn has_height(&self) -> bool {
        pressure_height(self.pressure).is_ok()
    }
}

/// The magnetic field that a magnetometer read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagSample {
    /// The field along the body axes.
    pub field: Vec3<Body, MagneticField>,
    /// The standard deviation of the noise on each axis, [without a bias](BaroSample).
    pub sigma: MagneticFluxDensity,
}

impl MagSample {
    /// Checks that the field is finite, and that the deviation can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        if !is_finite(self.field.si()) {
            return Err(NavError::NonFinite {
                what: "magnetometer field",
            });
        }
        check_more_than_zero(self.sigma.value, "magnetometer sigma")
    }
}

/// The dynamic pressure that an airspeed sensor read: half the density of the air times the square of the
/// airspeed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirspeedSample {
    /// The dynamic pressure. Noise can make it negative at a low airspeed.
    pub dynamic_pressure: Pressure,
    /// The standard deviation of the noise, [without a bias](BaroSample).
    pub sigma: Pressure,
}

impl AirspeedSample {
    /// Checks that the pressure is finite, and that the deviation can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        if !self.dynamic_pressure.is_finite() {
            return Err(NavError::NonFinite {
                what: "dynamic pressure",
            });
        }
        check_more_than_zero(self.sigma.value, "airspeed sensor sigma")
    }
}

/// The distance to the ground that a range finder read.
///
/// A [`LocalNavigator`](crate::LocalNavigator) fuses it if the [floor](crate::LocalConfig::floor) is level. The other
/// estimators don't use it: it is for whoever controls the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeSample {
    /// The distance along the body's down axis. If the vehicle is tilted, that is more than its height. Noise can
    /// make it negative near the ground.
    pub distance: Length,
    /// The standard deviation of the noise, [without a bias](BaroSample).
    pub sigma: Length,
}

impl RangeSample {
    /// Checks that the distance is finite, and that the deviation can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        check_reading(self.distance.value, self.sigma.value, "range", "range sigma")
    }
}

/// Which source a measurement is from, if it is none of the sensors that this library knows.
///
/// Whoever puts a vehicle together gives each source a number of its own. The numbers mean nothing here. They tell the
/// sources apart in the [reports](crate::MeasurementReport) and in a log.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceId(pub u8);

/// A position from something other than a GNSS receiver: a camera that recognises a place, a match with a map, beacons.
///
/// **Don't pass such a position off as a [`GnssFix`].** If GNSS is jammed, the reports have to show which of the two still
/// fits. If this source is the one that you trust most, say so with [`is_reference`](Self::is_reference).
///
/// Its errors have to be independent from one fix to the next, or the filter becomes too sure of itself. Those of a map
/// often aren't: if it is wrong here, it is as wrong a metre further on. State a larger covariance then, or give fewer
/// fixes. A position that a filter has smoothed with data of the same IMU counts those data twice.
///
/// One that is [rejected](crate::Outcome::Rejected) changes nothing, not even how sure the filter is, unless it is a
/// reference. **But no gate finds a source that drifts away slowly**, by less than the uncertainty that it and the
/// filter state. It pulls the solution along, and good GNSS fixes can then be the ones that look wrong.
///
/// **So whoever has both should decide which goes first**, and leave this out while GNSS is good. An x500 flew for two
/// minutes in simulation with good fixes once a second and another position twice a second, each stated to 1.5 m. When
/// the other one drifted by 0.1 m/s, the vehicle ended 12 to 13 m off in all four flights, and with 0.3 m/s, 32 to 34 m
/// off in three of four. At 1 m/s it was rejected. In a flight where it had drifted by 30 m before GNSS came back, and
/// went on, the filter didn't find back within two minutes.
///
/// If the source finds less than a position, such as a distance or a direction, or if you have what it is worked out
/// from, a [`CustomMeasurement`](crate::CustomMeasurement) loses nothing.
///
/// # Examples
///
/// A match with a map that is good to 20 m along the ground and says nothing of the height:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{
///     Covariance, Geodetic, LatitudeLongitude, Micros, PositionFix, SensorEvent, SensorSample, SourceId, Vec3,
/// };
///
/// const MAP: SourceId = SourceId(1);
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(40.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let event = SensorEvent {
///     measured_at: Micros(10_000),
///     available_at: Micros(250_000),
///     sample: SensorSample::Position(PositionFix {
///         source: MAP,
///         position: place.to_ecef(),
///         // The third is that of the height, which is only a guess here.
///         covariance: Covariance::from_standard_deviations::<length::meter>([20.0, 20.0, 1000.0]),
///         lever_arm: Vec3::zeros(),
///         is_reference: false,
///     }),
/// };
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionFix {
    /// Where it is from.
    pub source: SourceId,
    /// The position along the Earth-fixed axes. [`Geodetic::to_ecef`] gives it.
    ///
    /// On a [local plane](crate::TangentPlane#on-the-earth-or-nowhere-on-it), it has the coordinates of that, and
    /// [`TangentPlane::to_ecef`](crate::TangentPlane::to_ecef) gives it.
    pub position: Vec3<Ecef, Position>,
    /// The covariance of the position along north, east and down there. It must be symmetric and positive definite, with
    /// the [same room for rounding](GnssFix) as that of a GNSS fix.
    ///
    /// **For a source that finds no height, make the deviation along down infinite.** The fix then [has no
    /// height](Self::has_height): the third number of the position and of the covariance only stand in for one. A
    /// [`LocalNavigator`](crate::LocalNavigator) and a [`PlanarNavigator`](crate::PlanarNavigator) take such a fix. An
    /// [`Ins`](crate::Ins) and an [`Alignment`](crate::Alignment) refuse it.
    pub covariance: Covariance<Ned, Position>,
    /// From the point that the state describes to the one whose position this is, along the axes of the IMU data.
    pub lever_arm: Vec3<Body, Position>,
    /// Whether to believe this source rather than the filter if they disagree for long. An [`Ins`](crate::Ins) then lets it
    /// [force its way in](crate::GateConfig#the-ways-back-for-a-reference) as it does GNSS.
    ///
    /// It takes that to bring back a filter that something else has led astray. But a source that is wrong then pulls the
    /// filter away, so set this only for the source that is trusted most at the moment. If several are references, they
    /// share one count of the failures in a row, whatever their [`source`](Self::source).
    ///
    /// A [`PlanarNavigator`](crate::PlanarNavigator) treats every fix like this, whatever is set here. A
    /// [`LocalNavigator`](crate::LocalNavigator) does as an `Ins`. The room that it is in may have nothing better than motion
    /// capture or tags, so set this there for one of them.
    pub is_reference: bool,
}

impl PositionFix {
    /// Whether it says how high the vehicle is: not if the [deviation along down](Self::covariance) is infinite.
    ///
    /// # Examples
    ///
    /// A lidar that scans level, and a map:
    ///
    /// ```
    /// use strapdown::uom::si::length;
    /// use strapdown::{Covariance, PositionFix, SourceId, TangentPlane, Vec3};
    ///
    /// let place = Vec3::north_east_down::<length::meter>(2.0, -1.0, 0.0);
    /// let fix = PositionFix {
    ///     source: SourceId(1),
    ///     position: TangentPlane::local().to_ecef(&place),
    ///     covariance: Covariance::from_standard_deviations::<length::meter>([0.03, 0.03, f64::INFINITY]),
    ///     lever_arm: Vec3::zeros(),
    ///     is_reference: true,
    /// };
    /// assert!(!fix.has_height());
    /// ```
    pub fn has_height(&self) -> bool {
        self.covariance.si().m33 != f64::INFINITY
    }

    /// Checks that the numbers are finite, that the covariance can be one, and that the position has a latitude and a
    /// height.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        check_finite(self.position, "position fix")?;
        check_covariance(&self.covariance, "position fix covariance")?;
        self.check_numbers()?;
        Geodetic::from_ecef(&self.position).map(|_| ())
    }

    /// The same without the latitude, which a position on a local plane doesn't have, and without the height.
    pub(crate) fn check_numbers(&self) -> Result<(), NavError> {
        check_finite(self.position, "position fix")?;
        let covariance = self.covariance.si();
        let covariance = if self.has_height() {
            *covariance
        } else {
            // Only the numbers along the ground are used.
            let mut alone = Matrix3::identity();
            alone
                .fixed_view_mut::<2, 2>(0, 0)
                .copy_from(&covariance.fixed_view::<2, 2>(0, 0));
            alone
        };
        check_covariance(
            &Covariance::<Ned, Position>::from_si(covariance),
            "position fix covariance",
        )?;
        check_finite(self.lever_arm, "position fix lever arm")
    }
}

/// A velocity relative to the Earth from something other than a GNSS receiver, such as a camera that looks at the ground.
///
/// All that [`PositionFix`] says about its source, its errors and GNSS holds for this too, but it can't be a reference: an
/// [`Ins`](crate::Ins) that disagrees with it only ever rejects it. A source that finds both gives one of each. If it finds the velocity along the axes of the vehicle, don't turn it with the attitude of the solution,
/// because the filter wouldn't know of the error of that: use a [`CustomMeasurement`](crate::CustomMeasurement).
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::velocity;
/// use strapdown::{Covariance, SensorSample, SourceId, Vec3, VelocityFix};
///
/// let sample = SensorSample::Velocity(VelocityFix {
///     source: SourceId(2),
///     velocity: Vec3::north_east_down::<velocity::meter_per_second>(12.0, -3.0, 0.5),
///     covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.3, 0.3, 0.5]),
///     lever_arm: Vec3::zeros(),
/// });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityFix {
    /// Where it is from.
    pub source: SourceId,
    /// The velocity along north, east and down where the vehicle is.
    pub velocity: Vec3<Ned, LinearVelocity>,
    /// The covariance of the velocity along the same axes. It must be symmetric and positive definite, with the
    /// [same room for rounding](GnssFix) as that of a GNSS fix.
    pub covariance: Covariance<Ned, LinearVelocity>,
    /// From the point that the state describes to the one whose velocity this is, along the axes of the IMU data.
    pub lever_arm: Vec3<Body, Position>,
}

impl VelocityFix {
    /// Checks that the numbers are finite and that the covariance can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        check_finite(self.velocity, "velocity fix")?;
        check_covariance(&self.covariance, "velocity fix covariance")?;
        check_finite(self.lever_arm, "velocity fix lever arm")
    }
}

/// A number that a sensor read, and how far it may be off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading<Q> {
    /// What it read.
    pub value: Q,
    /// The standard deviation of its error, which is independent from one reading to the next.
    pub sigma: Q,
}

/// How a vehicle moves along its own axes: what wheel encoders, visual odometry, a Doppler log or optical flow show.
///
/// A sensor gives what it measures and leaves the rest `None`. The velocity is relative to the ground, and that of the
/// point that the state describes. [`DifferentialDrive`](crate::DifferentialDrive) makes a sample from the speeds of
/// two wheels.
///
/// Sensors that count or compare over a while give the mean over that time. Stamp such a sample with the middle of it, or with
/// the end if the time is as short as that between two readings of wheel encoders.
///
/// A [`PlanarNavigator`](crate::PlanarNavigator) fuses these. An [`Ins`](crate::Ins) and a
/// [`LocalNavigator`](crate::LocalNavigator) fuse the two speeds and not the turn rate.
///
/// # Examples
///
/// Visual odometry that finds the speed and the turn, on a robot whose wheels don't slide sideways:
///
/// ```
/// use strapdown::uom::si::f64::{AngularVelocity, Velocity};
/// use strapdown::uom::si::{angular_velocity, velocity};
/// use strapdown::{OdometrySample, Reading, SensorSample, SourceId};
///
/// let speed = Velocity::new::<velocity::meter_per_second>;
/// let turning = AngularVelocity::new::<angular_velocity::radian_per_second>;
/// let sample = SensorSample::Odometry(OdometrySample {
///     source: SourceId(3),
///     forward: Some(Reading { value: speed(0.42), sigma: speed(0.02) }),
///     right: Some(Reading { value: speed(0.0), sigma: speed(0.01) }),
///     turn_rate: Some(Reading { value: turning(-0.1), sigma: turning(0.02) }),
/// });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OdometrySample {
    /// Where it is from.
    pub source: SourceId,
    /// The speed along the body's forward axis, negative backwards.
    pub forward: Option<Reading<Velocity>>,
    /// The speed along the body's right axis.
    pub right: Option<Reading<Velocity>>,
    /// How fast the vehicle turns about its down axis relative to the ground: positive to the right.
    pub turn_rate: Option<Reading<AngularVelocity>>,
}

impl OdometrySample {
    /// How many readings there are.
    pub(crate) fn count(&self) -> u8 {
        let there = [self.forward.is_some(), self.right.is_some(), self.turn_rate.is_some()];
        there.into_iter().map(u8::from).fold(0, u8::saturating_add)
    }

    /// Checks that there is a reading, that the numbers are finite, and that the deviations can be some.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let speeds =
            [self.forward, self.right].map(|reading| reading.map(|speed| (speed.value.value, speed.sigma.value)));
        let turn = self.turn_rate.map(|rate| (rate.value.value, rate.sigma.value));
        let mut readings = speeds.into_iter().chain([turn]).flatten().peekable();
        if readings.peek().is_none() {
            return Err(NavError::Invalid {
                what: "odometry: it has no reading",
            });
        }
        readings.try_for_each(|(value, sigma)| check_reading(value, sigma, "odometry", "odometry sigma"))
    }
}

/// How a boat moves through the water along its own axes: what a paddle wheel, a pitot log or a Doppler log that looks at the
/// water shows.
///
/// The water moves too, so this is no speed over the ground. An [`Ins`](crate::Ins) fuses it if its filter has states for the
/// [current](crate::NavState::water_current), as it needs those of the wind for an airspeed. A sensor that measures against
/// the sea floor gives an [`OdometrySample`].
///
/// A sensor gives what it measures and leaves the other one `None`.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::Velocity;
/// use strapdown::uom::si::velocity::knot;
/// use strapdown::{Reading, SensorSample, SourceId, WaterSpeedSample};
///
/// let sample = SensorSample::WaterSpeed(WaterSpeedSample {
///     source: SourceId(4),
///     forward: Some(Reading { value: Velocity::new::<knot>(6.2), sigma: Velocity::new::<knot>(0.2) }),
///     right: None,
/// });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterSpeedSample {
    /// Where it is from.
    pub source: SourceId,
    /// The speed through the water along the body's forward axis, negative backwards.
    pub forward: Option<Reading<Velocity>>,
    /// The speed through the water along the body's right axis.
    pub right: Option<Reading<Velocity>>,
}

impl WaterSpeedSample {
    /// How many readings there are.
    pub(crate) fn count(&self) -> u8 {
        u8::from(self.forward.is_some()).saturating_add(u8::from(self.right.is_some()))
    }

    /// Checks that there is a reading, that the numbers are finite, and that the deviations can be some.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let mut readings = [self.forward, self.right].into_iter().flatten().peekable();
        if readings.peek().is_none() {
            return Err(NavError::Invalid {
                what: "water speed: it has no reading",
            });
        }
        readings.try_for_each(|speed| {
            check_reading(speed.value.value, speed.sigma.value, "water speed", "water speed sigma")
        })
    }
}

/// The numbers of a sensor that this library doesn't know, such as the distance to a beacon and the number of the beacon.
///
/// An [`Ins`](crate::Ins) that takes a type of [`CustomMeasurement`](crate::CustomMeasurement) makes one of these numbers with
/// [`CustomMeasurement::from_sample`](crate::CustomMeasurement::from_sample). So such a sensor can go where all others do:
/// through a wrapper such as a [`HeadingSearch`](crate::HeadingSearch), into a log, and into a replay. Everything else reports it
/// as [unused](crate::Outcome::Unused) or passes over it.
///
/// What the numbers mean is between the driver of the sensor and that measurement. Whoever shares them should say their units.
///
/// # Examples
///
/// ```
/// use strapdown::{CustomSample, SensorSample, SourceId};
///
/// // The number of a beacon, the distance to it in metres, and the deviation of that.
/// let sample = CustomSample::new(SourceId(1), &[3.0, 412.5, 2.0]).unwrap();
/// assert_eq!(sample.values(), [3.0, 412.5, 2.0]);
/// let sample = SensorSample::Custom(sample);
/// # let _ = sample;
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CustomSample {
    source: SourceId,
    /// Those from `count` on are zero.
    values: [f64; Self::MOST_VALUES],
    count: u8,
}

impl CustomSample {
    /// How many numbers one can have.
    pub const MOST_VALUES: usize = 8;

    /// The numbers that `source` measured. `None` if there are more than [`MOST_VALUES`](Self::MOST_VALUES).
    pub fn new(source: SourceId, values: &[f64]) -> Option<Self> {
        let mut all = [0.0; Self::MOST_VALUES];
        all.get_mut(..values.len())?.copy_from_slice(values);
        let count = u8::try_from(values.len()).ok()?;
        Some(Self {
            source,
            values: all,
            count,
        })
    }

    /// Where it is from.
    pub const fn source(&self) -> SourceId {
        self.source
    }

    /// The numbers.
    pub fn values(&self) -> &[f64] {
        self.values.get(..usize::from(self.count)).unwrap_or(&self.values)
    }

    /// What an estimator that doesn't know it reports on it.
    pub(crate) const fn unused(&self, measured_at: Micros) -> MeasurementReport {
        MeasurementReport::unused(measured_at, MeasurementKind::Custom(self.source), self.count)
    }
}

/// Which way a vehicle points, from something that sees it or that it sees: motion capture, a tag of known place, two
/// GNSS antennas.
///
/// Motion capture and tags find the position too. Give that as a [`PositionFix`] with the same stamp and source.
///
/// A [`PlanarNavigator`](crate::PlanarNavigator) and a [`LocalNavigator`](crate::LocalNavigator) fuse these, and an
/// [`Alignment`](crate::Alignment) can [start from them](crate::HeadingOrigin::Other). An [`Ins`](crate::Ins) doesn't
/// use them yet, and reports them as [unused](crate::Outcome::Unused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadingFix {
    /// Where it is from.
    pub source: SourceId,
    /// Where the body's forward axis points, from north towards east.
    pub heading: Angle,
    /// The standard deviation of its error, which is independent from one fix to the next.
    pub sigma: Angle,
}

impl HeadingFix {
    /// Checks that the numbers are finite and that the deviation can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        check_reading(self.heading.value, self.sigma.value, "heading fix", "heading fix sigma")
    }
}

/// Checks that `value` is finite and that `sigma` can be its deviation. An error calls them these names.
fn check_reading(value: f64, sigma: f64, name: &'static str, sigma_name: &'static str) -> Result<(), NavError> {
    if !value.is_finite() {
        return Err(NavError::NonFinite { what: name });
    }
    check_more_than_zero(sigma, sigma_name)
}

/// Checks that `vector` holds no NaN and no infinity. An error calls it `what`.
pub(crate) fn check_finite<F: Frame, Q: Quantity>(vector: Vec3<F, Q>, what: &'static str) -> Result<(), NavError> {
    if is_finite(vector.si()) {
        Ok(())
    } else {
        Err(NavError::NonFinite { what })
    }
}

/// Checks that `covariance` is finite and can be one. An error calls it `what`.
pub(crate) fn check_covariance<Q: Quantity>(
    covariance: &Covariance<Ned, Q>,
    what: &'static str,
) -> Result<(), NavError> {
    if !is_finite(covariance.si()) {
        return Err(NavError::NonFinite { what });
    }
    if !is_covariance(covariance.si()) {
        return Err(NavError::Invalid { what });
    }
    Ok(())
}

/// Something that produces sensor events, such as a recording or a simulator.
///
/// # Examples
///
/// ```
/// use strapdown::{Micros, SensorEvent, SensorSample, SensorSource};
///
/// /// Reports one gap, and then ends.
/// struct Silence(Option<SensorEvent>);
///
/// impl SensorSource for Silence {
///     type Error = core::convert::Infallible;
///
///     fn next(&mut self) -> Result<Option<SensorEvent>, Self::Error> {
///         Ok(self.0.take())
///     }
/// }
///
/// let mut source = Silence(Some(SensorEvent {
///     measured_at: Micros(0),
///     available_at: Micros(0),
///     sample: SensorSample::ImuGap { until: Micros(1_000_000) },
/// }));
/// assert!(source.next()?.is_some());
/// assert!(source.next()?.is_none());
/// # Ok::<(), core::convert::Infallible>(())
/// ```
pub trait SensorSource {
    /// Why the next event could not be produced.
    type Error;

    /// The next event, or `None` if there are no more. For a [`Plant`], that means no more for now: others can
    /// come after the next [`advance`](Plant::advance).
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if the event could not be produced, for example because a file is
    /// damaged.
    fn next(&mut self) -> Result<Option<SensorEvent>, Self::Error>;
}

/// A source of sensor data that also takes commands: a simulator, or a real vehicle.
///
/// A control loop takes the events that are available, works out a command from them, gives it, and lets time pass.
/// Then it starts again.
///
/// # Examples
///
/// A loop that flies whatever it is given, and leaves what to do to `decide`:
///
/// ```
/// use strapdown::{Micros, Plant, SensorEvent};
///
/// fn fly<P: Plant>(
///     plant: &mut P,
///     mut decide: impl FnMut(&SensorEvent) -> P::Actuators,
///     times: impl Iterator<Item = Micros>,
/// ) -> Result<(), P::Error> {
///     for time in times {
///         while let Some(event) = plant.next()? {
///             plant.command(&decide(&event))?;
///         }
///         plant.advance(time)?;
///     }
///     Ok(())
/// }
/// ```
///
/// A recording can't be flown, since nothing that is done now changes what it reports. It is a [`SensorSource`]
/// and no plant, so this doesn't compile:
///
/// ```compile_fail,E0277
/// use strapdown::{Micros, Plant, SensorEvent, SensorSource};
///
/// struct Recording;
///
/// impl SensorSource for Recording {
///     type Error = core::convert::Infallible;
///
///     fn next(&mut self) -> Result<Option<SensorEvent>, Self::Error> {
///         Ok(None)
///     }
/// }
///
/// fn fly<P: Plant>(plant: &mut P) -> Result<(), P::Error> {
///     while let Some(_) = plant.next()? {}
///     plant.advance(Micros(1_000))
/// }
///
/// fly(&mut Recording);
/// ```
pub trait Plant: SensorSource {
    /// What the actuators can be told to do.
    type Actuators;

    /// Tells the actuators what to do from the plant's present time on, until the next command.
    ///
    /// To allow for the time that it takes to work out a command, let that time pass first.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`](SensorSource::Error) if the command could not be given.
    fn command(&mut self, actuators: &Self::Actuators) -> Result<(), Self::Error>;

    /// Lets time pass until `until`. A simulator works out what happens until then, and a real vehicle waits.
    ///
    /// The events that become available on the way come from [`next`](SensorSource::next) afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`](SensorSource::Error) if `until` is in the past, or if something goes wrong before
    /// it. Time may have passed then, up to the moment when it did.
    fn advance(&mut self, until: Micros) -> Result<(), Self::Error>;
}
