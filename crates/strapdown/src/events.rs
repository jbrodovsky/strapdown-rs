//! What sensors report, as time-stamped events, and where the events come from.
//!
//! Every source of sensor data, whether a recording, a simulator or real hardware, produces
//! [`SensorEvent`]s. Nothing after it needs to know which one it was.
//!
//! One that also takes commands is a [`Plant`]. A control loop needs that, and so can't be closed around a
//! recording.

use uom::si::f64::{Length, MagneticFluxDensity, Pressure};

use crate::error::check_more_than_zero;
use crate::gnss::is_finite;
use crate::{Body, GnssFix, ImuIncrement, MagneticField, Micros, NavError, Vec3, pressure_height};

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
    /// There are no IMU data from the time of the event until `until`.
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
    /// Checks that the pressure has a height, and that the deviation can be one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        pressure_height(self.pressure)?;
        check_more_than_zero(self.sigma.value, "barometer sigma")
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

/// The distance to the ground that a range finder read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeSample {
    /// The distance along the body's down axis. If the vehicle is tilted, that is more than its height. Noise can
    /// make it negative near the ground.
    pub distance: Length,
    /// The standard deviation of the noise, [without a bias](BaroSample).
    pub sigma: Length,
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
