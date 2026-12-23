//! What sensors report, as time-stamped events, and where the events come from.
//!
//! Every source of sensor data, whether a recording, a simulator or real hardware, produces
//! [`SensorEvent`]s. Nothing after it needs to know which one it was.

use crate::{GnssFix, ImuIncrement, Micros};

/// One sensor report and its times.
///
/// # Examples
///
/// ```
/// use strapdown::{ImuIncrement, Micros, SensorEvent, SensorSample, Vec3};
///
/// // The first 10 ms of data from an IMU at rest, stamped at the end of the interval.
/// let event = SensorEvent {
///     measured_at: Micros(10_000),
///     available_at: Micros(10_000),
///     sample: SensorSample::Imu(ImuIncrement {
///         angle: Vec3::zeros(),
///         velocity: Vec3::new(0.0, 0.0, -0.0981),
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

    /// The next event, or `None` if there are no more.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`] if the event could not be produced, for example because a file is
    /// damaged.
    fn next(&mut self) -> Result<Option<SensorEvent>, Self::Error>;
}

/// A simulator: a source of sensor events that also takes commands. A recording is not one, so closing a
/// control loop around a recording does not compile.
///
/// Its clock moves only in [`advance`](Self::advance), so that it runs in lockstep with whatever commands
/// it.
pub trait Plant: SensorSource {
    /// What the simulated vehicle is commanded with.
    type Actuators;

    /// Sets the actuators at the time `at`.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`](SensorSource::Error) if the command cannot be used.
    fn command(&mut self, at: Micros, actuators: &Self::Actuators) -> Result<(), Self::Error>;

    /// Simulates up to the time `until`. The events up to then can be taken afterwards.
    ///
    /// # Errors
    ///
    /// Returns [`Self::Error`](SensorSource::Error) if the simulation failed.
    fn advance(&mut self, until: Micros) -> Result<(), Self::Error>;
}
