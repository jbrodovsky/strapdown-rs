//! The noise of an IMU, from a recording in which it lay still.
//!
//! [`read`] takes the longest stretch of a recording without a gap, and [`ImuNoise::of`] finds the noise of each axis in
//! it. See [`allan`] for how. [`ImuAllan`] has the curves that this is from, and [`points`] reads one that somebody took off
//! the plot in a datasheet. A [`report`] has all of that as JSON.

pub mod points;
pub mod report;

use std::fmt;
use std::path::{Path, PathBuf};

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Time};
use strapdown::uom::si::{acceleration, angular_velocity, time};
use strapdown::{AccelBiasWalk, AccelNoise, GyroBiasWalk, GyroNoise, ImuIncrement, Micros, SensorSample, SensorSource};

use crate::allan::{self, AllanFit, AllanPoint, Amount, SignalNoise, allan_variance, fit};
use crate::import::{ImportError, imu_of_sensor_logger};
use crate::log::{LogError, LogReader};
use crate::table::table;

/// How far an Allan deviation may be from that of its fit, as a factor, before the sensor can't have been still.
const LARGEST_MISFIT: f64 = 1.4;
/// The names of the axes.
const AXES: [&str; 3] = ["x", "y", "z"];

/// Why the noise could not be found. Every message names the recording.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NoiseError {
    /// The log could not be read.
    #[error(transparent)]
    Log(#[from] LogError),
    /// The folder could not be read.
    #[error(transparent)]
    Import(#[from] ImportError),
    /// There are too few samples in a row.
    #[error(
        "{}: the longest stretch without a gap has {samples} IMU samples, and at least {} are needed",
        path.display(),
        allan::LEAST_SAMPLES
    )]
    TooShort {
        /// The recording.
        path: PathBuf,
        /// How many samples the longest stretch has.
        samples: usize,
    },
    /// A sensor always read the same.
    #[error("{}: the {sensor} reads the same all the time along {axis}", path.display())]
    Constant {
        /// The recording.
        path: PathBuf,
        /// Which of the two it is.
        sensor: &'static str,
        /// The axis.
        axis: &'static str,
    },
    /// A sample isn't a finite number.
    #[error("{}: the {sensor} has a sample along {axis} that isn't a finite number", path.display())]
    NotFinite {
        /// The recording.
        path: PathBuf,
        /// Which of the two it is.
        sensor: &'static str,
        /// The axis.
        axis: &'static str,
    },
    /// The file of points could not be read, or a row isn't a point.
    #[error("{}: {cause}", path.display())]
    Points {
        /// The file.
        path: PathBuf,
        /// What was wrong, with the line.
        cause: csv::Error,
    },
    /// A number of a point isn't finite and more than zero.
    #[error("{}: point {point} has a number that isn't finite and more than zero", path.display())]
    NoPoint {
        /// The file.
        path: PathBuf,
        /// Which point it is, counted from 1.
        point: usize,
    },
    /// The uncertainty of a point is 1 or more, which it can't be as a share of the point.
    #[error("{}: point {point} has an uncertainty of 1 or more. It is a share of the deviation: 0.05 for 5 %", path.display())]
    UncertaintyNotAShare {
        /// The file.
        path: PathBuf,
        /// Which point it is, counted from 1.
        point: usize,
    },
    /// There are too few points for three numbers.
    #[error("{}: there are {points} points, and at least {} are needed", path.display(), allan::LEAST_POINTS)]
    TooFewPoints {
        /// The file.
        path: PathBuf,
        /// How many there are.
        points: usize,
    },
    /// No amounts of the three kinds of noise explain the points.
    #[error("{}: the points have no fit", path.display())]
    NoFit {
        /// The file.
        path: PathBuf,
    },
}

/// What an IMU measured over a stretch of time without a gap, along x, y and z.
#[derive(Clone, Debug, Default)]
pub struct Stretch {
    /// The first specific force and angular rate. The sums are of the differences from these, so that gravity doesn't
    /// round the noise.
    first: Option<(Vector3<f64>, Vector3<f64>)>,
    /// The sums of the specific forces from the first one on, in m/s^2.
    forces: [Vec<f64>; 3],
    /// The sums of the angular rates from the first one on, in rad/s.
    rates: [Vec<f64>; 3],
    duration: Micros,
}

impl Stretch {
    /// How many samples it has.
    pub const fn samples(&self) -> usize {
        // The first sum is before the first sample.
        self.forces[0].len().saturating_sub(1)
    }

    /// Adds a sample. One without a length is left out.
    pub fn push(&mut self, increment: &ImuIncrement) {
        if increment.interval == Micros(0) {
            return;
        }
        let seconds = increment.interval.as_seconds();
        // The means over the interval. So stamps that jitter don't turn gravity into noise.
        let force = increment.velocity.si() / seconds;
        let rate = increment.angle.si() / seconds;
        let (first_force, first_rate) = *self.first.get_or_insert((force, rate));
        let (force, rate) = (force - first_force, rate - first_rate);
        let sums = self.forces.iter_mut().chain(&mut self.rates);
        for (sums, value) in sums.zip(force.iter().chain(rate.iter())) {
            if sums.is_empty() {
                sums.push(0.0);
            }
            sums.push(sums.last().unwrap_or(&0.0) + value);
        }
        self.duration = Micros(self.duration.0.saturating_add(increment.interval.0));
    }
}

/// Collects samples, and keeps the longest stretch without a gap.
#[derive(Default)]
struct Longest {
    longest: Stretch,
    current: Stretch,
}

impl Longest {
    fn end_stretch(&mut self) {
        let ended = std::mem::take(&mut self.current);
        if ended.samples() > self.longest.samples() {
            self.longest = ended;
        }
    }

    fn finish(mut self) -> Stretch {
        self.end_stretch();
        self.longest
    }
}

/// The longest stretch without a gap in `recording`: a folder of the Sensor Logger app, or a [log](crate::log).
///
/// Of a folder, it reads only the files of the gyroscope and the accelerometer, so the recording needs no fix.
///
/// # Errors
///
/// Returns a [`NoiseError`] if the recording cannot be read.
pub fn read(recording: &Path) -> Result<Stretch, NoiseError> {
    let mut stretches = Longest::default();
    if recording.is_dir() {
        for increment in imu_of_sensor_logger(recording)? {
            match increment {
                Some(increment) => stretches.current.push(&increment),
                None => stretches.end_stretch(),
            }
        }
        return Ok(stretches.finish());
    }
    let mut log = LogReader::open(recording)?;
    while let Some((_, mut events)) = log.next_segment()? {
        while let Some(event) = events.next()? {
            match event.sample {
                SensorSample::Imu(increment) => stretches.current.push(&increment),
                SensorSample::ImuGap { .. } => stretches.end_stretch(),
                _ => {}
            }
        }
        stretches.end_stretch();
    }
    Ok(stretches.finish())
}

/// The Allan variance of one axis in SI units, and the noise that it shows.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisAllan {
    /// The curve.
    pub points: Vec<AllanPoint>,
    /// What explains it.
    pub fit: AllanFit,
}

/// The Allan variances of an IMU that lay still.
#[derive(Clone, Debug, PartialEq)]
pub struct ImuAllan {
    /// Those of the accelerometer along x, y and z, in m/s^2.
    pub accel: [AxisAllan; 3],
    /// Those of the gyroscope along x, y and z, in rad/s.
    pub gyro: [AxisAllan; 3],
    /// How long the stretch is that they are from.
    pub duration: Time,
    /// How many samples the stretch has.
    pub samples: usize,
}

/// The noise of one axis of an accelerometer.
pub type AccelAxisNoise = SignalNoise<AccelNoise, Acceleration, AccelBiasWalk>;
/// The noise of one axis of a gyroscope.
pub type GyroAxisNoise = SignalNoise<GyroNoise, AngularVelocity, GyroBiasWalk>;

/// The noise of an IMU along x, y and z.
///
/// It prints as a table, and then as the lines of a [`config`](crate::config) unless there is a
/// [warning](Self::warning).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImuNoise {
    /// That of the accelerometer.
    pub accel: [AccelAxisNoise; 3],
    /// That of the gyroscope.
    pub gyro: [GyroAxisNoise; 3],
    /// How long the stretch is that it is from.
    pub duration: Time,
    /// How many samples the stretch has.
    pub samples: usize,
}

impl ImuAllan {
    /// The curves of `stretch`, which is from `recording`. The errors name that.
    ///
    /// # Errors
    ///
    /// Returns [`NoiseError::TooShort`] for a stretch with fewer than [`allan::LEAST_SAMPLES`] samples,
    /// [`NoiseError::NotFinite`] if a sample isn't a finite number, and [`NoiseError::Constant`] if an axis always reads
    /// the same.
    pub fn of(stretch: &Stretch, recording: &Path) -> Result<Self, NoiseError> {
        let samples = stretch.samples();
        if samples < allan::LEAST_SAMPLES {
            return Err(NoiseError::TooShort {
                path: recording.to_owned(),
                samples,
            });
        }
        let duration = stretch.duration.as_time();
        let interval = duration / samples as f64;
        let along = |sensor, axis, sums: &[f64]| {
            // A sum that isn't finite stays that way to the end.
            if !sums.last().is_some_and(|sum| sum.is_finite()) {
                return Err(NoiseError::NotFinite {
                    path: recording.to_owned(),
                    sensor,
                    axis,
                });
            }
            let points = allan_variance(sums, interval);
            let fit = fit(&points).ok_or_else(|| NoiseError::Constant {
                path: recording.to_owned(),
                sensor,
                axis,
            })?;
            Ok(AxisAllan { points, fit })
        };
        let of = |sensor, [x, y, z]: &[Vec<f64>; 3]| -> Result<_, NoiseError> {
            Ok([along(sensor, "x", x)?, along(sensor, "y", y)?, along(sensor, "z", z)?])
        };
        Ok(Self {
            accel: of("accelerometer", &stretch.forces)?,
            gyro: of("gyroscope", &stretch.rates)?,
            duration,
            samples,
        })
    }

    /// The noise that the curves show.
    pub fn noise(&self) -> ImuNoise {
        ImuNoise {
            accel: self.accel.each_ref().map(|axis| {
                axis.fit.noise().map(
                    AccelNoise::from_si,
                    Acceleration::new::<acceleration::meter_per_second_squared>,
                    AccelBiasWalk::from_si,
                )
            }),
            gyro: self.gyro.each_ref().map(|axis| {
                axis.fit.noise().map(
                    GyroNoise::from_si,
                    AngularVelocity::new::<angular_velocity::radian_per_second>,
                    GyroBiasWalk::from_si,
                )
            }),
            duration: self.duration,
            samples: self.samples,
        }
    }
}

impl ImuNoise {
    /// The noise in `stretch`, which is from `recording`. The errors name that.
    ///
    /// # Errors
    ///
    /// Those of [`ImuAllan::of`].
    pub fn of(stretch: &Stretch, recording: &Path) -> Result<Self, NoiseError> {
        Ok(ImuAllan::of(stretch, recording)?.noise())
    }

    /// The noise of the accelerometer in SI units.
    fn accel_in_si(&self) -> [SignalNoise; 3] {
        self.accel.map(|noise| {
            noise.map(
                AccelNoise::si,
                |instability| instability.get::<acceleration::meter_per_second_squared>(),
                AccelBiasWalk::si,
            )
        })
    }

    /// The noise of the gyroscope in SI units.
    fn gyro_in_si(&self) -> [SignalNoise; 3] {
        self.gyro.map(|noise| {
            noise.map(
                GyroNoise::si,
                |instability| instability.get::<angular_velocity::radian_per_second>(),
                GyroBiasWalk::si,
            )
        })
    }

    /// Each axis with its name.
    fn axes(&self) -> impl Iterator<Item = (String, SignalNoise)> {
        let named = |sensor: &'static str, noises: [SignalNoise; 3]| {
            AXES.into_iter()
                .zip(noises)
                .map(move |(axis, noise)| (format!("{sensor} {axis}"), noise))
        };
        named("accelerometer", self.accel_in_si()).chain(named("gyroscope", self.gyro_in_si()))
    }

    /// A warning if the signals aren't those of a sensor that lies still. The numbers then mean nothing.
    pub fn warning(&self) -> Option<String> {
        let (name, misfit) = self
            .axes()
            .filter_map(|(name, noise)| Some((name, noise.misfit?)))
            .max_by(|(_, one), (_, other)| one.size().total_cmp(&other.size()))?;
        (misfit.size() > LARGEST_MISFIT).then(|| {
            format!(
                "the sensor moved or vibrated, or its temperature changed, so these numbers don't describe its noise: \
                 for the {name}, averages over {:.3} s differ by {:.2} times what they would for a sensor that lies still",
                misfit.time.get::<time::second>(),
                misfit.factor
            )
        })
    }
}

/// Like `2.00e-3 ± 0.4 %`, or `< 2.00e-3`.
pub(crate) fn cell(amount: Amount) -> String {
    match amount {
        Amount::Found { value, uncertainty } => format!("{value:.2e} ± {:.1} %", 100.0 * uncertainty),
        Amount::Below(limit) => format!("< {limit:.2e}"),
    }
}

/// The line of a config that sets `key` to the largest of the `amounts` that were found. If none was found, it is a comment that says so.
fn setting(key: &str, amounts: [Amount; 3]) -> String {
    let found = amounts.into_iter().filter_map(Amount::found).reduce(f64::max);
    let limit = amounts.into_iter().map(Amount::at_most).fold(0.0, f64::max);
    found.map_or_else(
        || format!("# {key}: under {limit:.2e}, too little for a recording of this length to show"),
        |value| format!("{key} = {value:.2e}"),
    )
}

impl fmt::Display for ImuNoise {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seconds = self.duration.get::<time::second>();
        let rate = self.samples as f64 / seconds;
        writeln!(f, "The longest stretch without a gap: {seconds:.0} s at {rate:.1} Hz\n")?;
        let rows: Vec<_> = self
            .axes()
            .map(|(name, noise)| [name, cell(noise.white), cell(noise.instability), cell(noise.walk)])
            .collect();
        let headings = [
            "m/s^2 and rad/s",
            "noise, 1/sqrt(Hz)",
            "bias instability",
            "bias walk, 1/sqrt(s)",
        ];
        write!(f, "{}", table(headings, &rows))?;
        if self.warning().is_some() {
            return Ok(());
        }
        writeln!(
            f,
            "\n# For an estimator in a config file: the largest of the three axes."
        )?;
        let (accel, gyro) = (self.accel_in_si(), self.gyro_in_si());
        let white = |noise: SignalNoise| noise.white;
        let walk = |noise: SignalNoise| noise.walk;
        writeln!(f, "{}", setting("accel_noise_m_s2_per_sqrt_hz", accel.map(white)))?;
        writeln!(f, "{}", setting("gyro_noise_rad_s_per_sqrt_hz", gyro.map(white)))?;
        writeln!(f, "{}", setting("accel_bias_walk_m_s2_per_sqrt_s", accel.map(walk)))?;
        writeln!(f, "{}", setting("gyro_bias_walk_rad_s_per_sqrt_s", gyro.map(walk)))
    }
}
