//! What to fly, where to start and how finely to step.

use std::path::PathBuf;
use std::time::Duration;

use strapdown::{Body, Geodetic, Micros, Ned, Rot, Vec3};

use crate::JsbSimError;

/// Where and how the aircraft starts. It is not turning relative to the Earth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    /// The position of the centre of gravity. The height is above the ellipsoid, which is also where
    /// JSBSim puts the ground.
    pub position: Geodetic,
    /// The rotation from the body axes (forward, right, down) to north, east and down.
    pub attitude: Rot<Body, Ned>,
    /// The velocity relative to the Earth, in m/s along north, east and down.
    pub velocity: Vec3<Ned>,
}

impl Start {
    /// Checks that every number is finite.
    fn check(&self) -> Result<(), JsbSimError> {
        let position = self.position.to_ecef();
        let numbers = position
            .raw()
            .iter()
            .chain(self.velocity.raw().iter())
            .chain(self.attitude.raw().coords.iter());
        if numbers.into_iter().all(|number| number.is_finite()) {
            Ok(())
        } else {
            Err(JsbSimError::NonFinite { what: "start" })
        }
    }
}

/// Which aircraft JSBSim flies.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Aircraft {
    /// The small electric aeroplane that comes with this crate, under this crate's licence. It cruises at
    /// 18 m/s, weighs 3 kg and is no real aeroplane.
    #[default]
    Trainer,
    /// An aircraft of your own, or one that came with JSBSim. **Check its licence**: many of those that
    /// come with JSBSim are under the GPL or don't name a licence.
    Installed {
        /// The folder that holds JSBSim's `aircraft`, `engine` and `systems` folders.
        root: PathBuf,
        /// The name of the aircraft's folder within `aircraft`, and of its file.
        name: String,
    },
}

/// The settings of a [`JsbSim`](crate::JsbSim).
///
/// # Examples
///
/// ```
/// use strapdown::{Geodetic, Micros, Rot, Vec3};
/// use strapdown_jsbsim::{Config, Start};
///
/// let start = Start {
///     position: Geodetic::from_degrees(45.0, 10.0, 300.0),
///     attitude: Rot::identity(),
///     velocity: Vec3::new(18.0, 0.0, 0.0),
/// };
/// let config = Config::builder(start).imu_interval(Micros(5_000)).build()?;
/// assert_eq!(config.physics_step(), Micros(2_500));
/// # Ok::<(), strapdown_jsbsim::JsbSimError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    start: Start,
    aircraft: Aircraft,
    program: PathBuf,
    physics_step: Micros,
    imu_interval: Micros,
    answer_timeout: Duration,
}

impl Config {
    /// Settings that start at `start` and are otherwise the defaults: the [`Trainer`](Aircraft::Trainer),
    /// the program `jsbsim`, a physics step of 2.5 ms, an IMU sample every 10 ms and 10 s for an answer.
    pub fn builder(start: Start) -> ConfigBuilder {
        ConfigBuilder {
            config: Self {
                start,
                aircraft: Aircraft::default(),
                program: PathBuf::from("jsbsim"),
                physics_step: Micros(2_500),
                imu_interval: Micros(10_000),
                answer_timeout: Duration::from_secs(10),
            },
        }
    }

    /// Where and how the aircraft starts.
    pub const fn start(&self) -> &Start {
        &self.start
    }

    /// The aircraft.
    pub const fn aircraft(&self) -> &Aircraft {
        &self.aircraft
    }

    /// The JSBSim program.
    pub const fn program(&self) -> &PathBuf {
        &self.program
    }

    /// The length of JSBSim's integration step.
    pub const fn physics_step(&self) -> Micros {
        self.physics_step
    }

    /// The time from one IMU sample to the next.
    pub const fn imu_interval(&self) -> Micros {
        self.imu_interval
    }

    /// How long JSBSim may take to start, and then for each step.
    pub const fn answer_timeout(&self) -> Duration {
        self.answer_timeout
    }

    /// Checks what [`ConfigBuilder::build`] promises.
    fn check(&self) -> Result<(), JsbSimError> {
        self.start.check()?;
        // From 1 on, JSBSim reads the number as a rate.
        if !(1..1_000_000).contains(&self.physics_step.0) {
            return Err(JsbSimError::Invalid { what: "physics step" });
        }
        let whole = self.imu_interval.0.checked_rem(self.physics_step.0) == Some(0);
        if self.imu_interval == Micros(0) || !whole {
            return Err(JsbSimError::Invalid { what: "IMU interval" });
        }
        if self.answer_timeout.is_zero() {
            return Err(JsbSimError::Invalid { what: "answer timeout" });
        }
        Ok(())
    }
}

/// Makes a [`Config`]. See [`Config::builder`] for the defaults.
#[derive(Clone, Debug)]
#[must_use]
pub struct ConfigBuilder {
    config: Config,
}

impl ConfigBuilder {
    /// Sets the aircraft.
    pub fn aircraft(mut self, aircraft: Aircraft) -> Self {
        self.config.aircraft = aircraft;
        self
    }

    /// Sets the JSBSim program: a path, or a name to look up in `PATH`. It can be the `jsbsim` command of
    /// the Python package or the `JSBSim` executable.
    pub fn program(mut self, program: impl Into<PathBuf>) -> Self {
        self.config.program = program.into();
        self
    }

    /// Sets the length of JSBSim's integration step.
    pub const fn physics_step(mut self, step: Micros) -> Self {
        self.config.physics_step = step;
        self
    }

    /// Sets the time from one IMU sample to the next.
    pub const fn imu_interval(mut self, interval: Micros) -> Self {
        self.config.imu_interval = interval;
        self
    }

    /// Sets how long JSBSim may take to start, and then for each step.
    pub const fn answer_timeout(mut self, timeout: Duration) -> Self {
        self.config.answer_timeout = timeout;
        self
    }

    /// The settings.
    ///
    /// # Errors
    ///
    /// Returns [`JsbSimError::NonFinite`] if the start holds a NaN or an infinity, and
    /// [`JsbSimError::Invalid`] if the physics step is zero or not below 1 s, if the IMU interval is zero
    /// or not a whole number of physics steps, or if the timeout is zero.
    pub fn build(self) -> Result<Config, JsbSimError> {
        self.config.check()?;
        Ok(self.config)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::Duration;

    use strapdown::{Geodetic, Micros, Rot, Vec3};

    use super::{Config, Start};
    use crate::JsbSimError;

    pub(crate) fn start() -> Start {
        Start {
            position: Geodetic::from_degrees(45.0, 10.0, 300.0),
            attitude: Rot::identity(),
            velocity: Vec3::new(18.0, 0.0, 0.0),
        }
    }

    #[test]
    fn times_that_do_not_fit_are_refused() {
        let build = |step, interval| {
            Config::builder(start())
                .physics_step(Micros(step))
                .imu_interval(Micros(interval))
                .build()
        };
        assert!(build(2_500, 10_000).is_ok());
        for (step, interval, wrong) in [
            (0, 10_000, "physics step"),
            (1_000_000, 1_000_000, "physics step"),
            (3_000, 10_000, "IMU interval"),
            (2_500, 0, "IMU interval"),
        ] {
            let result = build(step, interval);
            assert!(
                matches!(result, Err(JsbSimError::Invalid { what }) if what == wrong),
                "{step} us and {interval} us"
            );
        }
        let hasty = Config::builder(start()).answer_timeout(Duration::ZERO).build();
        assert!(matches!(hasty, Err(JsbSimError::Invalid { what: "answer timeout" })));
    }

    #[test]
    fn a_start_that_is_not_finite_is_refused() {
        let velocity = Vec3::new(f64::NAN, 0.0, 0.0);
        let result = Config::builder(Start { velocity, ..start() }).build();
        assert!(matches!(result, Err(JsbSimError::NonFinite { what: "start" })));
    }
}
