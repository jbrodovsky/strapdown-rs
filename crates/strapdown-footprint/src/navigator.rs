//! The navigation that this build measures. The features of the crate choose it.

use core::mem::size_of;

use strapdown::{NavError, SensorEvent, StartState};

pub(crate) use chosen::{Navigation, OneIns, build, handle};

/// How many IMUs the vehicle has, and so how many INS run.
pub(crate) const IMUS: u8 = if cfg!(feature = "three") {
    3
} else if cfg!(feature = "two") {
    2
} else {
    1
};

/// The bytes of one INS and of all of the navigation.
pub(crate) const SIZES: (usize, usize) = (size_of::<OneIns>(), size_of::<Navigation>());

/// What this build navigates with, as the report names it: how many INS, their numbers, their history, and when
/// they take in a fix.
pub(crate) const fn name() -> (u8, &'static str, &'static str, &'static str) {
    if cfg!(feature = "none") {
        return (0, "none", "none", "none");
    }
    let fixes = if cfg!(feature = "spread") { "spread" } else { "at-once" };
    let number = if cfg!(feature = "single") { "f32" } else { "f64" };
    let history = if cfg!(feature = "delayed") {
        "delayed-horizon"
    } else {
        "on-time"
    };
    (IMUS, number, history, fixes)
}

/// How often each of the four kinds of measurement was fused.
pub(crate) type Fused = [u32; 4];

/// No navigation: what is left is the measurement itself.
#[cfg(feature = "none")]
mod chosen {
    use core::hint::black_box;

    use strapdown::Micros;

    use super::{Fused, NavError, SensorEvent, StartState};

    /// No navigation.
    pub(crate) struct Nothing;

    /// Nothing, which takes no bytes.
    pub(crate) type OneIns = Nothing;
    /// Nothing, which takes no bytes.
    pub(crate) type Navigation = Nothing;

    /// Starts nothing, but looks at the start as an INS does.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the start isn't at time zero.
    #[inline(never)]
    pub(crate) fn build(start: &StartState) -> Result<Navigation, NavError> {
        if start.time != Micros(0) {
            return Err(NavError::Invalid { what: "start time" });
        }
        Ok(Nothing)
    }

    /// Looks at the event, so that the sensors still have to make it, and says that all was fused.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the event was measured after it was there.
    pub(crate) fn handle(_: &mut Navigation, event: &SensorEvent, fused: &mut Fused) -> Result<(), NavError> {
        if black_box(event).available_at < event.measured_at {
            return Err(NavError::Invalid { what: "event times" });
        }
        *fused = [1; 4];
        Ok(())
    }
}

#[cfg(not(feature = "none"))]
mod chosen {
    use strapdown::estimate::covariance::Dense;
    use strapdown::estimate::gaussian::Ekf;
    use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
    use strapdown::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, Estimator, GyroBiasWalk, GyroNoise, Ins, InsConfig, InsNoise,
        LastingGnssError, MagBiasWalk, MeasurementKind, MeasurementReport, NavState19, Outcome, WindWalk,
    };

    use super::{Fused, NavError, SensorEvent, StartState};
    use crate::rest::magnetic_field;

    /// The numbers of the error state and its covariance.
    #[cfg(not(feature = "single"))]
    pub(crate) type Number = f64;
    /// The numbers of the error state and its covariance.
    #[cfg(feature = "single")]
    pub(crate) type Number = f32;

    /// What has to be fused for the run to be a measurement of it.
    const KINDS: [MeasurementKind; 4] = [
        MeasurementKind::GnssPosition,
        MeasurementKind::GnssVelocity,
        MeasurementKind::BaroHeight,
        MeasurementKind::MagHeading,
    ];

    /// An EKF with 19 states: position, velocity, attitude, the biases of the IMU, the barometer and the magnetometer.
    type Filter = Ekf<NavState19<Number>>;

    /// One INS.
    #[cfg(not(feature = "delayed"))]
    pub(crate) type OneIns = Ins<Filter, Number, 4, 19>;
    /// One INS, whose filter stays 24 steps of 10 ms behind, with room for 16 measurements that wait for it.
    #[cfg(feature = "delayed")]
    pub(crate) type OneIns = strapdown::DelayedHorizonIns<Filter, Number, 4, 19, 24, 16>;

    /// All of the navigation.
    #[cfg(not(any(feature = "two", feature = "three")))]
    pub(crate) type Navigation = OneIns;
    /// All of the navigation.
    #[cfg(all(feature = "two", not(feature = "three")))]
    pub(crate) type Navigation = strapdown::RedundantIns<OneIns, 1>;
    /// All of the navigation.
    #[cfg(feature = "three")]
    pub(crate) type Navigation = strapdown::RedundantIns<OneIns, 2>;

    /// The settings of each INS: the noise of a BMI088, and a magnetic field that is known.
    fn config() -> InsConfig {
        InsConfig {
            magnetic_field: Some(magnetic_field()),
            lasting_gnss_error: LastingGnssError::NONE,
            ..InsConfig::new(InsNoise {
                accel: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
                gyro: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(14e-3),
                accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
                gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
                baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
                mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.1),
                wind: WindWalk::LIGHT_TURBULENCE,
            })
        }
    }

    fn one(start: &StartState) -> Result<OneIns, NavError> {
        let covariance = Dense::new(start.covariance()?)?;
        let filter: Filter = Ekf::new(start.mean(), covariance)?;
        let ins = Ins::new(filter, start.time, config())?;
        #[cfg(feature = "delayed")]
        let ins = ins.with_delayed_horizon()?;
        Ok(ins)
    }

    /// Starts the navigation. Never inlined, so that the stack it needs can be measured apart.
    ///
    /// # Errors
    ///
    /// Returns the [`NavError`] of the start, the filter or the INS.
    #[inline(never)]
    pub(crate) fn build(start: &StartState) -> Result<Navigation, NavError> {
        let first = one(start)?;
        #[cfg(any(feature = "two", feature = "three"))]
        let first = {
            let spares = core::array::from_fn(|_| first.clone());
            let config = strapdown::RedundancyConfig {
                spread_fixes: cfg!(feature = "spread"),
                ..strapdown::RedundancyConfig::default()
            };
            Navigation::new(first, spares, config)?
        };
        Ok(first)
    }

    /// Gives the navigation one event, and counts what it fused.
    ///
    /// # Errors
    ///
    /// Returns the [`NavError`] of the navigation.
    pub(crate) fn handle(navigation: &mut Navigation, event: &SensorEvent, fused: &mut Fused) -> Result<(), NavError> {
        navigation.handle(event, &mut |report| count(fused, &report))
    }

    fn count(fused: &mut Fused, report: &MeasurementReport) {
        for (kind, number) in KINDS.iter().zip(fused) {
            if report.kind == *kind && report.outcome == Outcome::Accepted {
                *number = number.saturating_add(1);
            }
        }
    }
}
