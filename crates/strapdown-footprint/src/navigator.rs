//! The navigation that this build measures. The features of the crate choose it.

use core::mem::size_of;

use strapdown::{NavError, SensorEvent, StartState};

pub(crate) use chosen::{Navigation, OneIns, handle, join, one};

/// How many IMUs the vehicle has, and so how many INS run.
pub(crate) const IMUS: u8 = if cfg!(feature = "three") {
    3
} else if cfg!(feature = "two") {
    2
} else {
    1
};

/// Where each INS stays, as in the statics of a firmware. What navigates has references to them.
pub(crate) type Slots = [Option<OneIns>; IMUS as usize];

/// The slots before the start.
pub(crate) fn slots() -> Slots {
    core::array::from_fn(|_| None)
}

/// The bytes of one INS and of all of the navigation.
pub(crate) const SIZES: (usize, usize) = (
    size_of::<OneIns>(),
    size_of::<Slots>().saturating_add(size_of::<Navigation<'static>>()),
);

/// The error of a slot that is empty when it is needed.
const EMPTY: NavError = NavError::Invalid {
    what: "navigation: not built",
};

/// Starts each INS in its slot. Never inlined, so that the stack it needs can be measured apart.
///
/// # Errors
///
/// Returns the [`NavError`] of the start, the filter or the INS.
#[inline(never)]
pub(crate) fn build(slots: &mut Slots, start: &StartState) -> Result<(), NavError> {
    for slot in slots {
        *slot = Some(one(start)?);
    }
    Ok(())
}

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

    use super::{EMPTY, Fused, NavError, SensorEvent, Slots, StartState};

    /// No navigation: it only counts the events.
    pub(crate) struct Nothing(u32);

    /// Nothing but a number.
    pub(crate) type OneIns = Nothing;
    /// Nothing but a number.
    pub(crate) struct Navigation<'a>(&'a mut Nothing);

    /// Starts nothing, but looks at the start as an INS does.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the start isn't at time zero.
    pub(crate) fn one(start: &StartState) -> Result<OneIns, NavError> {
        if start.time != Micros(0) {
            return Err(NavError::Invalid { what: "start time" });
        }
        Ok(Nothing(0))
    }

    /// What navigates: nothing.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the slot is empty.
    #[inline(never)]
    pub(crate) fn join(slots: &mut Slots) -> Result<Navigation<'_>, NavError> {
        let [only] = slots;
        only.as_mut().map(Navigation).ok_or(EMPTY)
    }

    /// Looks at the event, so that the sensors still have to make it, and says that all was fused.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the event was measured after it was there.
    pub(crate) fn handle(
        navigation: &mut Navigation<'_>,
        event: &SensorEvent,
        fused: &mut Fused,
    ) -> Result<(), NavError> {
        let Navigation(Nothing(events)) = navigation;
        *events = events.saturating_add(1);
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

    use super::{EMPTY, Fused, NavError, SensorEvent, Slots, StartState};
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

    /// What navigates: the one INS, or a choice between them.
    #[cfg(not(any(feature = "two", feature = "three")))]
    pub(crate) struct Navigation<'a>(&'a mut OneIns);
    /// What navigates: the one INS, or a choice between them.
    #[cfg(all(feature = "two", not(feature = "three")))]
    pub(crate) type Navigation<'a> = strapdown::RedundantIns<&'a mut OneIns, 1>;
    /// What navigates: the one INS, or a choice between them.
    #[cfg(feature = "three")]
    pub(crate) type Navigation<'a> = strapdown::RedundantIns<&'a mut OneIns, 2>;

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
                blocks: strapdown::BlockNoise::DEFAULT,
            })
        }
    }

    /// Starts one INS.
    ///
    /// # Errors
    ///
    /// Returns the [`NavError`] of the start, the filter or the INS.
    pub(crate) fn one(start: &StartState) -> Result<OneIns, NavError> {
        let covariance = Dense::new(start.covariance()?)?;
        let filter: Filter = Ekf::new(start.mean(), covariance)?;
        let ins = Ins::new(filter, start.time, config())?;
        #[cfg(feature = "delayed")]
        let ins = ins.with_delayed_horizon()?;
        Ok(ins)
    }

    /// What navigates by the INS in the slots. Never inlined, so that the stack it needs can be measured apart.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if a slot is empty, and the error of the [`RedundantIns`](strapdown::RedundantIns).
    #[inline(never)]
    pub(crate) fn join(slots: &mut Slots) -> Result<Navigation<'_>, NavError> {
        #[cfg(any(feature = "two", feature = "three"))]
        let config = strapdown::RedundancyConfig {
            spread_fixes: cfg!(feature = "spread"),
            ..strapdown::RedundancyConfig::default()
        };
        #[cfg(not(any(feature = "two", feature = "three")))]
        let [first] = slots;
        #[cfg(all(feature = "two", not(feature = "three")))]
        let [first, second] = slots;
        #[cfg(feature = "three")]
        let [first, second, third] = slots;
        let first = first.as_mut().ok_or(EMPTY)?;
        #[cfg(not(any(feature = "two", feature = "three")))]
        let first = Navigation(first);
        #[cfg(all(feature = "two", not(feature = "three")))]
        let first = Navigation::new(first, [second.as_mut().ok_or(EMPTY)?], config)?;
        #[cfg(feature = "three")]
        let first = Navigation::new(
            first,
            [second.as_mut().ok_or(EMPTY)?, third.as_mut().ok_or(EMPTY)?],
            config,
        )?;
        Ok(first)
    }

    /// Gives the navigation one event, and counts what it fused.
    ///
    /// # Errors
    ///
    /// Returns the [`NavError`] of the navigation.
    pub(crate) fn handle(
        navigation: &mut Navigation<'_>,
        event: &SensorEvent,
        fused: &mut Fused,
    ) -> Result<(), NavError> {
        #[cfg(not(any(feature = "two", feature = "three")))]
        let Navigation(navigation) = navigation;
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
