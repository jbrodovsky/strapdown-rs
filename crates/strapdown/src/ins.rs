//! The inertial navigation system: sensor events in, navigation solutions out.
//!
//! [`Ins`] is the standard [`Estimator`]. It works with any Gaussian filter from `estimate` that
//! accepts this library's models ([`InsFilter`]), and knows nothing about which one it has.

mod custom;
mod gap;
mod gated;
mod gates;
mod late;
mod level;
mod observations;
mod rest;
mod usual;
mod waiting;

use core::marker::PhantomData;

use estimate::filter::Filter;

use nalgebra::{Matrix3, RealField, SMatrix, Vector3};
use uom::si::f64::{Acceleration, Angle, Length, MagneticFluxDensity, Time, Velocity};
use uom::si::magnetic_flux_density::microtesla;
use uom::si::velocity::meter_per_second;

use crate::error::{check_more_than_zero, check_zero_or_more};
use crate::gnss::is_finite;
use crate::mag::horizontal;
use crate::state::{Groups, wide};
use crate::{
    AngularRate, Body, Covariance, Ecef, Estimator, Geodetic, ImuIncrement, InsFilter, InsNoise, MagneticField,
    MeasurementKind, MeasurementReport, Micros, Motion, Movement, NavError, NavSolution, NavState, Ned, Observation,
    Position, Quantity, Rot, SensorEvent, SensorSample, SourceId, StateLayout, Vec3, mechanize,
};
use gated::{GatedFilter, Step};
use level::{Leveling, MeanForce, shows_velocity};
use rest::{Rest, is_believable};
use waiting::{Measurement, Stamped, Waiting};

pub use custom::{CustomMeasurement, CustomUpdate, Fused, NoCustom};
pub(crate) use gap::{Gap, OpenGap};
pub(crate) use gated::new_in_each_fix;
pub use gates::GateConfig;
pub(crate) use gates::{Decision as GateDecision, update as update_through_gate};
pub use late::{DelayedHorizonIns, History, OnTime, RollbackIns, WithDelayedHorizon, WithRollback};
pub use level::GravityModel;
pub use rest::RestModel;

/// The settings of an [`Ins`].
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::MagneticFluxDensity;
/// use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, InsConfig, InsNoise, MagBiasWalk, WindWalk, Micros,
///     Vec3,
/// };
///
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// };
/// let config = InsConfig {
///     gnss_lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.0, -0.2),
///     ..InsConfig::new(noise)
/// };
/// assert_eq!(config.filter_interval, Micros(10_000));
/// let allowance = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(5.0);
/// assert_eq!(config.unmodeled_magnetic_field, allowance);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsConfig {
    /// The noise of the inertial sensors and the random walks of all biases.
    pub noise: InsNoise,
    /// From the point the state describes to the GNSS antenna, along the axes of the IMU data: forward, right
    /// and down, or those of the IMU itself if its mounting isn't known (see [`Body`]).
    pub gnss_lever_arm: Vec3<Body, Position>,
    /// IMU samples are joined until they span at least this long, and then the filter predicts
    /// over all of them at once.
    ///
    /// Joining costs a little accuracy in position, because the velocity is taken to change
    /// linearly over the joined interval. If that is `T` seconds long, the error is about
    /// `T^2 / 12` times the change in acceleration across it. The errors do not grow with time:
    /// over a run they add up to about `T^2 / 12` times the overall change in acceleration. At
    /// 10 ms, that is about 0.2 mm for a change of 20 m/s^2.
    pub filter_interval: Micros,
    /// Which measurements are rejected as outliers, or `None` to fuse every one.
    pub gate: Option<GateConfig>,
    /// The Earth's magnetic field where the vehicle is, or `None` to fuse no magnetometer. The World Magnetic Model
    /// gives it for a place and a date.
    ///
    /// Only the direction along the ground is compared with what the magnetometer reads. It changes by up to a degree
    /// or so over 100 km, and by more near the magnetic poles, so take the field of the middle of a run. If the part
    /// along the ground is under 2 uT, as it is close to those poles, no sample is fused.
    ///
    /// An error in its direction turns the heading by as much, and the filter doesn't know of it. The bias of the
    /// magnetometer is another matter: the filter needs the four [extra states](NavState#extra-states) that hold it
    /// and that of a barometer. How large it may be is no setting here, but the
    /// [deviation of those states at the start](crate::StartSigmas::mag_bias) and their [walk](InsNoise::mag_bias).
    pub magnetic_field: Option<Vec3<Ned, MagneticField>>,
    /// How far a magnetometer is off on each axis for reasons other than its noise and its bias, as a standard
    /// deviation. As a variance, it is added to that of each sample's `sigma`.
    ///
    /// Such reasons are an error in the filter's tilt, which the [model leaves
    /// out](crate::mag#what-the-model-leaves-out), currents on board that change, and steel nearby.
    ///
    /// **With zero, a filter is soon so sure of a wrong heading that it rejects good fixes.** That is what a simulated
    /// weave at 25 m/s showed, with turns of 6 m/s^2 and a magnetometer that had a noise of 0.5 uT. A field of 2.5 uT
    /// that was added on board cost up to 92 m of position. With the default of 5 uT, fields of up to 100 uT left the
    /// position within 2 m in the same weave, and none within 1.6 m. With 3 uT, one of 10 uT still cost up to 12 m.
    ///
    /// **This doesn't make up for a field that is added on board and lasts.** The filter takes it for noise, which
    /// averages out, and is then sure of a wrong heading:
    ///
    /// - **In a hover, nothing shows it.** Five minutes after 5 uT were added across the Earth's field, the heading was
    ///   13 degrees off, and the filter stated 1.75. No sample was rejected, nor with 10 uT. So neither the stated
    ///   deviation nor the reports can tell a failsafe that the heading is wrong. [`NavHealth`](crate::health) has more
    ///   numbers.
    /// - **When the vehicle then accelerates, it costs position**, because the filter rejects good velocities. After a
    ///   minute of hover with the field, a dash to 10 m/s within 4 s cost up to 5 m with 5 uT, 9 m with 10 uT and 14 m
    ///   with 15 uT. The error was under 4.5 m again within 15 s.
    /// - **So does a gentle weave**, at 10 m/s with turns of 1.5 m/s^2: up to 14 m with 20 uT. It came back with the
    ///   turns, for up to 4 s at a time, and was gone after 4 minutes.
    ///
    /// A larger number is no way out. With 10 uT, the dash was as bad for an added field of 10 uT, and 20 uT cost up to
    /// 17 m, because the gate no longer rejected such samples. A walk of the magnetometer's bias helps in both flights,
    /// but [costs the heading in a hover](InsNoise::mag_bias).
    ///
    /// The normalised innovation squared of a good heading is far below 1 because of this: about 0.015 with a noise of
    /// 0.5 uT.
    pub unmodeled_magnetic_field: MagneticFluxDensity,
    /// How far off the GNSS receiver is for longer than one fix, by the ionosphere and by reflected signals. The solution
    /// adds that to its [`position_covariance`](NavSolution::position_covariance). The default is what the receiver states.
    /// **With zeros, the solution states too small an uncertainty of the position**, by a factor of ten and more.
    /// [`LastingGnssError`] says why.
    pub lasting_gnss_error: LastingGnssError,
    /// How far the time of a fix may be off without the receiver saying so, as a standard deviation. The faster the vehicle goes,
    /// the less sure the filter then takes the position to be along its way.
    ///
    /// **With zero, the default, the filter believes the receiver.** An RTK receiver states 1 cm, but at 20 m/s a vehicle goes that
    /// far in half a millisecond. Set it for a fast vehicle with a good receiver. 0.03 s is a good start.
    pub gnss_timing_error: Time,
    /// How far the velocity of a fix is off for reasons that the receiver doesn't state, as a standard deviation along each
    /// axis. As a variance, it is added to that of each fix.
    ///
    /// Such reasons are a stamp that is late by some hundredths of a second while the vehicle accelerates, an antenna that
    /// isn't where the [lever arm](Self::gnss_lever_arm) says while it turns, and errors that last for longer than one fix.
    ///
    /// **With zero, the default, the filter believes the receiver,** and holds on to velocities that are stated to a few cm/s.
    /// Set it for a vehicle that turns and accelerates hard, as an aircraft does. 0.3 m/s is a good start: PX4 takes no
    /// velocity to be better than that.
    pub unmodeled_gnss_velocity: Velocity,
    /// For a **vehicle that flies**: how much it accelerates on average over a second, as a standard deviation, or `None`, the
    /// default, to make nothing of that. [Without fixes](Ins#levelling-without-fixes), the INS then takes the mean of the
    /// specific force for gravity, which keeps its tilt from drifting off.
    ///
    /// 0.3 m/s^2 did best on public recordings of multirotors and fixed-wing aircraft, of 0.1, 0.3 and 1. It has to be more than
    /// zero.
    pub unaided_acceleration: Option<Acceleration>,
    /// For a **vehicle that only moves along its nose**, as a rover and most boats do: `true` makes more of
    /// [`unaided_acceleration`](Self::unaided_acceleration), without which it has no use. `false` is the default.
    ///
    /// Such a vehicle gathers speed for several seconds, which passes for a tilt. So while something shows its velocity, the
    /// INS [learns how much it accelerates](Ins#levelling-without-fixes), and `unaided_acceleration` is only what it begins with, and the
    /// least that it assumes. In a turn, the INS then also learns from the force how fast the vehicle is.
    ///
    /// **Leave it out for what flies.** A multirotor doesn't turn nose first.
    pub moves_nose_first: bool,
    /// The airspeed from which on an airspeed sensor is used. Below it, its samples are reported as unused. 8 m/s by default.
    ///
    /// At a low airspeed the sensor measures next to nothing, and it only reads what comes from ahead. **Set this to somewhat
    /// less than the slowest airspeed at which the vehicle flies on its wings,** if it can do without them, as one that takes
    /// off vertically does.
    ///
    /// While the filter takes the vehicle to move through the air at less than 1 m/s, the samples are unused, too. They don't
    /// say from where the wind comes, so it stays unknown until the vehicle moves.
    ///
    /// It has no use without an airspeed sensor.
    pub least_airspeed: Velocity,
    /// For an **aircraft that flies on its wings**: how far its nose is off from where it flies to through the air, as the
    /// standard deviation of the angle, or `None`, the default, to make no use of that.
    ///
    /// Such an aircraft turns its nose into the air that comes at it. So with the airspeed and the heading, the filter knows in
    /// which direction it moves through the air too, and not only how fast. It uses this with each sample of the airspeed
    /// sensor from the [least airspeed](Self::least_airspeed) on, and reports it as [`MeasurementKind::Sideslip`].
    /// 17 degrees, or 0.3 rad, is what PX4 takes for a plane.
    ///
    /// **Leave it out for a multirotor,** which flies sideways as well as ahead.
    pub sideslip: Option<Angle>,
    /// For a **vehicle on a road that shakes it**: the limits by which the INS tells that it stands, or `None`, the
    /// default, to make no use of a standstill. [What it does with one](Ins#standing-still) and what can go wrong is
    /// described there.
    ///
    /// [`Movement::limits`] gives them. **Give it the noise that the IMU has while the vehicle stands** with its motor
    /// running, not the noise on the way that is in [`noise`](Self::noise). With that, a car that crept along passed for
    /// one that stood.
    ///
    /// **They are held against what the IMU reads, with its biases.** `Movement::limits` allows for biases around zero. If
    /// the [start](crate::StartState::biases) already knows some, as one from an [`Alignment`](crate::Alignment) does, add
    /// their norms: that of the gyroscope to [`gyro_mean`](Movement::gyro_mean), and that of the accelerometer to
    /// [`accel_offset`](Movement::accel_offset). Otherwise the INS may never find a standstill.
    pub standstill: Option<Movement>,
}

/// How far off a GNSS receiver is for longer than one fix, for the uncertainty that an [`Ins`] states.
///
/// The ionosphere and reflected signals move the fixes of every receiver for minutes. A receiver doesn't say
/// that the next fix is off by about the same as this one, so the filter takes a hundred fixes with one error for a
/// hundred opinions, and becomes far too sure of its position. What is here is added, as variances, to the
/// [`position_covariance`](NavSolution::position_covariance) of the solution.
///
/// The squared error of the position after three minutes, in 200 simulated runs, divided by what was stated, where 1 is right:
///
/// | Errors of the fixes | without | `NorthEastDown`, of 1.5, 1.5 and 3 m | `AsStated` |
/// |---|---|---|---|
/// | from satellites over an open field | 212 | 0.5 | 1.0 |
/// | from satellites over a narrow street | 575 | 14 | 3.9 |
/// | new in every fix, which no real receiver has | 1.0 | 0.01 | 0.01 |
///
/// In the street, reflected signals are off by more than the receiver knows.
///
/// **It changes only what is stated, not the position itself.** The filter still follows the fixes, and with them their
/// error. In simulation, one that knows how long the errors last trusts the velocities more, and is a third closer. But
/// on five recordings of phones in cars, such a filter was further from fixes that were kept from it than this one,
/// and on one of them more than three times as far.
///
/// - [`Ins::covariance`] stays that of the filter, without this.
/// - The gates don't know of it either. They judge a fix by the filter's own uncertainty.
/// - A [`HeadingSearch`](crate::HeadingSearch) leaves it out when it compares its estimators, which all follow the same
///   fixes.
/// - A [`NavHealth`](crate::NavHealth) sees it, in both of its limits on the position: the horizontal one and that of
///   the height. Their defaults leave room for that of an ordinary receiver.
/// - A start that comes from a fix, as that of an [`Alignment`](crate::Alignment) does, may state the receiver's whole error
///   already. Then the lasting part counts twice until the filter has averaged the first fixes, and what is stated is too
///   large.
/// - What is stated is too large if something else holds the position better than the receiver, as a barometer can hold
///   the height.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum LastingGnssError {
    /// As much as the receiver states of its fixes. This is the default, and right if you don't know
    /// the receiver better than it does itself. It follows the receiver from an open field into a street, and suits one with an RTK fix as well.
    ///
    /// Each fix that is fused counts by as much as it moves the position. So a single one that states 1000 m changes
    /// nothing, and neither does one that is rejected or unused. After an outage the first one counts almost alone. Before
    /// the first fix nothing is added, and without fixes it stays as it is.
    #[default]
    AsStated,
    /// [`AsStated`](Self::AsStated), for an INS that also gets positions of more receivers, as [`PositionFix`](crate::PositionFix)es of these sources. What they state
    /// counts as that of a fix does. The second INS of a [`CascadedIns`](crate::CascadedIns) can need this: it may get no fix at all.
    AsStatedByMore([SourceId; 2]),
    /// Always these standard deviations along north, east and down. [`NONE`](Self::NONE) has zeros.
    NorthEastDown([Length; 3]),
}

impl LastingGnssError {
    /// Zeros along north, east and down: nothing is added. Only for a simulated receiver whose errors are new in every fix.
    pub const NONE: Self = {
        let zero = Length {
            dimension: PhantomData,
            units: PhantomData,
            value: 0.0,
        };
        Self::NorthEastDown([zero; 3])
    };

    /// Whether the positions of `source` are those of a receiver, whose statements count.
    pub(crate) fn is_stated_by(&self, source: SourceId) -> bool {
        matches!(self, Self::AsStatedByMore(receivers) if receivers.contains(&source))
    }

    /// Checks that the deviations can be used.
    fn check(&self) -> Result<(), NavError> {
        let Self::NorthEastDown(deviations) = self else {
            return Ok(());
        };
        deviations
            .iter()
            .try_for_each(|deviation| check_zero_or_more(deviation.value, "lasting gnss error"))
    }
}

impl InsConfig {
    /// The settings for sensors with `noise`: no lever arm, a filter interval
    /// of 10 ms, the default gate, no magnetic field, 5 uT that it doesn't model, a least airspeed of 8 m/s, no use of
    /// how an aircraft slips, the lasting errors that the GNSS receiver states and no others of its errors, no levelling
    /// without fixes and a vehicle that may move sideways, and no use of a standstill.
    pub fn new(noise: InsNoise) -> Self {
        Self {
            noise,
            gnss_lever_arm: Vec3::zeros(),
            filter_interval: Micros(10_000),
            gate: Some(GateConfig::default()),
            magnetic_field: None,
            unmodeled_magnetic_field: MagneticFluxDensity::new::<microtesla>(5.0),
            least_airspeed: Velocity::new::<meter_per_second>(8.0),
            sideslip: None,
            lasting_gnss_error: LastingGnssError::default(),
            gnss_timing_error: Time::default(),
            unmodeled_gnss_velocity: Velocity::default(),
            unaided_acceleration: None,
            moves_nose_first: false,
            standstill: None,
        }
    }

    /// The measurements that an [`Ins`] with these settings can fuse and whose filter has the states in `layout`, each with the states
    /// that it shows. A [`CustomMeasurement`] is left out, because only its author knows what it shows.
    ///
    /// # Examples
    ///
    /// ```
    /// # use strapdown::{
    /// #     AccelBiasWalk, AccelNoise, BaroBiasWalk, GyroBiasWalk, GyroNoise, InsNoise, MagBiasWalk, WindWalk,
    /// # };
    /// use strapdown::{InsConfig, NavState, NavState15, NavState19, StateLayout, blocks};
    ///
    /// # let noise = InsNoise {
    /// #     accel: AccelNoise::from_si(1e-3),
    /// #     gyro: GyroNoise::from_si(1e-4),
    /// #     accel_bias: AccelBiasWalk::from_si(0.0),
    /// #     gyro_bias: GyroBiasWalk::from_si(0.0),
    /// #     baro_bias: BaroBiasWalk::from_si(0.0),
    /// #     mag_bias: MagBiasWalk::from_si(0.0),
    /// #     wind: WindWalk::from_si(0.0),
    /// #     blocks: strapdown::BlockNoise::DEFAULT,
    /// # };
    /// let config = InsConfig::new(noise);
    /// let count = |layout: StateLayout| config.observations(&layout).count();
    /// // The second filter can use a barometer, too.
    /// assert_eq!(count(NavState19::<f64>::layout()), count(NavState15::<f64>::layout()) + 1);
    /// // So can a filter of ten states, which has the bias of the barometer and no other.
    /// let with_a_barometer = NavState::<f64, 1, 10, { blocks::BARO_BIAS }>::layout();
    /// assert!(with_a_barometer.has(strapdown::StateBlock::BaroBias));
    /// assert_eq!(count(with_a_barometer), count(NavState15::<f64>::layout()) + 1);
    /// ```
    pub fn observations(&self, layout: &StateLayout) -> impl Iterator<Item = Observation> + use<> {
        observations::of(self, layout)
    }

    /// Checks that every number can be used.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        self.noise.check()?;
        let sizes = [
            (self.unmodeled_magnetic_field.value, "unmodeled magnetic field"),
            (self.unmodeled_gnss_velocity.value, "unmodeled gnss velocity"),
            (self.gnss_timing_error.value, "gnss timing error"),
        ];
        for (size, what) in sizes {
            check_zero_or_more(size, what)?;
        }
        self.lasting_gnss_error.check()?;
        check_more_than_zero(self.least_airspeed.value, "least airspeed")?;
        self.sideslip
            .map_or(Ok(()), |angle| check_more_than_zero(angle.value, "sideslip"))?;
        self.unaided_acceleration.map_or(Ok(()), |acceleration| {
            check_more_than_zero(acceleration.value, "unaided acceleration")
        })?;
        if !is_finite(self.gnss_lever_arm.si()) {
            return Err(NavError::NonFinite { what: "gnss lever arm" });
        }
        if self.magnetic_field.is_some_and(|field| !is_finite(field.si())) {
            return Err(NavError::NonFinite { what: "magnetic field" });
        }
        if self.filter_interval == Micros(0) {
            return Err(NavError::Invalid {
                what: "filter interval",
            });
        }
        self.standstill.as_ref().map_or(Ok(()), Movement::check)?;
        self.gate.as_ref().map_or(Ok(()), GateConfig::check)
    }
}

/// An inertial navigation system that is corrected by GNSS, a barometer, a magnetometer and an airspeed sensor.
///
/// `F` is the filter, for example an `estimate` EKF or UKF: changing one for the other changes
/// only the line that makes it. `T`, `E` and `N` are those of its [`NavState`]. `X` is a
/// [measurement of one's own](CustomMeasurement), and can be left out if there is none. `H` is what it does about
/// [late measurements](#late-measurements), and can be left out if none are to be fused.
///
/// # Which states
///
/// The state of the filter says which states there are: one of the standard ones, such as
/// [`NavState15`](crate::NavState15), or one with a [list of blocks](crate::blocks). With a list, the last parameter of
/// the type, `B`, is that list. Nobody has to write it: `Ins::new` takes it from the filter. A sensor whose states
/// aren't there is reported as [`Outcome::Unused`](crate::Outcome::Unused), as with a standard state.
///
/// # Events
///
/// The current time is the end of the newest IMU interval.
///
/// - **IMU:** the interval must start at the current time. The filter predicts once per
///   [`filter_interval`](InsConfig::filter_interval), and the solution follows every sample.
/// - **GNSS:** a fix stamped at the current time is fused at once. A later one waits for the IMU
///   data that cover it, which are then split at the time of the fix. Up to four fixes wait. If a
///   fifth comes, the one of the five with the latest stamp is dropped, so that fixes stamped far
///   ahead by mistake cannot keep good ones out. It is reported as
///   [`Outcome::Unused`](crate::Outcome::Unused), and so is a fix from before the current time, unless the INS can take
///   in [late measurements](#late-measurements).
/// - **Barometer and magnetometer:** a sample is fused, waits or is too late as a fix is, and up to four of each
///   sensor wait. A barometer needs a filter with an [extra state](NavState#extra-states) for its bias. A
///   magnetometer needs three more, for its bias along each axis, and the Earth's field in
///   [`magnetic_field`](InsConfig::magnetic_field). Without them, every sample is reported as unused, and its
///   numbers aren't looked at. A pressure that belongs to a height below -1 km or above 20 km is reported as unused too.
///   The magnetometer corrects the heading, but [not the tilt](crate::mag#what-the-model-leaves-out).
/// - **Airspeed:** a sample is fused, waits or is too late as a fix is, and up to four wait. It needs a filter with two more
///   [extra states](NavState#extra-states), for the wind, so six in all. Without them, or below the
///   [`least_airspeed`](InsConfig::least_airspeed), it is reported as unused. While there is GNSS, the filter learns the
///   wind from it, and without GNSS it limits how fast the velocity can get wrong. For an aircraft that flies on its wings,
///   [`sideslip`](InsConfig::sideslip) makes it worth much more.
/// - **Position and velocity from another source:** a [`PositionFix`](crate::PositionFix) or a [`VelocityFix`](crate::VelocityFix) is fused, waits or is too late
///   as a fix is, and up to four of each wait, whichever source they are from. They need no setting, and say themselves
///   which point they are about.
/// - **Measurements that this library doesn't know:** they come through [`handle_custom`](Self::handle_custom) and are
///   treated in the same way. [`CustomMeasurement`] says how to make one.
/// - **A standstill** is found by the INS itself, if the config [asks for that](#standing-still).
/// - **Several measurements with the same stamp** are fused in the order in which they came.
/// - **Gap in the IMU data:** it must start at the current time, and the next IMU interval or gap
///   must start at its end. The first sample after it says how to [get across](#gaps-in-the-imu-data). Until that
///   comes, the solution stays where the gap begins, and measurements inside the gap wait.
/// - **Odometry:** the speed forward and the one to the right of an [`OdometrySample`](crate::OdometrySample) are fused,
///   each by itself and with a report of its own, as speeds over the ground of the point that the state describes. A
///   sample waits or is too late as a fix is, and shares the four places of the velocity fixes. Its turn rate isn't
///   used: the gyroscope measures that already. A [`PlanarNavigator`](crate::PlanarNavigator) uses all three.
/// - **Speed through the water:** the same for a [`WaterSpeedSample`](crate::WaterSpeedSample), if the filter has states for
///   the [current](crate::NavState::water_current). Without them it is reported as unused.
/// - **Headings from another source:** nothing fuses these yet, and each is reported as unused. A
///   [`PlanarNavigator`](crate::PlanarNavigator) fuses them, and so does a [`LocalNavigator`](crate::LocalNavigator).
/// - **Spare IMUs:** their samples change nothing. A [`RedundantIns`](crate::RedundantIns) uses them.
/// - **Range:** it changes nothing here, and there is no report on it. A [`LocalNavigator`](crate::LocalNavigator) fuses
///   it.
///
/// The position of a fix is fused first, then its velocity if it has one, with one
/// [`MeasurementReport`] each. Every other measurement has one too.
/// [`SensorEvent::available_at`] is not used.
///
/// # Late measurements
///
/// A GNSS receiver needs time to work out a fix. When it comes, the IMU data have gone on by 100 to 200 ms. An INS from
/// [`new`](Self::new) reports such a fix as unused. **Don't give it a new stamp:** in simulated weaves at 25 m/s, fixes
/// that were 200 ms late and stamped with their arrival made the position twelve times as wrong. Two other kinds of INS
/// fuse a late measurement at its own time, also between two IMU samples. In the same flights, their position,
/// velocity and attitude were at most 6% more wrong than with fixes on time:
///
/// | | [`with_rollback`](Self::with_rollback) | [`with_delayed_horizon`](Self::with_delayed_horizon) |
/// |---|---|---|
/// | How it works | goes back, fuses the measurement, and repeats all steps since then | the filter stays behind by the longest delay, and the newest IMU data take its state to the present |
/// | A late measurement costs | up to as many steps of the filter as are stored, in one call | the same as one on time |
/// | [`state`](Self::state) and [`covariance`](Self::covariance) | of the present | of the filter, at [`filter_time`](Self::filter_time) |
/// | Stated uncertainty of the [`solution`](Estimator::solution) | of the present | of the filter, so a little too small |
/// | Size with 19 states in `f64` | 155 kB for 40 steps | 19 kB for 30 steps and 8 waiting measurements |
///
/// So take a rollback on a computer, and a delayed horizon on a microcontroller. An INS from `new` with that filter has
/// 8.5 kB.
///
/// - **The size is that of the value itself.** Making it, or moving it, needs as much of the stack, and several times that
///   without optimization: to make a rollback of 64 steps in a `Box`, 1 MB was enough with it, and 2 MB weren't without.
/// - **A measurement is reported once, when nothing can change the verdict any more.** That is when it is as old as the
///   oldest step that is stored. Its [`measured_at`](MeasurementReport::measured_at) says which one it was. The same goes
///   for an error of fusing it.
/// - **[`finish`](Estimator::finish) gives the reports and the error that a rollback still holds back** at the end of a
///   run. A delayed
///   horizon has not fused its last measurements by then, and gives no report on them.
/// - **What is older than the stored steps** is reported as unused at once.
/// - **If the delayed filter fails a prediction, so does every later IMU sample.** Start afresh then.
///
/// The choice is made with the filter:
///
/// ```
/// # use strapdown::estimate::covariance::Dense;
/// # use strapdown::estimate::gaussian::Ekf;
/// # use strapdown::nalgebra::SMatrix;
/// # use strapdown::{Ins, InsConfig, Micros, NavError, NavState15};
/// # fn make(mean: NavState15<f64>, covariance: SMatrix<f64, 15, 15>, config: InsConfig) -> Result<(), NavError> {
/// let filter: Ekf<NavState15<f64>> = Ekf::new(mean, Dense::new(covariance)?)?;
/// let ins = Ins::new(filter, Micros(0), config)?.with_delayed_horizon::<30, 8>()?;
/// # Ok(())
/// # }
/// ```
///
/// # Gaps in the IMU data
///
/// A gap is filled with samples made up from the two around it: the motion goes from the one to the other in a straight
/// line, but in a gap of more than 0.4 s the turning dies down in between. These samples are trusted less, the
/// longer the gap, the faster the vehicle turned and accelerated on either side of it, and the noisier the two samples.
/// However long the gap is, it costs at most ten predictions, and one more for each measurement that waits inside it.
///
/// **If the tilt is uncertain by more than 5 degrees after a gap, start afresh from a new
/// [`StartState`](crate::StartState).** The [`attitude_covariance`](NavSolution::attitude_covariance) of the solution
/// says how uncertain it is. Beyond that, the filter rejects good fixes, and it may never find its way back. A while
/// after a hard turn began, the filter states several times the real error, so this can also be for nothing: when a gap
/// of 100 ms began 100 ms after a corner, an x500 stated 7.1 degrees and was off by 1.6.
///
/// An x500 and an Aerosonde flew straight ahead, turned hard and weaved in simulation, with 7,000 gaps of 4 ms to 1 s.
/// This is what an EKF made of the ten seconds after them, and a UKF was no better:
///
/// | The tilt is uncertain by | Good positions and velocities rejected | Largest error of the position |
/// |---|---|---|
/// | up to 5 degrees | 1 in 1,900 | 2.7 m |
/// | 5 to 8 degrees | 1 in 270 | 8 m |
/// | more | 1 in 13 | over 700 m |
///
/// It depends on the turning how soon that is. Just after a corner, 100 ms made the tilt of the x500 uncertain by 6
/// degrees, and that of the Aerosonde by 3. While they flew straight ahead, 1 s made it at most 2 and 5 degrees.
///
/// **This was measured in those flights and is no promise for others.** All that the filter knows of the motion in the
/// gap is one sample on each side of it. If these two mislead it, the stated tilt can be too small, and stay below the 5
/// degrees:
///
/// - **A motion that begins and ends inside the gap shows in neither sample.** If a vehicle swings to and fro, a gap can
///   hide that from about a quarter of a swing on. One that swung five times a second, by 6 degrees to each side, was
///   still well after 60 ms. After 100 ms its tilt was off by 9 degrees, with 3.6 stated, and the filter rejected 1 in
///   46 good positions and velocities.
/// - **Two samples don't show when a turn reversed between them.** A vehicle that rolled at 1 rad/s and rolled back as
///   fast within 30 ms had a tilt that was 1.5 times as wrong as stated after a gap of 40 ms.
/// - **A bad sample next to the gap counts for the whole gap.** One that was wrong by 5 m/s² and 0.5 rad/s made the tilt
///   1.6 times as wrong as stated after a gap of 60 ms. With 20 m/s² and 2 rad/s, it was 2.9 times after 20 ms.
///
/// If gaps can be long, turn on the filter's covariance reset, `with_covariance_reset(true)`. It helps when the tilt has
/// become uncertain by a few degrees.
///
/// **Of each sensor, only four measurements can wait for the end of the gap.** Those that come after them are reported
/// as unused, although they are the freshest. With a fix every 0.1 s, a gap of 1 s uses the first four.
/// [`with_room_ahead`](Self::with_room_ahead) changes that number.
///
/// # Levelling without fixes
///
/// Without fixes, an error of the gyroscope's bias tilts the state more and more, and gravity then passes for an acceleration. That
/// is most of the drift of a small IMU. But a vehicle can't accelerate one way for long, so **over some seconds, the
/// accelerometer shows where down is.**
///
/// With [`unaided_acceleration`](InsConfig::unaided_acceleration), the INS makes use of that as soon as it has fused no fix, no
/// [other](crate::PositionFix) position or velocity and no airspeed for a second. Those that it rejects don't count, nor does a [speed through the water](crate::WaterSpeedSample). It then fuses the mean specific force of each
/// second as that of a vehicle that doesn't accelerate, reported as [`MeasurementKind::Gravity`].
///
/// **A turn is allowed for.** A plane that turns keeps flying nose first, so the INS subtracts the force that this takes, which follows
/// from its velocity and the gyroscope. A multirotor can turn without changing its course, so the measurement counts for
/// less, the larger that force is. A second in which the rest is more than 10% off gravity is left out.
///
/// **It helps while the vehicle hovers or cruises, and harms while it speeds up or brakes for long.** Its attitude is also
/// surer of itself than it should be then, because the errors of one second are like those of the next.
///
/// **A vehicle that only moves along its nose, as a rover or a boat, does that all the time.** With
/// [`moves_nose_first`](InsConfig::moves_nose_first), the INS learns how much it accelerates. While something shows the velocity,
/// it compares the mean force of each second with gravity, adds up the difference along the ground over ten seconds, and takes the
/// variance of these sums. That is how errors that last count for more than those that change. After about five minutes, it has
/// forgotten most of what it learned. Without fixes, it learns nothing. The force in a turn also tells how fast such a vehicle is, so
/// it then corrects the velocity too.
///
/// # Standing still
///
/// **After standing still without a magnetometer, the filter states too small an uncertainty of the
/// heading.** At rest, nothing else that it measures shows the heading. Yet the stated uncertainty shrinks if
/// the start left the heading open, and grows too slowly if it was known. In simulation, an EKF and a UKF
/// both did this:
///
/// | Uncertainty at the start | Time at rest | Stated after it | Real error (RMS) |
/// |---|---|---|---|
/// | 1 rad | 2 min | about 8 degrees | about 60 degrees |
/// | 2 degrees | 10 min | under 10 degrees | about 45 degrees |
///
/// **A vehicle on the ground can tell the filter that it stands.** With limits in
/// [`standstill`](InsConfig::standstill), the INS looks for a standstill itself. After 2 s of one, and then every 0.2 s:
///
/// - It fuses a velocity of zero, to within 0.05 m/s, reported as [`MeasurementKind::StandingStill`].
/// - It fuses what the IMU read, which shows the gyroscope's bias and the tilt, as [`MeasurementKind::ImuAtRest`].
/// - It holds the state until the next look: the filter gets what an IMU at rest would read, so that noise doesn't pass for
///   motion. If the vehicle turns out to have moved, the filter gets what was withheld, and nothing is lost.
///
/// All of that only happens if the filter finds it believable by the speed and the tilt that it has in mind, with the
/// limits of its [gate](InsConfig::gate), or of the default one if that is stricter or there is none.
///
/// In simulation, a car drove at 12 m/s and waited for 15 s in each minute. It had no fix for the last two minutes. This
/// is the RMS over 40 cars, with an EKF:
///
/// | | Off without the standstill | Off with it | Stated with it |
/// |---|---|---|---|
/// | Position over the ground | 678 m | 17 m | 22 m |
///
/// On 22 real drives with a phone, a minute without fixes left a median error that was 13% smaller on the typical drive.
///
/// **A steady drive on a perfectly smooth road reads the same as a standstill.** What tells them apart is that a road
/// shakes the IMU, and for a while the speed that the filter has in mind. In simulation, cars went on at 12 m/s without a
/// fix. If the road made the noise of the IMU five times what it is at rest, none of 40 was taken to stand in three minutes. With
/// the same noise as at rest, all 80 were, after 34 to 160 s, and from then on its position was wrong without its
/// stating so. **So leave it off for anything that glides, floats or flies.**
///
/// **It doesn't show the heading.** A start that leaves the heading open still gets too sure of it at rest, though less
/// so: 48 vehicles that began 20 degrees off stated 15 degrees after 10 minutes and were off by 23, instead of 9 and 53.
///
/// **So don't start a filter while the vehicle stands.** An [`Alignment`](crate::Alignment) takes its place there. It finds
/// the start state from the same events, stays as uncertain as it has to be, and hands over when the vehicle is to move.
/// Without a magnetometer it finds no heading either, and says so. A [`HeadingSearch`](crate::HeadingSearch) then finds
/// it once the vehicle moves: a single filter whose heading is far off can get lost.
///
/// A hover is no better than standing still. A magnetometer holds the heading in both, as well as its bias is known, and
/// [as long as the field on board stays the same](InsConfig::unmodeled_magnetic_field). But it doesn't put right a
/// heading that is off by much more than the [start says](crate::StartSigmas::heading): the gate then rejects its
/// samples until the vehicle accelerates. In the air, ask a [`NavHealth`](crate::NavHealth) whether anything has shown
/// the heading lately.
///
/// # Outliers
///
/// If the config has a [`gate`](InsConfig::gate), a measurement that looks wrong is not fused, and
/// is reported as [`Outcome::Rejected`](crate::Outcome::Rejected) with its normalised innovation
/// squared. Positions, full velocities, ground velocities, heights, headings, airspeeds and sideslips have a gate each, and what is from any other source is judged apart from them. So if
/// the position of a fix is rejected, its velocity is still tried. By default, the rejection of a position or
/// velocity of GNSS also makes the filter less sure of what was measured, and the fifth failure in a row of one kind is
/// fused all the same, reported as [`Outcome::Forced`](crate::Outcome::Forced), so that a filter that was itself
/// wrong finds its way back. The same goes for a [`PositionFix`](crate::PositionFix) that is a
/// [reference](crate::PositionFix::is_reference). Anything else that is rejected changes nothing. [`GateConfig`] says why.
///
/// # Examples
///
/// ```
/// use strapdown::estimate::covariance::Dense;
/// use strapdown::estimate::gaussian::Ekf;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, Estimator, Geodetic, GyroBiasWalk, GyroNoise, ImuIncrement,
///     Ins, InsConfig, InsNoise, LatitudeLongitude, MagBiasWalk, WindWalk, Micros, NavState15, Rot, SensorEvent,
///     SensorSample, StartBiases, StartSigmas, StartState, Vec3,
/// };
///
/// let place = Geodetic::new(
///     LatitudeLongitude {
///         latitude: Angle::new::<angle::degree>(45.0),
///         longitude: Angle::new::<angle::degree>(-75.0),
///     },
///     Length::new::<length::meter>(100.0),
/// )?;
/// let start = StartState {
///     time: Micros(0),
///     position: place.to_ecef(),
///     velocity: Vec3::zeros(),
///     attitude: place.ned_to_ecef() * Rot::level_north(),
///     biases: StartBiases::default(),
///     sigmas: StartSigmas {
///         position: Length::new::<length::meter>(2.0),
///         velocity: Velocity::new::<velocity::meter_per_second>(0.2),
///         tilt: Angle::new::<angle::degree>(1.0),
///         heading: Angle::new::<angle::degree>(3.0),
///         accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///         // A filter with 15 states ignores these two, and their walks below.
///         baro_bias: Length::new::<length::meter>(100.0),
///         mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
///     },
/// };
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// };
///
/// // For an unscented filter, write `Ukf` here.
/// // The covariance reset helps after a long gap in the IMU data.
/// let filter: Ekf<NavState15<f64>> =
///     Ekf::new(start.mean(), Dense::new(start.covariance()?)?)?.with_covariance_reset(true);
/// let mut ins = Ins::new(filter, start.time, InsConfig::new(noise))?;
///
/// let sample = SensorEvent {
///     measured_at: Micros(10_000),
///     available_at: Micros(10_000),
///     sample: SensorSample::Imu(ImuIncrement {
///         angle: Vec3::zeros(),
///         velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, -0.0981),
///         interval: Micros(10_000),
///     }),
/// };
/// ins.handle(&sample, &mut |report| println!("{report:?}"))?;
///
/// // The solution is along the Earth-fixed axes. Its place turns it to north, east and down.
/// let solution = ins.solution();
/// assert_eq!(solution.time, Micros(10_000));
/// let place = Geodetic::from_ecef(&solution.position)?;
/// let latitude = place.latitude().get::<angle::degree>();
/// assert!((latitude - 45.0).abs() < 1e-9);
/// let to_ned = place.ned_to_ecef().inverse();
/// let velocity = (to_ned * solution.velocity).get::<velocity::meter_per_second>();
/// let (north, east, down) = (velocity.x, velocity.y, velocity.z);
/// assert!(north.abs() < 0.01 && east.abs() < 0.01 && down.abs() < 0.01);
/// let angles = (to_ned * solution.attitude).roll_pitch_heading();
/// let (roll, pitch) = (angles.roll.get::<angle::degree>(), angles.pitch.get::<angle::degree>());
/// let heading = angles.heading.get::<angle::degree>();
/// assert!(roll.abs() < 0.01 && pitch.abs() < 0.01 && heading.abs() < 0.01);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Ins<F, T, const E: usize, const N: usize, X = NoCustom, H = OnTime<F, T, E, N>, const AHEAD: usize = 4> {
    /// The filter, and what is stored to take in late measurements.
    history: H,
    config: InsConfig,
    /// The end of the newest IMU interval, also while a gap after it is open.
    current: Micros,
    /// The motion from the time of `history` to `current`, if they differ.
    pending: Option<Motion>,
    /// The newest raw IMU sample.
    previous: Option<ImuIncrement>,
    /// The gap in the IMU data that began at `current`, until the filter is across it.
    gap: Option<OpenGap>,
    /// Never holds a measurement from before `current`.
    waiting: Waiting<X, AHEAD>,
    /// Whether the vehicle stands, if the config asks for that.
    rest: Option<Rest>,
    /// Levels the state without fixes, if the config asks for that.
    level: Option<Leveling>,
    filter: PhantomData<fn() -> (F, T)>,
}

impl<
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    const E: usize,
    const N: usize,
    const B: u32,
> Ins<F, T, E, N, NoCustom, OnTime<F, T, E, N>>
{
    /// An INS that runs `filter`, whose state is the one at `start`.
    ///
    /// # Errors
    ///
    /// Returns what [`with_custom`](Self::with_custom) does.
    pub fn new(filter: F, start: Micros, config: InsConfig) -> Result<Self, NavError> {
        Self::with_custom(filter, start, config)
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X> Ins<F, T, E, N, X, OnTime<F, T, E, N>>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
{
    /// An INS that runs `filter`, whose state is the one at `start`, and that also takes measurements of the type `X`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a noise, the lever arm, the magnetic field, the part of it that isn't
    /// modeled, the [`lasting_gnss_error`](InsConfig::lasting_gnss_error) or a limit of [`standstill`](InsConfig::standstill) is a NaN or an infinity in `config`. Returns
    /// [`NavError::Invalid`] if a noise, the part that isn't modeled, a lasting error or such a limit is negative, if the config has a magnetic field but the filter no [states](NavState#extra-states) for
    /// the bias of the magnetometer, if the filter interval is zero, if the gate's probability is not between 0 and 1
    /// or rounds to one of them in `T`, and if its inflation is below 1 or not finite. Both say which one it is.
    pub fn with_custom(filter: F, start: Micros, config: InsConfig) -> Result<Self, NavError> {
        config.check()?;
        if config.magnetic_field.is_some() && Groups::chosen::<N, B>().mag.is_none() {
            return Err(NavError::Invalid {
                what: "magnetic field for a filter without a magnetometer's bias",
            });
        }
        Ok(Self {
            history: OnTime::new(GatedFilter::new(filter, &config)?, start),
            config,
            current: start,
            pending: None,
            previous: None,
            gap: None,
            waiting: Waiting::default(),
            level: config
                .unaided_acceleration
                .map(|sigma| Leveling::new(sigma, config.moves_nose_first, start)),
            rest: config
                .standstill
                .map(|limits| Rest::new(limits, config.gate.as_ref()))
                .transpose()?,
            filter: PhantomData,
        })
    }

    /// The same INS, but one that goes back for a [late measurement](Self#late-measurements): it stores the last `STEPS`
    /// steps, and calculates anew all that came after the measurement.
    ///
    /// The last 200 ms are 20 steps at the default [filter interval](InsConfig::filter_interval) of 10 ms, and **every
    /// measurement in that time takes two more**: one for itself, and one because it splits a step. A
    /// [standstill](Self#standing-still) is a measurement every 200 ms. A gap in the IMU data takes at most ten. If there are too few, the late measurement is reported as unused.
    ///
    /// Call this before the first event, because there is no going back to before it, and before
    /// [`with_room_ahead`](Self::with_room_ahead): an INS with another room than four has no such method.
    pub fn with_rollback<const STEPS: usize>(self) -> RollbackIns<F, T, E, N, STEPS, X> {
        let history = WithRollback::new(self.history, self.config);
        Ins {
            history,
            config: self.config,
            current: self.current,
            pending: self.pending,
            previous: self.previous,
            gap: self.gap,
            waiting: self.waiting,
            rest: self.rest,
            level: self.level,
            filter: PhantomData,
        }
    }

    /// The same INS, but one whose filter waits for [late measurements](Self#late-measurements): it stays `STEPS` steps
    /// behind, and up to `WAITING` measurements wait for it.
    ///
    /// The last 200 ms are 20 steps at the default [filter interval](InsConfig::filter_interval) of 10 ms, and **every
    /// measurement in that time that comes without a delay takes one more**, because it splits a step. A
    /// [standstill](Self#standing-still) is one every 200 ms, and also has to wait. If there are too few, the late measurement is reported as unused, and so is one for which there is no place left to wait.
    ///
    /// Call this before the first event, because the filter can't go back to before it, and before
    /// [`with_room_ahead`](Self::with_room_ahead): an INS with another room than four has no such method.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Filter`] if the state of the filter isn't finite.
    pub fn with_delayed_horizon<const STEPS: usize, const WAITING: usize>(
        self,
    ) -> Result<DelayedHorizonIns<F, T, E, N, STEPS, WAITING, X>, NavError> {
        Ok(Ins {
            history: WithDelayedHorizon::new(self.history, self.config)?,
            config: self.config,
            current: self.current,
            pending: self.pending,
            previous: self.previous,
            gap: self.gap,
            waiting: self.waiting,
            rest: self.rest,
            level: self.level,
            filter: PhantomData,
        })
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X, H, const AHEAD: usize> Ins<F, T, E, N, X, H, AHEAD>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
    H: History<F, T, E, N, X>,
{
    /// The same INS, but one in which `ROOM` measurements of each sensor can [wait](Self#events) for the IMU data that
    /// cover them, and not four.
    ///
    /// A measurement waits only while it is stamped later than the newest IMU sample. Where the IMU is much faster
    /// than every other sensor, two are enough, and each place less saves the size of seven measurements: 0.8 kB of the
    /// 3.4 kB that four take. A longer [gap](Self#gaps-in-the-imu-data) in the IMU data needs more. With none, a measurement from after
    /// the newest IMU sample is reported as unused.
    ///
    /// **Call this last**, after [`with_rollback`](Self::with_rollback) or
    /// [`with_delayed_horizon`](Self::with_delayed_horizon): those two exist only for the room of four, so after this
    /// the compiler finds no such method.
    ///
    /// Before the first event nothing waits, and `report` is never called: `|_| {}` does. Later, the measurements that
    /// wait move over in the order in which they came, and each for which there is no room any more is reported as
    /// [`Outcome::Unused`](crate::Outcome::Unused), as it would have been had the room been this small all along.
    pub fn with_room_ahead<const ROOM: usize>(
        self,
        mut report: impl FnMut(MeasurementReport),
    ) -> Ins<F, T, E, N, X, H, ROOM> {
        Ins {
            history: self.history,
            config: self.config,
            current: self.current,
            pending: self.pending,
            previous: self.previous,
            gap: self.gap,
            waiting: self.waiting.with_room(&mut report),
            rest: self.rest,
            level: self.level,
            filter: PhantomData,
        }
    }

    /// The filter at [`filter_time`](Self::filter_time), for what a filter of your own knows beside its mean and covariance.
    pub fn filter(&self) -> &F {
        self.history.filter()
    }

    /// The mean of the filter at [`filter_time`](Self::filter_time).
    pub fn state(&self) -> NavState<T, E, N, B> {
        self.history.filter().mean()
    }

    /// The covariance of the filter at [`filter_time`](Self::filter_time), in the order of the
    /// error state of [`NavState`] and in SI units.
    pub fn covariance(&self) -> SMatrix<T, N, N> {
        self.history.filter().covariance()
    }

    /// The time of the filter's own state. It can be earlier than the newest IMU sample, by less
    /// than the [`filter_interval`](InsConfig::filter_interval), and by the whole delay with a
    /// [delayed horizon](Self::with_delayed_horizon).
    pub fn filter_time(&self) -> Micros {
        self.history.filter_time()
    }

    /// Takes in a measurement that this library doesn't know and that was valid at `measured_at`. It is fused, waits or is
    /// too late as described for [`Ins`], and `report` is called as in [`handle`](Estimator::handle).
    ///
    /// # Errors
    ///
    /// Returns the error of [`CustomMeasurement::check`], and then nothing has changed. If the measurement is fused at
    /// once, returns that of [`CustomMeasurement::fuse`], and [`NavError::Filter`] if the filter can't predict to its
    /// time. Either way it is then reported as [`Outcome::Unused`](crate::Outcome::Unused). If it waits, a later call of
    /// `handle` returns these.
    pub fn handle_custom(
        &mut self,
        measured_at: Micros,
        measurement: X,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        measurement.check()?;
        let measurement = Measurement::Custom {
            kind: measurement.kind(),
            degrees_of_freedom: measurement.degrees_of_freedom(),
            measurement,
        };
        let stamped = Stamped {
            measured_at,
            measurement,
        };
        self.handle_measurement(stamped, report)
    }

    /// Takes in an IMU sample whose interval ends at `end`. If a gap came before it, that is bridged first.
    fn handle_imu(
        &mut self,
        end: Micros,
        increment: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        self.check_imu(end, increment)?;
        let mut outcome = Ok(());
        if let Some(gap) = self.gap {
            outcome = self.bridge(&gap, increment, report);
            if self.history.time() < gap.end {
                // A prediction failed. The next sample tries again from there.
                return outcome;
            }
            self.gap = None;
        }
        let noise = self.config.noise;
        let motion = self.motion_of(increment);
        let state = self.history.present();
        let force = self.level.as_mut().and_then(|level| level.look(&motion, end, &state));
        let taken_in = self.integrate(end, motion, &noise, report);
        if self.current < end {
            // A prediction failed, and the rest of the increment is lost.
            self.let_go();
            return outcome.and(taken_in);
        }
        let stood = self.look_for_standstill(increment, report);
        let levelled = force.map_or(Ok(()), |force| self.level_with(force, report));
        outcome.and(taken_in).and(stood).and(levelled)
    }

    /// Fuses the mean specific force of the second that has just ended, as that of a vehicle that doesn't accelerate.
    fn level_with(&mut self, force: MeanForce, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let stamped = Stamped {
            measured_at: self.current,
            measurement: Measurement::Gravity(force),
        };
        let noise = self.config.noise;
        self.fuse(stamped, &noise, report)
    }

    /// Notes that something shows the velocity, so that there is no need to level the state.
    const fn note_aid(&mut self) {
        if let Some(level) = &mut self.level {
            level.note_aid(self.current);
        }
    }

    /// The motion that the filter is to integrate for `increment`: that of an IMU at rest while the state is held.
    fn motion_of(&mut self, increment: &ImuIncrement) -> Motion {
        let motion = Motion::corrected(self.previous.as_ref(), increment);
        self.previous = Some(*increment);
        let present = self.history.present();
        let at_rest = self.rest.as_mut().and_then(|rest| rest.hold_back(increment, &present));
        at_rest.map_or(motion, |at_rest| Motion::corrected(None, &at_rest))
    }

    /// Looks for a standstill afresh, and gives the filter what was withheld from it.
    fn let_go(&mut self) {
        if let Some(rest) = &mut self.rest {
            rest.start_over();
        }
        if let Some(level) = &mut self.level {
            level.start_over();
        }
        self.release_withheld();
    }

    /// If the vehicle moved while its state was held, adds that to the motion that the filter has yet to integrate.
    fn release_withheld(&mut self) {
        if let Some(withheld) = self.rest.as_mut().and_then(Rest::release) {
            self.pending = Some(self.pending.map_or(withheld, |pending| pending.then(&withheld)));
        }
    }

    /// Finds out whether the vehicle stood while the IMU measured `increment` and before, and fuses that.
    fn look_for_standstill(
        &mut self,
        increment: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let noise = self.config.noise;
        let Some(rest) = &mut self.rest else {
            return Ok(());
        };
        let limits = rest.limits();
        let Some(standing) = rest.look(increment, &noise)? else {
            self.release_withheld();
            return Ok(());
        };
        let predicted = self.predict(&noise, report);
        if predicted.is_err() || !is_believable(&self.history.present(), &self.covariance(), &standing.means, limits) {
            self.release_withheld();
            return predicted;
        }
        let stamped = Stamped {
            measured_at: self.current,
            measurement: Measurement::Standing(standing),
        };
        let now = self.current;
        // An INS that goes back for late measurements gives this report later. Then what is believable has to do.
        let mut is_refused = false;
        let fused = self.fuse(stamped, &noise, &mut |made| {
            let is_this = made.kind == MeasurementKind::StandingStill && made.measured_at == now;
            is_refused |= is_this && made.outcome != crate::Outcome::Accepted;
            report(made);
        });
        if let Some(rest) = self.rest.as_mut().filter(|_| !is_refused) {
            rest.hold();
            // The filter gets made-up data from now on, which say nothing about the tilt.
            self.note_aid();
        }
        self.release_withheld();
        fused
    }

    /// Takes the filter to the end of the gap with samples made up from the one before it and the one `after` it, and
    /// fuses the waiting measurements inside it. If it got stuck in the gap before, it goes on from there.
    fn bridge(
        &mut self,
        open: &OpenGap,
        after: &ImuIncrement,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let sensors = self.config.noise;
        let mut outcome = Ok(());
        if self.history.time() < open.start {
            outcome = self.predict(&sensors, report);
            if self.history.time() < open.start {
                return outcome;
            }
        }
        let gap = Gap::new(open, after, &self.history.present());
        let noise = gap.noise(&sensors);
        for (end, sample) in gap.samples(self.current, self.config.filter_interval) {
            let motion = Motion::corrected(self.previous.as_ref(), &sample);
            self.previous = Some(sample);
            let taken_in = self.integrate(end, motion, &noise, report);
            outcome = outcome.and(taken_in);
            if self.current < end {
                return outcome;
            }
        }
        let predicted = self.predict(&noise, report);
        outcome.and(predicted)
    }

    /// Takes in the `motion` from the current time to `end`, and fuses the waiting measurements inside it.
    fn integrate(
        &mut self,
        end: Micros,
        motion: Motion,
        noise: &InsNoise,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut rest = Some(motion);
        let mut outcome = Ok(());
        while let Some(stamped) = self.waiting.take_oldest_until(end) {
            rest = self.advance(rest, stamped.measured_at, end);
            let fused = self.fuse(stamped, noise, report);
            outcome = outcome.and(fused);
            if self.history.time() < self.current {
                // The prediction failed.
                return outcome;
            }
        }
        self.advance(rest, end, end);
        let lag = self.current.since(self.history.time());
        if lag.is_some_and(|lag| lag >= self.config.filter_interval) {
            let predicted = self.predict(noise, report);
            outcome = outcome.and(predicted);
        }
        outcome
    }

    /// Notes a gap in the IMU data from `start` to `until`. The first sample after it says how to bridge it.
    fn handle_gap(&mut self, start: Micros, until: Micros) -> Result<(), NavError> {
        if until <= start {
            return Err(NavError::Invalid { what: "imu gap" });
        }
        let expected = self.next_start();
        if start != expected {
            return Err(NavError::TimeMismatch { expected, found: start });
        }
        let gap = self.gap.get_or_insert(OpenGap {
            start,
            end: until,
            before: self.previous,
        });
        gap.end = until;
        self.let_go();
        Ok(())
    }

    /// Fuses a measurement if its time has come, keeps it if that is still ahead, and drops it if it has
    /// passed, if this INS can't use any of its kind, or if it is a pressure that has no height.
    fn handle_measurement(
        &mut self,
        stamped: Stamped<X>,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        if !self.can_use(&stamped.measurement) {
            stamped.report_unused(report);
            return Ok(());
        }
        stamped.measurement.check()?;
        let has_no_height = matches!(&stamped.measurement, Measurement::Baro(sample) if !sample.has_height());
        let oldest = self.history.horizon().unwrap_or(self.current);
        if has_no_height || stamped.measured_at < oldest {
            stamped.report_unused(report);
            return Ok(());
        }
        if stamped.measured_at <= self.current {
            let noise = self.config.noise;
            self.fuse(stamped, &noise, report)?;
        } else if let Some(dropped) = self.waiting.insert(stamped) {
            dropped.report_unused(report);
        }
        Ok(())
    }

    /// Whether the state and the settings have what it takes to use a measurement like this one.
    fn can_use(&self, measurement: &Measurement<X>) -> bool {
        match measurement {
            Measurement::Gnss(_)
            | Measurement::Position(_)
            | Measurement::Velocity(_)
            | Measurement::Odometry(_)
            | Measurement::Custom { .. } => true,
            // It comes from the INS itself, if the config asks for it.
            Measurement::Standing(_) => self.rest.is_some(),
            Measurement::Gravity(_) => self.level.is_some(),
            // `Ins::new` lets no filter without states for the magnetometer's bias have a field.
            Measurement::Baro(_) => Groups::chosen::<N, B>().baro.is_some(),
            Measurement::Mag(_) => self.config.magnetic_field.and_then(horizontal).is_some(),
            Measurement::Airspeed { .. } => Groups::chosen::<N, B>().wind.is_some(),
            Measurement::WaterSpeed(_) => Groups::chosen::<N, B>().water_current.is_some(),
        }
    }

    /// When the next IMU interval or gap must start.
    fn next_start(&self) -> Micros {
        self.gap.map_or(self.current, |gap| gap.end)
    }

    /// Checks the numbers of an IMU sample, and that its interval follows on from what came before.
    fn check_imu(&self, end: Micros, increment: &ImuIncrement) -> Result<(), NavError> {
        increment.check()?;
        let start = self.next_start();
        if end.since(increment.interval) == Some(start) {
            return Ok(());
        }
        let expected = Micros(start.0.saturating_add(increment.interval.0));
        Err(NavError::TimeMismatch { expected, found: end })
    }

    /// Moves the current time on to `time`, no later than `end`. `rest` is the motion from the
    /// current time to `end`; what is left of it after `time` is returned.
    fn advance(&mut self, rest: Option<Motion>, time: Micros, end: Micros) -> Option<Motion> {
        let motion = rest?;
        let elapsed = time.since(self.current)?;
        let whole = end.since(self.current)?;
        if elapsed == Micros(0) {
            return rest;
        }
        let (part, rest) = if elapsed < whole {
            let (before, after) = motion.split(elapsed.as_seconds() / whole.as_seconds());
            (before, Some(after))
        } else {
            (motion, None)
        };
        self.pending = Some(self.pending.map_or(part, |pending| pending.then(&part)));
        self.current = time;
        rest
    }

    /// Predicts the filter through the pending motion, whose samples have this `noise`, to the current time.
    fn predict(&mut self, noise: &InsNoise, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        if let Some(motion) = self.pending {
            let step = Step {
                motion,
                noise: noise.into(),
                gyro_rate: self.gyro_rate(),
            };
            // A filter that lags behind fuses here what it has kept.
            let mut is_aided = false;
            let predicted = self.history.predict(&self.config, step, self.current, &mut |made| {
                is_aided |= shows_velocity(&made);
                report(made);
            });
            if is_aided {
                self.note_aid();
            }
            if self.history.time() == self.current {
                self.pending = None;
            }
            return predicted;
        }
        Ok(())
    }

    /// Fuses a measurement from no later than the current time. If the filter isn't there yet, it is predicted first. If
    /// that fails, the measurement is reported as unused.
    fn fuse(
        &mut self,
        stamped: Stamped<X>,
        noise: &InsNoise,
        report: &mut dyn FnMut(MeasurementReport),
    ) -> Result<(), NavError> {
        let mut outcome = Ok(());
        if self.history.time() < stamped.measured_at {
            outcome = self.predict(noise, report);
            if self.history.time() < stamped.measured_at {
                stamped.report_unused(report);
                return outcome;
            }
        }
        let mut is_aided = false;
        let fused = self.history.update(&self.config, stamped, &mut |made| {
            is_aided |= shows_velocity(&made);
            report(made);
        });
        if is_aided {
            self.note_aid();
        }
        outcome.and(fused)
    }

    /// What the gyroscope read over the newest IMU interval.
    fn gyro_rate(&self) -> Vec3<Body, AngularRate> {
        self.previous
            .map_or_else(Vec3::zeros, |sample| sample.angle / sample.interval.as_time())
    }
}

impl<F, T, const E: usize, const N: usize, const B: u32, X, H, const AHEAD: usize> Estimator
    for Ins<F, T, E, N, X, H, AHEAD>
where
    F: InsFilter<T, E, N, B> + Filter<State = NavState<T, E, N, B>>,
    T: RealField + Copy,
    X: CustomMeasurement<F, T>,
    H: History<F, T, E, N, X>,
{
    /// Takes in one event, as described for [`Ins`].
    ///
    /// # Errors
    ///
    /// These change nothing, and the next good event is accepted:
    ///
    /// - [`NavError::NonFinite`] if IMU data, a fix or a sample that could be used hold a NaN or an infinity.
    /// - [`NavError::TimeMismatch`] if IMU data or a gap do not follow on from what came before.
    ///   It gives the stamp that was needed and the one that was found.
    /// - [`NavError::Invalid`] if an IMU interval or a gap is empty, if a covariance of a fix is not
    ///   symmetric, within rounding, and positive definite, or if the deviation of a barometer, a magnetometer or an
    ///   airspeed sensor is not more than zero.
    /// - [`NavError::NearEarthCentre`] if a fix is within 50 km of the Earth's centre.
    ///
    /// [`NavError::Filter`] means that a step of the filter failed:
    ///
    /// - If it was an update, what is left of its measurement is dropped and reported as
    ///   [`Outcome::Unused`](crate::Outcome::Unused). The rest of the event is still handled before
    ///   the error is returned.
    /// - If it was a prediction, the event is abandoned there, and a measurement that needed the prediction
    ///   is reported as unused too. The next IMU interval or gap must start at the time of the
    ///   [`solution`](Self::solution) or, if a gap is still open, at its end.
    ///
    /// If several steps fail, the first error is returned.
    /// With [late measurements](Ins#late-measurements), the error of an update can come with a later event.
    fn handle(&mut self, event: &SensorEvent, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        let measured_at = event.measured_at;
        let measurement = match event.sample {
            SensorSample::Imu(increment) => return self.handle_imu(measured_at, &increment, report),
            SensorSample::ImuGap { until } => return self.handle_gap(measured_at, until),
            SensorSample::Gnss(fix) => Measurement::Gnss(fix),
            SensorSample::Baro(sample) => Measurement::Baro(sample),
            SensorSample::Mag(sample) => Measurement::Mag(sample),
            SensorSample::Position(fix) => Measurement::Position(fix),
            SensorSample::Velocity(fix) => Measurement::Velocity(fix),
            SensorSample::Airspeed(sample) => Measurement::Airspeed {
                sample,
                slips: self.config.sideslip.is_some(),
            },
            // An INS doesn't know how high the ground is, and a spare IMU is for a `RedundantIns`.
            SensorSample::Range(_) | SensorSample::SpareImu(_) => return Ok(()),
            SensorSample::Odometry(sample) if sample.forward.is_some() || sample.right.is_some() => {
                Measurement::Odometry(sample)
            }
            SensorSample::WaterSpeed(sample) => Measurement::WaterSpeed(sample),
            // A turn rate alone says nothing that the gyroscope doesn't.
            SensorSample::Odometry(sample) => {
                report(MeasurementReport::unused(
                    measured_at,
                    MeasurementKind::Odometry(sample.source),
                    sample.count(),
                ));
                return Ok(());
            }
            SensorSample::Custom(sample) => {
                if let Some(measurement) = X::from_sample(&sample) {
                    return self.handle_custom(measured_at, measurement, report);
                }
                report(sample.unused(measured_at));
                return Ok(());
            }
            SensorSample::Heading(fix) => {
                report(MeasurementReport::unused(
                    measured_at,
                    MeasurementKind::Heading(fix.source),
                    1,
                ));
                return Ok(());
            }
        };
        let stamped = Stamped {
            measured_at,
            measurement,
        };
        self.handle_measurement(stamped, report)
    }

    /// The filter's mean, carried forward by the mechanization to the end of the newest IMU
    /// interval. While a gap is open, that is where the gap begins.
    ///
    /// The covariances are the filter's own, at [`filter_time`](Ins::filter_time), turned into
    /// north, east and down at the solution's position. That of the position also has the variances of the
    /// [`lasting_gnss_error`](InsConfig::lasting_gnss_error). They are NaN if that position has no
    /// latitude, being within 50 km of the Earth's centre or not finite.
    fn solution(&self) -> NavSolution {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        let mean = self.history.present();
        let state = self.pending.map_or(mean, |motion| mechanize(&mean, &motion));
        let covariance = self.history.filter().covariance().map(wide);
        let to_ned = Geodetic::from_ecef(&state.position)
            .ok()
            .map(|place| place.ned_to_ecef().inverse());
        NavSolution {
            time: self.current,
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            accel_bias: state.accel_bias(),
            gyro_bias: state.gyro_bias(),
            position_covariance: with_deviations(
                &block_along_ned(&covariance, 0, to_ned),
                self.lasting_position_error(),
                1.0,
            ),
            velocity_covariance: block_along_ned(&covariance, 3, to_ned),
            attitude_covariance: block_along_ned(&covariance, 6, to_ned),
        }
    }

    /// NaN if the position has no latitude, as in the [`solution`](Self::solution).
    fn joint_covariance(&self) -> SMatrix<f64, 9, 9> {
        let mean = self.history.present();
        let position = self.pending.map_or(mean, |motion| mechanize(&mean, &motion)).position;
        let Ok(place) = Geodetic::from_ecef(&position) else {
            return SMatrix::repeat(f64::NAN);
        };
        let to_ned = place.ned_to_ecef().inverse().raw().to_rotation_matrix().into_inner();
        let mut each = SMatrix::<f64, 9, 9>::zeros();
        for start in [0, 3, 6] {
            each.fixed_view_mut::<3, 3>(start, start).copy_from(&to_ned);
        }
        let covariance = self.history.filter().covariance().map(wide);
        let mut joint = each * covariance.fixed_view::<9, 9>(0, 0) * each.transpose();
        for (state, deviation) in self.lasting_position_error().into_iter().enumerate() {
            if let Some(variance) = joint.get_mut((state, state)) {
                *variance += deviation.value * deviation.value;
            }
        }
        joint
    }

    fn finish(&mut self, report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.history.finish(report)
    }

    /// The [`lasting_gnss_error`](InsConfig::lasting_gnss_error).
    fn lasting_position_error(&self) -> [Length; 3] {
        if Groups::chosen::<N, B>().gnss_error.is_some() {
            // The filter has states for it, so its own covariance of the position already counts it.
            return [Length::default(); 3];
        }
        match self.config.lasting_gnss_error {
            LastingGnssError::AsStated | LastingGnssError::AsStatedByMore(_) => self.history.stated_by_receiver(),
            LastingGnssError::NorthEastDown(deviations) => deviations,
        }
    }
}

/// The filter's own covariance of the position at `mean`, along north, east and down and without lasting errors.
fn own_position_covariance<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
    mean: &NavState<T, E, N, B>,
    covariance: &SMatrix<T, N, N>,
) -> Covariance<Ned, Position> {
    let to_ned = Geodetic::from_ecef(&mean.position)
        .ok()
        .map(|place| place.ned_to_ecef().inverse());
    block_along_ned(&covariance.map(wide), 0, to_ned)
}

/// The covariance of the three error states from `first` on, which are along the Earth-fixed axes, along
/// north, east and down. NaN without `to_ned`. The caller's type says what the three measure.
fn block_along_ned<Q: Quantity, const N: usize>(
    covariance: &SMatrix<f64, N, N>,
    first: usize,
    to_ned: Option<Rot<Ecef, Ned>>,
) -> Covariance<Ned, Q> {
    to_ned.map_or_else(
        || Covariance::from_si(Matrix3::repeat(f64::NAN)),
        |to_ned| to_ned * Covariance::from_si(covariance.fixed_view::<3, 3>(first, first).into_owned()),
    )
}

/// `covariance` and `times` that of independent errors with these `deviations`. With -1, it takes them out again.
pub(crate) fn with_deviations(
    covariance: &Covariance<Ned, Position>,
    deviations: [Length; 3],
    times: f64,
) -> Covariance<Ned, Position> {
    let variances = Vector3::from(deviations.map(|deviation| deviation.value * deviation.value));
    Covariance::from_si(covariance.si() + Matrix3::from_diagonal(&variances) * times)
}

#[cfg(test)]
mod aiding_tests;

#[cfg(test)]
mod airspeed_tests;

#[cfg(test)]
mod gap_tests;

#[cfg(test)]
mod late_tests;

#[cfg(test)]
mod odometry_tests;

#[cfg(test)]
mod water_tests;

#[cfg(test)]
mod level_tests;

#[cfg(test)]
mod outside_tests;

#[cfg(test)]
mod rest_tests;

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;
    use std::vec::Vec;

    use core::num::NonZeroU32;

    use estimate::FilterError;
    use estimate::covariance::{Covariance as _, Dense};
    use estimate::filter::{Filter, InflateObserved, Predict, Update, UpdateReport};
    use estimate::gaussian::{Ekf, Ukf};
    use estimate::manifold::Manifold;
    use estimate::model::{MeasurementModel, ProcessModel};
    use nalgebra::{Matrix2, Matrix3, RealField, Rotation3, SMatrix, Vector2, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::{GateConfig, Ins, InsConfig, own_position_covariance};
    use crate::state::narrow;
    use crate::{
        AccelBiasWalk, AccelNoise, AngularRate, BaroBiasWalk, Body, Covariance, Doubt, EcefPoint, Estimator,
        FixVelocity, Geodetic, GnssFix, GroundVelocityModel, GyroBiasWalk, GyroNoise, HealthLimits, ImuIncrement,
        InsFilter, InsNoise, LastingGnssError, LatitudeLongitude, MagBiasWalk, MeasurementKind, MeasurementReport,
        Micros, Motion, NavError, NavHealth, NavQuantity, NavSolution, NavState15, NavState16, Ned, Outcome,
        PositionModel, RangeSample, RollPitchHeading, Rot, SensorEvent, SensorSample, StartBiases, StartSigmas,
        StartState, Vec3, VelocityModel, WindWalk, earth_rate, gravity, mechanize,
    };

    pub(super) type State = NavState15<f64>;
    pub(super) type Matrix15 = SMatrix<f64, 15, 15>;
    pub(super) type EkfIns = Ins<Ekf<State>, f64, 0, 15>;

    /// The usual IMU interval: 10 ms.
    pub(super) const STEP: Micros = Micros(10_000);

    /// A vehicle at rest at 45 degrees north, level and heading north-east.
    pub(super) fn start() -> StartState {
        let place = Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(45.0),
                longitude: Angle::new::<angle::degree>(-75.0),
            },
            Length::new::<length::meter>(100.0),
        )
        .unwrap();
        let north_east = RollPitchHeading {
            heading: Angle::new::<angle::radian>(0.8),
            ..RollPitchHeading::default()
        };
        StartState {
            time: Micros(0),
            position: place.to_ecef(),
            velocity: Vec3::zeros(),
            attitude: place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(north_east),
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::radian>(0.01),
                heading: Angle::new::<angle::radian>(0.03),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
                baro_bias: Length::new::<length::meter>(0.5),
                mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(0.4),
            },
        }
    }

    pub(super) fn config() -> InsConfig {
        InsConfig {
            gnss_lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
            ..InsConfig::new(InsNoise {
                accel: AccelNoise::per_root_hertz::<acceleration::meter_per_second_squared>(0.05),
                gyro: GyroNoise::per_root_hertz::<angular_velocity::radian_per_second>(1e-3),
                accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
                gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-5),
                baro_bias: BaroBiasWalk::per_root_second::<length::meter>(0.1),
                mag_bias: MagBiasWalk::from_si(0.0),
                wind: WindWalk::LIGHT_TURBULENCE,
                blocks: crate::BlockNoise::DEFAULT,
            })
        }
    }

    pub(super) fn ekf() -> Ekf<State> {
        Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap()
    }

    pub(super) fn ekf_with_baro_bias() -> Ekf<NavState16<f64>> {
        Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap()
    }

    pub(super) fn ins_with(config: InsConfig) -> EkfIns {
        Ins::new(ekf(), start().time, config).unwrap()
    }

    pub(super) fn event(at: u64, sample: SensorSample) -> SensorEvent {
        SensorEvent {
            measured_at: Micros(at),
            available_at: Micros(at),
            sample,
        }
    }

    /// What an IMU at rest reports over `interval`.
    pub(super) fn rest(interval: Micros) -> ImuIncrement {
        let to_body = start().attitude.inverse();
        ImuIncrement {
            angle: to_body * earth_rate() * interval.as_time(),
            velocity: to_body * -gravity(&start().position) * interval.as_time(),
            interval,
        }
    }

    /// The IMU sample of a vehicle at rest over the 10 ms up to `end`.
    pub(super) fn imu(end: u64) -> SensorEvent {
        event(end, SensorSample::Imu(rest(STEP)))
    }

    /// Ten milliseconds of turning and accelerating, different for each `index`.
    pub(super) fn moving(index: u32) -> ImuIncrement {
        let index = f64::from(index);
        ImuIncrement {
            angle: Vec3::forward_right_down::<angle::radian>(0.004 - 0.001 * index, -0.006, 0.01 + 0.002 * index),
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.05, 0.02 * index, -0.1),
            interval: STEP,
        }
    }

    /// A fix with a full velocity from a receiver on the vehicle at rest, `offset` metres off.
    pub(super) fn fix(offset: f64) -> GnssFix {
        let antenna = start().position + start().attitude * config().gnss_lever_arm;
        GnssFix {
            position: antenna + Vec3::earth_fixed::<length::meter>(offset, -offset, offset),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1.5, 1.5, 3.0]),
            has_height: true,
            velocity: FixVelocity::Full {
                velocity: Vec3::earth_fixed::<velocity::meter_per_second>(0.05 * offset, 0.0, -0.05 * offset),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1, 0.1, 0.2]),
            },
        }
    }

    /// A velocity over the ground in m/s, good to `deviation` along north and east.
    fn over_ground(north: f64, east: f64, deviation: f64) -> FixVelocity {
        FixVelocity::Ground {
            north: Velocity::new::<velocity::meter_per_second>(north),
            east: Velocity::new::<velocity::meter_per_second>(east),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([deviation; 2]),
        }
    }

    pub(super) fn gnss(at: u64) -> SensorEvent {
        event(at, SensorSample::Gnss(fix(0.5)))
    }

    pub(super) fn gap(start: u64, until: u64) -> SensorEvent {
        event(start, SensorSample::ImuGap { until: Micros(until) })
    }

    /// Handles `event` and returns what was reported, with the result.
    pub(super) fn try_handle(
        ins: &mut impl Estimator,
        event: &SensorEvent,
    ) -> (Vec<MeasurementReport>, Result<(), NavError>) {
        let mut reports = Vec::new();
        let result = ins.handle(event, &mut |report| reports.push(report));
        (reports, result)
    }

    /// Handles `events`, which must all succeed, and returns what was reported.
    pub(super) fn handle_all(ins: &mut impl Estimator, events: &[SensorEvent]) -> Vec<MeasurementReport> {
        let mut reports = Vec::new();
        for event in events {
            let (new, result) = try_handle(ins, event);
            assert_eq!(result, Ok(()), "at {:?}", event.measured_at);
            reports.extend(new);
        }
        reports
    }

    /// The time in microseconds, kind and outcome of each report.
    pub(super) fn summary(reports: &[MeasurementReport]) -> Vec<(u64, MeasurementKind, Outcome)> {
        let line = |report: &MeasurementReport| (report.measured_at.0, report.kind, report.outcome);
        reports.iter().map(line).collect()
    }

    /// The summary of one fix with a velocity, both parts of which had `outcome`.
    pub(super) fn both(at: u64, outcome: Outcome) -> [(u64, MeasurementKind, Outcome); 2] {
        [MeasurementKind::GnssPosition, MeasurementKind::GnssVelocity].map(|kind| (at, kind, outcome))
    }

    /// Everything about an INS that an ignored event must not change.
    pub(super) fn snapshot<F: InsFilter<f64, 0, 15>>(
        ins: &Ins<F, f64, 0, 15>,
    ) -> (State, Matrix15, Micros, NavSolution) {
        (ins.state(), ins.covariance(), ins.filter_time(), ins.solution())
    }

    /// Checks the state and covariance of `ins` against a filter that was run by hand.
    fn assert_matches<F: InsFilter<f64, 0, 15>>(ins: &Ins<F, f64, 0, 15>, by_hand: &Ekf<State>) {
        let error = ins.state().boxminus(by_hand.belief().mean()).amax();
        assert!(error < 1e-8, "state differs by {error:e}");
        let error = (ins.covariance() - by_hand.belief().covariance().dense()).amax();
        assert!(error < 1e-10, "covariance differs by {error:e}");
    }

    /// Fuses `fix` with a filter that is run by hand; returns the NIS of its two parts.
    fn fuse_by_hand(filter: &mut Ekf<State>, fix: &GnssFix, rate: Vec3<Body, AngularRate>) -> [f64; 2] {
        let lever_arm = config().gnss_lever_arm;
        let model = PositionModel::new(fix, lever_arm).unwrap();
        let position = filter.update(&model, &EcefPoint::new(fix.position)).unwrap();
        let FixVelocity::Full { velocity, covariance } = fix.velocity else {
            panic!("the fix needs a full velocity");
        };
        let model = VelocityModel::new(&fix.position, &covariance, lever_arm, rate).unwrap();
        let velocity = filter.update(&model, velocity.si()).unwrap();
        [position.nis(), velocity.nis()]
    }

    /// Handles 60 s of data at rest, with a fix a second that is off by up to a metre or so and
    /// falls between two IMU samples. Returns what was reported.
    fn handle_a_minute(ins: &mut impl Estimator) -> Vec<MeasurementReport> {
        let mut reports = Vec::new();
        let mut fixes = (504_000..60_000_000)
            .step_by(1_000_000)
            .zip([1.0, -0.7].into_iter().cycle())
            .peekable();
        for end in (10_000..=60_000_000).step_by(10_000) {
            while let Some((at, offset)) = fixes.next_if(|(at, _)| *at < end) {
                reports.extend(handle_all(ins, &[event(at, SensorSample::Gnss(fix(offset)))]));
            }
            reports.extend(handle_all(ins, &[imu(end)]));
        }
        reports
    }

    /// The solution after [`handle_a_minute`].
    fn solution_after_a_minute<F: InsFilter<f64, 0, 15>>(filter: F) -> NavSolution {
        let mut ins = Ins::new(filter, start().time, config()).unwrap();
        let reports = handle_a_minute(&mut ins);
        assert_eq!(reports.len(), 120);
        assert!(reports.iter().all(|report| report.outcome == Outcome::Accepted));
        ins.solution()
    }

    #[test]
    fn ekf_and_ukf_differ_by_one_constructor() {
        let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
        let ekf = solution_after_a_minute(Ekf::new(start().mean(), covariance()).unwrap());
        let ukf = solution_after_a_minute(Ukf::new(start().mean(), covariance()).unwrap());
        let difference = (ekf.position - ukf.position).norm().get::<length::meter>();
        assert!(difference < 0.01, "positions differ by {difference:e} m");
        assert!(difference > 0.0, "the two filters are the same");
        let error = (ekf.position - start().position).norm().get::<length::meter>();
        assert!(error < 1.0, "{error} m from the truth");
    }

    #[test]
    fn a_single_precision_filter_agrees_with_a_double_one() {
        let filter: Ekf<NavState15<f32>> =
            Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap();
        let mut single = Ins::new(filter, start().time, config()).unwrap();
        let mut double = ins_with(config());
        for ins in [&mut single as &mut dyn Estimator, &mut double] {
            for event in [imu(10_000), gnss(14_000), imu(20_000), imu(30_000)] {
                ins.handle(&event, &mut |report| assert!(report.nis.is_some())).unwrap();
            }
        }
        let difference = (single.solution().position - double.solution().position)
            .norm()
            .get::<length::meter>();
        assert!(difference < 1e-4, "positions differ by {difference:e} m");
    }

    #[test]
    fn the_joint_covariance_holds_those_of_the_solution_and_how_they_go_together() {
        let mut ins = ins_with(config());
        handle_a_minute(&mut ins);
        let (solution, joint) = (ins.solution(), ins.joint_covariance());
        let block = |row: usize, column: usize| joint.fixed_view::<3, 3>(row, column).into_owned();
        assert!((block(0, 0) - solution.position_covariance.si()).norm() < 1e-9);
        assert!((block(3, 3) - solution.velocity_covariance.si()).norm() < 1e-9);
        assert!((block(6, 6) - solution.attitude_covariance.si()).norm() < 1e-9);
        // The filter's own numbers, turned at both ends.
        let to_ned = Geodetic::from_ecef(&solution.position).unwrap().ned_to_ecef().inverse();
        let turn = to_ned.raw().to_rotation_matrix().into_inner();
        let own = ins.covariance().fixed_view::<3, 3>(3, 6).into_owned();
        assert!((block(3, 6) - turn * own * turn.transpose()).norm() < 1e-12);
        assert!(block(3, 6).norm() > 1e-9);
    }

    #[test]
    fn a_fix_between_samples_waits_for_the_next() {
        let mut ins = ins_with(config());
        assert_eq!(handle_all(&mut ins, &[imu(10_000), gnss(14_000)]), []);
        let reports = handle_all(&mut ins, &[imu(20_000)]);
        assert_eq!(summary(&reports), both(14_000, Outcome::Accepted));
        for report in &reports {
            assert_eq!(report.degrees_of_freedom, 3);
            assert!(report.nis.is_some_and(|nis| nis > 0.0 && nis.is_finite()));
        }
        assert_eq!(handle_all(&mut ins, &[imu(30_000)]), []);
    }

    #[test]
    fn a_fix_splits_the_interval_at_its_own_time() {
        let (a, b, c) = (moving(0), moving(1), moving(2));
        let mut ins = ins_with(config());
        let reports = handle_all(
            &mut ins,
            &[
                event(10_000, SensorSample::Imu(a)),
                gnss(14_000),
                event(20_000, SensorSample::Imu(b)),
            ],
        );
        // The rest of the interval is shorter than the filter's, so it has not been predicted yet.
        assert_eq!(ins.filter_time(), Micros(14_000));

        let mut by_hand = ekf();
        by_hand.predict(&config().noise, &Motion::corrected(None, &a)).unwrap();
        let (before, after) = Motion::corrected(Some(&a), &b).split(0.4);
        by_hand.predict(&config().noise, &before).unwrap();
        let nis = fuse_by_hand(&mut by_hand, &fix(0.5), b.angle / STEP.as_time());
        assert_matches(&ins, &by_hand);
        for (report, nis) in reports.iter().zip(nis) {
            assert!(report.nis.is_some_and(|reported| (reported - nis).abs() < 1e-9));
        }

        handle_all(&mut ins, &[event(30_000, SensorSample::Imu(c))]);
        let joined = after.then(&Motion::corrected(Some(&b), &c));
        by_hand.predict(&config().noise, &joined).unwrap();
        assert_eq!(ins.filter_time(), Micros(30_000));
        assert_matches(&ins, &by_hand);
    }

    #[test]
    fn several_fixes_split_one_interval_at_their_own_times() {
        let (a, b, c) = (moving(0), moving(1), moving(5));
        // Long enough that the first two samples are still pending when the third is split.
        let mut ins = ins_with(InsConfig {
            filter_interval: Micros(50_000),
            ..config()
        });
        let events = [
            event(10_000, SensorSample::Imu(a)),
            event(20_000, SensorSample::Imu(b)),
            gnss(29_000),
            gnss(22_000),
            gnss(26_000),
            gnss(30_000),
            event(30_000, SensorSample::Imu(c)),
        ];
        let reports = handle_all(&mut ins, &events);
        let expected = [22_000, 26_000, 29_000, 30_000].map(|at| both(at, Outcome::Accepted));
        assert_eq!(summary(&reports), expected.concat());
        assert_eq!(ins.filter_time(), Micros(30_000));

        // Each fraction is of what is left of the interval: 2 of 10 ms, 4 of 8 ms and 3 of 4 ms.
        let (first, rest) = Motion::corrected(Some(&b), &c).split(0.2);
        let (second, rest) = rest.split(0.5);
        let (third, fourth) = rest.split(0.75);
        let first = Motion::corrected(None, &a)
            .then(&Motion::corrected(Some(&a), &b))
            .then(&first);
        let mut by_hand = ekf();
        for part in [first, second, third, fourth] {
            by_hand.predict(&config().noise, &part).unwrap();
            fuse_by_hand(&mut by_hand, &fix(0.5), c.angle / STEP.as_time());
        }
        assert_matches(&ins, &by_hand);
    }

    #[test]
    fn a_fix_at_the_end_of_an_interval_follows_the_whole_of_it() {
        let (a, b) = (moving(0), moving(1));
        let mut ins = ins_with(config());
        let events = [
            event(10_000, SensorSample::Imu(a)),
            gnss(20_000),
            event(20_000, SensorSample::Imu(b)),
        ];
        assert_eq!(summary(&handle_all(&mut ins, &events)), both(20_000, Outcome::Accepted));
        assert_eq!(ins.filter_time(), Micros(20_000));

        let mut by_hand = ekf();
        by_hand.predict(&config().noise, &Motion::corrected(None, &a)).unwrap();
        by_hand
            .predict(&config().noise, &Motion::corrected(Some(&a), &b))
            .unwrap();
        fuse_by_hand(&mut by_hand, &fix(0.5), b.angle / STEP.as_time());
        assert_eq!(ins.state(), *by_hand.belief().mean());
        assert_eq!(ins.covariance(), by_hand.belief().covariance().dense());
        // There is no remainder: the solution is the filter's own.
        assert_eq!(ins.solution().position, ins.state().position);
    }

    #[test]
    fn a_fix_stamped_now_is_fused_at_once() {
        // The second sample is twice as long as the first, which halves the gyroscope rate.
        let b = ImuIncrement {
            interval: Micros(20_000),
            ..moving(1)
        };
        let a = moving(0);
        let mut ins = ins_with(InsConfig {
            filter_interval: Micros(50_000),
            ..config()
        });
        let events = [event(10_000, SensorSample::Imu(a)), event(30_000, SensorSample::Imu(b))];
        handle_all(&mut ins, &events);
        assert_eq!(ins.filter_time(), Micros(0));
        assert_eq!(
            summary(&handle_all(&mut ins, &[gnss(30_000)])),
            both(30_000, Outcome::Accepted)
        );
        assert_eq!(ins.filter_time(), Micros(30_000));

        let mut by_hand = ekf();
        let joined = Motion::corrected(None, &a).then(&Motion::corrected(Some(&a), &b));
        by_hand.predict(&config().noise, &joined).unwrap();
        fuse_by_hand(&mut by_hand, &fix(0.5), b.angle / b.interval.as_time());
        assert_matches(&ins, &by_hand);
    }

    #[test]
    fn splitting_an_interval_leaves_the_motion_alone() {
        let worthless = GnssFix {
            position_covariance: Covariance::from_standard_deviations::<length::meter>([1e6; 3]),
            velocity: FixVelocity::Full {
                velocity: Vec3::zeros(),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1e6; 3]),
            },
            ..fix(0.0)
        };
        for after in [1, 2_700, 9_999] {
            let mut without = ins_with(config());
            handle_all(&mut without, &[event(10_000, SensorSample::Imu(moving(0)))]);
            let mut with = without.clone();
            let sample = event(20_000, SensorSample::Imu(moving(1)));
            handle_all(&mut without, &[sample]);
            let split = event(10_000 + after, SensorSample::Gnss(worthless));
            assert_eq!(handle_all(&mut with, &[split, sample]).len(), 2);
            assert_eq!(with.filter_time(), Micros(10_000 + after));

            let (without, with) = (without.solution(), with.solution());
            assert_eq!(without.time, with.time);
            assert!((without.position - with.position).norm().get::<length::meter>() < 1e-6);
            assert!(
                (without.velocity - with.velocity)
                    .norm()
                    .get::<velocity::meter_per_second>()
                    < 1e-6
            );
            assert!(without.attitude.raw().angle_to(with.attitude.raw()) < 1e-6);
        }
    }

    #[test]
    fn a_fix_older_than_the_filter_is_unused() {
        let mut ins = ins_with(InsConfig {
            filter_interval: Micros(20_000),
            ..config()
        });
        handle_all(&mut ins, &[imu(10_000), imu(20_000), imu(30_000)]);
        assert_eq!(ins.filter_time(), Micros(20_000));
        let before = snapshot(&ins);
        // The second fix is later than the filter's state, but older than the newest IMU data.
        for at in [4_000, 25_000] {
            let reports = handle_all(&mut ins, &[gnss(at)]);
            assert_eq!(summary(&reports), both(at, Outcome::Unused));
            assert!(reports.iter().all(|report| report.nis.is_none()));
            assert_eq!(snapshot(&ins), before);
        }
        assert_eq!(handle_all(&mut ins, &[imu(40_000)]), []);
    }

    #[test]
    fn a_sample_that_nothing_fuses_changes_and_reports_nothing() {
        let meters = Length::new::<length::meter>;
        let sample = SensorSample::Range(RangeSample {
            distance: meters(0.2),
            sigma: meters(0.02),
        });
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000)]);
        let before = snapshot(&ins);
        // Whether it is late, on time or early.
        for at in [4_000, 10_000, 17_000] {
            assert_eq!(handle_all(&mut ins, &[event(at, sample)]), []);
            assert_eq!(snapshot(&ins), before);
        }
        assert_eq!(handle_all(&mut ins, &[imu(20_000)]), []);
    }

    #[test]
    fn waiting_fixes_are_fused_oldest_first() {
        let mut ins = ins_with(config());
        assert_eq!(handle_all(&mut ins, &[imu(10_000), gnss(17_000), gnss(13_000)]), []);
        let reports = handle_all(&mut ins, &[imu(20_000)]);
        let expected = [both(13_000, Outcome::Accepted), both(17_000, Outcome::Accepted)].concat();
        assert_eq!(summary(&reports), expected);
        assert_eq!(ins.filter_time(), Micros(17_000));
    }

    #[test]
    fn two_fixes_may_share_a_time() {
        let mut ins = ins_with(config());
        let reports = handle_all(&mut ins, &[imu(10_000), gnss(13_000), gnss(13_000), imu(20_000)]);
        let expected = [both(13_000, Outcome::Accepted), both(13_000, Outcome::Accepted)].concat();
        assert_eq!(summary(&reports), expected);
        assert_eq!(ins.solution().time, Micros(20_000));
    }

    #[test]
    fn the_latest_of_five_waiting_fixes_is_unused() {
        let mut ins = ins_with(config());
        handle_all(
            &mut ins,
            &[imu(10_000), gnss(13_000), gnss(12_000), gnss(16_000), gnss(14_000)],
        );
        let reports = handle_all(&mut ins, &[gnss(15_000)]);
        assert_eq!(summary(&reports), both(16_000, Outcome::Unused));
        assert!(reports.iter().all(|report| report.nis.is_none()));
        // The latest can be the one that has just arrived.
        assert_eq!(
            summary(&handle_all(&mut ins, &[gnss(17_000)])),
            both(17_000, Outcome::Unused)
        );
        let reports = handle_all(&mut ins, &[imu(20_000)]);
        let expected = [12_000, 13_000, 14_000, 15_000].map(|at| both(at, Outcome::Accepted));
        assert_eq!(summary(&reports), expected.concat());
        // The slots are free again.
        assert_eq!(handle_all(&mut ins, &[gnss(24_000)]), []);
    }

    #[test]
    fn the_room_for_waiting_fixes_can_be_chosen() {
        let mut ins = ins_with(config()).with_room_ahead::<2>(|_| {});
        handle_all(&mut ins, &[imu(10_000), gnss(13_000), gnss(16_000)]);
        let reports = handle_all(&mut ins, &[gnss(12_000)]);
        assert_eq!(summary(&reports), both(16_000, Outcome::Unused));
        let reports = handle_all(&mut ins, &[imu(20_000)]);
        let expected = [12_000, 13_000].map(|at| both(at, Outcome::Accepted));
        assert_eq!(summary(&reports), expected.concat());
    }

    #[test]
    fn what_waits_keeps_its_order_in_another_room() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000), gnss(13_000), gnss(13_000), gnss(12_000)]);
        let mut ins = ins.with_room_ahead::<3>(|_| {});
        let reports = handle_all(&mut ins, &[imu(20_000)]);
        let expected = [12_000, 13_000, 13_000].map(|at| both(at, Outcome::Accepted));
        assert_eq!(summary(&reports), expected.concat());
    }

    #[test]
    fn what_has_no_room_any_more_is_reported_as_unused() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000), gnss(13_000), gnss(12_000), gnss(14_000)]);
        let mut reports = Vec::new();
        let mut ins = ins.with_room_ahead::<2>(|report| reports.push(report));
        // The latest of the three, as if the room had been two all along.
        assert_eq!(summary(&reports), both(14_000, Outcome::Unused));
        let reports = handle_all(&mut ins, &[imu(20_000)]);
        let expected = [12_000, 13_000].map(|at| both(at, Outcome::Accepted));
        assert_eq!(summary(&reports), expected.concat());
    }

    /// The docs of the guide state these sizes: a place is seven measurements.
    #[test]
    fn each_place_less_saves_seven_measurements() {
        let size = [
            size_of_val(&ins_with(config())),
            size_of_val(&ins_with(config()).with_room_ahead::<3>(|_| {})),
            size_of_val(&ins_with(config()).with_room_ahead::<2>(|_| {})),
        ];
        let place = size[0] - size[1];
        assert_eq!(size[1] - size[2], place);
        // On a 64-bit host: three large measurements with the order of their arrival, three small ones, and no custom one.
        #[cfg(target_pointer_width = "64")]
        assert_eq!((size[0], place), (7_576, 864));
    }

    #[test]
    fn without_room_a_fix_from_after_the_newest_sample_is_unused() {
        let mut ins = ins_with(config()).with_room_ahead::<0>(|_| {});
        let reports = handle_all(&mut ins, &[imu(10_000), gnss(13_000)]);
        assert_eq!(summary(&reports), both(13_000, Outcome::Unused));
        let reports = handle_all(&mut ins, &[gnss(10_000)]);
        assert_eq!(summary(&reports), both(10_000, Outcome::Accepted));
    }

    #[test]
    fn fixes_stamped_far_ahead_do_not_keep_good_ones_out() {
        let mut ins = ins_with(config());
        let an_hour_ahead = [3_600_000_000, 3_600_000_001, 3_600_000_002, 3_600_000_003].map(gnss);
        assert_eq!(handle_all(&mut ins, &an_hour_ahead), []);
        let (accepted, others): (Vec<_>, Vec<_>) = handle_a_minute(&mut ins)
            .into_iter()
            .partition(|report| report.outcome == Outcome::Accepted);
        assert_eq!(accepted.len(), 120);
        // The first good fix takes the slot of one of them. After that there is always one free.
        assert_eq!(summary(&others), both(3_600_000_003, Outcome::Unused));
    }

    #[test]
    fn each_measurement_of_a_fix_gets_a_report() {
        let cases = [
            (FixVelocity::None, &[3][..]),
            (over_ground(0.0, 0.0, 1.0), &[3, 2]),
            (fix(0.0).velocity, &[3, 3]),
        ];
        for (velocity, degrees_of_freedom) in cases {
            let mut ins = ins_with(config());
            let sample = SensorSample::Gnss(GnssFix { velocity, ..fix(0.0) });
            let reports = handle_all(&mut ins, &[imu(10_000), event(10_000, sample), event(5_000, sample)]);
            let (accepted, unused) = reports.split_at(degrees_of_freedom.len());
            for (reports, outcome) in [(accepted, Outcome::Accepted), (unused, Outcome::Unused)] {
                let found: Vec<_> = reports.iter().map(|report| report.degrees_of_freedom).collect();
                assert_eq!(found, degrees_of_freedom);
                assert!(reports.iter().all(|report| report.outcome == outcome));
                assert!(
                    reports
                        .iter()
                        .all(|r| r.nis.is_some() == (outcome == Outcome::Accepted))
                );
            }
        }
    }

    #[test]
    fn a_ground_velocity_is_fused_with_the_gyroscope_rate() {
        let covariance = Covariance::from_si(Matrix2::new(0.04, 0.01, 0.01, 0.09));
        let fix = GnssFix {
            velocity: FixVelocity::Ground {
                north: Velocity::new::<velocity::meter_per_second>(0.1),
                east: Velocity::new::<velocity::meter_per_second>(-0.2),
                covariance,
            },
            ..fix(0.0)
        };
        let mut ins = ins_with(config());
        let events = [
            event(10_000, SensorSample::Imu(moving(0))),
            event(10_000, SensorSample::Gnss(fix)),
        ];
        handle_all(&mut ins, &events);

        let mut by_hand = ekf();
        by_hand
            .predict(&config().noise, &Motion::corrected(None, &moving(0)))
            .unwrap();
        let lever_arm = config().gnss_lever_arm;
        let model = PositionModel::new(&fix, lever_arm).unwrap();
        by_hand.update(&model, &EcefPoint::new(fix.position)).unwrap();
        let model = GroundVelocityModel::new(&covariance, lever_arm, moving(0).angle / STEP.as_time());
        by_hand.update(&model, &Vector2::new(0.1, -0.2)).unwrap();
        assert_matches(&ins, &by_hand);
    }

    /// Fixes that hold a NaN or an infinity in one place each.
    fn fixes_with_bad_numbers() -> [(&'static str, GnssFix); 7] {
        let mut bad = Matrix3::identity();
        bad[(0, 2)] = f64::NAN;
        let full = |velocity, covariance| FixVelocity::Full {
            velocity,
            covariance: Covariance::from_si(covariance),
        };
        let bad_ground = FixVelocity::Ground {
            north: Velocity::new::<velocity::meter_per_second>(0.0),
            east: Velocity::new::<velocity::meter_per_second>(0.0),
            covariance: Covariance::from_si(Matrix2::repeat(f64::NAN)),
        };
        let velocities = [
            full(
                Vec3::earth_fixed::<velocity::meter_per_second>(0.0, f64::NAN, 0.0),
                Matrix3::identity(),
            ),
            full(Vec3::zeros(), bad),
            over_ground(f64::NEG_INFINITY, 0.0, 1.0),
            over_ground(0.0, f64::NAN, 1.0),
            bad_ground,
        ];
        let [a, b, c, d, e] = velocities.map(|velocity| GnssFix { velocity, ..fix(0.0) });
        let position = GnssFix {
            position: Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0),
            ..fix(0.0)
        };
        let position_covariance = GnssFix {
            position_covariance: Covariance::from_si(bad),
            ..fix(0.0)
        };
        [
            ("gnss position", position),
            ("gnss position covariance", position_covariance),
            ("gnss velocity", a),
            ("gnss velocity covariance", b),
            ("gnss velocity", c),
            ("gnss velocity", d),
            ("gnss velocity covariance", e),
        ]
    }

    #[test]
    fn bad_numbers_are_refused_and_forgotten() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000), gnss(12_000), imu(20_000)]);
        let mut untouched = ins.clone();
        let before = snapshot(&ins);
        let bad_angle = ImuIncrement {
            angle: Vec3::forward_right_down::<angle::radian>(0.0, f64::NAN, 0.0),
            ..rest(STEP)
        };
        let bad_velocity = ImuIncrement {
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, f64::INFINITY),
            ..rest(STEP)
        };
        for increment in [bad_angle, bad_velocity] {
            let (reports, result) = try_handle(&mut ins, &event(30_000, SensorSample::Imu(increment)));
            assert_eq!(result, Err(NavError::NonFinite { what: "imu" }));
            assert_eq!(reports, []);
            assert_eq!(snapshot(&ins), before);
        }
        // Whether it would wait, be fused at once or be too old.
        for at in [24_000, 20_000, 15_000] {
            for (what, fix) in fixes_with_bad_numbers() {
                let (reports, result) = try_handle(&mut ins, &event(at, SensorSample::Gnss(fix)));
                assert_eq!(result, Err(NavError::NonFinite { what }));
                assert_eq!(reports, []);
                assert_eq!(snapshot(&ins), before);
            }
        }
        // The next good events have the effect they would have had without the bad ones.
        let good = [gnss(24_000), imu(30_000)];
        assert_eq!(handle_all(&mut ins, &good), handle_all(&mut untouched, &good));
        assert_eq!(snapshot(&ins), snapshot(&untouched));
    }

    #[test]
    fn a_fix_that_cannot_be_right_is_refused() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000)]);
        let before = snapshot(&ins);
        let position = |variance| GnssFix {
            position_covariance: Covariance::from_si(Matrix3::from_diagonal(&Vector3::new(1.0, variance, 1.0))),
            ..fix(0.0)
        };
        let ground = GnssFix {
            velocity: FixVelocity::Ground {
                north: Velocity::new::<velocity::meter_per_second>(0.0),
                east: Velocity::new::<velocity::meter_per_second>(0.0),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0, 0.0]),
            },
            ..fix(0.0)
        };
        let full = GnssFix {
            velocity: FixVelocity::Full {
                velocity: Vec3::zeros(),
                covariance: Covariance::from_si(Matrix3::zeros()),
            },
            ..fix(0.0)
        };
        for (what, fix) in [
            (POSITION_COVARIANCE, position(0.0)),
            (POSITION_COVARIANCE, position(-1.0)),
            (VELOCITY_COVARIANCE, ground),
            (VELOCITY_COVARIANCE, full),
        ] {
            let (reports, result) = try_handle(&mut ins, &event(10_000, SensorSample::Gnss(fix)));
            let expected = NavError::Invalid { what };
            assert_eq!((reports, result), (Vec::new(), Err(expected)));
        }
        // What some receivers report when they have no fix.
        let nowhere = GnssFix {
            position: Vec3::zeros(),
            ..fix(0.0)
        };
        let (reports, result) = try_handle(&mut ins, &event(14_000, SensorSample::Gnss(nowhere)));
        assert_eq!((reports, result), (Vec::new(), Err(NavError::NearEarthCentre)));
        assert_eq!(snapshot(&ins), before);
        assert_eq!(handle_all(&mut ins, &[imu(20_000)]), []);
    }

    /// What the errors call the covariances of a fix.
    const POSITION_COVARIANCE: &str = "gnss position covariance";
    const VELOCITY_COVARIANCE: &str = "gnss velocity covariance";

    /// `covariance`, in SI units, as that of a position, a full velocity and, without its last axis, a
    /// ground velocity, each with what the errors call it.
    fn fixes_with_covariance(covariance: Matrix3<f64>) -> [(&'static str, GnssFix); 3] {
        let with_velocity = |velocity| GnssFix { velocity, ..fix(0.0) };
        let position = GnssFix {
            position_covariance: Covariance::from_si(covariance),
            ..fix(0.0)
        };
        let full = with_velocity(FixVelocity::Full {
            velocity: Vec3::zeros(),
            covariance: Covariance::from_si(covariance),
        });
        let ground = with_velocity(FixVelocity::Ground {
            north: Velocity::new::<velocity::meter_per_second>(0.0),
            east: Velocity::new::<velocity::meter_per_second>(0.0),
            covariance: Covariance::from_si(covariance.fixed_view::<2, 2>(0, 0).into_owned()),
        });
        [
            (POSITION_COVARIANCE, position),
            (VELOCITY_COVARIANCE, full),
            (VELOCITY_COVARIANCE, ground),
        ]
    }

    #[test]
    fn a_covariance_that_none_can_be_is_refused() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000)]);
        let north_and_east = |first, second| Matrix3::new(1.0, first, 0.0, second, 1.0, 0.0, 0.0, 0.0, 1.0);
        for covariance in [
            // More correlated than two numbers can be, or exactly the same number twice.
            north_and_east(1.2, 1.2),
            north_and_east(-1.2, -1.2),
            north_and_east(1.0, 1.0),
            // Not symmetric. A filter that reads one half would not notice.
            north_and_east(0.5, 0.0),
            north_and_east(0.0, 0.5),
            north_and_east(0.5, 0.5001),
            // The same in small units.
            north_and_east(1.2, 1.2) * 1e-12,
            north_and_east(0.5, 0.0) * 1e-12,
        ] {
            for (what, fix) in fixes_with_covariance(covariance) {
                assert_not_a_covariance(&mut ins, fix, what);
            }
        }
    }

    /// An iPhone gives an accuracy of -1 to a value that it doesn't have.
    #[test]
    fn a_negative_accuracy_is_refused() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000)]);
        let full = |deviations| FixVelocity::Full {
            velocity: Vec3::zeros(),
            covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>(deviations),
        };
        for deviations in [[-1.0, -1.0, 2.0], [2.0, 2.0, -1.0], [-1.0; 3]] {
            let position = GnssFix {
                position_covariance: Covariance::from_standard_deviations::<length::meter>(deviations),
                ..fix(0.0)
            };
            let velocity = GnssFix {
                velocity: full(deviations),
                ..fix(0.0)
            };
            assert_not_a_covariance(&mut ins, position, POSITION_COVARIANCE);
            assert_not_a_covariance(&mut ins, velocity, VELOCITY_COVARIANCE);
        }
        let ground = GnssFix {
            velocity: over_ground(3.0, 4.0, -1.0),
            ..fix(0.0)
        };
        assert_not_a_covariance(&mut ins, ground, VELOCITY_COVARIANCE);
    }

    /// Checks that `ins` refuses `fix` because `what` is none that can be, and that nothing changes.
    fn assert_not_a_covariance(ins: &mut EkfIns, fix: GnssFix, what: &'static str) {
        assert_refused(ins, &event(10_000, SensorSample::Gnss(fix)), NavError::Invalid { what });
    }

    /// One that was turned between axes is symmetric only within rounding.
    #[test]
    fn a_covariance_may_be_correlated_and_rounded() {
        let turn = *(Rotation3::from_axis_angle(&Vector3::z_axis(), 1.9)
            * Rotation3::from_axis_angle(&Vector3::y_axis(), -0.7)
            * Rotation3::from_axis_angle(&Vector3::x_axis(), 0.3))
        .matrix();
        for variances in [
            Vector3::new(1.0, 2.0, 900.0),
            Vector3::new(0.25, 1e4, 1.0),
            Vector3::new(1e-12, 2e-12, 3e-12),
        ] {
            let covariance = turn * Matrix3::from_diagonal(&variances) * turn.transpose();
            assert_ne!(covariance, covariance.transpose(), "nothing was rounded");
            // As from a receiver that reports in single precision.
            let single = covariance.map(|value| f64::from(narrow::<f32>(value)));
            for covariance in [covariance, single] {
                for (_, fix) in fixes_with_covariance(covariance) {
                    let mut ins = ins_with(config());
                    handle_all(&mut ins, &[imu(10_000)]);
                    let (_, result) = try_handle(&mut ins, &event(10_000, SensorSample::Gnss(fix)));
                    assert_eq!(result, Ok(()), "{covariance}");
                }
            }
        }
    }

    /// Checks that `ins` refuses `event` with `error`, and that nothing changes.
    pub(super) fn assert_refused(ins: &mut EkfIns, event: &SensorEvent, error: NavError) {
        let before = snapshot(ins);
        assert_eq!(try_handle(ins, event), (Vec::new(), Err(error)));
        assert_eq!(snapshot(ins), before);
    }

    pub(super) fn mismatch(expected: u64, found: u64) -> NavError {
        NavError::TimeMismatch {
            expected: Micros(expected),
            found: Micros(found),
        }
    }

    #[test]
    fn a_silent_hole_is_an_error() {
        let mut ins = ins_with(config());
        handle_all(&mut ins, &[imu(10_000)]);
        // A hole, an overlap, a repeat, and a stamp earlier than the interval is long.
        for end in [30_000, 15_000, 10_000, 5_000] {
            assert_refused(&mut ins, &imu(end), mismatch(20_000, end));
        }
        handle_all(&mut ins, &[imu(20_000)]);
    }

    #[test]
    fn an_empty_imu_interval_is_refused() {
        let mut ins = ins_with(config());
        let empty = ImuIncrement {
            interval: Micros(0),
            ..rest(STEP)
        };
        let error = NavError::Invalid { what: "imu interval" };
        assert_refused(&mut ins, &event(0, SensorSample::Imu(empty)), error);
    }

    #[test]
    fn times_near_the_largest_do_not_overflow() {
        let late = u64::MAX - 5_000;
        let mut ins: EkfIns = Ins::new(ekf(), Micros(late), config()).unwrap();
        for end in [u64::MAX, 4_999] {
            assert_refused(&mut ins, &imu(end), mismatch(u64::MAX, end));
        }
        assert_eq!(handle_all(&mut ins, &[gnss(u64::MAX), gap(late, u64::MAX)]), []);
        assert_refused(&mut ins, &imu(u64::MAX), mismatch(u64::MAX, u64::MAX));
    }

    #[test]
    fn the_solution_runs_at_the_imu_rate() {
        let start = StartState {
            velocity: Vec3::earth_fixed::<velocity::meter_per_second>(12.0, -16.0, 0.0),
            ..start()
        };
        let filter = Ekf::new(start.mean(), Dense::new(start.covariance().unwrap()).unwrap()).unwrap();
        let config = InsConfig {
            filter_interval: Micros(50_000),
            ..config()
        };
        let mut ins: EkfIns = Ins::new(filter, start.time, config).unwrap();
        assert_eq!(ins.solution().time, Micros(0));
        let mut expected = ins.state();
        let mut previous = None;
        for index in 0..12 {
            let end = u64::from(index + 1) * STEP.0;
            let sample = moving(index);
            handle_all(&mut ins, &[event(end, SensorSample::Imu(sample))]);
            assert_eq!(ins.solution().time, Micros(end));
            assert_eq!(ins.filter_time(), Micros(end / 50_000 * 50_000));
            expected = mechanize(&expected, &Motion::corrected(previous.as_ref(), &sample));
            previous = Some(sample);
            // The vehicle moves 0.2 m per sample. Joining samples before they are mechanized costs a
            // few millimetres here.
            let error = (ins.solution().position - expected.position)
                .norm()
                .get::<length::meter>();
            assert!(error < 0.01, "sample {index}: {error:e} m");
        }
    }

    #[test]
    fn the_solution_gives_uncertainty_along_north_east_and_down() {
        let solution = ins_with(config()).solution();
        let sigmas = start().sigmas;
        let attitude = [sigmas.tilt, sigmas.tilt, sigmas.heading].map(|sigma| sigma.get::<angle::radian>());
        let expected = Covariance::<Ned, _>::from_standard_deviations::<angle::radian>(attitude);
        assert!((solution.attitude_covariance.si() - expected.si()).amax() < 1e-15);
        let position = sigmas.position.get::<length::meter>();
        let expected = Covariance::<Ned, _>::from_standard_deviations::<length::meter>([position; 3]);
        assert!((solution.position_covariance.si() - expected.si()).amax() < 1e-14);
        let velocity = sigmas.velocity.get::<velocity::meter_per_second>();
        let expected = Covariance::<Ned, _>::from_standard_deviations::<velocity::meter_per_second>([velocity; 3]);
        assert!((solution.velocity_covariance.si() - expected.si()).amax() < 1e-14);
        assert_eq!(solution.attitude, start().attitude);
        assert_eq!(solution.accel_bias, Vec3::zeros());
        assert_eq!(solution.gyro_bias, Vec3::zeros());
    }

    #[test]
    fn a_solution_without_a_latitude_has_no_covariances() {
        let mut centre: State = start().mean();
        centre.position = Vec3::earth_fixed::<length::meter>(1.0, 2.0, 3.0);
        let filter = Ekf::new(centre, Dense::new(Matrix15::identity()).unwrap()).unwrap();
        let ins: EkfIns = Ins::new(filter, start().time, config()).unwrap();
        let solution = ins.solution();
        assert_eq!(solution.position, centre.position);
        for covariance in [
            solution.position_covariance.si(),
            solution.velocity_covariance.si(),
            solution.attitude_covariance.si(),
        ] {
            assert!(covariance.iter().all(|value| value.is_nan()));
        }
    }

    /// Sets one number of a config, in SI units.
    type Set = fn(&mut InsConfig, f64);

    #[test]
    fn a_noise_that_is_negative_or_not_finite_is_refused_by_name() {
        let noises: [(&str, Set); 6] = [
            ("accelerometer noise", |config, number| {
                config.noise.accel = AccelNoise::from_si(number);
            }),
            ("gyroscope noise", |config, number| {
                config.noise.gyro = GyroNoise::from_si(number);
            }),
            ("accelerometer bias walk", |config, number| {
                config.noise.accel_bias = AccelBiasWalk::from_si(number);
            }),
            ("gyroscope bias walk", |config, number| {
                config.noise.gyro_bias = GyroBiasWalk::from_si(number);
            }),
            ("barometer bias walk", |config, number| {
                config.noise.baro_bias = BaroBiasWalk::from_si(number);
            }),
            ("magnetometer bias walk", |config, number| {
                config.noise.mag_bias = MagBiasWalk::from_si(number);
            }),
        ];
        for (what, set) in noises {
            let refusal = |number| {
                let mut config = config();
                set(&mut config, number);
                // Also with a filter that has no state for it.
                Ins::new(ekf(), start().time, config).err()
            };
            for number in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(refusal(number), Some(NavError::NonFinite { what }), "{number}");
            }
            assert_eq!(refusal(-1.0), Some(NavError::Invalid { what }));
            assert_eq!(refusal(0.0), None, "{what}");
        }
    }

    #[test]
    fn a_bad_config_is_refused() {
        let refusal = |config| Ins::<_, f64, 0, 15>::new(ekf(), start().time, config).err();
        let endless = InsConfig {
            gnss_lever_arm: Vec3::forward_right_down::<length::meter>(0.0, f64::INFINITY, 0.0),
            ..config()
        };
        assert_eq!(refusal(endless), Some(NavError::NonFinite { what: "gnss lever arm" }));
        let empty = InsConfig {
            filter_interval: Micros(0),
            ..config()
        };
        assert_eq!(
            refusal(empty),
            Some(NavError::Invalid {
                what: "filter interval"
            })
        );
        let what = "lasting gnss error";
        let lasting = |down| InsConfig {
            lasting_gnss_error: LastingGnssError::NorthEastDown([1.0, 1.0, down].map(Length::new::<length::meter>)),
            ..config()
        };
        assert_eq!(refusal(lasting(-1.0)), Some(NavError::Invalid { what }));
        assert_eq!(refusal(lasting(f64::NAN)), Some(NavError::NonFinite { what }));
        assert_eq!(refusal(config()), None);
    }

    #[test]
    fn a_lasting_error_is_stated_and_changes_nothing_else() {
        let mut without = ins_with(InsConfig {
            lasting_gnss_error: LastingGnssError::NONE,
            ..config()
        });
        let mut with = ins_with(InsConfig {
            lasting_gnss_error: LastingGnssError::NorthEastDown([3.0, 4.0, 5.0].map(Length::new::<length::meter>)),
            ..config()
        });
        let reports = handle_a_minute(&mut without);
        assert_eq!(handle_a_minute(&mut with), reports);
        assert_eq!(with.covariance(), without.covariance());
        let (with, without) = (with.solution(), without.solution());
        let added = with.position_covariance.si() - without.position_covariance.si();
        let expected = Matrix3::from_diagonal(&Vector3::new(9.0, 16.0, 25.0));
        assert!((added - expected).amax() < 1e-12, "{added}");
        let position_covariance = without.position_covariance;
        assert_eq!(
            NavSolution {
                position_covariance,
                ..with
            },
            without
        );
    }

    /// The lasting errors of an INS that takes them from the receiver, after fixes with these variances, one a second.
    fn lasting_after(fixes: impl IntoIterator<Item = ([f64; 3], bool)>) -> [f64; 3] {
        let (lasting, _) = solution_after(fixes);
        lasting
    }

    /// The same, and the solution.
    fn solution_after(fixes: impl IntoIterator<Item = ([f64; 3], bool)>) -> ([f64; 3], NavSolution) {
        assert_eq!(config().lasting_gnss_error, LastingGnssError::AsStated);
        let mut ins = ins_with(config());
        assert_eq!(ins.lasting_position_error(), [Length::default(); 3]);
        for (start, (variances, has_height)) in (0..).step_by(1_000_000).zip(fixes) {
            let position_covariance = Covariance::from_si(Matrix3::from_diagonal(&Vector3::from(variances)));
            let fix = GnssFix {
                position_covariance,
                has_height,
                ..fix(0.0)
            };
            handle_all(&mut ins, &[event(start, SensorSample::Gnss(fix))]);
            for end in (start..).step_by(10_000).skip(1).take(100) {
                handle_all(&mut ins, &[imu(end)]);
            }
        }
        let own = own_position_covariance(&ins.state(), &ins.covariance()).si().trace();
        let lasting = ins.lasting_position_error().map(|deviation| deviation.value);
        let added = ins.solution().position_covariance.si().trace() - own;
        let expected: f64 = lasting.iter().map(|deviation| deviation * deviation).sum();
        assert!((added - expected).abs() < 1e-9, "{added} {expected}");
        (lasting, ins.solution())
    }

    #[test]
    fn the_lasting_error_can_be_what_the_receiver_states() {
        let good = ([4.0, 9.0, 25.0], true);
        let assert_close = |lasting: [f64; 3], expected: [f64; 3]| {
            for (one, other) in lasting.iter().zip(&expected) {
                assert!((one - other).abs() < 0.1 * other, "{lasting:?} {expected:?}");
            }
        };
        assert_close(lasting_after([good; 60]), [2.0, 3.0, 5.0]);
        // One that knows nothing is no fix to follow.
        let with_a_bad_one = [good; 60].into_iter().chain([([1e6; 3], true)]);
        assert_close(lasting_after(with_a_bad_one), [2.0, 3.0, 5.0]);
        // Those without a height leave it as it was.
        let without_height = [good; 60].into_iter().chain([([1.0, 1.0, 1e6], false); 60]);
        let lasting = lasting_after(without_height);
        assert!(lasting[0] < 1.3 && lasting[1] < 1.6, "{lasting:?}");
        assert_close([2.0, 3.0, lasting[2]], [2.0, 3.0, 5.0]);
    }

    /// The default limits are for a receiver that is good to 1.5 m along north and east, and to 3 m in height.
    #[test]
    fn an_ordinary_receiver_is_trusted_and_a_poor_one_is_not() {
        let doubts_of = |deviations: [f64; 3]| {
            let fix = (deviations.map(|deviation| deviation * deviation), true);
            let (_, solution) = solution_after([fix; 60]);
            let health = NavHealth::new(HealthLimits::default(), &solution).unwrap();
            [NavQuantity::Position, NavQuantity::Height].map(|quantity| health.check(quantity, solution.time).err())
        };
        assert_eq!(doubts_of([0.02, 0.02, 0.03]), [None, None]);
        assert_eq!(doubts_of([1.5, 1.5, 3.0]), [None, None]);
        assert_eq!(doubts_of([2.5, 2.5, 3.0]), [Some(Doubt::TooUncertain), None]);
        assert_eq!(doubts_of([15.0, 15.0, 25.0]), [Some(Doubt::TooUncertain); 2]);
    }

    #[test]
    fn a_timing_error_makes_the_position_unsure_along_the_way() {
        // At 20 m/s to the east, 0.05 s are 1 m.
        let deviations_after_a_fix = |seconds: f64| {
            let to_ecef = Geodetic::from_ecef(&start().position).unwrap().ned_to_ecef();
            let mut start = start();
            start.velocity = to_ecef * Vec3::north_east_down::<velocity::meter_per_second>(0.0, 20.0, 0.0);
            start.sigmas.position = Length::new::<length::meter>(100.0);
            let covariance = Dense::new(start.covariance().unwrap()).unwrap();
            let config = InsConfig {
                gnss_timing_error: Time::new::<uom::si::time::second>(seconds),
                gate: None,
                ..config()
            };
            let mut ins: EkfIns = Ins::new(Ekf::new(start.mean(), covariance).unwrap(), start.time, config).unwrap();
            let mut fix = fix(0.0);
            fix.position_covariance = Covariance::from_standard_deviations::<length::meter>([0.01; 3]);
            fix.velocity = FixVelocity::None;
            handle_all(&mut ins, &[event(0, SensorSample::Gnss(fix)), imu(10_000)]);
            ins.solution()
                .position_covariance
                .standard_deviations::<length::meter>()
        };
        let [north, east, down] = deviations_after_a_fix(0.05);
        assert!((east - 1.0).abs() < 0.01, "{east}");
        assert!(north < 0.02 && down < 0.02, "{north} {down}");
        assert!(deviations_after_a_fix(0.0)[1] < 0.02);
    }

    #[test]
    fn an_unmodeled_velocity_error_is_as_a_receiver_that_states_it() {
        // 0.5 m/s is stated by one, and by the other 0.3 m/s, with 0.4 m/s that nobody states.
        let after_a_fix = |stated: f64, unmodeled: f64, is_full: bool| {
            let mut ins = ins_with(InsConfig {
                unmodeled_gnss_velocity: Velocity::new::<velocity::meter_per_second>(unmodeled),
                ..config()
            });
            let mut fix = fix(0.5);
            if is_full {
                let FixVelocity::Full { covariance, .. } = &mut fix.velocity else {
                    panic!("a velocity along three axes");
                };
                *covariance = Covariance::from_standard_deviations::<velocity::meter_per_second>([stated; 3]);
            } else {
                fix.velocity = over_ground(0.02, 0.03, stated);
            }
            handle_all(
                &mut ins,
                &[imu(10_000), event(14_000, SensorSample::Gnss(fix)), imu(20_000)],
            );
            ins.solution()
        };
        for is_full in [true, false] {
            let (stated, unmodeled) = (after_a_fix(0.5, 0.0, is_full), after_a_fix(0.3, 0.4, is_full));
            let difference = stated.velocity.si() - unmodeled.velocity.si();
            assert!(difference.amax() < 1e-9, "{difference}");
            let difference = stated.velocity_covariance.si() - unmodeled.velocity_covariance.si();
            assert!(difference.amax() < 1e-9, "{difference}");
            assert_ne!(after_a_fix(0.3, 0.0, is_full).velocity, unmodeled.velocity);
        }
    }

    #[test]
    fn a_gate_that_makes_no_sense_is_refused() {
        let gate = GateConfig::default();
        let with_gate = |gate| InsConfig {
            gate: Some(gate),
            ..config()
        };
        let probability = |probability| with_gate(GateConfig { probability, ..gate });
        let inflation = |inflation| with_gate(GateConfig { inflation, ..gate });
        let in_double = |config| Ins::<_, f64, 0, 15>::new(ekf(), start().time, config).err();
        let in_single = |config| {
            let covariance = Dense::new(start().covariance().unwrap()).unwrap();
            let filter: Ekf<NavState15<f32>> = Ekf::new(start().mean(), covariance).unwrap();
            Ins::<_, f32, 0, 15>::new(filter, start().time, config).err()
        };
        let what = "gate probability";
        for value in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                in_double(probability(value)),
                Some(NavError::Invalid { what }),
                "{value}"
            );
            assert_eq!(
                in_single(probability(value)),
                Some(NavError::Invalid { what }),
                "{value}"
            );
        }
        // The nearest `f32` is 1.
        assert_eq!(in_double(probability(1.0 - 1e-9)), None);
        assert_eq!(in_single(probability(1.0 - 1e-9)), Some(NavError::Invalid { what }));
        let what = "gate inflation";
        for value in [1.0 - 1e-9, 0.0, -2.0, f64::NAN, f64::INFINITY] {
            assert_eq!(in_double(inflation(value)), Some(NavError::Invalid { what }), "{value}");
            assert_eq!(in_single(inflation(value)), Some(NavError::Invalid { what }), "{value}");
        }
        assert_eq!(in_double(inflation(1.0)), None);
    }

    /// A good fix, but for a position `offset` metres off.
    fn fix_displaced_by(offset: f64) -> GnssFix {
        GnssFix {
            position: fix(0.0).position + Vec3::earth_fixed::<length::meter>(offset, 0.0, 0.0),
            ..fix(0.0)
        }
    }

    /// Checks that an INS with the default gate and `filter` rejects one bad position after a minute of
    /// good ones, and nothing else.
    fn assert_rejects_an_outlier<F, T>(filter: F)
    where
        F: InsFilter<T, 0, 15>,
        T: RealField + Copy,
    {
        let mut ins = Ins::new(filter, start().time, config()).unwrap();
        let accepted = |reports: &[MeasurementReport]| reports.iter().all(|r| r.outcome == Outcome::Accepted);
        assert!(accepted(&handle_a_minute(&mut ins)));
        let now = ins.solution().time.0;
        let before = ins.solution().position;
        let reports = handle_all(&mut ins, &[event(now, SensorSample::Gnss(fix_displaced_by(500.0)))]);
        let expected = [
            (now, MeasurementKind::GnssPosition, Outcome::Rejected),
            (now, MeasurementKind::GnssVelocity, Outcome::Accepted),
        ];
        assert_eq!(summary(&reports), expected);
        // The variance of the innovation is at least the fix's own and at most twice that.
        let nis = reports[0].nis.unwrap();
        assert!((0.5..1.0).contains(&(nis / (500.0 * 500.0 / 2.25))), "NIS {nis}");
        let moved = (ins.solution().position - before).norm().get::<length::meter>();
        assert!(moved < 1.0, "moved by {moved} m");
        // The next good fix is fused again.
        let next = now.saturating_add(STEP.0);
        assert!(accepted(&handle_all(&mut ins, &[imu(next), gnss(next)])));
    }

    #[test]
    fn an_outlier_is_rejected_and_reported() {
        let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
        assert_rejects_an_outlier::<_, f64>(Ekf::new(start().mean(), covariance()).unwrap());
        assert_rejects_an_outlier::<_, f64>(Ukf::new(start().mean(), covariance()).unwrap());
        let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
        assert_rejects_an_outlier::<_, f32>(Ekf::new(start().mean(), covariance()).unwrap());
        assert_rejects_an_outlier::<_, f32>(Ukf::new(start().mean(), covariance()).unwrap());
    }

    /// It is the only kind of velocity that the phone importers write.
    #[test]
    fn a_bad_ground_velocity_is_rejected() {
        let mut ins = ins_with(config());
        handle_a_minute(&mut ins);
        let now = ins.solution().time.0;
        let fix = |north| GnssFix {
            velocity: over_ground(north, 0.0, 0.1),
            ..fix(0.0)
        };
        let before = ins.solution().velocity;
        let reports = handle_all(&mut ins, &[event(now, SensorSample::Gnss(fix(50.0)))]);
        let expected = [
            (now, MeasurementKind::GnssPosition, Outcome::Accepted),
            (now, MeasurementKind::GnssVelocity, Outcome::Rejected),
        ];
        assert_eq!(summary(&reports), expected);
        // The variance of the innovation is at least the fix's own and at most twice that.
        let nis = reports[1].nis.unwrap();
        assert!((0.5..1.0).contains(&(nis / (50.0 * 50.0 / 0.01))), "NIS {nis}");
        let changed = (ins.solution().velocity - before)
            .norm()
            .get::<velocity::meter_per_second>();
        assert!(changed < 0.1, "changed by {changed} m/s");
        // The next good one is fused again.
        let next = now.saturating_add(STEP.0);
        let reports = handle_all(&mut ins, &[imu(next), event(next, SensorSample::Gnss(fix(0.0)))]);
        assert_eq!(summary(&reports), both(next, Outcome::Accepted));
    }

    #[test]
    fn a_rejection_multiplies_the_variance_by_the_inflation() {
        let growth = |inflation| {
            // Without a lever arm, a fix measures the position itself.
            let mut ins = ins_with(InsConfig {
                gnss_lever_arm: Vec3::zeros(),
                gate: Some(GateConfig {
                    inflation,
                    ..GateConfig::default()
                }),
                lasting_gnss_error: LastingGnssError::NONE,
                ..config()
            });
            let bad = GnssFix {
                velocity: FixVelocity::None,
                ..fix(500.0)
            };
            let before = ins.solution().position_covariance;
            let reports = handle_all(&mut ins, &[event(0, SensorSample::Gnss(bad))]);
            assert_eq!(reports[0].outcome, Outcome::Rejected);
            ins.solution().position_covariance.si().trace() / before.si().trace()
        };
        for inflation in [1.0, 1.5, 9.0] {
            let growth = growth(inflation);
            assert!((growth - inflation).abs() < 1e-9, "{growth} times, not {inflation}");
        }
    }

    /// Checks that an INS with `filter`, whose gate forces the `forced_after`th failure (0 for never),
    /// follows when every fix is suddenly 200 m from where the ones before it were. Returns what became
    /// of the positions of the 30 fixes after the jump.
    fn assert_follows_a_jump<F: InsFilter<f64, 0, 15>>(filter: F, forced_after: u32) -> Vec<Outcome> {
        let mut ins = settled_with(filter, forced_after);
        let settled = ins.solution().time.0;
        let jumped = fix_displaced_by(200.0);
        let mut outcomes = Vec::new();
        for step in 1..=3_000 {
            let end = settled.saturating_add(STEP.0.saturating_mul(step));
            handle_all(&mut ins, &[imu(end)]);
            if step.is_multiple_of(100) {
                let reports = handle_all(&mut ins, &[event(end, SensorSample::Gnss(jumped))]);
                outcomes.push(reports[0].outcome);
            }
        }
        assert_eq!(outcomes.len(), 30);
        assert_eq!(outcomes[0], Outcome::Rejected);
        let antenna = ins.solution().position + ins.solution().attitude * config().gnss_lever_arm;
        let error = (antenna - jumped.position).norm().get::<length::meter>();
        assert!(error < 10.0, "{error} m away after 30 fixes: {outcomes:?}");
        outcomes
    }

    #[test]
    fn a_real_jump_is_recovered() {
        use Outcome::{Forced, Rejected};

        let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
        let ekf = || Ekf::new(start().mean(), covariance()).unwrap();
        let ukf = || Ukf::new(start().mean(), covariance()).unwrap();
        // By default the fifth failure is forced.
        for outcomes in [assert_follows_a_jump(ekf(), 5), assert_follows_a_jump(ukf(), 5)] {
            assert_eq!(outcomes[..5], [Rejected, Rejected, Rejected, Rejected, Forced]);
        }
        // Inflation alone finds the way back here too.
        for outcomes in [assert_follows_a_jump(ekf(), 0), assert_follows_a_jump(ukf(), 0)] {
            assert!(outcomes.iter().all(|outcome| *outcome != Forced), "{outcomes:?}");
        }
    }

    /// What became of the `kind` part of each of `fixes`, a second apart, and how far from the truth,
    /// at rest, that part of the state was after each.
    fn outcomes_of<F: InsFilter<f64, 0, 15>>(
        ins: &mut Ins<F, f64, 0, 15>,
        kind: MeasurementKind,
        fixes: &[GnssFix],
    ) -> (Vec<Outcome>, Vec<f64>) {
        let from = ins.solution().time.0;
        let mut outcomes = Vec::new();
        let mut errors = Vec::new();
        for (second, fix) in (1_u64..).zip(fixes) {
            let end = from.saturating_add(second.saturating_mul(100 * STEP.0));
            for step in (0..100).rev() {
                handle_all(ins, &[imu(end.saturating_sub(STEP.0.saturating_mul(step)))]);
            }
            let reports = handle_all(ins, &[event(end, SensorSample::Gnss(*fix))]);
            outcomes.extend(reports.iter().filter(|r| r.kind == kind).map(|r| r.outcome));
            errors.push(match kind {
                MeasurementKind::GnssPosition => (ins.solution().position - start().position)
                    .norm()
                    .get::<length::meter>(),
                MeasurementKind::GnssVelocity => ins.solution().velocity.norm().get::<velocity::meter_per_second>(),
                other => panic!("a fix has no {other:?}"),
            });
        }
        (outcomes, errors)
    }

    /// An outlier that keeps failing its gate however much its rejections inflate, and a good fix of
    /// the same sort.
    #[derive(Clone, Copy)]
    struct Outlier {
        kind: MeasurementKind,
        good: GnssFix,
        bad: GnssFix,
        /// How far off the bad part is, in metres or m/s.
        size: f64,
    }

    /// A bad position, a bad velocity and a bad ground velocity.
    fn outliers() -> [Outlier; 3] {
        let ground = |north| GnssFix {
            velocity: over_ground(north, 0.0, 0.1),
            ..fix(0.0)
        };
        let full = |speed| GnssFix {
            velocity: FixVelocity::Full {
                velocity: Vec3::earth_fixed::<velocity::meter_per_second>(speed, 0.0, 0.0),
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
            },
            ..fix(0.0)
        };
        let outlier = |kind, good, bad, size| Outlier { kind, good, bad, size };
        [
            outlier(
                MeasurementKind::GnssPosition,
                fix(0.0),
                fix_displaced_by(5_000.0),
                5_000.0,
            ),
            outlier(MeasurementKind::GnssVelocity, full(0.0), full(50.0), 50.0),
            outlier(MeasurementKind::GnssVelocity, ground(0.0), ground(50.0), 50.0),
        ]
    }

    /// An INS with `filter` and a gate that forces the `forced_after`th failure, after a minute of good
    /// fixes.
    fn settled_with<F: InsFilter<f64, 0, 15>>(filter: F, forced_after: u32) -> Ins<F, f64, 0, 15> {
        let gate = GateConfig {
            forced_after: NonZeroU32::new(forced_after),
            ..GateConfig::default()
        };
        let config = InsConfig {
            gate: Some(gate),
            ..config()
        };
        let mut ins = Ins::new(filter, start().time, config).unwrap();
        handle_a_minute(&mut ins);
        ins
    }

    /// Checks that the default gate rejects four failures of `outlier` and fuses the fifth, that an
    /// accepted fix starts the count again, and that without forcing the fifth is rejected too.
    fn assert_forces_the_fifth_failure<F: InsFilter<f64, 0, 15> + Clone>(filter: F, outlier: &Outlier) {
        use Outcome::{Accepted, Forced, Rejected};

        let Outlier { kind, good, bad, size } = *outlier;
        // Rejected outliers leave the state within this of the truth.
        let unmoved = size / 100.0;

        let mut ins = settled_with(filter.clone(), 5);
        let (outcomes, errors) = outcomes_of(&mut ins, kind, &[bad; 5]);
        assert_eq!(outcomes, [Rejected, Rejected, Rejected, Rejected, Forced], "{kind:?}");
        assert!(errors[..4].iter().all(|error| *error < unmoved), "{kind:?}: {errors:?}");
        assert!(
            errors[4] > size / 2.0,
            "{kind:?}: the forced fix did not move the state: {errors:?}"
        );

        let mut ins = settled_with(filter.clone(), 5);
        let mut fixes = [bad; 10];
        fixes[4] = good;
        let (outcomes, _) = outcomes_of(&mut ins, kind, &fixes);
        let expected = [
            Rejected, Rejected, Rejected, Rejected, Accepted, Rejected, Rejected, Rejected, Rejected, Forced,
        ];
        assert_eq!(outcomes, expected, "{kind:?}");

        let mut ins = settled_with(filter, 0);
        let (outcomes, errors) = outcomes_of(&mut ins, kind, &[bad; 5]);
        assert_eq!(outcomes, [Rejected; 5], "{kind:?}");
        assert!(errors[4] < unmoved, "{kind:?}: {errors:?}");
    }

    #[test]
    fn the_fifth_failure_in_a_row_is_forced() {
        let covariance = || Dense::new(start().covariance().unwrap()).unwrap();
        for outlier in outliers() {
            assert_forces_the_fifth_failure(Ekf::new(start().mean(), covariance()).unwrap(), &outlier);
            assert_forces_the_fifth_failure(Ukf::new(start().mean(), covariance()).unwrap(), &outlier);
        }
    }

    /// A gap hides neither the failures before it nor those after it, but a new INS has seen none.
    #[test]
    fn failures_on_both_sides_of_a_gap_are_in_a_row() {
        use Outcome::{Forced, Rejected};

        let filter = || Ekf::new(start().mean(), Dense::new(start().covariance().unwrap()).unwrap()).unwrap();
        for Outlier { kind, bad, .. } in outliers() {
            let mut ins = settled_with(filter(), 5);
            let (before, _) = outcomes_of(&mut ins, kind, &[bad; 3]);
            let from = ins.solution().time.0;
            handle_all(&mut ins, &[gap(from, from.saturating_add(500_000))]);
            // The data resume, so that the next fix is a second after the end of the gap.
            handle_all(&mut ins, &[imu(from.saturating_add(500_000 + STEP.0))]);
            let (after, _) = outcomes_of(&mut ins, kind, &[bad; 2]);
            assert_eq!(
                [before, after].concat(),
                [Rejected, Rejected, Rejected, Rejected, Forced],
                "{kind:?}"
            );

            // The settings are the same, and the failures of the other INS are not counted.
            let (outcomes, _) = outcomes_of(&mut settled_with(filter(), 5), kind, &[bad; 5]);
            assert_eq!(outcomes, [Rejected, Rejected, Rejected, Rejected, Forced], "{kind:?}");
        }
    }

    /// What became of the positions and of the velocities of a fix a second for 20 s, after a minute
    /// at rest, if the fixes for which `bad_position` or `bad_velocity` is true have a bad one.
    fn decisions(bad_position: fn(u64) -> bool, bad_velocity: fn(u64) -> bool) -> [Vec<Outcome>; 2] {
        let mut ins = ins_with(config());
        handle_a_minute(&mut ins);
        let settled = ins.solution().time.0;
        let bad = |is_bad, size| if is_bad { size } else { 0.0 };
        let mut decisions = [Vec::new(), Vec::new()];
        for step in 1..=2_000 {
            let end = settled.saturating_add(STEP.0.saturating_mul(step));
            handle_all(&mut ins, &[imu(end)]);
            if !step.is_multiple_of(100) {
                continue;
            }
            let second = step / 100;
            let fix = GnssFix {
                velocity: FixVelocity::Full {
                    velocity: Vec3::earth_fixed::<velocity::meter_per_second>(
                        bad(bad_velocity(second), 50.0),
                        0.0,
                        0.0,
                    ),
                    covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
                },
                ..fix_displaced_by(bad(bad_position(second), 5_000.0))
            };
            let reports = handle_all(&mut ins, &[event(end, SensorSample::Gnss(fix))]);
            for (decisions, report) in decisions.iter_mut().zip(&reports) {
                decisions.push(report.outcome);
            }
        }
        decisions
    }

    #[test]
    fn gates_are_independent() {
        let (never, third) = (|_| false, |second: u64| second.is_multiple_of(3));
        let expected = |bad: fn(u64) -> bool| -> Vec<_> {
            let outcome = |second| {
                if bad(second) {
                    Outcome::Rejected
                } else {
                    Outcome::Accepted
                }
            };
            (1..=20).map(outcome).collect()
        };
        assert_eq!(decisions(never, third), [never, third].map(expected));
        // Four bad positions in a row, the most that the default gate rejects, whose recovery is not
        // over when the good ones return.
        let some = |second| (4..8).contains(&second);
        assert_eq!(decisions(some, third), [some, third].map(expected));
        assert_eq!(decisions(third, some), [third, some].map(expected));

        // Each gate counts its own rejections. An accepted velocity would reset a shared count.
        let mut ins = ins_with(config());
        handle_a_minute(&mut ins);
        let settled = ins.solution().time.0;
        for step in 1..=3 {
            let end = settled.saturating_add(STEP.0.saturating_mul(step));
            handle_all(
                &mut ins,
                &[imu(end), event(end, SensorSample::Gnss(fix_displaced_by(5_000.0)))],
            );
        }
        let gates = ins.history.gates().unwrap();
        assert_eq!(gates.position.consecutive_rejections(), 3);
        assert_eq!(gates.velocity.consecutive_rejections(), 0);
    }

    /// Without a gate, the INS updates the filter with every measurement and does nothing else, as it
    /// did before there were gates.
    #[test]
    fn with_no_gate_nothing_changes() {
        let mut ins = ins_with(InsConfig { gate: None, ..config() });
        let mut by_hand = ekf();
        let mut previous = None;
        let mut gated = ins_with(config());
        let mut rejected = 0;
        for index in 0..12 {
            let sample = moving(index);
            let end = u64::from(index + 1) * STEP.0;
            // A gate has something to do here.
            let fix = fix(if index % 3 == 0 { 500.0 } else { 0.5 });
            let events = [
                event(end, SensorSample::Imu(sample)),
                event(end, SensorSample::Gnss(fix)),
            ];
            let reports = handle_all(&mut ins, &events);
            let is_rejected = |report: &&MeasurementReport| report.outcome == Outcome::Rejected;
            rejected += handle_all(&mut gated, &events).iter().filter(is_rejected).count();

            let motion = Motion::corrected(previous.as_ref(), &sample);
            by_hand.predict(&config().noise, &motion).unwrap();
            let nis = fuse_by_hand(&mut by_hand, &fix, sample.angle / STEP.as_time());
            previous = Some(sample);
            assert_eq!(summary(&reports), both(end, Outcome::Accepted));
            assert_eq!([reports[0].nis, reports[1].nis], nis.map(Some));
            assert_eq!(ins.state(), *by_hand.belief().mean());
            assert_eq!(ins.covariance(), by_hand.belief().covariance().dense());
        }
        assert!(rejected > 0);
        assert_ne!(ins.state(), gated.state());
    }

    #[test]
    fn the_gate_is_on_by_default() {
        let gate = GateConfig {
            probability: 0.999,
            inflation: 4.0,
            forced_after: NonZeroU32::new(5),
        };
        assert_eq!(InsConfig::new(config().noise).gate, Some(gate));
    }

    #[test]
    fn the_bias_of_the_barometer_has_its_own_noise() {
        let mut config = config();
        config.noise.baro_bias = BaroBiasWalk::per_root_second::<length::meter>(2.0);
        let mut ins = Ins::new(ekf_with_baro_bias(), start().time, config).unwrap();
        handle_all(&mut ins, &[imu(10_000)]);
        assert!((ins.covariance()[(15, 15)] - (0.25 + 4.0 * 0.01)).abs() < 1e-12);
    }

    /// A filter whose steps fail when told to.
    #[derive(Debug, Clone)]
    pub(super) struct Unreliable<F = Ekf<State>> {
        filter: F,
        /// What the next updates return, if not their own result. Later updates succeed. Copies of
        /// the filter share it, because a gate makes each update on a copy.
        update_errors: Rc<RefCell<VecDeque<Option<FilterError>>>>,
        /// The same for predictions.
        pub(super) prediction_errors: VecDeque<Option<FilterError>>,
    }

    impl<F> Unreliable<F> {
        pub(in crate::ins) fn new(filter: F, update_errors: &[Option<FilterError>]) -> Self {
            Self {
                filter,
                update_errors: Rc::new(RefCell::new(update_errors.iter().copied().collect())),
                prediction_errors: VecDeque::new(),
            }
        }
    }

    impl Unreliable {
        pub(in crate::ins) fn ins(update_errors: &[Option<FilterError>]) -> Ins<Self, f64, 0, 15> {
            Ins::new(Self::new(ekf(), update_errors), start().time, config()).unwrap()
        }
    }

    impl<F: Filter> Filter for Unreliable<F> {
        type State = F::State;
        type Belief = F::Belief;

        fn belief(&self) -> &Self::Belief {
            self.filter.belief()
        }
    }

    impl<P: ProcessModel<F::State>, F: Predict<P>> Predict<P> for Unreliable<F> {
        fn predict(&mut self, model: &P, input: &P::Input) -> Result<(), FilterError> {
            match self.prediction_errors.pop_front().flatten() {
                Some(error) => Err(error),
                None => self.filter.predict(model, input),
            }
        }
    }

    impl<H: MeasurementModel<F::State>, F: Update<H>> Update<H> for Unreliable<F> {
        type Report = F::Report;

        fn update(&mut self, model: &H, z: &H::Z) -> Result<Self::Report, FilterError> {
            let error = self.update_errors.borrow_mut().pop_front().flatten();
            match error {
                Some(error) => Err(error),
                None => self.filter.update(model, z),
            }
        }
    }

    impl<H: MeasurementModel<F::State>, F: InflateObserved<H>> InflateObserved<H> for Unreliable<F> {
        fn inflate_observed(
            &mut self,
            model: &H,
            factor: <Self::Report as UpdateReport>::Scalar,
        ) -> Result<(), FilterError> {
            self.filter.inflate_observed(model, factor)
        }
    }

    #[test]
    fn a_failed_update_drops_its_fix_and_nothing_else() {
        let first = FilterError::NotPositiveDefinite;
        let mut ins = Unreliable::ins(&[Some(first), Some(FilterError::Degenerate)]);
        handle_all(&mut ins, &[imu(10_000), gnss(14_000), gnss(17_000)]);
        let (reports, result) = try_handle(&mut ins, &imu(20_000));
        assert_eq!(result, Err(NavError::Filter(first)));
        let expected = [both(14_000, Outcome::Unused), both(17_000, Outcome::Unused)].concat();
        assert_eq!(summary(&reports), expected);
        assert!(reports.iter().all(|report| report.nis.is_none()));

        // The motion was applied, as if the fixes had never come.
        let mut without = ins_with(config());
        handle_all(&mut without, &[imu(10_000), imu(20_000)]);
        assert_eq!(ins.solution().time, Micros(20_000));
        assert!(
            (ins.solution().position - without.solution().position)
                .norm()
                .get::<length::meter>()
                < 1e-6
        );
        // The fixes are not tried again, and the next ones are fused.
        let reports = handle_all(&mut ins, &[imu(30_000), gnss(30_000)]);
        assert_eq!(summary(&reports), both(30_000, Outcome::Accepted));
    }

    #[test]
    fn a_failed_velocity_leaves_the_position_fused() {
        let error = FilterError::NotPositiveDefinite;
        let mut ins = Unreliable::ins(&[None, Some(error)]);
        let (reports, result) = try_handle(&mut ins, &gnss(0));
        assert_eq!(result, Err(NavError::Filter(error)));
        let expected = [
            (0, MeasurementKind::GnssPosition, Outcome::Accepted),
            (0, MeasurementKind::GnssVelocity, Outcome::Unused),
        ];
        assert_eq!(summary(&reports), expected);
        assert_ne!(ins.state(), start().mean());
    }

    #[test]
    fn the_first_of_several_errors_is_returned() {
        let (first, second) = (FilterError::NotPositiveDefinite, FilterError::Degenerate);
        let long_sample = event(20_000, SensorSample::Imu(rest(Micros(20_000))));
        // The update at 4 ms always fails. Then a prediction does: the one to the fix at 7 ms in an
        // IMU interval or in a gap before it, or the one to the end of the interval.
        let cases = [
            (&[][..], imu(10_000), &[None, Some(second)][..], 7_000),
            (&[gap(0, 10_000)], imu(20_000), &[None, Some(second)], 7_000),
            (&[], long_sample, &[None, None, Some(second)], 20_000),
        ];
        for (before, event, prediction_errors, reached) in cases {
            let mut ins = Unreliable::ins(&[Some(first)]);
            handle_all(&mut ins, &[gnss(4_000), gnss(7_000)]);
            handle_all(&mut ins, before);
            ins.history.filter_mut().prediction_errors.extend(prediction_errors);
            let (reports, result) = try_handle(&mut ins, &event);
            assert_eq!(result, Err(NavError::Filter(first)));
            assert_eq!(reports.len(), 4);
            assert_eq!(ins.solution().time, Micros(reached));
            assert!(ins.history.filter_mut().prediction_errors.is_empty());
        }
    }

    #[test]
    fn a_failed_prediction_is_tried_again_with_the_next_sample() {
        let (a, b) = (moving(0), moving(1));
        let mut ins = Unreliable::ins(&[]);
        // At the end of an interval, and then for a fix that is stamped now.
        for (event, reported) in [
            (event(10_000, SensorSample::Imu(a)), Vec::new()),
            (gnss(10_000), both(10_000, Outcome::Unused).to_vec()),
        ] {
            let error = FilterError::NotPositiveDefinite;
            ins.history.filter_mut().prediction_errors.push_back(Some(error));
            let (reports, result) = try_handle(&mut ins, &event);
            assert_eq!(result, Err(NavError::Filter(error)));
            assert_eq!(summary(&reports), reported);
            assert_eq!(ins.filter_time(), Micros(0));
            assert_eq!(ins.solution().time, Micros(10_000));
        }
        assert_eq!(handle_all(&mut ins, &[event(20_000, SensorSample::Imu(b))]), []);

        let mut by_hand = ekf();
        let joined = Motion::corrected(None, &a).then(&Motion::corrected(Some(&a), &b));
        by_hand.predict(&config().noise, &joined).unwrap();
        assert_eq!(ins.filter_time(), Micros(20_000));
        assert_matches(&ins, &by_hand);
    }

    #[test]
    fn a_failed_prediction_to_a_waiting_fix_is_returned_at_once() {
        let (a, b, c) = (moving(0), moving(1), moving(2));
        let error = FilterError::NotPositiveDefinite;
        let mut ins = Unreliable::ins(&[]);
        handle_all(
            &mut ins,
            &[event(10_000, SensorSample::Imu(a)), gnss(14_000), gnss(17_000)],
        );
        ins.history.filter_mut().prediction_errors.push_back(Some(error));
        let (reports, result) = try_handle(&mut ins, &event(20_000, SensorSample::Imu(b)));
        assert_eq!(result, Err(NavError::Filter(error)));
        // The fix that needed the prediction is used up, and the other still waits.
        assert_eq!(summary(&reports), both(14_000, Outcome::Unused));
        assert_eq!(ins.solution().time, Micros(14_000));
        // A sample from where the motion ends carries on, and none of the motion up to there is lost.
        let shorter = ImuIncrement {
            interval: Micros(6_000),
            ..c
        };
        let reports = handle_all(&mut ins, &[event(20_000, SensorSample::Imu(shorter))]);
        assert_eq!(summary(&reports), both(17_000, Outcome::Accepted));
        assert_eq!(ins.filter_time(), Micros(17_000));

        let mut by_hand = ekf();
        let (before, _) = Motion::corrected(Some(&a), &b).split(0.4);
        let (after, _) = Motion::corrected(Some(&b), &shorter).split(0.5);
        for motion in [Motion::corrected(None, &a), before.then(&after)] {
            by_hand.predict(&config().noise, &motion).unwrap();
        }
        fuse_by_hand(&mut by_hand, &fix(0.5), shorter.angle / shorter.interval.as_time());
        assert_matches(&ins, &by_hand);
    }
}
