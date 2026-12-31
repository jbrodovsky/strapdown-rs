//! Where a filter starts, and how sure it is of that.

use nalgebra::{Matrix3, RealField, SMatrix, SVector};
use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Ratio, Time, Velocity};
use uom::si::{angle, ratio};

use crate::error::check_zero_or_more;
use crate::gnss::ned_covariance_in_ecef;
use crate::state::{Groups, narrow};
use crate::{
    AngularRate, Body, Covariance, Ecef, Geodetic, LinearAcceleration, LinearVelocity, MagneticField, Micros, NavError,
    NavState, Ned, NoiseWithOutside, OutsideBlock, Position, Rot, RotationVector, Vec3,
};

/// The deviation of the wind along each axis at the start of every run, in m/s. Nobody has measured it by then.
const WIND_SIGMA: f64 = 10.0;

/// The state in which a run starts, and its uncertainty.
///
/// It doesn't hold the [wind](NavState::wind), which nobody knows at the start. A filter with states for it begins with none,
/// and with a deviation of 10 m/s along north and along east.
///
/// # Examples
///
/// ```
/// use strapdown::nalgebra::SMatrix;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
/// use strapdown::{
///     Geodetic, LatitudeLongitude, Micros, NavState15, Rot, StartBiases, StartSigmas, StartState, Vec3,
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
///     // Nothing is known of them.
///     biases: StartBiases::default(),
///     sigmas: StartSigmas {
///         position: Length::new::<length::meter>(2.0),
///         velocity: Velocity::new::<velocity::meter_per_second>(0.2),
///         tilt: Angle::new::<angle::degree>(1.0),
///         heading: Angle::new::<angle::degree>(3.0),
///         accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///         gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
///         // The filter below has no states for these two, and ignores them.
///         baro_bias: Length::new::<length::meter>(100.0),
///         mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
///     },
/// };
/// let mean: NavState15<f64> = start.mean();
/// let covariance: SMatrix<f64, 15, 15> = start.covariance()?;
/// assert_eq!(mean.position, start.position);
/// // In m^2.
/// assert_eq!(covariance[(0, 0)], 4.0);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartState {
    /// When the run starts.
    pub time: Micros,
    /// Position along the Earth-fixed axes.
    pub position: Vec3<Ecef, Position>,
    /// Velocity relative to the Earth, along the Earth-fixed axes. [`Geodetic::ned_to_ecef`] turns one that is
    /// along north, east and down.
    ///
    /// [`Geodetic::ned_to_ecef`]: crate::Geodetic::ned_to_ecef
    pub velocity: Vec3<Ecef, LinearVelocity>,
    /// The rotation from the body axes to the Earth-fixed axes.
    pub attitude: Rot<Body, Ecef>,
    /// The biases of the sensors, as well as they are known. The default is zero.
    pub biases: StartBiases,
    /// How uncertain the state is.
    pub sigmas: StartSigmas,
}

impl AsRef<Self> for StartState {
    fn as_ref(&self) -> &Self {
        self
    }
}

/// The biases with which a filter starts: what each sensor reads above the truth.
///
/// An [`Alignment`](crate::Alignment) finds those of the gyroscope and the barometer. The default is zero for all, which
/// is right for a sensor of which nothing is known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartBiases {
    /// The [accelerometer's](NavState::accel_bias).
    pub accel: Vec3<Body, LinearAcceleration>,
    /// The [gyroscope's](NavState::gyro_bias).
    pub gyro: Vec3<Body, AngularRate>,
    /// The [barometer's](NavState::baro_bias). A filter without a [state](NavState#extra-states) for it ignores this.
    pub baro: Length,
    /// The [magnetometer's](NavState::mag_bias). A filter without [states](NavState#extra-states) for it ignores this.
    pub mag: Vec3<Body, MagneticField>,
}

impl Default for StartBiases {
    fn default() -> Self {
        Self {
            accel: Vec3::zeros(),
            gyro: Vec3::zeros(),
            baro: Length::default(),
            mag: Vec3::zeros(),
        }
    }
}

/// The standard deviations of the errors of a [`StartState`].
///
/// [`StartState::covariance`] refuses those that are negative or not finite. To an EKF, zero says that a part
/// of the state is known exactly.
///
/// A UKF needs the deviation of each of its states to be above zero, so give it a small one instead. With a zero it is
/// made without an error, but fails at the first IMU sample: "covariance is not positive definite". A zero tilt or
/// heading may get past that, depending on how it is rounded.
///
/// # Examples
///
/// Each deviation has its unit:
///
/// ```
/// use strapdown::StartSigmas;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
///
/// let sigmas = StartSigmas {
///     position: Length::new::<length::meter>(5.0),
///     velocity: Velocity::new::<velocity::meter_per_second>(1.0),
///     tilt: Angle::new::<angle::radian>(0.3),
///     heading: Angle::new::<angle::degree>(60.0),
///     accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
///     gyro_bias: AngularVelocity::new::<angular_velocity::degree_per_second>(0.2),
///     baro_bias: Length::new::<length::meter>(100.0),
///     mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
/// };
/// ```
///
/// A bare number does not say whether it is in degrees or in radians:
///
/// ```compile_fail,E0308
/// use strapdown::StartSigmas;
/// use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Velocity};
/// use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};
///
/// let sigmas = StartSigmas {
///     position: Length::new::<length::meter>(5.0),
///     velocity: Velocity::new::<velocity::meter_per_second>(1.0),
///     tilt: 0.3,
///     heading: Angle::new::<angle::degree>(60.0),
///     accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.1),
///     gyro_bias: AngularVelocity::new::<angular_velocity::degree_per_second>(0.2),
///     baro_bias: Length::new::<length::meter>(100.0),
///     mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartSigmas {
    /// Of the position along every axis.
    pub position: Length,
    /// Of the velocity along every axis.
    pub velocity: Velocity,
    /// Of the attitude about the north axis and about the east axis.
    pub tilt: Angle,
    /// Of the attitude about the down axis.
    ///
    /// **State how uncertain it really is.** A filter that is told too little rejects whatever would put it right. In
    /// simulated weaves with a magnetometer, an EKF that was told 60 degrees came right within 7 s, even from 179
    /// degrees off. When it was told 2 degrees, it took minutes from 90 degrees off, and was up to 392 m away in the
    /// meantime. In a hover it rarely came right at all.
    ///
    /// A UKF with a magnetometer [should be told less than 41
    /// degrees](crate::mag#with-an-unscented-filter). When it was told 30, it came right within 7 s from 90 degrees off,
    /// but took up to two minutes from 179.
    pub heading: Angle,
    /// Of the accelerometer bias along every axis.
    pub accel_bias: Acceleration,
    /// Of the gyroscope bias along every axis.
    pub gyro_bias: AngularVelocity,
    /// Of the [bias of a barometer](NavState::baro_bias). **100 m, if nothing better is known:** the weather and the
    /// geoid can be that large together.
    ///
    /// A filter without a [state](NavState#extra-states) for it ignores this.
    pub baro_bias: Length,
    /// Of the [bias of a magnetometer](NavState::mag_bias) along every axis: what a calibration leaves of the field on
    /// board, with the motors running. 1 uT across the horizontal part of the Earth's field, which is 21 uT at 45
    /// degrees north, turns the heading by 2.7 degrees.
    ///
    /// **A filter that is told too little is sure of a wrong heading**, because a bias doesn't average out. In
    /// simulation, the magnetometer had a bias with a deviation of 1 uT on each axis. This is how many of 600 hovers of
    /// 10 minutes left three of the standard deviations that the filter stated, and how far the heading was off at
    /// their end:
    ///
    /// | Told | Hovers outside | Error at the end (RMS) |
    /// |---|---|---|
    /// | 0 | 73 % | 2.9 degrees |
    /// | 0.5 uT | 17 % | 2.2 degrees |
    /// | 1 uT | 2 % | 1.9 degrees |
    /// | 2 uT | 2 % | 2.2 degrees |
    /// | 5 uT | 2 % | 2.4 degrees |
    ///
    /// So tell it what is expected, rather more than less. Without a calibration, a small sensor can be tens of
    /// microteslas off. Telling the filter so doesn't help, because it [only handles a small
    /// bias](crate::mag#what-the-bias-covers).
    ///
    /// A filter without [states](NavState#extra-states) for it ignores this.
    pub mag_bias: MagneticFluxDensity,
}

/// How large the biases of the sensors can be, as standard deviations along every axis: what is known of them before a
/// vehicle has stood still.
///
/// These are the four of [`StartSigmas`] that an [`Alignment`](crate::Alignment) has to be told. It finds the rest.
///
/// # Examples
///
/// ```
/// use strapdown::BiasSigmas;
/// use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
///
/// let biases = BiasSigmas {
///     accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///     gyro: AngularVelocity::new::<angular_velocity::degree_per_second>(0.05),
///     baro: Length::new::<length::meter>(100.0),
///     mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
/// };
/// assert_eq!(biases.baro.value, 100.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiasSigmas {
    /// Of the [accelerometer's bias](StartSigmas::accel_bias).
    pub accel: Acceleration,
    /// Of the [gyroscope's bias](StartSigmas::gyro_bias).
    pub gyro: AngularVelocity,
    /// Of the [barometer's bias](StartSigmas::baro_bias).
    pub baro: Length,
    /// Of the [magnetometer's bias](StartSigmas::mag_bias).
    pub mag: MagneticFluxDensity,
}

impl BiasSigmas {
    /// Checks that these are finite and not negative. The error names the bad one.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let named = [
            (self.accel.value, "accelerometer bias sigma"),
            (self.gyro.value, "gyroscope bias sigma"),
            (self.baro.value, "barometer bias sigma"),
            (self.mag.value, "magnetometer bias sigma"),
        ];
        named
            .into_iter()
            .try_for_each(|(deviation, what)| check_zero_or_more(deviation, what))
    }
}

impl StartSigmas {
    /// Checks that these are finite and not negative. The error names the bad one.
    fn check(&self) -> Result<(), NavError> {
        let named = [
            (self.position.value, "start position sigma"),
            (self.velocity.value, "start velocity sigma"),
            (self.tilt.value, "start tilt sigma"),
            (self.heading.value, "start heading sigma"),
            (self.accel_bias.value, "start accelerometer bias sigma"),
            (self.gyro_bias.value, "start gyroscope bias sigma"),
            (self.baro_bias.value, "start barometer bias sigma"),
            (self.mag_bias.value, "start magnetometer bias sigma"),
        ];
        named
            .into_iter()
            .try_for_each(|(deviation, what)| check_zero_or_more(deviation, what))
    }
}

/// How large the scale errors and the misalignment of an IMU are, as standard deviations. A filter with
/// [states](NavState#extra-states) for the [calibration of the IMU](crate::ImuCalibration) starts with them.
///
/// The default is for a cheap MEMS sensor that nobody has calibrated. `strapdown-physics` knows them for typical grades of
/// IMU.
///
/// # Examples
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Ratio};
/// use strapdown::uom::si::{angle, ratio};
/// use strapdown::CalibrationSigmas;
///
/// // An IMU whose scales have been calibrated, but not its axes.
/// let sigmas = CalibrationSigmas {
///     accel_scale: Ratio::new::<ratio::part_per_million>(300.0),
///     gyro_scale: Ratio::new::<ratio::part_per_million>(150.0),
///     ..CalibrationSigmas::default()
/// };
/// assert_eq!(sigmas.gyro_misalignment, Angle::new::<angle::radian>(5e-3));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibrationSigmas {
    /// Of the scale of each axis of the accelerometer. The default is 0.3 %.
    pub accel_scale: Ratio,
    /// Of how far each axis of the accelerometer leans towards each of the others. The default is 3 mrad.
    pub accel_misalignment: Angle,
    /// Of the scale of each axis of the gyroscope. The default is 0.5 %.
    pub gyro_scale: Ratio,
    /// Of how far each axis of the gyroscope leans towards each of the others. The default is 5 mrad.
    pub gyro_misalignment: Angle,
}

impl Default for CalibrationSigmas {
    fn default() -> Self {
        Self {
            accel_scale: Ratio::new::<ratio::ratio>(3e-3),
            accel_misalignment: Angle::new::<angle::radian>(3e-3),
            gyro_scale: Ratio::new::<ratio::ratio>(5e-3),
            gyro_misalignment: Angle::new::<angle::radian>(5e-3),
        }
    }
}

/// How uncertain the [blocks](crate::blocks) of a state are at the start that [`StartSigmas`] has no number for, as
/// standard deviations. A block that a state doesn't have needs none.
///
/// # Examples
///
/// An antenna whose place on the vehicle was measured with a ruler:
///
/// ```
/// use strapdown::BlockSigmas;
/// use strapdown::uom::si::f64::Length;
/// use strapdown::uom::si::length;
///
/// let sigmas = BlockSigmas {
///     gnss_lever_arm: Length::new::<length::centimeter>(2.0),
///     ..BlockSigmas::default()
/// };
/// assert_eq!(sigmas.calibration, strapdown::CalibrationSigmas::default());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockSigmas {
    /// Of the scale errors and the misalignment of the IMU.
    pub calibration: CalibrationSigmas,
    /// Of the [error of the lever arm](crate::NavState::gnss_lever_arm) of the GNSS antenna, along each axis of the body.
    /// The default is 10 cm.
    pub gnss_lever_arm: Length,
    /// Of the [lasting error](crate::NavState::gnss_error) of the GNSS position, along north, east and down. The default
    /// is 1.5 m, as that of [`BlockNoise::gnss_error`](crate::BlockNoise::gnss_error).
    pub gnss_error: Length,
    /// Whether the [position](StartState::position) of the start is that of a GNSS fix, and so off by the lasting error, too. The
    /// default is `false`, for a position that has nothing to do with the receiver.
    ///
    /// With `true` the filter starts with the two errors as one, and expects the next fixes close to the first. With `false`
    /// it takes such a start for a second opinion, and is too sure of its position from the next fix on.
    ///
    /// [`StartSigmas::position`] is still the whole deviation of the position, with the lasting error in it, so it has to be
    /// larger than [`gnss_error`](Self::gnss_error). A state without a [block](crate::blocks::GNSS_ERROR) for the lasting
    /// error ignores this.
    pub starts_from_a_fix: bool,
    /// Of the [scale error of the odometer](crate::NavState::odometer_scale), as a ratio. The default is 0.02.
    pub odometer_scale: f64,
    /// Of the [current of the water](crate::NavState::water_current), along north and east. The default is 0.5 m/s, as that
    /// of [`BlockNoise::water_current`](crate::BlockNoise::water_current).
    pub water_current: Velocity,
    /// Of the [delay of the GNSS receiver](crate::NavState::gnss_delay). The default is 0.05 s.
    pub gnss_delay: Time,
}

impl Default for BlockSigmas {
    fn default() -> Self {
        Self {
            calibration: CalibrationSigmas::default(),
            gnss_lever_arm: Length::new::<uom::si::length::centimeter>(10.0),
            gnss_error: Length::new::<uom::si::length::meter>(1.5),
            starts_from_a_fix: false,
            odometer_scale: 0.02,
            water_current: Velocity::new::<uom::si::velocity::meter_per_second>(0.5),
            gnss_delay: Time::new::<uom::si::time::second>(0.05),
        }
    }
}

impl From<CalibrationSigmas> for BlockSigmas {
    fn from(calibration: CalibrationSigmas) -> Self {
        Self {
            calibration,
            ..Self::default()
        }
    }
}

impl BlockSigmas {
    /// Checks that these are finite and not negative. The error names the bad one.
    fn check(&self) -> Result<(), NavError> {
        self.calibration.check()?;
        check_zero_or_more(self.gnss_lever_arm.value, "GNSS lever arm sigma")?;
        check_zero_or_more(self.gnss_error.value, "lasting GNSS error sigma")?;
        check_zero_or_more(self.odometer_scale, "odometer scale sigma")?;
        check_zero_or_more(self.water_current.value, "water current sigma")?;
        check_zero_or_more(self.gnss_delay.value, "GNSS delay sigma")
    }
}

impl CalibrationSigmas {
    /// Checks that these are finite and not negative. The error names the bad one.
    fn check(&self) -> Result<(), NavError> {
        let named = [
            (self.accel_scale.value, "accelerometer scale sigma"),
            (self.accel_misalignment.value, "accelerometer misalignment sigma"),
            (self.gyro_scale.value, "gyroscope scale sigma"),
            (self.gyro_misalignment.value, "gyroscope misalignment sigma"),
        ];
        named
            .into_iter()
            .try_for_each(|(deviation, what)| check_zero_or_more(deviation, what))
    }

    /// The variance of each state of the calibration, in the order of the error state.
    fn variances(&self) -> SVector<f64, 18> {
        let matrix = |scale: Ratio, misalignment: Angle| {
            let scale = Matrix3::from_diagonal_element(scale.value);
            scale + (Matrix3::from_element(1.0) - Matrix3::identity()) * misalignment.value
        };
        let accel = matrix(self.accel_scale, self.accel_misalignment);
        let gyro = matrix(self.gyro_scale, self.gyro_misalignment);
        SVector::from_iterator(accel.iter().chain(&gyro).map(|sigma| sigma * sigma))
    }
}

impl StartState {
    /// The mean a filter starts from, with those of the biases that it has states for.
    pub fn mean<T: RealField + Copy, const E: usize, const N: usize>(&self) -> NavState<T, E, N> {
        self.mean_with_blocks()
    }

    /// As [`mean`](Self::mean), for a state with a [list of blocks](crate::blocks).
    pub fn mean_with_blocks<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        &self,
    ) -> NavState<T, E, N, B> {
        let () = NavState::<T, E, N, B>::DIMENSIONS_AGREE;
        NavState::new(self.position, self.velocity, self.attitude)
            .with_biases(self.biases.accel, self.biases.gyro)
            .with_baro_bias(self.biases.baro)
            .with_mag_bias(self.biases.mag)
    }

    /// The covariance a filter starts from, in the order of the error state of [`NavState`] and in SI units. `N` is the
    /// number of its error states, as [`NavState`] lists them. A program with another `N` does not build:
    ///
    /// ```compile_fail,E0080
    /// use strapdown::StartState;
    /// use strapdown::nalgebra::SMatrix;
    ///
    /// let covariance: fn(&StartState) -> Result<SMatrix<f64, 20, 20>, _> = StartState::covariance;
    /// ```
    ///
    /// The calibration of the IMU, if there are states for it, gets the [default deviations](CalibrationSigmas::default).
    /// [`covariance_with`](Self::covariance_with) takes others.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if a standard deviation or the position holds a NaN or an infinity, and
    /// [`NavError::Invalid`] if a standard deviation is negative. Both name it. That holds for all of
    /// [`StartSigmas`], also for those that the filter has no state for. Returns [`NavError::NearEarthCentre`] if the
    /// position is within 50 km of the Earth's centre, where tilt and heading have no meaning.
    pub fn covariance<T: RealField + Copy, const N: usize>(&self) -> Result<SMatrix<T, N, N>, NavError> {
        self.covariance_with(&CalibrationSigmas::default())
    }

    /// As [`covariance`](Self::covariance), for an IMU whose scale errors and misalignment are about as large as
    /// `calibration` says.
    ///
    /// # Errors
    ///
    /// Those of [`covariance`](Self::covariance), also for the deviations of `calibration`.
    pub fn covariance_with<T: RealField + Copy, const N: usize>(
        &self,
        calibration: &CalibrationSigmas,
    ) -> Result<SMatrix<T, N, N>, NavError> {
        self.sigmas.check()?;
        calibration.check()?;
        let blocks = BlockSigmas::from(*calibration);
        let covariance = self.assemble::<N>(Groups::present::<N>(), &blocks, &self.attitude_covariance()?);
        Ok(covariance.map(narrow))
    }

    /// As [`covariance_with`](Self::covariance_with), for a state with the [list of blocks](crate::blocks) `B`: the twin
    /// of [`mean_with_blocks`](Self::mean_with_blocks). A block that isn't there needs no deviation, but all of
    /// [`StartSigmas`] and of `blocks` are checked.
    ///
    /// # Errors
    ///
    /// Those of [`covariance_with`](Self::covariance_with), also for the deviations of `blocks`. Returns
    /// [`NavError::Invalid`] if the start is [from a fix](BlockSigmas::starts_from_a_fix) whose position is said to be better
    /// than its lasting error.
    pub fn covariance_with_blocks<T: RealField + Copy, const N: usize, const B: u32>(
        &self,
        blocks: &BlockSigmas,
    ) -> Result<SMatrix<T, N, N>, NavError> {
        self.sigmas.check()?;
        blocks.check()?;
        let groups = Groups::chosen::<N, B>();
        let mut covariance = self.assemble::<N>(groups, blocks, &self.attitude_covariance()?);
        if let Some(start) = groups.gnss_error.filter(|_| blocks.starts_from_a_fix) {
            let shared = self.covariance_with_gnss_error(blocks)?;
            covariance.fixed_view_mut::<3, 3>(0, start).copy_from(&shared);
            covariance
                .fixed_view_mut::<3, 3>(start, 0)
                .copy_from(&shared.transpose());
        }
        Ok(covariance.map(narrow))
    }

    /// As [`covariance_with_blocks`](Self::covariance_with_blocks), for a state with the states of `outside` after its other
    /// blocks. Without a [`WithOutside`](crate::WithOutside), they stay as certain as they start.
    ///
    /// # Errors
    ///
    /// Those of [`covariance_with_blocks`](Self::covariance_with_blocks). Nothing checks the numbers of `outside`, but the
    /// covariance of a filter refuses them if they aren't positive definite.
    pub fn covariance_with_outside<
        T: RealField + Copy,
        P: OutsideBlock<COUNT>,
        const COUNT: usize,
        const N: usize,
        const B: u32,
    >(
        &self,
        blocks: &BlockSigmas,
        outside: &P,
    ) -> Result<SMatrix<T, N, N>, NavError> {
        let mut covariance = self.covariance_with_blocks::<T, N, B>(blocks)?;
        let start = NoiseWithOutside::<P, COUNT>::start::<N, B>();
        let of_block = outside.start_covariance().map(narrow);
        covariance
            .fixed_view_mut::<COUNT, COUNT>(start, start)
            .copy_from(&of_block);
        Ok(covariance)
    }

    /// As [`covariance`](Self::covariance), for a start on a [local plane](crate::TangentPlane::local), whose axes are north,
    /// east and down everywhere.
    pub(crate) fn covariance_on_local_plane<const N: usize>(&self) -> Result<SMatrix<f64, N, N>, NavError> {
        self.sigmas.check()?;
        let attitude = Covariance::from_si(*self.attitude_covariance_along_ned().si());
        Ok(self.assemble(Groups::present::<N>(), &BlockSigmas::default(), &attitude))
    }

    /// The covariance of the error of the position with the lasting error of the receiver, for a position that is off by the
    /// latter. An error that puts the fixes too far north has put the start there, too, and the correction is to the south.
    fn covariance_with_gnss_error(&self, blocks: &BlockSigmas) -> Result<Matrix3<f64>, NavError> {
        if blocks.gnss_error >= self.sigmas.position {
            return Err(NavError::Invalid {
                what: "start position sigma: it is from a fix, so it has to be above the lasting GNSS error sigma",
            });
        }
        let ned_to_ecef = Geodetic::from_ecef(&self.position)?.ned_to_ecef();
        let axes = ned_to_ecef.raw().to_rotation_matrix().into_inner();
        Ok(axes * -(blocks.gnss_error.value * blocks.gnss_error.value))
    }

    /// The covariance with this part for the attitude. The numbers have been checked.
    fn assemble<const N: usize>(
        &self,
        groups: Groups,
        blocks: &BlockSigmas,
        attitude: &Covariance<Ecef, RotationVector>,
    ) -> SMatrix<f64, N, N> {
        let square = |sigma: f64| sigma * sigma;
        let sigmas = &self.sigmas;
        let mut covariance = SMatrix::<f64, N, N>::zeros();
        let of_three = [
            (Some(0), sigmas.position.value),
            (Some(3), sigmas.velocity.value),
            (groups.accel_bias, sigmas.accel_bias.value),
            (groups.gyro_bias, sigmas.gyro_bias.value),
            (groups.lever_arm, blocks.gnss_lever_arm.value),
            (groups.gnss_error, blocks.gnss_error.value),
        ];
        for (start, sigma) in of_three {
            let Some(start) = start else { continue };
            covariance
                .fixed_view_mut::<3, 3>(start, start)
                .fill_diagonal(square(sigma));
        }
        covariance.fixed_view_mut::<3, 3>(6, 6).copy_from(attitude.si());
        let of_one = [
            (groups.baro, sigmas.baro_bias.value),
            (groups.odometer_scale, blocks.odometer_scale),
            (groups.gnss_delay, blocks.gnss_delay.value),
        ];
        for (start, sigma) in of_one {
            let Some(start) = start else { continue };
            covariance.fixed_view_mut::<1, 1>(start, start).fill(square(sigma));
        }
        if let Some(start) = groups.mag {
            covariance
                .fixed_view_mut::<3, 3>(start, start)
                .fill_diagonal(square(sigmas.mag_bias.value));
        }
        let of_two = [
            (groups.wind, WIND_SIGMA),
            (groups.water_current, blocks.water_current.value),
        ];
        for (start, sigma) in of_two {
            let Some(start) = start else { continue };
            covariance
                .fixed_view_mut::<2, 2>(start, start)
                .fill_diagonal(square(sigma));
        }
        for (element, variance) in blocks.calibration.variances().iter().enumerate() {
            let place = groups.calibration_element(element);
            if let Some(entry) = place.and_then(|place| covariance.get_mut((place, place))) {
                *entry = *variance;
            }
        }
        covariance
    }

    /// The covariance of the attitude error along the Earth-fixed axes.
    fn attitude_covariance(&self) -> Result<Covariance<Ecef, RotationVector>, NavError> {
        ned_covariance_in_ecef(&self.position, &self.attitude_covariance_along_ned())
    }

    /// The covariance of the attitude error along north, east and down.
    fn attitude_covariance_along_ned(&self) -> Covariance<Ned, RotationVector> {
        let StartSigmas { tilt, heading, .. } = self.sigmas;
        let deviations = [tilt, tilt, heading].map(|deviation| deviation.get::<angle::radian>());
        Covariance::from_standard_deviations::<angle::radian>(deviations)
    }
}

#[cfg(test)]
mod tests {
    use estimate::manifold::Manifold;
    use nalgebra::{Matrix3, SMatrix, Vector3};
    use uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
    use uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, velocity};

    use super::{StartBiases, StartSigmas, StartState};
    use crate::{
        Body, Geodetic, LatitudeLongitude, Micros, NavError, NavState15, NavState19, Ned, RollPitchHeading, Rot, Vec3,
    };

    fn place(latitude_degrees: f64, longitude_degrees: f64, height_meters: f64) -> Geodetic {
        Geodetic::new(
            LatitudeLongitude {
                latitude: Angle::new::<angle::degree>(latitude_degrees),
                longitude: Angle::new::<angle::degree>(longitude_degrees),
            },
            Length::new::<length::meter>(height_meters),
        )
        .unwrap()
    }

    fn sigmas() -> StartSigmas {
        StartSigmas {
            position: Length::new::<length::meter>(2.0),
            velocity: Velocity::new::<velocity::meter_per_second>(0.2),
            tilt: Angle::new::<angle::radian>(0.01),
            heading: Angle::new::<angle::radian>(0.1),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro_bias: Length::new::<length::meter>(0.5),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::tesla>(2e-6),
        }
    }

    fn start_at(place: Geodetic) -> StartState {
        let angles = RollPitchHeading {
            roll: Angle::new::<angle::radian>(0.1),
            pitch: Angle::new::<angle::radian>(-0.2),
            heading: Angle::new::<angle::radian>(0.7),
        };
        StartState {
            time: Micros(5),
            position: place.to_ecef(),
            velocity: Vec3::earth_fixed::<velocity::meter_per_second>(1.0, 2.0, 3.0),
            attitude: place.ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(angles),
            biases: StartBiases {
                accel: Vec3::forward_right_down::<acceleration::meter_per_second_squared>(0.01, -0.02, 0.03),
                gyro: Vec3::forward_right_down::<angular_velocity::radian_per_second>(1e-3, 2e-3, -3e-3),
                baro: Length::new::<length::meter>(-12.0),
                mag: Vec3::forward_right_down::<magnetic_flux_density::tesla>(1e-6, 0.0, -2e-6),
            },
            sigmas: sigmas(),
        }
    }

    #[test]
    fn the_mean_has_the_biases_that_the_filter_has_states_for() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let mean: NavState19<f64> = start.mean();
        assert_eq!(mean.position, start.position);
        assert_eq!(mean.velocity, start.velocity);
        assert_eq!(mean.attitude, start.attitude);
        assert_eq!(mean.accel_bias(), start.biases.accel);
        assert_eq!(mean.gyro_bias(), start.biases.gyro);
        assert_eq!(mean.baro_bias(), Some(start.biases.baro));
        assert_eq!(mean.mag_bias(), Some(start.biases.mag));

        let without: NavState15<f64> = start.mean();
        assert_eq!(without.gyro_bias(), start.biases.gyro);
        assert_eq!(without.baro_bias(), None);
        assert_eq!(without.mag_bias(), None);
    }

    #[test]
    fn biases_are_zero_unless_they_are_known() {
        let start = StartState {
            biases: StartBiases::default(),
            ..start_at(place(45.0, -75.0, 100.0))
        };
        let mean: NavState19<f32> = start.mean();
        assert_eq!(mean, NavState19::new(start.position, start.velocity, start.attitude));
    }

    #[test]
    fn sigmas_become_variances_in_the_order_of_the_error_state() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let covariance: SMatrix<f64, 19, 19> = start.covariance().unwrap();
        assert!((covariance - covariance.transpose()).amax() < 1e-15);
        for (first, sigma) in [(0, 2.0), (3, 0.2), (9, 0.03), (12, 1e-3), (16, 2e-6)] {
            let expected = Matrix3::from_diagonal_element(sigma * sigma);
            let error = (covariance.fixed_view::<3, 3>(first, first) - expected).amax();
            assert!(error <= 1e-15 * sigma * sigma, "block {first}: {error:e}");
        }
        assert!((covariance[(15, 15)] - 0.25).abs() < 1e-15);
        // Nothing couples the blocks.
        let mut rest = covariance;
        for first in [0, 3, 6, 9, 12, 16] {
            rest.fixed_view_mut::<3, 3>(first, first).fill(0.0);
        }
        rest[(15, 15)] = 0.0;
        assert!(rest.amax() < 1e-300);
    }

    #[test]
    fn a_filter_without_a_state_ignores_its_deviation() {
        let start = start_at(place(45.0, -75.0, 100.0));
        let all: SMatrix<f64, 19, 19> = start.covariance().unwrap();
        let with_baro: SMatrix<f64, 16, 16> = start.covariance().unwrap();
        assert_eq!(with_baro, all.fixed_view::<16, 16>(0, 0).into_owned());
        let with_neither: SMatrix<f64, 15, 15> = start.covariance().unwrap();
        assert_eq!(with_neither, all.fixed_view::<15, 15>(0, 0).into_owned());
    }

    #[test]
    fn heading_is_about_the_down_axis() {
        // At longitude 90 degrees east on the equator, north is +z, east is -x and down is -y.
        let start = start_at(place(0.0, 90.0, 0.0));
        let covariance: SMatrix<f64, 15, 15> = start.covariance().unwrap();
        let expected = Matrix3::from_diagonal(&Vector3::new(1e-4, 1e-2, 1e-4));
        assert!((covariance.fixed_view::<3, 3>(6, 6) - expected).amax() < 1e-15);
    }

    #[test]
    fn a_heading_error_turns_the_vehicle_by_the_heading_sigma() {
        let place = place(45.0, -75.0, 100.0);
        let start = start_at(place);
        let mean: NavState15<f64> = start.mean();
        let heading_error = RollPitchHeading {
            heading: sigmas().heading,
            ..RollPitchHeading::default()
        };
        // A turn about the down axis, from north, east and down to north, east and down.
        let mut turned = mean;
        turned.attitude = Rot::from_raw(
            place.ned_to_ecef().raw()
                * Rot::<Body, Ned>::from_roll_pitch_heading(heading_error).raw()
                * place.ned_to_ecef().raw().inverse()
                * start.attitude.raw(),
        );
        let error = turned.boxminus(&mean);
        let covariance: SMatrix<f64, 15, 15> = start.covariance().unwrap();
        let attitude_error = error.fixed_rows::<3>(6).into_owned();
        let information = covariance.fixed_view::<3, 3>(6, 6).try_inverse().unwrap();
        // One standard deviation away.
        assert!(((attitude_error.transpose() * information * attitude_error).x - 1.0).abs() < 1e-9);
    }

    /// Sets one deviation of a start in the SI unit.
    type Set = fn(&mut StartSigmas, f64);

    /// Every deviation, with what an error calls it.
    const DEVIATIONS: [(&str, Set); 8] = [
        ("start position sigma", |sigmas, x| {
            sigmas.position = Length::new::<length::meter>(x);
        }),
        ("start velocity sigma", |sigmas, x| {
            sigmas.velocity = Velocity::new::<velocity::meter_per_second>(x);
        }),
        ("start tilt sigma", |sigmas, x| {
            sigmas.tilt = Angle::new::<angle::radian>(x);
        }),
        ("start heading sigma", |sigmas, x| {
            sigmas.heading = Angle::new::<angle::radian>(x);
        }),
        ("start accelerometer bias sigma", |sigmas, x| {
            sigmas.accel_bias = Acceleration::new::<acceleration::meter_per_second_squared>(x);
        }),
        ("start gyroscope bias sigma", |sigmas, x| {
            sigmas.gyro_bias = AngularVelocity::new::<angular_velocity::radian_per_second>(x);
        }),
        ("start barometer bias sigma", |sigmas, x| {
            sigmas.baro_bias = Length::new::<length::meter>(x);
        }),
        ("start magnetometer bias sigma", |sigmas, x| {
            sigmas.mag_bias = MagneticFluxDensity::new::<magnetic_flux_density::tesla>(x);
        }),
    ];

    #[test]
    fn a_deviation_that_is_negative_or_not_finite_is_refused_by_name() {
        for (what, set) in DEVIATIONS {
            // Also by a filter that has no state for it.
            let covariance = |deviation| -> Result<SMatrix<f64, 15, 15>, NavError> {
                let mut start = start_at(place(45.0, -75.0, 100.0));
                set(&mut start.sigmas, deviation);
                start.covariance()
            };
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let error = covariance(bad).unwrap_err();
                assert_eq!(error, NavError::NonFinite { what }, "{bad}");
            }
            let error = covariance(-1.0).unwrap_err();
            assert_eq!(error, NavError::Invalid { what });
            let exact = covariance(0.0).unwrap();
            assert!(exact.iter().all(|value| value.is_finite()), "{what}");
        }
    }

    #[test]
    fn the_lasting_error_of_the_gnss_position_starts_as_unsure_as_it_is_said_to_be() {
        use crate::{BlockSigmas, NavState, blocks};
        const LIST: u32 = blocks::GYRO_BIAS | blocks::GNSS_ERROR;
        let start = start_at(place(45.0, 10.0, 100.0));
        let mean: NavState<f64, 3, 15, LIST> = start.mean_with_blocks();
        assert_eq!(mean.gnss_error(), Some(Vec3::zeros()));
        let default = start
            .covariance_with_blocks::<f64, 15, LIST>(&BlockSigmas::default())
            .unwrap();
        let larger = BlockSigmas {
            gnss_error: Length::new::<length::meter>(4.0),
            ..BlockSigmas::default()
        };
        let told = start.covariance_with_blocks::<f64, 15, LIST>(&larger).unwrap();
        for state in 12..15 {
            assert!((default[(state, state)] - 2.25_f64).abs() < 1e-15);
            assert!((told[(state, state)] - 16.0_f64).abs() < 1e-15);
        }
        let negative = BlockSigmas {
            gnss_error: Length::new::<length::meter>(-1.0),
            ..BlockSigmas::default()
        };
        assert!(matches!(
            start.covariance_with_blocks::<f64, 15, LIST>(&negative),
            Err(NavError::Invalid { .. })
        ));
    }

    #[test]
    fn a_start_from_a_fix_is_off_by_the_lasting_error_with_the_opposite_sign() {
        use crate::{BlockSigmas, blocks};
        const LIST: u32 = blocks::GYRO_BIAS | blocks::GNSS_ERROR;
        // At longitude 90 degrees east on the equator, north is +z, east is -x and down is -y.
        let start = start_at(place(0.0, 90.0, 0.0));
        let told = |gnss_error: f64, starts_from_a_fix| {
            start.covariance_with_blocks::<f64, 15, LIST>(&BlockSigmas {
                gnss_error: Length::new::<length::meter>(gnss_error),
                starts_from_a_fix,
                ..BlockSigmas::default()
            })
        };
        let (apart, shared) = (told(1.5, false).unwrap(), told(1.5, true).unwrap());
        let mut expected = apart;
        for (axis, state) in [(2, 12), (0, 13), (1, 14)] {
            let covariance = if state == 12 { -2.25 } else { 2.25 };
            expected[(axis, state)] = covariance;
            expected[(state, axis)] = covariance;
        }
        assert!((shared - expected).amax() < 1e-14, "{shared}");
        assert!(shared.cholesky().is_some());
        // The position is good to 2 m, with the lasting error in it.
        let what = "start position sigma: it is from a fix, so it has to be above the lasting GNSS error sigma";
        assert_eq!(told(2.0, true), Err(NavError::Invalid { what }));
        assert!(told(2.0, false).is_ok());
        // A state that has no lasting error doesn't care.
        let from_a_fix = BlockSigmas {
            starts_from_a_fix: true,
            ..BlockSigmas::default()
        };
        let without = |sigmas| start.covariance_with_blocks::<f64, 12, { blocks::GYRO_BIAS }>(sigmas);
        assert_eq!(without(&from_a_fix), without(&BlockSigmas::default()));
    }

    #[test]
    fn the_scale_error_of_an_odometer_starts_as_unsure_as_it_is_said_to_be() {
        use crate::{BlockSigmas, NavState, blocks};
        const LIST: u32 = blocks::BARO_BIAS | blocks::ODOMETER_SCALE;
        let start = start_at(place(45.0, 10.0, 100.0));
        let mean: NavState<f64, 2, 11, LIST> = start.mean_with_blocks();
        assert_eq!(mean.odometer_scale(), Some(0.0));
        let variance_with = |odometer_scale: f64| {
            let sigmas = BlockSigmas {
                odometer_scale,
                ..BlockSigmas::default()
            };
            let covariance = start.covariance_with_blocks::<f64, 11, LIST>(&sigmas);
            covariance.map(|covariance| covariance[(10, 10)])
        };
        assert!((BlockSigmas::default().odometer_scale - 0.02).abs() < 1e-15);
        assert!((variance_with(0.05).unwrap() - 0.0025).abs() < 1e-15);
        for wrong in [-0.01, f64::NAN] {
            assert!(variance_with(wrong).is_err());
        }
    }

    #[test]
    fn the_delay_of_the_receiver_starts_as_unsure_as_it_is_said_to_be() {
        use crate::{BlockSigmas, NavState, blocks};
        const LIST: u32 = blocks::BARO_BIAS | blocks::GNSS_DELAY;
        let start = start_at(place(45.0, 10.0, 100.0));
        let mean: NavState<f64, 2, 11, LIST> = start.mean_with_blocks();
        assert_eq!(mean.gnss_delay(), Some(Time::default()));
        let variance_with = |seconds: f64| {
            let sigmas = BlockSigmas {
                gnss_delay: Time::new::<uom::si::time::second>(seconds),
                ..BlockSigmas::default()
            };
            let covariance = start.covariance_with_blocks::<f64, 11, LIST>(&sigmas);
            covariance.map(|covariance| covariance[(10, 10)])
        };
        assert!((variance_with(0.1).unwrap() - 0.01).abs() < 1e-15);
        for wrong in [-0.01, f64::NAN] {
            assert!(variance_with(wrong).is_err());
        }
    }

    #[test]
    fn the_error_of_the_lever_arm_starts_as_unsure_as_it_is_said_to_be() {
        use crate::{BlockSigmas, NavState, blocks};
        let start = start_at(place(45.0, 10.0, 100.0));
        let mean: NavState<f64, 3, 15, { blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM }> = start.mean_with_blocks();
        let default = start
            .covariance_with_blocks::<f64, 15, { blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM }>(&BlockSigmas::default())
            .unwrap();
        let ruler = BlockSigmas {
            gnss_lever_arm: Length::new::<length::centimeter>(2.0),
            ..BlockSigmas::default()
        };
        let measured = start
            .covariance_with_blocks::<f64, 15, { blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM }>(&ruler)
            .unwrap();
        for state in 12..15 {
            assert!((default[(state, state)] - 0.01_f64).abs() < 1e-15);
            assert!((measured[(state, state)] - 4e-4_f64).abs() < 1e-15);
        }
        assert_eq!(mean.gnss_lever_arm(), Some(Vec3::zeros()));
        let negative = BlockSigmas {
            gnss_lever_arm: Length::new::<length::meter>(-1.0),
            ..BlockSigmas::default()
        };
        assert!(matches!(
            start.covariance_with_blocks::<f64, 15, { blocks::GYRO_BIAS | blocks::GNSS_LEVER_ARM }>(&negative),
            Err(NavError::Invalid { .. })
        ));
    }

    #[test]
    fn a_start_without_a_latitude_has_no_covariance() {
        let covariance = |position| -> Result<SMatrix<f64, 15, 15>, NavError> {
            let start = StartState {
                position,
                ..start_at(place(45.0, -75.0, 100.0))
            };
            start.covariance()
        };
        assert_eq!(covariance(Vec3::zeros()), Err(NavError::NearEarthCentre));
        let lost = Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0);
        assert_eq!(covariance(lost), Err(NavError::NonFinite { what: "position" }));
    }
}
