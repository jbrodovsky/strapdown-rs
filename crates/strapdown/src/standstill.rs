//! Whether a vehicle stands still, told from its IMU alone.
//!
//! [`Standstill`] averages the increments over blocks of 0.2 s and looks at the last ten of them. A vehicle stands if
//! four numbers, a [`Movement`], are all within their limits: how much the specific force and the rate change from one
//! block to the next, how far the mean force is off gravity, and how fast the mean turn is. Each finds what the others
//! miss. A steady turn has no spread, and a push that is over soon hardly moves the mean.
//!
//! It is slow to say that the vehicle stands, because that takes 2 s in which nothing moves it. It says that it moves
//! at the end of the block in which that shows.
//!
//! # What it can't see
//!
//! **Smooth, straight flight at a constant speed looks the same as standing**, and so does a calm hover. No IMU can
//! tell them apart. An [`Alignment`](crate::Alignment) also looks at GNSS, whose velocities show it at once, and whose
//! positions do a little later.
//!
//! **Neither does it see a slow turn or a slow tilt.** The limit of [`gyro_mean`](Movement::gyro_mean) has to let the bias
//! of the gyroscope pass, which reads the same as a turn. In simulation, a small IMU with a bias of 1e-3 rad/s and the
//! vibration of a multirotor had a limit of 0.42 degrees per second. This is how long it took to find a movement in half
//! of 100 cases, and how many stayed hidden for a minute:
//!
//! | Degrees per second | Turn about the vertical | Tilt |
//! |---|---|---|
//! | 0.2 | 92 hidden | 86 hidden |
//! | 0.3 | 16 s, 32 hidden | 7 s, 2 hidden |
//! | 0.4 | 2.4 s, 2 hidden | 2.0 s, 6 at most |
//! | 0.5 | 1.8 s, 7 at most | 1.4 s, 2.4 at most |
//!
//! An [`Alignment`](crate::Alignment) also compares [how the vehicle leans now with how it did at
//! first](crate::align#a-vehicle-that-moves-slowly).
//!
//! # Vibration
//!
//! Averaging over a block takes out what shakes the vehicle faster than that. So the [default
//! limits](Movement::limits) hold for motors that run, as long as the noise that they are made from includes their
//! vibration, as that of a filter has to. If a vehicle that stands isn't found to, compare what
//! [`Standstill::movement`] shows with the limits, and raise the one that is in the way.

use nalgebra::Vector3;
use uom::si::acceleration::{meter_per_second_squared, standard_gravity};
use uom::si::angular_velocity::radian_per_second;
use uom::si::f64::{Acceleration, AngularVelocity};

use crate::error::check_zero_or_more;
use crate::{
    AngularRate, BiasSigmas, Body, ImuIncrement, InsNoise, LinearAcceleration, LinearVelocity, Micros, NavError,
    RotationVector, Vec3, earth_rate,
};

/// How long the IMU data are averaged for one look.
const BLOCK: Micros = Micros(200_000);
/// How many blocks are compared.
const BLOCKS: usize = 10;
/// How long a vehicle has to stand until it is said to.
const WINDOW: Micros = Micros(2_000_000);

/// The squares of three independent numbers with a deviation of 1 add up to more than this with a probability of 1e-6.
pub(crate) const MOST_OF_THREE: f64 = 30.664_849_706_213_6;
/// The same for one number.
const MOST_OF_ONE: f64 = 23.928_126_976_934_8;
/// The same for the spread of ten blocks along three axes. Their mean takes away one number of each axis.
const MOST_OF_SPREAD: f64 = 77.188_173_124_792_3;
const SPREAD_NUMBERS: f64 = 27.0;

/// How far gravity is off standard gravity at most, from the equator to the poles and up to a height of 4 km, in m/s^2.
const GRAVITY_VARIES: f64 = 0.04;

/// How much an IMU shows a vehicle to move, in four numbers. They serve as the limits of a [`Standstill`] and as what it
/// measured, so that one can be held against the other.
///
/// # Examples
///
/// The default limits, with more room for a motor that idles roughly:
///
/// ```
/// use strapdown::uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity};
/// use strapdown::uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};
/// use strapdown::{
///     AccelBiasWalk, AccelNoise, BaroBiasWalk, BiasSigmas, GyroBiasWalk, GyroNoise, InsNoise, MagBiasWalk, WindWalk, Movement,
///     Standstill,
/// };
///
/// let noise = InsNoise {
///     accel: AccelNoise::per_root_hertz::<acceleration::standard_gravity>(175e-6),
///     gyro: GyroNoise::per_root_hertz::<angular_velocity::degree_per_second>(0.014),
///     accel_bias: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-4),
///     gyro_bias: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-6),
///     baro_bias: BaroBiasWalk::per_root_hour::<length::meter>(6.0),
///     mag_bias: MagBiasWalk::per_root_hour::<magnetic_flux_density::microtesla>(0.0),
///     wind: WindWalk::LIGHT_TURBULENCE,
///     blocks: strapdown::BlockNoise::DEFAULT,
/// };
/// let biases = BiasSigmas {
///     accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
///     gyro: AngularVelocity::new::<angular_velocity::degree_per_second>(0.05),
///     baro: Length::new::<length::meter>(100.0),
///     mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
/// };
/// let limits = Movement::limits(&noise, &biases);
/// let shaken = Movement {
///     accel_spread: limits.accel_spread * 10.0,
///     gyro_spread: limits.gyro_spread * 10.0,
///     ..limits
/// };
/// let standstill = Standstill::new(shaken)?;
/// assert!(!standstill.is_still());
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Movement {
    /// How much the specific force changes along each axis, as the standard deviation of its averages over 0.2 s. A
    /// push shows here, and so does a vehicle that is tilted.
    pub accel_spread: Acceleration,
    /// How far the strength of the mean specific force is off standard gravity. A launch shows here, a fall, and a
    /// steady turn in the air.
    pub accel_offset: Acceleration,
    /// How much the rate of turn changes along each axis, as the standard deviation of its averages over 0.2 s.
    pub gyro_spread: AngularVelocity,
    /// The mean rate of turn, which includes that of the Earth and the gyroscope's bias. A steady turn shows here.
    pub gyro_mean: AngularVelocity,
}

impl Movement {
    /// The limits for a vehicle whose IMU has this noise and biases with these deviations.
    ///
    /// They are so wide that a vehicle at rest goes over each of them with a probability of 1e-6 at one look. There are
    /// five looks in a second, so chance alone says less than once in 14 hours that a vehicle moves that stands. A
    /// bias stays the same from one look to the next. So one vehicle in a million is never found to stand, because one
    /// of its biases is over a limit.
    ///
    /// Give it the noise that a filter is told in flight, vibration included. Then the limits hold while the motors
    /// run too.
    pub fn limits(noise: &InsNoise, biases: &BiasSigmas) -> Self {
        let of_block = libm::sqrt(MOST_OF_SPREAD / SPREAD_NUMBERS / BLOCK.as_seconds());
        // The bias is in every block, and the noise averages out over all of them.
        let of_mean = |bias: f64, noise: f64| libm::hypot(bias, noise / libm::sqrt(WINDOW.as_seconds()));
        let offset = libm::sqrt(MOST_OF_ONE) * of_mean(biases.accel.value, noise.accel.si()) + GRAVITY_VARIES;
        let turn = libm::sqrt(MOST_OF_THREE) * of_mean(biases.gyro.value, noise.gyro.si());
        Self {
            accel_spread: Acceleration::new::<meter_per_second_squared>(noise.accel.si() * of_block),
            accel_offset: Acceleration::new::<meter_per_second_squared>(offset),
            gyro_spread: AngularVelocity::new::<radian_per_second>(noise.gyro.si() * of_block),
            gyro_mean: AngularVelocity::new::<radian_per_second>(turn) + earth_rate().norm(),
        }
    }

    /// How uncertain the mean rate and the mean specific force of one block are for a vehicle that stands, if these are
    /// its limits: the noise that [`limits`](Self::limits) was given, over 0.2 s.
    pub(crate) fn deviations_of_a_block(&self) -> (AngularVelocity, Acceleration) {
        let limit_per_deviation = libm::sqrt(MOST_OF_SPREAD / SPREAD_NUMBERS);
        (
            self.gyro_spread / limit_per_deviation,
            self.accel_spread / limit_per_deviation,
        )
    }

    /// What `blocks` show, or `None` if one is missing.
    fn shown_by(blocks: &[Option<ImuSum>; BLOCKS]) -> Option<Self> {
        let mut forces = [Vector3::zeros(); BLOCKS];
        let mut rates = [Vector3::zeros(); BLOCKS];
        for ((block, force), rate) in blocks.iter().zip(&mut forces).zip(&mut rates) {
            let block = (*block)?;
            *force = *block.specific_force().si();
            *rate = *block.rate().si();
        }
        let (force, force_spread) = mean_and_spread(&forces);
        let (rate, rate_spread) = mean_and_spread(&rates);
        let gravity = Acceleration::new::<standard_gravity>(1.0);
        Some(Self {
            accel_spread: Acceleration::new::<meter_per_second_squared>(force_spread),
            accel_offset: (Acceleration::new::<meter_per_second_squared>(force.norm()) - gravity).abs(),
            gyro_spread: AngularVelocity::new::<radian_per_second>(rate_spread),
            gyro_mean: AngularVelocity::new::<radian_per_second>(rate.norm()),
        })
    }

    /// Whether none of the four is over its limit.
    pub(crate) fn is_within(&self, limits: &Self) -> bool {
        self.accel_spread <= limits.accel_spread
            && self.accel_offset <= limits.accel_offset
            && self.gyro_spread <= limits.gyro_spread
            && self.gyro_mean <= limits.gyro_mean
    }

    /// Checks that these can be limits. The error names the first that can't.
    pub(crate) fn check(&self) -> Result<(), NavError> {
        let named = [
            (self.accel_spread.value, "standstill accelerometer spread"),
            (self.accel_offset.value, "standstill accelerometer offset"),
            (self.gyro_spread.value, "standstill gyroscope spread"),
            (self.gyro_mean.value, "standstill gyroscope mean"),
        ];
        named
            .into_iter()
            .try_for_each(|(limit, what)| check_zero_or_more(limit, what))
    }
}

/// IMU data added up over some time.
///
/// The corrections for coning and sculling are left out. They are for a vehicle that turns, and this is for one that
/// doesn't.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImuSum {
    angle: Vec3<Body, RotationVector>,
    velocity: Vec3<Body, LinearVelocity>,
    pub(crate) duration: Micros,
}

impl ImuSum {
    pub(crate) fn zero() -> Self {
        Self {
            angle: Vec3::zeros(),
            velocity: Vec3::zeros(),
            duration: Micros(0),
        }
    }

    pub(crate) fn add(&mut self, increment: &ImuIncrement) {
        self.angle = self.angle + increment.angle;
        self.velocity = self.velocity + increment.velocity;
        self.duration = Micros(self.duration.0.saturating_add(increment.interval.0));
    }

    /// Adds what was measured after this.
    pub(crate) fn append(&mut self, next: &Self) {
        self.angle = self.angle + next.angle;
        self.velocity = self.velocity + next.velocity;
        self.duration = Micros(self.duration.0.saturating_add(next.duration.0));
    }

    /// The mean specific force. NaN if nothing was added.
    pub(crate) fn specific_force(&self) -> Vec3<Body, LinearAcceleration> {
        self.velocity / self.duration.as_time()
    }

    /// The mean rate of turn. NaN if nothing was added.
    pub(crate) fn rate(&self) -> Vec3<Body, AngularRate> {
        self.angle / self.duration.as_time()
    }
}

/// Finds out whether a vehicle stands still. The [module](self) says how, and what it can't see.
///
/// Its memory is ten blocks, however many samples a second the IMU gives.
#[derive(Clone, Debug)]
pub struct Standstill {
    limits: Movement,
    /// The block that isn't full yet.
    current: ImuSum,
    /// The last full blocks, the newest at the end. `None` for those that are still to come.
    blocks: [Option<ImuSum>; BLOCKS],
    /// What `blocks` show.
    movement: Option<Movement>,
}

impl Standstill {
    /// Nothing is known yet, so the vehicle isn't said to stand.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a limit is not finite or negative, and says which.
    pub fn new(limits: Movement) -> Result<Self, NavError> {
        limits.check()?;
        Ok(Self {
            limits,
            current: ImuSum::zero(),
            blocks: [None; BLOCKS],
            movement: None,
        })
    }

    /// Takes in what the IMU measured next. The increments have to follow on from one another: after a gap,
    /// [start over](Self::start_over).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if the increment holds a NaN or an infinity, and [`NavError::Invalid`] if its
    /// interval is empty. Either way it starts over, because nobody knows what the vehicle did meanwhile.
    pub fn update(&mut self, increment: &ImuIncrement) -> Result<(), NavError> {
        increment.check().inspect_err(|_| self.start_over())?;
        self.current.add(increment);
        if self.current.duration >= BLOCK {
            self.blocks.rotate_left(1);
            self.blocks[BLOCKS - 1] = Some(self.current);
            self.current = ImuSum::zero();
            self.movement = Movement::shown_by(&self.blocks);
        }
        Ok(())
    }

    pub(crate) const fn limits(&self) -> &Movement {
        &self.limits
    }

    /// Takes other limits from now on, also for what it has measured. The caller has checked them.
    pub(crate) const fn set_limits(&mut self, limits: Movement) {
        self.limits = limits;
    }

    /// The newest block, if the last increment was the end of it.
    pub(crate) fn finished_block(&self) -> Option<ImuSum> {
        let [.., newest] = &self.blocks;
        newest.filter(|_| self.current.duration == Micros(0))
    }

    /// Forgets everything, as after a gap in the IMU data.
    pub fn start_over(&mut self) {
        self.current = ImuSum::zero();
        self.blocks = [None; BLOCKS];
        self.movement = None;
    }

    /// Whether the vehicle has stood still for the last 2 s.
    pub fn is_still(&self) -> bool {
        self.movement.is_some_and(|movement| movement.is_within(&self.limits))
    }

    /// What the last 2 s showed, or `None` if there haven't been as many since the start. Compare it with the limits.
    pub const fn movement(&self) -> Option<Movement> {
        self.movement
    }
}

/// The mean of `vectors`, and the standard deviation of one component of them.
fn mean_and_spread(vectors: &[Vector3<f64>; BLOCKS]) -> (Vector3<f64>, f64) {
    let mean = vectors.iter().sum::<Vector3<f64>>() / BLOCKS as f64;
    let squares: f64 = vectors.iter().map(|vector| (vector - mean).norm_squared()).sum();
    (mean, libm::sqrt(squares / SPREAD_NUMBERS))
}

#[cfg(test)]
mod tests {
    use estimate::consistency::chi_squared_quantile;
    use nalgebra::Vector3;
    use uom::si::f64::{Acceleration, AngularVelocity, Length, MagneticFluxDensity};
    use uom::si::{acceleration, angular_velocity, length, magnetic_flux_density};

    use super::{BLOCKS, MOST_OF_ONE, MOST_OF_SPREAD, MOST_OF_THREE, Movement, Standstill, WINDOW};
    use crate::{
        AccelBiasWalk, AccelNoise, BaroBiasWalk, BiasSigmas, GyroBiasWalk, GyroNoise, ImuIncrement, InsNoise,
        MagBiasWalk, Micros, NavError, Vec3, WindWalk,
    };

    const G: f64 = 9.806_65;
    const SECOND: Micros = Micros(1_000_000);

    /// The noise of a cheap IMU on a vehicle that shakes it, with round numbers.
    fn noise() -> InsNoise {
        InsNoise {
            accel: AccelNoise::from_si(1e-2),
            gyro: GyroNoise::from_si(1e-3),
            accel_bias: AccelBiasWalk::from_si(1e-4),
            gyro_bias: GyroBiasWalk::from_si(1e-6),
            baro_bias: BaroBiasWalk::from_si(0.1),
            mag_bias: MagBiasWalk::from_si(0.0),
            wind: WindWalk::LIGHT_TURBULENCE,
            blocks: crate::BlockNoise::DEFAULT,
        }
    }

    fn biases() -> BiasSigmas {
        BiasSigmas {
            accel: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
            gyro: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
            baro: Length::new::<length::meter>(100.0),
            mag: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(1.0),
        }
    }

    fn limits() -> Movement {
        Movement::limits(&noise(), &biases())
    }

    /// What an IMU without errors reads, in SI units.
    #[derive(Clone, Copy)]
    struct Reading {
        force: Vector3<f64>,
        rate: Vector3<f64>,
    }

    /// Level and at rest.
    fn at_rest() -> Reading {
        Reading {
            force: Vector3::new(0.0, 0.0, -G),
            rate: Vector3::zeros(),
        }
    }

    fn pushed(acceleration: f64) -> Reading {
        Reading {
            force: Vector3::new(acceleration, 0.0, -G),
            ..at_rest()
        }
    }

    /// A turn about the vertical, in degrees per second.
    fn turned(rate: f64) -> Reading {
        Reading {
            rate: Vector3::new(0.0, 0.0, rate.to_radians()),
            ..at_rest()
        }
    }

    /// Reads the same for `duration`, once every `interval`, and returns after how long the answer changed.
    fn hold(standstill: &mut Standstill, reading: Reading, duration: Micros, interval: Micros) -> Option<Micros> {
        let before = standstill.is_still();
        let mut changed = None;
        for end in (interval.0..=duration.0).step_by(usize::try_from(interval.0).unwrap()) {
            let seconds = interval.as_seconds();
            let increment = ImuIncrement {
                angle: Vec3::from_si(reading.rate * seconds),
                velocity: Vec3::from_si(reading.force * seconds),
                interval,
            };
            standstill.update(&increment).unwrap();
            if standstill.is_still() != before {
                changed = changed.or(Some(Micros(end)));
            }
        }
        changed
    }

    const STEP: Micros = Micros(10_000);

    /// A vehicle that has been found to stand.
    fn standing() -> Standstill {
        let mut standstill = Standstill::new(limits()).unwrap();
        hold(&mut standstill, at_rest(), Micros(3_000_000), STEP);
        assert!(standstill.is_still());
        standstill
    }

    #[test]
    fn the_limits_are_those_of_the_false_alarm_rate() {
        let blocks = u32::try_from(BLOCKS).unwrap();
        for (limit, numbers) in [(MOST_OF_ONE, 1), (MOST_OF_THREE, 3), (MOST_OF_SPREAD, 3 * (blocks - 1))] {
            let quantile = chi_squared_quantile(1.0 - 1e-6, numbers).unwrap();
            assert!((limit / quantile - 1.0).abs() < 1e-6, "{limit} is not {quantile}");
        }
        // 1e-2 m/s^2 per root hertz are 0.0224 m/s^2 over 0.2 s, and 7.1e-3 over 2 s.
        let limits = limits();
        let expected = Movement {
            accel_spread: Acceleration::new::<acceleration::meter_per_second_squared>(0.037_8),
            accel_offset: Acceleration::new::<acceleration::meter_per_second_squared>(0.190_8),
            gyro_spread: AngularVelocity::new::<angular_velocity::radian_per_second>(3.78e-3),
            gyro_mean: AngularVelocity::new::<angular_velocity::radian_per_second>(6.855e-3),
        };
        for (found, expected) in [
            (limits.accel_spread.value, expected.accel_spread.value),
            (limits.accel_offset.value, expected.accel_offset.value),
            (limits.gyro_spread.value, expected.gyro_spread.value),
            (limits.gyro_mean.value, expected.gyro_mean.value),
        ] {
            assert!((found / expected - 1.0).abs() < 1e-3, "{found} is not {expected}");
        }
    }

    #[test]
    fn it_takes_two_seconds_to_say_that_a_vehicle_stands_at_any_sample_rate() {
        for interval in [1_000, 4_000, 5_000, 10_000, 20_000].map(Micros) {
            let mut standstill = Standstill::new(limits()).unwrap();
            assert_eq!(standstill.movement(), None);
            let still = hold(&mut standstill, at_rest(), Micros(3_000_000), interval);
            assert_eq!(still, Some(WINDOW), "{interval:?}");
        }
    }

    #[test]
    fn a_launch_and_a_fall_show_within_a_block() {
        let fall = Reading {
            force: Vector3::zeros(),
            ..at_rest()
        };
        for reading in [pushed(3.0 * G), pushed(-0.5), fall, turned(5.0)] {
            assert_eq!(hold(&mut standing(), reading, SECOND, STEP), Some(Micros(200_000)));
        }
    }

    /// Each of these is found by one of the four numbers only.
    #[test]
    fn every_number_finds_what_the_others_miss() {
        let steady = |reading| {
            let mut standstill = Standstill::new(limits()).unwrap();
            hold(&mut standstill, reading, Micros(4_000_000), STEP);
            assert!(!standstill.is_still());
            standstill.movement().unwrap()
        };
        let limits = limits();
        // As in a turn in the air.
        let force = steady(pushed(2.0));
        assert!(force.accel_offset > limits.accel_offset);
        assert!(force.accel_spread < limits.accel_spread && force.gyro_mean < limits.gyro_mean);
        let turn = steady(turned(0.5));
        assert!(turn.gyro_mean > limits.gyro_mean);
        assert!(turn.gyro_spread < limits.gyro_spread && turn.accel_offset < limits.accel_offset);

        // A tenth of the window moves the means by a tenth.
        let after_a_block_of = |reading| {
            let mut standstill = standing();
            hold(&mut standstill, reading, Micros(200_000), STEP);
            assert!(!standstill.is_still());
            standstill.movement().unwrap()
        };
        let push = after_a_block_of(pushed(0.5));
        assert!(push.accel_spread > limits.accel_spread && push.accel_offset < limits.accel_offset);
        let jerk = after_a_block_of(turned(2.0));
        assert!(jerk.gyro_spread > limits.gyro_spread && jerk.gyro_mean < limits.gyro_mean);
    }

    #[test]
    fn a_vehicle_that_was_moved_stands_again_two_seconds_after() {
        let mut standstill = standing();
        assert!(hold(&mut standstill, pushed(1.0), SECOND, STEP).is_some());
        assert_eq!(hold(&mut standstill, at_rest(), Micros(3_000_000), STEP), Some(WINDOW));
    }

    /// The documentation of the module says so.
    #[test]
    fn a_slow_turn_about_the_vertical_looks_like_standing() {
        assert_eq!(hold(&mut standing(), turned(0.3), Micros(10_000_000), STEP), None);
    }

    /// A motor at 100 Hz shakes the vehicle with 0.3 g, and samples at 1 kHz show it. It averages out over a block.
    #[test]
    fn a_fast_vibration_does_not_disturb() {
        let mut standstill = Standstill::new(limits()).unwrap();
        for sample in 0..3_000_u32 {
            let phase = f64::from(sample) * 0.628;
            let reading = pushed(0.3 * G * phase.sin());
            hold(&mut standstill, reading, Micros(1_000), Micros(1_000));
        }
        assert!(standstill.is_still(), "{:?}", standstill.movement());
    }

    #[test]
    fn higher_limits_let_a_vehicle_shake() {
        // Back and forth, from one block to the next.
        let shake = |standstill: &mut Standstill| {
            for _ in 0..10 {
                hold(standstill, pushed(0.1), Micros(200_000), STEP);
                hold(standstill, pushed(-0.1), Micros(200_000), STEP);
            }
        };
        let mut default = Standstill::new(limits()).unwrap();
        shake(&mut default);
        assert!(!default.is_still());

        // Its user looks at what it measured, and gives that some room.
        let measured = default.movement().unwrap();
        let mut raised = Standstill::new(Movement {
            accel_spread: measured.accel_spread * 1.5,
            ..limits()
        })
        .unwrap();
        shake(&mut raised);
        assert!(raised.is_still());
    }

    #[test]
    fn it_starts_over_after_a_bad_sample() {
        let good = ImuIncrement {
            angle: Vec3::zeros(),
            velocity: Vec3::from_si(Vector3::new(0.0, 0.0, -0.01 * G)),
            interval: STEP,
        };
        let not_finite = ImuIncrement {
            angle: Vec3::from_si(Vector3::new(f64::NAN, 0.0, 0.0)),
            ..good
        };
        let empty = ImuIncrement {
            interval: Micros(0),
            ..good
        };
        for (bad, error) in [
            (not_finite, NavError::NonFinite { what: "imu" }),
            (empty, NavError::Invalid { what: "imu interval" }),
        ] {
            let mut standstill = standing();
            assert_eq!(standstill.update(&bad), Err(error));
            assert!(!standstill.is_still());
            assert_eq!(hold(&mut standstill, at_rest(), WINDOW, STEP), Some(WINDOW));
        }
        let mut standstill = standing();
        standstill.start_over();
        assert!(!standstill.is_still());
        assert_eq!(standstill.movement(), None);
    }

    #[test]
    fn a_limit_that_is_negative_or_not_finite_is_refused_by_name() {
        let what = "standstill gyroscope mean";
        let with_mean = |gyro_mean| {
            let gyro_mean = AngularVelocity::new::<angular_velocity::radian_per_second>(gyro_mean);
            Standstill::new(Movement { gyro_mean, ..limits() }).map(|_| ())
        };
        assert_eq!(with_mean(f64::NAN), Err(NavError::NonFinite { what }));
        assert_eq!(with_mean(-1.0), Err(NavError::Invalid { what }));
        assert_eq!(with_mean(0.0), Ok(()));
    }
}
