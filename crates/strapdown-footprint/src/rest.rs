//! A vehicle that stands still, and what its sensors measure: the input of the navigation that is measured.
//!
//! The simulator of `strapdown-physics` would do this better, but it would also be in the binary whose size is measured.
//! What a filter costs depends on which measurements come, and hardly on what they say.

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Pressure, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, pressure, velocity};
use strapdown::{
    BaroSample, Body, Covariance, Ecef, FixVelocity, Geodetic, GnssFix, ImuId, ImuIncrement, LatitudeLongitude,
    MagSample, MagneticField, Micros, NavError, Ned, Rot, SensorEvent, SensorSample, SpareImuSample, StartBiases,
    StartSigmas, StartState, Vec3, earth_rate, gravity, standard_atmosphere,
};

/// The time from one IMU sample to the next: that of a loop at 250 Hz.
pub(crate) const STEP: Micros = Micros(4_000);
/// How many steps are measured: 5 s.
pub(crate) const STEPS: u32 = 1_250;
/// A GNSS fix comes with every this many steps: at 5 Hz.
const GNSS_EVERY: u32 = 50;
/// A pressure comes with every this many steps: at 25 Hz.
const BARO_EVERY: u32 = 10;
/// A magnetic field comes with every this many steps: at 10 Hz.
const MAG_EVERY: u32 = 25;

/// The standard deviations of a fix along north, east and down, in m and in m/s.
const FIX_SIGMAS: ([f64; 3], [f64; 3]) = ([1.5, 1.5, 3.0], [0.1, 0.1, 0.2]);

/// Numbers that look random, between -1 and 1, and are the same in every run.
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(self.0) / f64::from(u32::MAX) * 2.0 - 1.0
    }

    fn three(&mut self, sizes: [f64; 3]) -> [f64; 3] {
        sizes.map(|size| size * self.next())
    }
}

/// The vehicle at rest, and the number of the step that comes next.
pub(crate) struct Rest {
    place: Geodetic,
    attitude: Rot<Body, Ecef>,
    noise: Noise,
    step: u32,
}

/// What the sensors measured in one step.
pub(crate) struct Measured {
    /// The samples of up to three IMUs, then a fix, a pressure and a magnetic field.
    pub(crate) events: [Option<SensorEvent>; 6],
    /// Whether a GNSS fix is among them.
    pub(crate) has_fix: bool,
}

impl Rest {
    /// 1 km above 45 degrees north and 10 degrees east, level, with the nose to the north.
    pub(crate) fn new() -> Result<Self, NavError> {
        let below = LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        };
        let place = Geodetic::new(below, Length::new::<length::meter>(1_000.0))?;
        Ok(Self {
            place,
            attitude: place.ned_to_ecef() * Rot::level_north(),
            noise: Noise(1),
            step: 0,
        })
    }

    /// A start that is a little beside the truth.
    pub(crate) fn start(&self) -> StartState {
        let beside = Vec3::<Ned, _>::north_east_down::<length::meter>(1.0, -1.0, 1.0);
        StartState {
            time: Micros(0),
            position: self.place.to_ecef() + self.place.ned_to_ecef() * beside,
            velocity: Vec3::zeros(),
            attitude: self.attitude,
            biases: StartBiases::default(),
            sigmas: StartSigmas {
                position: Length::new::<length::meter>(2.0),
                velocity: Velocity::new::<velocity::meter_per_second>(0.2),
                tilt: Angle::new::<angle::degree>(1.0),
                heading: Angle::new::<angle::degree>(2.0),
                accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.03),
                gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(1e-3),
                baro_bias: Length::new::<length::meter>(10.0),
                mag_bias: microteslas(1.0),
            },
        }
    }

    /// What the sensors of a vehicle with `imus` IMUs measure in the next step.
    pub(crate) fn next(&mut self, imus: u8) -> Result<Measured, NavError> {
        self.step = self.step.saturating_add(1);
        let time = Micros(u64::from(self.step).saturating_mul(STEP.0));
        let event = |sample| SensorEvent {
            measured_at: time,
            available_at: time,
            sample,
        };
        let mut events = [None; 6];
        for (number, slot) in (0..imus).zip(&mut events) {
            let increment = self.increment();
            *slot = Some(event(match number {
                0 => SensorSample::Imu(increment),
                imu => SensorSample::SpareImu(SpareImuSample {
                    imu: ImuId(imu),
                    increment,
                }),
            }));
        }
        let has_fix = self.step.is_multiple_of(GNSS_EVERY);
        let [.., fix, baro, mag] = &mut events;
        *fix = has_fix.then(|| event(SensorSample::Gnss(self.fix())));
        if self.step.is_multiple_of(BARO_EVERY) {
            *baro = Some(event(SensorSample::Baro(self.pressure()?)));
        }
        *mag = self
            .step
            .is_multiple_of(MAG_EVERY)
            .then(|| event(SensorSample::Mag(self.field())));
        Ok(Measured { events, has_fix })
    }

    /// The floor holds the vehicle against gravity, and the Earth turns it.
    fn increment(&mut self) -> ImuIncrement {
        let seconds = STEP.as_seconds();
        let to_body = self.attitude.inverse();
        let force = to_body * -gravity(&self.place.to_ecef());
        let rate = to_body * earth_rate();
        let velocity = Vec3::<Body, _>::forward_right_down::<velocity::meter_per_second>;
        let angle = Vec3::<Body, _>::forward_right_down::<angle::radian>;
        let [forward, right, down] = self.noise.three([2e-3; 3]);
        let [roll, pitch, turn] = self.noise.three([2e-5; 3]);
        ImuIncrement {
            angle: Vec3::from_si(rate.si() * seconds) + angle(roll, pitch, turn),
            velocity: Vec3::from_si(force.si() * seconds) + velocity(forward, right, down),
            interval: STEP,
        }
    }

    fn fix(&mut self) -> GnssFix {
        let axes = self.place.ned_to_ecef();
        let [north, east, down] = self.noise.three(FIX_SIGMAS.0);
        let beside = Vec3::<Ned, _>::north_east_down::<length::meter>(north, east, down);
        let [north, east, down] = self.noise.three(FIX_SIGMAS.1);
        let moving = Vec3::<Ned, _>::north_east_down::<velocity::meter_per_second>(north, east, down);
        GnssFix {
            position: self.place.to_ecef() + axes * beside,
            position_covariance: Covariance::from_standard_deviations::<length::meter>(FIX_SIGMAS.0),
            has_height: true,
            velocity: FixVelocity::Full {
                velocity: axes * moving,
                covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>(FIX_SIGMAS.1),
            },
        }
    }

    fn pressure(&mut self) -> Result<BaroSample, NavError> {
        let pascals = Pressure::new::<pressure::pascal>;
        Ok(BaroSample {
            pressure: standard_atmosphere(self.place.height())?.pressure + pascals(2.0 * self.noise.next()),
            sigma: pascals(2.0),
        })
    }

    fn field(&mut self) -> MagSample {
        let [forward, right, down] = self.noise.three([0.5; 3]);
        let noise = Vec3::<Body, _>::forward_right_down::<magnetic_flux_density::microtesla>(forward, right, down);
        // Level with the nose to the north, the body's axes are north, east and down.
        MagSample {
            field: Vec3::from_si(*magnetic_field().si()) + noise,
            sigma: microteslas(0.5),
        }
    }
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

/// The magnetic field of the place, which the navigation is told.
pub(crate) fn magnetic_field() -> Vec3<Ned, MagneticField> {
    Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0)
}
