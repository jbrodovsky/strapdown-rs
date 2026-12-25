//! The vehicle, the weather and the start of a scenario, as `strapdown-physics` simulates them.

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::{SVector, UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Frequency, Length, MagneticFluxDensity, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, frequency, length, magnetic_flux_density, time, velocity,
};
use strapdown::{
    Geodetic, LatitudeLongitude, MagneticField, Micros, NavError, Ned, RollPitchHeading, Rot, StartBiases, StartSigmas,
    StartState, Vec3,
};
use strapdown_physics::{
    BodyState, Earth, Environment, FlightDynamics, Ground, GustConditions, Gusts, Multirotor, Seed, Simulator,
    SimulatorConfig, Stationary, Weave, Wind,
};

use super::{Scenario, Vehicle};
use crate::magnetic_field::earth_magnetic_field;

/// The random numbers of the start. `strapdown-physics` uses the streams 0 to 2 and 4 upwards of the same seed.
const START_STREAM: u64 = 3;

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

pub(super) fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

pub(super) fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

/// The time that a key of a scenario states. If it can't be used, the error says `what`.
pub(crate) fn interval(seconds: f64, what: &'static str) -> Result<Micros, NavError> {
    Micros::from_seconds(seconds)
        .filter(|interval| *interval > Micros(0))
        .ok_or(NavError::Invalid { what })
}

impl Scenario {
    /// Where the vehicle starts.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if there is no such place.
    pub fn origin(&self) -> Result<Geodetic, NavError> {
        Geodetic::new(self.below(), meters(self.place.height_m))
    }

    fn below(&self) -> LatitudeLongitude {
        LatitudeLongitude {
            latitude: degrees(self.place.latitude_deg),
            longitude: degrees(self.place.longitude_deg),
        }
    }

    /// The Earth's magnetic field at the start, or zero without a date.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the scenario has a magnetometer but no `date`, and the errors of
    /// [`earth_magnetic_field`].
    pub fn magnetic_field(&self) -> Result<Vec3<Ned, MagneticField>, NavError> {
        match self.place.date {
            Some(date) => earth_magnetic_field(&self.origin()?.to_ecef(), date),
            None if self.sensors.mag.is_some() => Err(NavError::Invalid {
                what: "sensors.mag: the Earth's magnetic field needs a day, so state the `date` in `[place]`",
            }),
            None => Ok(Vec3::zeros()),
        }
    }

    /// The Earth, and the weather of the run with this `seed`, for a vehicle that flies in it.
    ///
    /// # Errors
    ///
    /// Returns a [`NavError`] if the weather or the magnetic field can't be used.
    pub fn environment(&self, seed: Seed) -> Result<Environment, NavError> {
        Ok(Environment {
            earth: Earth::wgs84(),
            wind: self.wind(seed)?,
            magnetic_field: self.magnetic_field()?,
        })
    }

    fn wind(&self, seed: Seed) -> Result<Wind, NavError> {
        let Some(weather) = self.weather else {
            return Ok(Wind::Calm);
        };
        let [north, east, down] = weather.wind_ned_m_s;
        let mean = Vec3::north_east_down::<velocity::meter_per_second>(north, east, down);
        let Some(gusts) = weather.gusts else {
            return Ok(Wind::Steady(mean));
        };
        let conditions = GustConditions {
            mean,
            speed_at_20_feet: meters_per_second(gusts.speed_at_20_feet_m_s),
            height_above_ground: meters(gusts.height_above_ground_m),
            airspeed: meters_per_second(gusts.airspeed_m_s),
        };
        Ok(Wind::Gusts(Gusts::new(conditions, seed)?))
    }

    /// The x500 of the run with this `seed`, for a program that commands it. It stands on the ground with its motors off.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::Invalid`] if the scenario's vehicle isn't an x500, and other errors if a number of the scenario
    /// can't be used.
    pub fn x500(&self, seed: Seed) -> Result<Simulator<Multirotor, 4>, NavError> {
        let Vehicle::X500 { heading_deg } = self.vehicle else {
            return Err(NavError::Invalid {
                what: "vehicle: this program flies an x500, so its `kind` must be that",
            });
        };
        let standing = FlightDynamics::on_ground(
            Multirotor::x500()?,
            self.environment(seed)?,
            Ground::grass(meters(self.place.height_m)),
            self.below(),
            degrees(heading_deg),
            SVector::zeros(),
            Micros(0),
        )?;
        let motors_off = [AngularVelocity::default(); 4];
        let config = SimulatorConfig {
            imu_interval: self.imu_interval()?,
            ..SimulatorConfig::default()
        };
        Simulator::new(standing, self.sensor_suite(seed)?, motors_off, config)
    }

    /// The start that the estimators get in the run with this `seed`, if the vehicle is truly in the state `truth` at
    /// `time`.
    pub(crate) fn start_state(&self, truth: &BodyState, time: Micros, seed: Seed) -> Result<StartState, NavError> {
        let sigmas = self.start_sigmas();
        let mut rng = ChaCha12Rng::seed_from_u64(seed.run);
        rng.set_stream(u64::from(seed.vehicle.0) << 32 | START_STREAM);
        let mut draw = || Vector3::<f64>::from_fn(|_, _| StandardNormal.sample(&mut rng));
        let position = truth.position + Vec3::from_si(draw() * sigmas.position.value);
        let velocity = truth.velocity + Vec3::from_si(draw() * sigmas.velocity.value);
        let deviations = Vector3::new(sigmas.tilt.value, sigmas.tilt.value, sigmas.heading.value);
        let turn = UnitQuaternion::from_scaled_axis(draw().component_mul(&deviations));
        let to_ecef = Geodetic::from_ecef(&truth.position)?.ned_to_ecef();
        Ok(StartState {
            time,
            position,
            velocity,
            attitude: to_ecef * Rot::<Ned, Ned>::from_raw(turn) * to_ecef.inverse() * truth.attitude,
            biases: StartBiases::default(),
            sigmas,
        })
    }

    fn start_sigmas(&self) -> StartSigmas {
        let start = &self.start;
        StartSigmas {
            position: meters(start.position_m),
            velocity: meters_per_second(start.velocity_m_s),
            tilt: degrees(start.tilt_deg),
            heading: degrees(start.heading_deg),
            accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(start.accel_bias_m_s2),
            gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(start.gyro_bias_rad_s),
            baro_bias: meters(start.baro_bias_m),
            mag_bias: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(start.mag_bias_ut),
        }
    }
}

/// The weave with these numbers of a [`Vehicle::Weave`], in the order in which it has them.
pub(crate) fn weave([speed, peak, period, roll_rate, roll_frequency]: [f64; 5]) -> Result<Weave, NavError> {
    Weave::new(
        meters_per_second(speed),
        Acceleration::new::<acceleration::meter_per_second_squared>(peak),
        Time::new::<time::second>(period),
        AngularVelocity::new::<angular_velocity::radian_per_second>(roll_rate),
        Frequency::new::<frequency::hertz>(roll_frequency),
    )
}

/// A vehicle that stands level, with its nose so many degrees from north.
pub(crate) fn still(heading: f64) -> Stationary {
    Stationary {
        attitude: RollPitchHeading {
            heading: degrees(heading),
            ..RollPitchHeading::default()
        },
    }
}
