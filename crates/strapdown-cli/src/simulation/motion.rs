//! A vehicle whose motion is prescribed, with every sensor of a scenario on board.

use strapdown::uom::si::f64::{Length, Time};
use strapdown::{
    AngularRate, Body, Geodetic, LinearAcceleration, MagneticField, Micros, NavError, Ned, Plant, SensorEvent,
    SensorSource, Vec3, standard_atmosphere,
};
use strapdown_physics::{
    AirRelative, BodyState, LocalMotion, PrescribedMotion, SensorSuite, SimulatedPlant, Stationary, Trajectory, Truth,
    Weave,
};

use crate::scenario::LegsPath;

/// The biases of an accelerometer and a gyroscope.
pub(super) type ImuBiases = (Vec3<Body, LinearAcceleration>, Vec3<Body, AngularRate>);

/// A vehicle on a [`PrescribedMotion`], in still air. There is nothing to command. Its sensors measure when its IMU does.
#[derive(Clone, Debug)]
pub(super) struct Carried<M: Trajectory> {
    motion: PrescribedMotion<M>,
    sensors: SensorSuite,
    magnetic_field: Vec3<Ned, MagneticField>,
    ground: Length,
    imu_interval: Micros,
    time: Micros,
}

impl<M: Trajectory> Carried<M> {
    /// The vehicle at the start of its motion. The ground is at the height of the start.
    pub(super) fn new(
        motion: PrescribedMotion<M>,
        sensors: SensorSuite,
        magnetic_field: Vec3<Ned, MagneticField>,
        imu_interval: Micros,
    ) -> Result<Self, NavError> {
        let start = motion.truth(Micros(0)).position;
        let mut vehicle = Self {
            motion,
            sensors,
            magnetic_field,
            ground: Geodetic::from_ecef(&start)?.height(),
            imu_interval,
            time: Micros(0),
        };
        vehicle.sensors.sample(Micros(0), &vehicle.truth()?, None)?;
        Ok(vehicle)
    }

    fn truth(&self) -> Result<Truth, NavError> {
        let state = self.true_state();
        let height = Geodetic::from_ecef(&state.position)?.height();
        Ok(Truth {
            state,
            is_local: false,
            air: AirRelative {
                velocity: state.attitude.inverse() * state.velocity,
                air: standard_atmosphere(height)?,
            },
            magnetic_field: self.magnetic_field,
            height_above_ground: height - self.ground,
        })
    }
}

impl<M: Trajectory> SensorSource for Carried<M> {
    type Error = NavError;

    fn next(&mut self) -> Result<Option<SensorEvent>, NavError> {
        Ok(self.sensors.next())
    }
}

impl<M: Trajectory> SimulatedPlant for Carried<M> {
    fn time(&self) -> Micros {
        self.time
    }

    fn true_state(&self) -> BodyState {
        let truth = self.motion.truth(self.time);
        BodyState {
            position: truth.position,
            velocity: truth.velocity,
            attitude: truth.attitude,
            rate: self.motion.angular_rate(self.time),
        }
    }

    fn true_imu_biases(&self) -> Option<ImuBiases> {
        Some(self.sensors.imu_biases())
    }
}

impl<M: Trajectory> Plant for Carried<M> {
    type Actuators = ();

    fn command(&mut self, _actuators: &()) -> Result<(), NavError> {
        Ok(())
    }

    /// Moves on by whole intervals of the IMU, up to the last one that ends by `until`.
    fn advance(&mut self, until: Micros) -> Result<(), NavError> {
        while let Some(end) = self.time.0.checked_add(self.imu_interval.0).map(Micros)
            && end <= until
        {
            let increment = self.motion.increment(self.time, end);
            self.time = end;
            self.sensors.sample(end, &self.truth()?, Some(increment))?;
        }
        Ok(())
    }
}

/// A motion that a scenario can prescribe.
#[derive(Clone, Debug)]
pub(super) enum Motion {
    Still(Stationary),
    Weave(Weave),
    Legs(LegsPath),
}

impl Trajectory for Motion {
    fn at(&self, time: Time) -> LocalMotion {
        match self {
            Self::Still(still) => still.at(time),
            Self::Weave(weave) => weave.at(time),
            Self::Legs(path) => path.at(time),
        }
    }
}
