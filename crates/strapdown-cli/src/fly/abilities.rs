//! What a vehicle can do, for a route to be planned with it.

use std::ops::RangeInclusive;

use strapdown::nalgebra::Vector3;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::velocity;
use strapdown::{LinearVelocity, Ned, Vec3};
use strapdown_autopilot::{ControlFault, Vehicle};

use super::vehicle::{Aerosonde, MissionStyle, SimulatedVehicle, X500};
use crate::config::VehicleKind;

/// How the `vehicle` flies missions.
pub(crate) fn mission_style(vehicle: VehicleKind) -> MissionStyle {
    match vehicle {
        VehicleKind::Multirotor => X500::mission_style(),
        VehicleKind::FixedWing => Aerosonde::mission_style(),
    }
}

/// What a vehicle can do at one speed and one height, whichever way the wind blows.
#[derive(Debug)]
pub(crate) struct Abilities {
    /// The speeds at which it can fly there at all.
    pub(crate) speeds: RangeInclusive<Velocity>,
    /// Over the ground, with the wind from behind.
    pub(crate) fastest_ground_speed: Velocity,
    /// How fast its course can turn.
    pub(crate) course_rate: AngularVelocity,
    /// How fast it can climb as well as descend. It is never below zero.
    pub(crate) climb_rate: Velocity,
}

impl Abilities {
    /// Asks the autopilot of the `vehicle`.
    pub(crate) fn new(
        vehicle: VehicleKind,
        speed: Velocity,
        height: Length,
        wind_speed: Velocity,
    ) -> Result<Self, ControlFault> {
        match vehicle {
            VehicleKind::Multirotor => Self::of::<X500>(speed, height, wind_speed),
            VehicleKind::FixedWing => Self::of::<Aerosonde>(speed, height, wind_speed),
        }
    }

    fn of<V: SimulatedVehicle>(speed: Velocity, height: Length, wind_speed: Velocity) -> Result<Self, ControlFault> {
        let control = V::control()?;
        let north = Angle::default();
        let wind_to_the_north: Vec3<Ned, LinearVelocity> =
            Vec3::from_si(Vector3::x() * wind_speed.get::<velocity::meter_per_second>());
        let with_the_wind = V::steady_flight(&control, north, speed, wind_to_the_north);
        let climb_rates = V::climb_rates(&control, speed, height)?;
        let (descent_rate, climb_rate) = (-*climb_rates.start(), *climb_rates.end());
        Ok(Self {
            speeds: V::speeds(&control, height, wind_speed)?,
            fastest_ground_speed: with_the_wind.velocity.norm(),
            course_rate: control.max_course_rate(speed, height)?,
            climb_rate: climb_rate.min(descent_rate).max(Velocity::default()),
        })
    }
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::length;

    use super::*;

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    fn abilities(vehicle: VehicleKind, speed: f64, height: f64) -> Abilities {
        let height = Length::new::<length::meter>(height);
        Abilities::new(vehicle, meters_per_second(speed), height, meters_per_second(6.25)).unwrap()
    }

    /// An aircraft's speed is that through the air, and a multirotor's is that over the ground.
    #[test]
    fn only_an_aircraft_gets_faster_with_the_wind() {
        let ground_speed = |vehicle, speed| {
            let abilities = abilities(vehicle, speed, 100.0);
            abilities.fastest_ground_speed.get::<velocity::meter_per_second>()
        };
        assert!((ground_speed(VehicleKind::FixedWing, 25.0) - 31.25).abs() < 1e-9);
        assert!((ground_speed(VehicleKind::Multirotor, 10.0) - 10.0).abs() < 1e-9);
    }

    /// So what holds at the highest place of a route holds at all others.
    #[test]
    fn no_vehicle_can_do_more_higher_up() {
        for (vehicle, speeds) in [
            (VehicleKind::Multirotor, [1.0, 5.0, 10.0, 13.0]),
            (VehicleKind::FixedWing, [22.0, 25.0, 28.0, 31.0]),
        ] {
            for speed in speeds {
                for height in (0..30).map(|number| 100.0 * f64::from(number)) {
                    let (low, high) = (
                        abilities(vehicle, speed, height),
                        abilities(vehicle, speed, height + 100.0),
                    );
                    let case = format!("{vehicle:?} at {speed} m/s in {height} m: {low:?}, higher {high:?}");
                    assert!(low.course_rate >= high.course_rate, "{case}");
                    assert!(low.climb_rate >= high.climb_rate, "{case}");
                    assert!(low.speeds.start() <= high.speeds.start(), "{case}");
                    assert!(low.speeds.end() >= high.speeds.end(), "{case}");
                }
            }
        }
    }
}
