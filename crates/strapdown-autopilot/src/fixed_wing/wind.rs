//! The wind, as an aircraft notices it from the inside.
//!
//! An aircraft moves through the air where its nose points, as fast as its airspeed sensor says. What is left of its
//! motion over the ground is the wind:
//!
//! ```text
//! wind = velocity over the ground - airspeed * direction of the nose
//! ```
//!
//! This is averaged over a minute, since gusts come and go. It is good enough to choose the direction of a landing, and
//! no more than that:
//!
//! - It needs an airspeed sensor.
//! - A heading that is wrong by 2 degrees looks like a wind of 0.9 m/s from the side, at 25 m/s.
//! - It lags. A wind that turns while the aircraft flies counts fully only after some minutes.
//! - It is the wind at the height of the flight. Near the ground there is often less, from another direction.

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::angle;
use strapdown::uom::si::f64::{Angle, Velocity};

use crate::FlightState;

/// For how long the wind is averaged, in s.
///
/// Moderate gusts change it by 2.5 m/s for 8 s or so at a time. Over a minute, 1.3 m/s of that are left.
const AVERAGING_TIME: f64 = 60.0;

/// What an aircraft has noticed of the wind since it took off.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Wind {
    /// How the air moves to the north and to the east, in m/s.
    average: Vector2<f64>,
    /// How long it was averaged over so far, up to [`AVERAGING_TIME`], in s.
    noticed_for: f64,
}

impl Wind {
    /// Takes in what the state and the airspeed in m/s say now. `elapsed` is the time since the last call, in s.
    pub(super) fn notice(&mut self, now: &FlightState, airspeed: f64, elapsed: f64) {
        let (east, north) = libm::sincos(now.attitude.roll_pitch_heading().heading.value);
        let wind = now.velocity.si().xy() - Vector2::new(north, east) * airspeed;
        let noticed_for = (self.noticed_for + elapsed).min(AVERAGING_TIME);
        // The mean of all until a minute has passed, and one that forgets the oldest from then on.
        if noticed_for > 0.0 {
            self.average += (wind - self.average) * (elapsed / noticed_for);
            self.noticed_for = noticed_for;
        }
    }

    /// The course against the wind. `None` if the wind is weaker than `least`, or not known.
    pub(super) fn course_against_it(&self, least: Velocity) -> Option<Angle> {
        let is_strong = self.noticed_for > 0.0 && self.average.norm() >= least.value;
        is_strong.then(|| Angle::new::<angle::radian>(libm::atan2(-self.average.y, -self.average.x)))
    }
}

#[cfg(test)]
mod tests {
    use super::{AVERAGING_TIME, Wind};
    use strapdown::uom::si::f64::{Angle, Length, Velocity};
    use strapdown::uom::si::{angle, velocity};
    use strapdown::{Micros, RollPitchHeading, Rot, Vec3};

    use crate::FlightState;

    fn meters_per_second(number: f64) -> Velocity {
        Velocity::new::<velocity::meter_per_second>(number)
    }

    /// An aircraft that flies with 25 m/s through air that moves to the north and east.
    fn state(heading: f64, [north, east]: [f64; 2]) -> FlightState {
        let heading = Angle::new::<angle::degree>(heading);
        let (sine, cosine) = heading.value.sin_cos();
        FlightState {
            time: Micros(0),
            position: Vec3::zeros(),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(
                25.0 * cosine + north,
                25.0 * sine + east,
                0.0,
            ),
            attitude: Rot::from_roll_pitch_heading(RollPitchHeading {
                heading,
                ..RollPitchHeading::default()
            }),
            rate: Vec3::zeros(),
            height: Length::default(),
            dynamic_pressure: None,
        }
    }

    fn course(wind: &Wind) -> Option<f64> {
        let course = wind.course_against_it(meters_per_second(3.0));
        course.map(|course| course.get::<angle::degree>())
    }

    #[test]
    fn it_lands_against_the_wind_whichever_way_it_has_flown() {
        for heading in [0.0, 70.0, -120.0] {
            let mut wind = Wind::default();
            // To the south-west, so it comes from the north-east.
            wind.notice(&state(heading, [-4.0, -4.0]), 25.0, 0.02);
            assert!((course(&wind).unwrap() - 45.0).abs() < 1e-9);
        }
    }

    #[test]
    fn a_weak_or_unknown_wind_decides_nothing() {
        let mut wind = Wind::default();
        assert_eq!(course(&wind), None);
        wind.notice(&state(0.0, [2.0, -2.0]), 25.0, 0.02);
        assert_eq!(course(&wind), None);
    }

    #[test]
    fn a_gust_counts_little_and_a_lasting_change_counts_in_the_end() {
        let mut wind = Wind::default();
        for _ in 0..60 {
            wind.notice(&state(0.0, [-6.0, 0.0]), 25.0, 1.0);
        }
        wind.notice(&state(0.0, [-6.0, 20.0]), 25.0, 1.0);
        assert!(course(&wind).unwrap().abs() < 4.0);
        for _ in 0..(5.0 * AVERAGING_TIME) as usize {
            wind.notice(&state(0.0, [0.0, 6.0]), 25.0, 1.0);
        }
        assert!((course(&wind).unwrap() + 90.0).abs() < 1.0);
    }

    #[test]
    fn a_step_of_no_time_changes_nothing() {
        let mut wind = Wind::default();
        wind.notice(&state(0.0, [-6.0, 0.0]), 25.0, 0.0);
        assert_eq!(wind, Wind::default());
    }
}
