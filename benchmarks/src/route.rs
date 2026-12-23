//! The route of the simulated drives.
//!
//! It is made up, and so is every number here: none is from a recording, a map or a publication. They are what
//! seemed plausible for a car in a city.

use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Time};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, time, velocity};
use strapdown::{RollPitchHeading, Vec3};
use strapdown_physics::{LocalMotion, RollPitchHeadingRate, Trajectory};

/// A smooth change of a number, by half a wave of a cosine.
struct Ramp {
    from: f64,
    length: f64,
    by: f64,
}

impl Ramp {
    /// How much of the change is done at `time`, and how fast it goes on then.
    fn at(&self, time: f64) -> (f64, f64) {
        let done = (time - self.from) / self.length;
        if done <= 0.0 {
            return (0.0, 0.0);
        }
        if done >= 1.0 {
            return (self.by, 0.0);
        }
        let (sin, cos) = (PI * done).sin_cos();
        (self.by * (1.0 - cos) / 2.0, self.by * PI / self.length * sin / 2.0)
    }
}

/// How long the car stands before it sets off, in seconds.
const FIRST_STOP: f64 = 12.0;
/// The time from one start to the next, in seconds. An outage begins every 180 s, and this makes each
/// begin at another place in a block: standing, in a straight or near a turn.
const BLOCK: f64 = 67.0;
/// The changes of the speed in a block, in m/s: up to 13, down to 6 for the turn, up to 10, and to a stop.
const SPEED: [Ramp; 4] = [
    Ramp {
        from: 0.0,
        length: 8.0,
        by: 13.0,
    },
    Ramp {
        from: 18.0,
        length: 5.0,
        by: -7.0,
    },
    Ramp {
        from: 29.0,
        length: 4.0,
        by: 4.0,
    },
    Ramp {
        from: 39.0,
        length: 3.0,
        by: -10.0,
    },
];
/// The turn at the corner of a block, in rad.
const TURN: Ramp = Ramp {
    from: 24.0,
    length: 4.5,
    by: FRAC_PI_2,
};
/// The direction in which it sets off, in rad from north.
const FIRST_COURSE: f64 = 0.7;

/// How the car goes at one time.
struct Going {
    /// In m/s.
    speed: f64,
    /// Along the road, in m/s^2.
    acceleration: f64,
    /// In rad from north towards east.
    course: f64,
    /// In rad/s.
    turning: f64,
}

impl Going {
    /// How it goes `seconds` after the beginning of the drive.
    fn at(seconds: f64) -> Self {
        let since = seconds - FIRST_STOP;
        let block = (since / BLOCK).floor().max(0.0);
        let time = since - block * BLOCK;
        let changes = SPEED.map(|ramp| ramp.at(time));
        let (turned, turning) = TURN.at(time);
        // Right, right, left, left: the turns before this block, and the direction of the one in it.
        let (before, direction) = [(0.0, 1.0), (1.0, 1.0), (2.0, -1.0), (1.0, -1.0)][block as usize % 4];
        Self {
            speed: changes.iter().map(|(speed, _)| speed).sum(),
            acceleration: changes.iter().map(|(_, rate)| rate).sum(),
            course: FIRST_COURSE + before * FRAC_PI_2 + direction * turned,
            turning: direction * turning,
        }
    }

    /// Its velocity towards north and east.
    fn velocity(&self) -> Vector2<f64> {
        let (sin, cos) = self.course.sin_cos();
        Vector2::new(cos, sin) * self.speed
    }
}

/// How far the car goes from one time to another, by Simpson's rule: both must be close.
fn travelled(from: f64, to: f64) -> Vector2<f64> {
    let velocity = |time| Going::at(time).velocity();
    (velocity(from) + velocity(f64::midpoint(from, to)) * 4.0 + velocity(to)) * ((to - from) / 6.0)
}

/// Through a city, block by block: from a stop up to speed, round a corner, on, and to a stop at a light.
/// The corners go right, right, left, left. It is the "city" on which the adapters were tried.
#[derive(Clone, Debug)]
pub struct City {
    /// Where it is every [`City::STEP`] seconds, in metres north and east of the start.
    places: Arc<[Vector2<f64>]>,
}

impl City {
    const STEP: f64 = 0.01;

    /// A drive that lasts `seconds`.
    pub fn new(seconds: u64) -> Self {
        let steps = (seconds as f64 / Self::STEP).round() as u32;
        let mut place = Vector2::zeros();
        let mut places = vec![place];
        for step in 0..steps {
            let from = f64::from(step) * Self::STEP;
            place += travelled(from, from + Self::STEP);
            places.push(place);
        }
        Self { places: places.into() }
    }
}

impl Trajectory for City {
    fn at(&self, time: Time) -> LocalMotion {
        let seconds = time.get::<time::second>();
        let step = ((seconds / Self::STEP) as usize).min(self.places.len() - 1);
        let place = self.places[step] + travelled(step as f64 * Self::STEP, seconds);
        let going = Going::at(seconds);
        let velocity = going.velocity();
        let (sin, cos) = going.course.sin_cos();
        let acceleration =
            Vector2::new(cos, sin) * going.acceleration + Vector2::new(-velocity.y, velocity.x) * going.turning;
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(place.x, place.y, 0.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(velocity.x, velocity.y, 0.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(
                acceleration.x,
                acceleration.y,
                0.0,
            ),
            attitude: RollPitchHeading {
                heading: Angle::new::<angle::radian>(going.course),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate {
                heading: AngularVelocity::new::<angular_velocity::radian_per_second>(going.turning),
                ..RollPitchHeadingRate::default()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where `city` is `seconds` after the start.
    fn at(city: &City, seconds: f64) -> LocalMotion {
        city.at(Time::new::<time::second>(seconds))
    }

    #[test]
    fn the_drive_is_what_its_derivatives_say() {
        const H: f64 = 1e-4;
        let city = City::new(300);
        let step = Time::new::<time::second>(2.0 * H);
        // In a stop, in each change of speed, in a turn each way, at a change of the table, and far on.
        for time in [5.0, 15.3, 31.2, 38.1, 43.7, 52.6, 60.0, 172.57, 239.123, 290.0] {
            let (before, now, after) = (at(&city, time - H), at(&city, time), at(&city, time + H));
            let error = (after.position - before.position) / step - now.velocity;
            assert!(
                error.norm().get::<velocity::meter_per_second>() < 1e-6,
                "velocity at {time} s"
            );
            let error = (after.velocity - before.velocity) / step - now.acceleration;
            assert!(
                error.norm().get::<acceleration::meter_per_second_squared>() < 1e-6,
                "acceleration at {time} s"
            );
            // The car stays level: only its heading turns.
            let turning = (after.attitude.heading - before.attitude.heading).get::<angle::radian>() / (2.0 * H);
            let rate = now.attitude_rate.heading.get::<angular_velocity::radian_per_second>();
            assert!((turning - rate).abs() < 1e-6, "heading rate at {time} s");
        }
    }

    #[test]
    fn the_drive_stops_goes_straight_and_turns_right_twice_then_left_twice() {
        let city = City::new(400);
        let speed = |time| at(&city, time).velocity.norm().get::<velocity::meter_per_second>();
        let heading = |time: f64| at(&city, time).attitude.heading.get::<angle::radian>();
        let course = |time: f64| (heading(time) - FIRST_COURSE) / FRAC_PI_2;
        for block in 0..5 {
            let begins = FIRST_STOP + BLOCK * f64::from(block);
            assert!(
                speed(begins).abs() < 1e-12 && speed(begins + 60.0).abs() < 1e-12,
                "block {block}"
            );
            assert!((speed(begins + 12.0) - 13.0).abs() < 1e-12, "block {block}");
            assert!((speed(begins + 26.0) - 6.0).abs() < 1e-12, "block {block}");
            // It goes where it looks.
            let motion = at(&city, begins + 25.0);
            let velocity = motion.velocity.get::<velocity::meter_per_second>();
            let looks = motion.attitude.heading.get::<angle::radian>();
            let across = velocity.y * looks.cos() - velocity.x * looks.sin();
            assert!(across.abs() < 1e-12, "block {block}");
        }
        let courses = [0.0, 1.0, 2.0, 1.0, 0.0, 1.0];
        for (block, quarter_turns) in (0..).zip(courses) {
            let begins = FIRST_STOP + BLOCK * f64::from(block);
            assert!((course(begins) - quarter_turns).abs() < 1e-12, "block {block}");
            // The one before ends as this one begins.
            assert!((course(begins - 1.0) - quarter_turns).abs() < 1e-12, "block {block}");
        }
    }
}
