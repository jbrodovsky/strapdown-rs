//! A level path that is made of legs.

use std::f64::consts::TAU;
use std::sync::Arc;

use serde::Deserialize;
use strapdown::uom::si::f64::{Angle, AngularVelocity, Time};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{NavError, RollPitchHeading, Vec3};
use strapdown_physics::{LocalMotion, RollPitchHeadingRate, Trajectory};

/// What a vehicle that leans into its turns takes for gravity, in m/s^2.
const GRAVITY: f64 = 9.806_65;

/// A turn is integrated in pieces, of which none is longer than this, in radians.
const LONGEST_ARC: f64 = 0.25;
/// So many more pieces than the turn alone needs, because its rate and the speed change, too.
const MORE_PIECES: f64 = 8.0;

/// The nodes and weights of five-point Gauss-Legendre quadrature on [0, 1].
const QUADRATURE: [(f64, f64); 5] = [
    (0.046_910_077_030_668, 0.118_463_442_528_094_54),
    (0.230_765_344_947_158_45, 0.239_314_335_249_683_24),
    (0.5, 0.284_444_444_444_444_45),
    (0.769_234_655_052_841_5, 0.239_314_335_249_683_24),
    (0.953_089_922_969_332, 0.118_463_442_528_094_54),
];

/// A part of a [path](super::Vehicle::Legs). Without a turn and a change of speed, it goes straight on.
///
/// The turn and the change of speed are spread over the leg. They begin and end gently: twice as fast in its middle as on average.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Leg {
    /// How long it takes, in seconds.
    pub for_s: f64,
    /// By how much the vehicle turns, clockwise from above, in degrees. The default is 0.
    #[serde(default)]
    pub turn_deg: f64,
    /// By how much it gets faster, in m/s. It brakes if this is negative. The default is 0.
    #[serde(default)]
    pub faster_m_s: f64,
}

/// The motion along a [path of legs](super::Vehicle::Legs). After the last one it goes straight on.
#[derive(Clone, Debug)]
pub(crate) struct Path {
    /// The legs, and a last one without an end.
    legs: Arc<[Placed]>,
    banks: bool,
}

/// A leg with what comes before it, in SI units.
#[derive(Clone, Copy, Debug)]
struct Placed {
    start: f64,
    position: [f64; 2],
    speed: f64,
    heading: f64,
    duration: f64,
    faster: f64,
    turn: f64,
}

/// A number that a leg changes smoothly, and its first two derivatives.
#[derive(Clone, Copy, Debug)]
struct Changing {
    value: f64,
    rate: f64,
    change_of_rate: f64,
}

impl Changing {
    /// `before`, and then `change` within `duration`, at `seconds` after the beginning of that.
    fn new(before: f64, change: f64, seconds: f64, duration: f64) -> Self {
        let done = seconds / duration;
        let (sin, cos) = (TAU * done).sin_cos();
        Self {
            value: before + change * (done - sin / TAU),
            rate: change / duration * (1.0 - cos),
            change_of_rate: change / duration * TAU / duration * sin,
        }
    }
}

impl Placed {
    fn speed_at(&self, seconds: f64) -> Changing {
        Changing::new(self.speed, self.faster, seconds, self.duration)
    }

    fn heading_at(&self, seconds: f64) -> Changing {
        Changing::new(self.heading, self.turn, seconds, self.duration)
    }

    /// Where it is on the plane, north and east.
    fn position_at(&self, seconds: f64) -> [f64; 2] {
        let [north, east] = self.position;
        let (sin, cos) = self.heading.sin_cos();
        if self.turn == 0.0 {
            let done = seconds / self.duration;
            let of_change = seconds * done / 2.0 - self.duration * (1.0 - (TAU * done).cos()) / (TAU * TAU);
            let distance = self.speed * seconds
                + if self.faster == 0.0 {
                    0.0
                } else {
                    self.faster * of_change
                };
            return [north + distance * cos, east + distance * sin];
        }
        let pieces = MORE_PIECES + (self.turn.abs() / LONGEST_ARC).ceil();
        let piece = seconds / pieces;
        let mut sum = [north, east];
        for index in (0_u32..).map(f64::from).take_while(|index| *index < pieces) {
            for (node, weight) in QUADRATURE {
                let at = (index + node) * piece;
                let (sin, cos) = self.heading_at(at).value.sin_cos();
                let distance = self.speed_at(at).value * weight * piece;
                sum = [sum[0] + distance * cos, sum[1] + distance * sin];
            }
        }
        sum
    }

    /// The leg that begins where this one ends.
    fn followed_by(&self, leg: Leg) -> Self {
        let [north, east] = if self.duration > 0.0 {
            self.position_at(self.duration)
        } else {
            self.position
        };
        Self {
            start: self.start + self.duration,
            position: [north, east],
            speed: self.speed + self.faster,
            heading: self.heading + self.turn,
            duration: leg.for_s,
            faster: leg.faster_m_s,
            turn: leg.turn_deg.to_radians(),
        }
    }
}

impl Path {
    /// The path that starts with `speed_m_s` in the direction of `heading_deg`.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if one of the numbers is a NaN or an infinity, and [`NavError::Invalid`] if there is no leg, a leg
    /// takes no time, or the vehicle would go backwards.
    pub(crate) fn new(speed_m_s: f64, heading_deg: f64, banks: bool, legs: &[Leg]) -> Result<Self, NavError> {
        let of_a_leg = |leg: &Leg| [leg.for_s, leg.turn_deg, leg.faster_m_s];
        let numbers = legs.iter().flat_map(of_a_leg).chain([speed_m_s, heading_deg]);
        if !numbers.into_iter().all(f64::is_finite) {
            return Err(NavError::NonFinite { what: "vehicle.legs" });
        }
        if legs.is_empty() || legs.iter().any(|leg| leg.for_s <= 0.0) {
            return Err(NavError::Invalid {
                what: "vehicle.legs: there must be one, and each `for_s` must be more than 0",
            });
        }
        let mut placed = Placed {
            start: 0.0,
            position: [0.0; 2],
            speed: speed_m_s,
            heading: heading_deg.to_radians(),
            duration: 0.0,
            faster: 0.0,
            turn: 0.0,
        };
        let straight_on = Leg {
            for_s: f64::INFINITY,
            turn_deg: 0.0,
            faster_m_s: 0.0,
        };
        let mut all = Vec::new();
        for leg in legs.iter().copied().chain([straight_on]) {
            placed = placed.followed_by(leg);
            // Rounding may leave a little of a speed that is braked away.
            if placed.speed < -1e-9 {
                return Err(NavError::Invalid {
                    what: "vehicle.legs: it brakes to less than standing still",
                });
            }
            placed.speed = placed.speed.max(0.0);
            all.push(placed);
        }
        Ok(Self {
            legs: all.into(),
            banks,
        })
    }
}

impl Trajectory for Path {
    fn at(&self, time: Time) -> LocalMotion {
        let next = self.legs.partition_point(|leg| leg.start <= time.value);
        // The first leg starts at 0, and nobody asks for what was before that.
        let Some(leg) = self.legs.get(next.saturating_sub(1)) else {
            return LocalMotion {
                position: Vec3::zeros(),
                velocity: Vec3::zeros(),
                acceleration: Vec3::zeros(),
                attitude: RollPitchHeading::default(),
                attitude_rate: RollPitchHeadingRate::default(),
            };
        };
        let seconds = time.value - leg.start;
        let (speed, heading) = (leg.speed_at(seconds), leg.heading_at(seconds));
        let (sin, cos) = heading.value.sin_cos();
        let [north, east] = leg.position_at(seconds);
        let to_the_right = speed.value * heading.rate;
        let (roll, roll_rate) = if self.banks {
            let lean = to_the_right / GRAVITY;
            let from_the_speed = speed.rate * heading.rate;
            let from_the_turn = speed.value * heading.change_of_rate;
            let change = (from_the_speed + from_the_turn) / GRAVITY;
            (lean.atan(), change / (1.0 + lean * lean))
        } else {
            (0.0, 0.0)
        };
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(north, east, 0.0),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(speed.value * cos, speed.value * sin, 0.0),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(
                speed.rate * cos - to_the_right * sin,
                speed.rate * sin + to_the_right * cos,
                0.0,
            ),
            attitude: RollPitchHeading {
                roll: Angle::new::<angle::radian>(roll),
                heading: Angle::new::<angle::radian>(heading.value),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate {
                roll: AngularVelocity::new::<angular_velocity::radian_per_second>(roll_rate),
                heading: AngularVelocity::new::<angular_velocity::radian_per_second>(heading.rate),
                ..RollPitchHeadingRate::default()
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::Time;
    use strapdown::uom::si::time;
    use strapdown_physics::{LocalMotion, Trajectory};

    use super::{Leg, Path};

    const STRAIGHT: Leg = Leg {
        for_s: 10.0,
        turn_deg: 0.0,
        faster_m_s: 0.0,
    };

    fn at(path: &Path, seconds: f64) -> LocalMotion {
        path.at(Time::new::<time::second>(seconds))
    }

    /// Straight on, a turn while it brakes, a stop, and off again.
    fn some_path() -> Path {
        let turn = Leg {
            for_s: 8.0,
            turn_deg: -120.0,
            faster_m_s: -5.0,
        };
        let brake = Leg {
            faster_m_s: -15.0,
            ..STRAIGHT
        };
        let start = Leg {
            faster_m_s: 12.0,
            ..STRAIGHT
        };
        Path::new(20.0, 30.0, true, &[STRAIGHT, turn, brake, STRAIGHT, start]).unwrap()
    }

    #[test]
    fn each_number_is_the_derivative_of_the_one_before() {
        let (path, step) = (some_path(), 1e-4);
        for tenth in 1..600 {
            let seconds = f64::from(tenth) * 0.1 + 0.03;
            let (before, now, after) = (at(&path, seconds - step), at(&path, seconds), at(&path, seconds + step));
            let velocity = (after.position.si() - before.position.si()) / (2.0 * step);
            assert!((velocity - now.velocity.si()).norm() < 1e-6, "{seconds} s");
            let acceleration = (after.velocity.si() - before.velocity.si()) / (2.0 * step);
            assert!((acceleration - now.acceleration.si()).norm() < 1e-6, "{seconds} s");
            let turn = (after.attitude.heading - before.attitude.heading).value / (2.0 * step);
            assert!((turn - now.attitude_rate.heading.value).abs() < 1e-6, "{seconds} s");
            let roll = (after.attitude.roll - before.attitude.roll).value / (2.0 * step);
            assert!((roll - now.attitude_rate.roll.value).abs() < 1e-6, "{seconds} s");
        }
    }

    #[test]
    fn it_does_what_the_legs_say() {
        let path = some_path();
        let turned = at(&path, 18.0);
        assert!((turned.attitude.heading.value.to_degrees() + 90.0).abs() < 1e-9);
        assert!((turned.velocity.si().norm() - 15.0).abs() < 1e-9);
        assert!(at(&path, 14.0).attitude.roll.value < -0.5, "it leans to the left");
        let (stopped, waiting) = (at(&path, 28.0), at(&path, 37.0));
        assert!(stopped.velocity.si().norm() < 1e-9);
        assert!((stopped.position.si() - waiting.position.si()).norm() < 1e-9);
        let end = at(&path, 1000.0);
        assert!((end.velocity.si().norm() - 12.0).abs() < 1e-9 && end.acceleration.si().norm() < 1e-9);
    }

    #[test]
    fn a_full_turn_closes() {
        let turn = Leg {
            turn_deg: 360.0,
            ..STRAIGHT
        };
        let circle = Path::new(10.0, 0.0, false, &[turn, turn]).unwrap();
        let (once, twice) = (at(&circle, 10.0), at(&circle, 20.0));
        // It isn't a circle, because the rate changes, but both rounds are the same.
        assert!((once.position.si() * 2.0 - twice.position.si()).norm() < 1e-9);
        assert!(at(&circle, 5.0).attitude.roll.value.abs() < 1e-12, "it doesn't bank");
    }

    #[test]
    fn what_no_vehicle_can_do_is_refused() {
        let with = |leg| Path::new(5.0, 0.0, false, &[leg]).unwrap_err().to_string();
        let takes_no_time = Leg { for_s: 0.0, ..STRAIGHT };
        assert!(with(takes_no_time).contains("for_s"));
        let backwards = Leg {
            faster_m_s: -6.0,
            ..STRAIGHT
        };
        assert!(with(backwards).contains("standing still"));
        let nowhere = Leg {
            turn_deg: f64::NAN,
            ..STRAIGHT
        };
        assert!(with(nowhere).contains("vehicle.legs"));
        assert!(Path::new(5.0, 0.0, false, &[]).is_err());
    }
}
