//! What can't be trusted of a navigation solution, and since when.

use core::fmt;

use strapdown::{Doubt, Micros, NavHealth, NavQuantity};

/// For how long a doubt has to last before a vehicle acts on it.
///
/// [`NavHealth`] answers for the moment, and [now and then](strapdown::health#a-doubt-has-to-last) it doubts for no
/// reason. Such a doubt is over with the next good fix, which is 1 s later with most receivers.
///
/// A vehicle that was armed also has this long until all that a take-off needs can be trusted. In simulation, an x500
/// got there with its third fix after it was armed, in each of 398 flights. That is 3 s later at the most, so two of
/// its fixes can get lost.
///
/// If one of these is doubted for this long before the vehicle has left the ground, it gives up its take-off. An
/// aircraft that is ready on its launcher does so too.
pub const LASTING_DOUBT: Micros = Micros(5_000_000);

const QUANTITIES: [NavQuantity; 5] = [
    NavQuantity::Position,
    NavQuantity::Height,
    NavQuantity::Velocity,
    NavQuantity::Tilt,
    NavQuantity::Heading,
];

/// A quantity that can't be trusted. It prints as a sentence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Doubted {
    /// Which one.
    pub quantity: NavQuantity,
    /// Why, at the moment.
    pub doubt: Doubt,
    /// Since when it has been doubted without a break, for whatever reason.
    pub since: Micros,
}

impl fmt::Display for Doubted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "the {} {}", self.quantity, self.doubt)
    }
}

/// All that a [`NavHealth`] doubts at one moment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Doubts([Option<Doubted>; QUANTITIES.len()]);

impl Doubts {
    /// Each quantity that is doubted.
    pub fn iter(&self) -> impl Iterator<Item = &Doubted> {
        self.0.iter().flatten()
    }

    /// Whether one of `quantities` is doubted.
    pub fn concern(&self, quantities: &[NavQuantity]) -> bool {
        self.iter().any(|doubted| quantities.contains(&doubted.quantity))
    }

    /// Whether one of `quantities` has been doubted for [`LASTING_DOUBT`] by now.
    pub(crate) fn have_lasted(&self, quantities: &[NavQuantity], now: Micros) -> bool {
        self.lasting(now).any(|doubted| quantities.contains(&doubted.quantity))
    }

    /// The first quantity that has been doubted for [`LASTING_DOUBT`] by now.
    pub(crate) fn first_lasting(&self, now: Micros) -> Option<Doubted> {
        self.lasting(now).next().copied()
    }

    fn lasting(&self, now: Micros) -> impl Iterator<Item = &Doubted> {
        let has_lasted = move |doubted: &&Doubted| now.since(doubted.since).is_some_and(|time| time >= LASTING_DOUBT);
        self.iter().filter(has_lasted)
    }

    /// Asks `health` what it doubts `now`. What was doubted before keeps its time.
    pub(crate) fn update(&mut self, health: &NavHealth, now: Micros) {
        for (doubted, quantity) in self.0.iter_mut().zip(QUANTITIES) {
            let since = doubted.map_or(now, |doubted| doubted.since);
            let doubt = health.check(quantity, now).err();
            *doubted = doubt.map(|doubt| Doubted { quantity, doubt, since });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Doubted, Doubts};
    use std::vec::Vec;
    use strapdown::uom::si::{angle, length, velocity};
    use strapdown::{
        Covariance, Doubt, Geodetic, HealthLimits, Micros, NavHealth, NavQuantity, NavSolution, Rot, Vec3,
    };

    fn solution(time: Micros, position_sigma: f64) -> NavSolution {
        let position = Vec3::earth_fixed::<length::meter>(6_378_137.0, 0.0, 0.0);
        NavSolution {
            time,
            position,
            velocity: Vec3::zeros(),
            attitude: Geodetic::from_ecef(&position).unwrap().ned_to_ecef() * Rot::level_north(),
            accel_bias: Vec3::zeros(),
            gyro_bias: Vec3::zeros(),
            position_covariance: Covariance::from_standard_deviations::<length::meter>([position_sigma; 3]),
            velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([0.1; 3]),
            attitude_covariance: Covariance::from_standard_deviations::<angle::degree>([0.2; 3]),
        }
    }

    #[test]
    fn a_doubt_keeps_its_time_until_it_is_gone() {
        let second = |number: u64| Micros(number.saturating_mul(1_000_000));
        let mut health = NavHealth::new(HealthLimits::default(), &solution(second(1), 9.0)).unwrap();
        let mut doubts = Doubts::default();
        let mut after = |time, position_sigma: Option<f64>| {
            if let Some(sigma) = position_sigma {
                health.add_solution(&solution(time, sigma));
            }
            doubts.update(&health, time);
            doubts
        };
        let position_since = |doubts: Doubts| doubts.iter().next().map(|doubted| doubted.since);

        assert_eq!(position_since(after(second(1), Some(9.0))), Some(second(1)));
        assert_eq!(position_since(after(second(2), Some(9.0))), Some(second(1)));
        // The estimator stops. That is another reason, but the same doubt, and all others are new.
        let stopped = after(second(3), None);
        let doubt = Doubt::Stopped { since: second(2) };
        let expected = |quantity, since| Doubted { quantity, doubt, since };
        assert_eq!(
            stopped.iter().copied().collect::<Vec<_>>(),
            [
                expected(NavQuantity::Position, second(1)),
                expected(NavQuantity::Height, second(1)),
                expected(NavQuantity::Velocity, second(3)),
                expected(NavQuantity::Tilt, second(3)),
                expected(NavQuantity::Heading, second(3)),
            ]
        );
        assert_eq!(after(second(4), Some(0.1)), Doubts::default());
        let again = after(second(5), Some(9.0));
        assert_eq!(position_since(again), Some(second(5)));
        assert!(again.concern(&[NavQuantity::Tilt, NavQuantity::Height]));
        assert!(!again.concern(&[NavQuantity::Tilt, NavQuantity::Heading]));
    }
}
