//! Notices a vehicle that is far below its leg, and stays there.

use strapdown::Micros;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;

/// How far below its leg a vehicle has to be, in metres. In simulated climbs with moderate gusts, an Aerosonde stays
/// within a few metres.
const FAR_BELOW: f64 = 20.0;

/// How much closer it has to come within [`LONGEST`], in metres.
const PROGRESS: f64 = 1.0;

/// For how long it may stay as far below as it is.
const LONGEST: Micros = Micros(10_000_000);

/// Watches how far below its leg a vehicle is.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HeightWatch {
    /// The last time when it made progress, and how far below it was then. `None` while it is close enough.
    progress: Option<(Micros, Length)>,
}

impl HeightWatch {
    /// Whether the vehicle doesn't get back to its leg. It is `below` that by so much now, or follows none.
    pub(crate) fn sees_a_loss(&mut self, now: Micros, below: Option<Length>) -> bool {
        let Some(below) = below.filter(|below| below.get::<length::meter>() > FAR_BELOW) else {
            self.progress = None;
            return false;
        };
        match self.progress {
            Some((since, before)) if (before - below).get::<length::meter>() < PROGRESS => {
                now.since(since).is_some_and(|time| time >= LONGEST)
            }
            _ => {
                self.progress = Some((now, below));
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HeightWatch;
    use crate::testing::meters;
    use strapdown::Micros;

    /// After how many tenths of a second it sees a loss, if the vehicle is so far below its leg after each.
    fn seen_after(below: impl Fn(f64) -> f64) -> Option<u64> {
        let mut watch = HeightWatch::default();
        (0..1_000_u64).find(|tenths| {
            let now = Micros(tenths.saturating_mul(100_000));
            watch.sees_a_loss(now, Some(meters(below(now.as_seconds()))))
        })
    }

    #[test]
    fn a_vehicle_that_stays_low_is_seen_after_10_s() {
        assert_eq!(seen_after(|_| 25.0), Some(100));
        // It gets lower by 1 m/s, and is 20 m too low after 20 s.
        assert_eq!(seen_after(|time| time), Some(301));
    }

    #[test]
    fn one_that_comes_closer_or_is_close_enough_is_not() {
        assert_eq!(seen_after(|_| 19.0), None);
        assert_eq!(seen_after(|time| 100.0 - 0.5 * time), None);
        // It is above its leg.
        assert_eq!(seen_after(|_| -300.0), None);
    }

    #[test]
    fn without_a_leg_it_begins_anew() {
        let mut watch = HeightWatch::default();
        let below = Some(meters(30.0));
        assert!(!watch.sees_a_loss(Micros(0), below));
        assert!(watch.sees_a_loss(Micros(10_000_000), below));
        assert!(!watch.sees_a_loss(Micros(11_000_000), None));
        assert!(!watch.sees_a_loss(Micros(12_000_000), below));
        assert!(!watch.sees_a_loss(Micros(21_900_000), below));
    }
}
