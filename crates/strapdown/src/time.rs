//! Time, counted in microseconds from the start of a run.

use core::time::Duration;

use uom::si::f64::Time;
use uom::si::time;

/// A time, in whole microseconds from the start of the run.
///
/// Time is always passed in: nothing in this library reads a clock.
///
/// # Examples
///
/// ```
/// use strapdown::Micros;
///
/// let start = Micros(1_000_000);
/// let now = Micros::from_seconds(1.5).unwrap();
/// assert_eq!(now.since(start), Some(Micros(500_000)));
/// assert_eq!(start.since(now), None);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Micros(
    /// Microseconds since the start of the run.
    pub u64,
);

impl Micros {
    /// This time in seconds.
    pub const fn as_seconds(self) -> f64 {
        self.0 as f64 / 1e6
    }

    /// This time as a `uom` quantity, for the maths.
    ///
    /// Its value has the bits of [`as_seconds`](Self::as_seconds). Convert only with this:
    /// `Time::new::<time::microsecond>` often differs in the last bit.
    pub fn as_time(self) -> Time {
        Time::new::<time::second>(self.as_seconds())
    }

    /// The time elapsed from `earlier` to `self`, or `None` if `earlier` is in fact later.
    pub fn since(self, earlier: Self) -> Option<Self> {
        self.0.checked_sub(earlier.0).map(Self)
    }

    /// The time `seconds` after the start of the run, to the nearest microsecond.
    ///
    /// Returns `None` if `seconds` is negative, not finite or too large to count in microseconds.
    pub fn from_seconds(seconds: f64) -> Option<Self> {
        let nanos = Duration::try_from_secs_f64(seconds).ok()?.as_nanos();
        u64::try_from(nanos.checked_add(500)? / 1_000).ok().map(Self)
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};

    use super::Micros;

    #[test]
    fn time_never_runs_backwards_silently() {
        assert_eq!(Micros(5).since(Micros(2)), Some(Micros(3)));
        assert_eq!(Micros(2).since(Micros(5)), None);
        assert_eq!(Micros::from_seconds(-1.0), None);
        assert_eq!(Micros::from_seconds(f64::NAN), None);
    }

    #[test]
    fn seconds_round_to_the_nearest_microsecond() {
        assert_eq!(Micros::from_seconds(0.0), Some(Micros(0)));
        assert_eq!(Micros::from_seconds(1.5), Some(Micros(1_500_000)));
        assert_eq!(Micros::from_seconds(2.4e-6), Some(Micros(2)));
        assert_eq!(Micros::from_seconds(2.6e-6), Some(Micros(3)));
        assert_eq!(Micros(1_500_000).as_seconds().to_bits(), 1.5_f64.to_bits());
        assert_eq!(
            Micros::from_seconds(Micros(1_000_003).as_seconds()),
            Some(Micros(1_000_003))
        );
    }

    #[test]
    fn a_time_with_a_unit_has_the_bits_of_its_seconds() {
        let mut random = ChaCha12Rng::seed_from_u64(1);
        for _ in 0..10_000 {
            let micros = Micros(random.next_u64() % 1_000_000_000_000);
            assert_eq!(
                micros.as_time().value.to_bits(),
                micros.as_seconds().to_bits(),
                "{micros:?}"
            );
        }
    }

    #[test]
    fn unrepresentable_times_are_refused() {
        assert_eq!(Micros::from_seconds(f64::INFINITY), None);
        assert_eq!(Micros::from_seconds(1e14), None);
        assert_eq!(Micros::from_seconds(f64::MAX), None);
    }

    #[test]
    fn later_times_order_after_earlier_ones() {
        assert!(Micros(1) < Micros(2));
        assert_eq!(Micros(7).since(Micros(7)), Some(Micros(0)));
    }
}
