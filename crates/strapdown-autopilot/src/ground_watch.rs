//! Finds the ground below the vehicle in the readings of a range finder, some of which may be wrong.

use strapdown::Micros;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length;

/// How old a reading of the range finder may be. A vehicle that lands at 1 m/s comes 0.3 m closer to the ground in this
/// time.
const OLDEST: Micros = Micros(300_000);

/// Two readings that put the ground at heights that differ by less than this, in metres, agree. The ground can rise and
/// fall between them, and the vehicle's own height isn't exact.
const AGREE: f64 = 2.0;

/// For how long readings have to agree, before they are believed against those from before, and how many there have to
/// be. A burst of wrong ones is shorter.
const LONG_ENOUGH: Micros = Micros(200_000);
const ENOUGH: u32 = 3;

/// Where the ground is, and where it may be instead.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GroundWatch {
    /// The newest reading that is believed: when it was measured, and how high above the ground the vehicle was.
    believed: Option<(Micros, Length)>,
    /// The height of the ground above the ellipsoid by that reading.
    ground: Option<Length>,
    /// Readings that don't agree with it, but with each other.
    others: Option<Others>,
}

#[derive(Debug, Clone, Copy)]
struct Others {
    ground: Length,
    since: Micros,
    newest: Micros,
    count: u32,
}

impl GroundWatch {
    /// Takes in a reading of the time `measured_at`. By that, the vehicle is `above` the ground, and by its navigation at
    /// this `height` above the ellipsoid.
    ///
    /// **One that is zero or less isn't a distance.** Many range finders say zero if they see nothing.
    pub(crate) fn add(&mut self, measured_at: Micros, above: Length, height: Length) {
        if !(above.is_finite() && above > Length::default()) {
            return;
        }
        let ground = height - above;
        let agrees = |with: Length| (ground - with).abs() < Length::new::<length::meter>(AGREE);
        if !self.ground.is_some_and(agrees) && !self.is_confirmed(measured_at, ground, agrees) {
            return;
        }
        self.believed = Some((measured_at, above));
        self.ground = Some(ground);
        self.others = None;
    }

    /// Counts a reading that doesn't agree with what is believed. This says whether there have been enough like it.
    fn is_confirmed(&mut self, measured_at: Micros, ground: Length, agrees: impl Fn(Length) -> bool) -> bool {
        let follows = |others: &Others| {
            let is_soon = measured_at.since(others.newest).is_some_and(|time| time <= OLDEST);
            is_soon && agrees(others.ground)
        };
        let before = self.others.filter(follows);
        let others = Others {
            ground,
            since: before.map_or(measured_at, |others| others.since),
            newest: measured_at,
            count: before.map_or(1, |others| others.count.saturating_add(1)),
        };
        self.others = Some(others);
        let lasted = measured_at.since(others.since).unwrap_or_default();
        others.count >= ENOUGH && lasted >= LONG_ENOUGH
    }

    /// How high the vehicle is above the ground, if a reading that is believed is new enough.
    pub(crate) fn above(&self, now: Micros) -> Option<Length> {
        let (measured_at, above) = self.believed?;
        let is_new = now.since(measured_at).is_some_and(|age| age <= OLDEST);
        is_new.then_some(above)
    }
}

#[cfg(test)]
mod tests {
    use super::GroundWatch;
    use crate::testing::meters;
    use std::vec::Vec;
    use strapdown::Micros;

    /// A vehicle 100 m above the ellipsoid that hears so many readings, one every 20 ms, and what it makes of each.
    fn hear(watch: &mut GroundWatch, begin: u64, readings: &[f64]) -> Vec<Option<f64>> {
        let heard = readings.iter().zip(begin..).map(|(reading, step)| {
            let time = Micros(step.saturating_mul(20_000));
            watch.add(time, meters(*reading), meters(100.0));
            watch.above(time).map(|above| above.value)
        });
        heard.collect()
    }

    /// A watch that has seen the ground 30 m below.
    fn at_30_m() -> GroundWatch {
        let mut watch = GroundWatch::default();
        let heard = hear(&mut watch, 0, &[30.0; 12]);
        // It has to see it for 0.2 s.
        assert_eq!(heard[9], None);
        assert_eq!(heard[10], Some(30.0));
        watch
    }

    #[test]
    fn a_burst_of_wrong_readings_changes_nothing() {
        for wrong in [0.0, -1.0, 0.1, 5.0, 60.0, f64::NAN, f64::INFINITY] {
            let mut watch = at_30_m();
            assert_eq!(hear(&mut watch, 12, &[wrong; 9]), [Some(30.0); 9], "{wrong}");
            assert_eq!(hear(&mut watch, 21, &[30.5]), [Some(30.5)], "{wrong}");
        }
    }

    #[test]
    fn wrong_readings_among_good_ones_never_count() {
        let mut watch = at_30_m();
        let heard = hear(
            &mut watch,
            12,
            &[[5.0, 30.0], [5.0, 30.0], [5.0, 30.0]].concat().repeat(20),
        );
        assert!(heard.iter().all(|above| *above == Some(30.0)), "{heard:?}");
    }

    /// As at the edge of a hill.
    #[test]
    fn ground_that_stays_closer_is_believed_after_a_while() {
        let mut watch = at_30_m();
        let heard = hear(&mut watch, 12, &[10.0; 12]);
        assert_eq!((heard[9], heard[10]), (Some(30.0), Some(10.0)));
    }

    /// A sensor that says zero because it sees nothing.
    #[test]
    fn without_a_distance_the_last_one_gets_old() {
        let mut watch = at_30_m();
        let heard = hear(&mut watch, 12, &[0.0; 20]);
        assert_eq!((heard[14], heard[15]), (Some(30.0), None));
        assert_eq!(hear(&mut watch, 32, &[29.0]), [Some(29.0)]);
    }
}
