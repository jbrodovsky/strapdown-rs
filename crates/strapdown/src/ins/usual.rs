//! How much a vehicle usually accelerates, learned while something shows its velocity.
//! [`Ins`](super::Ins#levelling-without-fixes) says what for.

use nalgebra::Vector3;
use uom::si::acceleration::meter_per_second_squared;
use uom::si::f64::Acceleration;

/// Over how many seconds the acceleration is added up. A vehicle that gathers speed does so for several, so the errors of
/// one second are like those of the next, and add up to more than independent ones would.
const WINDOW: u32 = 10;
/// After how many seconds a window counts for a third of a new one.
const MEMORY: f64 = 300.0;
/// What is left of the weight of all earlier windows at each new one.
const KEPT: f64 = 1.0 - WINDOW as f64 / MEMORY;

/// Learns by how much the mean acceleration of a second is off zero.
#[derive(Clone, Copy, Debug)]
pub(super) struct UsualAcceleration {
    /// What is assumed before anything is learned, and the least that is ever assumed, in m/s^2.
    least: f64,
    /// The weighted sum over the windows of the variance that each shows, in (m/s^2)^2.
    variances: f64,
    /// The sum of the weights.
    weight: f64,
    /// The sum of the mean accelerations in the window that isn't over yet, in m/s^2.
    sum: Vector3<f64>,
    /// How many seconds are in it.
    seconds: u32,
}

impl UsualAcceleration {
    /// What is assumed at first counts as much as one window.
    pub(super) fn new(least: Acceleration) -> Self {
        let least = least.value;
        Self {
            least,
            variances: least * least,
            weight: 1.0,
            sum: Vector3::zeros(),
            seconds: 0,
        }
    }

    /// Takes in the mean acceleration of a second, in m/s^2 and along the ground, on axes that don't turn.
    ///
    /// The variance of a window is that of independent errors, one per second, which would add up to as much.
    pub(super) fn add(&mut self, along_ground: Vector3<f64>) {
        self.sum += along_ground;
        self.seconds = self.seconds.saturating_add(1);
        if self.seconds < WINDOW {
            return;
        }
        let per_axis = self.sum.norm_squared() / f64::from(2 * WINDOW);
        self.variances = self.variances * KEPT + per_axis;
        self.weight = self.weight * KEPT + 1.0;
        self.start_over();
    }

    /// Begins a new window, because the seconds after this don't follow on those before.
    pub(super) fn start_over(&mut self) {
        self.sum = Vector3::zeros();
        self.seconds = 0;
    }

    /// The standard deviation along each axis.
    pub(super) fn sigma(&self) -> Acceleration {
        let learned = libm::sqrt(self.variances / self.weight);
        Acceleration::new::<meter_per_second_squared>(learned.max(self.least))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usual() -> UsualAcceleration {
        UsualAcceleration::new(Acceleration::new::<meter_per_second_squared>(0.3))
    }

    #[test]
    fn it_begins_with_what_it_is_told() {
        assert!((usual().sigma().value - 0.3).abs() < 1e-12);
    }

    #[test]
    fn a_vehicle_that_hardly_accelerates_leaves_it_at_that() {
        let mut usual = usual();
        (0..600).for_each(|_| usual.add(Vector3::zeros()));
        assert!((usual.sigma().value - 0.3).abs() < 1e-12);
    }

    /// Both accelerate by 0.5 m/s^2 in every second: one turns about each second, and the other after ten.
    #[test]
    fn what_lasts_counts_for_more_than_what_changes() {
        let learned = |lasts: u32| {
            let mut usual = usual();
            for second in 0..3000 {
                let sign = if (second / lasts).is_multiple_of(2) { 1.0 } else { -1.0 };
                usual.add(Vector3::x() * 0.5 * sign);
            }
            usual.sigma().value
        };
        assert!((learned(1) - 0.3).abs() < 1e-12);
        // Over ten seconds, it adds up to 5 m/s along one of two axes.
        let expected = 5.0 / 20.0_f64.sqrt();
        assert!((learned(10) - expected).abs() < 1e-3, "{}", learned(10));
    }

    #[test]
    fn it_forgets() {
        let mut usual = usual();
        (0..300).for_each(|_| usual.add(Vector3::x()));
        let at_first = usual.sigma().value;
        (0..3000).for_each(|_| usual.add(Vector3::zeros()));
        assert!(at_first > 1.5 && usual.sigma().value < 0.31, "{at_first}");
    }

    #[test]
    fn seconds_that_do_not_follow_on_each_other_make_no_window() {
        let mut usual = usual();
        for _ in 0..100 {
            (0..9).for_each(|_| usual.add(Vector3::x()));
            usual.start_over();
        }
        assert!((usual.sigma().value - 0.3).abs() < 1e-12);
    }
}
