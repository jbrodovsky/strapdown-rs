//! What the filter gets for a gap in the IMU data: samples made up from the two around it.

use libm::{fmax, fmin, hypot, sqrt};
use nalgebra::RealField;

use crate::{
    AccelNoise, AngularRate, Body, Ecef, GyroNoise, ImuIncrement, InsNoise, LinearAcceleration, Micros, NavState, Vec3,
    gravity,
};

/// For how many seconds before and after it a sample says something about how the vehicle turns.
///
/// In simulated flights of an x500 and an Aerosonde, with gaps of 4 ms to 1 s, 0.2 s made the filter as wrong as it
/// said. 0.25 and 0.3 s were no better.
const REACH: f64 = 0.2;

/// A gap longer than this many filter intervals gets longer samples, so that a gap with a wrong stamp costs no more
/// time than others.
const MOST_SAMPLES: u64 = 100;

/// A gap, with what is known of the motion on both sides of it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Gap {
    start: Micros,
    end: Micros,
    before: Reading,
    after: Reading,
    gyro_bias: Vec3<Body, AngularRate>,
}

/// What an IMU sample says about the motion.
#[derive(Clone, Copy, Debug)]
struct Reading {
    /// Without the gyroscope's bias.
    turn_rate: Vec3<Body, AngularRate>,
    specific_force: Vec3<Body, LinearAcceleration>,
    /// Over the ground, so without gravity. The attitude counts as the one at the gap's start on both sides.
    acceleration: Vec3<Ecef, LinearAcceleration>,
}

impl Reading {
    fn new<T: RealField + Copy, const E: usize, const N: usize>(
        sample: &ImuIncrement,
        state: &NavState<T, E, N>,
    ) -> Self {
        let interval = sample.interval.as_time();
        let specific_force = sample.velocity / interval;
        Self {
            turn_rate: sample.angle / interval - state.gyro_bias(),
            specific_force,
            acceleration: state.attitude * specific_force + gravity(&state.position),
        }
    }
}

impl Gap {
    /// The gap from `start` to `end`, between the samples `before` and `after` it. `state` is the one at its start.
    pub(super) fn new<T: RealField + Copy, const E: usize, const N: usize>(
        [start, end]: [Micros; 2],
        [before, after]: [&ImuIncrement; 2],
        state: &NavState<T, E, N>,
    ) -> Self {
        Self {
            start,
            end,
            before: Reading::new(before, state),
            after: Reading::new(after, state),
            gyro_bias: state.gyro_bias(),
        }
    }

    /// Samples that fill the gap, each with the time of its end. They are as long as `usual_interval`, but for the
    /// last one.
    pub(super) fn samples(self, usual_interval: Micros) -> impl Iterator<Item = (Micros, ImuIncrement)> {
        let interval = usual_interval.0.max(self.length().0 / MOST_SAMPLES);
        let mut start = self.start;
        core::iter::from_fn(move || {
            let end = Micros(start.0.saturating_add(interval)).min(self.end);
            let sample = self.sample(start, end)?;
            start = end;
            Some((end, sample))
        })
    }

    /// The sample from `start` to `end`, or `None` if it would be empty.
    ///
    /// The turn rate goes in a straight line from the one before the gap to the one after it. In a long gap, both fade
    /// to zero within their [`REACH`]: nobody goes on turning for long. The specific force always goes in a straight
    /// line, because it holds the vehicle up all the time.
    fn sample(&self, start: Micros, end: Micros) -> Option<ImuIncrement> {
        let interval = end.since(start).filter(|interval| *interval > Micros(0))?;
        let length = self.length().as_seconds();
        let since_start = start.since(self.start)?.as_seconds() + interval.as_seconds() / 2.0;
        let until_end = length - since_start;

        let reach = fmin(length, REACH);
        let weight = |distance: f64| fmax(1.0 - distance / reach, 0.0);
        let turn_rate = self.before.turn_rate * weight(since_start) + self.after.turn_rate * weight(until_end);
        let specific_force =
            self.before.specific_force * (until_end / length) + self.after.specific_force * (since_start / length);
        Some(ImuIncrement {
            angle: (turn_rate + self.gyro_bias) * interval.as_time(),
            velocity: specific_force * interval.as_time(),
            interval,
        })
    }

    /// The noise of these samples, if the sensors have the noise `sensors`.
    ///
    /// The faster the vehicle turned and accelerated before or after the gap, the more wrong they are. In a gap shorter
    /// than [`REACH`], they are less so: how far a curve gets from a straight line between two of its points grows with
    /// the square of their distance.
    ///
    /// An error that lasts for [`REACH`] adds up to as much as a white noise of its size times the root of `REACH`. The
    /// noise is the same all through the gap. So it makes no difference if a measurement splits the gap.
    pub(super) fn noise(&self, sensors: &InsNoise) -> InsNoise {
        let share = fmin(self.length().as_seconds() / REACH, 1.0);
        let density = |before: f64, after: f64| {
            let along_each_axis = fmax(before, after) / sqrt(3.0);
            share * share * along_each_axis * sqrt(REACH)
        };
        let Self { before, after, .. } = self;
        let turning = density(before.turn_rate.si().norm(), after.turn_rate.si().norm());
        let accelerating = density(before.acceleration.si().norm(), after.acceleration.si().norm());
        InsNoise {
            accel: AccelNoise::from_si(hypot(sensors.accel.si(), accelerating)),
            gyro: GyroNoise::from_si(hypot(sensors.gyro.si(), turning)),
            ..*sensors
        }
    }

    fn length(&self) -> Micros {
        self.end.since(self.start).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::Vector3;

    use super::Gap;
    use crate::ins::tests::{config, moving, start};
    use crate::{ImuIncrement, Micros, NavState15, Vec3};

    const USUAL: Micros = Micros(10_000);

    /// A gap that lasts for `length`, between a sample that turns about the x axis and one that turns about the y axis.
    /// Both have the same force upwards, and the one after the gap also has one forwards.
    fn gap(length: u64) -> Gap {
        let sample = |turn: [f64; 3], force: [f64; 3]| ImuIncrement {
            angle: Vec3::from_si(Vector3::from(turn) * USUAL.as_seconds()),
            velocity: Vec3::from_si(Vector3::from(force) * USUAL.as_seconds()),
            interval: USUAL,
        };
        let before = sample([2.0, 0.0, 0.0], [0.0, 0.0, -9.8]);
        let after = sample([0.0, 1.0, 0.0], [4.0, 0.0, -9.8]);
        Gap::new(
            [Micros(500), Micros(length.saturating_add(500))],
            [&before, &after],
            &state(),
        )
    }

    fn state() -> NavState15<f64> {
        start().mean()
    }

    /// The turn rate and the specific force in the middle of each sample.
    fn rates(gap: Gap) -> Vec<(Vector3<f64>, Vector3<f64>)> {
        let rate = |(_, sample): (Micros, ImuIncrement)| {
            let seconds = sample.interval.as_seconds();
            (sample.angle.si() / seconds, sample.velocity.si() / seconds)
        };
        gap.samples(USUAL).map(rate).collect()
    }

    #[test]
    fn the_samples_fill_the_gap() {
        let (ends, intervals): (Vec<_>, Vec<_>) = gap(34_000)
            .samples(USUAL)
            .map(|(end, sample)| (end.0, sample.interval.0))
            .unzip();
        assert_eq!(ends, [10_500, 20_500, 30_500, 34_500]);
        assert_eq!(intervals, [10_000, 10_000, 10_000, 4_000]);
    }

    /// Someone may have sent a wrong stamp.
    #[test]
    fn a_gap_of_a_century_has_few_samples() {
        let samples: Vec<_> = gap(3_155_760_000_000_000).samples(USUAL).collect();
        assert_eq!(samples.len(), 100);
        assert_eq!(samples[99].0, Micros(3_155_760_000_000_500));
    }

    #[test]
    fn a_short_gap_goes_from_one_motion_to_the_other_in_a_straight_line() {
        let rates = rates(gap(100_000));
        for (index, (turn_rate, force)) in rates.iter().enumerate() {
            let share = (index as f64 + 0.5) / 10.0;
            let expected = Vector3::new(2.0 * (1.0 - share), share, 0.0);
            assert!((turn_rate - expected).amax() < 1e-12, "{index}: {turn_rate}");
            assert!(
                (force - Vector3::new(4.0 * share, 0.0, -9.8)).amax() < 1e-12,
                "{index}: {force}"
            );
        }
    }

    #[test]
    fn in_a_long_gap_the_vehicle_stops_turning_but_is_held_up() {
        let rates = rates(gap(1_000_000));
        // 0.1 s after the start, 0.1 s before the end, and between them.
        let turning = [9, 10].map(|index| rates[index].0.x);
        assert!(turning[0] > 1.0 && turning[1] < 1.0, "{turning:?}");
        let turning = [89, 90].map(|index| rates[index].0.y);
        assert!(turning[0] < 0.5 && turning[1] > 0.5, "{turning:?}");
        assert!(rates[20..80].iter().all(|(turn_rate, _)| turn_rate.amax() < 1e-12));
        assert!(rates.iter().all(|(_, force)| (force.z + 9.8).abs() < 1e-12));
    }

    #[test]
    fn a_bias_of_the_gyroscope_is_no_turning() {
        let bias = Vec3::from_si(Vector3::new(0.01, -0.02, 0.03));
        let state = state().with_biases(Vec3::zeros(), bias);
        let still = ImuIncrement {
            angle: bias * USUAL.as_time(),
            velocity: Vec3::zeros(),
            interval: USUAL,
        };
        let gap = Gap::new([Micros(0), Micros(1_000_000)], [&still, &still], &state);
        let rates = rates(gap);
        assert!(
            rates
                .iter()
                .all(|(turn_rate, _)| (turn_rate - bias.si()).amax() < 1e-12)
        );
        assert!((gap.noise(&config().noise).gyro.si() - config().noise.gyro.si()).abs() < 1e-12);
    }

    /// The noise beyond that of the sensors, of the turn rate and of the acceleration.
    fn doubt(gap: &Gap) -> [f64; 2] {
        let (sensors, noise) = (config().noise, gap.noise(&config().noise));
        let beyond = |noise: f64, sensor: f64| (noise * noise - sensor * sensor).sqrt();
        [
            beyond(noise.gyro.si(), sensors.gyro.si()),
            beyond(noise.accel.si(), sensors.accel.si()),
        ]
    }

    #[test]
    fn the_doubt_grows_with_the_square_of_the_length_up_to_a_limit() {
        let at_the_limit = doubt(&gap(200_000));
        for (length, share) in [(20_000, 0.01), (100_000, 0.25), (1_000_000, 1.0)] {
            for (doubt, limit) in doubt(&gap(length)).into_iter().zip(at_the_limit) {
                assert!((doubt / limit - share).abs() < 1e-9, "{length}: {doubt} of {limit}");
            }
        }
        // 2 rad/s, shared out among three axes, for 0.2 s.
        assert!((at_the_limit[0] - 2.0 * (0.2_f64 / 3.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn the_faster_side_of_the_gap_decides_on_the_doubt() {
        let ends = [Micros(0), Micros(100_000)];
        let (slow, fast) = (moving(0), moving(4));
        let [one, other] = [[&slow, &fast], [&fast, &slow]].map(|samples| doubt(&Gap::new(ends, samples, &state())));
        assert_eq!(one, other);
        let of_the_slow = doubt(&Gap::new(ends, [&slow, &slow], &state()));
        assert!(of_the_slow[0] < one[0], "{of_the_slow:?} and {one:?}");
    }
}
