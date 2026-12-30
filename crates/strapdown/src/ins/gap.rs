//! What the filter gets for a gap in the IMU data: samples made up from the two around it.

use libm::{fmax, fmin, hypot, sqrt};
use nalgebra::RealField;

use crate::{
    AccelNoise, AngularRate, Body, Ecef, GyroNoise, ImuIncrement, InsNoise, LinearAcceleration, Micros, NavState, Vec3,
    gravity,
};

/// For how many seconds before and after it a sample says something about how the vehicle moves.
///
/// It is fitted to simulated flights of an x500 and an Aerosonde, with gaps of 4 ms to 1 s. With 0.5 s, the filter was
/// too sure after 40 ms in which a turn began. With 0.35 s, it was so careful after a gap in a hard turn that it
/// rejected more good fixes, and an x500 that flew on it got farther off its way.
const REACH: f64 = 0.4;

/// A gap longer than this many filter intervals gets longer samples, so that a long gap costs little time, also if only
/// its stamp is wrong. In the same flights, 100 samples made no difference.
const MOST_SAMPLES: u64 = 10;

/// A gap that no sample has come after yet.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OpenGap {
    pub(crate) start: Micros,
    pub(crate) end: Micros,
    /// The sample before it, if there was one.
    pub(crate) before: Option<ImuIncrement>,
}

/// A gap, with what is known of the motion on both sides of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gap {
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
    interval: Micros,
}

impl Reading {
    fn new<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        sample: &ImuIncrement,
        state: &NavState<T, E, N, B>,
        gravity: Vec3<Ecef, LinearAcceleration>,
    ) -> Self {
        let interval = sample.interval.as_time();
        let specific_force = sample.velocity / interval;
        Self {
            turn_rate: sample.angle / interval - state.gyro_bias(),
            specific_force,
            acceleration: state.attitude * specific_force + gravity,
            interval: sample.interval,
        }
    }
}

impl Gap {
    /// The gap `open`, now that the sample `after` it is there. If none came before it, that one stands for it too.
    /// `state` is the one from which the filter goes on.
    pub(crate) fn new<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        open: &OpenGap,
        after: &ImuIncrement,
        state: &NavState<T, E, N, B>,
    ) -> Self {
        Self::with_gravity(open, after, state, gravity(&state.position))
    }

    /// The same where gravity is this.
    pub(crate) fn with_gravity<T: RealField + Copy, const E: usize, const N: usize, const B: u32>(
        open: &OpenGap,
        after: &ImuIncrement,
        state: &NavState<T, E, N, B>,
        gravity: Vec3<Ecef, LinearAcceleration>,
    ) -> Self {
        Self {
            start: open.start,
            end: open.end,
            before: Reading::new(open.before.as_ref().unwrap_or(after), state, gravity),
            after: Reading::new(after, state, gravity),
            gyro_bias: state.gyro_bias(),
        }
    }

    /// Samples that fill the gap from the time `start` on, each with the time of its end. They are as long as
    /// `usual_interval`, but for the last one, and longer if there would be more than [`MOST_SAMPLES`].
    pub(crate) fn samples(
        self,
        mut start: Micros,
        usual_interval: Micros,
    ) -> impl Iterator<Item = (Micros, ImuIncrement)> {
        let interval = usual_interval.0.max(self.length().0.div_ceil(MOST_SAMPLES));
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
    /// The faster the vehicle turned and accelerated before or after the gap, the more wrong they are. The error also
    /// grows in proportion to the length of the gap, until that is [`REACH`], because the motion has more time to change.
    /// An error that lasts for `REACH` adds up to as much as a white noise of its size times the root of `REACH`.
    ///
    /// This allows for a turn that begins or ends inside the gap too. If the motion jumps at a moment of which nothing is
    /// known, the straight line is wrong by the jump times the length over the root of 12. For a jump from or to rest, the
    /// noise adds up to about as much over all axes together. A turn that reverses inside the gap jumps by twice as much,
    /// and the noise doesn't allow for that.
    ///
    /// The noise is the same all through the gap. So it makes no difference if a measurement splits the gap.
    pub(crate) fn noise(&self, sensors: &InsNoise) -> InsNoise {
        let length = self.length().as_seconds();
        let reach = fmin(length, REACH);
        let unknown = |before: f64, after: f64| {
            let along_each_axis = fmax(before, after) / sqrt(3.0);
            reach / REACH * along_each_axis * sqrt(REACH)
        };
        let Self { before, after, .. } = self;
        let turning = unknown(before.turn_rate.si().norm(), after.turn_rate.si().norm());
        let accelerating = unknown(before.acceleration.si().norm(), after.acceleration.si().norm());
        InsNoise {
            accel: AccelNoise::from_si(hypot(sensors.accel.si() * self.repeated_noise(length), accelerating)),
            gyro: GyroNoise::from_si(hypot(sensors.gyro.si() * self.repeated_noise(reach), turning)),
            ..*sensors
        }
    }

    /// How many times the noise density of the sensors the made-up samples need, because they repeat the errors of the
    /// samples beside the gap. The two together do so for `seconds`.
    ///
    /// A sample over an interval `i` with the noise density `d` is wrong by an angle or a velocity with the variance
    /// `d² i`. If its error goes on for `h` more, it grows by the factor `1 + h/i`, and so its variance by
    /// `d² (2h + h²/i)`. That is what the filter doesn't know from the sample itself.
    fn repeated_noise(&self, seconds: f64) -> f64 {
        let longer = seconds / 2.0;
        let variance = |interval: Micros| 2.0 * longer + longer * longer / interval.as_seconds();
        sqrt((variance(self.before.interval) + variance(self.after.interval)) / self.length().as_seconds())
    }

    fn length(&self) -> Micros {
        self.end.since(self.start).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use nalgebra::Vector3;

    use super::{Gap, OpenGap};
    use crate::ins::tests::{config, moving, rest, start};
    use crate::{AccelNoise, GyroNoise, ImuIncrement, InsNoise, Micros, NavState15, Vec3};

    const START: Micros = Micros(500);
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
        gap_between([before, after], length)
    }

    fn gap_between([before, after]: [ImuIncrement; 2], length: u64) -> Gap {
        let open = OpenGap {
            start: START,
            end: Micros(START.0.saturating_add(length)),
            before: Some(before),
        };
        Gap::new(&open, &after, &state())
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
        gap.samples(START, USUAL).map(rate).collect()
    }

    #[test]
    fn the_samples_fill_the_gap() {
        let (ends, intervals): (Vec<_>, Vec<_>) = gap(34_000)
            .samples(START, USUAL)
            .map(|(end, sample)| (end.0, sample.interval.0))
            .unzip();
        assert_eq!(ends, [10_500, 20_500, 30_500, 34_500]);
        assert_eq!(intervals, [10_000, 10_000, 10_000, 4_000]);
    }

    /// Someone may have sent a wrong stamp.
    #[test]
    fn a_gap_of_a_century_has_few_samples() {
        let samples: Vec<_> = gap(3_155_760_000_000_000).samples(START, USUAL).collect();
        assert_eq!(samples.len(), 10);
        assert_eq!(samples[9].0, Micros(3_155_760_000_000_500));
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
        for (index, (turn_rate, force)) in rates(gap(1_000_000)).iter().enumerate() {
            let since_start = (index as f64 + 0.5) / 10.0;
            let fading = |distance: f64| (1.0 - distance / 0.4).max(0.0);
            let expected = Vector3::new(2.0 * fading(since_start), fading(1.0 - since_start), 0.0);
            assert!((turn_rate - expected).amax() < 1e-12, "{index}: {turn_rate}");
            assert!((force.z + 9.8).abs() < 1e-12, "{index}: {force}");
        }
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
        let open = OpenGap {
            start: START,
            end: Micros(1_000_000),
            before: Some(still),
        };
        let gap = Gap::new(&open, &still, &state);
        let rates = rates(gap);
        assert!(
            rates
                .iter()
                .all(|(turn_rate, _)| (turn_rate - bias.si()).amax() < 1e-12)
        );
        assert!(doubt(&gap)[0] < 1e-12);
    }

    /// Sensors with this noise density, in SI units, of both kinds.
    fn sensors(density: f64) -> InsNoise {
        InsNoise {
            accel: AccelNoise::from_si(density),
            gyro: GyroNoise::from_si(density),
            ..config().noise
        }
    }

    /// The noise between sensors without any, of the turn rate and of the acceleration.
    fn doubt(gap: &Gap) -> [f64; 2] {
        let noise = gap.noise(&sensors(0.0));
        [noise.gyro.si(), noise.accel.si()]
    }

    #[test]
    fn the_doubt_grows_with_the_length_up_to_a_limit() {
        let at_the_limit = doubt(&gap(400_000));
        for (length, share) in [(20_000, 0.05), (100_000, 0.25), (1_000_000, 1.0)] {
            for (doubt, limit) in doubt(&gap(length)).into_iter().zip(at_the_limit) {
                assert!((doubt / limit - share).abs() < 1e-9, "{length}: {doubt} of {limit}");
            }
        }
        // 2 rad/s, shared out among three axes, for 0.4 s.
        assert!((at_the_limit[0] - 2.0 * (0.4_f64 / 3.0).sqrt()).abs() < 1e-12);
    }

    /// The made-up samples repeat the errors of the two around the gap. Here each of these is wrong by itself, and the
    /// noise must be what the filter doesn't count without the gap.
    #[test]
    fn the_errors_of_the_samples_beside_the_gap_go_on_inside_it() {
        // The intervals of the two samples and the length of the gap. In the first case, one sample is lost.
        for (intervals, length) in [
            ([10_000, 10_000], 10_000),
            ([1_000, 1_000], 60_000),
            ([4_000, 10_000], 100_000),
            ([4_000, 4_000], 1_000_000),
        ] {
            let mut missing = [0.0; 2];
            for wrong in [0, 1] {
                let sample = |side: usize| {
                    let interval = Micros(intervals[side]);
                    let error = if side == wrong { interval.as_seconds() } else { 0.0 };
                    ImuIncrement {
                        angle: Vec3::from_si(Vector3::x() * error),
                        velocity: Vec3::from_si(Vector3::x() * error),
                        interval,
                    }
                };
                let repeated = gap_between([sample(0), sample(1)], length).samples(START, USUAL);
                let sums = repeated.fold([0.0; 2], |[angle, velocity], (_, sample)| {
                    [angle + sample.angle.si().x, velocity + sample.velocity.si().x]
                });
                // An error of one per second for the interval, with a variance of one per second.
                let interval = Micros(intervals[wrong]).as_seconds();
                for (missing, sum) in missing.iter_mut().zip(sums) {
                    *missing += (interval + sum).powi(2) / interval - interval;
                }
            }
            let gap = gap_between([rest(Micros(intervals[0])), rest(Micros(intervals[1]))], length);
            let (with, without) = (gap.noise(&sensors(1.0)), gap.noise(&sensors(0.0)));
            let counted = [
                with.gyro.si().powi(2) - without.gyro.si().powi(2),
                with.accel.si().powi(2) - without.accel.si().powi(2),
            ];
            for (counted, missing) in counted.into_iter().zip(missing) {
                let counted = counted * Micros(length).as_seconds();
                assert!(
                    (counted / missing - 1.0).abs() < 1e-6,
                    "{length}: {counted} of {missing}"
                );
            }
        }
    }

    #[test]
    fn the_faster_side_of_the_gap_decides_on_the_doubt() {
        let (slow, fast) = (moving(0), moving(4));
        let [one, other, of_the_slow] =
            [[slow, fast], [fast, slow], [slow, slow]].map(|samples| doubt(&gap_between(samples, 100_000)));
        assert_eq!(one, other);
        assert!(of_the_slow[0] < one[0], "{of_the_slow:?} and {one:?}");
    }
}
