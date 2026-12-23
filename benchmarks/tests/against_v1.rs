//! v2's Earth-fixed mechanization against v1's local-level one, given the same IMU increments.

use strapdown::Micros;
use strapdown_benchmarks::v1::largest_difference;

/// The length of each flight.
const DURATION: Micros = Micros(60_000_000);

#[test]
fn v2_and_v1_agree_better_as_the_sample_rate_rises() {
    // 25, 50, 100, 200, 400 and 1,000 Hz.
    let intervals = [40_000, 20_000, 10_000, 5_000, 2_500, 1_000].map(Micros);
    let differences = intervals.map(|interval| largest_difference(interval, DURATION));
    // 0.544 m at 25 Hz when this was written. The band leaves room for another platform's rounding.
    assert!(
        (0.4..0.7).contains(&differences[0]),
        "differences in metres at {intervals:?}: {differences:?}"
    );
    // The value at 1 kHz, the last, is set by the gravity models and is left out of this check.
    assert!(
        differences[..differences.len() - 1]
            .windows(2)
            .all(|pair| pair[1] < pair[0]),
        "differences in metres at {intervals:?}: {differences:?}"
    );
    // What is left at 1 kHz is the difference between the two gravity models, about 5 micro-g at
    // this latitude: it does not shrink with the sample rate.
    let floor = differences[differences.len() - 1];
    assert!(
        (0.08..0.10).contains(&floor),
        "differences in metres at {intervals:?}: {differences:?}"
    );
}
