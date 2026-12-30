# Comparison

strapdown's EKF was compared with two published filters, [`fusion-nav`](https://crates.io/crates/fusion-nav) and EKF2 of the
[PX4](https://px4.io) autopilot. All ran on the same 22 phone recordings of drives, and on simulated ones. Some fixes
were withheld, and each filter was scored by how far it was from those.

**No filter is the best throughout.**

| | What came out, with the noise tuned for each filter |
|---|---|
| Against `fusion-nav` | about the same errors |
| Against EKF2, on the recordings | strapdown was closer to the withheld fixes. With a fix every 5 s EKF2 stated its own uncertainty better on 16 of 22, which could be chance |
| Against EKF2, 60 s without fixes on simulated drives | EKF2 was better: 25.5 m against 32.9 m |

Before you rely on this:

- On the recordings, the errors are distances from fixes of the same receiver, not from the truth.
- The noise settings that strapdown documents were picked after a prototype had been tried on three of the recordings.
- This is a second run. In the first, strapdown got lost on one recording. It was changed because of that, so the recordings
  had been seen.
- The recordings aren't public yet, so nobody else can repeat this.

[The full results](https://github.com/jbrodovsky/strapdown-rs/blob/main/benchmarks/RESULTS.md) have every number, and how each filter was set up. The program that scores
them is in `benchmarks/`.
