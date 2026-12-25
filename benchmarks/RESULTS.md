# strapdown against other published filters

strapdown is a toolkit for inertial navigation in Rust. Here its extended Kalman filter (EKF) is
compared with two published filters: [`fusion-nav`](https://crates.io/crates/fusion-nav) 0.1.0, and
EKF2 of the [PX4](https://px4.io) autopilot, from the [`ekf2`](https://crates.io/crates/ekf2) crate
0.2.0. All ran on the same 22 phone recordings of drives, from the same start as far as each can be
told it, and were scored at the same withheld GNSS fixes.

Fixes were withheld in two ways: all but one every 5 s, or all for 60 s after each 120 s with them
("outages" below). Each filter ran with the noise settings that its authors document, and with
settings tuned on five other recordings. EKF2 ran both finding its own heading (`EKF2`) and told
that of the start (`EKF2+heading`). The better one counts.

## What came out

No filter is the best throughout. On the recordings, with tuned noise, strapdown and fusion-nav have
about the same errors, and strapdown has lower ones than EKF2 on most. On simulated drives, where
the truth is known, tuned EKF2 is better than strapdown in outages: 25.5 against 33.0 m, with
strapdown lower on only 5 of 20 drives. fusion-nav is at 43.3 m there, with strapdown lower on 16 of
20. With documented noise strapdown has the lowest errors in outages, on the recordings (12.3 m)
and, by a lead that could be chance, on the simulated drives (26.1 m).

The rule: to beat another, a filter needs lower errors on more than half of the recordings, and a
NIS closer to 1 on more than half. strapdown also needs a lead over EKF2 of 0.2 m, or of 2 m in
outages, because a known error in the copy of PX4 used here can make EKF2 worse by about that much.
The NIS compares how far the fixes that a filter was given are from where the filter expected them
with how far off it says it may be. Above 1 it is too sure of itself, below 1 not sure enough.

Of two equally good filters, one leads on 17 or more of 22 recordings, 16 of 21 or 15 of 19 in fewer
than 1 of 20 cases. A smaller count could be chance. But the table has 12 counts, and one of them
can get that far by chance.

With tuned noise (an error is the median over the recordings of each one's median):

- **fusion-nav, a fix every 5 s:** neither beat the other. fusion-nav has the lower errors, 0.55
  against 0.58 m, on 12 of 22 recordings, no more than chance. strapdown has the better NIS, on all
  21 that have one.
- **EKF2, a fix every 5 s:** neither beat the other. EKF2 has the better NIS, on 16 of the 21
  recordings that have one, more than chance. strapdown has the lower errors, 0.58 against 1.02 m,
  on 21 of 22.
- **fusion-nav, outages:** strapdown beat it, but not by its errors: 14.5 against 14.7 m, lower on
  12 of 22, no more than chance. The NIS decides, better on 20, and [the tuning](#the-tuning) didn't
  look at that. Hardly any of the fixes it is about come right after an outage, so it says little
  about the outages.
- **EKF2, outages:** strapdown beat it, but only just. Its errors are 14.5 against 16.7 m, lower on
  18 of 22, and its NIS is better on 16, which could be chance. Neither beat the other without
  2025-06-14_21-17-02, on which
  [one schedule didn't work as meant](#the-recording-on-which-one-schedule-gave-no-fix), or without
  the three recordings on which a prototype of strapdown had been scored before. The errors are then
  14.1 against 15.7 m, lower on 17 of 21 and on 15 of 19. That is still more than chance, but the
  lead of 1.6 m is less than the rule asks for. No other verdict changes.

With documented noise the NIS isn't judged, so there is no verdict:

- **A fix every 5 s:** strapdown is at 1.26 m, fusion-nav at 1.30 m and EKF2 at 1.38 m. strapdown is
  lower on 14 and 13 of 22, and both could be chance. Its lead over EKF2 is under 0.2 m, so that is
  a tie.
- **Outages:** strapdown has the lowest errors, 12.3 m against 17.6 m for fusion-nav (lower on 21 of
  22) and 20.7 m for EKF2 (20 of 22). But its documented noise was picked from two sets after a
  prototype had run with both on three of these recordings. Without them it is lower on 18 and 17 of
  19. On one other recording it [got lost](#where-strapdown-is-weak). The tuning cost it here:
  tuned, it is at 14.5 m.

## What the errors are

They are distances from withheld fixes of the same receiver, not from the truth, so a filter that
follows the receiver's own errors looks good. On the simulated drives, with tuned noise and a fix
every 5 s, next to nothing is left of any lead: from the truth, all three are
[within 0.05 m of each other](#what-the-schedules-measure).

## Who can repeat this

Only the author so far, because the recordings are not public yet. Anyone can
[run the program](#running-it-yourself) on other logs, with documented noise only.

## The tables

<!-- tables: begin. The program writes what is between this and the end. -->

### Against each rival

An error on a recording is the horizontal distance from a fix that the filter was not given. That fix is from the same receiver as those that it was given, so this is not the distance from the truth. The simulated drives below show how much that can matter.

The two columns in metres are medians over the recordings of the median error on each. A count of "6 to 3 of 10", for example, would say that strapdown did better on 6 recordings of 10, the rival on 3, and neither on 1. One of them has the better errors if its median error is lower on more than half of all recordings. It has the better NIS, the normalised innovation squared per degree of freedom, if that is closer to 1 on more than half, by its ratio to 1. It beat the other if it has both. A filter that failed on a recording did worse there.

EKF2 ran in two ways. The one with the lower median over the recordings stands for it in each row. For strapdown to have better errors than EKF2, more than half of the recordings are not enough: its median over the recordings must also be lower than EKF2's by at least 0.2 m (a fix every 5 s) or 2 m (120 s with fixes, 60 s without). Otherwise it is a tie. EKF2 needs no such lead. The reason is a known error in the radius of the Earth in the copy of PX4 that was used, which PX4 has since corrected. At 25 m/s due north or south it makes EKF2 worse by about that much. So it can explain a small lead of strapdown, but never one of EKF2. This rule was fixed before any recording to score was opened for this comparison, and it can only cost strapdown a win.

The NIS is judged for the tuned noise only, because without tuning it says more about the accuracies that a phone states than about a filter.

Two filters that are equally good still differ in these counts. For one of them to do better on so many recordings by chance in less than 5 % of cases (a two-sided sign test), it takes 17 of 22 (a fix every 5 s) and 17 of 22 (120 s with fixes, 60 s without). The verdict does not ask for that many. The 5 % holds for one count. This table has 12, and among so many one can reach it by chance.

The table after this one leaves out 3 of the recordings, on which a prototype of strapdown had been scored before.

| Schedule | Noise | Rival | strapdown, m | Rival, m | Lower median error | Better errors | NIS closer to 1 | Better NIS | Verdict |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| a fix every 5 s | documented | fusion-nav | 1.26 | 1.30 | 14 to 8 of 22 | strapdown | – | – | not judged |
| a fix every 5 s | documented | EKF2 | 1.26 | 1.38 | 13 to 9 of 22 | tie | – | – | not judged |
| a fix every 5 s | tuned | fusion-nav | 0.58 | 0.55 | 10 to 12 of 22 | rival | 21 to 0 of 22 | strapdown | neither beat the other |
| a fix every 5 s | tuned | EKF2 | 0.58 | 1.02 | 21 to 1 of 22 | strapdown | 5 to 16 of 22 | rival | neither beat the other |
| 120 s with fixes, 60 s without | documented | fusion-nav | 12.3 | 17.6 | 21 to 1 of 22 | strapdown | – | – | not judged |
| 120 s with fixes, 60 s without | documented | EKF2 | 12.3 | 20.7 | 20 to 2 of 22 | strapdown | – | – | not judged |
| 120 s with fixes, 60 s without | tuned | fusion-nav | 14.5 | 14.7 | 12 to 10 of 22 | strapdown | 20 to 2 of 22 | strapdown | strapdown beat it |
| 120 s with fixes, 60 s without | tuned | EKF2 | 14.5 | 16.7 | 18 to 4 of 22 | strapdown | 16 to 6 of 22 | strapdown | strapdown beat it |

#### Without the recordings on which a prototype was scored

Before the recordings were split, a prototype of this version of strapdown was scored at withheld fixes on 3 of these recordings: 2023-08-04_21-47-58, 2025-07-04_17-24-46 and 2025-11-16_16-08-14. Its errors were seen, and the noise that became strapdown's default after that is the documented noise of these tables, and the tuned noise was searched around it. That can favour strapdown on them. So here is every row once more, without these recordings. The medians, the better EKF2 and the lead over it are worked out afresh. To be rare by chance, a count has to be 15 of 19 (a fix every 5 s) and 15 of 19 (120 s with fixes, 60 s without) here. "The recordings" below says what the prototype was.

This differs from the table above:

- EKF2, 120 s with fixes, 60 s without, tuned noise: "Better errors" is "tie" here and "strapdown" above; "Verdict" is "neither beat the other" here and "strapdown beat it" above

| Schedule | Noise | Rival | strapdown, m | Rival, m | Lower median error | Better errors | NIS closer to 1 | Better NIS | Verdict |
| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| a fix every 5 s | documented | fusion-nav | 1.26 | 1.29 | 11 to 8 of 19 | strapdown | – | – | not judged |
| a fix every 5 s | documented | EKF2+heading | 1.26 | 1.36 | 10 to 9 of 19 | tie | – | – | not judged |
| a fix every 5 s | tuned | fusion-nav | 0.52 | 0.52 | 9 to 10 of 19 | rival | 18 to 0 of 19 | strapdown | neither beat the other |
| a fix every 5 s | tuned | EKF2 | 0.52 | 0.94 | 18 to 1 of 19 | strapdown | 4 to 14 of 19 | rival | neither beat the other |
| 120 s with fixes, 60 s without | documented | fusion-nav | 12.9 | 16.8 | 18 to 1 of 19 | strapdown | – | – | not judged |
| 120 s with fixes, 60 s without | documented | EKF2 | 12.9 | 20.2 | 17 to 2 of 19 | strapdown | – | – | not judged |
| 120 s with fixes, 60 s without | tuned | fusion-nav | 14.1 | 14.6 | 11 to 8 of 19 | strapdown | 17 to 2 of 19 | strapdown | strapdown beat it |
| 120 s with fixes, 60 s without | tuned | EKF2 | 14.1 | 15.7 | 15 to 4 of 19 | tie | 13 to 6 of 19 | strapdown | neither beat the other |

### Over all recordings

"Largest of all" is the largest error at any withheld fix of any recording. Every other number is the median over the recordings of that number on each, so those in a row can come from different recordings. One outage in which a filter gets lost can decide the root mean square (RMS) of a recording: read it beside the median and the largest errors. NIS/DOF is the normalised innovation squared per degree of freedom, and should be 1. "Not valid" is the share of its solutions that the filter itself said not to use, by its own idea of that. They count in the errors all the same. strapdown never says so.

"Failed on" counts the recordings on which the filter refused to start, stopped with an error, or gave a position that is not a number. A filter that got lost and ran on did not fail: that shows only in its errors. A failure counts as an infinite error in these medians, and is left out of NIS/DOF and "Not valid". Beside it, "Largest of all" has the largest error on the recordings on which the filter ran.

**a fix every 5 s**, medians over 22 recordings:

| Filter | Noise | Median, m | RMS, m | 95th percentile, m | Median of the largest, m | Largest of all, m | NIS/DOF | Not valid | Failed on | strapdown's median is lower on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strapdown | documented | 1.26 | 4.11 | 5.50 | 46.7 | 52498 | – | – | 0 of 22 | – |
| fusion-nav | documented | 1.30 | 3.50 | 5.81 | 44.6 | 44885 | – | 23.8 % | 0 of 22 | 14 of 22 |
| EKF2 | documented | 1.38 | 5.72 | 5.20 | 100 | 5422 | – | 0.8 % | 0 of 22 | 13 of 22 |
| EKF2+heading | documented | 1.39 | 5.56 | 5.22 | 80.8 | 5662 | – | 0.6 % | 0 of 22 | 12 of 22 |
| strapdown | tuned | 0.58 | 2.34 | 3.29 | 43.0 | 42275 | 0.229 | – | 0 of 22 | – |
| fusion-nav | tuned | 0.55 | 1.98 | 2.76 | 28.8 | 14872 | 0.006 | 61.0 % | 0 of 22 | 10 of 22 |
| EKF2 | tuned | 1.02 | 6.10 | 5.60 | 117 | 11085 | 0.865 | 1.1 % | 0 of 22 | 21 of 22 |
| EKF2+heading | tuned | 1.10 | 6.10 | 6.15 | 115 | 15762 | 0.881 | 1.3 % | 0 of 22 | 21 of 22 |

**120 s with fixes, 60 s without**, medians over 22 recordings:

| Filter | Noise | Median, m | RMS, m | 95th percentile, m | Median of the largest, m | Largest of all, m | NIS/DOF | Not valid | Failed on | strapdown's median is lower on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strapdown | documented | 12.3 | 44.6 | 93.9 | 330 | 3026 | – | – | 0 of 22 | – |
| fusion-nav | documented | 17.6 | 75.6 | 142 | 496 | 2162 | – | 32.6 % | 0 of 22 | 21 of 22 |
| EKF2 | documented | 20.7 | 79.9 | 184 | 444 | 4893 | – | 32.0 % | 0 of 22 | 20 of 22 |
| EKF2+heading | documented | 20.7 | 79.7 | 181 | 426 | 4041 | – | 31.9 % | 0 of 22 | 20 of 22 |
| strapdown | tuned | 14.5 | 51.7 | 107 | 344 | 1810 | 0.666 | – | 0 of 22 | – |
| fusion-nav | tuned | 14.7 | 55.5 | 110 | 409 | 2000 | 0.106 | 32.9 % | 0 of 22 | 12 of 22 |
| EKF2 | tuned | 16.7 | 62.8 | 135 | 430 | 3428 | 0.638 | 32.0 % | 0 of 22 | 18 of 22 |
| EKF2+heading | tuned | 17.4 | 66.0 | 134 | 429 | 7628 | 0.622 | 31.9 % | 0 of 22 | 18 of 22 |

### Simulated drives

20 drives of 20 minutes through the same simulated city, with stops, straights and right-angled turns, up to 13 m/s, each with other errors. The route is made up: `benchmarks/src/route.rs` has it. The IMU and the receiver are like a phone's. The error of a fix along north and along east has two parts: one of 3.5 m that lasts for some 100 s, and one of 0.5 m that is new at each fix. `benchmarks/src/simulation.rs` says where each number of the sensors is from, and which are assumptions. Here the truth is known. The errors are distances from it at the times of the withheld fixes, and one column has the distances from those fixes, which is how the recordings are scored. The brackets have the lowest and the highest of the medians of single drives. The other columns mean what they do above. The noise settings are the same as on the recordings: none was tuned on these drives.

The heading that a drive starts with is off by 57 degrees RMS, about as much as was measured on the recordings. strapdown, fusion-nav and EKF2+heading take it, so each of them can get lost on a drive. The drives are at a latitude of 45 degrees, where the error in the copy of PX4 that was used costs EKF2 something too. Nothing makes up for that here, as the tie rule does above. Of two filters that are equally good, one does better on 15 or more of the 20 drives by chance in less than 5 % of cases.

With documented noise, these drives favour strapdown and EKF2. The noise of the IMU is close to what those are documented with, and far below what fusion-nav is: 0.020 m/s²/√Hz for the accelerometer, against 0.05 for strapdown, 0.035 for EKF2 and 0.35 for fusion-nav. The noise of the IMU rests on an assumption: that in a car it is 5 times what it is at rest.

**a fix every 5 s**, medians over 20 drives:

| Filter | Noise | Median from the truth, m | RMS, m | 95th percentile, m | Median of the largest, m | Largest of all, m | Median from the fixes, m | NIS/DOF | Not valid | Failed on | strapdown's median is lower on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strapdown | documented | 4.29 (2.72 to 27.7) | 4.73 | 7.88 | 10.4 | 464 | 2.31 | – | – | 0 of 20 | – |
| fusion-nav | documented | 4.25 (2.72 to 5.45) | 4.69 | 7.82 | 10.7 | 13.6 | 2.31 | – | 12.8 % | 0 of 20 | 11 of 20 |
| EKF2 | documented | 4.26 (2.87 to 5.45) | 4.78 | 8.03 | 11.0 | 13.4 | 2.20 | – | 0.0 % | 0 of 20 | 12 of 20 |
| EKF2+heading | documented | 4.30 (2.88 to 96.7) | 4.80 | 8.08 | 11.1 | 638 | 2.24 | – | 0.0 % | 0 of 20 | 13 of 20 |
| strapdown | tuned | 4.15 (2.78 to 5.47) | 4.73 | 7.99 | 10.7 | 14.3 | 1.40 | 0.393 | – | 0 of 20 | – |
| fusion-nav | tuned | 4.16 (2.81 to 5.55) | 4.76 | 8.15 | 11.2 | 14.8 | 1.37 | 0.011 | 60.5 % | 0 of 20 | 16 of 20 |
| EKF2 | tuned | 4.20 (2.81 to 5.45) | 4.73 | 8.04 | 10.9 | 13.7 | 1.73 | 0.788 | 0.0 % | 0 of 20 | 12 of 20 |
| EKF2+heading | tuned | 4.20 (2.81 to 78.9) | 4.73 | 8.07 | 10.9 | 658 | 1.74 | 0.801 | 0.0 % | 0 of 20 | 12 of 20 |

**120 s with fixes, 60 s without**, medians over 20 drives:

| Filter | Noise | Median from the truth, m | RMS, m | 95th percentile, m | Median of the largest, m | Largest of all, m | Median from the fixes, m | NIS/DOF | Not valid | Failed on | strapdown's median is lower on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strapdown | documented | 26.1 (13.9 to 148) | 70.9 | 162 | 258 | 2994 | 28.4 | – | – | 0 of 20 | – |
| fusion-nav | documented | 34.6 (24.4 to 64.9) | 95.3 | 222 | 349 | 612 | 34.5 | – | 31.3 % | 0 of 20 | 14 of 20 |
| EKF2 | documented | 32.3 (16.9 to 40.3) | 74.6 | 165 | 225 | 291 | 31.8 | – | 32.0 % | 0 of 20 | 14 of 20 |
| EKF2+heading | documented | 32.4 (16.3 to 50.3) | 74.8 | 168 | 226 | 290 | 32.6 | – | 32.0 % | 0 of 20 | 15 of 20 |
| strapdown | tuned | 33.0 (21.7 to 63.8) | 92.2 | 201 | 312 | 438 | 33.1 | 1.401 | – | 0 of 20 | – |
| fusion-nav | tuned | 43.3 (23.3 to 85.4) | 117 | 259 | 405 | 778 | 43.6 | 0.113 | 32.8 % | 0 of 20 | 16 of 20 |
| EKF2 | tuned | 25.5 (15.1 to 41.5) | 63.8 | 139 | 222 | 291 | 25.8 | 0.752 | 32.0 % | 0 of 20 | 5 of 20 |
| EKF2+heading | tuned | 25.6 (16.2 to 41.7) | 64.2 | 143 | 222 | 291 | 26.4 | 0.761 | 32.0 % | 0 of 20 | 6 of 20 |

### Noise settings

The noise densities of the accelerometer, in m/s²/√Hz, and of the gyroscope, in rad/s/√Hz, the random walks of their biases, in m/s²/√s and rad/s/√s, and the factor on the accuracies that the receiver states. Each filter was tried with the same 64 sets of factors from 0.1 to 10 on its documented settings, the first of which changes nothing. The error is the geometric mean of its median errors on the tuning recordings under both schedules, and the set with the lowest was chosen. Nothing else was looked at, not even the NIS.

fusion-nav and EKF2 take the receiver to be no more accurate than 0.5 m and 0.3 m/s along the ground, whatever it states: fusion-nav because its authors tell callers to, and EKF2 by default. strapdown has no such limit. So a GNSS factor below 1 does less for them than for strapdown.

| Filter | Noise | Accelerometer | Gyroscope | Accelerometer bias | Gyroscope bias | GNSS | Error, m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| strapdown | documented | 5.00e-2 | 1.00e-3 | 1.00e-3 | 1.00e-5 | 1.00 | 7.87 |
| strapdown | tuned | 4.09e-1 | 2.31e-4 | 6.86e-4 | 3.80e-5 | 0.20 | 4.85 |
| strapdown | tuned / documented | 8.17 | 0.23 | 0.69 | 3.80 | 0.20 |  |
| fusion-nav | documented | 3.50e-1 | 1.50e-2 | 2.20e-3 | 1.10e-4 | 1.00 | 9.52 |
| fusion-nav | tuned | 2.86e0 | 3.47e-3 | 1.51e-3 | 4.18e-4 | 0.20 | 4.39 |
| fusion-nav | tuned / documented | 8.17 | 0.23 | 0.69 | 3.80 | 0.20 |  |
| EKF2 | documented | 3.50e-2 | 1.50e-3 | 3.00e-4 | 1.00e-4 | 1.00 | 8.71 |
| EKF2 | tuned | 1.25e-2 | 1.38e-3 | 2.66e-3 | 1.54e-5 | 0.25 | 6.21 |
| EKF2 | tuned / documented | 0.36 | 0.92 | 8.88 | 0.15 | 0.25 |  |
| EKF2+heading | documented | 3.50e-2 | 1.50e-3 | 3.00e-4 | 1.00e-4 | 1.00 | 8.71 |
| EKF2+heading | tuned | 1.25e-2 | 1.38e-3 | 2.66e-3 | 1.54e-5 | 0.25 | 6.14 |
| EKF2+heading | tuned / documented | 0.36 | 0.92 | 8.88 | 0.15 | 0.25 |  |

PX4 states the noise of EKF2 for one step of its prediction, which takes 0.01 s: each number is the density divided by the root of that step. In PX4's own numbers:

| PX4's parameter | Documented | EKF2, tuned | EKF2+heading, tuned |
| --- | ---: | ---: | ---: |
| `EKF2_ACC_NOISE`, m/s² | 0.35 | 0.125 | 0.125 |
| `EKF2_GYR_NOISE`, rad/s | 0.015 | 0.0138 | 0.0138 |
| `EKF2_ACC_B_NOISE`, m/s³ | 0.003 | 0.0266 | 0.0266 |
| `EKF2_GYR_B_NOISE`, rad/s² | 0.001 | 0.000154 | 0.000154 |

### Each recording

The four distances are the median, the RMS, the 95th percentile and the largest error, in metres.

<details>
<summary>a fix every 5 s, documented noise</summary>

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 6327 | 1.32 / 7.38 / 7.84 / 206 | 1.32 / 9.91 / 8.37 / 653 | 1.48 / 10.0 / 9.33 / 229 | 1.48 / 10.0 / 9.32 / 229 |
| 2023-08-06_14-48-05 | 7040 | 1.12 / 2.30 / 3.99 / 28.2 | 1.07 / 2.41 / 4.13 / 36.3 | 1.29 / 2.61 / 4.36 / 40.2 | 1.29 / 2.59 / 4.38 / 40.2 |
| 2023-08-09_12-47-42 | 4042 | 1.26 / 4.23 / 5.91 / 88.9 | 1.29 / 3.73 / 6.28 / 63.2 | 1.37 / 4.75 / 6.24 / 82.8 | 1.36 / 4.75 / 6.24 / 82.7 |
| 2024-06-20_16-55-50 | 6615 | 2.47 / 4.05 / 8.23 / 16.9 | 2.90 / 4.59 / 9.34 / 18.7 | 3.20 / 8.79 / 8.36 / 196 | 3.19 / 4.46 / 8.14 / 51.9 |
| 2025-03-01_15-04-26 | 4268 | 4.59 / 7.18 / 13.5 / 62.2 | 3.18 / 5.14 / 10.3 / 28.8 | 2.92 / 5.65 / 9.28 / 81.9 | 2.92 / 5.61 / 9.26 / 79.0 |
| 2025-06-11_20-34-24 | 232 | 3.07 / 4.54 / 8.71 / 17.7 | 4.42 / 7.79 / 15.6 / 29.1 | 3.67 / 6.25 / 13.0 / 20.7 | 3.03 / 5.51 / 11.9 / 19.9 |
| 2025-06-14_21-17-02 | 77 | 13227 / 24017 / 48024 / 52498 | 8043 / 17477 / 38750 / 44885 | 1612 / 2834 / 5196 / 5422 | 591 / 1277 / 2222 / 2627 |
| 2025-06-18_16-52-32 | 6236 | 1.27 / 2.92 / 4.68 / 32.4 | 1.50 / 2.93 / 5.12 / 24.7 | 1.40 / 2.63 / 4.25 / 22.2 | 1.42 / 2.68 / 4.41 / 22.5 |
| 2025-06-25_10-24-35 | 18032 | 6.47 / 9.34 / 17.3 / 106 | 7.19 / 10.1 / 18.5 / 101 | 6.35 / 31.4 / 40.8 / 912 | 6.35 / 20.1 / 39.8 / 294 |
| 2025-06-26_19-07-51 | 7154 | 1.49 / 3.21 / 6.27 / 66.0 | 1.86 / 4.93 / 7.77 / 180 | 1.83 / 29.3 / 7.09 / 566 | 1.83 / 5.85 / 6.88 / 202 |
| 2025-06-27_11-54-35 | 14119 | 6.29 / 9.29 / 17.6 / 54.9 | 6.72 / 9.00 / 15.8 / 112 | 14.2 / 164 / 372 / 2673 | 8.53 / 182 / 306 / 5662 |
| 2025-07-04_17-24-46 | 4887 | 1.58 / 2.85 / 5.09 / 29.5 | 1.93 / 6.84 / 7.17 / 181 | 1.92 / 5.79 / 5.58 / 166 | 1.92 / 5.81 / 5.58 / 167 |
| 2025-07-08_14-12-53 | 5224 | 0.80 / 4.40 / 5.06 / 114 | 0.92 / 2.79 / 5.35 / 20.2 | 0.89 / 2.65 / 4.82 / 29.1 | 0.88 / 2.65 / 4.86 / 29.1 |
| 2025-07-11_13-33-16 | 4673 | 0.70 / 1.41 / 1.89 / 29.4 | 0.60 / 1.98 / 2.23 / 53.0 | 0.86 / 2.38 / 2.25 / 56.2 | 0.87 / 2.39 / 2.25 / 56.6 |
| 2025-07-18_23-13-43 | 4324 | 0.73 / 1.51 / 2.27 / 38.5 | 0.71 / 2.23 / 2.64 / 70.5 | 1.04 / 6.44 / 2.84 / 222 | 1.08 / 6.69 / 2.96 / 229 |
| 2025-07-31_23-36-03 | 10664 | 0.95 / 1.48 / 2.62 / 13.6 | 1.01 / 1.73 / 3.41 / 16.7 | 0.88 / 1.51 / 2.72 / 28.9 | 0.88 / 1.44 / 2.70 / 11.5 |
| 2025-08-03_18-15-59 | 11818 | 1.19 / 33.5 / 66.0 / 637 | 0.83 / 1.83 / 3.55 / 18.7 | 0.79 / 5.58 / 4.18 / 118 | 0.79 / 6.35 / 4.19 / 130 |
| 2025-09-26_19-03-38 | 13107 | 6.18 / 9.33 / 13.5 / 171 | 6.56 / 8.70 / 15.9 / 73.9 | 5.59 / 23.3 / 28.1 / 357 | 5.51 / 17.9 / 23.7 / 211 |
| 2025-09-27_12-54-35 | 6412 | 0.69 / 1.09 / 2.01 / 10.4 | 0.74 / 1.30 / 2.40 / 13.2 | 0.68 / 1.19 / 2.05 / 12.1 | 0.68 / 1.21 / 2.06 / 12.1 |
| 2025-09-28_20-23-16 | 9499 | 0.94 / 1.46 / 2.85 / 10.3 | 0.90 / 1.69 / 3.27 / 22.4 | 0.89 / 1.49 / 2.75 / 18.7 | 0.89 / 1.49 / 2.75 / 18.7 |
| 2025-11-09_17-34-01 | 7259 | 0.71 / 1.07 / 2.00 / 6.81 | 0.70 / 1.31 / 2.40 / 14.9 | 0.82 / 1.29 / 2.42 / 11.7 | 0.81 / 1.28 / 2.38 / 11.7 |
| 2025-11-16_16-08-14 | 9113 | 0.76 / 4.16 / 2.30 / 267 | 0.79 / 3.27 / 2.78 / 180 | 0.72 / 30.8 / 2.27 / 1258 | 0.74 / 29.7 / 2.34 / 1222 |

The share of solutions that the filter called not valid:

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 6327 | – | 31.1 % | 10.3 % | 10.3 % |
| 2023-08-06_14-48-05 | 7040 | – | 4.8 % | 0.1 % | 0.1 % |
| 2023-08-09_12-47-42 | 4042 | – | 13.4 % | 0.9 % | 0.9 % |
| 2024-06-20_16-55-50 | 6615 | – | 80.5 % | 1.0 % | 0.5 % |
| 2025-03-01_15-04-26 | 4268 | – | 16.4 % | 0.2 % | 0.2 % |
| 2025-06-11_20-34-24 | 232 | – | 66.3 % | 0.0 % | 0.0 % |
| 2025-06-14_21-17-02 | 77 | – | 100.0 % | 99.4 % | 99.4 % |
| 2025-06-18_16-52-32 | 6236 | – | 43.8 % | 0.0 % | 0.0 % |
| 2025-06-25_10-24-35 | 18032 | – | 72.0 % | 2.6 % | 2.4 % |
| 2025-06-26_19-07-51 | 7154 | – | 32.9 % | 1.5 % | 1.2 % |
| 2025-06-27_11-54-35 | 14119 | – | 67.5 % | 9.3 % | 5.0 % |
| 2025-07-04_17-24-46 | 4887 | – | 63.5 % | 1.0 % | 1.0 % |
| 2025-07-08_14-12-53 | 5224 | – | 58.3 % | 0.1 % | 0.1 % |
| 2025-07-11_13-33-16 | 4673 | – | 5.8 % | 0.7 % | 0.7 % |
| 2025-07-18_23-13-43 | 4324 | – | 6.2 % | 0.8 % | 0.8 % |
| 2025-07-31_23-36-03 | 10664 | – | 6.2 % | 0.0 % | 0.0 % |
| 2025-08-03_18-15-59 | 11818 | – | 6.3 % | 0.3 % | 0.2 % |
| 2025-09-26_19-03-38 | 13107 | – | 59.3 % | 5.7 % | 5.6 % |
| 2025-09-27_12-54-35 | 6412 | – | 5.7 % | 0.0 % | 0.0 % |
| 2025-09-28_20-23-16 | 9499 | – | 6.2 % | 0.0 % | 0.0 % |
| 2025-11-09_17-34-01 | 7259 | – | 9.5 % | 0.1 % | 0.1 % |
| 2025-11-16_16-08-14 | 9113 | – | 8.0 % | 1.3 % | 1.3 % |

</details>

<details>
<summary>a fix every 5 s, tuned noise</summary>

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 6327 | 0.66 / 6.24 / 4.80 / 333 | 0.57 / 7.33 / 3.73 / 347 | 1.09 / 11.5 / 8.43 / 269 | 1.09 / 11.5 / 8.43 / 269 |
| 2023-08-06_14-48-05 | 7040 | 0.52 / 2.16 / 2.14 / 49.3 | 0.50 / 1.31 / 2.06 / 27.2 | 0.95 / 2.70 / 3.34 / 55.0 | 0.95 / 2.68 / 3.34 / 55.0 |
| 2023-08-09_12-47-42 | 4042 | 0.45 / 5.61 / 3.18 / 136 | 0.37 / 2.38 / 2.79 / 73.4 | 0.94 / 5.41 / 4.46 / 121 | 0.94 / 5.41 / 4.46 / 121 |
| 2024-06-20_16-55-50 | 6615 | 0.89 / 1.91 / 3.92 / 16.2 | 0.60 / 1.36 / 2.73 / 17.9 | 1.45 / 12.5 / 5.21 / 254 | 1.44 / 2.58 / 5.09 / 25.9 |
| 2025-03-01_15-04-26 | 4268 | 1.10 / 2.25 / 3.94 / 24.8 | 0.92 / 1.69 / 3.45 / 16.1 | 2.38 / 22.2 / 50.4 / 267 | 2.38 / 22.2 / 50.6 / 266 |
| 2025-06-11_20-34-24 | 232 | 2.17 / 5.23 / 12.2 / 21.4 | 1.42 / 3.93 / 9.00 / 19.5 | 42.5 / 73.8 / 146 / 222 | 2.59 / 8.47 / 18.6 / 41.7 |
| 2025-06-14_21-17-02 | 77 | 4181 / 16244 / 36705 / 42275 | 10117 / 9506 / 14057 / 14872 | 879 / 1182 / 2200 / 2368 | 2983 / 2598 / 3867 / 4072 |
| 2025-06-18_16-52-32 | 6236 | 0.49 / 1.55 / 2.59 / 15.9 | 0.43 / 1.13 / 2.06 / 14.5 | 0.78 / 1.80 / 3.31 / 16.9 | 67.3 / 164 / 349 / 445 |
| 2025-06-25_10-24-35 | 18032 | 2.26 / 3.91 / 7.07 / 107 | 1.99 / 4.05 / 6.42 / 136 | 3.08 / 9.77 / 12.0 / 151 | 3.08 / 9.73 / 11.8 / 151 |
| 2025-06-26_19-07-51 | 7154 | 0.75 / 2.36 / 3.97 / 40.9 | 0.68 / 2.14 / 3.79 / 43.1 | 1.28 / 3.89 / 6.00 / 71.5 | 1.28 / 3.87 / 5.99 / 71.5 |
| 2025-06-27_11-54-35 | 14119 | 2.21 / 4.02 / 7.16 / 49.5 | 1.89 / 3.79 / 6.07 / 108 | 3.19 / 8.90 / 12.7 / 117 | 3.19 / 8.90 / 12.7 / 117 |
| 2025-07-04_17-24-46 | 4887 | 0.75 / 2.56 / 4.30 / 38.5 | 0.61 / 3.20 / 3.91 / 70.7 | 1.11 / 6.23 / 6.39 / 114 | 1.11 / 6.23 / 6.32 / 114 |
| 2025-07-08_14-12-53 | 5224 | 0.64 / 2.32 / 3.40 / 23.7 | 0.70 / 2.18 / 3.61 / 25.9 | 0.91 / 2.86 / 4.51 / 30.7 | 0.91 / 2.86 / 4.51 / 30.7 |
| 2025-07-11_13-33-16 | 4673 | 0.30 / 1.54 / 1.54 / 45.1 | 0.32 / 1.62 / 1.57 / 45.4 | 0.61 / 2.34 / 2.02 / 48.9 | 0.61 / 2.34 / 2.01 / 48.9 |
| 2025-07-18_23-13-43 | 4324 | 0.35 / 1.67 / 1.74 / 55.8 | 0.37 / 1.83 / 1.79 / 62.1 | 0.74 / 5.96 / 3.63 / 94.3 | 0.74 / 5.96 / 3.63 / 94.3 |
| 2025-07-31_23-36-03 | 10664 | 0.38 / 0.98 / 1.93 / 10.5 | 0.52 / 1.12 / 2.20 / 11.5 | 0.63 / 1.73 / 2.34 / 69.7 | 0.63 / 1.33 / 2.32 / 25.1 |
| 2025-08-03_18-15-59 | 11818 | 0.36 / 2.67 / 2.34 / 136 | 0.50 / 1.37 / 2.54 / 16.9 | 0.62 / 24.8 / 15.9 / 260 | 0.62 / 24.8 / 15.9 / 260 |
| 2025-09-26_19-03-38 | 13107 | 2.21 / 3.70 / 6.57 / 48.1 | 2.06 / 3.32 / 6.41 / 30.4 | 3.15 / 14.1 / 15.4 / 301 | 3.15 / 14.1 / 15.5 / 301 |
| 2025-09-27_12-54-35 | 6412 | 0.30 / 0.71 / 1.29 / 9.38 | 0.39 / 0.83 / 1.64 / 9.61 | 0.51 / 4.43 / 2.27 / 116 | 0.50 / 4.43 / 2.20 / 116 |
| 2025-09-28_20-23-16 | 9499 | 0.35 / 0.92 / 1.65 / 14.8 | 0.43 / 1.11 / 1.92 / 18.2 | 0.63 / 1.59 / 2.29 / 41.5 | 0.62 / 1.59 / 2.29 / 41.5 |
| 2025-11-09_17-34-01 | 7259 | 0.35 / 1.01 / 1.68 / 15.3 | 0.37 / 1.06 / 1.72 / 23.9 | 0.62 / 1.37 / 2.32 / 15.8 | 0.61 / 1.36 / 2.35 / 13.5 |
| 2025-11-16_16-08-14 | 9113 | 0.32 / 2.69 / 1.48 / 171 | 0.40 / 2.57 / 1.71 / 156 | 75.5 / 340 / 368 / 11085 | 73.4 / 435 / 362 / 15762 |

NIS/DOF, and the share of solutions that the filter called not valid:

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 6327 | 0.248 | 0.007, 67.0 % | 0.725, 10.3 % | 0.726, 10.3 % |
| 2023-08-06_14-48-05 | 7040 | 0.219 | 0.006, 59.9 % | 0.711, 0.2 % | 0.720, 0.2 % |
| 2023-08-09_12-47-42 | 4042 | 0.338 | 0.011, 60.7 % | 0.865, 1.2 % | 0.865, 1.2 % |
| 2024-06-20_16-55-50 | 6615 | 0.229 | 0.005, 64.3 % | 0.478, 1.0 % | 0.502, 0.5 % |
| 2025-03-01_15-04-26 | 4268 | 0.597 | 0.012, 60.5 % | 9.844, 4.2 % | 9.817, 4.3 % |
| 2025-06-11_20-34-24 | 232 | 1.539 | 0.043, 64.0 % | 47.072, 26.2 % | 3.106, 3.4 % |
| 2025-06-14_21-17-02 | 77 | – | –, 100.0 % | –, 99.4 % | –, 99.4 % |
| 2025-06-18_16-52-32 | 6236 | 0.185 | 0.005, 63.6 % | 0.241, 0.0 % | 107.611, 39.1 % |
| 2025-06-25_10-24-35 | 18032 | 0.769 | 0.028, 66.3 % | 2.266, 2.7 % | 2.264, 2.7 % |
| 2025-06-26_19-07-51 | 7154 | 0.335 | 0.010, 61.3 % | 1.206, 1.3 % | 1.190, 1.4 % |
| 2025-06-27_11-54-35 | 14119 | 0.973 | 0.038, 66.9 % | 2.570, 1.6 % | 2.571, 1.6 % |
| 2025-07-04_17-24-46 | 4887 | 0.272 | 0.019, 66.1 % | 0.680, 1.1 % | 0.681, 1.1 % |
| 2025-07-08_14-12-53 | 5224 | 0.244 | 0.010, 61.8 % | 0.875, 0.2 % | 0.881, 0.2 % |
| 2025-07-11_13-33-16 | 4673 | 0.104 | 0.003, 60.2 % | 0.367, 0.6 % | 0.366, 0.6 % |
| 2025-07-18_23-13-43 | 4324 | 0.114 | 0.003, 60.3 % | 0.970, 1.7 % | 0.970, 1.7 % |
| 2025-07-31_23-36-03 | 10664 | 0.130 | 0.003, 60.2 % | 0.376, 0.1 % | 0.377, 0.1 % |
| 2025-08-03_18-15-59 | 11818 | 0.210 | 0.006, 60.1 % | 2.317, 1.0 % | 2.321, 1.0 % |
| 2025-09-26_19-03-38 | 13107 | 5.943 | 0.022, 66.1 % | 3.031, 6.8 % | 3.035, 6.8 % |
| 2025-09-27_12-54-35 | 6412 | 0.083 | 0.002, 60.0 % | 0.699, 0.5 % | 0.695, 0.5 % |
| 2025-09-28_20-23-16 | 9499 | 0.120 | 0.004, 60.0 % | 0.409, 0.1 % | 0.409, 0.1 % |
| 2025-11-09_17-34-01 | 7259 | 0.147 | 0.004, 60.0 % | 0.428, 0.1 % | 0.437, 0.1 % |
| 2025-11-16_16-08-14 | 9113 | 0.096 | 0.003, 60.6 % | 217.247, 43.0 % | 192.670, 42.9 % |

</details>

<details>
<summary>120 s with fixes, 60 s without, documented noise</summary>

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 2656 | 19.0 / 76.0 / 163 / 582 | 21.5 / 134 / 187 / 1327 | 25.4 / 79.3 / 178 / 374 | 25.2 / 79.3 / 179 / 375 |
| 2023-08-06_14-48-05 | 2920 | 16.5 / 57.0 / 125 / 421 | 19.4 / 63.0 / 143 / 349 | 22.4 / 78.3 / 170 / 433 | 22.3 / 77.8 / 168 / 429 |
| 2023-08-09_12-47-42 | 1677 | 9.32 / 63.5 / 127 / 502 | 13.0 / 113 / 222 / 952 | 9.03 / 75.6 / 182 / 289 | 9.15 / 75.6 / 183 / 288 |
| 2024-06-20_16-55-50 | 2760 | 14.7 / 45.2 / 101 / 243 | 16.8 / 58.1 / 123 / 439 | 23.6 / 78.7 / 181 / 596 | 24.4 / 76.4 / 179 / 424 |
| 2025-03-01_15-04-26 | 1743 | 41.4 / 166 / 376 / 929 | 45.8 / 151 / 361 / 615 | 49.9 / 131 / 287 / 560 | 51.3 / 132 / 289 / 553 |
| 2025-06-11_20-34-24 | 60 | 45.8 / 50.1 / 75.1 / 75.7 | 82.5 / 111 / 196 / 203 | 84.4 / 110 / 200 / 227 | 77.4 / 100 / 179 / 207 |
| 2025-06-14_21-17-02 | 16 | 581 / 964 / 1572 / 1695 | 1072 / 1021 / 1600 / 1681 | 3166 / 3418 / 4843 / 4893 | 2692 / 2875 / 4011 / 4041 |
| 2025-06-18_16-52-32 | 2580 | 11.4 / 43.7 / 83.5 / 341 | 13.8 / 48.0 / 105 / 299 | 15.1 / 69.4 / 161 / 349 | 15.8 / 68.1 / 155 / 305 |
| 2025-06-25_10-24-35 | 7494 | 38.8 / 127 / 267 / 1217 | 64.5 / 247 / 522 / 2162 | 52.6 / 150 / 286 / 1329 | 51.8 / 148 / 283 / 1346 |
| 2025-06-26_19-07-51 | 2976 | 12.9 / 44.1 / 89.2 / 325 | 24.2 / 101 / 222 / 659 | 22.8 / 88.3 / 219 / 384 | 22.5 / 88.6 / 218 / 385 |
| 2025-06-27_11-54-35 | 5844 | 30.8 / 102 / 234 / 596 | 50.5 / 186 / 404 / 1313 | 47.5 / 187 / 395 / 1711 | 47.4 / 187 / 395 / 1710 |
| 2025-07-04_17-24-46 | 2040 | 10.9 / 40.7 / 94.1 / 232 | 18.5 / 81.1 / 171 / 552 | 21.1 / 96.6 / 196 / 761 | 21.0 / 96.7 / 196 / 761 |
| 2025-07-08_14-12-53 | 2160 | 9.68 / 35.6 / 70.9 / 322 | 19.5 / 64.0 / 141 / 410 | 15.9 / 58.0 / 128 / 351 | 16.0 / 58.6 / 126 / 351 |
| 2025-07-11_13-33-16 | 1902 | 8.63 / 27.4 / 63.4 / 153 | 9.91 / 35.1 / 75.8 / 215 | 14.2 / 60.8 / 131 / 353 | 14.3 / 60.9 / 133 / 346 |
| 2025-07-18_23-13-43 | 1800 | 7.70 / 25.9 / 59.0 / 152 | 14.5 / 49.4 / 110 / 287 | 16.6 / 80.1 / 186 / 489 | 17.0 / 77.7 / 183 / 465 |
| 2025-07-31_23-36-03 | 4439 | 11.0 / 32.1 / 73.3 / 157 | 14.9 / 58.1 / 118 / 420 | 15.3 / 60.5 / 139 / 336 | 15.4 / 60.7 / 140 / 335 |
| 2025-08-03_18-15-59 | 4919 | 20.4 / 321 / 618 / 3026 | 16.7 / 79.1 / 141 / 745 | 17.3 / 66.2 / 153 / 411 | 17.7 / 67.2 / 157 / 411 |
| 2025-09-26_19-03-38 | 5458 | 28.4 / 90.1 / 193 / 797 | 49.5 / 174 / 349 / 1638 | 41.1 / 112 / 256 / 676 | 41.1 / 111 / 252 / 677 |
| 2025-09-27_12-54-35 | 2640 | 10.7 / 34.9 / 78.6 / 237 | 14.7 / 48.8 / 108 / 355 | 20.2 / 79.8 / 174 / 379 | 20.5 / 80.0 / 173 / 384 |
| 2025-09-28_20-23-16 | 3958 | 10.5 / 35.4 / 78.6 / 219 | 14.6 / 54.8 / 118 / 392 | 18.4 / 81.4 / 188 / 454 | 18.5 / 81.3 / 188 / 456 |
| 2025-11-09_17-34-01 | 2950 | 11.8 / 39.9 / 93.6 / 224 | 15.4 / 72.1 / 123 / 772 | 18.8 / 98.6 / 234 / 779 | 18.6 / 98.1 / 228 / 776 |
| 2025-11-16_16-08-14 | 3825 | 10.4 / 37.6 / 81.1 / 335 | 12.2 / 46.4 / 102 / 323 | 14.6 / 68.8 / 165 / 477 | 15.5 / 69.9 / 169 / 481 |

The share of solutions that the filter called not valid:

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 2656 | – | 46.8 % | 37.0 % | 37.0 % |
| 2023-08-06_14-48-05 | 2920 | – | 31.1 % | 31.7 % | 31.7 % |
| 2023-08-09_12-47-42 | 1677 | – | 32.8 % | 32.0 % | 32.0 % |
| 2024-06-20_16-55-50 | 2760 | – | 47.1 % | 32.4 % | 32.0 % |
| 2025-03-01_15-04-26 | 1743 | – | 30.8 % | 31.4 % | 31.4 % |
| 2025-06-11_20-34-24 | 60 | – | 31.2 % | 19.6 % | 19.6 % |
| 2025-06-14_21-17-02 | 16 | – | 100.0 % | 69.9 % | 69.9 % |
| 2025-06-18_16-52-32 | 2580 | – | 40.5 % | 32.0 % | 32.0 % |
| 2025-06-25_10-24-35 | 7494 | – | 52.1 % | 31.7 % | 31.7 % |
| 2025-06-26_19-07-51 | 2976 | – | 39.2 % | 32.3 % | 32.2 % |
| 2025-06-27_11-54-35 | 5844 | – | 49.8 % | 31.8 % | 31.8 % |
| 2025-07-04_17-24-46 | 2040 | – | 50.4 % | 32.6 % | 32.6 % |
| 2025-07-08_14-12-53 | 2160 | – | 59.5 % | 31.5 % | 31.5 % |
| 2025-07-11_13-33-16 | 1902 | – | 31.0 % | 31.6 % | 31.6 % |
| 2025-07-18_23-13-43 | 1800 | – | 31.7 % | 32.5 % | 32.5 % |
| 2025-07-31_23-36-03 | 4439 | – | 31.4 % | 32.0 % | 32.0 % |
| 2025-08-03_18-15-59 | 4919 | – | 31.3 % | 32.0 % | 32.0 % |
| 2025-09-26_19-03-38 | 5458 | – | 46.7 % | 31.8 % | 31.8 % |
| 2025-09-27_12-54-35 | 2640 | – | 30.9 % | 31.6 % | 31.6 % |
| 2025-09-28_20-23-16 | 3958 | – | 31.2 % | 31.9 % | 31.9 % |
| 2025-11-09_17-34-01 | 2950 | – | 30.6 % | 31.2 % | 31.2 % |
| 2025-11-16_16-08-14 | 3825 | – | 32.5 % | 32.9 % | 32.9 % |

</details>

<details>
<summary>120 s with fixes, 60 s without, tuned noise</summary>

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 2656 | 19.8 / 111 / 165 / 1080 | 22.0 / 112 / 186 / 1097 | 24.0 / 90.4 / 178 / 627 | 23.9 / 90.2 / 178 / 627 |
| 2023-08-06_14-48-05 | 2920 | 16.0 / 56.1 / 122 / 450 | 15.5 / 55.9 / 115 / 459 | 18.3 / 55.4 / 119 / 270 | 18.2 / 55.3 / 119 / 270 |
| 2023-08-09_12-47-42 | 1677 | 10.3 / 54.5 / 137 / 286 | 8.49 / 55.8 / 131 / 336 | 8.09 / 72.7 / 165 / 470 | 8.30 / 72.7 / 165 / 470 |
| 2024-06-20_16-55-50 | 2760 | 14.1 / 46.0 / 103 / 283 | 14.6 / 45.5 / 104 / 242 | 19.1 / 55.7 / 122 / 312 | 19.5 / 54.1 / 120 / 279 |
| 2025-03-01_15-04-26 | 1743 | 51.3 / 188 / 415 / 1071 | 44.2 / 177 / 405 / 936 | 39.4 / 131 / 296 / 655 | 39.3 / 132 / 298 / 662 |
| 2025-06-11_20-34-24 | 60 | 29.0 / 48.2 / 96.4 / 107 | 30.3 / 52.2 / 105 / 115 | 134 / 240 / 480 / 534 | 59.8 / 72.5 / 122 / 135 |
| 2025-06-14_21-17-02 | 16 | 576 / 1030 / 1686 / 1810 | 978 / 1294 / 1959 / 2000 | 1858 / 2312 / 3408 / 3428 | 1343 / 1872 / 2827 / 2839 |
| 2025-06-18_16-52-32 | 2580 | 13.5 / 45.7 / 103 / 268 | 10.8 / 44.2 / 103 / 251 | 14.2 / 48.1 / 109 / 249 | 14.9 / 65.6 / 129 / 552 |
| 2025-06-25_10-24-35 | 7494 | 36.8 / 127 / 282 / 1076 | 36.6 / 131 / 287 / 994 | 40.6 / 133 / 266 / 1030 | 40.8 / 132 / 265 / 1024 |
| 2025-06-26_19-07-51 | 2976 | 14.9 / 52.7 / 104 / 395 | 17.3 / 55.1 / 112 / 404 | 17.7 / 58.9 / 135 / 334 | 16.7 / 57.2 / 131 / 334 |
| 2025-06-27_11-54-35 | 5844 | 31.8 / 110 / 256 / 723 | 32.7 / 116 / 268 / 776 | 33.2 / 109 / 236 / 861 | 33.3 / 109 / 236 / 861 |
| 2025-07-04_17-24-46 | 2040 | 16.8 / 54.8 / 128 / 280 | 14.8 / 52.6 / 124 / 332 | 18.1 / 66.7 / 151 / 417 | 18.1 / 66.4 / 151 / 416 |
| 2025-07-08_14-12-53 | 2160 | 8.87 / 39.7 / 72.5 / 374 | 12.3 / 48.2 / 98.7 / 338 | 10.3 / 38.5 / 85.3 / 229 | 10.5 / 39.6 / 89.4 / 229 |
| 2025-07-11_13-33-16 | 1902 | 9.04 / 28.2 / 62.9 / 148 | 9.01 / 29.7 / 69.4 / 146 | 9.45 / 40.8 / 86.8 / 236 | 9.43 / 40.8 / 86.9 / 236 |
| 2025-07-18_23-13-43 | 1800 | 10.2 / 32.8 / 68.9 / 237 | 10.5 / 68.5 / 78.5 / 755 | 11.8 / 54.1 / 136 / 277 | 11.8 / 54.2 / 136 / 277 |
| 2025-07-31_23-36-03 | 4439 | 11.6 / 34.8 / 79.1 / 226 | 11.8 / 36.4 / 83.0 / 215 | 12.8 / 47.2 / 100 / 317 | 12.8 / 47.3 / 100 / 317 |
| 2025-08-03_18-15-59 | 4919 | 13.3 / 72.3 / 123 / 767 | 14.8 / 76.9 / 149 / 750 | 15.5 / 54.3 / 115 / 442 | 16.3 / 55.4 / 121 / 442 |
| 2025-09-26_19-03-38 | 5458 | 31.6 / 92.4 / 213 / 562 | 28.4 / 96.8 / 216 / 547 | 33.2 / 137 / 221 / 1446 | 33.4 / 137 / 219 / 1446 |
| 2025-09-27_12-54-35 | 2640 | 13.5 / 37.9 / 85.2 / 200 | 13.8 / 42.8 / 91.3 / 269 | 15.7 / 49.5 / 111 / 234 | 15.4 / 49.4 / 111 / 234 |
| 2025-09-28_20-23-16 | 3958 | 15.3 / 47.2 / 102 / 290 | 14.1 / 59.1 / 99.1 / 675 | 14.1 / 57.9 / 128 / 399 | 14.3 / 58.0 / 128 / 399 |
| 2025-11-09_17-34-01 | 2950 | 14.1 / 50.6 / 110 / 313 | 14.5 / 51.5 / 107 / 370 | 12.8 / 82.5 / 155 / 748 | 13.2 / 82.5 / 155 / 748 |
| 2025-11-16_16-08-14 | 3825 | 13.1 / 45.6 / 89.7 / 458 | 11.8 / 40.0 / 78.8 / 415 | 13.1 / 171 / 118 / 2200 | 19.8 / 920 / 1817 / 7628 |

NIS/DOF, and the share of solutions that the filter called not valid:

| Recording | Withheld fixes | strapdown | fusion-nav | EKF2 | EKF2+heading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | 2656 | 0.962 | 0.103, 41.4 % | 0.733, 37.0 % | 0.733, 37.0 % |
| 2023-08-06_14-48-05 | 2920 | 1.050 | 0.111, 32.6 % | 1.024, 31.7 % | 1.044, 31.7 % |
| 2023-08-09_12-47-42 | 1677 | 1.071 | 0.120, 33.3 % | 0.658, 32.0 % | 0.658, 32.0 % |
| 2024-06-20_16-55-50 | 2760 | 0.540 | 0.104, 33.1 % | 0.338, 32.4 % | 0.337, 32.0 % |
| 2025-03-01_15-04-26 | 1743 | 1.736 | 0.176, 32.2 % | 1.107, 31.4 % | 1.107, 31.4 % |
| 2025-06-11_20-34-24 | 60 | 0.993 | 0.426, 20.4 % | 4.419, 19.6 % | 0.801, 19.6 % |
| 2025-06-14_21-17-02 | 16 | 14.436 | 3.342, 98.2 % | 27.809, 67.9 % | 8.930, 68.9 % |
| 2025-06-18_16-52-32 | 2580 | 0.361 | 0.044, 32.7 % | 0.395, 32.0 % | 0.494, 32.0 % |
| 2025-06-25_10-24-35 | 7494 | 1.274 | 0.397, 33.3 % | 1.564, 31.8 % | 1.553, 31.8 % |
| 2025-06-26_19-07-51 | 2976 | 0.746 | 0.129, 33.1 % | 0.618, 32.2 % | 0.586, 32.2 % |
| 2025-06-27_11-54-35 | 5844 | 1.261 | 0.377, 33.2 % | 1.098, 31.8 % | 1.098, 31.8 % |
| 2025-07-04_17-24-46 | 2040 | 0.426 | 0.108, 33.6 % | 0.284, 32.5 % | 0.284, 32.5 % |
| 2025-07-08_14-12-53 | 2160 | 0.632 | 0.150, 32.8 % | 0.880, 31.5 % | 0.958, 31.5 % |
| 2025-07-11_13-33-16 | 1902 | 0.522 | 0.020, 32.4 % | 0.218, 31.6 % | 0.218, 31.6 % |
| 2025-07-18_23-13-43 | 1800 | 0.640 | 0.020, 33.2 % | 0.308, 32.4 % | 0.308, 32.4 % |
| 2025-07-31_23-36-03 | 4439 | 0.678 | 0.041, 32.8 % | 0.293, 32.0 % | 0.311, 32.0 % |
| 2025-08-03_18-15-59 | 4919 | 0.654 | 0.041, 32.8 % | 0.356, 32.0 % | 0.357, 32.0 % |
| 2025-09-26_19-03-38 | 5458 | 4.432 | 0.727, 32.9 % | 2.256, 31.8 % | 2.251, 31.8 % |
| 2025-09-27_12-54-35 | 2640 | 0.547 | 0.024, 32.4 % | 0.223, 31.6 % | 0.221, 31.6 % |
| 2025-09-28_20-23-16 | 3958 | 0.636 | 0.034, 32.8 % | 0.375, 31.9 % | 0.375, 31.9 % |
| 2025-11-09_17-34-01 | 2950 | 0.594 | 0.024, 32.0 % | 0.371, 31.2 % | 0.376, 31.2 % |
| 2025-11-16_16-08-14 | 3825 | 0.515 | 0.036, 33.7 % | 3.354, 32.9 % | 24.801, 33.7 % |

</details>

### The recordings

They are named by when they began. The last columns count the fixes that were withheld. A schedule that withholds nothing gives no number for any filter, so that recording is left out of it for all of them. That happens to one that is short, or whose gaps start the filters again.

This is what was seen of them before the final run:

- A prototype of this version was scored before the recordings were split, on 2025-03-01_16-46-39, which is tuned on, and on three of those to score: 2023-08-04_21-47-58, 2025-07-04_17-24-46 and 2025-11-16_16-08-14. It was an EKF of the same library with the same 15 states in the same Earth-fixed frame, with its attitude error in other axes and without a gate. It ran on each of the four with every fix, with one fix every 5 s, and with 60 s without fixes after each 120 s with them, each time with two noise settings: those of v1, and another set. With one fix every 5 s, the times of the fixes were also shifted by up to 1 s either way. With every fix, it was also tried without the velocity of the fixes, and with fixes that came 0.2 s late. The errors and the NIS were seen, those with withheld fixes included.
- The other set became strapdown's default after that, which is its documented noise here.
- No error of this version at a withheld fix was computed on the other 19 before the final run, nor on any of the 22 between the prototype and that run. No rival had been run on the 22.
- The gate of strapdown was chosen on the tuning recordings only.
- strapdown's EKF had been run on all 28 recordings that are not empty, with every fix given to it. Its NIS and its distance to each next fix were seen, and the NIS of its UKF, which is not compared here.
- Four values of the uncertainty of the starting heading were tried on the 28: 0.3, 0.6, 1 and 1.5 rad. By its NIS, 1 rad did no better than 0.3: over the first 5 minutes that of the velocity was no higher on only 13 of the 28. 1 rad is used because it is the size of the heading errors measured over the recordings, those to score included. strapdown, fusion-nav and EKF2+heading all get it.
- The velocity NIS of the six iPhone recordings, five of them to score, was compared for two readings of the phone's attitude. The one that is used gave the lower NIS on all six.
- How late the fixes come was measured on the recordings, by how far their course lags behind the turns of the gyroscope. The offsets of five of them, four to score, come from that.
- The version of strapdown before this one, v1, was run on 20 of the 22 for the author's papers (`papers/anom_combined`). Its errors at the recorded fixes were computed there, with every fix and with one fix a minute, to which errors had been added.

| Recording | Used | Fixes moved by, s | Withheld, a fix every 5 s | Withheld, 120 s with fixes, 60 s without |
| --- | --- | ---: | ---: | ---: |
| 2023-08-04_21-47-58 | scored, and a prototype before | -0.65 | 6327 | 2656 |
| 2023-08-06_14-48-05 | scored | -0.60 | 7040 | 2920 |
| 2023-08-09_12-47-42 | scored | -0.65 | 4042 | 1677 |
| 2023-08-09_16-37-41 | tuned on | -0.60 | 1968 | 780 |
| 2024-06-20_16-55-50 | scored | -0.75 | 6615 | 2760 |
| 2025-03-01_15-04-26 | scored | 0.00 | 4268 | 1743 |
| 2025-03-01_16-46-39 | tuned on | 0.00 | 4215 | 1745 |
| 2025-06-08_20-39-13 | left out: its IMU stops after 2.5 minutes | 0.00 | – | – |
| 2025-06-11_20-34-24 | scored | 0.00 | 232 | 60 |
| 2025-06-13_14-55-15 | left out: it is empty | 0.00 | – | – |
| 2025-06-14_21-17-02 | scored | 0.00 | 77 | 16 |
| 2025-06-18_15-09-25 | tuned on | 0.00 | 4101 | 1715 |
| 2025-06-18_16-52-32 | scored | 0.00 | 6236 | 2580 |
| 2025-06-25_10-24-35 | scored | 0.00 | 18032 | 7494 |
| 2025-06-26_19-07-51 | scored | 0.00 | 7154 | 2976 |
| 2025-06-27_11-54-35 | scored | 0.00 | 14119 | 5844 |
| 2025-07-04_17-24-46 | scored, and a prototype before | 0.00 | 4887 | 2040 |
| 2025-07-05_20-59-22 | tuned on | 0.00 | 7117 | 2938 |
| 2025-07-08_14-12-53 | scored | 0.00 | 5224 | 2160 |
| 2025-07-11_13-33-16 | scored | 0.00 | 4673 | 1902 |
| 2025-07-18_23-13-43 | scored | 0.00 | 4324 | 1800 |
| 2025-07-31_23-36-03 | scored | 0.00 | 10664 | 4439 |
| 2025-08-03_18-15-59 | scored | 0.00 | 11818 | 4919 |
| 2025-09-26_19-03-38 | scored | 0.00 | 13107 | 5458 |
| 2025-09-27_12-54-35 | scored | 0.00 | 6412 | 2640 |
| 2025-09-27_18-10-16 | tuned on | 0.00 | 2088 | 841 |
| 2025-09-28_20-23-16 | scored | 0.00 | 9499 | 3958 |
| 2025-11-09_17-34-01 | scored | 0.00 | 7259 | 2950 |
| 2025-11-16_16-08-14 | scored, and a prototype before | 0.00 | 9113 | 3825 |

<!-- tables: end -->

## How to read this

The scored run was made once, on 2026-12-22, and the tables stand as the program wrote them. What
this text says of the results without 2025-06-14_21-17-02 was worked out from the tables afterwards.

### The recording on which one schedule gave no fix

On 2025-06-14_21-17-02 the phone gave only about one fix in 5 s, and these fell beside the times at
which the schedule of a fix every 5 s lets one through. So after the first 2 minutes no filter got
any, and all of them ran on alone for almost 8 minutes. The errors of 14 km and more that strapdown
and fusion-nav have under "Largest of all" are from there. In its second half the phone also states
an accuracy of 600 m and more for its fixes, so a distance from them says little, in outages too.

This was found after the run. By the rules fixed before it the recording counts, so it stays in. On
the other 21 the schedule gave a fix every 5.0 to 5.5 s on average. Leaving it out changes one
verdict, the one over EKF2 in outages, and there strapdown gains from keeping it.

### What the schedules measure

During the first 120 s of every run each filter gets every fix, and nothing counts. So the first
outage begins at 240 s. Where the data of the IMU stop for more than 1 s, every filter starts again.

The errors of a receiver last. A withheld fix shares most of its error with the fixes just before
and after it, so with a fix every 5 s a filter is rewarded for following those errors. The simulated
drives show how much. With tuned noise strapdown is 1.40 m from the withheld fixes, fusion-nav 1.37
m and EKF2 1.73 m, but from the truth they are at 4.15, 4.16 and 4.20 m. Tuning took strapdown from
2.31 to 1.40 m from the fixes, and only from 4.29 to 4.15 m from the truth. For the rivals the gain
from the truth is as small. In outages the errors are far larger than the receiver's, and both
measures nearly agree: within 0.8 m with tuned noise, and within 2.3 m with documented noise, where
strapdown is at 26.1 m from the truth and 28.4 m from the fixes. Those 26.1 m are the lowest with
documented noise, against 34.6 m for fusion-nav and 32.3 m for EKF2, but on 14 of 20 drives against
each, which could be chance: 15 would be rare.

### Where filters got lost

A stretch in which a filter is lost can decide a root mean square (RMS) error and hardly moves the
median. These are the recordings on which a filter has an RMS of more than 20 m with a fix every
5 s, apart from 2025-06-14_21-17-02. The limit was chosen for this list, after the run.

| Recording | Documented noise, RMS in m | Tuned noise, RMS in m |
| --- | --- | --- |
| 2025-03-01_15-04-26 | – | EKF2 22.2, EKF2+heading 22.2 |
| 2025-06-11_20-34-24 | – | EKF2 73.8 |
| 2025-06-18_16-52-32 | – | EKF2+heading 164 |
| 2025-06-25_10-24-35 | EKF2 31.4, EKF2+heading 20.1 | – |
| 2025-06-26_19-07-51 | EKF2 29.3 | – |
| 2025-06-27_11-54-35 | EKF2 164, EKF2+heading 182 | – |
| 2025-08-03_18-15-59 | strapdown 33.5 | EKF2 24.8, EKF2+heading 24.8 |
| 2025-09-26_19-03-38 | EKF2 23.3 | – |
| 2025-11-16_16-08-14 | EKF2 30.8, EKF2+heading 29.7 | EKF2 340, EKF2+heading 435 |

fusion-nav is not in it. In outages every filter runs on alone, so large errors are normal there.
Apart from 2025-06-14_21-17-02, two runs still stand out: strapdown on 2025-08-03_18-15-59 with
documented noise, with a largest error of 3026 m, and EKF2+heading on 2025-11-16_16-08-14 with tuned
noise, with 7628 m.

### Where strapdown is weak

- **2025-08-03_18-15-59:** strapdown got lost here with documented noise. Its RMS error is 33.5 m
  with a fix every 5 s, against 1.83 m for fusion-nav, and 321 m in outages, against 79.1 m. It has
  a large error with tuned noise too: with a fix every 5 s strapdown is off by up to 136 m,
  fusion-nav by up to 16.9 m and EKF2 by up to 260 m. **The cause was found after this run:** the
  heading of the start is so far off that the filter blames a bias of the gyroscope for it. strapdown
  now [searches for the heading](../docs/navigation/unknown-heading.md), and with documented noise has
  1.29 m and 42.6 m here. The tables above are from before that, and this recording had been seen when
  the search was made.
- **2025-09-26_19-03-38** has strapdown far too sure of itself. With tuned noise its NIS is 5.943
  with a fix every 5 s and 4.432 in outages. EKF2 has 3.031 and 2.256 there, fusion-nav 0.022 and
  0.727. **The cause was found after this run:** 16 034 of the 16 506 fixes have an altitude of
  exactly 0, stated to about 10 m. The iPhone had them from the car's receiver, which gives no
  altitude, and the real one was some 680 m higher. Three other iPhone recordings have such fixes too.
  The import now takes these heights as missing. The numbers here are from before that.
- **The heading at rest.** While a vehicle stands still, nothing that strapdown measures shows the
  heading, and it becomes sure of it all the same. Where the heading of the start is far off, as a
  phone's often is, this can raise the errors of a recording. It was known before the run and is not
  repaired. The documentation of `strapdown::Ins` says how large it is.
- **The outlier check.** strapdown leaves out a fix that looks wrong to it. If it is strapdown that
  is wrong, this can make matters worse. A
  [test in the repository](../crates/strapdown-physics/tests/gate_recovery.rs) has a simulated
  drive, with a heading that is far off at the start, on which strapdown does worse with the check
  than without it.
- **One simulated drive of the 20,** with documented noise. The heading of its start is some
  105 degrees off, and strapdown gets lost: its median error is 27.7 m with a fix every 5 s and
  148 m in outages. An earlier form of the outlier check did less harm on it. The present one was
  chosen by its results on the tuning recordings, before the run. EKF2+heading gets lost on this
  drive too, with a fix every 5 s. fusion-nav and EKF2 don't. It is the same fault as on
  2025-08-03_18-15-59, and has the same repair since.

### What favours whom

How the rivals are used here is this project's own reading of their documentation and code.
Corrections are welcome.

- **The other settings** are each filter's defaults, but for what phone data call for. EKF2 uses a
  receiver that states up to 50 m and 5 m/s, where PX4 asks for 3 m and 0.5 m/s, takes the fixes to
  have no delay, and is told that it flies, or its search for the heading would not run. Two
  settings are as the crate has them and not as PX4 does, `EKF2_DELAY_MAX` and `EKF2_GPS_CHECK`.
  fusion-nav's position hold is off, as its guide says for cars, and it is told the gravity at the
  start. [The code for each filter](src/contenders) gives the reasons.
- **The start** favours strapdown and fusion-nav. Both are told the position, the velocity, the
  attitude and how uncertain they are. EKF2 can't be told its tilt. It levels itself, and a run that
  begins in a hard manoeuvre can leave it lost to the end. If it is told a heading, it soon takes it
  to be good to about 17 degrees, where the start says 57.
- **The sensors** are fewer than EKF2 is made for: no filter got a barometer or a magnetometer. Nor
  was any told where the antenna is or when the vehicle stands still.
- **The rate of the fixes** is too low for EKF2. Its authors allow 0.5 s between them, and the 5 s
  schedule gives ten times that. With one a second or fewer it also starts its height afresh at each
  fix.
- **The copy of PX4** in the `ekf2` crate has the error in the Earth's radius that the tie rule is
  for. It makes EKF2 trail when it goes north or south, more so at higher latitudes. PX4 corrected
  it on 2026-10-14, and release 0.2.0 of the crate doesn't have that. EKF2 with the correction was
  not run.
- **The vertical velocity** is one that phones don't give. EKF2 can't be told so, and gets a zero
  with 1.5 times the uncertainty of the other two directions. In a simulation with hills of 5 % that
  changed no horizontal error.
- **Holes in the IMU data** of up to 1 s are bridged. EKF2 has no notion of them, so it is given
  steady motion for that time, and is surer of itself afterwards than it should be.
- **The floors** under the uncertainty of a fix, which fusion-nav and EKF2 have and strapdown
  doesn't, were also tried moving with the GNSS factor, on the tuning recordings. Both rivals got
  worse, so the floors stayed.
- **The offset** of 2023-08-09_12-47-42 was measured on another location file of that recording than
  the one that is imported, whose own lag is too unclear for the rule. Every filter got the same
  fixes.

### The tuning

- **It looked at errors only,** by their median. That measure was chosen for this page, before any
  filter was scored on the 22 recordings for this comparison. What had been seen of them by then is
  listed under [The recordings](#the-recordings). A filter that does best with much noise, as
  fusion-nav does, then says that it is less sure than it need be. Its NIS falls far below 1 (0.106
  in outages, against 0.666 for strapdown), and the verdict counts that against it. A tuning that
  looked at the NIS too could have ended otherwise. With a fix every 5 s strapdown's own NIS, 0.229,
  is far from 1 as well.
- **One set of factors serves both schedules.** strapdown paid for that: tuning took its median from
  1.26 to 0.58 m with a fix every 5 s, but from 12.3 to 14.5 m in outages, where it is higher on 15
  of the 22. By the median both rivals got better in both.
- **Some values are near the edge** of the range from 0.1 to 10, so better ones may lie outside. The
  accelerometer noise of strapdown and fusion-nav is 8.17 times the documented one. For EKF2 the
  walk of the accelerometer bias is 8.88 times and that of the gyroscope bias 0.15 times.
- **One value of EKF2 is outside what PX4 documents:** `EKF2_ACC_B_NOISE` is 0.0266 m/s³, and PX4's
  range ends at 0.01.
- **64 sets are a coarse search.** For EKF2 the best one was well ahead of the next, 6.21 against
  7.31 m, so there may be better ones between those that were tried.

### NIS and "Not valid"

The three don't work out their NIS alike. EKF2's leaves out how the errors along different axes go
together, and the height, because that starts afresh at each fix. fusion-nav's is taken before the
filter widens the noise of a fix for errors that last. A fix to which a rival was reset has no NIS.
On the simulated drives the first two fixes that EKF2 got after each outage had none either.
strapdown's counts every fix, also those that its outlier check left out. The first three fixes
after each outage make up only 0.9 % of strapdown's summed NIS on those drives, and 1.8 % of
fusion-nav's. On the recordings this wasn't measured.

"Not valid" means something else for each filter. fusion-nav says it when its own uncertainty is
above 5 m, which it always is with a receiver that states 8 m. EKF2 says it when it has used no
position or velocity for about 5 s, however sure it is. So a high share is not a high error.

### Running it yourself

[`AGENTS.md`](../AGENTS.md) says what it takes to build the program. From the root of the
repository, this runs all filters on the recording that is shipped here, with documented noise and a
fix every 5 s:

```bash
cargo run --release -p strapdown-cli -- import --from table --stamps start --fix-offset-s 0.805 \
  crates/strapdown-cli/tests/fixtures/test_data.csv -o target/test_data.mcap
cd benchmarks
cargo run --release -- ../target/test_data.mcap
```

With `--outage 120 60` it withholds fixes in outages instead. The recording is one of the five that
were tuned on, as a table of 1 s averages. With a fix every 5 s both rivals have lower errors on it
than strapdown. The tuning and the simulated drives can't be run without the other recordings yet.
