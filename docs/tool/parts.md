# Sensors by their name

A config can name a sensor instead of its numbers: `imu = "bmi088"`. `strapdown parts` lists those that are built in, with their
output rates, bandwidths, ranges, noise and prices, and says which datasheet the numbers are from and in which conditions they hold:

```bash
cargo run --release -p strapdown-cli -- parts
```

This is the table of the gyroscopes, and there is one for each kind of sensor:

```text
name             grade  rate Hz  bandwidth Hz  range °/s  noise mdps/√Hz  bias °/h           price
lsm6dso       consumer     6664          1442       2000             3.8         -        < 10 USD
icm20602      consumer     8000           250       2000               4         -        < 10 USD
icm20649      consumer     9000           197       4000            17.5         -        < 10 USD
icm20689      consumer     8000           250       2000               6         -      10-100 USD
icm42688p     consumer    32000          3979       2000             2.8         -        < 10 USD
bmi055        consumer     2000           230       2000              14         -        < 10 USD
bmi088        consumer     2000           532       2000              14         -        < 10 USD
adis16448   industrial    819.2           330       1000              11      14.5               -
adis16470   industrial     2000           550       2000           5.667         8    100-1000 USD
adis16495     tactical     4250           550        450             2.2       1.6  1000-10000 USD
consumer      consumer        -             -       2000               5        10               -
industrial  industrial        -             -       2000           3.333         5               -
tactical      tactical        -             -       1000           1.667       0.5               -
navigation  navigation        -             -       1000         0.03333     0.001               -
strategic    strategic        -             -       1000        0.008333    0.0001               -
```

A dash is a number that the datasheet doesn't state. The last five are [typical ones of a grade](../simulator.md#grades-of-imu), which nobody
sells. The price is that of one piece, to a power of ten. It is only as good as the day on which somebody looked it up.

`--json parts.json` writes everything to a file, for a program that chooses parts. There, what isn't stated is `null`, and `not_stated` lists
its keys.

## Your own

Describe a sensor in a TOML file, in the units of its datasheet:

```toml
[[imu]]
name = "my-imu"
source = "data sheet rev. B, table 2"
conditions = "25 °C"
grade = "industrial"

[imu.accel]
max_rate_hz = 2000
range_g = 16
noise_ug_per_sqrt_hz = 60
bias_instability_ug = 20

[imu.gyro]
max_rate_hz = 2000
range_deg_s = 500
angular_random_walk_deg_per_sqrt_h = 0.2
bias_instability_deg_h = 3
```

[`examples/parts.toml`](https://github.com/jbrodovsky/strapdown-rs/blob/main/examples/parts.toml) has every key, and a GNSS receiver, a barometer
and a magnetometer. Then name the file in a [scenario](simulate.md#the-scenario) or in the [config of a replay](replay.md#the-config), and the
sensor as if it were built in:

```toml
parts = "my-parts.toml"     # above the first section

[sensors]
imu = "my-imu"
gnss = { model = "my-receiver" }

[[estimator]]
kind = "ekf"
imu = "my-imu"
```

`strapdown parts my-parts.toml` lists yours, too.

## What a file doesn't say

**Leave out what you don't know.** Nothing is filled in without a word:

| What is missing | What happens |
|---|---|
| anything | `strapdown parts` shows a dash, and the JSON lists its key |
| the noise, or the `rate_hz` of a sensor that isn't an IMU | a config that names the part is refused |
| a range | nothing is too much for the sensor, and a warning says so |
| how the bias of an IMU moves | it stays the same in a simulation. An estimator takes its usual [walks](../navigation/filter.md#the-noise-of-the-sensors). A warning says so |

A datasheet of a cheap IMU says nothing about its bias in a run. [Measure it](noise.md), and put it in as `bias_instability_ug`,
`bias_walk_ug_per_sqrt_s` and those of the gyroscope.

**The part in a simulation is one that somebody has calibrated.** Its offsets, scale errors and misalignments are in the list so that you can
compare parts, and are not simulated. Nor are its rate and its bandwidth: `imu_interval_s` sets how often an IMU is read. The biases at the
start are those of [`[start]`](simulate.md#the-scenario).
