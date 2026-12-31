//! The sensors of a simulated flight, through the public interface.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use rand_chacha::ChaCha12Rng;
use rand_core::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::uom::si::f64::{
    Acceleration, Angle, Length, MagneticFluxDensity, MassDensity, Pressure, ThermodynamicTemperature, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, length, magnetic_flux_density, mass_density, pressure,
    thermodynamic_temperature, time, velocity,
};
use strapdown::{
    AccelBiasWalk, Air, Body, FixVelocity, Geodetic, GyroBiasWalk, ImuId, ImuIncrement, LatitudeLongitude,
    LinearVelocity, Micros, NavError, Ned, RollPitchHeading, Rot, SensorEvent, SensorSample, SensorSource, SourceId,
    Vec3, standard_atmosphere,
};
use strapdown_physics::{
    AirRelative, AirspeedErrors, BaroErrors, BodyState, GnssErrors, ImuErrors, MagErrors, PrescribedMotion,
    RangeErrors, ReadingErrors, Seed, SensorErrors, SensorSuite, SimulatedSensors, Truth, Weave,
};

/// The time between two calls of `sample` in microseconds: that of a simulator with steps of 1 ms.
const TICK: usize = 1_000;
const IMU_INTERVAL: Micros = Micros(10_000);
const SECOND: Micros = Micros(1_000_000);

fn pascals(number: f64) -> Pressure {
    Pressure::new::<pressure::pascal>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn microteslas(number: f64) -> MagneticFluxDensity {
    MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(number)
}

fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

fn place() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        meters(100.0),
    )
    .unwrap()
}

/// An IMU with every kind of error.
fn imu_errors() -> ImuErrors {
    ImuErrors {
        accel_bias_walk: AccelBiasWalk::per_root_second::<acceleration::meter_per_second_squared>(1e-3),
        gyro_bias_walk: GyroBiasWalk::per_root_second::<angular_velocity::radian_per_second>(1e-4),
        ..ImuErrors::bmi088()
    }
}

fn gnss_errors() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [1.5, 2.0, 3.0].map(meters),
        velocity_ned: [0.1, 0.15, 0.2].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(100_000),
        first_at: Micros(4_000),
        lever_arm: Vec3::forward_right_down::<length::meter>(0.3, 0.1, -0.2),
        lasting: None,
        gaps: None,
    }
}

fn baro_errors() -> BaroErrors {
    BaroErrors {
        noise: pascals(2.0),
        bias: pascals(30.0),
        bias_time_constant: seconds(600.0),
        limit: pascals(125_000.0),
        interval: Micros(20_000),
        first_at: Micros(3_000),
        delay: Micros(12_000),
    }
}

fn mag_errors() -> MagErrors {
    MagErrors {
        noise: microteslas(0.5),
        bias: microteslas(2.0),
        bias_time_constant: seconds(3_600.0),
        limit: microteslas(4_900.0),
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(5_000),
    }
}

fn airspeed_errors() -> AirspeedErrors {
    AirspeedErrors {
        noise: pascals(3.0),
        bias: pascals(5.0),
        bias_time_constant: seconds(300.0),
        limit: pascals(4_000.0),
        interval: Micros(10_000),
        first_at: Micros(0),
        delay: Micros(0),
    }
}

fn range_errors() -> RangeErrors {
    RangeErrors {
        noise: meters(0.03),
        bias: meters(0.02),
        bias_time_constant: seconds(60.0),
        limit: meters(200.0),
        interval: Micros(50_000),
        first_at: Micros(7_000),
        delay: Micros(40_000),
    }
}

/// Every sensor there is.
fn every_sensor() -> SensorErrors {
    SensorErrors {
        gnss: Some(gnss_errors()),
        gnss_delay: Micros(120_000),
        baro: Some(baro_errors()),
        mag: Some(mag_errors()),
        airspeed: Some(airspeed_errors()),
        range: Some(range_errors()),
        ..SensorErrors::new(imu_errors())
    }
}

/// Every sensor there is, and none has a bias that drifts.
fn without_bias() -> SensorErrors {
    SensorErrors {
        baro: Some(BaroErrors {
            bias: pascals(0.0),
            ..baro_errors()
        }),
        mag: Some(MagErrors {
            bias: microteslas(0.0),
            ..mag_errors()
        }),
        airspeed: Some(AirspeedErrors {
            bias: pascals(0.0),
            ..airspeed_errors()
        }),
        range: Some(RangeErrors {
            bias: meters(0.0),
            ..range_errors()
        }),
        ..every_sensor()
    }
}

/// The four sensors that aren't an IMU or a receiver, without any error. Each measures at every whole second.
fn exact() -> SensorErrors {
    let (first_at, interval, delay) = (Micros(0), SECOND, Micros(0));
    SensorErrors {
        baro: Some(BaroErrors {
            noise: pascals(0.0),
            bias: pascals(0.0),
            first_at,
            interval,
            delay,
            ..baro_errors()
        }),
        mag: Some(MagErrors {
            noise: microteslas(0.0),
            bias: microteslas(0.0),
            first_at,
            interval,
            delay,
            ..mag_errors()
        }),
        airspeed: Some(AirspeedErrors {
            noise: pascals(0.0),
            bias: pascals(0.0),
            first_at,
            interval,
            delay,
            ..airspeed_errors()
        }),
        range: Some(RangeErrors {
            noise: meters(0.0),
            bias: meters(0.0),
            first_at,
            interval,
            delay,
            ..range_errors()
        }),
        ..SensorErrors::new(ImuErrors::perfect())
    }
}

/// A body at `place` with this attitude and this velocity through the air, which stands still.
fn body(attitude: RollPitchHeading, through_air: Vec3<Body, LinearVelocity>) -> Truth {
    let to_ecef = place().ned_to_ecef() * Rot::<Body, Ned>::from_roll_pitch_heading(attitude);
    Truth {
        state: BodyState {
            position: place().to_ecef(),
            velocity: to_ecef * through_air,
            attitude: to_ecef,
            rate: Vec3::zeros(),
        },
        air: AirRelative {
            velocity: through_air,
            air: standard_atmosphere(place().height()).unwrap(),
        },
        magnetic_field: Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0),
        height_above_ground: meters(50.0),
        is_local: false,
    }
}

/// A body that flies level to the north at 20 m/s.
fn level() -> Truth {
    body(
        RollPitchHeading::default(),
        Vec3::forward_right_down::<velocity::meter_per_second>(20.0, 0.0, 0.0),
    )
}

fn turned(roll: f64, pitch: f64, heading: f64) -> RollPitchHeading {
    RollPitchHeading {
        roll: Angle::new::<angle::degree>(roll),
        pitch: Angle::new::<angle::degree>(pitch),
        heading: Angle::new::<angle::degree>(heading),
    }
}

/// The motion of the flights below, which weaves and rolls.
fn motion() -> PrescribedMotion<Weave> {
    PrescribedMotion::new(place(), Weave::default())
}

/// What the sensors see `time` into the flight, in this wind.
fn in_flight(time: Micros, wind: Vec3<Ned, LinearVelocity>) -> Truth {
    let state = motion().truth(time);
    let here = Geodetic::from_ecef(&state.position).unwrap();
    let relative_to_air = state.velocity - here.ned_to_ecef() * wind;
    Truth {
        state: BodyState {
            position: state.position,
            velocity: state.velocity,
            attitude: state.attitude,
            rate: motion().angular_rate(time),
        },
        air: AirRelative {
            velocity: state.attitude.inverse() * relative_to_air,
            air: standard_atmosphere(here.height()).unwrap(),
        },
        magnetic_field: Vec3::north_east_down::<magnetic_flux_density::microtesla>(21.0, 1.5, 43.0),
        height_above_ground: here.height(),
        is_local: false,
    }
}

/// What an ideal IMU reports at `time`, if an interval ends there.
fn increment(time: Micros) -> Option<ImuIncrement> {
    let start = time.since(IMU_INTERVAL)?;
    let is_end = start.0.is_multiple_of(IMU_INTERVAL.0);
    is_end.then(|| motion().increment(start, time))
}

/// Every event that is available within the first `duration` of the flight, with the time of the call after
/// which it was given.
fn fly_in(wind: Vec3<Ned, LinearVelocity>, errors: &SensorErrors, duration: Micros) -> Vec<(Micros, SensorEvent)> {
    let mut suite = SensorSuite::new(*errors, Seed::single(5)).unwrap();
    let mut given = Vec::new();
    for time in (0..=duration.0).step_by(TICK).map(Micros) {
        suite.sample(time, &in_flight(time, wind), increment(time)).unwrap();
        given.extend(suite.by_ref().map(|event| (time, event)));
    }
    given
}

fn fly(errors: &SensorErrors, duration: Micros) -> Vec<SensorEvent> {
    let given = fly_in(Vec3::zeros(), errors, duration);
    given.into_iter().map(|(_, event)| event).collect()
}

/// The kinds of sensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Imu,
    Gnss,
    Baro,
    Mag,
    Airspeed,
    Range,
}

fn kind(event: &SensorEvent) -> Kind {
    match event.sample {
        SensorSample::Imu(_) => Kind::Imu,
        SensorSample::Gnss(_) => Kind::Gnss,
        SensorSample::Baro(_) => Kind::Baro,
        SensorSample::Mag(_) => Kind::Mag,
        SensorSample::Airspeed(_) => Kind::Airspeed,
        SensorSample::Range(_) => Kind::Range,
        _ => panic!("{event:?} is from no sensor of the suite"),
    }
}

/// What a sensor of `kind` read, one number for each axis, and the noise that it states. Both in SI units.
fn reading(event: &SensorEvent) -> (Vec<f64>, f64) {
    match event.sample {
        SensorSample::Baro(sample) => (vec![sample.pressure.value], sample.sigma.value),
        SensorSample::Mag(sample) => (sample.field.si().iter().copied().collect(), sample.sigma.value),
        SensorSample::Airspeed(sample) => (vec![sample.dynamic_pressure.value], sample.sigma.value),
        SensorSample::Range(sample) => (vec![sample.distance.value], sample.sigma.value),
        _ => panic!("{event:?} is no reading"),
    }
}

/// The one event of `kind` that sensors with `errors` give at time 0.
fn first(errors: &SensorErrors, kind_wanted: Kind, truth: &Truth) -> Option<SensorEvent> {
    let mut suite = SensorSuite::new(*errors, Seed::single(0)).unwrap();
    suite.sample(Micros(0), truth, None).unwrap();
    suite.find(|event| kind(event) == kind_wanted)
}

/// What an exact sensor of `kind` reads, in SI units.
fn exact_reading(kind: Kind, truth: &Truth) -> Option<Vec<f64>> {
    first(&exact(), kind, truth).map(|event| reading(&event).0)
}

fn assert_near(found: f64, expected: f64, relative: f64) {
    assert!((found / expected - 1.0).abs() < relative, "{found} is not {expected}");
}

fn mean(numbers: &[f64]) -> f64 {
    numbers.iter().sum::<f64>() / numbers.len() as f64
}

/// The mean product of each number's distance from the mean with that of the number `lag` places on.
fn covariance(numbers: &[f64], lag: usize) -> f64 {
    let mean = mean(numbers);
    let pairs = numbers.iter().zip(&numbers[lag..]);
    let products: Vec<_> = pairs.map(|(a, b)| (a - mean) * (b - mean)).collect();
    self::mean(&products)
}

const READING_KINDS: [Kind; 4] = [Kind::Baro, Kind::Mag, Kind::Airspeed, Kind::Range];

/// The readings of every axis of the sensor of `kind` in `events`, in SI units.
fn axes(events: &[SensorEvent], kind_wanted: Kind) -> Vec<Vec<f64>> {
    let mut axes = Vec::new();
    for event in events.iter().filter(|event| kind(event) == kind_wanted) {
        add_reading(&mut axes, event);
    }
    axes
}

/// Adds what `event` reads to the readings of each axis.
fn add_reading(axes: &mut Vec<Vec<f64>>, event: &SensorEvent) {
    let (numbers, _) = reading(event);
    axes.resize(numbers.len(), Vec::new());
    for (axis, number) in axes.iter_mut().zip(numbers) {
        axis.push(number);
    }
}

/// The readings of every axis of each of the [`READING_KINDS`], in SI units, from this many calls. They take much
/// less memory than the events.
fn many_readings(errors: &SensorErrors, seed: u64, interval: Micros, calls: usize) -> [Vec<Vec<f64>>; 4] {
    let mut suite = SensorSuite::new(*errors, Seed::single(seed)).unwrap();
    let mut readings = [const { Vec::new() }; 4];
    let times = (0..).step_by(usize::try_from(interval.0).unwrap()).map(Micros);
    for time in times.take(calls) {
        suite.sample(time, &level(), None).unwrap();
        for event in suite.by_ref() {
            let index = READING_KINDS.iter().position(|wanted| *wanted == kind(&event));
            if let Some(index) = index {
                add_reading(&mut readings[index], &event);
            }
        }
    }
    readings
}

#[test]
fn the_same_seed_gives_the_same_events() {
    let run = |seed| {
        let mut suite = SensorSuite::new(every_sensor(), Seed::single(seed)).unwrap();
        suite.sample(IMU_INTERVAL, &level(), increment(IMU_INTERVAL)).unwrap();
        suite.sample(SECOND, &level(), None).unwrap();
        suite.collect::<Vec<_>>()
    };
    assert_eq!(run(7), run(7));
    let (first, other) = (run(7), run(8));
    // An IMU sample, what the five others measured at the first call, and the airspeed at the second. The rest of
    // that is still on its way.
    assert_eq!((first.len(), other.len()), (7, 7));
    assert!(first.iter().zip(&other).all(|(a, b)| a.sample != b.sample));
}

#[test]
fn a_second_call_at_the_same_time_measures_nothing() {
    let mut once = SensorSuite::new(every_sensor(), Seed::single(5)).unwrap();
    let mut twice = once.clone();
    let events = |suite: &mut SensorSuite, calls| {
        let mut events = Vec::new();
        for time in (0..=SECOND.0).step_by(TICK).map(Micros) {
            suite.sample(time, &level(), increment(time)).unwrap();
            for _ in 1..calls {
                suite.sample(time, &level(), None).unwrap();
            }
            events.extend(suite.by_ref());
        }
        events
    };
    assert_eq!(events(&mut twice, 2), events(&mut once, 1));
}

#[test]
fn adding_a_sensor_leaves_the_numbers_of_the_others_unchanged() {
    let all = fly(&every_sensor(), SECOND);
    for added in [Kind::Gnss, Kind::Baro, Kind::Mag, Kind::Airspeed, Kind::Range] {
        let mut errors = every_sensor();
        match added {
            Kind::Gnss => errors.gnss = None,
            Kind::Baro => errors.baro = None,
            Kind::Mag => errors.mag = None,
            Kind::Airspeed => errors.airspeed = None,
            Kind::Range => errors.range = None,
            Kind::Imu => panic!("a suite always has an IMU"),
        }
        let others: Vec<_> = all.iter().filter(|event| kind(event) != added).copied().collect();
        assert!(others.len() < all.len(), "{added:?} gave nothing");
        assert_eq!(fly(&errors, SECOND), others, "{added:?} changes another");
    }
}

#[test]
fn spare_imus_measure_at_the_same_times_with_errors_of_their_own() {
    let errors = |spare_imus| SensorErrors {
        spare_imus,
        ..every_sensor()
    };
    let without = fly(&every_sensor(), SECOND);
    let with = fly(&errors([Some(imu_errors()); 2]), SECOND);
    let of_imu = |number| -> Vec<_> {
        with.iter()
            .filter_map(|event| match event.sample {
                SensorSample::Imu(increment) if number == 0 => Some((event.measured_at, increment)),
                SensorSample::SpareImu(spare) if spare.imu == ImuId(number) => {
                    Some((event.measured_at, spare.increment))
                }
                _ => None,
            })
            .collect()
    };
    let [first, second, third] = [0, 1, 2].map(of_imu);
    assert_eq!(first.len(), 100);
    for (one, other) in [(&first, &second), (&first, &third), (&second, &third)] {
        assert_eq!(one.len(), other.len());
        assert!(
            one.iter()
                .zip(other)
                .all(|(one, other)| one.0 == other.0 && one.1 != other.1)
        );
    }
    let is_spare = |event: &&SensorEvent| matches!(event.sample, SensorSample::SpareImu(_));
    let others: Vec<_> = with.iter().filter(|event| !is_spare(event)).copied().collect();
    assert_eq!(others, without, "the spare ones change nothing of the others");
    // The second spare one is the same whether the first is there or not.
    let alone = fly(&errors([None, Some(imu_errors())]), SECOND);
    let alone: Vec<_> = alone.iter().filter(is_spare).copied().collect();
    let expected: Vec<_> = with.iter().filter(is_spare).skip(1).step_by(2).copied().collect();
    assert_eq!(alone, expected);
}

/// Two sensors with one random stream between them would have the same noise. The streams of the same seed that
/// others use are taken too: 0 by the gusts, and 3 by the errors of a filter's start.
#[test]
fn no_two_sensors_share_their_random_numbers() {
    // With these errors, the first that each sensor reports is off by the first number of its stream.
    let one = GnssErrors {
        position_ned: [1.0; 3].map(meters),
        lever_arm: Vec3::zeros(),
        first_at: Micros(0),
        ..gnss_errors()
    };
    let imu = ImuErrors {
        accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(1.0),
        ..ImuErrors::perfect()
    };
    let errors = SensorErrors {
        imu,
        spare_imus: [Some(imu); 2],
        gnss: Some(one),
        ..only_bias()
    };
    let truth = level();
    let still = ImuIncrement {
        angle: Vec3::zeros(),
        velocity: Vec3::zeros(),
        interval: SECOND,
    };
    let mut suite = SensorSuite::new(errors, Seed::single(0)).unwrap();
    suite.sample(Micros(0), &truth, Some(still)).unwrap();
    let of_others = [0, 3].map(|stream| {
        let mut rng = ChaCha12Rng::seed_from_u64(0);
        rng.set_stream(stream);
        StandardNormal.sample(&mut rng)
    });
    let first_numbers: Vec<f64> = suite
        .map(|event| match event.sample {
            SensorSample::Imu(sample) => sample.velocity.si().x,
            SensorSample::SpareImu(sample) => sample.increment.velocity.si().x,
            SensorSample::Gnss(fix) => {
                let error = place().ned_to_ecef().inverse() * (fix.position - truth.state.position);
                error.si().x
            }
            _ => {
                let kind = kind(&event);
                let spread = SPREADS[READING_KINDS.iter().position(|other| *other == kind).unwrap()];
                (reading(&event).0[0] - exact_reading(kind, &truth).unwrap()[0]) / spread
            }
        })
        .chain(of_others)
        .collect();
    assert_eq!(first_numbers.len(), 10);
    for (index, number) in first_numbers.iter().enumerate() {
        assert!(number.abs() < 5.0);
        let others = &first_numbers[index + 1..];
        assert!(
            others.iter().all(|other| (other - number).abs() > 1e-3),
            "{first_numbers:?}"
        );
    }
}

/// The IMU and the receiver are those of [`SimulatedSensors`], number for number.
#[test]
fn the_imu_and_the_receiver_are_those_of_prescribed_motion() {
    let mut simulated = SimulatedSensors::new(
        motion(),
        imu_errors(),
        IMU_INTERVAL,
        Some(gnss_errors()),
        SECOND,
        Seed::single(5),
    )
    .unwrap();
    let mut expected = Vec::new();
    while let Ok(Some(event)) = simulated.next() {
        expected.push(event);
    }
    assert_eq!(expected.len(), 110);
    let errors = SensorErrors {
        gnss: Some(gnss_errors()),
        ..SensorErrors::new(imu_errors())
    };
    assert_eq!(fly(&errors, SECOND), expected);
}

#[test]
fn the_noise_of_each_sensor_has_its_stated_size() {
    // The slowest of them measures 100 000 times.
    let readings = many_readings(&without_bias(), 1, IMU_INTERVAL, 500_000);
    for (kind_checked, axes) in READING_KINDS.into_iter().zip(readings) {
        let truth = exact_reading(kind_checked, &level()).unwrap();
        let (_, sigma) = reading(&first(&without_bias_at_once(), kind_checked, &level()).unwrap());
        assert_eq!(axes.len(), truth.len());
        for (axis, truth) in axes.iter().zip(truth) {
            assert!(axis.len() >= 99_999, "{kind_checked:?}: {}", axis.len());
            assert_near(covariance(axis, 0).sqrt(), sigma, 0.02);
            // The mean of so many is good to a few hundredths of their deviation.
            assert!((mean(axis) - truth).abs() < 0.02 * sigma, "{kind_checked:?}");
            // One says nothing about the next.
            assert!((covariance(axis, 1) / (sigma * sigma)).abs() < 0.02, "{kind_checked:?}");
        }
    }
    let sigma_of = |kind| reading(&first(&without_bias_at_once(), kind, &level()).unwrap()).1;
    assert_eq!(READING_KINDS.map(sigma_of), [2.0, 0.5e-6, 3.0, 0.03]);
}

/// [`exact`], but with noise.
fn without_bias_at_once() -> SensorErrors {
    let exact = exact();
    SensorErrors {
        baro: exact.baro.map(|errors| BaroErrors {
            noise: baro_errors().noise,
            ..errors
        }),
        mag: exact.mag.map(|errors| MagErrors {
            noise: mag_errors().noise,
            ..errors
        }),
        airspeed: exact.airspeed.map(|errors| AirspeedErrors {
            noise: airspeed_errors().noise,
            ..errors
        }),
        range: exact.range.map(|errors| RangeErrors {
            noise: range_errors().noise,
            ..errors
        }),
        ..exact
    }
}

/// [`exact`], but each sensor has a bias with a time constant of 2 s.
fn only_bias() -> SensorErrors {
    let bias_time_constant = seconds(2.0);
    let exact = exact();
    SensorErrors {
        baro: exact.baro.map(|errors| BaroErrors {
            bias: pascals(30.0),
            bias_time_constant,
            ..errors
        }),
        mag: exact.mag.map(|errors| MagErrors {
            bias: microteslas(2.0),
            bias_time_constant,
            ..errors
        }),
        airspeed: exact.airspeed.map(|errors| AirspeedErrors {
            bias: pascals(5.0),
            bias_time_constant,
            ..errors
        }),
        range: exact.range.map(|errors| RangeErrors {
            bias: meters(0.02),
            bias_time_constant,
            ..errors
        }),
        ..exact
    }
}

/// The spread of each bias in [`only_bias`], in SI units, in the order of [`READING_KINDS`].
const SPREADS: [f64; 4] = [30.0, 2e-6, 5.0, 0.02];

#[test]
fn a_bias_drifts_with_its_spread_and_its_time_constant() {
    let readings = many_readings(&only_bias(), 2, SECOND, 100_000);
    for ((kind_checked, spread), axes) in READING_KINDS.into_iter().zip(SPREADS).zip(readings) {
        for axis in axes {
            assert_eq!(axis.len(), 100_000);
            let variance = covariance(&axis, 0);
            assert_near(variance.sqrt(), spread, 0.02);
            // After half a time constant, exp(-1/2) of a bias is left.
            assert_near(covariance(&axis, 1) / variance, (-0.5_f64).exp(), 0.02);
        }
        // The stated deviation is that of the noise, of which there is none here.
        assert_eq!(reading(&first(&only_bias(), kind_checked, &level()).unwrap()).1, 0.0);
    }
}

/// A bias has its spread from the first reading on, not only after a few time constants.
#[test]
fn a_bias_is_there_from_the_start() {
    for (kind_checked, spread) in READING_KINDS.into_iter().zip(SPREADS) {
        let readings: Vec<_> = (0..10_000)
            .map(|seed| {
                let mut suite = SensorSuite::new(only_bias(), Seed::single(seed)).unwrap();
                suite.sample(Micros(0), &level(), None).unwrap();
                suite.find(|event| kind(event) == kind_checked).unwrap()
            })
            .collect();
        for axis in axes(&readings, kind_checked) {
            assert_near(covariance(&axis, 0).sqrt(), spread, 0.03);
        }
    }
}

#[test]
fn a_delayed_fix_keeps_the_time_at_which_it_was_measured() {
    let with_delay = |gnss_delay| {
        let errors = SensorErrors {
            gnss: Some(gnss_errors()),
            gnss_delay,
            ..SensorErrors::new(imu_errors())
        };
        let mut given = fly_in(Vec3::zeros(), &errors, SECOND);
        given.retain(|(_, event)| kind(event) == Kind::Gnss);
        given
    };
    let (at_once, late) = (with_delay(Micros(0)), with_delay(Micros(250_000)));
    // They are measured at 4 ms and every 100 ms from then on. The eighth of the late ones is available at 954 ms,
    // and the ninth would be at 1054 ms.
    assert_eq!((at_once.len(), late.len()), (10, 8));
    for (index, ((_, prompt), (given_at, late))) in (0_u64..).zip(at_once.iter().zip(&late)) {
        assert_eq!(late.measured_at, Micros(4_000 + index * 100_000));
        assert_eq!(late.available_at, Micros(late.measured_at.0 + 250_000));
        assert_eq!(*given_at, late.available_at);
        // It says where the antenna was when it was measured.
        assert_eq!((late.measured_at, late.sample), (prompt.measured_at, prompt.sample));
    }
}

#[test]
fn events_come_when_they_are_available_the_oldest_first_of_those_at_one_time() {
    let errors = SensorErrors {
        gnss_delay: Micros(126_000),
        ..every_sensor()
    };
    let given = fly_in(Vec3::zeros(), &errors, SECOND);
    for (given_at, event) in &given {
        assert_eq!(*given_at, event.available_at, "{event:?}");
    }
    let order = |(_, event): &(Micros, SensorEvent)| (event.available_at, event.measured_at, kind(event) != Kind::Imu);
    assert!(given.is_sorted_by_key(order));
    let delays = [
        (Kind::Imu, 0),
        (Kind::Gnss, 126_000),
        (Kind::Baro, 12_000),
        (Kind::Mag, 5_000),
        (Kind::Airspeed, 0),
        (Kind::Range, 40_000),
    ];
    for (kind_checked, delay) in delays {
        let mut events = given.iter().filter(|(_, event)| kind(event) == kind_checked).peekable();
        assert!(events.peek().is_some());
        assert!(events.all(|(_, event)| event.available_at.since(event.measured_at) == Some(Micros(delay))));
    }
    // The airspeed shares its time with each of the 100 IMU samples, and so do the 9 fixes from 130 to 930 ms.
    assert_eq!(given.windows(2).filter(|pair| pair[0].0 == pair[1].0).count(), 109);
}

#[test]
fn wind_changes_the_airspeed_and_not_the_gnss_velocity() {
    let errors = SensorErrors {
        gnss: Some(gnss_errors()),
        airspeed: exact().airspeed,
        ..SensorErrors::new(ImuErrors::perfect())
    };
    // The flight begins towards the north-east, and the wind comes from there.
    let wind = Vec3::north_east_down::<velocity::meter_per_second>(-6.0, -6.0, 0.0);
    let (calm, windy) = (fly(&errors, SECOND), {
        let given = fly_in(wind, &errors, SECOND);
        given.into_iter().map(|(_, event)| event).collect::<Vec<_>>()
    });
    let of_kind = |events: &[SensorEvent], wanted| {
        let mut events = events.to_vec();
        events.retain(|event| kind(event) == wanted);
        events
    };
    let fixes = of_kind(&calm, Kind::Gnss);
    assert_eq!(fixes.len(), 10);
    assert!(fixes.iter().all(|event| matches!(
        event.sample,
        SensorSample::Gnss(fix) if matches!(fix.velocity, FixVelocity::Full { .. })
    )));
    assert_eq!(of_kind(&windy, Kind::Gnss), fixes);
    let (calm, windy) = (axes(&calm, Kind::Airspeed), axes(&windy, Kind::Airspeed));
    assert_eq!(calm[0].len(), 2);
    for (calm, windy) in calm[0].iter().zip(&windy[0]) {
        assert!(windy > &(1.4 * calm), "{windy} Pa in the wind and {calm} Pa without");
    }
}

#[test]
fn the_barometer_reads_the_static_pressure() {
    // Neither the attitude nor the airspeed changes it.
    for truth in [
        level(),
        body(
            turned(40.0, -30.0, 200.0),
            Vec3::forward_right_down::<velocity::meter_per_second>(60.0, 5.0, 5.0),
        ),
    ] {
        let expected = standard_atmosphere(meters(100.0)).unwrap().pressure;
        assert_eq!(exact_reading(Kind::Baro, &truth), Some(vec![expected.value]));
    }
}

#[test]
fn the_magnetometer_reads_the_field_along_the_body_axes() {
    let read = |attitude| {
        let mut truth = body(attitude, Vec3::zeros());
        truth.magnetic_field = Vec3::north_east_down::<magnetic_flux_density::microtesla>(20.0, 5.0, 40.0);
        exact_reading(Kind::Mag, &truth).unwrap()
    };
    let cases = [
        (turned(0.0, 0.0, 0.0), [20.0, 5.0, 40.0]),
        // Heading east, the right side is to the south.
        (turned(0.0, 0.0, 90.0), [5.0, -20.0, 40.0]),
        // With the nose straight up, its belly is to the north.
        (turned(0.0, 90.0, 0.0), [-40.0, 5.0, 20.0]),
        // On its right side, that side is down and the belly to the west.
        (turned(90.0, 0.0, 0.0), [20.0, 40.0, -5.0]),
    ];
    for (attitude, expected) in cases {
        for (found, expected) in read(attitude).into_iter().zip(expected) {
            assert!((found - expected * 1e-6).abs() < 1e-18, "{found} T at {attitude:?}");
        }
    }
}

#[test]
fn the_airspeed_sensor_reads_the_dynamic_pressure_from_ahead() {
    let read = |forward, right, down| {
        let velocity = Vec3::forward_right_down::<velocity::meter_per_second>(forward, right, down);
        let mut truth = body(RollPitchHeading::default(), velocity);
        truth.air.air = Air {
            density: MassDensity::new::<mass_density::kilogram_per_cubic_meter>(1.2),
            ..truth.air.air
        };
        exact_reading(Kind::Airspeed, &truth).unwrap()
    };
    assert_eq!(read(20.0, 0.0, 0.0), [0.5 * 1.2 * 20.0 * 20.0]);
    // What comes from the side or from below isn't measured, nor is what comes from behind.
    assert_eq!(read(20.0, 7.0, -3.0), read(20.0, 0.0, 0.0));
    assert_eq!(read(-20.0, 0.0, 0.0), [0.0]);
    // Near zero, the noise shows on both sides.
    let mut suite = SensorSuite::new(without_bias(), Seed::single(3)).unwrap();
    let standing = body(RollPitchHeading::default(), Vec3::zeros());
    let mut events = Vec::new();
    for index in 0..1_000_u64 {
        suite.sample(Micros(index * 10_000), &standing, None).unwrap();
        events.extend(suite.by_ref());
    }
    let readings = &axes(&events, Kind::Airspeed)[0];
    assert!(readings.iter().filter(|reading| **reading < 0.0).count() > 400);
}

#[test]
fn the_range_finder_looks_along_the_down_axis() {
    let read = |attitude, height| {
        let mut truth = body(attitude, Vec3::zeros());
        truth.height_above_ground = meters(height);
        exact_reading(Kind::Range, &truth).map(|numbers| numbers[0])
    };
    let assert_reads = |attitude, height, expected: f64| {
        let found = read(attitude, height).unwrap();
        assert_near(found, expected, 1e-12);
    };
    assert_reads(turned(0.0, 0.0, 0.0), 50.0, 50.0);
    // At 60 degrees, it is twice as far. A heading makes no difference.
    assert_reads(turned(60.0, 0.0, 0.0), 50.0, 100.0);
    assert_reads(turned(0.0, -60.0, 123.0), 50.0, 100.0);
    let cosine = 30.0_f64.to_radians().cos() * 20.0_f64.to_radians().cos();
    assert_reads(turned(30.0, 20.0, 45.0), 50.0, 50.0 / cosine);
    // The limit is 200 m, whether the height or the tilt takes the ground beyond it.
    assert_reads(turned(0.0, 0.0, 0.0), 199.9, 199.9);
    assert_eq!(read(turned(0.0, 0.0, 0.0), 200.1), None);
    assert_eq!(read(turned(80.0, 0.0, 0.0), 50.0), None);
    // On the ground it reads zero, and below the ground there is nothing to see.
    assert_eq!(read(turned(0.0, 0.0, 0.0), 0.0), Some(0.0));
    assert_eq!(read(turned(0.0, 0.0, 0.0), -0.001), None);
    assert_eq!(read(turned(180.0, 0.0, 0.0), -10.0), None);
    // Level with the horizon or above it, there is no ground to see.
    for roll in [90.0, 90.001, 120.0, 180.0] {
        assert_eq!(read(turned(roll, 0.0, 0.0), 50.0), None, "{roll} degrees");
    }
}

/// While the ground is out of its range, a range finder goes on measuring.
#[test]
fn the_range_finder_comes_back() {
    let mut suite = SensorSuite::new(exact(), Seed::single(0)).unwrap();
    let mut times = Vec::new();
    for (index, roll) in (0_u64..).zip([0.0, 180.0, 180.0, 0.0]) {
        suite
            .sample(
                Micros(index * SECOND.0),
                &body(turned(roll, 0.0, 0.0), Vec3::zeros()),
                None,
            )
            .unwrap();
        let ranges = suite.by_ref().filter(|event| kind(event) == Kind::Range);
        times.extend(ranges.map(|event| event.measured_at));
    }
    assert_eq!(times, [Micros(0), Micros(3 * SECOND.0)]);
}

#[test]
fn readings_stop_at_the_limit() {
    let exact = exact();
    let errors = SensorErrors {
        baro: exact.baro.map(|errors| BaroErrors {
            limit: pascals(90_000.0),
            ..errors
        }),
        mag: exact.mag.map(|errors| MagErrors {
            limit: microteslas(20.0),
            ..errors
        }),
        airspeed: exact.airspeed.map(|errors| AirspeedErrors {
            limit: pascals(100.0),
            ..errors
        }),
        range: exact.range.map(|errors| RangeErrors {
            // Of a distance just within the limit of 200 m, every other reading would be beyond it.
            noise: meters(1.0),
            ..errors
        }),
        ..exact
    };
    let mut truth = level();
    truth.magnetic_field = Vec3::north_east_down::<magnetic_flux_density::microtesla>(25.0, 1.5, -43.0);
    let read = |kind| reading(&first(&errors, kind, &truth).unwrap()).0;
    assert_eq!(read(Kind::Baro), [90_000.0]);
    assert_eq!(read(Kind::Airspeed), [100.0]);
    let field = read(Kind::Mag);
    let limit = microteslas(20.0).value;
    assert_eq!((field[0], field[2]), (limit, -limit));
    assert!((field[1] - 1.5e-6).abs() < 1e-18);

    truth.height_above_ground = meters(199.999);
    let mut suite = SensorSuite::new(errors, Seed::single(0)).unwrap();
    let mut events = Vec::new();
    for index in 0..1_000_u64 {
        suite.sample(Micros(index * SECOND.0), &truth, None).unwrap();
        events.extend(suite.by_ref());
    }
    let distances = &axes(&events, Kind::Range)[0];
    assert!(distances.iter().all(|distance| *distance <= 200.0));
    assert!(distances.iter().filter(|distance| **distance >= 200.0).count() > 400);
}

/// The times at which an exact barometer with this `interval` measures, if `sample` is called at `calls`.
fn measured(interval: u64, first_at: u64, calls: impl IntoIterator<Item = u64>) -> Vec<u64> {
    let baro = exact().baro.map(|errors| BaroErrors {
        interval: Micros(interval),
        first_at: Micros(first_at),
        ..errors
    });
    let errors = SensorErrors {
        baro,
        ..SensorErrors::new(ImuErrors::perfect())
    };
    let mut suite = SensorSuite::new(errors, Seed::single(0)).unwrap();
    let mut times = Vec::new();
    for time in calls {
        suite.sample(Micros(time), &level(), None).unwrap();
        times.extend(suite.by_ref().map(|event| event.measured_at.0));
    }
    times
}

#[test]
fn a_sensor_measures_at_the_first_call_after_it_is_due() {
    // Calls that fall on its times.
    assert_eq!(measured(20, 5, (0..=60).step_by(5)), [5, 25, 45]);
    // Every 12.5 with a call at every whole number: it keeps its rate.
    assert_eq!(measured(125, 0, (0..=500).step_by(10)), [0, 130, 250, 380, 500]);
    // Times that pass without a call are left out, and those after them stay the same.
    assert_eq!(measured(20, 5, [0, 5, 24, 90, 104, 105, 106]), [5, 90, 105]);
}

#[test]
fn times_near_the_end_of_the_clock_do_not_overflow() {
    let errors = SensorErrors {
        gnss: Some(gnss_errors()),
        gnss_delay: Micros(200_000),
        ..exact()
    };
    let mut suite = SensorSuite::new(errors, Seed::single(0)).unwrap();
    suite.sample(Micros(u64::MAX - 1), &level(), None).unwrap();
    // The fix is available at the end of the clock.
    assert_eq!(suite.by_ref().count(), 4);
    suite.sample(Micros(u64::MAX), &level(), None).unwrap();
    assert_eq!(
        suite.by_ref().map(|event| kind(&event)).collect::<Vec<_>>(),
        [Kind::Gnss]
    );
}

/// A barometer that measures every millisecond, and whose readings take this long.
fn slow_baro(delay: Micros) -> SensorErrors {
    SensorErrors {
        baro: Some(BaroErrors {
            interval: Micros(1_000),
            first_at: Micros(0),
            delay,
            ..baro_errors()
        }),
        ..SensorErrors::new(imu_errors())
    }
}

/// The suite has 32 places. With the longest delay that it accepts, no event is lost.
#[test]
fn every_event_that_is_on_its_way_has_a_place() {
    let what = "sensor delays: too many measurements would be on their way at once";
    let refused = SensorSuite::new(slow_baro(Micros(29_001)), Seed::single(0));
    assert_eq!(refused.unwrap_err(), NavError::Invalid { what });
    let mut suite = SensorSuite::new(slow_baro(Micros(29_000)), Seed::single(0)).unwrap();
    // The first call comes just before the second measurement is due. At 30 ms, 31 readings are on their way,
    // and one IMU sample.
    let calls: Vec<_> = std::iter::once(999)
        .chain((1..100).map(|index| index * 1_000))
        .collect();
    let (mut imu, mut baro) = (Vec::new(), Vec::new());
    for time in &calls {
        suite.sample(Micros(*time), &level(), increment(IMU_INTERVAL)).unwrap();
        for event in suite.by_ref() {
            let times = if kind(&event) == Kind::Imu { &mut imu } else { &mut baro };
            times.push(event.measured_at.0);
        }
    }
    assert_eq!(imu, calls);
    let available: Vec<_> = calls.iter().filter(|time| **time + 29_000 <= 99_000).copied().collect();
    assert_eq!(baro, available);
}

/// A caller that doesn't take the events hears of it before anything measures, so it loses nothing: it can take
/// them and call again.
#[test]
fn a_call_that_finds_no_room_changes_nothing() {
    let new_suite = || SensorSuite::new(slow_baro(Micros(29_000)), Seed::single(0)).unwrap();
    let call =
        |suite: &mut SensorSuite, index: u64| suite.sample(Micros(index * 1_000), &level(), increment(IMU_INTERVAL));
    let mut suite = new_suite();
    // Each call brings an IMU sample and a reading, so 16 of them fill the 32 places.
    for index in 0..16 {
        assert_eq!(call(&mut suite, index), Ok(()), "call {index}");
    }
    let what = "sensor events: too many wait to be taken";
    let biases = (suite.imu_biases(), suite.baro_bias());
    for _ in 0..2 {
        assert_eq!(call(&mut suite, 16), Err(NavError::Invalid { what }));
        assert_eq!((suite.imu_biases(), suite.baro_bias()), biases);
    }
    let mut given: Vec<_> = suite.by_ref().collect();
    // The time hasn't moved on, so what is available is from the calls before: 16 IMU samples.
    assert_eq!(given.len(), 16);
    for index in 16..=50 {
        call(&mut suite, index).unwrap();
        given.extend(suite.by_ref());
    }

    // All events are those that a caller gets who takes them after every call.
    let mut suite = new_suite();
    let mut expected = Vec::new();
    for index in 0..=50 {
        call(&mut suite, index).unwrap();
        expected.extend(suite.by_ref());
    }
    assert_eq!(given, expected);
}

/// Room for one event isn't enough for two sensors that are due, but it is if only one is.
#[test]
fn only_the_sensors_that_are_due_need_room() {
    let mut suite = SensorSuite::new(slow_baro(Micros(29_000)), Seed::single(0)).unwrap();
    // They give 30 IMU samples, and one reading, which is on its way until 29 ms. That leaves one place.
    for index in 0..30 {
        suite.sample(Micros(index), &level(), increment(IMU_INTERVAL)).unwrap();
    }
    let what = "sensor events: too many wait to be taken";
    let both = suite.sample(Micros(1_000), &level(), increment(IMU_INTERVAL));
    assert_eq!(both, Err(NavError::Invalid { what }));
    assert_eq!(suite.sample(Micros(1_000), &level(), None), Ok(()));
    // Now it is full, but nothing is due.
    assert_eq!(suite.sample(Micros(1_001), &level(), None), Ok(()));
    let one = suite.sample(Micros(1_001), &level(), increment(IMU_INTERVAL));
    assert_eq!(one, Err(NavError::Invalid { what }));
    assert_eq!(suite.by_ref().count(), 30);
}

/// A truth that isn't finite could look like a reading: the airspeed sensor would take a NaN for standing still.
#[test]
fn a_truth_that_is_not_finite_is_an_error() {
    let changes: [fn(&mut Truth, f64); 11] = [
        |truth, number| truth.state.position = Vec3::earth_fixed::<length::meter>(number, 0.0, 0.0),
        |truth, number| truth.state.velocity = Vec3::earth_fixed::<velocity::meter_per_second>(0.0, number, 0.0),
        |truth, number| {
            truth.state.attitude = body(turned(number, 0.0, 0.0), Vec3::zeros()).state.attitude;
        },
        |truth, number| {
            truth.state.rate = Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, number);
        },
        |truth, number| truth.air.velocity = Vec3::forward_right_down::<velocity::meter_per_second>(number, 0.0, 0.0),
        |truth, number| {
            truth.air.air.temperature = ThermodynamicTemperature::new::<thermodynamic_temperature::kelvin>(number);
        },
        |truth, number| truth.air.air.pressure = pascals(number),
        |truth, number| truth.air.air.density = MassDensity::new::<mass_density::kilogram_per_cubic_meter>(number),
        |truth, number| {
            truth.magnetic_field = Vec3::north_east_down::<magnetic_flux_density::microtesla>(0.0, number, 0.0);
        },
        |truth, number| truth.height_above_ground = meters(number),
        |truth, number| truth.height_above_ground = meters(-number),
    ];
    let mut suite = SensorSuite::new(every_sensor(), Seed::single(1)).unwrap();
    let mut untouched = suite.clone();
    for (index, change) in changes.iter().enumerate() {
        for number in [f64::NAN, f64::INFINITY] {
            let mut truth = level();
            change(&mut truth, number);
            let refused = suite.sample(SECOND, &truth, increment(IMU_INTERVAL));
            assert_eq!(refused, Err(NavError::NonFinite { what: "truth" }), "change {index}");
        }
    }
    // Nothing was measured, so the next call gives what it would have given without those.
    for suite in [&mut suite, &mut untouched] {
        suite.sample(SECOND, &level(), increment(IMU_INTERVAL)).unwrap();
    }
    assert!(suite.eq(untouched));
}

/// An infinite one would be cut to the limits of the IMU, and look like a sample that saturated.
#[test]
fn an_increment_that_is_not_finite_is_an_error() {
    let good = increment(IMU_INTERVAL).unwrap();
    let mut suite = SensorSuite::new(every_sensor(), Seed::single(1)).unwrap();
    let mut untouched = suite.clone();
    for number in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_angle = ImuIncrement {
            angle: Vec3::forward_right_down::<angle::radian>(0.0, number, 0.0),
            ..good
        };
        let bad_velocity = ImuIncrement {
            velocity: Vec3::forward_right_down::<velocity::meter_per_second>(0.0, 0.0, number),
            ..good
        };
        for bad in [bad_angle, bad_velocity] {
            let refused = suite.sample(SECOND, &level(), Some(bad));
            assert_eq!(refused, Err(NavError::NonFinite { what: "imu increment" }), "{number}");
        }
    }
    // Nothing was measured, as with a bad truth.
    for suite in [&mut suite, &mut untouched] {
        suite.sample(SECOND, &level(), Some(good)).unwrap();
    }
    assert!(suite.eq(untouched));
}

#[test]
fn the_true_biases_are_those_in_the_last_measurements() {
    let mut simulated =
        SimulatedSensors::new(motion(), imu_errors(), IMU_INTERVAL, None, SECOND, Seed::single(5)).unwrap();
    while let Ok(Some(_)) = simulated.next() {}
    let mut suite = SensorSuite::new(SensorErrors::new(imu_errors()), Seed::single(5)).unwrap();
    assert_eq!((suite.baro_bias(), suite.mag_bias()), (None, None));
    let turn_on = suite.imu_biases();
    for time in (0..=SECOND.0).step_by(TICK).map(Micros) {
        suite
            .sample(time, &in_flight(time, Vec3::zeros()), increment(time))
            .unwrap();
        suite.by_ref().for_each(drop);
    }
    let truth = simulated.truth();
    assert_eq!(suite.imu_biases(), (truth.accel_bias(), truth.gyro_bias()));
    assert_ne!(suite.imu_biases(), turn_on);

    // Without noise, the bias is all that a reading is off by.
    let mut suite = SensorSuite::new(only_bias(), Seed::single(5)).unwrap();
    for index in 0..10 {
        suite.sample(Micros(index * SECOND.0), &level(), None).unwrap();
        let baro = vec![suite.baro_bias().unwrap().value];
        let mag = suite.mag_bias().unwrap().si().iter().copied().collect();
        let events: Vec<_> = suite.by_ref().collect();
        for (sensor, bias) in [(Kind::Baro, baro), (Kind::Mag, mag)] {
            let event = events.iter().find(|event| kind(event) == sensor).unwrap();
            let truth = exact_reading(sensor, &level()).unwrap();
            let expected: Vec<_> = truth.iter().zip(&bias).map(|(truth, bias)| truth + bias).collect();
            assert_eq!(reading(event).0, expected);
            assert!(bias.iter().all(|bias| bias.abs() > 0.0));
        }
    }
}

/// Why `SensorSuite::new` refuses [`every_sensor`] after `change`.
fn refusal(change: impl FnOnce(&mut SensorErrors)) -> NavError {
    let mut errors = every_sensor();
    change(&mut errors);
    SensorSuite::new(errors, Seed::single(0)).unwrap_err()
}

/// Checks that each number of the `errors` of one sensor is refused if it can't be used.
fn check_refused<Q: Copy>(
    what: &'static str,
    quantity: fn(f64) -> Q,
    put: fn(&mut SensorErrors) -> &mut ReadingErrors<Q>,
) {
    let fields: [fn(&mut ReadingErrors<Q>, Q); 3] = [
        |errors, number| errors.noise = number,
        |errors, number| errors.bias = number,
        |errors, number| errors.limit = number,
    ];
    let (invalid, non_finite) = (NavError::Invalid { what }, NavError::NonFinite { what });
    let cases = [(-1.0, invalid), (f64::NAN, non_finite), (f64::INFINITY, non_finite)];
    for (number, error) in cases {
        for set in fields {
            assert_eq!(refusal(|errors| set(put(errors), quantity(number))), error, "{number}");
        }
        let refused = refusal(|errors| put(errors).bias_time_constant = seconds(number));
        assert_eq!(refused, error, "{number}");
    }
    assert_eq!(refusal(|errors| put(errors).bias_time_constant = seconds(0.0)), invalid);
    assert_eq!(refusal(|errors| put(errors).interval = Micros(0)), invalid);
}

#[test]
fn unusable_settings_are_refused() {
    SensorSuite::new(every_sensor(), Seed::single(0)).unwrap();
    check_refused("barometer errors", pascals, |errors| errors.baro.as_mut().unwrap());
    check_refused("magnetometer errors", microteslas, |errors| {
        errors.mag.as_mut().unwrap()
    });
    check_refused("airspeed errors", pascals, |errors| errors.airspeed.as_mut().unwrap());
    check_refused("range finder errors", meters, |errors| errors.range.as_mut().unwrap());
    let what = "imu accelerometer noise";
    let refused = refusal(|errors| errors.imu.accel_noise = strapdown::AccelNoise::from_si(-1.0));
    assert_eq!(refused, NavError::Invalid { what });
    let what = "gnss interval";
    let refused = refusal(|errors| errors.gnss.as_mut().unwrap().interval = Micros(0));
    assert_eq!(refused, NavError::Invalid { what });
}

/// The positions of the source with this number, or of the first receiver for 0, with the times of their measurement and
/// from when they are available.
fn positions_of(
    events: &[SensorEvent],
    source: u8,
) -> Vec<(Micros, Micros, Vec3<strapdown::Ecef, strapdown::Position>)> {
    let position = |event: &SensorEvent| match event.sample {
        SensorSample::Gnss(fix) if source == 0 => Some(fix.position),
        SensorSample::Position(fix) if fix.source == SourceId(source) => Some(fix.position),
        _ => None,
    };
    events
        .iter()
        .filter_map(|event| Some((event.measured_at, event.available_at, position(event)?)))
        .collect()
}

#[test]
fn further_receivers_have_sources_and_noise_of_their_own() {
    let one = SensorErrors {
        gnss: Some(gnss_errors()),
        gnss_delay: Micros(120_000),
        ..SensorErrors::new(imu_errors())
    };
    let three = SensorErrors {
        more_gnss: [Some(gnss_errors()); 2],
        ..one
    };
    let events = fly(&three, Micros(20_000_000));
    let first = positions_of(&events, 0);
    // The others change nothing about the first one.
    assert_eq!(first, positions_of(&fly(&one, Micros(20_000_000)), 0));
    assert_eq!(first.len(), 199);
    for source in [1, 2] {
        let further = positions_of(&events, source);
        assert_eq!(further.len(), first.len());
        let mut square = 0.0;
        for ((measured_at, available_at, position), (time, available, of_first)) in further.iter().zip(&first) {
            assert_eq!((measured_at, available_at), (time, available));
            square += (*position - *of_first).si().norm_squared();
        }
        // Two independent errors, each with these deviations.
        let expected = 2.0 * (1.5 * 1.5 + 2.0 * 2.0 + 3.0 * 3.0);
        let mean = square / first.len() as f64;
        assert!((0.8 * expected..1.2 * expected).contains(&mean), "{mean}");
    }
}

#[test]
fn a_further_receiver_measures_its_own_antenna_and_a_velocity_along_north_east_and_down() {
    let exact = GnssErrors {
        position_ned: [meters(0.0); 3],
        velocity_ned: [Velocity::default(); 3],
        first_at: Micros(0),
        ..gnss_errors()
    };
    let errors = SensorErrors {
        gnss: Some(exact),
        more_gnss: [Some(exact), None],
        ..SensorErrors::new(ImuErrors::perfect())
    };
    let events = fly(&errors, Micros(0));
    let [
        SensorSample::Gnss(fix),
        SensorSample::Position(position),
        SensorSample::Velocity(velocity),
    ] = events.iter().map(|event| event.sample).collect::<Vec<_>>()[..]
    else {
        panic!("{events:?}");
    };
    assert_eq!((position.source, velocity.source), (SourceId(1), SourceId(1)));
    assert_eq!(position.position, fix.position);
    assert_eq!(
        (position.lever_arm, velocity.lever_arm),
        (exact.lever_arm, exact.lever_arm)
    );
    let FixVelocity::Full { velocity: of_fix, .. } = fix.velocity else {
        panic!("{fix:?}");
    };
    let axes = Geodetic::from_ecef(&fix.position).unwrap().ned_to_ecef();
    assert!((axes * velocity.velocity - of_fix).si().norm() < 1e-9);
}

#[test]
fn a_further_receiver_with_a_sky_is_refused() {
    let with_sky = GnssErrors {
        sky: Some(strapdown_physics::GnssSky::open(strapdown_physics::GnssSystems::Gps)),
        ..gnss_errors()
    };
    let errors = SensorErrors {
        gnss: Some(with_sky),
        more_gnss: [Some(with_sky), None],
        ..SensorErrors::new(ImuErrors::perfect())
    };
    let what = "gnss receivers: only the first one can have a sky, because all of them would share it";
    assert_eq!(
        SensorSuite::new(errors, Seed::single(1)).err(),
        Some(NavError::Invalid { what })
    );
}
