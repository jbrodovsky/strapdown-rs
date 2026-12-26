//! The contenders of the head-to-head comparison, on simulated drives whose truth is known.

use std::f64::consts::{FRAC_PI_2, PI};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

use strapdown::nalgebra::{UnitQuaternion, Vector3};
use strapdown::uom::si::f64::{
    Acceleration, Angle, AngularVelocity, Frequency, Length, MagneticFluxDensity, Pressure, Time, Velocity,
};
use strapdown::uom::si::{
    acceleration, angle, angular_velocity, frequency, length, magnetic_flux_density, mass_density, pressure, time,
    velocity,
};
use strapdown::{
    AirspeedSample, AngularRate, BaroSample, Body, Covariance, Ecef, Estimator, FixVelocity, Geodetic, GnssFix,
    LatitudeLongitude, LinearAcceleration, LinearVelocity, MagSample, MeasurementKind, MeasurementReport, Micros,
    NavError, NavSolution, NavState15, Ned, Outcome, RollPitchHeading, Rot, SensorEvent, SensorSample, SensorSource,
    StartBiases, StartSigmas, StartState, Vec3, standard_atmosphere,
};
use strapdown_benchmarks::contenders::{CONTENDERS, Contender, Navigator, Start, Tuning, WITH_EVERY_SENSOR};
use strapdown_benchmarks::degradation::Degradation;
use strapdown_benchmarks::harness::{Score, score, sensor_rates};
use strapdown_cli::config::Date;
use strapdown_cli::log::{LogItem, LogWriter};
use strapdown_cli::magnetic_field::earth_magnetic_field;
use strapdown_cli::score::Withhold;
use strapdown_physics::{
    GnssErrors, ImuErrors, LocalMotion, PrescribedMotion, RollPitchHeadingRate, Seed, SimulatedSensors, Trajectory,
    VehicleId, Weave,
};

const SECOND: u64 = 1_000_000;
/// The time between IMU samples: 10 ms.
const STEP: Micros = Micros(10_000);

/// How well the start is known.
fn sigmas() -> StartSigmas {
    StartSigmas {
        position: Length::new::<length::meter>(2.0),
        velocity: Velocity::new::<velocity::meter_per_second>(0.2),
        tilt: Angle::new::<angle::radian>(0.02),
        heading: Angle::new::<angle::radian>(0.05),
        accel_bias: Acceleration::new::<acceleration::meter_per_second_squared>(0.05),
        gyro_bias: AngularVelocity::new::<angular_velocity::radian_per_second>(2e-3),
        baro_bias: Length::default(),
        mag_bias: MagneticFluxDensity::default(),
    }
}

/// A receiver like a phone's: a fix a second, each 4 ms after an IMU sample.
fn receiver() -> GnssErrors {
    GnssErrors {
        sky: None,
        position_ned: [2.0, 2.0, 3.0].map(Length::new::<length::meter>),
        velocity_ned: [0.2, 0.2, 0.3].map(Velocity::new::<velocity::meter_per_second>),
        interval: Micros(SECOND),
        first_at: Micros(1_004_000),
        lever_arm: Vec3::zeros(),
        lasting: None,
        gaps: None,
    }
}

fn origin() -> Geodetic {
    Geodetic::new(
        LatitudeLongitude {
            latitude: Angle::new::<angle::degree>(45.0),
            longitude: Angle::new::<angle::degree>(10.0),
        },
        Length::new::<length::meter>(100.0),
    )
    .unwrap()
}

/// A motion that begins at rest: 10 s of standing still, then 20 s until it is up to speed.
///
/// EKF2 levels itself by the accelerometer and takes the vehicle to stand still while it does. Started
/// in the middle of a hard weave, it never finds its attitude.
#[derive(Clone, Copy)]
struct FromRest<M>(M);

impl<M: Trajectory> Trajectory for FromRest<M> {
    fn at(&self, time: Time) -> LocalMotion {
        let seconds = time.get::<time::second>();
        const REST: f64 = 10.0;
        const SETTING_OFF: f64 = 20.0;
        // How far along the motion it is, how fast it goes through it, and how that changes.
        let since = (seconds - REST).max(0.0);
        let (sin, cos) = (PI * since / SETTING_OFF).sin_cos();
        let (seconds_along, speed, change) = if since < SETTING_OFF {
            let seconds_along = (since - SETTING_OFF / PI * sin) / 2.0;
            (seconds_along, (1.0 - cos) / 2.0, PI / SETTING_OFF * sin / 2.0)
        } else {
            (since - SETTING_OFF / 2.0, 1.0, 0.0)
        };
        let motion = self.0.at(Time::new::<time::second>(seconds_along));
        // `change` is in 1/s, and there is no quantity for that.
        let setting_off = Vec3::from_si(motion.velocity.si() * change);
        LocalMotion {
            velocity: motion.velocity * speed,
            acceleration: motion.acceleration * (speed * speed) + setting_off,
            attitude_rate: RollPitchHeadingRate {
                roll: motion.attitude_rate.roll * speed,
                pitch: motion.attitude_rate.pitch * speed,
                heading: motion.attitude_rate.heading * speed,
            },
            ..motion
        }
    }
}

fn weave() -> PrescribedMotion<FromRest<Weave>> {
    PrescribedMotion::new(origin(), FromRest(Weave::default()))
}

/// A recording: the true start, and what the sensors report from there.
#[derive(Clone)]
struct Drive {
    start: StartState,
    events: Vec<SensorEvent>,
}

/// `seconds` of `motion` with the noise of a good IMU.
fn drive<M: Trajectory>(motion: PrescribedMotion<M>, receiver: GnssErrors, seconds: u64) -> Drive {
    drive_in_steps(STEP, motion, receiver, seconds)
}

/// The same with an IMU sample every `step`.
fn drive_in_steps<M: Trajectory>(
    step: Micros,
    motion: PrescribedMotion<M>,
    receiver: GnssErrors,
    seconds: u64,
) -> Drive {
    let duration = Micros(seconds * SECOND);
    let mut sensors = SimulatedSensors::new(
        motion,
        ImuErrors::bmi088(),
        step,
        Some(receiver),
        duration,
        Seed::single(7),
    )
    .unwrap();
    let truth = sensors.truth();
    let start = StartState {
        time: Micros(0),
        position: truth.position,
        velocity: truth.velocity,
        attitude: truth.attitude,
        biases: StartBiases::default(),
        sigmas: sigmas(),
    };
    let mut events = Vec::new();
    while let Ok(Some(event)) = sensors.next() {
        events.push(event);
    }
    Drive { start, events }
}

impl Drive {
    /// The same drive with the IMU mounted differently: `mount` turns its old axes into the new ones.
    fn mounted(mut self, mount: UnitQuaternion<f64>) -> Self {
        let mount: Rot<Body, Body> = Rot::from_raw(mount);
        self.start.attitude = self.start.attitude * mount.inverse();
        for event in &mut self.events {
            match &mut event.sample {
                SensorSample::Imu(increment) => {
                    increment.angle = mount * increment.angle;
                    increment.velocity = mount * increment.velocity;
                }
                SensorSample::Mag(mag) => mag.field = mount * mag.field,
                _ => {}
            }
        }
        self
    }

    /// The same drive along `motion` with a barometer, a magnetometer and an airspeed sensor without errors, five times
    /// a second in this `wind`.
    fn with_other_sensors<M: Trajectory>(
        mut self,
        motion: &PrescribedMotion<M>,
        wind: Vec3<Ned, LinearVelocity>,
    ) -> Self {
        let date = Date {
            year: 2026,
            month: 1,
            day: 1,
        };
        let field = earth_magnetic_field(&self.start.position, date).unwrap();
        self.start.sigmas.baro_bias = Length::new::<length::meter>(100.0);
        self.start.sigmas.mag_bias = MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(10.0);
        let last = self.events.last().unwrap().measured_at.0;
        for time in (100_000..last).step_by(200_000).map(Micros) {
            let truth = motion.truth(time);
            let place = Geodetic::from_ecef(&truth.position).unwrap();
            let air = standard_atmosphere(place.height()).unwrap();
            let to_ned = place.ned_to_ecef().inverse();
            let through_air = (to_ned * truth.velocity - wind).get::<velocity::meter_per_second>();
            let density = air.density.get::<mass_density::kilogram_per_cubic_meter>();
            let samples = [
                SensorSample::Baro(BaroSample {
                    pressure: air.pressure,
                    sigma: Pressure::new::<pressure::pascal>(42.0),
                }),
                SensorSample::Mag(MagSample {
                    field: (to_ned * truth.attitude).inverse() * field,
                    sigma: MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(5.0),
                }),
                SensorSample::Airspeed(AirspeedSample {
                    dynamic_pressure: Pressure::new::<pressure::pascal>(0.5 * density * through_air.norm_squared()),
                    sigma: Pressure::new::<pressure::pascal>(20.0),
                }),
            ];
            self.events.extend(samples.map(|sample| SensorEvent {
                measured_at: time,
                available_at: time,
                sample,
            }));
        }
        self.events.sort_by_key(|event| event.measured_at);
        self
    }

    fn without(mut self, is_left_out: impl Fn(&SensorEvent) -> bool) -> Self {
        self.events.retain(|event| !is_left_out(event));
        self
    }

    fn fixes(&self) -> impl Iterator<Item = &SensorEvent> {
        self.events
            .iter()
            .filter(|event| matches!(event.sample, SensorSample::Gnss(_)))
    }

    /// Writes the drive to a log with this name. Each test needs its own.
    fn write(&self, name: &str) -> PathBuf {
        let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("contenders");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join(format!("{name}.mcap"));
        let mut log = LogWriter::create(&path).unwrap();
        log.write(VehicleId(0), &LogItem::Start(self.start)).unwrap();
        for event in &self.events {
            log.write(VehicleId(0), &LogItem::Event(*event)).unwrap();
        }
        log.finish().unwrap();
        path
    }
}

/// The middle one of `values`.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The horizontal distance of `solution` from the truth of `motion` at its time, in metres.
fn horizontal_error<M: Trajectory>(solution: &NavSolution, motion: &PrescribedMotion<M>) -> f64 {
    let truth = motion.truth(solution.time).position;
    let to_ned = Geodetic::from_ecef(&truth).unwrap().ned_to_ecef().inverse();
    let error = (to_ned * (solution.position - truth)).get::<length::meter>();
    error.x.hypot(error.y)
}

/// A contender with its documented defaults, at the start of `drive`.
fn started(contender: &Contender, drive: &Drive) -> Box<dyn Navigator> {
    (contender.start)(&drive.start, &contender.documented_defaults).unwrap()
}

/// The solution after each IMU sample of `drive`.
fn solutions(contender: &Contender, drive: &Drive) -> Vec<NavSolution> {
    let mut navigator = started(contender, drive);
    let mut solutions = Vec::new();
    for event in &drive.events {
        navigator.handle(event, &mut |_| {}).unwrap();
        if matches!(event.sample, SensorSample::Imu(_)) {
            solutions.push(navigator.solution());
        }
    }
    solutions
}

/// What `contender` reported of the positions in `drive`.
fn position_reports(contender: &Contender, drive: &Drive) -> Vec<MeasurementReport> {
    let mut navigator = started(contender, drive);
    let mut reports = Vec::new();
    for event in &drive.events {
        navigator.handle(event, &mut |report| reports.push(report)).unwrap();
    }
    reports.retain(|report| report.kind == MeasurementKind::GnssPosition);
    reports
}

#[test]
fn the_contenders_are_strapdown_and_the_published_filters() {
    let names = CONTENDERS.map(|contender| contender.name);
    assert_eq!(names.as_slice(), ["strapdown", "fusion-nav", "EKF2", "EKF2+heading"]);
}

/// The published comparison is of the IMU and GNSS alone, whatever else a log has.
#[test]
fn other_sensors_change_nothing_for_who_does_not_get_them() {
    let plain = drive(weave(), receiver(), 60);
    let mut with_more = plain.clone().with_other_sensors(&weave(), Vec3::zeros());
    with_more.start = plain.start;
    for contender in &CONTENDERS {
        let [alone, with_more] = [&plain, &with_more].map(|drive| solutions(contender, drive));
        assert_eq!(alone, with_more, "{}", contender.name);
    }
}

/// How far `contender` is off 60 s after the last fix.
fn error_after_an_outage(contender: &Contender, drive: &Drive) -> f64 {
    let until = Micros(240 * SECOND);
    let is_lost = |event: &SensorEvent| matches!(event.sample, SensorSample::Gnss(_)) && event.measured_at > until;
    let solutions = solutions(contender, &drive.clone().without(is_lost));
    horizontal_error(solutions.last().unwrap(), &weave())
}

#[test]
fn every_sensor_is_used_by_who_can_use_it() {
    let wind = Vec3::north_east_down::<velocity::meter_per_second>(4.0, -3.0, 0.0);
    let drive = drive(weave(), receiver(), 300).with_other_sensors(&weave(), wind);
    let [ours, ekf2] = &WITH_EVERY_SENSOR;

    let mut navigator = started(ours, &drive);
    let mut used = Vec::new();
    for event in &drive.events {
        let mut note = |report: MeasurementReport| {
            if report.outcome == Outcome::Accepted {
                used.push(report.kind);
            }
        };
        navigator.handle(event, &mut note).unwrap();
    }
    for kind in [MeasurementKind::BaroHeight, MeasurementKind::MagHeading] {
        let count = used.iter().filter(|used| **used == kind).count();
        assert!(count > 1000, "{kind:?}: {count}");
    }

    // Without the airspeed it knows neither its own speed nor the wind.
    let is_airspeed = |event: &SensorEvent| matches!(event.sample, SensorSample::Airspeed(_));
    let without_airspeed = drive.clone().without(is_airspeed);
    let [with, without] = [&drive, &without_airspeed].map(|drive| error_after_an_outage(ekf2, drive));
    println!("EKF2 after 60 s without a fix: {with:.1} m, and {without:.1} m without the airspeed");
    assert!(with < 60.0 && with < 0.5 * without, "{with} m, {without} m");
}

/// Some phones have no barometer, and their logs don't state how far off one would be.
#[test]
fn a_log_without_a_barometer_or_a_magnetometer_can_be_scored() {
    let with_others = drive(weave(), receiver(), 200).with_other_sensors(&weave(), Vec3::zeros());
    let is_baro = |event: &SensorEvent| matches!(event.sample, SensorSample::Baro(_));
    let is_mag = |event: &SensorEvent| matches!(event.sample, SensorSample::Mag(_));
    let mut without_baro = with_others.clone().without(is_baro);
    without_baro.start.sigmas.baro_bias = Length::default();
    let mut without_mag = with_others.without(is_mag);
    without_mag.start.sigmas.mag_bias = MagneticFluxDensity::default();
    for (name, drive) in [("no-baro", without_baro), ("no-mag", without_mag)] {
        let log = drive.write(name);
        for contender in &WITH_EVERY_SENSOR {
            let withhold = Withhold::KeepEvery(Micros(5 * SECOND));
            let scored = score(contender, &contender.documented_defaults, &log, withhold).unwrap();
            assert!(
                scored.errors.median < 10.0,
                "{name}, {}: {} m",
                contender.name,
                scored.errors.median
            );
        }
    }
}

/// EKF2 finds its heading with the magnetometer where nothing else shows it: before the vehicle sets off.
#[test]
fn ekf2_finds_its_heading_with_a_magnetometer() {
    let motion = PrescribedMotion::new(origin(), OnTheSpot(0.05));
    let drive = drive(motion, receiver(), 30).with_other_sensors(&motion, Vec3::zeros());
    let [_, ekf2] = &WITH_EVERY_SENSOR;
    let (error, _) = heading_error(solutions(ekf2, &drive).last().unwrap(), &motion);
    assert!(error.abs() < 5.0, "{error} degrees");
}

/// The magnetometer is turned with the IMU, or its heading would be wrong for an IMU that isn't mounted level.
#[test]
fn a_mount_changes_little_for_who_uses_a_magnetometer() {
    let drive = drive(weave(), receiver(), 200).with_other_sensors(&weave(), Vec3::zeros());
    let mount = UnitQuaternion::from_euler_angles(0.4, -0.6, 0.0);
    let [level, mounted] = [
        drive.clone().write("mag-level"),
        drive.mounted(mount).write("mag-mounted"),
    ];
    for contender in &WITH_EVERY_SENSOR {
        let [level, mounted] = [&level, &mounted].map(|log| {
            let withhold = Withhold::KeepEvery(Micros(5 * SECOND));
            score(contender, &contender.documented_defaults, log, withhold).unwrap()
        });
        let (level, mounted) = (level.errors.median, mounted.errors.median);
        assert!(
            (level - mounted).abs() < 0.3,
            "{}: {level} m, {mounted} m",
            contender.name
        );
    }
}

#[test]
fn the_rates_of_the_other_sensors() {
    let drive = drive(weave(), receiver(), 20).with_other_sensors(&weave(), Vec3::zeros());
    let is_mag = |event: &SensorEvent| matches!(event.sample, SensorSample::Mag(_));
    let rates = sensor_rates(&drive.without(is_mag).write("rates")).unwrap();
    for ((name, rate), expected) in rates.into_iter().zip([5.0, 0.0, 5.0]) {
        assert!((rate - expected).abs() < 0.1, "{name}: {rate} Hz");
    }
}

/// Standing still, and turning on the spot at a steady rate, in rad/s.
#[derive(Clone, Copy)]
struct OnTheSpot(f64);

impl Trajectory for OnTheSpot {
    fn at(&self, time: Time) -> LocalMotion {
        let seconds = time.get::<time::second>();
        LocalMotion {
            position: Vec3::zeros(),
            velocity: Vec3::zeros(),
            acceleration: Vec3::zeros(),
            attitude: RollPitchHeading {
                heading: Angle::new::<angle::radian>(self.0 * seconds),
                ..RollPitchHeading::default()
            },
            attitude_rate: RollPitchHeadingRate {
                heading: AngularVelocity::new::<angular_velocity::radian_per_second>(self.0),
                ..RollPitchHeadingRate::default()
            },
        }
    }
}

/// How far the heading of `solution` is to the right of the truth of `motion`, in degrees, and how far
/// off the solution says that it may be.
fn heading_error<M: Trajectory>(solution: &NavSolution, motion: &PrescribedMotion<M>) -> (f64, f64) {
    let to_ned = origin().ned_to_ecef().inverse();
    let heading = |attitude: Rot<Body, Ecef>| (to_ned * attitude).roll_pitch_heading().heading.get::<angle::radian>();
    let error = heading(solution.attitude) - heading(motion.truth(solution.time).attitude);
    let [_, _, sigma] = solution.attitude_covariance.standard_deviations::<angle::radian>();
    (error.sin().atan2(error.cos()).to_degrees(), sigma.to_degrees())
}

/// The start says a heading that is 30 degrees off. EKF2 begins to use the receiver at about 12 s, and only
/// after that is its attitude its own. The second EKF2 must then have the heading that it was told, turned
/// on with the vehicle, and be no surer of it than the start is, up to its own limit of some 17 degrees. The
/// first must have nothing of it.
#[test]
fn only_the_second_ekf2_is_told_the_heading_of_the_start() {
    let [_, _, alone, told] = &CONTENDERS;
    for (rate, sigma, claimed) in [(0.0, 1.0, 10.0..18.0), (0.1, 0.1, 5.0..7.0)] {
        let motion = PrescribedMotion::new(origin(), OnTheSpot(rate));
        let mut drive = drive(motion, receiver(), 13);
        let off = RollPitchHeading {
            heading: Angle::new::<angle::degree>(30.0),
            ..RollPitchHeading::default()
        };
        drive.start.attitude =
            drive.start.attitude * Rot::from_raw(*Rot::<Body, Ned>::from_roll_pitch_heading(off).raw());
        drive.start.sigmas.heading = Angle::new::<angle::radian>(sigma);
        let [alone, told] =
            [alone, told].map(|contender| heading_error(solutions(contender, &drive).last().unwrap(), &motion));
        println!("turning at {rate} rad/s: {alone:?} by itself, {told:?} if told");
        assert!((told.0 - 30.0).abs() < 1.0 && claimed.contains(&told.1), "{told:?}");
        assert!((alone.0 - 30.0).abs() > 20.0, "{alone:?}");
    }
}

#[test]
fn each_contender_tracks_a_clean_simulated_run() {
    let drive = drive(weave(), receiver(), 300);
    for contender in &CONTENDERS {
        let solutions = solutions(contender, &drive);
        let last_minute = &solutions[solutions.len() - 6000..];
        assert_eq!(
            last_minute.last().unwrap().time,
            Micros(300 * SECOND),
            "{}",
            contender.name
        );
        let errors = last_minute
            .iter()
            .map(|solution| horizontal_error(solution, &weave()))
            .collect();
        let median = median(errors);
        println!("{}: median horizontal error {median:.3} m", contender.name);
        assert!(median < 3.0, "{}: {median} m", contender.name);
    }
}

/// The scores only need the horizontal position. The rest shows that an adapter reads its filter rightly.
#[test]
fn the_height_velocity_and_attitude_of_each_contender_are_right() {
    let drive = drive(weave(), receiver(), 300);
    for contender in &CONTENDERS {
        let solutions = solutions(contender, &drive);
        let last_minute = &solutions[solutions.len() - 6000..];
        let error = |of: fn(&NavSolution, &NavState15<f64>) -> f64| {
            let errors = last_minute
                .iter()
                .map(|solution| of(solution, &weave().truth(solution.time)))
                .collect();
            median(errors)
        };
        let height = error(|solution, truth| {
            let height = |position| Geodetic::from_ecef(position).unwrap().height().get::<length::meter>();
            (height(&solution.position) - height(&truth.position)).abs()
        });
        let velocity = error(|solution, truth| {
            let error = solution.velocity - truth.velocity;
            error.norm().get::<velocity::meter_per_second>()
        });
        let attitude = error(|solution, truth| solution.attitude.raw().angle_to(truth.attitude.raw()).to_degrees());
        println!(
            "{}: median errors {height:.3} m, {velocity:.3} m/s and {attitude:.3} degrees",
            contender.name
        );
        assert!(height < 3.0, "{}: {height} m", contender.name);
        assert!(velocity < 0.5, "{}: {velocity} m/s", contender.name);
        assert!(attitude < 2.0, "{}: {attitude} degrees", contender.name);
    }
}

/// `drive` with an IMU that reads `accel_bias` and `gyro_bias` too much.
fn biased(mut drive: Drive, accel_bias: Vec3<Body, LinearAcceleration>, gyro_bias: Vec3<Body, AngularRate>) -> Drive {
    for event in &mut drive.events {
        if let SensorSample::Imu(increment) = &mut event.sample {
            let duration = increment.interval.as_time();
            increment.velocity = increment.velocity + accel_bias * duration;
            increment.angle = increment.angle + gyro_bias * duration;
        }
    }
    drive
}

/// How far `found` went along the unit vector `axis`, and how far at right angles to it.
fn along_and_across(found: Vector3<f64>, axis: Vector3<f64>) -> (f64, f64) {
    let along = found.dot(&axis);
    (along, (found - axis * along).norm())
}

/// A bias on each axis in turn must move the estimate along that axis, in that direction: a wrong unit,
/// sign or axis in an adapter would not. The same drive without the bias takes out what comes from the
/// noise. How much of a bias is found depends on the filter's noise settings.
#[test]
fn each_contender_finds_the_biases_of_the_imu() {
    /// In m/s^2.
    const ACCEL_BIAS: f64 = 0.05;
    /// In rad/s.
    const GYRO_BIAS: f64 = 0.01;
    let axes = [Vector3::x(), Vector3::y(), Vector3::z()];
    let clean = drive(weave(), receiver(), 300);
    for contender in &CONTENDERS {
        let without = *solutions(contender, &clean).last().unwrap();
        for axis in 0..3 {
            let (accel_axis, gyro_axis) = (axes[axis], axes[(axis + 1) % 3]);
            let accel_bias = Vec3::from_si(accel_axis * ACCEL_BIAS);
            let gyro_bias = Vec3::from_si(gyro_axis * GYRO_BIAS);
            let drive = biased(clean.clone(), accel_bias, gyro_bias);
            let with = *solutions(contender, &drive).last().unwrap();
            let accel = along_and_across((with.accel_bias - without.accel_bias).si() / ACCEL_BIAS, accel_axis);
            let gyro = along_and_across((with.gyro_bias - without.gyro_bias).si() / GYRO_BIAS, gyro_axis);
            println!(
                "{}: of an accelerometer bias on axis {axis} it found {:.2} there and {:.2} elsewhere, \
                 and of a gyroscope bias on axis {} {:.2} and {:.2}",
                contender.name,
                accel.0,
                accel.1,
                (axis + 1) % 3,
                gyro.0,
                gyro.1
            );
            for (along, across) in [accel, gyro] {
                assert!(
                    (0.0..1.5).contains(&along) && across < 0.5 * along,
                    "{}",
                    contender.name
                );
            }
        }
    }
}

/// A wrong time, or a fix that got lost, would show here.
#[test]
fn each_position_is_reported_once_at_its_own_time() {
    let drive = drive(weave(), receiver(), 300);
    let fixes: Vec<Micros> = drive.fixes().map(|event| event.measured_at).collect();
    for contender in &CONTENDERS {
        let reports = position_reports(contender, &drive);
        let reported: Vec<Micros> = reports.iter().map(|report| report.measured_at).collect();
        assert_eq!(reported, fixes, "{}", contender.name);
        let last = reports.last().unwrap();
        assert_eq!(last.outcome, Outcome::Accepted, "{}: {last:?}", contender.name);
    }
}

#[test]
fn each_contender_rejects_an_outlier_and_says_how_far_off_it_was() {
    let mut drive = drive(weave(), receiver(), 200);
    let outlier = Micros(150 * SECOND + 4000);
    let event = drive
        .events
        .iter_mut()
        .find(|event| matches!(event.sample, SensorSample::Gnss(_)) && event.measured_at == outlier);
    let SensorSample::Gnss(fix) = &mut event.unwrap().sample else {
        unreachable!()
    };
    fix.position = fix.position + Vec3::earth_fixed::<length::meter>(0.0, 100.0, 0.0);
    for contender in &CONTENDERS {
        let reports = position_reports(contender, &drive);
        let report = reports.iter().find(|report| report.measured_at == outlier).unwrap();
        println!("{}: {report:?}", contender.name);
        assert_eq!(report.outcome, Outcome::Rejected, "{}: {report:?}", contender.name);
        assert!(report.nis.unwrap() > 100.0, "{}: {report:?}", contender.name);
        let last = *solutions(contender, &drive).last().unwrap();
        let error = horizontal_error(&last, &weave());
        assert!(error < 5.0, "{}: {error} m", contender.name);
    }
}

/// Half a second without IMU data, in a fast turn. The fix at 200.004 s is just inside.
#[test]
fn each_contender_carries_on_after_a_gap_in_the_imu_data() {
    let (from, until) = (Micros(200 * SECOND), Micros(200 * SECOND + SECOND / 2));
    let mut drive = drive(weave(), receiver(), 240);
    let lost = |event: &SensorEvent| {
        matches!(event.sample, SensorSample::Imu(_)) && from < event.measured_at && event.measured_at <= until
    };
    drive.events.retain(|event| !lost(event));
    let first_after = drive.events.iter().position(|event| event.measured_at > from).unwrap();
    let gap = SensorEvent {
        measured_at: from,
        available_at: from,
        sample: SensorSample::ImuGap { until },
    };
    drive.events.insert(first_after, gap);
    for contender in &CONTENDERS {
        let reports = position_reports(contender, &drive);
        let accepted = reports
            .iter()
            .filter(|report| report.outcome == Outcome::Accepted && report.measured_at > from);
        assert_eq!(accepted.count(), 40, "{}", contender.name);
        let solutions = solutions(contender, &drive);
        let last_seconds = &solutions[solutions.len() - 3000..];
        let error = median(
            last_seconds
                .iter()
                .map(|solution| horizontal_error(solution, &weave()))
                .collect(),
        );
        assert!(error < 3.0, "{}: {error} m", contender.name);
    }
}

/// A long IMU sample is a measurement like any other, not a gap. Without fixes for 10 s, a filter that
/// passed over such samples would go straight on where the road turns.
#[test]
fn each_contender_uses_imu_samples_that_are_long() {
    // At the speed and roll frequency of the default.
    let gentle = Weave::new(
        Velocity::new::<velocity::meter_per_second>(25.0),
        Acceleration::new::<acceleration::meter_per_second_squared>(1.0),
        Time::new::<time::second>(40.0),
        AngularVelocity::new::<angular_velocity::radian_per_second>(0.05),
        Frequency::new::<frequency::hertz>(2.0),
    )
    .unwrap();
    let motion = PrescribedMotion::new(origin(), FromRest(gentle));
    let mut drive = drive_in_steps(Micros(SECOND / 5), motion, receiver(), 260);
    drive
        .events
        .retain(|event| !matches!(event.sample, SensorSample::Gnss(_)) || event.measured_at < Micros(250 * SECOND));
    for contender in &CONTENDERS {
        let last = *solutions(contender, &drive).last().unwrap();
        let error = horizontal_error(&last, &motion);
        println!("{}: {error:.2} m after 10 s without fixes", contender.name);
        assert!(error < 15.0, "{}: {error} m", contender.name);
    }
}

/// Changes the velocity of the fixes of `drive` between two times, in seconds.
fn with_velocities(mut drive: Drive, seconds: Range<u64>, change: fn(&GnssFix) -> FixVelocity) -> Drive {
    let times = Micros(seconds.start * SECOND)..Micros(seconds.end * SECOND);
    for event in &mut drive.events {
        if let SensorSample::Gnss(fix) = &mut event.sample
            && times.contains(&event.measured_at)
        {
            fix.velocity = change(fix);
        }
    }
    drive
}

/// The velocity over ground, which is all that a phone gives.
fn over_ground(fix: &GnssFix) -> FixVelocity {
    let FixVelocity::Full { velocity, covariance } = &fix.velocity else {
        return fix.velocity;
    };
    let to_ned = Geodetic::from_ecef(&fix.position).unwrap().ned_to_ecef().inverse();
    let velocity = (to_ned * *velocity).get::<velocity::meter_per_second>();
    FixVelocity::Ground {
        north: Velocity::new::<velocity::meter_per_second>(velocity.x),
        east: Velocity::new::<velocity::meter_per_second>(velocity.y),
        covariance: Covariance::from_si(covariance.si().fixed_view::<2, 2>(0, 0).into_owned()),
    }
}

/// A phone gives no vertical velocity, and here it gives none at all for a minute.
#[test]
fn each_contender_does_without_the_velocities_that_a_fix_lacks() {
    let drive = with_velocities(drive(weave(), receiver(), 300), 0..300, over_ground);
    let drive = with_velocities(drive, 180..240, |_| FixVelocity::None);
    for contender in &CONTENDERS {
        let mut navigator = started(contender, &drive);
        let (mut errors, mut velocities, mut tested_positions) = (Vec::new(), Vec::new(), 0);
        for event in &drive.events {
            let mut report = |report: MeasurementReport| {
                if report.kind == MeasurementKind::GnssVelocity {
                    velocities.push(report.measured_at.0 / SECOND);
                } else if report.nis.is_some() && report.measured_at > Micros(120 * SECOND) {
                    tested_positions += 1;
                }
            };
            navigator.handle(event, &mut report).unwrap();
            if event.measured_at > Micros(120 * SECOND) {
                errors.push(horizontal_error(&navigator.solution(), &weave()));
            }
        }
        let expected: Vec<u64> = (1..180).chain(240..300).collect();
        assert_eq!(velocities, expected, "{}", contender.name);
        assert_eq!(tested_positions, 180, "{}", contender.name);
        let median = median(errors);
        println!("{}: median horizontal error {median:.3} m", contender.name);
        assert!(median < 3.0, "{}: {median} m", contender.name);
    }
}

/// A weave towards the east at a steady height above the curved Earth.
#[derive(Clone, Copy)]
struct AroundTheEarth(Weave);

impl Trajectory for AroundTheEarth {
    fn at(&self, time: Time) -> LocalMotion {
        /// Of the Earth from west to east at the latitude of [`origin`], in metres.
        const RADIUS: f64 = 6_388_838.0;
        let level = self.0.at(time);
        let position = level.position.get::<length::meter>();
        let velocity = level.velocity.get::<velocity::meter_per_second>();
        let acceleration = level.acceleration.get::<acceleration::meter_per_second_squared>();
        // Forward is east and right is south, and forward bends down with the Earth.
        let (sin, cos) = (position.x / RADIUS).sin_cos();
        let turning = velocity.x * velocity.x / RADIUS;
        LocalMotion {
            position: Vec3::north_east_down::<length::meter>(-position.y, RADIUS * sin, RADIUS * (1.0 - cos)),
            velocity: Vec3::north_east_down::<velocity::meter_per_second>(
                -velocity.y,
                velocity.x * cos,
                velocity.x * sin,
            ),
            acceleration: Vec3::north_east_down::<acceleration::meter_per_second_squared>(
                -acceleration.y,
                -turning * sin,
                turning * cos,
            ),
            attitude: RollPitchHeading {
                heading: level.attitude.heading + Angle::new::<angle::radian>(FRAC_PI_2),
                ..level.attitude
            },
            ..level
        }
    }
}

/// Two of the filters calculate in `f32`, and one on a plane that touches the Earth at the start.
#[test]
fn fifty_kilometres_from_the_start_each_contender_is_as_good_as_near_it() {
    let motion = PrescribedMotion::new(origin(), FromRest(AroundTheEarth(Weave::default())));
    let drive = drive(motion, receiver(), 2000);
    for contender in &CONTENDERS {
        let solutions = solutions(contender, &drive);
        let error = |from: usize, to: usize| {
            let part = &solutions[from * 100..to * 100];
            median(
                part.iter()
                    .map(|solution| horizontal_error(solution, &motion))
                    .collect(),
            )
        };
        let (near, far) = (error(100, 500), error(1600, 2000));
        println!(
            "{}: {near:.3} m within 12 km, {far:.3} m from 40 to 50 km",
            contender.name
        );
        assert!(far < 1.3 * near, "{}: {near} m, then {far} m", contender.name);
    }
}

/// The rotation by which an IMU is mounted that is turned from the vehicle's axes by `angles`.
fn mounted_by(angles: RollPitchHeading) -> UnitQuaternion<f64> {
    *Rot::<Body, Ned>::from_roll_pitch_heading(angles).raw()
}

/// How much the errors and the NIS of `contender` change if the IMU is mounted by `mount`, as shares of
/// what they are without it. The logs are named after `name`.
fn changes_by_mount(contender: &Contender, name: &str, mount: UnitQuaternion<f64>) -> [f64; 2] {
    let level = drive(weave(), receiver(), 180);
    let withhold = Withhold::KeepEvery(Micros(5 * SECOND));
    let drives = [("level", level.clone()), ("mounted", level.mounted(mount))];
    let [level, mounted] = drives.map(|(which, drive)| {
        let log = drive.write(&format!("{name}_{}_{which}", contender.name));
        let score = score(contender, &contender.documented_defaults, &log, withhold).unwrap();
        // Fixes from 120.004 s to 179.004 s. Those near 120, 125, ... 175 s are used.
        assert_eq!(score.errors.count, 60 - 12, "{}: {score:?}", contender.name);
        assert_eq!(score.solutions, 6001, "{}: {score:?}", contender.name);
        score
    });
    [
        (mounted.errors.rms / level.errors.rms - 1.0).abs(),
        (mounted.nis_per_degree / level.nis_per_degree - 1.0).abs(),
    ]
}

/// The harness turns the body axes so that the vehicle starts level. How far the IMU was tilted when it
/// was mounted then makes no difference. What is left is rounding, much of it in `f32`.
#[test]
fn the_tilt_of_the_imu_changes_no_score() {
    let upside_down = mounted_by(RollPitchHeading {
        roll: Angle::new::<angle::radian>(PI),
        ..RollPitchHeading::default()
    });
    let on_edge = UnitQuaternion::from_scaled_axis(Vector3::new(0.6, 0.8, 0.0) * 1.7);
    for contender in &CONTENDERS {
        for (name, mount) in [("upside_down", upside_down), ("on_edge", on_edge)] {
            let changes = changes_by_mount(contender, name, mount);
            assert!(
                changes.iter().all(|change| *change < 1e-3),
                "{}: {changes:?}",
                contender.name
            );
        }
    }
}

/// The harness leaves a turn in the plane as it is, and only EKF2 answers to it. It starts at yaw 0 of the
/// axes that it gets, wherever those point, and sets its yaw later. That clears only the correlations of
/// the yaw itself. The rest of its covariance stays as it became with the wrong yaw.
#[test]
fn a_turn_of_the_imu_in_the_plane_changes_little() {
    let backwards = mounted_by(RollPitchHeading {
        heading: Angle::new::<angle::radian>(PI),
        ..RollPitchHeading::default()
    });
    for contender in &CONTENDERS {
        let limits = if contender.name.starts_with("EKF2") {
            [0.02, 0.1]
        } else {
            [1e-3, 1e-3]
        };
        let changes = changes_by_mount(contender, "backwards", backwards);
        println!("{}: {changes:?}", contender.name);
        assert!(
            changes.iter().zip(limits).all(|(change, limit)| *change < limit),
            "{}: {changes:?}",
            contender.name
        );
    }
}

/// A navigator that stands still at the start, and does what a test needs besides.
struct Still {
    solution: NavSolution,
    valid_until: Micros,
    lost_at: Micros,
}

impl Still {
    fn boxed(start: &StartState, valid_until: u64, lost_at: u64) -> Box<dyn Navigator> {
        Box::new(Self {
            solution: NavSolution {
                time: start.time,
                position: start.position,
                velocity: start.velocity,
                attitude: start.attitude,
                accel_bias: Vec3::zeros(),
                gyro_bias: Vec3::zeros(),
                position_covariance: Covariance::from_standard_deviations::<length::meter>([1.0; 3]),
                velocity_covariance: Covariance::from_standard_deviations::<velocity::meter_per_second>([1.0; 3]),
                attitude_covariance: Covariance::from_standard_deviations::<angle::radian>([1.0; 3]),
            },
            valid_until: Micros(valid_until),
            lost_at: Micros(lost_at),
        })
    }
}

impl Estimator for Still {
    fn handle(&mut self, event: &SensorEvent, _report: &mut dyn FnMut(MeasurementReport)) -> Result<(), NavError> {
        self.solution.time = event.measured_at;
        if event.measured_at >= self.lost_at {
            self.solution.position = Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0);
        }
        Ok(())
    }

    fn solution(&self) -> NavSolution {
        self.solution
    }
}

impl Navigator for Still {
    fn is_valid(&self) -> bool {
        self.solution.time < self.valid_until
    }
}

const NO_TUNING: Tuning = Tuning {
    accel_noise: 0.0,
    gyro_noise: 0.0,
    accel_bias_walk: 0.0,
    gyro_bias_walk: 0.0,
    gnss_scale: 1.0,
    degradation: Degradation::NONE,
    moves_nose_first: false,
};

/// The score of a [`Contender`] that `start` makes, over 150 s.
fn score_of(start: Start, log: &str) -> Result<Score, String> {
    let contender = Contender {
        name: "still",
        documented_defaults: NO_TUNING,
        start,
    };
    let log = drive(weave(), receiver(), 150).write(log);
    score(&contender, &NO_TUNING, &log, Withhold::KeepEvery(Micros(5 * SECOND)))
}

#[test]
fn solutions_that_are_not_valid_are_counted_after_the_settling_time() {
    let still = |start: &StartState, _: &Tuning| Ok(Still::boxed(start, 140 * SECOND, u64::MAX));
    let score = score_of(still, "validity").unwrap();
    // One after each IMU sample from 120 s to 150 s, and those from 140 s are not valid.
    assert_eq!((score.solutions, score.not_valid), (3001, 1001));
    // It stood still while the vehicle went on at 25 m/s, and had no NIS.
    assert!(score.errors.median > 1000.0, "{score:?}");
    assert!(score.nis_per_degree.is_nan(), "{score:?}");
}

#[test]
fn a_contender_that_fails_is_named_with_the_reason() {
    let refuse = |_: &StartState, _: &Tuning| Err(NavError::Invalid { what: "no thanks" });
    let error = score_of(refuse, "refusal").unwrap_err();
    assert!(error.contains("still") && error.contains("no thanks"), "{error}");

    let lost = |start: &StartState, _: &Tuning| Ok(Still::boxed(start, u64::MAX, 130 * SECOND));
    let error = score_of(lost, "lost").unwrap_err();
    assert!(error.contains("still") && error.contains("position"), "{error}");
}
