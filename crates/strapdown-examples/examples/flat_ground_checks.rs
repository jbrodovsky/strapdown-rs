//! Four checks of the navigator for flat ground: does it know how wrong it is, what does the time of a late fix matter,
//! does it find itself again after somebody has carried the robot away, and how often do poses have to come if there is
//! nothing else?

use std::error::Error;
use std::io::{Write, stdout};

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, velocity};
use strapdown::{
    DifferentialDrive, Estimator, Geodetic, LatitudeLongitude, Ltp, Micros, NavError, PlanarConfig, PlanarNavigator,
    PlanarPose, PlanarStart, Plant, Position, SensorEvent, SensorSample, SensorSource, SourceId, TangentPlane, Vec3,
};
use strapdown_examples::figure::{Color, Corner, Figure, save_panels};
use strapdown_examples::{ExampleResult, wants_figure};
use strapdown_physics::{
    DifferentialRover, ImuErrors, OdometryErrors, PoseErrors, RoverConfig, Seed, SensorErrors, SensorSuite,
    SimulatedPlant,
};

const RUNS: u32 = 60;
const DURATION: Micros = Micros(60_000_000);
const TICK: usize = 10_000;
/// When somebody picks the robot up.
const CARRIED_AT: Micros = Micros(20_000_000);
/// How far it is carried to the east, in metres.
const CARRIED: f64 = 2.0;
/// The times between poses to try, in microseconds. If they came any less often, 30 ms late as they are, the navigator would
/// say now and then that nothing shows the motion.
const POSE_INTERVALS: [u64; 5] = [10_000, 20_000, 50_000, 100_000, 200_000];

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn speed(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn turning(number: f64) -> AngularVelocity {
    AngularVelocity::new::<angular_velocity::radian_per_second>(number)
}

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

/// Encoders at 50 Hz, on wheels whose size and distance are known to 0.5%.
fn wheels() -> OdometryErrors {
    OdometryErrors {
        source: SourceId(1),
        forward: Some(speed(0.01)),
        right: Some(speed(0.01)),
        turn_rate: Some(turning(0.05)),
        speed_scale: 0.005,
        turn_scale: 0.005,
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(0),
    }
}

/// Motion capture at 50 Hz, 30 ms late.
fn motion_capture() -> PoseErrors {
    PoseErrors {
        source: SourceId(3),
        position: meters(0.002),
        heading: Some(degrees(0.5)),
        lever_arm: Vec3::zeros(),
        interval: Micros(20_000),
        first_at: Micros(0),
        delay: Micros(30_000),
    }
}

/// A tag on the wall every second, 200 ms late.
fn tags() -> PoseErrors {
    PoseErrors {
        position: meters(0.03),
        heading: Some(degrees(2.0)),
        interval: Micros(1_000_000),
        delay: Micros(200_000),
        ..motion_capture()
    }
}

/// What a robot has on board, and what happens to its events on the way.
#[derive(Clone, Copy)]
struct Setup {
    name: &'static str,
    odometry: Option<OdometryErrors>,
    fixes: Option<PoseErrors>,
    has_imu: bool,
    /// How abruptly the navigator thinks that the robot may turn. `None` for the default.
    turn_rate_change: Option<AngularVelocity>,
    /// A fix is stamped with the time at which it comes, and not with that at which it was measured.
    forgets_delay: bool,
    is_carried: bool,
}

impl Setup {
    /// A robot with these wheels, and without an IMU.
    fn with_wheels(name: &'static str, fixes: Option<PoseErrors>) -> Self {
        Self {
            name,
            odometry: Some(wheels()),
            fixes,
            has_imu: false,
            turn_rate_change: None,
            forgets_delay: false,
            is_carried: false,
        }
    }
}

/// The position error every tenth of a second, over all runs, in metres.
struct Course {
    /// The root of its mean square.
    error: Vec<f64>,
    /// The same, as the navigator states it.
    stated: Vec<f64>,
}

impl Course {
    fn after(&self, second: usize) -> (f64, f64) {
        let row = second.saturating_mul(10);
        let at = |numbers: &[f64]| numbers.get(row).map_or(f64::NAN, |number| number * 100.0);
        (at(&self.error), at(&self.stated))
    }
}

/// Moments in seconds, with these lengths in centimetres.
fn points(lengths: &[f64]) -> impl Iterator<Item = (f64, f64)> {
    (0_u32..)
        .zip(lengths)
        .map(|(row, length)| (f64::from(row) / 10.0, length * 100.0))
}

fn plane() -> Result<TangentPlane, NavError> {
    let place = LatitudeLongitude {
        latitude: degrees(45.0),
        longitude: degrees(10.0),
    };
    Ok(TangentPlane::new(Geodetic::new(place, meters(100.0))?))
}

/// How far the robot has been carried by `time`.
fn way_carried(setup: &Setup, time: Micros) -> Vec3<Ltp, Position> {
    let is_away = setup.is_carried && time >= CARRIED_AT;
    let east = if is_away { CARRIED } else { 0.0 };
    Vec3::north_east_down::<length::meter>(0.0, east, 0.0)
}

/// What the navigator gets when the sensors give `event`.
fn on_its_way(setup: &Setup, plane: &TangentPlane, mut event: SensorEvent) -> SensorEvent {
    if let SensorSample::Position(fix) = &mut event.sample {
        fix.position = fix.position + plane.axes() * way_carried(setup, event.measured_at);
    }
    if setup.forgets_delay && matches!(event.sample, SensorSample::Position(_) | SensorSample::Heading(_)) {
        event.measured_at = event.available_at;
    }
    event
}

/// Drives one robot for a minute. Gives the squared error of its position every tenth of a second, and what the navigator
/// takes for its mean.
fn drive(setup: &Setup, seed: u32) -> Result<Vec<(f64, f64)>, NavError> {
    let plane = plane()?;
    let mut squares = Vec::new();
    run(setup, seed, &mut |now, rover, navigator| {
        let (truth, solution) = (rover.pose(), navigator.solution());
        let truth = Vec3::north_east_down::<length::meter>(
            truth.north.get::<length::meter>(),
            truth.east.get::<length::meter>(),
            0.0,
        ) + way_carried(setup, now);
        let error = plane.to_local(&solution.position) - truth;
        squares.push((
            error.si().xy().norm_squared(),
            solution.position_covariance.si().trace(),
        ));
    })?;
    Ok(squares)
}

/// Drives one robot for a minute, and shows `look` where it is and where it thinks to be every tenth of a second.
fn run(
    setup: &Setup,
    seed: u32,
    look: &mut dyn FnMut(Micros, &DifferentialRover, &PlanarNavigator),
) -> Result<(), NavError> {
    let plane = plane()?;
    let start = PlanarStart {
        time: Micros(0),
        pose: PlanarPose::default(),
        position_sigma: meters(0.01),
        heading_sigma: degrees(1.0),
    };
    let config = PlanarConfig::new(plane);
    let config = PlanarConfig {
        turn_rate_change: setup.turn_rate_change.unwrap_or(config.turn_rate_change),
        ..config
    };
    let mut navigator = PlanarNavigator::new(config, start)?;
    let geometry = DifferentialDrive::new(meters(0.033), meters(0.16))?;
    let config = RoverConfig::new(plane, geometry);
    let config = RoverConfig {
        imu_interval: config.imu_interval.filter(|_| setup.has_imu),
        ..config
    };
    let errors = SensorErrors {
        odometry: [setup.odometry, None],
        pose: setup.fixes,
        ..SensorErrors::new(ImuErrors {
            accel_turn_on: Acceleration::new::<acceleration::meter_per_second_squared>(0.2),
            gyro_turn_on: AngularVelocity::new::<angular_velocity::degree_per_second>(0.7),
            ..ImuErrors::bmi088()
        })
    };
    let suite = SensorSuite::new(errors, Seed::single(u64::from(seed)))?;
    let mut rover = DifferentialRover::new(config, suite, Micros(0), PlanarPose::default())?;

    for now in (0..=DURATION.0).step_by(TICK).map(Micros) {
        // A new speed and turn rate every two seconds, which look random and are others in each run.
        let part = (now.as_seconds() / 2.0).floor() + f64::from(seed);
        let forward = 0.2_f64.mul_add((part * 2.4).sin(), 0.25);
        rover.command(&geometry.wheel_rates(speed(forward), turning(1.2 * (part * 1.7).sin())))?;
        rover.advance(now)?;
        while let Some(event) = rover.next()? {
            navigator.handle(&on_its_way(setup, &plane, event), &mut |_report| {})?;
        }
        navigator.advance(now)?;
        if now.0.is_multiple_of(100_000) {
            look(now, &rover, &navigator);
        }
    }
    Ok(())
}

/// The root of the mean square error of the speed ahead, in m/s, of robots with these poses and nothing else.
fn speed_error(fixes: PoseErrors) -> Result<f64, NavError> {
    let setup = Setup {
        odometry: None,
        ..Setup::with_wheels("poses", Some(fixes))
    };
    let (mut sum, mut count) = (0.0, 0_u32);
    for seed in 0..RUNS {
        run(&setup, seed, &mut |_, rover, navigator| {
            let (truth, estimate) = (rover.true_state().velocity.norm(), navigator.solution().velocity.norm());
            sum += (estimate - truth).get::<velocity::meter_per_second>().powi(2);
            count = count.saturating_add(1);
        })?;
    }
    Ok((sum / f64::from(count)).sqrt())
}

/// Drives all robots with this setup.
fn check(setup: &Setup) -> Result<Course, NavError> {
    let runs = (0..RUNS)
        .map(|seed| drive(setup, seed))
        .collect::<Result<Vec<_>, _>>()?;
    let rows = runs.first().map_or(0, Vec::len);
    let root_mean = |part: fn(&(f64, f64)) -> f64| {
        let mean = |row| runs.iter().filter_map(|run| run.get(row)).map(part).sum::<f64>() / f64::from(RUNS);
        (0..rows).map(|row| mean(row).sqrt()).collect()
    };
    Ok(Course {
        error: root_mean(|(error, _)| *error),
        stated: root_mean(|(_, stated)| *stated),
    })
}

/// Whether the navigator is about as wrong as it says.
fn check_uncertainty(out: &mut impl Write) -> ExampleResult {
    let setups = [
        Setup::with_wheels("wheels", None),
        Setup::with_wheels("wheels and tags", Some(tags())),
        Setup {
            odometry: None,
            has_imu: true,
            ..Setup::with_wheels("IMU and motion capture", Some(motion_capture()))
        },
    ];
    writeln!(
        out,
        "Error of the position after 60 s, true and stated, in centimetres:"
    )?;
    let mut panels = Vec::new();
    let corners = [Corner::UpperLeft, Corner::LowerRight, Corner::UpperRight];
    for (setup, corner) in setups.iter().zip(corners) {
        let course = check(setup)?;
        let (error, stated) = course.after(60);
        writeln!(out, "{:>24}{error:>8.2}{stated:>8.2}", setup.name)?;
        let label = format!("{}: true error", setup.name);
        panels.push(
            Figure::new("time (s)", "error (cm)")
                .legend(corner)
                .line(&label, Color::Blue, points(&course.error))
                .dashed("stated", Color::Orange, points(&course.stated)),
        );
    }
    let calm = check(&Setup {
        turn_rate_change: Some(turning(0.5)),
        ..Setup::with_wheels("wheels, turning calmly", None)
    })?;
    let (error, stated) = calm.after(60);
    writeln!(out, "{:>24}{error:>8.2}{stated:>8.2}", "wheels, turning calmly")?;
    save(out, "flat_ground_uncertainty", &panels)
}

/// What it is worth to know when a fix was measured.
fn check_late_fixes(out: &mut impl Write) -> ExampleResult {
    writeln!(
        out,
        "Error of the position after 60 s in centimetres, by the time that a fix has:"
    )?;
    let mut panels = Vec::new();
    for (name, fixes, corner) in [
        ("tags, 200 ms late", tags(), Corner::LowerRight),
        ("motion capture, 30 ms late", motion_capture(), Corner::MiddleRight),
    ] {
        let setup = Setup::with_wheels(name, Some(fixes));
        let known = check(&setup)?;
        let forgotten = check(&Setup {
            forgets_delay: true,
            ..setup
        })?;
        let ((known_error, _), (forgotten_error, _)) = (known.after(60), forgotten.after(60));
        writeln!(
            out,
            "{name:>28}: measured{known_error:>6.2}, arrived{forgotten_error:>6.2}"
        )?;
        let label = format!("{name}, taken for new");
        panels.push(
            Figure::new("time (s)", "error (cm)")
                .legend(corner)
                .line(&label, Color::Orange, points(&forgotten.error))
                .line("compared with where it was then", Color::Blue, points(&known.error)),
        );
    }
    save(out, "flat_ground_late", &panels)
}

/// How long it takes to find a robot again that was carried away.
fn check_carried(out: &mut impl Write) -> ExampleResult {
    let mut figure = Figure::new("time (s)", "error of the position (cm)").legend(Corner::UpperRight);
    for (name, fixes, color) in [
        ("wheels and tags", tags(), Color::Orange),
        ("wheels and motion capture", motion_capture(), Color::Blue),
    ] {
        let course = check(&Setup {
            is_carried: true,
            ..Setup::with_wheels(name, Some(fixes))
        })?;
        let lost = course.error.iter().skip(200).take_while(|error| **error > 0.1).count();
        let seconds = f64::from(u32::try_from(lost)?) / 10.0;
        writeln!(out, "Carried 2 m away, {name}: within 10 cm again after {seconds:.1} s")?;
        let around = points(&course.error).filter(|(time, _)| (15.0..=35.0).contains(time));
        figure = figure.line(name, color, around);
    }
    save(out, "flat_ground_carried", &[figure])
}

/// How well a robot that has nothing but poses knows its speed, by how often they come.
fn check_poses_alone(out: &mut impl Write) -> ExampleResult {
    writeln!(
        out,
        "Error of the speed in cm/s with poses alone, by the time between them:"
    )?;
    write!(out, "{:>28}", "ms")?;
    for interval in POSE_INTERVALS {
        write!(out, "{:>7}", interval / 1000)?;
    }
    writeln!(out)?;
    let mut figure = Figure::new("time between poses (ms)", "error of the speed (cm/s)").legend(Corner::UpperLeft);
    for (name, fixes, color) in [
        ("good to 2 mm and 0.5 deg", motion_capture(), Color::Blue),
        ("good to 3 cm and 2 deg", tags(), Color::Orange),
    ] {
        write!(out, "{name:>28}")?;
        let mut course = Vec::new();
        for interval in POSE_INTERVALS {
            let fixes = PoseErrors {
                interval: Micros(interval),
                delay: Micros(30_000),
                ..fixes
            };
            let error = 100.0 * speed_error(fixes)?;
            write!(out, "{error:>7.1}")?;
            course.push((Micros(interval).as_seconds() * 1000.0, error));
        }
        writeln!(out)?;
        figure = figure.line(name, color, course);
    }
    save(out, "flat_ground_poses", &[figure])
}

fn save(out: &mut impl Write, name: &str, panels: &[Figure]) -> ExampleResult {
    if wants_figure() {
        writeln!(out, "wrote {}", save_panels(name, panels)?.display())?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut out = stdout().lock();
    check_uncertainty(&mut out)?;
    check_late_fixes(&mut out)?;
    check_carried(&mut out)?;
    check_poses_alone(&mut out)
}
