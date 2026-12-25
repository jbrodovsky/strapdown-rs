//! A lidar that turns and sees a slice of the room.

use std::collections::VecDeque;

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, StandardNormal, StandardUniform};
use strapdown::uom::si::angle::radian;
use strapdown::uom::si::f64::{Angle, Length};
use strapdown::uom::si::length::{centimeter, meter};
use strapdown::{LaserScan, Micros, NavError, PlanarPose};
use strapdown_physics::Seed;

use crate::Scene;
use crate::error::{check_not_negative, check_positive};
use crate::geometry::{Place, towards};

/// What the random numbers of a lidar are for. The purposes from 100 to 199 belong to this crate.
const LIDAR_STREAM: u32 = 100;

/// What a [`Lidar`] is like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LidarConfig {
    /// How many beams one turn has.
    pub beams: u32,
    /// How long one turn takes.
    pub turn: Micros,
    /// Where the first beam points, from the forward axis of the sensor towards the right.
    pub first_angle: Angle,
    /// How far one turn goes: positive to the right, and negative to the left. A sensor that doesn't see all around sweeps
    /// less than a whole turn, and is taken to need the full time for it.
    pub sweep: Angle,
    /// It sees nothing nearer than this.
    pub smallest_range: Length,
    /// It sees nothing farther than this.
    pub largest_range: Length,
    /// The standard deviation of the noise of each range.
    pub noise: Length,
    /// How often a beam doesn't come back though something is there: 0.01 is one in a hundred. Black and shiny things do that.
    pub missing: f64,
    /// Where it is on the robot: ahead of the point that the robot's pose describes, to the right of it, and turned.
    pub mounting: PlanarPose,
    /// How long after its last beam a scan is available.
    pub delay: Micros,
}

impl LidarConfig {
    /// The kind of lidar that small robots have: 360 beams ten times a second, from 0.15 to 12 m, with 1 cm of noise. One
    /// beam in a hundred is missing, and a scan is available 5 ms after its end. It sits in the middle of the robot.
    ///
    /// These are round numbers for such sensors, and not those of one datasheet.
    pub fn small() -> Self {
        Self {
            beams: 360,
            turn: Micros(100_000),
            first_angle: Angle::new::<radian>(-std::f64::consts::PI),
            sweep: Angle::new::<radian>(std::f64::consts::TAU),
            smallest_range: Length::new::<meter>(0.15),
            largest_range: Length::new::<meter>(12.0),
            noise: Length::new::<centimeter>(1.0),
            missing: 0.01,
            mounting: PlanarPose::default(),
            delay: Micros(5_000),
        }
    }

    fn check(&self) -> Result<(), NavError> {
        if self.beams == 0 || self.turn == Micros(0) {
            return Err(NavError::Invalid {
                what: "lidar: no beams, or a turn without a duration",
            });
        }
        if !Place::new(&self.mounting).is_finite() {
            return Err(NavError::NonFinite { what: "lidar mounting" });
        }
        check_not_negative(self.first_angle.value.abs(), "lidar first angle")?;
        check_positive(self.sweep.value.abs(), "lidar sweep")?;
        check_not_negative(self.smallest_range.value, "lidar smallest range")?;
        check_positive((self.largest_range - self.smallest_range).value, "lidar largest range")?;
        check_not_negative(self.noise.value, "lidar noise")?;
        check_not_negative(self.missing, "lidar missing returns")
    }

    fn angle_step(&self) -> Angle {
        self.sweep / f64::from(self.beams)
    }
}

/// One turn of a [`Lidar`].
#[derive(Clone, Debug, PartialEq)]
pub struct Scan {
    /// When it can first be used.
    pub available_at: Micros,
    started_at: Micros,
    duration: Micros,
    config: LidarConfig,
    ranges: Vec<Option<Length>>,
}

impl Scan {
    /// The scan as whatever uses it takes it.
    pub fn view(&self) -> LaserScan<'_> {
        LaserScan {
            started_at: self.started_at,
            duration: self.duration,
            first_angle: self.config.first_angle,
            angle_step: self.config.angle_step(),
            smallest_range: self.config.smallest_range,
            largest_range: self.config.largest_range,
            ranges: &self.ranges,
        }
    }
}

/// A simulated 2D lidar.
///
/// Its beams go out one after the other, each from where the robot is at that moment. So the scan of a robot that moves is
/// smeared, as a real one is: a robot that turns with 1 rad/s has turned by 6 degrees between the first and the last beam.
///
/// The noise comes from a seed. The same seed, the same way and the same room give the same scans, bit for bit.
///
/// # Examples
///
/// ```
/// use strapdown::Micros;
/// use strapdown_physics::Seed;
/// use strapdown_world::{FloorPlan, Lidar, LidarConfig, Scene};
///
/// let scene = Scene::new(FloorPlan::office()?);
/// let mut lidar = Lidar::new(LidarConfig::small(), Seed::single(1))?;
/// let pose = scene.plan().start();
/// // A robot that stands still for half a second.
/// let mut scans = 0;
/// for step in 0..=50 {
///     lidar.observe(Micros(step * 10_000), &pose, &scene)?;
///     while let Some(scan) = lidar.next_scan() {
///         assert_eq!(scan.view().ranges.len(), 360);
///         scans += 1;
///     }
/// }
/// // The fifth is over but still on its way.
/// assert_eq!(scans, 4);
/// # Ok::<(), strapdown_world::WorldError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Lidar {
    config: LidarConfig,
    rng: ChaCha12Rng,
    /// When the robot was last seen, and where.
    seen: Option<(Micros, Place)>,
    /// When the present turn began.
    started_at: Micros,
    /// The ranges of the present turn so far.
    ranges: Vec<Option<Length>>,
    /// Scans that haven't been taken, the oldest first.
    ready: VecDeque<Scan>,
}

impl Lidar {
    /// A lidar that begins its first turn when it first [observes](Self::observe).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of `config` can't be used.
    pub fn new(config: LidarConfig, seed: Seed) -> Result<Self, NavError> {
        config.check()?;
        Ok(Self {
            config,
            rng: seed.generator(LIDAR_STREAM),
            seen: None,
            started_at: Micros(0),
            ranges: Vec::new(),
            ready: VecDeque::new(),
        })
    }

    /// Sends out every beam that is due until `now`, when the robot is at `pose`.
    ///
    /// Between two calls the robot is taken to move in a straight line and to turn steadily, and the room to stay as it is
    /// now. So call this after each step of the simulation, such as every 10 ms. The heading must not jump by a whole turn,
    /// and that of a simulated rover doesn't.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::TimeMismatch`] if `now` is before the last call, and [`NavError::NonFinite`] if the pose isn't
    /// finite. Nothing has changed then.
    pub fn observe(&mut self, now: Micros, pose: &PlanarPose, scene: &Scene) -> Result<(), NavError> {
        let place = Place::new(pose);
        if !place.is_finite() {
            return Err(NavError::NonFinite { what: "robot pose" });
        }
        let (before, from) = *self.seen.get_or_insert_with(|| {
            self.started_at = now;
            (now, place)
        });
        let passed = now.since(before).ok_or(NavError::TimeMismatch {
            expected: before,
            found: now,
        })?;
        loop {
            let due = self.next_beam_at();
            if due > now {
                break;
            }
            let part = due.since(before).unwrap_or_default().as_seconds() / passed.as_seconds();
            // Not a number if no time has passed.
            let robot = from.towards(&place, if part.is_finite() { part } else { 1.0 });
            self.send_beam(&robot, scene);
        }
        self.seen = Some((now, place));
        Ok(())
    }

    /// The next scan that is available, or `None` if there is none for now.
    pub fn next_scan(&mut self) -> Option<Scan> {
        let (now, _) = self.seen?;
        let is_available = self.ready.front()?.available_at <= now;
        is_available.then(|| self.ready.pop_front()).flatten()
    }

    fn next_beam_at(&self) -> Micros {
        let sent = self.ranges.len() as u64;
        let since_start = self
            .config
            .turn
            .0
            .saturating_mul(sent)
            .checked_div(u64::from(self.config.beams));
        Micros(self.started_at.0.saturating_add(since_start.unwrap_or(0)))
    }

    /// Measures one range from where the robot is, and ends the turn if it was the last.
    fn send_beam(&mut self, robot: &Place, scene: &Scene) {
        let config = &self.config;
        let sensor = robot.of_mounted(&Place::new(&config.mounting));
        let angle = config.first_angle + config.angle_step() * self.ranges.len() as f64;
        let direction = towards(sensor.heading + angle.get::<radian>());
        // Drawn for every beam, so that a wall more or less changes nothing for the other beams.
        let noise: f64 = StandardNormal.sample(&mut self.rng);
        let luck: f64 = StandardUniform.sample(&mut self.rng);
        let reach = config.largest_range.get::<meter>();
        let range = scene
            .cast(sensor.position, direction, reach)
            .filter(|_| luck >= config.missing)
            .map(|range| Length::new::<meter>(range) + config.noise * noise)
            .filter(|range| (config.smallest_range..=config.largest_range).contains(range));
        self.ranges.push(range);
        if self.ranges.len() as u64 >= u64::from(config.beams) {
            self.end_turn();
        }
    }

    fn end_turn(&mut self) {
        let last_beam = self.next_beam_at();
        self.ready.push_back(Scan {
            available_at: Micros(last_beam.0.saturating_add(self.config.delay.0)),
            started_at: self.started_at,
            duration: self.config.turn,
            config: self.config,
            ranges: std::mem::take(&mut self.ranges),
        });
        self.started_at = last_beam;
    }
}
