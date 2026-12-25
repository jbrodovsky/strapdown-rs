//! Cameras on the ceiling that see a marker on the robot.

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, Exp1, StandardNormal};
use strapdown::nalgebra::{Matrix2, Vector2};
use strapdown::uom::si::angle::{degree, radian};
use strapdown::uom::si::f64::{Angle, Length, Time};
use strapdown::uom::si::length::{meter, millimeter};
use strapdown::uom::si::time::second;
use strapdown::{Micros, NavError, PlanarPose, SensorEvent, SourceId, TangentPlane};
use strapdown_physics::Seed;

use super::{SeenPose, Watch, mounted};
use crate::error::{check_not_negative, check_positive};
use crate::geometry::Place;

/// What the random numbers of motion capture are for.
const MOTION_CAPTURE_STREAM: u32 = 101;

/// How often somebody or something stands between the cameras and the robot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hiding {
    /// How long the robot is seen on average before it is hidden.
    pub seen_for: Time,
    /// How long it is hidden on average.
    pub hidden_for: Time,
}

/// What a [`MotionCapture`] is like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionCaptureConfig {
    /// Which sensor its fixes say that they are from.
    pub source: SourceId,
    /// The standard deviation of the position along each axis.
    pub position_noise: Length,
    /// The standard deviation of the heading.
    pub heading_noise: Angle,
    /// Where the marker is on the robot.
    pub mounting: PlanarPose,
    /// The corner of the volume that is furthest south and west: north and east on the plane.
    pub south_west: [Length; 2],
    /// The opposite corner.
    pub north_east: [Length; 2],
    /// How often it loses the robot within the volume. `None` if never.
    pub hiding: Option<Hiding>,
    /// The time from one pose to the next.
    pub interval: Micros,
    /// How long after it was measured a pose is available.
    pub delay: Micros,
}

impl MotionCaptureConfig {
    /// Motion capture that sees this volume: 100 poses a second, good to 1 mm and 0.3 degrees and 10 ms late. Nothing ever
    /// hides the robot.
    ///
    /// These are round numbers for a system in a lab, and not those of one product.
    pub fn new(south_west: [Length; 2], north_east: [Length; 2]) -> Self {
        Self {
            source: SourceId(10),
            position_noise: Length::new::<millimeter>(1.0),
            heading_noise: Angle::new::<degree>(0.3),
            mounting: PlanarPose::default(),
            south_west,
            north_east,
            hiding: None,
            interval: Micros(10_000),
            delay: Micros(10_000),
        }
    }

    fn check(&self) -> Result<(), NavError> {
        check_positive(self.position_noise.value, "motion capture position noise")?;
        check_positive(self.heading_noise.value, "motion capture heading noise")?;
        for (low, high) in self.south_west.iter().zip(&self.north_east) {
            check_not_negative(low.value.abs(), "motion capture volume")?;
            check_positive((*high - *low).value, "motion capture volume")?;
        }
        if let Some(hiding) = &self.hiding {
            check_positive(hiding.seen_for.value, "motion capture hiding")?;
            check_positive(hiding.hidden_for.value, "motion capture hiding")?;
        }
        if !Place::new(&self.mounting).is_finite() {
            return Err(NavError::NonFinite {
                what: "motion capture mounting",
            });
        }
        if self.interval == Micros(0) {
            return Err(NavError::Invalid {
                what: "motion capture interval: zero",
            });
        }
        Ok(())
    }

    fn sees(&self, position: Vector2<f64>) -> bool {
        let corner = |corner: [Length; 2]| Vector2::from(corner.map(|length| length.get::<meter>()));
        let (low, high) = (corner(self.south_west), corner(self.north_east));
        position.inf(&high) == position && position.sup(&low) == position
    }
}

/// Simulated motion capture, which gives a position and a heading at a steady pace while it sees the robot.
///
/// It loses the robot when the marker leaves the volume, or when it is hidden. Then nothing comes: there is no message
/// that says so, as with most real systems. The noise and the hiding come from a seed.
///
/// # Examples
///
/// A robot that drives out of the volume:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::length::meter;
/// use strapdown::{Geodetic, LatitudeLongitude, Micros, PlanarPose, TangentPlane};
/// use strapdown_physics::Seed;
/// use strapdown_world::{MotionCapture, MotionCaptureConfig};
///
/// let metres = Length::new::<meter>;
/// let place = LatitudeLongitude { latitude: Angle::default(), longitude: Angle::default() };
/// let plane = TangentPlane::new(Geodetic::new(place, metres(0.0))?);
/// let config = MotionCaptureConfig::new([metres(-2.0); 2], [metres(2.0); 2]);
/// let mut cameras = MotionCapture::new(config, plane, Seed::single(1))?;
///
/// let mut events = 0;
/// for step in 0..400 {
///     let pose = PlanarPose { north: metres(f64::from(step) * 0.01), ..PlanarPose::default() };
///     cameras.observe(Micros(u64::from(step as u32) * 10_000), &pose)?;
///     events += std::iter::from_fn(|| cameras.next_event()).count();
/// }
/// // A position and a heading for each of the first 2 m.
/// assert_eq!(events, 2 * 201);
/// # Ok::<(), strapdown::NavError>(())
/// ```
#[derive(Clone, Debug)]
pub struct MotionCapture {
    config: MotionCaptureConfig,
    plane: TangentPlane,
    noise: ChaCha12Rng,
    hiding: ChaCha12Rng,
    watch: Watch,
    /// Whether it is hidden, and until when that stays. `None` before the first call.
    hidden: Option<(bool, Micros)>,
}

impl MotionCapture {
    /// Motion capture on this `plane`, which takes its first pose when it first [observes](Self::observe).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of `config` can't be used.
    pub fn new(config: MotionCaptureConfig, plane: TangentPlane, seed: Seed) -> Result<Self, NavError> {
        config.check()?;
        Ok(Self {
            watch: Watch::new(config.interval, config.delay),
            config,
            plane,
            noise: seed.generator(MOTION_CAPTURE_STREAM),
            hiding: seed.generator(HIDING_STREAM),
            hidden: None,
        })
    }

    /// Looks at the robot if a pose is due `now`. Call it after each step of the simulation.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `pose` isn't finite. Nothing has changed then.
    pub fn observe(&mut self, now: Micros, pose: &PlanarPose) -> Result<(), NavError> {
        let marker = mounted(pose, &self.config.mounting);
        if !marker.is_finite() {
            return Err(NavError::NonFinite { what: "robot pose" });
        }
        if !self.watch.is_due(now) {
            return Ok(());
        }
        // Drawn even if nothing is seen, so that hiding the robot changes nothing for later.
        let [north, east, turn]: [f64; 3] = std::array::from_fn(|_| StandardNormal.sample(&mut self.noise));
        let is_hidden = self.is_hidden(now);
        if is_hidden || !self.config.sees(marker.position) {
            return Ok(());
        }
        let sigma = self.config.position_noise.get::<meter>();
        let heading_sigma = self.config.heading_noise.get::<radian>();
        let seen = SeenPose {
            source: self.config.source,
            position: marker.position + Vector2::new(north, east) * sigma,
            covariance: Matrix2::identity() * (sigma * sigma),
            heading: pose.heading.get::<radian>() + turn * heading_sigma,
            heading_variance: heading_sigma * heading_sigma,
            mounting: Place::new(&self.config.mounting),
        };
        self.watch.put(now, &seen, &self.plane);
        Ok(())
    }

    /// The next position or heading that is available, or `None` if there is none for now.
    pub fn next_event(&mut self) -> Option<SensorEvent> {
        self.watch.take()
    }

    /// Whether something stands in the way. It takes turns with not, for random times.
    fn is_hidden(&mut self, now: Micros) -> bool {
        let Some(hiding) = self.config.hiding else {
            return false;
        };
        let mut lasts = |is_hidden: bool, from: Micros| {
            let mean = if is_hidden { hiding.hidden_for } else { hiding.seen_for };
            let part: f64 = Exp1.sample(&mut self.hiding);
            // At least one microsecond, so that this comes to an end.
            let time = Micros::from_seconds(mean.get::<second>() * part).unwrap_or(Micros(u64::MAX));
            Micros(from.0.saturating_add(time.0.max(1)))
        };
        let (mut is_hidden, mut until) = self.hidden.unwrap_or_else(|| (false, lasts(false, now)));
        while until <= now {
            is_hidden = !is_hidden;
            until = lasts(is_hidden, until);
        }
        self.hidden = Some((is_hidden, until));
        is_hidden
    }
}

/// What the random times of the hiding are for.
const HIDING_STREAM: u32 = 102;
