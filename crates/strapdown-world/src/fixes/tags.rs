//! A camera on the robot that sees tags on the walls.

use rand_chacha::ChaCha12Rng;
use rand_distr::{Distribution, StandardNormal};
use strapdown::nalgebra::{Matrix2x3, Matrix3, Rotation2, Vector2};
use strapdown::uom::si::angle::radian;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length::meter;
use strapdown::{Micros, NavError, PlanarPose, SensorEvent, SourceId, TangentPlane};
use strapdown_physics::Seed;

use super::tag_pose::{Corners, Optics, Solution, TagView};
use super::{SeenPose, Watch, mounted};
use crate::Scene;
use crate::error::{check_not_negative, check_positive};
use crate::geometry::Place;

/// What the random numbers of a tag camera are for.
const TAG_STREAM: u32 = 103;

/// How far in front of a wall a tag still counts as being on it, in metres.
const ON_THE_WALL: f64 = 0.05;

/// Two explanations of a picture whose angles differ by less than this, in radians, are taken for one.
const SAME: f64 = 0.02;

/// A flat square tag on a wall, such as an `AprilTag`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tag {
    /// Where the middle of it is. Its heading is the way that it faces, away from the wall.
    pub place: PlanarPose,
    /// The side of the black square.
    pub size: Length,
}

impl Tag {
    pub(crate) fn check(&self) -> Result<(), NavError> {
        check_positive(self.size.value, "tag size")?;
        if !Place::new(&self.place).is_finite() {
            return Err(NavError::NonFinite { what: "tag place" });
        }
        Ok(())
    }
}

/// What a [`TagCamera`] is like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TagCameraConfig {
    /// Which sensor its fixes say that they are from.
    pub source: SourceId,
    /// Where the camera is on the robot, and which way it looks.
    pub mounting: PlanarPose,
    /// The focal length in pixels.
    pub focal_length: f64,
    /// How wide the picture is in pixels.
    pub width: f64,
    /// The standard deviation of where a corner is found, in pixels.
    pub corner_noise: f64,
    /// A tag that is narrower or lower than this in the picture isn't found, in pixels.
    pub smallest_tag: f64,
    /// Up to which ambiguity a tag is used: from 0 to 1.
    ///
    /// A flat tag that is far away or seen from nearly straight ahead looks almost the same whether its left or its right edge is
    /// the nearer one. The ambiguity is the misfit of the better explanation over that of the worse one. At 1, every tag is
    /// used, and now and then the wrong explanation is taken. Many who use tags drop those above 0.2.
    pub largest_ambiguity: f64,
    /// The time from one picture to the next.
    pub interval: Micros,
    /// How long after the picture was taken its fixes are available.
    pub delay: Micros,
}

impl TagCameraConfig {
    /// A small camera that looks ahead: 640 pixels for 56 degrees, ten pictures a second, 50 ms late. It finds corners to
    /// 0.3 pixels and tags from 16 pixels on, and drops those whose ambiguity is above 0.2.
    ///
    /// These are round numbers, and not those of one camera or one detector.
    pub fn small() -> Self {
        Self {
            source: SourceId(11),
            mounting: PlanarPose::default(),
            focal_length: 600.0,
            width: 640.0,
            corner_noise: 0.3,
            smallest_tag: 16.0,
            largest_ambiguity: 0.2,
            interval: Micros(100_000),
            delay: Micros(50_000),
        }
    }

    fn check(&self) -> Result<(), NavError> {
        for (number, what) in [
            (self.focal_length, "tag camera focal length"),
            (self.width, "tag camera width"),
            (self.corner_noise, "tag camera corner noise"),
            (self.smallest_tag, "tag camera smallest tag"),
        ] {
            check_positive(number, what)?;
        }
        check_not_negative(self.largest_ambiguity, "tag camera ambiguity")?;
        if !Place::new(&self.mounting).is_finite() {
            return Err(NavError::NonFinite {
                what: "tag camera mounting",
            });
        }
        if self.interval == Micros(0) {
            return Err(NavError::Invalid {
                what: "tag camera interval: zero",
            });
        }
        Ok(())
    }

    /// Whether these corners are in the picture, and far enough apart.
    fn finds(&self, corners: &Corners) -> bool {
        let [upper_left, lower_left, upper_right, lower_right] = corners;
        let width = upper_right.x - upper_left.x;
        let lowest = (lower_left.y - upper_left.y).min(lower_right.y - upper_right.y);
        let is_inside = corners.iter().all(|corner| corner.x.abs() <= self.width / 2.0);
        is_inside && width.min(lowest) >= self.smallest_tag
    }
}

/// A simulated camera that finds tags of known place, and from each of them where the robot is.
///
/// It takes the four corners of a tag as a camera sees them, adds noise to each, and works out from those how the camera
/// stands to the tag, as a real detector does. So all that is known of tags comes about by itself:
///
/// - The fix gets worse with the distance and with a steep angle, and states so.
/// - A tag that is far away, nearly edge on, outside the picture or behind something isn't seen.
/// - A flat tag has two possible orientations, and now and then [the wrong one](TagCameraConfig::largest_ambiguity) is
///   taken. The heading is then off by twice the angle at which the tag is seen, and the position accordingly.
///
/// The camera is level and as high as the tags. Its picture has no blur, however fast the robot turns.
///
/// Each tag gives a position and a heading. **Their errors go together**, because a wrong angle makes both wrong, but the
/// two events can't say so.
///
/// # Examples
///
/// A robot 2 m away from a tag, which it faces:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{Geodetic, LatitudeLongitude, Micros, PlanarPose, TangentPlane};
/// use strapdown_physics::Seed;
/// use strapdown_world::{FloorPlan, Scene, Tag, TagCamera, TagCameraConfig};
///
/// let metres = Length::new::<length::meter>;
/// let place = LatitudeLongitude { latitude: Angle::default(), longitude: Angle::default() };
/// let plane = TangentPlane::new(Geodetic::new(place, metres(0.0))?);
/// let scene = Scene::new(FloorPlan::corridor()?);
/// // On the right wall, facing west.
/// let tag = Tag {
///     place: PlanarPose { north: metres(5.0), east: metres(2.0), heading: Angle::new::<angle::degree>(-90.0) },
///     size: metres(0.2),
/// };
/// let config = TagCameraConfig { largest_ambiguity: 1.0, ..TagCameraConfig::small() };
/// let mut camera = TagCamera::new(config, plane, vec![tag], Seed::single(1))?;
///
/// let pose = PlanarPose { north: metres(5.0), east: metres(0.5), heading: Angle::new::<angle::degree>(90.0) };
/// camera.observe(Micros(0), &pose, &scene)?;
/// assert!(camera.next_event().is_none());
/// // It takes 50 ms to find the tag, which gives a position and a heading.
/// camera.observe(Micros(50_000), &pose, &scene)?;
/// assert_eq!(std::iter::from_fn(|| camera.next_event()).count(), 2);
/// # Ok::<(), strapdown_world::WorldError>(())
/// ```
#[derive(Clone, Debug)]
pub struct TagCamera {
    config: TagCameraConfig,
    plane: TangentPlane,
    tags: Vec<Tag>,
    rng: ChaCha12Rng,
    watch: Watch,
}

impl TagCamera {
    /// A camera on this `plane` that knows these `tags`, and takes its first picture when it first
    /// [observes](Self::observe).
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] or [`NavError::Invalid`] if a number of `config` or of a tag can't be used.
    pub fn new(config: TagCameraConfig, plane: TangentPlane, tags: Vec<Tag>, seed: Seed) -> Result<Self, NavError> {
        config.check()?;
        tags.iter().try_for_each(Tag::check)?;
        Ok(Self {
            watch: Watch::new(config.interval, config.delay),
            config,
            plane,
            tags,
            rng: seed.generator(TAG_STREAM),
        })
    }

    /// Takes a picture if one is due `now`. Call it after each step of the simulation.
    ///
    /// # Errors
    ///
    /// Returns [`NavError::NonFinite`] if `pose` isn't finite. Nothing has changed then.
    pub fn observe(&mut self, now: Micros, pose: &PlanarPose, scene: &Scene) -> Result<(), NavError> {
        let camera = mounted(pose, &self.config.mounting);
        if !camera.is_finite() {
            return Err(NavError::NonFinite { what: "robot pose" });
        }
        if !self.watch.is_due(now) {
            return Ok(());
        }
        for tag in &self.tags {
            // Drawn even for a tag that isn't seen, so that hiding one changes nothing for the others.
            let noise: Corners = std::array::from_fn(|_| {
                let [across, down]: [f64; 2] = std::array::from_fn(|_| StandardNormal.sample(&mut self.rng));
                Vector2::new(across, down) * self.config.corner_noise
            });
            if let Some(seen) = look_at(&self.config, tag, &camera, &noise, scene) {
                self.watch.put(now, &seen, &self.plane);
            }
        }
        Ok(())
    }

    /// The next position or heading that is available, or `None` if there is none for now.
    pub fn next_event(&mut self) -> Option<SensorEvent> {
        self.watch.take()
    }
}

/// Where the camera seems to be from what it sees of this tag, or `None` if it doesn't find it.
fn look_at(config: &TagCameraConfig, tag: &Tag, camera: &Place, noise: &Corners, scene: &Scene) -> Option<SeenPose> {
    let place = Place::new(&tag.place);
    let optics = Optics {
        size: tag.size.get::<meter>(),
        focal: config.focal_length,
    };
    let view = view_of(&place, camera);
    let is_ahead = view.ahead > optics.size && view.slant().abs() < std::f64::consts::FRAC_PI_2;
    if !is_ahead || !has_free_sight(&place, optics.size, camera, scene) {
        return None;
    }
    let mut corners = optics.corners(view);
    if !config.finds(&corners) {
        return None;
    }
    for (corner, noise) in corners.iter_mut().zip(noise) {
        *corner += noise;
    }
    let [best, other] = optics.solve(&corners)?;
    (ambiguity(&best, &other) <= config.largest_ambiguity).then(|| locate(config, &place, &best))
}

/// How a camera sees a tag at `tag`.
fn view_of(tag: &Place, camera: &Place) -> TagView {
    let way = camera.to_body(tag.position);
    TagView {
        right: way.y,
        ahead: way.x,
        // The two look at each other if their headings differ by half a turn.
        turn: libm::remainder(
            camera.heading - tag.heading + std::f64::consts::PI,
            std::f64::consts::TAU,
        ),
    }
}

/// Whether nothing stands between the camera and the two edges of the tag.
fn has_free_sight(tag: &Place, size: f64, camera: &Place, scene: &Scene) -> bool {
    let along = Rotation2::new(tag.heading) * Vector2::new(0.0, size / 2.0);
    [tag.position - along, tag.position + along].iter().all(|edge| {
        let way = edge - camera.position;
        let distance = way.norm();
        scene
            .cast(camera.position, way / distance, distance - ON_THE_WALL)
            .is_none()
    })
}

/// How little the picture says which of the two explanations is right.
fn ambiguity(best: &Solution, other: &Solution) -> f64 {
    if (best.view.turn - other.view.turn).abs() < SAME {
        0.0
    } else {
        best.misfit / other.misfit
    }
}

/// Where the camera is on the plane if this is how it sees the tag.
fn locate(config: &TagCameraConfig, tag: &Place, solution: &Solution) -> SeenPose {
    let view = solution.view;
    let heading = tag.heading - std::f64::consts::PI + view.turn;
    let axes = Rotation2::new(heading);
    let way = Vector2::new(view.ahead, view.right);
    // The position goes back along the way. If the camera turns, that way turns too.
    let aside = Vector2::new(-way.y, way.x);
    #[rustfmt::skip]
    let slopes = -axes.matrix() * Matrix2x3::new(
        0.0, 1.0, aside.x,
        1.0, 0.0, aside.y,
    );
    let covariance: Matrix3<f64> = solution.covariance * (config.corner_noise * config.corner_noise);
    let position_covariance = slopes * covariance * slopes.transpose();
    SeenPose {
        source: config.source,
        position: tag.position - axes * way,
        covariance: (position_covariance + position_covariance.transpose()) / 2.0,
        // The heading is that of the robot, which the camera is mounted on.
        heading: heading - config.mounting.heading.get::<radian>(),
        heading_variance: covariance.m33,
        mounting: Place::new(&config.mounting),
    }
}
