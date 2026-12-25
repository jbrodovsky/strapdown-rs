//! What a scanning rangefinder sees around the vehicle, such as a 2D lidar.
//!
//! A scan isn't a [`SensorSample`](crate::SensorSample): it has hundreds of numbers, and no [`Estimator`](crate::Estimator)
//! here takes it. It goes from a driver or a simulator to whatever makes a map of it or watches for obstacles.

use nalgebra::{Rotation2, Vector2};
use uom::si::angle::radian;
use uom::si::f64::{Angle, Length};
use uom::si::length::meter;

use crate::Micros;

/// One turn of a scanning rangefinder. It borrows its ranges, so no code that takes one has to allocate.
///
/// The beams are measured one after the other, at a steady pace, and the vehicle moves meanwhile. [`beams`](Self::beams)
/// gives each its own time.
///
/// # Examples
///
/// A wall 2 m ahead, seen by three beams:
///
/// ```
/// use strapdown::uom::si::f64::{Angle, Length};
/// use strapdown::uom::si::{angle, length};
/// use strapdown::{LaserScan, Micros};
///
/// let metres = Length::new::<length::meter>;
/// let degrees = Angle::new::<angle::degree>;
/// let ranges = [Some(metres(8.0_f64.sqrt())), Some(metres(2.0)), None];
/// let scan = LaserScan {
///     started_at: Micros(1_000_000),
///     duration: Micros(300),
///     first_angle: degrees(-45.0),
///     angle_step: degrees(45.0),
///     smallest_range: metres(0.1),
///     largest_range: metres(12.0),
///     ranges: &ranges,
/// };
/// let beams: Vec<_> = scan.beams().collect();
/// assert_eq!(beams[1].time, Micros(1_000_100));
/// // To the left, so negative.
/// let point = beams[0].point().unwrap();
/// assert!((point.x - 2.0).abs() < 1e-12 && (point.y + 2.0).abs() < 1e-12);
/// assert_eq!(beams[2].point(), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaserScan<'a> {
    /// When the first beam was measured.
    pub started_at: Micros,
    /// The time from the first beam of this turn to the first of the next.
    pub duration: Micros,
    /// Where the first beam points, from the forward axis of the sensor towards the right.
    pub first_angle: Angle,
    /// The angle from one beam to the next. It is negative if the sensor turns to the left.
    pub angle_step: Angle,
    /// Nothing nearer than this is seen.
    pub smallest_range: Length,
    /// Nothing farther than this is seen.
    pub largest_range: Length,
    /// How far each beam went, or `None` if nothing came back. That doesn't say why: there may be nothing within reach,
    /// or something black, or something nearer than the smallest range.
    pub ranges: &'a [Option<Length>],
}

/// One beam of a [`LaserScan`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beam {
    /// When it was measured.
    pub time: Micros,
    /// Where it points, from the forward axis of the sensor towards the right.
    pub angle: Angle,
    /// How far it went, if it came back.
    pub range: Option<Length>,
}

impl<'a> LaserScan<'a> {
    /// The beams, in the order in which they were measured.
    pub fn beams(self) -> impl Iterator<Item = Beam> + use<'a> {
        let count = self.ranges.len() as u64;
        let time = move |index: u64| {
            let since_start = self.duration.0.saturating_mul(index).checked_div(count);
            Micros(self.started_at.0.saturating_add(since_start.unwrap_or(0)))
        };
        (0_u64..).zip(self.ranges).map(move |(index, range)| Beam {
            time: time(index),
            angle: self.first_angle + self.angle_step * index as f64,
            range: *range,
        })
    }
}

impl Beam {
    /// Where the beam ended, forward and to the right of the sensor in metres, or `None` if nothing came back.
    pub fn point(&self) -> Option<Vector2<f64>> {
        let range = self.range?.get::<meter>();
        Some(Rotation2::new(self.angle.get::<radian>()) * Vector2::new(range, 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::LaserScan;
    use crate::Micros;
    use uom::si::f64::{Angle, Length};

    #[test]
    fn a_scan_without_beams_has_none() {
        let scan = LaserScan {
            started_at: Micros(5),
            duration: Micros(100),
            first_angle: Angle::default(),
            angle_step: Angle::default(),
            smallest_range: Length::default(),
            largest_range: Length::default(),
            ranges: &[],
        };
        assert_eq!(scan.beams().count(), 0);
    }
}
