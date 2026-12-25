//! Where a flat square tag is and how it is turned, from where its corners are in a picture.
//!
//! The camera is level and as high as the middle of the tag, so three numbers say it all. A real detector finds six, and
//! has the same trouble with the angle.

use strapdown::nalgebra::{Matrix2x3, Matrix3, Vector2, Vector3};

/// Where the corners of a tag are in a picture, in pixels to the right of its middle and below it. First the two at the
/// left edge, and then the two at the right one.
pub(super) type Corners = [Vector2<f64>; 4];

/// A tag as a camera sees it, in metres and radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TagView {
    /// How far the middle of the tag is to the right of the camera's axis, and how far ahead.
    pub(super) right: f64,
    pub(super) ahead: f64,
    /// How the tag is turned: 0 if it faces against the camera's axis, and positive if its right edge is further away.
    pub(super) turn: f64,
}

/// One explanation of a picture.
#[derive(Clone, Copy, Debug)]
pub(super) struct Solution {
    pub(super) view: TagView,
    /// The covariance of the three numbers of the view for corners that are off by one pixel.
    pub(super) covariance: Matrix3<f64>,
    /// The sum of the squares by which the corners miss, in square pixels.
    pub(super) misfit: f64,
}

/// The side of a tag in metres, and the focal length of the camera in pixels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Optics {
    pub(super) size: f64,
    pub(super) focal: f64,
}

/// Which way each corner lies from the middle of the tag, in halves of its side: to the right and down.
const SIDES: [(f64, f64); 4] = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)];

/// How many times the solution is improved. It hardly changes after five.
const ROUNDS: usize = 12;

impl TagView {
    const fn vector(self) -> Vector3<f64> {
        Vector3::new(self.right, self.ahead, self.turn)
    }

    fn from_vector(numbers: Vector3<f64>) -> Self {
        Self {
            right: numbers.x,
            ahead: numbers.y,
            turn: numbers.z,
        }
    }

    /// The angle between the line of sight and the way that the tag faces: 0 if it is seen from straight ahead.
    pub(super) fn slant(self) -> f64 {
        self.turn + libm::atan2(self.right, self.ahead)
    }
}

impl Optics {
    /// Where a corner is in the picture, and how that changes with the view.
    fn corner(self, view: TagView, (across, down): (f64, f64)) -> (Vector2<f64>, Matrix2x3<f64>) {
        let half = self.size / 2.0;
        let (sin, cos) = (libm::sin(view.turn), libm::cos(view.turn));
        let right = view.right + across * half * cos;
        let ahead = view.ahead + across * half * sin;
        let below = down * half;
        let scale = self.focal / ahead;
        let place = Vector2::new(right, below) * scale;
        // By how much `right` and `ahead` change with the turn.
        let (right_turn, ahead_turn) = (-across * half * sin, across * half * cos);
        #[rustfmt::skip]
        let slopes = Matrix2x3::new(
            scale, -place.x / ahead, scale * right_turn - place.x / ahead * ahead_turn,
            0.0,   -place.y / ahead, -place.y / ahead * ahead_turn,
        );
        (place, slopes)
    }

    /// Where the corners of a tag are without noise.
    pub(super) fn corners(self, view: TagView) -> Corners {
        SIDES.map(|side| self.corner(view, side).0)
    }

    /// The two explanations of a picture, the better one first. A flat tag that is far away looks nearly the same whether its
    /// left or its right edge is the nearer one. If only one can be found, both are that one.
    pub(super) fn solve(self, seen: &Corners) -> Option<[Solution; 2]> {
        let [upper_left, lower_left, upper_right, lower_right] = seen;
        let height = f64::midpoint(lower_left.y - upper_left.y, lower_right.y - upper_right.y);
        let width = f64::midpoint(upper_right.x - upper_left.x, lower_right.x - lower_left.x);
        let ahead = self.focal * self.size / height;
        let middle = seen.iter().map(|corner| corner.x).sum::<f64>() / 4.0;
        let bearing = libm::atan2(middle, self.focal);
        // A tag that is turned away looks narrower. Never start at zero, where the two are the same.
        let slant = libm::acos((width / height * libm::cos(bearing)).clamp(0.0, 1.0)).max(0.2);
        let start = |slant: f64| TagView {
            right: ahead * middle / self.focal,
            ahead,
            turn: slant - bearing,
        };
        let one = self.improve(start(slant), seen);
        let other = self.improve(start(-slant), seen);
        match (one, other) {
            (Some(one), Some(other)) if one.misfit <= other.misfit => Some([one, other]),
            (Some(one), Some(other)) => Some([other, one]),
            (Some(only), None) | (None, Some(only)) => Some([only; 2]),
            (None, None) => None,
        }
    }

    /// The view near `start` that fits the picture best: Gauss-Newton with a step that is damped if it goes too far.
    fn improve(self, start: TagView, seen: &Corners) -> Option<Solution> {
        let mut view = start;
        let mut damping = 1e-6;
        let (mut information, mut pull, mut misfit) = self.linearize(view, seen);
        for _ in 0..ROUNDS {
            let damped = information + Matrix3::from_diagonal(&(information.diagonal() * damping));
            let next = TagView::from_vector(view.vector() + damped.try_inverse()? * pull);
            let found = self.linearize(next, seen);
            if next.ahead > 0.0 && found.2 <= misfit {
                view = next;
                (information, pull, misfit) = found;
                damping *= 0.1;
            } else {
                damping = f64::max(damping, 1e-4) * 10.0;
            }
        }
        let covariance = information.try_inverse()?;
        let is_seen_from_the_front = view.slant().abs() < std::f64::consts::FRAC_PI_2;
        (misfit.is_finite() && is_seen_from_the_front).then_some(Solution {
            view,
            covariance,
            misfit,
        })
    }

    /// The information that the corners have on the view, which way they pull it, and the squares by which they miss.
    fn linearize(self, view: TagView, seen: &Corners) -> (Matrix3<f64>, Vector3<f64>, f64) {
        let start = (Matrix3::zeros(), Vector3::zeros(), 0.0);
        SIDES
            .iter()
            .zip(seen)
            .fold(start, |(information, pull, misfit), (side, seen)| {
                let (place, slopes) = self.corner(view, *side);
                let miss = seen - place;
                (
                    information + slopes.transpose() * slopes,
                    pull + slopes.transpose() * miss,
                    misfit + miss.norm_squared(),
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{Optics, TagView};
    use strapdown::nalgebra::Vector2;

    const OPTICS: Optics = Optics {
        size: 0.2,
        focal: 600.0,
    };

    #[test]
    fn a_picture_without_noise_gives_the_view_back() {
        for (right, ahead, turn) in [(0.0, 1.0, 0.0), (0.5, 2.0, 0.6), (-1.0, 3.0, -0.5), (0.2, 0.6, 1.0)] {
            let view = TagView { right, ahead, turn };
            let [best, other] = OPTICS.solve(&OPTICS.corners(view)).unwrap();
            assert!(
                (best.view.vector() - view.vector()).norm() < 1e-6,
                "{best:?} and {view:?}"
            );
            assert!(best.misfit < 1e-9 && other.misfit >= best.misfit);
        }
    }

    #[test]
    fn a_tag_that_is_far_away_has_two_explanations() {
        let view = TagView {
            right: 0.0,
            ahead: 5.0,
            turn: 0.6,
        };
        let [_, other] = OPTICS.solve(&OPTICS.corners(view)).unwrap();
        assert!((other.view.turn + 0.6).abs() < 0.05, "{other:?}");
        // The two pictures differ by less than a pixel.
        assert!(other.misfit < 1.0, "{other:?}");
        // From near by, they differ a lot.
        let near = TagView { ahead: 0.7, ..view };
        let [_, other] = OPTICS.solve(&OPTICS.corners(near)).unwrap();
        assert!(other.misfit > 30.0, "{other:?}");
    }

    #[test]
    fn the_slopes_are_those_of_the_picture() {
        let view = TagView {
            right: 0.3,
            ahead: 1.5,
            turn: 0.4,
        };
        let side = (1.0, -1.0);
        let (_, slopes) = OPTICS.corner(view, side);
        let step = 1e-6;
        for column in 0..3 {
            let shifted = |by: f64| {
                let mut numbers = view.vector();
                numbers[column] += by;
                OPTICS.corner(TagView::from_vector(numbers), side).0
            };
            let slope: Vector2<f64> = (shifted(step) - shifted(-step)) / (2.0 * step);
            assert!((slope - slopes.column(column)).norm() < 1e-3);
        }
    }
}
