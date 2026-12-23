//! How high the ground is.

use pathfinding::matrix::Matrix;
use pathfinding::num_traits::ToPrimitive;
use strapdown::uom::si::f64::{Length, Ratio};
use strapdown::uom::si::ratio;
use strapdown_autopilot::Place;

use super::length_of;

/// A map has so many cells from south to north, and as many from west to east.
const CELLS: usize = 100;

/// A hill that is round, seen from above. It gets lower from its top on, and ends level with the ground around it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hill {
    /// Where its top is.
    pub top: Place,
    /// How far the top is above the ground around the hill.
    pub height: Length,
    /// From one side of its foot to the other.
    pub width: Length,
}

impl Hill {
    /// How far the hill rises above the ground around it, so far away from its top.
    fn height_at(&self, distance: Length) -> Length {
        let part = distance / (self.width / 2.0);
        let flatness = (Ratio::new::<ratio::ratio>(1.0) - part * part).max(Ratio::default());
        self.height * flatness * flatness
    }

    fn is_possible(&self) -> bool {
        let Self { top, height, width } = self;
        let is_finite = [top.north, top.east, *height, *width].iter().all(|way| way.is_finite());
        is_finite && *height >= Length::default() && *width > Length::default()
    }
}

/// Why there is no [`GroundMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum GroundError {
    /// The corners or the height of the flat ground have a NaN or an infinity, or the corners are the wrong way round.
    #[error("the map's first corner has to be to the south and west of its second one, and all of its numbers finite")]
    BadMap,
    /// A hill goes down, has no width, or isn't finite.
    #[error("hill {number} needs a place, a height that isn't below zero, and a width of more than zero")]
    BadHill {
        /// Which one, counted from 1.
        number: usize,
    },
}

/// The height of the ground in a rectangle of the world, as a grid of 100 by 100 cells.
///
/// Each cell has one height: that of the highest ground in it. So the map is never lower than the ground.
#[derive(Debug, Clone)]
pub struct GroundMap {
    south_west: Place,
    /// How far a cell goes to the north, and to the east.
    cell_size: [Length; 2],
    /// Above the ellipsoid, or nothing where nobody knows.
    heights: Matrix<Option<Length>>,
}

impl GroundMap {
    /// Flat ground at `flat_height` above the ellipsoid, between two corners of the map, with `hills` on it. Where two of
    /// them overlap, the ground is as high as the higher one.
    ///
    /// # Errors
    ///
    /// Returns a [`GroundError`] if one of the hills or the map itself can't be.
    pub fn with_hills(
        south_west: Place,
        north_east: Place,
        flat_height: Length,
        hills: &[Hill],
    ) -> Result<Self, GroundError> {
        let size = [north_east.north - south_west.north, north_east.east - south_west.east];
        let is_a_map = size.iter().all(|side| side.is_finite() && *side > Length::default());
        if !(is_a_map && flat_height.is_finite()) {
            return Err(GroundError::BadMap);
        }
        if let Some((number, _)) = (1..).zip(hills).find(|(_, hill)| !hill.is_possible()) {
            return Err(GroundError::BadHill { number });
        }
        let cell_size = size.map(|side| side / CELLS as f64);
        let highest = |(row, column): (usize, usize)| {
            let south = south_west.north + cell_size[0] * row as f64;
            let west = south_west.east + cell_size[1] * column as f64;
            // The highest place of a hill in this cell is the one that is closest to its top.
            let height = |hill: &Hill| {
                let north = hill.top.north.max(south).min(south + cell_size[0]);
                let east = hill.top.east.max(west).min(west + cell_size[1]);
                hill.height_at(length_of(north - hill.top.north, east - hill.top.east))
            };
            Some(flat_height + hills.iter().map(height).fold(Length::default(), Length::max))
        };
        Ok(Self {
            south_west,
            cell_size,
            heights: Matrix::from_fn(CELLS, CELLS, highest),
        })
    }

    /// The highest ground in the cell that `place` is in, if the map knows it.
    pub(super) fn height_at(&self, place: Place) -> Option<Length> {
        let row = (place.north - self.south_west.north) / self.cell_size[0];
        let column = (place.east - self.south_west.east) / self.cell_size[1];
        // Neither a number below zero nor a NaN is one of a cell.
        let number = |cells: Ratio| cells.get::<ratio::ratio>().floor().to_usize();
        *self.heights.get((number(row)?, number(column)?))?
    }

    /// The highest ground that the map knows.
    pub(super) fn highest(&self) -> Option<Length> {
        self.heights.values().copied().flatten().reduce(Length::max)
    }

    /// The longer side of a cell.
    pub(super) fn spacing(&self) -> Length {
        self.cell_size[0].max(self.cell_size[1])
    }

    /// A map that says of each place how high the ground is anywhere within `distance` of it. It is careful: it takes the
    /// ground up to two cells further away too. If some of that is beyond the edge, it doesn't know.
    pub(super) fn highest_within(&self, distance: Length) -> Self {
        let near = self.cells_within(distance);
        let highest = |(row, column): (usize, usize)| {
            let height = |(rows, columns): &(isize, isize)| {
                let cell = (row.checked_add_signed(*rows)?, column.checked_add_signed(*columns)?);
                *self.heights.get(cell)?
            };
            // This is nothing if one of them is.
            let heights: Option<Vec<_>> = near.iter().map(height).collect();
            heights?.into_iter().reduce(Length::max)
        };
        Self {
            heights: Matrix::from_fn(CELLS, CELLS, highest),
            ..*self
        }
    }

    /// The cells that have a place within `distance` of a place in one cell, as rows and columns from that one.
    fn cells_within(&self, distance: Length) -> Vec<(isize, isize)> {
        let farthest = CELLS.cast_signed();
        let cells = farthest.saturating_neg()..=farthest;
        // Between two cells side by side, there is nothing.
        let between = |cells: isize, size: Length| size * cells.unsigned_abs().saturating_sub(1) as f64;
        let is_near = |(rows, columns): &(isize, isize)| {
            let [north, east] = self.cell_size;
            length_of(between(*rows, north), between(*columns, east)) <= distance
        };
        let all = cells
            .clone()
            .flat_map(|rows| cells.clone().map(move |columns| (rows, columns)));
        all.filter(is_near).collect()
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::ChaCha12Rng;
    use rand_chacha::rand_core::{Rng as _, SeedableRng as _};
    use strapdown::uom::si::length::meter;

    use super::*;

    fn meters(number: f64) -> Length {
        Length::new::<meter>(number)
    }

    fn place(north: f64, east: f64) -> Place {
        Place {
            north: meters(north),
            east: meters(east),
        }
    }

    fn hill(top: [f64; 2], height: f64, width: f64) -> Hill {
        Hill {
            top: place(top[0], top[1]),
            height: meters(height),
            width: meters(width),
        }
    }

    /// 1 km to the north and 3 km to the east, so its cells are 10 m by 30 m.
    fn map(hills: &[Hill]) -> GroundMap {
        GroundMap::with_hills(place(-500.0, 0.0), place(500.0, 3_000.0), meters(200.0), hills).unwrap()
    }

    /// The highest ground within `distance` of a place, without a map. A hill gets lower from its top on, so that is as
    /// close to the top as one can get.
    fn highest_ground(hills: &[Hill], [north, east]: [f64; 2], distance: f64) -> f64 {
        let above = hills.iter().map(|hill| {
            let from_top = (north - hill.top.north.value).hypot(east - hill.top.east.value);
            let part = ((from_top - distance).max(0.0) / (hill.width.value / 2.0)).min(1.0);
            hill.height.value * (1.0 - part * part).powi(2)
        });
        200.0 + above.fold(0.0, f64::max)
    }

    #[test]
    fn a_hill_has_its_height_and_its_width() {
        let map = map(&[hill([0.0, 1_500.0], 100.0, 400.0)]);
        let height = |north, east| map.height_at(place(north, east)).unwrap().get::<meter>();
        assert_eq!(height(0.0, 1_500.0), 300.0);
        // Outside of its foot, and more than a cell away from it.
        assert_eq!(height(211.0, 1_500.0), 200.0);
        assert_eq!(height(0.0, 1_731.0), 200.0);
        // Halfway down, it has (1 - 1/4)^2 = 56 % of its height, and a cell closer to the top a little more.
        assert!((256.25..264.0).contains(&height(-100.0, 1_500.0)));
        assert_eq!(map.highest(), Some(meters(300.0)));
    }

    #[test]
    fn beyond_its_edge_the_map_knows_nothing() {
        let map = map(&[]);
        assert!(map.height_at(place(499.0, 2_999.0)).is_some());
        for (north, east) in [
            (501.0, 10.0),
            (-501.0, 10.0),
            (0.0, -1.0),
            (0.0, 3_001.0),
            (f64::NAN, 10.0),
        ] {
            assert_eq!(map.height_at(place(north, east)), None, "{north} {east}");
        }
        let careful = map.highest_within(meters(100.0));
        assert_eq!(careful.height_at(place(0.0, 1_500.0)), Some(meters(200.0)));
        assert_eq!(careful.height_at(place(401.0, 1_500.0)), None);
        assert_eq!(careful.height_at(place(0.0, 99.0)), None);
    }

    /// Neither the map nor the careful one is ever lower than the ground, and both are only higher where higher ground is
    /// close.
    #[test]
    fn the_map_is_never_lower_than_the_ground() {
        let mut random = ChaCha12Rng::seed_from_u64(1);
        let mut between =
            |least: f64, most: f64| least + (most - least) * f64::from(random.next_u32()) / f64::from(u32::MAX);
        // From one end of a cell to the other.
        let diagonal = 10.0_f64.hypot(30.0);
        for _ in 0..20 {
            let hills: Vec<_> = (0..4)
                .map(|_| {
                    let top = [between(-600.0, 600.0), between(-100.0, 3_100.0)];
                    hill(top, between(10.0, 300.0), between(20.0, 1_500.0))
                })
                .collect();
            let map = map(&hills);
            let careful = map.highest_within(meters(150.0));
            for _ in 0..200 {
                let here = [between(-300.0, 300.0), between(200.0, 2_800.0)];
                let within = |distance: f64| highest_ground(&hills, here, distance);
                let height = map.height_at(place(here[0], here[1])).unwrap().value;
                assert!((within(0.0) - 1e-9..=within(diagonal) + 1e-9).contains(&height));
                let height = careful.height_at(place(here[0], here[1])).unwrap().value;
                assert!((within(150.0) - 1e-9..=within(150.0 + 2.0 * diagonal) + 1e-9).contains(&height));
            }
        }
    }

    #[test]
    fn a_map_that_can_not_be_is_refused() {
        let (corner, opposite) = (place(0.0, 0.0), place(100.0, 100.0));
        let refused = |south_west, north_east, flat_height, hills: &[Hill]| {
            GroundMap::with_hills(south_west, north_east, meters(flat_height), hills).unwrap_err()
        };
        assert_eq!(refused(opposite, corner, 0.0, &[]), GroundError::BadMap);
        assert_eq!(refused(corner, corner, 0.0, &[]), GroundError::BadMap);
        assert_eq!(refused(corner, place(f64::NAN, 100.0), 0.0, &[]), GroundError::BadMap);
        assert_eq!(refused(corner, opposite, f64::INFINITY, &[]), GroundError::BadMap);
        let good = hill([50.0, 50.0], 10.0, 20.0);
        for bad in [
            hill([50.0, 50.0], -1.0, 20.0),
            hill([50.0, 50.0], 10.0, 0.0),
            hill([50.0, f64::NAN], 10.0, 20.0),
        ] {
            assert_eq!(
                refused(corner, opposite, 0.0, &[good, bad]),
                GroundError::BadHill { number: 2 }
            );
        }
    }
}
