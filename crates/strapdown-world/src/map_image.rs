//! Maps as ROS tools save them: a YAML file, and a PGM image in which dark cells are taken.

use strapdown::nalgebra::Vector2;

use crate::WorldError;
use crate::error::{check_not_negative, check_positive};
use crate::geometry::Wall;

/// The YAML file of a map. It has one key on each line, so it needs no YAML parser.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Description {
    /// The name of the image's file.
    pub(crate) image: String,
    /// The size of a cell in metres.
    resolution: f64,
    /// Where the lower left corner of the image is: x and y in metres.
    origin: [f64; 2],
    /// Whether light cells are taken, and not dark ones.
    negate: bool,
    /// From which darkness on a cell is taken, from 0 to 1.
    occupied_threshold: f64,
}

fn wrong(what: impl Into<String>) -> WorldError {
    WorldError::Map(what.into())
}

impl Description {
    pub(crate) fn parse(text: &str) -> Result<Self, WorldError> {
        let value = |key: &str| {
            let lines = text.lines().filter_map(|line| line.split_once(':'));
            let found = lines.into_iter().find(|(name, _)| name.trim() == key);
            found
                .map(|(_, value)| value.split(" #").next().unwrap_or_default().trim())
                .ok_or_else(|| wrong(format!("its YAML file has no `{key}` on a line of its own")))
        };
        let number = |key: &str, text: &str| {
            let text = text.trim();
            text.parse::<f64>()
                .map_err(|_| wrong(format!("`{key}` has {text:?}, which is no number")))
        };
        let origin = value("origin")?.trim_matches(['[', ']']);
        let origin = origin
            .split(',')
            .map(|part| number("origin", part))
            .collect::<Result<Vec<_>, _>>()?;
        let [x, y, turn] = origin[..] else {
            return Err(wrong(
                "`origin` has to be a list of three numbers, such as [-10.0, -5.0, 0.0]",
            ));
        };
        if turn != 0.0 {
            return Err(wrong("its `origin` is turned, which isn't supported"));
        }
        let resolution = number("resolution", value("resolution")?)?;
        let occupied_threshold = number("occupied_thresh", value("occupied_thresh")?)?;
        check_positive(resolution, "map resolution")?;
        for coordinate in [x, y, occupied_threshold] {
            check_not_negative(coordinate.abs(), "map origin or threshold")?;
        }
        Ok(Self {
            image: value("image")?.trim_matches(['"', '\'']).to_owned(),
            resolution,
            origin: [x, y],
            negate: matches!(value("negate")?, "1" | "true"),
            occupied_threshold,
        })
    }
}

/// A grey image, from the top row to the bottom one.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Image {
    width: usize,
    /// From 0 for black to 1 for white.
    pixels: Vec<f64>,
}

/// The largest image that is read, in pixels. It covers a square of 800 m with cells of 5 cm.
const MOST_PIXELS: usize = 1 << 28;

impl Image {
    /// Reads a PGM file, either of the binary kind (P5) with one byte for each pixel or of the one with text (P2).
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, WorldError> {
        let mut header = Header { rest: bytes };
        let kind = header.word().unwrap_or_default().to_owned();
        if !matches!(kind.as_slice(), b"P5" | b"P2") {
            return Err(wrong("its image isn't a PGM file"));
        }
        let mut size = || header.number().filter(|size| *size > 0);
        let (Some(width), Some(height), Some(white)) = (size(), size(), size()) else {
            return Err(wrong("the header of its image is broken"));
        };
        let count = width.checked_mul(height).filter(|count| *count <= MOST_PIXELS);
        let count = count.ok_or_else(|| wrong("its image is too large"))?;
        let shade = |grey: usize| (grey as f64 / white as f64).min(1.0);
        let pixels: Vec<f64> = if kind == b"P2" {
            std::iter::from_fn(|| header.number()).take(count).map(shade).collect()
        } else if white < 256 {
            // A single white space ends the header.
            let pixels = header.rest.get(1..).unwrap_or_default();
            pixels
                .iter()
                .take(count)
                .map(|grey| shade(usize::from(*grey)))
                .collect()
        } else {
            return Err(wrong(
                "its image has two bytes for each pixel, and only one is supported",
            ));
        };
        if pixels.len() < count {
            return Err(wrong("its image ends too early"));
        }
        Ok(Self { width, pixels })
    }

    /// The edges of the taken cells. An edge between two of them is inside a wall, so it isn't one.
    pub(crate) fn walls(&self, description: &Description) -> Vec<Wall> {
        let is_taken = |grey: &f64| {
            let darkness = if description.negate { *grey } else { 1.0 - grey };
            darkness > description.occupied_threshold
        };
        // From the bottom row to the top one, so that north goes up.
        let rows: Vec<Vec<bool>> = self
            .pixels
            .chunks(self.width)
            .rev()
            .map(|row| row.iter().map(is_taken).collect())
            .collect();
        let columns: Vec<Vec<bool>> = (0..self.width)
            .map(|column| rows.iter().map(|row| row.get(column) == Some(&true)).collect())
            .collect();
        let [x, y] = description.origin;
        let corner = |north: usize, east: usize| {
            Vector2::new(y, x) + Vector2::new(north as f64, east as f64) * description.resolution
        };
        let mut walls = edges(&rows, corner);
        walls.extend(edges(&columns, |east, north| corner(north, east)));
        walls
    }
}

/// The edges between neighbouring lines of cells, where only one side is taken. Those that go on in a straight line are one
/// wall. `corner` says where the corner before this line and before this cell in it is.
fn edges(lines: &[Vec<bool>], corner: impl Fn(usize, usize) -> Vector2<f64>) -> Vec<Wall> {
    let length = lines.first().map_or(0, Vec::len);
    let nothing = vec![false; length];
    let before = std::iter::once(&nothing).chain(lines);
    let after = lines.iter().chain([&nothing]);
    let mut walls = Vec::new();
    for (line, (before, after)) in before.zip(after).enumerate() {
        let mut begun = None;
        let is_edge = before.iter().zip(after).map(|(before, after)| before != after);
        // One more than there are, which ends the last wall.
        for (cell, is_edge) in is_edge.chain([false]).enumerate() {
            match (begun, is_edge) {
                (None, true) => begun = Some(cell),
                (Some(first), false) => {
                    walls.push(Wall {
                        from: corner(line, first),
                        to: corner(line, cell),
                    });
                    begun = None;
                }
                _ => {}
            }
        }
    }
    walls
}

/// What is left of a PGM file whose words are read one by one.
struct Header<'a> {
    rest: &'a [u8],
}

impl<'a> Header<'a> {
    /// The next word, after white space and comments.
    fn word(&mut self) -> Option<&'a [u8]> {
        loop {
            self.rest = self.rest.trim_ascii_start();
            if self.rest.first() != Some(&b'#') {
                break;
            }
            let end = self.rest.iter().position(|byte| *byte == b'\n')?;
            self.rest = self.rest.get(end..)?;
        }
        let is_end = |byte: &u8| byte.is_ascii_whitespace() || *byte == b'#';
        let length = self.rest.iter().position(is_end).unwrap_or(self.rest.len());
        let (word, rest) = self.rest.split_at_checked(length)?;
        self.rest = rest;
        Some(word).filter(|word| !word.is_empty())
    }

    fn number(&mut self) -> Option<usize> {
        str::from_utf8(self.word()?).ok()?.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::{Description, Image};
    use strapdown::nalgebra::Vector2;

    const YAML: &str = "image: \"room.pgm\"\nmode: trinary\nresolution: 0.5 # metres\norigin: [-1.0, 2.0, 0]\n\
                        negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n";

    fn parsed(image: &[u8]) -> Image {
        Image::parse(image).unwrap()
    }

    #[test]
    fn the_description_of_a_map_is_read() {
        let description = Description::parse(YAML).unwrap();
        assert_eq!(description.image, "room.pgm");
        assert_eq!(description.origin, [-1.0, 2.0]);
        assert!(!description.negate);
    }

    #[test]
    fn a_description_that_is_not_right_is_refused() {
        for (from, to) in [
            ("resolution: 0.5", "resolution: 0"),
            ("resolution: 0.5", "resolution: wide"),
            ("resolution: 0.5", ""),
            ("[-1.0, 2.0, 0]", "[-1.0, 2.0]"),
            ("[-1.0, 2.0, 0]", "[-1.0, 2.0, 0.3]"),
        ] {
            assert!(Description::parse(&YAML.replace(from, to)).is_err(), "{to}");
        }
    }

    #[test]
    fn text_and_binary_images_are_the_same() {
        let text = parsed(b"P2 # made by hand\n3 2\n255\n0 254 205\n0 0 254\n");
        let binary = parsed(b"P5\n3 2\n255\n\x00\xfe\xcd\x00\x00\xfe");
        assert_eq!(text, binary);
    }

    #[test]
    fn a_broken_image_is_refused() {
        for image in [
            &b""[..],
            b"P6\n1 1\n255\n\x00",
            b"P5\n0 1\n255\n",
            b"P5\n2 2\n255\n\x00",
            b"P5\n99999999999 99999999999\n255\n",
            b"P5\n1 1\n65535\n\x00\x00",
            b"P2\n2 1\n255\n0 x",
        ] {
            assert!(Image::parse(image).is_err(), "{image:?}");
        }
    }

    /// Two taken cells side by side in the lower row, and an unknown one above. North is up in the image.
    #[test]
    fn taken_cells_become_walls_around_them() {
        let image = parsed(b"P2\n3 2\n255\n254 205 254\n254 0 0\n");
        let mut walls = image.walls(&Description::parse(YAML).unwrap());
        assert_eq!(walls.len(), 4);
        walls.sort_by(|one, other| {
            one.from
                .x
                .total_cmp(&other.from.x)
                .then(one.to.y.total_cmp(&other.to.y))
        });
        let corners: Vec<_> = walls.iter().map(|wall| [wall.from, wall.to]).collect();
        let corner = |north: f64, east: f64| Vector2::new(north, east);
        let expected = [
            [corner(2.0, -0.5), corner(2.5, -0.5)],
            [corner(2.0, -0.5), corner(2.0, 0.5)],
            [corner(2.0, 0.5), corner(2.5, 0.5)],
            [corner(2.5, -0.5), corner(2.5, 0.5)],
        ];
        assert_eq!(corners, expected);
    }
}
