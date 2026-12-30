//! SVG figures for the user guide, drawn in Rust with `plotters`.
//!
//! An example builds a [`Figure`] from what it simulated and saves it when run with `--figure`.
//! The SVG lands in `docs/figures/<name>.svg`, where the guide's pages embed it.
//! [`save_panels`] stacks several figures in one file, such as a move's position, velocity and
//! acceleration over the same time axis. Output is deterministic: the same data gives the same
//! bytes.
//!
//! # Examples
//!
//! ```no_run
//! use strapdown_examples::figure::{Color, Figure};
//!
//! let path = Figure::new("time (s)", "position (m)")
//!     .dashed("limit", Color::Red, [(0.0, 0.6), (1.0, 0.6)])
//!     .line("setpoint", Color::Blue, [(0.0, 0.0), (1.0, 0.5)])
//!     .save("segments")?;
//! assert!(path.ends_with("segments.svg"));
//! # Ok::<(), std::io::Error>(())
//! ```

use std::fmt;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};

use num_traits::ToPrimitive;
use plotters::coord::Shift;
use plotters::element::DashedPathElement;
use plotters::prelude::{
    ChartBuilder, Circle, DashedLineSeries, DrawingArea, IntoDrawingArea, LineSeries, PathElement, Polygon, RGBColor,
    Rectangle, SVGBackend, SeriesLabelPosition, WHITE,
};
use plotters::style::{Color as _, ShapeStyle};

/// Drawing units per displayed pixel at the guide's column width.
///
/// `plotters` rounds coordinates to whole units, so drawing larger than shown keeps curves smooth.
const SCALE: u32 = 2;
/// Figure width in drawing units.
const WIDTH: u32 = 800 * SCALE;
/// Height of a figure on its own, in drawing units.
const HEIGHT: u32 = 350 * SCALE;
/// Height of each figure in a stack, in drawing units.
const PANEL_HEIGHT: u32 = 230 * SCALE;
/// The tallest an equal-axes figure gets, in drawing units.
const MAX_HEIGHT: u32 = 700 * SCALE;
/// Space around the plot area.
const MARGIN: u32 = 10 * SCALE;
/// Space for the x axis labels.
const X_LABELS: u32 = 38 * SCALE;
/// Space for the y axis labels.
const Y_LABELS: u32 = 58 * SCALE;
/// Text size of every label.
const TEXT: u32 = 13 * SCALE;
/// Line width.
const STROKE: u32 = 2 * SCALE;
/// Dot radius.
const DOT: u32 = 4 * SCALE;
/// Length of a legend mark.
const LEGEND_MARK: i32 = 40;
/// Fraction of the data range added on each side so lines don't touch the frame.
const PADDING: f64 = 0.05;
/// Opacity of a band.
const BAND_OPACITY: f64 = 0.2;
/// Ink for axis text and lines.
const INK: RGBColor = RGBColor(0x5f, 0x63, 0x68);

/// A color from the figure palette.
///
/// A small fixed set, so every figure reads the same way: grey for paths and plans, red for
/// limits, and the other colors in declaration order for the laws or axes compared. The four
/// series colors stay distinct under the common color-vision deficiencies.
///
/// # Examples
///
/// ```
/// use strapdown_examples::figure::Color;
///
/// assert_ne!(Color::Blue, Color::Grey);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// Measured or exact values drawn over a series.
    Black,
    /// The first series.
    Blue,
    /// The second series.
    Orange,
    /// The third series.
    Green,
    /// The fourth series.
    Purple,
    /// Paths, waypoints and other context.
    Grey,
    /// Limits and thresholds.
    Red,
}

/// Where a figure's legend goes: a corner or side of the plot area.
///
/// # Examples
///
/// ```
/// use strapdown_examples::figure::Corner;
///
/// assert_eq!(Corner::default(), Corner::UpperLeft);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Corner {
    /// Top left, unless a figure asks for another.
    #[default]
    UpperLeft,
    /// Top right.
    UpperRight,
    /// Bottom left.
    LowerLeft,
    /// Bottom right.
    LowerRight,
    /// Halfway up the right side.
    MiddleRight,
    /// The middle of the plot, for a path that goes round the outside.
    Center,
}

impl Corner {
    /// The corner as `plotters` names it.
    const fn position(self) -> SeriesLabelPosition {
        match self {
            Self::UpperLeft => SeriesLabelPosition::UpperLeft,
            Self::UpperRight => SeriesLabelPosition::UpperRight,
            Self::LowerLeft => SeriesLabelPosition::LowerLeft,
            Self::LowerRight => SeriesLabelPosition::LowerRight,
            Self::MiddleRight => SeriesLabelPosition::MiddleRight,
            Self::Center => SeriesLabelPosition::MiddleMiddle,
        }
    }
}

impl Color {
    /// The color as RGB.
    const fn rgb(self) -> RGBColor {
        match self {
            Self::Black => RGBColor(0x20, 0x21, 0x24),
            Self::Blue => RGBColor(0x1a, 0x73, 0xe8),
            Self::Orange => RGBColor(0xe8, 0x71, 0x0a),
            Self::Green => RGBColor(0x0b, 0x7d, 0x5a),
            Self::Purple => RGBColor(0x8e, 0x24, 0xaa),
            Self::Grey => RGBColor(0x9a, 0xa0, 0xa6),
            Self::Red => RGBColor(0xd9, 0x30, 0x25),
        }
    }
}

/// How a series is drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    /// A solid line through the points.
    Line,
    /// A dashed line through the points.
    Dashed,
    /// Unconnected dots.
    Dots,
    /// A translucent fill of the closed outline the points trace.
    Band,
}

/// One thing drawn on a figure.
#[derive(Clone, Debug)]
struct Series {
    /// Legend text; empty for no legend entry.
    label: String,
    /// Its color.
    color: Color,
    /// How it is drawn.
    mark: Mark,
    /// The points.
    points: Vec<(f64, f64)>,
}

/// A chart for a guide page: lines, dots and shaded bands over shared axes.
///
/// Series are drawn in the order they are added, so add bands first and lines last. A series with
/// an empty label has no legend entry.
///
/// # Examples
///
/// ```no_run
/// use strapdown_examples::figure::{Color, Figure};
///
/// let path = Figure::new("east (m)", "north (m)")
///     .equal_axes()
///     .line("path", Color::Grey, [(0.0, 0.0), (100.0, 0.0)])
///     .line("LOS", Color::Blue, [(0.0, 20.0), (50.0, 3.0), (100.0, 0.2)])
///     .save("line_of_sight")?;
/// println!("wrote {}", path.display());
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Figure {
    /// The x axis label.
    x_label: String,
    /// The y axis label.
    y_label: String,
    /// What to draw, in drawing order.
    series: Vec<Series>,
    /// Where the legend goes.
    legend: Corner,
    /// Whether a unit of x is drawn as long as a unit of y.
    equal_axes: bool,
}

impl Figure {
    /// An empty figure with axis labels.
    ///
    /// # Arguments
    ///
    /// * `x_label` - The x axis label, such as `"time (s)"`.
    /// * `y_label` - The y axis label, such as `"position (m)"`.
    ///
    /// # Returns
    ///
    /// A figure with nothing on it yet.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::Figure;
    ///
    /// let figure = Figure::new("time (s)", "position (m)");
    /// assert!(format!("{figure:?}").contains("time (s)"));
    /// ```
    pub fn new(x_label: &str, y_label: &str) -> Self {
        Self {
            x_label: x_label.to_owned(),
            y_label: y_label.to_owned(),
            series: Vec::new(),
            legend: Corner::UpperLeft,
            equal_axes: false,
        }
    }

    /// Moves the legend to another corner, out of the way of the data.
    ///
    /// # Arguments
    ///
    /// * `corner` - Where the legend goes; [`Corner::UpperLeft`] if this is never called.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::{Corner, Figure};
    ///
    /// let figure = Figure::new("time (s)", "position (m)").legend(Corner::LowerRight);
    /// assert!(format!("{figure:?}").contains("legend: LowerRight"));
    /// ```
    #[must_use]
    pub const fn legend(mut self, corner: Corner) -> Self {
        self.legend = corner;
        self
    }

    /// Draws a unit of x as long as a unit of y, as on a map; the height follows the data.
    ///
    /// Applies to a figure saved on its own, not to one in [`save_panels`].
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::Figure;
    ///
    /// let figure = Figure::new("east (m)", "north (m)").equal_axes();
    /// assert!(format!("{figure:?}").contains("equal_axes: true"));
    /// ```
    #[must_use]
    pub const fn equal_axes(mut self) -> Self {
        self.equal_axes = true;
        self
    }

    /// Adds a solid line.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text; empty for no legend entry.
    /// * `color` - The color.
    /// * `points` - `(x, y)` points, joined in order.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("time (s)", "speed (m/s)").line("setpoint", Color::Blue, [(0.0, 0.0), (1.0, 0.5)]);
    /// assert!(format!("{figure:?}").contains("Line"));
    /// ```
    #[must_use]
    pub fn line(self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.with(label, color, Mark::Line, points)
    }

    /// Adds a dashed line, for a limit or a prediction.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text; empty for no legend entry.
    /// * `color` - The color.
    /// * `points` - `(x, y)` points, joined in order.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("time (s)", "speed (m/s)").dashed("limit", Color::Red, [(0.0, 1.0), (1.0, 1.0)]);
    /// assert!(format!("{figure:?}").contains("Dashed"));
    /// ```
    #[must_use]
    pub fn dashed(self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.with(label, color, Mark::Dashed, points)
    }

    /// Adds unconnected dots, for waypoints and single events.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text; empty for no legend entry.
    /// * `color` - The color.
    /// * `points` - `(x, y)` points.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("time (s)", "speed (m/s)").dots("waypoint", Color::Grey, [(0.0, 0.1), (1.0, 0.4)]);
    /// assert!(format!("{figure:?}").contains("Dots"));
    /// ```
    #[must_use]
    pub fn dots(self, label: &str, color: Color, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.with(label, color, Mark::Dots, points)
    }

    /// Adds a translucent band between a lower and an upper curve.
    ///
    /// # Arguments
    ///
    /// * `label` - Legend text; empty for no legend entry.
    /// * `color` - Fill color; drawn translucent.
    /// * `bounds` - `(x, lower, upper)` triples, in x order.
    ///
    /// # Returns
    ///
    /// The figure, for chaining.
    ///
    /// # Examples
    ///
    /// ```
    /// use strapdown_examples::figure::{Color, Figure};
    ///
    /// let figure = Figure::new("time (s)", "error (m)").band("hold", Color::Grey, [(0.0, -1.0, 1.0), (1.0, -1.0, 1.0)]);
    /// assert!(format!("{figure:?}").contains("Band"));
    /// ```
    #[must_use]
    pub fn band(self, label: &str, color: Color, bounds: impl IntoIterator<Item = (f64, f64, f64)>) -> Self {
        let bounds: Vec<(f64, f64, f64)> = bounds.into_iter().collect();
        // The band is the upper curve forward and the lower curve back, closed.
        let outline = bounds
            .iter()
            .map(|&(x, _, upper)| (x, upper))
            .chain(bounds.iter().rev().map(|&(x, lower, _)| (x, lower)));
        self.with(label, color, Mark::Band, outline)
    }

    /// Adds a series.
    fn with(mut self, label: &str, color: Color, mark: Mark, points: impl IntoIterator<Item = (f64, f64)>) -> Self {
        self.series.push(Series {
            label: label.to_owned(),
            color,
            mark,
            points: points.into_iter().collect(),
        });
        self
    }

    /// Draws the figure to `docs/figures/<name>.svg`.
    ///
    /// # Arguments
    ///
    /// * `name` - The file name, without `.svg`: the example's name, and a topic if it has several.
    ///
    /// # Returns
    ///
    /// The path written.
    ///
    /// # Errors
    ///
    /// Any I/O error creating the directory or file, or a drawing error, as an `io::Error`. A
    /// figure with no finite points is an `InvalidInput` error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use strapdown_examples::figure::{Color, Figure};
    ///
    /// let path = Figure::new("time (s)", "position (m)").line("", Color::Blue, [(0.0, 0.0), (1.0, 0.5)]).save("segments")?;
    /// assert!(path.ends_with("segments.svg"));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn save(&self, name: &str) -> io::Result<PathBuf> {
        let path = figure_path(name)?;
        self.draw(&path)?;
        Ok(path)
    }

    /// Draws the figure on its own to an SVG file at `path`.
    fn draw(&self, path: &Path) -> io::Result<()> {
        let height = if self.equal_axes { self.map_height()? } else { HEIGHT };
        let root = SVGBackend::new(path, (WIDTH, height)).into_drawing_area();
        root.fill(&WHITE).map_err(drawing)?;
        self.draw_on(&root)?;
        root.present().map_err(drawing)
    }

    /// The height that draws a unit of y as long as a unit of x, at most [`MAX_HEIGHT`].
    fn map_height(&self) -> io::Result<u32> {
        let (x_range, y_range) = self.ranges()?;
        let aspect = (y_range.end - y_range.start) / (x_range.end - x_range.start);
        let plot_height = f64::from(PLOT_WIDTH) * aspect;
        let height = plot_height
            .round()
            .to_u32()
            .map_or(MAX_HEIGHT, |plot| plot.saturating_add(PLOT_FRAME));
        Ok(height.min(MAX_HEIGHT))
    }

    /// Draws the figure on a drawing area.
    fn draw_on(&self, area: &DrawingArea<SVGBackend<'_>, Shift>) -> io::Result<()> {
        let (mut x_range, y_range) = self.ranges()?;
        let (_, height) = area.dim_in_pixel();
        if self.equal_axes {
            // A map that hit the height limit is widened, so its axes stay equal.
            let scale = (y_range.end - y_range.start) / f64::from(height.saturating_sub(PLOT_FRAME));
            let spare = (scale * f64::from(PLOT_WIDTH) - (x_range.end - x_range.start)).max(0.0) / 2.0;
            x_range = (x_range.start - spare)..(x_range.end + spare);
        }
        let text = ("sans-serif", TEXT, &INK);
        // Points closer than this on both axes would land on the same drawing unit.
        let resolution = (
            (x_range.end - x_range.start) / f64::from(PLOT_WIDTH),
            (y_range.end - y_range.start) / f64::from(height),
        );
        let mut chart = ChartBuilder::on(area)
            .margin(MARGIN)
            .x_label_area_size(X_LABELS)
            .y_label_area_size(Y_LABELS)
            .build_cartesian_2d(x_range, y_range)
            .map_err(drawing)?;
        chart
            .configure_mesh()
            .light_line_style(WHITE)
            .bold_line_style(RGBColor(0xe8, 0xea, 0xed))
            .axis_style(INK)
            .x_labels(10)
            .y_labels(6)
            .label_style(text)
            .axis_desc_style(text)
            .x_desc(self.x_label.as_str())
            .y_desc(self.y_label.as_str())
            .draw()
            .map_err(drawing)?;
        for Series {
            label,
            color,
            mark,
            points,
        } in &self.series
        {
            let points = thin(points, resolution);
            let stroke = ShapeStyle::from(color.rgb()).stroke_width(STROKE);
            let fill = color.rgb().filled();
            let translucent = color.rgb().mix(BAND_OPACITY).filled();
            let mark = *mark;
            let annotation = match mark {
                Mark::Line => chart.draw_series(LineSeries::new(points, stroke)),
                Mark::Dashed => chart.draw_series(DashedLineSeries::new(points, 6 * SCALE, 4 * SCALE, stroke)),
                Mark::Dots => chart.draw_series(points.into_iter().map(|point| Circle::new(point, DOT, fill))),
                Mark::Band => chart.draw_series(core::iter::once(Polygon::new(points, translucent))),
            }
            .map_err(drawing)?;
            if label.is_empty() {
                continue;
            }
            let annotation = annotation.label(label.as_str());
            match mark {
                Mark::Line => annotation
                    .legend(move |(x, y)| PathElement::new(vec![(x, y), (x.saturating_add(LEGEND_MARK), y)], stroke)),
                Mark::Dashed => annotation.legend(move |(x, y)| {
                    DashedPathElement::new(
                        [(x, y), (x.saturating_add(LEGEND_MARK), y)],
                        6 * SCALE,
                        4 * SCALE,
                        stroke,
                    )
                }),
                Mark::Dots => {
                    annotation.legend(move |(x, y)| Circle::new((x.saturating_add(LEGEND_MARK / 2), y), DOT, fill))
                }
                Mark::Band => annotation.legend(move |(x, y)| {
                    Rectangle::new(
                        [
                            (x, y.saturating_sub(10)),
                            (x.saturating_add(LEGEND_MARK), y.saturating_add(10)),
                        ],
                        translucent,
                    )
                }),
            };
        }
        if self.series.iter().any(|series| !series.label.is_empty()) {
            chart
                .configure_series_labels()
                .position(self.legend.position())
                .legend_area_size(LEGEND_MARK.saturating_add(16))
                .margin(MARGIN)
                .label_font(("sans-serif", TEXT, &Color::Black.rgb()))
                .background_style(WHITE.mix(0.85))
                .draw()
                .map_err(drawing)?;
        }
        Ok(())
    }

    /// The x and y ranges covering every finite point, padded vertically, or on both axes for a
    /// map. A figure with no finite points is an `InvalidInput` error.
    fn ranges(&self) -> io::Result<(Range<f64>, Range<f64>)> {
        let points = || self.series.iter().flat_map(|series| series.points.iter());
        let empty = || io::Error::new(io::ErrorKind::InvalidInput, "the figure has no finite points to draw");
        let (x_low, x_high) = finite_extent(points().map(|point| point.0)).ok_or_else(empty)?;
        let (y_low, y_high) = finite_extent(points().map(|point| point.1)).ok_or_else(empty)?;
        // A flat series still gets a visible range.
        let y_padding = if y_high > y_low {
            PADDING * (y_high - y_low)
        } else {
            1.0
        };
        let x_high = if x_high > x_low { x_high } else { x_low + 1.0 };
        let x_padding = if self.equal_axes {
            PADDING * (x_high - x_low)
        } else {
            0.0
        };
        Ok((
            (x_low - x_padding)..(x_high + x_padding),
            (y_low - y_padding)..(y_high + y_padding),
        ))
    }
}

/// Width of a figure's plot area, in drawing units.
const PLOT_WIDTH: u32 = WIDTH - 2 * MARGIN - Y_LABELS;
/// Vertical space around a figure's plot area, in drawing units.
const PLOT_FRAME: u32 = 2 * MARGIN + X_LABELS;

/// Stacks figures from top to bottom in `docs/figures/<name>.svg`.
///
/// For quantities with different units over the same time axis, which would need two y axes on one
/// chart.
///
/// # Arguments
///
/// * `name` - The file name, without `.svg`.
/// * `panels` - The figures, from the top.
///
/// # Returns
///
/// The path written.
///
/// # Errors
///
/// As [`Figure::save`]; no panels at all is an `InvalidInput` error.
///
/// # Examples
///
/// ```no_run
/// use strapdown_examples::figure::{Color, Figure, save_panels};
///
/// let position = Figure::new("time (s)", "position (m)").line("", Color::Blue, [(0.0, 0.0), (1.0, 0.5)]);
/// let velocity = Figure::new("time (s)", "velocity (m/s)").line("", Color::Blue, [(0.0, 0.5), (1.0, 0.5)]);
/// let path = save_panels("time_scaling", &[position, velocity])?;
/// assert!(path.ends_with("time_scaling.svg"));
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn save_panels(name: &str, panels: &[Figure]) -> io::Result<PathBuf> {
    let path = figure_path(name)?;
    draw_panels(&path, panels)?;
    Ok(path)
}

/// Stacks figures from top to bottom in an SVG file at `path`.
fn draw_panels(path: &Path, panels: &[Figure]) -> io::Result<()> {
    let height = u32::try_from(panels.len())
        .ok()
        .filter(|count| *count > 0)
        .and_then(|count| count.checked_mul(PANEL_HEIGHT))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no panels, or too many"))?;
    let root = SVGBackend::new(path, (WIDTH, height)).into_drawing_area();
    root.fill(&WHITE).map_err(drawing)?;
    for (panel, area) in panels.iter().zip(root.split_evenly((panels.len(), 1))) {
        panel.draw_on(&area)?;
    }
    root.present().map_err(drawing)
}

/// The finite points, without those that would be drawn on top of the last one kept.
///
/// A run has thousands of steps, and most add nothing at the figure's resolution but size.
fn thin(points: &[(f64, f64)], resolution: (f64, f64)) -> Vec<(f64, f64)> {
    let mut kept: Vec<(f64, f64)> = Vec::new();
    let finite = || points.iter().copied().filter(|(x, y)| x.is_finite() && y.is_finite());
    for (x, y) in finite() {
        let distinct = kept.last().is_none_or(|(last_x, last_y)| {
            (x - last_x).abs() >= 2.0 * resolution.0 || (y - last_y).abs() >= 2.0 * resolution.1
        });
        if distinct {
            kept.push((x, y));
        }
    }
    let last = finite().next_back();
    if last != kept.last().copied() {
        kept.extend(last);
    }
    kept
}

/// The smallest and largest finite values, or `None` if there are none.
fn finite_extent(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    values
        .filter(|value| value.is_finite())
        .fold(None, |extent, value| match extent {
            None => Some((value, value)),
            Some((low, high)) => Some((low.min(value), high.max(value))),
        })
}

/// Wraps a `plotters` drawing error as an `io::Error`.
fn drawing<E: fmt::Display>(error: E) -> io::Error {
    io::Error::other(error.to_string())
}

/// `docs/figures/<name>.svg` in the repository, with its directory created.
fn figure_path(name: &str) -> io::Result<PathBuf> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("docs")
        .join("figures");
    fs::create_dir_all(&directory)?;
    Ok(directory.join(format!("{name}.svg")))
}

#[cfg(test)]
mod tests {
    use super::{Color, Figure, draw_panels, finite_extent, thin};

    #[test]
    fn extent_skips_non_finite_values() {
        let values = [f64::NAN, 2.0, -1.0, f64::INFINITY];
        assert_eq!(finite_extent(values.into_iter()), Some((-1.0, 2.0)));
        assert_eq!(finite_extent([f64::NAN].into_iter()), None);
    }

    #[test]
    fn ranges_cover_bands_and_pad() {
        let figure = Figure::new("x", "y")
            .band("band", Color::Blue, [(0.0, -1.0, 1.0), (2.0, -2.0, 3.0)])
            .line("line", Color::Black, [(0.0, 0.0), (2.0, 0.5)]);
        let (x_range, y_range) = figure.ranges().unwrap();
        assert_eq!(x_range, 0.0..2.0);
        assert!((y_range.start + 2.25).abs() < 1e-12);
        assert!((y_range.end - 3.25).abs() < 1e-12);
        let (x_range, _) = figure.equal_axes().ranges().unwrap();
        assert!((x_range.start + 0.1).abs() < 1e-12);
    }

    #[test]
    fn thinning_keeps_the_ends_and_every_visible_change() {
        let points: Vec<(f64, f64)> = (0..=1000_u32).map(|step| (f64::from(step) * 1e-3, 0.0)).collect();
        let thinned = thin(&points, (0.05, 0.05));
        assert_eq!((thinned.first(), thinned.last()), (points.first(), points.last()));
        assert!(thinned.len() < 15, "{}", thinned.len());
        let step = [(0.0, 0.0), (0.0, 1.0), (f64::NAN, 0.0)];
        assert_eq!(thin(&step, (0.05, 0.05)), [(0.0, 0.0), (0.0, 1.0)]);
    }

    #[test]
    fn empty_figures_are_errors() {
        let path = std::env::temp_dir().join("strapdown-figure-test-empty.svg");
        assert!(Figure::new("x", "y").draw(&path).is_err());
        assert!(draw_panels(&path, &[]).is_err());
    }

    #[test]
    fn draws_deterministic_svg() {
        let figure = Figure::new("time", "position")
            .band("band", Color::Blue, [(0.0, -1.0, 1.0), (1.0, -0.5, 1.5)])
            .dots("waypoint", Color::Grey, [(0.0, 0.2), (1.0, 0.7)])
            .dashed("limit", Color::Red, [(0.0, 1.0), (1.0, 1.0)])
            .line("setpoint", Color::Black, [(0.0, 0.0), (1.0, 0.5)]);
        let first = std::env::temp_dir().join("strapdown-figure-test-first.svg");
        let second = std::env::temp_dir().join("strapdown-figure-test-second.svg");
        figure.draw(&first).unwrap();
        figure.draw(&second).unwrap();
        let contents = std::fs::read_to_string(&first).unwrap();
        assert!(contents.contains("setpoint") && contents.contains("limit"));
        assert_eq!(contents, std::fs::read_to_string(&second).unwrap());
        draw_panels(&first, &[figure.clone(), figure.equal_axes()]).unwrap();
        assert!(std::fs::read_to_string(&first).unwrap().len() > contents.len());
    }
}
