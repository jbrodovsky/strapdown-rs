//! Plots as SVG files.
//!
//! A [`GroundTrack`] is the plot of a replay or a flight from above: tracks and fixes in metres north and east of the
//! first start. The file has no latitude, longitude or Earth-fixed coordinates. A [`TimePlot`] has numbers over time.

mod over_time;

use std::fmt::Write as _;

use strapdown::nalgebra::Vector2;
use strapdown::uom::si::length;
use strapdown::{Ecef, Geodetic, Micros, Position, TangentPlane, Vec3};

pub use over_time::TimePlot;

/// The most points that a line or the fixes keep. A point takes about 15 bytes of a line and 40 of
/// the fixes, so they take about 0.3 and 0.8 MB.
const MOST_POINTS: usize = 20_000;
/// The least time between two points of a line in the plot of a replay at first.
pub(crate) const REPLAY_SPACING: Micros = Micros(1_000_000);
/// The least time between two fixes at first. Those of a 1 Hz receiver come some milliseconds early or
/// late, and all of them are to be drawn.
const FIX_SPACING: Micros = Micros(500_000);

/// The side of the square that the data are drawn in, in pixels.
const SIDE: f64 = 900.0;
/// The space to its left, for the labels.
const LEFT: f64 = 90.0;
/// The space above the legend, for the title.
const TITLE: f64 = 40.0;
/// The height of one line of the legend.
const LEGEND_LINE: f64 = 20.0;
/// How much of the side the data take at most.
const FILLED: f64 = 0.92;
/// The least extent that is drawn, in metres, so that a vehicle at rest is not blown up to noise.
const LEAST_EXTENT: f64 = 20.0;

const INK: &str = "#191919";
const LABEL: &str = "#666666";
const GRID: &str = "#e7e7e7";
const FIX: &str = "#c2c2c2";
/// The colours of the lines, in an order in which neighbours differ for colour-blind readers too.
const LINES: [&str; 8] = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
];
/// How the lines are dashed: all in one way until the colours run out, then in the next.
const DASHES: [&str; 3] = ["none", "12 6", "3 6"];

/// The ground tracks of some estimators, and the fixes.
#[derive(Debug)]
pub struct GroundTrack {
    /// The plane whose origin is the start of the first run.
    plane: Option<TangentPlane>,
    /// Whether that is nowhere on the Earth.
    is_local: bool,
    fixes: Points,
    /// The name and the track of each estimator.
    tracks: Vec<(String, Points)>,
}

impl GroundTrack {
    /// A plot with one line for each of `names`, whose points are at least `spacing` apart.
    pub fn new<'a>(names: impl Iterator<Item = &'a str>, spacing: Micros) -> Self {
        Self {
            plane: None,
            is_local: false,
            fixes: Points::new(FIX_SPACING),
            tracks: names.map(|name| (name.to_owned(), Points::new(spacing))).collect(),
        }
    }

    /// The plot for a vehicle that is nowhere on the Earth, but on a [local plane](TangentPlane::local). Call this
    /// before the first run.
    #[must_use]
    pub fn on_local_plane(self) -> Self {
        Self { is_local: true, ..self }
    }

    /// Begins a run at `position`. No line joins it to the one before it.
    pub fn start_run(&mut self, position: &Vec3<Ecef, Position>) {
        if self.plane.is_none() {
            // A position without a latitude has no plane, but no estimator starts there either.
            self.plane = if self.is_local {
                TangentPlane::local_at(*position).ok()
            } else {
                Geodetic::from_ecef(position).ok().map(TangentPlane::new)
            };
        }
        self.fixes.start_run();
        for (_, track) in &mut self.tracks {
            track.start_run();
        }
    }

    /// Adds a fix.
    pub fn add_fix(&mut self, time: Micros, position: &Vec3<Ecef, Position>) {
        if let Some(plane) = &self.plane {
            self.fixes.push(time, on_plane(plane, position));
        }
    }

    /// Adds where the estimator at `index` among the names was at `time`. If there is no such name, it does nothing.
    pub fn add_solution(&mut self, index: usize, time: Micros, position: &Vec3<Ecef, Position>) {
        if let (Some(plane), Some((_, track))) = (&self.plane, self.tracks.get_mut(index)) {
            track.push(time, on_plane(plane, position));
        }
    }

    /// Breaks the line at `index`: nothing joins its next point to the last one.
    pub fn break_line(&mut self, index: usize) {
        if let Some((_, track)) = self.tracks.get_mut(index) {
            track.start_run();
        }
    }

    /// Adds a whole line of its own to the track at `index`, through `points` north and east of the first start in metres.
    pub fn add_line(&mut self, index: usize, points: &[Vector2<f64>]) {
        if let Some((_, track)) = self.tracks.get_mut(index) {
            track.start_run();
            for point in points {
                track.add(Place {
                    right: point.y,
                    up: point.x,
                });
            }
        }
    }

    /// The plot as an SVG file.
    pub fn svg(&self) -> String {
        let mut svg = String::new();
        // Writing to a string cannot fail.
        self.draw(&mut svg).ok();
        svg
    }

    fn draw(&self, svg: &mut String) -> std::fmt::Result {
        let lines_of_legend = self.tracks.len().saturating_add(1);
        let top = TITLE + LEGEND_LINE * lines_of_legend as f64 + 10.0;
        draw_page(svg, top + SIDE + 60.0, "Ground track from the first start")?;
        self.draw_legend(svg)?;
        let view = View::ground(self.points(), top);
        view.draw_axes(svg, "East of the start (m)", "North of the start (m)")?;
        writeln!(svg, "<g fill=\"{FIX}\">")?;
        for point in &self.fixes.points {
            let (x, y) = view.pixels(&point.place);
            writeln!(svg, "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"4\"/>")?;
        }
        writeln!(svg, "</g>")?;
        draw_lines(&self.tracks, &view, svg)?;
        writeln!(svg, "</svg>")
    }

    fn points(&self) -> impl Iterator<Item = &Point> {
        let tracks = self.tracks.iter().flat_map(|(_, track)| &track.points);
        self.fixes.points.iter().chain(tracks)
    }

    fn draw_legend(&self, svg: &mut String) -> std::fmt::Result {
        let y = TITLE + LEGEND_LINE / 2.0;
        let (middle, text) = (LEFT + 15.0, LEFT + 40.0);
        writeln!(
            svg,
            "<circle cx=\"{middle}\" cy=\"{y}\" r=\"4\" fill=\"{FIX}\"/>\n\
             <text x=\"{text}\" y=\"{y}\" dy=\"4\">GNSS fixes</text>"
        )?;
        draw_names(&self.tracks, y + LEGEND_LINE, svg)
    }
}

/// `position` as a point north and east on `plane`.
fn on_plane(plane: &TangentPlane, position: &Vec3<Ecef, Position>) -> Place {
    let local = plane.to_local(position).get::<length::meter>();
    Place {
        right: local.y,
        up: local.x,
    }
}

/// Begins a page of this `height` with its `title`.
fn draw_page(svg: &mut String, height: f64, title: &str) -> std::fmt::Result {
    let width = LEFT + SIDE + 30.0;
    writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" width=\"{width}\" \
         height=\"{height}\" font-family=\"system-ui, sans-serif\" font-size=\"13\" fill=\"{LABEL}\">\n\
         <rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n\
         <text x=\"{LEFT}\" y=\"26\" font-size=\"16\" fill=\"{INK}\">{title}</text>"
    )
}

/// Draws the names of `lines` under each other, the first one at the height `y`.
fn draw_names(lines: &[(String, Points)], mut y: f64, svg: &mut String) -> std::fmt::Result {
    let (right, text) = (LEFT + 30.0, LEFT + 40.0);
    for (index, (name, _)) in lines.iter().enumerate() {
        writeln!(
            svg,
            "<line x1=\"{LEFT}\" y1=\"{y}\" x2=\"{right}\" y2=\"{y}\" {}/>\n\
             <text x=\"{text}\" y=\"{y}\" dy=\"4\">{}</text>",
            stroke(index, lines.len()),
            escaped(name)
        )?;
        y += LEGEND_LINE;
    }
    Ok(())
}

fn draw_lines(lines: &[(String, Points)], view: &View, svg: &mut String) -> std::fmt::Result {
    for (index, (_, points)) in lines.iter().enumerate() {
        write!(svg, "<path d=\"")?;
        points.draw(view, svg)?;
        writeln!(svg, "\" fill=\"none\" {}/>", stroke(index, lines.len()))?;
    }
    Ok(())
}

/// How the line at `index` of `count` looks. Each is thinner than the one under it, so that all can be seen where they
/// coincide.
fn stroke(index: usize, count: usize) -> String {
    let above = count.saturating_sub(index).saturating_sub(1);
    let width = 1.5 + 2.0 * above.min(3) as f64;
    let mut looks = DASHES
        .iter()
        .flat_map(|dashes| LINES.iter().map(move |colour| (colour, dashes)))
        .cycle();
    let (colour, dashes) = looks.nth(index).unwrap_or((&INK, &"none"));
    format!("stroke=\"{colour}\" stroke-width=\"{width}\" stroke-dasharray=\"{dashes}\" stroke-linejoin=\"round\"")
}

/// A place in a plot. In a ground track, it is so many metres to the east and to the north of the first start.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    right: f64,
    up: f64,
}

/// A point of a line, or a fix.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Point {
    /// Which run it is from.
    run: usize,
    place: Place,
}

/// Points in the order of time, no more than [`MOST_POINTS`] however long the run.
#[derive(Clone, Debug)]
struct Points {
    points: Vec<Point>,
    /// The least time between two points of a run.
    spacing: Micros,
    /// The time of the newest point of the present run.
    newest: Option<Micros>,
    run: usize,
}

impl Points {
    /// No points yet, and at least `spacing` between those to come.
    const fn new(spacing: Micros) -> Self {
        Self {
            points: Vec::new(),
            spacing,
            newest: None,
            run: 0,
        }
    }

    const fn start_run(&mut self) {
        self.run = self.run.saturating_add(1);
        self.newest = None;
    }

    /// Adds `place` if it is far enough in time from the newest point. When there are too many points, every second one
    /// goes, and the least time between two doubles.
    fn push(&mut self, time: Micros, place: Place) {
        let too_soon = |newest| time.since(newest).is_none_or(|elapsed| elapsed < self.spacing);
        if self.newest.is_some_and(too_soon) || !place.right.is_finite() || !place.up.is_finite() {
            return;
        }
        if self.points.len() >= MOST_POINTS {
            let mut keep = false;
            self.points.retain(|_| {
                keep = !keep;
                keep
            });
            self.spacing = Micros(self.spacing.0.saturating_mul(2));
        }
        self.newest = Some(time);
        self.add(place);
    }

    fn add(&mut self, place: Place) {
        self.points.push(Point { run: self.run, place });
    }

    /// Writes the data of a path through the points, which lifts the pen between two runs.
    fn draw(&self, view: &View, svg: &mut String) -> std::fmt::Result {
        let mut run = None;
        for point in &self.points {
            let (x, y) = view.pixels(&point.place);
            let space = if run.is_some() { " " } else { "" };
            let command = if run == Some(point.run) { "" } else { "M" };
            write!(svg, "{space}{command}{x:.1},{y:.1}")?;
            run = Some(point.run);
        }
        Ok(())
    }
}

/// Where on the page a place is drawn.
struct View {
    /// The place that is drawn in the middle.
    middle: Place,
    /// How much the width of the drawing covers.
    width: f64,
    /// How much its height covers.
    height: f64,
    /// Where the drawing starts, from the top of the page.
    top: f64,
    /// How high it is, in pixels.
    pixels: f64,
}

impl View {
    /// The view from above that shows all of `points`. Both axes have the same scale.
    fn ground<'a>(points: impl Iterator<Item = &'a Point>, top: f64) -> Self {
        // The start itself is at the origin.
        let origin = Place { right: 0.0, up: 0.0 };
        let (least, most) = corners(points.map(|point| point.place), origin);
        let extent = (most.up - least.up).max(most.right - least.right).max(LEAST_EXTENT) / FILLED;
        Self {
            middle: midpoint(least, most),
            width: extent,
            height: extent,
            top,
            pixels: SIDE,
        }
    }

    fn x(&self, right: f64) -> f64 {
        LEFT + SIDE * (0.5 + (right - self.middle.right) / self.width)
    }

    fn y(&self, up: f64) -> f64 {
        self.top + self.pixels * (0.5 - (up - self.middle.up) / self.height)
    }

    fn pixels(&self, place: &Place) -> (f64, f64) {
        (self.x(place.right), self.y(place.up))
    }

    /// Draws the grid with its labels, and the names of the axes.
    fn draw_axes(&self, svg: &mut String, name_right: &str, name_up: &str) -> std::fmt::Result {
        let (right, bottom) = (LEFT + SIDE, self.top + self.pixels);
        writeln!(svg, "<g stroke=\"{GRID}\">")?;
        for tick in ticks(self.middle.right, self.width) {
            let x = self.x(tick);
            writeln!(
                svg,
                "<line x1=\"{x:.1}\" y1=\"{}\" x2=\"{x:.1}\" y2=\"{bottom}\"/>",
                self.top
            )?;
        }
        for tick in ticks(self.middle.up, self.height) {
            let y = self.y(tick);
            writeln!(svg, "<line x1=\"{LEFT}\" y1=\"{y:.1}\" x2=\"{right}\" y2=\"{y:.1}\"/>")?;
        }
        writeln!(svg, "</g>\n<g text-anchor=\"middle\">")?;
        for tick in ticks(self.middle.right, self.width) {
            writeln!(
                svg,
                "<text x=\"{:.1}\" y=\"{}\">{tick}</text>",
                self.x(tick),
                bottom + 18.0
            )?;
        }
        let (middle_x, middle_y) = (LEFT + SIDE / 2.0, self.top + self.pixels / 2.0);
        writeln!(
            svg,
            "<text x=\"{middle_x}\" y=\"{}\">{name_right}</text>\n\
             <text transform=\"translate(16 {middle_y}) rotate(-90)\">{name_up}</text>\n\
             </g>\n<g text-anchor=\"end\">",
            bottom + 42.0
        )?;
        for tick in ticks(self.middle.up, self.height) {
            writeln!(
                svg,
                "<text x=\"{}\" y=\"{:.1}\" dy=\"4\">{tick}</text>",
                LEFT - 8.0,
                self.y(tick)
            )?;
        }
        writeln!(svg, "</g>")
    }
}

/// The lower left and the upper right corner of what holds `first` and all `places`.
fn corners(places: impl Iterator<Item = Place>, first: Place) -> (Place, Place) {
    places.fold((first, first), |(least, most), place| {
        (
            Place {
                right: least.right.min(place.right),
                up: least.up.min(place.up),
            },
            Place {
                right: most.right.max(place.right),
                up: most.up.max(place.up),
            },
        )
    })
}

const fn midpoint(least: Place, most: Place) -> Place {
    Place {
        right: f64::midpoint(least.right, most.right),
        up: f64::midpoint(least.up, most.up),
    }
}

/// Round numbers, 4 to 10 of them, that lie within `extent / 2` of `middle`.
fn ticks(middle: f64, extent: f64) -> impl Iterator<Item = f64> {
    let power = 10_f64.powf((extent / 10.0).log10().floor());
    let steps = [1.0, 2.0, 5.0, 10.0].map(|factor| factor * power);
    let step = steps.into_iter().find(|step| extent / step <= 10.0).unwrap_or(extent);
    let last = ((middle + extent / 2.0) / step).floor() * step;
    let first = ((middle - extent / 2.0) / step).ceil() * step;
    (0..=10_u8)
        // Adding zero turns -0 into 0.
        .map(move |index| first + f64::from(index) * step + 0.0)
        .take_while(move |tick| *tick <= last + step / 2.0)
}

/// `text` as it is written inside an SVG element. Control characters, which XML does not allow, become
/// spaces.
fn escaped(text: &str) -> String {
    let mut escaped = String::new();
    for character in text.chars() {
        match character {
            '&' => escaped.push_str("&amp;"),
            '<' => escaped.push_str("&lt;"),
            '>' => escaped.push_str("&gt;"),
            '"' => escaped.push_str("&quot;"),
            character if character.is_control() => escaped.push(' '),
            character => escaped.push(character),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use strapdown::uom::si::f64::{Angle, Length};
    use strapdown::uom::si::{angle, length};
    use strapdown::{Geodetic, LatitudeLongitude, Micros, Position, TangentPlane, Vec3};

    use super::{GroundTrack, MOST_POINTS, Points, REPLAY_SPACING, escaped, on_plane, ticks};

    const SECOND: u64 = 1_000_000;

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

    /// The place `north` and `east` metres from the origin.
    fn place(north: f64, east: f64) -> Vec3<strapdown::Ecef, Position> {
        TangentPlane::new(origin()).to_ecef(&Vec3::north_east_down::<length::meter>(north, east, 0.0))
    }

    #[test]
    fn a_line_has_at_most_a_point_a_second() {
        let plane = TangentPlane::new(origin());
        let mut points = Points::new(REPLAY_SPACING);
        points.start_run();
        for sample in 0..1000_u32 {
            let time = Micros(u64::from(sample) * SECOND / 100);
            points.push(time, on_plane(&plane, &place(f64::from(sample), 0.0)));
        }
        let north: Vec<_> = points.points.iter().map(|point| point.place.up.round()).collect();
        assert_eq!(
            north,
            (0..10_u32).map(|second| f64::from(second * 100)).collect::<Vec<_>>()
        );
    }

    /// A receiver's fixes come a few milliseconds early or late.
    #[test]
    fn every_fix_of_a_1_hz_receiver_is_drawn() {
        let mut plot = GroundTrack::new(std::iter::once("ekf"), REPLAY_SPACING);
        plot.start_run(&origin().to_ecef());
        for second in 0..600_u32 {
            // From 5 ms early to 5 ms late, in no order.
            let late = u64::from(second * 7919 % 11) * 1000;
            let time = Micros(u64::from(second) * SECOND + late);
            plot.add_fix(time, &place(f64::from(second), 0.0));
        }
        assert_eq!(plot.fixes.points.len(), 600);
    }

    #[test]
    fn a_long_run_keeps_a_bounded_number_of_even_points() {
        let plane = TangentPlane::new(origin());
        let mut points = Points::new(REPLAY_SPACING);
        points.start_run();
        // 28 hours, with a point a second.
        for second in 0..100_000_u32 {
            let position = place(f64::from(second), 0.0);
            points.push(Micros(u64::from(second) * SECOND), on_plane(&plane, &position));
            assert!(points.points.len() <= MOST_POINTS);
        }
        assert!(points.points.len() > MOST_POINTS / 2);
        let steps = points.points.windows(2).map(|pair| pair[1].place.up - pair[0].place.up);
        assert!(steps.into_iter().all(|step| (step - 8.0).abs() < 1e-3));
        assert!(points.points.last().unwrap().place.up > 99_990.0);
    }

    #[test]
    fn a_long_plot_stays_within_a_few_megabytes() {
        let mut plot = GroundTrack::new(["ekf", "ukf"].into_iter(), REPLAY_SPACING);
        plot.start_run(&origin().to_ecef());
        for second in 0..MOST_POINTS {
            let (time, position) = (Micros(second as u64 * SECOND), place(second as f64, -(second as f64)));
            plot.add_fix(time, &position);
            plot.add_solution(0, time, &position);
            plot.add_solution(1, time, &position);
        }
        let size = plot.svg().len();
        assert!((1_000_000..2_000_000).contains(&size), "{size} bytes");
    }

    #[test]
    fn north_is_up_and_east_is_right_at_one_scale() {
        let mut plot = GroundTrack::new(std::iter::once("ekf"), REPLAY_SPACING);
        plot.start_run(&origin().to_ecef());
        plot.add_solution(0, Micros(0), &place(0.0, 0.0));
        plot.add_solution(0, Micros(SECOND), &place(100.0, 0.0));
        plot.add_solution(0, Micros(2 * SECOND), &place(100.0, 50.0));
        // Neither is a place.
        plot.add_solution(
            0,
            Micros(3 * SECOND),
            &Vec3::earth_fixed::<length::meter>(f64::NAN, 0.0, 0.0),
        );
        plot.add_solution(9, Micros(3 * SECOND), &place(0.0, 0.0));
        let svg = plot.svg();
        let path = svg.split("d=\"M").nth(1).unwrap().split('"').next().unwrap();
        let points: Vec<f64> = path.split([' ', ',']).map(|number| number.parse().unwrap()).collect();
        let [x0, y0, x1, y1, x2, y2] = points[..] else {
            panic!("{path}");
        };
        let hundred = y0 - y1;
        assert!(hundred > 800.0 && (x1 - x0).abs() < 0.11, "{path}");
        assert!(
            (x2 - x1 - hundred / 2.0).abs() < 0.11 && (y2 - y1).abs() < 0.11,
            "{path}"
        );
    }

    #[test]
    fn a_plot_without_points_is_still_a_plot() {
        let svg = GroundTrack::new(std::iter::once("ekf"), REPLAY_SPACING).svg();
        assert!(svg.ends_with("</svg>\n") && !svg.contains("NaN"), "{svg}");
    }

    #[test]
    fn ticks_are_round_numbers_within_the_view() {
        assert_eq!(
            ticks(0.0, 100.0).collect::<Vec<_>>(),
            [-50.0, -40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
        );
        assert_eq!(
            ticks(1000.0, 1200.0).collect::<Vec<_>>(),
            [400.0, 600.0, 800.0, 1000.0, 1200.0, 1400.0, 1600.0]
        );
        for extent in [21.0, 99.0, 101.0, 5_432.1, 250_000.0, 1.3e7] {
            let ticks: Vec<f64> = ticks(-0.3 * extent, extent).collect();
            assert!((4..=11).contains(&ticks.len()), "{extent}: {ticks:?}");
            assert!(
                ticks
                    .iter()
                    .all(|tick| (tick + 0.3 * extent).abs() <= extent / 2.0 * 1.000_001)
            );
            assert!(ticks.iter().all(|tick| !format!("{tick}").starts_with("-0")));
        }
    }

    #[test]
    fn names_are_escaped() {
        assert_eq!(escaped("a<b>&\"c\"\u{1}d"), "a&lt;b&gt;&amp;&quot;c&quot; d");
    }
}
