//! Numbers over time, in panels under each other.

use std::fmt::Write as _;

use strapdown::Micros;

use super::{FILLED, LEGEND_LINE, Place, Points, TITLE, View, corners, draw_lines, draw_names, draw_page, midpoint};

/// The height of the drawing in a panel, in pixels.
const PANEL: f64 = 300.0;
/// The space under it, for the labels of its time axis.
const BELOW: f64 = 60.0;
/// The least that the width and the height of a panel cover, so that a number that hardly changes isn't blown up to noise.
const LEAST_EXTENT: f64 = 2.0;

/// A plot of panels that share their time axis, each with lines of its own.
#[derive(Debug)]
pub struct TimePlot {
    title: &'static str,
    panels: Vec<Panel>,
}

/// The lines of one quantity.
#[derive(Debug)]
struct Panel {
    /// The name of the quantity, with its unit.
    quantity: &'static str,
    /// The name and the points of each line.
    lines: Vec<(String, Points)>,
}

impl TimePlot {
    /// A plot without panels, for [`with_panel`](Self::with_panel) to add them.
    pub const fn new(title: &'static str) -> Self {
        Self {
            title,
            panels: Vec::new(),
        }
    }

    /// Adds a panel under the others. It is for a `quantity`, whose name has the unit too, and has a line for each of
    /// `names`, whose points are at least `spacing` apart.
    #[must_use]
    pub fn with_panel(mut self, quantity: &'static str, names: &[&str], spacing: Micros) -> Self {
        let lines = names.iter().map(|name| ((*name).to_owned(), Points::new(spacing)));
        self.panels.push(Panel {
            quantity,
            lines: lines.collect(),
        });
        self
    }

    /// Adds what the line at `line` of the panel at `panel` has at `time`. If there is no such line, it does nothing.
    pub fn add(&mut self, panel: usize, line: usize, time: Micros, number: f64) {
        let line = self.panels.get_mut(panel).and_then(|panel| panel.lines.get_mut(line));
        if let Some((_, points)) = line {
            points.push(
                time,
                Place {
                    right: time.as_seconds(),
                    up: number,
                },
            );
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
        let height: f64 = self.panels.iter().map(Panel::height).sum();
        draw_page(svg, TITLE + height, self.title)?;
        let mut top = TITLE;
        for panel in &self.panels {
            panel.draw(top, svg)?;
            top += panel.height();
        }
        writeln!(svg, "</svg>")
    }
}

impl Panel {
    /// How high the names of the lines are together.
    fn names_height(&self) -> f64 {
        LEGEND_LINE * self.lines.len() as f64 + 10.0
    }

    fn height(&self) -> f64 {
        self.names_height() + PANEL + BELOW
    }

    fn draw(&self, top: f64, svg: &mut String) -> std::fmt::Result {
        draw_names(&self.lines, top + LEGEND_LINE / 2.0, svg)?;
        let view = self.view(top + self.names_height());
        view.draw_axes(svg, "Time (s)", self.quantity)?;
        draw_lines(&self.lines, &view, svg)
    }

    /// The view that shows all points of the lines, `top` pixels from the top of the page.
    fn view(&self, top: f64) -> View {
        let mut places = self
            .lines
            .iter()
            .flat_map(|(_, points)| &points.points)
            .map(|point| point.place);
        let first = places.next().unwrap_or(Place { right: 0.0, up: 0.0 });
        let (least, most) = corners(places, first);
        View {
            middle: midpoint(least, most),
            width: (most.right - least.right).max(LEAST_EXTENT) / FILLED,
            height: (most.up - least.up).max(LEAST_EXTENT) / FILLED,
            top,
            pixels: PANEL,
        }
    }
}

#[cfg(test)]
mod tests {
    use strapdown::Micros;

    use super::TimePlot;

    #[test]
    fn each_panel_has_its_own_scale_and_lines() {
        let mut plot = TimePlot::new("A flight")
            .with_panel("Height (m)", &["leg", "truth"], Micros(1))
            .with_panel("Airspeed (m/s)", &["truth"], Micros(1));
        for second in 0..=10_u32 {
            let time = Micros(u64::from(second) * 1_000_000);
            plot.add(0, 0, time, 100.0);
            plot.add(0, 1, time, 100.0 + f64::from(second));
            plot.add(1, 0, time, 25.0);
            // There is no such line, and no such panel.
            plot.add(1, 1, time, 0.0);
            plot.add(2, 0, time, 0.0);
        }
        let svg = plot.svg();
        let lines: Vec<Vec<f64>> = svg
            .split("<path d=\"M")
            .skip(1)
            .map(|line| {
                let line = line.split('"').next().unwrap();
                line.split([' ', ',']).map(|number| number.parse().unwrap()).collect()
            })
            .collect();
        let [leg, height, airspeed] = &lines[..] else {
            panic!("{} lines", lines.len());
        };
        // Time goes to the right, and the height goes up by as much as the panel has room for.
        assert!(height[0] < height[20]);
        assert!((height[1] - height[21] - 300.0 * 0.92).abs() < 0.11, "{height:?}");
        assert_eq!((leg[1], leg[21]), (height[1], height[1]));
        // The second panel is under the first.
        assert!(airspeed.iter().skip(1).step_by(2).all(|y| *y > height[1] + 60.0));
        assert!(svg.contains("Height (m)") && svg.contains("Airspeed (m/s)"));
    }

    #[test]
    fn a_plot_without_points_is_still_a_plot() {
        let svg = TimePlot::new("Nothing")
            .with_panel("Height (m)", &["truth"], Micros(1))
            .svg();
        assert!(svg.ends_with("</svg>\n") && !svg.contains("NaN"), "{svg}");
    }
}
