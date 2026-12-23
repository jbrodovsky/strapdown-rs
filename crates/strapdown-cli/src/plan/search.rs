//! The search for a route over the places of a grid.

use pathfinding::directed::astar::astar;
use pathfinding::num_traits::ToPrimitive;
use strapdown::uom::si::f64::Length;
use strapdown::uom::si::length::millimeter;
use strapdown_autopilot::PathPoint;

use super::rule::FlightRule;
use super::way_between;

/// The steps from one place of the grid to others, in cells to the north and to the east. They lead in eight directions, and
/// all are nearly as long: 3 cells, or the square root of 8.
const STEPS: [(i32, i32); 8] = [(3, 0), (2, 2), (0, 3), (-2, 2), (-3, 0), (-2, -2), (0, -3), (2, -2)];
/// No step is shorter than this, in cells.
const SHORTEST_STEP: f64 = 2.8;
/// A cell of the grid is at least as long as so many cells of the ground's map. With more places, the search would take too
/// long.
const FINEST_CELL: f64 = 2.0;
/// If the vehicle needs more steps than this to climb from the lowest level to the highest, the search doesn't try it. It
/// would have to look at too many places.
const MOST_LEVELS: f64 = 40.0;

/// A place that the search looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Node {
    /// So many cells to the north and to the east of the start, and so many levels above it.
    Grid { north: i32, east: i32, level: i32 },
    /// The goal, which can lie anywhere between the places of the grid.
    Goal,
}

/// A search for the route from a start to a goal that costs least.
///
/// It goes from one place of a grid to the next in steps. Each step is as long as the shortest leg, or a little longer, and
/// leads in one of eight directions, on the same level, up to the next one or down. The levels are as far apart as the
/// vehicle can climb in a step. From each place it also tries to go straight to the goal.
///
/// A metre of climb costs as much as a metre of way over the ground. So the route goes round a hill if that is shorter than
/// the climb over it.
#[derive(Debug)]
pub(super) struct Search<'rule> {
    rule: &'rule FlightRule,
    start: PathPoint,
    goal: PathPoint,
    /// No route has to go higher than this.
    highest: Length,
    /// The side of a cell of the grid.
    cell: Length,
    /// From one level to the next. It is zero if the search stays at the height of the start.
    level_height: Length,
}

impl<'rule> Search<'rule> {
    pub(super) fn new(rule: &'rule FlightRule, [start, goal]: [PathPoint; 2], highest: Length) -> Self {
        let cell = (FINEST_CELL * rule.piece()).max(rule.shortest_leg() / SHORTEST_STEP);
        let climb = rule.steepest_slope() * (SHORTEST_STEP * cell);
        let whole_climb = highest - start.height.min(goal.height);
        let has_few_levels = whole_climb <= MOST_LEVELS * climb;
        Self {
            rule,
            start,
            goal,
            highest,
            cell,
            level_height: if has_few_levels { climb } else { Length::default() },
        }
    }

    /// The places of the route, from the start to the goal, or nothing if there is no way.
    pub(super) fn route(&self) -> Option<Vec<PathPoint>> {
        if self.rule.can_fly_alone(self.start, self.goal) {
            return Some(vec![self.start, self.goal]);
        }
        let start = Node::Grid {
            north: 0,
            east: 0,
            level: 0,
        };
        let (nodes, _) = astar(
            &start,
            |node| self.steps_from(*node),
            |node| self.least_cost_to_goal(*node),
            |node| *node == Node::Goal,
        )?;
        let places: Vec<_> = nodes.into_iter().map(|node| self.place(node)).collect();
        Some(self.without_needless_places(&places))
    }

    fn place(&self, node: Node) -> PathPoint {
        match node {
            Node::Grid { north, east, level } => PathPoint {
                north: self.start.north + self.cell * f64::from(north),
                east: self.start.east + self.cell * f64::from(east),
                height: self.height(level),
            },
            Node::Goal => self.goal,
        }
    }

    /// The height of a level. Nothing is gained by going below both ends of the route, or above everything.
    fn height(&self, level: i32) -> Length {
        let lowest = self.start.height.min(self.goal.height);
        let height = self.start.height + self.level_height * f64::from(level);
        height.max(lowest).min(self.highest)
    }

    /// Where the vehicle can fly from `node`, and what that costs.
    fn steps_from(&self, node: Node) -> Vec<(Node, u64)> {
        let Node::Grid { north, east, level } = node else {
            return Vec::new();
        };
        let other_levels = [level.saturating_sub(1), level.saturating_add(1)];
        // Above the highest level, there is no other one.
        let is_new = |other: &i32| self.height(*other) != self.height(level);
        let levels: Vec<_> = other_levels.into_iter().filter(is_new).chain([level]).collect();
        let steps = STEPS.iter().flat_map(|(to_north, to_east)| {
            levels.iter().map(|level| Node::Grid {
                north: north.saturating_add(*to_north),
                east: east.saturating_add(*to_east),
                level: *level,
            })
        });
        let from = self.place(node);
        let with_cost = |next| {
            let to = self.place(next);
            let cost = cost(way_between(from, to), to.height - from.height).ceil().to_u64()?;
            self.rule.can_fly(from, to).then_some((next, cost))
        };
        steps.chain([Node::Goal]).filter_map(with_cost).collect()
    }

    /// What it costs at least to get from `node` to the goal: the way straight there, or a detour that is long enough for
    /// the climb.
    fn least_cost_to_goal(&self, node: Node) -> u64 {
        let place = self.place(node);
        let climb = self.goal.height - place.height;
        let way = way_between(place, self.goal).max(climb.abs() / self.rule.steepest_slope());
        cost(way, climb).floor().to_u64().unwrap_or_default()
    }

    /// Leaves out each place of a route that the vehicle can fly past. From one place, it looks for the last one that a
    /// single leg leads to.
    fn without_needless_places(&self, places: &[PathPoint]) -> Vec<PathPoint> {
        let mut route = Vec::new();
        let mut rest = places;
        while let Some((here, later)) = rest.split_first() {
            route.push(*here);
            let farthest = later.iter().rposition(|place| self.rule.can_fly(*here, *place));
            rest = later.get(farthest.unwrap_or_default()..).unwrap_or_default();
        }
        route
    }
}

/// What it costs to fly such a way over the ground with such a climb on it, in millimetres. A descent costs nothing.
fn cost(way: Length, climb: Length) -> f64 {
    (way + climb.max(Length::default())).get::<millimeter>()
}
