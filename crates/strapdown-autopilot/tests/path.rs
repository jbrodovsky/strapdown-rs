//! Path following with each of `orientate`'s laws, on a point that moves as it is told.
//!
//! The point flies at a constant airspeed and drifts with the wind, so over the ground it moves at
//! `airspeed * (cos(heading), sin(heading)) + wind`. It turns its heading so that its course over the ground
//! follows the setpoint, but no faster than 0.5 rad/s:
//!
//! ```text
//! rate of the course  = course_rate + (course - own course) / 0.5 s
//! rate of the heading = rate of the course * ground speed / (airspeed * cos(own course - heading))
//! ```
//!
//! The second line is what the first one takes, by the derivative of the motion over the ground. The point
//! climbs at `climb_rate + (height - own height) / 1 s`.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use std::f64::consts::FRAC_PI_3;

use strapdown::nalgebra::{Vector2, Vector3};
use strapdown::uom::si::f64::{AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, length, time, velocity};
use strapdown::{Micros, Rot, Vec3};
use strapdown_autopilot::orientate::vehicle::path::{IntegralLineOfSight, LineOfSight, PurePursuit, VectorField};
use strapdown_autopilot::orientate::vehicle::wrap_angle;
use strapdown_autopilot::{
    CourseLaw, CourseSpeedHeight, FlightState, FromPath, Leg, PathFollower, PathPoint, PathSetpoint, TrajectoryPoint,
    Turn,
};

/// The time between two setpoints, in seconds.
const STEP: f64 = 0.02;
/// In m/s. The wind has a quarter of it.
const AIRSPEED: f64 = 20.0;
/// In rad/s. A fixed-wing at this airspeed that banks by 45 degrees turns at 0.49 rad/s.
const MAX_TURN_RATE: f64 = 0.5;
/// How long a point gets to come onto a leg from 50 m off, in seconds.
///
/// Half a turn takes 6 s, and the 50 m take another 6 s. `IntegralLineOfSight` is the slowest: meanwhile its
/// integral moves its aim by up to 9 m, and with these gains that fades with a time constant of 7 s, so it
/// takes 15 s more to come below 1 m.
const ARRIVAL: f64 = 40.0;

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn point(north: f64, east: f64, height: f64) -> PathPoint {
    PathPoint {
        north: meters(north),
        east: meters(east),
        height: meters(height),
    }
}

fn ground(point: &PathPoint) -> Vector2<f64> {
    Vector2::new(point.north.get::<length::meter>(), point.east.get::<length::meter>())
}

/// A level line of 3 km, along (0.8, 0.6).
fn line() -> Leg {
    Leg::Line {
        from: point(100.0, -50.0, 120.0),
        to: point(2500.0, 1750.0, 120.0),
    }
}

fn orbit(turn: Turn) -> Leg {
    Leg::Orbit {
        center: point(-300.0, 200.0, 120.0),
        radius: meters(100.0),
        direction: turn,
        turns: None,
    }
}

/// What is a quarter turn to the right of `direction`, seen from above.
fn right_of(direction: Vector2<f64>) -> Vector2<f64> {
    Vector2::new(-direction.y, direction.x)
}

/// A point of the leg, seen from above: the start of a line, or the northernmost point of an orbit.
fn start_of(leg: &Leg) -> Vector2<f64> {
    match leg {
        Leg::Line { from, .. } => ground(from),
        Leg::Orbit { center, radius, .. } => ground(center) + Vector2::new(radius.get::<length::meter>(), 0.0),
    }
}

/// The direction in which the leg goes where it is closest to `place`, as a unit vector.
fn direction_of(leg: &Leg, place: Vector2<f64>) -> Vector2<f64> {
    match leg {
        Leg::Line { from, to } => (ground(to) - ground(from)).normalize(),
        Leg::Orbit { center, direction, .. } => {
            let clockwise = right_of((place - ground(center)).normalize());
            if *direction == Turn::Right {
                clockwise
            } else {
                -clockwise
            }
        }
    }
}

/// How far `place` is to the right of the leg, in metres.
fn metres_right_of(leg: &Leg, place: Vector2<f64>) -> f64 {
    match leg {
        Leg::Line { from, .. } => right_of(direction_of(leg, place)).dot(&(place - ground(from))),
        Leg::Orbit {
            center,
            radius,
            direction,
            ..
        } => {
            let inside = radius.get::<length::meter>() - (place - ground(center)).norm();
            if *direction == Turn::Right { inside } else { -inside }
        }
    }
}

/// A follower on a leg, as a function from a state to a setpoint. It must be called once per [`STEP`].
type Follow = Box<dyn FnMut(&FlightState) -> PathSetpoint>;

fn follow(law: impl CourseLaw + 'static, leg: Leg, speed: f64) -> Follow {
    let max_course_rate = AngularVelocity::new::<angular_velocity::radian_per_second>(MAX_TURN_RATE);
    let mut follower = PathFollower::new(law);
    follower.start(leg, meters_per_second(speed), max_course_rate).unwrap();
    Box::new(move |now| follower.update(now, Time::new::<time::second>(STEP)).unwrap())
}

/// A follower on `leg` with each of the four laws, after the name of the law.
///
/// The lengths grow with the speed, so that every speed takes the same time to come onto the leg.
fn each_law(leg: Leg, speed: f64) -> [(&'static str, Follow); 4] {
    let ahead = 1.25 * speed;
    [
        ("LineOfSight", follow(LineOfSight::new(ahead).unwrap(), leg, speed)),
        (
            "IntegralLineOfSight",
            follow(IntegralLineOfSight::new(ahead, 0.15 * speed).unwrap(), leg, speed),
        ),
        (
            "VectorField",
            follow(VectorField::new(FRAC_PI_3, 1.0 / ahead).unwrap(), leg, speed),
        ),
        // Further ahead than any point starts off its leg, as `orientate` advises.
        (
            "PurePursuit",
            follow(PurePursuit::new(3.0 * speed).unwrap(), leg, speed),
        ),
    ]
}

/// The state of something at `place`, `height` above the ellipsoid and the plane, that moves level.
fn flight_state(place: Vector2<f64>, height: f64, velocity: Vector2<f64>) -> FlightState {
    FlightState {
        time: Micros(0),
        position: Vec3::north_east_down::<length::meter>(place.x, place.y, -height),
        velocity: Vec3::north_east_down::<velocity::meter_per_second>(velocity.x, velocity.y, 0.0),
        attitude: Rot::level_north(),
        rate: Vec3::zeros(),
        height: meters(height),
        dynamic_pressure: None,
    }
}

fn unit(direction: f64) -> Vector2<f64> {
    Vector2::new(direction.cos(), direction.sin())
}

/// The point that moves as it is told, in metres, seconds and radians. The first lines of this file say how.
#[derive(Clone, Copy)]
struct Flyer {
    place: Vector2<f64>,
    height: f64,
    heading: f64,
    wind: Vector2<f64>,
}

impl Flyer {
    fn velocity(&self) -> Vector2<f64> {
        unit(self.heading) * AIRSPEED + self.wind
    }

    fn state(&self) -> FlightState {
        flight_state(self.place, self.height, self.velocity())
    }

    fn fly(&mut self, setpoint: &PathSetpoint) {
        let velocity = self.velocity();
        let course = velocity.y.atan2(velocity.x);
        let course_left = wrap_angle(setpoint.course.get::<angle::radian>() - course);
        let course_rate = setpoint.course_rate.get::<angular_velocity::radian_per_second>() + course_left / 0.5;
        let heading_rate = course_rate * velocity.norm() / (AIRSPEED * (course - self.heading).cos());
        let turn = heading_rate.clamp(-MAX_TURN_RATE, MAX_TURN_RATE) * STEP;
        // The heading halfway through the turn keeps a steady turn on its circle.
        self.heading += turn / 2.0;
        self.place += self.velocity() * STEP;
        self.heading += turn / 2.0;
        let height_left = (setpoint.closest.height.get::<length::meter>() - self.height) / 1.0;
        self.height += (setpoint.climb_rate.get::<velocity::meter_per_second>() + height_left) * STEP;
    }
}

/// The times of the setpoints in `seconds`, from zero.
fn times(seconds: f64) -> impl Iterator<Item = f64> {
    (0..)
        .map(|step| f64::from(step) * STEP)
        .take_while(move |now| *now < seconds)
}

/// Flies `flyer` for `seconds` and calls `check` before each step, with the time, the state and the setpoint.
fn fly(mut flyer: Flyer, follow: &mut Follow, seconds: f64, mut check: impl FnMut(f64, &Flyer, &PathSetpoint)) {
    for now in times(seconds) {
        let setpoint = follow(&flyer.state());
        check(now, &flyer, &setpoint);
        flyer.fly(&setpoint);
    }
}

/// A point that is `right` metres to the right of the start of `leg` and flies `turned` to its right.
fn flyer(leg: &Leg, right: f64, turned: f64, wind: Vector2<f64>) -> Flyer {
    let start = start_of(leg);
    let along = direction_of(leg, start);
    Flyer {
        place: start + right_of(along) * right,
        height: 120.0,
        heading: along.y.atan2(along.x) + turned,
        wind,
    }
}

/// Every law must bring a point onto `leg` from 50 m off on either side, whether it flies along the leg first,
/// towards it, away from it or almost against it, and then go along it in its direction.
fn check_arrivals(leg: Leg) {
    let starts = [50.0, -50.0].map(|right| [0.0, 90.0, 179.0, -90.0].map(|turned| (right, turned)));
    for (right, turned) in starts.into_iter().flatten() {
        for (law, mut follow) in each_law(leg, AIRSPEED) {
            let start = flyer(&leg, right, f64::to_radians(turned), Vector2::zeros());
            fly(start, &mut follow, ARRIVAL + 20.0, |now, flyer, setpoint| {
                let off = metres_right_of(&leg, flyer.place);
                let cross_track = setpoint.cross_track.get::<length::meter>();
                assert!((cross_track - off).abs() < 1e-9, "{law}: {cross_track} m, but {off} m");
                if now < ARRIVAL {
                    return;
                }
                let along = unit(flyer.heading).dot(&direction_of(&leg, flyer.place));
                assert!(
                    off.abs() < 1.0 && along > 0.99,
                    "{law}, from {right} m and {turned} degrees: {off:.2} m off after {now:.0} s, {along:.2} along"
                );
            });
        }
    }
}

#[test]
fn each_law_comes_onto_a_line() {
    check_arrivals(line());
}

#[test]
fn each_law_comes_onto_an_orbit_to_the_right() {
    check_arrivals(orbit(Turn::Right));
}

#[test]
fn each_law_comes_onto_an_orbit_to_the_left() {
    check_arrivals(orbit(Turn::Left));
}

/// The mean distance from the leg must be under 1 m in a wind of a quarter of the airspeed, from any side.
///
/// It is the mean over a minute, in which the point goes round an orbit about twice.
fn check_wind(leg: Leg) {
    for wind in [0.0, 90.0, 180.0, 270.0].map(|toward| unit(f64::to_radians(toward)) * (AIRSPEED / 4.0)) {
        for (law, mut follow) in each_law(leg, AIRSPEED) {
            let start = flyer(&leg, 50.0, 0.0, wind);
            let (mut sum, mut count) = (0.0, 0.0);
            fly(start, &mut follow, ARRIVAL + 60.0, |now, flyer, _| {
                if now >= ARRIVAL {
                    sum += metres_right_of(&leg, flyer.place).abs();
                    count += 1.0;
                }
            });
            let mean = sum / count;
            assert!(mean < 1.0, "{law}, wind toward {wind:?}: {mean:.2} m off");
        }
    }
}

#[test]
fn each_law_stays_on_a_line_in_wind() {
    check_wind(line());
}

#[test]
fn each_law_stays_on_an_orbit_in_wind() {
    check_wind(orbit(Turn::Right));
    check_wind(orbit(Turn::Left));
}

/// A wind that sets in at once must not carry a point further off its line than the way back takes.
///
/// It turns the course by 14 degrees and pushes the point sideways at 5 m/s. `PurePursuit` comes back the most
/// slowly: with its lookahead of 60 m at 20 m/s, it is an oscillator with a natural frequency of
/// sqrt(2) * 20 / 60 = 0.47 rad/s and a damping ratio of 0.71. After such a push, that gets
/// 5 / 0.47 * exp(-pi / 4) = 4.8 m off.
#[test]
fn each_law_steers_against_a_gust() {
    let leg = line();
    for (law, mut follow) in each_law(leg, AIRSPEED) {
        let mut in_gust = flyer(&leg, 0.0, 0.0, Vector2::zeros());
        // The first setpoint is from before the gust.
        let setpoint = follow(&in_gust.state());
        in_gust.fly(&setpoint);
        in_gust.wind = right_of(direction_of(&leg, in_gust.place)) * (AIRSPEED / 4.0);
        fly(in_gust, &mut follow, ARRIVAL, |now, flyer, _| {
            let off = metres_right_of(&leg, flyer.place);
            assert!(off.abs() < 4.8, "{law}: {off:.1} m off after {now:.1} s");
        });
    }
}

/// Along a line that climbs by 1 in 10, on which the point starts 100 m before the start and flies past the end.
///
/// The point must keep to the height of the line, which has a corner at each end. There, the point's climb rate
/// changes within a step, so it is at most `STEP` times 2 m/s off, or 0.04 m.
#[test]
fn the_height_follows_the_slope_and_no_further() {
    let leg = Leg::Line {
        from: point(0.0, 0.0, 120.0),
        to: point(0.0, 1000.0, 220.0),
    };
    for (law, mut follow) in each_law(leg, AIRSPEED) {
        let mut start = flyer(&leg, 0.0, 0.0, Vector2::zeros());
        start.place.y = -100.0;
        fly(start, &mut follow, 65.0, |_, flyer, setpoint| {
            let east = flyer.place.y;
            let (height, climb_rate) = match east {
                ..0.0 => (120.0, 0.0),
                0.0..1000.0 => (120.0 + east / 10.0, AIRSPEED / 10.0),
                _ => (220.0, 0.0),
            };
            let case = format!("{law}, {east:.1} m along");
            let asked = setpoint.closest.height.get::<length::meter>();
            assert!((asked - height).abs() < 1e-9, "{case}: {asked} m high");
            let asked = setpoint.climb_rate.get::<velocity::meter_per_second>();
            assert!((asked - climb_rate).abs() < 1e-12, "{case}: {asked} m/s up");
            assert!((flyer.height - height).abs() < 0.05, "{case}: {} m high", flyer.height);
            let remaining = setpoint.remaining.unwrap().get::<length::meter>();
            assert!(
                (remaining - (1000.0 - east)).abs() < 1e-9,
                "{case}: {remaining} m to go"
            );
        });
    }
}

/// On a line that climbs by 50 m over 1 km, and 3 m to the left of a level orbit to the right.
#[test]
fn a_leg_says_how_far_a_true_position_is_from_it() {
    let climb = Leg::Line {
        from: point(0.0, 0.0, 100.0),
        to: point(1000.0, 0.0, 150.0),
    };
    let on_plane = |north, east| Vec3::north_east_down::<length::meter>(north, east, 0.0);
    let halfway = climb.distance(&on_plane(500.0, 2.0), meters(126.0)).unwrap();
    assert_eq!((halfway.cross_track, halfway.above), (meters(2.0), meters(1.0)));
    // Past its end, the line goes on level.
    let past = climb.distance(&on_plane(1200.0, -4.0), meters(149.0)).unwrap();
    assert_eq!((past.cross_track, past.above), (meters(-4.0), meters(-1.0)));

    let round = orbit(Turn::Right)
        .distance(&on_plane(-197.0, 200.0), meters(118.0))
        .unwrap();
    assert!((round.cross_track - meters(-3.0)).abs() < meters(1e-12));
    assert_eq!(round.above, meters(-2.0));

    assert!(climb.distance(&on_plane(f64::NAN, 0.0), meters(0.0)).is_err());
    assert!(climb.distance(&on_plane(0.0, 0.0), meters(f64::INFINITY)).is_err());
}

/// Standing still, a vehicle has no course. It is told to go back to its leg, and not to turn. The same holds if
/// noise or a gust moves it slowly the other way.
///
/// Only the integral of `IntegralLineOfSight` turns the course even then, by at most 0.15 * 0.5 / 1.25 = 0.06 rad/s
/// with these gains.
#[test]
fn each_law_starts_from_a_standstill() {
    for leg in [line(), orbit(Turn::Right), orbit(Turn::Left)] {
        for (right, drift) in [(10.0, 0.0), (10.0, 0.4), (-10.0, 0.0), (-10.0, 0.4)] {
            let place = flyer(&leg, right, 0.0, Vector2::zeros()).place;
            let away = right_of(direction_of(&leg, place)) * f64::signum(right);
            for (law, mut follow) in each_law(leg, 5.0) {
                let setpoint = follow(&flight_state(place, 120.0, away * drift));
                let case = format!("{law}, {right} m off, {drift} m/s away");
                // A metre along the course it is closer.
                let course = setpoint.course.get::<angle::radian>();
                let closer = right.abs() - metres_right_of(&leg, place + unit(course)).abs();
                assert!(closer > 0.5, "{case}: {closer} m closer");
                let course_rate = setpoint.course_rate.get::<angular_velocity::radian_per_second>();
                assert!(course_rate.abs() <= 0.06, "{case}: {course_rate} rad/s");
            }
        }
    }
}

/// Every point of an orbit is equally close to its centre, and a vehicle that stands still there has no course.
#[test]
fn each_law_says_something_finite_in_the_centre_of_an_orbit() {
    for (law, mut follow) in each_law(orbit(Turn::Left), 5.0) {
        let setpoint = follow(&flight_state(Vector2::new(-300.0, 200.0), 120.0, Vector2::zeros()));
        assert!(
            setpoint.course.is_finite() && setpoint.course_rate.is_finite(),
            "{law}: {setpoint:?}"
        );
        assert_eq!(setpoint.cross_track.abs(), meters(100.0), "{law}");
        assert_eq!(setpoint.remaining, None, "{law}");
    }
}

/// Whatever the law does, and wherever the vehicle is and goes.
#[test]
fn the_course_of_the_leg_is_its_direction_at_the_closest_point() {
    for leg in [line(), orbit(Turn::Right), orbit(Turn::Left)] {
        for place in [Vector2::new(30.0, 40.0), Vector2::new(-70.0, 10.0)].map(|place| start_of(&leg) + place) {
            for (law, mut follow) in each_law(leg, 5.0) {
                let setpoint = follow(&flight_state(place, 120.0, Vector2::new(-3.0, 4.0)));
                let found = unit(setpoint.leg_course.get::<angle::radian>());
                let expected = direction_of(&leg, place);
                assert!((found - expected).norm() < 1e-12, "{law}: {found} and not {expected}");
            }
        }
    }
}

/// Halfway along a line to the east that climbs from 120 m to 220 m, 10 m to the right of it and 10 m below it. It
/// moves at 5 m/s, 4 to the east and 3 to the south.
///
/// The law aims 10 m ahead, so it wants a course of 45 degrees to the left of east. The offset grows by 3 m/s, so
/// the course turns at -10 * 3 / (10^2 + 10^2) = -0.15 rad/s.
///
/// The plane is 8 m above the ellipsoid's 0 m there, as it is some 10 km from its origin.
fn setpoint_beside_a_line() -> (PathSetpoint, FlightState) {
    let leg = Leg::Line {
        from: point(0.0, 0.0, 120.0),
        to: point(0.0, 1000.0, 220.0),
    };
    let mut now = flight_state(Vector2::new(-10.0, 500.0), 160.0, Vector2::new(-3.0, 4.0));
    now.position = Vec3::north_east_down::<length::meter>(-10.0, 500.0, -152.0);
    (follow(LineOfSight::new(10.0).unwrap(), leg, 5.0)(&now), now)
}

#[test]
fn a_multirotor_makes_its_command_from_a_setpoint() {
    let (setpoint, now) = setpoint_beside_a_line();
    let command = TrajectoryPoint::from_path(&setpoint, &now);
    let near = |found: &Vector3<f64>, expected: [f64; 3]| (found - Vector3::from(expected)).amax() < 1e-12;
    // On the line, and ten metres up from where it is.
    let position = command.position.si();
    assert!(near(position, [0.0, 500.0, -162.0]), "{position:?}");
    // East at 5 m/s, along the line and not along the course to the north-east, and up by 1 in 10.
    let velocity = command.velocity.si();
    assert!(near(velocity, [0.0, 5.0, -0.5]), "{velocity:?}");
    // To the left of the course: 5 m/s * 0.15 rad/s.
    let part = 0.5_f64.sqrt();
    let acceleration = command.acceleration.si();
    assert!(near(acceleration, [0.75 * part, -0.75 * part, 0.0]), "{acceleration:?}");
    assert_eq!(command.heading, setpoint.course);
}

#[test]
fn a_fixed_wing_makes_its_command_from_a_setpoint() {
    let (setpoint, now) = setpoint_beside_a_line();
    let command = CourseSpeedHeight::from_path(&setpoint, &now);
    assert!(
        (command.course.get::<angle::degree>() - 45.0).abs() < 1e-12,
        "{command:?}"
    );
    let course_rate = command.course_rate.get::<angular_velocity::radian_per_second>();
    assert!((course_rate + 0.15).abs() < 1e-15, "{command:?}");
    // The speed of the leg, whatever the vehicle has over the ground.
    assert_eq!(command.airspeed, meters_per_second(5.0));
    assert_eq!(command.height, meters(170.0));
}

/// The leg climbs by 1 in 10 for each metre that the aircraft gets ahead. With the wind from behind that is more than
/// its airspeed, and across the leg or back it is none or less than none.
#[test]
fn a_fixed_wing_climbs_as_fast_as_it_gets_ahead_on_its_leg() {
    let (setpoint, mut now) = setpoint_beside_a_line();
    for (north, east, climb_rate) in [(-3.0, 4.0, 0.4), (0.0, 7.0, 0.7), (6.0, 0.0, 0.0), (0.0, -5.0, -0.5)] {
        now.velocity = Vec3::north_east_down::<velocity::meter_per_second>(north, east, 0.0);
        let command = CourseSpeedHeight::from_path(&setpoint, &now);
        let found = command.climb_rate.get::<velocity::meter_per_second>();
        assert!(
            (found - climb_rate).abs() < 1e-12,
            "{north} m/s north, {east} m/s east: {found} m/s"
        );
    }
}

/// A mass that accelerates as its command says, and by the errors of velocity and position times 2/s and 1/s^2, up
/// to 5 m/s^2. Something may push it across its leg all the time: 0.61 m/s^2 is what 5 m/s of wind do to PX4's
/// x500 through the drag of its rotors. It has four of them, each with 8.06e-5 N per rad/s and m/s, which turn at
/// 757 rad/s in a hover, and a mass of 2 kg: 4 * 8.06e-5 * 757 * 5 / 2 = 0.61.
///
/// It starts 10 m off its leg and drifts away from it at 0.4 m/s. It must go straight back: in the 0.1 s that it
/// takes to turn round, it gets no metre further away.
///
/// Then the error of the position alone holds it against the push, at 0.61 m/s^2 / 1/s^2 = 0.61 m off. A law can
/// only pull in the same direction, so that is the most.
///
/// `IntegralLineOfSight` adds up to 0.1 m. On the way, its integral moves its aim by less than 2 m. The mass ends
/// up at 0.62 of that, where the pulls of position and course are equal, so the integral fades at 0.62 of its
/// usual rate, with a time constant of 14 s: 2 m * 0.62 * exp(-35 / 14) = 0.1 m.
#[test]
fn each_law_takes_a_multirotor_from_a_standstill_onto_its_leg() {
    for (leg, push) in [line(), orbit(Turn::Right), orbit(Turn::Left)]
        .into_iter()
        .flat_map(|leg| [0.0, 0.61, -0.61].map(|push| (leg, push)))
    {
        for (law, mut follow) in each_law(leg, 5.0) {
            let mut place = flyer(&leg, 10.0, 0.0, Vector2::zeros()).place;
            let mut velocity = right_of(direction_of(&leg, place)) * 0.4;
            for now in times(ARRIVAL + 20.0) {
                let state = flight_state(place, 120.0, velocity);
                let command = TrajectoryPoint::from_path(&follow(&state), &state);
                let pull = (command.position - state.position).si() + (command.velocity - state.velocity).si() * 2.0;
                let acceleration = (command.acceleration.si() + pull).xy().cap_magnitude(5.0);
                velocity += (acceleration + right_of(direction_of(&leg, place)) * push) * STEP;
                place += velocity * STEP;
                let off = metres_right_of(&leg, place).abs();
                let limit = if now < ARRIVAL { 11.0 } else { push.abs() + 0.1 };
                assert!(
                    off < limit,
                    "{law}, pushed by {push} m/s^2: {off:.2} m off after {now:.1} s"
                );
            }
            let along = velocity.dot(&direction_of(&leg, place));
            assert!((along - 5.0).abs() < 0.1, "{law}: {along:.2} m/s along the leg");
        }
    }
}
