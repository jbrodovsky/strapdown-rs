//! A flight of the [`QuadPlane`]: up on its rotors, away on its wing, back to a hover and down again.
//!
//! The controller knows the true state. It is as simple as one can be that flies both ways, and there to show the vehicle, not
//! to be flown.

use std::f64::consts::TAU;

use strapdown::nalgebra::{SVector, Vector3};
use strapdown::uom::si::f64::{Angle, Force, MassDensity};
use strapdown::uom::si::{angle, force, length};
use strapdown::{Ecef, Geodetic, LatitudeLongitude, Micros, NavError, Position, TangentPlane, Vec3};
use strapdown_physics::{
    Airframe, Earth, Environment, FixedWingActuators, FlightDynamics, Ground, QuadPlane, QuadPlaneActuators, Wind,
};

use crate::ExampleResult;
use crate::setup::place;

/// The step of the simulation. The controller runs at each.
const STEP: Micros = Micros(1_000);
/// In m, above the ground.
const HEIGHT: f64 = 40.0;
/// Of the flight on the wing, in m/s.
const CRUISE: f64 = 25.0;
/// Below the first, in m/s, the rotors do all the work, and above the second the wing does.
const CHANGE: [f64; 2] = [12.0, 21.0];
/// When it leaves the hover, turns back into one, and descends, in s.
const TIMES: [f64; 3] = [20.0, 60.0, 90.0];

/// What the aircraft did at one time.
#[derive(Clone, Copy, Debug)]
pub struct Moment {
    /// Since the start, in s.
    pub seconds: f64,
    /// Above the start, in m.
    pub height: f64,
    /// Through the air, forward, in m/s.
    pub airspeed: f64,
    /// The nose above the horizon, in degrees.
    pub pitch: f64,
    /// How much of the weight the four rotors carry.
    pub on_rotors: f64,
    /// By how much the force on it changed since the last step of 1 ms, in g.
    pub jump: f64,
    /// Whether it touches the ground.
    pub is_on_ground: bool,
}

/// Above the ellipsoid, in m.
fn height(position: &Vec3<Ecef, Position>) -> Result<f64, NavError> {
    Ok(Geodetic::from_ecef(position)?.height().get::<length::meter>())
}

/// What holds it up.
#[derive(Debug, Default)]
struct Controller {
    /// The integral of the error of the climb rate, in m/s^2.
    lift: f64,
    /// That of the speed on the wing, as a throttle.
    throttle: f64,
    /// And that of the height on the wing, as a pitch in rad.
    pitch: f64,
    /// The torque that holds the nose on the wing, in N m.
    trim: f64,
}

/// How it moves, along north, east and down, in SI units.
struct State {
    position: Vector3<f64>,
    velocity: Vector3<f64>,
    /// Roll, pitch and heading, in rad.
    attitude: [f64; 3],
    rate: Vector3<f64>,
    density: MassDensity,
}

fn between(low: f64, high: f64, number: f64) -> f64 {
    ((number - low) / (high - low)).clamp(0.0, 1.0)
}

impl Controller {
    /// What to do at this time to follow the flight.
    fn step(&mut self, seconds: f64, state: &State, aircraft: &QuadPlane, weight: f64) -> QuadPlaneActuators {
        let [leaves, returns, descends] = TIMES;
        let is_away = (leaves..returns).contains(&seconds);
        let speed = state.velocity.x;
        // How much the wing does, as far as it is wanted to.
        let on_wing = if is_away {
            between(CHANGE[0], CHANGE[1], speed)
        } else {
            0.0
        };
        let dt = STEP.as_seconds();
        let height = -state.position.z;
        let climb = -state.velocity.z;
        let wanted_height = if seconds < descends { HEIGHT } else { -10.0 };
        let is_low = height < 3.0;
        let slowest = if seconds < descends || !is_low { -2.0 } else { -0.5 };
        let wanted_climb = (0.5 * (wanted_height - height)).clamp(slowest, 3.0);

        // On the rotors: up with their thrust, and forward by leaning.
        let too_slow = wanted_climb - climb;
        if on_wing < 1.0 {
            self.lift = (self.lift + 1.0 * too_slow * dt).clamp(-9.8, 5.0);
        }
        let lift = (9.8 + 2.0 * too_slow + self.lift).max(0.0) / 9.8 * weight * (1.0 - on_wing);
        let lean = (0.15 * speed.clamp(-2.0, 2.0)).clamp(-0.2, 0.2);
        // On the wing: the speed with the throttle, and the height with the pitch.
        let too_low = (0.3 * (HEIGHT - height)).clamp(-2.0, 2.0) - climb;
        let throttle = if is_away {
            self.throttle = (self.throttle + on_wing * 0.02 * (CRUISE - speed) * dt).clamp(-0.3, 0.3);
            (0.8 + 0.1 * (CRUISE - speed) + self.throttle).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.pitch = (self.pitch + on_wing * 0.02 * too_low * dt).clamp(-0.1, 0.1);
        let level = 0.07 + self.pitch + 0.04 * too_low;
        // While it is fast, the wing keeps its angle, and it slows down by its drag.
        let is_hovering = 1.0 - between(3.0, 8.0, speed);
        let pitch = if is_away {
            on_wing * level.clamp(-0.1, 0.18)
        } else {
            is_hovering * lean + (1.0 - is_hovering) * 0.05
        };
        let roll = (-0.1 * state.velocity.y - 0.02 * state.position.y).clamp(-0.2, 0.2);

        let torque = torque(state, [roll, pitch], aircraft);
        self.trim = (self.trim + 2.0 * on_wing * torque.y * dt).clamp(-10.0, 10.0);
        let trimmed = torque + Vector3::y() * self.trim;
        QuadPlaneActuators {
            rotors: rotors(lift, &(torque * (1.0 - on_wing)), state.density),
            wing: FixedWingActuators {
                throttle,
                ..surfaces(&(trimmed * on_wing), state)
            },
        }
    }
}

/// The torque that turns the nose to the north, and to this roll and pitch in rad.
fn torque(state: &State, [roll, pitch]: [f64; 2], aircraft: &QuadPlane) -> Vector3<f64> {
    let [has_roll, has_pitch, has_heading] = state.attitude;
    let off = Vector3::new(roll - has_roll, pitch - has_pitch, -has_heading);
    let faster = off.component_mul(&Vector3::new(2.0, 2.0, 0.8)) - state.rate;
    let inertia = aircraft
        .mass(&SVector::zeros())
        .map_or_else(|_| Vector3::zeros(), |mass| mass.inertia_kg_m2().diagonal());
    inertia.component_mul(&faster.component_mul(&Vector3::new(5.0, 5.0, 2.0)))
}

/// Shares a lift in N and a torque in N m among the rotors, by the table of the multirotor.
fn rotors(lift: f64, torque: &Vector3<f64>, density: MassDensity) -> [f64; 4] {
    // The arms, and the torque of a rotor for each newton, which is 0.0284 m.
    let [roll, pitch, yaw] = [
        torque.x / 0.6,
        torque.y / 0.75,
        (torque.z / 0.0284).clamp(-0.4 * lift, 0.4 * lift),
    ];
    [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, -1.0, -1.0]].map(|[left, up, right]| {
        let thrust = (lift + left * roll + up * pitch + right * yaw) / 4.0;
        if thrust <= 0.0 {
            return 0.0;
        }
        QuadPlane::rotor_throttle(Force::new::<force::newton>(thrust), density)
    })
}

/// The surfaces that turn it with this torque, in N m.
fn surfaces(torque: &Vector3<f64>, state: &State) -> FixedWingActuators {
    let speed = state.velocity.norm().max(CHANGE[0]);
    let on_wing = state.density.value * speed * speed / 2.0 * 0.55;
    // The Aerosonde's coefficients, with its chord and its span.
    let angle = |torque: f64, arm: f64| Angle::new::<angle::radian>((torque / (on_wing * arm)).clamp(-0.5, 0.5));
    FixedWingActuators {
        elevator: angle(torque.y, -0.99 * 0.19),
        aileron: angle(torque.x, 0.17 * 2.9),
        rudder: angle(torque.z, -0.069 * 2.9),
        throttle: 0.0,
    }
}

/// Flies for 135 s in calm air.
///
/// # Errors
///
/// None in practice: the numbers are good.
pub fn fly() -> ExampleResult<Vec<Moment>> {
    let start = place()?;
    let below = LatitudeLongitude {
        latitude: start.latitude(),
        longitude: start.longitude(),
    };
    // --8<-- [start:world]
    let field = Ground {
        height: start.height(),
        friction: 0.8,
    };
    let calm = Environment {
        earth: Earth::wgs84(),
        wind: Wind::Calm,
        magnetic_field: Vec3::zeros(),
    };
    let aircraft = QuadPlane::new()?;
    let off = QuadPlane::settled(&QuadPlaneActuators::default());
    let mut flight = FlightDynamics::on_ground(aircraft, calm, field, below, Angle::default(), off, Micros(0))?;
    // --8<-- [end:world]
    let plane = TangentPlane::new(start);
    let weight = aircraft.weight(&start.to_ecef()).get::<force::newton>();
    // The Earth bends away under the plane, so the height isn't from there.
    let stands_at = height(&flight.state().position)?;
    let mut controller = Controller::default();
    let mut moments = Vec::new();
    let mut last: Option<Vector3<f64>> = None;
    while flight.time() < Micros(135_000_000) {
        let body = *flight.state();
        let conditions = flight.conditions()?;
        let to_plane = plane.axes().inverse();
        let mut position = *plane.to_local(&body.position).si();
        position.z = stands_at - height(&body.position)?;
        let (roll, pitch, heading) = (to_plane * body.attitude).raw().euler_angles();
        let state = State {
            position,
            velocity: *(to_plane * body.velocity).si(),
            attitude: [roll, pitch, (heading + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0],
            rate: *body.rate.si(),
            density: conditions.air.air.density,
        };
        let seconds = flight.time().as_seconds();
        let has_landed = seconds > TIMES[2] && flight.is_on_ground();
        let command = if has_landed {
            QuadPlaneActuators::default()
        } else {
            controller.step(seconds, &state, &aircraft, weight)
        };
        let loads = aircraft.loads(flight.states(), &conditions);
        let force = loads.force.si() / weight;
        moments.push(Moment {
            seconds,
            height: -state.position.z,
            airspeed: conditions.air.velocity.si().x,
            pitch: pitch.to_degrees(),
            on_rotors: rotor_share(&aircraft, &flight, weight)?,
            jump: last.map_or(0.0, |last| (force - last).norm()),
            is_on_ground: flight.is_on_ground(),
        });
        last = Some(force);
        // --8<-- [start:step]
        flight.step(&command, STEP)?;
        // --8<-- [end:step]
    }
    Ok(moments)
}

/// The part of the weight that the rotors carry: what is missing without them.
fn rotor_share(aircraft: &QuadPlane, flight: &FlightDynamics<QuadPlane, 8>, weight: f64) -> ExampleResult<f64> {
    let conditions = flight.conditions()?;
    let mut without = *flight.states();
    without.fixed_rows_mut::<4>(0).fill(0.0);
    let lift = |states: &SVector<f64, 8>| -aircraft.loads(states, &conditions).force.si().z;
    Ok((lift(flight.states()) - lift(&without)) / weight)
}

#[cfg(test)]
mod tests {
    use super::{HEIGHT, TIMES, fly};

    #[test]
    fn it_changes_to_its_wing_and_back_without_a_jump() {
        let flight = fly().unwrap();
        let [leaves, returns, _] = TIMES;
        let part = |from: f64, to: f64| flight.iter().filter(move |now| (from..to).contains(&now.seconds));
        // A hover, then the wing alone, then a hover again.
        assert!(part(leaves - 1.0, leaves).all(|now| now.on_rotors > 0.95 && now.airspeed.abs() < 0.5));
        assert!(part(returns - 10.0, returns).all(|now| now.on_rotors < 0.01 && now.airspeed > 23.0));
        assert!(part(85.0, 90.0).all(|now| now.on_rotors > 0.95 && now.airspeed.abs() < 0.5));
        // It stays near its height all the way.
        assert!(part(leaves, 90.0).all(|now| (HEIGHT - 3.2..HEIGHT + 2.3).contains(&now.height)));
        // And no step changes the force by more than 0.006 of the weight.
        assert!(part(1.0, 90.0).all(|now| now.jump < 0.006));
        let end = flight.last().unwrap();
        assert!(
            end.is_on_ground && end.pitch.abs() < 5.0 && end.height.abs() < 0.05,
            "{end:?}"
        );
    }
}
