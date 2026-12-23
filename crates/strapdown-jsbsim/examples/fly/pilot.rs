//! A pilot for the trainer who knows the true state: a few proportional rules, to have something that
//! flies. An autopilot for real use is made of parts from `regulate` and `orientate`.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use strapdown::{Body, Geodetic, Micros, NavError, NavState15, Ned, Rot, Vec3};
use strapdown_jsbsim::{Controls, Start};

/// The airspeed that the pilot holds, in m/s. There is no wind.
pub(crate) const CRUISE_SPEED: f64 = 18.0;
/// The height above the ellipsoid at the start, in metres.
pub(crate) const START_HEIGHT: f64 = 300.0;
/// How long the flight takes.
pub(crate) const DURATION: Micros = Micros(60_000_000);

/// What the aircraft is doing, in the terms that a pilot uses.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Situation {
    /// In metres above the ellipsoid.
    pub(crate) height: f64,
    /// In m/s.
    pub(crate) speed: f64,
    /// In radians, to the right.
    pub(crate) roll: f64,
    /// In radians, up.
    pub(crate) pitch: f64,
    /// In radians, east of north.
    pub(crate) heading: f64,
}

impl Situation {
    /// The situation that `state` describes.
    pub(crate) fn new(state: &NavState15<f64>) -> Result<Self, NavError> {
        let place = Geodetic::from_ecef(&state.position)?;
        let attitude: Rot<Body, Ned> = place.ned_to_ecef().inverse() * state.attitude;
        let (roll, pitch, heading) = attitude.raw().euler_angles();
        Ok(Self {
            height: place.height,
            speed: state.velocity.norm(),
            roll,
            pitch,
            heading,
        })
    }
}

/// Level flight to the north at cruise speed.
pub(crate) fn start() -> Start {
    Start {
        position: Geodetic::from_degrees(45.0, 10.0, START_HEIGHT),
        attitude: Rot::identity(),
        velocity: Vec3::new(CRUISE_SPEED, 0.0, 0.0),
    }
}

/// The height and heading to fly at `time`: north, then a turn to the east, then a climb of 20 m.
pub(crate) const fn plan(time: Micros) -> (f64, f64) {
    match time.0 {
        0..10_000_000 => (START_HEIGHT, 0.0),
        10_000_000..30_000_000 => (START_HEIGHT, FRAC_PI_2),
        _ => (START_HEIGHT + 20.0, FRAC_PI_2),
    }
}

/// The controls that bring `now` closer to `height` and `heading`. `rate` is the angular rate in rad/s.
pub(crate) fn steer(now: &Situation, rate: Vec3<Body>, (height, heading): (f64, f64)) -> Controls {
    let climb_rate = (0.4 * (height - now.height)).clamp(-2.0, 2.0);
    let pitch = climb_rate / CRUISE_SPEED + 0.02;
    let turn = (heading - now.heading + PI).rem_euclid(TAU) - PI;
    let roll = turn.clamp(-0.5, 0.5);
    let surface = |value: f64| value.clamp(-1.0, 1.0);
    Controls {
        aileron: surface(1.5 * (roll - now.roll) - 0.1 * rate.raw().x),
        elevator: surface(-3.0 * (pitch - now.pitch) + 0.2 * rate.raw().y),
        rudder: 0.0,
        throttle: (0.45 + 0.15 * climb_rate + 0.2 * (CRUISE_SPEED - now.speed)).clamp(0.0, 1.0),
    }
}
