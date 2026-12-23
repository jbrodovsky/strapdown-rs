//! A vehicle of one's own: the airship that the docs of [`Vehicle`](strapdown_autopilot::Vehicle) have as their
//! example. The docs and this test share its file, so what people copy from there has flown.
//!
//! It floats level, which no airframe of `strapdown-physics` can. So it has a small simulation of its own here, and the
//! autopilot gets the true state.

use std::cell::Cell;
use std::rc::Rc;

use strapdown::nalgebra::{Matrix3, Vector2};
use strapdown::uom::si::f64::{Angle, Force};
use strapdown::uom::si::{angle, angular_velocity, force, length, torque, velocity};
use strapdown::{
    ImuIncrement, Micros, NavSolution, RollPitchHeading, Rot, SensorEvent, SensorSample, Vec3, earth_rate,
};
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::{
    Autopilot, AutopilotConfig, CourseLaw, Leg, PathFollower, PathLaws, Turn, aerosonde, torque_limits,
};
use strapdown_physics::BodyState;

use crate::airship::{Airship, Propellers};
use crate::flight::{SAMPLE, assert_healthy, cross_track, point, rms};
use crate::own_estimators::{Truth, solution_of};
use crate::sensing::{meters, meters_per_second, plane};

/// Through the air, in m/s.
const SPEED: f64 = 5.0;
/// The one of the aircraft, in metres.
const CROSS_TRACK_LIMIT: f64 = 3.0;

/// In kg, with the air that it pushes along.
const MASS: f64 = 100.0;
/// About the vertical axis, in kg m^2.
const INERTIA: f64 = 100.0;
/// In N for each m/s of air from ahead, and from the side.
const DRAG: [f64; 2] = [10.0, 100.0];
/// The one with which it flies at [`SPEED`], in N.
const CRUISE_THRUST: f64 = DRAG[0] * SPEED;
/// From the middle to each propeller, in metres.
const ARM: f64 = 2.0;

/// The airship in the air, seen from above. All vectors are to the north and to the east, in SI units.
struct World {
    time: Micros,
    position: Vector2<f64>,
    velocity: Vector2<f64>,
    heading: f64,
    heading_rate: f64,
    wind: Vector2<f64>,
}

impl World {
    /// Lets the propellers push until the next sample of the IMU.
    fn advance(&mut self, propellers: &Propellers) {
        let [left, right] = [propellers.left, propellers.right].map(|push| push.get::<force::newton>());
        let elapsed = SAMPLE.as_seconds();
        let ahead = Vector2::new(self.heading.cos(), self.heading.sin());
        let to_the_right = Vector2::new(-ahead.y, ahead.x);
        let through_the_air = self.velocity - self.wind;
        let push = left + right - DRAG[0] * through_the_air.dot(&ahead);
        let side_push = -DRAG[1] * through_the_air.dot(&to_the_right);

        self.velocity += (ahead * push + to_the_right * side_push) * (elapsed / MASS);
        self.position += self.velocity * elapsed;
        self.heading_rate += (left - right) * ARM / INERTIA * elapsed;
        self.heading += self.heading_rate * elapsed;
        self.time = Micros(self.time.0.saturating_add(SAMPLE.0));
    }

    /// It floats 250 m above the ellipsoid.
    fn state(&self) -> BodyState {
        let (plane, down) = (plane(), -50.0);
        let attitude = Rot::from_roll_pitch_heading(RollPitchHeading {
            heading: Angle::new::<angle::radian>(self.heading),
            ..RollPitchHeading::default()
        });
        let attitude = plane.axes() * attitude;
        let position = Vec3::north_east_down::<length::meter>(self.position.x, self.position.y, down);
        let velocity = Vec3::north_east_down::<velocity::meter_per_second>(self.velocity.x, self.velocity.y, 0.0);
        let turning = Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, self.heading_rate);
        BodyState {
            position: plane.to_ecef(&position),
            velocity: plane.axes() * velocity,
            attitude,
            rate: turning + attitude.inverse() * earth_rate(),
        }
    }

    fn solution(&self) -> NavSolution {
        solution_of(self.time, &self.state())
    }

    /// What the IMU says of the last step. Nothing here uses its accelerometer.
    fn imu_sample(&self) -> SensorEvent {
        SensorEvent {
            measured_at: self.time,
            available_at: self.time,
            sample: SensorSample::Imu(ImuIncrement {
                angle: self.state().rate * SAMPLE.as_time(),
                velocity: Vec3::zeros(),
                interval: SAMPLE,
            }),
        }
    }
}

/// Flies a line to the north, from 5 m to its left, and at its end once round an orbit to the right.
fn check(name: &str, law: impl CourseLaw, wind: [f64; 2]) {
    let wind = Vector2::from(wind);
    let mut world = World {
        time: Micros(0),
        position: Vector2::new(0.0, -5.0),
        velocity: Vector2::new(SPEED, 0.0) + wind,
        heading: 0.0,
        heading_rate: 0.0,
        wind,
    };
    let truth = Rc::new(Cell::new(world.solution()));
    let gains = AttitudeGains {
        attitude: 225.0,
        rate: 270.0,
    };
    let limits = torque_limits(Vec3::forward_right_down::<torque::newton_meter>(100.0, 100.0, 100.0)).unwrap();
    let attitude_law = AttitudeController::new(gains, Matrix3::identity() * INERTIA, limits).unwrap();
    let vehicle = Airship {
        arm: meters(ARM),
        cruise_thrust: Force::new::<force::newton>(CRUISE_THRUST),
    };
    let config = AutopilotConfig {
        plane: plane(),
        start_actuators: Propellers {
            left: vehicle.cruise_thrust / 2.0,
            right: vehicle.cruise_thrust / 2.0,
        },
        samples_per_command: 5,
    };
    let estimator = Truth(Rc::clone(&truth));
    let mut autopilot = Autopilot::new(estimator, PathFollower::new(law), attitude_law, vehicle, config).unwrap();

    let line = Leg::Line {
        from: point(0.0, 0.0, 250.0),
        to: point(300.0, 0.0, 250.0),
    };
    let orbit = Leg::Orbit {
        center: point(300.0, 50.0, 250.0),
        radius: meters(50.0),
        direction: Turn::Right,
        turns: Some(1.0),
    };
    let mut actuators = config.start_actuators;
    for (leg_name, leg) in [("line", line), ("orbit", orbit)] {
        autopilot.follow(leg, meters_per_second(SPEED)).unwrap();
        let mut from_leg = Vec::new();
        let mut is_over = false;
        while !is_over {
            world.advance(&actuators);
            truth.set(world.solution());
            let output = autopilot.step(world.time, &[world.imu_sample()], &mut |_| {});
            assert_healthy(&output.status);
            actuators = output.actuators;
            from_leg.push(cross_track(&leg, &world.position.push(0.0)));
            let remaining = output.status.setpoint.and_then(|setpoint| setpoint.remaining);
            is_over = remaining.is_some_and(|way| way <= meters(0.0));
            assert!(
                from_leg.len() < 50_000,
                "{name}, {leg_name}, wind {wind:?}: it doesn't end within 200 s"
            );
        }
        let from_leg = rms(from_leg.into_iter());
        println!("{name}, {leg_name}, wind {wind:?}: {from_leg:.2} m from the leg");
        assert!(
            from_leg < CROSS_TRACK_LIMIT,
            "{name}, {leg_name}, wind {wind:?}: {from_leg} m"
        );
    }
}

/// The path laws of the Aerosonde aim as many seconds ahead as is right for the airship too.
fn check_all_laws(wind: [f64; 2]) {
    let PathLaws {
        line_of_sight,
        integral_line_of_sight,
        vector_field,
        pure_pursuit,
    } = aerosonde::path_laws(meters_per_second(SPEED)).unwrap();
    check("LineOfSight", line_of_sight, wind);
    check("IntegralLineOfSight", integral_line_of_sight, wind);
    check("VectorField", vector_field, wind);
    check("PurePursuit", pure_pursuit, wind);
}

#[test]
fn the_airship_of_the_docs_stays_on_its_legs() {
    check_all_laws([0.0, 0.0]);
}

/// The wind has a quarter of its airspeed, and comes from the side on the line.
#[test]
fn the_airship_of_the_docs_stays_on_its_legs_in_wind() {
    check_all_laws([0.0, 0.25 * SPEED]);
}
