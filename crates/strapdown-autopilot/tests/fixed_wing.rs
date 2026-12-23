//! The control of the fixed-wing, flying a simulated Aerosonde on its true state.
//!
//! The vehicle's outer loop runs at 50 Hz, and the attitude controller and the allocation at 250 Hz.

// Says that the helpers are test code too, so that Clippy lets them unwrap.
#![cfg(test)]

use core::f64::consts::PI;

use strapdown::nalgebra::{Vector2, Vector3};
use strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Pressure, Time, Velocity};
use strapdown::uom::si::{angle, angular_velocity, force, length, pressure, time, torque, velocity};
use strapdown::{
    Body, Geodetic, LatitudeLongitude, LinearVelocity, Ltp, Micros, RollPitchHeading, Rot, TangentPlane, TorqueVector,
    Vec3, earth_rate, standard_atmosphere,
};
use strapdown_autopilot::orientate::Guidance;
use strapdown_autopilot::orientate::vehicle::path::{
    CourseRateLimiter, CourseSetpoint, Line, Orbit, Path, PathState, PurePursuit, VectorField,
};
use strapdown_autopilot::orientate::vehicle::{Turn, VehicleState};
use strapdown_autopilot::regulate::OutputLimits;
use strapdown_autopilot::regulate::geometric::{AttitudeController, AttitudeGains};
use strapdown_autopilot::regulate::pid::{Gains, Pid};
use strapdown_autopilot::{
    AttitudeLaw, CourseSpeedHeight, FixedWing, FixedWingActuators, FixedWingProperties, FixedWingResponse, FlightState,
    LevelFlight, PidAttitude, TorqueThrust, Vehicle, torque_and_thrust, torque_limits,
};
use strapdown_physics as physics;
use strapdown_physics::{Aerosonde, AirRelative, Airframe, BodyState, Earth, Environment, FlightDynamics, Loads, Wind};

/// The time between two IMU samples. The attitude controller and the allocation run once in it, and the simulation
/// makes one step. With four steps, the paths and the turns come out the same to a millimetre.
const SAMPLE: Micros = Micros(4_000);
/// The time between two commands: five samples.
const COMMAND: Micros = Micros(20_000);
const COMMANDS_PER_SECOND: u32 = 50;

/// In m/s^2.
const GRAVITY: f64 = 9.806_65;
/// The airspeed of most flights, in m/s.
const CRUISE: f64 = 25.0;
/// The height at which each flight starts, in m.
const START: f64 = 100.0;
/// The airspeed that no flight may go below, in m/s: 1.1 times the stall speed.
const SLOWEST: f64 = 1.1 * 17.5;
/// Of the wing, in m.
const WINGSPAN: f64 = 2.8956;
/// A quarter of the airspeed, from the west and from the south, and none. In m/s to the north, east and down.
const WINDS: [[f64; 3]; 3] = [[0.0; 3], [0.0, 6.25, 0.0], [6.25, 0.0, 0.0]];
/// To the right and to the left. The torque of the propeller makes them different.
const SIDES: [f64; 2] = [1.0, -1.0];

// The aircraft and its control.

fn degrees(number: f64) -> Angle {
    Angle::new::<angle::degree>(number)
}

fn meters(number: f64) -> Length {
    Length::new::<length::meter>(number)
}

fn meters_per_second(number: f64) -> Velocity {
    Velocity::new::<velocity::meter_per_second>(number)
}

fn seconds(number: f64) -> Time {
    Time::new::<time::second>(number)
}

fn newtons(number: f64) -> Force {
    Force::new::<force::newton>(number)
}

fn newton_meters(roll: f64, pitch: f64, yaw: f64) -> Vec3<Body, TorqueVector> {
    Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, yaw)
}

/// The Aerosonde, from the trims and the coefficients of its airframe.
///
/// With 0.55 m^2 of wing, 1 rad of a surface with a coefficient of 1 has a force of 382.8 Pa * 0.55 m^2 = 210.5 N at
/// 25 m/s. The surfaces go to 0.5236 rad. The elevator acts on a chord of 0.18994 m, and the others on a span of
/// 2.8956 m:
///
/// ```text
/// elevator   210.5 * 0.5236 * 0.18994 * -0.99                 = -20.7 N m
/// ailerons   210.5 * 0.5236 * 2.8956 * 0.17, and * -0.011     =  54.3 and -3.5 N m
/// rudder     210.5 * 0.5236 * 2.8956 * -0.069, and * 0.0024   = -22.0 and 0.8 N m
/// ```
///
/// The steepest climb at 25 m/s is 13.8 degrees, so the thrust is 107.9 N * sin(13.8 degrees) / (1 - 0.7807^2) = 66 N.
fn properties() -> FixedWingProperties {
    FixedWingProperties {
        mass: Aerosonde::new().unwrap().mass().mass(),
        stall_speed: meters_per_second(17.5),
        cruise: LevelFlight {
            airspeed: meters_per_second(25.0),
            pitch: degrees(3.09),
            elevator: degrees(-7.76),
            throttle: 0.781,
        },
        fast: LevelFlight {
            airspeed: meters_per_second(30.0),
            pitch: degrees(1.38),
            elevator: degrees(-3.03),
            throttle: 0.928,
        },
        static_thrust: newtons(66.0),
        surface_limit: degrees(30.0),
        aileron_torque: newton_meters(54.3, 0.0, -3.5),
        elevator_torque: newton_meters(0.0, -20.7, 0.0),
        rudder_torque: newton_meters(0.8, 0.0, -22.0),
    }
}

fn vehicle(properties: &FixedWingProperties) -> FixedWing {
    let response = FixedWingResponse {
        course_time: seconds(2.0),
        height_time: seconds(4.0),
        airspeed_time: seconds(3.0),
        learning_time: seconds(6.0),
    };
    FixedWing::new(properties, &response).unwrap()
}

/// About what the surfaces can give at 25 m/s.
fn surface_torque() -> [OutputLimits<f64>; 3] {
    torque_limits(newton_meters(54.0, 20.0, 22.0)).unwrap()
}

/// These gains use the whole elevator for an error of 0.2 rad, or 11 degrees.
fn geometric() -> AttitudeController<f64> {
    let gains = AttitudeGains {
        attitude: 100.0,
        rate: 10.0,
    };
    let inertia = *Aerosonde::new().unwrap().mass().inertia_kg_m2();
    AttitudeController::new(gains, inertia, surface_torque()).unwrap()
}

/// The same gains, and an integral.
///
/// In a turn, the integral of the yaw axis builds up against the fin, which turns the nose into the air that comes from
/// the side. If it is weaker than the fin, it takes long to go back, and the aircraft slips sideways until then. The
/// fin has 0.073 * 210.5 N * 2.8956 m = 45 N m for each rad.
fn pid() -> PidAttitude {
    let limits = surface_torque();
    let axis = |integral: f64, limit| Pid::new(Gains::parallel(10.0, integral, 0.0).unwrap(), limit);
    let axes = [axis(10.0, limits[0]), axis(10.0, limits[1]), axis(45.0, limits[2])];
    PidAttitude::new(seconds(0.1), axes).unwrap()
}

/// What the airframe is told to do. It has a type of its own.
fn for_airframe(actuators: &FixedWingActuators) -> physics::FixedWingActuators {
    let FixedWingActuators {
        elevator,
        aileron,
        rudder,
        throttle,
    } = *actuators;
    physics::FixedWingActuators {
        elevator,
        aileron,
        rudder,
        throttle,
    }
}

// The flight.

/// The airspeed sensor.
#[derive(Clone, Copy)]
enum Pitot {
    Works,
    /// It reads this, whatever the airspeed.
    Stuck(f64),
    None,
}

/// An Aerosonde in the air, with all that it needs to fly.
struct Flight<L> {
    body: FlightDynamics<Aerosonde, 4>,
    plane: TangentPlane,
    vehicle: FixedWing,
    law: L,
    pitot: Pitot,
}

impl<L: AttitudeLaw> Flight<L> {
    /// Level flight to the north at 25 m/s through air that moves as `wind` says, in m/s to the north, east and down.
    fn new(law: L, wind: [f64; 3]) -> Self {
        Self::at_height(law, wind, START)
    }

    /// The same flight at another height, in m.
    fn at_height(law: L, wind: [f64; 3], height: f64) -> Self {
        let level = RollPitchHeading {
            pitch: degrees(3.086),
            ..RollPitchHeading::default()
        };
        let through_air = Vec3::north_east_down::<velocity::meter_per_second>(CRUISE, 0.0, 0.0);
        let trim = physics::FixedWingActuators {
            elevator: degrees(-7.759),
            aileron: degrees(0.361),
            rudder: degrees(-0.057),
            throttle: 0.7807,
        };
        Self::from_attitude(law, level, through_air, &trim, wind, height)
    }

    /// Any other start, with this velocity through the air.
    fn from_attitude(
        law: L,
        attitude: RollPitchHeading,
        through_air: Vec3<Ltp, LinearVelocity>,
        actuators: &physics::FixedWingActuators,
        [north, east, down]: [f64; 3],
        height: f64,
    ) -> Self {
        let below = LatitudeLongitude {
            latitude: degrees(45.0),
            longitude: degrees(10.0),
        };
        let origin = Geodetic::new(below, meters(height)).unwrap();
        let plane = TangentPlane::new(origin);
        let wind = Vec3::north_east_down::<velocity::meter_per_second>(north, east, down);
        let attitude = plane.axes() * Rot::from_roll_pitch_heading(attitude);
        let start = BodyState {
            position: origin.to_ecef(),
            velocity: plane.axes() * (through_air + wind),
            attitude,
            rate: attitude.inverse() * earth_rate(),
        };
        let environment = Environment {
            earth: Earth::wgs84(),
            wind: Wind::Steady(Vec3::north_east_down::<velocity::meter_per_second>(north, east, down)),
            magnetic_field: Vec3::zeros(),
        };
        let aircraft = Aerosonde::new().unwrap();
        Self {
            body: FlightDynamics::new(aircraft, environment, start, Aerosonde::settled(actuators), Micros(0)),
            plane,
            vehicle: vehicle(&properties()),
            law,
            pitot: Pitot::Works,
        }
    }

    /// The true state, as control sees it.
    fn state(&self) -> FlightState {
        let body = self.body.state();
        let to_plane = self.plane.axes().inverse();
        let dynamic_pressure = match self.pitot {
            Pitot::Works => Some(self.dynamic_pressure()),
            Pitot::Stuck(reading) => Some(reading),
            Pitot::None => None,
        };
        FlightState {
            time: self.body.time(),
            position: self.plane.to_local(&body.position),
            velocity: to_plane * body.velocity,
            attitude: to_plane * body.attitude,
            rate: body.rate - body.attitude.inverse() * earth_rate(),
            height: Geodetic::from_ecef(&body.position).unwrap().height(),
            dynamic_pressure: dynamic_pressure.map(Pressure::new::<pressure::pascal>),
        }
    }

    /// What a tube that points forward measures, in Pa.
    fn dynamic_pressure(&self) -> f64 {
        let AirRelative { velocity, air } = self.body.air().unwrap();
        let ahead = velocity.get::<velocity::meter_per_second>().x.max(0.0);
        air.density.value * ahead * ahead / 2.0
    }

    /// Follows `command` until the next one is due.
    fn follow(&mut self, command: &CourseSpeedHeight) {
        let wanted = self
            .vehicle
            .attitude_and_thrust(command, &self.state(), COMMAND.as_time())
            .unwrap();
        for _ in 0..COMMAND.0 / SAMPLE.0 {
            let now = self.state();
            let demand = torque_and_thrust(&mut self.law, &wanted, &now, SAMPLE.as_time()).unwrap();
            let allocated = self.vehicle.allocate(&demand, &now).unwrap();
            self.law.hold(&allocated.missing.torque);
            self.body.step(&for_airframe(&allocated.actuators), SAMPLE).unwrap();
        }
    }

    /// Flies for this many seconds. `command` gets the time since the start of that and the state.
    fn fly(&mut self, duration: u32, mut command: impl FnMut(f64, &FlightState) -> CourseSpeedHeight) -> Flown {
        let start = self.body.time().as_seconds();
        let mut flown = Flown::new(self);
        for _ in 0..duration {
            for _ in 0..COMMANDS_PER_SECOND {
                let now = self.state();
                self.follow(&command(now.time.as_seconds() - start, &now));
                flown.add(self);
            }
        }
        flown
    }

    /// In m.
    fn height(&self) -> f64 {
        self.state().height.get::<length::meter>()
    }

    /// In m/s.
    fn airspeed(&self) -> f64 {
        let through_air = self.body.air().unwrap().velocity;
        through_air.norm().get::<velocity::meter_per_second>()
    }

    /// In degrees.
    fn bank(&self) -> f64 {
        self.state().attitude.roll_pitch_heading().roll.get::<angle::degree>()
    }
}

/// The lowest and the highest of some numbers during a flight.
#[derive(Debug, Clone, Copy)]
struct Flown {
    /// In m.
    height: [f64; 2],
    /// In m/s.
    airspeed: [f64; 2],
}

impl Flown {
    fn new<L: AttitudeLaw>(flight: &Flight<L>) -> Self {
        Self {
            height: [flight.height(); 2],
            airspeed: [flight.airspeed(); 2],
        }
    }

    fn add<L: AttitudeLaw>(&mut self, flight: &Flight<L>) {
        let widen = |[lowest, highest]: [f64; 2], number: f64| [lowest.min(number), highest.max(number)];
        self.height = widen(self.height, flight.height());
        self.airspeed = widen(self.airspeed, flight.airspeed());
    }
}

/// The course over the ground, in rad.
fn course(now: &FlightState) -> f64 {
    let velocity = now.velocity.get::<velocity::meter_per_second>();
    velocity.y.atan2(velocity.x)
}

/// Straight on with the `course` in rad, at an airspeed in m/s and a height in m.
fn straight(course: f64, airspeed: f64, height: f64) -> CourseSpeedHeight {
    CourseSpeedHeight {
        course: Angle::new::<angle::radian>(course),
        course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(0.0),
        airspeed: meters_per_second(airspeed),
        height: meters(height),
        climb_rate: meters_per_second(0.0),
    }
}

/// Turning at `rate` in rad/s, from the course that the aircraft has now.
fn turning(now: &FlightState, rate: f64, airspeed: f64, height: f64) -> CourseSpeedHeight {
    CourseSpeedHeight {
        course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(rate),
        ..straight(course(now), airspeed, height)
    }
}

// The turn.

/// Turns by more than two circles at the rate that takes 47 degrees of bank in still air, and then flies straight on.
/// That is 2 degrees more than the design asks for, so that the bank is 45 degrees or more in all of the turn.
///
/// The design allows 5 m of height to be lost. With the wind from behind, the ground speed is 31.25 m/s, and the same
/// rate takes 53 degrees.
///
/// In the turn, the course may be 5 degrees off. With a `course_time` of 2 s, that changes the rate by 0.044 rad/s, or
/// a tenth. After it, half a degree: the propeller's torque takes 0.36 of the ailerons' 30 degrees, which is 0.65 N m.
/// The geometric controller has no integral, so it hangs 0.65 / 100 rad to the side. Then the course has to be 2 s *
/// 9.81 * 0.0065 / 25 = 0.0051 rad off for the aircraft to fly straight, or 0.29 degrees.
fn check_turn(name: &str, law: impl AttitudeLaw + Copy) {
    let rate = GRAVITY * 47.0_f64.to_radians().tan() / CRUISE;
    for (wind, side) in WINDS.iter().flat_map(|wind| SIDES.map(|side| (*wind, side))) {
        let mut flight = Flight::new(law, wind);
        let start = course(&flight.state());
        let turned = |time: f64| start + side * rate * time;
        let turn = flight.fly(40, |time, _| CourseSpeedHeight {
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(side * rate),
            ..straight(turned(time), CRUISE, START)
        });
        let (bank, off) = (
            side * flight.bank(),
            angle_between(course(&flight.state()), turned(40.0)),
        );
        let after = flight.fly(20, |_, _| straight(turned(40.0), CRUISE, START));

        let case = format!("{name}, wind {wind:?}, side {side}");
        for flown in [turn, after] {
            assert!(flown.height[0] > START - 5.0, "{case}: {flown:?}");
            assert!(flown.height[1] < START + 5.0, "{case}: {flown:?}");
            assert!(flown.airspeed[0] > SLOWEST, "{case}: {flown:?}");
        }
        assert!(off < 5.0, "{case}: {off} degrees off the course");
        let is_calm = wind.iter().all(|speed| *speed == 0.0);
        if is_calm {
            assert!(bank > 45.0, "{case}: {bank} degrees of bank");
        }
        let left = angle_between(course(&flight.state()), turned(40.0));
        assert!(left < 0.5, "{case}: {left} degrees off after the turn");
    }
}

/// The size of the angle between two courses in rad, in degrees.
fn angle_between(first: f64, second: f64) -> f64 {
    ((first - second + PI).rem_euclid(2.0 * PI) - PI).abs().to_degrees()
}

#[test]
fn a_turn_at_45_degrees_loses_less_than_5_m() {
    check_turn("geometric", geometric());
    check_turn("PID", pid());
}

// The climb.

/// Climbs or sinks by 50 m, in one jump of the wanted height. The design allows 10 % of the airspeed.
///
/// The motor can climb with 25 m/s * sin(13.8 degrees) = 5.96 m/s, so 40 s are enough. After 8.4 s at most, the
/// `height_time` of 4 s takes over, with 5.96 * 4 = 24 m to go. After 7 times that, 0.02 m are left. The limit of 0.1 m
/// leaves room for the pitch that the aircraft learns in the climb and has to unlearn.
fn check_climb(name: &str, law: impl AttitudeLaw + Copy) {
    for (wind, climb) in WINDS.iter().flat_map(|wind| [50.0, -50.0].map(|climb| (*wind, climb))) {
        let mut flight = Flight::new(law, wind);
        let start = course(&flight.state());
        let goal = START + climb;
        let flown = flight.fly(40, |_, _| straight(start, CRUISE, goal));
        let case = format!("{name}, wind {wind:?}, climb {climb}");
        assert!(flown.airspeed[0] > 0.9 * CRUISE, "{case}: {flown:?}");
        assert!(flown.airspeed[1] < 1.1 * CRUISE, "{case}: {flown:?}");
        let off = flight.height() - goal;
        assert!(off.abs() < 0.1, "{case}: {off} m off after 40 s");
    }
}

#[test]
fn a_climb_of_50_m_keeps_the_airspeed_within_a_tenth() {
    check_climb("geometric", geometric());
    check_climb("PID", pid());
}

// Asking for more than the aircraft can do.

/// Asks for a climb at 20 m/s to 1 km higher, and for a turn of 2 rad/s, which takes 79 degrees of bank and a wing that
/// carries five times the weight. First for each alone and then for both, and also at an airspeed below the stall.
///
/// It must still do what it can. At 1.2 stall speeds, the slowest that it flies, the wing can carry it at a bank whose
/// cosine is 1 / 1.2^2, or 46 degrees. With 1 degree for the attitude controller, that leaves 45.
fn check_that_it_never_gets_slow(name: &str, law: impl AttitudeLaw + Copy) {
    for (climb_rate, side, airspeed) in [
        (20.0, 0.0, CRUISE),
        (0.0, 1.0, CRUISE),
        (0.0, -1.0, CRUISE),
        (20.0, 1.0, CRUISE),
        (20.0, -1.0, CRUISE),
        (20.0, 0.0, 10.0),
        (0.0, 1.0, 10.0),
        (0.0, -1.0, 10.0),
        (20.0, 1.0, 10.0),
        (20.0, -1.0, 10.0),
    ] {
        let height = if climb_rate > 0.0 { START + 1_000.0 } else { START };
        let mut flight = Flight::new(law, WINDS[0]);
        let flown = flight.fly(40, |_, now| CourseSpeedHeight {
            climb_rate: meters_per_second(climb_rate),
            ..turning(now, 2.0 * side, airspeed, height)
        });
        let case = format!("{name}, climb {climb_rate} m/s, side {side}, {airspeed} m/s");
        assert!(flown.airspeed[0] > SLOWEST, "{case}: {flown:?}");
        assert!(flown.height[0] > START - 5.0, "{case}: {flown:?}");
        // It still does what it can: nine tenths of the steepest climb, for the time that it takes to get into it.
        if climb_rate > 0.0 && side == 0.0 && airspeed == CRUISE {
            let climbed = flight.height() - START;
            assert!(climbed > 0.9 * 5.96 * 40.0, "{case}: climbed {climbed} m");
        }
        if side != 0.0 {
            let bank = side * flight.bank();
            assert!(bank > 45.0, "{case}: {bank} degrees of bank");
        }
    }
}

#[test]
fn a_climb_beyond_the_motor_and_a_turn_beyond_the_stall_keep_the_airspeed() {
    check_that_it_never_gets_slow("geometric", geometric());
    check_that_it_never_gets_slow("PID", pid());
}

/// Climbs for 20 s at the least airspeed, and is then told to fly level or 20 m lower, straight on or in a turn.
///
/// The nose needs a moment to come down from the climb. If the throttle closes at once, the aircraft climbs on without
/// power.
#[test]
fn the_end_of_a_climb_keeps_the_airspeed() {
    fn check(name: &str, law: impl AttitudeLaw + Copy) {
        for (lower, side) in [0.0, 20.0]
            .iter()
            .flat_map(|lower| [0.0, 1.0, -1.0].map(|side| (*lower, side)))
        {
            let mut flight = Flight::new(law, WINDS[0]);
            let climb = flight.fly(20, |_, now| turning(now, 2.0 * side, 10.0, START + 1_000.0));
            let end = flight.height() - lower;
            let after = flight.fly(20, |_, now| turning(now, 2.0 * side, 10.0, end));
            for flown in [climb, after] {
                assert!(
                    flown.airspeed[0] > SLOWEST,
                    "{name}, {lower} m lower, side {side}: {flown:?}"
                );
            }
        }
    }
    check("geometric", geometric());
    check("PID", pid());
}

/// Climbs and sinks by 100 m every 10 s, in a turn at the least airspeed.
#[test]
fn climbs_and_descents_in_turn_keep_the_airspeed() {
    let mut flight = Flight::new(geometric(), WINDS[0]);
    let flown = flight.fly(80, |time, now| {
        let height = if time % 20.0 < 10.0 { START + 100.0 } else { START };
        turning(now, 2.0, 10.0, height)
    });
    assert!(flown.airspeed[0] > SLOWEST, "{flown:?}");
}

/// Numbers that look random and are the same in each run: the SplitMix64 generator.
struct Dice(u64);

impl Dice {
    /// The next number, from `low` to `high`.
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mixed = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        low + (high - low) * (mixed ^ (mixed >> 31)) as f64 / u64::MAX as f64
    }
}

/// Any command may follow any other. Each flight gets 12 of them, 5 s each, from one end of what can be asked for to
/// the other and beyond.
///
/// In 3 km, the air has 0.74 times the density of that at sea level. The stall and the limit are 1 / 0.74^0.5 times as
/// fast there.
#[test]
fn random_commands_keep_the_airspeed() {
    fn check(name: &str, law: impl AttitudeLaw + Copy, start: f64) {
        let density = standard_atmosphere(meters(start)).unwrap().density.value;
        let slowest = SLOWEST * (1.225 / density).sqrt();
        for seed in 0..20 {
            let mut dice = Dice(seed);
            let mut flight = Flight::at_height(law, WINDS[0], start);
            for _ in 0..12 {
                let (course, airspeed) = (dice.between(-PI, PI), dice.between(0.0, 35.0));
                let (rate, climb_rate) = (dice.between(-1.0, 1.0), dice.between(-5.0, 5.0));
                let height = start + dice.between(-200.0, 200.0);
                let flown = flight.fly(5, |_, _| CourseSpeedHeight {
                    course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(rate),
                    climb_rate: meters_per_second(climb_rate),
                    ..straight(course, airspeed, height)
                });
                assert!(
                    flown.airspeed[0] > slowest,
                    "{name}, seed {seed}, from {start} m: {flown:?}"
                );
            }
        }
    }
    for start in [START, 3_000.0] {
        check("geometric", geometric(), start);
        check("PID", pid(), start);
    }
}

/// The motor can give 32.4 m/s in level flight, and the stall speed is 17.5 m/s. Asked for 40 or for 10 m/s, the
/// aircraft must stay at its height, and not dive for the one or fall out of the other. In straight flight, a fifth of
/// the 5 m that the design allows a turn has to do.
///
/// The slowest that it flies is 1.2 * 17.5 = 21 m/s at sea level. In 100 m, that is 0.5 % more, because the air is 1 %
/// thinner. Another 0.5 % come from the pitot tube: it only measures the part of the airspeed along the nose, which
/// points 5.6 degrees above the path. That makes 21.2 m/s.
#[test]
fn an_airspeed_out_of_reach_costs_no_height() {
    for (asked, expected) in [(40.0, 32.4), (10.0, 21.2)] {
        let mut flight = Flight::new(geometric(), WINDS[0]);
        let flown = flight.fly(60, |_, _| straight(0.0, asked, START));
        assert!(flown.airspeed[0] > SLOWEST, "{asked} m/s: {flown:?}");
        assert!(flown.height[0] > START - 1.0, "{asked} m/s: {flown:?}");
        assert!(flown.height[1] < START + 1.0, "{asked} m/s: {flown:?}");
        let airspeed = flight.airspeed();
        assert!(
            (airspeed - expected).abs() < 0.1,
            "{asked} m/s: flies at {airspeed} m/s"
        );
    }
}

// The airspeed sensor.

/// The sensor fails in cruise. Then the aircraft flies straight on for a minute, turns either way, climbs and sinks.
///
/// It must stay level at first: the design allows a turn 5 m of height, and this may take no more. The propeller's
/// torque banks it by 0.4 degrees, as in the turn, so 1 degree is level. In all of it, it must stay fast enough to fly.
#[test]
fn a_dead_airspeed_sensor_leaves_it_level_and_flying() {
    for pitot in [Pitot::Stuck(0.0), Pitot::None] {
        for (wind, side) in WINDS.iter().flat_map(|wind| SIDES.map(|side| (*wind, side))) {
            let mut flight = Flight::new(geometric(), wind);
            let start = course(&flight.state());
            flight.fly(10, |_, _| straight(start, CRUISE, START));
            flight.pitot = pitot;

            let level = flight.fly(60, |_, _| straight(start, CRUISE, START));
            assert!(
                level.height[0] > START - 5.0 && level.height[1] < START + 5.0,
                "{level:?}"
            );
            let bank = flight.bank();
            assert!(bank.abs() < 1.0, "{bank} degrees of bank");

            let turn = flight.fly(30, |_, now| turning(now, side * 2.0, CRUISE, START));
            let climb = flight.fly(30, |_, _| straight(start, CRUISE, START + 1_000.0));
            let sink = flight.fly(30, |_, _| straight(start, CRUISE, START));
            for flown in [level, turn, climb, sink] {
                assert!(flown.airspeed[0] > SLOWEST, "wind {wind:?}, side {side}: {flown:?}");
            }
        }
    }
}

/// Let go at rest, with the nose level, almost straight up and almost straight down. The pitot tube reads zero at first
/// either way, so a dead one makes little difference.
///
/// It may lose 95 m. A fall of 25^2 / (2 * 9.81) = 32 m makes it 25 m/s fast. There the wing can carry twice the
/// weight. One weight of that holds the aircraft up, and the other one bends its path: with a radius of 25^2 / 9.81 =
/// 64 m, which is also what a quarter of a circle, from straight down to level, costs in height. After 40 s, or ten
/// times the `height_time`, it must be back in the flight that it is asked for.
#[test]
fn it_flies_again_after_it_has_stopped() {
    for pitot in [Pitot::Works, Pitot::Stuck(0.0)] {
        for pitch in [0.0, 80.0, -80.0] {
            let attitude = RollPitchHeading {
                pitch: degrees(pitch),
                ..RollPitchHeading::default()
            };
            let off = physics::FixedWingActuators::default();
            let mut flight = Flight::from_attitude(geometric(), attitude, Vec3::zeros(), &off, WINDS[0], START);
            flight.pitot = pitot;
            let flown = flight.fly(40, |_, _| straight(0.0, CRUISE, START));
            assert!(flown.height[0] > START - 95.0, "from {pitch} degrees: {flown:?}");
            let (height, airspeed) = (flight.height(), flight.airspeed());
            assert!((height - START).abs() < 1.0, "from {pitch} degrees: {height} m high");
            assert!((airspeed - CRUISE).abs() < 1.0, "from {pitch} degrees: {airspeed} m/s");
        }
    }
}

// Paths.

/// Follows `path` for 80 s with `law`, and returns the mean distance to it after the first 30 s, in m.
fn mean_distance<L, P, G>(flight: &mut Flight<L>, path: &P, mut law: G) -> f64
where
    L: AttitudeLaw,
    P: Path<Scalar = f64>,
    G: Guidance<Scalar = f64, State = PathState<f64>, Setpoint = CourseSetpoint<f64>>,
{
    // With 20 % to spare, as a path follower needs it.
    let max_course_rate = 0.8 * flight.vehicle.max_course_rate(meters_per_second(CRUISE));
    let max_course_rate = max_course_rate.get::<angular_velocity::radian_per_second>();
    let mut limiter = CourseRateLimiter::new(max_course_rate).unwrap();
    let elapsed = COMMAND.as_seconds();
    let (mut sum, mut count) = (0.0, 0.0);
    flight.fly(80, |time, now| {
        let position = now.position.get::<length::meter>().xy();
        let velocity = now.velocity.get::<velocity::meter_per_second>().xy();
        let state = PathState::new(&VehicleState::new(position, velocity), path).unwrap();
        if time > 30.0 {
            sum += state.cross_track_error().abs();
            count += 1.0;
        }
        let wanted = law.update(&state, elapsed).unwrap();
        let CourseSetpoint { course, course_rate } = limiter.update(&wanted, elapsed).unwrap();
        CourseSpeedHeight {
            course_rate: AngularVelocity::new::<angular_velocity::radian_per_second>(course_rate),
            ..straight(course, CRUISE, START)
        }
    });
    sum / count
}

/// Gets onto a line that starts 50 m to the side, and onto an orbit of 120 m, either way round. The design allows a
/// mean distance of one wingspan.
fn check_paths(name: &str, law: impl AttitudeLaw + Copy) {
    let vector_field = VectorField::new(1.0, 0.02).unwrap();
    // This one steers through the rate alone: its course is always the one that the aircraft has.
    let pure_pursuit = PurePursuit::new(80.0).unwrap();
    for (wind, side) in WINDS.iter().flat_map(|wind| SIDES.map(|side| (*wind, side))) {
        let line = Line::new(Vector2::new(0.0, 50.0 * side), Vector2::new(1_000.0, 50.0 * side)).unwrap();
        let turn = if side > 0.0 { Turn::Positive } else { Turn::Negative };
        let orbit = Orbit::new(Vector2::new(0.0, 120.0 * side), 120.0, turn).unwrap();
        let flight = || Flight::new(law, wind);
        for (path, distance) in [
            ("line, VectorField", mean_distance(&mut flight(), &line, vector_field)),
            ("line, PurePursuit", mean_distance(&mut flight(), &line, pure_pursuit)),
            ("orbit, VectorField", mean_distance(&mut flight(), &orbit, vector_field)),
            ("orbit, PurePursuit", mean_distance(&mut flight(), &orbit, pure_pursuit)),
        ] {
            assert!(
                distance < WINGSPAN,
                "{name}, {path}, wind {wind:?}, side {side}: {distance} m"
            );
        }
    }
}

#[test]
fn a_line_and_an_orbit_are_met_within_a_wingspan_in_wind() {
    check_paths("geometric", geometric());
    check_paths("PID", pid());
}

// The numbers of the aircraft.

/// The level flights have the pitch and the elevator 3 degrees off and the throttle 5 % too low, and the propeller is
/// said to pull 30 % more than it does.
///
/// After ten times the `learning_time` of 6 s, less than 1/10 000 of the error is left. The motor still climbs with
/// less power than the control thinks, which costs airspeed until it has learned that.
#[test]
fn it_learns_what_its_numbers_get_wrong() {
    for sign in [1.0, -1.0] {
        let mut wrong = properties();
        for flight in [&mut wrong.cruise, &mut wrong.fast] {
            flight.pitch += degrees(3.0 * sign);
            flight.elevator += degrees(3.0 * sign);
            flight.throttle -= 0.05;
        }
        wrong.static_thrust *= 1.3;
        let mut flight = Flight::new(geometric(), WINDS[0]);
        flight.vehicle = vehicle(&wrong);
        flight.fly(60, |_, _| straight(0.0, CRUISE, START));
        let (height, airspeed) = (flight.height(), flight.airspeed());
        assert!((height - START).abs() < 0.1, "{height} m high");
        assert!((airspeed - CRUISE).abs() < 0.2, "{airspeed} m/s");
        let climb = flight.fly(40, |_, _| straight(0.0, CRUISE, START + 1_000.0));
        assert!(climb.airspeed[0] > SLOWEST, "{climb:?}");
    }
}

/// What the airframe does in this level flight at sea level if the control is asked for `torque` and `thrust`: the
/// force forward in N, and the torque in N m.
fn airframe(flight: &LevelFlight, torque: Vec3<Body, TorqueVector>, thrust: f64) -> (f64, Vector3<f64>) {
    let LevelFlight { airspeed, pitch, .. } = *flight;
    let level = Rot::<Body, Ltp>::from_roll_pitch_heading(RollPitchHeading {
        pitch,
        ..RollPitchHeading::default()
    });
    let velocity = Vec3::from_si(Vector3::x() * airspeed.value);
    let air = AirRelative {
        velocity: level.inverse() * velocity,
        air: standard_atmosphere(meters(0.0)).unwrap(),
    };
    let now = FlightState {
        time: Micros(0),
        position: Vec3::zeros(),
        velocity,
        attitude: level,
        rate: Vec3::zeros(),
        height: meters(0.0),
        dynamic_pressure: Some(air.air.density * airspeed * airspeed / 2.0),
    };
    let demand = TorqueThrust {
        torque,
        thrust: newtons(thrust),
    };
    let actuators = vehicle(&properties()).allocate(&demand, &now).unwrap().actuators;
    let lag = Aerosonde::settled(&for_airframe(&actuators));
    let Loads { force, torque } = Aerosonde::new().unwrap().loads(&Vec3::zeros(), &lag, &air);
    (force.get::<force::newton>().x, torque.get::<torque::newton_meter>())
}

/// The control and the airframe each have the surfaces. What the control wants must be what the airframe does, at more
/// than one airspeed.
///
/// The propeller also rolls the aircraft, so the torques are compared with the one that comes out if none is asked for.
#[test]
fn the_airframe_does_what_the_control_wants_of_its_surfaces() {
    for flight in [properties().cruise, properties().fast] {
        let (_, steady) = airframe(&flight, Vec3::zeros(), 40.0);
        // The elevator alone holds the nose. The angles are rounded to 0.01 degrees. At 30 m/s, 1 degree of the
        // elevator makes 1.0 N m, and 1 degree of the pitch 2.7 N m. Half of 0.01 degrees of both is 0.02 N m.
        assert!(steady.y.abs() < 0.02, "{steady:?}");
        for [roll, pitch, yaw] in [[10.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [-20.0, -8.0, 3.0]] {
            let (_, torque) = airframe(&flight, newton_meters(roll, pitch, yaw), 40.0);
            let off = (torque - steady - Vector3::new(roll, pitch, yaw)).amax();
            // The torques of the properties are rounded to 0.1 N m of 20.
            assert!(off < 0.1, "asked for {roll}, {pitch}, {yaw} N m and got {torque:?}");
        }
    }
}

/// From the thrust of level flight on, 9 N more must pull 9 N more, to a tenth. At 30 m/s, that is all that the motor
/// has left. The control learns the rest as drag.
#[test]
fn the_propeller_pulls_as_the_control_thinks() {
    for flight in [properties().cruise, properties().fast] {
        let thrust = 66.0 * flight.throttle * flight.throttle;
        let pull = |more: f64| airframe(&flight, Vec3::zeros(), thrust + more).0;
        let more_pull = pull(9.0) - pull(0.0);
        assert!((more_pull - 9.0).abs() < 0.9, "9 N more pull is {more_pull}");
    }
}
