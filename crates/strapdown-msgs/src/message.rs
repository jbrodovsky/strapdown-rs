//! Every message that can cross the line, with all that is in it.
//!
//! Linux sends a [`ToVehicle`], and the vehicle sends a [`FromVehicle`]. Nothing else exists.
//!
//! These types are only what goes over the line. They are separate from those of `strapdown` and `strapdown-autopilot`,
//! so that a change there doesn't change the line, and conversions lead from one to the other. The unit of a number
//! is in its name. **All times are those of the vehicle's clock**, in microseconds.
//!
//! The order of the variants and of the fields is what the bytes mean. So whoever changes anything here also counts up
//! [`VERSION`](crate::VERSION).

use serde::{Deserialize, Serialize};

/// A message, with the way that it goes.
///
/// A line can bring back what was sent on it, as one with a single pair of wires does. So each side takes only what is
/// meant for it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Message {
    /// From Linux to the vehicle.
    ToVehicle(ToVehicle),
    /// From the vehicle to Linux.
    FromVehicle(FromVehicle),
}

/// What Linux sends. There is no actuator setting among it, and no command that goes past the vehicle's own rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ToVehicle {
    /// Linux is there, and has nothing else to say.
    ///
    /// The vehicle notes the time, as it does with every message.
    Heartbeat,
    /// Linux asks the vehicle to do something.
    ///
    /// The vehicle gives it to its `Commander`, and sends the answer: a [`FromVehicle::RequestAnswer`].
    Request(Request),
    /// One item of a mission.
    ///
    /// The vehicle gives it to its [`Upload`](crate::Upload). With the last missing one, it gives the mission to its
    /// `Commander`, and sends the answer: a [`FromVehicle::MissionAnswer`].
    MissionItem(NumberedItem),
}

/// What the vehicle sends. Linux shows it, writes it to its log and plans with it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FromVehicle {
    /// What became of a request.
    RequestAnswer(RequestAnswer),
    /// What became of a mission.
    MissionAnswer(MissionAnswer),
    /// What the vehicle is doing.
    Status(Status),
    /// Where the vehicle is and how it moves. There is none while it is disarmed, since it has no estimator then.
    Solution(Solution),
}

// ---- Requests ----

/// What Linux can ask for. The table in `strapdown_autopilot::mode` says when the vehicle does it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Request {
    /// Arm, and fly the mission as soon as the navigation can be trusted.
    Arm,
    /// Disarm on the ground.
    Disarm,
    /// Stay where it is.
    Hold,
    /// Go on with what a hold has interrupted.
    Continue,
    /// Fly back to the start and land there.
    Return,
    /// Land where it is.
    Land,
}

/// What the vehicle says to a [`Request`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RequestAnswer {
    /// What it was asked.
    pub request: Request,
    /// `Ok` if it does that, or why it doesn't. Then it goes on as if nothing had been asked.
    pub result: Result<(), Refusal>,
}

/// Why the vehicle doesn't do what it was asked.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Refusal {
    /// It is disarmed.
    Disarmed,
    /// It is armed already.
    Armed,
    /// It is armed, but still or again on the ground.
    OnTheGround,
    /// It is in the air.
    InTheAir,
    /// It is in the air, and can't break off what it does now. A little later, it may do what it was asked.
    Committed,
    /// It doesn't hold, so there is nothing to go on with.
    NothingHeld,
    /// It is doing that already, or it comes down and can do nothing else.
    Already(Mode),
    /// It can't be armed yet, for all these reasons.
    NotReady(NotReady),
    /// Its estimator or its autopilot couldn't be made. A setting is wrong.
    Fault(Fault),
    /// It is on the wrong side of a fence, so it can only return or land.
    OutsideFence,
}

// ---- Missions ----

/// One item of a mission, and which one of how many it is.
///
/// Each item says to which mission it belongs. So it doesn't matter in which order the items come, whether one comes
/// twice, or how often Linux begins again.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NumberedItem {
    /// The [checksum](crate::mission_checksum) over all items of the mission. It also stands for the mission: items
    /// with another one belong to another mission.
    pub mission: u32,
    /// How many items the mission has.
    pub count: u8,
    /// The number of this one. The first is number 1.
    pub number: u8,
    /// The item.
    pub item: MissionItem,
}

/// One part of a mission. Places and heights are given from the start, which is where the vehicle is armed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MissionItem {
    /// Take off, and climb to a height.
    TakeOff {
        /// The height.
        height_m: f64,
    },
    /// Fly straight from the place before to this one.
    Waypoint {
        /// How far it is to the north.
        north_m: f64,
        /// How far it is to the east.
        east_m: f64,
        /// Its height.
        height_m: f64,
    },
    /// Stay at the place before for a while.
    Loiter {
        /// For how long.
        duration_s: f64,
        /// The radius of the circle, for a vehicle that has to circle.
        radius_m: f64,
    },
    /// Fly the waypoints backwards to the start.
    Return,
    /// Land at the place before.
    Land,
}

/// What the vehicle says to a mission of which it has all items.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MissionAnswer {
    /// Which mission this is about: the [`NumberedItem::mission`] of its items.
    pub mission: u32,
    /// `Ok` if the vehicle has stored it for its next flight, in the place of the one before.
    ///
    /// **That doesn't mean that the vehicle can fly it.** The next [`Status`] says that: either [`Disarmed::ready`] has
    /// an [`Obstacle::CannotFly`], or it can.
    pub result: Result<(), MissionRefusal>,
}

/// Why the vehicle doesn't take a mission. It keeps the one that it has.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum MissionRefusal {
    /// All items are there, but they don't have the checksum that came with them. They have to be sent again.
    WrongChecksum,
    /// No vehicle can fly this. `strapdown_autopilot::Mission::new` says why, and Linux can ask it too.
    Invalid {
        /// The number of the item that is wrong. `None` if it is the mission as a whole.
        item: Option<u8>,
    },
    /// The vehicle takes no mission now, because it is [armed](Refusal::Armed).
    NotNow(Refusal),
}

// ---- Status ----

/// What the vehicle is doing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Status {
    /// The time for which this holds.
    pub time_us: u64,
    /// What its commander says.
    pub commander: CommanderStatus,
}

/// What the commander of the vehicle says.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CommanderStatus {
    /// The vehicle is disarmed.
    Disarmed(Disarmed),
    /// The vehicle is armed.
    Armed(Armed),
}

/// How a disarmed vehicle is getting on.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Disarmed {
    /// Whether it can be armed now, or all that keeps it from that.
    pub ready: Result<(), NotReady>,
    /// If it gave up its last take-off, what it couldn't trust.
    pub gave_up: Option<Doubts>,
    /// If its last flight ended because a part failed, how that was. **It may have been in the air.**
    pub failed: Option<Failure>,
}

/// How an armed vehicle is getting on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Armed {
    /// How far the flight is.
    pub stage: Stage,
    /// While it holds: what it did before, and does again after a [`Request::Continue`].
    pub held: Option<Stage>,
    /// Why it does something else than it was asked to do.
    pub failsafe: Option<Failsafe>,
    /// Whether it stands on the ground. Then it can be disarmed.
    pub is_on_the_ground: bool,
    /// Whether it can't break off what it does now. Then it refuses every request.
    pub is_committed: bool,
    /// What can't be trusted of its navigation.
    pub doubts: Doubts,
    /// It can't follow the leg that it has come to. **It flies on along the old one, past its end.** If that lasts, it
    /// [comes down](Failsafe::CannotFollow).
    pub refused_leg: Option<Failure>,
    /// Which parts of its autopilot fail.
    pub failures: Failures,
}

/// Why a vehicle does something else than it was asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Failsafe {
    /// A part of its autopilot has failed for too long. It switches its actuators off.
    PartFails(Failure),
    /// Its navigation is too uncertain. It comes down level until that is over. The [`Armed::doubts`] say what it is.
    NavigationLost,
    /// It can't follow its path. It comes down level.
    CannotFollow(Failure),
    /// It is far below its leg and doesn't come closer. It comes down level.
    LosesHeight,
    /// It is on the wrong side of a fence. It returns.
    OutsideFence {
        /// The number of the fence. The first one is number 1.
        fence: u8,
    },
}

/// How far a flight is. The mission says where that is, so the places aren't sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage {
    /// What the vehicle is doing.
    pub mode: Mode,
    /// The number of the mission's item that it flies, or was flying when it was told to do something else. On the way
    /// back, this is the waypoint that it comes from, so it counts down.
    pub item: u8,
    /// How it does that.
    pub manoeuvre: Manoeuvre,
}

/// What an armed vehicle is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    /// It takes off, or waits on the ground until it can.
    TakeOff,
    /// It flies to a waypoint of its mission, or loiters there.
    Mission,
    /// It stays where it is until it is told to go on.
    Hold,
    /// It flies back to the start.
    Return,
    /// It lands.
    Land,
    /// It comes down level, without knowing where it is.
    Descend,
}

/// The part of a flight that a vehicle is at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Manoeuvre {
    /// It stands on the ground until its navigation can be trusted. **Don't launch an aircraft now.**
    Wait,
    /// It leaves the ground, or is ready for its launch.
    TakeOff,
    /// It flies along a line.
    Line,
    /// It hovers or circles.
    Loiter,
    /// It climbs at the place where it is.
    Climb,
    /// It lands.
    Land,
    /// It comes down level.
    Descend,
}

/// All that keeps a vehicle from being armed. There is at least one reason, and the last places can be empty.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NotReady(pub [Option<Obstacle>; MOST_OBSTACLES]);

/// How many reasons a [`NotReady`] has room for: four of the alignment, and one of the mission.
pub const MOST_OBSTACLES: usize = 5;

/// One thing that keeps a vehicle from being armed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Obstacle {
    /// It doesn't know yet where it is and how it stands.
    Alignment(Missing),
    /// It has no mission.
    NoMission,
    /// It can't fly a part of its mission, or of the way back from there. This is the first such part.
    CannotFly {
        /// The part.
        stage: Stage,
        /// What the vehicle says about it.
        fault: Fault,
    },
    /// A fence forbids a part of its mission. This is the first such part.
    CrossesFence {
        /// The number of the item that leads across the fence.
        item: u8,
        /// The number of the fence.
        fence: u8,
    },
}

/// One thing that the alignment of a vehicle lacks. `strapdown::Missing` explains each of them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Missing {
    /// There haven't been 2 s of IMU data yet.
    ImuData,
    /// The IMU shows that the vehicle moves.
    Moving {
        /// How much the specific force changes.
        accel_spread_m_s2: f32,
        /// How far the specific force is off gravity.
        accel_offset_m_s2: f32,
        /// How much the rate of turn changes.
        gyro_spread_deg_s: f32,
        /// The mean rate of turn.
        gyro_mean_deg_s: f32,
    },
    /// No IMU data come.
    ImuSilent {
        /// Since when.
        since_us: u64,
    },
    /// The IMU shows no movement, but something else does.
    HiddenMovement(HiddenMovement),
    /// The vehicle stands, but not for long enough.
    Time {
        /// For how long.
        stood_us: u64,
        /// Why it had to start over, if it did because of this.
        after: Option<HiddenMovement>,
    },
    /// There are no fixes that a start could rest on.
    Fixes(SensorProblem),
    /// There are no samples of the barometer that a start could rest on.
    BaroSamples(SensorProblem),
    /// The Earth's magnetic field here isn't known.
    MagneticModel,
    /// There are no samples of the magnetometer that a heading could rest on.
    MagSamples(SensorProblem),
    /// The Earth's magnetic field is too weak along the ground.
    FieldTooWeak {
        /// The standard deviation that the heading would have.
        sigma_deg: f32,
    },
    /// The magnetometer is said to have too large a bias.
    MagBiasTooLarge {
        /// The standard deviation that the heading would have.
        sigma_deg: f32,
    },
    /// The magnetic field isn't as strong as that of the Earth.
    Disturbed {
        /// How much stronger it is along the ground.
        horizontal_ut: f32,
        /// How much stronger it is along down.
        vertical_ut: f32,
    },
    /// Something for which this version of the protocol has no word. `strapdown` can add reasons.
    Other,
}

/// A movement that the IMU doesn't show.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HiddenMovement {
    /// GNSS says that the vehicle has this speed.
    Speed {
        /// The speed.
        speed_m_s: f32,
    },
    /// The vehicle has tilted slowly.
    Tilt {
        /// By how much.
        tilt_deg: f32,
    },
    /// GNSS says that the vehicle has drifted.
    Distance {
        /// How far.
        distance_m: f32,
    },
    /// The magnetic field has changed.
    FieldChange {
        /// By how much.
        change_ut: f32,
    },
}

/// Why what a sensor measured isn't enough for a start.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SensorProblem {
    /// Nothing comes from it.
    Silent,
    /// It hasn't been heard for long enough.
    HeardFor {
        /// For how long it has.
        heard_us: u64,
    },
    /// Some of what it measured is far off the rest.
    Disagrees {
        /// How far.
        distance_m: f32,
    },
}

/// What can't be trusted of the navigation. `None` is trusted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Doubts {
    /// The position along the ground.
    pub position: Option<Doubted>,
    /// The height.
    pub height: Option<Doubted>,
    /// The velocity.
    pub velocity: Option<Doubted>,
    /// Roll and pitch.
    pub tilt: Option<Doubted>,
    /// The heading.
    pub heading: Option<Doubted>,
}

/// Why something can't be trusted, and since when.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Doubted {
    /// Since when it has been doubted without a break, for whatever reason.
    pub since_us: u64,
    /// Why, at the moment.
    pub doubt: Doubt,
}

/// Why something can't be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Doubt {
    /// The estimator has stopped.
    Stopped {
        /// The time of its last solution.
        since_us: u64,
    },
    /// Too many of the last measurements looked wrong.
    Rejected,
    /// Nothing that shows it was used for too long.
    NotMeasured {
        /// When the last such measurement was made.
        since_us: u64,
    },
    /// The estimator itself says that it isn't sure enough.
    TooUncertain,
}

/// The parts of the autopilot, and why each of them fails. `None` works, or wasn't needed yet.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failures {
    /// A sensor event was refused.
    pub event: Option<Failure>,
    /// It isn't known where the vehicle is now.
    pub state: Option<Failure>,
    /// The path can't be followed.
    pub path: Option<Failure>,
    /// No attitude and thrust could be worked out.
    pub command: Option<Failure>,
    /// The attitude controller failed.
    pub attitude: Option<Failure>,
    /// No actuator settings could be worked out.
    pub allocation: Option<Failure>,
    /// The vehicle has to do without its airspeed.
    pub airspeed: Option<Failure>,
}

/// Why something fails, and since when.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failure {
    /// The time of the first failure after it worked last.
    pub since_us: u64,
    /// Why it failed last.
    pub fault: Fault,
}

/// What kind of fault it is. The vehicle knows more about it, mostly as a text, and no text is sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Fault {
    /// A controller or the allocation failed.
    Control,
    /// A guidance law failed.
    Guidance,
    /// The navigation solution can't be used, or a sensor event was refused.
    Navigation,
    /// There is no leg to follow, or it is one that the vehicle can't fly.
    Path,
    /// A setting can't work.
    Setting,
    /// The vehicle needs its airspeed, and there is no reading.
    AirspeedMissing,
    /// The vehicle needs its airspeed, and doesn't believe the reading.
    AirspeedNotBelieved,
}

// ---- Solution ----

/// Where the vehicle is and how it moves.
///
/// The `sigma`s are standard deviations: how uncertain the vehicle is of each number.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Solution {
    /// The time for which this holds.
    pub time_us: u64,
    /// The latitude.
    pub latitude_deg: f64,
    /// The longitude.
    pub longitude_deg: f64,
    /// The height above the ellipsoid.
    pub height_m: f32,
    /// The velocity to the north, to the east and down.
    pub velocity_ned_m_s: [f32; 3],
    /// The roll angle.
    pub roll_deg: f32,
    /// The pitch angle.
    pub pitch_deg: f32,
    /// The heading, from north towards east.
    pub heading_deg: f32,
    /// How uncertain the position is to the north, to the east and down.
    pub position_sigma_ned_m: [f32; 3],
    /// How uncertain the velocity is to the north, to the east and down.
    pub velocity_sigma_ned_m_s: [f32; 3],
    /// How uncertain the attitude is about north, east and down. The third is that of the heading.
    pub attitude_sigma_ned_deg: [f32; 3],
}
