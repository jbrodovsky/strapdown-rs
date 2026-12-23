//! From the types of `strapdown` and `strapdown-autopilot` to those of the line, and back.
//!
//! What only the vehicle sends goes one way, but for what the other side needs to [print](crate::display) it.

use strapdown::uom::si::f64::{Acceleration, Angle, AngularVelocity, Length, MagneticFluxDensity, Time, Velocity};
use strapdown::uom::si::{acceleration, angle, angular_velocity, length, magnetic_flux_density, time, velocity};
use strapdown::{Body, Geodetic, Micros, Movement, NavError, NavQuantity, NavSolution, Ned, RollPitchHeading, Rot};
use strapdown_autopilot as autopilot;

use crate::message::{
    Armed, CommanderStatus, Disarmed, Doubt, Doubted, Doubts, Failsafe, Failure, Failures, Fault, HiddenMovement,
    MOST_OBSTACLES, Manoeuvre, Missing, MissionItem, MissionRefusal, Mode, NotReady, Obstacle, Refusal, Request,
    SensorProblem, Solution, Stage, Status,
};

/// Seven digits are enough for all numbers but a latitude, a longitude and those of a mission.
fn single(number: f64) -> f32 {
    strapdown::nalgebra::convert(number)
}

fn degrees(angle: Angle) -> f32 {
    single(angle.get::<angle::degree>())
}

fn degrees_per_second(rate: AngularVelocity) -> f32 {
    single(rate.get::<angular_velocity::degree_per_second>())
}

fn meters(length: Length) -> f32 {
    single(length.get::<length::meter>())
}

fn meters_per_second(speed: Velocity) -> f32 {
    single(speed.get::<velocity::meter_per_second>())
}

fn meters_per_second_squared(acceleration: Acceleration) -> f32 {
    single(acceleration.get::<acceleration::meter_per_second_squared>())
}

fn microteslas(field: MagneticFluxDensity) -> f32 {
    single(field.get::<magnetic_flux_density::microtesla>())
}

/// The number of an item. A mission has at most 32.
fn item_number(item: usize) -> u8 {
    u8::try_from(item).unwrap_or(u8::MAX)
}

// ---- Requests and refusals ----

impl From<autopilot::Request> for Request {
    fn from(request: autopilot::Request) -> Self {
        match request {
            autopilot::Request::Arm => Self::Arm,
            autopilot::Request::Disarm => Self::Disarm,
            autopilot::Request::Hold => Self::Hold,
            autopilot::Request::Continue => Self::Continue,
            autopilot::Request::Return => Self::Return,
            autopilot::Request::Land => Self::Land,
        }
    }
}

impl From<Request> for autopilot::Request {
    fn from(request: Request) -> Self {
        match request {
            Request::Arm => Self::Arm,
            Request::Disarm => Self::Disarm,
            Request::Hold => Self::Hold,
            Request::Continue => Self::Continue,
            Request::Return => Self::Return,
            Request::Land => Self::Land,
        }
    }
}

impl From<autopilot::Refusal> for Refusal {
    fn from(refusal: autopilot::Refusal) -> Self {
        match refusal {
            autopilot::Refusal::Disarmed => Self::Disarmed,
            autopilot::Refusal::Armed => Self::Armed,
            autopilot::Refusal::OnTheGround => Self::OnTheGround,
            autopilot::Refusal::InTheAir => Self::InTheAir,
            autopilot::Refusal::Committed => Self::Committed,
            autopilot::Refusal::NothingHeld => Self::NothingHeld,
            autopilot::Refusal::OutsideFence => Self::OutsideFence,
            autopilot::Refusal::Already(mode) => Self::Already(mode.into()),
            autopilot::Refusal::NotReady(reasons) => Self::NotReady(reasons.into()),
            autopilot::Refusal::Fault(fault) => Self::Fault(fault.into()),
        }
    }
}

// ---- Missions ----

impl From<&autopilot::MissionItem> for MissionItem {
    fn from(item: &autopilot::MissionItem) -> Self {
        let meters = |length: Length| length.get::<length::meter>();
        match *item {
            autopilot::MissionItem::TakeOff { height } => Self::TakeOff {
                height_m: meters(height),
            },
            autopilot::MissionItem::Waypoint { north, east, height } => Self::Waypoint {
                north_m: meters(north),
                east_m: meters(east),
                height_m: meters(height),
            },
            autopilot::MissionItem::Loiter { duration, radius } => Self::Loiter {
                duration_s: duration.get::<time::second>(),
                radius_m: meters(radius),
            },
            autopilot::MissionItem::Return => Self::Return,
            autopilot::MissionItem::Land => Self::Land,
        }
    }
}

impl From<&MissionItem> for autopilot::MissionItem {
    fn from(item: &MissionItem) -> Self {
        let meters = Length::new::<length::meter>;
        match *item {
            MissionItem::TakeOff { height_m } => Self::TakeOff {
                height: meters(height_m),
            },
            MissionItem::Waypoint {
                north_m,
                east_m,
                height_m,
            } => Self::Waypoint {
                north: meters(north_m),
                east: meters(east_m),
                height: meters(height_m),
            },
            MissionItem::Loiter { duration_s, radius_m } => Self::Loiter {
                duration: Time::new::<time::second>(duration_s),
                radius: meters(radius_m),
            },
            MissionItem::Return => Self::Return,
            MissionItem::Land => Self::Land,
        }
    }
}

impl From<autopilot::MissionError> for MissionRefusal {
    fn from(error: autopilot::MissionError) -> Self {
        Self::Invalid {
            item: error.item.map(item_number),
        }
    }
}

/// What a commander says to a mission that it doesn't take.
impl From<autopilot::Refusal> for MissionRefusal {
    fn from(refusal: autopilot::Refusal) -> Self {
        Self::NotNow(refusal.into())
    }
}

// ---- Status ----

impl Status {
    /// What a commander says after its step at the time `now`.
    pub fn new(now: Micros, status: &autopilot::CommanderStatus) -> Self {
        Self {
            time_us: now.0,
            commander: match status {
                autopilot::CommanderStatus::Disarmed(disarmed) => CommanderStatus::Disarmed(disarmed.into()),
                autopilot::CommanderStatus::Armed(armed) => CommanderStatus::Armed(armed.into()),
            },
        }
    }
}

impl From<&autopilot::Disarmed> for Disarmed {
    fn from(disarmed: &autopilot::Disarmed) -> Self {
        Self {
            ready: disarmed.ready.map_err(NotReady::from),
            gave_up: disarmed.gave_up.map(Doubts::from),
            failed: disarmed.failed.map(Failure::from),
        }
    }
}

impl From<&autopilot::Armed> for Armed {
    fn from(armed: &autopilot::Armed) -> Self {
        Self {
            stage: armed.stage.into(),
            held: armed.held.map(Stage::from),
            failsafe: armed.failsafe.map(Failsafe::from),
            is_on_the_ground: armed.is_on_the_ground,
            is_committed: armed.is_committed,
            doubts: armed.doubts.into(),
            refused_leg: armed.refused_leg.map(Failure::from),
            failures: (&armed.autopilot).into(),
        }
    }
}

impl From<autopilot::Failsafe> for Failsafe {
    fn from(failsafe: autopilot::Failsafe) -> Self {
        match failsafe {
            autopilot::Failsafe::PartFails(failure) => Self::PartFails(failure.into()),
            autopilot::Failsafe::NavigationLost(_) => Self::NavigationLost,
            autopilot::Failsafe::CannotFollow(failure) => Self::CannotFollow(failure.into()),
            autopilot::Failsafe::LosesHeight => Self::LosesHeight,
            autopilot::Failsafe::OutsideFence { fence } => Self::OutsideFence {
                fence: item_number(fence),
            },
        }
    }
}

impl From<autopilot::Stage> for Stage {
    fn from(stage: autopilot::Stage) -> Self {
        Self {
            mode: stage.mode.into(),
            item: item_number(stage.item),
            manoeuvre: stage.manoeuvre.into(),
        }
    }
}

impl From<autopilot::Mode> for Mode {
    fn from(mode: autopilot::Mode) -> Self {
        match mode {
            autopilot::Mode::TakeOff => Self::TakeOff,
            autopilot::Mode::Mission => Self::Mission,
            autopilot::Mode::Hold => Self::Hold,
            autopilot::Mode::Return => Self::Return,
            autopilot::Mode::Land => Self::Land,
            autopilot::Mode::Descend => Self::Descend,
        }
    }
}

impl From<Mode> for autopilot::Mode {
    fn from(mode: Mode) -> Self {
        match mode {
            Mode::TakeOff => Self::TakeOff,
            Mode::Mission => Self::Mission,
            Mode::Hold => Self::Hold,
            Mode::Return => Self::Return,
            Mode::Land => Self::Land,
            Mode::Descend => Self::Descend,
        }
    }
}

impl From<autopilot::Manoeuvre> for Manoeuvre {
    fn from(manoeuvre: autopilot::Manoeuvre) -> Self {
        match manoeuvre {
            autopilot::Manoeuvre::Wait => Self::Wait,
            autopilot::Manoeuvre::TakeOff { .. } => Self::TakeOff,
            autopilot::Manoeuvre::Line { .. } => Self::Line,
            autopilot::Manoeuvre::Loiter { .. } => Self::Loiter,
            autopilot::Manoeuvre::Climb { .. } => Self::Climb,
            autopilot::Manoeuvre::Land { .. } => Self::Land,
            autopilot::Manoeuvre::Descend => Self::Descend,
        }
    }
}

impl From<autopilot::Doubts> for Doubts {
    fn from(doubts: autopilot::Doubts) -> Self {
        let doubted = |quantity| {
            let found = doubts.iter().find(|doubted| doubted.quantity == quantity)?;
            Some(Doubted {
                since_us: found.since.0,
                doubt: found.doubt.into(),
            })
        };
        Self {
            position: doubted(NavQuantity::Position),
            height: doubted(NavQuantity::Height),
            velocity: doubted(NavQuantity::Velocity),
            tilt: doubted(NavQuantity::Tilt),
            heading: doubted(NavQuantity::Heading),
        }
    }
}

impl From<strapdown::Doubt> for Doubt {
    fn from(doubt: strapdown::Doubt) -> Self {
        match doubt {
            strapdown::Doubt::Stopped { since } => Self::Stopped { since_us: since.0 },
            strapdown::Doubt::Rejected => Self::Rejected,
            strapdown::Doubt::NotMeasured { since } => Self::NotMeasured { since_us: since.0 },
            strapdown::Doubt::TooUncertain => Self::TooUncertain,
        }
    }
}

impl From<Doubt> for strapdown::Doubt {
    fn from(doubt: Doubt) -> Self {
        match doubt {
            Doubt::Stopped { since_us } => Self::Stopped {
                since: Micros(since_us),
            },
            Doubt::Rejected => Self::Rejected,
            Doubt::NotMeasured { since_us } => Self::NotMeasured {
                since: Micros(since_us),
            },
            Doubt::TooUncertain => Self::TooUncertain,
        }
    }
}

impl From<&autopilot::Status> for Failures {
    fn from(status: &autopilot::Status) -> Self {
        Self {
            event: status.event.map(Failure::from),
            state: status.state.map(Failure::from),
            path: status.path.map(Failure::from),
            command: status.command.map(Failure::from),
            attitude: status.attitude.map(Failure::from),
            allocation: status.allocation.map(Failure::from),
            airspeed: status.airspeed.map(Failure::from),
        }
    }
}

impl From<autopilot::Failure> for Failure {
    fn from(failure: autopilot::Failure) -> Self {
        Self {
            since_us: failure.since.0,
            fault: failure.fault.into(),
        }
    }
}

impl From<autopilot::ControlFault> for Fault {
    fn from(fault: autopilot::ControlFault) -> Self {
        match fault {
            autopilot::ControlFault::Control(_) => Self::Control,
            autopilot::ControlFault::Guidance(_) => Self::Guidance,
            autopilot::ControlFault::Navigation(_) => Self::Navigation,
            autopilot::ControlFault::Path(_) => Self::Path,
            autopilot::ControlFault::Setting(_) => Self::Setting,
            autopilot::ControlFault::AirspeedMissing => Self::AirspeedMissing,
            autopilot::ControlFault::AirspeedNotBelieved => Self::AirspeedNotBelieved,
        }
    }
}

// ---- What keeps a vehicle from being armed ----

impl From<autopilot::NotReady> for NotReady {
    fn from(not_ready: autopilot::NotReady) -> Self {
        let mut obstacles = [None; MOST_OBSTACLES];
        // There are places for all reasons. If there ever are more, the last ones show up when the first are gone.
        for (place, reason) in obstacles.iter_mut().zip(not_ready.reasons()) {
            *place = Some(reason.into());
        }
        Self(obstacles)
    }
}

impl From<autopilot::Obstacle> for Obstacle {
    fn from(obstacle: autopilot::Obstacle) -> Self {
        match obstacle {
            autopilot::Obstacle::Alignment(missing) => Self::Alignment(missing.into()),
            autopilot::Obstacle::NoMission => Self::NoMission,
            autopilot::Obstacle::CannotFly { stage, fault } => Self::CannotFly {
                stage: stage.into(),
                fault: fault.into(),
            },
            autopilot::Obstacle::CrossesFence { item, fence } => Self::CrossesFence {
                item: item_number(item),
                fence: item_number(fence),
            },
        }
    }
}

impl From<strapdown::Missing> for Missing {
    fn from(missing: strapdown::Missing) -> Self {
        match missing {
            strapdown::Missing::ImuData => Self::ImuData,
            strapdown::Missing::Moving(movement) => Self::Moving {
                accel_spread_m_s2: meters_per_second_squared(movement.accel_spread),
                accel_offset_m_s2: meters_per_second_squared(movement.accel_offset),
                gyro_spread_deg_s: degrees_per_second(movement.gyro_spread),
                gyro_mean_deg_s: degrees_per_second(movement.gyro_mean),
            },
            strapdown::Missing::ImuSilent { since } => Self::ImuSilent { since_us: since.0 },
            strapdown::Missing::HiddenMovement(movement) => Self::HiddenMovement(movement.into()),
            strapdown::Missing::Time { stood, after } => Self::Time {
                stood_us: stood.0,
                after: after.map(HiddenMovement::from),
            },
            strapdown::Missing::Fixes(problem) => Self::Fixes(problem.into()),
            strapdown::Missing::BaroSamples(problem) => Self::BaroSamples(problem.into()),
            strapdown::Missing::MagneticModel => Self::MagneticModel,
            strapdown::Missing::MagSamples(problem) => Self::MagSamples(problem.into()),
            strapdown::Missing::FieldTooWeak { sigma } => Self::FieldTooWeak {
                sigma_deg: degrees(sigma),
            },
            strapdown::Missing::MagBiasTooLarge { sigma } => Self::MagBiasTooLarge {
                sigma_deg: degrees(sigma),
            },
            strapdown::Missing::Disturbed { horizontal, vertical } => Self::Disturbed {
                horizontal_ut: microteslas(horizontal),
                vertical_ut: microteslas(vertical),
            },
            _ => Self::Other,
        }
    }
}

impl Missing {
    /// The same in the words of `strapdown`, which can print it. `None` for [`Missing::Other`].
    pub(crate) fn as_strapdown(self) -> Option<strapdown::Missing> {
        let degrees = |number| Angle::new::<angle::degree>(f64::from(number));
        let degrees_per_second =
            |number| AngularVelocity::new::<angular_velocity::degree_per_second>(f64::from(number));
        let meters_per_second_squared =
            |number| Acceleration::new::<acceleration::meter_per_second_squared>(f64::from(number));
        let microteslas = |number| MagneticFluxDensity::new::<magnetic_flux_density::microtesla>(f64::from(number));
        Some(match self {
            Self::ImuData => strapdown::Missing::ImuData,
            Self::Moving {
                accel_spread_m_s2,
                accel_offset_m_s2,
                gyro_spread_deg_s,
                gyro_mean_deg_s,
            } => strapdown::Missing::Moving(Movement {
                accel_spread: meters_per_second_squared(accel_spread_m_s2),
                accel_offset: meters_per_second_squared(accel_offset_m_s2),
                gyro_spread: degrees_per_second(gyro_spread_deg_s),
                gyro_mean: degrees_per_second(gyro_mean_deg_s),
            }),
            Self::ImuSilent { since_us } => strapdown::Missing::ImuSilent {
                since: Micros(since_us),
            },
            Self::HiddenMovement(movement) => strapdown::Missing::HiddenMovement(movement.into()),
            Self::Time { stood_us, after } => strapdown::Missing::Time {
                stood: Micros(stood_us),
                after: after.map(strapdown::HiddenMovement::from),
            },
            Self::Fixes(problem) => strapdown::Missing::Fixes(problem.into()),
            Self::BaroSamples(problem) => strapdown::Missing::BaroSamples(problem.into()),
            Self::MagneticModel => strapdown::Missing::MagneticModel,
            Self::MagSamples(problem) => strapdown::Missing::MagSamples(problem.into()),
            Self::FieldTooWeak { sigma_deg } => strapdown::Missing::FieldTooWeak {
                sigma: degrees(sigma_deg),
            },
            Self::MagBiasTooLarge { sigma_deg } => strapdown::Missing::MagBiasTooLarge {
                sigma: degrees(sigma_deg),
            },
            Self::Disturbed {
                horizontal_ut,
                vertical_ut,
            } => strapdown::Missing::Disturbed {
                horizontal: microteslas(horizontal_ut),
                vertical: microteslas(vertical_ut),
            },
            Self::Other => return None,
        })
    }
}

impl From<strapdown::HiddenMovement> for HiddenMovement {
    fn from(movement: strapdown::HiddenMovement) -> Self {
        match movement {
            strapdown::HiddenMovement::Speed(speed) => Self::Speed {
                speed_m_s: meters_per_second(speed),
            },
            strapdown::HiddenMovement::Tilt(tilt) => Self::Tilt {
                tilt_deg: degrees(tilt),
            },
            strapdown::HiddenMovement::Distance(distance) => Self::Distance {
                distance_m: meters(distance),
            },
            strapdown::HiddenMovement::FieldChange(change) => Self::FieldChange {
                change_ut: microteslas(change),
            },
        }
    }
}

impl From<HiddenMovement> for strapdown::HiddenMovement {
    fn from(movement: HiddenMovement) -> Self {
        match movement {
            HiddenMovement::Speed { speed_m_s } => {
                Self::Speed(Velocity::new::<velocity::meter_per_second>(f64::from(speed_m_s)))
            }
            HiddenMovement::Tilt { tilt_deg } => Self::Tilt(Angle::new::<angle::degree>(f64::from(tilt_deg))),
            HiddenMovement::Distance { distance_m } => {
                Self::Distance(Length::new::<length::meter>(f64::from(distance_m)))
            }
            HiddenMovement::FieldChange { change_ut } => Self::FieldChange(MagneticFluxDensity::new::<
                magnetic_flux_density::microtesla,
            >(f64::from(change_ut))),
        }
    }
}

impl From<strapdown::SensorProblem> for SensorProblem {
    fn from(problem: strapdown::SensorProblem) -> Self {
        match problem {
            strapdown::SensorProblem::Silent => Self::Silent,
            strapdown::SensorProblem::HeardFor(heard) => Self::HeardFor { heard_us: heard.0 },
            strapdown::SensorProblem::Disagrees(distance) => Self::Disagrees {
                distance_m: meters(distance),
            },
        }
    }
}

impl From<SensorProblem> for strapdown::SensorProblem {
    fn from(problem: SensorProblem) -> Self {
        match problem {
            SensorProblem::Silent => Self::Silent,
            SensorProblem::HeardFor { heard_us } => Self::HeardFor(Micros(heard_us)),
            SensorProblem::Disagrees { distance_m } => {
                Self::Disagrees(Length::new::<length::meter>(f64::from(distance_m)))
            }
        }
    }
}

// ---- Solution ----

impl TryFrom<&NavSolution> for Solution {
    type Error = NavError;

    /// Fails if the position has no latitude, because it isn't finite or is near the centre of the Earth.
    fn try_from(solution: &NavSolution) -> Result<Self, NavError> {
        let place = Geodetic::from_ecef(&solution.position)?;
        let to_ned = place.ned_to_ecef().inverse();
        let velocity = to_ned * solution.velocity;
        let attitude: Rot<Body, Ned> = to_ned * solution.attitude;
        let RollPitchHeading { roll, pitch, heading } = attitude.roll_pitch_heading();
        let position_sigma = solution.position_covariance.standard_deviations::<length::meter>();
        let velocity_sigma = solution
            .velocity_covariance
            .standard_deviations::<velocity::meter_per_second>();
        let attitude_sigma = solution.attitude_covariance.standard_deviations::<angle::degree>();
        Ok(Self {
            time_us: solution.time.0,
            latitude_deg: place.latitude().get::<angle::degree>(),
            longitude_deg: place.longitude().get::<angle::degree>(),
            height_m: meters(place.height()),
            velocity_ned_m_s: <[f64; 3]>::from(velocity.get::<velocity::meter_per_second>()).map(single),
            roll_deg: degrees(roll),
            pitch_deg: degrees(pitch),
            heading_deg: degrees(heading),
            position_sigma_ned_m: position_sigma.map(single),
            velocity_sigma_ned_m_s: velocity_sigma.map(single),
            attitude_sigma_ned_deg: attitude_sigma.map(single),
        })
    }
}
