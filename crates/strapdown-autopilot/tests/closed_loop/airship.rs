use strapdown_autopilot::strapdown::uom::si::f64::{Angle, AngularVelocity, Force, Length, Time, Velocity};
use strapdown_autopilot::strapdown::uom::si::{angle, angular_velocity, force, length, torque, velocity};
use strapdown_autopilot::strapdown::{RollPitchHeading, Rot, Vec3};
use strapdown_autopilot::{
    Allocated, AttitudeThrust, ControlFault, FlightState, FromPath, PathSetpoint, TorqueThrust, Vehicle,
};

pub(crate) struct Airship {
    /// From the middle to each propeller.
    pub(crate) arm: Length,
    pub(crate) cruise_thrust: Force,
}

/// Where the nose should point, and how fast it should turn.
pub(crate) struct Heading {
    heading: Angle,
    rate: AngularVelocity,
}

impl FromPath for Heading {
    /// In wind, the airship doesn't move the way that its nose points. So the nose turns by as much as the course is
    /// off.
    fn from_path(setpoint: &PathSetpoint, now: &FlightState) -> Self {
        let [north, east, _] = now.velocity.get::<velocity::meter_per_second>().into();
        let present_course = Angle::new::<angle::radian>(east.atan2(north));
        let present_heading = now.attitude.roll_pitch_heading().heading;
        Self {
            heading: present_heading + setpoint.course - present_course,
            rate: setpoint.course_rate,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Propellers {
    pub(crate) left: Force,
    pub(crate) right: Force,
}

impl Vehicle for Airship {
    type Command = Heading;
    type Actuators = Propellers;

    fn attitude_and_thrust(
        &mut self,
        command: &Heading,
        _now: &FlightState,
        _elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        let level = RollPitchHeading {
            heading: command.heading,
            ..RollPitchHeading::default()
        };
        let rate = command.rate.get::<angular_velocity::radian_per_second>();
        Ok(AttitudeThrust {
            attitude: Rot::from_roll_pitch_heading(level),
            rate: Vec3::forward_right_down::<angular_velocity::radian_per_second>(0.0, 0.0, rate),
            thrust: self.cruise_thrust,
        })
    }

    fn allocate(&mut self, demand: &TorqueThrust, _now: &FlightState) -> Result<Allocated<Propellers>, ControlFault> {
        let [roll, pitch, yaw] = demand.torque.get::<torque::newton_meter>().into();
        let difference = Force::new::<force::newton>(yaw / self.arm.get::<length::meter>());
        Ok(Allocated {
            // More push on the left turns it to the right.
            actuators: Propellers {
                left: (demand.thrust + difference) / 2.0,
                right: (demand.thrust - difference) / 2.0,
            },
            // No actuator turns it about the other two axes, so all of that is missing.
            missing_torque: Vec3::forward_right_down::<torque::newton_meter>(roll, pitch, 0.0),
        })
    }

    fn max_course_rate(&self, _speed: Velocity, _height: Length) -> Result<AngularVelocity, ControlFault> {
        Ok(AngularVelocity::new::<angular_velocity::degree_per_second>(10.0))
    }
}
