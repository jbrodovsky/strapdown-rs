//! A vehicle that takes down what it is told, and follows a script.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use strapdown::Micros;
use strapdown::uom::si::f64::{AngularVelocity, Length, Time, Velocity};
use strapdown::uom::si::velocity;
use strapdown_autopilot::{
    Allocated, AttitudeThrust, ControlFault, FlightState, Instruction, Manoeuvre, Manoeuvres, Progress, Request,
    Situation, TorqueThrust, Vehicle,
};

use crate::bench::{Bench, demo_mission};
use crate::stand_in::{StandIn, Word};

/// What a vehicle was told at one moment.
pub(crate) struct Told {
    pub(crate) manoeuvre: Manoeuvre,
    pub(crate) situation: Situation,
    /// How often its memory had been used before.
    pub(crate) memory: u32,
}

/// What a [`Listener`] was told, and what it says and wants in the place of a [`StandIn`].
#[derive(Default)]
pub(crate) struct Script {
    pub(crate) told: RefCell<Vec<Told>>,
    /// The speed on all lines, in m/s. The path refuses zero.
    pub(crate) speed: Cell<f64>,
    /// How far it has got. `None` is as far as a stand-in.
    pub(crate) progress: Cell<Option<Progress>>,
}

/// A [`StandIn`] that takes down what it is told, and follows a script.
#[derive(Clone)]
pub(crate) struct Listener {
    vehicle: StandIn,
    script: Rc<Script>,
}

impl Vehicle for Listener {
    type Command = Word;
    type Actuators = Word;

    fn attitude_and_thrust(
        &mut self,
        command: &Word,
        now: &FlightState,
        elapsed: Time,
    ) -> Result<AttitudeThrust, ControlFault> {
        self.vehicle.attitude_and_thrust(command, now, elapsed)
    }

    fn allocate(&mut self, demand: &TorqueThrust, now: &FlightState) -> Result<Allocated<Word>, ControlFault> {
        self.vehicle.allocate(demand, now)
    }

    fn max_course_rate(&self, speed: Velocity, height: Length) -> Result<AngularVelocity, ControlFault> {
        self.vehicle.max_course_rate(speed, height)
    }
}

impl Manoeuvres for Listener {
    type Memory = u32;

    fn fly(&self, manoeuvre: &Manoeuvre, now: &Situation, memory: &mut u32) -> (Instruction<Word, Word>, Progress) {
        self.script.told.borrow_mut().push(Told {
            manoeuvre: *manoeuvre,
            situation: *now,
            memory: *memory,
        });
        *memory = memory.saturating_add(1);
        let (instruction, progress) = self.vehicle.fly(manoeuvre, now, &mut ());
        let speed = Velocity::new::<velocity::meter_per_second>(self.script.speed.get());
        let instruction = match instruction {
            Instruction::Follow { leg, .. } => Instruction::Follow { leg, speed },
            other => other,
        };
        (instruction, self.script.progress.get().unwrap_or(progress))
    }

    fn check(&self, manoeuvre: &Manoeuvre) -> Result<(), ControlFault> {
        self.vehicle.check(manoeuvre)
    }
}

/// A bench with a [`Listener`] that has just been armed, and its script. It flies at 10 m/s.
pub(crate) fn listen() -> (Bench<Listener>, Rc<Script>) {
    let script = Rc::<Script>::default();
    script.speed.set(10.0);
    let listener = Listener {
        vehicle: StandIn::default(),
        script: Rc::clone(&script),
    };
    let mut bench = Bench::with(listener, Micros(500_000));
    bench.commander.load(demo_mission()).unwrap();
    bench.get_ready();
    bench.commander.request(Request::Arm).unwrap();
    (bench, script)
}
