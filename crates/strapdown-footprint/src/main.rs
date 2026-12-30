//! What the navigation of strapdown costs on a Cortex-M7.
//!
//! A vehicle stands still for 5 s. Its IMUs, a GNSS receiver, a barometer and a magnetometer measure, and the INS
//! navigates by them, without the simulator. The features of the crate choose one, two or three INS or none, `f32` or
//! `f64` for the error state, whether each waits for late measurements, and whether several take in a fix one after the
//! other. So one build is one firmware, and its file says
//! how much flash and static RAM that needs.
//!
//! Built for `thumbv7em-none-eabihf`, this runs on an emulated Cortex-M7 and writes over semihosting: the bytes of
//! the navigation, how far the stack was used to start it and to step it, and how many instructions a step took.
//! `measure.sh` builds and runs every combination and writes the report. Built for the host, it only checks that the
//! navigation runs and fuses every sensor.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

mod navigator;
mod rest;

use core::fmt::{self, Write};

use strapdown::NavError;

use crate::navigator::{Fused, IMUS, Navigation, SIZES, build, handle, join, name, slots};
use crate::rest::{Measured, Rest, STEPS};

/// Why there are no numbers.
#[derive(Debug)]
enum Failure {
    /// The navigation failed.
    #[cfg(not(target_os = "none"))]
    Navigation(NavError),
    /// The navigation failed. The words of a `NavError` have numbers in them, and writing those would be a tenth of the
    /// binary, so the microcontroller doesn't keep it.
    #[cfg(target_os = "none")]
    Navigation,
    /// The numbers could not be written.
    Output,
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(target_os = "none")]
            Self::Navigation => write!(formatter, "the navigation failed: the same run on the host says why"),
            #[cfg(not(target_os = "none"))]
            Self::Navigation(cause) => write!(formatter, "the navigation failed: {cause}"),
            Self::Output => write!(formatter, "the output failed"),
        }
    }
}

impl From<NavError> for Failure {
    #[cfg(not(target_os = "none"))]
    fn from(cause: NavError) -> Self {
        Self::Navigation(cause)
    }

    #[cfg(target_os = "none")]
    fn from(_: NavError) -> Self {
        Self::Navigation
    }
}

impl From<fmt::Error> for Failure {
    fn from(_: fmt::Error) -> Self {
        Self::Output
    }
}

/// What measures the run: a Cortex-M7 can, and the host can't.
trait Probe {
    /// Marks the stack as unused from here on down.
    fn mark_stack(&mut self);
    /// How many bytes of the stack were in use at the mark: the frames of the callers, which hold the navigation.
    fn stack_held(&mut self) -> Option<u32>;
    /// How many bytes of the stack were used below the mark.
    fn stack_used(&mut self) -> Option<u32>;
    /// Starts the clock of one step.
    fn start_step(&mut self);
    /// How long the step took, in ticks of the clock.
    fn end_step(&mut self) -> u32;
    /// How many ticks of the clock a known number of instructions takes: the ticks, then the instructions.
    fn clock(&mut self) -> Option<(u32, u32)>;
}

/// The ticks of the steps: of all, and of those with a GNSS fix.
#[derive(Default)]
struct Ticks {
    all: Sum,
    with_fix: Sum,
}

/// How many, how much together, and the most.
#[derive(Default)]
struct Sum {
    count: u32,
    total: u64,
    most: u32,
}

impl Sum {
    fn add(&mut self, ticks: u32) {
        self.count = self.count.saturating_add(1);
        self.total = self.total.saturating_add(u64::from(ticks));
        self.most = self.most.max(ticks);
    }
}

/// One step: all that the sensors measured in it. Never inlined, so that the stack it needs can be measured apart.
#[inline(never)]
fn step(navigation: &mut Navigation<'_>, measured: &Measured, fused: &mut Fused) -> Result<(), NavError> {
    for event in measured.events.iter().flatten() {
        handle(navigation, event, fused)?;
    }
    Ok(())
}

/// Starts the navigation, steps it, and writes what `probe` measured.
fn run(out: &mut impl Write, probe: &mut impl Probe) -> Result<(), Failure> {
    let (imus, number, history, fixes) = name();
    writeln!(out, "configuration {imus} {number} {history} {fixes}")?;
    writeln!(out, "bytes ins {}", SIZES.0)?;
    writeln!(out, "bytes navigation {}", SIZES.1)?;
    let mut rest = Rest::new()?;
    // Each INS stays here, as in the statics of a firmware, and is no part of the stack that is measured.
    let mut slots = slots();
    probe.mark_stack();
    write_stack(out, "held", probe.stack_held())?;
    build(&mut slots, &rest.start())?;
    let mut navigation = join(&mut slots)?;
    write_stack(out, "start", probe.stack_used())?;
    let mut fused = [0; 4];
    let mut ticks = Ticks::default();
    probe.mark_stack();
    for _ in 0..STEPS {
        let measured = rest.next(IMUS)?;
        probe.start_step();
        step(&mut navigation, &measured, &mut fused)?;
        let taken = probe.end_step();
        ticks.all.add(taken);
        if measured.has_fix {
            ticks.with_fix.add(taken);
        }
    }
    write_stack(out, "step", probe.stack_used())?;
    write_ticks(out, &ticks, probe.clock())?;
    writeln!(out, "fused {} {} {} {}", fused[0], fused[1], fused[2], fused[3])?;
    if fused.contains(&0) {
        return Err(NavError::Invalid {
            what: "sensors: the filter fused nothing of one of them",
        }
        .into());
    }
    Ok(())
}

fn write_stack(out: &mut impl Write, of: &str, used: Option<u32>) -> fmt::Result {
    used.map_or(Ok(()), |bytes| writeln!(out, "stack {of} {bytes}"))
}

/// Writes how long the steps took, in ticks of the clock, and how many instructions that many ticks are.
fn write_ticks(out: &mut impl Write, ticks: &Ticks, clock: Option<(u32, u32)>) -> fmt::Result {
    let Some((clock_ticks, instructions)) = clock else {
        return Ok(());
    };
    writeln!(out, "clock {clock_ticks} {instructions}")?;
    for (name, sum) in [("all", &ticks.all), ("fix", &ticks.with_fix)] {
        writeln!(out, "ticks {name} {} {} {}", sum.count, sum.total, sum.most)?;
    }
    Ok(())
}

#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// The host measures nothing.
    struct Nothing;

    impl Probe for Nothing {
        fn mark_stack(&mut self) {}

        fn stack_held(&mut self) -> Option<u32> {
            None
        }

        fn stack_used(&mut self) -> Option<u32> {
            None
        }

        fn start_step(&mut self) {}

        fn end_step(&mut self) -> u32 {
            0
        }

        fn clock(&mut self) -> Option<(u32, u32)> {
            None
        }
    }

    let mut lines = String::new();
    run(&mut lines, &mut Nothing).map_err(|failure| failure.to_string())?;
    std::io::Write::write_all(&mut std::io::stdout().lock(), lines.as_bytes())?;
    Ok(())
}

#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m::peripheral::SYST;
    use cortex_m::peripheral::syst::SystClkSource;
    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::{Failure, Probe, run};

    /// SysTick counts down from this: it has 24 bits.
    const RELOAD: u32 = 0x00FF_FFFF;
    /// How often the loop of known length turns.
    const TURNS: u32 = 1_000_000;
    /// The instructions of one turn of `cortex_m::asm::delay`: a `subs` and a `bne`.
    const INSTRUCTIONS_PER_TURN: u32 = 2;

    /// The stack and SysTick of the Cortex-M7.
    ///
    /// With `-icount shift=0`, QEMU moves SysTick on with every instruction, so its ticks count instructions. How many
    /// each tick is, a loop of known length shows. A step must take fewer than the 16 million ticks of the counter.
    struct Target {
        /// The bytes of the stack that were in use at the mark.
        marked: u32,
        /// SysTick when the step started.
        started: u32,
    }

    impl Probe for Target {
        fn mark_stack(&mut self) {
            self.marked = cortex_m_stack::current_stack_in_use();
            cortex_m_stack::repaint_stack();
        }

        fn stack_held(&mut self) -> Option<u32> {
            Some(self.marked)
        }

        fn stack_used(&mut self) -> Option<u32> {
            let untouched = cortex_m_stack::stack_painted();
            let deepest = cortex_m_stack::stack_size().saturating_sub(untouched);
            Some(deepest.saturating_sub(self.marked))
        }

        fn start_step(&mut self) {
            self.started = SYST::get_current();
        }

        fn end_step(&mut self) -> u32 {
            self.started.wrapping_sub(SYST::get_current()) & RELOAD
        }

        fn clock(&mut self) -> Option<(u32, u32)> {
            self.start_step();
            cortex_m::asm::delay(TURNS);
            Some((self.end_step(), TURNS.saturating_mul(INSTRUCTIONS_PER_TURN)))
        }
    }

    #[entry]
    fn main() -> ! {
        let status = match measure() {
            Ok(()) => debug::EXIT_SUCCESS,
            Err(failure) => {
                if let Ok(mut out) = hio::hstderr() {
                    writeln!(out, "error: {failure}").ok();
                }
                debug::EXIT_FAILURE
            }
        };
        debug::exit(status);
        loop {
            cortex_m::asm::wfi();
        }
    }

    fn measure() -> Result<(), Failure> {
        let mut out = hio::hstdout().map_err(|()| Failure::Output)?;
        let mut clock = cortex_m::Peripherals::take().ok_or(Failure::Output)?.SYST;
        clock.set_clock_source(SystClkSource::Core);
        clock.set_reload(RELOAD);
        clock.clear_current();
        clock.enable_counter();
        let mut target = Target { marked: 0, started: 0 };
        run(&mut out, &mut target)
    }
}
