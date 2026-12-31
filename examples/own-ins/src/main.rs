//! An INS of one's own that prints its states, so that `same-bits.sh` can compare them between a desktop computer and
//! a Cortex-M7.
//!
//! Built for `thumbv7em-none-eabihf`, this writes over semihosting. Built for the host, it writes the same lines to the
//! standard output.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

mod run;
mod scale;

#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = String::new();
    run::run(&mut lines)
        .and_then(|()| scale::run(&mut lines))
        .map_err(|failure| failure.to_string())?;
    print!("{lines}");
    Ok(())
}

#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::run::{Failure, run};
    use super::scale;

    #[entry]
    fn main() -> ! {
        let done = hio::hstdout()
            .map_err(|()| Failure::Output)
            .and_then(|mut out| run(&mut out).and_then(|()| scale::run(&mut out)));
        if let (Err(failure), Ok(mut errors)) = (&done, hio::hstderr()) {
            writeln!(errors, "error: {failure}").ok();
        }
        debug::exit(if done.is_ok() {
            debug::EXIT_SUCCESS
        } else {
            debug::EXIT_FAILURE
        });
        loop {
            cortex_m::asm::wfi();
        }
    }
}
