//! Whether strapdown calculates the same bits on a microcontroller as on a desktop computer.
//!
//! Built for `thumbv7em-none-eabihf`, this runs on an emulated Cortex-M7 and writes over semihosting. Built for the host,
//! it writes the same lines to the standard output. `just same-bits` runs both and compares them.

#![cfg_attr(target_os = "none", no_std)]
#![cfg_attr(target_os = "none", no_main)]

mod flight;

#[cfg(not(target_os = "none"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = String::new();
    flight::fly(&mut lines).map_err(|failure| failure.to_string())?;
    std::io::Write::write_all(&mut std::io::stdout().lock(), lines.as_bytes())?;
    Ok(())
}

#[cfg(target_os = "none")]
mod target {
    use core::fmt::Write;

    use cortex_m_rt::entry;
    use cortex_m_semihosting::{debug, hio};
    use panic_semihosting as _;

    use super::flight::{Failure, fly};

    #[entry]
    fn main() -> ! {
        let status = match run() {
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

    fn run() -> Result<(), Failure> {
        let mut out = hio::hstdout().map_err(|()| Failure::Output)?;
        fly(&mut out)
    }
}
