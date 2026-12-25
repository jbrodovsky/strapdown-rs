//! Links the bare-metal program: puts `memory.x` where the linker looks, and names the linker script of cortex-m-rt.

use std::error::Error;
use std::path::PathBuf;
use std::{env, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let mut out = std::io::stdout().lock();
    let mut tell = |line: &str| std::io::Write::write_all(&mut out, format!("cargo:{line}\n").as_bytes());
    tell("rerun-if-changed=memory.x")?;
    tell("rerun-if-changed=build.rs")?;
    if env::var("CARGO_CFG_TARGET_OS")? != "none" {
        return Ok(());
    }
    let folder = PathBuf::from(env::var("OUT_DIR")?);
    fs::copy("memory.x", folder.join("memory.x"))?;
    tell(&format!("rustc-link-search={}", folder.display()))?;
    tell("rustc-link-arg-bins=--nmagic")?;
    tell("rustc-link-arg-bins=-Tlink.x")?;
    Ok(())
}
