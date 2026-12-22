//! The `strapdown` command-line tool. It has no commands yet.

use clap::Parser;

/// Inertial navigation from recorded IMU and GNSS data.
#[derive(Debug, Parser)]
#[command(name = "strapdown", version, arg_required_else_help = true)]
struct Arguments {}

fn main() {
    let Arguments {} = Arguments::parse();
}
