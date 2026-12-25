#!/usr/bin/env bash
# Runs the flight of this crate here and on an emulated Cortex-M7, and fails if a line differs. The Cortex-M7 runs it
# twice: with `f64` calculated in software, which is what the target does by default, and by its floating-point unit.
set -euo pipefail
cd "$(dirname "$0")/../.."

target=thumbv7em-none-eabihf
# The flags of .cargo/config.toml have to be repeated, because those of a target replace them.
cortex_m7="target.$target.rustflags=['-C', 'target-cpu=cortex-m7', '-C', 'llvm-args=-enable-dfa-jump-thread=false']"
folder=${CARGO_TARGET_DIR:-target}/same-bits
mkdir -p "$folder"

emulate() {
    timeout 600 qemu-system-arm -machine mps2-an500 -nographic \
        -semihosting-config enable=on,target=native -kernel "$1"
}

cargo run --locked --release -p strapdown-firmware >"$folder/host.txt"
cat "$folder/host.txt"

cargo build --locked --release -p strapdown-firmware --target "$target" --target-dir "$folder/software"
emulate "$folder/software/$target/release/strapdown-firmware" >"$folder/software.txt"
diff -u "$folder/host.txt" "$folder/software.txt"
echo "Cortex-M7, f64 in software: the same bits"

cargo --config "$cortex_m7" build --locked --release -p strapdown-firmware --target "$target" --target-dir "$folder/hardware"
emulate "$folder/hardware/$target/release/strapdown-firmware" >"$folder/hardware.txt"
diff -u "$folder/host.txt" "$folder/hardware.txt"
echo "Cortex-M7, f64 by the floating-point unit: the same bits"
