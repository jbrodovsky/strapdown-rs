#!/usr/bin/env bash
# Runs a program here and on an emulated Cortex-M7, and fails if a line differs. The Cortex-M7 runs it twice: with `f64`
# calculated in software, which is what the target does by default, and by its floating-point unit.
#
#     same-bits.sh                        the flight of this crate
#     same-bits.sh <what cargo builds>    another program, such as `--manifest-path ../mine/Cargo.toml --bin flight`
#
# The program prints a line for each step: what the step is called, then a name and a value for each state, with two
# spaces or more between them. `first_difference.py` then names the first step and the first state that differ.
#
# Needs qemu-system-arm and python3.
set -euo pipefail
here=$(dirname "$(realpath "$0")")

if (($# == 0)); then
    cd "$here/../.."
    set -- --locked -p strapdown-firmware
fi

target=thumbv7em-none-eabihf
# The flags of .cargo/config.toml have to be repeated, because those of a target replace them.
cortex_m7="target.$target.rustflags=['-C', 'target-cpu=cortex-m7', '-C', 'llvm-args=-enable-dfa-jump-thread=false']"
folder=${SAME_BITS_FOLDER:-${CARGO_TARGET_DIR:-target}/same-bits}
mkdir -p "$folder"

# Builds for the Cortex-M7 into the folder $1, with the other arguments for cargo, and prints the path of the program.
build() {
    local into=$1
    shift
    cargo "$@" --release --target "$target" --target-dir "$into" --message-format=json | python3 -c '
import json, sys
for line in sys.stdin:
    try:
        program = json.loads(line).get("executable")
    except ValueError:
        continue
    if program:
        print(program)
' | tail -n 1
}

emulate() {
    timeout 600 qemu-system-arm -machine mps2-an500 -nographic \
        -semihosting-config enable=on,target=native -kernel "$1"
}

cargo run --release "$@" >"$folder/host.txt"
cat "$folder/host.txt"

emulate "$(build "$folder/software" build "$@")" >"$folder/software.txt"
python3 "$here/first_difference.py" "$folder/host.txt" "$folder/software.txt"
echo "Cortex-M7, f64 in software: the same bits"

emulate "$(build "$folder/hardware" --config "$cortex_m7" build "$@")" >"$folder/hardware.txt"
python3 "$here/first_difference.py" "$folder/host.txt" "$folder/hardware.txt"
echo "Cortex-M7, f64 by the floating-point unit: the same bits"
