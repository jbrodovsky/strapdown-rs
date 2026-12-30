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
# The compiler's messages go to the terminal as they would without the JSON. Fails if cargo builds several programs.
build() {
    local into=$1
    shift
    cargo "$@" --release --target "$target" --target-dir "$into" --message-format=json-render-diagnostics | python3 -c '
import json, sys
programs = []
for line in sys.stdin:
    try:
        program = json.loads(line).get("executable")
    except (ValueError, AttributeError):
        continue
    if program and program not in programs:
        programs.append(program)
if len(programs) > 1:
    sys.exit("cargo built several programs. Name one with `--bin`:\n  " + "\n  ".join(programs))
print(*programs)
'
}

emulate() {
    if [[ ! -f $1 ]]; then
        echo "cargo built no program for the Cortex-M7" >&2
        return 1
    fi
    timeout 600 qemu-system-arm -machine mps2-an500 -nographic \
        -semihosting-config enable=on,target=native -kernel "$1"
}

cargo run --release "$@" >"$folder/host.txt"
cat "$folder/host.txt"

# Built on a line of its own, so that a build that fails ends the check here.
program=$(build "$folder/software" build "$@")
emulate "$program" >"$folder/software.txt"
python3 "$here/first_difference.py" "$folder/host.txt" "$folder/software.txt"
echo "Cortex-M7, f64 in software: the same bits"

program=$(build "$folder/hardware" --config "$cortex_m7" build "$@")
emulate "$program" >"$folder/hardware.txt"
python3 "$here/first_difference.py" "$folder/host.txt" "$folder/hardware.txt"
echo "Cortex-M7, f64 by the floating-point unit: the same bits"
