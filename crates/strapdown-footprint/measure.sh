#!/usr/bin/env bash
# Builds the firmware of this crate for a Cortex-M7 with one, two and three INS, in `f64` and in `f32`, with and without
# a delayed horizon, and for several INS with a fix for all at once or one after the other. Runs each on an emulated one, and writes what each costs: footprint.json and footprint.md in
# target/footprint, or in the folder that is named. Fails if a number is over the budget, or off baseline.json by more
# than a few percent: with `--baseline` before the folder, it writes that file anew. Needs qemu-system-arm and python3.
set -euo pipefail
cd "$(dirname "$0")/../.."

target=thumbv7em-none-eabihf
# The flags of .cargo/config.toml have to be repeated, because those of a target replace them.
cortex_m7="target.$target.rustflags=['-C', 'target-cpu=cortex-m7', '-C', 'llvm-args=-enable-dfa-jump-thread=false']"
baseline=()
if [[ ${1-} == --baseline ]]; then
    baseline=(--baseline)
    shift
fi
folder=${1:-${CARGO_TARGET_DIR:-target}/footprint}
mkdir -p "$folder/runs"

build_and_run() {
    local name=$1 features=$2
    cargo --config "$cortex_m7" build --locked --profile firmware -p strapdown-footprint --target "$target" \
        --target-dir "$folder/build" --features "$features"
    cp "$folder/build/$target/firmware/strapdown-footprint" "$folder/runs/$name.elf"
    # With `-icount shift=0`, the clock of the emulated chip counts instructions.
    timeout 600 qemu-system-arm -machine mps2-an500 -nographic -icount shift=0 \
        -semihosting-config enable=on,target=native -kernel "$folder/runs/$name.elf" >"$folder/runs/$name.txt"
}

# Without navigation: what the measurement itself needs.
build_and_run none none
for imus in one two three; do
    for number in f64 f32; do
        for history in on-time delayed-horizon; do
            features=()
            [[ $imus == one ]] || features+=("$imus")
            [[ $number == f64 ]] || features+=(single)
            [[ $history == on-time ]] || features+=(delayed)
            build_and_run "$imus-$number-$history-at-once" "$(IFS=,; echo "${features[*]-}")"
            [[ $imus == one ]] || build_and_run "$imus-$number-$history-spread" "$(IFS=,; echo "${features[*]},spread")"
        done
    done
done

# The report is shown also if the numbers fail.
status=0
python3 crates/strapdown-footprint/report.py "$folder/runs" "$folder" ${baseline[@]+"${baseline[@]}"} || status=$?
cat "$folder/footprint.md"
exit "$status"
