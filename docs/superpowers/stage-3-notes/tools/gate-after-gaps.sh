#!/usr/bin/env bash
# As gate.sh, for branches that contain stage 2 (v2-stage-2-check 4f47185 or later). Logs in $1/target/gate/.
cd "$1" || exit 2
M=~/Code/strapdown-rs/.claude/worktrees/issue-253-34bc45
export CARGO_BUILD_JOBS=10 LIBCLANG_PATH=/usr/lib/llvm-21/lib BINDGEN_EXTRA_CLANG_ARGS="-I$(dirname "$(gcc -print-file-name=include/stddef.h)")"
mkdir -p target/gate; bad=0
step() { local name=$1; shift; if "$@" >"target/gate/$name.log" 2>&1; then echo "ok   $name $(grep -h '^test result' "target/gate/$name.log" | awk '{p+=$4; f+=$6} END {if (NR) print p" passed, "f" failed"}')"; else echo "FAIL $name"; bad=1; fi; }
step fmt cargo fmt-check
step lint cargo lint
step docs cargo docs
step test cargo test --workspace --release
step doc-codes env RUSTC_BOOTSTRAP=1 cargo test --doc --workspace
step uom-f32 cargo check -p strapdown --features uom/f32,uom/autoconvert
step thumb bash -c "$(grep -h 'thumbv7em-none-eabihf' .github/workflows/ci.yml | grep -o 'cargo build.*' | head -1)"
step no-c bash -c '! cargo tree --workspace -e normal,build --prefix none | grep -E "^(cc|cmake|bindgen) "'
step one-copy bash -c '! cargo tree --workspace --duplicates --depth 0 --prefix none | grep -E "^(estimate|nalgebra|regulate|orientate|uom) "'
step bench-fmt bash -c 'cd benchmarks && cargo fmt --check'
step bench-lint bash -c 'cd benchmarks && cargo clippy --locked --all-targets -- -D warnings'
step bench-test bash -c 'cd benchmarks && cargo test --locked --release'
step build bash -c 'cargo build --release -p strapdown-cli && cd benchmarks && cargo build --locked --release'
step bytes "$M/target/same_bytes/same_bytes.sh" target/release/strapdown benchmarks/target/release/strapdown-benchmarks "$M/target/same_bytes/inputs" "$M/target/recordings" target/now.txt
step same-bytes cmp target/now.txt "$M/target/same_bytes/base-after-gaps.txt"
exit $bad
