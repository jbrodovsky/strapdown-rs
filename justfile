# The task runner. `just ci` runs every job of .github/workflows/ci.yml; keep the two in sync. The recipes have the same
# names as in estimate, regulate and orientate.
#
# Don't export RUSTFLAGS or RUSTDOCFLAGS here, as those do: they would replace the flags in .cargo/config.toml, and one
# of those works around a compiler bug.

# List recipes.
default:
    @just --list

# Every CI job, in order.
ci: fmt deny clippy test rustdoc user-guide bare-metal same-bits footprint no-c package benchmarks viewer release-check

# Release script regressions with fake Cargo and registry responses; never uploads.
release-check:
    bash -n .github/check-release.sh .github/publish-missing.sh .github/check-viewer-release.sh .github/check-viewer-package.sh
    python3 -m unittest discover -s .github/tests

# rustfmt: check formatting.
fmt:
    cargo fmt --all --check

# Apply formatting, in benchmarks/ and viewer/ too (not a CI job; the fix for a failing `fmt`).
fmt-fix:
    cargo fmt --all
    cd benchmarks && cargo fmt
    cd viewer && uv run ruff format

# Rules and reasons are in deny.toml. Needs `cargo install cargo-deny`.
# dependencies: no GPL, LGPL or AGPL, crates.io sources only, one copy of the shared crates.
deny:
    cargo deny --locked check bans licenses sources
    cargo deny --locked --manifest-path benchmarks/Cargo.toml --config deny.toml check licenses
    cargo deny --locked --manifest-path examples/own-ins/Cargo.toml --config deny.toml check bans licenses sources

# Not in `just ci`: the Audit workflow runs it weekly and when dependencies change.
# Security advisories, yanked versions and unmaintained direct dependencies.
audit:
    cargo deny --locked check advisories
    cargo deny --locked --manifest-path benchmarks/Cargo.toml --config deny.toml check advisories

# clippy
clippy:
    cargo clippy --workspace --all-targets -- -D warnings

# The reason for each command is in ci.yml.
# test (unit tests, consistency tests and doctests), with overflow checks
test:
    cargo metadata --locked --format-version 1 > /dev/null
    CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true cargo test --workspace --release
    RUSTC_BOOTSTRAP=1 cargo test --doc --workspace
    cargo check -p strapdown --features uom/f32,uom/autoconvert

# examples: run every program that the user guide quotes (not a CI job).
examples:
    cargo build --release -p strapdown-examples --examples
    for file in crates/strapdown-examples/examples/*.rs; do cargo run --quiet --release -p strapdown-examples --example "$(basename "$file" .rs)" || exit 1; done

# Redraw the examples' figures in docs/figures (not a CI job). Commit what changes.
figures:
    cargo build --release -p strapdown-examples --examples
    for file in crates/strapdown-examples/examples/*.rs; do cargo run --quiet --release -p strapdown-examples --example "$(basename "$file" .rs)" -- --figure > /dev/null || exit 1; done

# rustdoc
rustdoc:
    cargo doc --workspace --no-deps

# user guide (mkdocs), strict build.
user-guide:
    uvx --with-requirements docs/requirements.txt mkdocs build --strict

# Not a CI job. Opening site/index.html directly doesn't work: the pages link to directories, which only a server turns
# into pages. `just serve 8123` picks another port. The pages quote the examples and configs, so those are watched too.
# Serve the user guide at http://localhost:8000/strapdown-rs/, rebuilding on save.
serve port="8000":
    uvx --with-requirements docs/requirements.txt mkdocs serve --livereload --dev-addr localhost:{{port}} --watch crates/strapdown-examples --watch examples

# bare metal (thumbv7em-none-eabihf): any use of std in the no_std crates fails to build.
bare-metal:
    cargo build -p strapdown -p strapdown-physics --target thumbv7em-none-eabihf

# Needs qemu-system-arm: `apt install qemu-system-arm` on Debian and Ubuntu.
# same-bits: one flight on an emulated Cortex-M7 and here, with every bit the same, and then a crate from outside.
same-bits:
    crates/strapdown-firmware/same-bits.sh
    cargo fmt --check --manifest-path examples/own-ins/Cargo.toml
    cargo clippy --locked --manifest-path examples/own-ins/Cargo.toml -- -D warnings
    crates/strapdown-firmware/same-bits.sh --locked --manifest-path examples/own-ins/Cargo.toml

# Needs qemu-system-arm and python3.
# footprint: flash, RAM, stack and instructions of one to three INS on an emulated Cortex-M7, into target/footprint.
footprint:
    crates/strapdown-footprint/measure.sh

# footprint-baseline: the same, but writes crates/strapdown-footprint/baseline.json anew, for a change that is meant to cost or to save.
footprint-baseline:
    crates/strapdown-footprint/measure.sh --baseline

# no C toolchain: fails if a dependency builds or binds C code.
no-c:
    #!/usr/bin/env bash
    set -euo pipefail
    tree=$(cargo tree --workspace -e normal,build --prefix none)
    if grep -E '^(cc|cmake|bindgen) ' <<<"$tree"; then
        echo "error: a dependency needs a C toolchain" >&2
        exit 1
    fi

# package: builds each crate as crates.io would get it, and uploads nothing.
#
# In a new folder each time: cargo takes a crate that it built here before for the same one, as long as its version is, and would
# check the other crates against the old code.
package:
    #!/usr/bin/env bash
    set -euo pipefail
    folder=$(mktemp -d)
    trap 'rm -rf "$folder"' EXIT
    cargo publish --workspace --dry-run --locked --allow-dirty --target-dir "$folder"
    bash .github/check-packages.sh "$folder"

# Needs a C++17 compiler and libclang (AGENTS.md, "Commands").
# benchmarks: format, lint and test the separate workspace in benchmarks/.
benchmarks:
    cd benchmarks && cargo fmt --check
    cd benchmarks && cargo clippy --locked --all-targets -- -D warnings
    cd benchmarks && cargo test --locked --release

# The tests read logs that the commands here write, so they notice a change of the format.
# viewer: format, lint, licenses and tests of the Python package in viewer/. Needs uv.
viewer:
    cargo run --release -p strapdown-cli -- import --from table --stamps start --fix-offset-s 0.805 crates/strapdown-cli/tests/fixtures/test_data.csv -o target/test_data.mcap
    cargo run --release -p strapdown-cli -- replay examples/replay.toml
    cd viewer && uv run --locked ruff format --check
    cd viewer && uv run --locked ruff check
    cd viewer && uv run --locked --with pip-licenses==5.5.0 pip-licenses --allow-only="0BSD;Apache-2.0;Apache-2.0 OR BSD-2-Clause;BSD License;BSD-2-Clause;BSD-3-Clause;BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0;MIT;MIT License;MIT OR Apache-2.0;MIT-CMU;PSF-2.0"
    cd viewer && uv run --locked pytest
    folder=$(mktemp -d) && trap 'rm -rf "$folder"' EXIT && (cd viewer && uv build --no-create-gitignore --out-dir "$folder") && bash .github/check-viewer-package.sh "$folder"

# Not a CI job. `just view flight.mcap --follow` shows a log while it is written.
# Show a log in the Rerun viewer.
view *arguments:
    uv run --project viewer strapdown-view {{arguments}}
