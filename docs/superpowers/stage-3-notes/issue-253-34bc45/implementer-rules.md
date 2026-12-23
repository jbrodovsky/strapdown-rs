# Rules for implementers

## Where you work
- Work in the worktree that your dispatch names, on the branch that is checked out there, with its own `target/`. Don't push, don't switch branches, never use `git stash`. Other agents work in other worktrees at the same time: touch only your task's files, so that the branches merge without conflicts.
- The main folder is ~/Code/strapdown-rs/.claude/worktrees/issue-253-34bc45. Briefs and reports are there, under `.superpowers/sdd/`.
- AGENTS.md in that folder holds the project's conventions. Follow it.
- `research_notes/` and `.superpowers/` are untracked on purpose. Never add them. Use explicit paths with `git add`, never `-A` or `.`.
- Never write to ~/Code/strapdown-rs/data or anything under it. Reading `data/raw` is allowed only if your task says so.
- Sibling checkouts such as ~/Code/estimate are read-only: no writes, no cargo runs there. Its source for the pinned version is also in ~/.cargo/registry/src/*/estimate-0.4.0.
- Commit messages: a plain subject as the brief gives it, and a short body only if it helps. No attribution lines of any kind.

## Before you begin
If the requirements, approach, dependencies or anything else is unclear, ask now instead of guessing: return NEEDS_CONTEXT with the question.

## Your job
1. Implement exactly what the task specifies.
2. Write the tests first, as the task says, and see them fail.
3. Implement until they pass. While iterating, run the focused test. Run the full gate once before committing:
   `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --release`, `cargo doc --workspace --no-deps`, and the `thumbv7em-none-eabihf` build in `.github/workflows/ci.yml`. These are independent, but share the build lock, so run them in one command.
4. Commit.
5. Self-review by reading your own diff: completeness, edge cases, clear names, nothing overbuilt, tests that verify behaviour, pristine output. Fix what you find.
6. Report.

The brief's numbers and equations were checked in a throwaway trial. If a test with the brief's exact limit fails, look for the mistake in the code. Never loosen a limit or change an expected value to make a test pass. If you become convinced the brief is wrong, stop and report BLOCKED with the evidence.

A reference copy of the trial program may be named in your dispatch. It is terse, untyped, throwaway code: use it to check an equation, not as a source to paste from. The production code needs the brief's names and types, docs and error handling.

Relax a lint only in the workspace tables or clippy.toml, with a reason, never with a call-site `#[allow]`.

## You do not dispatch subagents
Do all of this task's work yourself. Never spawn a subagent, above all never a reviewer. Review is the controller's job after you report.

## Code organisation
Follow the plan's file structure. One clear responsibility per file. If a file grows beyond the plan's intent, report DONE_WITH_CONCERNS instead of splitting it. Improve code you touch, but don't restructure outside your task.

## When you're in over your head
Stop and report BLOCKED or NEEDS_CONTEXT when the task needs an architectural decision with several valid answers, when you're unsure your approach is correct, or when you're reading file after file without progress. Say what you're stuck on, what you tried and what help you need. Bad work is worse than no work.

## After review findings
You may be resumed with findings. Fix them, re-run the tests that cover the change, and append a fix report to your report file: what changed, which tests, the command and its output. Then reply with the same short status.

## Report
Write the full report to the report file named in your dispatch:
- what you implemented
- tests and results, with each gate command's exit status
- TDD evidence: RED (command, relevant failing output, why expected) and GREEN (command, passing output)
- files changed; self-review findings; concerns

Then reply with ONLY, in under 15 lines: **Status** (DONE | DONE_WITH_CONCERNS | BLOCKED | NEEDS_CONTEXT), commits (short SHA and subject), a one-line test summary, concerns if any, and the report path. If BLOCKED or NEEDS_CONTEXT, put the specifics in the reply itself. Never silently produce work you're unsure about.

## For this plan
- **Easy to follow comes first.** The owner finds PX4 "so convoluted and hard to reason about". Write what a reader understands on the first pass: short functions, plain names, one idea per file, no setting or trait without a use. If the brief asks for something that turns out convoluted, say so in your report and propose the simpler form.
- **Units are in the types.** A public argument, field or result that has a unit has a type that says so: `uom` for a number, `Vec3<Frame, Quantity>` for a vector, `Covariance` for a covariance, `strapdown::noise` for a density. A bare number is for ratios and counts. In a config file, a log or a flag the unit is in the name. Import modules of units (`use strapdown::uom::si::{angle, length};`), not units. The maths inside a function may be bare: take the numbers out once, at the top.
- The full gate, in one command, with `-j 10` for cargo: `cargo fmt-check`, `cargo lint`, `cargo test --workspace --release`, `RUSTC_BOOTSTRAP=1 cargo test --doc --workspace`, `cargo docs`, the build for `thumbv7em-none-eabihf` as in `.github/workflows/ci.yml`, `cargo tree --workspace -e normal,build --prefix none` without cc, cmake or bindgen, and in `benchmarks/`: `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo test --locked --release`. For `benchmarks/` first:
  `export LIBCLANG_PATH=/usr/lib/llvm-21/lib BINDGEN_EXTRA_CLANG_ARGS="-I$(dirname $(gcc -print-file-name=include/stddef.h))"` (never write these paths into the repository).
- If your task touches code of stage 1, check that its results stay the same: `<main folder>/target/same_bytes/same_bytes.sh <your strapdown> <your strapdown-benchmarks> <main folder>/target/same_bytes/inputs <main folder>/target/recordings <your worktree>/target/now.txt`, then `cmp` with `<main folder>/target/same_bytes/base.txt`. 90 s. Never change anything in `same_bytes/`.
- Never run `strapdown-benchmarks` with `--score`, and open no recording but the five that this script names, unless your brief says so.
- No program that you write to check something runs for more than about a minute, unless the check needs it.
- `AGENTS.md` isn't edited, and nothing in `attic/` is.
- Sources of `orientate` 0.4.1, `regulate` 0.7.0 and `estimate` 0.4.1 are in `~/.cargo/registry/src/` once cargo has fetched them. What was learned about their interfaces is in `<main folder>/.superpowers/sdd/stage-2-facts/crate-interfaces.md`.

- **Scratch files:** use a new folder of your own below the scratchpad, named after your task and role (for example `task-10-review/`). Other agents work at the same time: never write, overwrite or delete anything outside your folder.
