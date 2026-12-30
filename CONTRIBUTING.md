# Contributing

strapdown is in development on `main`, and version 1 is in `attic/`, where nothing is fixed any more. Read the
[design](docs/superpowers/specs/2026-12-21-strapdown-v2-design.md) first.

Please contact [James Brodovsky](mailto:jbrodovsky@temple.edu) before starting work.
Contributions are welcome; primary authorship remains with the original author. Report bugs and
ask for features by opening an issue.

For a change:

1. Branch from `main` and open the pull request into `main`.
2. Follow [AGENTS.md](AGENTS.md), which has the code rules and the commands CI runs. `just ci`
   runs all of them, and they must pass.
3. Add what a user will notice to `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).

## Releasing

The [`Publish`](.github/workflows/publish.yml) workflow uploads `strapdown`, `strapdown-physics` and `strapdown-cli` to
crates.io on `strapdown-v*` tags (all with the same version), and `strapdown-viewer` to PyPI on `viewer-v*` tags.
Only the first version of a new crate is published by hand.

### Rust crates (`strapdown-v*`)

1. In a pull request, set the new version in `Cargo.toml`, in `[workspace.package]` and for both crates in
   `[workspace.dependencies]`. Run `cargo check` here and in `benchmarks/`, so that both `Cargo.lock` files follow. Move
   the `## [Unreleased]` entries in `CHANGELOG.md` under `## [x.y.z] - date`. Every dependency has to be on crates.io, so
   release `estimate` first if this needs a new version of it.
2. Merge it, and wait for CI. To check the packages first, run the `Publish` workflow by hand from the Actions tab,
   selecting `main` (or the intended commit's branch). That runs all CI jobs, including one workspace-wide
   `cargo publish --workspace --dry-run --locked` that builds the packaged crates together, without credentials or
   uploads. It does not test crates.io permissions or the OIDC exchange.
3. Create a GitHub release with the new tag `strapdown-vx.y.z`, or push the tag. Tags without `strapdown-` are v1's.
4. The workflow runs CI, and checks that the tag, the manifests and the changelog agree. Then it waits: approve the
   `release` environment in the workflow run, and it publishes.

If it fails halfway, rerun the failed job on the same tag and commit: it queries the public crates.io index and passes
only the missing packages to Cargo together. Cargo orders them by dependency and waits for the index after each upload.
A yanked version also counts as already published. An HTTP failure or malformed response stops the retry before any
upload; if an upload succeeded but index propagation timed out, wait for the version to appear before retrying.
A version on crates.io can be yanked but never replaced, so fix a bad release with a new one; never move a published
tag. The publishing step uses `--no-verify` because the preceding CI
already built the packages from that commit, keeping dependency build scripts away from publishing credentials.

### Python viewer (`viewer-v*`)

`strapdown-viewer` in `viewer/` is versioned independently of the Rust crates and published to PyPI via Trusted
Publishing (`pypa/gh-action-pypi-publish`). PyPI trusts `publish.yml` in `jbrodovsky/strapdown-rs` with no GitHub
environment, so `publish-viewer` deliberately omits `environment:`.

1. In a pull request, set the new version in `viewer/pyproject.toml` and run `uv lock` in `viewer/` so `viewer/uv.lock`
   matches.
2. Merge it, and wait for CI. You can also run `Publish` via `workflow_dispatch` to dry-run building and checking the
   sdist and wheel (`viewer-dist` artifact) without uploading anything.
3. Create a GitHub release with the new tag `viewer-vx.y.z`, or push the tag.
4. The workflow runs CI, checks that the tag, `viewer/pyproject.toml` and `viewer/uv.lock` agree, builds and validates
   the sdist and wheel in a separate job without OIDC permissions, and then publishes them to PyPI with PEP 740
   attestations.

### Once, for the settings outside of the repository

1. crates.io can only trust a workflow with a crate that exists, so the first version of a new crate is published by hand:
   `just package` checks the packages and uploads nothing, and then `.github/publish-missing.sh` publishes what crates.io
   doesn't have yet, in the right order. It needs `jq` and a `cargo login`.
2. In the settings of each crate on crates.io, add a trusted publisher: owner `jbrodovsky`, repository `strapdown-rs`,
   workflow `publish.yml`, environment `release`. Then enable **require trusted publishing** for each.
3. In the repository's settings on GitHub, under Environments, make `release`. Use selected **tag** rules for
   `strapdown-v*`, and add a required reviewer. Disable administrator bypass if approvals must always apply. Preventing
   self-review needs another reviewer when James starts a release. The YAML names this environment but cannot create its
   protection rules; configure these before pushing a release tag. Also protect release tags from changes and deletion in
   repository rulesets.
4. Remove any obsolete repository `CARGO_TOKEN` secret, which version 1 published with, and revoke its token.
5. On PyPI, register a pending trusted publisher for `strapdown-viewer` with owner `jbrodovsky`, repository
   `strapdown-rs`, workflow `publish.yml`, and no environment. PyPI converts the pending publisher to a project
   publisher automatically on the first `viewer-v*` upload.

A successful dry run doesn't prove these settings; check them before approving the first run.

### References

The upstream references are [Cargo's publish command](https://doc.rust-lang.org/cargo/commands/cargo-publish.html),
[crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing), the
[authentication action](https://github.com/rust-lang/crates-io-auth-action),
[PyPI Trusted Publishers](https://docs.pypi.org/trusted-publishers/),
[gh-action-pypi-publish](https://github.com/pypa/gh-action-pypi-publish),
[GitHub environment protection](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments),
and the [January 2026 crates.io update](https://blog.rust-lang.org/2026/01/21/crates-io-development-update/), which
describes trusted-publishing-only mode and blocked triggers. The toolchain is pinned by `rust-toolchain.toml`;
workspace publishing supports unpublished dependencies in one dry run.

Contributions are dual licensed under MIT and Apache-2.0, as in the [README](README.md#license).
