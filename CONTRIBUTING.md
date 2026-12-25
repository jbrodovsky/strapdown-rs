# Contributing

strapdown v2 is in development on the `v2` branch; v1 lives on `main`. Read the
[design](docs/superpowers/specs/2026-12-21-strapdown-v2-design.md) first.

Please contact [James Brodovsky](mailto:jbrodovsky@temple.edu) before starting work.
Contributions are welcome; primary authorship remains with the original author. Report bugs and
ask for features by opening an issue, and say whether it is about v1 or v2.

For v2:

1. Branch from `v2` as `v2-<feature>` and open the pull request into `v2`.
2. Follow [AGENTS.md](AGENTS.md), which has the code rules and the commands CI runs. `just ci`
   runs all of them, and they must pass.
3. Add what a user will notice to `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md).

## Releasing

The [`Publish`](.github/workflows/publish.yml) workflow uploads `strapdown`, `strapdown-physics` and `strapdown-cli` to
crates.io, all with the same version. Nothing is published from a desktop.

1. In a pull request, set the new version in `Cargo.toml`, in `[workspace.package]` and for both crates in
   `[workspace.dependencies]`. Run `cargo check` here and in `benchmarks/`, so that both `Cargo.lock` files follow. Move
   the `## [Unreleased]` entries in `CHANGELOG.md` under `## [x.y.z] - date`. Every dependency has to be on crates.io, so
   release `estimate` first if this needs a new version of it.
2. Merge it, and wait for CI. To check the packages first, run the `Publish` workflow by hand from the Actions tab. That
   never uploads.
3. Create a GitHub release with the new tag `strapdown-vx.y.z`, or push the tag. Tags without `strapdown-` are v1's.
4. The workflow runs CI, and checks that the tag, the manifests and the changelog agree. Then it waits: approve the
   `release` environment in the workflow run, and it publishes.

If it fails halfway, run the failed job again: it publishes only the crates that are missing. A version on crates.io can
be yanked but never replaced, so fix a bad release with a new one.

### Once, before the first release

1. In the repository's settings on GitHub, under Environments, make `release`. Limit it to the tags `strapdown-v*` and
   `v*`, and add a required reviewer.
2. crates.io can only trust a workflow with a crate that exists, so a new crate needs a token once. Make one on crates.io
   that may publish new crates and expires in a few days, and save it as the secret `NEW_CRATES_TOKEN` of the `release`
   environment.
3. Release as above. Then delete the secret and revoke the token. In the settings of each crate on crates.io, add a
   trusted publisher: owner `jbrodovsky`, repository `strapdown-rs`, workflow `publish.yml`, environment `release`.

Contributions are dual licensed under MIT and Apache-2.0, as in the [README](README.md#license).
