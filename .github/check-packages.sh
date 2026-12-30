#!/usr/bin/env bash
# Check the archives made by the workspace publish dry run. Uploads nothing.
# Usage: check-packages.sh <target directory>
set -euo pipefail
cd "$(dirname "$0")/.."

target_dir=$(realpath "$1")
metadata=$(cargo metadata --no-deps --locked --format-version 1)
# A workspace's .cargo/config.toml is absent on docs.rs. Every published crate must
# request its own packaged header there.
if ! jq -e 'all(.packages[] | select(.publish != []);
  .metadata.docs.rs["rustdoc-args"] == ["--html-in-header", "katex-header.html"])' \
  <<<"$metadata" > /dev/null; then
  echo "error: a published crate is missing the docs.rs math renderer settings" >&2
  exit 1
fi
mapfile -t packages < <(jq -r '.packages[] | select(.publish != []) | "\(.name) \(.version)"' <<<"$metadata")
for package in "${packages[@]}"; do
  read -r name version <<<"$package"
  prefix="$name-$version"
  # Workspace publishing stages the archives in a temporary local registry.
  archive="$target_dir/package/tmp-registry/$prefix.crate"
  contents=$(tar -tzf "$archive")
  for required in README.md LICENSE-MIT LICENSE-APACHE katex-header.html; do
    if ! grep -Fxq "$prefix/$required" <<<"$contents"; then
      echo "error: $archive is missing $required" >&2
      exit 1
    fi
  done
  if grep -E '/(attic|benchmarks|data)/' <<<"$contents"; then
    echo "error: $archive contains files that must not be published" >&2
    exit 1
  fi
  # Check the actual payload, including both complete licences and the math renderer.
  for shared in LICENSE-MIT LICENSE-APACHE katex-header.html; do
    tar -xOf "$archive" "$prefix/$shared" | cmp - "$shared"
  done
  echo "Checked $archive"
done
