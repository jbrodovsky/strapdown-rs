#!/usr/bin/env bash
# Fails unless the tag, every published crate and the changelog name the same version.
#
# Usage: check-release.sh strapdown-v0.1.0
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $1 != strapdown-v* ]]; then
  echo "::error::The tag is $1, but it must begin with strapdown-v."
  exit 1
fi
version=${1#strapdown-v}
other=$(cargo metadata --no-deps --locked --format-version 1 \
  | jq -r --arg version "$version" \
    '.packages[] | select(.publish != [] and .version != $version) | "\(.name) \(.version)"')
if [ -n "$other" ]; then
  echo "::error::The tag is $1, but Cargo.toml says: $other"
  exit 1
fi
if ! grep -qF "## [$version] - " CHANGELOG.md; then
  echo "::error::CHANGELOG.md has no dated section for $version."
  exit 1
fi
