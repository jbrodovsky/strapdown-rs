#!/usr/bin/env bash
# Fails unless the tag, every published crate and the changelog name the same version.
#
# Usage: check-release.sh strapdown-v0.7.0
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 || $1 != strapdown-v* ]]; then
  echo "::error::Usage: check-release.sh strapdown-v<version>"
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
if ! awk -v heading="## [$version] - " \
  'index($0, heading) == 1 && substr($0, length(heading) + 1) ~ /^[0-9]{4}-[0-9]{2}-[0-9]{2}$/ { found = 1 } END { exit !found }' CHANGELOG.md; then
  echo "::error::CHANGELOG.md has no dated section for $version."
  exit 1
fi
