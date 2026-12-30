#!/usr/bin/env bash
# Publishes the crates of the workspace whose version is not on crates.io yet, in the order in which they need each other.
# Arguments go to `cargo publish`: with `--dry-run`, it uploads nothing.
set -euo pipefail
cd "$(dirname "$0")/.."

crates=$(cargo metadata --no-deps --locked --format-version 1 \
  | jq -r '.packages[] | select(.publish != []) | "\(.name) \(.version)"')
index=$(mktemp)
trap 'rm -f "$index"' EXIT
missing=()
while read -r name version; do
  # The path in the index for names of four characters and more, which all of ours have.
  url="https://index.crates.io/${name:0:2}/${name:2:2}/$name"
  status=$(curl --silent --show-error --retry 3 --output "$index" --write-out '%{http_code}' "$url")
  case $status in
    200) ;;
    404) : > "$index" ;;
    *) echo "::error::crates.io answered $status for $name"; exit 1 ;;
  esac
  # Keep parsing separate from the conditional: an invalid response must stop the run, not be treated as a missing version.
  published=$(jq --slurp --arg version "$version" 'any(.[]; .vers == $version)' "$index")
  if [ "$published" = true ]; then
    echo "$name $version is on crates.io already."
  else
    missing+=(--package "$name")
  fi
done <<<"$crates"

if [ ${#missing[@]} -eq 0 ]; then
  echo "Nothing is left to publish."
  exit 0
fi
# CI has built these packages from the same commit. Without a second build, no code of a dependency runs beside the token.
cargo publish --locked --no-verify "${missing[@]}" "$@"
