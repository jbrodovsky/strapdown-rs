#!/usr/bin/env bash
# Fails unless the tag, viewer/pyproject.toml and viewer/uv.lock name the same version of strapdown-viewer.
#
# Usage: check-viewer-release.sh viewer-v0.1.0
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 || $1 != viewer-v* ]]; then
  echo "::error::Usage: check-viewer-release.sh viewer-v<version>"
  exit 1
fi
version=${1#viewer-v}
if [ -z "$version" ]; then
  echo "::error::Usage: check-viewer-release.sh viewer-v<version>"
  exit 1
fi

python3 - "$1" "$version" <<'PY'
import pathlib
import sys
import tomllib

tag, expected = sys.argv[1], sys.argv[2]

pyproject = tomllib.loads(pathlib.Path("viewer/pyproject.toml").read_text(encoding="utf-8"))
project = pyproject.get("project", {})
name = project.get("name")
version = project.get("version")
if name != "strapdown-viewer":
    print(f"::error::viewer/pyproject.toml names {name!r}, expected 'strapdown-viewer'.")
    sys.exit(1)
if version != expected:
    print(f"::error::The tag is {tag}, but viewer/pyproject.toml says {version}.")
    sys.exit(1)

lock = tomllib.loads(pathlib.Path("viewer/uv.lock").read_text(encoding="utf-8"))
locked = [pkg.get("version") for pkg in lock.get("package", []) if pkg.get("name") == "strapdown-viewer"]
if locked != [expected]:
    print(f"::error::The tag is {tag}, but viewer/uv.lock has strapdown-viewer versions {locked!r}.")
    sys.exit(1)
PY
