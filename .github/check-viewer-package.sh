#!/usr/bin/env bash
# Check the sdist and wheel built for strapdown-viewer. Uploads nothing.
# Usage: check-viewer-package.sh <dist directory>
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 1 ]]; then
  echo "error: Usage: check-viewer-package.sh <dist directory>" >&2
  exit 1
fi
dist_dir=$(realpath "$1")

python3 - "$dist_dir" <<'PY'
import email.parser
import pathlib
import sys
import tarfile
import tomllib
import zipfile

dist_dir = pathlib.Path(sys.argv[1])
pyproject = tomllib.loads(pathlib.Path("viewer/pyproject.toml").read_text(encoding="utf-8"))
project = pyproject["project"]
name = project["name"]
version = project["version"]
normalized = name.replace("-", "_")

sdist_path = dist_dir / f"{normalized}-{version}.tar.gz"
wheel_path = dist_dir / f"{normalized}-{version}-py3-none-any.whl"
for path in (sdist_path, wheel_path):
    if not path.is_file():
        print(f"error: expected distribution {path.name} in {dist_dir}", file=sys.stderr)
        sys.exit(1)

extra = sorted(p.name for p in dist_dir.iterdir() if p not in (sdist_path, wheel_path))
if extra:
    print(f"error: unexpected files in {dist_dir}: {', '.join(extra)}", file=sys.stderr)
    sys.exit(1)

licenses = {
    filename: pathlib.Path(filename).read_bytes()
    for filename in ("LICENSE-MIT", "LICENSE-APACHE")
}
forbidden = ("/attic/", "/benchmarks/", "/data/")

with tarfile.open(sdist_path, "r:gz") as tar:
    names = tar.getnames()
    prefix = f"{normalized}-{version}"
    for required in ("README.md", "LICENSE-MIT", "LICENSE-APACHE", "pyproject.toml", "src/strapdown_viewer/__init__.py"):
        member = f"{prefix}/{required}"
        if member not in names:
            print(f"error: {sdist_path.name} is missing {member}", file=sys.stderr)
            sys.exit(1)
    for entry in names:
        if any(part in f"/{entry}" for part in forbidden):
            print(f"error: {sdist_path.name} contains {entry}, which must not be published", file=sys.stderr)
            sys.exit(1)
    for filename, expected in licenses.items():
        extracted = tar.extractfile(f"{prefix}/{filename}")
        if extracted is None or extracted.read() != expected:
            print(f"error: {sdist_path.name} has a different {filename} from the repository root", file=sys.stderr)
            sys.exit(1)
print(f"Checked {sdist_path}")

with zipfile.ZipFile(wheel_path, "r") as wheel:
    names = wheel.namelist()
    dist_info = f"{normalized}-{version}.dist-info"
    for required in (
        "strapdown_viewer/__init__.py",
        f"{dist_info}/METADATA",
        f"{dist_info}/licenses/LICENSE-MIT",
        f"{dist_info}/licenses/LICENSE-APACHE",
    ):
        if required not in names:
            print(f"error: {wheel_path.name} is missing {required}", file=sys.stderr)
            sys.exit(1)
    for entry in names:
        if any(part in f"/{entry}" for part in forbidden):
            print(f"error: {wheel_path.name} contains {entry}, which must not be published", file=sys.stderr)
            sys.exit(1)
    for filename, expected in licenses.items():
        if wheel.read(f"{dist_info}/licenses/{filename}") != expected:
            print(f"error: {wheel_path.name} has a different {filename} from the repository root", file=sys.stderr)
            sys.exit(1)
    metadata_raw = wheel.read(f"{dist_info}/METADATA").decode("utf-8")
    metadata = email.parser.Parser().parsestr(metadata_raw)
    if metadata.get("Name") != name or metadata.get("Version") != version:
        print(
            f"error: {wheel_path.name} METADATA says {metadata.get('Name')} {metadata.get('Version')}, "
            f"expected {name} {version}",
            file=sys.stderr,
        )
        sys.exit(1)
    if metadata.get("License-Expression") != project["license"]:
        print(
            f"error: {wheel_path.name} METADATA License-Expression is {metadata.get('License-Expression')!r}, "
            f"expected {project['license']!r}",
            file=sys.stderr,
        )
        sys.exit(1)
    if not metadata.get_payload().strip():
        print(f"error: {wheel_path.name} METADATA has no long description", file=sys.stderr)
        sys.exit(1)
print(f"Checked {wheel_path}")
PY
