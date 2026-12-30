"""Exercise the release scripts without credentials, network access or real Cargo."""

import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path


class ReleaseScripts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        scripts = self.root / ".github"
        scripts.mkdir()
        for name in ("check-release.sh", "publish-missing.sh"):
            shutil.copy(Path(__file__).resolve().parents[1] / name, scripts / name)
        binary = self.root / "bin"
        binary.mkdir()
        self.environment = dict(
            os.environ, PATH=f"{binary}:{os.environ['PATH']}", FIXTURE=str(self.root)
        )
        self.command(
            binary / "cargo",
            """#!/usr/bin/env python3
import os, pathlib, sys
root = pathlib.Path(os.environ["FIXTURE"])
if sys.argv[1] == "metadata":
    print((root / "metadata.json").read_text())
else:
    with (root / "uploads").open("a") as output:
        output.write(" ".join(sys.argv[1:]) + "\\n")
""",
        )
        self.command(
            binary / "curl",
            """#!/usr/bin/env python3
import json, os, pathlib, sys
root = pathlib.Path(os.environ["FIXTURE"])
name = sys.argv[-1].rsplit("/", 1)[-1]
status, body = json.loads((root / "registry.json").read_text())[name]
pathlib.Path(sys.argv[sys.argv.index("--output") + 1]).write_text(body)
print(status, end="")
""",
        )
        self.packages = [
            {"id": name, "name": name, "version": "0.1.0", "publish": publish}
            for name, publish in (
                ("strapdown", None),
                ("strapdown-physics", None),
                ("strapdown-cli", None),
                ("examples", []),
            )
        ]
        self.metadata()
        self.registry(
            {
                name: (404, "")
                for name in ("strapdown", "strapdown-physics", "strapdown-cli")
            }
        )
        (self.root / "CHANGELOG.md").write_text("## [0.1.0] - 2026-12-26\n")

    @staticmethod
    def command(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def metadata(self):
        (self.root / "metadata.json").write_text(
            json.dumps(
                {
                    "packages": self.packages,
                    "workspace_members": [
                        "strapdown",
                        "strapdown-physics",
                        "strapdown-cli",
                        "examples",
                    ],
                }
            )
        )

    def registry(self, responses):
        (self.root / "registry.json").write_text(json.dumps(responses))

    def run_script(self, name, *arguments):
        return subprocess.run(
            ["bash", str(self.root / ".github" / name), *arguments],
            env=self.environment,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_tag_and_versions(self):
        for arguments in (
            (),
            ("v0.1.0",),
            ("strapdown-v0.2.0",),
            ("strapdown-v0.1.0", "extra"),
        ):
            with self.subTest(arguments=arguments):
                self.assertNotEqual(
                    self.run_script("check-release.sh", *arguments).returncode, 0
                )
        self.assertEqual(
            self.run_script("check-release.sh", "strapdown-v0.1.0").returncode, 0
        )
        self.packages[1]["version"] = "0.2.0"
        self.metadata()
        self.assertNotEqual(
            self.run_script("check-release.sh", "strapdown-v0.1.0").returncode, 0
        )

    def test_changelog_requires_a_dated_heading(self):
        for heading in (
            "## [0.1.0] - someday",
            "## [0.1.0] - ",
            "text ## [0.1.0] - 2026-12-26",
        ):
            with self.subTest(heading=heading):
                (self.root / "CHANGELOG.md").write_text(heading + "\n")
                self.assertNotEqual(
                    self.run_script("check-release.sh", "strapdown-v0.1.0").returncode,
                    0,
                )

    def test_new_crates_are_selected_together(self):
        result = self.run_script("publish-missing.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.root / "uploads").read_text(),
            "publish --locked --no-verify --package strapdown --package strapdown-physics --package strapdown-cli\n",
        )

    def test_partial_publication_and_yanked_versions_are_skipped(self):
        self.registry(
            {
                "strapdown": (200, '{"vers":"0.1.0","yanked":true}\n'),
                "strapdown-physics": (200, '{"vers":"0.0.1"}\n'),
                "strapdown-cli": (404, ""),
            }
        )
        result = self.run_script("publish-missing.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.root / "uploads").read_text(),
            "publish --locked --no-verify --package strapdown-physics --package strapdown-cli\n",
        )

    def test_completed_release_does_not_upload(self):
        self.registry(
            {
                name: (200, '{"vers":"0.1.0"}\n')
                for name in ("strapdown", "strapdown-physics", "strapdown-cli")
            }
        )
        self.assertEqual(self.run_script("publish-missing.sh").returncode, 0)
        self.assertFalse((self.root / "uploads").exists())

    def test_registry_errors_stop_before_any_upload(self):
        for status, body in ((503, "unavailable"), (200, "not json")):
            with self.subTest(status=status, body=body):
                self.registry(
                    {
                        "strapdown": (status, body),
                        "strapdown-physics": (404, ""),
                        "strapdown-cli": (404, ""),
                    }
                )
                self.assertNotEqual(self.run_script("publish-missing.sh").returncode, 0)
                self.assertFalse((self.root / "uploads").exists())

    def test_metadata_errors_stop_before_any_upload(self):
        (self.root / "metadata.json").write_text("not json")
        self.assertNotEqual(self.run_script("publish-missing.sh").returncode, 0)
        self.assertFalse((self.root / "uploads").exists())


class ViewerReleaseScripts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        scripts = self.root / ".github"
        scripts.mkdir()
        for name in ("check-viewer-release.sh", "check-viewer-package.sh"):
            shutil.copy(Path(__file__).resolve().parents[1] / name, scripts / name)
        (self.root / "LICENSE-MIT").write_text("MIT license text\n")
        (self.root / "LICENSE-APACHE").write_text("Apache license text\n")
        viewer = self.root / "viewer"
        viewer.mkdir()
        self.write_manifests("0.1.0", "0.1.0")

    def write_manifests(self, pyproject_version, lock_version, name="strapdown-viewer"):
        viewer = self.root / "viewer"
        (viewer / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "{pyproject_version}"\nlicense = "MIT OR Apache-2.0"\n'
        )
        (viewer / "uv.lock").write_text(
            f'version = 1\n\n[[package]]\nname = "{name}"\nversion = "{lock_version}"\n'
        )

    def run_script(self, name, *arguments):
        return subprocess.run(
            ["bash", str(self.root / ".github" / name), *arguments],
            capture_output=True,
            text=True,
            check=False,
        )

    def build_fake_dist(
        self,
        version="0.1.0",
        *,
        sdist_files=None,
        wheel_files=None,
        metadata_body="Long description.\n",
        license_expression="MIT OR Apache-2.0",
    ):
        dist = self.root / "dist"
        if dist.exists():
            shutil.rmtree(dist)
        dist.mkdir()

        prefix = f"strapdown_viewer-{version}"
        default_sdist = {
            f"{prefix}/README.md": b"# strapdown-viewer\n",
            f"{prefix}/LICENSE-MIT": b"MIT license text\n",
            f"{prefix}/LICENSE-APACHE": b"Apache license text\n",
            f"{prefix}/pyproject.toml": b"[project]\n",
            f"{prefix}/src/strapdown_viewer/__init__.py": b"",
        }
        if sdist_files is not None:
            default_sdist = sdist_files
        with tarfile.open(dist / f"{prefix}.tar.gz", "w:gz") as tar:
            for member_name, payload in default_sdist.items():
                info = tarfile.TarInfo(member_name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

        dist_info = f"{prefix}.dist-info"
        metadata = (
            "Metadata-Version: 2.4\n"
            "Name: strapdown-viewer\n"
            f"Version: {version}\n"
            f"License-Expression: {license_expression}\n"
            "\n"
            f"{metadata_body}"
        ).encode()
        default_wheel = {
            "strapdown_viewer/__init__.py": b"",
            f"{dist_info}/METADATA": metadata,
            f"{dist_info}/licenses/LICENSE-MIT": b"MIT license text\n",
            f"{dist_info}/licenses/LICENSE-APACHE": b"Apache license text\n",
        }
        if wheel_files is not None:
            default_wheel = wheel_files
        with zipfile.ZipFile(dist / f"{prefix}-py3-none-any.whl", "w") as wheel:
            for member_name, payload in default_wheel.items():
                wheel.writestr(member_name, payload)
        return dist

    def test_viewer_tag_and_versions(self):
        for arguments in (
            (),
            ("v0.1.0",),
            ("strapdown-v0.1.0",),
            ("viewer-v",),
            ("viewer-v0.2.0",),
            ("viewer-v0.1.0", "extra"),
        ):
            with self.subTest(arguments=arguments):
                self.assertNotEqual(
                    self.run_script("check-viewer-release.sh", *arguments).returncode,
                    0,
                )
        result = self.run_script("check-viewer-release.sh", "viewer-v0.1.0")
        self.assertEqual(result.returncode, 0, result.stderr)

        self.write_manifests("0.1.0", "0.2.0")
        self.assertNotEqual(
            self.run_script("check-viewer-release.sh", "viewer-v0.1.0").returncode, 0
        )

        self.write_manifests("0.1.0", "0.1.0", name="other-package")
        self.assertNotEqual(
            self.run_script("check-viewer-release.sh", "viewer-v0.1.0").returncode, 0
        )

    def test_viewer_package_checks_valid_distributions(self):
        dist = self.build_fake_dist()
        result = self.run_script("check-viewer-package.sh", str(dist))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_viewer_package_rejects_missing_or_extra_files(self):
        dist = self.build_fake_dist()
        (dist / "extra.whl").write_bytes(b"")
        self.assertNotEqual(
            self.run_script("check-viewer-package.sh", str(dist)).returncode, 0
        )
        (dist / "extra.whl").unlink()
        (dist / "strapdown_viewer-0.1.0.tar.gz").unlink()
        self.assertNotEqual(
            self.run_script("check-viewer-package.sh", str(dist)).returncode, 0
        )

    def test_viewer_package_rejects_wrong_license_and_forbidden_paths(self):
        dist = self.build_fake_dist(
            sdist_files={
                "strapdown_viewer-0.1.0/README.md": b"# strapdown-viewer\n",
                "strapdown_viewer-0.1.0/LICENSE-MIT": b"wrong\n",
                "strapdown_viewer-0.1.0/LICENSE-APACHE": b"Apache license text\n",
                "strapdown_viewer-0.1.0/pyproject.toml": b"[project]\n",
                "strapdown_viewer-0.1.0/src/strapdown_viewer/__init__.py": b"",
            }
        )
        self.assertNotEqual(
            self.run_script("check-viewer-package.sh", str(dist)).returncode, 0
        )

        dist = self.build_fake_dist(
            sdist_files={
                "strapdown_viewer-0.1.0/README.md": b"# strapdown-viewer\n",
                "strapdown_viewer-0.1.0/LICENSE-MIT": b"MIT license text\n",
                "strapdown_viewer-0.1.0/LICENSE-APACHE": b"Apache license text\n",
                "strapdown_viewer-0.1.0/pyproject.toml": b"[project]\n",
                "strapdown_viewer-0.1.0/src/strapdown_viewer/__init__.py": b"",
                "strapdown_viewer-0.1.0/data/private.mcap": b"secret",
            }
        )
        self.assertNotEqual(
            self.run_script("check-viewer-package.sh", str(dist)).returncode, 0
        )

    def test_viewer_package_rejects_bad_wheel_metadata(self):
        for kwargs in (
            {"license_expression": "GPL-3.0"},
            {"metadata_body": "   \n"},
        ):
            with self.subTest(kwargs=kwargs):
                dist = self.build_fake_dist(**kwargs)
                self.assertNotEqual(
                    self.run_script("check-viewer-package.sh", str(dist)).returncode, 0
                )


if __name__ == "__main__":
    unittest.main()
