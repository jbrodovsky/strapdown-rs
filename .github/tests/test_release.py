"""Exercise the release scripts without credentials, network access or real Cargo."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
