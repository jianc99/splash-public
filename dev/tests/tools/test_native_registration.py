import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


class NativeRegistrationTests(unittest.TestCase):
    """dev/native.mk names each native test by hand: in a list that builds it
    (TEST_CPU_TARGETS, TEST_METAL_TARGETS, SANITIZER_CONFIG_TARGETS) and on a
    line of test-engine-cpu, test-engine-metal or a test-sanitizers part that
    runs it, and ci.yml's sanitizer matrix names each part. A test no line
    runs still builds, in check-native-build or in its sanitizer part, and so
    in CI, and a part the matrix leaves out runs in no CI job: nothing else
    notices either."""

    @classmethod
    def setUpClass(cls):
        # make's database, read as test_build_identity reads it.
        with tempfile.TemporaryDirectory() as build:
            database = subprocess.run(
                ("make", "-pn", f"BUILD={build}", "platform-check"),
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        cls.variables = dict(re.findall(r"^(\w+) :?= (.*)$", database, re.MULTILINE))
        # Each target's prerequisites, and its recipe as written.
        cls.rules = {
            target: (set(prerequisites.replace("|", " ").split()), recipe)
            for target, prerequisites, recipe in re.findall(
                r"^([^#\s][^:=\n]*):(?!=) ?(.*)\n(?:#.*\n)*((?:\t.*\n)*)",
                database,
                re.MULTILINE,
            )
        }

    def made(self, target, phony=False):
        """target and what make makes for it, only its phony targets if
        `phony`: the runs a run target makes."""
        found, pending = set(), [target]
        while pending:
            name = pending.pop()
            if name in found or (phony and name not in self.rules[".PHONY"][0]):
                continue
            found.add(name)
            pending += self.rules[name][0]
        return found

    def named(self, target):
        """The paths target's recipe names by TEST_ variables: a run line
        names its test by the test's variable."""
        return {
            path
            for name in re.findall(r"\$\((TEST_\w+)\)", self.rules[target][1])
            for path in self.variables[name].split()
        }

    def test_every_test_a_list_builds_runs(self):
        metal = self.variables["TEST_METAL_TARGETS"].split()
        for run, tests in (
            ("test-engine-cpu", self.variables["TEST_CPU_TARGETS"].split()),
            ("test-engine-metal", [t for t in metal if not t.endswith(".metallib")]),
            ("test-sanitizers", self.variables["SANITIZER_CONFIG_TARGETS"].split()),
        ):
            ran = set().union(*map(self.named, self.made(run, phony=True)))
            with self.subTest(run=run):
                self.assertEqual(sorted(set(tests) - ran), [])

    def test_a_run_builds_the_tests_it_runs(self):
        # Else it runs a stale binary, or none.
        for run in ("test-engine-cpu", "test-engine-metal", "test-sanitizers"):
            for target in self.made(run, phony=True):
                with self.subTest(target=target):
                    unbuilt = self.named(target) - self.rules[target][0]
                    self.assertEqual(sorted(unbuilt), [])

    def test_every_test_source_is_built(self):
        built = self.made("check-native-build")
        sources = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "dev/tests/engine").glob("*_test.*")
            if path.suffix in (".cpp", ".cc", ".mm")
        }
        self.assertEqual(sorted(sources - built), [])

    def test_ci_runs_every_sanitizer_part(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        parts = re.findall(r"^\s*- part: (\S+)$", workflow, re.MULTILINE)
        self.assertEqual(
            sorted(parts),
            sorted(
                part.removeprefix("test-sanitizers-")
                for part in self.rules["test-sanitizers"][0]
            ),
        )


if __name__ == "__main__":
    unittest.main()
