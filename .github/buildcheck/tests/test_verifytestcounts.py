# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

import os
import shutil
import subprocess
import tempfile
import unittest

from buildcheck.tests.helpers import REPO

BASH = shutil.which("bash")
SCRIPT = os.path.join(REPO, ".github", "verify-test-counts.sh")
SKIPPED_CLASSES = os.path.join(REPO, ".github", "skipped-test-classes.txt")


@unittest.skipUnless(BASH, "needs bash")
class VerifyTestCountsTest(unittest.TestCase):
    """verify-test-counts.sh over synthetic surefire reports; check 4 is TODO JT2."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def report(self, cls, tests, skipped):
        with open(os.path.join(self.dir, "TEST-%s.xml" % cls), "w") as f:
            f.write('<?xml version="1.0"?>\n<testsuite name="%s" tests="%d" errors="0" skipped="%d" failures="0">\n'
                    '<testcase name="a"/></testsuite>\n' % (cls, tests, skipped))

    def run_script(self, os_name, *args):
        env = dict(os.environ, RUNNER_OS=os_name)
        return subprocess.run([BASH, SCRIPT, self.dir] + list(args), capture_output=True, text=True, env=env)

    def test_a_class_skipped_whole_fails_unless_the_file_names_it_for_the_os(self):
        self.report("net.ladenthin.llama.SomeTest", 5, 0)
        self.report("net.ladenthin.llama.ModelGatedTest", 4, 4)
        result = self.run_script("Linux", "--skipped-classes", SKIPPED_CLASSES)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("net.ladenthin.llama.ModelGatedTest", result.stderr)
        # without the file the check is off, as before
        self.assertEqual(self.run_script("Linux").returncode, 0)

    def test_a_listed_class_passes_on_its_oses_only(self):
        self.report("net.ladenthin.llama.SomeTest", 5, 0)
        self.report("net.ladenthin.llama.server.RouterModeIntegrationTest", 2, 2)
        for os_name in ("macOS", "Windows"):
            result = self.run_script(os_name, "--skipped-classes", SKIPPED_CLASSES)
            self.assertEqual(result.returncode, 0, os_name + ": " + result.stderr)
        result = self.run_script("Linux", "--skipped-classes", SKIPPED_CLASSES)
        self.assertEqual(result.returncode, 1)
        self.assertIn("RouterModeIntegrationTest", result.stderr)

    def test_a_class_listed_for_every_os_passes_everywhere(self):
        self.report("net.ladenthin.llama.TtsPipelineIntegrationTest", 10, 10)
        for os_name in ("Linux", "macOS", "Windows"):
            self.assertEqual(self.run_script(os_name, "--skipped-classes", SKIPPED_CLASSES).returncode, 0, os_name)

    def test_a_partly_skipped_class_and_an_empty_one(self):
        self.report("net.ladenthin.llama.LlamaModelTest", 66, 1)
        self.assertEqual(self.run_script("Linux", "--skipped-classes", SKIPPED_CLASSES).returncode, 0)
        self.report("net.ladenthin.llama.Empty", 0, 0)
        result = self.run_script("Linux", "--skipped-classes", SKIPPED_CLASSES)
        self.assertEqual(result.returncode, 1)
        self.assertIn("ZERO test entries", result.stderr)

    def test_a_missing_exemption_file_fails(self):
        self.report("net.ladenthin.llama.SomeTest", 5, 0)
        result = self.run_script("Linux", "--skipped-classes", os.path.join(self.dir, "missing.txt"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("no such file", result.stderr)

    def test_the_file_names_classes_that_exist(self):
        test_root = os.path.join(REPO, "llama", "src", "test", "java")
        with open(SKIPPED_CLASSES) as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                name, oses, reason = line.split(None, 2)
                self.assertTrue(os.path.isfile(os.path.join(test_root, *name.split(".")) + ".java"), name)
                self.assertTrue(reason.strip(), name)
                if oses != "*":
                    for os_name in oses.split("|"):
                        self.assertIn(os_name, ("Linux", "macOS", "Windows"), name)


if __name__ == "__main__":
    unittest.main()
