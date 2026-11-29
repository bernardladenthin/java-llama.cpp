# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""verify-patches-applied.sh against a stamp written for the patches on disk."""

import glob
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest

from buildcheck.tests.helpers import REPO

BASH = shutil.which("bash")
SCRIPT = os.path.join(REPO, ".github", "verify-patches-applied.sh")
PATCHES = sorted(glob.glob(os.path.join(REPO, "llama", "patches", "*.patch")))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@unittest.skipUnless(BASH and shutil.which("sha256sum") or shutil.which("shasum"), "needs bash and sha256sum")
class VerifyPatchesAppliedTest(unittest.TestCase):
    """A tree that is no git work tree (test-source-archive's) is held by its stamp alone."""

    def setUp(self):
        self.src = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.src)

    def write_stamp(self, hashes):
        with open(os.path.join(self.src, ".jllama-patches-applied"), "w") as f:
            f.write("head " + "0" * 40 + "\n")
            for path in PATCHES:
                f.write("%s %s\n" % (os.path.basename(path), hashes(path)))

    def verify(self):
        return subprocess.run([BASH, SCRIPT, self.src], capture_output=True, text=True)

    def test_a_stamp_with_the_hashes_of_the_patches_on_disk_passes(self):
        self.write_stamp(sha256)
        result = self.verify()
        self.assertEqual(result.returncode, 0, result.stderr)
        # a tree that is no git work tree is not examined: the output must not claim it is dirty
        self.assertNotIn("tree dirty", result.stdout)
        self.assertIn("not a git work tree", result.stdout)

    def test_a_stamp_whose_hashes_are_not_those_of_the_patches_fails(self):
        self.write_stamp(lambda path: "0" * 64)
        result = self.verify()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("another version of", result.stderr)

    def test_a_stamp_with_one_patch_edited_after_it_was_applied_fails(self):
        first = PATCHES[0]
        self.write_stamp(lambda path: "f" * 64 if path == first else sha256(path))
        result = self.verify()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(os.path.basename(first), result.stderr)


if __name__ == "__main__":
    unittest.main()
