# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""merge-native-artifacts.sh against a staging tree built from the rows of natives.csv."""

import csv
import os
import shutil
import subprocess
import tempfile
import unittest

from buildcheck.tests.helpers import REPO

BASH = shutil.which("bash")
SCRIPT = os.path.join(REPO, ".github", "merge-native-artifacts.sh")
LIST = os.path.join(REPO, ".github", "natives.csv")


def rows():
    with open(LIST) as f:
        lines = [line for line in f if line.strip() and not line.startswith("#")]
    return list(csv.DictReader(lines))


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def build_info(classifier):
    return "\n".join([
        "llama.cpp=b1",
        "llama.cpp.commit=" + "0" * 40,
        "classifier=" + classifier,
        "jllama.version=1.0.0",
        "jllama.commit=abc",
        "patches=0001",
        "patches.sha256=" + "0" * 64,
        "compiler=GNU 14",
        "toolkit=none",
        "signed=no",
        "",
    ])


SHADERC_DEPS = ("shaderc", "glslang", "spirv-tools", "spirv-headers")


def sbom(classifier, without=None):
    extra = ', {"name": "cccl", "version": "v3.5.0"}' if classifier.startswith("cuda") else ""
    if classifier.startswith("vulkan"):
        # the Vulkan module links Shaderc and its three dependencies statically since llama.cpp b13265
        extra += "".join(', {"name": "%s", "version": "%s"}' % (dep, "a" * 40) for dep in SHADERC_DEPS if dep != without)
    return ('{"bomFormat": "CycloneDX", "metadata": {"component": {"purl": '
            '"pkg:maven/net.ladenthin/llama@1.0.0?classifier=%s"}}, "components": [{}%s]}' % (classifier, extra))


@unittest.skipUnless(BASH, "needs bash")
class MergeNativeArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)
        self.staging = os.path.join(self.work, "staging")
        for row in rows():
            base = os.path.join(self.staging, "natives-" + row["classifier"], row["directory"])
            write(os.path.join(base, row["library"]), "library")
            write(os.path.join(base, "jllama-build.txt"), build_info(row["classifier"]))
            write(os.path.join(base, "jllama-sbom.json"), sbom(row["classifier"]))
            if row["kind"] == "module":
                write(os.path.join(base, "jllama-files.txt"), row["library"] + "\n")

    def merge(self):
        return subprocess.run([BASH, SCRIPT, self.staging, os.path.join(self.work, "dest")],
                              capture_output=True, text=True)

    def module_row(self):
        return next(row for row in rows() if row["kind"] == "module")

    def test_a_complete_staging_tree_merges(self):
        result = self.merge()
        self.assertEqual(result.returncode, 0, result.stderr)
        # every row is reported with its kind, which is the fifth column and not the rest of the line
        for row in rows():
            self.assertIn("natives-%s -> %s/ (%s)" % (row["classifier"], row["directory"], row["kind"]), result.stdout)

    def test_a_module_artifact_with_a_file_besides_its_module_is_refused(self):
        # a vendor runtime in a module artifact would land in jllama-extras.txt, which LlamaLoader loads
        row = self.module_row()
        write(os.path.join(self.staging, "natives-" + row["classifier"], row["directory"], "libvendor.so.1"), "x")
        result = self.merge()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("is a module jar", result.stderr)

    def test_a_module_artifact_whose_list_does_not_name_its_module_is_refused(self):
        row = self.module_row()
        os.remove(os.path.join(self.staging, "natives-" + row["classifier"], row["directory"], "jllama-files.txt"))
        result = self.merge()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("is a module jar", result.stderr)

    def test_a_vulkan_module_whose_bom_does_not_name_a_shaderc_component_is_refused(self):
        row = next(row for row in rows() if row["classifier"].startswith("vulkan"))
        for dep in SHADERC_DEPS:
            with self.subTest(dep=dep):
                write(os.path.join(self.staging, "natives-" + row["classifier"], row["directory"], "jllama-sbom.json"),
                      sbom(row["classifier"], without=dep))
                result = self.merge()
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("names no %s component" % dep, result.stderr)


if __name__ == "__main__":
    unittest.main()
