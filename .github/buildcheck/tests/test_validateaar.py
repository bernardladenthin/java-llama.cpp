# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

import io
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from buildcheck.tests.helpers import REPO

BASH = shutil.which("bash")
UNZIP = shutil.which("unzip")
CMP = shutil.which("cmp")
SCRIPT = os.path.join(REPO, ".github", "validate-aar.sh")

LIBRARY = b"\x7fELF the staged libjllama"
MODULE = b"\x7fELF the staged opencl module"


def classes_jar(entries):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as jar:
        for name in entries:
            jar.writestr(name, b"x")
    return out.getvalue()


def cpu_entries():
    entries = {
        "AndroidManifest.xml": '<manifest package="net.ladenthin.llama.android"><uses-sdk android:minSdkVersion="28"/></manifest>',
        "proguard.txt": "-keep class net.ladenthin.llama.** { *; }",
        "R.txt": "",
        "classes.jar": classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class",
            "META-INF/third-party/llama-android/natives/llama.cpp/LICENSE",
            # the core jar's one resource, the version ForeignBuildCheck compares the natives with (TODO AB9)
            "net/ladenthin/llama/loader/jllama-version.properties",
        ]),
    }
    for abi in ("arm64-v8a", "x86_64"):
        for lib in ("libjllama.so", "libllama.so", "libmtmd.so", "libggml.so", "libggml-base.so", "libggml-rpc.so",
                    "libggml-cpu-haswell.so"):
            entries["jni/%s/%s" % (abi, lib)] = LIBRARY if lib == "libjllama.so" else b"lib"
    return entries


def opencl_entries():
    return {
        "AndroidManifest.xml": '<manifest package="net.ladenthin.llama.android.opencl"><uses-sdk android:minSdkVersion="28"/>'
                               '<application><uses-native-library android:name="libOpenCL.so" android:required="false"/>'
                               '</application></manifest>',
        "proguard.txt": "",
        "R.txt": "",
        "classes.jar": classes_jar(["META-INF/third-party/llama-android-opencl/natives/llama.cpp/LICENSE"]),
        "jni/arm64-v8a/libggml-opencl.so": MODULE,
    }


@unittest.skipUnless(BASH and UNZIP and CMP, "needs bash, unzip and cmp")
class ValidateAarTest(unittest.TestCase):
    """validate-aar.sh, the check package-android-aar and both publish jobs apply to an AAR (TODO CI6)."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.natives = os.path.join(self.dir, "natives")
        for sub, name, data in (("cpu", "libjllama.so", LIBRARY), ("opencl", "libggml-opencl.so", MODULE)):
            os.makedirs(os.path.join(self.natives, sub, "arm64-v8a"))
            with open(os.path.join(self.natives, sub, "arm64-v8a", name), "wb") as f:
                f.write(data)

    def validate(self, flavor, entries):
        aar = os.path.join(self.dir, flavor + ".aar")
        with zipfile.ZipFile(aar, "w") as z:
            for name, data in entries.items():
                z.writestr(name, data)
        return subprocess.run([BASH, SCRIPT, aar, flavor, self.natives], capture_output=True, text=True)

    def test_the_built_shape_of_both_flavors_passes(self):
        for flavor, entries in (("llama-android", cpu_entries()), ("llama-android-opencl", opencl_entries())):
            result = self.validate(flavor, entries)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_an_abi_without_a_cpu_module_fails(self):
        entries = cpu_entries()
        del entries["jni/x86_64/libggml-cpu-haswell.so"]
        result = self.validate("llama-android", entries)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no CPU backend module under jni/x86_64/", result.stdout)

    def test_an_abi_without_llama_or_mtmd_fails(self):
        # libjllama links the shared llama and mtmd of layer A on every modular platform, Android included
        # (TODO A13): an AAR without them installs and fails at System.loadLibrary
        for lib in ("libllama.so", "libmtmd.so"):
            entries = cpu_entries()
            del entries["jni/arm64-v8a/" + lib]
            result = self.validate("llama-android", entries)
            self.assertNotEqual(result.returncode, 0, lib)
            self.assertIn(lib, result.stdout)

    def test_a_library_that_is_not_the_staged_one_fails(self):
        entries = cpu_entries()
        entries["jni/arm64-v8a/libjllama.so"] = b"\x7fELF another build"
        result = self.validate("llama-android", entries)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("is not the staged library", result.stdout)

    def test_a_lost_min_sdk_and_a_wrong_namespace_fail(self):
        entries = cpu_entries()
        entries["AndroidManifest.xml"] = '<manifest package="net.ladenthin.llama.android"/>'
        self.assertIn("minSdkVersion 28", self.validate("llama-android", entries).stdout)
        entries = opencl_entries()
        entries["AndroidManifest.xml"] = '<manifest package="net.ladenthin.llama.android"><uses-sdk android:minSdkVersion="28"/></manifest>'
        self.assertIn("wrong namespace", self.validate("llama-android-opencl", entries).stdout)

    def test_the_opencl_aar_carries_no_classes_and_no_second_library(self):
        entries = opencl_entries()
        entries["classes.jar"] = classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "META-INF/third-party/llama-android-opencl/natives/llama.cpp/LICENSE",
        ])
        self.assertIn("duplicates Java classes", self.validate("llama-android-opencl", entries).stdout)
        entries = opencl_entries()
        entries["jni/arm64-v8a/libjllama.so"] = LIBRARY
        self.assertIn("second libjllama.so", self.validate("llama-android-opencl", entries).stdout)

    def test_a_missing_license_text_and_desktop_natives_fail(self):
        entries = cpu_entries()
        entries["classes.jar"] = classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class",
        ])
        self.assertIn("natives license texts", self.validate("llama-android", entries).stdout)
        entries = cpu_entries()
        entries["classes.jar"] = classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class",
            "META-INF/third-party/llama-android/natives/llama.cpp/LICENSE",
            "net/ladenthin/llama/Linux/x86_64/cpu/libjllama.so",
        ])
        self.assertIn("desktop native resources", self.validate("llama-android", entries).stdout)

    def test_the_opencl_aar_declares_the_vendor_opencl_library(self):
        # An app targeting Android 12 or newer is given a vendor library only when its manifest names it
        # (uses-native-library); without the declaration libggml-opencl.so cannot open libOpenCL.so and the
        # model runs on the CPU (TODO A1). Not required: a device without OpenCL still installs the app.
        entries = opencl_entries()
        entries["AndroidManifest.xml"] = ('<manifest package="net.ladenthin.llama.android.opencl">'
                                          '<uses-sdk android:minSdkVersion="28"/></manifest>')
        self.assertIn("libOpenCL.so", self.validate("llama-android-opencl", entries).stdout)
        entries = opencl_entries()
        entries["AndroidManifest.xml"] = entries["AndroidManifest.xml"].replace('"false"', '"true"')
        self.assertIn("libOpenCL.so", self.validate("llama-android-opencl", entries).stdout)

    def test_a_file_that_is_no_class_and_no_meta_inf_fails(self):
        # Gradle's incremental state of the AAR's own compile task, which from(compileAndroidClasses) took
        # with the classes (TODO A2): 24515 bytes in every CPU AAR
        entries = cpu_entries()
        entries["classes.jar"] = classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class",
            "META-INF/third-party/llama-android/natives/llama.cpp/LICENSE",
            "net/ladenthin/llama/loader/jllama-version.properties",
            "previous-compilation-data.bin",
        ])
        self.assertIn("previous-compilation-data.bin", self.validate("llama-android", entries).stdout)
        entries = opencl_entries()
        entries["classes.jar"] = classes_jar([
            "META-INF/third-party/llama-android-opencl/natives/llama.cpp/LICENSE",
            "previous-compilation-data.bin",
        ])
        self.assertIn("previous-compilation-data.bin", self.validate("llama-android-opencl", entries).stdout)

    def test_the_core_jars_version_resource_is_carried_and_no_other_resource(self):
        # The CPU AAR's classes.jar is the classes jar, whose version resource ForeignBuildCheck reads (TODO AB9):
        # the check refused it as a file that is no class, which failed every AAR build after it was added.
        result = self.validate("llama-android", cpu_entries())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        entries = cpu_entries()
        entries["classes.jar"] = classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class",
            "META-INF/third-party/llama-android/natives/llama.cpp/LICENSE",
        ])
        missing = self.validate("llama-android", entries)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("jllama-version.properties", missing.stdout)
        entries["classes.jar"] = classes_jar([
            "net/ladenthin/llama/LlamaModel.class",
            "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class",
            "META-INF/third-party/llama-android/natives/llama.cpp/LICENSE",
            "net/ladenthin/llama/loader/jllama-version.properties",
            "net/ladenthin/llama/loader/other.properties",
        ])
        other = self.validate("llama-android", entries)
        self.assertNotEqual(other.returncode, 0)
        self.assertIn("other.properties", other.stdout)


if __name__ == "__main__":
    unittest.main()
