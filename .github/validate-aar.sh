#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Checks the structure of one Android AAR: the entries every AAR carries, the libraries per ABI, the
# manifest (minSdkVersion 28, its namespace), the classes jar, the natives license texts, and that its
# arm64 library is the staged one. Used by package-android-aar on the AARs it builds and by both
# publish jobs on the AARs they stage for Central, which Gradle builds again there (TODO CI6).
#
# Usage: validate-aar.sh <aar> <flavor: llama-android | llama-android-opencl> <staged natives directory>
# (the directory llama-android/natives the build took its libraries from).
set -euo pipefail

AAR="$1"
flavor="$2"
natives="$3"
case "$flavor" in
  llama-android|llama-android-opencl) ;;
  *) echo "::error::validate-aar.sh: unknown flavor '$flavor'"; exit 2 ;;
esac
echo "== validating $AAR ($flavor)"
test -f "$AAR" || { echo "::error::$AAR does not exist"; exit 1; }
# Consume full unzip output: grep -q can SIGPIPE unzip under pipefail.
listing="$(unzip -l "$AAR")"
# The CPU AAR is multi-ABI (arm64 devices + x86_64 emulators/devices) and modular: the library,
# ggml's two shared libraries, the CPU modules and ggml-rpc per ABI. The OpenCL flavor stays
# arm64-only (Adreno is Qualcomm ARM hardware) and holds ONLY its module -- it is additive to the
# CPU AAR, which its POM depends on.
ABIS="arm64-v8a"
LIBS="libggml-opencl.so"
if [ "$flavor" = "llama-android" ]; then ABIS="arm64-v8a x86_64"; LIBS="libjllama.so libllama.so libmtmd.so libggml.so libggml-base.so libggml-rpc.so"; fi
ENTRIES="AndroidManifest.xml classes.jar proguard.txt R.txt"
for abi in $ABIS; do for lib in $LIBS; do ENTRIES="$ENTRIES jni/$abi/$lib"; done; done
for entry in $ENTRIES; do
  printf '%s\n' "$listing" | grep "${entry}$" > /dev/null || { echo "::error::$AAR is missing $entry"; exit 1; }
done
if [ "$flavor" = "llama-android" ]; then
  for abi in $ABIS; do
    n="$(printf '%s\n' "$listing" | grep -c "jni/$abi/libggml-cpu-.*\.so$" || true)"
    [ "$n" -ge 1 ] || { echo "::error::$AAR has no CPU backend module under jni/$abi/"; exit 1; }
    echo "$AAR: $n CPU module(s) for $abi"
  done
else
  if printf '%s\n' "$listing" | grep "jni/.*/libjllama.so$" > /dev/null; then
    echo "::error::$AAR carries a second libjllama.so -- the OpenCL AAR must hold its module only"; exit 1
  fi
fi
manifest="$(unzip -p "$AAR" AndroidManifest.xml)"
printf '%s\n' "$manifest" | grep 'android:minSdkVersion="28"' > /dev/null \
  || { echo "::error::$AAR manifest lost minSdkVersion 28"; exit 1; }
# Both AARs merge into the OpenCL consumer. AGP requires unique library namespaces, including for
# native-only add-ons with an empty classes.jar.
MANIFEST_PACKAGE="net.ladenthin.llama.android"
if [ "$flavor" = "llama-android-opencl" ]; then MANIFEST_PACKAGE="$MANIFEST_PACKAGE.opencl"; fi
printf '%s\n' "$manifest" | grep -F "package=\"$MANIFEST_PACKAGE\"" > /dev/null \
  || { echo "::error::$AAR manifest has the wrong namespace (expected $MANIFEST_PACKAGE)"; exit 1; }
# An app targeting Android 12 or newer is given a vendor library only when its manifest names it: the OpenCL
# module needs the device's libOpenCL.so (TODO A1). Not required, so a device without OpenCL installs the app.
if [ "$flavor" = "llama-android-opencl" ]; then
  printf '%s\n' "$manifest" | tr -d '\n' \
    | grep -E '<uses-native-library[^>]*android:name="libOpenCL\.so"[^>]*android:required="false"' > /dev/null \
    || { echo "::error::$AAR manifest does not declare libOpenCL.so (uses-native-library, required=false)"; exit 1; }
fi
classes="$(mktemp)"
trap 'rm -f "$classes"' EXIT
unzip -p "$AAR" classes.jar > "$classes"
class_listing="$(unzip -l "$classes")"
if [ "$flavor" = "llama-android" ]; then
  printf '%s\n' "$class_listing" | grep "net/ladenthin/llama/LlamaModel.class" > /dev/null \
    || { echo "::error::$AAR classes.jar lost LlamaModel"; exit 1; }
  # the AAR's own class: video input through the platform's MediaMetadataRetriever
  printf '%s\n' "$class_listing" | grep "net/ladenthin/llama/android/MediaRetrieverVideoDecoder.class" > /dev/null \
    || { echo "::error::$AAR classes.jar lacks MediaRetrieverVideoDecoder"; exit 1; }
elif unzip -Z -1 "$classes" | grep '\.class$' > /dev/null; then
  echo "::error::$AAR duplicates Java classes from its CPU AAR dependency"; exit 1
fi
# The license texts of the code in its .so files (llama/legal/natives/), at a path of its own.
printf '%s\n' "$class_listing" | grep "META-INF/third-party/$flavor/natives/llama.cpp/LICENSE" > /dev/null \
  || { echo "::error::$AAR classes.jar lacks the natives license texts (llama/legal/natives)"; exit 1; }
if printf '%s\n' "$class_listing" | grep -E "module-info\.class|net/ladenthin/llama/(Linux|Mac|Windows)/" > /dev/null; then
  echo "::error::$AAR classes.jar carries module-info or desktop native resources"; exit 1
fi
# Classes, directories, META-INF and the core jar's own resources only: a build's own leftovers -- Gradle's
# previous-compilation-data.bin, which from(compileAndroidClasses) took with the classes (TODO A2) -- would
# otherwise ship in every app. The core jar carries one resource, the net.ladenthin:llama version
# ForeignBuildCheck compares the natives with (TODO AB9); the CPU AAR's classes.jar is that jar, so it carries it.
CORE_RESOURCES="net/ladenthin/llama/loader/jllama-version.properties"
if [ "$flavor" = "llama-android" ]; then
  for resource in $CORE_RESOURCES; do
    printf '%s\n' "$class_listing" | grep "${resource}$" > /dev/null \
      || { echo "::error::$AAR classes.jar lacks the core jar's resource $resource"; exit 1; }
  done
fi
stray="$(unzip -Z -1 "$classes" | grep -vE '(/|\.class)$' | grep -v '^META-INF/' | grep -vxF "$CORE_RESOURCES" || true)"
if [ -n "$stray" ]; then
  echo "::error::$AAR classes.jar carries files that are no classes: $(printf '%s' "$stray" | tr '\n' ' ')"; exit 1
fi
# The libraries themselves (bionic-only DT_NEEDED + libOpenCL.so for the OpenCL flavour, every LOAD
# segment 16 KB aligned for Google Play) are checked on the staged tree by verify-native-deps.py, with
# the allowlists the package job applies to every natives jar; this holds the AAR to that tree.
LIB="libggml-opencl.so"
DIR="opencl"
if [ "$flavor" = "llama-android" ]; then LIB="libjllama.so"; DIR="cpu"; fi
cmp -s <(unzip -p "$AAR" "jni/arm64-v8a/$LIB") "$natives/$DIR/arm64-v8a/$LIB" \
  || { echo "::error::$AAR jni/arm64-v8a/$LIB is not the staged library"; exit 1; }
echo "$AAR: OK"
