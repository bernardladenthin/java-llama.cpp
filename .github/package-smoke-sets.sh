#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

# Assembles one smoke set per smoke target of .github/natives.csv (check-natives.py smoke-targets):
# <out-dir>/<target>/ holds the classes jar, its runtime dependencies and every natives jar of the
# target -- the library jar and each GPU module jar -- so a smoke job on a runner of that OS/arch
# starts the server with `java -cp '<set>/*'`, which is exactly a consumer's classpath (llama-platform
# plus the GPU classifiers), with no fat jar in between. The sets are the only thing the smoke jobs
# download: the natives jars of the other platforms (ROCm alone is hundreds of MB) stay behind.
#
# One more set, <out-dir>/glibc-floor/: the classes jar, its dependencies and every library jar whose
# directory promises a glibc floor (check-natives.py floor-set: today the three Linux CPU jars), which
# the smoke-glibc-floor job loads on RHEL 8, on each jar's own architecture (smoke-glibc-floor.sh).
# Its name is no <os>-<arch>, so it never collides with a smoke target.
#
# Fail-loud: a natives jar the list names that is not in <llama/target> aborts (the package job's
# natives profile builds one per row; a missing one means a row without a build), and so does a
# target without any jar.
#
# Usage: package-smoke-sets.sh <llama/target> <deps-dir> <out-dir> [without-macos|macos]
#   <llama/target>  directory holding llama-<v>.jar and the llama-<v>-<classifier>.jar natives jars
#   <deps-dir>      the classes jar's runtime dependencies as jars (mvn dependency:copy-dependencies)
#   <out-dir>       output directory; one subdirectory per smoke target, plus glibc-floor/
#   without-macos   every set but macos-aarch64 (the `package` job, which has no macOS jar)
#   macos           the macos-aarch64 set alone (the `package-macos` job)
set -euo pipefail

TARGET_DIR="${1:?usage: package-smoke-sets.sh <llama/target> <deps-dir> <out-dir>}"
DEPS_DIR="${2:?usage: package-smoke-sets.sh <llama/target> <deps-dir> <out-dir>}"
OUT_DIR="${3:?usage: package-smoke-sets.sh <llama/target> <deps-dir> <out-dir>}"
CHECK="$(dirname "$0")/check-natives.py"
SELECTION="${4:-}"

fail() {
    echo "::error::$*" >&2
    exit 1
}

classes="$(find "$TARGET_DIR" -maxdepth 1 -name 'llama-*.jar' | grep -E '/llama-[0-9][0-9.]*(-SNAPSHOT)?\.jar$' || true)"
[ -n "$classes" ] && [ "$(wc -l <<< "$classes")" -eq 1 ] || fail "expected exactly one classes jar in $TARGET_DIR, got: ${classes:-none}"
version="$(basename "$classes" .jar)"
version="${version#llama-}"
deps_count="$(find "$DEPS_DIR" -maxdepth 1 -name '*.jar' | wc -l)"
[ "$deps_count" -gt 0 ] || fail "no dependency jars in $DEPS_DIR"
mkdir -p "$OUT_DIR"

targets="$(python3 "$CHECK" smoke-targets)"
case "$SELECTION" in
    "") ;;
    without-macos) targets="$(grep -v '^macos-' <<< "$targets")" ;;
    macos) targets="$(grep '^macos-' <<< "$targets")" ;;
    *) fail "unknown selection '$SELECTION' -- without-macos or macos" ;;
esac
[ -n "$targets" ] || fail "check-natives.py smoke-targets printed no target"
for target in $targets; do
    set_dir="$OUT_DIR/$target"
    mkdir -p "$set_dir"
    cp "$classes" "$set_dir/"
    cp "$DEPS_DIR"/*.jar "$set_dir/"
    for classifier in $(python3 "$CHECK" smoke-set "$target"); do
        jar="$TARGET_DIR/llama-$version-$classifier.jar"
        [ -f "$jar" ] || fail "natives jar missing for smoke target $target: $jar (a row of natives.csv without a build?)"
        cp "$jar" "$set_dir/"
    done
    echo "smoke set $target ($(du -sh "$set_dir" | cut -f1)):"
    find "$set_dir" -maxdepth 1 -name 'llama-*.jar' -exec basename {} \; | sort | sed 's/^/  /'
done
echo "$(wc -w <<< "$targets") smoke set(s) in $OUT_DIR"

[ "$SELECTION" != macos ] || exit 0

floor="$(python3 "$CHECK" floor-set)"
[ -n "$floor" ] || fail "check-natives.py floor-set printed no classifier"
floor_dir="$OUT_DIR/glibc-floor"
mkdir -p "$floor_dir"
cp "$classes" "$floor_dir/"
cp "$DEPS_DIR"/*.jar "$floor_dir/"
for classifier in $floor; do
    jar="$TARGET_DIR/llama-$version-$classifier.jar"
    [ -f "$jar" ] || fail "natives jar missing for the glibc-floor set: $jar"
    cp "$jar" "$floor_dir/"
done
echo "glibc-floor set ($(du -sh "$floor_dir" | cut -f1)):"
find "$floor_dir" -maxdepth 1 -name 'llama-*.jar' -exec basename {} \; | sort | sed 's/^/  /'
