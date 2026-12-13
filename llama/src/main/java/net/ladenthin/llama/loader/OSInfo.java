// SPDX-FileCopyrightText: 2008-2017 Taro L. Saito <leo@xerial.org>
// SPDX-FileCopyrightText: 2012      wsong18
// SPDX-FileCopyrightText: 2012-2014 Grace Simon Batumbya <g.batumbya@outlook.com>
// SPDX-FileCopyrightText: 2015      Alex Mateescu <alexm@keba.com>
// SPDX-FileCopyrightText: 2015      Lukas Roedl <lukas.roedl@ait.ac.at>
// SPDX-FileCopyrightText: 2017      Ryan Sundberg <ryan.sundberg@gmail.com>
// SPDX-FileCopyrightText: 2020      Martin Meeser <martin.meeser@softwareing.de>
// SPDX-FileCopyrightText: 2020      Johannes Postler <johannes.postler@txture.io>
// SPDX-FileCopyrightText: 2020-2026 Gauthier Roebroeck <gauthier.roebroeck@gmail.com>
// SPDX-FileCopyrightText: 2022      Changwei Miao <chanthmiao@outlook.com>
// SPDX-FileCopyrightText: 2022      Sebastiano Galeazzo <sebastiano.galeazzo@gmail.com>
// SPDX-FileCopyrightText: 2022      Andrew Pikler <andrew.pikler@gmail.com>
// SPDX-FileCopyrightText: 2023      Brenton Bostick <bostick@gmail.com>
// SPDX-FileCopyrightText: 2023      Kevin Viet <kevin.viet@gmail.com>
// SPDX-FileCopyrightText: 2023      Kristof Dhondt <kristofdho@gmail.com>
// SPDX-FileCopyrightText: 2024      Asger Hautop Drewsen <asger@tyilo.com>
// SPDX-FileCopyrightText: 2024      Charles Oliver Nutter <headius@headius.com>
// SPDX-FileCopyrightText: 2024      Qiu Yuluo
// SPDX-FileCopyrightText: 2025      Holger Voormann <github@voormann.de>
// SPDX-FileCopyrightText: 2025      Alex Tomi
//
// SPDX-License-Identifier: Apache-2.0
//
// Vendored 1:1 from xerial/sqlite-jdbc:
//   src/main/java/org/sqlite/util/OSInfo.java
// Only deviations from the upstream file:
//   1. package org.sqlite.util  ->  package net.ladenthin.llama
//   2. system property "org.sqlite.osinfo.architecture"
//      ->  "net.ladenthin.llama.osinfo.architecture"
//   3. internal Logger / LoggerFactory (sqlite-jdbc's same-package
//      wrapper)  ->  org.slf4j.Logger / org.slf4j.LoggerFactory
//      and drop the Supplier<String> lazy form (the two messages
//      are constant strings, so eager construction is free).
//   4. @AndroidSignatureIgnore(explanation = "...") (sqlite-jdbc's
//      custom marker for animal-sniffer-maven-plugin)
//      ->  @IgnoreJRERequirement from
//      org.codehaus.mojo:animal-sniffer-annotations. The standard
//      marker has no explanation field; the original strings are
//      preserved as adjacent // comments.
//   5. Three catch clauses that swallow InterruptedException
//      (isAndroidTermux, getHardwareName, and resolveArmArchType)
//      re-interrupt the current thread via
//      Thread.currentThread().interrupt() before returning, restoring
//      the thread's interrupt flag (SonarQube java:S2142). Upstream
//      silently swallows the interrupt.
// The original Apache-2.0 copyright header from the upstream file is
// preserved verbatim below.

/*--------------------------------------------------------------------------
 *  Copyright 2008 Taro L. Saito
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *--------------------------------------------------------------------------*/
// --------------------------------------
// sqlite-jdbc Project
//
// OSInfo.java
// Since: May 20, 2008
//
// $URL$
// $Author$
// --------------------------------------
package net.ladenthin.llama.loader;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.HashMap;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Stream;
import org.codehaus.mojo.animal_sniffer.IgnoreJRERequirement;
import org.jspecify.annotations.Nullable;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Provides OS name and architecture name.
 *
 * @author leo
 */
public class OSInfo {

    /** Creates a new {@link OSInfo}. */
    public OSInfo() {}

    /** Process runner used by {@link #getHardwareName()} and related probes. */
    protected static ProcessRunner processRunner = new ProcessRunner();

    private static final HashMap<String, String> archMapping = new HashMap<>();

    /** Folder name for 32-bit x86. */
    public static final String X86 = "x86";
    /** Folder name for 64-bit x86 (a.k.a. AMD64). */
    public static final String X86_64 = "x86_64";
    /** Folder name for 32-bit Itanium. */
    public static final String IA64_32 = "ia64_32";
    /** Folder name for 64-bit Itanium. */
    public static final String IA64 = "ia64";
    /** Folder name for 32-bit PowerPC. */
    public static final String PPC = "ppc";
    /** Folder name for 64-bit PowerPC. */
    public static final String PPC64 = "ppc64";
    /** Folder name for 64-bit RISC-V. */
    public static final String RISCV64 = "riscv64";
    /** Folder name for 64-bit IBM Z (s390x, big-endian). */
    public static final String S390X = "s390x";

    static {
        // x86 mappings
        archMapping.put(X86, X86);
        archMapping.put("i386", X86);
        archMapping.put("i486", X86);
        archMapping.put("i586", X86);
        archMapping.put("i686", X86);
        archMapping.put("pentium", X86);

        // x86_64 mappings
        archMapping.put(X86_64, X86_64);
        archMapping.put("amd64", X86_64);
        archMapping.put("em64t", X86_64);
        archMapping.put("universal", X86_64); // Needed for openjdk7 in Mac

        // Itanium 64-bit mappings
        archMapping.put(IA64, IA64);
        archMapping.put("ia64w", IA64);

        // Itanium 32-bit mappings, usually an HP-UX construct
        archMapping.put(IA64_32, IA64_32);
        archMapping.put("ia64n", IA64_32);

        // PowerPC mappings
        archMapping.put(PPC, PPC);
        archMapping.put("power", PPC);
        archMapping.put("powerpc", PPC);
        archMapping.put("power_pc", PPC);
        archMapping.put("power_rs", PPC);

        // TODO: PowerPC 64bit mappings
        archMapping.put(PPC64, PPC64);
        archMapping.put("power64", PPC64);
        archMapping.put("powerpc64", PPC64);
        archMapping.put("power_pc64", PPC64);
        archMapping.put("power_rs64", PPC64);
        archMapping.put("ppc64el", PPC64);
        archMapping.put("ppc64le", PPC64);

        archMapping.put(RISCV64, RISCV64);

        archMapping.put(S390X, S390X);
    }

    /**
     * Command-line entry point that prints the detected OS/architecture info.
     *
     * <p>Supports {@code --os} to print the OS folder name, {@code --arch} to print the
     * architecture folder name; with no arguments it prints the combined native-library
     * folder path.
     *
     * @param args command-line arguments
     */
    public static void main(String[] args) {
        if (args.length >= 1) {
            if ("--os".equals(args[0])) {
                System.out.print(getOSName());
                return;
            } else if ("--arch".equals(args[0])) {
                System.out.print(getArchName());
                return;
            }
        }

        System.out.print(getNativeLibFolderPathForCurrentOS());
    }

    /**
     * Returns the relative folder path used to locate the native library for the current OS.
     *
     * @return a path of the form {@code "<os>/<arch>"}
     */
    public static String getNativeLibFolderPathForCurrentOS() {
        return getOSName() + "/" + getArchName();
    }

    /**
     * Returns the canonical OS folder name for the running JVM (e.g. {@code "Linux"},
     * {@code "Mac"}, {@code "Windows"}).
     *
     * @return the canonical OS folder name
     */
    public static String getOSName() {
        return translateOSNameToFolderName(System.getProperty("os.name"));
    }

    /**
     * Returns {@code true} if the current runtime is Android (including Termux).
     *
     * @return {@code true} when running on an Android-based system
     */
    public static boolean isAndroid() {
        return isAndroidRuntime() || isAndroidTermux() || isRunningAndroid();
    }

    private static boolean isRunningAndroid() {
        // This file is guaranteed to be present on every android version since 1.6 (Donut, API 4),
        // see https://developer.android.com/ndk/guides/stable_apis#graphics
        // We don't use libc/libm/libdl because that has changed what directory its pointing to and
        // OEMs implement the symlink that allows backwards compatibility
        // for apps that use the old path differently, which may cause this check to fail because
        // of common undocumented behaviour. See
        // https://developer.android.com/about/versions/10/behavior-changes-all#bionic
        File androidGLES = new File("/system/lib/libGLESv1_CM.so");
        File android64GLES = new File("/system/lib64/libGLESv1_CM.so");

        return android64GLES.exists() || androidGLES.exists();
    }

    /**
     * Returns {@code true} when {@code java.runtime.name} indicates an Android runtime.
     *
     * @return {@code true} if the JVM identifies itself as Android
     */
    public static boolean isAndroidRuntime() {
        return System.getProperty("java.runtime.name", "")
                .toLowerCase(Locale.ROOT)
                .contains("android");
    }

    /**
     * Returns {@code true} when running under Termux on Android (detected via {@code uname -o}).
     *
     * @return {@code true} if running on Termux/Android
     */
    public static boolean isAndroidTermux() {
        // the answer cannot change while the JVM runs: one `uname -o` per process runner (TODO Ld13)
        final ProcessRunner runner = processRunner;
        final TermuxProbe probe = TERMUX_PROBE.get();
        if (probe != null && probe.runner.equals(runner)) {
            return probe.termux;
        }
        try {
            final boolean termux =
                    runner.runAndWaitFor("uname -o").toLowerCase(Locale.ROOT).contains("android");
            TERMUX_PROBE.set(new TermuxProbe(runner, termux));
            return termux;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return false; // asked again later: an interrupted wait says nothing about uname
        } catch (Exception ignored) {
            // a uname that cannot be started (Windows) or did not answer in time: no Termux, and asking again
            // would start the process, or wait the whole timeout, on every isAndroid() call
            TERMUX_PROBE.set(new TermuxProbe(runner, false));
            return false;
        }
    }

    /** The answer of {@code uname -o} for the process runner that gave it. */
    private static final class TermuxProbe {
        private final ProcessRunner runner;
        private final boolean termux;

        TermuxProbe(ProcessRunner runner, boolean termux) {
            this.runner = runner;
            this.termux = termux;
        }
    }

    /**
     * The last answer of {@link #isAndroidTermux()}, {@code null} before the first; an {@link AtomicReference}
     * rather than a {@code volatile} field (SonarCloud S3077), the same visibility for an immutable probe.
     */
    private static final AtomicReference<@Nullable TermuxProbe> TERMUX_PROBE = new AtomicReference<>();

    /**
     * Returns {@code true} when the current system is using the musl C library
     * (e.g. Alpine Linux). Should not reach this code path on Android.
     *
     * @return {@code true} if musl is detected on the system
     */
    // Should not reach this code path on Android.
    @IgnoreJRERequirement
    public static boolean isMusl() {
        Path mapFilesDir = Paths.get("/proc/self/map_files");
        try (Stream<Path> dirStream = Files.list(mapFilesDir)) {
            return mapsMuslLibrary(dirStream.map(OSInfo::toRealPathOrEmpty));
        } catch (Exception ignored) {
            // fall back to checking for alpine linux in the event we're using an older kernel which
            // may not fail the above check
            return isAlpineLinux();
        }
    }

    /**
     * Whether one of the process's mapped files is musl's C library.
     *
     * @param mappedFiles the real paths of the files the process maps
     * @return {@code true} if musl's library is among them
     */
    static boolean mapsMuslLibrary(Stream<String> mappedFiles) {
        // musl's C library is its dynamic loader, ld-musl-<arch>.so.1 (Alpine also links libc.musl-<arch>.so.1
        // to it); a directory with "musl" in its name says nothing about the C library
        return mappedFiles.map(OSInfo::fileName).anyMatch(name -> {
            String lower = name.toLowerCase(Locale.ROOT);
            return lower.startsWith("ld-musl-") || lower.startsWith("libc.musl-");
        });
    }

    private static String fileName(String path) {
        int slash = path.lastIndexOf('/');
        return slash < 0 ? path : path.substring(slash + 1);
    }

    // Should not reach this code path on Android.
    @IgnoreJRERequirement
    private static String toRealPathOrEmpty(Path path) {
        try {
            return path.toRealPath().toString();
        } catch (IOException e) {
            return "";
        }
    }

    // Should not reach this code path on Android.
    @IgnoreJRERequirement
    private static boolean isAlpineLinux() {
        try (Stream<String> osLines = Files.lines(Paths.get("/etc/os-release"))) {
            return osLines.anyMatch(l -> l.startsWith("ID") && l.contains("alpine"));
        } catch (Exception ignored2) {
            // Treat any I/O / parse failure as "not Alpine" — the file is absent on
            // non-Linux hosts and unreadable in sandboxed Linux runtimes; either
            // way the answer is the same and there is nothing meaningful to log.
        }
        return false;
    }

    static String getHardwareName() {
        try {
            return processRunner.runAndWaitFor("uname -m");
        } catch (Throwable e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            LogHolder.logger.error("Error while running uname -m", e);
            return "unknown";
        }
    }

    static String resolveArmArchType() {
        if (System.getProperty("os.name").contains("Linux")) {
            String armType = getHardwareName();
            // armType (uname -m) can be armv5t, armv5te, armv5tej, armv5tejl, armv6, armv7, armv7l,
            // aarch64, i686

            // for Android, we fold everything that is not aarch64 into arm
            if (isAndroid()) {
                if (armType.startsWith("aarch64")) {
                    // Use arm64
                    return "aarch64";
                } else {
                    return "arm";
                }
            }

            if (armType.startsWith("armv6")) {
                // Raspberry PI
                return "armv6";
            } else if (armType.startsWith("armv7")) {
                // Generic
                return "armv7";
            } else if (armType.startsWith("armv5")) {
                // Use armv5, soft-float ABI
                return "arm";
            } else if (armType.startsWith("aarch64")) {
                boolean is32bitJVM = "32".equals(System.getProperty("sun.arch.data.model"));
                if (is32bitJVM) {
                    // An aarch64 architecture should support armv7
                    return "armv7";
                } else {
                    // Use arm64
                    return "aarch64";
                }
            }

            // Java 1.8 introduces a system property to determine armel or armhf
            // https://bugs.openjdk.org/browse/JDK-8005545
            String abi = System.getProperty("sun.arch.abi");
            if (abi != null && abi.startsWith("gnueabihf")) {
                return "armv7";
            }

            // For java7, we still need to run some shell commands to determine ABI of JVM
            String javaHome = System.getProperty("java.home");
            try {
                // determine if first JVM found uses ARM hard-float ABI
                int exitCode = runDiscardingOutput("which", "readelf");
                if (exitCode == 0) {
                    String[] cmdarray = {
                        "/bin/sh",
                        "-c",
                        "find '"
                                + javaHome
                                + "' -name 'libjvm.so' | head -1 | xargs readelf -A | "
                                + "grep 'Tag_ABI_VFP_args: VFP registers'"
                    };
                    exitCode = runDiscardingOutput(cmdarray);
                    if (exitCode == 0) {
                        return "armv7";
                    }
                } else {
                    LogHolder.logger.warn(
                            "readelf not found. Cannot check if running on an armhf system, armel architecture will be presumed");
                }
            } catch (IOException | InterruptedException e) {
                // ignored: fall back to "arm" arch (soft-float ABI)
                if (e instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
            }
        }
        // Use armv5, soft-float ABI
        return "arm";
    }

    /**
     * Run {@code command}, discard its output, and return the exit code. Merges stderr into stdout
     * and drains the combined stream to EOF <em>before</em> {@code waitFor()}, so the child can never
     * block writing to a full pipe, and closes every process stream so no file descriptor leaks.
     * Java&nbsp;8-safe (no {@code Redirect.DISCARD}).
     */
    private static int runDiscardingOutput(String... command) throws IOException, InterruptedException {
        Process process = new ProcessBuilder(command).redirectErrorStream(true).start();
        process.getOutputStream().close();
        try (InputStream in = process.getInputStream()) {
            byte[] buffer = new byte[4096];
            while (in.read(buffer) != -1) {
                // drain so the child never blocks on a full pipe
            }
        }
        return process.waitFor();
    }

    /**
     * Returns the canonical architecture folder name for the running JVM
     * (e.g. {@code "x86_64"}, {@code "aarch64"}, {@code "armv7"}).
     *
     * <p>The {@code net.ladenthin.llama.osinfo.architecture} system property overrides
     * autodetection when set.
     *
     * @return the canonical architecture folder name
     */
    public static String getArchName() {
        String override = new LlamaSystemProperties().getOsinfoArchitecture();
        if (override != null) {
            return override;
        }

        String osArch = System.getProperty("os.arch");

        if (osArch.startsWith("arm")) {
            osArch = resolveArmArchType();
        } else {
            String lc = osArch.toLowerCase(Locale.US);
            if (archMapping.containsKey(lc)) return archMapping.get(lc);
        }
        return translateArchNameToFolderName(osArch);
    }

    static String translateOSNameToFolderName(String osName) {
        if (osName.contains("Windows")) {
            return "Windows";
        } else if (osName.contains("Mac") || osName.contains("Darwin")) {
            return "Mac";
        } else if (osName.contains("AIX")) {
            return "AIX";
        } else if (isAndroid()) {
            return "Linux-Android";
        } else if (isMusl()) {
            return "Linux-Musl";
        } else if (osName.contains("Linux")) {
            return "Linux";
        } else {
            return osName.replaceAll("\\W", "");
        }
    }

    static String translateArchNameToFolderName(String archName) {
        return archName.replaceAll("\\W", "");
    }

    /**
     * Class-wrapper around the logger object to avoid build-time initialization of the logging
     * framework in native-image
     */
    private static class LogHolder {
        private static final Logger logger = LoggerFactory.getLogger(OSInfo.class);
    }
}
