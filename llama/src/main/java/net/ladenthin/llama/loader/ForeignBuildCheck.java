// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import org.jspecify.annotations.Nullable;

/**
 * Whether the loaded native library belongs to these classes: the llama.cpp tag it was built from, and the
 * {@code net.ladenthin:llama} version it was built as. Natives of another version on the same tag mixed silently
 * before 2026-12-07 (TODO AB9); the version comes from the library's {@code jllama-build.txt}, or, where there
 * is none (Android, a {@code lib.path} directory without it), from the library itself
 * ({@code jllama_api_version}).
 */
public final class ForeignBuildCheck {

    private static final String VERSION_RESOURCE = "jllama-version.properties";

    private ForeignBuildCheck() {}

    /**
     * The warnings for the loaded natives, empty when they belong to these classes.
     *
     * @param pinnedTag the llama.cpp tag these classes pin
     * @param classesVersion the {@code net.ladenthin:llama} version of these classes, {@code null} when unknown
     * @param build the build facts next to the loaded library ({@code llama.cpp}, {@code jllama.version}), empty
     *     when there are none
     * @param nativeApiVersion the version the library reports itself, {@code null} when unknown
     * @return one line per mismatch
     */
    public static List<String> warnings(
            String pinnedTag,
            @Nullable String classesVersion,
            Map<String, String> build,
            @Nullable String nativeApiVersion) {
        List<String> warnings = new ArrayList<>();
        String tag = build.get(LlamaLoader.BUILD_KEY_LLAMA_CPP);
        if (tag != null && !pinnedTag.equals(tag)) {
            warnings.add("the loaded natives were built from llama.cpp " + tag + ", this jar pins " + pinnedTag
                    + " -- use the natives of the same net.ladenthin:llama version");
        }
        String nativesVersion = build.get(LlamaLoader.BUILD_KEY_JLLAMA_VERSION);
        if (nativesVersion == null) {
            nativesVersion = nativeApiVersion;
        }
        if (classesVersion != null && nativesVersion != null && !classesVersion.equals(nativesVersion)) {
            warnings.add("the loaded natives are net.ladenthin:llama " + nativesVersion + ", these classes "
                    + classesVersion + " -- use the natives of the same version");
        }
        return warnings;
    }

    /**
     * The {@code net.ladenthin:llama} version of these classes, which the build writes into a resource next to
     * this class.
     *
     * @return the version, {@code null} when the resource is missing (classes not built by Maven)
     */
    public static @Nullable String classesVersion() {
        try (InputStream in = ForeignBuildCheck.class.getResourceAsStream(VERSION_RESOURCE)) {
            if (in == null) {
                return null;
            }
            Properties properties = new Properties();
            properties.load(in);
            String version = properties.getProperty("version");
            return version == null || version.isEmpty() || version.startsWith("${") ? null : version;
        } catch (IOException e) {
            return null;
        }
    }
}
