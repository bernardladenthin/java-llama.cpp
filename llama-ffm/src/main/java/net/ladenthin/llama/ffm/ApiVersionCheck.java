// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import java.io.IOException;
import java.io.InputStream;
import java.util.Properties;

/**
 * The loaded library must be the version of this module. The bindings are written against one
 * {@code jllama_api.h}: a library of another version may have every symbol they look up and still lay
 * out a struct differently ({@code jllama_tts_options} grew at b12453, b12459 and b12494), which a call
 * would read wrongly without an error. A missing symbol fails the binding anyway; a moved field did not.
 */
final class ApiVersionCheck {

    /** The resource the build writes this module's version into. */
    static final String RESOURCE = "llama-ffm.properties";

    private ApiVersionCheck() {}

    /**
     * This module's version, from the resource the build filtered; {@code null} where it is missing (an
     * IDE that compiled the sources without Maven's resource step), in which case nothing is checked.
     *
     * @return the version, or {@code null}
     */
    static String moduleVersion() {
        try (InputStream in = ApiVersionCheck.class.getResourceAsStream(RESOURCE)) {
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

    /**
     * Why a library of {@code libraryVersion} cannot serve this module, or {@code null} when it can.
     *
     * @param libraryVersion {@code jllama_api_version()} of the loaded library
     * @param moduleVersion this module's version, {@code null} when unknown
     * @return the reason, or {@code null}
     */
    static String mismatch(String libraryVersion, String moduleVersion) {
        if (moduleVersion == null || moduleVersion.equals(libraryVersion)) {
            return null;
        }
        return "the loaded libjllama is version " + libraryVersion + ", llama-ffm " + moduleVersion
                + ": use the natives jars of net.ladenthin:llama " + moduleVersion
                + " (the C API's structs and functions are those of one version)";
    }
}
