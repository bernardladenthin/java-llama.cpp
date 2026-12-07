// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.loader;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.empty;
import static org.hamcrest.Matchers.hasSize;
import static org.hamcrest.Matchers.matchesPattern;
import static org.hamcrest.Matchers.notNullValue;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * The check of the loaded natives against these classes (TODO AB9): the llama.cpp tag was compared, the
 * net.ladenthin:llama version was not, so natives of another version on the same tag mixed silently.
 */
class ForeignBuildCheckTest {

    private static Map<String, String> build(String tag, String version) {
        Map<String, String> build = new LinkedHashMap<>();
        build.put("llama.cpp", tag);
        if (version != null) {
            build.put("jllama.version", version);
        }
        return build;
    }

    @Test
    void theNativesOfThisBuildRaiseNoWarning() {
        assertThat(ForeignBuildCheck.warnings("b13019", "6.1.0", build("b13019", "6.1.0"), "6.1.0"), empty());
    }

    @Test
    void anotherLlamaCppTagIsNamed() {
        List<String> warnings = ForeignBuildCheck.warnings("b13019", "6.1.0", build("b13000", "6.1.0"), "6.1.0");
        assertThat(warnings, hasSize(1));
        assertThat(warnings.get(0), containsString("llama.cpp b13000"));
        assertThat(warnings.get(0), containsString("b13019"));
    }

    @Test
    void anotherVersionOnTheSameTagIsNamed() {
        List<String> warnings = ForeignBuildCheck.warnings("b13019", "6.1.0", build("b13019", "6.0.0"), "6.0.0");
        assertThat(warnings, hasSize(1));
        assertThat(warnings.get(0), containsString("net.ladenthin:llama 6.0.0"));
        assertThat(warnings.get(0), containsString("6.1.0"));
    }

    @Test
    void withoutABuildFileTheLibrarysOwnVersionDecides() {
        // Android and a lib.path directory without jllama-build.txt: the library's jllama_api_version
        List<String> warnings =
                ForeignBuildCheck.warnings("b13019", "6.1.0", Collections.<String, String>emptyMap(), "6.0.0");
        assertThat(warnings, contains(containsString("net.ladenthin:llama 6.0.0")));
        assertThat(
                ForeignBuildCheck.warnings("b13019", "6.1.0", Collections.<String, String>emptyMap(), "6.1.0"),
                empty());
    }

    @Test
    void anUnknownVersionOnEitherSideRaisesNoVersionWarning() {
        assertThat(ForeignBuildCheck.warnings("b13019", null, build("b13019", "6.0.0"), "6.0.0"), empty());
        assertThat(ForeignBuildCheck.warnings("b13019", "6.1.0", build("b13019", null), null), empty());
    }

    @Test
    void theClassesKnowTheirOwnVersion() {
        String version = ForeignBuildCheck.classesVersion();
        assertThat(version, notNullValue());
        assertThat(version, matchesPattern("\\d+\\.\\d+\\.\\d+(-SNAPSHOT)?"));
    }
}
