// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama.ffm;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

import org.junit.jupiter.api.Test;

/** The version rule between llama-ffm and the library it binds; no native library needed. */
class ApiVersionCheckTest {

    @Test
    void theModuleVersionIsTheOneTheBuildFiltered() {
        // surefire passes the pom version (the same property JllamaNativeTest compares the library with)
        assertEquals(System.getProperty("net.ladenthin.llama.ffm.expected.version"), ApiVersionCheck.moduleVersion());
    }

    @Test
    void aLibraryOfTheModulesVersionIsAccepted() {
        assertNull(ApiVersionCheck.mismatch("6.1.0", "6.1.0"));
    }

    @Test
    void anUnknownModuleVersionChecksNothing() {
        assertNull(ApiVersionCheck.mismatch("6.0.0", null));
    }

    @Test
    void aLibraryOfAnotherVersionIsRefusedNamingBoth() {
        String reason = ApiVersionCheck.mismatch("6.0.0", "6.1.0");
        assertThat(reason, containsString("libjllama is version 6.0.0"));
        assertThat(reason, containsString("llama-ffm 6.1.0"));
        assertThat(reason, containsString("net.ladenthin:llama 6.1.0"));
    }
}
