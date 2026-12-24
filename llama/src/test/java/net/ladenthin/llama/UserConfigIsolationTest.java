// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.endsWith;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.notNullValue;

import java.io.File;
import org.junit.jupiter.api.Test;

/**
 * The tests run without the developer's llama.cpp configuration: every model load applies the user's
 * {@code config.ini}, so a key there changed what the tests load. Surefire points the variables
 * llama.cpp reads at a directory nobody creates (root pom, {@code environmentVariables}).
 */
public class UserConfigIsolationTest {

    @Test
    public void theVariablesOfTheUsersConfigurationNameADirectoryThatDoesNotExist() {
        for (String variable : new String[] {"XDG_CONFIG_HOME", "APPDATA", "LLAMA_HOME"}) {
            String directory = System.getenv(variable);
            assertThat(variable, directory, notNullValue());
            assertThat(variable, directory, endsWith("no-user-config"));
            assertThat(directory, new File(directory).exists(), is(false));
        }
    }
}
