// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.is;

import java.util.Arrays;
import java.util.Collections;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

@ClaudeGenerated(
        purpose = "Pin the redaction of an argument vector for a debug view: the value after "
                + "--api-key, --hf-token, -hft and --mcp-servers-json is replaced, the part after '=' "
                + "of such an option spelled with '=' too, and nothing else changes.")
public class SecretArgumentsTest {

    @Test
    public void theValueOfEverySecretOptionIsReplaced() {
        assertThat(
                SecretArguments.redact(Arrays.asList(
                        "-m",
                        "model.gguf",
                        "--api-key",
                        "k1,k2",
                        "--hf-token",
                        "hf_x",
                        "-hft",
                        "hf_y",
                        "--mcp-servers-json",
                        "{\"a\":1}",
                        "--port",
                        "9931")),
                contains(
                        "-m",
                        "model.gguf",
                        "--api-key",
                        SecretArguments.REDACTED,
                        "--hf-token",
                        SecretArguments.REDACTED,
                        "-hft",
                        SecretArguments.REDACTED,
                        "--mcp-servers-json",
                        SecretArguments.REDACTED,
                        "--port",
                        "9931"));
    }

    @Test
    public void anOptionSpelledWithAnEqualsSignIsReplacedAfterIt() {
        assertThat(
                SecretArguments.redact(Arrays.asList("--api-key=secret", "--port=9931")),
                contains("--api-key=" + SecretArguments.REDACTED, "--port=9931"));
    }

    @Test
    public void aSecretOptionWithoutAValueAndAnArgvWithoutSecretsStayAsTheyAre() {
        assertThat(
                SecretArguments.redact(Arrays.asList("--port", "1", "--api-key")),
                contains("--port", "1", "--api-key"));
        assertThat(SecretArguments.redact(Collections.<String>emptyList()).isEmpty(), is(true));
        assertThat(SecretArguments.isSecretOption("--api-key-file"), is(false));
        assertThat(SecretArguments.isSecretOption("--ssl-key-file"), is(false));
        assertThat(SecretArguments.isSecretOption("-hft"), is(true));
    }
}
