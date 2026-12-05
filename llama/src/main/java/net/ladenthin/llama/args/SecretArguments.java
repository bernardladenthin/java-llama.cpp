// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.args;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * The llama.cpp options whose value is a secret, and the redaction of an argument vector for a
 * debug view.
 *
 * <p>{@code toString()} of {@code ModelParameters} and of {@code NativeServer} renders the argument
 * vector, and both end up in log lines and exception messages; the value of {@code --api-key}, of
 * {@code --hf-token} / {@code -hft} and of {@code --mcp-servers-json} (whose servers may carry an
 * {@code Authorization} header) is replaced by {@link #REDACTED} there. The argument vector itself
 * ({@code toArray()}, what reaches the native parser) is never redacted.
 */
public final class SecretArguments {

    /** What a secret value is replaced with in a debug view. */
    public static final String REDACTED = "<redacted>";

    /** The options whose next argument is a secret. */
    private static final Set<String> SECRET_OPTIONS = Collections.unmodifiableSet(
            new HashSet<>(Arrays.asList("--api-key", "--hf-token", "-hft", "--mcp-servers-json")));

    private SecretArguments() {}

    /**
     * Whether the given option's value is a secret.
     *
     * @param option an option name such as {@code --api-key}
     * @return {@code true} when its value must not appear in a debug view
     */
    public static boolean isSecretOption(String option) {
        return SECRET_OPTIONS.contains(option);
    }

    /**
     * Returns a copy of an argument vector with the value of every secret option replaced by
     * {@link #REDACTED}: the argument after such an option, and the part after {@code =} of an
     * argument spelled {@code --api-key=<value>}.
     *
     * @param arguments the argument vector
     * @return the redacted copy
     */
    public static List<String> redact(Collection<String> arguments) {
        final List<String> redacted = new ArrayList<>(arguments.size());
        boolean secretNext = false;
        for (String argument : arguments) {
            if (secretNext) {
                redacted.add(REDACTED);
                secretNext = false;
                continue;
            }
            final int equals = argument.indexOf('=');
            if (equals != -1 && isSecretOption(argument.substring(0, equals))) {
                redacted.add(argument.substring(0, equals + 1) + REDACTED);
                continue;
            }
            redacted.add(argument);
            secretNext = isSecretOption(argument);
        }
        return redacted;
    }
}
