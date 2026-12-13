// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Test;

/**
 * {@code src/main/cpp/jllama.h} is maintained by hand, and it is what gives the {@code LlamaModel} entry
 * points of {@code jllama.cpp} their C linkage: a native method missing from it compiles and links under
 * its C++-mangled name, which the JVM does not find -- the first call throws {@code UnsatisfiedLinkError}
 * (caught that way for {@code handleSystemOne} at the b11361 bump). This holds the header to the class: a
 * declaration for every native method and none for a method that is gone, each with the comment block
 * {@code javac -h} writes, whose signature is the method's JNI descriptor (two had gone stale, TODO J7).
 */
@ClaudeGenerated(
        purpose = "Hold the hand-maintained jllama.h to LlamaModel's native methods: a declaration per method, "
                + "none for a removed one, and comment signatures equal to the JNI descriptors.")
public class JniHeaderTest {

    private static final Path HEADER = Paths.get("src", "main", "cpp", "jllama.h");

    private static final Pattern BLOCK = Pattern.compile(
            // horizontal whitespace only around each line break: \s* on both sides of \n backtracks over the same
            // characters (SonarCloud S8786)
            "\\* Class:[ \\t]+net_ladenthin_llama_LlamaModel[ \\t]*\\r?\\n[ \\t]*\\* Method:[ \\t]+(\\w+)[ \\t]*\\r?\\n"
                    + "[ \\t]*\\* Signature:[ \\t]+(\\S+)");

    private static final Pattern DECLARATION =
            Pattern.compile("JNIEXPORT\\s+\\S+\\s+JNICALL\\s+Java_net_ladenthin_llama_LlamaModel_(\\w+)\\(");

    @Test
    public void everyNativeMethodIsDeclaredWithItsDescriptor() throws IOException {
        assertTrue(Files.exists(HEADER), "the module basedir is the working directory: " + HEADER.toAbsolutePath());
        String header = new String(Files.readAllBytes(HEADER), StandardCharsets.UTF_8);

        Map<String, String> natives = new TreeMap<>();
        for (Method method : LlamaModel.class.getDeclaredMethods()) {
            if (Modifier.isNative(method.getModifiers())) {
                natives.put(method.getName(), descriptor(method));
            }
        }
        Map<String, String> documented = new TreeMap<>();
        Matcher block = BLOCK.matcher(header);
        while (block.find()) {
            documented.put(block.group(1), block.group(2));
        }
        Map<String, Boolean> declared = new TreeMap<>();
        Matcher declaration = DECLARATION.matcher(header);
        while (declaration.find()) {
            declared.put(declaration.group(1), Boolean.TRUE);
        }

        assertEquals(natives.keySet(), declared.keySet(), "the declarations of jllama.h and LlamaModel's natives");
        assertEquals(natives, documented, "the signatures of jllama.h's comment blocks");
    }

    private static String descriptor(Method method) {
        StringBuilder sb = new StringBuilder("(");
        for (Class<?> parameter : method.getParameterTypes()) {
            sb.append(descriptor(parameter));
        }
        return sb.append(')').append(descriptor(method.getReturnType())).toString();
    }

    private static String descriptor(Class<?> type) {
        if (type.isArray()) {
            return "[" + descriptor(type.getComponentType());
        }
        if (!type.isPrimitive()) {
            return "L" + type.getName().replace('.', '/') + ";";
        }
        if (type == void.class) {
            return "V";
        }
        if (type == boolean.class) {
            return "Z";
        }
        if (type == byte.class) {
            return "B";
        }
        if (type == char.class) {
            return "C";
        }
        if (type == short.class) {
            return "S";
        }
        if (type == int.class) {
            return "I";
        }
        if (type == long.class) {
            return "J";
        }
        if (type == float.class) {
            return "F";
        }
        return "D";
    }
}
