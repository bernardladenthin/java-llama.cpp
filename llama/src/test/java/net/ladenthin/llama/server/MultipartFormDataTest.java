// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

package net.ladenthin.llama.server;

import static org.hamcrest.MatcherAssert.assertThat;
import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.nullValue;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Arrays;
import net.ladenthin.llama.ClaudeGenerated;
import org.junit.jupiter.api.Test;

/**
 * The multipart/form-data parser of {@code POST /v1/audio/transcriptions} (TODO AB8): text fields become a
 * JSON object of strings (a repeated field an array, as llama.cpp's server-http.cpp builds it), parts with a
 * file name are files, and a body that is no multipart form is refused by name.
 */
@ClaudeGenerated(
        purpose = "Verify the multipart/form-data parser against RFC 7578 bodies: fields and files, a repeated "
                + "field, a quoted boundary, binary content holding CRLF and dashes, preamble and epilogue, and "
                + "the refusals of a missing boundary, an unterminated body and a part without a name.")
public class MultipartFormDataTest {

    private static final String BOUNDARY = "----jllama-boundary";

    private static byte[] form(Object... partsAndBoundaryEnd) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (Object part : partsAndBoundaryEnd) {
            byte[] bytes = part instanceof byte[] ? (byte[]) part : ((String) part).getBytes(StandardCharsets.UTF_8);
            out.write(bytes, 0, bytes.length);
        }
        return out.toByteArray();
    }

    private static String field(String name, String value) {
        return "--" + BOUNDARY + "\r\nContent-Disposition: form-data; name=\"" + name + "\"\r\n\r\n" + value + "\r\n";
    }

    private static String fileHead(String name, String filename, String type) {
        return "--" + BOUNDARY + "\r\nContent-Disposition: form-data; name=\"" + name + "\"; filename=\"" + filename
                + "\"\r\nContent-Type: " + type + "\r\n\r\n";
    }

    private static final String END = "--" + BOUNDARY + "--\r\n";
    private static final String TYPE = "multipart/form-data; boundary=" + BOUNDARY;

    @Test
    public void fieldsAreStringsAndPartsWithAFileNameAreFiles() {
        byte[] audio = {'R', 'I', 'F', 'F', '\r', '\n', '-', '-', 0, (byte) 0xFF, '\r', '\n', '-', '-'};
        MultipartFormData form = MultipartFormData.parse(
                form(
                        field("language", "de"),
                        fileHead("file", "clip.wav", "audio/wav"),
                        audio,
                        "\r\n",
                        field("temperature", "0"),
                        END),
                TYPE);
        assertThat(form.fields().toString(), is("{\"language\":\"de\",\"temperature\":\"0\"}"));
        MultipartFormData.FilePart file = form.file("file");
        assertArrayEquals(audio, file.data());
        assertThat(file.filename(), is("clip.wav"));
        assertThat(file.contentType(), is("audio/wav"));
        assertThat(form.file("other"), is(nullValue()));
    }

    @Test
    public void theFormNamesItsFieldsAndFiles() {
        MultipartFormData form = MultipartFormData.parse(
                form(field("language", "de"), fileHead("file", "clip.wav", "audio/wav"), "RIFF\r\n", END), TYPE);
        assertThat(form.toString(), is("MultipartFormData(fields=[language], files=[file])"));
    }

    @Test
    public void aRepeatedFieldIsAnArrayAsUpstreamBuildsIt() {
        MultipartFormData form =
                MultipartFormData.parse(form(field("a", "1"), field("a", "2"), field("a", "3"), END), TYPE);
        assertThat(form.fields().toString(), is("{\"a\":[\"1\",\"2\",\"3\"]}"));
    }

    @Test
    public void aQuotedBoundaryAPreambleAndAnEpilogueAreRead() {
        MultipartFormData form = MultipartFormData.parse(
                form("a preamble the parser skips\r\n", field("prompt", "Ada; \"Lovelace\""), END, "an epilogue"),
                "Multipart/Form-Data; charset=utf-8; boundary=\"" + BOUNDARY + "\"");
        assertThat(form.fields().path("prompt").asText(), is("Ada; \"Lovelace\""));
    }

    @Test
    public void aFieldKeepsItsUtf8Text() {
        MultipartFormData form = MultipartFormData.parse(form(field("prompt", "Grüße, 日本"), END), TYPE);
        assertThat(form.fields().path("prompt").asText(), is("Grüße, 日本"));
    }

    @Test
    public void aBodyThatIsNoMultipartFormIsRefusedByName() {
        IllegalArgumentException json = assertThrows(
                IllegalArgumentException.class, () -> MultipartFormData.parse(new byte[0], "application/json"));
        assertThat(json.getMessage(), containsString("multipart/form-data"));
        IllegalArgumentException none =
                assertThrows(IllegalArgumentException.class, () -> MultipartFormData.parse(new byte[0], null));
        assertThat(none.getMessage(), containsString("multipart/form-data"));
        IllegalArgumentException noBoundary = assertThrows(
                IllegalArgumentException.class, () -> MultipartFormData.parse(new byte[0], "multipart/form-data"));
        assertThat(noBoundary.getMessage(), containsString("boundary"));
    }

    @Test
    public void aBoundaryLongerThanRfc2046AllowsIsRefusedBeforeTheBodyIsSearched() {
        // RFC 2046 allows a boundary of 70 characters, and cpp-httplib refuses a longer one for this reason: the
        // delimiter search takes the boundary's length at every byte of the body, so a boundary of 300,000
        // characters (what the JDK's server passes in a header) and 16 MiB of dashes kept a thread busy for
        // about 20 minutes before the request was answered 400.
        String seventy = "b".repeat(70);
        String partOf70 = "--" + seventy + "\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\n1\r\n";
        MultipartFormData form = MultipartFormData.parse(
                form(partOf70, "--" + seventy + "--\r\n"), "multipart/form-data; boundary=" + seventy);
        assertThat(form.fields().get("a").asText(), is("1"));

        String longer = "-".repeat(100_000) + "X";
        byte[] dashes = new byte[1 << 20];
        Arrays.fill(dashes, (byte) '-');
        IllegalArgumentException e = assertTimeoutPreemptively(
                Duration.ofSeconds(5),
                () -> assertThrows(
                        IllegalArgumentException.class,
                        () -> MultipartFormData.parse(dashes, "multipart/form-data; boundary=" + longer)));
        assertThat(e.getMessage(), containsString("70"));
        assertThrows(
                IllegalArgumentException.class,
                () -> MultipartFormData.parse(
                        form(partOf70.replace(seventy, seventy + "b")),
                        "multipart/form-data; boundary=" + seventy + "b"));
    }

    @Test
    public void aBodyWithoutItsClosingDelimiterIsRefused() {
        IllegalArgumentException e = assertThrows(
                IllegalArgumentException.class, () -> MultipartFormData.parse(form(field("a", "1")), TYPE));
        assertThat(e.getMessage(), containsString("closing"));
        IllegalArgumentException noStart = assertThrows(
                IllegalArgumentException.class, () -> MultipartFormData.parse(form("nothing but text"), TYPE));
        assertThat(noStart.getMessage(), containsString(BOUNDARY));
    }

    @Test
    public void aPartWithoutANameOrHeadersIsRefused() {
        IllegalArgumentException noName = assertThrows(
                IllegalArgumentException.class,
                () -> MultipartFormData.parse(
                        form("--" + BOUNDARY + "\r\nContent-Disposition: form-data\r\n\r\nx\r\n", END), TYPE));
        assertThat(noName.getMessage(), containsString("name"));
        IllegalArgumentException noHeadEnd = assertThrows(
                IllegalArgumentException.class,
                () -> MultipartFormData.parse(
                        form("--" + BOUNDARY + "\r\nContent-Disposition: form-data; name=\"x\"\r\n", END), TYPE));
        assertThat(noHeadEnd.getMessage(), containsString("header"));
    }
}
