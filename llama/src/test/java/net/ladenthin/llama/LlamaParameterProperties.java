// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
package net.ladenthin.llama;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import net.jqwik.api.ForAll;
import net.jqwik.api.Property;
import net.jqwik.api.constraints.FloatRange;
import net.ladenthin.llama.parameters.InferenceParameters;

/**
 * Properties of the request body {@link InferenceParameters} renders: every value in range reaches the body as
 * the number it was given (the body, {@code toJson()}, and not the redacted debug view {@code toString()}).
 */
public class LlamaParameterProperties {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    @Property
    boolean theTemperatureReachesTheBodyAsGiven(@ForAll @FloatRange(min = 0.0f, max = 2.0f) float temperature)
            throws Exception {
        JsonNode body = MAPPER.readTree(
                new InferenceParameters("").withTemperature(temperature).toJson());
        return body.get("temperature").floatValue() == temperature;
    }

    @Property
    boolean theTopPReachesTheBodyAsGiven(@ForAll @FloatRange(min = 0.0f, max = 1.0f) float topP) throws Exception {
        JsonNode body =
                MAPPER.readTree(new InferenceParameters("").withTopP(topP).toJson());
        return body.get("top_p").floatValue() == topP;
    }
}
