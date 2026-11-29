// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// In-memory 16-bit PCM WAV writer for the TTS engine. The JNI layer hands the bytes straight to
// Java, so — unlike the upstream CLI's file-writing save_wav16 — this builds the RIFF/WAVE container
// into a byte vector and returns it. Header-only so the engine and the C++ unit tests can both use it.

#ifndef JLLAMA_TTS_WAV_HPP
#define JLLAMA_TTS_WAV_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace jllama_tts {

// Whether a WAV of `samples` 16-bit samples fits the 32-bit sizes of its RIFF header.
inline bool wav16_fits(size_t samples) {
    return samples <= (static_cast<size_t>(UINT32_MAX) - 36) / 2;
}

// Encode float PCM samples (range ~[-1, 1]) as a 16-bit WAV byte stream (returned, not written to a
// file). Samples are clamped to [-1, 1], scaled by 32767 and rounded, a NaN is 0. With more than one channel the
// samples are interleaved (left, right, left, ...), as llama.cpp's PCM output is since b12459, and
// the header says so; a channel count below 1 is mono.
inline std::vector<uint8_t> pcm_to_wav16_bytes(const std::vector<float> &data, int sample_rate, int channels = 1) {
    if (!wav16_fits(data.size())) {
        throw std::length_error("the audio has " + std::to_string(data.size()) +
                                " samples, more than a WAV file can describe");
    }
    const uint16_t num_channels = (uint16_t)(channels > 0 ? channels : 1);
    const uint16_t bits_per_sample = 16;
    const uint32_t data_size = (uint32_t)(data.size() * (bits_per_sample / 8));
    const uint32_t byte_rate = (uint32_t)sample_rate * num_channels * (bits_per_sample / 8);
    const uint16_t block_align = num_channels * (bits_per_sample / 8);
    const uint32_t chunk_size = 36 + data_size;

    std::vector<uint8_t> out;
    out.reserve(44 + data_size);

    auto put_u32 = [&out](uint32_t v) {
        out.push_back((uint8_t)(v & 0xff));
        out.push_back((uint8_t)((v >> 8) & 0xff));
        out.push_back((uint8_t)((v >> 16) & 0xff));
        out.push_back((uint8_t)((v >> 24) & 0xff));
    };
    auto put_u16 = [&out](uint16_t v) {
        out.push_back((uint8_t)(v & 0xff));
        out.push_back((uint8_t)((v >> 8) & 0xff));
    };
    auto put_tag = [&out](const char *tag) {
        out.push_back((uint8_t)tag[0]);
        out.push_back((uint8_t)tag[1]);
        out.push_back((uint8_t)tag[2]);
        out.push_back((uint8_t)tag[3]);
    };

    put_tag("RIFF");
    put_u32(chunk_size);
    put_tag("WAVE");
    put_tag("fmt ");
    put_u32(16); // PCM fmt-chunk size
    put_u16(1);  // audio format = PCM
    put_u16(num_channels);
    put_u32((uint32_t)sample_rate);
    put_u32(byte_rate);
    put_u16(block_align);
    put_u16(bits_per_sample);
    put_tag("data");
    put_u32(data_size);

    for (const float sample : data) {
        // as llama.cpp's own writers (mtmd-helper-gen.cpp, server-common.cpp): clamped to [-1, 1] and
        // rounded; a NaN, which no clamp catches, is silence
        const float clamped = std::isnan(sample) ? 0.0f : std::max(-1.0f, std::min(1.0f, sample));
        const auto pcm = static_cast<int16_t>(std::lround(clamped * 32767.0f));
        out.push_back((uint8_t)(pcm & 0xff));
        out.push_back((uint8_t)((pcm >> 8) & 0xff));
    }

    return out;
}

} // namespace jllama_tts

#endif // JLLAMA_TTS_WAV_HPP
