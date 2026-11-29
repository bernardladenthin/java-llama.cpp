// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Unit tests for the in-memory WAV writer (src/main/cpp/tts_wav.hpp) — our own code, not upstream.
// The Qwen3-TTS pipeline it pairs with (mtmd_helper::gen_audio) is entirely upstream-owned (no
// project-side DSP to unit-test here) and exercised end-to-end by the Java TtsIntegrationTest.

#include "tts_wav.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <vector>
#include <limits>
#include <cmath>

using namespace jllama_tts;

namespace {
uint32_t read_u32(const std::vector<uint8_t> &b, size_t off) {
    return (uint32_t)b[off] | ((uint32_t)b[off + 1] << 8) | ((uint32_t)b[off + 2] << 16) | ((uint32_t)b[off + 3] << 24);
}
std::string read_tag(const std::vector<uint8_t> &b, size_t off) {
    return std::string(b.begin() + off, b.begin() + off + 4);
}

uint32_t read_u16(const std::vector<uint8_t> &b, size_t off) { return (uint32_t)b[off] | ((uint32_t)b[off + 1] << 8); }
} // namespace

TEST(TtsWav, HeaderAndPayloadAreWellFormed) {
    std::vector<float> pcm = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f};
    std::vector<uint8_t> wav = pcm_to_wav16_bytes(pcm, 24000);

    // 44-byte header + 2 bytes per 16-bit sample.
    ASSERT_EQ(wav.size(), 44u + pcm.size() * 2);
    EXPECT_EQ(read_tag(wav, 0), "RIFF");
    EXPECT_EQ(read_tag(wav, 8), "WAVE");
    EXPECT_EQ(read_tag(wav, 12), "fmt ");
    EXPECT_EQ(read_tag(wav, 36), "data");
    EXPECT_EQ(read_u32(wav, 16), 16u);                             // PCM fmt-chunk size
    EXPECT_EQ(read_u32(wav, 24), 24000u);                          // sample rate
    EXPECT_EQ(read_u32(wav, 40), (uint32_t)(pcm.size() * 2));      // data size
    EXPECT_EQ(read_u32(wav, 4), 36u + (uint32_t)(pcm.size() * 2)); // RIFF chunk size

    // fmt-chunk fields written via put_u16 (offsets 20/22/32/34). No other test reads a u16 from the
    // header, so without these the s390x big-endian ctest gate cannot observe a put_u16 byte-order
    // regression at all -- every other assertion here is a u32 or an ASCII tag.
    EXPECT_EQ(read_u16(wav, 20), 1u);  // audio format = PCM
    EXPECT_EQ(read_u16(wav, 22), 1u);  // mono
    EXPECT_EQ(read_u16(wav, 32), 2u);  // block_align = num_channels * bits_per_sample/8
    EXPECT_EQ(read_u16(wav, 34), 16u); // bits_per_sample

    // byte_rate is the one computed u32 in the writer. Pin it at two sample rates so a hardcoded
    // constant cannot satisfy it and a dropped factor is caught.
    EXPECT_EQ(read_u32(wav, 28), 24000u * 2); // sample_rate * num_channels * bits_per_sample/8
    const std::vector<uint8_t> wav16k = pcm_to_wav16_bytes(pcm, 16000);
    EXPECT_EQ(read_u32(wav16k, 24), 16000u);
    EXPECT_EQ(read_u32(wav16k, 28), 16000u * 2);
}

TEST(TtsWav, ClampsAndEncodesSamplesLittleEndian) {
    std::vector<uint8_t> wav = pcm_to_wav16_bytes({0.0f, 1.0f, -1.0f, -2.0f}, 24000);
    // 0 -> 0; 1.0 -> 32767; -1.0 -> -32767; -2.0 clamps to -1.0 first, as llama.cpp's own writers
    // (mtmd-helper-gen.cpp, server-common.cpp) do, so -32767 too (until 2026-11-29 -32768).
    auto sample = [&](int i) -> int16_t {
        size_t off = 44 + i * 2;
        return (int16_t)((uint16_t)wav[off] | ((uint16_t)wav[off + 1] << 8));
    };
    EXPECT_EQ(sample(0), 0);
    EXPECT_EQ(sample(1), 32767);
    EXPECT_EQ(sample(2), -32767);
    EXPECT_EQ(sample(3), -32767);
}

// A NaN sample was cast to int16_t unclamped (undefined behaviour: the comparisons of the clamp are
// false for NaN), and a sample was truncated towards zero where llama.cpp rounds (std::lround).
TEST(TtsWav, NaNIsSilenceAndSamplesAreRoundedAsLlamaCppRoundsThem) {
    const float lsb = 1.0f / 32767.0f;
    std::vector<uint8_t> wav = pcm_to_wav16_bytes({std::nanf(""), 0.75f * lsb, -0.75f * lsb, 2.25f * lsb,
                                                   std::numeric_limits<float>::infinity(),
                                                   -std::numeric_limits<float>::infinity()},
                                                  24000);
    auto sample = [&](int i) -> int16_t {
        size_t off = 44 + i * 2;
        return (int16_t)((uint16_t)wav[off] | ((uint16_t)wav[off + 1] << 8));
    };
    EXPECT_EQ(sample(0), 0);
    EXPECT_EQ(sample(1), 1);
    EXPECT_EQ(sample(2), -1);
    EXPECT_EQ(sample(3), 2);
    EXPECT_EQ(sample(4), 32767);
    EXPECT_EQ(sample(5), -32767);
}

// The RIFF sizes are 32-bit: past 2^31 - 18 samples data_size and chunk_size wrapped and the header
// described another file.
TEST(TtsWav, ASampleCountTheHeaderCannotDescribeIsRefused) {
    const size_t largest = (static_cast<size_t>(UINT32_MAX) - 36) / 2;
    EXPECT_TRUE(wav16_fits(0));
    EXPECT_TRUE(wav16_fits(largest));
    EXPECT_FALSE(wav16_fits(largest + 1));
    EXPECT_FALSE(wav16_fits(static_cast<size_t>(UINT32_MAX)));
}

// b12459: llama.cpp's PCM output is interleaved by channel (YuE2 is stereo). A stereo file must say
// two channels, double the byte rate and block alignment, and keep the samples in their order --
// written as mono, a song would play at half its length with the channels alternating sample by sample.
TEST(TtsWav, StereoSamplesStayInterleavedAndTheHeaderSaysTwoChannels) {
    const std::vector<float> lr = {0.5f, -0.5f, 0.25f, -0.25f}; // two frames: L R L R
    const std::vector<uint8_t> wav = pcm_to_wav16_bytes(lr, 44100, 2);
    ASSERT_EQ(wav.size(), 44u + lr.size() * 2);
    EXPECT_EQ(read_u16(wav, 22), 2u);         // channels
    EXPECT_EQ(read_u32(wav, 24), 44100u);     // the rate per channel
    EXPECT_EQ(read_u32(wav, 28), 44100u * 4); // byte rate = rate * channels * 2
    EXPECT_EQ(read_u16(wav, 32), 4u);         // block align = channels * 2
    EXPECT_EQ(read_u32(wav, 40), 8u);         // data size
    auto sample = [&](int i) -> int16_t {
        const size_t off = 44 + i * 2;
        return (int16_t)((uint16_t)wav[off] | ((uint16_t)wav[off + 1] << 8));
    };
    // rounded as llama.cpp rounds: 0.5 * 32767 = 16383.5, 0.25 * 32767 = 8191.75
    EXPECT_EQ(sample(0), 16384);
    EXPECT_EQ(sample(1), -16384);
    EXPECT_EQ(sample(2), 8192);
    EXPECT_EQ(sample(3), -8192);
    // a count below one is mono, the one-argument call too
    EXPECT_EQ(read_u16(pcm_to_wav16_bytes(lr, 44100, 0), 22), 1u);
    EXPECT_EQ(read_u16(pcm_to_wav16_bytes(lr, 44100), 22), 1u);
}
