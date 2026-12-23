// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Helpers the tests of the C API share: the string holder, a scope guard, a shared-model suite, the held inference
// loop, the log capture, the argv of a load, whole files, environment variables, a polling wait, and the speech
// side: loaded speech pairs, a synthesis, the fields of a WAV and sine tones. Nothing here depends on a JSON library,
// so a file whose `json` is the server's (test_engine_tuning.cpp) includes it as well as one whose `json` is
// nlohmann's.

#pragma once

#include "jllama_api.h"
#include "test_temp_dir.hpp"
#include "tts_wav.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace jllama::engine {
void set_worker_start_hook_for_testing(void (*hook)()); // jllama_engine.hpp, not exported
} // namespace jllama::engine

namespace jllama_test {

// A string the C API hands out. Taking the address of `s` (every call writes its answer through `&x.s`) frees what
// the previous call put there, so one Owned can be reused for several calls without leaking (TODO ME4).
struct Owned {
    struct slot {
        char *p = nullptr;
        char **operator&() {
            jllama_string_free(p);
            p = nullptr;
            return &p;
        }
        operator char *() const { return p; }
    };
    slot s;
    Owned() = default;
    Owned(const Owned &) = delete;
    Owned &operator=(const Owned &) = delete;
    Owned(Owned &&other) noexcept { std::swap(s.p, other.s.p); }
    ~Owned() { jllama_string_free(s.p); }
    std::string str() const { return s.p != nullptr ? std::string(s.p) : std::string(); }
};

// Runs its cleanup when the test leaves the scope, also through an ASSERT's early return: a model is
// freed and its files removed rather than left for the rest of the run.
class at_scope_exit {
  public:
    explicit at_scope_exit(std::function<void()> cleanup) : cleanup_(std::move(cleanup)) {}
    at_scope_exit(const at_scope_exit &) = delete;
    at_scope_exit &operator=(const at_scope_exit &) = delete;
    ~at_scope_exit() { cleanup_(); }

  private:
    std::function<void()> cleanup_;
};

// The base of a suite whose tests share one model: the suite's SetUpTestSuite writes the model to path_ (and any
// further file it adds to files_) and loads it into model_; TearDownTestSuite frees the model and then removes
// path_ and files_, directories with what they hold. Suite is the suite itself, so every suite has statics of its own.
template <class Suite> class SharedModel : public ::testing::Test {
  protected:
    static void TearDownTestSuite() {
        jllama_model_free(model_);
        model_ = nullptr;
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
        for (const std::string &file : files_) {
            std::filesystem::remove_all(file, ignored);
        }
        files_.clear();
    }
    static inline std::string path_;
    static inline jllama_model *model_ = nullptr;
    static inline std::vector<std::string> files_;
};

// Holds the worker of the next load between reporting ready and entering its task loop until open() opens the
// gate: requests made meanwhile wait in the queue, and the loop takes them all in its first step. The end of the
// scope opens the gate as well and then removes the hook (the engine's set_worker_start_hook_for_testing).
class held_loop {
  public:
    held_loop() {
        set_open(false);
        jllama::engine::set_worker_start_hook_for_testing(&hold);
    }
    ~held_loop() {
        open();
        jllama::engine::set_worker_start_hook_for_testing(nullptr);
    }
    held_loop(const held_loop &) = delete;
    held_loop &operator=(const held_loop &) = delete;
    void open() { set_open(true); }

  private:
    struct gate {
        std::mutex mutex;
        std::condition_variable changed;
        bool open = false;
    };
    static gate &the_gate() {
        static gate g;
        return g;
    }
    static void hold() {
        gate &g = the_gate();
        std::unique_lock<std::mutex> lock(g.mutex);
        g.changed.wait(lock, [&g]() { return g.open; });
    }
    static void set_open(bool open) {
        gate &g = the_gate();
        {
            std::lock_guard<std::mutex> lock(g.mutex);
            g.open = open;
        }
        g.changed.notify_all();
    }
};

// Every line the library logs while it lives (the log callback is process-wide), as one text.
// stop() ends the capture and returns once the queued lines have reached it (the status of the swap).
class LogCapture {
  public:
    LogCapture() : started_(jllama_set_log_callback(&LogCapture::on_line, this) == JLLAMA_STATUS_OK) {
        EXPECT_TRUE(started_) << "jllama_set_log_callback";
    }
    ~LogCapture() { stop(); }
    LogCapture(const LogCapture &) = delete;
    LogCapture &operator=(const LogCapture &) = delete;

    // Whether the constructor's jllama_set_log_callback succeeded.
    bool started() const { return started_; }
    jllama_status stop() {
        if (!active_) {
            return JLLAMA_STATUS_OK;
        }
        active_ = false;
        return jllama_set_log_callback(nullptr, nullptr);
    }
    // Returns once every line logged before the call has reached the capture, which keeps capturing: a
    // swap to the same sink waits for the lines queued before it (patches/0081). A count that must not
    // have grown is read after it; without it a line still on common_log's worker is not counted yet.
    void drain() {
        if (active_) {
            EXPECT_EQ(jllama_set_log_callback(&LogCapture::on_line, this), JLLAMA_STATUS_OK);
        }
    }
    std::string text() {
        std::lock_guard<std::mutex> lock(mutex_);
        return text_;
    }
    int count(const std::string &needle) {
        std::lock_guard<std::mutex> lock(mutex_);
        int n = 0;
        for (size_t at = text_.find(needle); at != std::string::npos; at = text_.find(needle, at + needle.size())) {
            ++n;
        }
        return n;
    }
    // Waits until `needle` was logged at least `n` times, polling every `step`; false after `timeout`.
    bool wait_for(const std::string &needle, int n, std::chrono::milliseconds timeout,
                  std::chrono::milliseconds step = std::chrono::milliseconds(20)) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (count(needle) < n) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(step);
        }
        return true;
    }

  private:
    static void on_line(int, const char *text, void *user) {
        auto *self = static_cast<LogCapture *>(user);
        std::lock_guard<std::mutex> lock(self->mutex_);
        self->text_ += text;
    }
    std::mutex mutex_;
    std::string text_;
    bool started_ = false;
    bool active_ = true;
};

// The lines the server logs when it frees its model after the idle timeout and when it loads it again.
constexpr const char *SLEEPING_LINE = "server is entering sleeping state";
constexpr const char *WAKING_LINE = "server is exiting sleeping state";

// Waits until the server logged its n-th sleep, polling every 50 ms; false after `timeout`.
inline bool wait_for_sleeps(LogCapture &log, int n, std::chrono::milliseconds timeout = std::chrono::seconds(20)) {
    return log.wait_for(SLEEPING_LINE, n, timeout, std::chrono::milliseconds(50));
}

// The argv the C API takes, pointing into `args`, which must outlive it.
inline std::vector<const char *> c_argv(const std::vector<std::string> &args) {
    std::vector<const char *> argv;
    argv.reserve(args.size());
    for (const auto &a : args) {
        argv.push_back(a.c_str());
    }
    return argv;
}

// jllama_model_load with the arguments as strings.
inline jllama_status load_args(const std::vector<std::string> &args, jllama_model **out,
                               jllama_load_progress_fn progress = nullptr, void *user_data = nullptr) {
    const std::vector<const char *> argv = c_argv(args);
    return jllama_model_load(static_cast<int>(argv.size()), argv.data(), progress, user_data, out);
}

// jllama_model_load_video with the arguments as strings, no progress callback.
inline jllama_status load_video_args(const std::vector<std::string> &args, const jllama_video_decoder *decoder,
                                     jllama_model **out) {
    const std::vector<const char *> argv = c_argv(args);
    return jllama_model_load_video(static_cast<int>(argv.size()), argv.data(), nullptr, nullptr, decoder, out);
}

// jllama_server_start with the arguments as strings.
inline jllama_status server_start_args(const std::vector<std::string> &args, jllama_server **out) {
    const std::vector<const char *> argv = c_argv(args);
    return jllama_server_start(static_cast<int>(argv.size()), argv.data(), out);
}

// jllama_server_start_attached with the arguments as strings.
inline jllama_status server_attach_args(jllama_model *model, const std::vector<std::string> &args,
                                        jllama_server **out) {
    const std::vector<const char *> argv = c_argv(args);
    return jllama_server_start_attached(model, static_cast<int>(argv.size()), argv.data(), out);
}

// The bytes of a file, empty when it cannot be read.
inline std::string file_contents(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// Writes `bytes` as the whole content of a file, binary.
inline void write_bytes(const std::filesystem::path &path, const std::string &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// Writes `bytes` as the whole content of a file, binary.
inline void write_bytes(const std::filesystem::path &path, const std::vector<uint8_t> &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

// A call refused: it answered `expected`, and the error it left names `needle`. `context` -- anything a stream
// takes -- goes into both messages. Pass the call itself as `got`: it runs before the error is read.
template <class Context = const char *>
void expect_refused(jllama_status got, jllama_status expected, const std::string &needle, const Context &context = "") {
    EXPECT_EQ(got, expected) << context << ": " << jllama_last_error();
    const std::string error = jllama_last_error();
    EXPECT_NE(error.find(needle), std::string::npos) << context << ": " << error;
}

// A new directory below test_temp_directory() that no other test takes.
inline std::filesystem::path fresh_dir(const std::string &prefix) {
    const std::filesystem::path dir = unique_temp_path(prefix);
    std::filesystem::create_directories(dir);
    return dir;
}

// Sets (or, with nullptr, removes) an environment variable, the value in the narrow encoding std::getenv reads back
// (the code page on Windows). A death-test child inherits it.
inline void set_env(const char *name, const char *value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : ""); // an empty value removes the variable
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// The same from UTF-8 text, the way a shell or a parent process hands a variable to the JVM: UTF-16 on Windows,
// bytes elsewhere.
inline void set_env_utf8(const char *name, const char *value) {
#ifdef _WIN32
    const std::wstring wname(name, name + std::strlen(name));
    const std::wstring wvalue = value != nullptr ? std::filesystem::u8path(value).wstring() : std::wstring();
    _wputenv_s(wname.c_str(), wvalue.c_str()); // an empty value removes the variable
#else
    set_env(name, value);
#endif
}

// Sets (or, with nullptr, removes) an environment variable for the life of the object, and puts back the value
// it had before.
struct scoped_env {
    std::string name;
    bool had = false;
    std::string before;
    scoped_env(std::string n, const char *value) : name(std::move(n)) {
        const char *old = std::getenv(name.c_str()); // NOLINT(concurrency-mt-unsafe): a test thread alone
        had = old != nullptr;
        before = had ? old : "";
        set(value);
    }
    scoped_env(const scoped_env &) = delete;
    scoped_env &operator=(const scoped_env &) = delete;
    ~scoped_env() { set(had ? before.c_str() : nullptr); }
    void set(const char *value) const { set_env(name.c_str(), value); }
};

// Polls `predicate` every `step` until it holds or `budget` has passed; its last answer.
template <class Predicate>
bool eventually(Predicate predicate, std::chrono::milliseconds budget = std::chrono::seconds(5),
                std::chrono::milliseconds step = std::chrono::milliseconds(5)) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    do {
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(step);
    } while (std::chrono::steady_clock::now() < deadline);
    return predicate();
}

// A stop run on a thread of its own, which nothing joins: a stop that hangs must not hang the test, or a death-test
// child, which ends with std::_Exit. The thread keeps the result alive through its shared pointer.
class stop_on_a_thread {
  public:
    explicit stop_on_a_thread(std::function<int()> stop) : status_(std::make_shared<std::atomic<int>>(-1)) {
        std::thread([status = status_, stop = std::move(stop)]() { status->store(stop()); }).detach();
    }
    // Whether the stop has returned within `budget` (asked every 20 ms).
    bool returned_within(std::chrono::milliseconds budget) const {
        eventually([&] { return returned(); }, budget, std::chrono::milliseconds(20));
        return returned();
    }
    bool returned() const { return status_->load() != -1; }
    // What the stop returned, -1 while it runs.
    int status() const { return status_->load(); }

  private:
    std::shared_ptr<std::atomic<int>> status_;
};

// ---- Speech ----

// The fields of a WAV's bytes (any container of bytes): the little-endian 32-bit and 16-bit values at `at` and the
// four characters of a chunk tag.
template <class Bytes> uint32_t wav_u32(const Bytes &b, size_t at) {
    return uint32_t(uint8_t(b[at])) | uint32_t(uint8_t(b[at + 1])) << 8 | uint32_t(uint8_t(b[at + 2])) << 16 |
           uint32_t(uint8_t(b[at + 3])) << 24;
}
template <class Bytes> uint16_t wav_u16(const Bytes &b, size_t at) {
    return static_cast<uint16_t>(uint8_t(b[at]) | uint8_t(b[at + 1]) << 8);
}
template <class Bytes> std::string four_cc(const Bytes &b, size_t at) {
    return std::string(b.begin() + static_cast<std::ptrdiff_t>(at), b.begin() + static_cast<std::ptrdiff_t>(at + 4));
}

// The sample rate of a WAV, 0 for fewer bytes than the field.
template <class Bytes> uint32_t wav_rate(const Bytes &b) { return b.size() < 28 ? 0 : wav_u32(b, 24); }

// A WAV's header: more bytes than its 44, the tags RIFF and WAVE, `rate` samples a second and `channels` channels;
// `why` goes with every failure. A failure of the size is fatal: call it under ASSERT_NO_FATAL_FAILURE.
inline void expect_wav_header(const std::vector<unsigned char> &wav, uint32_t rate, uint16_t channels,
                              const char *why = "") {
    ASSERT_GT(wav.size(), 44u) << why;
    EXPECT_EQ(four_cc(wav, 0), "RIFF") << why;
    EXPECT_EQ(four_cc(wav, 8), "WAVE") << why;
    EXPECT_EQ(wav_rate(wav), rate) << why;
    EXPECT_EQ(wav_u16(wav, 22), channels) << why;
}

// The 16-bit samples per channel behind a WAV's 44-byte header, 0 for fewer bytes than a header.
template <class Bytes> size_t wav_samples(const Bytes &b, size_t channels = 1) {
    return b.size() < 44 ? 0 : (b.size() - 44) / (2 * channels);
}

// The frames of `per_frame` samples a 16-bit mono WAV holds, -1 when it is shorter than a header or its samples are
// no whole number of frames.
template <class Bytes> long wav_frames(const Bytes &b, size_t per_frame) {
    if (b.size() < 44) {
        return -1;
    }
    const size_t samples = wav_samples(b);
    return samples % per_frame == 0 ? static_cast<long>(samples / per_frame) : -1;
}

// `samples` samples of a sine of `hz` at `rate` samples a second and the given amplitude.
inline std::vector<float> sine(size_t samples, float hz = 440.0f, int rate = 16000, float amplitude = 0.5f) {
    std::vector<float> tone(samples);
    for (size_t i = 0; i < tone.size(); ++i) {
        tone[i] = amplitude * std::sin(2.0f * 3.14159265f * hz * static_cast<float>(i) / static_cast<float>(rate));
    }
    return tone;
}

// The same sine as a 16-bit WAV.
inline std::vector<uint8_t> sine_wav(size_t samples, float hz = 440.0f, int rate = 16000, float amplitude = 0.5f) {
    return jllama_tts::pcm_to_wav16_bytes(sine(samples, hz, rate, amplitude), rate);
}

// One second of a sine of `hz` at `rate`, amplitude 0.4, as a WAV below test_temp_directory() named `name_prefix`
// followed by the frequency and ".wav": a speaker reference. The path.
inline std::string reference_clip(const std::string &name_prefix, float hz, int rate) {
    const std::string path =
        (test_temp_directory() / (name_prefix + std::to_string(static_cast<int>(hz)) + ".wav")).string();
    const std::vector<uint8_t> wav = sine_wav(static_cast<size_t>(rate), hz, rate, 0.4f);
    write_bytes(path, std::string(wav.begin(), wav.end()));
    return path;
}

// The same sine as PCM16 the way the wire carries it: little-endian on every host (TODO X2-2), `peak` the amplitude.
inline std::vector<uint8_t> sine_pcm16_le(size_t samples, float hz = 440.0f, int rate = 16000, float peak = 16000.0f) {
    std::vector<uint8_t> pcm;
    pcm.reserve(2 * samples);
    for (const float value : sine(samples, hz, rate, peak)) {
        const auto u = static_cast<uint16_t>(static_cast<int16_t>(value));
        pcm.push_back(static_cast<uint8_t>(u & 0xff));
        pcm.push_back(static_cast<uint8_t>(u >> 8));
    }
    return pcm;
}

// The options of a synthesis: the library's defaults with `seed`.
inline jllama_tts_options tts_options(unsigned int seed) {
    jllama_tts_options options;
    jllama_tts_options_init(&options);
    options.seed = seed;
    return options;
}

// Synthesizes `text` with `options`; the status, and on success the WAV in *wav when one is given.
inline jllama_status tts_synthesize(jllama_tts_model *tts, const char *text, const jllama_tts_options &options,
                                    std::vector<unsigned char> *wav) {
    unsigned char *bytes = nullptr;
    size_t length = 0;
    const jllama_status status = jllama_tts_synthesize_options(tts, text, &options, &bytes, &length);
    if (status == JLLAMA_STATUS_OK && wav != nullptr) {
        wav->assign(bytes, bytes + length);
    }
    jllama_bytes_free(bytes);
    return status;
}

// The predefined voices of a speech model into `names`. The count starts at 7, so a call that writes none cannot pass
// as a model without voices. A refusal is fatal: call it under ASSERT_NO_FATAL_FAILURE.
inline void tts_voices(const jllama_tts_model *tts, std::vector<std::string> &names) {
    char **voices = nullptr;
    size_t count = 7;
    ASSERT_EQ(jllama_tts_voices(tts, &voices, &count), JLLAMA_STATUS_OK) << jllama_last_error();
    names.assign(voices, voices + count);
    jllama_strings_free(voices, count);
}

// Whether a speech model clones a voice from a speaker reference is `expected`; `why` goes with the failure. The
// answer starts at the other value, so a call that writes none fails. A refusal is fatal: call it under
// ASSERT_NO_FATAL_FAILURE.
inline void expect_clones(const jllama_tts_model *tts, bool expected, const char *why = "") {
    bool supported = !expected;
    ASSERT_EQ(jllama_tts_supports_speaker_reference(tts, &supported), JLLAMA_STATUS_OK) << jllama_last_error();
    EXPECT_EQ(supported, expected) << why;
}

// A backbone and a projector loaded as one speech model by the object, which frees it and removes both files. The
// owner writes the two files and calls load().
struct TtsPair {
    std::string backbone;
    std::string mmproj;
    jllama_tts_model *tts = nullptr;
    TtsPair() = default;
    TtsPair(const TtsPair &) = delete;
    TtsPair &operator=(const TtsPair &) = delete;
    ~TtsPair() {
        jllama_tts_free(tts);
        std::remove(backbone.c_str());
        std::remove(mmproj.c_str());
    }
    void load(int threads) {
        EXPECT_EQ(jllama_tts_load(backbone.c_str(), mmproj.c_str(), 0, threads, &tts), JLLAMA_STATUS_OK)
            << jllama_last_error();
    }
};

// The base of a suite whose tests share one speech model: the suite's SetUpTestSuite writes backbone() and mmproj()
// and calls load_pair(); TearDownTestSuite frees the model and removes both files. Suite is the suite itself, so every
// suite has statics of its own.
template <class Suite> class SharedTts : public ::testing::Test {
  protected:
    static void load_pair() {
        ASSERT_FALSE(backbone().empty());
        ASSERT_FALSE(mmproj().empty());
        ASSERT_EQ(jllama_tts_load(backbone().c_str(), mmproj().c_str(), 0, 2, &tts()), JLLAMA_STATUS_OK)
            << jllama_last_error();
    }
    static void TearDownTestSuite() {
        jllama_tts_free(tts());
        tts() = nullptr;
        std::remove(backbone().c_str());
        std::remove(mmproj().c_str());
    }
    static std::string &backbone() { return backbone_; }
    static std::string &mmproj() { return mmproj_; }
    static jllama_tts_model *&tts() { return tts_; }

  private:
    static inline std::string backbone_;
    static inline std::string mmproj_;
    static inline jllama_tts_model *tts_ = nullptr;
};

} // namespace jllama_test
