// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Helpers the tests of the C API share: the string holder, a scope guard, a shared-model suite, the log capture, the
// argv of a load, whole files, environment variables and a polling wait. Nothing here depends on a JSON library, so a
// file whose `json` is the server's (test_engine_tuning.cpp) includes it as well as one whose `json` is nlohmann's.

#pragma once

#include "jllama_api.h"
#include "test_temp_dir.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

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

} // namespace jllama_test
