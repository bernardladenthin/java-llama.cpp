// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Runnable guard for patches/0014-common-log-callback-sink.patch: the common_log_set_callback()
// sink that lets LlamaModel.setLogger receive the server's SRV_*/SLT_* lines (which never pass
// through llama_log_set). Drives a private common_log instance, never common_log_main(), so the
// process-wide logger the other tests print through is untouched. A llama.cpp bump that drops the
// patch fails this file at compile time on every platform instead of silently muting Java logging.

#include <gtest/gtest.h>

#include "log.h"
#include "test_temp_dir.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using entries = std::vector<std::pair<ggml_log_level, std::string>>;

// The sink is a plain function pointer, so the capture goes through user_data. The worker thread
// writes and the test thread reads only after common_log_flush()/common_log_free() joined it, but
// the mutex keeps the recorder honest if a future test reads while the worker is live.
struct recorder {
    std::mutex mtx;
    entries got;
};

void record(ggml_log_level level, const char *text, void *user_data) {
    auto *rec = static_cast<recorder *>(user_data);
    std::lock_guard<std::mutex> lk(rec->mtx);
    rec->got.emplace_back(level, text);
}

entries snapshot(recorder &rec) {
    std::lock_guard<std::mutex> lk(rec.mtx);
    return rec.got;
}

std::string read_file(const std::string &path) {
    std::ifstream in(std::filesystem::u8path(path));
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string temp_log_path(const char *tag) {
    // below the tests' directory, not googletest's TempDir(): that is %TEMP% in the code page on Windows, and
    // common_log opens the file through ggml_fopen, which reads the name as UTF-8 (TODO WN6)
    return (jllama_test::test_temp_directory() / (std::string("jllama-common-log-") + tag + ".log")).string();
}

// Logs `lines` lines "line <n>" from another thread while this one calls swap(0), swap(1), ... until that thread is
// done; the number of swaps.
template <class Swap> int swap_while_logging(common_log *log, int lines, Swap swap) {
    std::atomic<bool> logging{true};
    std::thread logger([&] {
        for (int i = 0; i < lines; ++i) {
            common_log_add(log, GGML_LOG_LEVEL_INFO, "line %d\n", i);
        }
        logging = false;
    });
    int swaps = 0;
    while (logging) {
        swap(swaps++);
    }
    logger.join();
    return swaps;
}

// Every line "line <n>" of swap_while_logging() reached exactly one of the recorders, and each recorder saw its
// lines in the order they were logged; an entry equal to `skip` is no such line. `context` follows the count of
// lost lines in its failure message.
void expect_every_line_once_in_order(const std::vector<recorder *> &recorders, int lines, const std::string &skip,
                                     const std::string &context) {
    std::vector<int> seen(static_cast<size_t>(lines), 0);
    for (recorder *rec : recorders) {
        int previous = -1;
        for (const auto &entry : snapshot(*rec)) {
            if (!skip.empty() && entry.second == skip) {
                continue;
            }
            const int n = std::stoi(entry.second.substr(5));
            ASSERT_GT(n, previous);
            previous = n;
            ++seen[static_cast<size_t>(n)];
        }
    }
    EXPECT_EQ(std::count(seen.begin(), seen.end(), 0), 0) << context;
    EXPECT_EQ(std::count_if(seen.begin(), seen.end(), [](int count) { return count > 1; }), 0);
}

} // namespace

TEST(CommonLogCallback, CallbackReceivesFormattedMessageAndLevel) {
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_callback(log, record, &rec);

    common_log_add(log, GGML_LOG_LEVEL_INFO, "hello %d\n", 42);
    common_log_add(log, GGML_LOG_LEVEL_ERROR, "boom\n");
    common_log_flush(log);

    const entries got = snapshot(rec);
    ASSERT_EQ(got.size(), 2u);
    EXPECT_EQ(got[0].first, GGML_LOG_LEVEL_INFO);
    EXPECT_EQ(got[0].second, "hello 42\n");
    EXPECT_EQ(got[1].first, GGML_LOG_LEVEL_ERROR);
    EXPECT_EQ(got[1].second, "boom\n");

    common_log_free(log);
}

TEST(CommonLogCallback, TextCarriesNoPrefixOrTimestampEvenWhenEnabled) {
    // every model load turns both on (as common_init() does); the sink must still get the bare message,
    // because the Java side formats (or JSON-wraps) it itself.
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_prefix(log, true);
    common_log_set_timestamps(log, true);
    common_log_set_callback(log, record, &rec);

    common_log_add(log, GGML_LOG_LEVEL_WARN, "plain\n");
    common_log_flush(log);

    const entries got = snapshot(rec);
    ASSERT_EQ(got.size(), 1u);
    EXPECT_EQ(got[0].second, "plain\n");

    common_log_free(log);
}

TEST(CommonLogCallback, ClearingTheCallbackStopsDelivery) {
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_callback(log, record, &rec);
    common_log_add(log, GGML_LOG_LEVEL_INFO, "seen\n");

    common_log_set_callback(log, nullptr, nullptr);
    common_log_add(log, GGML_LOG_LEVEL_INFO, "unseen\n");
    common_log_flush(log);

    const entries got = snapshot(rec);
    ASSERT_EQ(got.size(), 1u);
    EXPECT_EQ(got[0].second, "seen\n");

    common_log_free(log);
}

TEST(CommonLogCallback, EntriesQueuedBeforeASwapReachThePreviousSink) {
    // This is what makes LlamaModel.setLogger(format, null) a synchronous drain: pause() flushes
    // through the old sink before the new one is installed.
    recorder first;
    recorder second;
    common_log *log = common_log_init();
    common_log_set_callback(log, record, &first);
    common_log_add(log, GGML_LOG_LEVEL_INFO, "before\n");

    common_log_set_callback(log, record, &second);
    common_log_add(log, GGML_LOG_LEVEL_INFO, "after\n");
    common_log_flush(log);

    const entries got_first = snapshot(first);
    const entries got_second = snapshot(second);
    ASSERT_EQ(got_first.size(), 1u);
    EXPECT_EQ(got_first[0].second, "before\n");
    ASSERT_EQ(got_second.size(), 1u);
    EXPECT_EQ(got_second[0].second, "after\n");

    common_log_free(log);
}

TEST(CommonLogCallback, FileOutputIsKeptWhileTheCallbackIsSet) {
    // The sink replaces the console only; --log-file keeps working alongside a Java logger.
    const std::string path = temp_log_path("file-kept");
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_file(log, path.c_str());
    common_log_set_callback(log, record, &rec);

    common_log_add(log, GGML_LOG_LEVEL_INFO, "to both\n");
    common_log_free(log); // joins the worker and closes the file

    const entries got = snapshot(rec);
    ASSERT_EQ(got.size(), 1u);
    EXPECT_EQ(got[0].second, "to both\n");
    EXPECT_NE(read_file(path).find("to both"), std::string::npos);
    std::remove(path.c_str());
}

TEST(CommonLogCallback, LevelsPassThroughUnchanged) {
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_callback(log, record, &rec);

    common_log_add(log, GGML_LOG_LEVEL_DEBUG, "d\n");
    common_log_add(log, GGML_LOG_LEVEL_NONE, "o\n");
    common_log_add(log, GGML_LOG_LEVEL_CONT, "c\n");
    common_log_flush(log);

    const entries got = snapshot(rec);
    ASSERT_EQ(got.size(), 3u);
    EXPECT_EQ(got[0].first, GGML_LOG_LEVEL_DEBUG);
    EXPECT_EQ(got[1].first, GGML_LOG_LEVEL_NONE);
    EXPECT_EQ(got[2].first, GGML_LOG_LEVEL_CONT);

    common_log_free(log);
}

TEST(CommonLogCallback, SinkTakesPrecedenceOverTheStdoSwitch) {
    // b11612 (#30023) added common_log_set_stdo(), a console on/off switch that print_entry()
    // consults instead of printing unconditionally. The sink replaces the console, so it is not
    // gated on that switch: entries still reach the callback with stdout/stderr output turned off.
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_stdo(log, false);
    common_log_set_callback(log, record, &rec);

    common_log_add(log, GGML_LOG_LEVEL_WARN, "still delivered\n");
    common_log_flush(log);

    const entries got = snapshot(rec);
    ASSERT_EQ(got.size(), 1u);
    EXPECT_EQ(got[0].first, GGML_LOG_LEVEL_WARN);
    EXPECT_EQ(got[0].second, "still delivered\n");

    common_log_free(log);
}

TEST(CommonLogCallback, ASwapWhileAnotherThreadLogsLosesNoLine) {
    // TODO Lg2: set_callback() paused the worker, and add() discards an entry while the worker is
    // paused, so every swap dropped the lines another thread logged meanwhile (1557 of 10166 delivered
    // under a tight swap loop). A swap now waits for the worker to pass a mark in the queue instead.
    recorder first;
    recorder second;
    common_log *log = common_log_init();
    common_log_set_stdo(log, false);
    common_log_set_callback(log, record, &first);

    constexpr int LINES = 20000;
    const int swaps = swap_while_logging(
        log, LINES, [&](int swap) { common_log_set_callback(log, record, (swap % 2 == 0) ? &second : &first); });
    common_log_flush(log);

    // every line reached exactly one sink, and each sink saw its lines in the order they were logged
    ASSERT_NO_FATAL_FAILURE(expect_every_line_once_in_order(
        {&first, &second}, LINES, "", "of " + std::to_string(LINES) + " lines, " + std::to_string(swaps) + " swaps"));
    EXPECT_GT(swaps, 1);

    common_log_free(log);
}

TEST(CommonLogCallback, ALineLoggedBeforeASwapReturnsReachesTheOldSinkAndNoneAfterIt) {
    // The swap is synchronous: when common_log_set_callback() returns, every line queued before the
    // call has reached the previous sink, and that sink is called no more -- so a host may free what
    // the old user data points to once the call returned.
    recorder first;
    recorder second;
    common_log *log = common_log_init();
    common_log_set_callback(log, record, &first);
    for (int round = 0; round < 200; ++round) {
        recorder &from = round % 2 == 0 ? first : second;
        recorder &to = round % 2 == 0 ? second : first;
        const size_t before = snapshot(from).size();
        common_log_add(log, GGML_LOG_LEVEL_INFO, "queued %d\n", round);
        common_log_set_callback(log, record, &to);
        const entries got = snapshot(from);
        ASSERT_EQ(got.size(), before + 1) << "round " << round;
        EXPECT_EQ(got.back().second, "queued " + std::to_string(round) + "\n");
        common_log_add(log, GGML_LOG_LEVEL_INFO, "later %d\n", round);
        common_log_flush(log);
        EXPECT_EQ(snapshot(from).size(), before + 1) << "round " << round;
    }
    common_log_free(log);
}

TEST(CommonLogCallback, ALogFileOpenedOrClosedWhileAnotherThreadLogsLosesNoLine) {
    // A load with --log-file opens the file and its free closes it, each through common_log_set_file(),
    // which paused the worker as the sink swap did (TODO Lg2): a line another thread logged meanwhile was
    // lost for the sink and the file alike. The file changes through the same mark in the queue now
    // (patches/0081), in the worker, so every line before it goes to the old file and every later one to
    // the new file.
    const std::string path = temp_log_path("file-swap");
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_stdo(log, false);
    common_log_set_callback(log, record, &rec);

    constexpr int LINES = 20000;
    const int changes = swap_while_logging(
        log, LINES, [&](int change) { common_log_set_file(log, (change % 2 == 0) ? path.c_str() : nullptr); });
    common_log_set_file(log, path.c_str());
    common_log_add(log, GGML_LOG_LEVEL_INFO, "last\n");
    common_log_free(log); // joins the worker and closes the file

    ASSERT_NO_FATAL_FAILURE(expect_every_line_once_in_order(
        {&rec}, LINES, "last\n", "of " + std::to_string(LINES) + " lines, " + std::to_string(changes) + " changes"));
    EXPECT_GT(changes, 1);
    // the file opened last holds what was logged after it, and nothing else
    EXPECT_EQ(read_file(path), "last\n");
    std::remove(path.c_str());
}

// patches/0100: the worker calls the host's hook on its own thread right before it ends -- after the last
// entry it delivered, and before the pause that ends it returns -- so the JNI sink can detach the thread from
// the JVM in ordinary code; a thread-local destructor runs under the loader lock on Windows (TODO WN7). A
// flush pauses and resumes the worker, so it ends one worker; a removed hook is called no more.
TEST(CommonLogCallback, TheWorkerExitHookRunsOnTheWorkerAfterItsLastEntryAndBeforeThePauseReturns) {
    struct event_record {
        std::mutex mtx;
        std::vector<std::pair<std::string, std::thread::id>> events;
        void add(std::string what) {
            std::lock_guard<std::mutex> lk(mtx);
            events.emplace_back(std::move(what), std::this_thread::get_id());
        }
        std::vector<std::pair<std::string, std::thread::id>> get() {
            std::lock_guard<std::mutex> lk(mtx);
            return events;
        }
    } rec;
    common_log *log = common_log_init();
    common_log_set_callback(
        log, [](ggml_log_level, const char *text, void *ud) { static_cast<event_record *>(ud)->add(text); }, &rec);
    common_log_set_worker_exit(log, [](void *ud) { static_cast<event_record *>(ud)->add("exit"); }, &rec);

    common_log_add(log, GGML_LOG_LEVEL_INFO, "first\n");
    common_log_flush(log);
    std::vector<std::pair<std::string, std::thread::id>> got = rec.get();
    ASSERT_EQ(got.size(), 2u);
    EXPECT_EQ(got[0].first, "first\n");
    EXPECT_EQ(got[1].first, "exit");
    EXPECT_EQ(got[1].second, got[0].second) << "the hook ran on another thread than the worker";
    EXPECT_NE(got[1].second, std::this_thread::get_id());

    common_log_add(log, GGML_LOG_LEVEL_INFO, "second\n");
    common_log_pause(log);
    got = rec.get();
    ASSERT_EQ(got.size(), 4u);
    EXPECT_EQ(got[2].first, "second\n");
    EXPECT_EQ(got[3].first, "exit");
    EXPECT_EQ(got[3].second, got[2].second);

    common_log_set_worker_exit(log, nullptr, nullptr);
    common_log_resume(log);
    common_log_add(log, GGML_LOG_LEVEL_INFO, "third\n");
    common_log_pause(log);
    got = rec.get();
    ASSERT_EQ(got.size(), 5u);
    EXPECT_EQ(got[4].first, "third\n");
    common_log_set_callback(log, nullptr, nullptr);
    common_log_free(log);
}

TEST(CommonLogErrorObserver, SeesTheErrorsOfTheThreadThatLogsThem) {
    // llama/patches/0119: common_log_add() hands every ERROR line to the observer on the thread that logs it, also
    // while the log is paused, and every line to the log as before.
    static thread_local entries *t_seen = nullptr;
    common_log_set_error_observer([](const char *text) {
        if (t_seen != nullptr) {
            t_seen->emplace_back(GGML_LOG_LEVEL_ERROR, text);
        }
    });
    entries seen;
    t_seen = &seen;
    recorder rec;
    common_log *log = common_log_init();
    common_log_set_callback(log, record, &rec);
    common_log_add(log, GGML_LOG_LEVEL_ERROR, "reason %d of %s\n", 1, "this thread");
    common_log_add(log, GGML_LOG_LEVEL_WARN, "a warning\n");
    std::thread other([log] { common_log_add(log, GGML_LOG_LEVEL_ERROR, "another thread\n"); });
    other.join();
    common_log_flush(log);
    common_log_pause(log);
    common_log_add(log, GGML_LOG_LEVEL_ERROR, "paused\n");
    common_log_set_error_observer(nullptr);
    common_log_add(log, GGML_LOG_LEVEL_ERROR, "removed\n");
    t_seen = nullptr;
    EXPECT_EQ(seen, (entries{{GGML_LOG_LEVEL_ERROR, "reason 1 of this thread\n"}, {GGML_LOG_LEVEL_ERROR, "paused\n"}}));
    EXPECT_EQ(snapshot(rec), (entries{{GGML_LOG_LEVEL_ERROR, "reason 1 of this thread\n"},
                                      {GGML_LOG_LEVEL_WARN, "a warning\n"},
                                      {GGML_LOG_LEVEL_ERROR, "another thread\n"}}));
    common_log_set_callback(log, nullptr, nullptr);
    common_log_free(log);
}
