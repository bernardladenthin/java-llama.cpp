// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// The reason llama.cpp's loader logs for a failed load, kept for the engine's own error.
//
// llama_model_load() catches the loader's exception and only logs its message ("llama_model_load: error
// loading model: <reason>"), so an engine could only say that the file did not load. Inside a scope the
// llama logger jllama installs (jllama_engine.cpp) keeps the last such reason logged on this thread, and
// suffix() hands it to the engine's message. Every engine that loads a model uses it: the model load,
// text to speech, the trainer and the importance matrix (TODO DL2: the last three named only the file).
#ifndef JLLAMA_LOAD_ERROR_SCOPE_HPP
#define JLLAMA_LOAD_ERROR_SCOPE_HPP

#include <cstddef>
#include <string>

namespace jllama::engine {

// What a scope keeps: the text after `marker` of the last ERROR line on this thread that holds it.
struct kept_log_error {
    const char *marker;
    std::string text;
};

// Keeps the reason of a failed load (or, with a marker of its own, another failure llama.cpp logs the same
// way: a quantization) on this thread for the scope of the call. A scope opened inside another on the same
// thread (a load from a load-progress callback) keeps its own reason and gives the outer scope back its own
// when it ends.
class load_error_scope {
  public:
    // nullptr: a model load ("error loading model: ", and a context llama.cpp refuses)
    explicit load_error_scope(const char *marker = nullptr);
    ~load_error_scope();
    load_error_scope(const load_error_scope &) = delete;
    load_error_scope &operator=(const load_error_scope &) = delete;
    // ": <reason>" to append to the engine's own message, or nothing when the loader logged none
    std::string suffix() const { return kept_.text.empty() ? std::string() : ": " + kept_.text; }

  private:
    kept_log_error *previous_;
    kept_log_error kept_;
};

// Installs the callback that keeps the reasons as llama's logger, forwarding to the logger that was set
// (llama's own stderr logger in a process that never loaded a model through the engine, or a host's); a
// no-op once it is installed. An engine that loads a model without the engine's load calls it first.
void keep_llama_log_errors();

// How many logger targets keep_llama_log_errors() has made in this process (a test hook): one per distinct
// logger it wrapped, never one per call.
std::size_t llama_log_target_count_for_testing();

} // namespace jllama::engine

#endif // JLLAMA_LOAD_ERROR_SCOPE_HPP
