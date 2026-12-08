// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#ifndef JLLAMA_ARGV_OPTIONS_HPP
#define JLLAMA_ARGV_OPTIONS_HPP

#include "arg.h"

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

// The argv as llama.cpp's server parse reads it, for the places that look at it before the parse: the engine's
// load and server start take --vocab-only, --log-file and the --rpc servers out, and read --log-disable and the
// file options' files. Each of them read the argv by name once, so a value of another option that reads like
// the option ("--alias --rpc") was taken for it.

namespace jllama {

// What the parse does to a long option: "--log_file" is "--log-file".
[[nodiscard]] inline std::string long_option_name(const std::string &arg) {
    std::string name = arg;
    if (name.rfind("--", 0) == 0) {
        std::replace(name.begin(), name.end(), '_', '-');
    }
    return name;
}

// How many values each option of the server's parse takes, by every name it has: the parse's own option table
// (common_params_parser_init), so the argv is walked as common_params_parse walks it -- an option without a value
// or with a boolean takes none, one with two handlers' values two, every other one.
[[nodiscard]] inline const std::map<std::string, int> &server_option_values() {
    static const std::map<std::string, int> table = [] {
        std::map<std::string, int> values;
        common_params params;
        const common_params_context ctx = common_params_parser_init(params, LLAMA_EXAMPLE_SERVER);
        for (const common_arg &opt : ctx.options) {
            const int n = (opt.handler_void != nullptr || opt.handler_bool != nullptr) ? 0
                          : opt.handler_str_str != nullptr                             ? 2
                                                                                       : 1;
            for (const char *name : opt.args) {
                values[name] = n;
            }
            for (const char *name : opt.args_neg) {
                values[name] = n;
            }
        }
        return values;
    }();
    return table;
}

// The positions of the argv's option names (index 0 is the program name), as the parse reads them: the tokens
// after an option that takes values are its values, whatever they read like. A token the table does not know
// counts as a name, which the parse refuses (or, for --vocab-only, the engine takes out before it).
[[nodiscard]] inline std::vector<size_t> option_positions(const std::vector<std::string> &argv) {
    const std::map<std::string, int> &table = server_option_values();
    std::vector<size_t> positions;
    for (size_t i = 1; i < argv.size(); i++) {
        positions.push_back(i);
        const auto it = table.find(long_option_name(argv[i]));
        if (it != table.end()) {
            i += static_cast<size_t>(it->second);
        }
    }
    return positions;
}

// The options of the parse that print something and call exit(0) (common/arg.cpp): the requests of the command-line
// tools. In a library they ended the host -- a JVM -- with status 0, so the engine refuses them before any parse.
// Returns the first such option of the argv as written, empty for none.
[[nodiscard]] inline std::string process_ending_option(const std::vector<std::string> &argv) {
    static const char *const names[] = {"-h",  "--help",       "--usage",          "--version", "--list-devices",
                                        "-cl", "--cache-list", "--completion-bash"};
    for (const size_t i : option_positions(argv)) {
        const std::string name = long_option_name(argv[i]);
        for (const char *ending : names) {
            if (name == ending) {
                return argv[i];
            }
        }
    }
    return {};
}

// The first argument (after the program name) with which a host says that the server runs as llama-server's command
// line -- NativeServer.main does, the process is the server's (jllama_server_start only): its requests print their
// answer and end the process with status 0, as llama-server's do. take_command_line_marker() takes it out of the
// argv before anything reads it and answers whether it was there.
inline constexpr const char *COMMAND_LINE_MARKER = "--jllama-command-line";

[[nodiscard]] inline bool take_command_line_marker(std::vector<std::string> &argv) {
    if (argv.size() < 2 || argv[1] != COMMAND_LINE_MARKER) {
        return false;
    }
    argv.erase(argv.begin() + 1);
    return true;
}

// The refusal of such an option, empty when the argv has none.
[[nodiscard]] inline std::string process_ending_option_refusal(const std::vector<std::string> &argv) {
    const std::string option = process_ending_option(argv);
    if (option.empty()) {
        return {};
    }
    return option + " prints and ends the process in llama.cpp's command-line tools, which a library does not do";
}

} // namespace jllama

#endif // JLLAMA_ARGV_OPTIONS_HPP
