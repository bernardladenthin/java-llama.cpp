// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// The directory the C++ tests write their files to.
//
// The tests hand their paths to llama.cpp and the C API as narrow strings, which both read as UTF-8 on
// every platform, and they build those strings with std::filesystem::path::string(), which is the active
// code page on Windows. Below a %TEMP% outside ASCII (a user name with an umlaut) every such path named
// another file, and the tests failed by the hundred (TODO WN6). On Windows, a temporary directory that is
// not ASCII is therefore replaced by one below the working directory -- the build directory under ctest --
// as long as that one is ASCII; a test of non-ASCII paths adds its non-ASCII parts with u8path itself.
// Elsewhere a narrow string is UTF-8 already, and the temporary directory is used as it is.

#pragma once

#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

namespace jllama_test {

// Whether every character of a path is ASCII (its native string: wide on Windows, bytes elsewhere).
inline bool path_is_ascii(const std::filesystem::path &path) {
    using unit = std::make_unsigned_t<std::filesystem::path::value_type>;
    for (const auto c : path.native()) {
        if (static_cast<unit>(c) >= 0x80) {
            return false;
        }
    }
    return true;
}

// The directory a test writes its files to: the temporary directory, on Windows one whose narrow string is
// its UTF-8 (see above). Use it instead of std::filesystem::temp_directory_path().
inline const std::filesystem::path &test_temp_directory() {
    static const std::filesystem::path dir = [] {
        const std::filesystem::path temp = std::filesystem::temp_directory_path();
#ifdef _WIN32
        if (!path_is_ascii(temp)) {
            std::error_code ec;
            const std::filesystem::path local = std::filesystem::current_path(ec) / "jllama-test-tmp";
            if (!ec && path_is_ascii(local)) {
                std::filesystem::create_directories(local, ec);
                if (!ec) {
                    return local;
                }
            }
        }
#endif
        return temp;
    }();
    return dir;
}

// A path as UTF-8, the narrow string the C API reads on every platform (path::u8string() is a std::u8string from
// C++20 on, hence the copy).
inline std::string utf8_string(const std::filesystem::path &path) {
    const auto u8 = path.u8string();
    return std::string(u8.begin(), u8.end());
}

// The names of the entries of a directory, as UTF-8 and in the order the directory lists them; none when the
// directory cannot be read.
inline std::vector<std::string> utf8_file_names(const std::filesystem::path &dir) {
    std::vector<std::string> names;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
        names.push_back(utf8_string(entry.path().filename()));
    }
    return names;
}

// A path below test_temp_directory() that no other test or run takes: <name>-<a random number><suffix>.
inline std::filesystem::path unique_temp_path(const std::string &name, const std::string &suffix = std::string()) {
    return test_temp_directory() / (name + "-" + std::to_string(std::random_device{}()) + suffix);
}

} // namespace jllama_test
