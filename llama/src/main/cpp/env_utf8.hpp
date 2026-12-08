// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

#ifndef JLLAMA_ENV_UTF8_HPP
#define JLLAMA_ENV_UTF8_HPP

#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

#if defined(_WIN32)
#include <filesystem>
#endif

namespace jllama {

// The value of an environment variable as UTF-8, as llama.cpp's parse reads it (patches/0030): on Windows
// std::getenv() answers in the active code page, so a value outside it -- a file name, a host name -- was read
// as another value than the parse's.
[[nodiscard]] inline std::optional<std::string> env_utf8(const char *name) {
#if defined(_WIN32)
    const std::wstring wide_name(name, name + std::strlen(name)); // the variables are ASCII
    const wchar_t *wide = _wgetenv(wide_name.c_str());
    if (wide == nullptr) {
        return std::nullopt;
    }
    const auto u8 = std::filesystem::path(wide).u8string();
    return std::string(u8.begin(), u8.end());
#else
    const char *value = std::getenv(name);
    if (value == nullptr) {
        return std::nullopt;
    }
    return std::string(value);
#endif
}

} // namespace jllama

#endif // JLLAMA_ENV_UTF8_HPP
