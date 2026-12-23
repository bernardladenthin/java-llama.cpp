// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Upstream's own chat templates, read from the fetched llama.cpp tree (JLLAMA_LLAMA_CPP_SOURCE_DIR, a compile
// definition of the test build). Shared by the parser tests (test_utils.cpp) and the tests over a model
// (test_c_api.cpp).

#pragma once

#include <fstream>
#include <sstream>
#include <string>

namespace jllama_test {

// The text of models/templates/<file>, empty when the file is not there (the callers assert it by name).
inline std::string upstream_template(const std::string &file) {
    std::ifstream in(std::string(JLLAMA_LLAMA_CPP_SOURCE_DIR) + "/models/templates/" + file, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

} // namespace jllama_test
