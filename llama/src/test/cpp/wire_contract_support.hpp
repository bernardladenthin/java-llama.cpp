// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// The comparison the wire contract tests (test_model_flags.cpp, test_wire_contracts.cpp) make between a
// generated list of Java wire names and the receiver that reads them: which names the receiver does not know,
// and the failure message's list of them.

#pragma once

#include <set>
#include <string>
#include <vector>

namespace jllama_test {

// The names names[i] (i < count), in their order, whose contract is `exempt` exactly when want_exempt is set and
// that the oracle does not hold. A name whose contract is another one counts as not exempt.
inline std::vector<std::string> names_outside(const char *const *names, const char *const *contracts, int count,
                                              const char *exempt, const std::set<std::string> &oracle,
                                              bool want_exempt) {
    std::vector<std::string> outside;
    for (int i = 0; i < count; ++i) {
        if ((std::string(contracts[i]) == exempt) != want_exempt) {
            continue;
        }
        const std::string name = names[i];
        if (oracle.count(name) == 0) {
            outside.push_back(name);
        }
    }
    return outside;
}

// The names of `names`, in their order, that the oracle does not hold.
inline std::vector<std::string> names_outside(const std::set<std::string> &names, const std::set<std::string> &oracle) {
    std::vector<std::string> outside;
    for (const auto &name : names) {
        if (oracle.count(name) == 0) {
            outside.push_back(name);
        }
    }
    return outside;
}

// Every entry of `v` on a line of its own, indented by two spaces, as the failure messages list them.
inline std::string bullet_list(const std::vector<std::string> &v) {
    std::string list;
    for (const auto &entry : v) {
        list += "\n  " + entry;
    }
    return list;
}

} // namespace jllama_test
