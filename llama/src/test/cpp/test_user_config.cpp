// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Keeps the C++ tests off the developer's own llama.cpp configuration.
//
// Every argv parse applies the user's config.ini ($XDG_CONFIG_HOME/llama, else ~/.config/llama, and the legacy
// llama.cpp directory; %APPDATA% on Windows) before the argv, so a key there -- an alias, a ctx-size -- changed what
// every test loads, and the embedded server keeps files in the user's directories (ui.json, the service's files in
// $LLAMA_HOME). The environment below points the three variables at a directory nobody creates before the first test
// of the process, for a run through ctest and one of the binary alone, and the processes a test starts inherit it. A
// test that needs such a directory sets its own. The system's file (/etc/llama, %PROGRAMDATA%) stays.

#include "common.h"
#include "test_temp_dir.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

std::filesystem::path no_user_config() { return jllama_test::test_temp_directory() / "jllama-no-user-config"; }

class NoUserConfig : public ::testing::Environment {
  public:
    void SetUp() override {
        const std::string dir = no_user_config().string();
        for (const char *name : {"XDG_CONFIG_HOME", "APPDATA", "LLAMA_HOME"}) {
#ifdef _WIN32
            ASSERT_EQ(_putenv_s(name, dir.c_str()), 0) << name;
#else
            ASSERT_EQ(setenv(name, dir.c_str(), 1), 0) << name;
#endif
        }
    }
};

// googletest takes the object over; its main (gtest_main) knows of no test's file, so a static object registers it
const ::testing::Environment *const g_no_user_config = ::testing::AddGlobalTestEnvironment(new NoUserConfig);

} // namespace

TEST(UserConfig, TheTestsReadNoConfigFileOfTheUser) {
    ASSERT_NE(g_no_user_config, nullptr);
    for (const std::filesystem::path &dir :
         {fs_get_config_directory(), fs_get_legacy_config_directory(), fs_get_data_directory()}) {
        EXPECT_EQ(dir.string().rfind(no_user_config().string(), 0), 0u) << dir;
        EXPECT_FALSE(std::filesystem::exists(dir)) << dir << " -- a test wrote into it";
    }
}
