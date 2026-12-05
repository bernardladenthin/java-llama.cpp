// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT
//
// Contract test: every CLI flag the Java layer can emit must be one the llama.cpp server arg
// parser actually registers.
//
// WHY THIS IS NOT REDUNDANT WITH THE JAVA TESTS
// ---------------------------------------------
// `LlamaModel.loadModel(parameters.toArray())` hands the ModelParameters map to
// `common_params_parse(..., LLAMA_EXAMPLE_SERVER)` as argv. An option that parser does not
// know is a hard error, not a warning: `arg.cpp` throws, `common_params_parse` returns false,
// and `load_model_impl` throws `LlamaException("Failed to parse model parameters")`. So a flag
// upstream removed does not degrade the call -- it makes the model unloadable.
//
// The Java tests cannot see this. `ModelFlagTest` and `ModelParametersExtendedTest` assert the
// *string mapping* (`assertThat(p.parameters, hasKey("--mlock"))`), never that llama.cpp still
// accepts the string, so they pass forever while the flag is dead. That is how `--mlock` and
// `--no-mmap` survived their removal at b10878, and `--dump-kv-cache` / `--hf-repo-v` /
// `--hf-file-v` survived theirs for far longer.
//
// WHY A GREP OVER common/arg.cpp IS NOT A SUBSTITUTE
// ---------------------------------------------------
// `--grp-attn-n` and `--grp-attn-w` are *present* in `arg.cpp` at every tag this project has
// pinned, so any textual sweep reports them alive. They carry
// `.set_examples({LLAMA_EXAMPLE_COMPLETION, ...})`, and `common_params_parser_init`'s `add_opt`
// filters by example at registration time -- so they are never registered for
// `LLAMA_EXAMPLE_SERVER` and the server parser rejects them exactly like a deleted flag. Only
// the real option table knows this, which is why the oracle here is
// `common_params_parser_init(params, LLAMA_EXAMPLE_SERVER).options` rather than a file scan.
//
// The Java-side list is generated at configure time from the two registry enums, ModelFlag.java
// and ModelOption.java (cmake/extract-java-wire-names.cmake), so the two halves cannot drift:
// adding a builder method with a bad flag string reds this test without anyone remembering to
// update it. Each name carries the contract its own constant declares, so the exemption below is
// read from the registry rather than repeated here -- a list inside a test is exactly the thing
// that goes stale.
//
// Hermetic: no model, no JVM, no network. `common_params_parser_init` only fills a struct.

#include "arg.h"
#include "common.h"

#include "jllama_java_cli_flags.h"
#include "jllama_java_enum_values.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace {

// A name the Java layer emits on purpose that llama.cpp is NOT expected to know declares itself
// as PROJECT_PSEUDO on its own enum constant. Today that is `--vocab-only`: `jllama.cpp`'s
// `loadModel` calls `strip_flag_from_argv(argv, argc, "--vocab-only", &vocab_only)` and removes it
// *before* `common_params_parse` ever sees the argv, using it to select the vocab-only path that
// owns its model directly and never starts a server_context. Marking a constant PROJECT_PSEUDO is
// a deliberate statement that some project code removes it from argv -- never a way to silence
// this test for a name that is simply dead.
bool is_project_pseudo(int index) { return std::string(JLLAMA_JAVA_CLI_CONTRACTS[index]) == "PROJECT_PSEUDO"; }

// Every option string the server example registers, positive and negated forms alike.
std::set<std::string> server_registered_flags() {
    common_params params;
    common_params_context ctx = common_params_parser_init(params, LLAMA_EXAMPLE_SERVER);

    std::set<std::string> registered;
    for (const auto &opt : ctx.options) {
        for (const auto &arg : opt.get_args()) {
            registered.insert(arg);
        }
    }
    return registered;
}

} // namespace

// The extractor must never hand us an empty or obviously truncated list: a vacuous pass is the
// failure mode this whole file exists to prevent. cmake/extract-java-wire-names.cmake enforces a
// floor of its own at configure time; this repeats it at the consuming end so a hand-edited or
// stale generated header cannot slip through either.
TEST(JavaCliFlagContract, GeneratedFlagListIsPopulated) {
    ASSERT_GT(JLLAMA_JAVA_CLI_COUNT, 50)
        << "the generated Java CLI flag list is empty or truncated -- the extractor is broken";
    ASSERT_EQ(JLLAMA_JAVA_CLI_COUNT,
              static_cast<int>(sizeof(JLLAMA_JAVA_CLI_NAMES) / sizeof(JLLAMA_JAVA_CLI_NAMES[0])));
}

// Sanity-check the oracle itself before trusting its verdict: if `common_params_parser_init`
// ever returned an empty table, every flag would "pass" the exemption path below instead.
TEST(JavaCliFlagContract, ServerOptionTableIsPopulated) {
    const std::set<std::string> registered = server_registered_flags();
    ASSERT_GT(registered.size(), 100u)
        << "common_params_parser_init(LLAMA_EXAMPLE_SERVER) returned an implausibly small option "
           "table -- the oracle is broken, not the Java layer";
    // Spot-check a flag every llama.cpp version this project supports has had.
    EXPECT_EQ(registered.count("--model"), 1u);
}

// THE contract. A failure here means a ModelParameters/ModelFlag member produces an argv that
// makes loadModel() throw -- fix the Java side (repoint, deprecate or remove it), do not add an
// exemption.
TEST(JavaCliFlagContract, EveryJavaEmittedFlagIsAcceptedByTheServerParser) {
    const std::set<std::string> registered = server_registered_flags();

    std::vector<std::string> rejected;
    for (int i = 0; i < JLLAMA_JAVA_CLI_COUNT; ++i) {
        const std::string flag = JLLAMA_JAVA_CLI_NAMES[i];
        if (is_project_pseudo(i)) {
            continue;
        }
        if (registered.count(flag) == 0) {
            rejected.push_back(flag);
        }
    }

    std::string message;
    for (const auto &flag : rejected) {
        message += "\n  " + flag;
    }
    EXPECT_TRUE(rejected.empty())
        << "The Java layer emits " << rejected.size()
        << " flag(s) that llama.cpp's server arg parser does not register. Every caller of the "
           "matching builder method gets 'Failed to parse model parameters' instead of a loaded "
           "model:"
        << message
        << "\nCheck whether upstream removed the option or narrowed its set_examples() away from "
           "LLAMA_EXAMPLE_SERVER, then repoint or retire the Java member.";
}

// The exemption is not allowed to rot either. It cannot go stale by naming something Java no
// longer emits -- it lives on the constant, so it disappears with it -- but it CAN go stale the
// other way: upstream may later register a name we exempted, at which point the exemption is
// hiding a real check rather than describing a real strip. Also assert the set is not empty, so a
// generator that dropped the contract column would not turn every name into a silent exemption.
TEST(JavaCliFlagContract, ProjectPseudoFlagsAreStillUnknownToTheServerParser) {
    const std::set<std::string> registered = server_registered_flags();

    int pseudo_count = 0;
    for (int i = 0; i < JLLAMA_JAVA_CLI_COUNT; ++i) {
        if (!is_project_pseudo(i)) {
            continue;
        }
        ++pseudo_count;
        const std::string flag = JLLAMA_JAVA_CLI_NAMES[i];
        EXPECT_EQ(registered.count(flag), 0u)
            << flag
            << " is declared PROJECT_PSEUDO but llama.cpp's server parser now registers it -- "
               "drop the contract override so the name is checked like every other";
    }
    EXPECT_EQ(pseudo_count, 1) << "expected exactly one PROJECT_PSEUDO name (--vocab-only); a "
                                  "different count means a contract was added, removed, or the "
                                  "generated contract column is missing";
}

// ---------------------------------------------------------------------------
// The values behind the options. The checks above know that llama.cpp registers "--numa"; these
// know that it takes "numactl". CMake extracts every constant of every enum a ModelParameters setter
// takes (cmake/extract-java-wire-names.cmake, jllama_extract_java_enum_values) with the option the
// setter writes, and each pair goes through the real server parser. A value upstream's handler
// refuses makes the model unloadable for whoever picks the constant, so the constant has to go.
// ---------------------------------------------------------------------------

namespace {

bool server_parser_accepts(const std::string &option, const std::string &value, common_params &params) {
    std::vector<std::string> args = {"jllama", option, value};
    std::vector<char *> argv;
    for (auto &arg : args) {
        argv.push_back(arg.data());
    }
    return common_params_parse(static_cast<int>(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER);
}

} // namespace

TEST(JavaCliEnumContract, GeneratedValueListIsPopulated) {
    ASSERT_GT(JLLAMA_JAVA_ENUM_COUNT, 50) << "the generated list of enum values is empty or truncated";
    ASSERT_EQ(JLLAMA_JAVA_ENUM_COUNT,
              static_cast<int>(sizeof(JLLAMA_JAVA_ENUM_VALUES) / sizeof(JLLAMA_JAVA_ENUM_VALUES[0])));
}

TEST(JavaCliEnumContract, TheParserRefusesAValueNoEnumHas) {
    // The oracle has to be able to say no: a parser that accepted anything would pass every
    // constant, valid or not.
    common_params params;
    EXPECT_FALSE(server_parser_accepts("--numa", "jllama-no-such-value", params));
    common_params other;
    EXPECT_FALSE(server_parser_accepts("--spec-type", "jllama-no-such-value", other));
}

TEST(JavaCliEnumContract, EveryEnumConstantIsAValueTheServerParserAccepts) {
    std::string rejected;
    for (int i = 0; i < JLLAMA_JAVA_ENUM_COUNT; ++i) {
        common_params params;
        if (!server_parser_accepts(JLLAMA_JAVA_ENUM_OPTIONS[i], JLLAMA_JAVA_ENUM_VALUES[i], params)) {
            rejected += std::string("\n  ") + JLLAMA_JAVA_ENUM_OPTIONS[i] + " " + JLLAMA_JAVA_ENUM_VALUES[i];
        }
    }
    EXPECT_TRUE(rejected.empty())
        << "llama.cpp's server parser refuses these values of a Java enum; a model configured with "
           "the matching constant does not load ('Failed to parse model parameters'):"
        << rejected << "\nRemove the constant, or repoint it at the value upstream takes now.";
}

TEST(JavaCliEnumContract, EverySamplerConstantNamesASamplerUpstreamKnows) {
    // --samplers does not refuse an unknown name, it drops it (with a warning), so the parse above
    // cannot vouch for Sampler: each constant alone has to come out as exactly one sampler.
    int checked = 0;
    for (int i = 0; i < JLLAMA_JAVA_ENUM_COUNT; ++i) {
        if (std::string(JLLAMA_JAVA_ENUM_OPTIONS[i]) != "--samplers") {
            continue;
        }
        ++checked;
        common_params params;
        ASSERT_TRUE(server_parser_accepts("--samplers", JLLAMA_JAVA_ENUM_VALUES[i], params));
        EXPECT_EQ(params.sampling.samplers.size(), 1u)
            << "Sampler value '" << JLLAMA_JAVA_ENUM_VALUES[i] << "' is not a sampler llama.cpp knows";
    }
    EXPECT_GT(checked, 5);
}

// ---------------------------------------------------------------------------
// --tensor-split and --fit-target take one value per device, up to llama_max_devices() (upstream
// #31435, b12490). Before it the parser refused the last one (`>=`), so a list naming every
// device the build can address failed the load. ModelParameters.setTensorSplit writes the list.
// ---------------------------------------------------------------------------

namespace {

std::string one_value_per_device(size_t count) {
    std::string list;
    for (size_t i = 0; i < count; ++i) {
        list += (i > 0 ? "," : "") + std::to_string(i + 1);
    }
    return list;
}

} // namespace

TEST(DeviceLists, ATensorSplitForEveryDeviceIsAcceptedAndOneMoreIsRefused) {
    const size_t max_devices = llama_max_devices();
    ASSERT_GT(max_devices, 1u);
    common_params params;
    ASSERT_TRUE(server_parser_accepts("--tensor-split", one_value_per_device(max_devices), params));
    for (size_t i = 0; i < max_devices; ++i) {
        EXPECT_EQ(params.tensor_split[i], static_cast<float>(i + 1)) << "device " << i;
    }
    common_params refused;
    EXPECT_FALSE(server_parser_accepts("--tensor-split", one_value_per_device(max_devices + 1), refused));
}

TEST(DeviceLists, AFitTargetForEveryDeviceIsAcceptedAndOneMoreIsRefused) {
    const size_t max_devices = llama_max_devices();
    common_params params;
    ASSERT_TRUE(server_parser_accepts("--fit-target", one_value_per_device(max_devices), params));
    ASSERT_GE(params.fit_params_target.size(), max_devices);
    for (size_t i = 0; i < max_devices; ++i) {
        EXPECT_EQ(params.fit_params_target[i], (i + 1) * 1024 * 1024) << "device " << i;
    }
    common_params refused;
    EXPECT_FALSE(server_parser_accepts("--fit-target", one_value_per_device(max_devices + 1), refused));
}

TEST(ScaledFiles, APathWithAColonIsSplitFromItsScaleAtTheLastColon) {
    // --lora-scaled and --control-vector-scaled read FNAME:SCALE and split it at every colon upstream, so
    // every absolute Windows path -- a colon after its drive letter -- failed the parse ("control-vector-scaled
    // format: FNAME:SCALE"), and ModelParameters refused such a path itself. patches/0045 splits at the last
    // colon; the scale has none. A drive letter here is only text: the parse does not open the files.
    common_params lora;
    ASSERT_TRUE(server_parser_accepts("--lora-scaled", "C:\\models\\a.gguf:0.5,b:c.gguf:2", lora));
    ASSERT_EQ(lora.lora_adapters.size(), 2u);
    EXPECT_EQ(lora.lora_adapters[0].path, "C:\\models\\a.gguf");
    EXPECT_EQ(lora.lora_adapters[0].scale, 0.5f);
    EXPECT_EQ(lora.lora_adapters[1].path, "b:c.gguf");
    EXPECT_EQ(lora.lora_adapters[1].scale, 2.0f);
    common_params cvec;
    ASSERT_TRUE(server_parser_accepts("--control-vector-scaled", "D:\\vectors\\happy.gguf:-0.25", cvec));
    ASSERT_EQ(cvec.control_vectors.size(), 1u);
    EXPECT_EQ(cvec.control_vectors[0].fname, "D:\\vectors\\happy.gguf");
    EXPECT_EQ(cvec.control_vectors[0].strength, -0.25f);
    // without a colon, or without a scale after it, the value is still refused
    common_params no_scale;
    EXPECT_FALSE(server_parser_accepts("--lora-scaled", "a.gguf", no_scale));
    common_params empty_scale;
    EXPECT_FALSE(server_parser_accepts("--control-vector-scaled", "C:\\v.gguf:", empty_scale));
}

TEST(ScaledFiles, AScaleThatIsNoFiniteNumberIsRefused) {
    // std::stof reads "nan" and "inf" as numbers and stops at the first character it cannot read, so a
    // NaN scale reached the adapter (every logit of a NaN-scaled LoRA is NaN) and "0.5x" was 0.5
    for (const char *option : {"--lora-scaled", "--control-vector-scaled"}) {
        for (const char *value : {"a.gguf:nan", "a.gguf:inf", "a.gguf:-inf", "a.gguf:0.5x", "a.gguf:1e99"}) {
            common_params params;
            EXPECT_FALSE(server_parser_accepts(option, value, params)) << option << " " << value;
        }
        common_params ok;
        EXPECT_TRUE(server_parser_accepts(option, "a.gguf:1e-3", ok)) << option;
    }
}

// patches/0064: --dry-sequence-breaker clears llama.cpp's default breakers at its first occurrence, which
// upstream remembers in a static of the handler -- so only the first parse of the process cleared them: a
// second model loaded with breakers of its own kept the defaults in front of them (TODO Jc2).
TEST(DrySequenceBreakers, EveryParseReplacesTheDefaultsWithTheBreakersItNames) {
    const auto breakers = [](const std::vector<std::string> &values) {
        std::vector<std::string> args = {"jllama"};
        for (const auto &value : values) {
            args.push_back("--dry-sequence-breaker");
            args.push_back(value);
        }
        std::vector<char *> argv;
        for (auto &arg : args) {
            argv.push_back(arg.data());
        }
        common_params params;
        EXPECT_TRUE(common_params_parse(static_cast<int>(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER));
        return params.sampling.dry_sequence_breakers;
    };
    const std::vector<std::string> defaults = common_params().sampling.dry_sequence_breakers;
    ASSERT_FALSE(defaults.empty());
    for (int load = 0; load < 3; ++load) {
        SCOPED_TRACE(load);
        EXPECT_EQ(breakers({"x"}), std::vector<std::string>({"x"}));
        EXPECT_EQ(breakers({"a", "b c"}), std::vector<std::string>({"a", "b c"}));
        EXPECT_TRUE(breakers({"a", "none"}).empty());
        EXPECT_EQ(breakers({"none", "z"}), std::vector<std::string>({"z"}));
        // a parse without the option keeps the defaults
        EXPECT_EQ(breakers({}), defaults);
    }
}
