// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Tests for json_helpers.hpp.
//
// Every function in json_helpers.hpp is pure JSON transformation with no JNI
// and no llama state.  Tests for functions that only take nlohmann::json
// arguments need zero setup.  Tests for functions that take
// server_task_result_ptr use lightweight fake result objects defined below;
// they need upstream server headers for the type definitions but never load a model.
//
// Covered functions:
//   get_result_error_message
//   results_to_json
//   rerank_results_to_json
//   parse_encoding_format
//   extract_embedding_prompt
//   is_infill_request
//   parse_slot_prompt_similarity
//   parse_positive_int_config
//   wrap_stream_chunk
//   server_metrics_to_json

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "server-context.h"
#include "server-queue.h"
#include "server-task.h"
#include "server-common.h"
#include "server-chat.h"
#include "utils.hpp"
#include "json_helpers.hpp"

// ============================================================
// Minimal fake result types
// ============================================================

namespace {

// Error result — reuses the real server_task_result_error so that
// to_json() → format_error_response() → {"message": msg, ...} matches the
// exact JSON key that get_result_error_message reads.
static server_task_result_ptr make_error(int id_, const std::string &msg) {
    auto r = std::make_unique<server_task_result_error>();
    r->id = id_;
    r->err_msg = msg;
    r->err_type = ERROR_TYPE_SERVER;
    return r;
}

// Generic success result: to_json() returns {"content": msg}.
struct fake_ok_result : server_task_result {
    std::string msg;
    explicit fake_ok_result(int id_, std::string m) : msg(std::move(m)) { id = id_; }
    json to_json() override { return {{"content", msg}}; }
};

static server_task_result_ptr make_ok(int id_, const std::string &msg = "ok") {
    return std::make_unique<fake_ok_result>(id_, msg);
}

// Embedding result: to_json() returns the shape expected by
// format_embeddings_response_oaicompat.
struct fake_embedding_result : server_task_result {
    std::vector<float> vec;
    int tokens_evaluated;
    explicit fake_embedding_result(int id_, std::vector<float> v, int tok = 4)
        : vec(std::move(v)), tokens_evaluated(tok) {
        id = id_;
    }
    json to_json() override { return {{"embedding", vec}, {"tokens_evaluated", tokens_evaluated}}; }
};

static server_task_result_ptr make_embedding(int id_, std::vector<float> v = {0.1f, 0.2f, 0.3f}) {
    return std::make_unique<fake_embedding_result>(id_, std::move(v));
}

} // namespace

// ============================================================
// get_result_error_message
// ============================================================

TEST(GetResultErrorMessage, ErrorResult_ReturnsMessageString) {
    auto r = make_error(1, "something went wrong");
    EXPECT_EQ(get_result_error_message(r), "something went wrong");
}

TEST(GetResultErrorMessage, DifferentMessage_ReturnsCorrectString) {
    auto r = make_error(2, "out of memory");
    EXPECT_EQ(get_result_error_message(r), "out of memory");
}

// make_error uses the real server_task_result_error; verify is_error() is true.
TEST(GetResultErrorMessage, RealErrorType_IsErrorTrue) {
    auto r = make_error(3, "x");
    EXPECT_TRUE(r->is_error());
}

// Success results must NOT be flagged as errors.
TEST(GetResultErrorMessage, SuccessResult_IsErrorFalse) {
    auto r = make_ok(4);
    EXPECT_FALSE(r->is_error());
}

// ============================================================
// results_to_json
// ============================================================

TEST(ResultsToJson, SingleResult_ReturnsObjectDirectly) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_ok(1, "only"));

    json out = results_to_json(results);

    EXPECT_TRUE(out.is_object());
    EXPECT_EQ(out.value("content", ""), "only");
}

TEST(ResultsToJson, MultipleResults_ReturnsArray) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_ok(1, "a"));
    results.push_back(make_ok(2, "b"));

    json out = results_to_json(results);

    EXPECT_TRUE(out.is_array());
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].value("content", ""), "a");
    EXPECT_EQ(out[1].value("content", ""), "b");
}

TEST(ResultsToJson, EmptyVector_ReturnsEmptyArray) {
    std::vector<server_task_result_ptr> results;
    json out = results_to_json(results);
    EXPECT_TRUE(out.is_array());
    EXPECT_TRUE(out.empty());
}

// results_to_json has no special error-result handling: a single error result
// is returned as an object directly (not wrapped in an array), exactly like a
// success result. This matters because jllama.cpp callers must inspect the
// object for "error" / "message" without expecting an array wrapper.
TEST(ResultsToJson, SingleErrorResult_ReturnsObjectDirectly) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_error(1, "task failed"));

    json out = results_to_json(results);

    EXPECT_TRUE(out.is_object());
    EXPECT_TRUE(out.contains("message"));
    EXPECT_EQ(out.value("message", ""), "task failed");
}

// ============================================================
// rerank_results_to_json
// ============================================================

namespace {
struct fake_rerank_result : server_task_result {
    int index;
    float score;
    fake_rerank_result(int id_, int idx, float sc) : index(idx), score(sc) { id = id_; }
    json to_json() override { return {{"index", index}, {"score", score}}; }
};
static server_task_result_ptr make_rerank(int id_, int idx, float sc) {
    return std::make_unique<fake_rerank_result>(id_, idx, sc);
}
} // namespace

TEST(RerankResultsToJson, TwoResults_CorrectShape) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank(1, 0, 0.9f));
    results.push_back(make_rerank(2, 1, 0.4f));
    std::vector<std::string> docs = {"doc A", "doc B"};

    json out = rerank_results_to_json(results, docs);

    ASSERT_TRUE(out.is_array());
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0].value("document", ""), "doc A");
    EXPECT_EQ(out[0].value("index", -1), 0);
    EXPECT_FLOAT_EQ(out[0].value("score", 0.0f), 0.9f);
    EXPECT_EQ(out[1].value("document", ""), "doc B");
}

namespace {
// The shape upstream's server_task_result_rerank::to_json emits, with the evaluated tokens.
struct fake_rerank_result_with_tokens : server_task_result {
    int index;
    float score;
    int n_tokens;
    fake_rerank_result_with_tokens(int idx, float sc, int n) : index(idx), score(sc), n_tokens(n) {}
    json to_json() override { return {{"index", index}, {"score", score}, {"tokens_evaluated", n_tokens}}; }
};
} // namespace

TEST(RerankResultsToJson, TokensEvaluatedArePassedOnAndDefaultToZero) {
    // The OpenAI-shaped /v1/rerank answer carries usage (prompt_tokens = the sum of the evaluated
    // tokens, as upstream's format_response_rerank computes it), so the array has to carry them.
    std::vector<server_task_result_ptr> results;
    results.push_back(std::make_unique<fake_rerank_result_with_tokens>(0, 0.9f, 7));
    results.push_back(make_rerank(2, 1, 0.4f)); // a result without the field
    std::vector<std::string> docs = {"doc A", "doc B"};

    json out = rerank_results_to_json(results, docs);

    EXPECT_EQ(out[0].value("tokens_evaluated", -1), 7);
    EXPECT_EQ(out[1].value("tokens_evaluated", -1), 0);
}

TEST(RerankResultsToJson, EmptyResults_ReturnsEmptyArray) {
    std::vector<server_task_result_ptr> results;
    json out = rerank_results_to_json(results, {});
    EXPECT_TRUE(out.is_array());
    EXPECT_TRUE(out.empty());
}

TEST(RerankResultsToJson, SingleResult_CorrectShape) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank(1, 0, 0.75f));
    std::vector<std::string> docs = {"only doc"};

    json out = rerank_results_to_json(results, docs);

    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].value("document", ""), "only doc");
    EXPECT_EQ(out[0].value("index", -1), 0);
    EXPECT_FLOAT_EQ(out[0].value("score", 0.0f), 0.75f);
}

TEST(RerankResultsToJson, IndexLookup_UsesResultIndexNotPosition) {
    // Result at position 0 has index=1 — must look up documents[1], not documents[0].
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank(1, 1, 0.5f));
    std::vector<std::string> docs = {"doc zero", "doc one"};

    json out = rerank_results_to_json(results, docs);

    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].value("document", ""), "doc one");
    EXPECT_EQ(out[0].value("index", -1), 1);
}

// rerank_results_to_json preserves the order in which results were passed in.
// Unlike the upstream OAI helper (format_response_rerank) which sorts by score,
// this function is intentionally order-preserving so the Java caller can decide
// on sorting.  A score inversion in the output is the regression signal.
TEST(RerankResultsToJson, PreservesInputOrder) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank(1, 0, 0.3f)); // low score first
    results.push_back(make_rerank(2, 1, 0.9f)); // high score second
    results.push_back(make_rerank(3, 2, 0.6f));
    std::vector<std::string> docs = {"doc 0", "doc 1", "doc 2"};

    json out = rerank_results_to_json(results, docs);

    ASSERT_EQ(out.size(), 3u);
    EXPECT_FLOAT_EQ(out[0].value("score", 0.0f), 0.3f); // order unchanged
    EXPECT_FLOAT_EQ(out[1].value("score", 0.0f), 0.9f);
    EXPECT_FLOAT_EQ(out[2].value("score", 0.0f), 0.6f);
}

// A rerank result whose to_json() omits the "index" field entirely. The real
// upstream formatter always emits it, but a malformed/future result may not, and
// rerank_results_to_json must reject it rather than throw json::type_error.
struct fake_rerank_result_no_index : server_task_result {
    float score;
    explicit fake_rerank_result_no_index(int id_, float sc) : score(sc) { id = id_; }
    json to_json() override { return {{"score", score}}; }
};

static server_task_result_ptr make_rerank_no_index(int id_, float sc) {
    return std::make_unique<fake_rerank_result_no_index>(id_, sc);
}

TEST(RerankResultsToJson, MissingIndex_ThrowsInvalidArgument) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank_no_index(1, 0.5f));
    std::vector<std::string> docs = {"doc A"};

    EXPECT_THROW((void)rerank_results_to_json(results, docs), std::invalid_argument);
}

TEST(RerankResultsToJson, IndexAboveRange_ThrowsInvalidArgument) {
    // index 5 with only 2 documents is out of bounds — must throw, not OOB-index.
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank(1, 5, 0.5f));
    std::vector<std::string> docs = {"doc zero", "doc one"};

    EXPECT_THROW((void)rerank_results_to_json(results, docs), std::invalid_argument);
}

TEST(RerankResultsToJson, NegativeIndex_ThrowsInvalidArgument) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_rerank(1, -1, 0.5f));
    std::vector<std::string> docs = {"only doc"};

    EXPECT_THROW((void)rerank_results_to_json(results, docs), std::invalid_argument);
}

// ============================================================
// parse_encoding_format
// ============================================================

TEST(ParseEncodingFormat, FieldAbsent_ReturnsFalse) { EXPECT_FALSE(parse_encoding_format({{"model", "x"}})); }

TEST(ParseEncodingFormat, ExplicitFloat_ReturnsFalse) {
    EXPECT_FALSE(parse_encoding_format({{"encoding_format", "float"}}));
}

TEST(ParseEncodingFormat, Base64_ReturnsTrue) { EXPECT_TRUE(parse_encoding_format({{"encoding_format", "base64"}})); }

TEST(ParseEncodingFormat, UnknownFormat_ThrowsInvalidArgument) {
    EXPECT_THROW((void)parse_encoding_format({{"encoding_format", "binary"}}), std::invalid_argument);
}

TEST(ParseEncodingFormat, EmptyString_ThrowsInvalidArgument) {
    EXPECT_THROW((void)parse_encoding_format({{"encoding_format", ""}}), std::invalid_argument);
}

TEST(ParseEncodingFormat, ErrorMessage_MentionsBothValidOptions) {
    try {
        (void)parse_encoding_format({{"encoding_format", "hex"}});
        FAIL() << "Expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        const std::string msg(e.what());
        EXPECT_NE(msg.find("float"), std::string::npos);
        EXPECT_NE(msg.find("base64"), std::string::npos);
    }
}

// ============================================================
// extract_embedding_prompt
// ============================================================

TEST(ExtractEmbeddingPrompt, InputKey_ReturnsValueAndDoesNotSetFlag) {
    bool flag = true; // pre-set to verify it gets cleared
    json prompt = extract_embedding_prompt({{"input", "hello world"}}, flag);
    EXPECT_EQ(prompt, "hello world");
    EXPECT_FALSE(flag);
}

TEST(ExtractEmbeddingPrompt, ContentKey_ReturnsValueAndSetsFlag) {
    bool flag = false;
    json prompt = extract_embedding_prompt({{"content", "some text"}}, flag);
    EXPECT_EQ(prompt, "some text");
    EXPECT_TRUE(flag);
}

TEST(ExtractEmbeddingPrompt, InputTakesPriorityOverContent) {
    bool flag = false;
    json prompt = extract_embedding_prompt({{"input", "from input"}, {"content", "from content"}}, flag);
    EXPECT_EQ(prompt, "from input");
    EXPECT_FALSE(flag);
}

TEST(ExtractEmbeddingPrompt, NeitherKey_ThrowsInvalidArgument) {
    bool flag = false;
    EXPECT_THROW((void)extract_embedding_prompt({{"model", "x"}}, flag), std::invalid_argument);
}

TEST(ExtractEmbeddingPrompt, EmptyBody_ThrowsInvalidArgument) {
    bool flag = false;
    EXPECT_THROW((void)extract_embedding_prompt(json::object(), flag), std::invalid_argument);
}

TEST(ExtractEmbeddingPrompt, ArrayPrompt_ReturnedAsIs) {
    bool flag = false;
    json prompt = extract_embedding_prompt({{"input", json::array({"sentence one", "sentence two"})}}, flag);
    ASSERT_TRUE(prompt.is_array());
    ASSERT_EQ(prompt.size(), 2u);
    EXPECT_EQ(prompt[0], "sentence one");
    EXPECT_EQ(prompt[1], "sentence two");
    EXPECT_FALSE(flag);
}

// ============================================================
// common_json enum handling (llama.cpp b11080, upstream #28518)
//
//   The upstream `json` alias is `common_json`.  From b10585 (#27511) until
//   b11080 its integral value constructor was `std::is_integral`-gated, which
//   excludes enums, so an unscoped enum bound to `common_json_value(bool)` and
//   silently serialised as true/false.  Upstream #28518 fixed that at the root:
//   `common_json_value` now has an `std::is_enum`-gated constructor delegating
//   to the underlying type, and `common_json_is_value` accepts enums.  That is
//   what retired `patches/0010`, which used to cast the enum at upstream's own
//   `get_res_model_info()` emit site.
//
//   These three tests are the re-pointed guard.  The first is the tripwire: if
//   a future bump loses the enum constructor, an uncast enum goes back to being
//   a JSON boolean and `ModelMeta.getVocabType()` (Jackson `asInt(0)`) reports 1
//   for every non-SPM model — reinstate the cast (and `patches/0010`) then.  The
//   second pins that an explicit `static_cast<int>` is still equivalent, which
//   is what `jllama.cpp`'s two "vocab_type" emit sites keep doing.  The third
//   pins that the new overload did not swallow real booleans on its way in.
// ============================================================

TEST(CommonJsonEnum, UncastEnumKeepsTheNumericValue) {
    const json j = json::object({{"vocab_type", LLAMA_VOCAB_TYPE_WPM}});
    EXPECT_FALSE(j.at("vocab_type").is_boolean());
    EXPECT_TRUE(j.at("vocab_type").is_number_integer());
    EXPECT_EQ(j.at("vocab_type").get<int>(), static_cast<int>(LLAMA_VOCAB_TYPE_WPM));
}

TEST(CommonJsonEnum, ExplicitIntCastKeepsTheNumericValue) {
    const json j = json::object({{"vocab_type", static_cast<int>(LLAMA_VOCAB_TYPE_WPM)}});
    EXPECT_TRUE(j.at("vocab_type").is_number_integer());
    EXPECT_EQ(j.at("vocab_type").get<int>(), static_cast<int>(LLAMA_VOCAB_TYPE_WPM));
}

TEST(CommonJsonEnum, BoolIsStillABoolean) {
    // the enum constructor sits next to common_json_value(bool); make sure it did
    // not swallow real booleans on its way in
    const json j = json::object({{"stream", true}});
    EXPECT_TRUE(j.at("stream").is_boolean());
    EXPECT_FALSE(j.at("stream").is_number_integer());
}

// ============================================================
// is_infill_request
// ============================================================

TEST(IsInfillRequest, HasInputPrefix_ReturnsTrue) { EXPECT_TRUE(is_infill_request({{"input_prefix", "def f():"}})); }

TEST(IsInfillRequest, HasInputSuffix_ReturnsTrue) { EXPECT_TRUE(is_infill_request({{"input_suffix", "return 1"}})); }

TEST(IsInfillRequest, HasBoth_ReturnsTrue) {
    EXPECT_TRUE(is_infill_request({{"input_prefix", "def f():"}, {"input_suffix", "return 1"}}));
}

TEST(IsInfillRequest, HasNeither_ReturnsFalse) { EXPECT_FALSE(is_infill_request({{"prompt", "hello"}})); }

TEST(IsInfillRequest, EmptyBody_ReturnsFalse) { EXPECT_FALSE(is_infill_request(json::object())); }

// ============================================================
// parse_slot_prompt_similarity
// ============================================================

TEST(ParseSlotPromptSimilarity, FieldAbsent_ReturnsEmpty) {
    EXPECT_FALSE(parse_slot_prompt_similarity({{"other", 1}}).has_value());
}

TEST(ParseSlotPromptSimilarity, Zero_ReturnsZero) {
    auto v = parse_slot_prompt_similarity({{"slot_prompt_similarity", 0.0f}});
    ASSERT_TRUE(v.has_value());
    EXPECT_FLOAT_EQ(*v, 0.0f);
}

TEST(ParseSlotPromptSimilarity, Half_ReturnsHalf) {
    auto v = parse_slot_prompt_similarity({{"slot_prompt_similarity", 0.5f}});
    ASSERT_TRUE(v.has_value());
    EXPECT_FLOAT_EQ(*v, 0.5f);
}

TEST(ParseSlotPromptSimilarity, One_ReturnsOne) {
    auto v = parse_slot_prompt_similarity({{"slot_prompt_similarity", 1.0f}});
    ASSERT_TRUE(v.has_value());
    EXPECT_FLOAT_EQ(*v, 1.0f);
}

TEST(ParseSlotPromptSimilarity, TooLow_ThrowsInvalidArgument) {
    EXPECT_THROW((void)parse_slot_prompt_similarity({{"slot_prompt_similarity", -0.1f}}), std::invalid_argument);
}

TEST(ParseSlotPromptSimilarity, TooHigh_ThrowsInvalidArgument) {
    EXPECT_THROW((void)parse_slot_prompt_similarity({{"slot_prompt_similarity", 1.1f}}), std::invalid_argument);
}

// ============================================================
// parse_positive_int_config
// ============================================================

TEST(ParsePositiveIntConfig, FieldAbsent_ReturnsEmpty) {
    EXPECT_FALSE(parse_positive_int_config({{"other", 1}}, "n_threads").has_value());
}

TEST(ParsePositiveIntConfig, ValidOne_ReturnsOne) {
    auto v = parse_positive_int_config({{"n_threads", 1}}, "n_threads");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, 1);
}

TEST(ParsePositiveIntConfig, ValidLarge_ReturnsValue) {
    auto v = parse_positive_int_config({{"n_threads", 128}}, "n_threads");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, 128);
}

TEST(ParsePositiveIntConfig, Zero_ThrowsInvalidArgument) {
    EXPECT_THROW((void)parse_positive_int_config({{"n_threads", 0}}, "n_threads"), std::invalid_argument);
}

TEST(ParsePositiveIntConfig, Negative_ThrowsInvalidArgument) {
    EXPECT_THROW((void)parse_positive_int_config({{"n_threads", -4}}, "n_threads"), std::invalid_argument);
}

TEST(ParsePositiveIntConfig, ErrorMessage_ContainsKeyName) {
    try {
        (void)parse_positive_int_config({{"n_threads_batch", 0}}, "n_threads_batch");
        FAIL() << "Expected std::invalid_argument";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("n_threads_batch"), std::string::npos);
    }
}

TEST(ParsePositiveIntConfig, FractionalValue_ThrowsInvalidArgument) {
    // Pins the `raw != std::floor(raw)` term: a non-integral value must be rejected rather than
    // silently truncated by static_cast<int>.
    EXPECT_THROW((void)parse_positive_int_config({{"n_threads", 1.5}}, "n_threads"), std::invalid_argument);
}

TEST(ParsePositiveIntConfig, AboveIntMax_ThrowsInvalidArgument) {
    // Pins the upper-bound term. 3e9 is whole-numbered, so the std::floor term cannot catch it;
    // without this bound static_cast<int>(3e9) is undefined behaviour.
    EXPECT_THROW((void)parse_positive_int_config({{"n_threads", 3000000000.0}}, "n_threads"), std::invalid_argument);
}

TEST(ParsePositiveIntConfig, ExactlyIntMax_IsAccepted) {
    // Boundary: INT_MAX itself is valid, so the guard must stay `>` and never become `>=`.
    auto v = parse_positive_int_config({{"n_threads", 2147483647}}, "n_threads");
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, 2147483647);
}

// ============================================================
// wrap_stream_chunk
// ============================================================

TEST(WrapStreamChunk, ObjectPayload_NotStopped) {
    json chunk = {{"object", "chat.completion.chunk"}, {"choices", json::array({{{"delta", {{"content", "hi"}}}}})}};
    json out = wrap_stream_chunk(chunk, false);
    EXPECT_FALSE(out.at("stop").get<bool>());
    ASSERT_TRUE(out.at("data").is_object());
    EXPECT_EQ(out.at("data").at("object").get<std::string>(), "chat.completion.chunk");
}

TEST(WrapStreamChunk, ArrayPayload_Stopped) {
    json final_chunks =
        json::array({{{"choices", json::array({{{"finish_reason", "stop"}, {"delta", json::object()}}})}},
                     {{"usage", {{"completion_tokens", 3}}}}});
    json out = wrap_stream_chunk(final_chunks, true);
    EXPECT_TRUE(out.at("stop").get<bool>());
    ASSERT_TRUE(out.at("data").is_array());
    EXPECT_EQ(out.at("data").size(), 2u);
}

TEST(WrapStreamChunk, StopFlagPropagates) {
    EXPECT_TRUE(wrap_stream_chunk(json::object(), true).at("stop").get<bool>());
    EXPECT_FALSE(wrap_stream_chunk(json::object(), false).at("stop").get<bool>());
}

TEST(WrapStreamChunk, NullPayload_DataIsNull) {
    json out = wrap_stream_chunk(json(), false);
    EXPECT_TRUE(out.at("data").is_null());
    EXPECT_FALSE(out.at("stop").get<bool>());
}

TEST(WrapStreamChunk, ExactlyTwoKeys) {
    json out = wrap_stream_chunk(json::object(), false);
    EXPECT_EQ(out.size(), 2u);
    EXPECT_TRUE(out.contains("data"));
    EXPECT_TRUE(out.contains("stop"));
}

// ============================================================
// server_metrics_to_json
// ============================================================

namespace {

// Two halves of the server-introspection payload, filled with distinguishable values so a
// mis-wired field is visible in the assertion rather than colliding with a neighbour.
server_task_result_metrics make_metrics_half() {
    server_task_result_metrics m;
    m.n_processing_slots = 3;
    m.n_tasks_deferred = 4;
    m.metrics.t_start = 1234567890;
    m.metrics.prompt.count = 100;
    m.metrics.prompt.time = 2000000; // 2 s in us -> 2000 ms
    m.metrics.predict.count = 200;
    m.metrics.predict.time = 500000; // 0.5 s in us -> 500 ms
    m.metrics.prompt_bucket.count = 10;
    m.metrics.prompt_bucket.time = 1500; // 1.5 ms
    m.metrics.predict_bucket.count = 20;
    m.metrics.predict_bucket.time = 250; // 0.25 ms
    m.metrics.n_decode = 42;
    m.metrics.n_busy_slots = 84;
    m.metrics.n_tokens_max = 512;
    m.metrics.n_prompt_cached = 77;
    m.metrics.n_draft_tokens = 30;
    m.metrics.n_draft_accepted = 21;
    m.metrics.n_draft_verif_steps = 7;
    m.metrics.n_accepted_per_pos = {5, 3, 1};
    m.metrics.n_kv_preempted = 6;
    m.metrics.n_kv_preempted_tokens = 640;
    m.cache_disk.n_saves = 11;
    m.cache_disk.n_loads = 12;
    m.cache_disk.n_evictions = 13;
    m.cache_disk.n_skips_lora = 14;
    m.cache_disk.n_skips_min_tokens = 15;
    m.cache_disk.n_skips_quota = 16;
    m.cache_disk.size_saved = 17000;
    m.cache_disk.size_loaded = 18000;
    m.cache_disk.t_save = 2500;   // us -> 2.5 ms
    m.cache_disk.t_load = 125000; // us -> 125 ms
    m.cache_disk.n_files = 19;
    m.cache_disk.size = 20000;
    return m;
}

server_task_result_slots make_slots_half() {
    server_task_result_slots s;
    s.n_idle_slots = 2;
    s.slots_data = json::array({json::object({{"id", 0}}), json::object({{"id", 1}})});
    return s;
}

} // namespace

TEST(ServerMetricsToJson, MergesSlotCountsFromBothHalves) {
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    // `idle` comes from the SLOT_GET half, `processing`/`deferred` from the METRICS half.
    EXPECT_EQ(j.at("idle").get<int>(), 2);
    EXPECT_EQ(j.at("processing").get<int>(), 3);
    EXPECT_EQ(j.at("deferred").get<int>(), 4);
}

TEST(ServerMetricsToJson, CarriesCumulativeCounters) {
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    EXPECT_EQ(j.at("t_start").get<int64_t>(), 1234567890);
    EXPECT_EQ(j.at("n_prompt_tokens_processed_total").get<int64_t>(), 100);
    EXPECT_EQ(j.at("n_tokens_predicted_total").get<int64_t>(), 200);
    EXPECT_EQ(j.at("n_decode_total").get<int64_t>(), 42);
    EXPECT_EQ(j.at("n_busy_slots_total").get<int64_t>(), 84);
    EXPECT_EQ(j.at("n_tokens_max").get<int64_t>(), 512);
}

TEST(ServerMetricsToJson, ConvertsDurationsFromMicrosecondsToMilliseconds) {
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    EXPECT_DOUBLE_EQ(j.at("t_prompt_processing_total").get<double>(), 2000.0);
    EXPECT_DOUBLE_EQ(j.at("t_tokens_generation_total").get<double>(), 500.0);
    // Sub-millisecond bucket timings must survive as fractions, not truncate to zero.
    EXPECT_DOUBLE_EQ(j.at("t_prompt_processing").get<double>(), 1.5);
    EXPECT_DOUBLE_EQ(j.at("t_tokens_generation").get<double>(), 0.25);
}

TEST(ServerMetricsToJson, CarriesCurrentWindowCounters) {
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    EXPECT_EQ(j.at("n_prompt_tokens_processed").get<int64_t>(), 10);
    EXPECT_EQ(j.at("n_tokens_predicted").get<int64_t>(), 20);
}

TEST(ServerMetricsToJson, CarriesCacheAndSpeculativeDecodingCounters) {
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    EXPECT_EQ(j.at("n_prompt_tokens_cached_total").get<int64_t>(), 77);
    EXPECT_EQ(j.at("n_draft_tokens_total").get<int64_t>(), 30);
    EXPECT_EQ(j.at("n_draft_accepted_total").get<int64_t>(), 21);
    EXPECT_EQ(j.at("n_draft_verif_steps_total").get<int64_t>(), 7);
    const json per_pos = j.at("n_accepted_per_pos_total");
    ASSERT_TRUE(per_pos.is_array());
    ASSERT_EQ(per_pos.size(), 3u);
    EXPECT_EQ(per_pos.at(0).get<int64_t>(), 5);
    EXPECT_EQ(per_pos.at(2).get<int64_t>(), 1);
}

TEST(ServerMetricsToJson, CarriesTheKvPreemptionCounters) {
    // b13482 (#33562): upstream emits them only as Prometheus counters.
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    EXPECT_EQ(j.at("n_kv_preempted_total").get<int64_t>(), 6);
    EXPECT_EQ(j.at("n_kv_preempted_tokens_total").get<int64_t>(), 640);
}

TEST(ServerMetricsToJson, CarriesThePromptCacheOnDisk) {
    // --cache-disk (b13372, #32303): upstream's prompt_cache_disk_* Prometheus series as one object.
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    const json d = j.at("prompt_cache_disk");
    ASSERT_TRUE(d.is_object());
    EXPECT_EQ(d.at("n_saves_total").get<int64_t>(), 11);
    EXPECT_EQ(d.at("n_loads_total").get<int64_t>(), 12);
    EXPECT_EQ(d.at("n_evictions_total").get<int64_t>(), 13);
    EXPECT_EQ(d.at("n_skips_lora_total").get<int64_t>(), 14);
    EXPECT_EQ(d.at("n_skips_min_tokens_total").get<int64_t>(), 15);
    EXPECT_EQ(d.at("n_skips_quota_total").get<int64_t>(), 16);
    EXPECT_EQ(d.at("bytes_saved_total").get<int64_t>(), 17000);
    EXPECT_EQ(d.at("bytes_loaded_total").get<int64_t>(), 18000);
    EXPECT_DOUBLE_EQ(d.at("t_save_total").get<double>(), 2.5);
    EXPECT_DOUBLE_EQ(d.at("t_load_total").get<double>(), 125.0);
    EXPECT_EQ(d.at("n_files").get<int64_t>(), 19);
    EXPECT_EQ(d.at("bytes").get<int64_t>(), 20000);
    EXPECT_EQ(d.size(), 12u);
}

TEST(ServerMetricsToJson, EmbedsTheSlotArrayVerbatimUnderSlots) {
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    const json slots = j.at("slots");
    ASSERT_TRUE(slots.is_array());
    ASSERT_EQ(slots.size(), 2u);
    EXPECT_EQ(slots.at(1).at("id").get<int>(), 1);
}

TEST(ServerMetricsToJson, DefaultConstructedHalvesProduceZeroesAndAnEmptySlotArray) {
    const json j = server_metrics_to_json(server_task_result_metrics{}, server_task_result_slots{});
    EXPECT_EQ(j.at("idle").get<int>(), 0);
    EXPECT_EQ(j.at("processing").get<int>(), 0);
    EXPECT_EQ(j.at("n_decode_total").get<int64_t>(), 0);
    EXPECT_DOUBLE_EQ(j.at("t_prompt_processing_total").get<double>(), 0.0);
    ASSERT_TRUE(j.at("slots").is_array());
    EXPECT_EQ(j.at("slots").size(), 0u);
    EXPECT_TRUE(j.at("n_accepted_per_pos_total").is_array());
    EXPECT_EQ(j.at("n_kv_preempted_total").get<int64_t>(), 0);
    EXPECT_EQ(j.at("prompt_cache_disk").at("n_saves_total").get<int64_t>(), 0);
}

TEST(ServerMetricsToJson, CountersAreNumbersNotBooleans) {
    // Until b11080 common_json bound an unscoped enum to its bool constructor (upstream #28518 added an
    // enum constructor); a counter of a type that is neither integral nor an enum still would. Every
    // counter here must arrive as a number.
    const json j = server_metrics_to_json(make_metrics_half(), make_slots_half());
    for (const char *key : {"idle", "processing", "deferred", "t_start", "n_decode_total", "n_busy_slots_total",
                            "n_prompt_tokens_cached_total", "n_kv_preempted_total", "n_kv_preempted_tokens_total"}) {
        EXPECT_FALSE(j.at(key).is_boolean()) << "key serialised as a boolean: " << key;
        EXPECT_TRUE(j.at(key).is_number()) << "key is not a number: " << key;
    }
}

// ============================================================
// route_error_message
// ============================================================

TEST(RouteErrorMessage, ReturnsTheMessageOfAnUpstreamErrorBody) {
    // The shape server_res_generator::error() writes, e.g. post_systemone on a non-decision model.
    const std::string body = safe_json_to_str(
        {{"error", format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED)}});
    EXPECT_EQ(route_error_message(body), "This model is not a decision model");
}

TEST(RouteErrorMessage, ReturnsABodyThatIsNotJsonUnchanged) {
    EXPECT_EQ(route_error_message("upstream crashed"), "upstream crashed");
    EXPECT_EQ(route_error_message(""), "");
}

TEST(RouteErrorMessage, ReturnsJsonWithoutAnErrorMessageUnchanged) {
    EXPECT_EQ(route_error_message(R"({"answers":{}})"), R"({"answers":{}})");
    EXPECT_EQ(route_error_message(R"({"error":"plain"})"), R"({"error":"plain"})");
    EXPECT_EQ(route_error_message(R"({"error":{"message":42}})"), R"({"error":{"message":42}})");
}

// ============================================================
// get_result_error_code
// ============================================================

namespace {

// An error result of a given type: to_json() → format_error_response() maps the type to the code.
static server_task_result_ptr make_error_of_type(int id_, const std::string &msg, error_type type) {
    auto r = std::make_unique<server_task_result_error>();
    r->id = id_;
    r->err_msg = msg;
    r->err_type = type;
    return r;
}

} // namespace

TEST(GetResultErrorCode, AServerErrorIs500) { EXPECT_EQ(get_result_error_code(make_error(1, "boom")), 500); }

TEST(GetResultErrorCode, AnInvalidRequestAndAnExceededContextAre400) {
    EXPECT_EQ(get_result_error_code(make_error_of_type(2, "bad", ERROR_TYPE_INVALID_REQUEST)), 400);
    EXPECT_EQ(get_result_error_code(make_error_of_type(3, "too long", ERROR_TYPE_EXCEED_CONTEXT_SIZE)), 400);
}

TEST(GetResultErrorCode, TheOtherTypesKeepUpstreamsCodes) {
    EXPECT_EQ(get_result_error_code(make_error_of_type(4, "no", ERROR_TYPE_NOT_SUPPORTED)), 501);
    EXPECT_EQ(get_result_error_code(make_error_of_type(5, "gone", ERROR_TYPE_UNAVAILABLE)), 503);
    EXPECT_EQ(get_result_error_code(make_error_of_type(6, "who", ERROR_TYPE_AUTHENTICATION)), 401);
}

TEST(GetResultErrorCode, AResultWithoutACodeIsZero) {
    EXPECT_EQ(get_result_error_code(make_ok(7, "fine")), 0);
    EXPECT_EQ(get_result_error_code(make_embedding(8)), 0);
}
