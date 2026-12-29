// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Tests for utils.hpp — focused on APIs changed in llama.cpp b4916 → b8576
//
// Covered:
//   - server_grammar_trigger  (new JSON wrapper replacing template to_json/from_json)
//   - gen_tool_call_id()  (new helper added in b8576)
//   - format_response_rerank()  (top_n parameter added)
//   - server_tokens  (major new type: wraps llama_tokens + optional mtmd chunk map)
//   - json_value / json_is_array_* helpers  (utility coverage)
//   - validate_utf8 / is_valid_utf8  (pure-logic helpers)
//   - json_get_nested_values  (path-based JSON extractor)
//   - oaicompat_completion_params_parse  (OAI /completions param validation)
//   - format_embeddings_response_oaicompat  (OAI embedding response formatter)
//   - format_tokenizer_response / format_detokenized_response
//   - safe_json_to_str  (lossy JSON→string with bad-char replacement)
//   - token_piece_value  (native /tokenize wire format)

#include <gtest/gtest.h>

#include <algorithm>
#include <regex>

// Pull in all utils.hpp definitions.  No JNI headers needed.
#include "utils.hpp"
#include "base64.hpp"

#include "k2_horizon_template.hpp"
#include "upstream_templates.hpp"

// ============================================================
// server_grammar_trigger
//   New in b8576: replaces direct to_json / from_json templates
//   on common_grammar_trigger with a thin named wrapper struct.
// ============================================================

TEST(ServerGrammarTrigger, DefaultConstruct) {
    server_grammar_trigger sgt;
    // Must compile and not crash — value is zero-initialised by common_grammar_trigger
    (void)sgt;
    SUCCEED();
}

TEST(ServerGrammarTrigger, ConstructFromTrigger) {
    common_grammar_trigger t;
    t.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
    t.value = "tool_call";

    server_grammar_trigger sgt(t);
    EXPECT_EQ(sgt.value.type, COMMON_GRAMMAR_TRIGGER_TYPE_WORD);
    EXPECT_EQ(sgt.value.value, "tool_call");
}

TEST(ServerGrammarTrigger, WordAndPatternTypesRoundTripWithoutATokenField) {
    struct trigger_case {
        common_grammar_trigger_type type;
        const char *value;
    };
    const trigger_case cases[] = {
        {COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "```json"},
        {COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN, "^\\{"},
        {COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL, ".*<tool_call>.*"},
    };
    for (const trigger_case &c : cases) {
        SCOPED_TRACE(c.value);
        common_grammar_trigger t;
        t.type = c.type;
        t.value = c.value;

        json j = server_grammar_trigger(t).to_json();

        EXPECT_TRUE(j.contains("type"));
        EXPECT_TRUE(j.contains("value"));
        EXPECT_FALSE(j.contains("token")); // "token" field is TOKEN-type only

        EXPECT_EQ(j.at("type").get<int>(), static_cast<int>(c.type));
        EXPECT_EQ(j.at("value").get<std::string>(), c.value);

        server_grammar_trigger restored(j);
        EXPECT_EQ(restored.value.type, c.type);
        EXPECT_EQ(restored.value.value, c.value);
    }
}

TEST(ServerGrammarTrigger, TokenType_IncludesTokenField) {
    common_grammar_trigger t;
    t.type = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
    t.value = "<tool>";
    t.token = 12345;

    json j = server_grammar_trigger(t).to_json();

    EXPECT_TRUE(j.contains("token")); // only TOKEN type serialises the token id
    EXPECT_EQ(j.at("token").get<int>(), 12345);
    EXPECT_EQ(j.at("type").get<int>(), static_cast<int>(COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN));

    server_grammar_trigger restored(j);
    EXPECT_EQ(restored.value.type, COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN);
    EXPECT_EQ(restored.value.token, 12345);
    EXPECT_EQ(restored.value.value, "<tool>");
}

TEST(ServerGrammarTrigger, TypeField_IsIntInJson) {
    common_grammar_trigger t;
    t.type = COMMON_GRAMMAR_TRIGGER_TYPE_WORD;
    t.value = "x";

    json j = server_grammar_trigger(t).to_json();
    EXPECT_TRUE(j.at("type").is_number_integer());
}

// ============================================================
// gen_tool_call_id
//   New helper added in b8576 (previously only gen_chatcmplid
//   existed; tool call IDs were not generated separately).
// ============================================================

TEST(GenToolCallId, NonEmpty) { EXPECT_FALSE(gen_tool_call_id().empty()); }

TEST(GenToolCallId, Length_Is32) {
    // random_string() always produces exactly 32 characters
    EXPECT_EQ(gen_tool_call_id().size(), 32u);
}

TEST(GenToolCallId, ContainsOnlyAlphanumeric) {
    const std::string id = gen_tool_call_id();
    for (char c : id) {
        EXPECT_TRUE(std::isalnum(static_cast<unsigned char>(c))) << "Non-alphanumeric character: '" << c << "'";
    }
}

TEST(GenToolCallId, TwoCallsProduceDifferentValues) {
    // Collision probability with 62^32 possible values is negligible
    EXPECT_NE(gen_tool_call_id(), gen_tool_call_id());
}

TEST(GenToolCallId, DifferentFromChatCmplId) {
    const std::string cmpl_id = gen_chatcmplid();
    EXPECT_EQ(cmpl_id.substr(0, 9), std::string("chatcmpl-")); // guard — it has prefix
    // gen_tool_call_id has NO "chatcmpl-" prefix
    const std::string tool_id = gen_tool_call_id();
    EXPECT_EQ(tool_id.find("chatcmpl-"), std::string::npos);
}

// ============================================================
// format_response_rerank
//   top_n parameter added in b8576; unified TEI + Jina format.
// ============================================================

namespace {

json make_rank(int index, double score, int tokens_evaluated = 10) {
    return json{{"index", index}, {"score", score}, {"tokens_evaluated", tokens_evaluated}};
}

} // namespace

TEST(FormatResponseRerank, JinaFormat_WrapperStructure) {
    json request = {{"model", "my-reranker"}};
    json ranks = json::array({make_rank(0, 0.5), make_rank(1, 0.9)});
    std::vector<std::string> texts = {"doc0", "doc1"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, /*is_tei=*/false, texts, /*top_n=*/2);

    EXPECT_EQ(res.at("model").get<std::string>(), "my-reranker");
    EXPECT_EQ(res.at("object").get<std::string>(), "list");
    EXPECT_TRUE(res.contains("usage"));
    EXPECT_TRUE(res.contains("results"));
    EXPECT_TRUE(res.at("results").is_array());
}

TEST(FormatResponseRerank, JinaFormat_UsesRelevanceScoreLabel) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.7)});
    std::vector<std::string> texts = {"doc"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, 1);

    EXPECT_TRUE(res.at("results")[0].contains("relevance_score"));
    EXPECT_FALSE(res.at("results")[0].contains("score"));
}

TEST(FormatResponseRerank, JinaFormat_SortedDescendingByScore) {
    json request = json::object();
    // ranks arrive in arbitrary order
    json ranks = json::array({make_rank(0, 0.3), make_rank(1, 0.9), make_rank(2, 0.1)});
    std::vector<std::string> texts = {"a", "b", "c"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, 3);

    auto &results = res.at("results");
    EXPECT_EQ(results[0].at("index").get<int>(), 1); // highest: 0.9
    EXPECT_EQ(results[1].at("index").get<int>(), 0); // middle:  0.3
    EXPECT_EQ(results[2].at("index").get<int>(), 2); // lowest:  0.1
}

TEST(FormatResponseRerank, TopN_LimitsResultCount) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.5), make_rank(1, 0.9), make_rank(2, 0.1)});
    std::vector<std::string> texts = {"a", "b", "c"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, /*top_n=*/1);

    EXPECT_EQ(res.at("results").size(), 1u);
    // The single returned result must be the highest-scoring one
    EXPECT_EQ(res.at("results")[0].at("index").get<int>(), 1);
}

TEST(FormatResponseRerank, TopN_Two_KeepsTopTwo) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.1), make_rank(1, 0.9), make_rank(2, 0.5), make_rank(3, 0.7)});
    std::vector<std::string> texts = {"a", "b", "c", "d"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, 2);

    EXPECT_EQ(res.at("results").size(), 2u);
    EXPECT_EQ(res.at("results")[0].at("index").get<int>(), 1); // 0.9
    EXPECT_EQ(res.at("results")[1].at("index").get<int>(), 3); // 0.7
}

TEST(FormatResponseRerank, TopN_LargerThanCount_ReturnsAll) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.8), make_rank(1, 0.2)});
    std::vector<std::string> texts = {"x", "y"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, /*top_n=*/100);

    EXPECT_EQ(res.at("results").size(), 2u);
}

TEST(FormatResponseRerank, TopN_Zero_ReturnsEmptyResults) {
    // top_n=0 must truncate to zero elements, not crash or return all
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.9), make_rank(1, 0.5)});
    std::vector<std::string> texts = {"a", "b"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, /*top_n=*/0);

    ASSERT_TRUE(res.at("results").is_array());
    EXPECT_TRUE(res.at("results").empty());
}

TEST(FormatResponseRerank, TokenCounting_Accumulated) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.5, 15), make_rank(1, 0.9, 25)});
    std::vector<std::string> texts = {"a", "b"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, false, texts, 2);

    EXPECT_EQ(res.at("usage").at("prompt_tokens").get<int>(), 40); // 15 + 25
    EXPECT_EQ(res.at("usage").at("total_tokens").get<int>(), 40);
}

TEST(FormatResponseRerank, TeiFormat_ReturnsArrayDirectly) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.8), make_rank(1, 0.3)});
    std::vector<std::string> texts = {"x", "y"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, /*is_tei=*/true, texts, 2);

    EXPECT_TRUE(res.is_array()); // no outer wrapper object
    EXPECT_EQ(res.size(), 2u);
}

TEST(FormatResponseRerank, TeiFormat_UsesScoreLabel) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.8)});
    std::vector<std::string> texts = {"doc"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, true, texts, 1);

    ASSERT_TRUE(res.is_array());
    EXPECT_TRUE(res[0].contains("score"));
    EXPECT_FALSE(res[0].contains("relevance_score"));
}

TEST(FormatResponseRerank, TeiFormat_ReturnText_IncludesDocumentText) {
    json request = {{"return_text", true}};
    json ranks = json::array({make_rank(0, 0.9)});
    std::vector<std::string> texts = {"my document content"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, true, texts, 1);

    ASSERT_TRUE(res.is_array());
    EXPECT_TRUE(res[0].contains("text"));
    EXPECT_EQ(res[0].at("text").get<std::string>(), "my document content");
}

TEST(FormatResponseRerank, TeiFormat_NoReturnText_NoTextField) {
    json request = {{"return_text", false}};
    json ranks = json::array({make_rank(0, 0.9)});
    std::vector<std::string> texts = {"doc"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, true, texts, 1);

    ASSERT_TRUE(res.is_array());
    EXPECT_FALSE(res[0].contains("text"));
}

TEST(FormatResponseRerank, TeiFormat_SortedDescendingByScore) {
    json request = json::object();
    json ranks = json::array({make_rank(0, 0.1), make_rank(1, 0.9), make_rank(2, 0.5)});
    std::vector<std::string> texts = {"a", "b", "c"};

    json res = format_response_rerank(request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)),
                                      ranks, true, texts, 3);

    ASSERT_TRUE(res.is_array());
    EXPECT_EQ(res[0].at("index").get<int>(), 1); // 0.9
    EXPECT_EQ(res[1].at("index").get<int>(), 2); // 0.5
    EXPECT_EQ(res[2].at("index").get<int>(), 0); // 0.1
}

// ============================================================
// server_tokens
//   Major new type in b8576.  Tests cover the non-mtmd path
//   (has_mtmd = false) which is what the Java bindings use for
//   all text-only inference.
// ============================================================

TEST(ServerTokens, DefaultConstruct_EmptyAndNoMtmd) {
    server_tokens st;
    EXPECT_TRUE(st.empty());
    EXPECT_EQ(st.size(), 0u);
    EXPECT_FALSE(st.has_mtmd);
}

TEST(ServerTokens, ConstructFromLlamaTokens_CopiesTokens) {
    llama_tokens toks = {1, 2, 3, 4, 5};
    server_tokens st(toks, /*has_mtmd=*/false);

    EXPECT_EQ(st.size(), 5u);
    EXPECT_FALSE(st.empty());
    EXPECT_FALSE(st.has_mtmd);
}

TEST(ServerTokens, IndexOperator_ReadsCorrectValue) {
    llama_tokens toks = {10, 20, 30};
    server_tokens st(toks, false);

    EXPECT_EQ(st[0], 10);
    EXPECT_EQ(st[1], 20);
    EXPECT_EQ(st[2], 30);
}

TEST(ServerTokens, ConstIndexOperator) {
    llama_tokens toks = {7, 8};
    server_tokens st(toks, false);
    const server_tokens &cst = st;

    EXPECT_EQ(cst[0], 7);
    EXPECT_EQ(cst[1], 8);
}

TEST(ServerTokens, PushBack_ValidToken_GrowsSize) {
    server_tokens st;
    st.push_back(42);
    st.push_back(99);

    EXPECT_EQ(st.size(), 2u);
    EXPECT_EQ(st[0], 42);
    EXPECT_EQ(st[1], 99);
}

TEST(ServerTokens, PushBack_NullToken_Throws) {
    server_tokens st;
    EXPECT_THROW(st.push_back(LLAMA_TOKEN_NULL), std::runtime_error);
    // Size must not change after the throw
    EXPECT_EQ(st.size(), 0u);
}

TEST(ServerTokens, Insert_AppendsAllTokens) {
    llama_tokens initial = {1, 2};
    server_tokens st(initial, false);

    llama_tokens extra = {3, 4, 5};
    st.insert(extra);

    EXPECT_EQ(st.size(), 5u);
    EXPECT_EQ(st[2], 3);
    EXPECT_EQ(st[3], 4);
    EXPECT_EQ(st[4], 5);
}

TEST(ServerTokens, Insert_IntoEmpty_Works) {
    server_tokens st;
    llama_tokens toks = {10, 20};
    st.insert(toks);

    EXPECT_EQ(st.size(), 2u);
    EXPECT_EQ(st[0], 10);
}

TEST(ServerTokens, GetTextTokens_ReturnsSameTokens) {
    llama_tokens toks = {7, 8, 9};
    server_tokens st(toks, false);

    const llama_tokens &text = st.get_text_tokens();
    ASSERT_EQ(text.size(), 3u);
    EXPECT_EQ(text[0], 7);
    EXPECT_EQ(text[1], 8);
    EXPECT_EQ(text[2], 9);
}

TEST(ServerTokens, SetToken_UpdatesSpecificPosition) {
    llama_tokens toks = {1, 2, 3};
    server_tokens st(toks, false);

    st.set_token(1, 99);

    EXPECT_EQ(st[0], 1);
    EXPECT_EQ(st[1], 99);
    EXPECT_EQ(st[2], 3);
}

TEST(ServerTokens, KeepFirst_TruncatesToN) {
    llama_tokens toks = {1, 2, 3, 4, 5};
    server_tokens st(toks, false);

    st.keep_first(3);

    EXPECT_EQ(st.size(), 3u);
    EXPECT_EQ(st[0], 1);
    EXPECT_EQ(st[2], 3);
}

TEST(ServerTokens, KeepFirst_Zero_EmptiesTokens) {
    llama_tokens toks = {1, 2, 3};
    server_tokens st(toks, false);

    st.keep_first(0);

    EXPECT_TRUE(st.empty());
}

TEST(ServerTokens, KeepFirst_FullSize_NoChange) {
    llama_tokens toks = {10, 20, 30};
    server_tokens st(toks, false);

    st.keep_first(3);

    EXPECT_EQ(st.size(), 3u);
    EXPECT_EQ(st[2], 30);
}

TEST(ServerTokens, GetCommonPrefix_IdenticalSequences_ReturnsFullLength) {
    llama_tokens t1 = {1, 2, 3, 4};
    llama_tokens t2 = {1, 2, 3, 4};
    server_tokens a(t1, false);
    server_tokens b(t2, false);

    EXPECT_EQ(a.get_common_prefix(b), 4u);
}

TEST(ServerTokens, GetCommonPrefix_DivergesAtIndex2) {
    llama_tokens t1 = {1, 2, 3};
    llama_tokens t2 = {1, 2, 9};
    server_tokens a(t1, false);
    server_tokens b(t2, false);

    EXPECT_EQ(a.get_common_prefix(b), 2u);
}

TEST(ServerTokens, GetCommonPrefix_NothingInCommon) {
    llama_tokens t1 = {1, 2, 3};
    llama_tokens t2 = {9, 8, 7};
    server_tokens a(t1, false);
    server_tokens b(t2, false);

    EXPECT_EQ(a.get_common_prefix(b), 0u);
}

TEST(ServerTokens, GetCommonPrefix_BoundedByShortestSequence) {
    llama_tokens t1 = {1, 2, 3, 4, 5};
    llama_tokens t2 = {1, 2, 3};
    server_tokens a(t1, false);
    server_tokens b(t2, false);

    EXPECT_EQ(a.get_common_prefix(b), 3u);
}

TEST(ServerTokens, GetCommonPrefix_BothEmpty_ReturnsZero) {
    server_tokens a;
    server_tokens b;

    EXPECT_EQ(a.get_common_prefix(b), 0u);
}

TEST(ServerTokens, Clear_RemovesAllTokens) {
    llama_tokens toks = {1, 2, 3};
    server_tokens st(toks, false);

    st.clear();

    EXPECT_TRUE(st.empty());
    EXPECT_EQ(st.size(), 0u);
}

TEST(ServerTokens, MoveConstruct_TransfersOwnership) {
    llama_tokens toks = {1, 2, 3};
    server_tokens original(toks, false);

    server_tokens moved(std::move(original));

    EXPECT_EQ(moved.size(), 3u);
    EXPECT_EQ(moved[0], 1);
    EXPECT_EQ(moved[2], 3);
}

TEST(ServerTokens, MoveAssign_TransfersOwnership) {
    llama_tokens toks = {10, 20};
    server_tokens a(toks, false);
    server_tokens b;

    b = std::move(a);

    EXPECT_EQ(b.size(), 2u);
    EXPECT_EQ(b[0], 10);
    EXPECT_EQ(b[1], 20);
}

TEST(ServerTokens, CopyIsDeleted) {
    // Compile-time assertion: copying must be disabled to prevent
    // accidental shallow copies of the chunk map.
    static_assert(!std::is_copy_constructible<server_tokens>::value, "server_tokens must not be copy-constructible");
    static_assert(!std::is_copy_assignable<server_tokens>::value, "server_tokens must not be copy-assignable");
    SUCCEED();
}

TEST(ServerTokens, MoveIsAllowed) {
    static_assert(std::is_move_constructible<server_tokens>::value, "server_tokens must be move-constructible");
    static_assert(std::is_move_assignable<server_tokens>::value, "server_tokens must be move-assignable");
    SUCCEED();
}

TEST(ServerTokens, Str_ContainsTokensLabel) {
    llama_tokens toks = {1, 2, 3};
    server_tokens st(toks, false);

    const std::string s = st.str();
    EXPECT_FALSE(s.empty());
    EXPECT_NE(s.find("tokens"), std::string::npos);
}

// pos_next / size_up_to_pos — text-only path (has_mtmd=false).
// In the non-multimodal path, positions are 1-to-1 with token indices.

TEST(ServerTokens, PosNext_DefaultAll_ReturnsSize) {
    llama_tokens toks = {10, 20, 30};
    server_tokens st(toks, false);
    // pos_next(-1) == total positions == tokens.size()
    EXPECT_EQ(st.pos_next(-1), static_cast<llama_pos>(3));
}

TEST(ServerTokens, PosNext_ExactN_ReturnsN) {
    llama_tokens toks = {1, 2, 3, 4, 5};
    server_tokens st(toks, false);
    EXPECT_EQ(st.pos_next(2), static_cast<llama_pos>(2));
    EXPECT_EQ(st.pos_next(5), static_cast<llama_pos>(5));
}

TEST(ServerTokens, PosNext_EmptyTokens_ReturnsZero) {
    server_tokens st;
    EXPECT_EQ(st.pos_next(-1), static_cast<llama_pos>(0));
}

TEST(ServerTokens, SizeUpToPos_LessThanSize_ReturnsPos) {
    llama_tokens toks = {1, 2, 3, 4};
    server_tokens st(toks, false);
    // max_pos < tokens.size() → clamp to max_pos
    EXPECT_EQ(st.size_up_to_pos(2), 2u);
}

TEST(ServerTokens, SizeUpToPos_BeyondSize_ReturnsSize) {
    llama_tokens toks = {1, 2, 3};
    server_tokens st(toks, false);
    EXPECT_EQ(st.size_up_to_pos(100), 3u);
}

TEST(ServerTokens, SizeUpToPos_Zero_ReturnsZero) {
    llama_tokens toks = {1, 2, 3};
    server_tokens st(toks, false);
    EXPECT_EQ(st.size_up_to_pos(0), 0u);
}

// ============================================================
// json_value utility
// ============================================================

TEST(JsonValue, MissingKey_ReturnsDefault) {
    const json body = json::object();
    EXPECT_EQ(json_value(body, "missing", 42), 42);
}

TEST(JsonValue, NullValue_ReturnsDefault) {
    const json body = {{"key", nullptr}};
    EXPECT_EQ(json_value(body, "key", 99), 99);
}

TEST(JsonValue, PresentKey_ReturnsValue) {
    const json body = {{"temperature", 0.8}};
    EXPECT_DOUBLE_EQ(json_value(body, "temperature", 1.0), 0.8);
}

TEST(JsonValue, StringValue) {
    const json body = {{"model", "llama3"}};
    EXPECT_EQ(json_value(body, "model", std::string("default")), std::string("llama3"));
}

TEST(JsonValue, BoolValue) {
    const json body = {{"stream", true}};
    EXPECT_EQ(json_value(body, "stream", false), true);
}

// ============================================================
// json_is_array_of_numbers / json_is_array_of_mixed
// ============================================================

TEST(JsonArrayChecks, ArrayOfIntegers_IsNumbers) { EXPECT_TRUE(json_is_array_of_numbers(json::array({1, 2, 3}))); }

TEST(JsonArrayChecks, EmptyArray_IsNumbers) { EXPECT_TRUE(json_is_array_of_numbers(json::array())); }

TEST(JsonArrayChecks, ArrayWithString_NotNumbers) {
    EXPECT_FALSE(json_is_array_of_numbers(json::array({1, "hello", 3})));
}

TEST(JsonArrayChecks, NonArray_NotNumbers) {
    EXPECT_FALSE(json_is_array_of_numbers(json("just a string")));
    EXPECT_FALSE(json_is_array_of_numbers(json(42)));
}

TEST(JsonArrayChecks, MixedNumbersAndStrings_IsMixed) {
    EXPECT_TRUE(json_is_array_of_mixed_numbers_strings(json::array({1, "hello", 3})));
}

TEST(JsonArrayChecks, OnlyNumbers_NotMixed) {
    EXPECT_FALSE(json_is_array_of_mixed_numbers_strings(json::array({1, 2, 3})));
}

TEST(JsonArrayChecks, OnlyStrings_NotMixed) {
    EXPECT_FALSE(json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
}

TEST(JsonArrayChecks, EmptyArray_NotMixed) { EXPECT_FALSE(json_is_array_of_mixed_numbers_strings(json::array())); }

// json_is_array_and_contains_numbers
//   Returns true when the input is an array that has at least one integer
//   element; returns false for a string-only array, an empty array, or a
//   non-array value.

TEST(JsonArrayChecks, ArrayWithNumber_ContainsNumbers) {
    EXPECT_TRUE(json_is_array_and_contains_numbers(json::array({1, "hello"})));
}

TEST(JsonArrayChecks, ArrayOnlyStrings_NotContainsNumbers) {
    EXPECT_FALSE(json_is_array_and_contains_numbers(json::array({"a", "b"})));
}

TEST(JsonArrayChecks, EmptyArray_NotContainsNumbers) {
    EXPECT_FALSE(json_is_array_and_contains_numbers(json::array()));
}

TEST(JsonArrayChecks, NonArray_NotContainsNumbers) { EXPECT_FALSE(json_is_array_and_contains_numbers(json(42))); }

// ============================================================
// validate_utf8, is_valid_utf8 and token_piece_value over one set of inputs
//   validate_utf8 and is_valid_utf8 are pure logic, no llama.cpp deps;
//   token_piece_value builds the "piece" field in handleTokenize:
//   valid UTF-8 → JSON string; invalid UTF-8 → JSON byte array.
// ============================================================

namespace {

struct utf8_case {
    const char *name;
    const char *bytes;
    bool valid;
    long valid_prefix; // what validate_utf8 answers, -1 = not asserted
    bool cut_off;      // validate_utf8 answers less than the whole input
};

const utf8_case UTF8_CASES[] = {
    {"Ascii", "hello", true, 5, false},
    {"Empty", "", true, 0, false},
    {"TwoByte", "\xC3\xA9", true, 2, false},                                // "é"
    {"TruncatedTwoByteAfterAscii", "ab\xC3", false, -1, true},              // only the lead byte of "é"
    {"ThreeByte", "\xE2\x82\xAC", true, 3, false},                          // "€"
    {"FourByte", "\xF0\x9F\x98\x80", true, 4, false},                       // 😀
    {"TruncatedFourByte", "\xF0\x9F\x98", false, -1, true},                 // missing the last continuation byte
    {"MixedAsciiAndMultiByte", "a\xC3\xA9", true, 3, false},                // "aé"
    {"AsciiWithPunctuation", "Hello, World!", true, -1, false},             //
    {"InvalidLeadBytes", "\xFF\xFF", false, -1, false},                     // 0xFF is never valid in UTF-8
    {"TruncatedTwoByte", "\xC3", false, -1, false},                         // missing continuation byte
    {"TruncatedThreeByte", "\xE2\x82", false, -1, false},                   // missing final byte
    {"MixedAsciiAndMultiByteSentence", "Hello \xC3\xA9!", true, -1, false}, // "Hello é!"
    {"InvalidLeadByte", "\xFF", false, -1, false},                          //
};

class Utf8Input : public ::testing::TestWithParam<utf8_case> {};

} // namespace

TEST_P(Utf8Input, IsValidValidatePrefixAndTokenPieceAgree) {
    const utf8_case &c = GetParam();
    const std::string s = c.bytes;
    EXPECT_EQ(is_valid_utf8(s), c.valid);
    if (c.valid_prefix >= 0) {
        EXPECT_EQ(validate_utf8(s), static_cast<size_t>(c.valid_prefix));
    }
    if (c.cut_off) {
        EXPECT_LT(validate_utf8(s), s.size());
    }
    const json j = token_piece_value(s);
    if (c.valid) {
        EXPECT_TRUE(j.is_string());
        EXPECT_EQ(j.get<std::string>(), s);
    } else {
        EXPECT_TRUE(j.is_array());
        ASSERT_EQ(j.size(), s.size());
        for (size_t i = 0; i < s.size(); i++) {
            EXPECT_EQ(j[i].get<int>(), static_cast<unsigned char>(s[i])) << "byte " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Utf8, Utf8Input, ::testing::ValuesIn(UTF8_CASES),
                         [](const ::testing::TestParamInfo<utf8_case> &info) { return std::string(info.param.name); });

// ============================================================
// json_get_nested_values
//   Pure recursive path extractor; paths delimited by '/'.
// ============================================================

TEST(JsonGetNestedValues, SimpleKey_ExtractsValue) {
    const json js = {{"a", 42}, {"b", "hello"}};
    const json res = json_get_nested_values({"a"}, js);
    ASSERT_TRUE(res.contains("a"));
    EXPECT_EQ(res.at("a").get<int>(), 42);
    EXPECT_FALSE(res.contains("b")); // only requested key
}

TEST(JsonGetNestedValues, NestedPath_ExtractsDeepValue) {
    const json js = {{"outer", {{"inner", 7}}}};
    const json res = json_get_nested_values({"outer/inner"}, js);
    ASSERT_TRUE(res.contains("outer/inner"));
    EXPECT_EQ(res.at("outer/inner").get<int>(), 7);
}

TEST(JsonGetNestedValues, MissingPath_Skipped) {
    const json js = {{"x", 1}};
    const json res = json_get_nested_values({"x", "y/z"}, js);
    EXPECT_TRUE(res.contains("x"));
    EXPECT_FALSE(res.contains("y/z"));
}

TEST(JsonGetNestedValues, MultiplePaths_AllExtracted) {
    const json js = {{"a", 1}, {"b", {{"c", 2}}}};
    const json res = json_get_nested_values({"a", "b/c"}, js);
    EXPECT_EQ(res.at("a").get<int>(), 1);
    EXPECT_EQ(res.at("b/c").get<int>(), 2);
}

TEST(JsonGetNestedValues, EmptyPaths_ReturnsEmptyObject) {
    const json js = {{"a", 1}};
    const json res = json_get_nested_values({}, js);
    EXPECT_TRUE(res.is_object());
    EXPECT_TRUE(res.empty());
}

// ============================================================
// oaicompat_completion_params_parse
//   Model-free JSON parameter validation for /completions.
// ============================================================

TEST(OaicompatCompletionParams, MissingPrompt_Throws) {
    const json body = {{"max_tokens", 50}};
    EXPECT_THROW(oaicompat_completion_params_parse(body), std::runtime_error);
}

TEST(OaicompatCompletionParams, StopString_NormalizedToArray) {
    const json body = {{"prompt", "hello"}, {"stop", "STOP"}};
    const json res = oaicompat_completion_params_parse(body);
    ASSERT_TRUE(res.contains("stop"));
    ASSERT_TRUE(res.at("stop").is_array());
    EXPECT_EQ(res.at("stop").size(), 1u);
    EXPECT_EQ(res.at("stop")[0].get<std::string>(), "STOP");
}

TEST(OaicompatCompletionParams, StopArray_PassedThrough) {
    const json body = {{"prompt", "hi"}, {"stop", json::array({"A", "B"})}};
    const json res = oaicompat_completion_params_parse(body);
    ASSERT_TRUE(res.at("stop").is_array());
    EXPECT_EQ(res.at("stop").size(), 2u);
}

TEST(OaicompatCompletionParams, NNotOne_PassedThrough) {
    // upstream oaicompat_completion_params_parse no longer rejects n > 1;
    // the value is forwarded to llama_params like any other field
    const json body = {{"prompt", "hi"}, {"n", 3}};
    EXPECT_NO_THROW(oaicompat_completion_params_parse(body));
}

TEST(OaicompatCompletionParams, NEqualsOne_OK) {
    const json body = {{"prompt", "hi"}, {"n", 1}};
    EXPECT_NO_THROW(oaicompat_completion_params_parse(body));
}

TEST(OaicompatCompletionParams, EchoTrue_Throws) {
    const json body = {{"prompt", "hi"}, {"echo", true}};
    EXPECT_THROW(oaicompat_completion_params_parse(body), std::runtime_error);
}

TEST(OaicompatCompletionParams, UnsupportedParam_BestOf_Throws) {
    const json body = {{"prompt", "hi"}, {"best_of", 3}};
    EXPECT_THROW(oaicompat_completion_params_parse(body), std::runtime_error);
}

TEST(OaicompatCompletionParams, UnsupportedParam_Suffix_Throws) {
    const json body = {{"prompt", "hi"}, {"suffix", "end"}};
    EXPECT_THROW(oaicompat_completion_params_parse(body), std::runtime_error);
}

TEST(OaicompatCompletionParams, ValidParams_PassedThrough) {
    const json body = {{"prompt", "hello"}, {"max_tokens", 64}, {"temperature", 0.8}};
    const json res = oaicompat_completion_params_parse(body);
    EXPECT_EQ(res.at("prompt").get<std::string>(), "hello");
    EXPECT_EQ(res.at("max_tokens").get<int>(), 64);
    EXPECT_DOUBLE_EQ(res.at("temperature").get<double>(), 0.8);
}

TEST(OaicompatCompletionParams, NPredictOverridesByMaxTokens) {
    // When both max_tokens and n_predict are in body, n_predict wins (special-cased copy)
    const json body = {{"prompt", "hi"}, {"max_tokens", 10}, {"n_predict", 99}};
    const json res = oaicompat_completion_params_parse(body);
    // n_predict should be present at its given value
    EXPECT_EQ(res.at("n_predict").get<int>(), 99);
}

// ============================================================
// format_embeddings_response_oaicompat
//   Pure JSON response formatter — no model required.
// ============================================================

namespace {
json make_embedding_elem(const std::vector<float> &vec, int tokens = 4) {
    return json{{"embedding", vec}, {"tokens_evaluated", tokens}};
}
} // namespace

TEST(FormatEmbeddingsResponse, SingleEmbedding_Fields) {
    const json request = {{"model", "test-model"}};
    const json embeddings = json::array({make_embedding_elem({0.1f, 0.2f, 0.3f})});
    const json res = format_embeddings_response_oaicompat(
        request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)), embeddings);
    EXPECT_EQ(res.at("object").get<std::string>(), "list");
    EXPECT_EQ(res.at("model").get<std::string>(), "test-model");
    EXPECT_EQ(res.at("data").size(), 1u);
    EXPECT_EQ(res.at("data")[0].at("index").get<int>(), 0);
    EXPECT_EQ(res.at("data")[0].at("object").get<std::string>(), "embedding");
}

TEST(FormatEmbeddingsResponse, TokensAccumulated) {
    const json request = {};
    const json embeddings = json::array({make_embedding_elem({1.0f}, 3), make_embedding_elem({2.0f}, 7)});
    const json res = format_embeddings_response_oaicompat(
        request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)), embeddings);
    EXPECT_EQ(res.at("usage").at("prompt_tokens").get<int>(), 10);
    EXPECT_EQ(res.at("usage").at("total_tokens").get<int>(), 10);
}

TEST(FormatEmbeddingsResponse, MultipleEmbeddings_IndicesIncrement) {
    const json request = {};
    const json embeddings = json::array({
        make_embedding_elem({0.1f}),
        make_embedding_elem({0.2f}),
        make_embedding_elem({0.3f}),
    });
    const json res = format_embeddings_response_oaicompat(
        request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)), embeddings);
    EXPECT_EQ(res.at("data").size(), 3u);
    EXPECT_EQ(res.at("data")[0].at("index").get<int>(), 0);
    EXPECT_EQ(res.at("data")[1].at("index").get<int>(), 1);
    EXPECT_EQ(res.at("data")[2].at("index").get<int>(), 2);
}

TEST(FormatEmbeddingsResponse, Base64Format_EncodingFormatField) {
    const json request = {};
    const json embeddings = json::array({make_embedding_elem({1.0f, 0.0f})});
    const json res = format_embeddings_response_oaicompat(
        request, json_value(request, "model", std::string(DEFAULT_OAICOMPAT_MODEL)), embeddings, /*use_base64=*/true);
    const json &elem = res.at("data")[0];
    EXPECT_TRUE(elem.contains("encoding_format"));
    EXPECT_EQ(elem.at("encoding_format").get<std::string>(), "base64");
    // embedding value should be a string (base64), not an array
    EXPECT_TRUE(elem.at("embedding").is_string());
}

// The bytes of a base64 embedding are OpenAI's: little-endian float32, on every host (TODO X2-2: a memcpy
// sent big-endian floats from the s390x jar). 1.0f is 0x3F800000, -2.0f 0xC0000000.
TEST(FormatEmbeddingsResponse, Base64Format_IsLittleEndianFloat32OnEveryHost) {
    const json embeddings = json::array({make_embedding_elem({1.0f, -2.0f})});
    const json res = format_embeddings_response_oaicompat(json::object(), "m", embeddings, /*use_base64=*/true);
    const std::string bytes = base64::decode(res.at("data")[0].at("embedding").get<std::string>());
    const std::string expected("\x00\x00\x80\x3F\x00\x00\x00\xC0", 8);
    EXPECT_EQ(bytes, expected);
}

// PCM16 on the wire (realtime audio, /tts pcm16) is little-endian on every host (TODO X2-2).
TEST(PcmF32ToS16, IsLittleEndianOnEveryHost) {
    const float samples[] = {0.5f, -0.5f, 1.0f, -2.0f};
    // 0.5 -> 16384 = 0x4000, -0.5 -> -16384 = 0xC000, 1 -> 32767 = 0x7FFF, -2 clamped -> -32767 = 0x8001
    const std::string expected("\x00\x40\x00\xC0\xFF\x7F\x01\x80", 8);
    EXPECT_EQ(pcm_f32_to_s16(samples, 4), expected);
}

// ============================================================
// format_tokenizer_response / format_detokenized_response
//   Tiny response formatters — pure data wrappers.
// ============================================================

TEST(FormatTokenizerResponse, WrapsInTokensKey) {
    const json tokens = json::array({1, 2, 3});
    const json res = format_tokenizer_response(tokens);
    ASSERT_TRUE(res.contains("tokens"));
    EXPECT_EQ(res.at("tokens"), tokens);
}

TEST(FormatDetokenizedResponse, WrapsInContentKey) {
    const json res = format_detokenized_response("hello world");
    ASSERT_TRUE(res.contains("content"));
    EXPECT_EQ(res.at("content").get<std::string>(), "hello world");
}

TEST(FormatDetokenizedResponse, EmptyString) {
    const json res = format_detokenized_response("");
    EXPECT_EQ(res.at("content").get<std::string>(), "");
}

// ============================================================
// safe_json_to_str
//   Converts JSON to compact string, replacing un-serialisable
//   values (e.g. invalid UTF-8) instead of throwing.
// ============================================================

TEST(SafeJsonToStr, NormalJson_ProducesCompactString) {
    const json j = {{"key", "value"}, {"n", 3}};
    const std::string s = safe_json_to_str(j);
    EXPECT_FALSE(s.empty());
    // compact — no newlines
    EXPECT_EQ(s.find('\n'), std::string::npos);
}

TEST(SafeJsonToStr, EmptyObject_ProducesEmptyBraces) { EXPECT_EQ(safe_json_to_str(json::object()), "{}"); }

TEST(SafeJsonToStr, ArrayValue_Roundtrips) {
    const json j = json::array({1, 2, 3});
    EXPECT_EQ(safe_json_to_str(j), "[1,2,3]");
}

TEST(SafeJsonToStr, InvalidUtf8InString_DoesNotThrow) {
    // nlohmann json with error_handler_t::replace should not throw for bad bytes
    const json j = json{{"bad", "\xFF\xFE invalid"}};
    EXPECT_NO_THROW(safe_json_to_str(j));
}

// ============================================================
// oaicompat_chat_params_parse — early validation throws
//   These all fire BEFORE the chat session is built (llama.cpp b11531, #30210:
//   the function takes the vocab and returns a common_chat_session), so
//   opt.tmpls and the vocab can remain nullptr safely.
// ============================================================

namespace {
// The new signature with a throwaway session and no vocab -- every test below throws before
// either is touched.
json parse_chat_params(json &body, const server_chat_params &opt, std::vector<raw_buffer> &files) {
    common_chat_session session;
    return oaicompat_chat_params_parse(nullptr, body, opt, files, session);
}

server_chat_params make_no_jinja_opts() {
    server_chat_params opt{}; // the bool members without a default are read by the parse
    opt.use_jinja = false;
    // tmpls: shared_ptr default-constructs to nullptr — no explicit set needed
    return opt;
}

// The parse of `body` under `opt` is refused before the chat session is built.
void expect_refused(json body, const server_chat_params &opt = make_no_jinja_opts()) {
    std::vector<raw_buffer> files;
    EXPECT_THROW(parse_chat_params(body, opt, files), std::exception);
}
} // namespace

TEST(OaicompatChatParams, MissingMessages_Throws) {
    json body = {{"model", "x"}};
    expect_refused(body);
}

TEST(OaicompatChatParams, MessagesNotArray_Throws) {
    json body = {{"messages", "not-an-array"}};
    expect_refused(body);
}

TEST(OaicompatChatParams, NonAssistantMissingContent_Throws) {
    // user message with no "content" field
    json body = {{"messages", json::array({{{"role", "user"}}})}};
    expect_refused(body);
}

TEST(OaicompatChatParams, AssistantMissingBothContentAndToolCalls_Throws) {
    // assistant message must have content OR tool_calls
    json body = {{"messages", json::array({{{"role", "assistant"}}})}};
    expect_refused(body);
}

TEST(OaicompatChatParams, ToolsWithoutJinja_Throws) {
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                 {"tools", json::array({{{"type", "function"}}})}};
    expect_refused(body);
}

TEST(OaicompatChatParams, NonAutoToolChoiceWithoutJinja_Throws) {
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"tool_choice", "none"}};
    expect_refused(body);
}

TEST(OaicompatChatParams, GrammarAndJsonSchema_Throws) {
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                 {"grammar", "root ::= [a-z]+"},
                 {"json_schema", {{"type", "object"}}}};
    expect_refused(body);
}

TEST(OaicompatChatParams, InvalidResponseFormatType_Throws) {
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                 {"response_format", {{"type", "invalid_type"}}}};
    expect_refused(body);
}

TEST(OaicompatChatParams, ContentPartTypeUnsupported_Throws) {
    json body = {{"messages", json::array({{{"role", "user"},
                                            {"content", json::array({{{"type", "video_url"}, {"url", "x"}}})}}})}};
    expect_refused(body);
}

TEST(OaicompatChatParams, ImageUrlWithoutAllowImage_Throws) {
    json body = {
        {"messages",
         json::array({{{"role", "user"},
                       {"content", json::array({{{"type", "image_url"},
                                                 {"image_url", {{"url", "data:image/png;base64,abc"}}}}})}}})}};
    server_chat_params opt = make_no_jinja_opts();
    opt.allow_image = false;
    expect_refused(body, opt);
}

TEST(OaicompatChatParams, ContentNotStringOrArray_Throws) {
    // content is an integer — not allowed
    json body = {{"messages", json::array({{{"role", "user"}, {"content", 42}}})}};
    expect_refused(body);
}

// ============================================================
// are_lora_equal
//   Pure data-structure helper; no model needed.
// ============================================================

namespace {
common_adapter_lora_info make_lora(float scale, struct llama_adapter_lora *ptr = nullptr) {
    common_adapter_lora_info info;
    info.scale = scale;
    info.ptr = ptr;
    return info;
}
} // namespace

TEST(AreLoraEqual, BothEmpty_AreEqual) { EXPECT_TRUE(are_lora_equal({}, {})); }

TEST(AreLoraEqual, DifferentSizes_NotEqual) { EXPECT_FALSE(are_lora_equal({make_lora(1.0f)}, {})); }

TEST(AreLoraEqual, SameScaleNullPtr_AreEqual) { EXPECT_TRUE(are_lora_equal({make_lora(0.5f)}, {make_lora(0.5f)})); }

TEST(AreLoraEqual, DifferentScale_NotEqual) { EXPECT_FALSE(are_lora_equal({make_lora(0.5f)}, {make_lora(1.0f)})); }

TEST(AreLoraEqual, DifferentPtr_NotEqual) {
    int dummy = 0;
    auto *p = reinterpret_cast<struct llama_adapter_lora *>(&dummy);
    EXPECT_FALSE(are_lora_equal({make_lora(1.0f, p)}, {make_lora(1.0f, nullptr)}));
}

TEST(AreLoraEqual, PathDifference_Ignored) {
    common_adapter_lora_info a = make_lora(1.0f);
    common_adapter_lora_info b = make_lora(1.0f);
    a.path = "model_a.gguf";
    b.path = "model_b.gguf";
    // path is explicitly not checked in are_lora_equal
    EXPECT_TRUE(are_lora_equal({a}, {b}));
}

// ============================================================
// parse_lora_request
//   Parses the POST /lora-adapters body shape [{id, scale}, ...]
//   into the id -> scale map consumed by SERVER_TASK_TYPE_SET_LORA
//   (also the wire format of LlamaModel.setLoraAdapters).
// ============================================================

TEST(ParseLoraRequest, EmptyArray_ReturnsEmptyMap) {
    const auto result = parse_lora_request(json::array());
    EXPECT_TRUE(result.empty());
}

TEST(ParseLoraRequest, SingleEntry_MapsIdToScale) {
    const json body = json::array({{{"id", 0}, {"scale", 0.5f}}});
    const auto result = parse_lora_request(body);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_FLOAT_EQ(result.at(0), 0.5f);
}

TEST(ParseLoraRequest, MultipleEntries_AllMapped) {
    const json body = json::array({{{"id", 0}, {"scale", 1.0f}}, {{"id", 2}, {"scale", 0.25f}}});
    const auto result = parse_lora_request(body);
    ASSERT_EQ(result.size(), 2u);
    EXPECT_FLOAT_EQ(result.at(0), 1.0f);
    EXPECT_FLOAT_EQ(result.at(2), 0.25f);
}

TEST(ParseLoraRequest, MissingId_DefaultsToMinusOne) {
    const json body = json::array({{{"scale", 0.75f}}});
    const auto result = parse_lora_request(body);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_FLOAT_EQ(result.at(-1), 0.75f);
}

TEST(ParseLoraRequest, MissingScale_DefaultsToZero) {
    const json body = json::array({{{"id", 1}}});
    const auto result = parse_lora_request(body);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_FLOAT_EQ(result.at(1), 0.0f);
}

TEST(ParseLoraRequest, DuplicateId_LastWins) {
    const json body = json::array({{{"id", 0}, {"scale", 0.1f}}, {{"id", 0}, {"scale", 0.9f}}});
    const auto result = parse_lora_request(body);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_FLOAT_EQ(result.at(0), 0.9f);
}

// ============================================================
// format_oai_sse
//   Produces "data: <json>\n\n" RFC 8895 lines.
//   When given a JSON array, each element becomes a separate event.
// ============================================================

TEST(FormatOaiSse, SingleObject_ProducesOneLine) {
    const json j = {{"content", "hello"}};
    const std::string s = format_oai_sse(j);
    EXPECT_EQ(s.rfind("data: ", 0), 0u); // starts with "data: "
    EXPECT_NE(s.find("\"content\""), std::string::npos);
    EXPECT_EQ(s.substr(s.size() - 2), "\n\n");
}

TEST(FormatOaiSse, Array_ProducesMultipleEvents) {
    const json arr = json::array({{{"a", 1}}, {{"b", 2}}});
    const std::string s = format_oai_sse(arr);
    // Each element generates one "data: ... \n\n"
    size_t count = 0;
    size_t pos = 0;
    while ((pos = s.find("data: ", pos)) != std::string::npos) {
        ++count;
        ++pos;
    }
    EXPECT_EQ(count, 2u);
}

TEST(FormatOaiSse, StringValue_DoesNotThrow) { EXPECT_NO_THROW(format_oai_sse(json("done"))); }

// ============================================================
// format_oai_resp_sse
//   Each event object must have "event" and "data" fields;
//   the output is "event: <name>\ndata: <json>\n\n".
// ============================================================

TEST(FormatOaiRespSse, SingleEvent_HasEventAndDataLines) {
    const json ev = {{"event", "response.text.delta"}, {"data", {{"text", "hi"}}}};
    const std::string s = format_oai_resp_sse(ev);
    EXPECT_NE(s.find("event: response.text.delta\n"), std::string::npos);
    EXPECT_NE(s.find("data: "), std::string::npos);
    EXPECT_EQ(s.substr(s.size() - 2), "\n\n");
}

TEST(FormatOaiRespSse, Array_ProducesMultipleEventBlocks) {
    const json arr =
        json::array({{{"event", "e1"}, {"data", json::object()}}, {{"event", "e2"}, {"data", json::object()}}});
    const std::string s = format_oai_resp_sse(arr);
    EXPECT_NE(s.find("event: e1"), std::string::npos);
    EXPECT_NE(s.find("event: e2"), std::string::npos);
}

// ============================================================
// format_anthropic_sse
//   Two branches: object with both "event"+"data" → labelled event;
//   object without those fields → bare "data: <json>\n\n".
// ============================================================

TEST(FormatAnthropicSse, WithEventAndData_ProducesLabelledEvent) {
    const json ev = {{"event", "content_block_delta"}, {"data", {{"type", "delta"}}}};
    const std::string s = format_anthropic_sse(ev);
    EXPECT_NE(s.find("event: content_block_delta\n"), std::string::npos);
    EXPECT_NE(s.find("data: "), std::string::npos);
}

TEST(FormatAnthropicSse, WithoutEventField_BareLine) {
    const json ev = {{"type", "ping"}};
    const std::string s = format_anthropic_sse(ev);
    // No "event:" line — just a bare data line
    EXPECT_EQ(s.find("event:"), std::string::npos);
    EXPECT_NE(s.find("data: "), std::string::npos);
}

TEST(FormatAnthropicSse, Array_EachElementDispatchedCorrectly) {
    const json arr = json::array({{{"event", "ping"}, {"data", json::object()}}, {{"type", "bare"}}});
    const std::string s = format_anthropic_sse(arr);
    EXPECT_NE(s.find("event: ping"), std::string::npos);
    // second element is bare
    EXPECT_EQ(s.find("event: bare"), std::string::npos);
}

// ============================================================
// common_chat_parse — the content-only path over malformed UTF-8
//
//   Pins upstream #29161 (first tagged b11063), which replaced this
//   project's former patches/0011. The server parses *every* completion
//   through common_chat_parse(); with no chat parser configured that is
//   the content-only fallback (`content(rest()) + end()`), whose scan is
//   common_peg_until_parser. Before b11069 that scan tolerated an
//   INCOMPLETE trailing UTF-8 sequence in lenient mode (and
//   common_chat_peg_parse always parses leniently) but hard-failed on an
//   INVALID byte, which turned a generation that finished normally into
//   an HTTP 500 — "The model produced output that does not match the
//   expected Content-only format" — for output the model really did
//   produce. Patch 0011 kept the text up to the bad byte; upstream went
//   further: the until-parser now consumes the undecodable run, records
//   it on the AST node, and common_chat_peg_mapper emits the node's
//   sanitized_text(), so every invalid run becomes exactly one U+FFFD
//   (the "maximal subpart" rule) and the text after it survives.
//
//   These tests are the runnable half of that guard: if a llama.cpp bump
//   reverts to failing, or changes the replacement contract, they go red
//   here rather than in a model-backed Java integration test on one
//   platform.
// ============================================================

namespace {

// Parse `raw` exactly the way the server parses a finished completion with no
// chat parser configured: default params (format = content-only, empty parser),
// is_partial = false.
std::string parse_content_only(const std::string &raw) {
    const common_chat_parser_params params;
    return common_chat_parse(common_chat_input(raw), /*is_partial=*/false, params).content;
}

// U+FFFD REPLACEMENT CHARACTER, the byte sequence upstream substitutes for
// each undecodable run.
constexpr const char *REPLACEMENT = "\xEF\xBF\xBD";

} // namespace

TEST(ContentOnlyParseUtf8, ValidMultiByteContent_SurvivesByteForByte) {
    const std::string in = "Hello \xE4\xB8\x96\xE7\x95\x8C \xF0\x9F\x98\x80!";
    EXPECT_EQ(parse_content_only(in), in);
}

TEST(ContentOnlyParseUtf8, LoneContinuationByte_ReplacedAndTextAfterItKept) {
    // The failure that reached CI: a stray continuation byte in the middle of
    // the generated text made the whole request 500. Upstream now replaces the
    // byte and keeps everything after it (patch 0011 used to stop at "Hello").
    std::string content;
    EXPECT_NO_THROW(content = parse_content_only(std::string("Hello\x80World")));
    EXPECT_EQ(content, std::string("Hello") + REPLACEMENT + "World");
}

TEST(ContentOnlyParseUtf8, TruncatedSequenceFollowedByMoreBytes_ReplacedOnce) {
    // \xE4\xB8 is a valid two-byte prefix of a three-byte sequence; the 'c'
    // that follows is not a continuation byte. The whole prefix is one
    // undecodable run, so it becomes a single U+FFFD, not two.
    std::string content;
    EXPECT_NO_THROW(content = parse_content_only(std::string("ab\xE4\xB8") + "cd"));
    EXPECT_EQ(content, std::string("ab") + REPLACEMENT + "cd");
}

TEST(ContentOnlyParseUtf8, InvalidLeadByte_ReplacedAndTextAfterItKept) {
    std::string content;
    EXPECT_NO_THROW(content = parse_content_only(std::string("abc\xFF") + "d"));
    EXPECT_EQ(content, std::string("abc") + REPLACEMENT + "d");
}

TEST(ContentOnlyParseUtf8, TwoAdjacentInvalidBytes_ReplacedOneEach) {
    // Two lone bytes are two runs of length one, hence two replacements —
    // pins the run boundary rather than a single "something was replaced".
    std::string content;
    EXPECT_NO_THROW(content = parse_content_only(std::string("Hello\xFF\xFE")));
    EXPECT_EQ(content, std::string("Hello") + REPLACEMENT + REPLACEMENT);
}

TEST(ContentOnlyParseUtf8, IncompleteTrailingSequence_DroppedNotReplaced) {
    // The one branch #29161 left alone: in lenient mode a sequence that is
    // still incomplete at the very end of the input is *withheld* (more bytes
    // may follow in a stream), not replaced. Pinned so the two malformed-UTF-8
    // branches cannot drift apart again.
    std::string content;
    EXPECT_NO_THROW(content = parse_content_only(std::string("abc\xE2\x82")));
    EXPECT_EQ(content, "abc");
}

// ============================================================
// Chat-template inputs shared by the tool-call parser tests below
// ============================================================

namespace {

// A tool of the name `name` with one argument `arg` of the JSON type `type`.
common_chat_tool tool_with_one_argument(const std::string &name, const std::string &arg, const std::string &type) {
    common_chat_tool tool;
    tool.name = name;
    tool.description = "a test tool";
    tool.parameters =
        R"({"type":"object","properties":{")" + arg + R"(":{"type":")" + type + R"("}},"required":[")" + arg + R"("]})";
    return tool;
}

// The inputs of a request with one user message `text` and `tools` under `choice`, rendered with jinja and the
// generation prompt; a caller sets what else its request carries.
common_chat_templates_inputs one_user_message(const std::vector<common_chat_tool> &tools,
                                              common_chat_tool_choice choice = COMMON_CHAT_TOOL_CHOICE_AUTO,
                                              const std::string &text = "Hey") {
    common_chat_msg user;
    user.role = "user";
    user.content = text;
    common_chat_templates_inputs inputs;
    inputs.messages = {user};
    inputs.tools = tools;
    inputs.tool_choice = choice;
    inputs.add_generation_prompt = true;
    inputs.use_jinja = true;
    return inputs;
}

// The chat parameters `tmpl` (with `bos`) renders for `inputs`.
common_chat_params apply_inputs(const std::string &tmpl, const std::string &bos,
                                const common_chat_templates_inputs &inputs) {
    common_chat_templates_ptr tmpls = common_chat_templates_init(nullptr, tmpl, bos);
    return common_chat_templates_apply(tmpls.get(), inputs);
}

// The chat parameters of a request with one user message and `tools` under `choice`.
common_chat_params params_with_tools(const std::string &tmpl, const std::string &bos,
                                     const std::vector<common_chat_tool> &tools, common_chat_tool_choice choice) {
    return apply_inputs(tmpl, bos, one_user_message(tools, choice));
}

// Parses `output` the way the server parses a finished answer under `params`.
common_chat_msg parse_answer(const common_chat_params &params, const std::string &output) {
    common_chat_parser_params parser_params(params);
    parser_params.parser = params.parser;
    return common_chat_parse(common_chat_input(output), /*is_partial=*/false, parser_params);
}

// The one tool call of `msg`, named `name` and, when `arguments` is given, with these arguments (compared as JSON);
// nullptr after the (fatal) failure that `msg` holds another number of calls.
const common_chat_tool_call *expect_one_call(const common_chat_msg &msg, const std::string &name,
                                             const char *arguments = nullptr) {
    bool one = false;
    [&] {
        ASSERT_EQ(msg.tool_calls.size(), 1u) << "content: " << msg.content;
        one = true;
    }();
    if (!one) {
        return nullptr;
    }
    const common_chat_tool_call &call = msg.tool_calls[0];
    EXPECT_EQ(call.name, name);
    if (arguments != nullptr) {
        EXPECT_EQ(json::parse(call.arguments), json::parse(arguments)) << call.arguments;
    }
    return &call;
}

} // namespace

// ============================================================
// Pythonic tool arguments with control characters (upstream #31937, b12480..b12490)
//
//   LFM2-style models write a tool call as Python, `[python(code='a<LF>b')]`, and
//   upstream converts the arguments to JSON (normalize_quotes_to_json). Until #31937
//   a raw control character inside a quoted argument was copied verbatim, so the
//   `arguments` string returned to the client was not JSON, and a request that sent
//   that history back failed. The template is LFM2-8B-A1B's chat template, read from the
//   fetched llama.cpp tree (models/templates/LFM2-8B-A1B.jinja, the one upstream's own test uses).
// ============================================================

namespace {

// Parses `output` the way the server parses a finished answer of an LFM2 model that was
// given the tool `python(code: string)`.
common_chat_msg parse_lfm2_answer(const std::string &output) {
    common_chat_tool python;
    python.name = "python";
    python.description = "an ipython interpreter";
    python.parameters = R"({"type":"object","properties":{"code":{"type":"string"}},"required":["code"]})";
    const std::string tmpl = jllama_test::upstream_template("LFM2-8B-A1B.jinja");
    EXPECT_FALSE(tmpl.empty()) << "the LFM2 template is not in the fetched llama.cpp tree";
    return parse_answer(
        apply_inputs(tmpl, "<|startoftext|>", one_user_message({python}, COMMON_CHAT_TOOL_CHOICE_AUTO, "run it")),
        output);
}

} // namespace

TEST(PythonicToolArguments, AnEscapedNewlineIsAlreadyValidJson) {
    // The control of the test below: the same call with the newline written as an escape.
    const common_chat_msg msg = parse_lfm2_answer("<|tool_call_start|>[python(code='a\\nb')]<|tool_call_end|>");
    ASSERT_EQ(msg.tool_calls.size(), 1u);
    EXPECT_EQ(msg.tool_calls[0].name, "python");
    const json args = json::parse(msg.tool_calls[0].arguments);
    EXPECT_EQ(args.at("code").get<std::string>(), "a\nb");
}

TEST(PythonicToolArguments, RawControlCharactersInAQuotedArgumentAreEscapedIntoValidJson) {
    for (const char *quote : {"'", "\""}) {
        const std::string raw = std::string("a\nb\tc\rd\x01") + "e";
        const std::string output =
            std::string("<|tool_call_start|>[python(code=") + quote + raw + quote + ")]<|tool_call_end|>";
        const common_chat_msg msg = parse_lfm2_answer(output);
        ASSERT_EQ(msg.tool_calls.size(), 1u) << "quote " << quote;
        const std::string &arguments = msg.tool_calls[0].arguments;
        for (char c : arguments) {
            EXPECT_GE(static_cast<unsigned char>(c), 0x20u)
                << "a raw control character reached the arguments: " << arguments;
        }
        json args;
        ASSERT_NO_THROW(args = json::parse(arguments)) << arguments;
        EXPECT_EQ(args.at("code").get<std::string>(), raw) << "quote " << quote;
    }
}

// ============================================================
// Lazy grammar for bare JSON tool calls (llama.cpp b12634, #32497)
// ============================================================

namespace {

// The chat parameters of a Llama 3.2 request that offers the tool `special_function(arg1: integer)`. The template
// is read from the fetched llama.cpp tree (models/templates/meta-llama-Llama-3.2-3B-Instruct.jinja, the one
// upstream's own test uses). Its tool calls are a bare {"name": ..., "parameters": ...} object: no start marker
// for a lazy grammar to wait for.
common_chat_params llama32_params_with_a_tool(common_chat_tool_choice choice) {
    common_chat_tool tool;
    tool.name = "special_function";
    tool.description = "I'm special";
    tool.parameters = R"({"type":"object","properties":{"arg1":{"type":"integer"}},"required":["arg1"]})";
    const std::string tmpl = jllama_test::upstream_template("meta-llama-Llama-3.2-3B-Instruct.jinja");
    EXPECT_FALSE(tmpl.empty()) << "the Llama 3.2 template is not in the fetched llama.cpp tree";
    return params_with_tools(tmpl, "<|begin_of_text|>", {tool}, choice);
}

} // namespace

TEST(LazyToolGrammar, BareJsonToolCallsGetALazyGrammarUnderToolChoiceAuto) {
    // Until b12634 a template whose calls have no start marker got no grammar at all with
    // tool_choice auto, so a Llama 3.x model was free to write a call the parser then could not read.
    // Now the grammar waits for the opening of the call object.
    const common_chat_params params = llama32_params_with_a_tool(COMMON_CHAT_TOOL_CHOICE_AUTO);
    ASSERT_FALSE(params.grammar.empty());
    EXPECT_TRUE(params.grammar_lazy);
    bool pattern = false;
    for (const common_grammar_trigger &trigger : params.grammar_triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN) {
            pattern = true;
            const std::regex re(trigger.value);
            EXPECT_TRUE(std::regex_search(std::string(R"({"name": "special_function")"), re)) << trigger.value;
            EXPECT_TRUE(std::regex_search(std::string(R"({"name":"special_function")"), re)) << trigger.value;
            EXPECT_FALSE(std::regex_search(std::string("Hello, world!"), re)) << trigger.value;
        }
    }
    EXPECT_TRUE(pattern) << "no pattern trigger for the bare JSON call";
}

TEST(LazyToolGrammar, BareJsonToolCallsAreStillParsed) {
    // The parser half was there before: the call is read from the bare object.
    const common_chat_msg msg = parse_answer(llama32_params_with_a_tool(COMMON_CHAT_TOOL_CHOICE_AUTO),
                                             R"({"name": "special_function", "parameters": {"arg1": 1}})");
    const common_chat_tool_call *call = expect_one_call(msg, "special_function");
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(json::parse(call->arguments).at("arg1").get<int>(), 1);
}

TEST(LazyToolGrammar, ToolChoiceNoneGetsNoGrammar) {
    const common_chat_params params = llama32_params_with_a_tool(COMMON_CHAT_TOOL_CHOICE_NONE);
    EXPECT_TRUE(params.grammar.empty()) << params.grammar;
}

// ============================================================
// LFM2.5-VL tool calls (llama.cpp b12645, #32843)
//
//   LFM2.5-VL's template lists the tools as `"List of tools: " + (tools | tojson)`, while the
//   detection of LFM2.5's parser looked for the text `List of tools: [`, so the template got
//   the generic parser, which neither reads Python literals (`True`, `None`) as JSON nor knows
//   the call markers. The template is LFM2.5-VL's, read from the fetched llama.cpp tree
//   (models/templates/LFM2.5-VL.jinja, the one upstream's own test uses).
// ============================================================

namespace {

common_chat_params lfm25_vl_params() {
    const std::string tmpl = jllama_test::upstream_template("LFM2.5-VL.jinja");
    EXPECT_FALSE(tmpl.empty()) << "the LFM2.5-VL template is not in the fetched llama.cpp tree";
    return params_with_tools(tmpl, "<|startoftext|>",
                             {tool_with_one_argument("toggle", "enabled", "boolean"),
                              tool_with_one_argument("set_config", "config", "object")},
                             COMMON_CHAT_TOOL_CHOICE_AUTO);
}

} // namespace

TEST(Lfm25VlToolCalls, APythonicCallIsReadWithItsPythonLiteralsAsJson) {
    const common_chat_params params = lfm25_vl_params();
    EXPECT_EQ(params.generation_prompt, "<|im_start|>assistant\n");

    const common_chat_msg toggle = parse_answer(params, "<|tool_call_start|>[toggle(enabled=True)]<|tool_call_end|>");
    ASSERT_NE(expect_one_call(toggle, "toggle", R"({"enabled": true})"), nullptr);
    EXPECT_EQ(toggle.content, "");

    const common_chat_msg config = parse_answer(
        params, R"(<|tool_call_start|>[set_config(config={"enabled": True, "note": None})]<|tool_call_end|>)");
    ASSERT_NE(expect_one_call(config, "set_config", R"({"config": {"enabled": true, "note": null}})"), nullptr);
}

TEST(Lfm25VlToolCalls, AMarkdownLinkStaysContent) {
    // The control: brackets that are no call do not become one.
    const std::string text = "Use this format: [link text](url). Example: [Wikipedia](https://www.wikipedia.org).";
    const common_chat_msg msg = parse_answer(lfm25_vl_params(), text);
    EXPECT_TRUE(msg.tool_calls.empty());
    EXPECT_EQ(msg.content, text);
}

// ============================================================
// Inkling tool calls take the name in the JSON (llama.cpp b12650, #32833)
//
//   An Inkling turn writes a call as `<|message_model|>NAME<|content_invoke_tool_json|>
//   {"name":"NAME","args":{...}}<|end_message|>`. Until b12650 the parser required NAME before
//   the token to be the name of an offered tool and the JSON to start with exactly that name,
//   so a call the research model writes without NAME, a NAME that differs from the JSON's, a
//   tool that was not offered and JSON with spaces were not read as calls. Now the call takes
//   the name in the JSON. The template is Inkling 2 Small's, read from the fetched llama.cpp tree
//   (models/templates/thinkingmachines-Inkling-2-Small.jinja, the one upstream's own test uses);
//   the model writes the first header itself.
// ============================================================

namespace {

const std::string INKLING_HEADER = "<|message_model|>";
const std::string INKLING_END = "<|end_message|>";

common_chat_params inkling_params(common_chat_tool_choice choice) {
    const std::string tmpl = jllama_test::upstream_template("thinkingmachines-Inkling-2-Small.jinja");
    EXPECT_FALSE(tmpl.empty()) << "the Inkling 2 template is not in the fetched llama.cpp tree";
    return params_with_tools(tmpl, "", {tool_with_one_argument("special_function", "arg1", "integer")}, choice);
}

} // namespace

TEST(InklingToolCalls, TextIsContentAndACallWithItsNameIsACall) {
    // The controls: what the parser read before, with the grammar upstream builds for the call.
    const common_chat_params params = inkling_params(COMMON_CHAT_TOOL_CHOICE_AUTO);
    EXPECT_FALSE(params.grammar.empty());

    const common_chat_msg text = parse_answer(params, INKLING_HEADER + "<|content_text|>Hello" + INKLING_END);
    EXPECT_TRUE(text.tool_calls.empty());
    EXPECT_EQ(text.content, "Hello");

    expect_one_call(
        parse_answer(
            params, INKLING_HEADER +
                        R"(special_function<|content_invoke_tool_json|>{"name":"special_function","args":{"arg1":1}})" +
                        INKLING_END),
        "special_function", R"({"arg1":1})");
}

TEST(InklingToolCalls, TheCallTakesTheNameInTheJson) {
    expect_one_call(
        parse_answer(inkling_params(COMMON_CHAT_TOOL_CHOICE_AUTO),
                     INKLING_HEADER +
                         R"(special<|content_invoke_tool_json|>{"name":"special_function","args":{"arg1":1}})" +
                         INKLING_END),
        "special_function", R"({"arg1":1})");
}

TEST(InklingToolCalls, ACallWithoutANameBeforeTheTokenIsReadUnderAutoAndRequired) {
    for (const common_chat_tool_choice choice : {COMMON_CHAT_TOOL_CHOICE_AUTO, COMMON_CHAT_TOOL_CHOICE_REQUIRED}) {
        SCOPED_TRACE(choice == COMMON_CHAT_TOOL_CHOICE_AUTO ? "auto" : "required");
        expect_one_call(
            parse_answer(inkling_params(choice),
                         INKLING_HEADER +
                             R"(<|content_invoke_tool_json|>{"name":"special_function","args":{"arg1":1}})" +
                             INKLING_END),
            "special_function", R"({"arg1":1})");
    }
}

TEST(InklingToolCalls, ACallOfAToolThatWasNotOfferedIsReadWithSpacesInItsJson) {
    expect_one_call(
        parse_answer(inkling_params(COMMON_CHAT_TOOL_CHOICE_AUTO),
                     INKLING_HEADER +
                         R"(unknown_tool<|content_invoke_tool_json|>{"name": "unknown_tool", "args": {"arg1": 1}})" +
                         INKLING_END),
        "unknown_tool", R"({"arg1": 1})");
}

// ============================================================
// Olala: channels and XML tool calls with JSON arguments (b12935, #33514)
//
//   An Olala turn is a sequence of channels, `<|channel_start|>NAME<|content|>TEXT<|channel_end|>`:
//   analysis (the reasoning, which the generation prompt opens), final (the answer) and, when the
//   model calls tools, tools: `<toolcalls><call id="ID"><name>NAME</name><arguments>JSON</arguments>
//   </call>...</toolcalls>`. Until b12935 no parser knew the format: the call stayed text in the
//   answer. The template is upstream's own, read from the fetched llama.cpp tree
//   (models/templates/OVHaiLLM-Olala-v1.0-mini.jinja, the one upstream's test uses).
// ============================================================

namespace {

common_chat_params olala_params(bool parallel) {
    const std::string tmpl = jllama_test::upstream_template("OVHaiLLM-Olala-v1.0-mini.jinja");
    EXPECT_FALSE(tmpl.empty()) << "the Olala template is not in the fetched llama.cpp tree";
    common_chat_templates_inputs inputs =
        one_user_message({tool_with_one_argument("special_function", "arg1", "integer"),
                          tool_with_one_argument("other_function", "arg1", "integer")});
    inputs.parallel_tool_calls = parallel;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    return apply_inputs(tmpl, "", inputs);
}

} // namespace

TEST(OlalaToolCalls, ACallInTheToolsChannelIsReadWithItsId) {
    const common_chat_params params = olala_params(false);
    EXPECT_EQ(params.thinking_start_tag, "<|channel_start|>analysis<|content|>");
    const common_chat_msg msg =
        parse_answer(params, "I'm thinking<|channel_end|><|channel_start|>final<|content|><|channel_end|>"
                             "<|channel_start|>tools<|content|><toolcalls><call id=\"call_0\"><name>special_function"
                             "</name><arguments>{\"arg1\": 1}</arguments></call></toolcalls><|channel_end|>");
    EXPECT_EQ(msg.reasoning_content, "I'm thinking");
    const common_chat_tool_call *call = expect_one_call(msg, "special_function", R"({"arg1": 1})");
    ASSERT_NE(call, nullptr);
    EXPECT_EQ(call->id, "call_0");
}

TEST(OlalaToolCalls, ParallelCallsOverSeveralLinesAndToolMarkupInTheAnswerIsText) {
    const common_chat_msg calls =
        parse_answer(olala_params(true), "<|channel_end|><|channel_start|>tools<|content|><toolcalls>\n"
                                         "  <call id=\"call_1\">\n    <name>special_function</name>\n"
                                         "    <arguments>{\"arg1\": 1}</arguments>\n  </call>\n"
                                         "  <call id=\"call_2\">\n    <name>other_function</name>\n"
                                         "    <arguments>{\"arg1\": 2}</arguments>\n  </call>\n"
                                         "</toolcalls><|channel_end|>");
    ASSERT_EQ(calls.tool_calls.size(), 2u) << "content: " << calls.content;
    EXPECT_EQ(calls.tool_calls[0].name, "special_function");
    EXPECT_EQ(calls.tool_calls[1].name, "other_function");
    EXPECT_EQ(calls.tool_calls[1].id, "call_2");

    const common_chat_msg text = parse_answer(
        olala_params(false),
        "<|channel_end|><|channel_start|>final<|content|>Call it like <toolcalls></toolcalls><|channel_end|>");
    EXPECT_TRUE(text.tool_calls.empty());
    EXPECT_EQ(text.content, "Call it like <toolcalls></toolcalls>");
}

// ============================================================
// Qwen3-Coder: an empty string argument (b13044, #33772)
//
//   Qwen3-Coder writes a string argument as `<parameter=NAME>\nVALUE\n</parameter>\n`, and an empty one as
//   `<parameter=NAME>\n</parameter>\n`. Until b13043 the parameter's opener took the newline, so the value
//   ran to the next "\n</parameter>\n" -- the closer and the whole next parameter became the empty
//   argument's value, and the next argument was lost. Upstream's case, over its own template read from the
//   fetched llama.cpp tree (models/templates/Qwen3-Coder.jinja), with thinking off.
// ============================================================

TEST(Qwen3CoderToolCalls, AnEmptyStringArgumentDoesNotSwallowTheNextOne) {
    const std::string tmpl = jllama_test::upstream_template("Qwen3-Coder.jinja");
    ASSERT_FALSE(tmpl.empty()) << "the Qwen3-Coder template is not in the fetched llama.cpp tree";
    common_chat_tool edit;
    edit.name = "edit";
    edit.description = "Edit file";
    edit.parameters = R"({"type":"object","properties":{"filename":{"type":"string"},"oldString":{"type":"string"},)"
                      R"("newString":{"type":"string"}},"required":["filename","oldString","newString"]})";
    common_chat_templates_inputs inputs = one_user_message({edit});
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    inputs.enable_thinking = false;
    const common_chat_params params = apply_inputs(tmpl, "", inputs);
    for (const std::string empty : {"\n", "\n\n"}) {
        const common_chat_msg msg = parse_answer(params, "<tool_call>\n<function=edit>\n"
                                                         "<parameter=filename>\nfoo.cpp\n</parameter>\n"
                                                         "<parameter=newString>" +
                                                             empty +
                                                             "</parameter>\n"
                                                             "<parameter=oldString>\nfoo\n</parameter>\n"
                                                             "</function>\n</tool_call>");
        ASSERT_NE(expect_one_call(msg, "edit", R"({"filename": "foo.cpp", "newString": "", "oldString": "foo"})"),
                  nullptr);
    }
}

// ============================================================
// Kimi K2: a JSON schema holds the answer (b13626, #35194)
//
//   Kimi K2's parser writes a grammar of its own, and until b13625 only for tool calls: a request with a
//   response_format or json_schema got no grammar at all, so the answer was not held to the schema. The
//   template is upstream's own, read from the fetched llama.cpp tree
//   (models/templates/Kimi-K2-Thinking.jinja).
// ============================================================

TEST(KimiK2ResponseFormat, ASchemaWritesAGrammarAndTheThoughtBeforeTheAnswerIsReasoning) {
    const std::string tmpl = jllama_test::upstream_template("Kimi-K2-Thinking.jinja");
    ASSERT_FALSE(tmpl.empty()) << "the Kimi K2 template is not in the fetched llama.cpp tree";
    common_chat_templates_inputs inputs = one_user_message({});
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    inputs.json_schema = R"({"type":"object","properties":{"jllama_n":{"type":"integer"}},"required":["jllama_n"]})";
    const common_chat_params params = apply_inputs(tmpl, "", inputs);
    EXPECT_NE(params.grammar.find("jllama_n"), std::string::npos) << "no grammar for the schema: " << params.grammar;
    EXPECT_FALSE(params.grammar_lazy) << "the schema holds the answer from its start";
    const std::string answer = R"({"jllama_n": 42})";
    const common_chat_msg thought = parse_answer(params, "<think>Count.</think>\n" + answer);
    EXPECT_EQ(thought.reasoning_content, "Count.");
    EXPECT_EQ(thought.content, answer);
    EXPECT_EQ(parse_answer(params, answer).content, answer);
}

// ============================================================
// Qwen4: Qwen3-Coder tool calls with a compact thought (b12969, #33626)
//
//   Qwen4 writes `<think>` + reasoning + `</think>` + content with no separators, where Qwen3.5 writes
//   `<think>\n...\n</think>\n\n`; with thinking off its template renders an empty `<think></think>`.
//   The Qwen3-Coder parser probes the template for that and then opens the thought without a newline
//   and lets the reasoning budget force the bare `</think>`. Until b12968 the generation prompt was
//   `<think>\n` and the budget's first end tag `\n</think>`, a newline the model never writes. The
//   template is upstream's own, read from the fetched llama.cpp tree
//   (models/templates/Qwen4-35B-A3B.jinja, the one upstream's test uses).
// ============================================================

namespace {

common_chat_params qwen4_params(bool enable_thinking) {
    const std::string tmpl = jllama_test::upstream_template("Qwen4-35B-A3B.jinja");
    EXPECT_FALSE(tmpl.empty()) << "the Qwen4 template is not in the fetched llama.cpp tree";
    common_chat_templates_inputs inputs =
        one_user_message({tool_with_one_argument("special_function", "arg1", "integer")});
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    inputs.enable_thinking = enable_thinking;
    return apply_inputs(tmpl, "", inputs);
}

bool ends_with(const std::string &text, const std::string &suffix) {
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

} // namespace

TEST(Qwen4ToolCalls, TheThoughtOpensAndClosesWithoutANewline) {
    const common_chat_params params = qwen4_params(true);
    EXPECT_EQ(params.thinking_start_tag, "<think>");
    EXPECT_EQ(params.thinking_end_tags, (std::vector<std::string>{"</think>", "<tool_call>"}));
    EXPECT_EQ(params.generation_prompt, "<|im_start|>assistant\n<think>");
    EXPECT_TRUE(ends_with(params.prompt.str(), "<|im_start|>assistant\n<think>")) << params.prompt.str();

    const common_chat_msg msg = parse_answer(params, "I'm\nthinking</think>Let me check.<tool_call>\n"
                                                     "<function=special_function>\n<parameter=arg1>\n1\n</parameter>\n"
                                                     "</function>\n</tool_call>");
    EXPECT_EQ(msg.reasoning_content, "I'm\nthinking");
    EXPECT_EQ(msg.content, "Let me check.");
    ASSERT_NE(expect_one_call(msg, "special_function", R"({"arg1": 1})"), nullptr);
}

// ============================================================
// Muse Glimmer and Muse Spark: one token-aware parser (b13580, #35283)
//
//   An assistant turn is a list of messages "<|start|>assistant to=RECIPIENT<|message|>...<|eom|>", the
//   recipient self (reasoning), commentary (a preamble for the user), user (the answer) or a tool. Until
//   b13579 Glimmer and Spark had a parser each: neither declared the thinking tags (so no reasoning budget
//   applied), Glimmer refused a commentary message, a required call followed any number of reasoning
//   messages, and Spark's grammar was lazy and took any recipient as the call's header. One parser
//   (common/parsers/muse.cpp) reads all three of upstream's templates now, Glimmer 1.5 (new) included. The
//   templates are upstream's, read from the fetched llama.cpp tree.
// ============================================================

namespace {

const std::string MUSE_CALL = "<atem:function_calls>\n"
                              "<atem:invoke name=\"special_function\">\n"
                              "<atem:parameter name=\"arg1\">1</atem:parameter>\n"
                              "</atem:invoke>\n"
                              "</atem:function_calls>";

common_chat_params muse_params(const std::string &file, common_chat_tool_choice choice, bool with_tool) {
    const std::string tmpl = jllama_test::upstream_template(file);
    EXPECT_FALSE(tmpl.empty()) << file << " is not in the fetched llama.cpp tree";
    std::vector<common_chat_tool> tools;
    if (with_tool) {
        tools.push_back(tool_with_one_argument("special_function", "arg1", "integer"));
    }
    common_chat_templates_inputs inputs = one_user_message(tools, choice);
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    return apply_inputs(tmpl, "", inputs);
}

} // namespace

TEST(MuseToolCalls, GlimmerAndSparkShareOneParserWithTheThinkingTags) {
    for (const std::string file : {"muse-glimmer.jinja", "muse-glimmer-1.5.jinja", "muse-spark.jinja"}) {
        SCOPED_TRACE(file);
        const common_chat_params params = muse_params(file, COMMON_CHAT_TOOL_CHOICE_AUTO, false);
        EXPECT_EQ(params.generation_prompt, "<|start|>assistant");
        EXPECT_EQ(params.thinking_start_tag, "<|start|>assistant to=self<|message|>");
        EXPECT_EQ(params.thinking_end_tags, (std::vector<std::string>{"<|eom|>"}));
        const common_chat_msg msg =
            parse_answer(params, " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=user<|message|>Done!");
        EXPECT_EQ(msg.reasoning_content, "I'm\nthinking");
        EXPECT_EQ(msg.content, "Done!");
    }
}

TEST(MuseToolCalls, AGlimmerAnswerMayCarryACommentaryPreamble) {
    const common_chat_msg text =
        parse_answer(muse_params("muse-glimmer.jinja", COMMON_CHAT_TOOL_CHOICE_AUTO, false),
                     " to=self<|message|>I'm\nthinking<|eom|><|start|>assistant to=commentary<|message|>Let me look "
                     "that up.<|eom|><|start|>assistant to=user<|message|>Done!");
    EXPECT_EQ(text.reasoning_content, "I'm\nthinking");
    EXPECT_EQ(text.content, "Let me look that up.Done!");

    const common_chat_msg call =
        parse_answer(muse_params("muse-glimmer.jinja", COMMON_CHAT_TOOL_CHOICE_AUTO, true),
                     " to=commentary<|message|>Let me look that up.<|eom|><|start|>assistant to=special_function"
                     "<|message|>" +
                         MUSE_CALL);
    EXPECT_EQ(call.content, "Let me look that up.");
    ASSERT_NE(expect_one_call(call, "special_function", R"({"arg1": 1})"), nullptr);
}

TEST(MuseToolCalls, ARequiredCallFollowsOneReasoningMessageAtMostAndSparkNamesItsTool) {
    const common_chat_params required = muse_params("muse-glimmer.jinja", COMMON_CHAT_TOOL_CHOICE_REQUIRED, true);
    const std::string analysis = " to=self<|message|>I'm\nthinking<|eom|>";
    const std::string header = "<|start|>assistant to=special_function<|message|>";
    const common_chat_msg one = parse_answer(required, analysis + header + MUSE_CALL);
    EXPECT_EQ(one.reasoning_content, "I'm\nthinking");
    ASSERT_NE(expect_one_call(one, "special_function"), nullptr);
    EXPECT_THROW(parse_answer(required, analysis + "<|start|>assistant" + analysis + header + MUSE_CALL),
                 std::runtime_error);

    // Every message starts with its recipient, so Spark's grammar is not lazy: it holds from the first token, and
    // a header that names another recipient is no call to the tool the markup names.
    const common_chat_params spark = muse_params("muse-spark.jinja", COMMON_CHAT_TOOL_CHOICE_AUTO, true);
    EXPECT_FALSE(spark.grammar.empty());
    EXPECT_FALSE(spark.grammar_lazy);
    EXPECT_TRUE(spark.grammar_triggers.empty());
    const common_chat_msg named = parse_answer(spark, " to=special_function<|message|>" + MUSE_CALL);
    ASSERT_NE(expect_one_call(named, "special_function"), nullptr);
    EXPECT_THROW(parse_answer(spark, " to=other<|message|>" + MUSE_CALL), std::runtime_error);
}

TEST(MuseResponseFormat, Glimmer15IsShownTheSchemaOfTheAnswer) {
    // b13786 (#35795): Muse Glimmer 1.5's template states the schema of a response_format in the system message, but
    // the parser never handed it over: the grammar held the answer to a schema the model was not told. Glimmer 1.0's
    // template has no such sentence, and a request without a schema renders none.
    const std::string property = "jllama_n";
    const auto prompt_of = [&](const std::string &file, bool with_schema) {
        const std::string tmpl = jllama_test::upstream_template(file);
        EXPECT_FALSE(tmpl.empty()) << file << " is not in the fetched llama.cpp tree";
        common_chat_templates_inputs inputs = one_user_message({});
        if (with_schema) {
            inputs.json_schema = R"({"type":"object","properties":{")" + property + R"(":{"type":"integer"}}})";
        }
        const common_chat_params params = apply_inputs(tmpl, "", inputs);
        EXPECT_EQ(params.grammar.find(property) != std::string::npos, with_schema) << file << ": " << params.grammar;
        return params.prompt.str();
    };
    EXPECT_NE(prompt_of("muse-glimmer-1.5.jinja", true).find(property), std::string::npos);
    EXPECT_EQ(prompt_of("muse-glimmer.jinja", true).find(property), std::string::npos);
    EXPECT_EQ(prompt_of("muse-glimmer-1.5.jinja", false).find("json schema"), std::string::npos);
}

TEST(MuseToolCalls, AnArgumentOfSeveralTypesKeepsTheTypeItsTextHas) {
    // b13691 (#35590): an argument whose schema admits a string and other types was read as a string whatever its
    // text -- null as "null", 42 as "42", an object as its text. A text that is a whole value of one of the other
    // types is that value now, everything else a string.
    common_chat_tool tool;
    tool.name = "set_union";
    tool.description = "a test tool";
    tool.parameters = R"({"type":"object","properties":{
        "name":{"type":["string","null"]},
        "value":{"anyOf":[{"type":"object"},{"type":"string"},{"type":"array"}]},
        "amount":{"type":["number","string","boolean"]}},"required":[]})";
    const std::string tmpl = jllama_test::upstream_template("muse-glimmer.jinja");
    ASSERT_FALSE(tmpl.empty());
    common_chat_templates_inputs inputs = one_user_message({tool});
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    const common_chat_params params = apply_inputs(tmpl, "", inputs);
    const auto call = [&params](const std::string &arg, const std::string &text) {
        const common_chat_msg msg =
            parse_answer(params, " to=set_union<|message|><atem:function_calls>\n<atem:invoke name=\"set_union\">\n"
                                 "<atem:parameter name=\"" +
                                     arg + "\">" + text + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        return msg.tool_calls.size() == 1 ? json::parse(msg.tool_calls.front().arguments).dump() : std::string();
    };
    EXPECT_EQ(call("name", "null"), R"({"name":null})");
    EXPECT_EQ(call("name", "nullable"), R"({"name":"nullable"})");
    EXPECT_EQ(call("value", R"({"a": 1})"), R"({"value":{"a":1}})");
    EXPECT_EQ(call("value", "[1, 2]"), R"({"value":[1,2]})");
    EXPECT_EQ(call("value", "{not valid json"), R"({"value":"{not valid json"})");
    EXPECT_EQ(call("amount", "42"), R"({"amount":42})");
    EXPECT_EQ(call("amount", "true"), R"({"amount":true})");
    EXPECT_EQ(call("amount", "42 dollars"), R"({"amount":"42 dollars"})");
}

// ============================================================
// K2 Horizon: a tool call that opens before the thought is closed (b12830, #32993)
//
//   K2 Horizon thinks in `<ifm|think>` (high), `<ifm|think_fast>` (medium) or `<ifm|think_faster>`
//   (low), which the generation prompt opens, and writes its calls in a `<ifm|tool_calls>` section.
//   The model sometimes opens that section without closing the thought; until b12829 the parser
//   read everything up to the missing closer as reasoning, so the call was lost. Now the section
//   start ends the reasoning too. The real closer stays the first end tag, since the reasoning
//   budget forces the first one (CApiReasoningBudget runs the budget over this template). The
//   template (k2_horizon_template.hpp) is this project's own in the shape of upstream's; the parser is
//   chosen by its two markers `<|ifm|im_start|>` and `<ifm|tool_calls>` and builds its grammar in
//   code. The tests assert that it was chosen (its think tag of the effort, its end tags and a
//   preserved token the template never writes) before they parse, and parse the answer whole and as
//   the server streams it.
// ============================================================

namespace {

using jllama_test::K2_HORIZON_TEMPLATE;

common_chat_templates_inputs k2_horizon_inputs(const std::string &effort) {
    common_chat_templates_inputs inputs =
        one_user_message({tool_with_one_argument("special_function", "arg1", "integer")});
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    inputs.chat_template_kwargs["reasoning_effort"] = "\"" + effort + "\"";
    return inputs;
}

common_chat_params k2_horizon_params(const std::string &effort) {
    return apply_inputs(K2_HORIZON_TEMPLATE, "", k2_horizon_inputs(effort));
}

// The K2 Horizon parser was chosen, not the automatic one: the think tag of `effort` and its end tags in
// order -- the real closer first, the generic one next for medium, the section start last -- and the
// <ifm|arg_type> tag among the preserved tokens, which the template never writes, so only the parser's code
// can name it (the automatic parser preserves the template's own argument tags too).
void expect_k2_horizon_parser(const common_chat_params &params, const std::string &effort) {
    EXPECT_EQ(params.thinking_start_tag, effort == "high" ? "<ifm|think>" : "<ifm|think_fast>");
    const std::vector<std::string> end_tags =
        effort == "high" ? std::vector<std::string>{"</ifm|think>", "<ifm|tool_calls>"}
                         : std::vector<std::string>{"</ifm|think_fast>", "</ifm|think>", "<ifm|tool_calls>"};
    EXPECT_EQ(params.thinking_end_tags, end_tags);
    EXPECT_NE(std::find(params.preserved_tokens.begin(), params.preserved_tokens.end(), "<ifm|arg_type>"),
              params.preserved_tokens.end());
}

// The answer as the server feeds it: one character at a time through a chat session. Neither the reasoning nor
// the content ever holds a part of a tag -- an end tag or the call section's start, also while only its `<` is
// written (the answers of these tests have no `<` of their own); the message of the whole answer is returned.
common_chat_msg k2_horizon_streamed(const std::string &effort, const std::string &answer) {
    common_chat_templates_ptr tmpls = common_chat_templates_init(nullptr, K2_HORIZON_TEMPLATE, "");
    common_chat_session session(tmpls.get(), nullptr, k2_horizon_inputs(effort));
    for (size_t i = 0; i + 1 < answer.size(); ++i) {
        const common_chat_msg &msg = session.feed(common_chat_input(std::string(1, answer[i])));
        EXPECT_EQ(msg.reasoning_content.find('<'), std::string::npos)
            << "after " << i + 1 << " characters, the reasoning: " << msg.reasoning_content;
        EXPECT_EQ(msg.content.find('<'), std::string::npos)
            << "after " << i + 1 << " characters, the content: " << msg.content;
    }
    return session.finish(common_chat_input(answer.substr(answer.size() - 1)));
}

const std::string K2_CALL_SECTION = "<ifm|tool_calls>\n"
                                    "<ifm|tool_call>special_function\n"
                                    "<ifm|arg_key>arg1</ifm|arg_key>\n"
                                    "<ifm|arg_value>1</ifm|arg_value>\n"
                                    "</ifm|tool_call>\n"
                                    "</ifm|tool_calls>";

} // namespace

TEST(K2HorizonToolCalls, ACallAfterAClosedThoughtIsACall) {
    // The control: what the parser read before b12830 too.
    const common_chat_params params = k2_horizon_params("high");
    expect_k2_horizon_parser(params, "high");
    EXPECT_EQ(params.generation_prompt, "<|ifm|im_start|>assistant\n<ifm|think>\n");
    const common_chat_msg msg = parse_answer(params, "I'm\nthinking</ifm|think>" + K2_CALL_SECTION);
    expect_one_call(msg, "special_function", R"({"arg1":1})");
    EXPECT_EQ(msg.reasoning_content, "I'm\nthinking");
    EXPECT_EQ(msg.content, "");
}

TEST(K2HorizonToolCalls, ACallThatOpensBeforeTheThoughtIsClosedIsACall) {
    for (const std::string effort : {"high", "medium"}) {
        SCOPED_TRACE(effort);
        const common_chat_params params = k2_horizon_params(effort);
        expect_k2_horizon_parser(params, effort);
        EXPECT_EQ(params.generation_prompt, std::string("<|ifm|im_start|>assistant\n") +
                                                (effort == "high" ? "<ifm|think>\n" : "<ifm|think_fast>\n"));
        const common_chat_msg msg = parse_answer(params, "I'm\nthinking" + K2_CALL_SECTION);
        expect_one_call(msg, "special_function", R"({"arg1":1})");
        EXPECT_EQ(msg.reasoning_content, "I'm\nthinking");
        EXPECT_EQ(msg.content, "");

        // and streamed: the same message, the section start never read as reasoning on the way
        const common_chat_msg streamed = k2_horizon_streamed(effort, "I'm\nthinking" + K2_CALL_SECTION);
        expect_one_call(streamed, "special_function", R"({"arg1":1})");
        EXPECT_EQ(streamed.reasoning_content, "I'm\nthinking");
        EXPECT_EQ(streamed.content, "");
        // The reasoning budget forces the first end tag, the real closer (expect_k2_horizon_parser holds the
        // order; CApiReasoningBudget runs the budget over this template).
    }
}

TEST(K2HorizonToolCalls, AThoughtClosedByAnyOfItsEndTagsIsReasoningAndTheTextAfterItContent) {
    // Medium effort opens its own think tag, and the model closes it with the generic
    // `</ifm|think>` as well as with its own closer (the parser takes both). Each answer is a closed
    // thought, a text and, in half of them, a call section after the text; whole and streamed.
    const std::vector<std::pair<std::string, std::string>> closers = {
        {"high", "</ifm|think>"}, {"medium", "</ifm|think_fast>"}, {"medium", "</ifm|think>"}};
    for (const auto &closer : closers) {
        for (bool with_call : {false, true}) {
            SCOPED_TRACE(closer.first + ", " + closer.second + (with_call ? ", a call" : ", no call"));
            const common_chat_params params = k2_horizon_params(closer.first);
            expect_k2_horizon_parser(params, closer.first);
            const std::string answer = "I'm\nthinking" + closer.second + "Sure" + (with_call ? K2_CALL_SECTION : "");
            for (const common_chat_msg &msg :
                 {parse_answer(params, answer), k2_horizon_streamed(closer.first, answer)}) {
                EXPECT_EQ(msg.reasoning_content, "I'm\nthinking");
                EXPECT_EQ(msg.content, "Sure");
                if (with_call) {
                    expect_one_call(msg, "special_function", R"({"arg1":1})");
                } else {
                    EXPECT_TRUE(msg.tool_calls.empty());
                }
            }
        }
    }
}

// ============================================================
// fs_validate_filename: patches/0066
// ============================================================

TEST(FsValidateFilename, AWindowsDeviceNameIsRefusedOnEveryPlatform) {
    // A slot file "NUL.bin" opened the null device on Windows (the save reported success and wrote no
    // file), "CON" the console. The function already refuses on every platform what Windows changes in
    // a name (a trailing dot or space), so that a name means the same file everywhere; a device name joins.
    for (const char *name : {"NUL", "nul.bin", "CON", "con .txt", "Aux", "PRN.x.y", "COM1", "com0", "lpt9.log",
                             "COM\xC2\xB9", "lpt\xC2\xB3.bin", "CONIN$", "conout$.txt"}) {
        EXPECT_FALSE(fs_validate_filename(name)) << name;
    }
    // every component of a path with subdirectories
    for (const char *name : {"dir/NUL", "dir\\con.txt", "nul/file.bin"}) {
        EXPECT_FALSE(fs_validate_filename(name, true)) << name;
    }
    // a name that only begins with one, or a longer device number, is a file
    for (const char *name : {"CONSOLE", "nul1", "COM10", "COMX", "mynul.bin", "lpt", "auxiliary.txt", "slot0.bin"}) {
        EXPECT_TRUE(fs_validate_filename(name)) << name;
    }
    EXPECT_TRUE(fs_validate_filename("dir/nulx.bin", true));
}

// ============================================================
// A named tool choice over every upstream template (TODO M10)
//
//   llama.cpp's automatic parser restricts its grammar to the tools a named tool_choice or allowed_tools
//   names; the specialized parsers (common/parsers/: the Harmony formats, Gemma 4, Kimi, DeepSeek, MiniMax,
//   Inkling, ...) build theirs over every tool they are given. patches/0048 hands every format the allowed
//   tools for its grammar and parser, and the prompt of a render with every tool (TODO M4). Over every
//   template of the fetched tree that writes a tool grammar: with `required` the grammar names both tools
//   (which shows the names reach it at all), with the second one named it names only that one, and the
//   prompt keeps every tool the template renders.
// ============================================================

TEST(NamedToolChoiceEveryTemplate, TheGrammarNamesOnlyTheNamedToolAndThePromptKeepsEveryTool) {
    const std::filesystem::path dir = std::filesystem::path(JLLAMA_LLAMA_CPP_SOURCE_DIR) / "models" / "templates";
    ASSERT_TRUE(std::filesystem::is_directory(dir)) << dir;
    std::vector<std::filesystem::path> files;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".jinja") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    const std::vector<common_chat_tool> tools = {tool_with_one_argument("jllama_set_flag", "flag", "boolean"),
                                                 tool_with_one_argument("jllama_get_flag", "flag", "boolean")};
    const json named = {{"type", "function"}, {"function", {{"name", "jllama_get_flag"}}}};
    int restricted = 0;
    std::vector<std::string> unapplied;
    for (const auto &file : files) {
        SCOPED_TRACE(file.filename().string());
        const std::string text = jllama_test::upstream_template(file.filename().string());
        common_chat_params required;
        common_chat_params only_get;
        common_chat_params automatic;
        try {
            required = params_with_tools(text.c_str(), "", tools, COMMON_CHAT_TOOL_CHOICE_REQUIRED);
            only_get =
                params_with_tools(text.c_str(), "", tools,
                                  common_chat_tool_choice_parse_oaicompat(common_json::parse(named.dump()), tools));
            automatic = params_with_tools(text.c_str(), "", tools, COMMON_CHAT_TOOL_CHOICE_AUTO);
        } catch (const std::exception &e) {
            unapplied.push_back(file.filename().string() + ": " + e.what());
            continue;
        }
        const bool names_both = required.grammar.find("jllama_set_flag") != std::string::npos &&
                                required.grammar.find("jllama_get_flag") != std::string::npos;
        if (names_both) {
            restricted++;
            EXPECT_EQ(only_get.grammar.find("jllama_set_flag"), std::string::npos)
                << "the grammar of a choice naming jllama_get_flag admits jllama_set_flag";
            EXPECT_NE(only_get.grammar.find("jllama_get_flag"), std::string::npos);
        }
        if (automatic.prompt.str().find("jllama_set_flag") != std::string::npos &&
            automatic.generation_prompt == only_get.generation_prompt) {
            EXPECT_NE(only_get.prompt.str().find("jllama_set_flag"), std::string::npos)
                << "the prompt of a named choice lost the tool it does not name";
        }
    }
    // every specialized format of common/parsers/ and the automatic parser's templates: far more than ten
    EXPECT_GE(restricted, 30) << "templates whose grammar names the tools";
    for (const auto &reason : unapplied) {
        std::printf("not applied: %s\n", reason.c_str());
    }
    std::printf("%d of %zu templates name the tools in their grammar\n", restricted, files.size());
}

extern "C" void jllama_test_throw_with_c_linkage(const char *what); // test_log_helpers.cpp

namespace {
// A try that holds only the call with C linkage: the handler /EHsc lets an MSVC front end drop.
bool caught_where_called() {
    try {
        jllama_test_throw_with_c_linkage("thrown through C linkage");
    } catch (const std::runtime_error &e) {
        return std::string(e.what()) == "thrown through C linkage";
    }
    return false;
}
} // namespace

TEST(BuildFlags, AnExceptionThroughAFunctionWithCLinkageIsCaughtWhereItIsCalled) {
    // llama.cpp and ggml throw through their C API (llama_opt_init, a CPU graph compute's std::bad_alloc), and the
    // library catches there. CMake's /EHsc for cl.exe and clang-cl lets the compiler assume that a function with C
    // linkage never throws and drop such a catch (clang-cl: -fexternc-nounwind); llama/CMakeLists.txt builds with
    // /EHs instead. Without it the exception passes this handler (the Windows arm64 job, run 48060342205).
    EXPECT_TRUE(caught_where_called()) << "the exception was not caught where the function with C linkage was called";
}
