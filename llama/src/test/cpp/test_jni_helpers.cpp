// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Tests for jni_helpers.hpp.
//
// This file covers all functions in jni_helpers.hpp — both Layer A (JNI handle
// management) and Layer B (JNI + server orchestration).
//
// Pure JSON transform tests live in test_json_helpers.cpp.
//
// Layer A tests:
//   get_jllama_context_impl, require_json_field_impl, jint_array_to_tokens_impl
//
// Layer B tests (need upstream server headers + mock JNIEnv):
//   configure_multimodal_task_impl, configure_task_slot_impl,
//   utf8_to_jstring_impl, json_to_jstring_impl, results_to_jstring_impl,
//   embedding_to_jfloat_array_impl, tokens_to_jint_array_impl
//
// JNIEnv is mocked via a zero-filled JNINativeInterface_ table with only the
// slots exercised by each test patched.

#include <gtest/gtest.h>

#include "server-context.h"
#include "server-queue.h"
#include "server-task.h"
#include "server-common.h"
#include "server-chat.h"
#include "utils.hpp"
#include "jni_helpers.hpp"
// The require_json_field_impl tests below deliberately exercise the helper with a real
// nlohmann::json as well as with the upstream `json` alias (common_json since b10585), so this
// TU needs nlohmann explicitly — the project headers no longer pull it in.
#include "nlohmann/json.hpp"
#include <cstring>
#include <memory>
#include <string>
#include <thread>

// embedding_to_jfloat_array_impl and tokens_to_jint_array_impl are also tested
// in this file (see bottom).

// ============================================================
// Shared fake result types
// ============================================================

namespace {

struct fake_ok_result : server_task_result {
    std::string msg;
    explicit fake_ok_result(int id_, std::string m) : msg(std::move(m)) { id = id_; }
    json to_json() override { return {{"content", msg}}; }
};

static server_task_result_ptr make_ok(int id_, const std::string &msg = "ok") {
    return std::make_unique<fake_ok_result>(id_, msg);
}

// ============================================================
// Mock JNI environment helpers
// ============================================================

// State captured by stubs — reset in each fixture's SetUp().
static bool g_throw_called = false;
static std::string g_throw_message;
static std::string g_new_string_utf_value;
static jlong g_mock_handle = 0;

// String-construction stubs (utf8_to_jstring_impl path): the produced Java
// string is built via NewByteArray + SetByteArrayRegion + NewObject(String,
// <init>([BLjava/lang/String;)V, bytes, charsetName), so the mock captures
// the raw byte payload and the constructor arguments.
static std::string g_string_bytes;
static jsize g_byte_alloc_len = -1;
static bool g_fail_new_byte_array = false;
static bool g_new_object_called = false;
static jmethodID g_ctor_method = nullptr;
static jobject g_ctor_bytes_arg = nullptr;
static jobject g_ctor_charset_arg = nullptr;
static int g_delete_local_ref_count = 0;

static jstring g_new_string_utf_sentinel = reinterpret_cast<jstring>(0xBEEF);
static jbyteArray g_byte_array_sentinel = reinterpret_cast<jbyteArray>(0xB17E);
static jstring g_ctor_string_sentinel = reinterpret_cast<jstring>(0x57A);

static jint JNICALL stub_ThrowNew(JNIEnv *, jclass, const char *msg) {
    g_throw_called = true;
    g_throw_message = msg ? msg : "";
    return 0;
}
static jlong JNICALL stub_GetLongField(JNIEnv *, jobject, jfieldID) { return g_mock_handle; }
static jstring JNICALL stub_NewStringUTF(JNIEnv *, const char *utf) {
    g_new_string_utf_value = utf ? utf : "";
    return g_new_string_utf_sentinel;
}
static jbyteArray JNICALL stub_NewByteArray(JNIEnv *, jsize len) {
    if (g_fail_new_byte_array) {
        return nullptr;
    }
    g_byte_alloc_len = len;
    return g_byte_array_sentinel;
}
static void JNICALL stub_SetByteArrayRegion(JNIEnv *, jbyteArray, jsize, jsize len, const jbyte *buf) {
    g_string_bytes.assign(reinterpret_cast<const char *>(buf), static_cast<size_t>(len));
}
// JNIEnv_::NewObject forwards its varargs to functions->NewObjectV.
static jobject JNICALL stub_NewObjectV(JNIEnv *, jclass, jmethodID mid, va_list args) {
    g_new_object_called = true;
    g_ctor_method = mid;
    g_ctor_bytes_arg = va_arg(args, jobject);
    g_ctor_charset_arg = va_arg(args, jobject);
    return (jobject)g_ctor_string_sentinel;
}
static void JNICALL stub_DeleteLocalRef(JNIEnv *, jobject) { g_delete_local_ref_count++; }

// Minimal env: ThrowNew + GetLongField + string-construction stubs.
JNIEnv *make_mock_env(JNINativeInterface_ &table, JNIEnv_ &env_obj) {
    std::memset(&table, 0, sizeof(table));
    table.ThrowNew = stub_ThrowNew;
    table.GetLongField = stub_GetLongField;
    table.NewStringUTF = stub_NewStringUTF;
    table.NewByteArray = stub_NewByteArray;
    table.SetByteArrayRegion = stub_SetByteArrayRegion;
    table.NewObjectV = stub_NewObjectV;
    table.DeleteLocalRef = stub_DeleteLocalRef;
    env_obj.functions = &table;
    return &env_obj;
}

// Base fixture: resets all mock state.
struct MockJniFixture : ::testing::Test {
    JNINativeInterface_ table{};
    JNIEnv_ env_obj{};
    JNIEnv *env = nullptr;
    jfieldID dummy_field = reinterpret_cast<jfieldID>(0x1);
    jclass dummy_class = reinterpret_cast<jclass>(0x2);
    // Sentinels passed to the parameterized string-conversion helpers.
    jclass string_class = reinterpret_cast<jclass>(0x53);
    jmethodID string_ctor = reinterpret_cast<jmethodID>(0x54);
    jobject charset_name = reinterpret_cast<jobject>(0x55);

    void SetUp() override {
        env = make_mock_env(table, env_obj);
        g_mock_handle = 0;
        g_throw_called = false;
        g_throw_message.clear();
        g_new_string_utf_value.clear();
        g_string_bytes.clear();
        g_byte_alloc_len = -1;
        g_fail_new_byte_array = false;
        g_new_object_called = false;
        g_ctor_method = nullptr;
        g_ctor_bytes_arg = nullptr;
        g_ctor_charset_arg = nullptr;
        g_delete_local_ref_count = 0;
    }
};

} // namespace

// ============================================================
// jllama_context default member values
//
// These verify that every field added during the Phase 2 refactor
// (value-member server, vocab/vocab_only_model caches, readers map)
// has the correct zero/null/false default so loadModel can rely on
// them without extra initialisation.
// ============================================================

TEST(JllamaContextDefaults, VocabOnly_FalseByDefault) {
    jllama_context ctx;
    EXPECT_FALSE(ctx.vocab_only);
}

TEST(JllamaContextDefaults, WorkerReady_FalseByDefault) {
    jllama_context ctx;
    EXPECT_FALSE(ctx.worker_ready.load());
}

TEST(JllamaContextDefaults, Vocab_NullByDefault) {
    jllama_context ctx;
    EXPECT_EQ(ctx.vocab, nullptr);
}

TEST(JllamaContextDefaults, VocabOnlyModel_NullByDefault) {
    jllama_context ctx;
    EXPECT_EQ(ctx.vocab_only_model, nullptr);
}

TEST(JllamaContextDefaults, Readers_EmptyByDefault) {
    jllama_context ctx;
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    EXPECT_TRUE(ctx.readers.empty());
}

// ============================================================
// jllama_context::readers map lifecycle
//
// The readers map drives streaming: requestCompletion inserts a reader,
// receiveCompletionJson looks it up, releaseTask/cancelCompletion erases it.
// Tests use nullptr unique_ptr — no real server_response_reader needed.
// ============================================================

TEST(JllamaContextReaders, Insert_MapHasOneEntry) {
    jllama_context ctx;
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    ctx.readers.emplace(42, nullptr);
    EXPECT_EQ(ctx.readers.size(), 1u);
    EXPECT_TRUE(ctx.readers.count(42));
}

TEST(JllamaContextReaders, Erase_MapBecomesEmpty) {
    jllama_context ctx;
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    ctx.readers.emplace(7, nullptr);
    ctx.readers.erase(7);
    EXPECT_TRUE(ctx.readers.empty());
}

TEST(EraseReader, RemovesExistingEntry) {
    jllama_context ctx;
    {
        std::lock_guard<std::mutex> lk(ctx.readers_mutex);
        ctx.readers.emplace(11, nullptr);
    }
    erase_reader(&ctx, 11);
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    EXPECT_TRUE(ctx.readers.empty());
}

TEST(EraseReader, MissingIdIsNoOp) {
    jllama_context ctx;
    {
        std::lock_guard<std::mutex> lk(ctx.readers_mutex);
        ctx.readers.emplace(1, nullptr);
        ctx.readers.emplace(2, nullptr);
    }
    erase_reader(&ctx, 99); // not present — must not throw or modify state
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    EXPECT_EQ(ctx.readers.size(), 2u);
    EXPECT_TRUE(ctx.readers.count(1));
    EXPECT_TRUE(ctx.readers.count(2));
}

TEST(EraseReader, OnlyRemovesGivenId) {
    jllama_context ctx;
    {
        std::lock_guard<std::mutex> lk(ctx.readers_mutex);
        ctx.readers.emplace(5, nullptr);
        ctx.readers.emplace(6, nullptr);
        ctx.readers.emplace(7, nullptr);
    }
    erase_reader(&ctx, 6);
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    EXPECT_EQ(ctx.readers.size(), 2u);
    EXPECT_TRUE(ctx.readers.count(5));
    EXPECT_FALSE(ctx.readers.count(6));
    EXPECT_TRUE(ctx.readers.count(7));
}

TEST(JllamaContextReaders, MultipleTaskIds_IndependentSlots) {
    // Erase one task id while others remain — models cancelCompletion
    // mid-stream without disturbing other active streaming tasks.
    jllama_context ctx;
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    ctx.readers.emplace(1, nullptr);
    ctx.readers.emplace(2, nullptr);
    ctx.readers.emplace(3, nullptr);
    ctx.readers.erase(2);
    EXPECT_EQ(ctx.readers.size(), 2u);
    EXPECT_TRUE(ctx.readers.count(1));
    EXPECT_FALSE(ctx.readers.count(2));
    EXPECT_TRUE(ctx.readers.count(3));
}

TEST(JllamaContextReaders, AbsentKey_CountReturnsZero) {
    jllama_context ctx;
    std::lock_guard<std::mutex> lk(ctx.readers_mutex);
    EXPECT_EQ(ctx.readers.count(99), 0u);
}

// ============================================================
// get_jllama_context_impl
// ============================================================

TEST_F(MockJniFixture, GetJllamaContext_NullHandle_ReturnsNullWithoutThrow) {
    g_mock_handle = 0;

    jllama_context *result = get_jllama_context_impl(env, nullptr, dummy_field);

    EXPECT_EQ(result, nullptr);
    EXPECT_FALSE(g_throw_called);
}

TEST_F(MockJniFixture, GetJllamaContext_ValidHandle_ReturnsWrapper) {
    jllama_context fake_ctx;
    g_mock_handle = reinterpret_cast<jlong>(&fake_ctx);

    jllama_context *result = get_jllama_context_impl(env, nullptr, dummy_field);

    EXPECT_EQ(result, &fake_ctx);
    EXPECT_FALSE(g_throw_called);
}

TEST_F(MockJniFixture, GetJllamaContext_ReturnsWrapperNotInnerServer) {
    jllama_context fake_ctx;
    g_mock_handle = reinterpret_cast<jlong>(&fake_ctx);

    jllama_context *result = get_jllama_context_impl(env, nullptr, dummy_field);

    // Verify we get back the jllama_context wrapper pointer, not null or something else.
    EXPECT_EQ(result, &fake_ctx);
    // Note: &fake_ctx.server == &fake_ctx because server is the first value member;
    // the type-level distinction (jllama_context* vs server_context*) is sufficient.
}

// ============================================================
// require_embedding_support
// ============================================================

TEST_F(MockJniFixture, RequireEmbeddingSupport_Enabled_ReturnsTrueNoThrow) {
    EXPECT_TRUE(require_embedding_support(env, true, dummy_class));
    EXPECT_FALSE(g_throw_called);
}

TEST_F(MockJniFixture, RequireEmbeddingSupport_Disabled_ReturnsFalseAndThrows) {
    EXPECT_FALSE(require_embedding_support(env, false, dummy_class));
    EXPECT_TRUE(g_throw_called);
    EXPECT_NE(g_throw_message.find("embedding support"), std::string::npos);
    EXPECT_NE(g_throw_message.find("enableEmbedding()"), std::string::npos) << "the builder method that exists";
}

// ============================================================
// require_json_field_impl
// ============================================================

TEST_F(MockJniFixture, RequireJsonField_PresentField_ReturnsTrueNoThrow) {
    nlohmann::json data = {{"input_prefix", "hello"}};
    EXPECT_TRUE(require_json_field_impl(env, data, "input_prefix", dummy_class));
    EXPECT_FALSE(g_throw_called);
}

TEST_F(MockJniFixture, RequireJsonField_MissingField_ReturnsFalseAndThrows) {
    nlohmann::json data = {{"other", 1}};
    EXPECT_FALSE(require_json_field_impl(env, data, "input_prefix", dummy_class));
    EXPECT_TRUE(g_throw_called);
    EXPECT_EQ(g_throw_message, "\"input_prefix\" is required");
}

TEST_F(MockJniFixture, RequireJsonField_EmptyJson_ReturnsFalseAndThrows) {
    EXPECT_FALSE(require_json_field_impl(env, nlohmann::json::object(), "input_suffix", dummy_class));
    EXPECT_TRUE(g_throw_called);
    EXPECT_EQ(g_throw_message, "\"input_suffix\" is required");
}

// Regression guard for llama.cpp b10585 (upstream #27511): the upstream `json` alias became
// `common_json`.  require_json_field_impl must bind it directly — while the parameter was a plain
// `const nlohmann::json &`, a common_json still compiled here but was converted through
// common_json::operator std::string(), so the call threw json::type_error 302 ("type must be
// string, but is object") instead of checking the key.  handleInfill calls this outside a
// try/catch, so the throw escaped the JNI frame.
TEST_F(MockJniFixture, RequireJsonField_CommonJsonPresentField_ReturnsTrueNoThrow) {
    const json data = json::object({{"input_prefix", "hello"}});
    EXPECT_TRUE(require_json_field_impl(env, data, "input_prefix", dummy_class));
    EXPECT_FALSE(g_throw_called);
}

TEST_F(MockJniFixture, RequireJsonField_CommonJsonMissingField_ReturnsFalseAndThrows) {
    const json data = json::object({{"other", 1}});
    EXPECT_FALSE(require_json_field_impl(env, data, "input_prefix", dummy_class));
    EXPECT_TRUE(g_throw_called);
    EXPECT_EQ(g_throw_message, "\"input_prefix\" is required");
}

// nlohmann::json::contains() returns true for keys whose value is null.
// require_json_field_impl uses contains(), so a null-valued field passes
// the presence check and returns true without throwing.  Callers that
// require a non-null value must perform their own type check afterwards.
TEST_F(MockJniFixture, RequireJsonField_NullValue_ReturnsTrueNoThrow) {
    nlohmann::json data = {{"input_prefix", nullptr}};
    EXPECT_TRUE(require_json_field_impl(env, data, "input_prefix", dummy_class));
    EXPECT_FALSE(g_throw_called);
}

// ============================================================
// jint_array_to_tokens_impl
// ============================================================

namespace {

static jint g_array_data[8] = {};
static jsize g_array_length = 0;
static bool g_release_called = false;
static jint g_release_mode = -1;

static jsize JNICALL stub_GetArrayLength(JNIEnv *, jarray) { return g_array_length; }
static jint *JNICALL stub_GetIntArrayElements(JNIEnv *, jintArray, jboolean *) { return g_array_data; }
static void JNICALL stub_ReleaseIntArrayElements(JNIEnv *, jintArray, jint *, jint mode) {
    g_release_called = true;
    g_release_mode = mode;
}

JNIEnv *make_array_env(JNINativeInterface_ &table, JNIEnv_ &env_obj) {
    std::memset(&table, 0, sizeof(table));
    table.GetArrayLength = stub_GetArrayLength;
    table.GetIntArrayElements = stub_GetIntArrayElements;
    table.ReleaseIntArrayElements = stub_ReleaseIntArrayElements;
    env_obj.functions = &table;
    return &env_obj;
}

// Any non-null handle: the stubs ignore it.
jintArray fake_int_array() { return reinterpret_cast<jintArray>(&g_array_data); }

static int g_npe_thrown = 0;
static std::string g_npe_message;
static jclass JNICALL stub_FindClassNpe(JNIEnv *, const char *name) {
    return std::string(name) == "java/lang/NullPointerException" ? reinterpret_cast<jclass>(&g_npe_thrown) : nullptr;
}
static jint JNICALL stub_ThrowNewNpe(JNIEnv *, jclass cls, const char *message) {
    if (cls == reinterpret_cast<jclass>(&g_npe_thrown)) {
        ++g_npe_thrown;
        g_npe_message = message;
    }
    return 0;
}
static jboolean JNICALL stub_ExceptionCheckFalse(JNIEnv *) { return JNI_FALSE; }
static jint *JNICALL stub_GetIntArrayElementsNull(JNIEnv *, jintArray, jboolean *) { return nullptr; }

struct ArrayFixture : ::testing::Test {
    JNINativeInterface_ table{};
    JNIEnv_ env_obj{};
    JNIEnv *env = nullptr;

    void SetUp() override {
        env = make_array_env(table, env_obj);
        g_release_called = false;
        g_release_mode = -1;
        std::memset(g_array_data, 0, sizeof(g_array_data));
        g_array_length = 0;
    }
};

} // namespace

TEST_F(ArrayFixture, JintArrayToTokens_EmptyArray_ReturnsEmptyVector) {
    g_array_length = 0;
    auto tokens = jint_array_to_tokens_impl(env, fake_int_array());
    EXPECT_TRUE(tokens.empty());
    EXPECT_TRUE(g_release_called);
    EXPECT_EQ(g_release_mode, JNI_ABORT);
}

TEST_F(ArrayFixture, JintArrayToTokens_ThreeElements_CopiedCorrectly) {
    g_array_data[0] = 10;
    g_array_data[1] = 20;
    g_array_data[2] = 30;
    g_array_length = 3;
    auto tokens = jint_array_to_tokens_impl(env, fake_int_array());
    ASSERT_EQ(tokens.size(), 3u);
    EXPECT_EQ(tokens[0], 10);
    EXPECT_EQ(tokens[1], 20);
    EXPECT_EQ(tokens[2], 30);
}

// A null array reached GetArrayLength, which ended the JVM (LlamaModel.decode((int[]) null),
// handleDetokenize): it is a NullPointerException now, raised before any array call, and the C++
// side unwinds so the entry point returns at once.
TEST_F(ArrayFixture, JintArrayToTokens_NullArray_RaisesANullPointerExceptionAndUnwinds) {
    table.GetArrayLength = nullptr; // a call would crash the test: none may happen
    table.FindClass = stub_FindClassNpe;
    table.ThrowNew = stub_ThrowNewNpe;
    table.ExceptionCheck = stub_ExceptionCheckFalse;
    g_npe_thrown = 0;
    g_npe_message.clear();
    EXPECT_THROW((void)jint_array_to_tokens_impl(env, nullptr), jni_pending_exception);
    EXPECT_EQ(g_npe_thrown, 1);
    EXPECT_EQ(g_npe_message, "tokens must not be null");
}

// Elements the JVM cannot hand out (an OutOfMemoryError is pending) were read from a null pointer.
TEST_F(ArrayFixture, JintArrayToTokens_ElementsUnavailable_UnwindsWithoutReading) {
    g_array_length = 3;
    table.GetIntArrayElements = stub_GetIntArrayElementsNull;
    EXPECT_THROW((void)jint_array_to_tokens_impl(env, fake_int_array()), jni_pending_exception);
    EXPECT_FALSE(g_release_called);
}

TEST_F(ArrayFixture, JintArrayToTokens_ReleasesWithAbortFlag) {
    g_array_length = 1;
    g_array_data[0] = 42;
    (void)jint_array_to_tokens_impl(env, fake_int_array());
    EXPECT_TRUE(g_release_called);
    EXPECT_EQ(g_release_mode, JNI_ABORT);
}

// ============================================================
// utf8_to_jstring_impl
// ============================================================

TEST_F(MockJniFixture, Utf8ToJstring_Ascii_BytesAndCtorArgsCaptured) {
    jstring js = utf8_to_jstring_impl(env, "hello", string_class, string_ctor, charset_name);
    EXPECT_EQ(js, g_ctor_string_sentinel);
    EXPECT_EQ(g_string_bytes, "hello");
    EXPECT_EQ(g_byte_alloc_len, 5);
    EXPECT_EQ(g_ctor_method, string_ctor);
    EXPECT_EQ(g_ctor_bytes_arg, (jobject)g_byte_array_sentinel);
    EXPECT_EQ(g_ctor_charset_arg, charset_name);
}

// The whole point of the byte[]-based path: a supplementary-plane character
// (4-byte standard UTF-8) must cross the JNI boundary byte-identical.
// NewStringUTF would require Modified UTF-8 (CESU-8 surrogate encoding) here.
TEST_F(MockJniFixture, Utf8ToJstring_FourByteEmoji_PreservedAsStandardUtf8) {
    const std::string emoji = "\xF0\x9F\x98\x80"; // U+1F600
    jstring js = utf8_to_jstring_impl(env, emoji, string_class, string_ctor, charset_name);
    EXPECT_EQ(js, g_ctor_string_sentinel);
    EXPECT_EQ(g_string_bytes, emoji);
    EXPECT_EQ(g_byte_alloc_len, 4);
}

TEST_F(MockJniFixture, Utf8ToJstring_EmptyString_AllocatesZeroLength) {
    jstring js = utf8_to_jstring_impl(env, "", string_class, string_ctor, charset_name);
    EXPECT_EQ(js, g_ctor_string_sentinel);
    EXPECT_EQ(g_byte_alloc_len, 0);
    EXPECT_TRUE(g_string_bytes.empty());
}

TEST_F(MockJniFixture, Utf8ToJstring_ReleasesByteArrayLocalRef) {
    (void)utf8_to_jstring_impl(env, "x", string_class, string_ctor, charset_name);
    EXPECT_EQ(g_delete_local_ref_count, 1);
}

TEST_F(MockJniFixture, Utf8ToJstring_ByteArrayAllocFails_ReturnsNullWithoutCtor) {
    g_fail_new_byte_array = true;
    jstring js = utf8_to_jstring_impl(env, "x", string_class, string_ctor, charset_name);
    EXPECT_EQ(js, nullptr);
    EXPECT_FALSE(g_new_object_called);
}

// ============================================================
// json_to_jstring_impl
// ============================================================

TEST_F(MockJniFixture, JsonToJstring_Object_RoundTrips) {
    json j = {{"key", "value"}, {"n", 42}};
    jstring js = json_to_jstring_impl(env, j, string_class, string_ctor, charset_name);
    EXPECT_NE(js, nullptr);
    json parsed = json::parse(g_string_bytes);
    EXPECT_TRUE(parsed.is_object());
    EXPECT_EQ(parsed.value("key", ""), "value");
    EXPECT_EQ(parsed.value("n", 0), 42);
}

TEST_F(MockJniFixture, JsonToJstring_Array_RoundTrips) {
    json j = json::array({1, 2, 3});
    jstring js = json_to_jstring_impl(env, j, string_class, string_ctor, charset_name);
    EXPECT_NE(js, nullptr);
    json parsed = json::parse(g_string_bytes);
    EXPECT_TRUE(parsed.is_array());
    ASSERT_EQ(parsed.size(), 3u);
}

TEST_F(MockJniFixture, JsonToJstring_ReturnsCtorResult) {
    jstring js = json_to_jstring_impl(env, {{"ok", true}}, string_class, string_ctor, charset_name);
    EXPECT_EQ(js, g_ctor_string_sentinel);
}

TEST_F(MockJniFixture, JsonToJstring_NullJson_SerializesToNullString) {
    jstring js = json_to_jstring_impl(env, json(nullptr), string_class, string_ctor, charset_name);
    EXPECT_NE(js, nullptr);
    EXPECT_EQ(g_string_bytes, "null");
}

// A payload string ending in an incomplete UTF-8 sequence (possible on the
// non-stream path when generation stops mid-codepoint at the token limit)
// must serialise via error_handler_t::replace instead of throwing
// json::type_error 316.
TEST_F(MockJniFixture, JsonToJstring_TruncatedUtf8Content_ReplacesInsteadOfThrows) {
    json j;
    j["content"] = std::string("hi \xF0\x9F\x98", 6); // emoji cut after 3 of 4 bytes
    jstring js = nullptr;
    EXPECT_NO_THROW(js = json_to_jstring_impl(env, j, string_class, string_ctor, charset_name));
    EXPECT_NE(js, nullptr);
    // The produced JSON is valid UTF-8 with U+FFFD in place of the fragment.
    json parsed = json::parse(g_string_bytes);
    const std::string content = parsed.value("content", "");
    EXPECT_NE(content.find("hi "), std::string::npos);
    EXPECT_NE(content.find("\xEF\xBF\xBD"), std::string::npos);
}

TEST_F(MockJniFixture, JsonToJstring_EmojiContent_KeptAsFourByteUtf8) {
    json j = {{"content", "\xF0\x9F\x98\x80"}};
    (void)json_to_jstring_impl(env, j, string_class, string_ctor, charset_name);
    EXPECT_NE(g_string_bytes.find("\xF0\x9F\x98\x80"), std::string::npos);
}

// ============================================================
// results_to_jstring_impl
// ============================================================

TEST_F(MockJniFixture, ResultsToJstring_SingleResult_ReturnsBareObject) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_ok(1, "hello"));

    jstring js = results_to_jstring_impl(env, results, string_class, string_ctor, charset_name);

    EXPECT_NE(js, nullptr);
    json parsed = json::parse(g_string_bytes);
    EXPECT_TRUE(parsed.is_object());
    EXPECT_EQ(parsed.value("content", ""), "hello");
}

TEST_F(MockJniFixture, ResultsToJstring_MultipleResults_ReturnsArray) {
    std::vector<server_task_result_ptr> results;
    results.push_back(make_ok(2, "first"));
    results.push_back(make_ok(3, "second"));

    jstring js = results_to_jstring_impl(env, results, string_class, string_ctor, charset_name);

    EXPECT_NE(js, nullptr);
    json parsed = json::parse(g_string_bytes);
    EXPECT_TRUE(parsed.is_array());
    ASSERT_EQ(parsed.size(), 2u);
    EXPECT_EQ(parsed[0].value("content", ""), "first");
    EXPECT_EQ(parsed[1].value("content", ""), "second");
}

TEST_F(MockJniFixture, ResultsToJstring_EmptyVector_ReturnsEmptyArray) {
    std::vector<server_task_result_ptr> results;
    jstring js = results_to_jstring_impl(env, results, string_class, string_ctor, charset_name);
    EXPECT_NE(js, nullptr);
    json parsed = json::parse(g_string_bytes);
    EXPECT_TRUE(parsed.is_array());
    EXPECT_TRUE(parsed.empty());
}

// ============================================================
// embedding_to_jfloat_array_impl
// ============================================================

namespace {

static bool g_float_new_called = false;
static jsize g_float_alloc_size = -1;
static jsize g_float_copied_size = -1;

static jfloatArray JNICALL stub_NewFloatArray(JNIEnv *, jsize n) {
    g_float_new_called = true;
    g_float_alloc_size = n;
    return reinterpret_cast<jfloatArray>(0xF1);
}
static void JNICALL stub_SetFloatArrayRegion(JNIEnv *, jfloatArray, jsize, jsize n, const jfloat *) {
    g_float_copied_size = n;
}

struct FloatArrayFixture : MockJniFixture {
    void SetUp() override {
        MockJniFixture::SetUp();
        g_float_new_called = false;
        g_float_alloc_size = -1;
        g_float_copied_size = -1;
        table.NewFloatArray = stub_NewFloatArray;
        table.SetFloatArrayRegion = stub_SetFloatArrayRegion;
        table.ExceptionCheck = [](JNIEnv *) -> jboolean { return JNI_FALSE; };
    }
};

} // namespace

TEST_F(FloatArrayFixture, EmbeddingToJfloatArray_ReturnsSentinel) {
    std::vector<float> v = {1.0f, 2.0f, 3.0f};
    auto *result = embedding_to_jfloat_array_impl(env, v, dummy_class);
    EXPECT_EQ(result, reinterpret_cast<jfloatArray>(0xF1));
}

TEST_F(FloatArrayFixture, EmbeddingToJfloatArray_AllocatesCorrectSize) {
    std::vector<float> v = {0.1f, 0.2f};
    (void)embedding_to_jfloat_array_impl(env, v, dummy_class);
    EXPECT_EQ(g_float_alloc_size, 2);
}

TEST_F(FloatArrayFixture, EmbeddingToJfloatArray_CopiesAllElements) {
    std::vector<float> v(5, 0.5f);
    (void)embedding_to_jfloat_array_impl(env, v, dummy_class);
    EXPECT_EQ(g_float_copied_size, 5);
}

TEST_F(FloatArrayFixture, EmbeddingToJfloatArray_EmptyVector_AllocatesZeroLen) {
    std::vector<float> v;
    (void)embedding_to_jfloat_array_impl(env, v, dummy_class);
    EXPECT_EQ(g_float_alloc_size, 0);
    EXPECT_FALSE(g_throw_called);
}

TEST_F(FloatArrayFixture, EmbeddingToJfloatArray_AllocFails_ThrowsOomAndReturnsNull) {
    table.NewFloatArray = [](JNIEnv *, jsize) -> jfloatArray { return nullptr; };
    std::vector<float> v = {1.0f};
    auto *result = embedding_to_jfloat_array_impl(env, v, dummy_class);
    EXPECT_EQ(result, nullptr);
    EXPECT_TRUE(g_throw_called);
    EXPECT_EQ(g_throw_message, "could not allocate embedding");
}

// A JVM that cannot allocate the array returns null with its OutOfMemoryError pending: a ThrowNew over it is a
// JNI call with an exception pending, which the spec forbids (TODO J6). The pending error is left in place.
TEST_F(FloatArrayFixture, EmbeddingToJfloatArray_AllocFailsWithTheJvmsErrorPending_LeavesItInPlace) {
    table.NewFloatArray = [](JNIEnv *, jsize) -> jfloatArray { return nullptr; };
    table.ExceptionCheck = [](JNIEnv *) -> jboolean { return JNI_TRUE; };
    std::vector<float> v = {1.0f};
    auto *result = embedding_to_jfloat_array_impl(env, v, dummy_class);
    EXPECT_EQ(result, nullptr);
    EXPECT_FALSE(g_throw_called) << "ThrowNew over the pending OutOfMemoryError";
}

// ============================================================
// tokens_to_jint_array_impl
// ============================================================

namespace {

static bool g_int_new_called = false;
static jsize g_int_alloc_size = -1;
static jsize g_int_copied_size = -1;

static jintArray JNICALL stub_NewIntArray(JNIEnv *, jsize n) {
    g_int_new_called = true;
    g_int_alloc_size = n;
    return reinterpret_cast<jintArray>(0xF2);
}
static void JNICALL stub_SetIntArrayRegion(JNIEnv *, jintArray, jsize, jsize n, const jint *) { g_int_copied_size = n; }

struct IntArrayFixture : MockJniFixture {
    void SetUp() override {
        MockJniFixture::SetUp();
        g_int_new_called = false;
        g_int_alloc_size = -1;
        g_int_copied_size = -1;
        table.NewIntArray = stub_NewIntArray;
        table.SetIntArrayRegion = stub_SetIntArrayRegion;
        table.ExceptionCheck = [](JNIEnv *) -> jboolean { return JNI_FALSE; };
    }
};

} // namespace

TEST_F(IntArrayFixture, TokensToJintArray_ReturnsSentinel) {
    std::vector<int32_t> v = {1, 2, 3};
    auto *result = tokens_to_jint_array_impl(env, v, dummy_class);
    EXPECT_EQ(result, reinterpret_cast<jintArray>(0xF2));
}

TEST_F(IntArrayFixture, TokensToJintArray_AllocatesCorrectSize) {
    std::vector<int32_t> v = {10, 20};
    (void)tokens_to_jint_array_impl(env, v, dummy_class);
    EXPECT_EQ(g_int_alloc_size, 2);
}

TEST_F(IntArrayFixture, TokensToJintArray_CopiesAllElements) {
    std::vector<int32_t> v(7, 42);
    (void)tokens_to_jint_array_impl(env, v, dummy_class);
    EXPECT_EQ(g_int_copied_size, 7);
}

TEST_F(IntArrayFixture, TokensToJintArray_EmptyVector_AllocatesZeroLen) {
    std::vector<int32_t> v;
    (void)tokens_to_jint_array_impl(env, v, dummy_class);
    EXPECT_EQ(g_int_alloc_size, 0);
    EXPECT_FALSE(g_throw_called);
}

TEST_F(IntArrayFixture, TokensToJintArray_AllocFails_ThrowsOomAndReturnsNull) {
    table.NewIntArray = [](JNIEnv *, jsize) -> jintArray { return nullptr; };
    std::vector<int32_t> v = {1};
    auto *result = tokens_to_jint_array_impl(env, v, dummy_class);
    EXPECT_EQ(result, nullptr);
    EXPECT_TRUE(g_throw_called);
    EXPECT_EQ(g_throw_message, "could not allocate token memory");
}

// ============================================================
// configure_multimodal_task_impl
// ============================================================

TEST(ConfigureMultimodalTask, TextOnlyReturnsFalseAndLeavesCliDisabled) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    EXPECT_FALSE(configure_multimodal_task_impl(task, true, {{"prompt", "hello"}}, {}));
    EXPECT_FALSE(task.cli);
    EXPECT_TRUE(task.cli_files.empty());
}

TEST(ConfigureMultimodalTask, MovesPromptAndMediaToCliTask) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    std::vector<raw_buffer> files = {{0x01, 0x02, 0x03}};
    EXPECT_TRUE(configure_multimodal_task_impl(task, true, {{"prompt", "before <__media__> after"}}, files));
    EXPECT_TRUE(task.cli);
    EXPECT_EQ(task.cli_prompt, "before <__media__> after");
    ASSERT_EQ(task.cli_files.size(), 1u);
    EXPECT_EQ(task.cli_files[0], files[0]);
}

TEST(ConfigureMultimodalTask, MediaWithoutProjectorThrows) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    EXPECT_THROW((void)configure_multimodal_task_impl(task, false, {{"prompt", "<__media__>"}}, {{0x01}}),
                 std::invalid_argument);
}

TEST(ConfigureMultimodalTask, NonStringPromptThrows) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    EXPECT_THROW((void)configure_multimodal_task_impl(task, true, {{"prompt", json::array({1, 2})}}, {{0x01}}),
                 std::invalid_argument);
}

TEST(ConfigureTaskSlot, MissingIdUsesAutomaticSelection) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    configure_task_slot_impl(task, json::object());
    EXPECT_EQ(task.id_slot, -1);
}

TEST(ConfigureTaskSlot, ExplicitIdPinsTask) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    configure_task_slot_impl(task, {{"id_slot", 3}});
    EXPECT_EQ(task.id_slot, 3);
}

// ---------------------------------------------------------------------------
// jni_guard_impl — the JNI exception boundary.
//
// Every Java_* entry point in this project runs its body inside this guard, so
// what it does with an escaping exception is a shipped contract, not a detail.
// The mock records whether ThrowNew was reached and with what message.
// ---------------------------------------------------------------------------
namespace {

struct guard_probe {
    bool threw = false;
    std::string message;
    bool exception_pending = false;
};

guard_probe g_guard_probe;

JNIEnv *make_guard_env(JNIEnv_ &fake_env, JNINativeInterface_ &iface) {
    g_guard_probe = guard_probe{};
    iface = {};
    iface.ExceptionCheck = [](JNIEnv *) -> jboolean { return g_guard_probe.exception_pending ? JNI_TRUE : JNI_FALSE; };
    iface.ThrowNew = [](JNIEnv *, jclass, const char *msg) -> jint {
        g_guard_probe.threw = true;
        g_guard_probe.message = msg != nullptr ? msg : "";
        return 0;
    };
    fake_env = {};
    fake_env.functions = &iface;
    return &fake_env;
}

// Any non-null value works: the mock ThrowNew never dereferences the class.
jclass fake_exception_class() { return reinterpret_cast<jclass>(&g_guard_probe); }

} // namespace

TEST(JniGuard, PassesThroughTheReturnValueWhenNothingThrows) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);

    const jint result = jni_guard_impl(env, fake_exception_class(), [&]() -> jint { return 42; });

    EXPECT_EQ(result, 42);
    EXPECT_FALSE(g_guard_probe.threw);
}

TEST(JniGuard, ConvertsStdExceptionIntoAJavaThrowAndReturnsZero) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);

    const jint result =
        jni_guard_impl(env, fake_exception_class(), [&]() -> jint { throw std::runtime_error("boom"); });

    EXPECT_EQ(result, 0);
    EXPECT_TRUE(g_guard_probe.threw);
    EXPECT_EQ(g_guard_probe.message, "boom");
}

// The arm that matters: an exception NOT derived from std::exception has no other backstop
// anywhere, and unwinding it across the JNI boundary is undefined behaviour.
TEST(JniGuard, ConvertsANonStdExceptionInsteadOfLettingItEscape) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);

    const jint result = jni_guard_impl(env, fake_exception_class(), [&]() -> jint { throw 17; });

    EXPECT_EQ(result, 0);
    EXPECT_TRUE(g_guard_probe.threw);
    EXPECT_EQ(g_guard_probe.message, "unknown C++ exception crossed the JNI boundary");
}

TEST(JniGuard, PointerReturningEntryPointsYieldNullptrOnThrow) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);

    const jstring result =
        jni_guard_impl(env, fake_exception_class(), [&]() -> jstring { throw std::runtime_error("boom"); });

    EXPECT_EQ(result, nullptr);
    EXPECT_TRUE(g_guard_probe.threw);
}

TEST(JniGuard, VoidEntryPointsStillReportTheException) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);

    jni_guard_impl(env, fake_exception_class(), [&]() -> void { throw std::runtime_error("boom"); });

    EXPECT_TRUE(g_guard_probe.threw);
    EXPECT_EQ(g_guard_probe.message, "boom");
}

// The JNI spec forbids most calls while a Java exception is pending, and the pending one is the
// more precise error — so the guard must leave it alone rather than overwrite it.
TEST(JniGuard, DoesNotThrowOverAnAlreadyPendingJavaException) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);
    g_guard_probe.exception_pending = true;

    const jint result =
        jni_guard_impl(env, fake_exception_class(), [&]() -> jint { throw std::runtime_error("boom"); });

    EXPECT_EQ(result, 0);
    EXPECT_FALSE(g_guard_probe.threw);
}

// JNI_OnLoad has not cached the exception class yet and JNI_OnUnload has already released it;
// a null class must never reach ThrowNew.
TEST(JniGuard, DoesNotThrowWithoutAnExceptionClass) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_guard_env(fake_env, iface);

    const jint result = jni_guard_impl(env, nullptr, [&]() -> jint { throw std::runtime_error("boom"); });

    EXPECT_EQ(result, 0);
    EXPECT_FALSE(g_guard_probe.threw);
}

// ============================================================
// jni_utf8.hpp — message text to Java as standard UTF-8 (F181)
//
// ThrowNew and NewStringUTF read Modified UTF-8, where a 4-byte sequence is invalid input:
// HotSpot mangles it, Android's CheckJNI aborts. An error message quotes paths and request text,
// so it can hold any character. The mock records which path a message took and the bytes the
// String(byte[], "UTF-8") constructor received.
// ============================================================
namespace {

struct utf8_probe {
    bool exception_pending = false;
    int throw_new_calls = 0;
    std::string throw_new_message;
    int new_string_utf_calls = 0;
    std::string new_string_utf_value;
    std::string bytes;
    std::string string_ctor_charset;
    jobject thrown = nullptr;
    jobject exception_ctor_message = nullptr;
    jclass exception_ctor_class = nullptr;
};

utf8_probe g_utf8;

jclass const kStringClass = reinterpret_cast<jclass>(0x5100);
jmethodID const kStringCtor = reinterpret_cast<jmethodID>(0x5101);
jmethodID const kExceptionCtor = reinterpret_cast<jmethodID>(0x5102);
jbyteArray const kBytes = reinterpret_cast<jbyteArray>(0x5103);
jstring const kCharsetName = reinterpret_cast<jstring>(0x5104);
jstring const kDecoded = reinterpret_cast<jstring>(0x5105);
jobject const kException = reinterpret_cast<jobject>(0x5106);
jclass const kExceptionClass = reinterpret_cast<jclass>(0x5107);

JNIEnv *make_utf8_env(JNIEnv_ &fake_env, JNINativeInterface_ &iface) {
    g_utf8 = utf8_probe{};
    iface = {};
    iface.ExceptionCheck = [](JNIEnv *) -> jboolean { return g_utf8.exception_pending ? JNI_TRUE : JNI_FALSE; };
    iface.ThrowNew = [](JNIEnv *, jclass, const char *msg) -> jint {
        g_utf8.throw_new_calls++;
        g_utf8.throw_new_message = msg != nullptr ? msg : "";
        return 0;
    };
    iface.Throw = [](JNIEnv *, jthrowable t) -> jint {
        g_utf8.thrown = t;
        return 0;
    };
    iface.NewStringUTF = [](JNIEnv *, const char *utf) -> jstring {
        g_utf8.new_string_utf_calls++;
        g_utf8.new_string_utf_value = utf != nullptr ? utf : "";
        return g_utf8.new_string_utf_value == "UTF-8" ? kCharsetName : kDecoded;
    };
    iface.FindClass = [](JNIEnv *, const char *name) -> jclass {
        return std::string(name) == "java/lang/String" ? kStringClass : nullptr;
    };
    iface.GetMethodID = [](JNIEnv *, jclass cls, const char *name, const char *sig) -> jmethodID {
        if (std::string(name) != "<init>") {
            return nullptr;
        }
        if (cls == kStringClass && std::string(sig) == "([BLjava/lang/String;)V") {
            return kStringCtor;
        }
        if (cls != kStringClass && std::string(sig) == "(Ljava/lang/String;)V") {
            return kExceptionCtor;
        }
        return nullptr;
    };
    iface.NewByteArray = [](JNIEnv *, jsize) -> jbyteArray { return kBytes; };
    iface.SetByteArrayRegion = [](JNIEnv *, jbyteArray, jsize, jsize len, const jbyte *buf) {
        g_utf8.bytes.assign(reinterpret_cast<const char *>(buf), static_cast<size_t>(len));
    };
    iface.NewObjectV = [](JNIEnv *, jclass cls, jmethodID mid, va_list args) -> jobject {
        if (mid == kStringCtor) {
            EXPECT_EQ(va_arg(args, jobject), (jobject)kBytes);
            EXPECT_EQ(va_arg(args, jobject), (jobject)kCharsetName);
            g_utf8.string_ctor_charset = "UTF-8";
            return (jobject)kDecoded;
        }
        if (mid == kExceptionCtor) {
            g_utf8.exception_ctor_class = cls;
            g_utf8.exception_ctor_message = va_arg(args, jobject);
            return kException;
        }
        return nullptr;
    };
    iface.DeleteLocalRef = [](JNIEnv *, jobject) {};
    fake_env = {};
    fake_env.functions = &iface;
    return &fake_env;
}

const char *const kEmojiMessage = "model not found: /models/\xF0\x9F\x98\x80.gguf"; // U+1F600

} // namespace

TEST(JniUtf8, AnAsciiMessageIsThrownWithThrowNew) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);

    throw_utf8_impl(env, kExceptionClass, "plain text");

    EXPECT_EQ(g_utf8.throw_new_calls, 1);
    EXPECT_EQ(g_utf8.throw_new_message, "plain text");
    EXPECT_EQ(g_utf8.thrown, nullptr);
}

// The defect: the 4-byte sequence reached ThrowNew, which reads it as Modified UTF-8.
TEST(JniUtf8, AFourByteCharacterReachesTheExceptionAsStandardUtf8Bytes) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);

    throw_utf8_impl(env, kExceptionClass, kEmojiMessage);

    EXPECT_EQ(g_utf8.throw_new_calls, 0) << "ThrowNew got: " << g_utf8.throw_new_message;
    EXPECT_EQ(g_utf8.bytes, kEmojiMessage);
    EXPECT_EQ(g_utf8.string_ctor_charset, "UTF-8");
    EXPECT_EQ(g_utf8.exception_ctor_class, kExceptionClass);
    EXPECT_EQ(g_utf8.exception_ctor_message, (jobject)kDecoded);
    EXPECT_EQ(g_utf8.thrown, kException);
}

// A pending Java exception is the more precise error, and the JNI spec forbids most calls while one
// is pending: neither path may replace it, nor call FindClass/NewObject over it.
TEST(JniUtf8, APendingExceptionIsLeftInPlaceOnBothPaths) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);
    g_utf8.exception_pending = true;

    throw_utf8_impl(env, kExceptionClass, "plain text");
    throw_utf8_impl(env, kExceptionClass, kEmojiMessage);

    EXPECT_EQ(g_utf8.throw_new_calls, 0) << "ThrowNew got: " << g_utf8.throw_new_message;
    EXPECT_EQ(g_utf8.bytes, "") << "a String was built over the pending exception";
    EXPECT_EQ(g_utf8.thrown, nullptr);
    EXPECT_EQ(new_string_utf8_impl(env, kEmojiMessage), nullptr);
    EXPECT_EQ(g_utf8.new_string_utf_calls, 0);
}

// An invalid sequence is not ours to repair either: Java's decoder replaces it with U+FFFD.
TEST(JniUtf8, AnInvalidByteSequenceIsLeftToJavasDecoder) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);

    throw_utf8_impl(env, kExceptionClass, "bad \xC3 byte");

    EXPECT_EQ(g_utf8.throw_new_calls, 0);
    EXPECT_EQ(g_utf8.bytes, "bad \xC3 byte");
    EXPECT_EQ(g_utf8.thrown, kException);
}

TEST(JniUtf8, NewStringKeepsAsciiOnNewStringUtf) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);

    EXPECT_EQ(new_string_utf8_impl(env, "done"), kDecoded);
    EXPECT_EQ(g_utf8.new_string_utf_value, "done");
    EXPECT_TRUE(g_utf8.bytes.empty());
}

TEST(JniUtf8, NewStringBuildsAFourByteCharacterFromBytes) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);

    EXPECT_EQ(new_string_utf8_impl(env, kEmojiMessage), kDecoded);
    EXPECT_EQ(g_utf8.bytes, kEmojiMessage);
    EXPECT_EQ(g_utf8.new_string_utf_value, "UTF-8") << "only the charset name may go through NewStringUTF";
}

// The JNI exception boundary carries the same messages.
TEST(JniUtf8, TheGuardReportsAFourByteCharacterAsStandardUtf8) {
    JNIEnv_ fake_env;
    JNINativeInterface_ iface;
    JNIEnv *env = make_utf8_env(fake_env, iface);

    jni_guard_impl(env, kExceptionClass, [&]() -> void { throw std::runtime_error(kEmojiMessage); });

    EXPECT_EQ(g_utf8.throw_new_calls, 0);
    EXPECT_EQ(g_utf8.bytes, kEmojiMessage);
    EXPECT_EQ(g_utf8.thrown, kException);
}

// ============================================================
// acquire_jllama_context_impl / release_jllama_context_impl / jllama_context_guard
//
// These three ARE the close()-vs-inference use-after-free defence: close() nulls the Java
// handle under g_ctx_mutex so no new acquire succeeds, then waits for `users` to reach 0
// before tearing anything down. A dropped fetch_add, or a guard whose destructor stops
// calling release, produces either a use-after-free during close() or a close() that hangs
// forever — and LlamaModelTest#testCloseDuringInference covers the mechanism only bluntly,
// end to end, on a model-gated platform.
//
// They were absent from jllama_test only because they are `inline` and never odr-used here:
// g_ctx_mutex is declared extern in jni_helpers.hpp and defined in jllama.cpp, which this
// binary does not compile. The test-local definition below is what unblocks them; it must
// stay the ONLY definition in the test binary.
// ============================================================

std::mutex g_ctx_mutex;

TEST_F(MockJniFixture, AcquireJllamaContext_NullHandle_ReturnsNullAndDoesNotCount) {
    g_mock_handle = 0;

    jllama_context *result = acquire_jllama_context_impl(env, nullptr, dummy_field);

    EXPECT_EQ(result, nullptr);
    EXPECT_FALSE(g_throw_called);
}

TEST_F(MockJniFixture, AcquireJllamaContext_ValidHandle_IncrementsUsers) {
    jllama_context ctx;
    g_mock_handle = reinterpret_cast<jlong>(&ctx);
    ASSERT_EQ(ctx.users.load(), 0);

    jllama_context *result = acquire_jllama_context_impl(env, nullptr, dummy_field);

    EXPECT_EQ(result, &ctx);
    EXPECT_EQ(ctx.users.load(), 1) << "acquire must take a user reference, or close() can free "
                                      "the context while this call is still using it";
    release_jllama_context_impl(result);
}

TEST_F(MockJniFixture, AcquireJllamaContext_NestedAcquires_CountUpAndBackDown) {
    jllama_context ctx;
    g_mock_handle = reinterpret_cast<jlong>(&ctx);

    jllama_context *a = acquire_jllama_context_impl(env, nullptr, dummy_field);
    jllama_context *b = acquire_jllama_context_impl(env, nullptr, dummy_field);
    EXPECT_EQ(ctx.users.load(), 2);

    release_jllama_context_impl(a);
    EXPECT_EQ(ctx.users.load(), 1);
    release_jllama_context_impl(b);
    EXPECT_EQ(ctx.users.load(), 0) << "every acquire must be matched, or close() waits forever";
}

TEST(ReleaseJllamaContext, NullPointerIsANoOp) {
    // delete()-style call sites release whatever acquire returned, including nullptr.
    release_jllama_context_impl(nullptr);
    SUCCEED();
}

TEST(JllamaContextGuard, DestructorReleasesTheReference) {
    jllama_context ctx;
    ctx.users.fetch_add(1, std::memory_order_relaxed);
    {
        jllama_context_guard guard{&ctx};
        EXPECT_EQ(ctx.users.load(), 1);
    }
    EXPECT_EQ(ctx.users.load(), 0) << "the guard's destructor is what covers every early return "
                                      "in REQUIRE_SERVER_CONTEXT-using entry points";
}

TEST(JllamaContextGuard, DestructorReleasesOnAnEarlyReturn) {
    // The case the guard exists for: an entry point that bails out mid-body must not leak a
    // user reference, because close() blocks until users reaches 0.
    jllama_context ctx;
    ctx.users.fetch_add(1, std::memory_order_relaxed);

    const auto entry_point_that_returns_early = [&ctx]() -> int {
        jllama_context_guard guard{&ctx};
        return 42; // early return, no explicit release
    };

    EXPECT_EQ(entry_point_that_returns_early(), 42);
    EXPECT_EQ(ctx.users.load(), 0);
}

TEST(JllamaContextGuard, NullPointerGuardIsSafe) {
    // acquire returns nullptr for a closed model; REQUIRE_SERVER_CONTEXT still constructs the
    // guard before testing ptr, so its destructor must tolerate a null.
    {
        jllama_context_guard guard{nullptr};
    }
    SUCCEED();
}
