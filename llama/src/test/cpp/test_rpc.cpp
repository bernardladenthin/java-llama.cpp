// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// RPC support: the device-selection rules of rpc_support.hpp (pure, literal inputs), and the real
// ggml-rpc client and server end to end over loopback -- no model, no second machine, no GPU.
//
// The loopback half is the runnable guard for patches/0015: it links ggml_backend_rpc_stop_server()
// and ggml_backend_rpc_server_listening(), so a bump that drops the patch fails this binary at link
// time on every platform, and it pins the two behaviours the patch exists for -- an unreachable
// server is an ordinary failure (nullptr / std::invalid_argument) rather than an abort of the
// process, and a running server can be stopped from another thread.

#include <cpp-httplib/httplib.h> // before the ggml headers, which may pull in <windows.h>

#include "c_api_test_support.hpp"
#include "llama_direct_support.hpp"
#include "rpc_support.hpp"

#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-impl.h" // ggml_cgraph::uid, which makes the RPC client cache a graph
#include "ggml-rpc.h"
#include "ggml.h"
#include "llama.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

using jllama::rpc::device_info;
using jllama::rpc::device_override;
using jllama::rpc::mmproj_device_override;
using jllama_test::metadata_context;

namespace {

device_info gpu(const std::string &name, const std::string &id = "") {
    device_info d;
    d.name = name;
    d.is_gpu = true;
    d.device_id = id;
    return d;
}

device_info igpu(const std::string &name, const std::string &backend = "Vulkan") {
    device_info d;
    d.name = name;
    d.is_igpu = true;
    d.backend = backend;
    return d;
}

device_info rpc_dev(const std::string &name, const std::string &endpoint) {
    device_info d;
    d.name = name;
    d.is_gpu = true;
    d.endpoint = endpoint;
    return d;
}

device_info cpu() {
    device_info d;
    d.name = "CPU";
    return d;
}

// fn throws std::invalid_argument whose message names every needle; unexpected is the failure when it returns. That
// failure is fatal to this function only: where the test goes on, call it through ASSERT_NO_FATAL_FAILURE.
template <class Fn>
void expect_invalid_argument(Fn fn, std::initializer_list<std::string> needles,
                             const char *unexpected = "expected std::invalid_argument") {
    try {
        fn();
        FAIL() << unexpected;
    } catch (const std::invalid_argument &e) {
        const std::string what = e.what();
        for (const std::string &needle : needles) {
            EXPECT_NE(what.find(needle), std::string::npos) << what;
        }
    }
}

} // namespace

// ---- pure rules ------------------------------------------------------------------------------

TEST(RpcSupport, OnlyADottedIpv4LiteralIsAHostTheServerCanBind) {
    for (const char *host : {"127.0.0.1", "0.0.0.0", "255.255.255.255", "10.0.0.255"}) {
        EXPECT_TRUE(jllama::rpc::is_ipv4_literal(host)) << host;
    }
    for (const char *host : {"localhost", "", "1.2.3", "1.2.3.4.5", "256.1.1.1", "999.1.1.1", "1..2.3", "1.2.3.",
                             ".1.2.3", "1.2.3.4 ", "0127.0.0.1", "1.2.3.-4", "::1", "127.1"}) {
        EXPECT_FALSE(jllama::rpc::is_ipv4_literal(host)) << host;
    }
}

TEST(RpcSupport, SplitEndpointsDropsEmptyEntries) {
    EXPECT_EQ(jllama::rpc::split_endpoints("a:1,,b:2,"), (std::vector<std::string>{"a:1", "b:2"}));
    EXPECT_TRUE(jllama::rpc::split_endpoints("").empty());
}

TEST(RpcSupport, RequestedEndpointsAccumulateAcrossRepeatedOptions) {
    const std::vector<std::string> argv = {"llama", "--rpc", "a:1,b:2", "-m", "x.gguf", "--rpc", "c:3"};
    EXPECT_EQ(jllama::rpc::requested_endpoints(argv), (std::vector<std::string>{"a:1", "b:2", "c:3"}));
}

TEST(RpcSupport, RpcAsLastArgumentWithoutValueRequestsNothing) {
    EXPECT_TRUE(jllama::rpc::requested_endpoints({"llama", "--rpc"}).empty());
}

TEST(RpcSupport, TheEnvironmentsEndpointsComeBeforeTheArgvs) {
    // a parse applies LLAMA_ARG_RPC before the argv, and every value registers its servers
    EXPECT_EQ(jllama::rpc::requested_endpoints({"llama", "--rpc", "c:3"}, "a:1,b:2"),
              (std::vector<std::string>{"a:1", "b:2", "c:3"}));
    EXPECT_EQ(jllama::rpc::requested_endpoints({"llama"}, "a:1"), (std::vector<std::string>{"a:1"}));
    EXPECT_TRUE(jllama::rpc::requested_endpoints({"llama"}, "").empty()) << "an empty variable is not set";
}

TEST(RpcSupport, AnEmptyEntryIsKeptAsUpstreamKeepsIt) {
    // upstream's add_rpc_devices splits with string_split, which keeps an empty entry, and fails to
    // register it: "a:1," was refused by the parse, and is refused by register_requested_servers now
    // that the parse no longer sees --rpc
    EXPECT_EQ(jllama::rpc::requested_endpoints({"llama", "--rpc", "a:1,"}), (std::vector<std::string>{"a:1", ""}));
    EXPECT_EQ(jllama::rpc::requested_endpoints({"llama", "--rpc", ""}), (std::vector<std::string>{""}));
    expect_invalid_argument([] { (void)jllama::rpc::register_requested_servers({"llama", "--rpc", ","}); },
                            {"empty RPC server"});
}

TEST(RpcSupport, TheParsedArgvHasNoRpcOptionLeft) {
    // register_requested_servers has registered the servers; the parse, which runs under the log lock,
    // connects to none
    EXPECT_EQ(jllama::rpc::without_rpc_options({"llama", "--rpc", "a:1", "-m", "x.gguf", "--rpc", "b:2", "-ngl", "9"}),
              (std::vector<std::string>{"llama", "-m", "x.gguf", "-ngl", "9"}));
    // a --rpc without a value stays, for the parse to refuse
    EXPECT_EQ(jllama::rpc::without_rpc_options({"llama", "-m", "x.gguf", "--rpc"}),
              (std::vector<std::string>{"llama", "-m", "x.gguf", "--rpc"}));
    // a "--rpc" at the end that is another option's value stays too
    EXPECT_EQ(jllama::rpc::without_rpc_options({"llama", "--alias", "--rpc"}),
              (std::vector<std::string>{"llama", "--alias", "--rpc"}));
}

TEST(RpcSupport, AValueOfAnotherOptionThatReadsLikeRpcIsAValue) {
    // The argv is read by position, as the parse reads it (the server's option table says how many values each
    // option takes): a value of another option that reads "--rpc" is that option's value. Read by name, the token
    // after it was taken for an endpoint and the pair cut out of the argv the parse sees.
    const std::vector<std::string> argv = {"llama", "--alias", "--rpc", "a:1", "--rpc", "b:2"};
    EXPECT_EQ(jllama::rpc::requested_endpoints(argv), (std::vector<std::string>{"b:2"}));
    EXPECT_EQ(jllama::rpc::without_rpc_options(argv), (std::vector<std::string>{"llama", "--alias", "--rpc", "a:1"}));
    // an option of two values (--control-vector-layer-range) consumes both
    EXPECT_TRUE(jllama::rpc::requested_endpoints({"llama", "--control-vector-layer-range", "--rpc", "a:1"}).empty());
}

TEST(RpcSupport, NoRpcDeviceLeavesTheArgvAlone) {
    EXPECT_FALSE(device_override({cpu(), gpu("CUDA0")}, {}).has_value());
}

TEST(RpcSupport, OnlyRequestedRpcDevicesLeaveTheArgvAlone) {
    EXPECT_FALSE(device_override({cpu(), rpc_dev("RPC0", "a:1"), gpu("CUDA0")}, {"a:1"}).has_value());
}

TEST(RpcSupport, StaleRpcDeviceOnACpuOnlyHostMeansNone) {
    EXPECT_EQ(device_override({cpu(), rpc_dev("RPC0", "a:1")}, {}).value(), "none");
}

TEST(RpcSupport, StaleRpcDeviceIsReplacedByTheLocalGpus) {
    EXPECT_EQ(device_override({cpu(), rpc_dev("RPC0", "a:1"), gpu("CUDA0"), gpu("CUDA1")}, {}).value(), "CUDA0,CUDA1");
}

TEST(RpcSupport, RequestedRpcDevicesComeFirstAndStaleOnesAreDropped) {
    const std::vector<device_info> devices = {cpu(), gpu("CUDA0"), rpc_dev("RPC0", "old:1"), rpc_dev("RPC1", "new:2"),
                                              rpc_dev("RPC2", "new:2")};
    EXPECT_EQ(device_override(devices, {"new:2"}).value(), "RPC1,RPC2,CUDA0");
}

TEST(RpcSupport, TheSameGpuSeenByTwoBackendsIsKeptOnce) {
    const std::vector<device_info> devices = {rpc_dev("RPC0", "a:1"), gpu("CUDA0", "0000:01:00.0"),
                                              gpu("Vulkan0", "0000:01:00.0"), gpu("Vulkan1", "0000:02:00.0")};
    EXPECT_EQ(device_override(devices, {}).value(), "CUDA0,Vulkan1");
}

TEST(RpcSupport, GpusWithoutADeviceIdAreNeverTreatedAsDuplicates) {
    EXPECT_EQ(device_override({rpc_dev("RPC0", "a:1"), gpu("A"), gpu("B")}, {}).value(), "A,B");
}

TEST(RpcSupport, IntegratedGpuOnlyWhenThereIsNoDiscreteOne) {
    EXPECT_EQ(device_override({rpc_dev("RPC0", "a:1"), igpu("iGPU0")}, {}).value(), "iGPU0");
    EXPECT_EQ(device_override({rpc_dev("RPC0", "a:1"), igpu("iGPU0"), gpu("CUDA0")}, {}).value(), "CUDA0");
}

TEST(RpcSupport, TheIntegratedGpusOfTheFirstIntegratedGpusBackendOnly) {
    // one integrated GPU is often seen by several backends (Vulkan and SYCL, upstream #23897): llama.cpp
    // keeps the integrated GPUs of the first one's backend, and so does the list a load is pinned to
    // (TODO R8; every iGPU was kept before)
    const std::vector<device_info> devices = {igpu("Vulkan0", "Vulkan"), igpu("SYCL0", "SYCL"),
                                              igpu("Vulkan1", "Vulkan")};
    EXPECT_EQ(jllama::rpc::default_devices(devices, {}), (std::vector<std::string>{"Vulkan0", "Vulkan1"}));
}

TEST(RpcSupport, TheDefaultListIsLlamaCppsWithoutTheRpcDevicesOfOtherLoads) {
    using jllama::rpc::default_devices;
    EXPECT_TRUE(default_devices({cpu()}, {}).empty()) << "CPU only";
    EXPECT_EQ(default_devices({cpu(), gpu("CUDA0"), gpu("CUDA1")}, {}), (std::vector<std::string>{"CUDA0", "CUDA1"}));
    EXPECT_EQ(default_devices({cpu(), gpu("CUDA0"), rpc_dev("RPC0", "a:1"), rpc_dev("RPC1", "b:2")}, {"b:2"}),
              (std::vector<std::string>{"RPC1", "CUDA0"}));
}

TEST(RpcSupport, TensorSplitTakesEveryDeviceWithBuffersOfItsOwn) {
    // llama.cpp's default for --split-mode tensor: every device that is not the CPU's, in registry order,
    // without deduplication -- here without the RPC devices of other loads
    using jllama::rpc::tensor_split_devices;
    EXPECT_EQ(tensor_split_devices({cpu(), gpu("CUDA0", "x"), gpu("Vulkan0", "x"), igpu("iGPU0"),
                                    rpc_dev("RPC0", "a:1"), rpc_dev("RPC1", "b:2")},
                                   {"b:2"}),
              (std::vector<std::string>{"CUDA0", "Vulkan0", "iGPU0", "RPC1"}));
    EXPECT_TRUE(tensor_split_devices({cpu(), rpc_dev("RPC0", "a:1")}, {}).empty());
    // OpenVINO names every device it finds an integrated GPU, and the ones it does not run on have the CPU's
    // buffers (b13646, #35655): llama.cpp skips those by their buffer type
    device_info unselected = igpu("OPENVINO1", "OPENVINO");
    unselected.cpu_buffers = true;
    EXPECT_EQ(tensor_split_devices({igpu("OPENVINO0", "OPENVINO"), unselected, cpu()}, {}),
              (std::vector<std::string>{"OPENVINO0"}));
}

TEST(RpcSupport, TheRegistryTellsWhichDevicesHaveTheCpusBuffersWhenAsked) {
    const auto of_the_cpu = [](bool asked) {
        for (const auto &device : jllama::rpc::registered_devices(asked)) {
            if (device.name == "CPU") {
                return device.cpu_buffers;
            }
        }
        ADD_FAILURE() << "no CPU device is registered";
        return false;
    };
    EXPECT_TRUE(of_the_cpu(true));
    EXPECT_FALSE(of_the_cpu(false)) << "read without a tensor split to need it";
}

TEST(RpcSupport, MmprojDeviceIsLeftAloneWithoutAStaleRpcDevice) {
    EXPECT_FALSE(mmproj_device_override({cpu(), gpu("CUDA0")}, {}).has_value());
    EXPECT_FALSE(mmproj_device_override({cpu(), rpc_dev("RPC0", "a:1")}, {"a:1"}).has_value());
}

TEST(RpcSupport, MmprojDeviceSkipsAStaleRpcDeviceTheWayClipWouldChoose) {
    // clip takes the first GPU in registry order, else the first iGPU; RPC devices are type GPU
    EXPECT_EQ(mmproj_device_override({cpu(), rpc_dev("RPC0", "a:1")}, {}).value(), "") << "CPU-only host";
    EXPECT_EQ(mmproj_device_override({gpu("CUDA0"), cpu(), rpc_dev("RPC0", "a:1")}, {}).value(), "CUDA0");
    EXPECT_EQ(mmproj_device_override({igpu("iGPU0"), cpu(), rpc_dev("RPC0", "a:1")}, {}).value(), "iGPU0");
    // a requested RPC device is as eligible as it is upstream
    EXPECT_EQ(mmproj_device_override({cpu(), rpc_dev("RPC0", "a:1"), rpc_dev("RPC1", "b:2")}, {"b:2"}).value(), "RPC1");
}

// ---- the real client and server over loopback --------------------------------------------------

TEST(RpcBuild, RpcBackendIsCompiledIn) { EXPECT_TRUE(llama_supports_rpc()); }

namespace {

// Whether something accepts connections on 127.0.0.1:port. A second bind is no test of that on Windows,
// where ggml-rpc's SO_REUSEADDR lets a socket bind a port another socket listens on. A connect that times
// out is no server either: Windows retries a refused loopback connect for about two seconds, longer than
// the probe waits, and counting the timeout as a server took every port of the range there (the RPC
// loopback tests of the Windows C++ job, Publish run 47704224925).
bool accepts_connections(int port) {
    httplib::Client probe("127.0.0.1", port);
    probe.set_connection_timeout(1, 0);
    probe.set_read_timeout(1, 0);
    const auto result = probe.Get("/");
    return result ||
           (result.error() != httplib::Error::Connection && result.error() != httplib::Error::ConnectionTimeout);
}

// Runs ggml's blocking RPC server on a thread of its own, on a port the system picks (port 0, TODO X1-13: a
// port probed for and found free can be taken before the server binds it). stop() + the destructor end it.
class loopback_server {
  public:
    // Serves the CPU: until b12931 ggml-rpc's client reported every operation as supported, so a served
    // GPU that could not run one aborted the server -- the paravirtual Metal device of the macOS CI
    // runners has no MUL_MAT. It asks the server since (RPC_CMD_SUPPORTS_OP); the transport is what these
    // tests are about, not the device behind it.
    loopback_server() : loopback_server(jllama::rpc::server_devices({"CPU"})) {}

    // the devices on endpoint ("127.0.0.1:0": a port the system picks), served by threads threads
    explicit loopback_server(std::vector<ggml_backend_dev_t> devices, std::string endpoint = "127.0.0.1:0",
                             size_t threads = 2)
        : devices_(std::move(devices)), endpoint_(std::move(endpoint)) {
        auto done = std::make_shared<std::atomic<bool>>(false);
        thread_ = std::thread([this, done, threads]() {
            ggml_backend_rpc_start_server(endpoint_.c_str(), nullptr, threads, devices_.size(), devices_.data());
            done->store(true);
        });
        // Listening, or returned because no socket could be bound.
        for (int i = 0; i < 500 && !ggml_backend_rpc_server_listening() && !done->load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (ggml_backend_rpc_server_listening()) {
            port_ = ggml_backend_rpc_server_port();
            listening_ = port_ > 0;
        } else {
            thread_.join();
        }
    }

    ~loopback_server() { stop(); }

    void stop() {
        if (thread_.joinable()) {
            ggml_backend_rpc_stop_server();
            thread_.join();
        }
    }

    bool listening() const { return listening_; }
    int port() const { return port_; }
    std::string endpoint() const { return "127.0.0.1:" + std::to_string(port_); }

  private:
    std::vector<ggml_backend_dev_t> devices_;
    std::string endpoint_;
    std::thread thread_;
    bool listening_ = false;
    int port_ = 0;
};

// A privileged port nothing listens on, and the system never picks for port 0.
std::string closed_endpoint() { return "127.0.0.1:1"; }

// y = W x with small integers, computed on the given backend.
std::vector<float> mul_mat_on(ggml_backend_t backend) {
    const int64_t k = 4;
    const int64_t n = 3;
    const ggml_context_ptr context = metadata_context(8, GGML_DEFAULT_GRAPH_SIZE);
    ggml_context *ctx = context.get();
    ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> w_data(static_cast<size_t>(k * n));
    for (size_t i = 0; i < w_data.size(); ++i) {
        w_data[i] = static_cast<float>(i) - 5.0f;
    }
    const std::vector<float> x_data = {1.0f, -2.0f, 3.0f, 0.5f};
    ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));

    EXPECT_EQ(ggml_backend_graph_compute(backend, graph), GGML_STATUS_SUCCESS);
    std::vector<float> out(static_cast<size_t>(n));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));

    ggml_backend_buffer_free(buffer);
    return out;
}

// Allocates a buffer of one tensor on backend and frees it again (a server drops its cached graphs then); whether
// the buffer was allocated.
bool free_a_buffer_on(ggml_backend_t backend) {
    const ggml_context_ptr ctx = metadata_context(ggml_tensor_overhead());
    ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    ggml_backend_buffer_free(buffer);
    return buffer != nullptr;
}

// c = a + b over vectors of four floats in a buffer of backend, a and b set to the values below (when the buffer
// was allocated), and the graph of c.
struct add_graph {
    static constexpr float a_values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    static constexpr float b_values[4] = {10.0f, 20.0f, 30.0f, 40.0f};

    ggml_context_ptr ctx = metadata_context(4, 4);
    ggml_tensor *a = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_tensor *b = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_tensor *c = ggml_add(ctx.get(), a, b);
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph *graph = nullptr;

    explicit add_graph(ggml_backend_t backend) : buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend)) {
        if (buffer != nullptr) {
            ggml_backend_tensor_set(a, a_values, 0, sizeof(a_values));
            ggml_backend_tensor_set(b, b_values, 0, sizeof(b_values));
        }
        graph = ggml_new_graph_custom(ctx.get(), 4, false);
        ggml_build_forward_expand(graph, c);
    }
};

// The first device ggml-rpc registers for server, as a load registers it; call it through ASSERT_NO_FATAL_FAILURE.
void rpc_device_of(const loopback_server &server, ggml_backend_dev_t &device) {
    ggml_backend_reg_t reg = ggml_backend_rpc_add_server(server.endpoint().c_str());
    ASSERT_NE(reg, nullptr);
    ASSERT_GE(ggml_backend_reg_dev_count(reg), 1u);
    device = ggml_backend_reg_dev_get(reg, 0);
}

} // namespace

// The real client and server: serve() starts a loopback server, connect() also connects a backend to it, each
// called through ASSERT_NO_FATAL_FAILURE; the backend is freed before the server.
class RpcLoopback : public ::testing::Test {
  protected:
    template <class... Args> void serve(Args &&...args) {
        server = std::make_unique<loopback_server>(std::forward<Args>(args)...);
        ASSERT_TRUE(server->listening()) << "no free port found for the loopback RPC server";
    }

    void connect() {
        ASSERT_NO_FATAL_FAILURE(serve());
        rpc.reset(ggml_backend_rpc_init(server->endpoint().c_str(), 0));
        ASSERT_NE(rpc.get(), nullptr);
    }

    std::unique_ptr<loopback_server> server;
    ggml_backend_ptr rpc;
};

TEST(RpcServerDevices, NamedDevicesAreFoundWithoutRegardToCaseAndDeduplicated) {
    const auto devices = jllama::rpc::server_devices({"cpu", "CPU"});
    ASSERT_EQ(devices.size(), 1u);
    EXPECT_EQ(ggml_backend_dev_type(devices[0]), GGML_BACKEND_DEVICE_TYPE_CPU);
}

TEST(RpcServerDevices, NoNamesMeansTheDefaultChoice) {
    const auto named = jllama::rpc::server_devices(std::vector<std::string>{});
    const auto fallback = jllama::rpc::server_devices();
    EXPECT_EQ(named, fallback);
    EXPECT_FALSE(named.empty());
}

TEST(RpcServerDevices, AnUnknownNameListsTheAvailableDevices) {
    expect_invalid_argument([] { (void)jllama::rpc::server_devices({"CPU", "NO-SUCH-DEVICE"}); },
                            {"unknown device 'NO-SUCH-DEVICE'", "available: ", "CPU"});
}

TEST_F(RpcLoopback, ServerComputesTheSameResultAsTheLocalCpu) {
    ASSERT_NO_FATAL_FAILURE(connect());
    const std::vector<float> remote = mul_mat_on(rpc.get());
    ggml_backend_t local = ggml_backend_cpu_init();
    const auto expected = mul_mat_on(local);
    ggml_backend_free(local);

    ASSERT_EQ(remote.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(remote[i], expected[i]) << "row " << i;
    }
}

// b13079 (upstream #33709): an asynchronous read of zero bytes (a split input without rows, its destination
// null) went to the server as a command without an answer, and the server answered it all the same: the next
// command with an answer read that one's header and ended the process. A read of no bytes sends nothing now.
TEST_F(RpcLoopback, AnAsynchronousReadOfNoBytesLeavesNoAnswerOnTheConnection) {
    ASSERT_NO_FATAL_FAILURE(connect());
    const ggml_context_ptr ctx = metadata_context(ggml_tensor_overhead() * 2);
    ggml_tensor *src = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), rpc.get());
    ASSERT_NE(buffer, nullptr);
    const float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    ggml_backend_tensor_set(src, data, 0, sizeof(data));

    ggml_backend_tensor_get_async(rpc.get(), src, nullptr, 0, 0);
    float result[4] = {};
    ggml_backend_tensor_get(src, result, 0, sizeof(result));
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(result[i], data[i]) << "at " << i;
    }
    ggml_backend_buffer_free(buffer);
}

// b13095 (upstream #34054): a server forgets every graph it cached when a buffer is freed, and the client kept the
// uids of its cached graphs, so the next compute of such a graph asked the server to recompute a graph it no longer
// had; the server closed the connection and the client ended the process ("Remote RPC server crashed or returned
// malformed response"). A model with a projector on an RPC device reaches it: the projector's load frees a buffer
// between two decodes. The client forgets its uids with the free now and sends the graph again.
TEST_F(RpcLoopback, AGraphCachedBeforeABufferWasFreedIsSentAgain) {
    ASSERT_NO_FATAL_FAILURE(connect());
    add_graph g(rpc.get());
    ASSERT_NE(g.buffer.get(), nullptr);
    g.graph->uid = 0x7e57; // a graph with a uid is cached by the client and the server
    ASSERT_EQ(ggml_backend_graph_compute(rpc.get(), g.graph), GGML_STATUS_SUCCESS);
    ASSERT_EQ(ggml_backend_graph_compute(rpc.get(), g.graph),
              GGML_STATUS_SUCCESS); // recomputed from the server's cache

    ASSERT_TRUE(free_a_buffer_on(rpc.get())); // another buffer: the server drops its cached graphs

    const float data_b2[4] = {100.0f, 200.0f, 300.0f, 400.0f};
    ggml_backend_tensor_set(g.b, data_b2, 0, sizeof(data_b2));
    ASSERT_EQ(ggml_backend_graph_compute(rpc.get(), g.graph), GGML_STATUS_SUCCESS);
    float result[4] = {};
    ggml_backend_tensor_get(g.c, result, 0, sizeof(result));
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(result[i], add_graph::a_values[i] + data_b2[i]) << "at " << i;
    }
}

namespace {
// The body of the next test, in a process of its own: a server and a client that drift apart end the process.
void a_graph_cached_after_a_free_survives_the_cache_limit() {
    loopback_server server;
    if (!server.listening()) {
        std::exit(2);
    }
    ggml_backend_t rpc = ggml_backend_rpc_init(server.endpoint().c_str(), 0);
    if (rpc == nullptr) {
        std::exit(3);
    }
    {
        add_graph g(rpc);
        const auto compute = [&](uint64_t uid) {
            g.graph->uid = uid;
            if (ggml_backend_graph_compute(rpc, g.graph) != GGML_STATUS_SUCCESS) {
                std::exit(4);
            }
        };
        for (uint64_t i = 0; i < 600; ++i) {
            compute(0x10000 + i);
        }
        (void)free_a_buffer_on(rpc); // both sides forget the 600 graphs
        const uint64_t uid_x = 0x20000;
        compute(uid_x);
        for (uint64_t i = 0; i < 500; ++i) {
            compute(0x30000 + i); // 1101 graphs since the start, 501 since the free
        }
        const float data_b2[4] = {1000.0f, 2000.0f, 3000.0f, 4000.0f};
        ggml_backend_tensor_set(g.b, data_b2, 0, sizeof(data_b2));
        compute(uid_x); // the client still counts X as cached and asks the server to recompute it
        float result[4] = {};
        ggml_backend_tensor_get(g.c, result, 0, sizeof(result));
        for (int i = 0; i < 4; ++i) {
            if (result[i] != add_graph::a_values[i] + data_b2[i]) {
                std::exit(5);
            }
        }
    } // the buffer and the context freed before the backend, as std::exit would skip it
    ggml_backend_free(rpc);
    std::exit(0);
}
} // namespace

// b13350 (upstream #34669): after a buffer is freed the server erases its cached graphs, as the client forgets
// their uids, so both caches reach GRAPH_CACHE_MAX (1024) together. Until b13349 the server kept the entries with
// a null graph, reached the limit with the graphs from before the free and evicted every graph, among them one the
// client still counted as cached; its recompute failed ("graph with uid N not found"), the server closed the
// connection and the client ended the process. Upstream's test-rpc-multi-server case, in a process of its own.
TEST_F(RpcLoopback, AGraphCachedAfterABufferWasFreedSurvivesTheCacheLimit) {
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    EXPECT_EXIT(a_graph_cached_after_a_free_survives_the_cache_limit(), ::testing::ExitedWithCode(0), "");
}

namespace {
struct copy_count {
    int calls = 0;
    std::set<std::string> names;
    std::string misnamed; // a copy whose name is not <backend>#<weight>#<suffix>
};

bool count_copies(ggml_backend_t backend, const ggml_tensor *src, ggml_tensor *dst, ggml_cgraph *, void *user_data) {
    auto *state = static_cast<copy_count *>(user_data);
    ++state->calls;
    state->names.insert(dst->name);
    const std::string prefix = std::string(ggml_backend_name(backend)) + "#" + src->name + "#";
    if (std::string(dst->name).rfind(prefix, 0) != 0) {
        state->misnamed = dst->name;
    }
    return false; // the scheduler copies itself
}
} // namespace

// b13141 (upstream #33256): a host weight that splits on another backend read -- the weights of a looped layer --
// got one copy shared by every split of that backend, alive for the whole graph. Each split gets a copy of its own
// now (one copy callback per split, the copy freed after its split), and a view of a host weight starts a split and
// gets a copy on each reader. The RPC device cannot read the CPU's buffer, as a GPU cannot: upstream's
// test-backend-sched case over the RPC backend. b13584 (#34482) names every copy <backend>#<weight>#<suffix>, the
// split's copies with the suffix s<split> (they were s<split>#<backend>#<weight>, so a callback that reads the
// weight's name between the first two '#' -- llama-imatrix, the imatrix engine -- read the backend's name); the
// weight's name is short, as in upstream's case, since a name of GGML_MAX_NAME - 1 characters now loses its suffix.
TEST_F(RpcLoopback, AHostWeightReadBySeveralSplitsIsCopiedInEachSplit) {
    ASSERT_NO_FATAL_FAILURE(connect());
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ASSERT_NE(cpu, nullptr);
    const int64_t n = 32;
    std::vector<ggml_backend_t> backends = {rpc.get(), cpu};
    const ggml_context_ptr cpu_ctx = metadata_context(2 * ggml_tensor_overhead());
    ggml_tensor *wa = ggml_new_tensor_1d(cpu_ctx.get(), GGML_TYPE_F32, n);
    ggml_set_name(wa, "blk.12.ffn_gate_up_exps.weight");
    ggml_tensor *wb = ggml_new_tensor_1d(cpu_ctx.get(), GGML_TYPE_F32, n);
    ggml_set_name(wb, "wb");
    ggml_backend_buffer_t cpu_buf = ggml_backend_alloc_ctx_tensors(cpu_ctx.get(), cpu);
    ASSERT_NE(cpu_buf, nullptr);
    ggml_backend_buffer_set_usage(cpu_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ASSERT_FALSE(ggml_backend_supports_buft(rpc.get(), ggml_backend_buffer_get_type(cpu_buf)));
    const ggml_context_ptr rpc_ctx = metadata_context(2 * ggml_tensor_overhead());
    ggml_tensor *zero = ggml_new_tensor_1d(rpc_ctx.get(), GGML_TYPE_F32, n);
    ggml_backend_buffer_t rpc_buf = ggml_backend_alloc_ctx_tensors(rpc_ctx.get(), rpc.get());
    ASSERT_NE(rpc_buf, nullptr);
    std::vector<float> data(n, 0.0f);
    ggml_backend_tensor_set(zero, data.data(), 0, ggml_nbytes(zero));
    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));
    std::fill(data.begin(), data.end(), 2.0f);
    ggml_backend_tensor_set(wb, data.data(), 0, ggml_nbytes(wb));

    const size_t graph_size = 64;
    const auto run = [&](const std::function<ggml_tensor *(ggml_context *, std::vector<ggml_tensor *> &)> &build,
                         copy_count &copies, int *n_splits) {
        const ggml_backend_sched_ptr owned_sched(ggml_backend_sched_new(
            backends.data(), nullptr, static_cast<int>(backends.size()), graph_size, false, true));
        ggml_backend_sched_t sched = owned_sched.get();
        ggml_backend_sched_set_copy_callback(sched, count_copies, &copies);
        const ggml_context_ptr context = metadata_context(graph_size + 8, graph_size); // freed before the scheduler
        ggml_context *ctx = context.get();
        ggml_cgraph *graph = ggml_new_graph_custom(ctx, graph_size, false);
        std::vector<ggml_tensor *> nodes;
        ggml_tensor *out = build(ctx, nodes);
        ggml_set_output(out);
        ggml_build_forward_expand(graph, out);
        for (ggml_tensor *node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched, node, rpc.get());
        }
        EXPECT_TRUE(ggml_backend_sched_alloc_graph(sched, graph));
        EXPECT_EQ(ggml_backend_sched_graph_compute(sched, graph), GGML_STATUS_SUCCESS);
        *n_splits = ggml_backend_sched_get_n_splits(sched);
        std::vector<float> result(n);
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        return result;
    };

    for (int passes : {1, 3}) {
        copy_count copies;
        int n_splits = 0;
        const std::vector<float> out = run(
            [&](ggml_context *ctx, std::vector<ggml_tensor *> &nodes) {
                ggml_tensor *cur = ggml_add(ctx, zero, zero);
                nodes.push_back(cur);
                for (int p = 0; p < passes; ++p) {
                    ggml_tensor *waa = ggml_add(ctx, wa, wa); // two reads of one weight in a split: one copy
                    nodes.push_back(waa);
                    cur = ggml_add(ctx, cur, waa);
                    nodes.push_back(cur);
                    cur = ggml_add(ctx, cur, wb);
                    nodes.push_back(cur);
                }
                return cur;
            },
            copies, &n_splits);
        for (int64_t i = 0; i < n; ++i) {
            ASSERT_EQ(out[i], 4.0f * passes) << passes << " passes, at " << i;
        }
        EXPECT_EQ(copies.calls, 2 * passes) << passes << " passes";
        EXPECT_EQ(static_cast<int>(copies.names.size()), 2 * passes) << passes << " passes";
        EXPECT_EQ(copies.misnamed, "") << passes << " passes";
    }

    copy_count copies;
    int n_splits = 0;
    const std::vector<float> out = run(
        [&](ggml_context *ctx, std::vector<ggml_tensor *> &nodes) {
            ggml_tensor *view = ggml_view_1d(ctx, wa, n, 0);
            ggml_tensor *cur = ggml_add(ctx, zero, zero);
            nodes.push_back(cur);
            cur = ggml_add(ctx, cur, view); // each read of the view starts a split with its own copy
            nodes.push_back(cur);
            cur = ggml_add(ctx, cur, view);
            nodes.push_back(cur);
            return cur;
        },
        copies, &n_splits);
    for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(out[i], 2.0f) << "the view, at " << i;
    }
    EXPECT_EQ(n_splits, 3);
    EXPECT_EQ(copies.calls, 2);
    EXPECT_EQ(static_cast<int>(copies.names.size()), 2);
    EXPECT_EQ(copies.misnamed, "");

    ggml_backend_buffer_free(rpc_buf);
    ggml_backend_buffer_free(cpu_buf);
    ggml_backend_free(cpu);
}

// b13074 (upstream #33716): the scheduler placed an in-place op by its sources, so an add into a tensor of the
// CPU buffer whose other source lives on the RPC device ran on the RPC backend, which cannot write the CPU's
// buffer -- the result never reached the tensor it was computed into. The op is placed on a backend that can
// write its view source now.
TEST_F(RpcLoopback, AnInPlaceOpRunsOnABackendThatCanWriteItsTensor) {
    ASSERT_NO_FATAL_FAILURE(connect());
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ASSERT_NE(cpu, nullptr);
    const int64_t n = 32;
    std::vector<ggml_backend_t> backends = {rpc.get(), cpu}; // the CPU last, as the scheduler requires
    std::vector<ggml_tensor *> zero, one;
    std::vector<ggml_context_ptr> input_ctxs;
    std::vector<ggml_backend_buffer_t> input_bufs;
    for (ggml_backend_t backend : backends) {
        input_ctxs.push_back(metadata_context(2 * ggml_tensor_overhead()));
        ggml_context *ctx = input_ctxs.back().get();
        ggml_tensor *z = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor *o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ASSERT_NE(buf, nullptr);
        const std::vector<float> zeros(n, 0.0f), ones(n, 1.0f);
        ggml_backend_tensor_set(z, zeros.data(), 0, ggml_nbytes(z));
        ggml_backend_tensor_set(o, ones.data(), 0, ggml_nbytes(o));
        zero.push_back(z);
        one.push_back(o);
        input_bufs.push_back(buf);
    }
    const size_t graph_size = 16;
    ggml_backend_sched_ptr owned_sched(
        ggml_backend_sched_new(backends.data(), nullptr, static_cast<int>(backends.size()), graph_size, false, true));
    ggml_backend_sched_t sched = owned_sched.get();
    ASSERT_NE(sched, nullptr);
    ggml_context_ptr context = metadata_context(graph_size, graph_size);
    ggml_context *ctx = context.get();
    ggml_cgraph *graph = ggml_new_graph_custom(ctx, graph_size, false);
    ggml_tensor *base = ggml_add(ctx, one[1], one[1]);  // 2, on the CPU
    ggml_tensor *mask = ggml_add(ctx, zero[0], one[0]); // 1, on the RPC device
    ggml_tensor *sum = ggml_add_inplace(ctx, base, mask);
    ggml_build_forward_expand(graph, sum);
    ggml_backend_sched_set_tensor_backend(sched, base, cpu);
    ggml_backend_sched_set_tensor_backend(sched, mask, rpc.get());
    ASSERT_TRUE(ggml_backend_sched_alloc_graph(sched, graph));
    ggml_backend_t placed = ggml_backend_sched_get_tensor_backend(sched, sum);
    ASSERT_NE(placed, nullptr);
    EXPECT_TRUE(ggml_backend_supports_buft(placed, ggml_backend_buffer_get_type(sum->buffer)))
        << ggml_backend_name(placed) << " cannot write the in-place result in "
        << ggml_backend_buffer_name(sum->buffer);
    ASSERT_EQ(ggml_backend_sched_graph_compute(sched, graph), GGML_STATUS_SUCCESS);
    std::vector<float> data(n);
    ggml_backend_tensor_get(base, data.data(), 0, ggml_nbytes(base));
    for (int64_t i = 0; i < n; ++i) {
        EXPECT_FLOAT_EQ(data[i], 3.0f) << "at " << i;
    }
    context.reset();
    owned_sched.reset();
    for (size_t b = 0; b < backends.size(); ++b) {
        ggml_backend_buffer_free(input_bufs[b]);
        input_ctxs[b].reset();
    }
    ggml_backend_free(cpu);
}

// GGML_OP_SLEEP (b12550, protocol 10.0.1) busy-waits on the device that runs it and returns its input
// as a view. Over RPC that device is the server's: the client's compute takes at least the wait, and
// the data comes back as it went in. A server whose op table lacks the new op would not wait.
TEST_F(RpcLoopback, TheSleepOperationRunsOnTheServerAndKeepsItsInput) {
    ASSERT_NO_FATAL_FAILURE(connect());

    const ggml_context_ptr context = metadata_context(4, GGML_DEFAULT_GRAPH_SIZE);
    ggml_context *ctx = context.get();
    ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    const int32_t wait_us = 300000;
    ggml_tensor *y = ggml_sleep(ctx, x, wait_us);
    ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, rpc.get());
    ASSERT_NE(buffer, nullptr);
    const std::vector<float> in = {1.5f, -2.0f, 3.25f, 0.0f};
    ggml_backend_tensor_set(x, in.data(), 0, ggml_nbytes(x));

    const auto started = std::chrono::steady_clock::now();
    EXPECT_EQ(ggml_backend_graph_compute(rpc.get(), graph), GGML_STATUS_SUCCESS);
    std::vector<float> out(in.size());
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    const auto elapsed = std::chrono::steady_clock::now() - started;

    EXPECT_GE(elapsed, std::chrono::microseconds(wait_us)) << "the server did not wait";
    EXPECT_EQ(out, in);
    ggml_backend_buffer_free(buffer);
}

// b12931 (#32532, protocol 11.0.0): the RPC device asks its server which operations the served
// device can run (RPC_CMD_SUPPORTS_OP). Until then the client answered every supports_op with true, so
// the scheduler put an operation on a served device that could not run it and the server aborted --
// the reason every computing test here serves the CPU. The CPU refuses MUL_MAT_ID over Q4_0 experts
// with F16 activations (it converts the activations to Q8_0 from F32 or BF16 only), and the RPC device
// serving the CPU must refuse it too, while it takes the same op with F32 activations.
TEST_F(RpcLoopback, TheDeviceAnswersSupportsOpAsTheServedDeviceDoes) {
    ASSERT_NO_FATAL_FAILURE(serve());
    ggml_backend_dev_t remote = nullptr;
    ASSERT_NO_FATAL_FAILURE(rpc_device_of(*server, remote));
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ASSERT_NE(cpu, nullptr);

    const ggml_context_ptr context = metadata_context(ggml_tensor_overhead() * 16);
    ggml_context *ctx = context.get();
    const int64_t k = 64;
    const int64_t n = 8;
    const int64_t n_expert = 2;
    ggml_tensor *experts = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, k, n, n_expert);
    ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_tensor *f32_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, 1);
    ggml_tensor *f16_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, k, 1, 1);
    ggml_tensor *with_f32 = ggml_mul_mat_id(ctx, experts, f32_in, ids);
    ggml_tensor *with_f16 = ggml_mul_mat_id(ctx, experts, f16_in, ids);

    ASSERT_TRUE(ggml_backend_dev_supports_op(cpu, with_f32));
    ASSERT_FALSE(ggml_backend_dev_supports_op(cpu, with_f16)) << "the CPU takes F16 activations now: pick another op";
    EXPECT_TRUE(ggml_backend_dev_supports_op(remote, with_f32));
    EXPECT_FALSE(ggml_backend_dev_supports_op(remote, with_f16)) << "the RPC device claims an op its server refuses";
}

// b13170 (#34302): the op params of a custom op are pointers of the client (a function and its user data, or the id
// string of an internal op such as qwen4exp's ggml_internal_top_k_rows), which the server dereferenced in its
// supports_op and its compute. The RPC device refuses every custom op without asking its server, so the scheduler
// runs it on another backend; the CPU it serves takes the same op.
TEST_F(RpcLoopback, TheDeviceRefusesACustomOpWhoseParamsAreClientPointers) {
    ASSERT_NO_FATAL_FAILURE(serve());
    ggml_backend_dev_t remote = nullptr;
    ASSERT_NO_FATAL_FAILURE(rpc_device_of(*server, remote));
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ASSERT_NE(cpu, nullptr);

    const ggml_context_ptr context = metadata_context(ggml_tensor_overhead() * 16);
    ggml_context *ctx = context.get();
    ggml_tensor *a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_tensor *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
    ggml_custom1_op_t neg1 = [](ggml_tensor *dst, const ggml_tensor *src, int, int, void *) {
        for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
            static_cast<float *>(dst->data)[i] = -static_cast<const float *>(src->data)[i];
        }
    };
    ggml_custom2_op_t add2 = [](ggml_tensor *dst, const ggml_tensor *x, const ggml_tensor *y, int, int, void *) {
        for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
            static_cast<float *>(dst->data)[i] =
                static_cast<const float *>(x->data)[i] + static_cast<const float *>(y->data)[i];
        }
    };
    ggml_tensor *custom1 = ggml_map_custom1(ctx, a, neg1, GGML_N_TASKS_MAX, nullptr);
    ggml_tensor *custom2 = ggml_map_custom2(ctx, a, b, add2, GGML_N_TASKS_MAX, nullptr);
    ggml_tensor *plain = ggml_add(ctx, a, b);

    ASSERT_TRUE(ggml_backend_dev_supports_op(cpu, custom1));
    ASSERT_TRUE(ggml_backend_dev_supports_op(cpu, custom2));
    EXPECT_FALSE(ggml_backend_dev_supports_op(remote, custom1)) << "the RPC device claims a custom op";
    EXPECT_FALSE(ggml_backend_dev_supports_op(remote, custom2)) << "the RPC device claims a custom op";
    EXPECT_TRUE(ggml_backend_dev_supports_op(remote, plain)) << "the RPC device refuses an ordinary op too";
}

namespace {

// A device for the RPC server that runs on the CPU and whose buffer type reports for TOP_K the output plus
// four bytes per element of its source -- the shape of Metal's TOP_K, whose scratch scales with the source.
// A CPU server reports ggml_nbytes for every tensor, so only such a device shows what the client caches.
struct expanding_cpu_device {
    static size_t get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor *tensor) {
        size_t size = ggml_nbytes(tensor);
        if (tensor->op == GGML_OP_TOP_K && tensor->src[0] != nullptr) {
            size += static_cast<size_t>(ggml_nelements(tensor->src[0])) * sizeof(float);
        }
        return size;
    }

    static ggml_backend_buffer_type_t get_buffer_type(ggml_backend_dev_t) { return &instance().buft; }

    static ggml_backend_t init_backend(ggml_backend_dev_t, const char *params) {
        ggml_backend_t backend = ggml_backend_dev_init(instance().cpu, params);
        if (backend != nullptr) {
            backend->device = &instance().dev; // the server asks the backend's device for its buffer type
        }
        return backend;
    }

    static expanding_cpu_device &instance() {
        static expanding_cpu_device device;
        return device;
    }

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_buffer_type buft{};
    ggml_backend_device dev{};

  private:
    expanding_cpu_device() {
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu);
        buft.iface = cpu_buft->iface;
        buft.iface.get_alloc_size = get_alloc_size;
        buft.device = &dev;
        buft.context = cpu_buft->context;
        dev.iface = cpu->iface;
        dev.iface.get_buffer_type = get_buffer_type;
        dev.iface.init_backend = init_backend;
        dev.reg = cpu->reg;
        dev.context = cpu->context;
    }
};

} // namespace

TEST_F(RpcLoopback, TheAllocSizeOfAnOpIsAskedAgainForALargerSource) {
    // b12971 (#33611): the client caches the server's alloc size of an op whose size may grow with its
    // sources (ggml_op_alloc_size_may_expand). The key held the op's own layout only, so a TOP_K over 4096
    // values got the size cached for one over 64, and the server's compute buffer was overrun (Metal's TOP_K,
    // CUDA's and Metal's FLASH_ATTN_EXT with the KV length). The key holds the sources' layouts now.
    expanding_cpu_device &device = expanding_cpu_device::instance();
    ASSERT_NE(device.cpu, nullptr);
    ASSERT_NO_FATAL_FAILURE(serve(std::vector<ggml_backend_dev_t>{&device.dev}));
    ggml_backend_dev_t remote = nullptr;
    ASSERT_NO_FATAL_FAILURE(rpc_device_of(*server, remote));
    ggml_backend_buffer_type_t rpc_buft = ggml_backend_dev_buffer_type(remote);

    const ggml_context_ptr context = metadata_context(ggml_tensor_overhead() * 8);
    ggml_context *ctx = context.get();
    ggml_tensor *small_top_k = ggml_top_k(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64), 4);
    ggml_tensor *large = ggml_top_k(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4096), 4);
    ASSERT_EQ(ggml_nbytes(small_top_k), ggml_nbytes(large));
    EXPECT_EQ(ggml_backend_buft_get_alloc_size(rpc_buft, small_top_k), ggml_nbytes(small_top_k) + 64 * sizeof(float));
    EXPECT_EQ(ggml_backend_buft_get_alloc_size(rpc_buft, large), ggml_nbytes(large) + 4096 * sizeof(float))
        << "the size cached for the smaller source came back for the larger one";
    // the same layout again is answered from the cache, with the same size
    EXPECT_EQ(ggml_backend_buft_get_alloc_size(rpc_buft, small_top_k), ggml_nbytes(small_top_k) + 64 * sizeof(float));
}

TEST_F(RpcLoopback, StopEndsTheServerAndFreesThePort) {
    ASSERT_NO_FATAL_FAILURE(serve());
    ASSERT_TRUE(accepts_connections(server->port())) << "the probe does not see a server that listens";
    server->stop();
    EXPECT_FALSE(ggml_backend_rpc_server_listening());
    // nothing listens on the port any more (a new server binding it proves nothing on Windows)
    EXPECT_FALSE(accepts_connections(server->port())) << "a connection to the stopped server's port was accepted";
    // and the port is free again: a new server can bind the very same endpoint
    loopback_server again(jllama::rpc::server_devices({"CPU"}), server->endpoint(), 1);
    EXPECT_TRUE(ggml_backend_rpc_server_listening());
    again.stop();
}

TEST_F(RpcLoopback, StopDisconnectsAClientThatIsStillConnected) {
    // an open backend keeps its connection -- the server is inside rpc_serve_client when stopped
    ASSERT_NO_FATAL_FAILURE(connect());
    // Must return rather than wait for the client to hang up. Without the deadline this passed on
    // Windows after 120 s, where shutdown() alone does not wake the server's blocked recv().
    const auto started = std::chrono::steady_clock::now();
    server->stop();
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(10))
        << "stop waited for the connected client instead of disconnecting it";
    EXPECT_FALSE(ggml_backend_rpc_server_listening());
}

TEST(RpcClient, UnreachableServerIsAFailureNotAnAbort) {
    EXPECT_EQ(ggml_backend_rpc_add_server(closed_endpoint().c_str()), nullptr);
}

TEST(RpcClient, MalformedEndpointIsAFailureNotAnAbort) {
    EXPECT_EQ(ggml_backend_rpc_add_server("no-port-here"), nullptr);
}

TEST(RpcClient, TheRegistrationRejectsAnUnreachableServerWithItsName) {
    expect_invalid_argument(
        [] { (void)jllama::rpc::register_requested_servers({"llama", "--rpc", closed_endpoint()}); },
        {closed_endpoint()});
}

namespace {

// The registry's name of the RPC device of endpoint (the last one registered for it); empty when there is none.
std::string registered_name_of(const std::string &endpoint) {
    std::string name;
    for (const auto &info : jllama::rpc::registered_devices()) {
        if (info.endpoint == endpoint) {
            name = info.name;
        }
    }
    return name;
}

// What pin_devices leaves of a load's parsed devices, its projector's GPU choice and its projector device, for a
// load that asked for the RPC servers requested; the defaults are a parse that named none of them.
struct pinned {
    std::vector<ggml_backend_dev_t> devices;
    bool mmproj_gpu;
    ggml_backend_dev_t mmproj;
};

pinned pin(const std::vector<std::string> &requested, std::vector<ggml_backend_dev_t> devices = {},
           bool mmproj_gpu = true, ggml_backend_dev_t mmproj = nullptr) {
    pinned p{std::move(devices), mmproj_gpu, mmproj};
    jllama::rpc::pin_devices(p.devices, false, p.mmproj_gpu, p.mmproj, requested);
    return p;
}

} // namespace

TEST(RpcClient, AStaleServerIsKeptOutOfALaterLoadThatDidNotAskForIt) {
    loopback_server server;
    ASSERT_TRUE(server.listening());
    const std::string endpoint = server.endpoint();

    // ggml's device registry is process-wide and has no unregister, so the RPC devices an earlier
    // test of this process registered are still in it -- including this test's own from a previous
    // iteration under --gtest_repeat, on another port (the loopback server picks one by the clock).
    // To the load below those are stale servers it did not ask for, so the assertions are made
    // relative to the registry as this test found it.
    std::vector<std::string> stale_names;
    for (const auto &info : jllama::rpc::registered_devices()) {
        if (!info.endpoint.empty() && info.endpoint != endpoint) {
            stale_names.push_back(info.name);
        }
    }

    // the load that asks for it registers it, and its pinned list names its own server and none of the
    // stale ones
    const auto requested = jllama::rpc::register_requested_servers({"llama", "--rpc", endpoint});
    EXPECT_EQ(requested, (std::vector<std::string>{endpoint}));
    const std::string own_name = registered_name_of(endpoint);
    ASSERT_FALSE(own_name.empty()) << endpoint;
    const auto names = [](const std::vector<ggml_backend_dev_t> &list) {
        std::vector<std::string> out;
        for (ggml_backend_dev_t dev : list) {
            if (dev != nullptr) {
                out.push_back(ggml_backend_dev_name(dev));
            }
        }
        return out;
    };
    {
        const auto [devices, mmproj_gpu, mmproj] = pin(requested);
        ASSERT_FALSE(devices.empty());
        EXPECT_EQ(devices.back(), nullptr) << "null-terminated like parse_device_list";
        const auto listed = names(devices);
        ASSERT_FALSE(listed.empty());
        EXPECT_EQ(listed.front(), own_name) << "the requested RPC devices come first, as in llama.cpp's default";
        for (const auto &name : stale_names) {
            EXPECT_EQ(std::find(listed.begin(), listed.end(), name), listed.end()) << name;
        }
        // clip's default: the first GPU in registry order, which on this host may be the requested server
        ASSERT_TRUE(!mmproj_gpu || mmproj != nullptr);
        if (mmproj != nullptr) {
            EXPECT_EQ(std::find(stale_names.begin(), stale_names.end(), std::string(ggml_backend_dev_name(mmproj))),
                      stale_names.end());
        }
    }

    // a later load without --rpc is pinned to a list without any RPC device, and so is its projector
    {
        const auto [devices, mmproj_gpu, mmproj] = pin({});
        ASSERT_FALSE(devices.empty());
        EXPECT_EQ(devices.back(), nullptr);
        for (ggml_backend_dev_t dev : devices) {
            if (dev != nullptr) {
                EXPECT_FALSE(jllama::rpc::is_rpc_device(dev)) << ggml_backend_dev_name(dev);
            }
        }
        if (mmproj != nullptr) {
            EXPECT_FALSE(jllama::rpc::is_rpc_device(mmproj)) << ggml_backend_dev_name(mmproj);
        }
    }

    // a choice the caller made is kept: a device list (--device, LLAMA_ARG_DEVICE; the parse made the
    // projector follow it), a projector kept on the CPU (--no-mmproj-offload, LLAMA_ARG_MMPROJ_OFFLOAD)
    // or named (--mmproj-device, MTMD_BACKEND_DEVICE)
    {
        const auto [devices, mmproj_gpu, mmproj] = pin({}, {nullptr}, false); // -dev none, --no-mmproj-offload
        EXPECT_EQ(devices, (std::vector<ggml_backend_dev_t>{nullptr}));
        EXPECT_FALSE(mmproj_gpu);
        EXPECT_EQ(mmproj, nullptr);
    }
    {
        ggml_backend_dev_t own = ggml_backend_dev_by_name(own_name.c_str());
        const auto [devices, mmproj_gpu, mmproj] = pin({}, {}, true, own);
        EXPECT_TRUE(mmproj_gpu);
        EXPECT_EQ(mmproj, own) << "a projector device the caller named is not replaced";
    }

    // the params-level guard for TextToSpeech / LlamaTrainer, which never parse an argv
    std::vector<ggml_backend_dev_t> params_devices;
    const auto mmproj = jllama::rpc::exclude_stale_devices(params_devices);
    ASSERT_FALSE(params_devices.empty());
    EXPECT_EQ(params_devices.back(), nullptr) << "null-terminated like parse_device_list";
    for (size_t i = 0; i + 1 < params_devices.size(); ++i) {
        ASSERT_NE(params_devices[i], nullptr);
        EXPECT_FALSE(jllama::rpc::is_rpc_device(params_devices[i])) << ggml_backend_dev_name(params_devices[i]);
    }
    ASSERT_TRUE(mmproj.has_value());
    if (!mmproj->empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(mmproj->c_str());
        ASSERT_NE(dev, nullptr);
        EXPECT_FALSE(jllama::rpc::is_rpc_device(dev));
    }
    // an explicit device list is kept as it is
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    std::vector<ggml_backend_dev_t> chosen = {cpu_dev, nullptr};
    (void)jllama::rpc::exclude_stale_devices(chosen);
    EXPECT_EQ(chosen, (std::vector<ggml_backend_dev_t>{cpu_dev, nullptr}));

    // and a registered RPC device can never be served back out by name (it would forward to itself)
    size_t checked = 0;
    for (const auto &info : jllama::rpc::registered_devices()) {
        if (!info.endpoint.empty()) {
            try {
                (void)jllama::rpc::server_devices({info.name});
                ADD_FAILURE() << "served the RPC device " << info.name;
            } catch (const std::invalid_argument &e) {
                EXPECT_NE(std::string(e.what()).find("itself a remote RPC device"), std::string::npos) << e.what();
            }
            ++checked;
        }
    }
    EXPECT_GT(checked, 0u);
}

TEST(RpcClient, ARegisteredServerThatWentAwayIsReportedOnTheNextRegistration) {
    std::string endpoint;
    {
        loopback_server server;
        ASSERT_TRUE(server.listening());
        endpoint = server.endpoint();
        jllama::rpc::register_server(endpoint);
        EXPECT_TRUE(jllama::rpc::is_registered(endpoint));
    }
    // ggml-rpc answers the endpoint from its cache, without contacting the server ...
    EXPECT_NE(ggml_backend_rpc_add_server(endpoint.c_str()), nullptr);
    // ... so the registration asks the server itself (patches/0015 exposes the device count), and
    // the load fails now instead of at the first tensor upload
    expect_invalid_argument([&] { jllama::rpc::register_server(endpoint); }, {endpoint},
                            "a server that went away was registered");
}

TEST(RpcClient, TheEnvironmentsServersAreRegisteredAndAnUnreachableOneIsRefused) {
    // upstream's parse registers LLAMA_ARG_RPC's servers itself, so register_requested_servers registers
    // them too: before the parse (outside its lock), with the same message for an unreachable one
    const jllama_test::at_scope_exit unset([] { jllama_test::set_env("LLAMA_ARG_RPC", nullptr); });
    jllama_test::set_env("LLAMA_ARG_RPC", closed_endpoint().c_str());
    ASSERT_NO_FATAL_FAILURE(expect_invalid_argument(
        [] { (void)jllama::rpc::register_requested_servers({"llama", "-m", "x.gguf"}); }, {closed_endpoint()}));
    loopback_server server;
    ASSERT_TRUE(server.listening());
    jllama_test::set_env("LLAMA_ARG_RPC", server.endpoint().c_str());
    const auto requested = jllama::rpc::register_requested_servers({"llama", "-m", "x.gguf"});
    EXPECT_EQ(requested, (std::vector<std::string>{server.endpoint()}));
    EXPECT_TRUE(jllama::rpc::is_registered(server.endpoint()));
    // Other tests of this process leave RPC devices behind; the pinned list keeps them out and names
    // the environment's server: this load asked for it.
    const std::string name = registered_name_of(server.endpoint());
    ASSERT_FALSE(name.empty());
    const std::vector<ggml_backend_dev_t> devices = pin(requested).devices;
    ASSERT_FALSE(devices.empty());
    ASSERT_NE(devices.front(), nullptr);
    EXPECT_EQ(std::string(ggml_backend_dev_name(devices.front())), name);
}

TEST(RpcClient, AGoneServersDeviceReportsNoMemoryInsteadOfAborting) {
    // common_params_print_info() lists the memory of EVERY registered device at -lv 4, and --list-devices does
    // too; a server that stopped after registering must not take the process down there.
    std::string endpoint;
    {
        loopback_server server;
        ASSERT_TRUE(server.listening());
        endpoint = server.endpoint();
        jllama::rpc::register_server(endpoint);
    }
    bool found = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (jllama::rpc::is_rpc_device(dev) && endpoint == ggml_backend_dev_description(dev)) {
            found = true;
            size_t free = 1;
            size_t total = 1;
            ggml_backend_dev_memory(dev, &free, &total);
            EXPECT_EQ(free, 0u);
            EXPECT_EQ(total, 0u);
        }
    }
    EXPECT_TRUE(found) << "the stopped server's device should still be in the registry";
}

namespace {

#ifdef _WIN32
using fake_fd = SOCKET;
const fake_fd no_fd = INVALID_SOCKET;
void close_fake_fd(fake_fd fd) { closesocket(fd); }
#else
using fake_fd = int;
const fake_fd no_fd = -1;
void close_fake_fd(fake_fd fd) { close(fd); }
#endif

bool recv_all(fake_fd fd, void *data, size_t size) {
    auto *bytes = static_cast<char *>(data);
    while (size != 0) {
        const auto n = recv(fd, bytes, static_cast<int>(size), 0);
        if (n <= 0) {
            return false;
        }
        bytes += n;
        size -= static_cast<size_t>(n);
    }
    return true;
}

bool send_all(fake_fd fd, const void *data, size_t size) {
    const auto *bytes = static_cast<const char *>(data);
    while (size != 0) {
        const auto n = send(fd, bytes, static_cast<int>(size), 0);
        if (n <= 0) {
            return false;
        }
        bytes += n;
        size -= static_cast<size_t>(n);
    }
    return true;
}

// A stand-in RPC server that answers the handshake and the device count, nothing else: what a
// registration asks. A real server serves one device per backend it is given, and a CPU-only host has
// one, so a server that serves fewer devices after a restart cannot be built from ggml's own here.
// Protocol 11 (test_rpc_comm.cpp holds the layout): a command is its byte, a uint64 size and the
// payload; an answer is a uint64 size and the payload, in native byte order.
class device_count_server {
  public:
    // port 0: any free port
    device_count_server(uint32_t devices, int port) : devices_(devices) {
#ifdef _WIN32
        WSADATA data;
        WSAStartup(MAKEWORD(2, 2), &data);
#endif
        listener_ = socket(AF_INET, SOCK_STREAM, 0);
#ifndef _WIN32
        const int yes = 1;
        setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (listener_ == no_fd || bind(listener_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
            listen(listener_, 4) != 0) {
            return;
        }
        socklen_t len = sizeof(addr);
        getsockname(listener_, reinterpret_cast<sockaddr *>(&addr), &len);
        port_ = ntohs(addr.sin_port);
        thread_ = std::thread([this]() { serve(); });
    }

    ~device_count_server() {
        stop_.store(true);
        if (thread_.joinable()) {
            thread_.join();
        }
        if (listener_ != no_fd) {
            close_fake_fd(listener_);
        }
    }

    device_count_server(const device_count_server &) = delete;
    device_count_server &operator=(const device_count_server &) = delete;

    bool listening() const { return port_ != 0; }
    int port() const { return port_; }
    std::string endpoint() const { return "127.0.0.1:" + std::to_string(port_); }

  private:
    void serve() {
        while (!stop_.load()) {
            fd_set readable;
            FD_ZERO(&readable);
            FD_SET(listener_, &readable);
            timeval wait{0, 50000};
            if (select(static_cast<int>(listener_ + 1), &readable, nullptr, nullptr, &wait) <= 0) {
                continue;
            }
            const fake_fd client = accept(listener_, nullptr, nullptr);
            if (client != no_fd) {
                answer(client);
                close_fake_fd(client);
            }
        }
    }

    void answer(fake_fd client) const {
        const uint8_t hello = 14;
        const uint8_t device_count = 15;
        uint8_t cmd = 0;
        uint64_t size = 0;
        std::vector<uint8_t> payload;
        if (!recv_all(client, &cmd, 1) || cmd != hello || !recv_all(client, &size, sizeof(size)) || size != 24) {
            return;
        }
        payload.resize(24);
        std::array<uint8_t, 28> response{};
        response[0] = RPC_PROTO_MAJOR_VERSION;
        uint64_t response_size = response.size();
        if (!recv_all(client, payload.data(), payload.size()) ||
            !send_all(client, &response_size, sizeof(response_size)) ||
            !send_all(client, response.data(), response.size())) {
            return;
        }
        while (recv_all(client, &cmd, 1) && recv_all(client, &size, sizeof(size)) && size <= 1024) {
            payload.resize(static_cast<size_t>(size));
            if (!recv_all(client, payload.data(), payload.size()) || cmd != device_count) {
                return;
            }
            response_size = sizeof(devices_);
            if (!send_all(client, &response_size, sizeof(response_size)) ||
                !send_all(client, &devices_, sizeof(devices_))) {
                return;
            }
        }
    }

    uint32_t devices_;
    fake_fd listener_ = no_fd;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
};

} // namespace

TEST(RpcClient, AServerRestartedWithFewerDevicesIsRefusedOnTheNextRegistration) {
    // ggml-rpc numbers an endpoint's devices once, when it first registers it, and ggml has no
    // unregister: a server restarted on the same port with fewer devices kept them all registered,
    // and the first command for a device index it no longer has aborted the process
    // (RPC_STATUS_ASSERT). Fewer devices than were registered are refused now; more are fine, the
    // registered ones are still there (TODO R7).
    int port = 0;
    std::string endpoint;
    {
        device_count_server server(2, 0);
        ASSERT_TRUE(server.listening());
        port = server.port();
        endpoint = server.endpoint();
        jllama::rpc::register_server(endpoint);
        ggml_backend_reg_t reg = ggml_backend_rpc_add_server(endpoint.c_str()); // from ggml-rpc's cache
        ASSERT_NE(reg, nullptr);
        EXPECT_EQ(ggml_backend_reg_dev_count(reg), 2u);
    }
    {
        device_count_server server(1, port);
        ASSERT_TRUE(server.listening()) << "port " << port << " could not be bound again";
        ASSERT_NO_FATAL_FAILURE(expect_invalid_argument([&] { jllama::rpc::register_server(endpoint); },
                                                        {endpoint, "1 device", "2 "},
                                                        "a server serving fewer devices than were registered was "
                                                        "registered"));
    }
    {
        device_count_server server(3, port);
        ASSERT_TRUE(server.listening()) << "port " << port << " could not be bound again";
        EXPECT_NO_THROW(jllama::rpc::register_server(endpoint));
    }
}
