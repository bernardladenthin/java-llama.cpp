// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// Real TCP protocol-v11 clients of the C API used by JNI/FFM. No models, GPU or external network.
// Each scenario runs in a fresh subprocess: a regression in stop must produce a bounded failure,
// rather than hang the test runner or leave a server thread affecting the following cases.

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "jllama_api.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

namespace {

using namespace std::chrono_literals;
#ifdef _WIN32
using fd_t = SOCKET;
constexpr fd_t invalid_fd = INVALID_SOCKET;
void close_fd(fd_t fd) { closesocket(fd); }
#else
using fd_t = int;
constexpr fd_t invalid_fd = -1;
void close_fd(fd_t fd) { close(fd); }
#endif

void require(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "RPC comm regression: %s\n", message);
        std::fflush(stderr);
        std::_Exit(1);
    }
}

void init_sockets() {
#ifdef _WIN32
    static const bool initialized = []() {
        WSADATA data;
        return WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    require(initialized, "WSAStartup failed");
#endif
}

struct socket_owner {
    fd_t fd = invalid_fd;
    explicit socket_owner(fd_t value = invalid_fd) : fd(value) {}
    ~socket_owner() {
        if (fd != invalid_fd) {
            close_fd(fd);
        }
    }
    socket_owner(const socket_owner &) = delete;
    socket_owner &operator=(const socket_owner &) = delete;
};

sockaddr_in address(const char *host, int port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = inet_addr(host);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    return addr;
}

fd_t new_socket() {
    fd_t fd = socket(AF_INET, SOCK_STREAM, 0);
    require(fd != invalid_fd, "socket creation failed");
#ifdef _WIN32
    const DWORD timeout = 5000;
#else
    const timeval timeout{5, 0};
#endif
    require(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&timeout), sizeof(timeout)) == 0,
            "receive timeout setup failed");
    require(setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&timeout), sizeof(timeout)) == 0,
            "send timeout setup failed");
#ifdef SO_NOSIGPIPE
    const int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
    return fd;
}

bool can_bind(const char *host, int port) {
    socket_owner sock(new_socket());
    auto addr = address(host, port);
    return bind(sock.fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0;
}

int free_port() {
    socket_owner sock(new_socket());
    auto addr = address("127.0.0.1", 0);
    require(bind(sock.fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0, "ephemeral bind failed");
#ifdef _WIN32
    int len = sizeof(addr);
#else
    socklen_t len = sizeof(addr);
#endif
    require(getsockname(sock.fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0, "getsockname failed");
    return ntohs(addr.sin_port);
}

fd_t try_connect(const char *host, int port) {
    socket_owner sock(new_socket());
    auto addr = address(host, port);
    if (connect(sock.fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        return invalid_fd;
    }
    fd_t result = sock.fd;
    sock.fd = invalid_fd;
    return result;
}

template <class Predicate> bool eventually(Predicate predicate, std::chrono::milliseconds budget = 5s) {
    const auto deadline = std::chrono::steady_clock::now() + budget;
    do {
        if (predicate()) {
            return true;
        }
        std::this_thread::sleep_for(5ms);
    } while (std::chrono::steady_clock::now() < deadline);
    return predicate();
}

void send_bytes(fd_t fd, const void *data, size_t size) {
    auto bytes = static_cast<const char *>(data);
    while (size != 0) {
#ifdef MSG_NOSIGNAL
        const int flags = MSG_NOSIGNAL;
#else
        const int flags = 0;
#endif
        const auto n = send(fd, bytes, static_cast<int>(size), flags);
        require(n > 0, "wire send failed");
        bytes += n;
        size -= static_cast<size_t>(n);
    }
}

void recv_bytes(fd_t fd, void *data, size_t size) {
    auto bytes = static_cast<char *>(data);
    while (size != 0) {
        const auto n = recv(fd, bytes, static_cast<int>(size), 0);
        require(n > 0, "wire receive failed or timed out");
        bytes += n;
        size -= static_cast<size_t>(n);
    }
}

void command(fd_t fd, uint8_t cmd, const void *payload, uint64_t size) {
    // Like upstream, the protocol sends fixed-width fields in native byte order.
    send_bytes(fd, &cmd, sizeof(cmd));
    send_bytes(fd, &size, sizeof(size));
    send_bytes(fd, payload, static_cast<size_t>(size));
}

void hello(fd_t fd) {
    std::array<uint8_t, 24> caps{};
    command(fd, 14, caps.data(), caps.size());
    uint64_t size = 0;
    recv_bytes(fd, &size, sizeof(size));
    require(size == 28, "HELLO response changed: update the protocol-v11 fixture");
    std::array<uint8_t, 28> response{};
    recv_bytes(fd, response.data(), response.size());
    // b12217 (#29413): the fourth byte, padding until then, carries server feature flags
    // b12931 (#32532): 11.0.0, RPC_CMD_SUPPORTS_OP appended after COMM_FREE; the commands used here kept their numbers
    require(response[0] == 11, "expected RPC protocol v11");
}

void comm_init(fd_t fd, int port, bool rank_one, uint32_t world = 2) {
    struct request {
        uint32_t device, rank, world, port;
        char host[64];
    } req{0, rank_one ? 1u : 0u, world, static_cast<uint32_t>(port), "127.0.0.1"};
    static_assert(sizeof(req) == 80, "COMM_INIT wire layout changed");
    command(fd, 20, &req, sizeof(req));
}

// Observe the real listener without occupying its port (a bind probe can race create_server),
// connecting a recovery peer, or adding a production test hook. Debug logs are enabled before
// the backend is initialized in this fresh subprocess. A changed log/protocol fails explicitly.
struct trace_state {
    std::string peer_endpoint;
    std::atomic<bool> listening{false};
    std::atomic<bool> accepted{false};
};

void trace_rpc(ggml_log_level, const char *text, void *context) {
    auto &state = *static_cast<trace_state *>(context);
    if (std::strstr(text, "[create_server] listening on ") && std::strstr(text, state.peer_endpoint.c_str())) {
        state.listening = true;
    }
    if (state.listening && std::strstr(text, "[accept] accepted client connection")) {
        state.accepted = true;
    }
}

class watchdog {
  public:
    watchdog()
        : thread_([this]() {
              std::unique_lock<std::mutex> lock(mutex_);
              if (!changed_.wait_for(lock, 25s, [this]() { return done_; })) {
                  require(false, "subprocess exceeded the 25-second safety deadline");
              }
          }) {}
    ~watchdog() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        changed_.notify_all();
        thread_.join();
    }

  private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool done_ = false;
    std::thread thread_;
};

class running_server {
  public:
    // Port 0 (the default): the system picks a free one, which port() names once the server listens (TODO
    // X1-13: a port found free can be taken by another program before the server binds it).
    explicit running_server(const char *host = "127.0.0.1", int port = 0)
        : worker_([this, host, port]() {
              status_ = jllama_rpc_server_serve(host, port, 1, nullptr, "CPU");
              done_ = true;
          }) {
        require(eventually([this]() { return jllama_rpc_server_listening() || done_.load(); }),
                "server startup timed out");
        require(jllama_rpc_server_listening(), "server failed to bind");
        port_ = jllama_rpc_server_port();
        require(port_ > 0, "the listening server names no port");
    }
    int port() const { return port_; }
    ~running_server() { stop(); }
    void stop(std::chrono::milliseconds budget = 5s) {
        if (!worker_.joinable()) {
            return;
        }
        std::atomic<bool> stopped{false};
        jllama_status stop_status = JLLAMA_STATUS_ERROR;
        std::thread stopper([&]() {
            stop_status = jllama_rpc_server_stop();
            stopped = true;
        });
        require(eventually([&]() { return stopped.load() && done_.load(); }, budget),
                "stop/serve exceeded its test deadline without help from a peer");
        stopper.join();
        worker_.join();
        require(stop_status == JLLAMA_STATUS_OK && status_ == JLLAMA_STATUS_OK, "stop/serve returned an error");
        require(!jllama_rpc_server_listening(), "listener flag survived stop");
    }

  private:
    std::atomic<bool> done_{false};
    jllama_status status_ = JLLAMA_STATUS_ERROR;
    int port_ = 0;
    std::thread worker_;
};

enum class scenario {
    bind_local,
    bind_network,
    no_peer,
    rank_zero_handshake,
    rank_one_handshake,
    established,
    // b12079 (#28967): rank 0 accepts world - 1 peers, in whatever order they connect
    three_ranks_refused,
    second_peer_missing,
};

// A fake peer's side of the setup with rank 0: the capability exchange, then its rank.
void join_as_rank(fd_t fd, uint32_t rank) {
    std::array<uint8_t, 24> caps{};
    send_bytes(fd, caps.data(), caps.size());
    recv_bytes(fd, caps.data(), caps.size());
    send_bytes(fd, &rank, sizeof(rank));
}

void run_scenario(scenario mode) {
    init_sockets();
#ifdef _WIN32
    _putenv_s("GGML_RPC_DEBUG", "2");
#else
    setenv("GGML_RPC_DEBUG", "2", 1);
#endif
    watchdog deadline;
    running_server server(mode == scenario::bind_network ? "0.0.0.0" : "127.0.0.1");
    const int main_port = server.port();
    socket_owner client(try_connect("127.0.0.1", main_port));
    require(client.fd != invalid_fd, "main connection failed");
    hello(client.fd);
    // probed: the client names the port the server opens its peer listener on, and ggml-rpc has no way to
    // ask for one the system picks (the race of TODO X1-13 is left here)
    const int peer_port = free_port();
    trace_state trace;
    trace.peer_endpoint = ":" + std::to_string(peer_port) + "\n";
    ggml_log_set(trace_rpc, &trace);
    socket_owner listener;
    if (mode == scenario::rank_one_handshake) {
        listener.fd = new_socket();
        auto addr = address("127.0.0.1", peer_port);
        require(bind(listener.fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0, "fake peer bind failed");
        require(listen(listener.fd, 1) == 0, "fake peer listen failed");
    }
    const bool three_ranks = mode == scenario::three_ranks_refused || mode == scenario::second_peer_missing;
    comm_init(client.fd, peer_port, mode == scenario::rank_one_handshake, three_ranks ? 3 : 2);
    socket_owner peer;
    socket_owner second_peer;
    if (three_ranks) {
        // The first peer to connect is rank 2: rank 0 must sort the sockets by the rank each one
        // names, not by the order of the accepts.
        require(eventually([&]() { return trace.listening.load(); }), "COMM_INIT did not open its listener");
        peer.fd = try_connect("127.0.0.1", peer_port);
        require(peer.fd != invalid_fd, "first peer connection failed");
        join_as_rank(peer.fd, 2);
        if (mode == scenario::three_ranks_refused) {
            second_peer.fd = try_connect("127.0.0.1", peer_port);
            require(second_peer.fd != invalid_fd, "second peer connection failed");
            join_as_rank(second_peer.fd, 1);
            // The communicator negotiation: rank 0 reads one byte from rank 1, then from rank 2, and
            // answers each with the bytes of all three ranks. No rank here has a backend communicator,
            // and the pairwise fallback covers two ranks only, so the setup is refused -- with an
            // answer, not a hang or an abort.
            const uint8_t no_backend_communicator = 0;
            send_bytes(second_peer.fd, &no_backend_communicator, sizeof(no_backend_communicator));
            send_bytes(peer.fd, &no_backend_communicator, sizeof(no_backend_communicator));
            for (fd_t fd : {second_peer.fd, peer.fd}) {
                std::array<uint8_t, 3> all_ranks{1, 1, 1};
                recv_bytes(fd, all_ranks.data(), all_ranks.size());
                require(all_ranks == std::array<uint8_t, 3>{0, 0, 0}, "three CPU ranks negotiated a communicator");
            }
            uint64_t size = 0;
            uint8_t ok = 1;
            recv_bytes(client.fd, &size, sizeof(size));
            require(size == 1, "COMM_INIT response size changed");
            recv_bytes(client.fd, &ok, sizeof(ok));
            require(ok == 0, "COMM_INIT accepted three ranks without a backend communicator");
        }
        // second_peer_missing: rank 0 now waits in its second accept, which the stop below must end
    } else if (mode == scenario::rank_one_handshake) {
        // select bounds accept even with the old implementation. No model is needed to reach it.
        fd_set read_set;
        FD_ZERO(&read_set);
        FD_SET(listener.fd, &read_set);
        timeval timeout{5, 0};
        require(select(static_cast<int>(listener.fd + 1), &read_set, nullptr, nullptr, &timeout) > 0,
                "rank one did not connect to the fake peer");
        peer.fd = accept(listener.fd, nullptr, nullptr);
        require(peer.fd != invalid_fd, "fake peer accept failed");
        std::array<uint8_t, 24> caps{};
        recv_bytes(peer.fd, caps.data(), caps.size()); // server is now waiting for our caps
    } else {
        require(eventually([&]() { return trace.listening.load(); }), "COMM_INIT did not open its listener");
        if (mode == scenario::bind_local || mode == scenario::bind_network) {
            socket_owner other(try_connect("127.0.0.2", peer_port));
            require((other.fd != invalid_fd) == (mode == scenario::bind_network),
                    "COMM_INIT did not preserve the configured bind address");
        }
        if (mode != scenario::no_peer && mode != scenario::bind_network) {
            peer.fd = try_connect("127.0.0.1", peer_port);
            require(peer.fd != invalid_fd, "peer connection failed");
            require(eventually([&]() { return trace.accepted.load(); }), "server did not accept the peer");
        }
        if (mode == scenario::established || mode == scenario::bind_local) {
            std::array<uint8_t, 24> caps{};
            send_bytes(peer.fd, caps.data(), caps.size());
            recv_bytes(peer.fd, caps.data(), caps.size());
            // b12079 (#28967): a peer names its rank after the capability exchange, and the ranks
            // then agree on the communicator -- every rank sends one byte (whether its backend
            // has one; this fake peer has none) and rank 0 answers with the bytes of all ranks.
            // Without a backend communicator on both sides the pair falls back to the pairwise path.
            const uint32_t peer_rank = 1;
            send_bytes(peer.fd, &peer_rank, sizeof(peer_rank));
            const uint8_t no_backend_communicator = 0;
            send_bytes(peer.fd, &no_backend_communicator, sizeof(no_backend_communicator));
            std::array<uint8_t, 2> all_ranks{};
            recv_bytes(peer.fd, all_ranks.data(), all_ranks.size());
            require(all_ranks[0] == 0 && all_ranks[1] == 0, "the CPU pair negotiated a backend communicator");
            uint64_t size = 0;
            uint8_t ok = 0;
            recv_bytes(client.fd, &size, sizeof(size));
            require(size == 1, "COMM_INIT response size changed");
            recv_bytes(client.fd, &ok, sizeof(ok));
            require(ok == 1, "COMM_INIT rejected a valid pair");
        }
    }
    server.stop();
    // No recovery peer is supplied. Stop must have closed both ports by itself.
    socket_owner old_main(try_connect("127.0.0.1", main_port));
    socket_owner old_peer(try_connect("127.0.0.1", peer_port));
    require(old_main.fd == invalid_fd, "main listener survived shutdown");
    if (mode != scenario::rank_one_handshake) {
        require(old_peer.fd == invalid_fd, "peer listener survived shutdown");
    }
    for (int port : {main_port, peer_port}) {
        if (mode == scenario::rank_one_handshake && port == peer_port) {
            continue; // this listener belongs to the test, not the RPC server
        }
        running_server restarted("127.0.0.1", port);
        socket_owner next(try_connect("127.0.0.1", port));
        require(next.fd != invalid_fd, "restart could not reuse the old port");
        hello(next.fd);
        restarted.stop();
    }
    ggml_log_set(nullptr, nullptr);
}

// b12658 (#32651): the server checks a client's request in one place, before ggml's own asserts see
// it, so a request that ended the server's process now ends only its connection. The wire structs
// below mirror ggml-rpc.cpp's, packed as there.
#pragma pack(push, 1)
struct wire_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];
    int32_t use_count;
};
struct alloc_buffer_request {
    uint32_t device;
    uint64_t size;
};
struct alloc_buffer_answer {
    uint64_t remote_ptr;
    uint64_t remote_size;
};
struct buffer_get_base_request {
    uint64_t remote_ptr;
};
struct buffer_get_base_answer {
    uint64_t base_ptr;
};
struct get_tensor_request {
    wire_tensor tensor;
    uint64_t offset;
    uint64_t size;
};
#pragma pack(pop)
static_assert(sizeof(wire_tensor) == 296, "rpc_tensor wire layout changed: update the protocol-v11 fixture");

constexpr uint8_t cmd_alloc_buffer = 0;
constexpr uint8_t cmd_buffer_get_base = 3;
constexpr uint8_t cmd_get_tensor = 8;

// the answer of a command whose answer has a fixed size
template <class T> T answer(fd_t fd) {
    uint64_t size = 0;
    recv_bytes(fd, &size, sizeof(size));
    require(size == sizeof(T), "an answer of another size than its struct: update the protocol-v11 fixture");
    T value{};
    recv_bytes(fd, &value, sizeof(value));
    return value;
}

// whether the server ended the connection: an orderly close, not an answer and not the timeout
bool closed_by_server(fd_t fd) {
    char byte = 0;
    return recv(fd, &byte, 1, 0) == 0;
}

enum class bad_request {
    // inside its buffer, past its tensor: ggml_backend_tensor_get asserts on it
    outside_its_tensor,
    // more elements than int64_t holds: ggml_new_tensor asserts on it while the tensor is read
    element_count_overflow,
};

void run_bad_request(bad_request kind) {
    init_sockets();
    watchdog deadline;
    running_server server;
    const int port = server.port();
    {
        socket_owner client(try_connect("127.0.0.1", port));
        require(client.fd != invalid_fd, "main connection failed");
        hello(client.fd);
        get_tensor_request request{};
        request.tensor.id = 1;
        request.tensor.type = GGML_TYPE_F32;
        if (kind == bad_request::outside_its_tensor) {
            // a buffer of 1024 bytes and a tensor of four floats at its start
            const alloc_buffer_request alloc{0, 1024};
            command(client.fd, cmd_alloc_buffer, &alloc, sizeof(alloc));
            const auto buffer = answer<alloc_buffer_answer>(client.fd);
            require(buffer.remote_ptr != 0 && buffer.remote_size >= 1024, "ALLOC_BUFFER failed");
            const buffer_get_base_request base_request{buffer.remote_ptr};
            command(client.fd, cmd_buffer_get_base, &base_request, sizeof(base_request));
            const auto base = answer<buffer_get_base_answer>(client.fd);
            request.tensor.buffer = buffer.remote_ptr;
            request.tensor.data = base.base_ptr;
            const uint32_t ne[GGML_MAX_DIMS] = {4, 1, 1, 1};
            const uint32_t nb[GGML_MAX_DIMS] = {4, 16, 16, 16};
            std::memcpy(request.tensor.ne, ne, sizeof(ne));
            std::memcpy(request.tensor.nb, nb, sizeof(nb));
            // the whole tensor reads back, so the fixture speaks the protocol
            request.size = 16;
            command(client.fd, cmd_get_tensor, &request, sizeof(request));
            uint64_t size = 0;
            recv_bytes(client.fd, &size, sizeof(size));
            require(size == 16, "a GET_TENSOR inside its tensor was not answered with its bytes");
            std::array<uint8_t, 16> data{};
            recv_bytes(client.fd, data.data(), data.size());
            request.size = 64;
        } else {
            // 2^31 * 2^31 * 4 elements; no buffer, the tensor is refused before it is read
            const uint32_t ne[GGML_MAX_DIMS] = {1u << 31, 1u << 31, 4, 1};
            const uint32_t nb[GGML_MAX_DIMS] = {4, 4, 4, 4};
            std::memcpy(request.tensor.ne, ne, sizeof(ne));
            std::memcpy(request.tensor.nb, nb, sizeof(nb));
            request.size = 16;
        }
        command(client.fd, cmd_get_tensor, &request, sizeof(request));
        require(closed_by_server(client.fd), "the server answered or kept a request it must refuse");
    }
    // the process and its listener live on: the next client is served
    socket_owner next(try_connect("127.0.0.1", port));
    require(next.fd != invalid_fd, "the server stopped listening after it refused a request");
    hello(next.fd);
    server.stop();
}

void check_bad_request(bad_request kind) {
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            run_bad_request(kind);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), "");
}

void check_scenario(scenario mode) {
    // Re-exec instead of forking a process that may have ggml worker threads from earlier tests.
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    ASSERT_EXIT(
        {
            run_scenario(mode);
            std::_Exit(0);
        },
        ::testing::ExitedWithCode(0), "");
}

} // namespace

TEST(RpcComm, LocalServerDoesNotOpenAWildcardPeerListener) {
    init_sockets();
    if (!can_bind("127.0.0.2", 0)) {
        GTEST_SKIP() << "this host has no second loopback address; shutdown scenarios still run";
    }
    check_scenario(scenario::bind_local);
}

TEST(RpcComm, NetworkBindRemainsAnExplicitOptIn) {
    init_sockets();
    if (!can_bind("127.0.0.2", 0)) {
        GTEST_SKIP() << "this host has no second loopback address";
    }
    check_scenario(scenario::bind_network);
}

TEST(RpcComm, StopWithoutPeerClosesBothListenersAndAllowsRestart) { check_scenario(scenario::no_peer); }
TEST(RpcComm, StopInterruptsRankZeroCapsHandshake) { check_scenario(scenario::rank_zero_handshake); }
TEST(RpcComm, StopInterruptsRankOneCapsHandshake) { check_scenario(scenario::rank_one_handshake); }
TEST(RpcComm, SuccessfulPeerSetupStillWorksAndStops) { check_scenario(scenario::established); }
TEST(RpcComm, ThreeRanksConnectInAnyOrderAndAreRefusedWithoutABackendCommunicator) {
    check_scenario(scenario::three_ranks_refused);
}
TEST(RpcComm, StopInterruptsTheWaitForTheSecondPeer) { check_scenario(scenario::second_peer_missing); }

// b12658 (#32651): a request the server refuses ends its connection, not the server's process; both
// ended the process with a GGML_ASSERT before.
TEST(RpcComm, AReadPastItsTensorEndsTheConnectionAndTheServerServesTheNextClient) {
    check_bad_request(bad_request::outside_its_tensor);
}
TEST(RpcComm, ATensorWhoseElementCountOverflowsEndsTheConnectionAndTheServerServesTheNextClient) {
    check_bad_request(bad_request::element_count_overflow);
}
