// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// What `--cors-origins` does to a request of the embedded llama-server (upstream #32098, b12309),
// the service-worker routes it answers without the UI (b12480), and what the MCP CORS proxy may
// reach (b12580).
//
// Until b12309 the option only decided the Access-Control-Allow-Origin header: a browser hid the
// response of a foreign page, and the request itself ran. Since then a value other than `*` refuses
// the request with 403 -- a foreign Origin (CSRF), and on a loopback connection a Host that names
// neither loopback nor an allowed origin (DNS rebinding: a page whose own name resolves to
// 127.0.0.1). NativeServer forwards the option verbatim, so this is the behaviour of a
// `NativeServer` started with it; the default `*` leaves every request alone, which the last test
// holds, because a changed default would lock out every client that names the machine by its host
// name.
//
// The real llama_server() in router mode over an empty models directory: no model, a loopback port.

#include "native_server_bridge.h"
#include "test_temp_dir.hpp"

#include <cpp-httplib/httplib.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// What the server thread uses, owned with it: a thread the destructor has to leave running (the test failed
// already) keeps it alive instead of writing into a destroyed fixture.
struct router_state {
    std::vector<std::string> args;
    std::vector<char *> argv;
    std::atomic<bool> finished{false};
    std::atomic<int> port{0};
    int exit_code = -1;
};

class cors_router {
  public:
    // --port 0: the server binds a port of its own and reports it through the listening callback
    // (patches/0075), so no other process can take a port between a probe and the bind
    explicit cors_router(const std::vector<std::string> &extra)
        : dir_(jllama_test::test_temp_directory() /
               ("jllama-cors-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))),
          state_(std::make_shared<router_state>()) {
        std::filesystem::create_directories(dir_);
        state_->args = {"llama-server", "--host", "127.0.0.1", "--port", "0", "--models-dir", dir_.string()};
        state_->args.insert(state_->args.end(), extra.begin(), extra.end());
        for (auto &arg : state_->args) {
            state_->argv.push_back(arg.data());
        }
        state_->argv.push_back(nullptr);
        std::shared_ptr<router_state> state = state_;
        llama_server_set_listening_callback([state](const std::vector<std::string> &addresses) {
            for (const std::string &address : addresses) {
                const size_t colon = address.rfind(':');
                if (colon != std::string::npos) {
                    state->port.store(std::atoi(address.c_str() + colon + 1));
                }
            }
        });
        llama_server_set_embedded(true);
        thread_ = std::thread([state]() {
            state->exit_code = llama_server(static_cast<int>(state->args.size()), state->argv.data());
            state->finished.store(true);
        });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (state_->port.load() == 0 && !state_->finished.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    ~cors_router() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (!state_->finished.load() && std::chrono::steady_clock::now() < deadline) {
            llama_server_request_shutdown();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        llama_server_set_listening_callback(nullptr);
        if (state_->finished.load()) {
            thread_.join();
        } else {
            thread_.detach(); // the test has failed already; do not hang the binary on top of it
        }
        std::error_code ignored;
        std::filesystem::remove_all(dir_, ignored);
    }

    int port() const { return state_->port.load(); }

    // GET /health with the given headers; a Host among them replaces the client's own.
    httplib::Result get(const httplib::Headers &headers) const {
        httplib::Client client("127.0.0.1", port());
        client.set_connection_timeout(5);
        client.set_read_timeout(10);
        return client.Get("/health", headers);
    }

    // GET of another path, no extra headers.
    httplib::Result get_path(const std::string &path) const {
        httplib::Client client("127.0.0.1", port());
        client.set_connection_timeout(5);
        client.set_read_timeout(10);
        return client.Get(path);
    }

    // The server answers once it listens; until then the connection is refused.
    bool wait_until_listening() const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (std::chrono::steady_clock::now() < deadline && !state_->finished.load()) {
            const httplib::Result res = get({});
            if (res && res->status == 200) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    }

  private:
    std::filesystem::path dir_;
    std::shared_ptr<router_state> state_;
    std::thread thread_;
};

int status_of(const httplib::Result &res) { return res ? res->status : -1; }

} // namespace

TEST(NativeServerCors, AnAllowedOriginListRefusesAForeignHostAndOrigin) {
    cors_router router({"--cors-origins", "http://app.example"});
    ASSERT_TRUE(router.wait_until_listening());
    const std::string port = std::to_string(router.port());

    // the client's own Host (127.0.0.1:<port>) and no Origin: a local tool, served
    EXPECT_EQ(status_of(router.get({})), 200);
    EXPECT_EQ(status_of(router.get({{"Host", "localhost:" + port}})), 200);

    // DNS rebinding: the connection is loopback, the name in Host is somebody else's
    const httplib::Result rebound = router.get({{"Host", "evil.example:" + port}});
    ASSERT_TRUE(rebound);
    EXPECT_EQ(rebound->status, 403);
    EXPECT_NE(rebound->body.find("permission_error"), std::string::npos) << rebound->body;
    EXPECT_NE(rebound->body.find("--cors-origins"), std::string::npos) << rebound->body;

    // the host of an allowed origin may be the name the server is reached under
    EXPECT_EQ(status_of(router.get({{"Host", "app.example"}})), 200);

    // CSRF: the allowed origin is served and named, another one is refused
    const httplib::Result allowed = router.get({{"Origin", "http://app.example"}});
    ASSERT_TRUE(allowed);
    EXPECT_EQ(allowed->status, 200);
    EXPECT_EQ(allowed->get_header_value("Access-Control-Allow-Origin"), "http://app.example");
    EXPECT_EQ(status_of(router.get({{"Origin", "http://evil.example"}})), 403);
    // the scheme is part of an origin
    EXPECT_EQ(status_of(router.get({{"Origin", "https://app.example"}})), 403);

    // a browser's no-cors request carries no Origin, but says where it comes from
    EXPECT_EQ(status_of(router.get({{"Sec-Fetch-Site", "cross-site"}})), 403);
    EXPECT_EQ(status_of(router.get({{"Sec-Fetch-Site", "same-origin"}})), 200);

    // a page served by the server itself: its Origin is the Host it was reached under
    EXPECT_EQ(status_of(router.get({{"Origin", "http://127.0.0.1:" + port}})), 200);
}

TEST(NativeServerCors, AListOfOriginsIsAnsweredWithTheOriginThatAsked) {
    // b12963 (#33602): Access-Control-Allow-Origin takes one origin, never a list, and a browser refuses
    // the whole comma-separated value -- which is what a list of origins sent until then, so none of them
    // could read an answer. The request's own origin is sent back when it is on the list, with
    // Vary: Origin (a cache must not hand one origin's answer to another), and no header otherwise.
    cors_router router({"--cors-origins", "http://a.example, http://b.example"});
    ASSERT_TRUE(router.wait_until_listening());

    for (const char *origin : {"http://a.example", "http://b.example"}) {
        const httplib::Result asked = router.get({{"Origin", origin}});
        ASSERT_TRUE(asked);
        EXPECT_EQ(asked->status, 200);
        EXPECT_EQ(asked->get_header_value("Access-Control-Allow-Origin"), origin);
        EXPECT_NE(asked->get_header_value("Vary").find("Origin"), std::string::npos)
            << "Vary: " << asked->get_header_value("Vary");
    }
    // a client without an Origin gets no header, a foreign origin is refused before any header
    const httplib::Result plain = router.get({});
    ASSERT_TRUE(plain);
    EXPECT_EQ(plain->status, 200);
    EXPECT_FALSE(plain->has_header("Access-Control-Allow-Origin"));
    EXPECT_EQ(status_of(router.get({{"Origin", "http://evil.example"}})), 403);
}

TEST(NativeServerCors, AnyOriginWithoutCredentialsIsAnsweredWithTheWildcard) {
    // the other half of #33602, unchanged by it: `*` without credentials sends `*` itself, with
    // credentials the origin that asked (a browser refuses `*` there)
    cors_router router({"--cors-origins", "*", "--no-cors-credentials"});
    ASSERT_TRUE(router.wait_until_listening());
    const httplib::Result asked = router.get({{"Origin", "http://evil.example"}});
    ASSERT_TRUE(asked);
    EXPECT_EQ(asked->status, 200);
    EXPECT_EQ(asked->get_header_value("Access-Control-Allow-Origin"), "*");
}

TEST(NativeServerCors, TheValueLocalhostServesTheSameOriginOnly) {
    cors_router router({"--cors-origins", "localhost"});
    ASSERT_TRUE(router.wait_until_listening());
    const std::string port = std::to_string(router.port());

    // b12387: another port of this machine can be an application nobody trusts, so the value serves the
    // server's own origin only (until then every origin on localhost, 127.0.0.1 and ::1, reflected)
    const httplib::Result other_port = router.get({{"Origin", "http://localhost:5173"}});
    ASSERT_TRUE(other_port);
    EXPECT_EQ(other_port->status, 403);
    const httplib::Result own = router.get({{"Origin", "http://127.0.0.1:" + port}});
    ASSERT_TRUE(own);
    EXPECT_EQ(own->status, 200);
    EXPECT_EQ(own->get_header_value("Access-Control-Allow-Origin"), "");
    EXPECT_EQ(status_of(router.get({})), 200);

    const httplib::Result foreign = router.get({{"Origin", "http://evil.example"}});
    ASSERT_TRUE(foreign);
    EXPECT_EQ(foreign->status, 403);
    EXPECT_EQ(foreign->get_header_value("Access-Control-Allow-Origin"), "");

    EXPECT_EQ(status_of(router.get({{"Host", "evil.example:" + port}})), 403);
    EXPECT_EQ(status_of(router.get({{"Host", "127.0.0.2:" + port}})), 200);
}

TEST(NativeServerCors, WithoutTheOptionEveryHostAndOriginIsServed) {
    cors_router router({});
    ASSERT_TRUE(router.wait_until_listening());
    const std::string port = std::to_string(router.port());

    EXPECT_EQ(status_of(router.get({{"Host", "evil.example:" + port}})), 200);
    const httplib::Result foreign = router.get({{"Origin", "http://evil.example"}});
    ASSERT_TRUE(foreign);
    EXPECT_EQ(foreign->status, 200);
    // upstream's default pair (`*` with credentials) names the origin that asked: a browser refuses `*` there
    EXPECT_EQ(foreign->get_header_value("Access-Control-Allow-Origin"), "http://evil.example");
    EXPECT_EQ(status_of(router.get({{"Sec-Fetch-Site", "cross-site"}})), 200);
}

TEST(NativeServerCors, WithoutTheUiBothServiceWorkerPathsAnswerAWorkerThatRemovesItself) {
    // A browser that used the built-in UI keeps its service worker. Without the UI the server answers
    // the worker's update check with one that unregisters itself, uncached; since b12480 (#32463, the
    // UI on SvelteKit 3's own worker) under service-worker.js as well as the older sw.js.
    cors_router router({"--no-ui"});
    ASSERT_TRUE(router.wait_until_listening());
    for (const char *path : {"/sw.js", "/service-worker.js"}) {
        const httplib::Result res = router.get_path(path);
        ASSERT_TRUE(res) << path;
        EXPECT_EQ(res->status, 200) << path;
        EXPECT_EQ(res->get_header_value("Cache-Control"), "no-cache") << path;
        EXPECT_NE(res->get_header_value("Content-Type").find("application/javascript"), std::string::npos) << path;
        EXPECT_NE(res->body.find("unregister"), std::string::npos) << path << ": " << res->body;
    }
}

TEST(NativeServerCors, TheMcpProxyReachesALocalAddressOnlyWithItsOption) {
    // `--ui-mcp-proxy` lets Llama Chat reach MCP servers that send no CORS headers, through
    // /cors-proxy?url=<target>. It refuses local and private addresses, so a page that can talk to the
    // server cannot use it to reach the machine's or the LAN's own services; b12580 (#32633) adds
    // `--ui-mcp-proxy-allow-private-urls` for an MCP server on localhost or the LAN (the environment
    // variable that did it before was a test hook). A local server stands in for such an MCP server
    // and counts the requests that reach it: the proxy must not touch it without the option.
    struct local_target {
        httplib::Server server;
        std::atomic<int> reached{0};
        std::thread thread;
        int port = 0;
        local_target() {
            server.Get("/tools", [this](const httplib::Request &, httplib::Response &res) {
                reached.fetch_add(1);
                res.set_content("a local MCP server", "text/plain");
            });
            port = server.bind_to_any_port("127.0.0.1");
            thread = std::thread([this]() { server.listen_after_bind(); });
            server.wait_until_ready();
        }
        ~local_target() { // also when an assertion returns early
            server.stop();
            thread.join();
        }
    } target;
    ASSERT_GT(target.port, 0);
    const std::string proxied = "/cors-proxy?url=" + httplib::encode_uri_component(
                                                         "http://127.0.0.1:" + std::to_string(target.port) + "/tools");

    {
        cors_router without_proxy({});
        ASSERT_TRUE(without_proxy.wait_until_listening());
        EXPECT_EQ(status_of(without_proxy.get_path(proxied)), 403);
    }
    {
        cors_router public_only({"--ui-mcp-proxy"});
        ASSERT_TRUE(public_only.wait_until_listening());
        const httplib::Result refused = public_only.get_path(proxied);
        ASSERT_TRUE(refused);
        EXPECT_EQ(refused->status, 400) << refused->body;
        EXPECT_NE(refused->body.find("host is not a public address"), std::string::npos) << refused->body;
    }
    EXPECT_EQ(target.reached.load(), 0) << "the proxy reached a loopback address without the option";
    {
        cors_router private_too({"--ui-mcp-proxy", "--ui-mcp-proxy-allow-private-urls"});
        ASSERT_TRUE(private_too.wait_until_listening());
        const httplib::Result res = private_too.get_path(proxied);
        ASSERT_TRUE(res);
        EXPECT_EQ(res->status, 200) << res->body;
        EXPECT_EQ(res->body, "a local MCP server");
    }
    EXPECT_EQ(target.reached.load(), 1);
}
