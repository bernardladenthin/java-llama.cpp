// SPDX-FileCopyrightText: 2026 Bernard Ladenthin <bernard.ladenthin@gmail.com>
//
// SPDX-License-Identifier: MIT

// RPC support shared by every JNI entry point that parses a llama.cpp argv (LlamaModel,
// NativeServer) and by the RpcServer bridge.
//
// Why this exists. ggml keeps ONE process-wide backend registry, and an RPC server registered by
// `--rpc host:port` stays in it for the life of the process -- there is no unregister. llama.cpp's
// default device selection then puts every registered RPC device in front of the local GPUs. In a
// standalone llama-server that is harmless (one model, one argv, one process). In a JVM it is not:
// a second model loaded WITHOUT `--rpc` would silently offload its layers to a server the first
// model asked for, and if that server is gone by then, the first tensor upload aborts the whole
// JVM (ggml-rpc treats a vanished server as fatal). So:
//
//   1. before an argv is parsed, every endpoint it names in `--rpc` or LLAMA_ARG_RPC is registered
//      here (register_requested_servers), up front and before the caller takes any lock, so an
//      unreachable server fails the load with a clear message instead of reaching llama.cpp at all,
//      and the parse after it -- which the engine runs under the lock of the process-wide log --
//      finds every endpoint registered and connects to none (the argv it parses has no `--rpc` left,
//      see without_rpc_options; LLAMA_ARG_RPC's endpoints are answered from ggml-rpc's cache). An
//      endpoint registered before is asked again, since ggml-rpc answers it from its cache even when
//      its server has gone away;
//   2. after the parse, the load's devices are pinned in its params (pin_devices): the devices
//      llama.cpp's default would choose minus the RPC devices this load did not ask for, unless the
//      caller named them, and the multimodal projector's the same way. Pinned at every load, because
//      a wake from the idle sleep loads the model again over the same params.
//
// The argv text is never changed (an appended `--device` made the parse load every ggml module of
// the working directory, and router mode handed it on to its workers).
//
// The first half of this header is pure (strings and plain structs, no ggml calls) so the selection
// rules are unit-tested with literal inputs; the second half is the thin glue over the registry.

#pragma once

#include "ggml-backend.h"
#include "ggml-rpc.h"

#include "argv_options.hpp"
#include "env_utf8.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace jllama::rpc {

// ---- pure part ------------------------------------------------------------------------------

// One device as the selection rules need to see it.
struct device_info {
    std::string name;         // ggml_backend_dev_name(), e.g. "CUDA0", "RPC0"
    std::string endpoint;     // for an RPC device: the host:port it lives on; empty otherwise
    bool is_gpu = false;      // GGML_BACKEND_DEVICE_TYPE_GPU (RPC devices report GPU too)
    bool is_igpu = false;     // GGML_BACKEND_DEVICE_TYPE_IGPU
    std::string device_id;    // ggml_backend_dev_props::device_id, used to drop duplicates; may be empty
    std::string backend;      // ggml_backend_reg_name() of its backend, for the integrated-GPU rule
    bool cpu_buffers = false; // its buffer type is the CPU's: no part of a tensor split (registered_devices)
};

// Whether `host` is a dotted IPv4 literal of four decimal parts of 0-255 (RpcServer.requireIpv4Literal):
// ggml-rpc binds with inet_addr, so a host name returned from its serve function at once, as a server
// that never listened (TODO R9).
[[nodiscard]] inline bool is_ipv4_literal(const std::string &host) {
    int parts = 0;
    size_t i = 0;
    while (i <= host.size()) {
        size_t digits = 0;
        int value = 0;
        while (i < host.size() && host[i] >= '0' && host[i] <= '9' && digits < 4) {
            value = value * 10 + (host[i] - '0');
            ++digits;
            ++i;
        }
        if (digits == 0 || digits > 3 || value > 255) {
            return false;
        }
        ++parts;
        if (i == host.size()) {
            return parts == 4;
        }
        if (host[i] != '.' || parts == 4) {
            return false;
        }
        ++i;
    }
    return false;
}

// Splits a comma-separated list and keeps empty entries out, so "a:1,,b:2" is two entries
// (RpcServer's device-name list, the `--device` value built below).
[[nodiscard]] inline std::vector<std::string> split_endpoints(const std::string &value) {
    std::vector<std::string> out;
    std::string current;
    for (char c : value) {
        if (c == ',') {
            if (!current.empty()) {
                out.push_back(current);
            }
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (!current.empty()) {
        out.push_back(current);
    }
    return out;
}

// Splits a `--rpc` value the way upstream's add_rpc_devices does (string_split): an empty entry is
// kept, and registering it fails, so "a:1," is refused here as the parse refused it.
[[nodiscard]] inline std::vector<std::string> split_rpc_value(const std::string &value) {
    std::vector<std::string> out(1);
    for (char c : value) {
        if (c == ',') {
            out.emplace_back();
        } else {
            out.back().push_back(c);
        }
    }
    return out;
}

// Every endpoint the argv asks for, in order, across repeated `--rpc` options (each one registers
// its servers, so they accumulate in upstream too). argv[0] is the program name. A parse applies the
// environment before the argv, so LLAMA_ARG_RPC's endpoints (`env`, may be null or empty: not set)
// come first. The argv is read by position, as the parse reads it (option_positions): a value of
// another option that reads "--rpc" is that option's value.
[[nodiscard]] inline std::vector<std::string> requested_endpoints(const std::vector<std::string> &argv,
                                                                  const char *env = nullptr) {
    std::vector<std::string> out;
    if (env != nullptr && *env != '\0') {
        out = split_rpc_value(env);
    }
    for (const size_t i : option_positions(argv)) {
        if (i + 1 < argv.size() && argv[i] == "--rpc") {
            for (auto &ep : split_rpc_value(argv[i + 1])) {
                out.push_back(ep);
            }
        }
    }
    return out;
}

// The argv without its `--rpc <servers>` pairs: the argv a parse sees once register_requested_servers() has
// registered those servers, so that the parse -- whose `--rpc` handler only registers devices --
// does no network I/O. A `--rpc` without a value is left for the parse to refuse. Read by position, like
// requested_endpoints().
[[nodiscard]] inline std::vector<std::string> without_rpc_options(const std::vector<std::string> &argv) {
    std::vector<bool> taken(argv.size(), false);
    for (const size_t i : option_positions(argv)) {
        if (i + 1 < argv.size() && argv[i] == "--rpc") {
            taken[i] = true;
            taken[i + 1] = true;
        }
    }
    std::vector<std::string> out;
    out.reserve(argv.size());
    for (size_t i = 0; i < argv.size(); ++i) {
        if (!taken[i]) {
            out.push_back(argv[i]);
        }
    }
    return out;
}

// The devices llama.cpp's default selection takes (src/llama.cpp, llama_prepare_model_devices) minus
// the RPC devices of servers this load did not ask for: the requested RPC devices first, then the GPUs
// with duplicates by device id dropped, and the integrated GPUs only when there is no discrete one --
// those of the first integrated GPU's backend only, as upstream keeps them. Empty = CPU only.
[[nodiscard]] inline std::vector<std::string> default_devices(const std::vector<device_info> &devices,
                                                              const std::vector<std::string> &requested) {
    auto is_requested = [&requested](const std::string &endpoint) {
        for (const auto &r : requested) {
            if (r == endpoint) {
                return true;
            }
        }
        return false;
    };
    std::vector<std::string> rpc;
    std::vector<std::string> gpus;
    std::vector<std::string> gpu_ids;
    std::vector<std::string> igpus;
    std::string igpu_backend;
    for (const auto &d : devices) {
        if (!d.endpoint.empty()) {
            if (is_requested(d.endpoint)) {
                rpc.push_back(d.name);
            }
        } else if (d.is_gpu) {
            bool duplicate = false;
            if (!d.device_id.empty()) {
                for (const auto &id : gpu_ids) {
                    if (id == d.device_id) {
                        duplicate = true;
                    }
                }
            }
            if (!duplicate) {
                gpus.push_back(d.name);
                gpu_ids.push_back(d.device_id);
            }
        } else if (d.is_igpu) {
            // one integrated GPU is often seen by several backends (upstream #23897)
            if (igpus.empty() || d.backend == igpu_backend) {
                igpus.push_back(d.name);
                igpu_backend = d.backend;
            }
        }
    }
    std::vector<std::string> chosen = rpc;
    chosen.insert(chosen.end(), gpus.begin(), gpus.end());
    if (gpus.empty()) {
        chosen.insert(chosen.end(), igpus.begin(), igpus.end());
    }
    return chosen;
}

// The devices llama.cpp takes for --split-mode tensor when none are named: every device with buffers
// of its own -- the GPUs and integrated GPUs, in registry order -- minus the RPC devices of servers
// this load did not ask for. OpenVINO's devices are all integrated GPUs by type, and the ones it does
// not run on have the CPU's buffers (b13646), which is how llama.cpp leaves them out.
[[nodiscard]] inline std::vector<std::string> tensor_split_devices(const std::vector<device_info> &devices,
                                                                   const std::vector<std::string> &requested) {
    std::vector<std::string> chosen;
    for (const auto &d : devices) {
        bool stale = !d.endpoint.empty();
        for (const auto &r : requested) {
            stale = stale && r != d.endpoint;
        }
        if ((d.is_gpu || d.is_igpu) && !d.cpu_buffers && !stale) {
            chosen.push_back(d.name);
        }
    }
    return chosen;
}

// default_devices() as a `--device` value ("none" for CPU only), or nullopt when the registry holds no
// RPC device this load did not ask for. What TextToSpeech, LlamaTrainer and the imatrix tool pin,
// which build their parameters without an argv (exclude_stale_devices).
[[nodiscard]] inline std::optional<std::string> device_override(const std::vector<device_info> &devices,
                                                                const std::vector<std::string> &requested) {
    bool stale = false;
    for (const auto &d : devices) {
        bool asked = false;
        for (const auto &r : requested) {
            asked = asked || r == d.endpoint;
        }
        stale = stale || (!d.endpoint.empty() && !asked);
    }
    if (!stale) {
        return std::nullopt;
    }
    const auto chosen = default_devices(devices, requested);
    if (chosen.empty()) {
        return std::string("none");
    }
    std::string joined;
    for (size_t i = 0; i < chosen.size(); ++i) {
        if (i > 0) {
            joined.push_back(',');
        }
        joined += chosen[i];
    }
    return joined;
}

// The multimodal projector does not go through the device list: when no device is named, clip
// takes the FIRST registered device of type GPU, else IGPU (tools/mtmd/clip.cpp). RPC devices are
// type GPU and are registered after every local backend, so on a host without a GPU a stale RPC
// device is exactly what it would take. Returns the device name to pin, "" for "keep it on the
// CPU", or nullopt when nothing is stale and the argv must be left alone.
[[nodiscard]] inline std::string mmproj_default_device(const std::vector<device_info> &devices,
                                                       const std::vector<std::string> &requested) {
    auto is_stale = [&requested](const device_info &d) {
        if (d.endpoint.empty()) {
            return false;
        }
        for (const auto &r : requested) {
            if (r == d.endpoint) {
                return false;
            }
        }
        return true;
    };
    for (const auto &d : devices) {
        if (d.is_gpu && !is_stale(d)) {
            return d.name;
        }
    }
    for (const auto &d : devices) {
        if (d.is_igpu && !is_stale(d)) {
            return d.name;
        }
    }
    return std::string();
}

// mmproj_default_device(), or nullopt when the registry holds no RPC device this load did not ask for.
[[nodiscard]] inline std::optional<std::string> mmproj_device_override(const std::vector<device_info> &devices,
                                                                       const std::vector<std::string> &requested) {
    auto is_stale = [&requested](const device_info &d) {
        if (d.endpoint.empty()) {
            return false;
        }
        for (const auto &r : requested) {
            if (r == d.endpoint) {
                return false;
            }
        }
        return true;
    };
    bool stale = false;
    for (const auto &d : devices) {
        stale = stale || is_stale(d);
    }
    if (!stale) {
        return std::nullopt;
    }
    return mmproj_default_device(devices, requested);
}

// ---- glue over the ggml registry ------------------------------------------------------------

// ggml's backend registry has no lock, and an RPC registration appends to it. Every registration
// and every read of the registry in this file holds this mutex, so two loads that register servers
// at once do not race on its vectors. It is never held while the engine holds the log lock: the
// engine calls register_requested_servers() before it takes that lock. Not covered: llama.cpp's own reads of the
// registry in a load that runs at the same time on another thread (TODO.md).
inline std::recursive_mutex &registry_mutex() {
    static std::recursive_mutex mutex;
    return mutex;
}

// Resolves an RPC entry point through the RPC backend's proc-address table instead of linking it,
// as upstream's own common/arg.cpp does: with GGML_BACKEND_DL the RPC backend is a module loaded at
// run time, and a direct call would not even link. Every name used here is exported there, the
// two of patches/0015 included. Usage: rpc_proc<decltype(&ggml_backend_rpc_stop_server)>("...").
// The lookup reads ggml's list of backend regs, which register_server() extends under registry_mutex
// (ggml's registry has no lock of its own): it takes the mutex too, only for the lookup (TODO CC2).
template <typename Fn> [[nodiscard]] Fn rpc_proc(const char *name) {
    void *fn = nullptr;
    {
        std::lock_guard<std::recursive_mutex> lock(registry_mutex());
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
        fn = reg != nullptr ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
    }
    if (fn == nullptr) {
        throw std::runtime_error(std::string("the RPC backend does not provide ") + name);
    }
    return reinterpret_cast<Fn>(fn);
}

// ggml's RPC devices all belong to the one backend reg named "RPC"; their description is the
// endpoint they were registered for.
[[nodiscard]] inline bool is_rpc_device(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr && std::string(ggml_backend_reg_name(reg)) == "RPC";
}

// `buffer_types`: read whose buffers are the CPU's too. Only a tensor split needs it, and a backend may
// initialise a device to answer. An RPC device is not asked, which would send a command to its server.
[[nodiscard]] inline std::vector<device_info> registered_devices(bool buffer_types = false) {
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    std::vector<device_info> out;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        device_info info;
        info.name = ggml_backend_dev_name(dev);
        const auto type = ggml_backend_dev_type(dev);
        info.is_gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU;
        info.is_igpu = type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg != nullptr) {
            info.backend = ggml_backend_reg_name(reg);
        }
        if (is_rpc_device(dev)) {
            info.endpoint = ggml_backend_dev_description(dev);
        } else {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            if (props.device_id != nullptr) {
                info.device_id = props.device_id;
            }
            info.cpu_buffers = buffer_types && ggml_backend_dev_buffer_type(dev) == ggml_backend_cpu_buffer_type();
        }
        out.push_back(info);
    }
    return out;
}

// true when ggml-rpc registered the endpoint before in this process (its devices carry it as their
// description); a registration is never undone.
[[nodiscard]] inline bool is_registered(const std::string &endpoint) {
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (is_rpc_device(dev) && endpoint == ggml_backend_dev_description(dev)) {
            return true;
        }
    }
    return false;
}

// Registers one RPC server; throws std::invalid_argument when it cannot be reached (upstream answers
// that with a nullptr since b12283). ggml-rpc answers an endpoint it registered before from its
// cache, without contacting the server, so such an endpoint is asked for its device count
// (patches/0015 puts that function into the proc-address table): a server that has gone away fails
// the load now, instead of the first tensor upload aborting the process, and so does one restarted
// with fewer devices than were registered for it (TODO R7). The connect and the handshake
// run outside registry_mutex, which every load takes to pin its devices: a server that accepts and
// never answers held all of them until ggml-rpc gave up, which it did not before patches/0070 (TODO
// R2). ggml-rpc serialises its own registrations; ggml_backend_register() ignores a reg it has.
inline void register_server(const std::string &endpoint) {
    if (endpoint.empty()) {
        throw std::invalid_argument("an empty RPC server endpoint (a ',' too many in --rpc or LLAMA_ARG_RPC?)");
    }
    const bool known = is_registered(endpoint);
    ggml_backend_reg_t reg =
        rpc_proc<decltype(&ggml_backend_rpc_add_server)>("ggml_backend_rpc_add_server")(endpoint.c_str());
    const uint32_t served =
        reg == nullptr || !known
            ? 0
            : rpc_proc<uint32_t (*)(const char *)>("ggml_backend_rpc_get_device_count")(endpoint.c_str());
    if (reg == nullptr || (known && served == 0)) {
        throw std::invalid_argument("cannot reach RPC server " + endpoint +
                                    " (is an rpc-server / RpcServer listening there, and does it answer?)");
    }
    // ggml-rpc numbered the endpoint's devices when it first registered it, and ggml cannot unregister
    // a device: a server restarted with fewer devices would be sent commands for an index it no longer
    // has, which ends the process (RPC_STATUS_ASSERT, TODO R7). More devices leave the registered ones.
    const size_t registered = known ? ggml_backend_reg_dev_count(reg) : 0;
    if (known && served < registered) {
        throw std::invalid_argument("RPC server " + endpoint + " serves " + std::to_string(served) +
                                    " device(s), and " + std::to_string(registered) +
                                    " were registered for it earlier in this process; ggml cannot unregister a "
                                    "device, so start the server with its devices again or restart this process");
    }
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    ggml_backend_register(reg);
}

// Registers every endpoint of `--rpc` and LLAMA_ARG_RPC (see the header comment) and returns them,
// in order. Throws std::invalid_argument for an unreachable one. Takes no lock of the caller's: the
// connects happen here, before the caller's parse (which sees the argv without its `--rpc` pairs,
// without_rpc_options). The argv text is never changed: an appended `--device` made the parse call
// ggml_backend_load_all(), which loads every ggml module in the working directory and next to `java`,
// and router mode handed it on to its workers, whose RPC devices are numbered by their own process
// (TODO R4, R5) -- the device list is set in the parsed params instead (pin_devices).
[[nodiscard]] inline std::vector<std::string> register_requested_servers(const std::vector<std::string> &argv) {
    // as UTF-8, as the parse reads the variable (patches/0030): the active code page on Windows named another host
    const std::optional<std::string> env = env_utf8("LLAMA_ARG_RPC");
    const auto requested = requested_endpoints(argv, env ? env->c_str() : nullptr);
    std::vector<std::string> registered;
    for (const auto &endpoint : requested) {
        bool done = false;
        for (const auto &r : registered) {
            done = done || r == endpoint;
        }
        if (!done) {
            register_server(endpoint);
            registered.push_back(endpoint);
        }
    }
    return registered;
}

// Pins the devices of a load in its parsed params (common_params::devices, ::mmproj_use_gpu,
// ::mmproj_device), so that no RPC device the load did not ask for gets its layers or its projector
// -- now or at a wake from the idle sleep, which loads the model again over the same params and, with
// no device named, took llama.cpp's default list then: every RPC server registered since in front of
// the local GPUs, and one that had gone away ended the process (TODO R1). A list the caller named
// (`--device`, LLAMA_ARG_DEVICE) is kept, and the parse has made the projector follow it; a projector
// device the caller named (`--mmproj-device`, MTMD_BACKEND_DEVICE) or kept on the CPU
// (`--no-mmproj-offload`, LLAMA_ARG_MMPROJ_OFFLOAD) is kept (TODO R6). Otherwise the devices are the
// ones llama.cpp's default takes (default_devices, or tensor_split_devices for --split-mode tensor,
// where an empty list is left to llama.cpp, which refuses it by name), and the projector's the one
// clip's default takes (mmproj_default_device), each without the RPC devices of other loads.
inline void pin_devices(std::vector<ggml_backend_dev_t> &params_devices, bool tensor_split, bool &mmproj_use_gpu,
                        ggml_backend_dev_t &mmproj_device, const std::vector<std::string> &requested) {
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    const auto devices = registered_devices(tensor_split && params_devices.empty());
    if (params_devices.empty()) {
        const auto chosen =
            tensor_split ? tensor_split_devices(devices, requested) : default_devices(devices, requested);
        if (!(tensor_split && chosen.empty())) {
            for (const auto &name : chosen) {
                params_devices.push_back(ggml_backend_dev_by_name(name.c_str()));
            }
            params_devices.push_back(nullptr); // null-terminated, as parse_device_list builds it ("none": only it)
        }
    }
    if (mmproj_use_gpu && mmproj_device == nullptr) {
        const std::string name = mmproj_default_device(devices, requested);
        if (name.empty()) {
            mmproj_use_gpu = false;
        } else {
            mmproj_device = ggml_backend_dev_by_name(name.c_str());
        }
    }
}

// The endpoint of the first RPC device of a pinned device list whose server does not answer, or "".
// A wake from the idle sleep loads the model onto those devices again, and upstream ends the process
// when that fails (GGML_ABORT "failed to reload model after sleeping").
[[nodiscard]] inline std::string unreachable_server(const std::vector<ggml_backend_dev_t> &params_devices) {
    for (ggml_backend_dev_t dev : params_devices) {
        if (dev == nullptr || !is_rpc_device(dev)) {
            continue;
        }
        const std::string endpoint = ggml_backend_dev_description(dev);
        try {
            register_server(endpoint);
        } catch (const std::exception &) {
            return endpoint;
        }
    }
    return std::string();
}

// The same guard for the entry points that build common_params themselves instead of parsing an
// argv (TextToSpeech, LlamaTrainer): they never ask for an RPC server, so every registered one is
// stale. Without it a TTS model loaded after an RPC load in the same JVM offloads to that server --
// and aborts the process once it is gone (seen in CI: RpcIntegrationTest, then TtsIntegrationTest).
// Leaves an explicit params.devices alone. Returns what the multimodal projector should use, in
// mmproj_device_override's terms; the caller applies it to its own mtmd/clip parameters.
inline std::optional<std::string> exclude_stale_devices(std::vector<ggml_backend_dev_t> &params_devices) {
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    const auto devices = registered_devices();
    if (params_devices.empty()) {
        auto value = device_override(devices, {});
        if (value) {
            if (*value != "none") {
                for (const auto &name : split_endpoints(*value)) {
                    params_devices.push_back(ggml_backend_dev_by_name(name.c_str()));
                }
            }
            params_devices.push_back(nullptr); // the list is null-terminated, as parse_device_list builds it
        }
    }
    return mmproj_device_override(devices, {});
}

// Devices an in-process RPC server offers: every accelerator, else the CPU (upstream rpc-server's
// default), but never an RPC device -- serving a remote device back out would forward to itself.
[[nodiscard]] inline std::vector<ggml_backend_dev_t> server_devices() {
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    std::vector<ggml_backend_dev_t> devices;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_CPU && type != GGML_BACKEND_DEVICE_TYPE_ACCEL && !is_rpc_device(dev)) {
            devices.push_back(dev);
        }
    }
    if (devices.empty()) {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu != nullptr) {
            devices.push_back(cpu);
        }
    }
    return devices;
}

// Devices an in-process RPC server offers when the caller names them (upstream rpc-server's
// `--device`); an empty list means the default above. Until b12931 ggml-rpc's client reported every
// operation as supported, so a served device that could not run one aborted the server process on
// the first graph that used it -- e.g. the MUL_MAT-less paravirtual Metal GPU of a macOS VM; since
// then the client asks its server per op (#32532), and naming the devices picks what is served.
[[nodiscard]] inline std::vector<ggml_backend_dev_t> server_devices(const std::vector<std::string> &names) {
    if (names.empty()) {
        return server_devices();
    }
    std::lock_guard<std::recursive_mutex> lock(registry_mutex());
    std::vector<ggml_backend_dev_t> devices;
    for (const auto &name : names) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
        if (dev == nullptr) {
            std::string available;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t candidate = ggml_backend_dev_get(i);
                if (!is_rpc_device(candidate)) {
                    available += (available.empty() ? "" : ", ") + std::string(ggml_backend_dev_name(candidate));
                }
            }
            throw std::invalid_argument("unknown device '" + name + "' to serve over RPC; available: " + available);
        }
        if (is_rpc_device(dev)) {
            throw std::invalid_argument("device '" + name +
                                        "' is itself a remote RPC device and cannot be served over RPC");
        }
        bool duplicate = false;
        for (auto *seen : devices) {
            duplicate = duplicate || seen == dev;
        }
        if (!duplicate) {
            devices.push_back(dev);
        }
    }
    return devices;
}

// ---- test seam (defined in jllama_api.cpp) ---------------------------------------------------

// Called by jllama_rpc_server_serve() on the serving thread after the devices are selected and
// before ggml's server starts; nullptr (the default) for none. Only test_c_api.cpp sets it: it is
// the one way to issue a stop deterministically before the socket is bound. Not exported.
void set_serve_hook_for_testing(void (*hook)());

// Test seam of jllama_rpc_server_stop(): called on the stopping thread once the stop is recorded
// for the serves in progress and before it waits for them, so a test can start the next serve
// right there. nullptr clears it. Not exported; the C++ tests reach it, nothing else does.
void set_stop_hook_for_testing(void (*hook)());

// Test seam of jllama_rpc_server_serve(): called on the serving thread after it found no stop for it and
// right before ggml's server starts (and clears ggml's stop flag when it binds), so a test can land a stop
// in the one window where only its repetition ends the serve (TODO R9). nullptr clears it. Not exported.
void set_start_hook_for_testing(void (*hook)());

} // namespace jllama::rpc
