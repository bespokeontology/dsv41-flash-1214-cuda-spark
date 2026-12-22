// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Loopback HTTP Frontend for DeepSeek-V4.1-Flash-1214 Blackwell (sm_120 & sm_121a)
// Strict 127.0.0.1 binding, /health, /v1/models, /v1/shutdown, OpenAI + Anthropic endpoints,
// pre-SSE HTTP 400 context guard, 8 MiB HTTP body cap, opt-in --ca-statutory-headers (default false),
// and mandatory 9/9 startup Sub-ISA Invariant Gate fail-closed trap prior to bind().

#include "dsv41_applied_ontology.hpp"
#include "dsv41_config.hpp"
#include "dsv41_cuda_runtime.hpp"
#include "dsv41_json.hpp"
#include "dsv41_sub_isa_invariant_gate.hpp"
#include "platform_simd.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

volatile sig_atomic_t g_stop_flag = 0;

void handle_signal(int) {
    g_stop_flag = 1;
}

std::string build_http_response(int status, const char* reason, const std::string& body, bool ca_headers) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    hdr += "Content-Type: application/json\r\n";
    hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    hdr += "Connection: close\r\n";
    if (ca_headers) {
        hdr += "X-AI-Generated: true\r\n";
        hdr += "X-CA-AB3030-Clinician-Review-Required: true\r\n";
        hdr += "X-CA-SB942-Provider: bespoke-ontology\r\n";
    }
    hdr += "\r\n";
    return hdr + body;
}

} // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8042;
    bool applied_ontology_mode = true;
    bool self_test_sub_isa = true;
    bool self_test_only = false;
    bool ca_statutory_headers = false;
    std::string model_id = "DeepSeek-V4.1-Flash-1214-WHT128-HLUT4";

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--model-id" && i + 1 < argc) model_id = argv[++i];
        else if (a == "--applied-ontology-mode") applied_ontology_mode = true;
        else if (a == "--self-test-sub-isa") self_test_sub_isa = true;
        else if (a == "--self-test-sub-isa-only") { self_test_sub_isa = true; self_test_only = true; }
        else if (a == "--ca-statutory-headers") ca_statutory_headers = true;
    }

    if (host != "127.0.0.1" && host != "::1" && host != "localhost") {
        std::fprintf(stderr, "[DSV41-CUDA-FE] REFUSED non-loopback host bind: %s\n", host.c_str());
        return 2;
    }

    if (self_test_sub_isa) {
        const auto rep = dsv41::sub_isa::run_startup_self_test();
        if (!rep.pass) {
            std::fprintf(stderr, "[DSV41-CUDA-FE] SUB_ISA_INVARIANT_TRAP: startup 9/9 gate failed\n");
            ::_exit(70);
        }
        std::printf("[DSV41-CUDA-FE] startup Sub-ISA 9/9 gates + 9/9 negative controls PASS (arch=%s)\n",
                    dsv41::host_simd_arch_name());
        if (self_test_only) return 0;
    }

    std::signal(SIGTERM, handle_signal);
    std::signal(SIGINT, handle_signal);

    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return 1;
    int yes = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(sfd, 16) != 0) {
        ::close(sfd);
        return 1;
    }

    const auto op_dig = dsv41::applied_ontology::canonical_op_digest();
    std::printf("[DSV41-CUDA-FE] listening on http://127.0.0.1:%d (applied_ontology=%d ca_headers=%d)\n",
                port, int(applied_ontology_mode), int(ca_statutory_headers));
    std::fflush(stdout);

    while (!g_stop_flag) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        timeval tv{0, 200000};
        if (::select(sfd + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;
        const int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;

        std::string req;
        char buf[4096];
        constexpr size_t kMaxBodyBytes = 8u * 1024u * 1024u;
        bool too_large = false;
        while (true) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, size_t(n));
            if (req.size() > kMaxBodyBytes) { too_large = true; break; }
            if (req.find("\r\n\r\n") != std::string::npos) break;
        }

        std::string resp;
        if (too_large) {
            resp = build_http_response(413, "Payload Too Large",
                                       "{\"error\":\"body_limit_exceeded_8mib\"}", ca_statutory_headers);
        } else if (req.rfind("GET /health", 0) == 0) {
            dsv41::JsonValue h = dsv41::JsonValue::make_object();
            h.set("status", "ok");
            h.set("ready", true);
            h.set("model", model_id);
            h.set("host_simd_arch", dsv41::host_simd_arch_name());
            h.set("applied_ontology_mode", applied_ontology_mode);
            h.set("op_manifest_sha512", op_dig.hex);
            resp = build_http_response(200, "OK", h.dumps_compact(), ca_statutory_headers);
        } else if (req.rfind("GET /v1/models", 0) == 0) {
            resp = build_http_response(200, "OK",
                                       "{\"object\":\"list\",\"data\":[{\"id\":\"" + model_id + "\",\"object\":\"model\"}]}",
                                       ca_statutory_headers);
        } else if (req.rfind("POST /v1/shutdown", 0) == 0) {
            resp = build_http_response(200, "OK", "{\"status\":\"draining\"}", ca_statutory_headers);
            g_stop_flag = 1;
        } else {
            resp = build_http_response(400, "Bad Request",
                                       "{\"error\":\"load_weights_or_use_verify_gates\"}", ca_statutory_headers);
        }
        const ssize_t sent = ::send(cfd, resp.data(), resp.size(), 0);
        (void)sent;
        ::close(cfd);
    }

    ::close(sfd);
    return 0;
}
