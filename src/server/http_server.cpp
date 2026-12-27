#include "server/http_server.hpp"
#include "server/api.hpp"
#include "server/web_ui.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace trex {
namespace {

#ifndef _WIN32
using SOCKET = int;
constexpr SOCKET INVALID_SOCKET = -1;
constexpr int SOCKET_ERROR = -1;
constexpr int SD_SEND = SHUT_WR;
inline int closesocket(SOCKET s) { return ::close(s); }
#endif

constexpr size_t MAX_HEADER_BYTES = 64u * 1024u;
constexpr size_t MAX_BODY_BYTES   = 32u * 1024u * 1024u;
constexpr int    MAX_CONNECTIONS  = 32;

struct HttpRequest {
    std::string method, path, body, host, origin, key;
};

static bool send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        const int n = send(s, data + sent, static_cast<int>(std::min<size_t>(len - sent, 65536)), 0);
#else
        // MSG_NOSIGNAL: a client that hung up must not kill the server with SIGPIPE.
        const int n = static_cast<int>(send(s, data + sent, std::min<size_t>(len - sent, 65536), MSG_NOSIGNAL));
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static std::string cors_headers(const std::string& origin) {
    if (origin.empty()) return {};
    return "Access-Control-Allow-Origin: " + origin + "\r\nVary: Origin\r\n";
}

static const char* status_text(int code) {
    switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
    default:  return "Internal Server Error";
    }
}

class SocketConn : public Conn {
public:
    SocketConn(SOCKET s, std::string origin) : s_(s), origin_(std::move(origin)) {}

    void send_body(int code, const char* type, const std::string& body, const std::string& extra = {}) {
        const std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) +
            "\r\nContent-Type: " + type + "\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nConnection: close\r\n" + extra + cors_headers(origin_) + "\r\n";
        headers_sent = true;
        if (!send_all(s_, hdr.data(), hdr.size()) || !send_all(s_, body.data(), body.size())) gone = true;
    }
    void reply(int code, const ojson& body) override {
        send_body(code, "application/json", dump_json(body));
    }
    void start_events() override {
        const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                                "Connection: close\r\n" + cors_headers(origin_) + "\r\n";
        headers_sent = true;
        if (!send_all(s_, hdr.data(), hdr.size())) gone = true;
    }
    bool event(const char* name, const std::string& data) override {
        std::string line;
        if (name) line = std::string("event: ") + name + "\n";
        line += "data: " + data + "\n\n";
        if (!send_all(s_, line.data(), line.size())) gone = true;
        return !gone;
    }

private:
    SOCKET s_;
    std::string origin_;
};

static std::string header_value(const std::string& hdrs, const std::string& lower, const char* name) {
    const std::string key = std::string("\r\n") + name + ":";
    const size_t at = lower.find(key);
    if (at == std::string::npos) return {};
    size_t a = at + key.size();
    size_t b = hdrs.find("\r\n", a);
    if (b == std::string::npos) b = hdrs.size();
    while (a < b && (hdrs[a] == ' ' || hdrs[a] == '\t')) a++;
    while (b > a && (hdrs[b - 1] == ' ' || hdrs[b - 1] == '\t')) b--;
    return hdrs.substr(a, b - a);
}

// Returns 0 on success, -1 to drop the connection, or an HTTP error code.
static int recv_http_request(SOCKET s, HttpRequest& r) {
    std::string raw;
    char buf[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        int n = static_cast<int>(recv(s, buf, sizeof(buf), 0));
        if (n <= 0) return -1;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos && raw.size() > MAX_HEADER_BYTES) return 431;
    }

    const std::string hdrs = raw.substr(0, header_end);
    const std::string req_line = hdrs.substr(0, hdrs.find("\r\n"));
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) return 400;
    r.method = req_line.substr(0, sp1);
    r.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    r.path = r.path.substr(0, r.path.find('?'));

    std::string lower = hdrs;
    for (char& c : lower) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    r.host = header_value(hdrs, lower, "host");
    r.origin = header_value(hdrs, lower, "origin");
    r.key = header_value(hdrs, lower, "x-api-key");
    if (r.key.empty()) {
        const std::string auth = header_value(hdrs, lower, "authorization");
        if (auth.size() > 7 && lower.find("\r\nauthorization: bearer ") != std::string::npos) r.key = auth.substr(7);
    }

    const size_t content_len = std::strtoull(header_value(hdrs, lower, "content-length").c_str(), nullptr, 10);
    if (content_len > MAX_BODY_BYTES) return 413;

    r.body = raw.substr(header_end + 4);
    while (r.body.size() < content_len) {
        int n = static_cast<int>(recv(s, buf, sizeof(buf), 0));
        if (n <= 0) return -1;
        r.body.append(buf, static_cast<size_t>(n));
    }
    r.body.resize(content_len);
    return 0;
}

// "host:port" or "[::1]:port" -> host
static std::string host_name(const std::string& h) {
    if (!h.empty() && h[0] == '[') return h.substr(0, h.find(']') + 1);
    return h.substr(0, h.find(':'));
}

static bool is_local_name(const std::string& h) {
    return h == "127.0.0.1" || h == "localhost" || h == "[::1]";
}

static bool is_ip_address(const std::string& h) {
    if (!h.empty() && h[0] == '[') return true;
    return !h.empty() && h.find_first_not_of("0123456789.") == std::string::npos;
}

// Browsers send Origin; other programs do not. Allowed: pages served from this PC, the
// --cors-origin one, and this server's own page when it was opened by IP address (an
// address, unlike a name, cannot be re-pointed here by someone else's web page).
static bool origin_allowed(const HttpRequest& r, const ServerConfig& cfg) {
    const std::string& origin = r.origin;
    if (origin.empty() || cfg.cors_origin == "*" || origin == cfg.cors_origin) return true;
    for (const char* scheme : { "http://", "https://" }) {
        const size_t n = std::strlen(scheme);
        if (origin.compare(0, n, scheme) != 0) continue;
        const std::string rest = origin.substr(n);
        return is_local_name(host_name(rest)) || (rest == r.host && is_ip_address(host_name(rest)));
    }
    return false;
}

// Compares without stopping at the first difference.
static bool same_key(const std::string& a, const std::string& b) {
    unsigned char diff = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ (b.empty() ? 0 : b[i % b.size()]));
    return diff == 0;
}

// Image encoding uses the engine, so it takes a turn like any other step.
class TurnImages : public chat::ImageHandler {
public:
    TurnImages(Scheduler& s, chat::ImageHandler& inner) : s_(s), inner_(inner) {}
    void append(const std::string& data, std::vector<int32_t>& ids) override {
        Scheduler::Turn turn(s_);
        inner_.append(data, ids);
    }

private:
    Scheduler& s_;
    chat::ImageHandler& inner_;
};

struct Server {
    TrexEngine& engine; // the first GPU's
    const ServerConfig& cfg;
    chat::ImageHandler* images;
    Scheduler scheduler;
    std::atomic<int> connections{ 0 };
    std::atomic<int> requests{ 0 }; // generation requests being handled
};

// Old image features are dropped only while no other request can still be referring to them.
struct RequestCount {
    Server& srv;
    explicit RequestCount(Server& s) : srv(s) { srv.requests++; }
    ~RequestCount() {
        if (!srv.images) { srv.requests--; return; }
        Scheduler::Turn turn(srv.scheduler);
        if (--srv.requests == 0) srv.images->trim();
    }
};

static void send_error(SocketConn& conn, const std::string& path, int code, const std::string& message) {
    const char* type = code >= 500 ? "api_error" : code == 401 ? "authentication_error" : "invalid_request_error";
    if (path.rfind("/v1/messages", 0) == 0) {
        conn.reply(code, ojson{ {"type", "error"}, {"error", ojson{ {"type", type}, {"message", message} }} });
    } else {
        conn.reply(code, ojson{ {"error", ojson{ {"message", message}, {"type", type} }} });
    }
}

static ojson engine_status(Server& srv) {
    TrexEngine& engine = srv.engine;
    const int busy = srv.scheduler.busy_slots();
    ojson s{
        {"model", srv.cfg.model_id},
        {"max_ctx", engine.max_ctx()},
        {"vision", srv.images != nullptr},
        {"gpus", srv.scheduler.engine_count()},
        {"slots", srv.scheduler.slot_count()},
        {"busy_slots", busy},
        {"busy", busy > 0},
        {"waiting", srv.scheduler.waiting()}
    };
    // The counters belong to the engine; read them between steps.
    Scheduler::Turn turn(srv.scheduler);
    s["pos"] = engine.pos();
    s["vram_core_gb"] = engine.model_data().vram_non_expert_bytes() / 1e9;
    s["ram_core_gb"] = engine.model_data().host_non_expert_bytes() / 1e9;
    s["ram_emb_gb"] = engine.model_data().ram_tok_emb_bytes() / 1e9;
    s["ram_moe_gb"] = engine.model_data().ram_moe_bytes() / 1e9;
    s["mapped_moe_layers"] = engine.model_data().mapped_moe_layers();
    s["cache_mb"] = engine.moe_cache().cache_bytes() / 1048576.0;
    s["cached_experts"] = engine.moe_cache().cached_experts();
    s["cache_hit_pct"] = engine.moe_cache().hit_rate();
    s["cache_evicts"] = engine.moe_cache().evicts();
    s["staged_bypass"] = engine.moe_cache().staged_bypass();
    return s;
}
static void handle_request(Server& srv, SocketConn& conn, const HttpRequest& r) {
    const ServerConfig& cfg = srv.cfg;
    // A Host other than this PC means a web page reached us through DNS rebinding.
    if (is_local_name(cfg.host) && !r.host.empty() && !is_local_name(host_name(r.host))) {
        send_error(conn, r.path, 403, "Unexpected Host header");
        return;
    }
    if (!origin_allowed(r, cfg)) {
        send_error(conn, r.path, 403, "Origin " + r.origin + " is not allowed (see --cors-origin)");
        return;
    }

    if (r.method == "OPTIONS") {
        conn.send_body(204, "text/plain", "",
            "Access-Control-Allow-Headers: *, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
        return;
    }
    if (r.method == "GET" && (r.path == "/" || r.path == "/index.html")) {
        conn.send_body(200, "text/html; charset=utf-8", std::string(WEB_UI_HEAD) + WEB_UI_SCRIPT,
            "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "img-src data:; connect-src 'self'; form-action 'none'; frame-ancestors 'none'\r\n");
        return;
    }
    if (r.method == "GET" && r.path == "/health") {
        conn.reply(200, ojson{ {"status", "ok"}, {"model", cfg.model_id} });
        return;
    }
    if (!cfg.api_key.empty() && !same_key(r.key, cfg.api_key)) {
        send_error(conn, r.path, 401, "Missing or wrong API key");
        return;
    }

    if (r.method == "GET" && r.path == "/v1/models") {
        conn.reply(200, ojson{
            {"object", "list"},
            {"data", ojson::array({ ojson{ {"id", cfg.model_id}, {"object", "model"}, {"type", "model"},
                                           {"display_name", cfg.model_id}, {"context_length", srv.engine.max_ctx()} } })}
        });
    } else if (r.method == "GET" && r.path == "/v1/engine/status") {
        conn.reply(200, engine_status(srv));
    } else if (r.method == "POST" && r.path == "/v1/engine/reset") {
        const int busy = srv.scheduler.reset_idle();
        conn.reply(200, ojson{ {"status", "reset"}, {"busy_slots_left_alone", busy} });
    } else if (r.method == "POST" && (r.path == "/v1/chat/completions" || r.path == "/v1/completions" ||
               r.path == "/v1/messages" || r.path == "/v1/messages/count_tokens" || r.path == "/v1/responses")) {
        const ojson body = ojson::parse(r.body);
        if (!body.is_object()) throw chat::RequestError("the request body must be a JSON object");
        RequestCount counted(srv);
        std::unique_ptr<TurnImages> images;
        if (srv.images) images = std::make_unique<TurnImages>(srv.scheduler, *srv.images);
        ApiContext ctx{ srv.engine, cfg, srv.scheduler, images.get() };
        if (r.path == "/v1/messages") handle_anthropic(ctx, conn, body);
        else if (r.path == "/v1/messages/count_tokens") handle_anthropic_count(ctx, conn, body);
        else if (r.path == "/v1/responses") handle_responses(ctx, conn, body);
        else handle_openai(ctx, conn, body, r.path == "/v1/chat/completions");
    } else {
        send_error(conn, r.path, 404, "Not found");
    }
}

static void serve(Server& srv, SOCKET cs) {
    // A stalled client must not hold its thread for good.
#ifdef _WIN32
    const DWORD timeout = 30000; // milliseconds
#else
    const timeval timeout{ 30, 0 };
#endif
    setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
    setsockopt(cs, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));

    HttpRequest r;
    const int rc = recv_http_request(cs, r);
    SocketConn conn(cs, r.origin);
    try {
        if (rc == 0) handle_request(srv, conn, r);
        else if (rc > 0) send_error(conn, r.path, rc, "Request rejected");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[server] request failed: %s\n", e.what());
        const bool client = dynamic_cast<const chat::RequestError*>(&e) || dynamic_cast<const ojson::exception*>(&e);
        if (!conn.headers_sent) send_error(conn, r.path, client ? 400 : 500, e.what());
    }
    shutdown(cs, SD_SEND);
    closesocket(cs);
    std::fflush(stdout);
}

} // namespace

int run_http_server(const std::vector<TrexEngine*>& engines, const ServerConfig& cfg, chat::ImageHandler* images) {
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "[server] WSAStartup failed\n");
        return 1;
    }
    const auto net_cleanup = [] { WSACleanup(); };
#else
    const auto net_cleanup = [] {};
#endif

    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        std::fprintf(stderr, "[server] socket() failed\n");
        net_cleanup();
        return 1;
    }

    int opt = 1;
#ifdef _WIN32
    // Refuse to share the port: with SO_REUSEADDR another program could take over connections on Windows.
    setsockopt(ls, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    // On Linux this only allows restarting while old connections are still closing.
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, cfg.host.c_str() == std::string("localhost") ? "127.0.0.1" : cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[server] --host must be an IPv4 address, not \"%s\"\n", cfg.host.c_str());
        closesocket(ls);
        net_cleanup();
        return 1;
    }

    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR || listen(ls, 16) == SOCKET_ERROR) {
        std::fprintf(stderr, "[server] Cannot listen on %s:%d (is another program using it? try --port)\n",
            cfg.host.c_str(), cfg.port);
        closesocket(ls);
        net_cleanup();
        return 1;
    }

    Server srv{ *engines.front(), cfg, images, Scheduler(engines) };
    std::printf("[server] Listening at http://%s:%d/ (chat page, OpenAI, Anthropic and Responses APIs)\n",
        cfg.host.c_str(), cfg.port);
    if (!is_local_name(cfg.host) && cfg.api_key.empty()) {
        std::printf("[server] WARNING: other computers can reach this server and no --api-key is set\n");
    }
    std::fflush(stdout);

    for (;;) {
        SOCKET cs = accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) continue;
        if (srv.connections >= MAX_CONNECTIONS) {
            SocketConn busy(cs, {});
            busy.reply(503, ojson{ {"error", ojson{ {"message", "Too many connections"}, {"type", "api_error"} }} });
            closesocket(cs);
            continue;
        }
        srv.connections++;
        std::thread([&srv, cs] {
            try {
                serve(srv, cs);
            } catch (...) {
                closesocket(cs);
            }
            srv.connections--;
        }).detach();
    }
}

} // namespace trex
