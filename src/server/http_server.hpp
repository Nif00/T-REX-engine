#pragma once
#include "chat/chat_format.hpp"
#include "runtime/trex_engine.hpp"
#include <string>
#include <vector>

namespace trex {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "t-rex"; // name reported by the API; main sets it from the model file
    std::string cors_origin; // extra web origin allowed to call the API ("*" = any)
    std::string api_key;     // if set, /v1 requests must carry it
};

// One engine per GPU, the first one first. `images` may be null (no image support).
int run_http_server(const std::vector<TrexEngine*>& engines, const ServerConfig& cfg, chat::ImageHandler* images = nullptr);

} // namespace trex
