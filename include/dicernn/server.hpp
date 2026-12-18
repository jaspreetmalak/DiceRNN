#pragma once

#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "dicernn/model.hpp"

namespace dicernn {

struct SessionEntry {
    std::vector<int32_t> ids;
    ModelState           state;
    uint64_t             ts = 0;
};

class HttpServer {
public:
    explicit HttpServer(PureRnnModel& model);

    /* Start listening on host:port (blocks until interrupted or stop() called) */
    bool serve(const std::string& host, int port);

private:
    void handle_client(uintptr_t sock_handle);
    void handle_stream(uintptr_t sock_handle, const std::string& body);
    void handle_oai_chat(uintptr_t sock_handle, const std::string& body);

    PureRnnModel& model_;
    std::mutex    gen_mu_;
    std::unordered_map<std::string, SessionEntry> sessions_;
    int32_t user_tid_ = -1;
};

} // namespace dicernn
