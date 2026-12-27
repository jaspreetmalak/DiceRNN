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
    int                  num_loops = 0;
    uint64_t             ts = 0;
};

class HttpServer {
public:
    explicit HttpServer(PureRnnModel& model, bool enable_wsp = false, const std::string& wsp_patch_path = "");

    /* Start listening on host:port (blocks until interrupted or stop() called) */
    bool serve(const std::string& host, int port);

private:
    ModelState make_fresh_state(int num_loops = 0) const;
    void handle_client(uintptr_t sock_handle);
    void handle_stream(uintptr_t sock_handle, const std::string& body);
    void handle_oai_chat(uintptr_t sock_handle, const std::string& body);

    PureRnnModel& model_;
    bool          wsp_enabled_ = false;
    ModelState    wsp_template_;
    std::mutex    gen_mu_;
    std::unordered_map<std::string, SessionEntry> sessions_;
    int32_t user_tid_ = -1;
};

} // namespace dicernn
