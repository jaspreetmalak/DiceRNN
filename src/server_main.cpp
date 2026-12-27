#include "dicernn/model.hpp"
#include "dicernn/server.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    std::string model_path = "results_pure_frontier/checkpoints/dice_v2_qwen25_05b_pure_rnn_int8.dicernn";
    std::string host = "127.0.0.1";
    int port = 7860;
    int threads = 0;
    bool use_wsp = false;
    std::string wsp_load_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--checkpoint" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if ((a == "--port" || a == "-p") && i + 1 < argc) port = atoi(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--wsp") use_wsp = true;
        else if (a == "--wsp-load" && i + 1 < argc) { wsp_load_path = argv[++i]; use_wsp = true; }
        else if (a == "--help" || a == "-h") {
            printf("Usage: dicernn-server [--model path.dicernn] [--host 127.0.0.1] [--port 7860] [--threads N] [--wsp] [--wsp-load patch.dwsp]\n");
            return 0;
        }
    }

    dicernn::PureRnnModel model;
    if (!model.load(model_path, threads)) {
        fprintf(stderr, "Error: could not load model '%s'\n", model_path.c_str());
        return 1;
    }

    dicernn::HttpServer srv(model, use_wsp, wsp_load_path);
    if (!srv.serve(host, port)) {
        fprintf(stderr, "Error: failed to bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}
