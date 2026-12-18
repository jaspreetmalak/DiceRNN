#include "dicernn/model.hpp"
#include "dicernn/ops.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model_path = "results_pure_frontier/checkpoints/dice_v2_qwen25_05b_pure_rnn_int8.dicernn";
    std::string prompt;
    std::string mode = "chat";
    float temperature = 0.0f;
    int max_tokens = 128;
    int threads = 0;
    int seed = 42;
    bool interactive = false;
    bool bench = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--checkpoint" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if ((a == "--temperature" || a == "--temp") && i + 1 < argc) temperature = (float)atof(argv[++i]);
        else if ((a == "--tokens" || a == "--max-tokens" || a == "-n") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--chat" || a == "-i") interactive = true;
        else if (a == "--bench") bench = true;
        else if (a == "--help" || a == "-h") {
            printf("Usage: dicernn-cli --model <file.dicernn> [--prompt \"...\"] [--mode chat|raw] [--temp 0.0] [--tokens 128] [--threads N] [--chat] [--bench]\n");
            return 0;
        }
    }

    dicernn::PureRnnModel model;
    if (!model.load(model_path, threads)) {
        fprintf(stderr, "Error: failed to load %s\n", model_path.c_str());
        return 1;
    }

    const auto& h = model.header();
    printf("[DiceRNN C/C++] %s | %.1fM params | %.1f MB mmap | %.2f MB O(1) state | L=%u d=%u H=%u | L%d Calc / L%d VM | %s | %d threads | loaded in %.3fs\n",
           model.model_name().c_str(), (double)h.total_params / 1e6, model.file_mb(),
           model.state_memory_kb() / 1024.0, h.n_layers, h.d_model, h.n_heads,
           h.calc_expert_layer, h.vm_expert_layer, dicernn_simd_info(), model.num_threads(), model.load_seconds());

    if (bench) {
        auto st = model.init_state();
        std::vector<float> logits((size_t)h.vocab_size);
        /* Warmup 4 tokens */
        for (int i = 0; i < 4; ++i) model.step(100 + i, st, logits.data(), false);
        const int N = 40;
        auto t0 = std::chrono::steady_clock::now();
        int32_t cur = 100;
        std::mt19937 bench_rng(42);
        dicernn::SampleParams bench_sp{};
        bench_sp.temperature = 0.0f;
        for (int i = 0; i < N; ++i) {
            model.step(cur, st, logits.data(), false);
            cur = model.sample(logits.data(), {}, bench_sp, bench_rng, true);
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[BENCH] %d decode tokens in %.3fs -> %.2f tok/s (%.2f ms/tok, 0%% GPU)\n",
               N, dt, (double)N / dt, 1000.0 * dt / (double)N);
        return 0;
    }

    const bool is_chatml = (h.chat_format == DICERNN_CHAT_CHATML);
    const bool isolate   = !is_chatml;
    auto uids = model.tokenizer().encode("user");
    int32_t user_tid = uids.empty() ? -1 : uids[0];
    std::mt19937 rng((uint32_t)seed);

    auto run_once = [&](const std::string& p_in, dicernn::ModelState& st, bool clear_exp) {
        std::string fmt = model.format_prompt(p_in, mode, {});
        auto ids = model.tokenizer().encode(fmt);
        if (ids.empty()) ids.push_back(h.eos_id);
        std::vector<float> logits((size_t)h.vocab_size);
        std::vector<dicernn::ExpertEvent> tr;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ids.size(); ++i) {
            if (clear_exp && is_chatml && ids[i] == h.im_start_id && i + 1 < ids.size() && ids[i + 1] == user_tid) {
                model.clear_expert_states(st);
                tr.clear();
            }
            model.step(ids[i], st, (i + 1 == ids.size()) ? logits.data() : nullptr, isolate, &tr);
        }
        dicernn::SampleParams sp{};
        sp.temperature = temperature;
        sp.repetition_penalty = (temperature > 0.0f) ? 1.10f : 1.0f;
        sp.presence_penalty = (temperature > 0.0f) ? 0.10f : 0.0f;
        std::vector<int32_t> gen;
        for (int s = 0; s < max_tokens; ++s) {
            int32_t nxt = model.sample(logits.data(), gen, sp, rng, model.is_expert_reading(st));
            if (model.is_stop_token(nxt)) break;
            gen.push_back(nxt);
            std::string piece = model.tokenizer().decode_token(nxt);
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
            model.step(nxt, st, logits.data(), isolate, &tr);
        }
        double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        printf("\n[%zu tok · %.1f tok/s · %.2fs", gen.size(), (double)gen.size() / dt, dt);
        for (const auto& ev : tr) printf(" · %s=%s", ev.mode.c_str(), ev.val_str.c_str());
        printf("]\n");
    };

    if (interactive) {
        auto st = model.init_state();
        printf("Interactive O(1) Pure-RNN Chat (type 'exit' to quit, 'clear' to reset state):\n");
        std::string line;
        while (true) {
            printf("\nYou> ");
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "exit" || line == "quit") break;
            if (line == "clear") { st = model.init_state(); printf("[O(1) state reset]\n"); continue; }
            if (line.empty()) continue;
            printf("Dice> ");
            run_once(line, st, true);
            if (is_chatml) {
                model.step(h.im_end_id, st, nullptr, false, nullptr);
                for (int32_t nl : model.tokenizer().encode("\n")) model.step(nl, st, nullptr, false, nullptr);
            }
        }
        return 0;
    }

    if (prompt.empty()) prompt = "Who are you?";
    auto st = model.init_state();
    run_once(prompt, st, false);
    return 0;
}
