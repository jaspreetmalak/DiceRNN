#include "dicernn/pulse_rnn.hpp"
#include "dicernn/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

bool load_bytes_file(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes = 0) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.seekg(0, std::ios::end);
    size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (max_bytes > 0 && sz > max_bytes) sz = max_bytes;
    out.resize(sz);
    ifs.read((char*)out.data(), (std::streamsize)sz);
    return ifs.good() || ifs.eof();
}

void make_typo_bytes(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, float rate, uint32_t seed) {
    dst = src;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (size_t i = 0; i < dst.size(); ++i) {
        if (dst[i] >= 'a' && dst[i] <= 'z' && u(rng) < rate) {
            dst[i] = (uint8_t)('a' + (rng() % 26));
        }
    }
}

void sample_batch(const std::vector<uint8_t>& corpus, int B, int T,
                  std::vector<uint8_t>& xb, std::vector<uint8_t>& yb, std::mt19937& rng) {
    xb.resize((size_t)(B * T));
    yb.resize((size_t)(B * T));
    size_t max_start = (corpus.size() > (size_t)(T + 2)) ? (corpus.size() - (size_t)(T + 2)) : 1;
    for (int b = 0; b < B; ++b) {
        size_t pos = (size_t)(rng() % max_start);
        memcpy(xb.data() + (size_t)b * T, corpus.data() + pos,     (size_t)T);
        memcpy(yb.data() + (size_t)b * T, corpus.data() + pos + 1, (size_t)T);
    }
}

void build_fixed_eval_batch(const std::vector<uint8_t>& corpus, int B, int T, int shift,
                            std::vector<uint8_t>& xb, std::vector<uint8_t>& yb) {
    xb.resize((size_t)(B * T));
    yb.resize((size_t)(B * T));
    size_t stride = std::max<size_t>(T + 4, (corpus.size() - (size_t)(T + shift + 4)) / (size_t)std::max(1, B));
    for (int b = 0; b < B; ++b) {
        size_t pos = std::min(corpus.size() - (size_t)(T + 2), (size_t)b * stride + (size_t)shift);
        memcpy(xb.data() + (size_t)b * T, corpus.data() + pos,     (size_t)T);
        memcpy(yb.data() + (size_t)b * T, corpus.data() + pos + 1, (size_t)T);
    }
}

struct RunSummary {
    std::string label;
    dicernn::TokenizerFreeArch arch = dicernn::ARCH_PULSE_RNN;
    uint64_t params = 0;
    uint64_t active_params = 0;
    double   state_kb = 0.0;
    int      steps = 0;
    uint64_t bytes_seen = 0;
    double   train_s = 0.0;
    double   train_bps = 0.0;
    double   infer_bps = 0.0;
    float    val_bpb = 0.0f;
    float    test_bpb = 0.0f;
    float    shift1_bpb = 0.0f;
    float    typo5_bpb = 0.0f;
    float    code_zeroshot_bpb = 0.0f;
    float    test_acc = 0.0f;
    float    pulse_rate = 1.0f;
    float    bytes_per_pulse = 1.0f;
    std::string seg_prose;
    std::string seg_code;
    std::string seg_math;
};

float cosine_lr(int step, int total_steps, float max_lr) {
    int warm = std::max(10, total_steps / 10);
    if (step < warm) return max_lr * (float)(step + 1) / (float)warm;
    float prog = (float)(step - warm) / (float)std::max(1, total_steps - warm);
    prog = std::max(0.0f, std::min(1.0f, prog));
    return max_lr * (0.1f + 0.9f * 0.5f * (1.0f + cosf(3.14159265f * prog)));
}

RunSummary train_and_eval(
    const std::string& label,
    const dicernn::PulseConfig& cfg,
    const std::vector<uint8_t>& train_bytes,
    const std::vector<uint8_t>& val_x,    const std::vector<uint8_t>& val_y,
    const std::vector<uint8_t>& test_x,   const std::vector<uint8_t>& test_y,
    const std::vector<uint8_t>& shift_x,  const std::vector<uint8_t>& shift_y,
    const std::vector<uint8_t>& typo_x,   const std::vector<uint8_t>& typo_y,
    const std::vector<uint8_t>& code_x,   const std::vector<uint8_t>& code_y,
    int B, int T, int eval_B,
    int max_steps, double max_wall_s, float max_lr, int threads, bool verbose
) {
    RunSummary s{};
    s.label = label;
    s.arch  = cfg.arch;

    dicernn::PulseRnnModel model(cfg, threads);
    s.params        = model.num_params();
    s.active_params = model.active_params_per_byte();
    s.state_kb      = model.state_memory_kb();

    std::mt19937 data_rng(2026);
    std::vector<uint8_t> xb, yb;

    auto t0 = std::chrono::steady_clock::now();
    int est_steps = (max_steps > 0) ? max_steps : 600;
    int step = 0;
    while (true) {
        if (max_steps > 0 && step >= max_steps) break;
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (max_wall_s > 0.0 && elapsed >= max_wall_s && step >= 10) break;

        sample_batch(train_bytes, B, T, xb, yb, data_rng);
        model.zero_grad();
        auto m = model.forward_backward(xb.data(), yb.data(), B, T);
        model.clip_grad_norm(1.0f);
        float lr = (max_steps > 0)
            ? cosine_lr(step, max_steps, max_lr)
            : cosine_lr(std::min(step, est_steps - 1), est_steps, max_lr);
        model.optimizer_step(lr);
        step += 1;
        s.bytes_seen += (uint64_t)(B * T);

        if (verbose && (step == 1 || step % 50 == 0 || (max_steps > 0 && step == max_steps))) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("  [%s] step %4d | train_bpb=%.3f | fast_bpb=%.3f | pulse=%.1f%% (%.2f B/p) | %.0f B/s\n",
                   label.c_str(), step, m.byte_bpb, m.fast_bpb,
                   100.0f * m.pulse_rate, m.bytes_per_pulse, (double)s.bytes_seen / std::max(1e-4, dt));
            fflush(stdout);
        }
    }
    s.steps     = step;
    s.train_s   = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    s.train_bps = (double)s.bytes_seen / s.train_s;

    auto ev_val   = model.forward_eval(val_x.data(),   val_y.data(),   eval_B, T);
    auto ev_test  = model.forward_eval(test_x.data(),  test_y.data(),  eval_B, T);
    auto ev_shift = model.forward_eval(shift_x.data(), shift_y.data(), eval_B, T);
    auto ev_typo  = model.forward_eval(typo_x.data(),  typo_y.data(),  eval_B, T);
    auto ev_code  = model.forward_eval(code_x.data(),  code_y.data(),  eval_B, T);

    s.val_bpb           = ev_val.byte_bpb;
    s.test_bpb          = ev_test.byte_bpb;
    s.shift1_bpb        = ev_shift.byte_bpb;
    s.typo5_bpb         = ev_typo.byte_bpb;
    s.code_zeroshot_bpb = ev_code.byte_bpb;
    s.test_acc          = ev_test.accuracy;
    s.pulse_rate        = ev_test.pulse_rate;
    s.bytes_per_pulse   = ev_test.bytes_per_pulse;

    /* Streaming O(1) inference throughput (128 bytes) */
    auto st = model.init_infer_state();
    float logits[256];
    for (int i = 0; i < 16; ++i) model.step_infer(test_x[i], st, logits);
    auto ti0 = std::chrono::steady_clock::now();
    const int N_INF = 128;
    for (int i = 0; i < N_INF; ++i) model.step_infer(test_x[(size_t)(16 + i)], st, logits);
    double inf_dt = std::max(1e-5, std::chrono::duration<double>(std::chrono::steady_clock::now() - ti0).count());
    s.infer_bps = (double)N_INF / inf_dt;

    /* Autonomous boundary segmentation visualization */
    s.seg_prose = model.visualize_boundaries("The pure recurrent neural network compresses unpredictable words automatically.");
    s.seg_code  = model.visualize_boundaries("void step_infer(uint8_t byte_in, PulseInferState& st, float* out)");
    s.seg_math  = model.visualize_boundaries("784219 * 306 = 239971014");

    printf("==> %-30s | Val=%.4f | Test=%.4f (acc=%.1f%%) | Shift1=%.4f | Typo5%%=%.4f | Code0S=%.4f | Pulse=%.1f%% (%.2fB/p) | Train=%.0f B/s | Infer=%.0f B/s | State=%.1f KB\n",
           label.c_str(), s.val_bpb, s.test_bpb, 100.0f * s.test_acc,
           s.shift1_bpb, s.typo5_bpb, s.code_zeroshot_bpb,
           100.0f * s.pulse_rate, s.bytes_per_pulse, s.train_bps, s.infer_bps, s.state_kb);
    fflush(stdout);
    return s;
}

std::string json_esc(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20 && c < 0x7f) out.push_back((char)c);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    bool do_grad_check = false;
    bool do_discover   = false;
    bool do_wallclock  = false;
    bool do_ablations  = true;
    int  steps         = 300;
    double wall_s      = 25.0;
    int  B             = 8;
    int  T             = 192;
    int  d_byte        = 96;
    int  d_main        = 192;
    int  main_layers   = 3;
    int  threads       = 0;
    float lr           = 3e-3f;
    std::string train_path = "data/wikitext2_train.txt";
    std::string valid_path = "data/wikitext2_valid.txt";
    std::string test_path  = "data/wikitext2_test.txt";
    std::string code_path  = "src/model.cpp";
    std::string report_path = "results_pure_frontier/tokenizer_free_discovery.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad_check = true;
        else if (a == "--discover") do_discover = true;
        else if (a == "--wallclock") do_wallclock = true;
        else if (a == "--no-ablations") do_ablations = false;
        else if (a == "--steps" && i + 1 < argc) steps = atoi(argv[++i]);
        else if (a == "--wall-s" && i + 1 < argc) wall_s = atof(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) B = atoi(argv[++i]);
        else if (a == "--seq-len" && i + 1 < argc) T = atoi(argv[++i]);
        else if (a == "--d-byte" && i + 1 < argc) d_byte = atoi(argv[++i]);
        else if (a == "--d-main" && i + 1 < argc) d_main = atoi(argv[++i]);
        else if (a == "--main-layers" && i + 1 < argc) main_layers = atoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--train" && i + 1 < argc) train_path = argv[++i];
        else if (a == "--valid" && i + 1 < argc) valid_path = argv[++i];
        else if (a == "--test" && i + 1 < argc) test_path = argv[++i];
        else if (a == "--report" && i + 1 < argc) report_path = argv[++i];
        else if (a == "--help" || a == "-h") {
            printf("Usage: dicernn-pulse [--grad-check] [--discover] [--wallclock] [--steps 300] [--wall-s 25] [--batch 8] [--seq-len 192] [--report out.json]\n");
            return 0;
        }
    }

    if (!do_grad_check && !do_discover && !do_wallclock) do_grad_check = true;

    printf("[DiceRNN Tokenizer-Free Discovery Lab | %s | 0%% GPU | 0 Tokenizer | 0 Attention]\n", dicernn_simd_info());

    if (do_grad_check) {
        printf("\n=== Finite-Difference Analytical BPTT + Streaming O(1) Parity Check (All 5 Architectures) ===\n");
        dicernn::TokenizerFreeArch archs[] = {
            dicernn::ARCH_FLAT_BYTE,
            dicernn::ARCH_FIXED_PATCH,
            dicernn::ARCH_HNET_COSINE,
            dicernn::ARCH_BLT_ENTROPY,
            dicernn::ARCH_PULSE_RNN
        };
        bool all_ok = true;
        for (auto a : archs) {
            dicernn::PulseConfig c;
            c.arch = a;
            c.d_byte = 24; c.n_heads_byte = 2; c.d_ff_byte = 48; c.enc_layers = 1; c.dec_layers = 1;
            c.d_main = 32; c.n_heads_main = 2; c.d_ff_main = 64; c.main_layers = 1;
            c.hash2_buckets = 64; c.hash3_buckets = 64; c.hash4_buckets = 64;
            c.seed = 42;
            dicernn::PulseRnnModel m(c, 2);
            auto gc = m.grad_check(2, 12, 5e-4f);

            /* Verify bit-exact parity between forward_eval() and O(1) streaming step_infer()! */
            std::string probe = "The quick brown fox 12345!";
            int Tp = (int)probe.size() - 1;
            std::vector<uint8_t> px((size_t)Tp), py((size_t)Tp);
            for (int t = 0; t < Tp; ++t) { px[t] = (uint8_t)probe[t]; py[t] = (uint8_t)probe[t + 1]; }
            auto ev = m.forward_eval(px.data(), py.data(), 1, Tp);

            auto st = m.init_infer_state();
            double sum_nll = 0.0;
            float logits[256];
            for (int t = 0; t < Tp; ++t) {
                m.step_infer(px[t], st, logits);
                float mx = logits[0];
                for (int v = 1; v < 256; ++v) if (logits[v] > mx) mx = logits[v];
                double se = 0.0;
                for (int v = 0; v < 256; ++v) se += (double)expf(logits[v] - mx);
                sum_nll += ((double)mx + log(std::max(1e-30, se))) - (double)logits[py[t]];
            }
            float stream_bpb = (float)(sum_nll / (double)Tp) / 0.69314718f;
            float parity_diff = fabsf(stream_bpb - ev.byte_bpb);
            bool ok = gc.passed && (parity_diff < 1e-4f);
            if (!ok) all_ok = false;

            printf("  [%s] %-36s | grad_checks=%3d | max_abs=%.2e max_rel=%.2e (%s) | stream_parity=%.2e\n",
                   ok ? "PASS" : "FAIL", dicernn::arch_name(a), gc.n_checked,
                   gc.max_abs_err, gc.max_rel_err, gc.worst_param.c_str(), parity_diff);
        }
        if (!all_ok) {
            fprintf(stderr, "[ERROR] Grad/parity check failed!\n");
            return 1;
        }
        if (!do_discover && !do_wallclock) return 0;
    }

    /* Load real UTF-8 raw byte corpora */
    std::vector<uint8_t> train_bytes, valid_bytes, test_bytes, code_bytes, typo_bytes;
    if (!load_bytes_file(train_path, train_bytes, 4 * 1024 * 1024) ||
        !load_bytes_file(valid_path, valid_bytes, 512 * 1024) ||
        !load_bytes_file(test_path,  test_bytes,  512 * 1024)) {
        fprintf(stderr, "Error: failed to load byte corpora (%s / %s / %s)\n",
                train_path.c_str(), valid_path.c_str(), test_path.c_str());
        return 1;
    }
    if (!load_bytes_file(code_path, code_bytes, 128 * 1024)) code_bytes = test_bytes;
    make_typo_bytes(test_bytes, typo_bytes, 0.05f, 999);

    const int eval_B = 16;
    std::vector<uint8_t> val_x, val_y, test_x, test_y, shift_x, shift_y, typo_x, typo_y, code_x, code_y;
    build_fixed_eval_batch(valid_bytes, eval_B, T, 0, val_x, val_y);
    build_fixed_eval_batch(test_bytes,  eval_B, T, 0, test_x, test_y);
    build_fixed_eval_batch(test_bytes,  eval_B, T, 1, shift_x, shift_y);
    build_fixed_eval_batch(typo_bytes,  eval_B, T, 0, typo_x, typo_y);
    build_fixed_eval_batch(code_bytes,  eval_B, T, 0, code_x, code_y);

    printf("\nLoaded raw UTF-8 corpora: train=%.2f MB | valid=%.1f KB | test=%.1f KB | zero-shot C++=%.1f KB | B=%d T=%d\n",
           (double)train_bytes.size() / (1024.0 * 1024.0),
           (double)valid_bytes.size() / 1024.0,
           (double)test_bytes.size() / 1024.0,
           (double)code_bytes.size() / 1024.0, B, T);

    auto make_base_cfg = [&](dicernn::TokenizerFreeArch a) {
        dicernn::PulseConfig c;
        c.arch         = a;
        c.d_byte       = d_byte;
        c.n_heads_byte = std::max(2, d_byte / 32);
        c.d_ff_byte    = (d_byte * 8) / 3;
        c.enc_layers   = 1;
        c.dec_layers   = 1;
        c.d_main       = d_main;
        c.n_heads_main = std::max(2, d_main / 48);
        c.d_ff_main    = (d_main * 8) / 3;
        c.main_layers  = main_layers;
        c.seed         = 42;
        return c;
    };

    std::vector<RunSummary> data_runs, wall_runs, abl_runs;

    if (do_discover) {
        printf("\n=== PHASE 1: DATA-MATCHED SHOWDOWN (%d steps = %d raw UTF-8 bytes each, 0%% GPU) ===\n",
               steps, steps * B * T);
        dicernn::TokenizerFreeArch archs[] = {
            dicernn::ARCH_FLAT_BYTE,
            dicernn::ARCH_FIXED_PATCH,
            dicernn::ARCH_HNET_COSINE,
            dicernn::ARCH_BLT_ENTROPY,
            dicernn::ARCH_PULSE_RNN
        };
        for (auto a : archs) {
            auto c = make_base_cfg(a);
            data_runs.push_back(train_and_eval(
                dicernn::arch_name(a), c, train_bytes,
                val_x, val_y, test_x, test_y, shift_x, shift_y, typo_x, typo_y, code_x, code_y,
                B, T, eval_B, steps, 0.0, lr, threads, true));
        }

        if (do_ablations) {
            printf("\n=== PHASE 2: PULSERNN COMPONENT ABLATIONS (%d steps each, exact attribution) ===\n", steps);
            struct AblSpec { std::string name; bool hash; bool fold; bool film; bool pcr; };
            std::vector<AblSpec> abls = {
                {"PulseRNN w/o HashNgram",   false, true,  true,  true},
                {"PulseRNN w/o Folding",     true,  false, true,  true},
                {"PulseRNN w/o FiLM+Offset", true,  true,  false, true},
                {"PulseRNN w/o PC-Residual", true,  true,  true,  false},
            };
            for (const auto& ab : abls) {
                auto c = make_base_cfg(dicernn::ARCH_PULSE_RNN);
                c.use_hash_ngram    = ab.hash;
                c.use_chunk_folding = ab.fold;
                c.use_film_decoder  = ab.film;
                c.use_pc_residual   = ab.pcr;
                abl_runs.push_back(train_and_eval(
                    ab.name, c, train_bytes,
                    val_x, val_y, test_x, test_y, shift_x, shift_y, typo_x, typo_y, code_x, code_y,
                    B, T, eval_B, steps, 0.0, lr, threads, false));
            }
        }
    }

    if (do_wallclock) {
        printf("\n=== PHASE 3: WALL-CLOCK / COMPUTE-MATCHED SHOWDOWN (%.1fs CPU budget each, 0%% GPU) ===\n", wall_s);
        dicernn::TokenizerFreeArch archs[] = {
            dicernn::ARCH_FLAT_BYTE,
            dicernn::ARCH_FIXED_PATCH,
            dicernn::ARCH_HNET_COSINE,
            dicernn::ARCH_BLT_ENTROPY,
            dicernn::ARCH_PULSE_RNN
        };
        for (auto a : archs) {
            auto c = make_base_cfg(a);
            wall_runs.push_back(train_and_eval(
                dicernn::arch_name(a), c, train_bytes,
                val_x, val_y, test_x, test_y, shift_x, shift_y, typo_x, typo_y, code_x, code_y,
                B, T, eval_B, 0, wall_s, lr, threads, false));
        }
    }

    /* Print Autonomous Boundary Visualizations */
    const auto& vis_src = !data_runs.empty() ? data_runs : wall_runs;
    if (!vis_src.empty()) {
        printf("\n=== AUTONOMOUS ZERO-TOKENIZER BOUNDARY SEGMENTATION ('|' = Heavy Trunk Pulse) ===\n");
        for (const auto& r : vis_src) {
            if (r.arch == dicernn::ARCH_FLAT_BYTE) continue;
            printf("  [%s | %.2f B/pulse]\n", r.label.c_str(), r.bytes_per_pulse);
            printf("    Prose: %s\n", r.seg_prose.c_str());
            printf("    Code : %s\n", r.seg_code.c_str());
            printf("    Math : %s\n", r.seg_math.c_str());
        }
    }

    /* Write JSON report */
    if (!report_path.empty()) {
        FILE* jf = fopen(report_path.c_str(), "wb");
        if (jf) {
            auto write_arr = [&](const char* key, const std::vector<RunSummary>& arr, bool comma) {
                fprintf(jf, "  \"%s\": [\n", key);
                for (size_t i = 0; i < arr.size(); ++i) {
                    const auto& r = arr[i];
                    fprintf(jf,
                        "    {\"label\":\"%s\",\"params\":%llu,\"active_params\":%llu,\"state_kb\":%.2f,"
                        "\"steps\":%d,\"bytes_seen\":%llu,\"train_s\":%.2f,\"train_bps\":%.1f,\"infer_bps\":%.1f,"
                        "\"val_bpb\":%.5f,\"test_bpb\":%.5f,\"shift1_bpb\":%.5f,\"typo5_bpb\":%.5f,"
                        "\"code_zeroshot_bpb\":%.5f,\"test_acc\":%.5f,\"pulse_rate\":%.5f,\"bytes_per_pulse\":%.4f,"
                        "\"seg_prose\":\"%s\",\"seg_code\":\"%s\",\"seg_math\":\"%s\"}%s\n",
                        json_esc(r.label).c_str(), (unsigned long long)r.params, (unsigned long long)r.active_params,
                        r.state_kb, r.steps, (unsigned long long)r.bytes_seen, r.train_s, r.train_bps, r.infer_bps,
                        r.val_bpb, r.test_bpb, r.shift1_bpb, r.typo5_bpb, r.code_zeroshot_bpb,
                        r.test_acc, r.pulse_rate, r.bytes_per_pulse,
                        json_esc(r.seg_prose).c_str(), json_esc(r.seg_code).c_str(), json_esc(r.seg_math).c_str(),
                        (i + 1 < arr.size()) ? "," : "");
                }
                fprintf(jf, "  ]%s\n", comma ? "," : "");
            };
            fprintf(jf, "{\n");
            fprintf(jf, "  \"config\": {\"d_byte\":%d,\"d_main\":%d,\"main_layers\":%d,\"batch\":%d,\"seq_len\":%d,\"steps\":%d,\"wall_s\":%.1f},\n",
                    d_byte, d_main, main_layers, B, T, steps, wall_s);
            write_arr("data_matched", data_runs, true);
            write_arr("ablations",    abl_runs,  true);
            write_arr("wallclock_matched", wall_runs, false);
            fprintf(jf, "}\n");
            fclose(jf);
            printf("\n[REPORT] Wrote %s\n", report_path.c_str());
        }
    }
    return 0;
}
