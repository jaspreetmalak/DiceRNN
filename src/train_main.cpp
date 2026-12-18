#include "dicernn/train.hpp"
#include "dicernn/model.hpp"
#include "dicernn/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace dicernn;

namespace {

void print_usage(const char* prog) {
    printf("DiceRNN 100%% Native C/C++ (+ CUDA/HIP) Training Engine\n");
    printf("Usage: %s [options]\n\n", prog);
    printf("Architecture:\n");
    printf("  --cell <name>       gendelta_vfirst (default) | kda | titans_momentum\n");
    printf("  --vocab <int>       Vocabulary size (default: 8192)\n");
    printf("  --d-model <int>     Model hidden dimension (default: 512)\n");
    printf("  --n-layers <int>    Number of pure-RNN layers (default: 8)\n");
    printf("  --n-heads <int>     Number of recurrent heads (default: 8)\n");
    printf("  --d-ff <int>        SwiGLU FFN hidden dim (default: 1344)\n");
    printf("  --gamma-rank <int>  Decay low-rank bottleneck (default: auto max(16, d/8))\n");
    printf("  --untie             Untie tok_emb and lm_head weights\n");
    printf("  --qkv-bias          Enable Q/K/A/V biases\n\n");
    printf("Training:\n");
    printf("  --device <dev>      auto (default) | cpu | gpu\n");
    printf("  --batch <int>       Microbatch size B (default: 4)\n");
    printf("  --seq-len <int>     Sequence length T (default: 128)\n");
    printf("  --grad-accum <int>  Gradient accumulation microbatches (default: 1)\n");
    printf("  --steps <int>       Training steps (default: 50)\n");
    printf("  --warmup <int>      Warmup steps (default: 5)\n");
    printf("  --lr <float>        Peak learning rate (default: 3e-4)\n");
    printf("  --wd <float>        Weight decay (default: 0.1)\n");
    printf("  --grad-clip <float> Global grad norm clip (default: 1.0)\n");
    printf("  --optimizer <opt>   muon (default) | adamw\n");
    printf("  --schedule <sch>    wsd (default) | cosine\n");
    printf("  --fp32              Force pure FP32 on GPU (disable FP16 Tensor Cores)\n");
    printf("  --threads <int>     CPU worker threads (0 = auto)\n");
    printf("  --seed <int>        Random seed (default: 42)\n\n");
    printf("Data & Checkpoints:\n");
    printf("  --data <path>       Training data (.bin uint16, .u32, or .txt; omit for synthetic)\n");
    printf("  --resume <path>     Initialize weights from existing .dicernn checkpoint\n");
    printf("  --donor-tok <path>  Copy embedded DTOK tokenizer blob from donor .dicernn\n");
    printf("  --save <path>       Export trained checkpoint directly to native .dicernn\n");
    printf("  --export-int8       Quantize exported Linear weights to Per-Channel Symmetric INT8\n\n");
    printf("Diagnostics & Benchmarks:\n");
    printf("  --bench             Run warmup + timed throughput benchmark (tok/s, ms/step, VRAM)\n");
    printf("  --grad-check        Run exact finite-difference numerical gradient check on CPU\n");
    printf("  --parity-check      Verify GPU vs CPU forward loss & gradient parity\n");
}

const char* cell_name(uint32_t kind) {
    switch (kind) {
        case DICERNN_CELL_KDA:             return "KDA";
        case DICERNN_CELL_GENDELTA_VFIRST: return "GenDeltaVFirst";
        case DICERNN_CELL_TITANS_MOMENTUM: return "TitansMomentum";
        default:                           return "Unknown";
    }
}

int run_grad_check(const TrainConfig& base_cfg) {
    TrainConfig cfg = base_cfg;
    cfg.vocab_size = 24;
    cfg.d_model    = 16;
    cfg.n_layers   = 2;
    cfg.n_heads    = 2;
    cfg.d_ff       = 32;
    cfg.gamma_rank = 8;
    cfg.batch_size = 2;
    cfg.seq_len    = 7;
    cfg.eos_id     = 0;

    TrainablePureRNN model(cfg);
    /* Amplify 0.02-init linear/emb weights by 5x (keep 0.85-init conv weights at O(1)) */
    for (auto& up : model.params()) {
        if ((up->ndim >= 2 && up->name.find(".conv_") == std::string::npos) ||
            up->name.find("a_scale") != std::string::npos) {
            for (float& v : up->data) v *= 5.0f;
        }
    }
    std::mt19937 rng(123);
    std::vector<int32_t> x(cfg.batch_size * cfg.seq_len), y(cfg.batch_size * cfg.seq_len);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (int32_t)(rng() % cfg.vocab_size);
        y[i] = (int32_t)(rng() % cfg.vocab_size);
    }
    x[3] = cfg.eos_id; /* exercise exact document-boundary reset masking! */

    model.zero_grad();
    float loss0 = model.forward_backward_cpu(x.data(), y.data(), cfg.batch_size, cfg.seq_len, 1.0f);
    printf("[grad-check] cell=%s loss=%.6f params=%llu\n",
           cell_name(cfg.cell_kind), loss0, (unsigned long long)model.total_params());

    const float eps = 5e-4f;
    double max_rel = 0.0, max_abs = 0.0;
    std::string worst_name;
    int checked = 0;
    int failed = 0;

    for (auto& up : model.params()) {
        TrainParam& p = *up;
        size_t idxs[4] = {0, p.numel / 3, (2 * p.numel) / 3, p.numel - 1};
        for (int k = 0; k < 4; ++k) {
            size_t idx = idxs[k];
            if (k > 0 && idx == idxs[k - 1]) continue;
            float orig = p.data[idx];
            float ana  = p.grad[idx];

            p.data[idx] = orig + eps;
            float lp = model.forward_loss_cpu(x.data(), y.data(), cfg.batch_size, cfg.seq_len);
            p.data[idx] = orig - eps;
            float lm = model.forward_loss_cpu(x.data(), y.data(), cfg.batch_size, cfg.seq_len);
            p.data[idx] = orig;

            float num = (lp - lm) / (2.0f * eps);
            double abse = fabs((double)ana - (double)num);
            double denom = std::max<double>(1e-2, std::max<double>(fabs(ana), fabs(num)));
            double rel = abse / denom;
            if (abse > max_abs) max_abs = abse;
            if (rel > max_rel) {
                max_rel = rel;
                worst_name = p.name + "[" + std::to_string(idx) + "] (ana=" + std::to_string(ana) +
                             ", num=" + std::to_string(num) + ")";
            }
            if (abse > 3e-4 + 5e-3 * std::max<double>(fabs(ana), fabs(num))) failed++;
            checked++;
        }
    }
    printf("[grad-check] Checked %d entries across %zu tensors | max_abs=%.3e | max_rel=%.3e | failed=%d (%s)\n",
           checked, model.params().size(), max_abs, max_rel, failed, worst_name.c_str());
    return (failed == 0) ? 0 : 1;
}

int run_gpu_parity_check(const TrainConfig& base_cfg) {
    if (!gpu_training_available()) {
        fprintf(stderr, "[parity-check] GPU backend unavailable.\n");
        return 1;
    }
    TrainConfig cfg = base_cfg;
    cfg.vocab_size = 128;
    cfg.d_model    = (base_cfg.d_model >= 64 && (base_cfg.d_model % 64 == 0)) ? 128 : 64;
    cfg.n_layers   = 2;
    cfg.n_heads    = cfg.d_model / 64;
    if (cfg.n_heads < 1) cfg.n_heads = 1;
    cfg.d_ff       = cfg.d_model * 2;
    cfg.gamma_rank = 16;
    cfg.batch_size = 2;
    cfg.seq_len    = 16;

    TrainablePureRNN cpu_model(cfg);
    std::mt19937 rng(777);
    std::vector<int32_t> x(cfg.batch_size * cfg.seq_len), y(cfg.batch_size * cfg.seq_len);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (int32_t)(rng() % cfg.vocab_size);
        y[i] = (int32_t)(rng() % cfg.vocab_size);
    }
    x[5] = cfg.eos_id;

    cpu_model.zero_grad();
    float cpu_loss = cpu_model.forward_backward_cpu(x.data(), y.data(), cfg.batch_size, cfg.seq_len, 1.0f);
    std::vector<std::vector<float>> cpu_grads;
    cpu_grads.reserve(cpu_model.params().size());
    for (const auto& p : cpu_model.params()) cpu_grads.push_back(p->grad);

    GpuTrainer gpu(cpu_model);
    gpu.zero_grad();
    float gpu_loss = gpu.forward_backward(x.data(), y.data(), cfg.batch_size, cfg.seq_len, 1.0f);
    gpu.sync_grads_to_host(cpu_model);

    double loss_diff = fabs((double)cpu_loss - (double)gpu_loss);
    double max_grad_rel = 0.0;
    std::string worst;
    for (size_t pi = 0; pi < cpu_model.params().size(); ++pi) {
        const auto& p = *cpu_model.params()[pi];
        const auto& cg = cpu_grads[pi];
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < p.numel; ++i) {
            double d = (double)p.grad[i] - (double)cg[i];
            num += d * d;
            den += (double)cg[i] * (double)cg[i];
        }
        double rel = sqrt(num) / std::max(1e-6, sqrt(den));
        if (rel > max_grad_rel) {
            max_grad_rel = rel;
            worst = p.name;
        }
    }
    printf("[parity-check] device=%s fp16=%d cell=%s\n",
           gpu_device_summary().c_str(), cfg.gpu_fp16_tc ? 1 : 0, cell_name(cfg.cell_kind));
    printf("[parity-check] cpu_loss=%.6f gpu_loss=%.6f | loss_diff=%.3e | max_tensor_grad_l2_rel=%.3e (%s)\n",
           cpu_loss, gpu_loss, loss_diff, max_grad_rel, worst.c_str());
    double tol = cfg.gpu_fp16_tc ? 5e-2 : 2e-4;
    return (loss_diff < tol && max_grad_rel < tol) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    TrainConfig cfg;
    std::string device = "auto";
    std::string data_path;
    std::string resume_path;
    std::string donor_tok_path;
    std::string save_path;
    bool export_int8  = false;
    bool do_bench     = false;
    bool do_gradcheck = false;
    bool do_parity    = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", flag); exit(1); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--cell") {
            std::string c = need("--cell");
            if (c == "kda") cfg.cell_kind = DICERNN_CELL_KDA;
            else if (c == "titans_momentum" || c == "titans") cfg.cell_kind = DICERNN_CELL_TITANS_MOMENTUM;
            else cfg.cell_kind = DICERNN_CELL_GENDELTA_VFIRST;
        }
        else if (a == "--vocab")      cfg.vocab_size   = atoi(need("--vocab"));
        else if (a == "--d-model")    cfg.d_model      = atoi(need("--d-model"));
        else if (a == "--n-layers")   cfg.n_layers     = atoi(need("--n-layers"));
        else if (a == "--n-heads")    cfg.n_heads      = atoi(need("--n-heads"));
        else if (a == "--d-ff")       cfg.d_ff         = atoi(need("--d-ff"));
        else if (a == "--gamma-rank") cfg.gamma_rank   = atoi(need("--gamma-rank"));
        else if (a == "--untie")      cfg.tie_weights  = false;
        else if (a == "--qkv-bias")   cfg.qkv_bias     = true;
        else if (a == "--device")     device           = need("--device");
        else if (a == "--batch")      cfg.batch_size   = atoi(need("--batch"));
        else if (a == "--seq-len")    cfg.seq_len      = atoi(need("--seq-len"));
        else if (a == "--grad-accum") cfg.grad_accum   = atoi(need("--grad-accum"));
        else if (a == "--steps")      cfg.steps        = atoi(need("--steps"));
        else if (a == "--warmup")     cfg.warmup_steps = atoi(need("--warmup"));
        else if (a == "--lr")         cfg.lr           = (float)atof(need("--lr"));
        else if (a == "--wd")         cfg.weight_decay = (float)atof(need("--wd"));
        else if (a == "--grad-clip")  cfg.grad_clip    = (float)atof(need("--grad-clip"));
        else if (a == "--hard-alpha") cfg.hard_token_alpha = (float)atof(need("--hard-alpha"));
        else if (a == "--optimizer")  cfg.optimizer    = need("--optimizer");
        else if (a == "--schedule")   cfg.schedule     = need("--schedule");
        else if (a == "--fp32")       cfg.gpu_fp16_tc  = false;
        else if (a == "--threads")    cfg.n_threads    = atoi(need("--threads"));
        else if (a == "--seed")       cfg.seed         = (uint32_t)strtoul(need("--seed"), nullptr, 10);
        else if (a == "--data")       data_path        = need("--data");
        else if (a == "--resume")     resume_path      = need("--resume");
        else if (a == "--donor-tok")  donor_tok_path   = need("--donor-tok");
        else if (a == "--save")       save_path        = need("--save");
        else if (a == "--export-int8") export_int8     = true;
        else if (a == "--bench")      do_bench         = true;
        else if (a == "--grad-check") do_gradcheck     = true;
        else if (a == "--parity-check") do_parity      = true;
        else { fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (do_gradcheck) return run_grad_check(cfg);
    if (do_parity)    return run_gpu_parity_check(cfg);

    bool use_gpu = false;
    if (device == "gpu" || device == "cuda" || device == "hip") {
        if (!gpu_training_available()) {
            fprintf(stderr, "[dicernn-train] Requested GPU but no GPU backend is available (%s).\n",
                    gpu_device_summary().c_str());
            return 1;
        }
        use_gpu = true;
    } else if (device == "auto") {
        use_gpu = gpu_training_available();
    }

    TrainablePureRNN model(cfg);
    if (!resume_path.empty()) {
        if (!model.load_from_dicernn(resume_path)) {
            fprintf(stderr, "[dicernn-train] Failed to load resume checkpoint: %s\n", resume_path.c_str());
            return 1;
        }
        printf("[dicernn-train] Resumed weights from %s\n", resume_path.c_str());
    }

    /* Load or synthesize dataset */
    TokenDataset dataset;
    if (!data_path.empty()) {
        bool ok = false;
        if (data_path.size() >= 4 && data_path.substr(data_path.size() - 4) == ".bin") {
            ok = dataset.load_bin_u16(data_path);
        } else if (data_path.size() >= 4 && data_path.substr(data_path.size() - 4) == ".u32") {
            ok = dataset.load_bin_u32(data_path);
        } else if (!donor_tok_path.empty()) {
            PureRnnModel donor;
            if (donor.load(donor_tok_path, 1)) {
                ok = dataset.load_text_file(data_path, donor.tokenizer(), cfg.eos_id);
            }
        } else {
            ok = dataset.load_text_bytes(data_path, cfg.vocab_size, cfg.eos_id);
        }
        if (!ok) {
            fprintf(stderr, "[dicernn-train] Failed to load dataset: %s\n", data_path.c_str());
            return 1;
        }
        printf("[dicernn-train] Loaded %zu tokens from %s\n", dataset.size(), data_path.c_str());
    } else {
        size_t synth_n = std::max<size_t>(65536, (size_t)cfg.batch_size * cfg.seq_len * 16);
        dataset.generate_synthetic(synth_n, cfg.vocab_size, cfg.eos_id, cfg.seed + 17);
        printf("[dicernn-train] Synthesized %zu structured tokens (assoc-recall + motifs)\n", dataset.size());
    }

    const int toks_per_step = cfg.batch_size * cfg.seq_len * cfg.grad_accum;
    printf("======================================================================\n");
    printf(" DiceRNN Native C/C++ Trainer (0 Python, 0 PyTorch, 0 Attention)\n");
    printf(" Device   : %s\n", use_gpu ? gpu_device_summary().c_str() : dicernn_simd_info());
    printf(" Model    : %s | %dL d=%d H=%d (Dh=%d) d_ff=%d V=%d | %.2fM params\n",
           cell_name(cfg.cell_kind), cfg.n_layers, cfg.d_model, cfg.n_heads,
           cfg.d_model / cfg.n_heads, cfg.d_ff, cfg.vocab_size,
           (double)model.total_params() / 1e6);
    printf(" Train    : B=%d x T=%d x accum=%d = %d tok/step | opt=%s | sch=%s | %s\n",
           cfg.batch_size, cfg.seq_len, cfg.grad_accum, toks_per_step,
           cfg.optimizer.c_str(), cfg.schedule.c_str(),
           use_gpu ? (cfg.gpu_fp16_tc ? "FP16-TC + FP32-Master" : "FP32") : "FP32 SIMD");
    printf("======================================================================\n");

    std::unique_ptr<GpuTrainer> gpu;
    if (use_gpu) {
        gpu = std::make_unique<GpuTrainer>(model);
    }

    std::mt19937 rng(cfg.seed);
    std::vector<int32_t> x_all((size_t)toks_per_step), y_all((size_t)toks_per_step);
    std::vector<int32_t> x_mb, y_mb;

    int warmup_bench = do_bench ? 3 : 0;
    int total_iters  = cfg.steps + warmup_bench;

    double timed_s = 0.0;
    int timed_steps = 0;
    float first_loss = 0.0f, last_loss = 0.0f;

    for (int it = 0; it < total_iters; ++it) {
        for (int a = 0; a < cfg.grad_accum; ++a) {
            dataset.sample_batch(cfg.batch_size, cfg.seq_len, rng, x_mb, y_mb);
            size_t mb_n = (size_t)cfg.batch_size * cfg.seq_len;
            memcpy(x_all.data() + a * mb_n, x_mb.data(), mb_n * sizeof(int32_t));
            memcpy(y_all.data() + a * mb_n, y_mb.data(), mb_n * sizeof(int32_t));
        }

        int step_idx = std::max(0, it - warmup_bench);
        float lr = model.compute_lr(step_idx);
        float loss = 0.0f, gnorm = 0.0f;

        auto t0 = std::chrono::steady_clock::now();
        if (use_gpu) {
            loss = gpu->train_step(x_all.data(), y_all.data(), cfg.batch_size, cfg.seq_len, cfg.grad_accum, lr, &gnorm);
        } else {
            model.zero_grad();
            double lacc = 0.0;
            float lscale = 1.0f / (float)std::max(1, cfg.grad_accum);
            size_t mb_n = (size_t)cfg.batch_size * cfg.seq_len;
            for (int a = 0; a < cfg.grad_accum; ++a) {
                lacc += (double)model.forward_backward_cpu(x_all.data() + a * mb_n, y_all.data() + a * mb_n, cfg.batch_size, cfg.seq_len, lscale);
            }
            loss = (float)(lacc / (double)std::max(1, cfg.grad_accum));
            gnorm = model.clip_grad_norm(cfg.grad_clip);
            model.optimizer_step_cpu(lr);
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        if (it >= warmup_bench) {
            if (timed_steps == 0) first_loss = loss;
            last_loss = loss;
            timed_s += dt;
            timed_steps += 1;
        }

        int log_every = std::max(1, cfg.steps / 10);
        if (it == warmup_bench || it == total_iters - 1 || ((it - warmup_bench + 1) % log_every == 0 && it >= warmup_bench)) {
            double tps = (double)toks_per_step / std::max(1e-9, dt);
            printf("step %4d/%d | loss=%.4f | gnorm=%.3f | lr=%.2e | %.1f ms | %.0f tok/s\n",
                   step_idx + 1, cfg.steps, loss, gnorm, lr, dt * 1000.0, tps);
            fflush(stdout);
        }
    }

    double avg_ms  = (timed_s / std::max(1, timed_steps)) * 1000.0;
    double avg_tps = ((double)toks_per_step * timed_steps) / std::max(1e-9, timed_s);
    printf("----------------------------------------------------------------------\n");
    printf("SUMMARY | loss: %.4f -> %.4f | avg: %.1f ms/step | %.1f tok/s",
           first_loss, last_loss, avg_ms, avg_tps);
    if (use_gpu) {
        printf(" | peak_vram=%.1f MB (%.2f GB)", gpu->peak_vram_mb(), gpu->peak_vram_mb() / 1024.0);
    }
    printf("\n----------------------------------------------------------------------\n");

    if (!save_path.empty()) {
        if (use_gpu) gpu->sync_weights_to_host(model);
        if (!model.save_dicernn(save_path, export_int8, donor_tok_path)) {
            fprintf(stderr, "[dicernn-train] Failed to save checkpoint to %s\n", save_path.c_str());
            return 1;
        }
        printf("[dicernn-train] Saved native %s checkpoint -> %s\n",
               export_int8 ? "Per-Channel INT8" : "FP16", save_path.c_str());
    }

    return 0;
}
