#include "dicernn/self_wsp.hpp"
#include "dicernn/model.hpp"
#include "dicernn/ops.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace dicernn;

namespace {

void print_usage(const char* prog) {
    printf("DiceRNN Native C++20 Self-WSP / Self-WSP+ Engine (0 Backprop, 0 Python)\n");
    printf("Implements arXiv:2611.28833 (Self-WSP) + 5-Part Plateau Fix (Self-WSP+ + FWSP)\n\n");
    printf("Usage: %s [options]\n\n", prog);
    printf("Modes:\n");
    printf("  --compare             Run 3-way showdown: Vanilla Self-WSP vs Random-WSP vs Self-WSP+ (default)\n");
    printf("  --mode <m>            Single mode: vanilla | random | plus\n");
    printf("  --catalog             Print structured JSON tensor catalog and exit\n\n");
    printf("Model & Benchmark:\n");
    printf("  --model <path>        Load starting weights from existing .dicernn checkpoint\n");
    printf("  --d-model <int>       Model hidden dim when creating fresh model (default: 96)\n");
    printf("  --n-layers <int>      Number of GenDeltaVFirst layers (default: 4)\n");
    printf("  --n-heads <int>       Number of recurrent heads (default: 4)\n");
    printf("  --d-ff <int>          SwiGLU hidden dim (default: 192)\n");
    printf("  --vocab <int>         Vocab size (default: 128)\n");
    printf("  --prewarm-steps <int> Base retention pre-warm steps before WSP (default: 12; 0 when --model)\n");
    printf("  --prewarm-task <int>  Light base task exposure steps before WSP (default: 4; 0 when --model)\n\n");
    printf("Self-WSP Hyperparameters (100%% Forward-Only during WSP!):\n");
    printf("  --rounds <int>        Number of Self-WSP editing rounds (default: 30)\n");
    printf("  --probes <int>        Antithetic probes K per round (default: 4)\n");
    printf("  --rank <int>          Low-rank subspace rank r for 2D edits (default: 4)\n");
    printf("  --ret-rank <int>      Retention-orthogonal protected basis rank k (default: 8)\n");
    printf("  --sigma <float>       Initial trust-region radius (default: 0.03)\n");
    printf("  --batch <int>         Eval batch size B (default: 4)\n");
    printf("  --seq-len <int>       Eval sequence length T (default: 68)\n");
    printf("  --seed <int>          Random seed (default: 42)\n\n");
    printf("Output:\n");
    printf("  --report <path.json>  Save full round-by-round telemetry JSON\n");
    printf("  --save <out.dicernn>  Export Self-WSP+ improved weights to native .dicernn\n");
    printf("  --export-int8         Quantize saved .dicernn to Per-Channel Symmetric INT8\n");
}

void copy_weights(const TrainablePureRNN& src, TrainablePureRNN& dst) {
    const auto& sp = src.params();
    auto& dp = dst.params();
    for (size_t i = 0; i < sp.size() && i < dp.size(); ++i) {
        dp[i]->data = sp[i]->data;
    }
}

void print_summary_table(
    const WspRunSummary& van,
    const WspRunSummary& rnd,
    const WspRunSummary& fix
) {
    printf("\n==========================================================================================\n");
    printf(" SELF-WSP SHOWDOWN SUMMARY (100%% Forward-Only Weight-Space Programming, 0 Backprop!)\n");
    printf("==========================================================================================\n");
    printf("%-20s | %6s | %9s | %9s | %10s | %10s | %9s | %7s\n",
           "Method", "Acc/Rd", "Val Loss", "Test Loss", "Test Acc", "Late Gain", "Ret Drift", "L0 %");
    printf("------------------------------------------------------------------------------------------\n");
    auto row = [&](const char* label, const WspRunSummary& s) {
        float ret_drift = s.final_ret_loss - s.init_ret_loss;
        printf("%-20s | %2d/%-3d | %4.3f->%4.3f | %4.3f->%4.3f | %4.1f->%4.1f%% | %+9.4f | %+9.4f | %5.1f%%\n",
               label,
               s.total_accepts, s.rounds_completed,
               s.init_val_loss, s.final_val_loss,
               s.init_test_loss, s.final_test_loss,
               s.init_test_acc * 100.0f, s.final_test_acc * 100.0f,
               s.late_test_gain,
               ret_drift,
               s.layer0_share * 100.0f);
    };
    row("Vanilla Self-WSP", van);
    row("Random-WSP",       rnd);
    row("Self-WSP+ (Fixed)", fix);
    printf("==========================================================================================\n");
    printf("Note: 'Late Gain' = unseen Test loss drop in rounds (R/3+1 .. R); positive = keeps climbing!\n");
    printf("      'Ret Drift' = Retention anchor loss delta (closer to 0.000 = zero catastrophic forgetting).\n\n");
}

} // namespace

int main(int argc, char** argv) {
    TrainConfig mcfg;
    mcfg.cell_kind  = DICERNN_CELL_GENDELTA_VFIRST;
    mcfg.vocab_size = 128;
    mcfg.d_model    = 96;
    mcfg.n_layers   = 4;
    mcfg.n_heads    = 4;
    mcfg.d_ff       = 192;
    mcfg.gamma_rank = 16;
    mcfg.eos_id     = 0;

    WspConfig wcfg;
    wcfg.rounds           = 30;
    wcfg.probes_per_round = 4;
    wcfg.subspace_rank    = 4;
    wcfg.retention_rank   = 8;
    wcfg.init_sigma       = 0.03f;
    wcfg.seed             = 42;

    bool do_compare    = true;
    bool do_catalog    = false;
    bool export_int8   = false;
    int prewarm_steps  = 12;
    int prewarm_task   = 4;
    int eval_B         = 4;
    int eval_T         = 68;
    std::string model_path;
    std::string report_path;
    std::string save_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", f); exit(1); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--compare")      do_compare = true;
        else if (a == "--catalog")      do_catalog = true;
        else if (a == "--mode") {
            do_compare = false;
            std::string m = need("--mode");
            if (m == "vanilla") wcfg.mode = WSP_VANILLA;
            else if (m == "random") wcfg.mode = WSP_RANDOM;
            else wcfg.mode = WSP_FIXED_PLUS;
        }
        else if (a == "--model")         model_path    = need("--model");
        else if (a == "--d-model")       mcfg.d_model  = atoi(need("--d-model"));
        else if (a == "--n-layers")      mcfg.n_layers = atoi(need("--n-layers"));
        else if (a == "--n-heads")       mcfg.n_heads  = atoi(need("--n-heads"));
        else if (a == "--d-ff")          mcfg.d_ff     = atoi(need("--d-ff"));
        else if (a == "--vocab")         mcfg.vocab_size = atoi(need("--vocab"));
        else if (a == "--prewarm-steps") prewarm_steps = atoi(need("--prewarm-steps"));
        else if (a == "--prewarm-task")  prewarm_task  = atoi(need("--prewarm-task"));
        else if (a == "--rounds")        wcfg.rounds   = atoi(need("--rounds"));
        else if (a == "--probes")        wcfg.probes_per_round = atoi(need("--probes"));
        else if (a == "--rank")          wcfg.subspace_rank    = atoi(need("--rank"));
        else if (a == "--ret-rank")      wcfg.retention_rank   = atoi(need("--ret-rank"));
        else if (a == "--sigma")         wcfg.init_sigma       = (float)atof(need("--sigma"));
        else if (a == "--batch")         eval_B        = atoi(need("--batch"));
        else if (a == "--seq-len")       eval_T        = atoi(need("--seq-len"));
        else if (a == "--seed")          { wcfg.seed = (uint32_t)strtoul(need("--seed"), nullptr, 10); mcfg.seed = wcfg.seed; }
        else if (a == "--report")        report_path   = need("--report");
        else if (a == "--save")          save_path     = need("--save");
        else if (a == "--export-int8")   export_int8   = true;
        else { fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
    }

    if (!model_path.empty()) {
        /* Read architecture header directly from .dicernn */
        std::ifstream f(model_path, std::ios::binary);
        DiceRnnHeader hdr{};
        if (!f || !f.read((char*)&hdr, sizeof(hdr)) || memcmp(hdr.magic, DICERNN_MAGIC, 8) != 0) {
            fprintf(stderr, "[dicernn-wsp] Invalid .dicernn file: %s\n", model_path.c_str());
            return 1;
        }
        mcfg.vocab_size   = (int)hdr.vocab_size;
        mcfg.d_model      = (int)hdr.d_model;
        mcfg.n_layers     = (int)hdr.n_layers;
        mcfg.n_heads      = (int)hdr.n_heads;
        mcfg.d_ff         = (int)hdr.d_ff;
        mcfg.conv_kernel  = (int)hdr.conv_kernel;
        mcfg.cell_kind    = hdr.cell_kind;
        mcfg.tie_weights  = (hdr.flags & DICERNN_FLAG_TIE_WEIGHTS) != 0;
        mcfg.qkv_bias     = (hdr.flags & DICERNN_FLAG_QKV_BIAS) != 0;
        mcfg.rms_norm_eps = hdr.rms_norm_eps;
        mcfg.eos_id       = hdr.eos_id;
        prewarm_steps     = 0;
        prewarm_task      = 0;
    }

    TrainablePureRNN base_model(mcfg);
    if (!model_path.empty()) {
        if (!base_model.load_from_dicernn(model_path)) {
            fprintf(stderr, "[dicernn-wsp] Failed to load weights from %s\n", model_path.c_str());
            return 1;
        }
        printf("[dicernn-wsp] Loaded base .dicernn checkpoint: %s (%.2fM params)\n",
               model_path.c_str(), (double)base_model.total_params() / 1e6);
    }

    if (do_catalog) {
        auto cat = compute_tensor_catalog(base_model);
        printf("%s\n", format_tensor_catalog_json(cat, (int)cat.size()).c_str());
        return 0;
    }

    WspDatasetSplits splits = build_wsp_benchmark_splits(
        mcfg.vocab_size, eval_B, eval_T, mcfg.eos_id, 4, wcfg.seed + 500u
    );

    /* Optional base pre-warm (simulates a pretrained LLM with strong retention & weak base task acc before 0-backprop WSP!) */
    if (prewarm_steps > 0 || prewarm_task > 0) {
        printf("[dicernn-wsp] Pre-warming base Pure-RNN (%dL d=%d H=%d, %.2fM params): %d ret + %d light task steps...\n",
               mcfg.n_layers, mcfg.d_model, mcfg.n_heads, (double)base_model.total_params() / 1e6,
               prewarm_steps, prewarm_task);
        const auto& rb = splits.retention_batch;
        const auto& pb = splits.practice_batches[0];
        for (int st = 0; st < prewarm_steps; ++st) {
            base_model.zero_grad();
            base_model.forward_backward_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, 1.0f);
            base_model.clip_grad_norm(1.0f);
            base_model.optimizer_step_cpu(6e-3f);
        }
        for (int st = 0; st < prewarm_task; ++st) {
            base_model.zero_grad();
            base_model.forward_backward_cpu(pb.x_ids.data(), pb.y_ids.data(), pb.B, pb.T, 0.5f);
            base_model.forward_backward_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, 0.5f);
            base_model.clip_grad_norm(1.0f);
            base_model.optimizer_step_cpu(4e-3f);
        }
        auto r_chk = base_model.forward_eval_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T);
        const auto& tb = splits.test_batch;
        auto t_chk = base_model.forward_eval_cpu(tb.x_ids.data(), tb.y_ids.data(), tb.B, tb.T,
                                                 tb.score_mask.empty() ? nullptr : tb.score_mask.data());
        printf("[dicernn-wsp] Base checkpoint ready | ret=%.4f(%.1f%%) | base test=%.4f(%.1f%%) | starting 0-backprop Self-WSP!\n\n",
               r_chk.loss, r_chk.accuracy * 100.0f, t_chk.loss, t_chk.accuracy * 100.0f);
    }

    if (do_compare) {
        TrainablePureRNN m_van(mcfg), m_rnd(mcfg), m_fix(mcfg);
        copy_weights(base_model, m_van);
        copy_weights(base_model, m_rnd);
        copy_weights(base_model, m_fix);

        WspConfig c_van = wcfg; c_van.mode = WSP_VANILLA;
        WspConfig c_rnd = wcfg; c_rnd.mode = WSP_RANDOM;
        WspConfig c_fix = wcfg; c_fix.mode = WSP_FIXED_PLUS;

        SelfWspEngine eng_van(m_van, c_van);
        SelfWspEngine eng_rnd(m_rnd, c_rnd);
        SelfWspEngine eng_fix(m_fix, c_fix);

        WspRunSummary s_van = eng_van.run(splits);
        printf("\n");
        WspRunSummary s_rnd = eng_rnd.run(splits);
        printf("\n");
        WspRunSummary s_fix = eng_fix.run(splits);

        print_summary_table(s_van, s_rnd, s_fix);

        if (!report_path.empty()) {
            if (SelfWspEngine::save_comparison_json(report_path, s_van, s_rnd, s_fix)) {
                printf("[dicernn-wsp] Saved comparison telemetry -> %s\n", report_path.c_str());
            }
        }
        if (!save_path.empty()) {
            if (m_fix.save_dicernn(save_path, export_int8, model_path)) {
                printf("[dicernn-wsp] Saved Self-WSP+ checkpoint -> %s\n", save_path.c_str());
            }
        }
    } else {
        SelfWspEngine eng(base_model, wcfg);
        WspRunSummary s = eng.run(splits);
        printf("\n[dicernn-wsp] Done (%s): val %.4f->%.4f | test %.4f->%.4f (acc %.1f%%->%.1f%%) | ret %.4f->%.4f\n",
               SelfWspEngine::mode_name(s.mode),
               s.init_val_loss, s.final_val_loss,
               s.init_test_loss, s.final_test_loss,
               s.init_test_acc * 100.0f, s.final_test_acc * 100.0f,
               s.init_ret_loss, s.final_ret_loss);
        if (!save_path.empty()) {
            if (base_model.save_dicernn(save_path, export_int8, model_path)) {
                printf("[dicernn-wsp] Saved Self-WSP checkpoint -> %s\n", save_path.c_str());
            }
        }
    }
    return 0;
}
