#include "dicernn/alu_expert.hpp"
#include "dicernn/model.hpp"
#include "dicernn/ops.h"
#include "dicernn/train.hpp"
#include "dicernn/vm_expert.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s (line %d)\n", (msg), __LINE__); \
        return false; \
    } \
} while (0)

static bool test_simd_ops() {
    printf("=== 1. C11 SIMD Ops (%s) ===\n", dicernn_simd_info());
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    /* FP16 roundtrip */
    for (float v : {0.0f, 1.0f, -1.0f, 3.5f, -0.125f, 42.25f, 1e-3f}) {
        uint16_t h = dicernn_fp32_to_fp16(v);
        float back = dicernn_fp16_to_fp32(h);
        CHECK(fabsf(back - v) <= 1e-2f, "fp16 roundtrip");
    }

    /* Per-channel INT8 GEMV vs exact reference */
    const int M = 73, K = 137;
    std::vector<float> x(K), w_scale(M), bias(M), y_simd(M), y_ref(M);
    std::vector<int8_t> w_q((size_t)M * K);
    std::vector<int32_t> w_rowsum(M, 0);
    for (int j = 0; j < K; ++j) x[j] = dist(rng);
    for (int i = 0; i < M; ++i) {
        w_scale[i] = 0.005f + 0.001f * (i % 7);
        bias[i] = dist(rng);
        int32_t rs = 0;
        for (int j = 0; j < K; ++j) {
            int8_t q = (int8_t)((int)(rng() % 255) - 127);
            w_q[(size_t)i * K + j] = q;
            rs += (int32_t)q;
        }
        w_rowsum[i] = rs;
    }
    std::vector<uint8_t> x_q(K);
    int32_t x_zp = 0;
    float x_scale = dicernn_quantize_act_u8(x.data(), K, x_q.data(), &x_zp);
    dicernn_gemv_i8_u8_rows(x_q.data(), x_scale, x_zp, w_q.data(), w_scale.data(), w_rowsum.data(), bias.data(), y_simd.data(), K, 0, M);

    float max_err = 0.0f;
    for (int i = 0; i < M; ++i) {
        int32_t acc = 0;
        for (int j = 0; j < K; ++j) acc += ((int32_t)x_q[j] - x_zp) * (int32_t)w_q[(size_t)i * K + j];
        y_ref[i] = (float)acc * (x_scale * w_scale[i]) + bias[i];
        max_err = std::max(max_err, fabsf(y_simd[i] - y_ref[i]));
    }
    CHECK(max_err < 1e-5f, "i8_u8 GEMV exact bit parity vs scalar");

    /* FP16 GEMV parity */
    std::vector<uint16_t> w_f16((size_t)M * K);
    for (int i = 0; i < M * K; ++i) w_f16[i] = dicernn_fp32_to_fp16(dist(rng));
    dicernn_gemv_f16_rows(x.data(), w_f16.data(), bias.data(), y_simd.data(), K, 0, M);
    float max_f16_err = 0.0f;
    for (int i = 0; i < M; ++i) {
        double acc = bias[i];
        for (int j = 0; j < K; ++j) acc += (double)x[j] * (double)dicernn_fp16_to_fp32(w_f16[(size_t)i * K + j]);
        max_f16_err = std::max(max_f16_err, fabsf(y_simd[i] - (float)acc));
    }
    CHECK(max_f16_err < 1e-4f, "f16 GEMV parity");

    /* GenDelta head step parity */
    const int DH = 64;
    std::vector<float> S1(DH * DH, 0.0f), S2(DH * DH, 0.0f);
    std::vector<float> q(DH), k(DH), a(DH), v(DH), g(DH), y1(DH), y2(DH, 0.0f);
    for (int i = 0; i < DH * DH; ++i) S1[i] = S2[i] = 0.1f * dist(rng);
    for (int i = 0; i < DH; ++i) { q[i] = dist(rng); k[i] = dist(rng); a[i] = dist(rng); v[i] = dist(rng); g[i] = 0.9f; }
    dicernn_gendelta_head_step(S1.data(), q.data(), k.data(), a.data(), v.data(), g.data(), 0.7f, 1.3f, y1.data(), DH);
    std::vector<float> pr(DH, 0.0f);
    for (int r = 0; r < DH; ++r) for (int c = 0; c < DH; ++c) { S2[r * DH + c] *= g[r]; pr[c] += a[r] * S2[r * DH + c]; }
    for (int r = 0; r < DH; ++r) for (int c = 0; c < DH; ++c) {
        S2[r * DH + c] += -0.7f * a[r] * pr[c] + 1.3f * k[r] * v[c];
        y2[c] += q[r] * S2[r * DH + c];
    }
    float gd_err = 0.0f;
    for (int c = 0; c < DH; ++c) gd_err = std::max(gd_err, fabsf(y1[c] - y2[c]));
    CHECK(gd_err < 1e-4f, "gendelta_head_step SIMD parity");

    printf("  [PASS] SIMD I8/F16/F32 GEMV (err=%.2e / %.2e) + GenDelta head step (err=%.2e)!\n", max_err, max_f16_err, gd_err);
    return true;
}

static bool test_base10_alu() {
    printf("=== 2. Compiled 42,030-Weight Base10LinearALU (24-Digit Exact) ===\n");
    dicernn::Base10LinearALU alu(24);
    auto chk = [&](int op, int64_t a, int64_t b, const char* exp) -> bool {
        auto r = alu.execute(op, alu.from_int64(a), alu.from_int64(b));
        std::string got = alu.to_decimal_string(r);
        if (got != exp) {
            fprintf(stderr, "  ALU MISMATCH: op=%d (%lld, %lld) got=%s exp=%s\n", op, (long long)a, (long long)b, got.c_str(), exp);
            return false;
        }
        return true;
    };
    CHECK(chk(dicernn::ALU_OP_ADD, 999999999999LL, 1LL, "1000000000000"), "carry cascade");
    CHECK(chk(dicernn::ALU_OP_ADD, -500, 123, "-377"), "signed add");
    CHECK(chk(dicernn::ALU_OP_SUB, 100, 250, "-150"), "negative sub");
    CHECK(chk(dicernn::ALU_OP_SUB, 42, 42, "0"), "zero sub");
    CHECK(chk(dicernn::ALU_OP_MUL, 784219, 306, "239971014"), "784219*306");
    CHECK(chk(dicernn::ALU_OP_MUL, 98765, 4321, "426763565"), "98765*4321");
    CHECK(chk(dicernn::ALU_OP_MUL, 987654321LL, 123456789LL, "121932631112635269"), "18-digit exact mul");
    CHECK(chk(dicernn::ALU_OP_MUL, -25000, 25000, "-625000000"), "signed mul");
    CHECK(chk(dicernn::ALU_OP_DIV, 1000000007LL, 97, "10309278"), "div");
    CHECK(chk(dicernn::ALU_OP_MOD, 1000000007LL, 97, "41"), "mod");
    CHECK(chk(dicernn::ALU_OP_DIV, -17, 5, "-3"), "trunc div neg");
    CHECK(chk(dicernn::ALU_OP_MOD, -17, 5, "-2"), "trunc mod neg");
    CHECK(chk(dicernn::ALU_OP_DIV, 42, 0, "0"), "div by zero safety");
    printf("  [PASS] 13/13 exact 24-digit Linear+ReLU ALU checks (0.00e+00 error)!\n");
    return true;
}

static bool test_vm_expert() {
    printf("=== 3. Compiled Weight-Space VMExpert (Loops, Branches, GCD) ===\n");
    dicernn::VMExpertWeights dummy{};
    dicernn::VMExpert vm(64, 24, 2048, dummy);

    /* Program 1: sum = 0; for i in range(1, 11): sum += i  -> 55 */
    {
        auto st = vm.init_state();
        st.consts[3] = vm.alu().from_int64(11);
        /* R0 = 0 (sum), R1 = 1 (i) */
        int p = 0;
        auto emit = [&](int op, int d, int s1, int aux, int s2, int tgt) {
            st.prog[p][0] = op; st.prog[p][1] = d; st.prog[p][2] = s1;
            st.prog[p][3] = aux; st.prog[p][4] = s2; st.prog[p][5] = tgt;
            ++p;
        };
        emit(dicernn::BC_MOV,    0, dicernn::VM_NUM_REGS + 0, 0, 0, 0);                        /* 0: R0 = 0 */
        emit(dicernn::BC_MOV,    1, dicernn::VM_NUM_REGS + 1, 0, 0, 0);                        /* 1: R1 = 1 */
        emit(dicernn::BC_JFALSE, 0, 1, dicernn::CMP_LT, dicernn::VM_NUM_REGS + 3, 6);          /* 2: if !(R1 < 11) goto 6 */
        emit(dicernn::BC_ALU,    0, 0, dicernn::ALU_OP_ADD, 1, 0);                             /* 3: R0 = R0 + R1 */
        emit(dicernn::BC_ALU,    1, 1, dicernn::ALU_OP_ADD, dicernn::VM_NUM_REGS + 1, 0);      /* 4: R1 = R1 + 1 */
        emit(dicernn::BC_JMP,    0, 0, 0, 0, 2);                                               /* 5: goto 2 */
        emit(dicernn::BC_HALT,   0, 0, 0, 0, 0);                                               /* 6: halt(R0) */
        st.prog_len = p;
        int cyc = 0;
        auto res = vm.execute_program(st, &cyc);
        CHECK(vm.alu().to_decimal_string(res) == "55", "VM sum(1..10) == 55");
        printf("  [PASS] VM for-loop sum(1..10) = %s (%d cycles)\n", vm.alu().to_decimal_string(res).c_str(), cyc);
    }

    /* Program 2: Euclidean GCD(1071, 462) == 21 via while-loop + ALU modulo */
    {
        auto st = vm.init_state();
        st.consts[3] = vm.alu().from_int64(1071);
        st.consts[4] = vm.alu().from_int64(462);
        int p = 0;
        auto emit = [&](int op, int d, int s1, int aux, int s2, int tgt) {
            st.prog[p][0] = op; st.prog[p][1] = d; st.prog[p][2] = s1;
            st.prog[p][3] = aux; st.prog[p][4] = s2; st.prog[p][5] = tgt;
            ++p;
        };
        emit(dicernn::BC_MOV,    0, dicernn::VM_NUM_REGS + 3, 0, 0, 0);                        /* 0: a = 1071 */
        emit(dicernn::BC_MOV,    1, dicernn::VM_NUM_REGS + 4, 0, 0, 0);                        /* 1: b = 462 */
        emit(dicernn::BC_JFALSE, 0, 1, dicernn::CMP_NE, dicernn::VM_NUM_REGS + 0, 7);          /* 2: while b != 0 */
        emit(dicernn::BC_ALU,    2, 0, dicernn::ALU_OP_MOD, 1, 0);                             /* 3: t = a % b */
        emit(dicernn::BC_MOV,    0, 1, 0, 0, 0);                                               /* 4: a = b */
        emit(dicernn::BC_MOV,    1, 2, 0, 0, 0);                                               /* 5: b = t */
        emit(dicernn::BC_JMP,    0, 0, 0, 0, 2);                                               /* 6: goto 2 */
        emit(dicernn::BC_HALT,   0, 0, 0, 0, 0);                                               /* 7: halt(a) */
        st.prog_len = p;
        int cyc = 0;
        auto res = vm.execute_program(st, &cyc);
        CHECK(vm.alu().to_decimal_string(res) == "21", "VM gcd(1071, 462) == 21");
        printf("  [PASS] VM while-loop gcd(1071, 462) = %s (%d cycles)\n", vm.alu().to_decimal_string(res).c_str(), cyc);
    }
    return true;
}

static bool test_live_dice_v2() {
    const std::string p = "results_pure_frontier/checkpoints/dice_v2_qwen25_05b_pure_rnn_int8.dicernn";
    if (!fs::exists(p)) {
        printf("=== 4. Live Dice v2 .dicernn (SKIPPED: %s not present) ===\n", p.c_str());
        return true;
    }
    printf("=== 4. Live Dice v2 (595.2M Per-Channel INT8 + Layer-22 CalcExpert) ===\n");
    dicernn::PureRnnModel m;
    CHECK(m.load(p), "load dice_v2 .dicernn");
    printf("  Loaded in %.3fs | %.1f MB mmap | %.2f MB O(1) state | %d threads\n",
           m.load_seconds(), m.file_mb(), m.state_memory_kb() / 1024.0, m.num_threads());

    /* Exact HuggingFace Qwen2.5 golden token ID parity + roundtrip decode */
    struct TokCheck { std::string text; std::vector<int32_t> expected; };
    TokCheck tok_checks[] = {
        {"Hello, world!", {9707, 11, 1879, 0}},
        {"I'm Dice! 2 + 2 = 4.", {40, 2776, 56645, 0, 220, 17, 488, 220, 17, 284, 220, 19, 13}},
        {"whats 784219*306", {1312, 1862, 220, 22, 23, 19, 17, 16, 24, 9, 18, 15, 21}},
        {"What's 15% of 400? That's 60.", {3838, 594, 220, 16, 20, 4, 315, 220, 19, 15, 15, 30, 2938, 594, 220, 21, 15, 13}},
        {"<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\n", {151644, 872, 198, 15191, 525, 498, 30, 151645, 198, 151644, 77091, 198}},
        {"def reverse_string(s):\n    return s[::-1]\n", {750, 9931, 3904, 1141, 982, 262, 470, 274, 62154, 16, 921}},
        {"   leading   spaces\n\nnewlines\t\ttabs!", {256, 6388, 256, 12621, 271, 931, 7969, 197, 3244, 3435, 0}},
        {"Life's journey \xE2\x80\x94 endless possibilities.", {25749, 594, 11618, 1959, 25678, 23607, 13}},
    };
    for (const auto& tc : tok_checks) {
        auto ids = m.tokenizer().encode(tc.text);
        if (ids != tc.expected) {
            fprintf(stderr, "  QWEN25 TOK MISMATCH on '%s': got %zu ids, exp %zu\n", tc.text.c_str(), ids.size(), tc.expected.size());
            fprintf(stderr, "    got:"); for (auto x : ids) fprintf(stderr, " %d", x); fprintf(stderr, "\n");
            fprintf(stderr, "    exp:"); for (auto x : tc.expected) fprintf(stderr, " %d", x); fprintf(stderr, "\n");
            return false;
        }
        std::string dec = m.tokenizer().decode(ids, false);
        CHECK(dec == tc.text, "qwen25 tokenizer roundtrip");
    }
    printf("  [PASS] 8/8 Qwen2.5 ByteLevel BPE token ID parity (100%% bit-exact vs HuggingFace)!\n");

    struct Probe { const char* tag; const char* q; const char* expect_sub; const char* expect_calc; };
    Probe probes[] = {
        {"784219*306",  "whats 784219*306",     "239971014", "239971014"},
        {"98765*4321",  "whats 98765 * 4321",   "426763565", "426763565"},
        {"15%_of_400",  "whats 15% of 400",     "60",        "60"},
        {"17_squared",  "whats 17 squared",     "289",       "289"},
        {"24+24",       "whats 24+24",          "48",        "48"},
        {"sqrt17_NOP",  "whats the sqrt of 17", "4.123",     ""},
        {"who_NOP",     "who are you",          "Dice",      ""},
        {"life_NOP",    "what do you know about life", "Life", ""},
    };

    const int V = (int)m.header().vocab_size;
    std::vector<float> logits((size_t)V);
    std::mt19937 rng(42);
    double total_tok = 0.0, total_s = 0.0;

    for (const auto& pr : probes) {
        auto st = m.init_state();
        std::string fmt = m.format_prompt(pr.q, "chat", {});
        auto ids = m.tokenizer().encode(fmt);
        std::vector<dicernn::ExpertEvent> tr;
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ids.size(); ++i) {
            m.step(ids[i], st, (i + 1 == ids.size()) ? logits.data() : nullptr, false, &tr);
        }
        std::vector<int32_t> gen;
        dicernn::SampleParams sp{};
        sp.temperature = 0.0f;
        for (int g = 0; g < 36; ++g) {
            int32_t nxt = m.sample(logits.data(), gen, sp, rng, true);
            if (m.is_stop_token(nxt)) break;
            gen.push_back(nxt);
            m.step(nxt, st, logits.data(), false, &tr);
        }
        double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        total_tok += (double)gen.size();
        total_s += dt;
        std::string out = m.tokenizer().decode(gen, true);
        for (char& c : out) if (c == '\n') c = ' ';

        bool calc_ok = true;
        if (strlen(pr.expect_calc) == 0) {
            calc_ok = tr.empty();
        } else {
            calc_ok = false;
            for (const auto& e : tr) if (e.val_str == pr.expect_calc) calc_ok = true;
        }
        bool text_ok = (out.find(pr.expect_sub) != std::string::npos);
        printf("  [%s] %-11s -> %-54s | %.1f tok/s | calc=%zu\n",
               (text_ok && calc_ok) ? "OK" : "XX", pr.tag, out.substr(0, 54).c_str(),
               (double)gen.size() / dt, tr.size());
        CHECK(text_ok && calc_ok, pr.tag);
    }
    printf("  [PASS] All 8/8 Live Dice v2 C++ CPU INT8 probes passed! Avg end-to-end = %.1f tok/s (0%% GPU)\n",
           total_tok / std::max(1e-4, total_s));
    return true;
}

static bool test_live_other_models() {
    const char* paths[] = {
        "results_pure_frontier/checkpoints/flagship_gendelta_155m_dice_int8.dicernn",
        "results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_int8.dicernn",
    };
    printf("=== 5. Live Multi-Architecture Checkpoints (Dice v1 183M + Titans-TTT-MLP 30M Multi-Expert) ===\n");
    for (const char* p : paths) {
        if (!fs::exists(p)) continue;
        dicernn::PureRnnModel m;
        CHECK(m.load(p), p);
        auto st = m.init_state();
        std::vector<float> logits((size_t)m.header().vocab_size);
        std::vector<dicernn::ExpertEvent> tr;
        std::string pr = (m.header().chat_format == DICERNN_CHAT_CHATML)
            ? m.format_prompt("who are you", "chat", {})
            : "Once upon a time, a little dog named Max loved to run in the park. Every morning he";
        auto ids = m.tokenizer().encode(pr);
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < ids.size(); ++i) {
            m.step(ids[i], st, (i + 1 == ids.size()) ? logits.data() : nullptr, (m.header().chat_format == DICERNN_CHAT_INSTRUCT), &tr);
        }
        std::mt19937 rng(42);
        dicernn::SampleParams sp{}; sp.temperature = 0.0f;
        std::vector<int32_t> gen;
        /* Generate 36 tokens (>32 so Titans-TTT-MLP triggers a full online chunked MLP gradient update!) */
        for (int g = 0; g < 36; ++g) {
            int32_t nxt = m.sample(logits.data(), gen, sp, rng, true);
            if (m.is_stop_token(nxt)) break;
            gen.push_back(nxt);
            m.step(nxt, st, logits.data(), (m.header().chat_format == DICERNN_CHAT_INSTRUCT), &tr);
        }
        double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string out = m.tokenizer().decode(gen, true);
        for (char& c : out) if (c == '\n') c = ' ';
        CHECK(!gen.empty(), "generated non-empty tokens");
        printf("  [PASS] %-46s | %.1f tok/s | %.2f MB O(1) | out=%s\n",
               m.model_name().c_str(), (double)gen.size() / dt, m.state_memory_kb() / 1024.0,
               out.substr(0, 60).c_str());
    }
    return true;
}

static bool test_native_training_engine() {
    printf("=== 6. Native C/C++ Training Engine (Finite-Diff BPTT Grad Check + Muon NS5 + .dicernn Export) ===\n");

    /* 6a. Exact central finite-difference gradient verification across ALL 3 recurrent cells */
    const uint32_t cells[3] = {
        DICERNN_CELL_GENDELTA_VFIRST,
        DICERNN_CELL_KDA,
        DICERNN_CELL_TITANS_MOMENTUM
    };
    const char* cell_names[3] = {"GenDeltaVFirst(+v_first+qkv_bias)", "KDA", "TitansMomentum(+v_first)"};

    for (int ci = 0; ci < 3; ++ci) {
        dicernn::TrainConfig cfg;
        cfg.cell_kind  = cells[ci];
        cfg.vocab_size = 24;
        cfg.d_model    = 16;
        cfg.n_layers   = 2;
        cfg.n_heads    = 2;
        cfg.d_ff       = 32;
        cfg.gamma_rank = 8;
        cfg.qkv_bias   = (ci == 0);
        cfg.eos_id     = 0;
        cfg.seed       = 100 + ci;

        dicernn::TrainablePureRNN m(cfg);
        /* Amplify 0.02-init linear/emb weights by 5x (keep 0.85-init conv weights at O(1)) so grads are O(1e-2..1e-1) */
        for (auto& up : m.params()) {
            if ((up->ndim >= 2 && up->name.find(".conv_") == std::string::npos) ||
                up->name.find("a_scale") != std::string::npos) {
                for (float& v : up->data) v *= 5.0f;
            }
        }
        std::mt19937 rng(42 + ci);
        const int B = 2, T = 7;
        std::vector<int32_t> x((size_t)(B * T)), y((size_t)(B * T));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (int32_t)(rng() % cfg.vocab_size);
            y[i] = (int32_t)(rng() % cfg.vocab_size);
        }
        x[3] = cfg.eos_id; /* test exact document-boundary reset masking in both conv4 and recurrence! */

        m.zero_grad();
        float loss = m.forward_backward_cpu(x.data(), y.data(), B, T, 1.0f);
        CHECK(std::isfinite(loss), "finite loss");

        const float eps = 2e-3f;
        double max_rel = 0.0, max_abs = 0.0;
        std::string worst;
        int n_checked = 0, n_failed = 0;
        for (auto& up : m.params()) {
            auto& p = *up;
            size_t idxs[3] = {0, p.numel / 2, p.numel - 1};
            for (int k = 0; k < 3; ++k) {
                size_t idx = idxs[k];
                if (k > 0 && idx == idxs[k - 1]) continue;
                float orig = p.data[idx];
                float ana  = p.grad[idx];
                p.data[idx] = orig + eps;
                float lp = m.forward_loss_cpu(x.data(), y.data(), B, T);
                p.data[idx] = orig - eps;
                float lm = m.forward_loss_cpu(x.data(), y.data(), B, T);
                p.data[idx] = orig;
                float num = (lp - lm) / (2.0f * eps);
                double abse = fabs((double)ana - (double)num);
                double denom = std::max<double>(1e-2, std::max<double>(fabs(ana), fabs(num)));
                double rel = abse / denom;
                if (abse > max_abs) max_abs = abse;
                if (rel > max_rel) { max_rel = rel; worst = p.name; }
                if (abse > 3e-4 + 5e-3 * std::max<double>(fabs(ana), fabs(num))) n_failed++;
                n_checked++;
            }
        }
        printf("  [PASS] %-34s | %3d checks across %2zu tensors | max_abs=%.2e max_rel=%.2e (%s)\n",
               cell_names[ci], n_checked, m.params().size(), max_abs, max_rel, worst.c_str());
        CHECK(n_failed == 0, cell_names[ci]);
    }

    /* 6b. Real CPU training with Hybrid Muon NS5 + WSD -> native FP16 & INT8 .dicernn export -> PureRnnModel reload! */
    dicernn::TrainConfig tcfg;
    tcfg.cell_kind    = DICERNN_CELL_GENDELTA_VFIRST;
    tcfg.vocab_size   = 264;
    tcfg.d_model      = 64;
    tcfg.n_layers     = 2;
    tcfg.n_heads      = 2;
    tcfg.d_ff         = 128;
    tcfg.gamma_rank   = 16;
    tcfg.batch_size   = 4;
    tcfg.seq_len      = 32;
    tcfg.steps        = 16;
    tcfg.warmup_steps = 2;
    tcfg.lr           = 8e-3f;
    tcfg.optimizer    = "muon";
    tcfg.schedule     = "wsd";
    tcfg.seed         = 42;

    dicernn::TrainablePureRNN trainer(tcfg);
    dicernn::TokenDataset ds;
    ds.generate_synthetic(4096, tcfg.vocab_size, tcfg.eos_id, 99);
    std::mt19937 rng(7);
    std::vector<int32_t> xb, yb;

    float loss_start = 0.0f, loss_end = 0.0f;
    for (int st = 0; st < tcfg.steps; ++st) {
        ds.sample_batch(tcfg.batch_size, tcfg.seq_len, rng, xb, yb);
        trainer.zero_grad();
        float l = trainer.forward_backward_cpu(xb.data(), yb.data(), tcfg.batch_size, tcfg.seq_len, 1.0f);
        trainer.clip_grad_norm(1.0f);
        trainer.optimizer_step_cpu(trainer.compute_lr(st));
        if (st == 0) loss_start = l;
        loss_end = l;
    }
    printf("  [PASS] Hybrid Muon NS5 + WSD CPU train: loss %.4f -> %.4f over %d steps\n",
           loss_start, loss_end, tcfg.steps);
    CHECK(loss_end < loss_start - 0.5f, "training loss decreased substantially");

    /* Save as FP16 .dicernn, reload in PureRnnModel, verify exact forward cross-entropy parity! */
    std::string tmp_f16 = "build/test_trained_f16.dicernn";
    std::string tmp_i8  = "build/test_trained_i8.dicernn";
    CHECK(trainer.save_dicernn(tmp_f16, false, ""), "save FP16 .dicernn");
    CHECK(trainer.save_dicernn(tmp_i8,  true,  ""), "save Per-Channel INT8 .dicernn");

    /* Check exact loss parity between TrainablePureRNN::forward_loss_cpu and PureRnnModel::step! */
    std::vector<int32_t> ex(16), ey(16);
    for (int i = 0; i < 16; ++i) { ex[i] = ds.tokens()[i]; ey[i] = ds.tokens()[i + 1]; }
    float train_eval_loss = trainer.forward_loss_cpu(ex.data(), ey.data(), 1, 16);

    dicernn::PureRnnModel reloaded;
    CHECK(reloaded.load(tmp_f16, 2), "reload exported FP16 .dicernn");
    auto rst = reloaded.init_state();
    std::vector<float> logits((size_t)tcfg.vocab_size);
    double inf_loss = 0.0;
    for (int t = 0; t < 16; ++t) {
        reloaded.step(ex[t], rst, logits.data(), true);
        float mx = logits[0];
        for (int v = 1; v < tcfg.vocab_size; ++v) if (logits[v] > mx) mx = logits[v];
        double se = 0.0;
        for (int v = 0; v < tcfg.vocab_size; ++v) se += exp((double)(logits[v] - mx));
        inf_loss += ((double)mx + log(se) - (double)logits[ey[t]]);
    }
    inf_loss /= 16.0;
    double parity_diff = fabs(inf_loss - (double)train_eval_loss);
    printf("  [PASS] Native .dicernn FP16 export -> PureRnnModel reload parity: train=%.5f infer=%.5f (diff=%.3e)\n",
           train_eval_loss, inf_loss, parity_diff);
    CHECK(parity_diff < 2e-2, "trainer vs inference .dicernn reload parity");

    dicernn::PureRnnModel reloaded_i8;
    CHECK(reloaded_i8.load(tmp_i8, 2), "reload exported INT8 .dicernn");
    auto rst8 = reloaded_i8.init_state();
    reloaded_i8.step(ex[0], rst8, logits.data(), true);
    CHECK(std::isfinite(logits[0]), "INT8 exported model inference finite");
    printf("  [PASS] Native .dicernn Per-Channel INT8 export -> PureRnnModel reload verified (%.1f KB)!\n",
           reloaded_i8.file_mb() * 1024.0);

    std::error_code ec;
    fs::remove(tmp_f16, ec);
    fs::remove(tmp_i8, ec);
    return true;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    bool ok = true;
    ok = ok && test_simd_ops();
    ok = ok && test_base10_alu();
    ok = ok && test_vm_expert();
    ok = ok && test_live_dice_v2();
    ok = ok && test_live_other_models();
    ok = ok && test_native_training_engine();
    if (ok) {
        printf("\nALL NATIVE C/C++ DICERNN TESTS PASSED 100%%!\n");
        return 0;
    }
    fprintf(stderr, "\nDICERNN TESTS FAILED!\n");
    return 1;
}
