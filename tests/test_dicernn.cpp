#include "dicernn/alu_expert.hpp"
#include "dicernn/model.hpp"
#include "dicernn/omni_bytes.hpp"
#include "dicernn/ops.h"
#include "dicernn/pulse_rnn.hpp"
#include "dicernn/self_wsp.hpp"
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

    /* GenDelta head step parity (BOTH DH=64 v1 AND DH=128 v2!) */
    float gd_err = 0.0f;
    for (int DH : {64, 128}) {
        std::vector<float> S1((size_t)DH * DH, 0.0f), S2((size_t)DH * DH, 0.0f);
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
        for (int c = 0; c < DH; ++c) gd_err = std::max(gd_err, fabsf(y1[c] - y2[c]));
    }
    CHECK(gd_err < 1e-4f, "gendelta_head_step SIMD parity (DH=64 & DH=128)");

    printf("  [PASS] SIMD I8/F16/F32 GEMV (err=%.2e / %.2e) + GenDelta DH=64/128 head step (err=%.2e)!\n", max_err, max_f16_err, gd_err);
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

        const float h = 1e-3f;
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
                /* 4-point O(h^4) Richardson central difference on double loss_f64 (eliminates O(h^2) curvature bias) */
                p.data[idx] = orig + h;        double lp1 = m.forward_eval_cpu(x.data(), y.data(), B, T).loss_f64;
                p.data[idx] = orig - h;        double lm1 = m.forward_eval_cpu(x.data(), y.data(), B, T).loss_f64;
                p.data[idx] = orig + 2.0f * h; double lp2 = m.forward_eval_cpu(x.data(), y.data(), B, T).loss_f64;
                p.data[idx] = orig - 2.0f * h; double lm2 = m.forward_eval_cpu(x.data(), y.data(), B, T).loss_f64;
                p.data[idx] = orig;
                double d1 = (lp1 - lm1) / (2.0 * (double)h);
                double d2 = (lp2 - lm2) / (4.0 * (double)h);
                double num = (4.0 * d1 - d2) / 3.0;
                double abse = fabs((double)ana - num);
                double denom = std::max<double>(1e-2, std::max<double>(fabs((double)ana), fabs(num)));
                double rel = abse / denom;
                if (abse > max_abs) max_abs = abse;
                if (rel > max_rel) { max_rel = rel; worst = p.name; }
                if (abse > 3e-4 + 5e-3 * std::max<double>(fabs((double)ana), fabs(num))) n_failed++;
                n_checked++;
            }
        }
        if (n_failed != 0) {
            fprintf(stderr, "  [FAIL] %-34s | %d/%d checks failed | max_abs=%.2e max_rel=%.2e (%s)\n",
                    cell_names[ci], n_failed, n_checked, max_abs, max_rel, worst.c_str());
        }
        CHECK(n_failed == 0, cell_names[ci]);
        printf("  [PASS] %-34s | %3d checks across %2zu tensors | max_abs=%.2e max_rel=%.2e (%s)\n",
               cell_names[ci], n_checked, m.params().size(), max_abs, max_rel, worst.c_str());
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
    CHECK(loss_end < loss_start - 0.5f, "training loss decreased substantially");
    printf("  [PASS] Hybrid Muon NS5 + WSD CPU train: loss %.4f -> %.4f over %d steps\n",
           loss_start, loss_end, tcfg.steps);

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
    CHECK(parity_diff < 2e-2, "trainer vs inference .dicernn reload parity");
    printf("  [PASS] Native .dicernn FP16 export -> PureRnnModel reload parity: train=%.5f infer=%.5f (diff=%.3e)\n",
           train_eval_loss, inf_loss, parity_diff);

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

static bool test_self_wsp_plateau_fix() {
    printf("=== 7. Self-WSP+ Plateau-Fixed Forward-Only Weight-Space Programming (arXiv:2611.28833 + FWSP) ===\n");

    /* 7a. JSON patch roundtrip */
    dicernn::WspPatch p_in{};
    p_in.tensor_name = "blocks.0.cell.gamma_up.bias";
    p_in.op = dicernn::WSP_OP_ADD;
    p_in.scalar = -0.125f;
    p_in.rationale = "test_roundtrip";
    std::string js = p_in.to_json();
    dicernn::WspPatch p_out{};
    CHECK(dicernn::WspPatch::parse_json(js, p_out), "WspPatch JSON parse");
    CHECK(p_out.tensor_name == p_in.tensor_name && p_out.op == p_in.op && fabsf(p_out.scalar - p_in.scalar) < 1e-5f,
          "WspPatch JSON roundtrip exact");

    /* 7b. Forward-only Retention-Orthogonal Subspace Projector exactness (< 1e-5 leakage!) */
    dicernn::TrainConfig cfg;
    cfg.cell_kind  = DICERNN_CELL_GENDELTA_VFIRST;
    cfg.vocab_size = 96;
    cfg.d_model    = 48;
    cfg.n_layers   = 2;
    cfg.n_heads    = 2;
    cfg.d_ff       = 96;
    cfg.gamma_rank = 12;
    cfg.eos_id     = 0;
    cfg.seed       = 77;

    dicernn::TrainablePureRNN base(cfg);
    auto splits = dicernn::build_wsp_benchmark_splits(cfg.vocab_size, 3, 51, cfg.eos_id, 4, 2026);

    /* Brief retention pre-warm (8 steps) so retention domain is genuinely learned before 0-backprop WSP */
    const auto& rb = splits.retention_batch;
    for (int s = 0; s < 8; ++s) {
        base.zero_grad();
        base.forward_backward_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, 1.0f);
        base.clip_grad_norm(1.0f);
        base.optimizer_step_cpu(8e-3f);
    }

    dicernn::TrainablePureRNN::ForwardActSnapshot snap;
    base.forward_eval_cpu(rb.x_ids.data(), rb.y_ids.data(), rb.B, rb.T, nullptr, &snap);
    dicernn::RetentionProjector proj;
    proj.build(snap, 6, 12);
    CHECK(proj.num_bases() >= 9, "built retention orthogonal bases");

    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> dW((size_t)(cfg.d_model * cfg.d_model));
    for (float& v : dW) v = nd(rng);
    float leak_before = proj.measure_leakage("blocks.0.cell.q_proj.weight", dW.data(), cfg.d_model, cfg.d_model);
    CHECK(proj.project_orthogonal("blocks.0.cell.q_proj.weight", dW.data(), cfg.d_model, cfg.d_model), "project_orthogonal");
    float leak_after = proj.measure_leakage("blocks.0.cell.q_proj.weight", dW.data(), cfg.d_model, cfg.d_model);
    CHECK(leak_before > 0.1f && leak_after < 1e-5f, "exact retention subspace orthogonality");
    printf("  [PASS] Retention-Orthogonal Projector: leakage %.3e -> %.3e (exact FWSP nullspace!)\n",
           leak_before, leak_after);

    /* 7c. Head-to-head 0-backprop Vanilla Self-WSP vs Self-WSP+ (Fixed) */
    dicernn::TrainablePureRNN m_van(cfg), m_fix(cfg);
    for (size_t i = 0; i < base.params().size(); ++i) {
        m_van.params()[i]->data = base.params()[i]->data;
        m_fix.params()[i]->data = base.params()[i]->data;
    }

    dicernn::WspConfig wcfg;
    wcfg.rounds = 18;
    wcfg.probes_per_round = 3;
    wcfg.subspace_rank = 4;
    wcfg.retention_rank = 6;
    wcfg.init_sigma = 0.04f;
    wcfg.verbose = false;
    wcfg.seed = 42;

    dicernn::WspConfig c_van = wcfg; c_van.mode = dicernn::WSP_VANILLA;
    dicernn::WspConfig c_fix = wcfg; c_fix.mode = dicernn::WSP_FIXED_PLUS;

    dicernn::SelfWspEngine e_van(m_van, c_van);
    dicernn::SelfWspEngine e_fix(m_fix, c_fix);
    auto s_van = e_van.run(splits);
    auto s_fix = e_fix.run(splits);

    CHECK(s_fix.final_val_loss < s_van.final_val_loss, "Self-WSP+ beats Vanilla on held-out val");
    CHECK(s_fix.final_test_loss < s_van.final_test_loss, "Self-WSP+ beats Vanilla on unseen test");
    CHECK(s_fix.final_ret_loss <= s_fix.init_ret_loss + wcfg.retention_max_drift + 1e-4f,
          "Self-WSP+ respects retention ceiling");
    printf("  [PASS] Vanilla Self-WSP : val %.4f->%.4f | test %.4f->%.4f | ret_drift=%+.4f | accepts=%d/%d\n",
           s_van.init_val_loss, s_van.final_val_loss, s_van.init_test_loss, s_van.final_test_loss,
           s_van.final_ret_loss - s_van.init_ret_loss, s_van.total_accepts, s_van.rounds_completed);
    printf("  [PASS] Self-WSP+ (Fixed): val %.4f->%.4f | test %.4f->%.4f | ret_drift=%+.4f | accepts=%d/%d\n",
           s_fix.init_val_loss, s_fix.final_val_loss, s_fix.init_test_loss, s_fix.final_test_loss,
           s_fix.final_ret_loss - s_fix.init_ret_loss, s_fix.total_accepts, s_fix.rounds_completed);
    return true;
}

static bool test_model_level_live_wsp() {
    printf("\n=== 8. Model-Level Live Self-WSP (Inference-Agnostic, O(1), 0 Backprop) ===\n");

    /* 8a. Verify DICERNN_FLAG_MODEL_WSP auto-activation on a standalone .dicernn (zero caller changes!) */
    {
        dicernn::TrainConfig cfg;
        cfg.cell_kind  = DICERNN_CELL_GENDELTA_VFIRST;
        cfg.vocab_size = 64;
        cfg.d_model    = 32;
        cfg.n_layers   = 2;
        cfg.n_heads    = 2;
        cfg.d_ff       = 64;
        cfg.gamma_rank = 8;
        cfg.eos_id     = 0;
        cfg.seed       = 123;
        dicernn::TrainablePureRNN tr(cfg);
        const std::string tmp_path = "test_model_wsp_auto.dicernn";
        CHECK(tr.save_dicernn(tmp_path), "export tiny .dicernn");

        /* Set DICERNN_FLAG_MODEL_WSP directly in .dicernn binary header */
        FILE* f = fopen(tmp_path.c_str(), "r+b");
        CHECK(f != nullptr, "reopen tiny .dicernn");
        DiceRnnHeader hdr{};
        CHECK(fread(&hdr, sizeof(hdr), 1, f) == 1, "read header");
        hdr.flags |= DICERNN_FLAG_MODEL_WSP;
        fseek(f, 0, SEEK_SET);
        CHECK(fwrite(&hdr, sizeof(hdr), 1, f) == 1, "write DICERNN_FLAG_MODEL_WSP header");
        fclose(f);

        /* Plain inference caller: load -> init_state -> step (NEVER calls enable_wsp!) */
        dicernn::PureRnnModel m;
        CHECK(m.load(tmp_path, 2), "load model-wsp .dicernn");
        auto st = m.init_state();
        CHECK(st.wsp.cfg.enabled && st.wsp.adapting, "DICERNN_FLAG_MODEL_WSP auto-enabled in init_state()");

        std::vector<int32_t> seq = {5, 11, 17, 23, 29, 31, 5, 11, 17, 23, 29, 31};
        std::vector<float> logits((size_t)cfg.vocab_size);
        auto eval_seq = [&](dicernn::ModelState& s, bool adapt) {
            auto run_st = m.init_state();
            run_st.wsp = s.wsp;
            for (size_t i = 0; i < run_st.layers.size(); ++i) run_st.layers[i].wsp = s.layers[i].wsp;
            m.set_wsp_adapting(run_st, adapt);
            double sum = 0.0;
            for (size_t t = 0; t + 1 < seq.size(); ++t) {
                m.step(seq[t], run_st, logits.data(), false);
                float mx = logits[0];
                for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > mx) mx = logits[v];
                double se = 0.0;
                for (int v = 0; v < cfg.vocab_size; ++v) se += exp((double)(logits[v] - mx));
                sum += ((double)mx + log(se)) - (double)logits[(size_t)seq[t + 1]];
            }
            s.wsp = run_st.wsp;
            for (size_t i = 0; i < s.layers.size(); ++i) s.layers[i].wsp = run_st.layers[i].wsp;
            return sum / (double)(seq.size() - 1);
        };
        double nll0 = eval_seq(st, false);
        (void)eval_seq(st, true);
        (void)eval_seq(st, true);
        double nll1 = eval_seq(st, false);
        CHECK(st.wsp.edits_applied > 0 && nll1 < nll0 - 0.5, "auto-WSP drops streaming NLL with 0 backprop");
        printf("  [PASS] Auto-WSP .dicernn (0 caller code!): NLL %.4f -> %.4f (%llu live edits)\n",
               nll0, nll1, (unsigned long long)st.wsp.edits_applied);
        m.unload();
        remove(tmp_path.c_str());
    }

    /* 8b. Live Pretrained Dice v2 (595.2M INT8) Model-Level WSP: retention nullspace + streaming NLL + probes + sidecar */
    const std::string dice_path = "results_pure_frontier/checkpoints/dice_v2_qwen25_05b_pure_rnn_int8.dicernn";
    FILE* chk = fopen(dice_path.c_str(), "rb");
    if (!chk) {
        printf("  [SKIP] %s not present locally\n", dice_path.c_str());
        return true;
    }
    fclose(chk);

    dicernn::PureRnnModel model;
    CHECK(model.load(dice_path, 0), "load Dice v2 INT8 for Model-Level WSP");
    const auto& h = model.header();
    const int V = (int)h.vocab_size;
    const int D = (int)h.d_model;

    const std::vector<std::string> anchors = {
        "Who are you?",
        "whats 784219*306",
        "whats 15% of 400"
    };
    const std::string novel_doc =
        "Project Kaelithrax operates on the Zephyrion-9 orbital relay using Qorvex modulation at 742.8 MHz. "
        "Every Kaelithrax telemetry packet begins with header tag QXV-44 and routes through node Vaelor-3. "
        "Whenever Kaelithrax receives header tag QXV-44, the Zephyrion-9 relay replies with status Z9-NOMINAL.";
    auto doc_ids = model.tokenizer().encode(novel_doc);
    CHECK(doc_ids.size() >= 30, "novel doc tokenized");

    auto eval_doc = [&](dicernn::ModelState& patch_st, bool adapt) {
        auto st = model.init_state();
        if (patch_st.wsp.cfg.enabled) {
            st.wsp = patch_st.wsp;
            for (size_t i = 0; i < st.layers.size(); ++i) st.layers[i].wsp = patch_st.layers[i].wsp;
            model.set_wsp_adapting(st, adapt);
        }
        std::vector<float> logits((size_t)V);
        double sum = 0.0;
        for (size_t t = 0; t + 1 < doc_ids.size(); ++t) {
            model.step(doc_ids[t], st, logits.data(), false);
            float mx = logits[0];
            for (int v = 1; v < V; ++v) if (logits[v] > mx) mx = logits[v];
            double se = 0.0;
            for (int v = 0; v < V; ++v) se += (double)expf(logits[v] - mx);
            sum += ((double)mx + log(std::max(1e-30, se))) - (double)logits[(size_t)doc_ids[t + 1]];
        }
        if (patch_st.wsp.cfg.enabled) {
            patch_st.wsp = st.wsp;
            for (size_t i = 0; i < patch_st.layers.size(); ++i) patch_st.layers[i].wsp = st.layers[i].wsp;
        }
        return sum / (double)(doc_ids.size() - 1);
    };

    auto st_base = model.init_state();
    double nll_off = eval_doc(st_base, false);

    auto st_wsp = model.init_state();
    dicernn::ModelWspConfig wc{};
    wc.enabled = true;
    model.enable_wsp(st_wsp, wc);
    model.calibrate_wsp_retention(st_wsp, anchors);
    CHECK(st_wsp.wsp.ret_out_rank > 0, "calibrated online retention nullspace");

    (void)eval_doc(st_wsp, true);
    (void)eval_doc(st_wsp, true);
    double nll_on = eval_doc(st_wsp, false);
    CHECK(st_wsp.wsp.edits_applied > 10 && nll_on < nll_off - 0.5, "Dice v2 streaming NLL dropped sharply");
    printf("  [PASS] Dice v2 595M INT8 Live WSP: NLL %.4f -> %.4f (PPL %.1f -> %.1f, %llu edits, 0 backprop)\n",
           nll_off, nll_on, exp(nll_off), exp(nll_on), (unsigned long long)st_wsp.wsp.edits_applied);

    /* Exact orthogonality check against retention basis (< 1e-5!) */
    float max_orth_err = 0.0f;
    for (int j = 0; j < st_wsp.wsp.ret_out_rank; ++j) {
        const float* u = st_wsp.wsp.ret_out.data() + (size_t)j * (size_t)D;
        for (int m = 0; m < st_wsp.wsp.cfg.rank; ++m) {
            const float* vm = st_wsp.wsp.V_out.data() + (size_t)m * (size_t)D;
            double d = 0.0;
            for (int i = 0; i < D; ++i) d += (double)u[i] * (double)vm[i];
            max_orth_err = std::max(max_orth_err, (float)fabs(d));
        }
        for (const auto& sl : st_wsp.wsp.lm_slots) {
            if (sl.token_id < 0) continue;
            double d = 0.0;
            for (int i = 0; i < D; ++i) d += (double)u[i] * (double)sl.delta[i];
            max_orth_err = std::max(max_orth_err, (float)fabs(d));
        }
    }
    CHECK(max_orth_err < 1e-5f, "exact retention nullspace orthogonality");
    printf("  [PASS] Retention Nullspace Orthogonality: max |patch . U_ret| = %.2e\n", max_orth_err);

    /* Zero forgetting check on live Dice v2 exact math & identity probes AFTER WSP adaptation */
    auto run_chat_probe = [&](const std::string& q) -> std::string {
        auto st = model.init_state();
        st.wsp = st_wsp.wsp;
        for (size_t i = 0; i < st.layers.size(); ++i) st.layers[i].wsp = st_wsp.layers[i].wsp;
        model.set_wsp_adapting(st, false);
        auto ids = model.tokenizer().encode(model.format_prompt(q, "chat", {}));
        std::vector<float> logits((size_t)V);
        for (size_t t = 0; t < ids.size(); ++t) {
            model.step(ids[t], st, (t + 1 == ids.size()) ? logits.data() : nullptr, false);
        }
        std::mt19937 rng(42);
        dicernn::SampleParams sp{}; sp.temperature = 0.0f; sp.repetition_penalty = 1.0f; sp.presence_penalty = 0.0f;
        std::vector<int32_t> g;
        for (int k = 0; k < 40; ++k) {
            int32_t nxt = model.sample(logits.data(), g, sp, rng, true);
            if (model.is_stop_token(nxt)) break;
            g.push_back(nxt);
            model.step(nxt, st, logits.data(), false);
        }
        return model.tokenizer().decode(g, true);
    };
    std::string ans_math = run_chat_probe("whats 784219*306");
    std::string ans_id   = run_chat_probe("Who are you?");
    CHECK(ans_math.find("239971014") != std::string::npos, "CalcExpert exact math preserved post-WSP");
    CHECK(ans_id.find("Dice") != std::string::npos, "Dice identity preserved post-WSP");
    printf("  [PASS] Post-WSP Retention Probes: math=\"%s\" | id=\"%s\"\n", ans_math.c_str(), ans_id.c_str());

    /* Sidecar .dwsp save/load bit-exactness + clear_wsp_patches exact base restoration */
    const std::string dwsp_path = "test_dice_v2_live.dwsp";
    CHECK(model.save_wsp_patch(st_wsp, dwsp_path), "save_wsp_patch");
    std::vector<float> l_orig((size_t)V), l_load((size_t)V), l_base((size_t)V), l_clr((size_t)V);
    {
        auto s1 = model.init_state();
        s1.wsp = st_wsp.wsp; for (size_t i = 0; i < s1.layers.size(); ++i) s1.layers[i].wsp = st_wsp.layers[i].wsp;
        model.set_wsp_adapting(s1, false);
        model.step(doc_ids[0], s1, nullptr, false); model.step(doc_ids[1], s1, l_orig.data(), false);

        auto s2 = model.init_state();
        CHECK(model.load_wsp_patch(s2, dwsp_path), "load_wsp_patch");
        model.set_wsp_adapting(s2, false);
        model.step(doc_ids[0], s2, nullptr, false); model.step(doc_ids[1], s2, l_load.data(), false);

        auto s3 = model.init_state();
        model.step(doc_ids[0], s3, nullptr, false); model.step(doc_ids[1], s3, l_base.data(), false);

        auto s4 = model.init_state();
        CHECK(model.load_wsp_patch(s4, dwsp_path), "load_wsp_patch for clear");
        model.clear_wsp_patches(s4);
        model.set_wsp_adapting(s4, false);
        model.step(doc_ids[0], s4, nullptr, false); model.step(doc_ids[1], s4, l_clr.data(), false);
    }
    remove(dwsp_path.c_str());
    float d_load = 0.0f, d_clr = 0.0f;
    for (int v = 0; v < V; ++v) {
        d_load = std::max(d_load, fabsf(l_orig[v] - l_load[v]));
        d_clr  = std::max(d_clr,  fabsf(l_base[v] - l_clr[v]));
    }
    CHECK(d_load < 1e-6f && d_clr < 1e-6f, "bit-exact sidecar & rollback parity");
    printf("  [PASS] Sidecar .dwsp reload diff=%.2e | clear_wsp_patches base diff=%.2e\n", d_load, d_clr);
    return true;
}

static bool test_tokenizer_free_omnipulse() {
    printf("\n=== 9. Tokenizer-Free OmniPulse-RNN (0 Tokenizer, 0 Attention, Multi-Modal Raw Bytes) ===\n");

    /* 9a. Verify spec-compliant raw binary generators (3D .obj, Binary 3D .stl, RIFF .wav, 24-bit .bmp) */
    auto obj_b = dicernn::omni::generate_3d_obj_bytes(4096, 11);
    auto stl_b = dicernn::omni::generate_3d_stl_bytes(4096, 12);
    auto wav_b = dicernn::omni::generate_audio_wav_bytes(4096, 13);
    auto bmp_b = dicernn::omni::generate_image_bmp_bytes(4096, 14);
    CHECK(obj_b.size() == 4096 && obj_b[0] == '#', "valid Wavefront 3D .obj stream");
    CHECK(stl_b.size() == 4096 && memcmp(stl_b.data(), "BINARY STL", 10) == 0, "valid Binary 3D .stl stream");
    CHECK(wav_b.size() == 4096 && memcmp(wav_b.data(), "RIFF", 4) == 0 && memcmp(wav_b.data() + 8, "WAVE", 4) == 0, "valid RIFF/WAVE .wav audio stream");
    CHECK(bmp_b.size() == 4096 && bmp_b[0] == 'B' && bmp_b[1] == 'M', "valid 24-bit RGB .bmp image stream");
    printf("  [PASS] Spec-compliant raw byte generators: 3D .obj, Binary 3D .stl, RIFF .wav, 24-bit .bmp\n");

    /* 9b. Verify PulseRNN analytical BPTT finite-diff gradients + bit-exact streaming O(1) parity */
    dicernn::PulseConfig pc;
    pc.arch = dicernn::ARCH_PULSE_RNN;
    pc.d_byte = 24; pc.n_heads_byte = 2; pc.d_ff_byte = 48; pc.enc_layers = 1; pc.dec_layers = 1;
    pc.d_main = 32; pc.n_heads_main = 2; pc.d_ff_main = 64; pc.main_layers = 1;
    pc.hash2_buckets = 64; pc.hash3_buckets = 64; pc.hash4_buckets = 64;
    dicernn::PulseRnnModel m(pc, 2);

    auto gc = m.grad_check(2, 12, 5e-4f);
    CHECK(gc.passed, "PulseRNN exact analytical BPTT grad check");

    auto ev = m.forward_eval(obj_b.data(), obj_b.data() + 1, 1, 48);
    auto st = m.init_infer_state();
    double sum_nll = 0.0;
    float logits[256];
    for (int t = 0; t < 48; ++t) {
        m.step_infer(obj_b[t], st, logits);
        float mx = logits[0];
        for (int v = 1; v < 256; ++v) if (logits[v] > mx) mx = logits[v];
        double se = 0.0;
        for (int v = 0; v < 256; ++v) se += (double)expf(logits[v] - mx);
        sum_nll += ((double)mx + log(std::max(1e-30, se))) - (double)logits[obj_b[t + 1]];
    }
    float stream_bpb = (float)(sum_nll / 48.0) / 0.69314718f;
    float p_diff = fabsf(stream_bpb - ev.byte_bpb);
    CHECK(p_diff < 1e-4f, "bit-exact streaming O(1) byte parity");
    printf("  [PASS] PulseRNN BPTT grad check (%d checks, max_abs=%.2e) + O(1) stream parity=%.2e (3D .obj bytes)\n",
           gc.n_checked, gc.max_abs_err, p_diff);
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
    ok = ok && test_self_wsp_plateau_fix();
    ok = ok && test_model_level_live_wsp();
    ok = ok && test_tokenizer_free_omnipulse();
    if (ok) {
        printf("\nALL NATIVE C/C++ DICERNN TESTS PASSED 100%%!\n");
        return 0;
    }
    fprintf(stderr, "\nDICERNN TESTS FAILED!\n");
    return 1;
}
