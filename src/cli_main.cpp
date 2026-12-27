#include "dicernn/model.hpp"
#include "dicernn/ops.h"

#include <chrono>
#include <cmath>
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
    std::string reasoning = "none"; /* none | low | medium | high */
    int num_loops = 0;
    float temperature = 0.0f;
    int max_tokens = 128;
    int threads = 0;
    int seed = 42;
    bool interactive = false;
    bool bench = false;
    bool use_wsp = false;
    bool wsp_bench = false;
    std::string wsp_load_path;
    std::string wsp_save_path;
    std::string wsp_json_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--checkpoint" || a == "-m") && i + 1 < argc) model_path = argv[++i];
        else if ((a == "--prompt" || a == "-p") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--reasoning" && i + 1 < argc) reasoning = argv[++i];
        else if (a == "--loops" && i + 1 < argc) num_loops = atoi(argv[++i]);
        else if ((a == "--temperature" || a == "--temp") && i + 1 < argc) temperature = (float)atof(argv[++i]);
        else if ((a == "--tokens" || a == "--max-tokens" || a == "-n") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if ((a == "--threads" || a == "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = atoi(argv[++i]);
        else if (a == "--chat" || a == "-i") interactive = true;
        else if (a == "--bench") bench = true;
        else if (a == "--wsp") use_wsp = true;
        else if (a == "--wsp-bench") { wsp_bench = true; use_wsp = true; }
        else if (a == "--wsp-load" && i + 1 < argc) { wsp_load_path = argv[++i]; use_wsp = true; }
        else if (a == "--wsp-save" && i + 1 < argc) { wsp_save_path = argv[++i]; use_wsp = true; }
        else if (a == "--wsp-json" && i + 1 < argc) { wsp_json_path = argv[++i]; }
        else if (a == "--help" || a == "-h") {
            printf("Usage: dicernn-cli --model <file.dicernn> [--prompt \"...\"] [--mode chat|raw] [--reasoning none|low|medium|high] [--loops R] [--temp 0.0] [--tokens 128] [--threads N] [--chat] [--bench] [--wsp] [--wsp-load f.dwsp] [--wsp-save f.dwsp] [--wsp-bench] [--wsp-json out.json]\n");
            return 0;
        }
    }

    dicernn::PureRnnModel model;
    if (!model.load(model_path, threads)) {
        fprintf(stderr, "Error: failed to load %s\n", model_path.c_str());
        return 1;
    }

    const auto& h = model.header();
    if (num_loops <= 0 && h.loop_iters > 1) {
        if (reasoning == "low")         num_loops = 1;
        else if (reasoning == "medium") num_loops = 2;
        else if (reasoning == "high")   num_loops = 3;
    }
    printf("[DiceRNN C/C++] %s | %.1fM params | %.1f MB mmap | %.2f MB O(1) state | L=%u d=%u H=%u (eff=%d) | L%d Calc / L%d VM | %s | %d threads | loaded in %.3fs%s%s\n",
           model.model_name().c_str(), (double)h.total_params / 1e6, model.file_mb(),
           model.state_memory_kb(num_loops) / 1024.0, h.n_layers, h.d_model, h.n_heads,
           model.effective_layers(num_loops),
           h.calc_expert_layer, h.vm_expert_layer, dicernn_simd_info(), model.num_threads(), model.load_seconds(),
           (reasoning != "none") ? (" | Reasoning: " + reasoning).c_str() : "",
           use_wsp ? " | Model-WSP LIVE" : "");

    const bool is_chatml = (h.chat_format == DICERNN_CHAT_CHATML);
    const bool isolate   = !is_chatml;
    auto uids = model.tokenizer().encode("user");
    int32_t user_tid = uids.empty() ? -1 : uids[0];

    auto init_wsp_state = [&]() -> dicernn::ModelState {
        auto st = model.init_state(num_loops);
        if (use_wsp && !st.wsp.cfg.enabled) {
            dicernn::ModelWspConfig wc{};
            wc.enabled = true;
            model.enable_wsp(st, wc);
        }
        if (!wsp_load_path.empty()) {
            if (!model.load_wsp_patch(st, wsp_load_path)) {
                fprintf(stderr, "[WSP] Warning: failed to load patch %s\n", wsp_load_path.c_str());
            } else {
                printf("[WSP] Loaded sidecar patch %s (%llu edits)\n",
                       wsp_load_path.c_str(), (unsigned long long)st.wsp.edits_applied);
            }
        } else if (st.wsp.cfg.enabled && st.wsp.ret_out_rank == 0) {
            model.calibrate_wsp_retention(st, {
                "Who are you?",
                "whats 784219*306",
                "whats 15% of 400",
                "what do you know about life"
            });
        }
        return st;
    };

    if (wsp_bench) {
        const int V = (int)h.vocab_size;
        const std::vector<std::string> anchors = {
            "Who are you?",
            "whats 784219*306",
            "whats 15% of 400",
            "what do you know about life"
        };
        const std::string novel_doc =
            "Project Kaelithrax operates on the Zephyrion-9 orbital relay using Qorvex modulation at 742.8 MHz. "
            "Every Kaelithrax telemetry packet begins with header tag QXV-44 and routes through node Vaelor-3. "
            "Operators verify Zephyrion-9 synchronization by checking Qorvex phase lock on node Vaelor-3. "
            "Whenever Kaelithrax receives header tag QXV-44, the Zephyrion-9 relay replies with status Z9-NOMINAL.";

        auto doc_ids = model.tokenizer().encode(novel_doc);
        printf("[WSP-BENCH] Novel domain document: %zu tokens (0 backprop, 0 GPU)\n", doc_ids.size());

        auto eval_nll_stream = [&](const std::vector<int32_t>& ids, dicernn::ModelState& st, bool adapt) -> double {
            /* Reset recurrent state only (keep WSP patches & retention basis!) */
            auto fresh = model.init_state();
            if (st.wsp.cfg.enabled) {
                fresh.wsp = st.wsp;
                for (size_t i = 0; i < fresh.layers.size(); ++i) fresh.layers[i].wsp = st.layers[i].wsp;
            }
            model.set_wsp_adapting(fresh, adapt);
            std::vector<float> logits((size_t)V);
            double sum_nll = 0.0;
            int cnt = 0;
            for (size_t t = 0; t + 1 < ids.size(); ++t) {
                model.step(ids[t], fresh, logits.data(), false, nullptr);
                int32_t tgt = ids[t + 1];
                float mx = logits[0];
                for (int v = 1; v < V; ++v) if (logits[v] > mx) mx = logits[v];
                double se = 0.0;
                for (int v = 0; v < V; ++v) se += (double)expf(logits[v] - mx);
                double lse = (double)mx + log(std::max(1e-30, se));
                sum_nll += lse - (double)logits[(size_t)tgt];
                cnt += 1;
            }
            if (st.wsp.cfg.enabled) {
                st.wsp = fresh.wsp;
                for (size_t i = 0; i < st.layers.size(); ++i) st.layers[i].wsp = fresh.layers[i].wsp;
            }
            return sum_nll / std::max(1, cnt);
        };

        /* 1. Baseline (WSP OFF) */
        auto st_base = model.init_state();
        double nll_off = eval_nll_stream(doc_ids, st_base, false);
        double ppl_off = exp(nll_off);

        /* 2. Calibrate Retention Nullspace + Live Streaming Model-WSP (3 passes, 0 backprop!) */
        auto t_cal0 = std::chrono::steady_clock::now();
        auto st_wsp = model.init_state();
        dicernn::ModelWspConfig wc{};
        wc.enabled = true;
        model.enable_wsp(st_wsp, wc);
        model.calibrate_wsp_retention(st_wsp, anchors);
        double cal_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cal0).count();

        double nll_p1 = eval_nll_stream(doc_ids, st_wsp, true);
        double nll_p2 = eval_nll_stream(doc_ids, st_wsp, true);
        double nll_p3 = eval_nll_stream(doc_ids, st_wsp, true);
        double nll_eval_on = eval_nll_stream(doc_ids, st_wsp, false);
        double ppl_on = exp(nll_eval_on);

        /* 3. Measure retention NLL drift on anchor prompts (WSP OFF vs ON!) */
        auto eval_anchors = [&](dicernn::ModelState& src_st) -> double {
            double tot = 0.0;
            for (const auto& ap : anchors) {
                auto aids = model.tokenizer().encode(model.format_prompt(ap, "chat", {}));
                tot += eval_nll_stream(aids, src_st, false);
            }
            return tot / (double)anchors.size();
        };
        double ret_nll_off = eval_anchors(st_base);
        double ret_nll_on  = eval_anchors(st_wsp);

        /* 4. Measure live math + chat probe preservation AFTER Model-Level WSP! */
        auto run_probe = [&](const std::string& q, const dicernn::ModelState& patch_src, int max_tok) -> std::string {
            auto st = model.init_state();
            if (patch_src.wsp.cfg.enabled) {
                st.wsp = patch_src.wsp;
                for (size_t i = 0; i < st.layers.size(); ++i) st.layers[i].wsp = patch_src.layers[i].wsp;
                model.set_wsp_adapting(st, false);
            }
            auto ids = model.tokenizer().encode(model.format_prompt(q, "chat", {}));
            std::vector<float> logits((size_t)V);
            for (size_t t = 0; t < ids.size(); ++t) {
                if (is_chatml && ids[t] == h.im_start_id && t + 1 < ids.size() && ids[t + 1] == user_tid) {
                    model.clear_expert_states(st);
                }
                model.step(ids[t], st, (t + 1 == ids.size()) ? logits.data() : nullptr, isolate, nullptr);
            }
            std::mt19937 prng(42);
            dicernn::SampleParams sp{}; sp.temperature = 0.0f; sp.repetition_penalty = 1.0f; sp.presence_penalty = 0.0f;
            std::vector<int32_t> g;
            for (int k = 0; k < max_tok; ++k) {
                int32_t nxt = model.sample(logits.data(), g, sp, prng, true);
                if (model.is_stop_token(nxt)) break;
                g.push_back(nxt);
                model.step(nxt, st, logits.data(), isolate, nullptr);
            }
            return model.tokenizer().decode(g, true);
        };

        struct ProbeSpec { std::string q; std::string must_contain; };
        std::vector<ProbeSpec> probes = {
            {"whats 784219*306",            "239971014"},
            {"whats 98765 * 4321",          "426763565"},
            {"whats 15% of 400",            "60"},
            {"whats 17 squared",            "289"},
            {"whats 24+24",                 "48"},
            {"whats the sqrt of 17",        "4.123"},
            {"who are you",                 "Dice"},
            {"what do you know about life", "Life"}
        };
        int probes_passed = 0;
        for (const auto& pr : probes) {
            std::string ans = run_probe(pr.q, st_wsp, 48);
            bool ok = (ans.find(pr.must_contain) != std::string::npos);
            if (ok) ++probes_passed;
            printf("  [Probe %s] \"%s\" -> \"%s\"\n", ok ? "PASS" : "FAIL", pr.q.c_str(), ans.c_str());
        }

        /* 5. Measure exact Decode tok/s Overhead (WSP OFF vs ON, 40 tokens!) */
        auto bench_decode = [&](const dicernn::ModelState& patch_src) -> double {
            auto st = model.init_state();
            if (patch_src.wsp.cfg.enabled) {
                st.wsp = patch_src.wsp;
                for (size_t i = 0; i < st.layers.size(); ++i) st.layers[i].wsp = patch_src.layers[i].wsp;
                model.set_wsp_adapting(st, false);
            }
            std::vector<float> logits((size_t)V);
            for (int i = 0; i < 4; ++i) model.step(100 + i, st, logits.data(), false);
            const int N = 40;
            auto t0 = std::chrono::steady_clock::now();
            int32_t cur = 100;
            std::mt19937 brng(42);
            dicernn::SampleParams bsp{}; bsp.temperature = 0.0f;
            for (int i = 0; i < N; ++i) {
                model.step(cur, st, logits.data(), false);
                cur = model.sample(logits.data(), {}, bsp, brng, true);
            }
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return (double)N / std::max(1e-6, dt);
        };
        double tps_off = bench_decode(st_base);
        double tps_on  = bench_decode(st_wsp);
        double overhead_pct = 100.0 * (tps_off - tps_on) / std::max(1e-6, tps_off);

        /* 6. Sidecar save/load bit-exactness + clear_wsp_patches base parity */
        std::string tmp_dwsp = wsp_save_path.empty() ? "wsp_bench_tmp.dwsp" : wsp_save_path;
        bool saved_ok = model.save_wsp_patch(st_wsp, tmp_dwsp);
        auto st_reload = model.init_state();
        bool loaded_ok = saved_ok && model.load_wsp_patch(st_reload, tmp_dwsp);

        std::vector<float> l_orig((size_t)V), l_load((size_t)V), l_base((size_t)V), l_clr((size_t)V);
        {
            auto s1 = model.init_state();
            s1.wsp = st_wsp.wsp; for (size_t i = 0; i < s1.layers.size(); ++i) s1.layers[i].wsp = st_wsp.layers[i].wsp;
            model.set_wsp_adapting(s1, false);
            model.step(doc_ids[0], s1, nullptr, false); model.step(doc_ids[1], s1, l_orig.data(), false);

            auto s2 = model.init_state();
            model.load_wsp_patch(s2, tmp_dwsp);
            model.set_wsp_adapting(s2, false);
            model.step(doc_ids[0], s2, nullptr, false); model.step(doc_ids[1], s2, l_load.data(), false);

            auto s3 = model.init_state();
            model.step(doc_ids[0], s3, nullptr, false); model.step(doc_ids[1], s3, l_base.data(), false);

            auto s4 = model.init_state();
            model.load_wsp_patch(s4, tmp_dwsp);
            model.clear_wsp_patches(s4);
            model.set_wsp_adapting(s4, false);
            model.step(doc_ids[0], s4, nullptr, false); model.step(doc_ids[1], s4, l_clr.data(), false);
        }
        float max_reload_diff = 0.0f, max_clear_diff = 0.0f;
        for (int v = 0; v < V; ++v) {
            max_reload_diff = std::max(max_reload_diff, fabsf(l_orig[v] - l_load[v]));
            max_clear_diff  = std::max(max_clear_diff,  fabsf(l_base[v] - l_clr[v]));
        }
        if (wsp_save_path.empty()) remove(tmp_dwsp.c_str());

        printf("\n=== MODEL-LEVEL LIVE SELF-WSP BENCHMARK (%s, 0 BACKPROP, 0%% GPU) ===\n", model.model_name().c_str());
        printf("  Retention calibration : %.2fs (ret_out rank=%d)\n", cal_s, st_wsp.wsp.ret_out_rank);
        printf("  Novel Doc NLL / PPL   : OFF=%.4f (PPL %.2f) -> P1=%.4f -> P2=%.4f -> P3=%.4f -> Eval ON=%.4f (PPL %.2f, %.2fx lower PPL!)\n",
               nll_off, ppl_off, nll_p1, nll_p2, nll_p3, nll_eval_on, ppl_on, ppl_off / std::max(1e-6, ppl_on));
        printf("  WSP Edits Applied     : %llu edits across %llu observed tokens (max_norm=%.4f)\n",
               (unsigned long long)st_wsp.wsp.edits_applied, (unsigned long long)st_wsp.wsp.tokens_observed, st_wsp.wsp.max_active_norm);
        printf("  Anchor Retention NLL  : OFF=%.4f -> ON=%.4f (drift=%+.4f nats)\n",
               ret_nll_off, ret_nll_on, ret_nll_on - ret_nll_off);
        printf("  Live Chat/Math Probes : %d/%zu PASSED after WSP adaptation\n", probes_passed, probes.size());
        printf("  Decode Throughput     : OFF=%.2f tok/s | ON=%.2f tok/s (overhead %+.2f%%)\n",
               tps_off, tps_on, overhead_pct);
        printf("  Sidecar Save/Load     : %s (reload diff=%.2e, clear_patches diff=%.2e)\n",
               loaded_ok ? "OK" : "FAIL", max_reload_diff, max_clear_diff);

        if (!wsp_json_path.empty()) {
            FILE* jf = fopen(wsp_json_path.c_str(), "wb");
            if (jf) {
                fprintf(jf,
                    "{\n"
                    "  \"model\": \"%s\",\n"
                    "  \"params_m\": %.2f,\n"
                    "  \"file_mb\": %.2f,\n"
                    "  \"doc_tokens\": %zu,\n"
                    "  \"calibration_s\": %.3f,\n"
                    "  \"ret_out_rank\": %d,\n"
                    "  \"nll_off\": %.6f,\n"
                    "  \"ppl_off\": %.4f,\n"
                    "  \"nll_pass1\": %.6f,\n"
                    "  \"nll_pass2\": %.6f,\n"
                    "  \"nll_pass3\": %.6f,\n"
                    "  \"nll_on\": %.6f,\n"
                    "  \"ppl_on\": %.4f,\n"
                    "  \"ppl_reduction_x\": %.4f,\n"
                    "  \"edits_applied\": %llu,\n"
                    "  \"tokens_observed\": %llu,\n"
                    "  \"ret_nll_off\": %.6f,\n"
                    "  \"ret_nll_on\": %.6f,\n"
                    "  \"ret_nll_drift\": %.6f,\n"
                    "  \"probes_passed\": %d,\n"
                    "  \"probes_total\": %zu,\n"
                    "  \"decode_tok_s_off\": %.3f,\n"
                    "  \"decode_tok_s_on\": %.3f,\n"
                    "  \"decode_overhead_pct\": %.3f,\n"
                    "  \"sidecar_reload_diff\": %.3e,\n"
                    "  \"clear_restore_diff\": %.3e\n"
                    "}\n",
                    model.model_name().c_str(), (double)h.total_params / 1e6, model.file_mb(),
                    doc_ids.size(), cal_s, st_wsp.wsp.ret_out_rank,
                    nll_off, ppl_off, nll_p1, nll_p2, nll_p3, nll_eval_on, ppl_on,
                    ppl_off / std::max(1e-6, ppl_on),
                    (unsigned long long)st_wsp.wsp.edits_applied, (unsigned long long)st_wsp.wsp.tokens_observed,
                    ret_nll_off, ret_nll_on, ret_nll_on - ret_nll_off,
                    probes_passed, probes.size(),
                    tps_off, tps_on, overhead_pct,
                    max_reload_diff, max_clear_diff);
                fclose(jf);
                printf("[WSP-BENCH] Wrote %s\n", wsp_json_path.c_str());
            }
        }
        return 0;
    }

    if (bench) {
        auto st = init_wsp_state();
        if (st.wsp.cfg.enabled) model.set_wsp_adapting(st, false);
        std::vector<float> logits((size_t)h.vocab_size);
        /* Warmup 4 tokens */
        for (int i = 0; i < 4; ++i) model.step(100 + i, st, logits.data(), false, nullptr, num_loops);
        const int N = 40;
        auto t0 = std::chrono::steady_clock::now();
        int32_t cur = 100;
        std::mt19937 bench_rng(42);
        dicernn::SampleParams bench_sp{};
        bench_sp.temperature = 0.0f;
        for (int i = 0; i < N; ++i) {
            model.step(cur, st, logits.data(), false, nullptr, num_loops);
            cur = model.sample(logits.data(), {}, bench_sp, bench_rng, true);
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[BENCH] %d decode tokens in %.3fs -> %.2f tok/s (%.2f ms/tok, 0%% GPU%s)\n",
               N, dt, (double)N / dt, 1000.0 * dt / (double)N,
               st.wsp.cfg.enabled ? ", Model-WSP ON" : "");
        return 0;
    }

    std::mt19937 rng((uint32_t)seed);

    auto run_once = [&](const std::string& p_in, dicernn::ModelState& st, bool clear_exp, bool first_turn) {
        std::vector<dicernn::PureRnnModel::ChatMsg> msgs;
        if (mode == "chat" && first_turn && (reasoning == "low" || reasoning == "medium" || reasoning == "high")) {
            msgs.push_back({"system", "Reasoning: " + reasoning});
        }
        msgs.push_back({"user", p_in});
        std::string fmt = model.format_prompt(p_in, mode, msgs);
        auto ids = model.tokenizer().encode(fmt);
        if (ids.empty()) ids.push_back(h.eos_id);
        std::vector<float> logits((size_t)h.vocab_size);
        std::vector<dicernn::ExpertEvent> tr;
        auto t0 = std::chrono::steady_clock::now();
        if (st.wsp.cfg.enabled) model.set_wsp_adapting(st, true);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (clear_exp && is_chatml && ids[i] == h.im_start_id && i + 1 < ids.size() && ids[i + 1] == user_tid) {
                model.clear_expert_states(st);
                tr.clear();
            }
            model.step(ids[i], st, (i + 1 == ids.size()) ? logits.data() : nullptr, isolate, &tr, num_loops);
        }
        if (st.wsp.cfg.enabled) model.set_wsp_adapting(st, false);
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
            model.step(nxt, st, logits.data(), isolate, &tr, num_loops);
        }
        double dt = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        printf("\n[%zu tok · %.1f tok/s · %.2fs", gen.size(), (double)gen.size() / dt, dt);
        for (const auto& ev : tr) printf(" · %s=%s", ev.mode.c_str(), ev.val_str.c_str());
        if (st.wsp.cfg.enabled) {
            printf(" · Model-WSP: %llu edits (EMA %.2f nats)",
                   (unsigned long long)st.wsp.edits_applied, st.wsp.ema_surprise);
        }
        printf("]\n");
    };

    if (interactive) {
        auto st = init_wsp_state();
        bool first_turn = true;
        printf("Interactive O(1) Pure-RNN Chat (type 'exit' to quit, 'clear' to reset state):\n");
        std::string line;
        while (true) {
            printf("\nYou> ");
            fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "exit" || line == "quit") break;
            if (line == "clear") { st = init_wsp_state(); first_turn = true; printf("[O(1) state reset]\n"); continue; }
            if (line.empty()) continue;
            printf("Dice> ");
            run_once(line, st, true, first_turn);
            first_turn = false;
            if (is_chatml) {
                if (st.wsp.cfg.enabled) model.set_wsp_adapting(st, false);
                model.step(h.im_end_id, st, nullptr, false, nullptr, num_loops);
                for (int32_t nl : model.tokenizer().encode("\n")) model.step(nl, st, nullptr, false, nullptr, num_loops);
            }
        }
        if (st.wsp.cfg.enabled && !wsp_save_path.empty()) {
            if (model.save_wsp_patch(st, wsp_save_path)) {
                printf("[WSP] Saved sidecar patch to %s\n", wsp_save_path.c_str());
            }
        }
        return 0;
    }

    if (prompt.empty()) prompt = "Who are you?";
    auto st = init_wsp_state();
    run_once(prompt, st, false, true);
    if (st.wsp.cfg.enabled && !wsp_save_path.empty()) {
        if (model.save_wsp_patch(st, wsp_save_path)) {
            printf("[WSP] Saved sidecar patch to %s\n", wsp_save_path.c_str());
        }
    }
    return 0;
}
