#include "dicernn/vm_expert.hpp"
#include "dicernn/ops.h"

#include <algorithm>
#include <cstring>

namespace dicernn {

namespace {

inline int argmax_f(const float* x, int n) {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > bv) { bv = x[i]; best = i; }
    }
    return best;
}

} // namespace

VMExpert::VMExpert(int d_model, int n_digits, int max_cycles, const VMExpertWeights& w)
    : d_model_(d_model), n_digits_(n_digits), max_cycles_(max_cycles), alu_(n_digits), w_(w) {
    for (int i = 0; i < VM_CONST_CAP; ++i) init_k_[i] = alu_.zero_reg();
    init_k_[0] = alu_.from_int64(0);
    init_k_[1] = alu_.from_int64(1);
    init_k_[2] = alu_.from_int64(2);
}

VMState VMExpert::init_state() const {
    VMState st{};
    memset(&st, 0, sizeof(st));
    for (int i = 0; i < VM_NUM_REGS; ++i) st.regs[i] = alu_.zero_reg();
    for (int i = 0; i < VM_CONST_CAP; ++i) st.consts[i] = init_k_[i];
    st.const_ptr = VM_LIT_BASE;
    st.read_reg = alu_.zero_reg();
    st.read_phase[0] = 1.0f;
    st.last_mode[VM_NOP] = 1.0f;
    return st;
}

int VMExpert::resolve_src_slot(int src_id, int cur_lit_k, int prev_lit_k) {
    if (src_id >= 0 && src_id < 10) return src_id;
    if (src_id == VM_SRC_TMP) return VM_REG_TMP;
    if (src_id == VM_SRC_C0)  return VM_NUM_REGS + 0;
    if (src_id == VM_SRC_C1)  return VM_NUM_REGS + 1;
    if (src_id == VM_SRC_C2)  return VM_NUM_REGS + 2;
    if (src_id == VM_SRC_L_PREV) return VM_NUM_REGS + prev_lit_k;
    if (src_id == VM_SRC_L_CUR)  return VM_NUM_REGS + cur_lit_k;
    return VM_NUM_REGS + 0;
}

void VMExpert::extract_ctx(const VMState& st, float ctx[VM_CTX_DIM]) const {
    memset(ctx, 0, VM_CTX_DIM * sizeof(float));
    ctx[0] = st.vm_active;
    ctx[1] = std::max(0.0f, std::min(1.0f, (float)st.prog_len / (float)VM_PROG_CAP));
    int cfd = std::max(0, std::min(4, st.cf_depth));
    ctx[2 + cfd] = 1.0f;
    int top_kind = (st.cf_depth > 0) ? st.cf_stack[st.cf_depth - 1][0] : CF_NONE;
    top_kind = std::max(0, std::min(4, top_kind));
    ctx[7 + top_kind] = 1.0f;
    memcpy(ctx + 12, st.last_mode, VM_NUM_MODES * sizeof(float));
    memcpy(ctx + 25, st.last_dst,  VM_NUM_DSTS  * sizeof(float));
    memcpy(ctx + 36, st.read_phase, 3 * sizeof(float));
    ctx[39] = st.read_done;
    ctx[40] = st.imm_active;
    ctx[41] = st.pending_neg;
}

void VMExpert::pop_and_close_frame(VMState& st) const {
    if (st.cf_depth <= 0) return;
    st.cf_depth -= 1;
    int kind     = st.cf_stack[st.cf_depth][0];
    int start_pc = st.cf_stack[st.cf_depth][1];
    int patch_pc = st.cf_stack[st.cf_depth][2];
    int loop_var = st.cf_stack[st.cf_depth][3];
    memset(st.cf_stack[st.cf_depth], 0, 4 * sizeof(int));

    if (kind == CF_IF || kind == CF_ELSE) {
        if (patch_pc >= 0 && patch_pc < VM_PROG_CAP) st.prog[patch_pc][5] = st.prog_len;
    } else if (kind == CF_WHILE) {
        if (st.prog_len < VM_PROG_CAP) {
            int p = st.prog_len++;
            st.prog[p][0] = BC_JMP; st.prog[p][1] = 0; st.prog[p][2] = 0;
            st.prog[p][3] = 0; st.prog[p][4] = 0; st.prog[p][5] = start_pc;
        }
        if (patch_pc >= 0 && patch_pc < VM_PROG_CAP) st.prog[patch_pc][5] = st.prog_len;
    } else if (kind == CF_FOR) {
        if (st.prog_len < VM_PROG_CAP) {
            int p = st.prog_len++;
            st.prog[p][0] = BC_ALU; st.prog[p][1] = loop_var; st.prog[p][2] = loop_var;
            st.prog[p][3] = ALU_OP_ADD; st.prog[p][4] = VM_NUM_REGS + 1; st.prog[p][5] = 0;
        }
        if (st.prog_len < VM_PROG_CAP) {
            int p = st.prog_len++;
            st.prog[p][0] = BC_JMP; st.prog[p][1] = 0; st.prog[p][2] = 0;
            st.prog[p][3] = 0; st.prog[p][4] = 0; st.prog[p][5] = start_pc;
        }
        if (patch_pc >= 0 && patch_pc < VM_PROG_CAP) st.prog[patch_pc][5] = st.prog_len;
    }
}

bool VMExpert::alu_compare(int cmp_id, const Base10Reg& a, const Base10Reg& b) const {
    Base10Reg diff = alu_.sub_signed(a, b);
    bool is_zero = alu_.is_zero_mag(diff) > 0.5f;
    bool is_neg  = (diff.s[1] > 0.5f) && !is_zero;
    bool is_pos  = (diff.s[0] > 0.5f) && !is_zero;
    switch (cmp_id) {
        case CMP_LT: return is_neg;
        case CMP_LE: return is_neg || is_zero;
        case CMP_EQ: return is_zero;
        case CMP_NE: return !is_zero;
        case CMP_GT: return is_pos;
        case CMP_GE: return is_pos || is_zero;
        default:     return false;
    }
}

Base10Reg VMExpert::execute_program(const VMState& st, int* out_cycles) const {
    Base10Reg vals[VM_TOTAL_VAL_SLOTS];
    for (int i = 0; i < VM_NUM_REGS; ++i) vals[i] = alu_.zero_reg();
    for (int i = 0; i < VM_CONST_CAP; ++i) vals[VM_NUM_REGS + i] = st.consts[i];

    int pc = 0;
    int halt_slot = 0;
    int cycles = 0;
    while (pc >= 0 && pc < st.prog_len && cycles < max_cycles_) {
        const int* ins = st.prog[pc];
        int bc_op = ins[0], ds = ins[1], p1 = ins[2], aux = ins[3], p2 = ins[4], tgt = ins[5];
        ++cycles;
        if (bc_op == BC_MOV) {
            if (ds >= 0 && ds < VM_NUM_REGS && p1 >= 0 && p1 < VM_TOTAL_VAL_SLOTS) vals[ds] = vals[p1];
            ++pc;
        } else if (bc_op == BC_ALU) {
            if (ds >= 0 && ds < VM_NUM_REGS && p1 >= 0 && p1 < VM_TOTAL_VAL_SLOTS && p2 >= 0 && p2 < VM_TOTAL_VAL_SLOTS) {
                vals[ds] = alu_.execute(aux, vals[p1], vals[p2]);
            }
            ++pc;
        } else if (bc_op == BC_JFALSE) {
            if (p1 >= 0 && p1 < VM_TOTAL_VAL_SLOTS && p2 >= 0 && p2 < VM_TOTAL_VAL_SLOTS) {
                bool cond = alu_compare(aux, vals[p1], vals[p2]);
                pc = cond ? (pc + 1) : tgt;
            } else {
                pc = tgt;
            }
        } else if (bc_op == BC_JMP) {
            pc = tgt;
        } else if (bc_op == BC_HALT) {
            halt_slot = (p1 >= 0 && p1 < VM_TOTAL_VAL_SLOTS) ? p1 : 0;
            break;
        } else {
            ++pc;
        }
    }
    if (out_cycles) *out_cycles = cycles;
    return vals[halt_slot];
}

void VMExpert::step(
    const float* h_t,
    VMState&     st,
    bool         reset,
    float*       delta_out,
    std::vector<ExpertEvent>* trace_log
) const {
    if (reset) st = init_state();

    float ctx_before[VM_CTX_DIM];
    extract_ctx(st, ctx_before);

    const int rd = w_.router_dim;
    std::vector<float> r_pre(rd), r_c(rd), rh(rd);
    dicernn_gemv_f32_rows(h_t, w_.r_wh_w, w_.r_wh_b, r_pre.data(), d_model_, 0, rd);
    dicernn_gemv_f32_rows(ctx_before, w_.r_wc_w, nullptr, r_c.data(), VM_CTX_DIM, 0, rd);
    for (int i = 0; i < rd; ++i) r_pre[i] += r_c[i];
    dicernn_silu_inplace(r_pre.data(), rd);
    dicernn_layernorm(r_pre.data(), w_.r_norm_w, w_.r_norm_b, rh.data(), rd, 1e-5f);

    float inst[VM_INST_DIM];
    dicernn_gemv_f32_rows(rh.data(), w_.r_inst_w, w_.r_inst_b, inst, rd, 0, VM_INST_DIM);

    const float* mode_lg = inst + 0;
    const float* dig_lg  = inst + 13;
    const float* op_lg   = inst + 23;
    const float* cmp_lg  = inst + 28;
    const float* s1_lg   = inst + 34;
    const float* s2_lg   = inst + 50;
    const float* ds_lg   = inst + 66;

    int m = argmax_f(mode_lg, VM_NUM_MODES);
    float sym_t[NUM_READ_SYMS] = {0};

    if (m != VM_NOP) {
        int dig = argmax_f(dig_lg, 10);
        int op  = argmax_f(op_lg, ALU_NUM_OPS);
        int cmp = argmax_f(cmp_lg, VM_NUM_CMPS);
        int s1  = argmax_f(s1_lg, VM_NUM_SRCS);
        int s2  = argmax_f(s2_lg, VM_NUM_SRCS);
        int ds  = argmax_f(ds_lg, VM_NUM_DSTS);

        st.vm_active = 1.0f;
        memset(st.last_mode, 0, sizeof(st.last_mode));
        st.last_mode[m] = 1.0f;

        if (m == VM_IMM_NEG) {
            st.pending_neg = 1.0f;
            st.imm_active  = 1.0f;
        } else if (m == VM_IMM_NEW) {
            int k_slot = std::max(VM_LIT_BASE, std::min(VM_CONST_CAP - 1, st.const_ptr));
            st.prev_lit_k = st.cur_lit_k;
            st.cur_lit_k  = k_slot;
            st.const_ptr  = std::min(k_slot + 1, VM_CONST_CAP - 1);
            Base10Reg fresh = alu_.zero_reg();
            fresh.d[0] = 0.0f;
            fresh.d[dig] = 1.0f;
            if (st.pending_neg > 0.5f && dig != 0) { fresh.s[0] = 0.0f; fresh.s[1] = 1.0f; }
            st.consts[k_slot] = fresh;
            st.pending_neg = 0.0f;
            st.imm_active  = 1.0f;
        } else if (m == VM_IMM_SAME) {
            int k_slot = std::max(VM_LIT_BASE, std::min(VM_CONST_CAP - 1, st.cur_lit_k));
            float dig_oh[10] = {0};
            dig_oh[dig] = 1.0f;
            st.consts[k_slot] = alu_.shift_left_push(st.consts[k_slot], dig_oh);
            alu_.sanitize_zero_sign(st.consts[k_slot]);
            st.imm_active = 1.0f;
        } else if (m == VM_EMIT_MOV) {
            int p1 = resolve_src_slot(s1, st.cur_lit_k, st.prev_lit_k);
            if (st.prog_len < VM_PROG_CAP) {
                int p = st.prog_len++;
                st.prog[p][0] = BC_MOV; st.prog[p][1] = ds; st.prog[p][2] = p1;
                st.prog[p][3] = 0; st.prog[p][4] = 0; st.prog[p][5] = 0;
            }
            memset(st.last_dst, 0, sizeof(st.last_dst));
            st.last_dst[ds] = 1.0f;
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_EMIT_ALU) {
            int p1 = resolve_src_slot(s1, st.cur_lit_k, st.prev_lit_k);
            int p2 = resolve_src_slot(s2, st.cur_lit_k, st.prev_lit_k);
            if (st.prog_len < VM_PROG_CAP) {
                int p = st.prog_len++;
                st.prog[p][0] = BC_ALU; st.prog[p][1] = ds; st.prog[p][2] = p1;
                st.prog[p][3] = op; st.prog[p][4] = p2; st.prog[p][5] = 0;
            }
            memset(st.last_dst, 0, sizeof(st.last_dst));
            st.last_dst[ds] = 1.0f;
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_FOR_BEGIN) {
            int p1 = resolve_src_slot(s1, st.cur_lit_k, st.prev_lit_k);
            int p2 = resolve_src_slot(s2, st.cur_lit_k, st.prev_lit_k);
            if (st.prog_len + 1 < VM_PROG_CAP && st.cf_depth < VM_CF_DEPTH) {
                int p0 = st.prog_len++;
                st.prog[p0][0] = BC_MOV; st.prog[p0][1] = ds; st.prog[p0][2] = p1;
                st.prog[p0][3] = 0; st.prog[p0][4] = 0; st.prog[p0][5] = 0;
                int start_pc = st.prog_len++;
                st.prog[start_pc][0] = BC_JFALSE; st.prog[start_pc][1] = 0; st.prog[start_pc][2] = ds;
                st.prog[start_pc][3] = CMP_LT; st.prog[start_pc][4] = p2; st.prog[start_pc][5] = 0;
                int c = st.cf_depth++;
                st.cf_stack[c][0] = CF_FOR; st.cf_stack[c][1] = start_pc; st.cf_stack[c][2] = start_pc; st.cf_stack[c][3] = ds;
            }
            memset(st.last_dst, 0, sizeof(st.last_dst));
            st.last_dst[ds] = 1.0f;
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_WHILE_BEGIN) {
            int p1 = resolve_src_slot(s1, st.cur_lit_k, st.prev_lit_k);
            int p2 = resolve_src_slot(s2, st.cur_lit_k, st.prev_lit_k);
            if (st.prog_len < VM_PROG_CAP && st.cf_depth < VM_CF_DEPTH) {
                int patch_pc = st.prog_len++;
                int start_pc = (p1 == VM_REG_TMP && patch_pc > 0) ? (patch_pc - 1) : patch_pc;
                st.prog[patch_pc][0] = BC_JFALSE; st.prog[patch_pc][1] = 0; st.prog[patch_pc][2] = p1;
                st.prog[patch_pc][3] = cmp; st.prog[patch_pc][4] = p2; st.prog[patch_pc][5] = 0;
                int c = st.cf_depth++;
                st.cf_stack[c][0] = CF_WHILE; st.cf_stack[c][1] = start_pc; st.cf_stack[c][2] = patch_pc; st.cf_stack[c][3] = 0;
            }
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_IF_BEGIN) {
            int p1 = resolve_src_slot(s1, st.cur_lit_k, st.prev_lit_k);
            int p2 = resolve_src_slot(s2, st.cur_lit_k, st.prev_lit_k);
            if (st.prog_len < VM_PROG_CAP && st.cf_depth < VM_CF_DEPTH) {
                int start_pc = st.prog_len++;
                st.prog[start_pc][0] = BC_JFALSE; st.prog[start_pc][1] = 0; st.prog[start_pc][2] = p1;
                st.prog[start_pc][3] = cmp; st.prog[start_pc][4] = p2; st.prog[start_pc][5] = 0;
                int c = st.cf_depth++;
                st.cf_stack[c][0] = CF_IF; st.cf_stack[c][1] = start_pc; st.cf_stack[c][2] = start_pc; st.cf_stack[c][3] = 0;
            }
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_ELSE) {
            if (st.cf_depth > 0 && st.prog_len < VM_PROG_CAP && st.cf_stack[st.cf_depth - 1][0] == CF_IF) {
                int if_patch = st.cf_stack[st.cf_depth - 1][2];
                int jmp_pc = st.prog_len++;
                st.prog[jmp_pc][0] = BC_JMP; st.prog[jmp_pc][1] = 0; st.prog[jmp_pc][2] = 0;
                st.prog[jmp_pc][3] = 0; st.prog[jmp_pc][4] = 0; st.prog[jmp_pc][5] = 0;
                if (if_patch >= 0 && if_patch < VM_PROG_CAP) st.prog[if_patch][5] = st.prog_len;
                st.cf_stack[st.cf_depth - 1][0] = CF_ELSE;
                st.cf_stack[st.cf_depth - 1][1] = jmp_pc;
                st.cf_stack[st.cf_depth - 1][2] = jmp_pc;
                st.cf_stack[st.cf_depth - 1][3] = 0;
            }
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_END_BLOCK) {
            pop_and_close_frame(st);
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
        } else if (m == VM_RUN_READ) {
            int p1 = resolve_src_slot(s1, st.cur_lit_k, st.prev_lit_k);
            while (st.cf_depth > 0) pop_and_close_frame(st);
            if (st.prog_len < VM_PROG_CAP) {
                int p = st.prog_len++;
                st.prog[p][0] = BC_HALT; st.prog[p][1] = 0; st.prog[p][2] = p1;
                st.prog[p][3] = 0; st.prog[p][4] = 0; st.prog[p][5] = 0;
            }
            int cycles = 0;
            Base10Reg res = execute_program(st, &cycles);
            st.read_reg = res;
            alu_.prime_readout_ptr(res, st.read_ptr);
            st.read_phase[0] = 0.0f; st.read_phase[1] = 0.0f; st.read_phase[2] = 1.0f;
            st.read_done = 0.0f;
            sym_t[SYM_POS_SPACE] = res.s[0];
            sym_t[SYM_NEG_MINUS] = res.s[1];
            st.imm_active = 0.0f; st.pending_neg = 0.0f;
            if (trace_log) {
                trace_log->push_back(ExpertEvent{
                    "VM_RUN_READ",
                    "VM(" + std::to_string(st.prog_len) + " ops, " + std::to_string(cycles) + " cycles)",
                    alu_.to_decimal_string(res)
                });
            }
        } else if (m == VM_READ_NEXT) {
            float rp_sum = 0.0f;
            int rp_idx = -1;
            for (int i = 0; i < n_digits_; ++i) {
                rp_sum += st.read_ptr[i];
                if (st.read_ptr[i] > 0.5f) rp_idx = i;
            }
            if (rp_sum > 0.5f && rp_idx >= 0) {
                memcpy(sym_t, &st.read_reg.d[rp_idx * 10], 10 * sizeof(float));
                for (int i = 0; i < n_digits_ - 1; ++i) st.read_ptr[i] = st.read_ptr[i + 1];
                st.read_ptr[n_digits_ - 1] = 0.0f;
                float nxt_sum = 0.0f;
                for (int i = 0; i < n_digits_; ++i) nxt_sum += st.read_ptr[i];
                st.read_done = (nxt_sum < 0.5f) ? 1.0f : 0.0f;
            } else {
                sym_t[SYM_DONE] = 1.0f;
                st.read_done = 1.0f;
                st.read_phase[0] = 1.0f; st.read_phase[1] = 0.0f; st.read_phase[2] = 0.0f;
            }
        }
    }

    /* _project_output: exact MoE gating */
    float ctx_after[VM_CTX_DIM];
    extract_ctx(st, ctx_after);
    float p_m[VM_NUM_MODES];
    dicernn_softmax(mode_lg, p_m, VM_NUM_MODES);
    float g_read = p_m[VM_RUN_READ] + p_m[VM_READ_NEXT];
    float state_active = std::max(0.0f, std::min(1.0f, ctx_after[0]));
    float g_ctx = std::max(state_active, 1.0f - p_m[VM_NOP]);

    std::vector<float> d_ctx(d_model_), d_rd(d_model_);
    dicernn_gemv_f32_rows(ctx_after, w_.ctx_out_w,  nullptr, d_ctx.data(), VM_CTX_DIM,    0, d_model_);
    dicernn_gemv_f32_rows(sym_t,     w_.read_out_w, nullptr, d_rd.data(),  NUM_READ_SYMS, 0, d_model_);
    for (int i = 0; i < d_model_; ++i) {
        delta_out[i] = g_ctx * d_ctx[i] + g_read * d_rd[i];
    }
}

} // namespace dicernn
