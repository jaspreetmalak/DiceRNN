#pragma once

#include <cstdint>
#include <vector>

#include "dicernn/alu_expert.hpp"

namespace dicernn {

/* VMRouter micro-op constants (exact match to models/vm_expert.py) */
constexpr int VM_NOP         = 0;
constexpr int VM_IMM_NEW     = 1;
constexpr int VM_IMM_SAME    = 2;
constexpr int VM_IMM_NEG     = 3;
constexpr int VM_EMIT_MOV    = 4;
constexpr int VM_EMIT_ALU    = 5;
constexpr int VM_FOR_BEGIN   = 6;
constexpr int VM_WHILE_BEGIN = 7;
constexpr int VM_IF_BEGIN    = 8;
constexpr int VM_ELSE        = 9;
constexpr int VM_END_BLOCK   = 10;
constexpr int VM_RUN_READ    = 11;
constexpr int VM_READ_NEXT   = 12;
constexpr int VM_NUM_MODES   = 13;

constexpr int CMP_LT = 0;
constexpr int CMP_LE = 1;
constexpr int CMP_EQ = 2;
constexpr int CMP_NE = 3;
constexpr int CMP_GT = 4;
constexpr int CMP_GE = 5;
constexpr int VM_NUM_CMPS = 6;

constexpr int VM_NUM_REGS        = 11;
constexpr int VM_REG_TMP         = 10;
constexpr int VM_NUM_DSTS        = 11;
constexpr int VM_SRC_C0          = 10;
constexpr int VM_SRC_C1          = 11;
constexpr int VM_SRC_C2          = 12;
constexpr int VM_SRC_L_PREV      = 13;
constexpr int VM_SRC_L_CUR       = 14;
constexpr int VM_SRC_TMP         = 15;
constexpr int VM_NUM_SRCS        = 16;
constexpr int VM_CONST_CAP       = 16;
constexpr int VM_LIT_BASE        = 3;
constexpr int VM_TOTAL_VAL_SLOTS = VM_NUM_REGS + VM_CONST_CAP; /* 27 */

constexpr int BC_NOP    = 0;
constexpr int BC_MOV    = 1;
constexpr int BC_ALU    = 2;
constexpr int BC_JFALSE = 3;
constexpr int BC_JMP    = 4;
constexpr int BC_HALT   = 5;
constexpr int VM_PROG_CAP = 32;

constexpr int CF_NONE  = 0;
constexpr int CF_IF    = 1;
constexpr int CF_ELSE  = 2;
constexpr int CF_WHILE = 3;
constexpr int CF_FOR   = 4;
constexpr int VM_CF_DEPTH = 8;

constexpr int VM_CTX_DIM  = 42;
constexpr int VM_INST_DIM = 77; /* 13 + 10 + 5 + 6 + 16 + 16 + 11 */

struct VMState {
    Base10Reg regs[VM_NUM_REGS];
    Base10Reg consts[VM_CONST_CAP];
    int       prog[VM_PROG_CAP][6];
    int       prog_len = 0;
    int       cf_stack[VM_CF_DEPTH][4]; /* kind, start_pc, patch_pc, loop_var */
    int       cf_depth = 0;
    int       const_ptr = VM_LIT_BASE;
    int       cur_lit_k = 0;
    int       prev_lit_k = 0;
    float     pending_neg = 0.0f;
    float     imm_active = 0.0f;
    Base10Reg read_reg;
    float     read_ptr[CALC_MAX_DIG];
    float     read_phase[3];
    float     read_done = 0.0f;
    float     vm_active = 0.0f;
    float     last_mode[VM_NUM_MODES];
    float     last_dst[VM_NUM_DSTS];
};

struct VMExpertWeights {
    int d_model = 0;
    int router_dim = 256;
    const float* r_wh_w = nullptr;     /* [router_dim, d_model] */
    const float* r_wh_b = nullptr;     /* [router_dim] */
    const float* r_wc_w = nullptr;     /* [router_dim, 42] */
    const float* r_norm_w = nullptr;   /* [router_dim] */
    const float* r_norm_b = nullptr;   /* [router_dim] */
    const float* r_inst_w = nullptr;   /* [77, router_dim] */
    const float* r_inst_b = nullptr;   /* [77] */
    const float* ctx_out_w = nullptr;  /* [d_model, 42] */
    const float* read_out_w = nullptr; /* [d_model, 13] */
};

class VMExpert {
public:
    VMExpert(int d_model, int n_digits, int max_cycles, const VMExpertWeights& w);

    VMState init_state() const;
    bool is_reading(const VMState& st) const { return st.read_phase[2] > 0.5f; }

    /* Execute a compiled VM program directly through Base10LinearALU weights (also exposed for unit tests!) */
    Base10Reg execute_program(const VMState& st, int* out_cycles = nullptr) const;
    bool alu_compare(int cmp_id, const Base10Reg& a, const Base10Reg& b) const;

    void step(
        const float* h_t,
        VMState&     st,
        bool         reset,
        float*       delta_out,
        std::vector<ExpertEvent>* trace_log = nullptr
    ) const;

    const Base10LinearALU& alu() const { return alu_; }

private:
    static int resolve_src_slot(int src_id, int cur_lit_k, int prev_lit_k);
    void extract_ctx(const VMState& st, float ctx[VM_CTX_DIM]) const;
    void pop_and_close_frame(VMState& st) const;

    int d_model_;
    int n_digits_;
    int max_cycles_;
    Base10LinearALU alu_;
    VMExpertWeights w_;
    Base10Reg init_k_[VM_CONST_CAP];
};

} // namespace dicernn
