#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace dicernn {

/* CalcExpert micro-op constants (exact match to models/neural_alu.py) */
constexpr int CALC_MODE_NOP             = 0;
constexpr int CALC_MODE_PUSH_NEW        = 1;
constexpr int CALC_MODE_PUSH_SAME       = 2;
constexpr int CALC_MODE_EXEC_SILENT     = 3;
constexpr int CALC_MODE_EXEC_READ       = 4;
constexpr int CALC_MODE_READ_NEXT       = 5;
constexpr int CALC_MODE_STACK_DIG_NEW   = 6;
constexpr int CALC_MODE_STACK_DIG_SAME  = 7;
constexpr int CALC_MODE_STACK_OP        = 8;
constexpr int CALC_MODE_WORD_REG_NEW    = 9;
constexpr int CALC_MODE_WORD_REG_CONT   = 10;
constexpr int CALC_MODE_WORD_STACK_NEW  = 11;
constexpr int CALC_MODE_WORD_STACK_CONT = 12;
constexpr int CALC_NUM_MODES            = 13;

constexpr int ALU_OP_ADD = 0;
constexpr int ALU_OP_SUB = 1;
constexpr int ALU_OP_MUL = 2;
constexpr int ALU_OP_DIV = 3;
constexpr int ALU_OP_MOD = 4;
constexpr int ALU_NUM_OPS = 5;

constexpr int SOP_ADD        = 0;
constexpr int SOP_SUB        = 1;
constexpr int SOP_MUL        = 2;
constexpr int SOP_DIV        = 3;
constexpr int SOP_MOD        = 4;
constexpr int SOP_LPAREN     = 5;
constexpr int SOP_RPAREN     = 6;
constexpr int SOP_FLUSH_READ = 7;
constexpr int SOP_CLEAR      = 8;
constexpr int NUM_STACK_OPS  = 9;

constexpr int WOP_UNIT        = 0;
constexpr int WOP_TEEN        = 1;
constexpr int WOP_TEN         = 2;
constexpr int WOP_PROMOTE_TEN = 3;
constexpr int WOP_HUNDRED     = 4;
constexpr int WOP_THOUSAND    = 5;
constexpr int WOP_MILLION     = 6;
constexpr int WOP_BILLION     = 7;
constexpr int NUM_WORD_OPS    = 8;

constexpr int CALC_NUM_SLOTS        = 16;
constexpr int CALC_NUM_IN_REGS      = 8;
constexpr int CALC_NUM_WRITABLE     = 12;
constexpr int CALC_REG_CONST_1      = 12;
constexpr int CALC_REG_CONST_2      = 13;
constexpr int CALC_REG_CONST_3      = 14;
constexpr int CALC_REG_CONST_100    = 15;
constexpr int CALC_STACK_DEPTH      = 16;

constexpr int SYM_POS_SPACE = 10;
constexpr int SYM_NEG_MINUS = 11;
constexpr int SYM_DONE      = 12;
constexpr int NUM_READ_SYMS = 13;

constexpr int CALC_CTX_DIM  = 39;
constexpr int CALC_MAX_DIG  = 24;

/* 24-digit one-hot signed register: d[pos*10 + digit], s[0]=pos, s[1]=neg */
struct Base10Reg {
    float d[CALC_MAX_DIG * 10];
    float s[2];
};

struct ExpertEvent {
    std::string mode;
    std::string expr;
    std::string val_str; /* Exact signed decimal string (supports full 24 digits!) */
};

/* --------------------------------------------------------------------------
 * Compiled 42,030-Weight Pure Linear+ReLU 24-Digit Base-10 ALU
 * -------------------------------------------------------------------------- */
class Base10LinearALU {
public:
    explicit Base10LinearALU(int n_digits = 24);

    int n_digits() const { return n_digits_; }

    Base10Reg zero_reg() const;
    Base10Reg from_int64(int64_t val) const;
    std::string to_decimal_string(const Base10Reg& r) const;
    float is_zero_mag(const Base10Reg& r) const;
    void sanitize_zero_sign(Base10Reg& r) const;

    Base10Reg shift_left_push(const Base10Reg& r, const float digit_oh[10]) const;
    Base10Reg shift_left_k(const Base10Reg& r, int k) const;

    Base10Reg ripple_add(const Base10Reg& a, const Base10Reg& b) const;
    Base10Reg ripple_sub(const Base10Reg& a, const Base10Reg& b, float& borrow_out) const;

    Base10Reg add_signed(const Base10Reg& a, const Base10Reg& b) const;
    Base10Reg sub_signed(const Base10Reg& a, const Base10Reg& b) const;
    Base10Reg mul_signed(const Base10Reg& a, const Base10Reg& b) const;
    void      divmod_signed(const Base10Reg& a, const Base10Reg& b, Base10Reg& quot, Base10Reg& rem) const;
    Base10Reg execute(int op_id, const Base10Reg& a, const Base10Reg& b) const;

    void prime_readout_ptr(const Base10Reg& r, float ptr_out[CALC_MAX_DIG]) const;

    static constexpr float OP_PREC[6] = {1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 0.0f};

private:
    int n_digits_;
    /* Compiled exact Linear + ReLU weights (identical to Base10LinearALU in Python) */
    std::vector<float> add_w1_, add_b1_, add_w2_;     /* [60x22], [60], [12x60] */
    std::vector<float> sub_w1_, sub_b1_, sub_w2_;     /* [60x22], [60], [12x60] */
    std::vector<float> mul_and_w_, mul_and_b_;        /* [100x20], [100] */
    std::vector<float> mul_w1_, mul_b1_, mul_w2_;     /* [270x110], [270], [20x270] */
    std::vector<float> oh10_w1_, oh10_b1_, oh10_w2_;  /* [30x1], [30], [10x30] */
};

/* --------------------------------------------------------------------------
 * CalcExpert (Layer-k Weight-Space MoE Calculator Expert)
 * -------------------------------------------------------------------------- */
struct CalcState {
    Base10Reg mem[CALC_NUM_SLOTS];
    int       val_depth = 0;
    float     op_st[CALC_STACK_DEPTH][6];
    int       op_depth = 0;
    Base10Reg word_hi;
    Base10Reg word_lo;
    float     in_ptr[CALC_NUM_IN_REGS];
    float     exec_step[8];
    float     last_op[ALU_NUM_OPS];
    float     last_dst[CALC_NUM_WRITABLE];
    Base10Reg read_reg;
    float     read_ptr[CALC_MAX_DIG];
    float     read_phase[3];
    float     read_done = 0.0f;
    float     stack_active = 0.0f;
    float     word_active = 0.0f;
};

struct CalcExpertWeights {
    int d_model = 0;
    int router_dim = 256;
    int inst_total = 0; /* 89 (or 88 for legacy without SOP_CLEAR) */
    const float* r_wh_w = nullptr;     /* [router_dim, d_model] */
    const float* r_wh_b = nullptr;     /* [router_dim] */
    const float* r_wc_w = nullptr;     /* [router_dim, 39] */
    const float* r_norm_w = nullptr;   /* [router_dim] */
    const float* r_norm_b = nullptr;   /* [router_dim] */
    const float* r_inst_w = nullptr;   /* [inst_total, router_dim] */
    const float* r_inst_b = nullptr;   /* [inst_total] */
    const float* ctx_out_w = nullptr;  /* [d_model, 39] */
    const float* read_out_w = nullptr; /* [d_model, 13] */
};

class CalcExpert {
public:
    CalcExpert(int d_model, int n_digits, const CalcExpertWeights& w);

    CalcState init_state() const;
    bool is_reading(const CalcState& st) const { return st.read_phase[2] > 0.5f; }

    /* Run 1 token step: reads h_t[d_model], updates st in-place, writes delta[d_model] */
    void step(
        const float* h_t,
        CalcState&   st,
        bool         reset,
        float*       delta_out,
        std::vector<ExpertEvent>* trace_log = nullptr
    ) const;

    const Base10LinearALU& alu() const { return alu_; }

private:
    void extract_ctx(const CalcState& st, float ctx[CALC_CTX_DIM]) const;
    void stack_reduce(CalcState& st) const;
    void apply_word_primitive(const Base10Reg& hi, const Base10Reg& lo, int wop, int dig,
                              Base10Reg& new_hi, Base10Reg& new_lo, Base10Reg& out_val) const;
    void prime_read(CalcState& st, const Base10Reg& r, float read_sym[NUM_READ_SYMS]) const;

    int d_model_;
    int n_digits_;
    Base10LinearALU alu_;
    CalcExpertWeights w_;
    Base10Reg init_mem_[CALC_NUM_SLOTS];
    Base10Reg word_delta_[4][10];
    Base10Reg one_reg_;
};

} // namespace dicernn
