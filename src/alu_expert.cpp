#include "dicernn/alu_expert.hpp"
#include "dicernn/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace dicernn {

namespace {

inline void compile_triangle_bumps_1d(
    int in_dim,
    const std::vector<float>& w1d,
    float bias_offset,
    int n_vals,
    std::vector<float>& w1_out,
    std::vector<float>& b1_out
) {
    w1_out.assign((size_t)(3 * n_vals) * (size_t)in_dim, 0.0f);
    b1_out.assign((size_t)(3 * n_vals), 0.0f);
    for (int m = 0; m < n_vals; ++m) {
        int base = 3 * m;
        for (int k = 0; k < 3; ++k) {
            memcpy(&w1_out[(size_t)(base + k) * (size_t)in_dim], w1d.data(), (size_t)in_dim * sizeof(float));
        }
        b1_out[base + 0] = bias_offset - (float)(m - 1);
        b1_out[base + 1] = bias_offset - (float)m;
        b1_out[base + 2] = bias_offset - (float)(m + 1);
    }
}

inline int argmax_f(const float* x, int n) {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] > bv) {
            bv = x[i];
            best = i;
        }
    }
    return best;
}

inline void linear_relu_f32(
    const float* x, int in_dim,
    const float* w, const float* b,
    float* y, int out_dim, bool apply_relu
) {
    dicernn_gemv_f32_rows(x, w, b, y, in_dim, 0, out_dim);
    if (apply_relu) {
        for (int i = 0; i < out_dim; ++i) {
            if (y[i] < 0.0f) y[i] = 0.0f;
        }
    }
}

} // namespace

constexpr float Base10LinearALU::OP_PREC[6];

Base10LinearALU::Base10LinearALU(int n_digits) : n_digits_(n_digits) {
    /* 1. Ripple Adder: 22 -> 60 -> 12 */
    std::vector<float> w_add(22, 0.0f);
    for (int d = 0; d < 10; ++d) {
        w_add[d] = (float)d;
        w_add[10 + d] = (float)d;
    }
    w_add[21] = 1.0f;
    compile_triangle_bumps_1d(22, w_add, 0.0f, 20, add_w1_, add_b1_);
    add_w2_.assign(12 * 60, 0.0f);
    for (int m = 0; m < 20; ++m) {
        int base = 3 * m;
        int c_out = m / 10;
        int s_dig = m % 10;
        add_w2_[s_dig * 60 + base + 0] =  1.0f;
        add_w2_[s_dig * 60 + base + 1] = -2.0f;
        add_w2_[s_dig * 60 + base + 2] =  1.0f;
        add_w2_[(10 + c_out) * 60 + base + 0] =  1.0f;
        add_w2_[(10 + c_out) * 60 + base + 1] = -2.0f;
        add_w2_[(10 + c_out) * 60 + base + 2] =  1.0f;
    }

    /* 2. Ripple Subtractor: 22 -> 60 -> 12 */
    std::vector<float> w_sub(22, 0.0f);
    for (int d = 0; d < 10; ++d) {
        w_sub[d] = (float)d;
        w_sub[10 + d] = -(float)d;
    }
    w_sub[21] = -1.0f;
    compile_triangle_bumps_1d(22, w_sub, 10.0f, 20, sub_w1_, sub_b1_);
    sub_w2_.assign(12 * 60, 0.0f);
    for (int idx = 0; idx < 20; ++idx) {
        int base = 3 * idx;
        int val = idx - 10;
        int br_out = (val < 0) ? 1 : 0;
        int d_dig = (val < 0) ? (val + 10) : val;
        sub_w2_[d_dig * 60 + base + 0] =  1.0f;
        sub_w2_[d_dig * 60 + base + 1] = -2.0f;
        sub_w2_[d_dig * 60 + base + 2] =  1.0f;
        sub_w2_[(10 + br_out) * 60 + base + 0] =  1.0f;
        sub_w2_[(10 + br_out) * 60 + base + 1] = -2.0f;
        sub_w2_[(10 + br_out) * 60 + base + 2] =  1.0f;
    }

    /* 3. Digit Multiplier: 20 -> 100 (AND) + 10 carry -> 270 -> 20 */
    mul_and_w_.assign(100 * 20, 0.0f);
    mul_and_b_.assign(100, -1.0f);
    std::vector<float> w_mul(110, 0.0f);
    for (int da = 0; da < 10; ++da) {
        for (int db = 0; db < 10; ++db) {
            int k = 10 * da + db;
            mul_and_w_[k * 20 + da] = 1.0f;
            mul_and_w_[k * 20 + 10 + db] = 1.0f;
            w_mul[k] = (float)(da * db);
        }
    }
    for (int c = 0; c < 10; ++c) w_mul[100 + c] = (float)c;
    compile_triangle_bumps_1d(110, w_mul, 0.0f, 90, mul_w1_, mul_b1_);
    mul_w2_.assign(20 * 270, 0.0f);
    for (int m = 0; m < 90; ++m) {
        int base = 3 * m;
        int c_out = m / 10;
        int p_dig = m % 10;
        mul_w2_[p_dig * 270 + base + 0] =  1.0f;
        mul_w2_[p_dig * 270 + base + 1] = -2.0f;
        mul_w2_[p_dig * 270 + base + 2] =  1.0f;
        mul_w2_[(10 + c_out) * 270 + base + 0] =  1.0f;
        mul_w2_[(10 + c_out) * 270 + base + 1] = -2.0f;
        mul_w2_[(10 + c_out) * 270 + base + 2] =  1.0f;
    }

    /* 4. Quotient Count One-Hot Encoder: 1 -> 30 -> 10 */
    std::vector<float> w_oh(1, 1.0f);
    compile_triangle_bumps_1d(1, w_oh, 0.0f, 10, oh10_w1_, oh10_b1_);
    oh10_w2_.assign(10 * 30, 0.0f);
    for (int m = 0; m < 10; ++m) {
        int base = 3 * m;
        oh10_w2_[m * 30 + base + 0] =  1.0f;
        oh10_w2_[m * 30 + base + 1] = -2.0f;
        oh10_w2_[m * 30 + base + 2] =  1.0f;
    }
}

Base10Reg Base10LinearALU::zero_reg() const {
    Base10Reg r{};
    memset(&r, 0, sizeof(r));
    for (int i = 0; i < n_digits_; ++i) r.d[i * 10 + 0] = 1.0f;
    r.s[0] = 1.0f;
    r.s[1] = 0.0f;
    return r;
}

Base10Reg Base10LinearALU::from_int64(int64_t val) const {
    Base10Reg r = zero_reg();
    if (val < 0) {
        r.s[0] = 0.0f;
        r.s[1] = 1.0f;
    }
    uint64_t rem = (val < 0) ? (uint64_t)(-(val + 1)) + 1ULL : (uint64_t)val;
    for (int i = 0; i < n_digits_ && rem > 0; ++i) {
        int dig = (int)(rem % 10ULL);
        rem /= 10ULL;
        r.d[i * 10 + 0] = 0.0f;
        r.d[i * 10 + dig] = 1.0f;
    }
    sanitize_zero_sign(r);
    return r;
}

std::string Base10LinearALU::to_decimal_string(const Base10Reg& r) const {
    int msd = 0;
    int digs[CALC_MAX_DIG];
    for (int i = 0; i < n_digits_; ++i) {
        digs[i] = argmax_f(&r.d[i * 10], 10);
        if (digs[i] != 0) msd = i;
    }
    std::string s;
    if (r.s[1] > r.s[0] && !(msd == 0 && digs[0] == 0)) s.push_back('-');
    for (int i = msd; i >= 0; --i) s.push_back((char)('0' + digs[i]));
    return s;
}

float Base10LinearALU::is_zero_mag(const Base10Reg& r) const {
    float p = 1.0f;
    for (int i = 0; i < n_digits_; ++i) p *= r.d[i * 10 + 0];
    return p;
}

void Base10LinearALU::sanitize_zero_sign(Base10Reg& r) const {
    float iz = is_zero_mag(r);
    r.s[0] = iz * 1.0f + (1.0f - iz) * r.s[0];
    r.s[1] = (1.0f - iz) * r.s[1];
}

Base10Reg Base10LinearALU::shift_left_push(const Base10Reg& r, const float digit_oh[10]) const {
    Base10Reg out = r;
    for (int i = n_digits_ - 1; i >= 1; --i) {
        memcpy(&out.d[i * 10], &r.d[(i - 1) * 10], 10 * sizeof(float));
    }
    memcpy(&out.d[0], digit_oh, 10 * sizeof(float));
    return out;
}

Base10Reg Base10LinearALU::shift_left_k(const Base10Reg& r, int k) const {
    float zdig[10] = {1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    Base10Reg out = r;
    for (int s = 0; s < k; ++s) out = shift_left_push(out, zdig);
    return out;
}

Base10Reg Base10LinearALU::ripple_add(const Base10Reg& a, const Base10Reg& b) const {
    Base10Reg out = zero_reg();
    float c[2] = {1.0f, 0.0f};
    float in22[22], h60[60], y12[12];
    for (int i = 0; i < n_digits_; ++i) {
        memcpy(in22,      &a.d[i * 10], 10 * sizeof(float));
        memcpy(in22 + 10, &b.d[i * 10], 10 * sizeof(float));
        in22[20] = c[0];
        in22[21] = c[1];
        linear_relu_f32(in22, 22, add_w1_.data(), add_b1_.data(), h60, 60, true);
        linear_relu_f32(h60, 60, add_w2_.data(), nullptr, y12, 12, false);
        memcpy(&out.d[i * 10], y12, 10 * sizeof(float));
        c[0] = y12[10];
        c[1] = y12[11];
    }
    return out;
}

Base10Reg Base10LinearALU::ripple_sub(const Base10Reg& a, const Base10Reg& b, float& borrow_out) const {
    Base10Reg out = zero_reg();
    float br[2] = {1.0f, 0.0f};
    float in22[22], h60[60], y12[12];
    for (int i = 0; i < n_digits_; ++i) {
        memcpy(in22,      &a.d[i * 10], 10 * sizeof(float));
        memcpy(in22 + 10, &b.d[i * 10], 10 * sizeof(float));
        in22[20] = br[0];
        in22[21] = br[1];
        linear_relu_f32(in22, 22, sub_w1_.data(), sub_b1_.data(), h60, 60, true);
        linear_relu_f32(h60, 60, sub_w2_.data(), nullptr, y12, 12, false);
        memcpy(&out.d[i * 10], y12, 10 * sizeof(float));
        br[0] = y12[10];
        br[1] = y12[11];
    }
    borrow_out = br[1];
    return out;
}

Base10Reg Base10LinearALU::add_signed(const Base10Reg& a, const Base10Reg& b) const {
    float same_sign = a.s[0] * b.s[0] + a.s[1] * b.s[1];
    Base10Reg mag_sum = ripple_add(a, b);
    float br_out = 0.0f;
    Base10Reg raw_diff = ripple_sub(a, b, br_out);
    float br_dummy = 0.0f;
    Base10Reg comp_diff = ripple_sub(zero_reg(), raw_diff, br_dummy);

    Base10Reg out = zero_reg();
    for (int i = 0; i < n_digits_ * 10; ++i) {
        float mag_diff = (1.0f - br_out) * raw_diff.d[i] + br_out * comp_diff.d[i];
        out.d[i] = same_sign * mag_sum.d[i] + (1.0f - same_sign) * mag_diff;
    }
    for (int k = 0; k < 2; ++k) {
        float diff_sign = (1.0f - br_out) * a.s[k] + br_out * b.s[k];
        out.s[k] = same_sign * a.s[k] + (1.0f - same_sign) * diff_sign;
    }
    sanitize_zero_sign(out);
    return out;
}

Base10Reg Base10LinearALU::sub_signed(const Base10Reg& a, const Base10Reg& b) const {
    Base10Reg nb = b;
    nb.s[0] = b.s[1];
    nb.s[1] = b.s[0];
    return add_signed(a, nb);
}

Base10Reg Base10LinearALU::mul_signed(const Base10Reg& a, const Base10Reg& b) const {
    Base10Reg acc = zero_reg();
    int max_j = 1;
    for (int j = 0; j < n_digits_; ++j) {
        if ((1.0f - b.d[j * 10 + 0]) > 0.5f) max_j = j + 1;
    }

    float in20[20], and100[100], in110[110], h270[270], y20[20];
    for (int j = 0; j < max_j; ++j) {
        float c[10] = {1.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        Base10Reg part = zero_reg();
        for (int i = 0; i < n_digits_ - j; ++i) {
            memcpy(in20,      &a.d[i * 10], 10 * sizeof(float));
            memcpy(in20 + 10, &b.d[j * 10], 10 * sizeof(float));
            linear_relu_f32(in20, 20, mul_and_w_.data(), mul_and_b_.data(), and100, 100, true);
            memcpy(in110,       and100, 100 * sizeof(float));
            memcpy(in110 + 100, c,       10 * sizeof(float));
            linear_relu_f32(in110, 110, mul_w1_.data(), mul_b1_.data(), h270, 270, true);
            linear_relu_f32(h270, 270, mul_w2_.data(), nullptr, y20, 20, false);
            memcpy(&part.d[(i + j) * 10], y20, 10 * sizeof(float));
            memcpy(c, y20 + 10, 10 * sizeof(float));
        }
        acc = ripple_add(acc, part);
    }

    float same_sign = a.s[0] * b.s[0] + a.s[1] * b.s[1];
    acc.s[0] = same_sign;
    acc.s[1] = 1.0f - same_sign;
    sanitize_zero_sign(acc);
    return acc;
}

void Base10LinearALU::divmod_signed(const Base10Reg& a, const Base10Reg& b, Base10Reg& quot, Base10Reg& rem) const {
    float b_is_zero = is_zero_mag(b);
    Base10Reg one_d = from_int64(1);
    Base10Reg b_safe = zero_reg();
    for (int i = 0; i < n_digits_ * 10; ++i) {
        b_safe.d[i] = b_is_zero * one_d.d[i] + (1.0f - b_is_zero) * b.d[i];
    }

    rem = zero_reg();
    quot = zero_reg();
    int top_pos = 0;
    for (int i = 0; i < n_digits_; ++i) {
        if ((1.0f - a.d[i * 10 + 0]) > 0.5f) top_pos = i;
    }

    float h30[30], qoh[10];
    for (int pos = top_pos; pos >= 0; --pos) {
        rem = shift_left_push(rem, &a.d[pos * 10]);
        float q_cnt = 0.0f;
        for (int s = 0; s < 9; ++s) {
            float br_out = 0.0f;
            Base10Reg diff = ripple_sub(rem, b_safe, br_out);
            float can_sub = 1.0f - br_out;
            for (int k = 0; k < n_digits_ * 10; ++k) {
                rem.d[k] = can_sub * diff.d[k] + (1.0f - can_sub) * rem.d[k];
            }
            q_cnt += can_sub;
        }
        linear_relu_f32(&q_cnt, 1, oh10_w1_.data(), oh10_b1_.data(), h30, 30, true);
        linear_relu_f32(h30, 30, oh10_w2_.data(), nullptr, qoh, 10, false);
        memcpy(&quot.d[pos * 10], qoh, 10 * sizeof(float));
    }

    Base10Reg z = zero_reg();
    for (int i = 0; i < n_digits_ * 10; ++i) {
        quot.d[i] = b_is_zero * z.d[i] + (1.0f - b_is_zero) * quot.d[i];
        rem.d[i]  = b_is_zero * z.d[i] + (1.0f - b_is_zero) * rem.d[i];
    }

    float same_sign = a.s[0] * b.s[0] + a.s[1] * b.s[1];
    quot.s[0] = same_sign;
    quot.s[1] = 1.0f - same_sign;
    sanitize_zero_sign(quot);

    rem.s[0] = a.s[0];
    rem.s[1] = a.s[1];
    sanitize_zero_sign(rem);
}

Base10Reg Base10LinearALU::execute(int op_id, const Base10Reg& a, const Base10Reg& b) const {
    if (op_id == ALU_OP_ADD) return add_signed(a, b);
    if (op_id == ALU_OP_SUB) return sub_signed(a, b);
    if (op_id == ALU_OP_MUL) return mul_signed(a, b);
    Base10Reg q, r;
    divmod_signed(a, b, q, r);
    return (op_id == ALU_OP_DIV) ? q : r;
}

void Base10LinearALU::prime_readout_ptr(const Base10Reg& r, float ptr_out[CALC_MAX_DIG]) const {
    memset(ptr_out, 0, CALC_MAX_DIG * sizeof(float));
    int msd = 0;
    for (int i = 1; i < n_digits_; ++i) {
        if ((1.0f - r.d[i * 10 + 0]) > 0.5f) msd = i;
    }
    ptr_out[msd] = 1.0f;
}

/* --------------------------------------------------------------------------
 * CalcExpert Implementation
 * -------------------------------------------------------------------------- */

CalcExpert::CalcExpert(int d_model, int n_digits, const CalcExpertWeights& w)
    : d_model_(d_model), n_digits_(n_digits), alu_(n_digits), w_(w) {
    for (int i = 0; i < CALC_NUM_SLOTS; ++i) init_mem_[i] = alu_.zero_reg();
    init_mem_[CALC_REG_CONST_1]   = alu_.from_int64(1);
    init_mem_[CALC_REG_CONST_2]   = alu_.from_int64(2);
    init_mem_[CALC_REG_CONST_3]   = alu_.from_int64(3);
    init_mem_[CALC_REG_CONST_100] = alu_.from_int64(100);

    for (int d = 0; d < 10; ++d) {
        word_delta_[WOP_UNIT][d]        = alu_.from_int64(d);
        word_delta_[WOP_TEEN][d]        = alu_.from_int64(10 + d);
        word_delta_[WOP_TEN][d]         = alu_.from_int64(10 * d);
        word_delta_[WOP_PROMOTE_TEN][d] = alu_.from_int64(9 * d);
    }
    one_reg_ = alu_.from_int64(1);
}

CalcState CalcExpert::init_state() const {
    CalcState st{};
    memset(&st, 0, sizeof(st));
    for (int i = 0; i < CALC_NUM_SLOTS; ++i) st.mem[i] = init_mem_[i];
    st.word_hi  = alu_.zero_reg();
    st.word_lo  = alu_.zero_reg();
    st.read_reg = alu_.zero_reg();
    st.read_phase[0] = 1.0f;
    return st;
}

void CalcExpert::extract_ctx(const CalcState& st, float ctx[CALC_CTX_DIM]) const {
    int p = 0;
    memcpy(ctx + p, st.in_ptr,      8 * sizeof(float)); p += 8;
    memcpy(ctx + p, st.exec_step,   8 * sizeof(float)); p += 8;
    memcpy(ctx + p, st.last_op,     5 * sizeof(float)); p += 5;
    memcpy(ctx + p, st.last_dst,   12 * sizeof(float)); p += 12;
    memcpy(ctx + p, st.read_phase,  3 * sizeof(float)); p += 3;
    ctx[p++] = st.read_done;
    ctx[p++] = st.stack_active;
    ctx[p++] = st.word_active;
}

void CalcExpert::stack_reduce(CalcState& st) const {
    if (st.val_depth < 2 || st.op_depth < 1) return;
    int op_top = argmax_f(st.op_st[0], 6);
    if (op_top >= ALU_NUM_OPS) return;
    Base10Reg res = alu_.execute(op_top, st.mem[1], st.mem[0]);
    /* Pop value stack (shift left by 1) and write res to mem[0] */
    for (int i = 0; i < CALC_STACK_DEPTH - 1; ++i) st.mem[i] = st.mem[i + 1];
    st.mem[CALC_STACK_DEPTH - 1] = alu_.zero_reg();
    st.mem[0] = res;
    st.val_depth -= 1;

    /* Pop op stack */
    for (int i = 0; i < CALC_STACK_DEPTH - 1; ++i) {
        memcpy(st.op_st[i], st.op_st[i + 1], 6 * sizeof(float));
    }
    memset(st.op_st[CALC_STACK_DEPTH - 1], 0, 6 * sizeof(float));
    st.op_depth -= 1;
}

void CalcExpert::apply_word_primitive(
    const Base10Reg& hi, const Base10Reg& lo, int wop, int dig,
    Base10Reg& new_hi, Base10Reg& new_lo, Base10Reg& out_val
) const {
    new_hi = hi;
    new_lo = lo;
    int d = std::max(0, std::min(9, dig));
    if (wop < 4) {
        new_lo = alu_.ripple_add(new_lo, word_delta_[wop][d]);
    } else if (wop == WOP_HUNDRED) {
        float iz = alu_.is_zero_mag(new_lo);
        Base10Reg base = alu_.zero_reg();
        for (int i = 0; i < n_digits_ * 10; ++i) base.d[i] = iz * one_reg_.d[i] + (1.0f - iz) * new_lo.d[i];
        new_lo = alu_.shift_left_k(base, 2);
    } else if (wop == WOP_THOUSAND || wop == WOP_MILLION || wop == WOP_BILLION) {
        int k_shift = (wop == WOP_THOUSAND) ? 3 : ((wop == WOP_MILLION) ? 6 : 9);
        float iz = alu_.is_zero_mag(new_lo);
        Base10Reg base = alu_.zero_reg();
        for (int i = 0; i < n_digits_ * 10; ++i) base.d[i] = iz * one_reg_.d[i] + (1.0f - iz) * new_lo.d[i];
        new_hi = alu_.ripple_add(new_hi, alu_.shift_left_k(base, k_shift));
        new_lo = alu_.zero_reg();
    }
    out_val = alu_.ripple_add(new_hi, new_lo);
}

void CalcExpert::prime_read(CalcState& st, const Base10Reg& r, float read_sym[NUM_READ_SYMS]) const {
    st.read_reg = r;
    alu_.prime_readout_ptr(r, st.read_ptr);
    st.read_phase[0] = 0.0f;
    st.read_phase[1] = 0.0f;
    st.read_phase[2] = 1.0f;
    st.read_done = 0.0f;
    memset(read_sym, 0, NUM_READ_SYMS * sizeof(float));
    read_sym[SYM_POS_SPACE] = r.s[0];
    read_sym[SYM_NEG_MINUS] = r.s[1];
}

void CalcExpert::step(
    const float* h_t,
    CalcState&   st,
    bool         reset,
    float*       delta_out,
    std::vector<ExpertEvent>* trace_log
) const {
    if (reset) st = init_state();

    float ctx_before[CALC_CTX_DIM];
    extract_ctx(st, ctx_before);

    /* CalcRouter: rh = LayerNorm(SiLU(w_h(h_t) + w_c(ctx_before))) ; inst = inst_proj(rh) */
    const int rd = w_.router_dim;
    std::vector<float> r_pre(rd), r_c(rd), rh(rd);
    dicernn_gemv_f32_rows(h_t, w_.r_wh_w, w_.r_wh_b, r_pre.data(), d_model_, 0, rd);
    dicernn_gemv_f32_rows(ctx_before, w_.r_wc_w, nullptr, r_c.data(), CALC_CTX_DIM, 0, rd);
    for (int i = 0; i < rd; ++i) r_pre[i] += r_c[i];
    dicernn_silu_inplace(r_pre.data(), rd);
    dicernn_layernorm(r_pre.data(), w_.r_norm_w, w_.r_norm_b, rh.data(), rd, 1e-5f);

    float inst[96] = {0};
    dicernn_gemv_f32_rows(rh.data(), w_.r_inst_w, w_.r_inst_b, inst, rd, 0, w_.inst_total);

    /* Split instruction logits: (13, 10, 5, 16, 16, 12, 9 or 8, 8) */
    const int n_sop = (w_.inst_total == 89) ? 9 : 8;
    const float* mode_lg = inst + 0;
    const float* dig_lg  = inst + 13;
    const float* op_lg   = inst + 23;
    const float* s1_lg   = inst + 28;
    const float* s2_lg   = inst + 44;
    const float* ds_lg   = inst + 60;
    const float* sop_lg  = inst + 72;
    const float* wop_lg  = inst + 72 + n_sop;

    int mode_p = argmax_f(mode_lg, CALC_NUM_MODES);
    int sop_p  = argmax_f(sop_lg, n_sop);

    /* Ironclad empty-stack guard */
    bool empty_flush = (mode_p == CALC_MODE_STACK_OP && sop_p == SOP_FLUSH_READ && st.val_depth <= 0);
    int eff_mode = empty_flush ? CALC_MODE_NOP : mode_p;

    float sym_t[NUM_READ_SYMS] = {0};

    auto advance_in_ptr = [&]() -> int {
        float sum = 0.0f;
        for (int i = 0; i < CALC_NUM_IN_REGS; ++i) sum += st.in_ptr[i];
        if (sum > 0.5f) {
            float nxt[CALC_NUM_IN_REGS] = {0};
            for (int i = 1; i < CALC_NUM_IN_REGS - 1; ++i) nxt[i] = st.in_ptr[i - 1];
            nxt[CALC_NUM_IN_REGS - 1] = st.in_ptr[CALC_NUM_IN_REGS - 2] + st.in_ptr[CALC_NUM_IN_REGS - 1];
            memcpy(st.in_ptr, nxt, sizeof(nxt));
        } else {
            memset(st.in_ptr, 0, sizeof(st.in_ptr));
            st.in_ptr[0] = 1.0f;
        }
        return argmax_f(st.in_ptr, CALC_NUM_IN_REGS);
    };

    if (eff_mode != CALC_MODE_NOP) {
        int dig_p = argmax_f(dig_lg, 10);
        int op_p  = argmax_f(op_lg, ALU_NUM_OPS);
        int s1_p  = argmax_f(s1_lg, CALC_NUM_SLOTS);
        int s2_p  = argmax_f(s2_lg, CALC_NUM_SLOTS);
        int ds_p  = argmax_f(ds_lg, CALC_NUM_WRITABLE);
        int wop_p = argmax_f(wop_lg, NUM_WORD_OPS);

        if (eff_mode == CALC_MODE_PUSH_NEW) {
            int r_slot = advance_in_ptr();
            Base10Reg fresh = alu_.zero_reg();
            fresh.d[0] = 0.0f;
            fresh.d[dig_p] = 1.0f;
            st.mem[r_slot] = fresh;
            st.word_active = 0.0f;
        } else if (eff_mode == CALC_MODE_PUSH_SAME) {
            int r_slot = argmax_f(st.in_ptr, CALC_NUM_IN_REGS);
            float dig_oh[10] = {0};
            dig_oh[dig_p] = 1.0f;
            st.mem[r_slot] = alu_.shift_left_push(st.mem[r_slot], dig_oh);
        } else if (eff_mode == CALC_MODE_EXEC_SILENT || eff_mode == CALC_MODE_EXEC_READ) {
            Base10Reg res = alu_.execute(op_p, st.mem[s1_p], st.mem[s2_p]);
            st.mem[ds_p] = res;
            st.word_active = 0.0f;
            float esum = 0.0f;
            for (int i = 0; i < 8; ++i) esum += st.exec_step[i];
            if (esum > 0.5f) {
                float nxt[8] = {0};
                for (int i = 1; i < 7; ++i) nxt[i] = st.exec_step[i - 1];
                nxt[7] = st.exec_step[6] + st.exec_step[7];
                memcpy(st.exec_step, nxt, sizeof(nxt));
            } else {
                memset(st.exec_step, 0, sizeof(st.exec_step));
                st.exec_step[0] = 1.0f;
            }
            memset(st.last_op, 0, sizeof(st.last_op));
            st.last_op[op_p] = 1.0f;
            memset(st.last_dst, 0, sizeof(st.last_dst));
            st.last_dst[ds_p] = 1.0f;
            if (eff_mode == CALC_MODE_EXEC_READ) prime_read(st, res, sym_t);
            if (trace_log) {
                static const char* op_ch[5] = {"+", "-", "*", "/", "%"};
                trace_log->push_back(ExpertEvent{
                    (eff_mode == CALC_MODE_EXEC_READ) ? "EXEC_READ" : "EXEC_SILENT",
                    "M" + std::to_string(ds_p) + " = M" + std::to_string(s1_p) + " " + op_ch[op_p] + " M" + std::to_string(s2_p),
                    alu_.to_decimal_string(res)
                });
            }
        } else if (eff_mode == CALC_MODE_STACK_DIG_NEW) {
            for (int i = CALC_STACK_DEPTH - 1; i >= 1; --i) st.mem[i] = st.mem[i - 1];
            Base10Reg fresh = alu_.zero_reg();
            fresh.d[0] = 0.0f;
            fresh.d[dig_p] = 1.0f;
            st.mem[0] = fresh;
            st.val_depth = std::min(st.val_depth + 1, CALC_STACK_DEPTH);
            st.stack_active = 1.0f;
            st.word_active = 0.0f;
        } else if (eff_mode == CALC_MODE_STACK_DIG_SAME) {
            float dig_oh[10] = {0};
            dig_oh[dig_p] = 1.0f;
            st.mem[0] = alu_.shift_left_push(st.mem[0], dig_oh);
        } else if (eff_mode == CALC_MODE_STACK_OP) {
            st.word_active = 0.0f;
            if (sop_p == SOP_LPAREN) {
                for (int i = CALC_STACK_DEPTH - 1; i >= 1; --i) memcpy(st.op_st[i], st.op_st[i - 1], 6 * sizeof(float));
                memset(st.op_st[0], 0, 6 * sizeof(float));
                st.op_st[0][SOP_LPAREN] = 1.0f;
                st.op_depth = std::min(st.op_depth + 1, CALC_STACK_DEPTH);
                st.stack_active = 1.0f;
            } else if (sop_p < ALU_NUM_OPS) {
                float in_prec = Base10LinearALU::OP_PREC[sop_p];
                for (int it = 0; it < CALC_STACK_DEPTH; ++it) {
                    if (st.op_depth <= 0 || st.val_depth < 2) break;
                    float top_prec = 0.0f;
                    for (int k = 0; k < 6; ++k) top_prec += st.op_st[0][k] * Base10LinearALU::OP_PREC[k];
                    if (top_prec >= in_prec - 0.1f && top_prec > 0.5f) {
                        stack_reduce(st);
                    } else {
                        break;
                    }
                }
                for (int i = CALC_STACK_DEPTH - 1; i >= 1; --i) memcpy(st.op_st[i], st.op_st[i - 1], 6 * sizeof(float));
                memset(st.op_st[0], 0, 6 * sizeof(float));
                st.op_st[0][sop_p] = 1.0f;
                st.op_depth = std::min(st.op_depth + 1, CALC_STACK_DEPTH);
            } else if (sop_p == SOP_RPAREN) {
                for (int it = 0; it < CALC_STACK_DEPTH; ++it) {
                    if (st.op_depth <= 0 || st.val_depth < 2 || st.op_st[0][SOP_LPAREN] > 0.5f) break;
                    stack_reduce(st);
                }
                if (st.op_depth > 0 && st.op_st[0][SOP_LPAREN] > 0.5f) {
                    for (int i = 0; i < CALC_STACK_DEPTH - 1; ++i) memcpy(st.op_st[i], st.op_st[i + 1], 6 * sizeof(float));
                    memset(st.op_st[CALC_STACK_DEPTH - 1], 0, 6 * sizeof(float));
                    st.op_depth -= 1;
                }
            } else if (sop_p == SOP_FLUSH_READ && st.val_depth > 0) {
                for (int it = 0; it < CALC_STACK_DEPTH; ++it) {
                    if (st.op_depth <= 0 || st.val_depth < 2) break;
                    if (st.op_st[0][SOP_LPAREN] > 0.5f) {
                        for (int i = 0; i < CALC_STACK_DEPTH - 1; ++i) memcpy(st.op_st[i], st.op_st[i + 1], 6 * sizeof(float));
                        memset(st.op_st[CALC_STACK_DEPTH - 1], 0, 6 * sizeof(float));
                        st.op_depth -= 1;
                    } else {
                        stack_reduce(st);
                    }
                }
                prime_read(st, st.mem[0], sym_t);
                if (trace_log) {
                    trace_log->push_back(ExpertEvent{
                        "STACK_FLUSH",
                        "M[0] (Shunting-Yard)",
                        alu_.to_decimal_string(st.mem[0])
                    });
                }
            } else if (sop_p == SOP_CLEAR) {
                st.val_depth = 0;
                st.op_depth = 0;
                st.stack_active = 0.0f;
                st.word_active = 0.0f;
                st.word_hi = alu_.zero_reg();
                st.word_lo = alu_.zero_reg();
            }
        } else if (eff_mode == CALC_MODE_WORD_REG_NEW || eff_mode == CALC_MODE_WORD_REG_CONT ||
                   eff_mode == CALC_MODE_WORD_STACK_NEW || eff_mode == CALC_MODE_WORD_STACK_CONT) {
            bool is_stack = (eff_mode == CALC_MODE_WORD_STACK_NEW || eff_mode == CALC_MODE_WORD_STACK_CONT);
            bool is_new   = (eff_mode == CALC_MODE_WORD_REG_NEW || eff_mode == CALC_MODE_WORD_STACK_NEW);
            Base10Reg hi_in = is_new ? alu_.zero_reg() : st.word_hi;
            Base10Reg lo_in = is_new ? alu_.zero_reg() : st.word_lo;
            Base10Reg nh, nl, vd;
            apply_word_primitive(hi_in, lo_in, wop_p, dig_p, nh, nl, vd);
            st.word_hi = nh;
            st.word_lo = nl;
            if (is_stack) {
                if (is_new) {
                    for (int i = CALC_STACK_DEPTH - 1; i >= 1; --i) st.mem[i] = st.mem[i - 1];
                    st.val_depth = std::min(st.val_depth + 1, CALC_STACK_DEPTH);
                }
                st.mem[0] = vd;
                st.stack_active = 1.0f;
            } else {
                int r_slot = is_new ? advance_in_ptr() : argmax_f(st.in_ptr, CALC_NUM_IN_REGS);
                st.mem[r_slot] = vd;
            }
            st.word_active = 1.0f;
        } else if (eff_mode == CALC_MODE_READ_NEXT) {
            float rp_sum = 0.0f;
            int rp_idx = -1;
            for (int i = 0; i < n_digits_; ++i) {
                rp_sum += st.read_ptr[i];
                if (st.read_ptr[i] > 0.5f) rp_idx = i;
            }
            if (rp_sum > 0.5f && rp_idx >= 0) {
                memcpy(sym_t, &st.read_reg.d[rp_idx * 10], 10 * sizeof(float));
                /* Shift read_ptr right by 1 */
                for (int i = 0; i < n_digits_ - 1; ++i) st.read_ptr[i] = st.read_ptr[i + 1];
                st.read_ptr[n_digits_ - 1] = 0.0f;
                float nxt_sum = 0.0f;
                for (int i = 0; i < n_digits_; ++i) nxt_sum += st.read_ptr[i];
                st.read_done = (nxt_sum < 0.5f) ? 1.0f : 0.0f;
            } else {
                sym_t[SYM_DONE] = 1.0f;
                st.read_done = 1.0f;
                st.read_phase[0] = 1.0f;
                st.read_phase[1] = 0.0f;
                st.read_phase[2] = 0.0f;
            }
        }
    }

    if (empty_flush) {
        memset(delta_out, 0, (size_t)d_model_ * sizeof(float));
        return;
    }

    /* _project_output: exact MoE gating */
    float ctx_after[CALC_CTX_DIM];
    extract_ctx(st, ctx_after);

    float p_m[CALC_NUM_MODES], p_s[NUM_STACK_OPS];
    dicernn_softmax(mode_lg, p_m, CALC_NUM_MODES);
    dicernn_softmax(sop_lg, p_s, n_sop);

    float g_read = p_m[CALC_MODE_EXEC_READ] + p_m[CALC_MODE_READ_NEXT] + p_m[CALC_MODE_STACK_OP] * p_s[SOP_FLUSH_READ];
    float in_sum = 0.0f;
    for (int i = 0; i < 8; ++i) in_sum += ctx_after[i];
    float state_active = std::max(0.0f, std::min(1.0f, in_sum + ctx_after[37] + ctx_after[35]));
    float g_ctx = std::max(state_active, 1.0f - p_m[CALC_MODE_NOP]);

    std::vector<float> d_ctx(d_model_), d_rd(d_model_);
    dicernn_gemv_f32_rows(ctx_after, w_.ctx_out_w,  nullptr, d_ctx.data(), CALC_CTX_DIM,  0, d_model_);
    dicernn_gemv_f32_rows(sym_t,     w_.read_out_w, nullptr, d_rd.data(),  NUM_READ_SYMS, 0, d_model_);
    for (int i = 0; i < d_model_; ++i) {
        delta_out[i] = g_ctx * d_ctx[i] + g_read * d_rd[i];
    }
}

} // namespace dicernn
