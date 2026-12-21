#pragma once

#include <cstdint>

struct Mod5376Args {
    void* res_out;
    void* mod_out;
    const void* res;
    const void* gate;
    const void* branch;
    const void* weight;
    const void* shift;
    const void* scale;
    const void* indices;
    int64_t rows;
    int64_t hidden;
    int64_t stride_res;
    int64_t stride_gate;
    int64_t stride_branch;
    int64_t stride_shift;
    int64_t stride_scale;
    int64_t stride_ind;
    float eps;
    int32_t mode; // 0 = gate+rmsnorm+scale+shift, 1 = rmsnorm+scale+shift, 2 = gate_only
    uint32_t nblk = 40U;
    void* stream;
};

struct QkvBnsdArgs {
    const void* qkv;
    const void* rope;
    const void* qw;
    const void* kw;
    void* bq;
    void* bk;
    void* bv;
    int64_t used;
    int64_t padded;
    int64_t rope_stride;
    int32_t num_heads;
    float eps;
    int32_t variant;
    uint32_t nblk = 40U;
    void* stream;
};

struct VaeQkvBsndArgs {
    const void* qkv;
    const void* cos_ptr;
    const void* sin_ptr;
    void* q_out;
    void* k_out;
    void* v_out;
    int32_t batch;
    int32_t seq;
    float eps;
    int32_t variant;
    uint32_t nblk = 40U;
    void* stream;
};

struct Bf16NchwToNhwcU8Args {
    const void* src;
    void* dst;
    int64_t n_hw;
    float s0, s1, s2;
    float m0, m1, m2;
    uint32_t nblk = 40U;
    void* stream;
};

struct SwigluBf16Args {
    const void* fc1;
    void* out;
    int64_t rows;
    int64_t half_dim;
    int32_t l2_bypass = 1;
    uint32_t nblk = 40U;
    void* stream;
};

void launch_h3_aiv_mod_5376(const Mod5376Args& args);
void launch_h3_aiv_qkv_bnsd(const QkvBnsdArgs& args);
void launch_h3_aiv_vae_qkv_bsnd(const VaeQkvBsndArgs& args);
void launch_h3_aiv_bf16_nchw_to_nhwc_u8(const Bf16NchwToNhwcU8Args& args);
void launch_h3_aiv_swiglu_bf16(const SwigluBf16Args& args);
void h3_launch_vae_tiles_blend_to_nhwc_u8(void* stream, uint32_t nblk, const void* tiles_bf16, void* out_u8,
                                          int32_t grid_h, int32_t grid_w, int32_t tile_px, int32_t overlap_px);
void h3_launch_vae_tiles_blend_to_nhwc_u8_dual(void* stream, uint32_t nblk, const void* even_bf16,
                                               const void* odd_bf16, void* out_u8, int32_t grid_h, int32_t grid_w,
                                               int32_t tile_px, int32_t overlap_px);
void h3_launch_qkv_bnsd_bf16_scaled(void* stream, uint32_t nblk, const void* qkv, const void* rope, const void* qw,
                                    const void* kw, void* bq, void* bk, void* bv, int64_t used, int64_t padded,
                                    int64_t rope_stride, int32_t num_heads, float eps, float q_scale);
void h3_launch_bf16_nz_interleave_n(void* stream, uint32_t nblk, const void* src_a, const void* src_b, void* dst,
                                    int64_t n_parts, int64_t part_blocks);
void h3_launch_bf16_nz_cat_k(void* stream, uint32_t nblk, const void* src_a, const void* src_b, void* dst,
                             int64_t n1, int64_t k1_half);
void h3_launch_vae_sr_rms_bf16(void* stream, uint32_t nblk, void* res_out, void* h_out, const void* res,
                               const void* br, const void* scale_w, const void* norm_w, int64_t rows, float eps,
                               int32_t mode);
