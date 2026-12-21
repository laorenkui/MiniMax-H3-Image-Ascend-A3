// PyTorch / torch_npu OpCommand host binding for Pure-BF16 h3_aiv_npu v7 (TASK_QUEUE safe).

#include "h3_aiv_launch.h"
#include <ATen/ATen.h>
#include <ATen/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <atomic>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace {

using at::Tensor;

std::atomic<uint32_t> g_aiv_nblk{40U};

uint32_t current_aiv_nblk()
{
    const uint32_t n = g_aiv_nblk.load(std::memory_order_relaxed);
    return (n >= 1U && n <= 64U) ? n : 40U;
}

void set_aiv_nblk(int64_t n)
{
    TORCH_CHECK(n >= 1 && n <= 64, "set_aiv_nblk expects 1..64");
    g_aiv_nblk.store(static_cast<uint32_t>(n), std::memory_order_relaxed);
}

int64_t get_aiv_nblk()
{
    return static_cast<int64_t>(current_aiv_nblk());
}

void check_bf16_npu_2d(const Tensor& t, const char* name)
{
    TORCH_CHECK(t.device().type() == at::kPrivateUse1 && t.scalar_type() == at::kBFloat16 && t.dim() >= 1 &&
                    t.stride(-1) == 1,
                name, " must be inner-contiguous BF16 NPU tensor");
}

void mod_5376(Tensor res_out, Tensor mod_out, const Tensor& res, const Tensor& gate, const Tensor& branch,
              const Tensor& weight, const Tensor& shift, const Tensor& scale, const Tensor& indices, double eps,
              int64_t mode)
{
    TORCH_CHECK(mode >= 0 && mode <= 2, "mod_5376 mode must be 0, 1, or 2");
    TORCH_CHECK(res.dim() == 2 && res.size(1) == 5376, "expected [rows, 5376]");
    const int64_t rows = res.size(0);
    check_bf16_npu_2d(res, "res");
    check_bf16_npu_2d(res_out, "res_out");
    TORCH_CHECK(res_out.device() == res.device() && res_out.dim() == 2 && res_out.size(0) >= rows &&
                    res_out.size(1) == 5376,
                "res_out must match res device and [>=rows, 5376]");
    if (mode != 1) {
        TORCH_CHECK(res_out.is_contiguous(), "res_out must be contiguous");
    }
    TORCH_CHECK(indices.device() == res.device() && indices.scalar_type() == at::kLong && indices.dim() == 1 &&
                    indices.size(0) >= rows,
                "indices must be 1D int64 NPU with len >= rows");
    if (mode == 0 || mode == 2) {
        check_bf16_npu_2d(gate, "gate");
        check_bf16_npu_2d(branch, "branch");
        TORCH_CHECK(gate.device() == res.device() && gate.dim() == 2 && gate.size(1) == 5376 && gate.size(0) >= 1,
                    "gate must be BF16 [>=1, 5376] on res device");
        TORCH_CHECK(branch.device() == res.device() && branch.dim() == 2 && branch.size(0) >= rows &&
                        branch.size(1) == 5376,
                    "branch must be BF16 [>=rows, 5376] on res device");
    }
    if (mode == 0 || mode == 1) {
        check_bf16_npu_2d(mod_out, "mod_out");
        check_bf16_npu_2d(weight, "weight");
        check_bf16_npu_2d(shift, "shift");
        check_bf16_npu_2d(scale, "scale");
        TORCH_CHECK(mod_out.device() == res.device() && mod_out.dim() == 2 && mod_out.size(0) >= rows &&
                        mod_out.size(1) == 5376,
                    "mod_out must be BF16 [>=rows, 5376] on res device");
        TORCH_CHECK(mod_out.is_contiguous(), "mod_out must be contiguous");
        TORCH_CHECK(weight.device() == res.device() && weight.is_contiguous() && weight.numel() >= 5376,
                    "weight must be contiguous BF16 numel>=5376 on res device");
        TORCH_CHECK(shift.device() == res.device() && shift.dim() == 2 && shift.size(1) == 5376 && shift.size(0) >= 1,
                    "shift must be BF16 [>=1, 5376] on res device");
        TORCH_CHECK(scale.device() == res.device() && scale.dim() == 2 && scale.size(1) == 5376 && scale.size(0) >= 1,
                    "scale must be BF16 [>=1, 5376] on res device");
    }
    const c10::OptionalDeviceGuard guard(device_of(res));
    auto stream = c10_npu::getCurrentNPUStream();

    Mod5376Args a{};
    a.res_out = res_out.data_ptr();
    a.mod_out = mod_out.data_ptr();
    a.res = res.data_ptr();
    a.gate = gate.data_ptr();
    a.branch = branch.data_ptr();
    a.weight = weight.data_ptr();
    a.shift = shift.data_ptr();
    a.scale = scale.data_ptr();
    a.indices = indices.data_ptr();
    a.rows = res.size(0);
    a.hidden = 5376;
    a.stride_res = res.stride(0);
    a.stride_gate = gate.stride(0);
    a.stride_branch = branch.stride(0);
    a.stride_shift = shift.stride(0);
    a.stride_scale = scale.stride(0);
    a.stride_ind = indices.stride(0);
    a.eps = static_cast<float>(eps);
    a.mode = static_cast<int32_t>(mode);
    a.nblk = current_aiv_nblk();
    a.stream = stream.stream(false);

    // All inputs/outputs execute strictly in FIFO order on the current NPU stream;
    // do not call recordStream on the allocating stream (it prevents immediate caching-allocator reuse).
    auto invoke = [a]() -> int {
        launch_h3_aiv_mod_5376(a);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_mod_5376", invoke);
}

void qkv_bnsd(const Tensor& qkv, const Tensor& rope, const Tensor& qw, const Tensor& kw, Tensor bq, Tensor bk,
              Tensor bv, int64_t used, double eps)
{
    TORCH_CHECK(qkv.device().type() == at::kPrivateUse1 && qkv.dim() == 2 && qkv.is_contiguous() &&
                    qkv.scalar_type() == at::kBFloat16,
                "qkv contiguous BF16 2D NPU");
    TORCH_CHECK(rope.device() == qkv.device() && rope.dim() == 2 && rope.size(1) == 96 && rope.stride(1) == 1 &&
                    rope.stride(0) % 16 == 0,
                "rope [rows, 96] BF16 stride%16==0 on qkv device");
    TORCH_CHECK(rope.scalar_type() == at::kBFloat16, "rope must be BF16");
    TORCH_CHECK(qw.device() == qkv.device() && kw.device() == qkv.device() && qw.scalar_type() == at::kBFloat16 &&
                    kw.scalar_type() == at::kBFloat16 && qw.is_contiguous() && kw.is_contiguous() &&
                    qw.numel() >= 128 && kw.numel() >= 128,
                "qw/kw contiguous BF16 numel>=128 on qkv device");
    TORCH_CHECK(bq.device() == qkv.device() && bk.device() == qkv.device() && bv.device() == qkv.device() &&
                    bq.dim() == 4 && bk.dim() == 4 && bv.dim() == 4 && bq.is_contiguous() && bk.is_contiguous() &&
                    bv.is_contiguous() && bq.scalar_type() == at::kBFloat16 && bk.scalar_type() == at::kBFloat16 &&
                    bv.scalar_type() == at::kBFloat16,
                "BNSD outputs must be contiguous 4D BF16 on qkv device");
    const int64_t heads = bq.size(1);
    const int64_t padded = bq.size(2);
    TORCH_CHECK(heads > 0 && heads % 2 == 0 && used > 0 && used <= padded && qkv.size(0) >= used &&
                    qkv.size(1) == 3 * heads * 128 && rope.size(0) >= used && bq.size(3) == 128 &&
                    bk.sizes() == bq.sizes() && bv.sizes() == bq.sizes(),
                "qkv_bnsd shape/capacity mismatch");
    const c10::OptionalDeviceGuard guard(device_of(qkv));
    auto stream = c10_npu::getCurrentNPUStream();

    QkvBnsdArgs a{};
    a.qkv = qkv.data_ptr();
    a.rope = rope.data_ptr();
    a.qw = qw.data_ptr();
    a.kw = kw.data_ptr();
    a.bq = bq.data_ptr();
    a.bk = bk.data_ptr();
    a.bv = bv.data_ptr();
    a.used = used;
    a.padded = padded;
    a.rope_stride = rope.stride(0);
    a.num_heads = static_cast<int32_t>(heads);
    a.eps = static_cast<float>(eps);
    a.variant = 0;
    a.nblk = current_aiv_nblk();
    a.stream = stream.stream(false);

    auto invoke = [a]() -> int {
        launch_h3_aiv_qkv_bnsd(a);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_qkv_bnsd", invoke);
}

void vae_qkv_bsnd(const Tensor& qkv, const Tensor& cos_t, const Tensor& sin_t, Tensor q_out, Tensor k_out, Tensor v_out,
                  int64_t batch, int64_t seq, double eps)
{
    TORCH_CHECK(batch > 0 && seq > 0, "vae_qkv_bsnd requires positive batch and seq");
    TORCH_CHECK(qkv.device().type() == at::kPrivateUse1 && qkv.is_contiguous() && qkv.scalar_type() == at::kBFloat16 &&
                    qkv.numel() >= batch * seq * 3072,
                "qkv contiguous BF16 NPU with capacity >= batch*seq*3072");
    TORCH_CHECK(cos_t.device() == qkv.device() && sin_t.device() == qkv.device() && cos_t.is_contiguous() &&
                    sin_t.is_contiguous() && cos_t.scalar_type() == at::kBFloat16 &&
                    sin_t.scalar_type() == at::kBFloat16 && cos_t.numel() >= seq * 32 && sin_t.numel() >= seq * 32,
                "cos/sin contiguous BF16 on qkv device with capacity >= seq*32");
    TORCH_CHECK(q_out.device() == qkv.device() && k_out.device() == qkv.device() && v_out.device() == qkv.device() &&
                    q_out.is_contiguous() && k_out.is_contiguous() && v_out.is_contiguous() &&
                    q_out.scalar_type() == at::kBFloat16 && k_out.scalar_type() == at::kBFloat16 &&
                    v_out.scalar_type() == at::kBFloat16 && q_out.numel() >= batch * seq * 1024 &&
                    k_out.numel() >= batch * seq * 1024 && v_out.numel() >= batch * seq * 1024,
                "outputs contiguous BF16 on qkv device with capacity >= batch*seq*1024");
    const c10::OptionalDeviceGuard guard(device_of(qkv));
    auto stream = c10_npu::getCurrentNPUStream();

    VaeQkvBsndArgs a{};
    a.qkv = qkv.data_ptr();
    a.cos_ptr = cos_t.data_ptr();
    a.sin_ptr = sin_t.data_ptr();
    a.q_out = q_out.data_ptr();
    a.k_out = k_out.data_ptr();
    a.v_out = v_out.data_ptr();
    a.batch = static_cast<int32_t>(batch);
    a.seq = static_cast<int32_t>(seq);
    a.eps = static_cast<float>(eps);
    a.variant = 0;
    a.nblk = current_aiv_nblk();
    a.stream = stream.stream(false);

    auto invoke = [a]() -> int {
        launch_h3_aiv_vae_qkv_bsnd(a);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_vae_qkv_bsnd", invoke);
}

void bf16_nchw_to_nhwc_u8(const Tensor& src, Tensor dst, double s0, double s1, double s2, double m0, double m1,
                          double m2)
{
    TORCH_CHECK(src.device().type() == at::kPrivateUse1 && src.scalar_type() == at::kBFloat16 && src.is_contiguous(),
                "src must be contiguous BF16 NPU");
    TORCH_CHECK(dst.device() == src.device() && dst.scalar_type() == at::kByte && dst.is_contiguous(),
                "dst must be contiguous uint8 NPU");
    TORCH_CHECK(src.numel() % 3 == 0 && dst.numel() == src.numel(), "expected 3 channels");
    const int64_t n_hw = src.numel() / 3;
    TORCH_CHECK(n_hw % 32 == 0, "n_hw must be multiple of 32");
    const c10::OptionalDeviceGuard guard(device_of(src));
    auto stream = c10_npu::getCurrentNPUStream();

    Bf16NchwToNhwcU8Args a{};
    a.src = src.data_ptr();
    a.dst = dst.data_ptr();
    a.n_hw = n_hw;
    a.s0 = static_cast<float>(s0);
    a.s1 = static_cast<float>(s1);
    a.s2 = static_cast<float>(s2);
    a.m0 = static_cast<float>(m0);
    a.m1 = static_cast<float>(m1);
    a.m2 = static_cast<float>(m2);
    a.nblk = current_aiv_nblk();
    a.stream = stream.stream(false);

    auto invoke = [a]() -> int {
        launch_h3_aiv_bf16_nchw_to_nhwc_u8(a);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_bf16_nchw_to_nhwc_u8", invoke);
}

void swiglu_bf16(const Tensor& fc1, Tensor out, int64_t l2_bypass = 1)
{
    TORCH_CHECK(fc1.device().type() == at::kPrivateUse1 && out.device() == fc1.device(),
                "swiglu_bf16 requires NPU tensors on the same device");
    TORCH_CHECK(fc1.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "swiglu_bf16 requires BF16 tensors");
    TORCH_CHECK(fc1.is_contiguous() && out.is_contiguous() && fc1.dim() >= 2 && out.dim() == fc1.dim(),
                "swiglu_bf16 requires contiguous >=2D tensors of matching rank");
    const int64_t full_dim = fc1.size(-1);
    const int64_t half_dim = out.size(-1);
    TORCH_CHECK(full_dim == 2 * half_dim && half_dim > 0 && (half_dim % 64) == 0,
                "swiglu_bf16 requires fc1.size(-1) == 2 * out.size(-1) and half_dim % 64 == 0");
    for (int64_t d = 0; d < fc1.dim() - 1; ++d) {
        TORCH_CHECK(fc1.size(d) == out.size(d), "swiglu_bf16 leading dimensions mismatch");
    }
    const int64_t rows = out.numel() / half_dim;
    if (rows == 0) {
        return;
    }
    const c10::OptionalDeviceGuard guard(device_of(fc1));
    auto stream = c10_npu::getCurrentNPUStream();

    SwigluBf16Args a{};
    a.fc1 = fc1.data_ptr();
    a.out = out.data_ptr();
    a.rows = rows;
    a.half_dim = half_dim;
    a.l2_bypass = static_cast<int32_t>(l2_bypass != 0);
    a.nblk = current_aiv_nblk();
    a.stream = stream.stream(false);

    auto invoke = [a]() -> int {
        launch_h3_aiv_swiglu_bf16(a);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_swiglu_bf16", invoke);
}

void vae_tiles_blend_to_nhwc_u8(const Tensor& tiles_bf16, Tensor out_u8, int64_t grid_h, int64_t grid_w,
                                int64_t tile_px, int64_t overlap_px)
{
    TORCH_CHECK(grid_h > 0 && grid_w > 0 && tile_px > 0 && tile_px % 16 == 0 && overlap_px >= 0 &&
                    overlap_px < tile_px && overlap_px % 16 == 0 && (overlap_px / 16) <= 16,
                "invalid vae_tiles_blend_to_nhwc_u8 geometry");
    const int64_t patches = (tile_px / 16) * (tile_px / 16);
    const int64_t want_in = grid_h * grid_w * patches * 768;
    const int64_t out_h = (grid_h - 1) * (tile_px - overlap_px) + tile_px;
    const int64_t out_w = (grid_w - 1) * (tile_px - overlap_px) + tile_px;
    const int64_t want_out = out_h * out_w * 3;
    TORCH_CHECK(tiles_bf16.device().type() == at::kPrivateUse1 && tiles_bf16.is_contiguous() &&
                    tiles_bf16.scalar_type() == at::kBFloat16 && tiles_bf16.numel() == want_in,
                "tiles_bf16 must be contiguous BF16 NPU tensor matching grid/tile geometry");
    TORCH_CHECK(out_u8.device() == tiles_bf16.device() && out_u8.is_contiguous() && out_u8.scalar_type() == at::kByte &&
                    out_u8.numel() == want_out,
                "out_u8 must be contiguous uint8 NPU tensor [out_h, out_w, 3]");
    const c10::OptionalDeviceGuard guard(device_of(tiles_bf16));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t nblk = current_aiv_nblk();
    const void* p_in = tiles_bf16.data_ptr();
    void* p_out = out_u8.data_ptr();
    const int32_t gh32 = static_cast<int32_t>(grid_h);
    const int32_t gw32 = static_cast<int32_t>(grid_w);
    const int32_t tp32 = static_cast<int32_t>(tile_px);
    const int32_t ov32 = static_cast<int32_t>(overlap_px);
    auto run = [=]() -> int {
        h3_launch_vae_tiles_blend_to_nhwc_u8(stream, nblk, p_in, p_out, gh32, gw32, tp32, ov32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_vae_tiles_blend_to_nhwc_u8", run);
}

void vae_tiles_blend_to_nhwc_u8_dual(const Tensor& even_bf16, const Tensor& odd_bf16, Tensor out_u8,
                                     int64_t grid_h, int64_t grid_w, int64_t tile_px, int64_t overlap_px)
{
    TORCH_CHECK(grid_h > 0 && grid_w > 0 && tile_px > 0 && tile_px % 16 == 0 && overlap_px >= 0 &&
                    overlap_px < tile_px && overlap_px % 16 == 0 && (overlap_px / 16) <= 16,
                "invalid vae_tiles_blend_to_nhwc_u8_dual geometry");
    const int64_t n_tiles = grid_h * grid_w;
    const int64_t patches = (tile_px / 16) * (tile_px / 16);
    const int64_t want_even = ((n_tiles + 1) / 2) * patches * 768;
    const int64_t want_odd = (n_tiles / 2) * patches * 768;
    const int64_t out_h = (grid_h - 1) * (tile_px - overlap_px) + tile_px;
    const int64_t out_w = (grid_w - 1) * (tile_px - overlap_px) + tile_px;
    const int64_t want_out = out_h * out_w * 3;
    TORCH_CHECK(even_bf16.device().type() == at::kPrivateUse1 && even_bf16.is_contiguous() &&
                    even_bf16.scalar_type() == at::kBFloat16 && even_bf16.numel() == want_even,
                "even_bf16 mismatch");
    TORCH_CHECK(odd_bf16.device() == even_bf16.device() && odd_bf16.is_contiguous() &&
                    odd_bf16.scalar_type() == at::kBFloat16 && odd_bf16.numel() == want_odd,
                "odd_bf16 mismatch");
    TORCH_CHECK(out_u8.device() == even_bf16.device() && out_u8.is_contiguous() && out_u8.scalar_type() == at::kByte &&
                    out_u8.numel() == want_out,
                "out_u8 must be contiguous uint8 NPU tensor [out_h, out_w, 3]");
    const c10::OptionalDeviceGuard guard(device_of(even_bf16));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t nblk = current_aiv_nblk();
    const void* p_even = even_bf16.data_ptr();
    const void* p_odd = odd_bf16.data_ptr();
    void* p_out = out_u8.data_ptr();
    const int32_t gh32 = static_cast<int32_t>(grid_h);
    const int32_t gw32 = static_cast<int32_t>(grid_w);
    const int32_t tp32 = static_cast<int32_t>(tile_px);
    const int32_t ov32 = static_cast<int32_t>(overlap_px);
    auto run = [=]() -> int {
        h3_launch_vae_tiles_blend_to_nhwc_u8_dual(stream, nblk, p_even, p_odd, p_out, gh32, gw32, tp32, ov32);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_vae_tiles_blend_to_nhwc_u8_dual", run);
}

void qkv_bnsd_bf16_scaled(const Tensor& qkv, const Tensor& rope, const Tensor& qw, const Tensor& kw, Tensor bq,
                          Tensor bk, Tensor bv, int64_t used, int64_t padded, double eps, double q_scale)
{
    TORCH_CHECK(qkv.device().type() == at::kPrivateUse1 && qkv.scalar_type() == at::kBFloat16 && qkv.is_contiguous() &&
                    qkv.dim() == 2 && (qkv.size(1) % 384) == 0,
                "qkv must be contiguous BF16 [rows, 3*H*128]");
    const int32_t num_heads = static_cast<int32_t>(qkv.size(1) / 384);
    TORCH_CHECK(num_heads > 0 && (num_heads % 2) == 0 && used > 0 && padded >= used && qkv.size(0) >= used,
                "invalid num_heads, used/padded, or qkv rows");
    TORCH_CHECK(rope.device() == qkv.device() && rope.scalar_type() == at::kBFloat16 && rope.dim() == 2 &&
                    rope.size(0) >= used && rope.size(1) == 96 && rope.stride(1) == 1 && (rope.stride(0) % 16) == 0,
                "rope must be BF16 [>=used, 96] stride%16==0 on qkv device");
    TORCH_CHECK(qw.device() == qkv.device() && kw.device() == qkv.device() && qw.scalar_type() == at::kBFloat16 &&
                    kw.scalar_type() == at::kBFloat16 && qw.is_contiguous() && kw.is_contiguous() &&
                    qw.numel() >= 128 && kw.numel() >= 128,
                "qw/kw must be contiguous BF16 numel>=128 on qkv device");
    const int64_t want_out = static_cast<int64_t>(num_heads) * padded * 128;
    TORCH_CHECK(bq.device() == qkv.device() && bk.device() == qkv.device() && bv.device() == qkv.device() &&
                    bq.scalar_type() == at::kBFloat16 && bk.scalar_type() == at::kBFloat16 &&
                    bv.scalar_type() == at::kBFloat16 && bq.is_contiguous() && bk.is_contiguous() &&
                    bv.is_contiguous() && bq.numel() >= want_out && bk.numel() >= want_out && bv.numel() >= want_out,
                "bq/bk/bv must be contiguous BF16 with capacity >= num_heads*padded*128 on qkv device");
    const c10::OptionalDeviceGuard guard(device_of(qkv));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t nblk = current_aiv_nblk();
    const void* p_qkv = qkv.data_ptr();
    const void* p_rope = rope.data_ptr();
    const void* p_qw = qw.data_ptr();
    const void* p_kw = kw.data_ptr();
    void* p_bq = bq.data_ptr();
    void* p_bk = bk.data_ptr();
    void* p_bv = bv.data_ptr();
    const int64_t r_stride = rope.stride(0);
    const float eps_f = static_cast<float>(eps);
    const float qsc_f = static_cast<float>(q_scale);
    auto run = [=]() -> int {
        h3_launch_qkv_bnsd_bf16_scaled(stream, nblk, p_qkv, p_rope, p_qw, p_kw, p_bq, p_bk, p_bv, used, padded,
                                       r_stride, num_heads, eps_f, qsc_f);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_qkv_bnsd_bf16_scaled", run);
}

void bf16_nz_interleave_n(const Tensor& src_a, const Tensor& src_b, Tensor dst, int64_t n_parts, int64_t part_blocks)
{
    TORCH_CHECK(n_parts > 0 && part_blocks > 0, "bf16_nz_interleave_n requires positive n_parts and part_blocks");
    TORCH_CHECK(src_a.device().type() == at::kPrivateUse1 && src_b.device() == src_a.device() &&
                    dst.device() == src_a.device() && src_a.scalar_type() == at::kBFloat16 &&
                    src_b.scalar_type() == at::kBFloat16 && dst.scalar_type() == at::kBFloat16,
                "bf16_nz_interleave_n requires BF16 NPU tensors");
    const int64_t need_src = n_parts * part_blocks * 512;
    TORCH_CHECK(src_a.storage_offset() == 0 && src_b.storage_offset() == 0 && dst.storage_offset() == 0 &&
                    static_cast<int64_t>(src_a.storage().nbytes()) >= need_src &&
                    static_cast<int64_t>(src_b.storage().nbytes()) >= need_src &&
                    static_cast<int64_t>(dst.storage().nbytes()) >= 2 * need_src,
                "bf16_nz_interleave_n storage capacity mismatch");
    const c10::OptionalDeviceGuard guard(device_of(src_a));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t nblk = current_aiv_nblk();
    const void* pa = src_a.data_ptr();
    const void* pb = src_b.data_ptr();
    void* pd = dst.data_ptr();
    auto run = [=]() -> int {
        h3_launch_bf16_nz_interleave_n(stream, nblk, pa, pb, pd, n_parts, part_blocks);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_bf16_nz_interleave_n", run);
}

void bf16_nz_cat_k(const Tensor& src_a, const Tensor& src_b, Tensor dst, int64_t n1, int64_t k1_half)
{
    TORCH_CHECK(n1 > 0 && k1_half > 0, "bf16_nz_cat_k requires positive n1 and k1_half");
    TORCH_CHECK(src_a.device().type() == at::kPrivateUse1 && src_b.device() == src_a.device() &&
                    dst.device() == src_a.device() && src_a.scalar_type() == at::kBFloat16 &&
                    src_b.scalar_type() == at::kBFloat16 && dst.scalar_type() == at::kBFloat16,
                "bf16_nz_cat_k requires BF16 NPU tensors");
    const int64_t need_src = n1 * k1_half * 512;
    TORCH_CHECK(src_a.storage_offset() == 0 && src_b.storage_offset() == 0 && dst.storage_offset() == 0 &&
                    static_cast<int64_t>(src_a.storage().nbytes()) >= need_src &&
                    static_cast<int64_t>(src_b.storage().nbytes()) >= need_src &&
                    static_cast<int64_t>(dst.storage().nbytes()) >= 2 * need_src,
                "bf16_nz_cat_k storage capacity mismatch");
    const c10::OptionalDeviceGuard guard(device_of(src_a));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t nblk = current_aiv_nblk();
    const void* pa = src_a.data_ptr();
    const void* pb = src_b.data_ptr();
    void* pd = dst.data_ptr();
    auto run = [=]() -> int {
        h3_launch_bf16_nz_cat_k(stream, nblk, pa, pb, pd, n1, k1_half);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_bf16_nz_cat_k", run);
}

void vae_sr_rms_bf16(Tensor res_out, Tensor h_out, const Tensor& res, const Tensor& br, const Tensor& scale_w,
                     const Tensor& norm_w, double eps, int64_t mode)
{
    TORCH_CHECK(mode >= 0 && mode <= 2, "vae_sr_rms_bf16 mode must be 0, 1, or 2");
    TORCH_CHECK(res.device().type() == at::kPrivateUse1 && res.scalar_type() == at::kBFloat16 && res.is_contiguous() &&
                    res.dim() == 2 && res.size(1) == 1024,
                "vae_sr_rms_bf16 requires contiguous BF16 [rows, 1024]");
    const int64_t rows = res.size(0);
    if (mode == 0 || mode == 2) {
        TORCH_CHECK(res_out.device() == res.device() && res_out.scalar_type() == at::kBFloat16 &&
                        res_out.is_contiguous() && res_out.dim() == 2 && res_out.size(0) >= rows &&
                        res_out.size(1) == 1024,
                    "vae_sr_rms_bf16 res_out shape/device mismatch");
        TORCH_CHECK(br.device() == res.device() && br.scalar_type() == at::kBFloat16 && br.is_contiguous() &&
                        br.dim() == 2 && br.size(0) >= rows && br.size(1) == 1024,
                    "vae_sr_rms_bf16 br shape/device mismatch");
        TORCH_CHECK(scale_w.device() == res.device() && scale_w.scalar_type() == at::kBFloat16 &&
                        scale_w.is_contiguous() && scale_w.numel() >= 1024,
                    "vae_sr_rms_bf16 scale_w shape/device mismatch");
    }
    if (mode == 0 || mode == 1) {
        TORCH_CHECK(h_out.device() == res.device() && h_out.scalar_type() == at::kBFloat16 && h_out.is_contiguous() &&
                        h_out.dim() == 2 && h_out.size(0) >= rows && h_out.size(1) == 1024,
                    "vae_sr_rms_bf16 h_out shape/device mismatch");
        TORCH_CHECK(norm_w.device() == res.device() && norm_w.scalar_type() == at::kBFloat16 &&
                        norm_w.is_contiguous() && norm_w.numel() >= 1024,
                    "vae_sr_rms_bf16 norm_w shape/device mismatch");
    }
    const c10::OptionalDeviceGuard guard(device_of(res));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t nblk = current_aiv_nblk();
    void* p_ro = res_out.data_ptr();
    void* p_ho = h_out.data_ptr();
    const void* p_r = res.data_ptr();
    const void* p_b = br.data_ptr();
    const void* p_sw = scale_w.data_ptr();
    const void* p_nw = norm_w.data_ptr();
    const float eps_f = static_cast<float>(eps);
    const int32_t mode_i = static_cast<int32_t>(mode);
    auto run = [=]() -> int {
        h3_launch_vae_sr_rms_bf16(stream, nblk, p_ro, p_ho, p_r, p_b, p_sw, p_nw, rows, eps_f, mode_i);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("h3_aiv_vae_sr_rms_bf16", run);
}

Tensor raw_nd_u8_view(const Tensor& t)
{
    TORCH_CHECK(t.device().type() == at::kPrivateUse1, "raw_nd_u8_view requires NPU tensor");
    TORCH_CHECK(t.dim() == 2 && (t.size(0) % 16) == 0 && (t.size(1) % 16) == 0,
                "raw_nd_u8_view requires 16-aligned 2D tensor so NZ physical bytes == numel*element_size");
    const int64_t nbytes = static_cast<int64_t>(t.numel()) * static_cast<int64_t>(t.element_size());
    TORCH_CHECK(nbytes > 0 && t.storage_offset() == 0, "raw_nd_u8_view requires non-empty zero-offset tensor");
    TORCH_CHECK(static_cast<int64_t>(t.storage().nbytes()) >= nbytes, "storage smaller than numel*element_size");
    auto storage_keep = t.storage();
    auto options = at::TensorOptions().dtype(at::kByte).device(t.device());
    return at_npu::native::from_blob(
        t.data_ptr(),
        {nbytes},
        [storage_keep](void*) mutable { storage_keep = c10::Storage{}; },
        options,
        t.device());
}
} // namespace

PYBIND11_MODULE(h3_aiv_npu, m)
{
    m.def("mod_5376", &mod_5376);
    m.def("qkv_bnsd", &qkv_bnsd);
    m.def("qkv_bnsd_bf16_scaled", &qkv_bnsd_bf16_scaled);
    m.def("bf16_nz_interleave_n", &bf16_nz_interleave_n);
    m.def("bf16_nz_cat_k", &bf16_nz_cat_k);
    m.def("vae_qkv_bsnd", &vae_qkv_bsnd);
    m.def("vae_sr_rms_bf16", &vae_sr_rms_bf16);
    m.def("swiglu_bf16", &swiglu_bf16, pybind11::arg("fc1"), pybind11::arg("out"), pybind11::arg("l2_bypass") = 1);
    m.def("bf16_nchw_to_nhwc_u8", &bf16_nchw_to_nhwc_u8);
    m.def("vae_tiles_blend_to_nhwc_u8", &vae_tiles_blend_to_nhwc_u8);
    m.def("vae_tiles_blend_to_nhwc_u8_dual", &vae_tiles_blend_to_nhwc_u8_dual);
    m.def("raw_nd_u8_view", &raw_nd_u8_view);
    m.def("set_aiv_nblk", &set_aiv_nblk);
    m.def("get_aiv_nblk", &get_aiv_nblk);
}
