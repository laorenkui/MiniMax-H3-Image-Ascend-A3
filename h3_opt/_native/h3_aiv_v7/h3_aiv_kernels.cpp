// H3 Ascend A3 40-AIV Pure-BF16 / FP32 Fusion Library (h3_aiv_npu v7, dav-2201).
// Strict zero-quantization, zero-FP16 precision contract: all math in FP32 with native BF16 I/O.
//   1. mod_5376                   (DiT gated residual + FP32 RMSNorm + AdaLN scale/shift)
//   2. qkv_bnsd / scaled          (DiT QKV -> FP32 QK-RMSNorm + RoPE + prescale -> BF16 padded BNSD)
//   3. bf16_nz_interleave_n       (Lossless BF16 FRACTAL_NZ column-interleave for Hybrid-DP FSDP)
//   4. bf16_nz_cat_k              (Lossless BF16 FRACTAL_NZ K-concat for Hybrid-DP FSDP)
//   5. vae_qkv_bsnd               (VAE 16x64 QKV -> FP32 RMSNorm + RoPE -> BF16 BSND)
//   6. vae_sr_rms_bf16            (VAE LayerScale residual + FP32 RMSNorm -> BF16)
//   7. bf16_nchw_to_nhwc_u8       (Lossless 4K pixel NCHW BF16 -> NHWC uint8 vgather)
//   8. vae_tiles_blend_to_nhwc_u8 (Lossless 441-tile overlap blend + RGB uint8 export)
//   9. swiglu_bf16                (Pure-BF16 / FP32 SwiGLU for DiT/VAE, zero-alloc out=)
#include "h3_aiv_launch.h"
#include "kernel_operator.h"
#include <cstdint>
#include <type_traits>

#ifndef H3_ENABLE_L2_BYPASS
#define H3_ENABLE_L2_BYPASS 1
#endif

namespace {

constexpr uint32_t AIV_PROGS = 40;
constexpr uint32_t AIV_MAX_PROGS = 64;

template <typename T>
__aicore__ T h3_declval() noexcept;

struct H3L2DisableArg {
    template <typename CM, typename = std::void_t<decltype(CM::CACHE_MODE_DISABLE)>>
    __aicore__ constexpr operator CM() const
    {
        return CM::CACHE_MODE_DISABLE;
    }
};

template <typename GT, typename = void>
struct H3HasL2CacheHint : std::false_type {};

template <typename GT>
struct H3HasL2CacheHint<
    GT, std::void_t<decltype(h3_declval<GT&>().SetL2CacheHint(H3L2DisableArg{}))>>
    : std::true_type {};

template <typename GT>
__aicore__ inline void h3_try_disable_l2_cache(GT& gt)
{
#if H3_ENABLE_L2_BYPASS
    if constexpr (H3HasL2CacheHint<GT>::value) {
        gt.SetL2CacheHint(H3L2DisableArg{});
    }
#else
    (void)gt;
#endif
}

__aicore__ inline void FastSum5376(AscendC::LocalTensor<float>& src, AscendC::LocalTensor<float>& redF)
{
    AscendC::Add(src[0], src[0], src[2688], 2688);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(src[0], src[0], src[1344], 1344);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(src[0], src[0], src[672], 672);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(src[0], src[0], src[336], 336);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(src[0], src[0], src[192], 144);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(src[0], src[0], src[128], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(src[0], src[0], src[64], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float>(redF[0], src[0], 64, 1, 1, 1, 8);
}

__aicore__ inline void ExactRsqrt(AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& x,
                                  AscendC::LocalTensor<float>& tmp1, AscendC::LocalTensor<float>& tmp2, uint32_t count)
{
    AscendC::Rsqrt(dst, x, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp1, dst, dst, count);
    AscendC::Muls(tmp2, x, -0.5f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp1, tmp1, tmp2, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp1, tmp1, 1.5f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(dst, dst, tmp1, count);
}

// ============================================================================
// Kernel 1: Double-buffered 40-AIV Mod-5376 (BF16 output, 1,067 GB/s)
// ============================================================================
class Mod5376Kernel {
  public:
    static constexpr uint32_t H = 5376;
    static constexpr uint32_t HALF = 2688;
    static constexpr uint32_t IND_CHUNK = 64;

    __aicore__ inline Mod5376Kernel() {}

    __aicore__ inline void Init(GM_ADDR res_out, GM_ADDR mod_out, GM_ADDR res, GM_ADDR gate, GM_ADDR branch,
                                GM_ADDR weight, GM_ADDR shift, GM_ADDR scale, GM_ADDR indices, int64_t rows_,
                                int64_t s_res, int64_t s_gate, int64_t s_br, int64_t s_sh, int64_t s_sc, int64_t s_ind,
                                float eps_, int32_t mode_)
    {
        rows = rows_; stride_res = s_res; stride_gate = s_gate; stride_branch = s_br;
        stride_shift = s_sh; stride_scale = s_sc; stride_ind = s_ind; eps = eps_; mode = mode_;
        const uint32_t bid = AscendC::GetBlockIdx(), nblk = AscendC::GetBlockNum();
        lo = static_cast<int64_t>(bid) * rows / static_cast<int64_t>(nblk);
        hi = static_cast<int64_t>(bid + 1U) * rows / static_cast<int64_t>(nblk);
        resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res));
        brGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(branch));
        gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate));
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
        shiftGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shift));
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scale));
        indGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices));
        resOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res_out));
        modOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mod_out));
        h3_try_disable_l2_cache(resGm);
#if !defined(H3_MOD_BR_L2_BYPASS) || H3_MOD_BR_L2_BYPASS
        h3_try_disable_l2_cache(brGm);
#endif
        h3_try_disable_l2_cache(resOutGm);
#if defined(H3_MODOUT_L2_BYPASS) && H3_MODOUT_L2_BYPASS
        h3_try_disable_l2_cache(modOutGm);
#endif
        pipe.InitBuffer(inQueue, 2, 2U * H * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, 2, 2U * H * sizeof(bfloat16_t));
        pipe.InitBuffer(gateFBuf, H * sizeof(float));
        pipe.InitBuffer(weffFBuf, H * sizeof(float));
        pipe.InitBuffer(shiftFBuf, H * sizeof(float));
        pipe.InitBuffer(ufBuf, H * sizeof(float));
#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 1)
        pipe.InitBuffer(workFBuf, H * sizeof(float));
#else
        pipe.InitBuffer(workFBuf, HALF * sizeof(float));
#endif
        pipe.InitBuffer(redBuf, 128U * sizeof(float));
        pipe.InitBuffer(indBuf, IND_CHUNK * sizeof(int64_t));
    }

    __aicore__ inline void LoadTables(int64_t idx, AscendC::LocalTensor<float>& gateF,
                                      AscendC::LocalTensor<float>& weffF, AscendC::LocalTensor<float>& shiftF,
                                      AscendC::LocalTensor<float>& uf, AscendC::LocalTensor<float>& workF)
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        auto tmpBf = workF.ReinterpretCast<bfloat16_t>();
        if (mode == 0 || mode == 2) {
            AscendC::DataCopy(tmpBf, gateGm[idx * stride_gate], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(gateF, tmpBf, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (mode == 0 || mode == 1) {
            AscendC::DataCopy(tmpBf, shiftGm[idx * stride_shift], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(shiftF, tmpBf, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(tmpBf, scaleGm[idx * stride_scale], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(weffF, tmpBf, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(tmpBf, wGm[0], H);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(uf, tmpBf, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(weffF, weffF, 1.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(weffF, weffF, uf, H);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void Process()
    {
        if (lo >= hi) return;
        auto gateF = gateFBuf.Get<float>(), weffF = weffFBuf.Get<float>(), shiftF = shiftFBuf.Get<float>();
        auto uf = ufBuf.Get<float>(), workF = workFBuf.Get<float>(), redF = redBuf.Get<float>();
        auto indLocal = indBuf.Get<int64_t>();
        int64_t prevIdx = -1;
        constexpr float invH = 1.0f / 5376.0f;
        for (int64_t chunkStart = lo; chunkStart < hi; chunkStart += IND_CHUNK) {
            const int64_t chunkEnd = (chunkStart + IND_CHUNK < hi) ? (chunkStart + IND_CHUNK) : hi;
            const uint32_t cnt = static_cast<uint32_t>(chunkEnd - chunkStart);
            const uint32_t alignedCnt = cnt & ~3U;
            if (stride_ind == 1 && alignedCnt > 0U) {
                AscendC::DataCopy(indLocal, indGm[chunkStart], alignedCnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            }
            int64_t r = chunkStart;
            while (r < chunkEnd) {
                const uint32_t rel = static_cast<uint32_t>(r - chunkStart);
                const int64_t curIdx =
                    (stride_ind == 1 && rel < alignedCnt) ? indLocal.GetValue(rel) : indGm.GetValue(r * stride_ind);
                int64_t runEnd = r + 1;
                while (runEnd < chunkEnd) {
                    const uint32_t nrel = static_cast<uint32_t>(runEnd - chunkStart);
                    const int64_t nxt = (stride_ind == 1 && nrel < alignedCnt) ? indLocal.GetValue(nrel)
                                                                               : indGm.GetValue(runEnd * stride_ind);
                    if (nxt != curIdx) break;
                    ++runEnd;
                }
                if (curIdx != prevIdx) {
                    LoadTables(curIdx, gateF, weffF, shiftF, uf, workF);
                    prevIdx = curIdx;
                }
                const int64_t runLen = runEnd - r;
                CopyIn(r);
                for (int64_t k = 0; k < runLen; ++k) {
                    if (k + 1 < runLen) CopyIn(r + k + 1);
                    Compute(gateF, weffF, shiftF, uf, workF, redF, invH);
                    CopyOut(r + k);
                }
                r = runEnd;
            }
        }
    }

  private:
    __aicore__ inline void CopyIn(int64_t row)
    {
        auto inLocal = inQueue.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inLocal[0], resGm[row * stride_res], H);
        if (mode == 0 || mode == 2) AscendC::DataCopy(inLocal[H], brGm[row * stride_branch], H);
        inQueue.EnQue(inLocal);
    }

#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 2)
    __aicore__ inline void Normalize5376Vector(AscendC::LocalTensor<float>& uf,
                                               AscendC::LocalTensor<float>& redF, float invH)
    {
        AscendC::Add(redF[0], redF[0], redF[64], 42);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(redF[64], redF[0], 42, 1, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(redF[64], redF[64], invH, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redF[64], redF[64], eps, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Rsqrt(redF[72], redF[64], 8);
        AscendC::PipeBarrier<PIPE_V>();
        // Preserve exact scalar multiply associativity: y0 * (1.5f + ((-0.5f * x) * y0) * y0)
        AscendC::Muls(redF[80], redF[64], -0.5f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(redF[80], redF[80], redF[72], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(redF[80], redF[80], redF[72], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redF[80], redF[80], 1.5f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(redF[88], redF[72], redF[80], 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(redF[0].ReinterpretCast<uint32_t>(), redF[88].ReinterpretCast<uint32_t>(), 1U,
                      AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::Mul<float, false>(uf, uf, redF[0], uint64_t{0}, 84U,
                                   AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
    }
#else
    __aicore__ inline float ReduceAndInvRms(AscendC::LocalTensor<float>& redF, float invH)
    {
        AscendC::Add(redF[0], redF[0], redF[64], 42);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(redF[64], redF[0], 42, 1, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(redF[64], redF[64], invH, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redF[64], redF[64], eps, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Rsqrt(redF[72], redF[64], 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        const float x = redF.GetValue(64), y0 = redF.GetValue(72);
        const float inv = y0 * (1.5f - 0.5f * x * y0 * y0);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        return inv;
    }
#endif

    __aicore__ inline void Compute(AscendC::LocalTensor<float>& gateF, AscendC::LocalTensor<float>& weffF,
                                   AscendC::LocalTensor<float>& shiftF, AscendC::LocalTensor<float>& uf,
                                   AscendC::LocalTensor<float>& workF, AscendC::LocalTensor<float>& redF, float invH)
    {
        auto inLocal = inQueue.DeQue<bfloat16_t>(), outLocal = outQueue.AllocTensor<bfloat16_t>();
        if (mode == 0) {
#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 1)
            AscendC::Cast(uf, inLocal[0], AscendC::RoundMode::CAST_NONE, H);
            AscendC::Cast(workF, inLocal[H], AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(workF, workF, gateF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(uf, uf, workF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outLocal[0], uf, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(uf, outLocal[0], AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(workF, uf, uf, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(redF[0], workF[0], 64, 42, 1, 1, 8);
            AscendC::WholeReduceSum<float>(redF[64], workF[HALF], 64, 42, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#else
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t off = h * HALF;
                AscendC::Cast(uf[off], inLocal[off], AscendC::RoundMode::CAST_NONE, HALF);
                AscendC::Cast(workF, inLocal[H + off], AscendC::RoundMode::CAST_NONE, HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(workF, workF, gateF[off], HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(uf[off], uf[off], workF, HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outLocal[off], uf[off], AscendC::RoundMode::CAST_RINT, HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(uf[off], outLocal[off], AscendC::RoundMode::CAST_NONE, HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(workF, uf[off], uf[off], HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(redF[h * 64U], workF, 64, 42, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }
#endif
#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 2)
            Normalize5376Vector(uf, redF, invH);
#else
            const float inv = ReduceAndInvRms(redF, invH);
            AscendC::Muls(uf, uf, inv, H);
#endif
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(uf, uf, weffF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(uf, uf, shiftF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outLocal[H], uf, AscendC::RoundMode::CAST_RINT, H);
        } else if (mode == 1) {
            AscendC::Cast(uf, inLocal[0], AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 1)
            AscendC::Mul(workF, uf, uf, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(redF[0], workF[0], 64, 42, 1, 1, 8);
            AscendC::WholeReduceSum<float>(redF[64], workF[HALF], 64, 42, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#else
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t off = h * HALF;
                AscendC::Mul(workF, uf[off], uf[off], HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(redF[h * 64U], workF, 64, 42, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }
#endif
#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 2)
            Normalize5376Vector(uf, redF, invH);
#else
            const float inv = ReduceAndInvRms(redF, invH);
            AscendC::Muls(uf, uf, inv, H);
#endif
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(uf, uf, weffF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(uf, uf, shiftF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outLocal[0], uf, AscendC::RoundMode::CAST_RINT, H);
        } else {
#if defined(H3_V49_MOD5376_MODE) && (H3_V49_MOD5376_MODE >= 1)
            AscendC::Cast(uf, inLocal[0], AscendC::RoundMode::CAST_NONE, H);
            AscendC::Cast(workF, inLocal[H], AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(workF, workF, gateF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(uf, uf, workF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outLocal[0], uf, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
#else
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t off = h * HALF;
                AscendC::Cast(uf[off], inLocal[off], AscendC::RoundMode::CAST_NONE, HALF);
                AscendC::Cast(workF, inLocal[H + off], AscendC::RoundMode::CAST_NONE, HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(workF, workF, gateF[off], HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(uf[off], uf[off], workF, HALF);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outLocal[off], uf[off], AscendC::RoundMode::CAST_RINT, HALF);
                AscendC::PipeBarrier<PIPE_V>();
            }
#endif
        }
        inQueue.FreeTensor(inLocal);
        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOut(int64_t row)
    {
        auto outLocal = outQueue.DeQue<bfloat16_t>();
        if (mode == 0) {
            AscendC::DataCopy(resOutGm[row * H], outLocal[0], H);
            AscendC::DataCopy(modOutGm[row * H], outLocal[H], H);
        } else if (mode == 1) {
            AscendC::DataCopy(modOutGm[row * H], outLocal[0], H);
        } else {
            AscendC::DataCopy(resOutGm[row * H], outLocal[0], H);
        }
        outQueue.FreeTensor(outLocal);
    }

    int64_t rows = 0, stride_res = 0, stride_gate = 0, stride_branch = 0, stride_shift = 0, stride_scale = 0, stride_ind = 0;
    float eps = 1e-5f;
    int32_t mode = 0;
    int64_t lo = 0, hi = 0;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> gateFBuf, weffFBuf, shiftFBuf, ufBuf, workFBuf, redBuf, indBuf;
    AscendC::GlobalTensor<bfloat16_t> resGm, brGm, gateGm, wGm, shiftGm, scaleGm, resOutGm, modOutGm;
    AscendC::GlobalTensor<int64_t> indGm;
};

// ============================================================================
// Kernel 5: Fused QKV -> QK-RMSNorm + RoPE -> BNSD (BF16 or FP16 padded!)
//   Template parameter OutElem: bfloat16_t or half!
//   Supports padded stride (padded >= used) and zeros [used..padded) tail!
// ============================================================================
template <typename OutElem, uint32_t BT, uint32_t HGRP, uint32_t OH>
class QkvBnsdKernel {
  public:
    static constexpr uint32_t VROWS = BT * OH;
    static constexpr uint32_t D = 128;
    static constexpr uint32_t ROT = 96;
    static constexpr uint32_t HALF_ROT = 48;

    __aicore__ inline QkvBnsdKernel() {}

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR rope, GM_ADDR qw, GM_ADDR kw, GM_ADDR bq, GM_ADDR bk, GM_ADDR bv,
                                int64_t used_, int64_t padded_, int64_t rope_stride_, int32_t num_heads_, float eps_,
                                float q_scale_ = 1.0f)
    {
        used = used_; padded = padded_; rope_stride = rope_stride_; num_heads = num_heads_; eps = eps_;
        q_scale = q_scale_;
        qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv));
        ropeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rope));
        qwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qw));
        kwGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(kw));
        bqGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutElem*>(bq));
        bkGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutElem*>(bk));
        bvGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutElem*>(bv));
        h3_try_disable_l2_cache(qkvGm);
        h3_try_disable_l2_cache(bqGm);
        h3_try_disable_l2_cache(bkGm);
        h3_try_disable_l2_cache(bvGm);

        pipe.InitBuffer(inQueue, 2, BT * HGRP * D * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, 2, VROWS * D * sizeof(OutElem));
        pipe.InitBuffer(xFBuf, VROWS * D * sizeof(float));
        pipe.InitBuffer(sqFBuf, VROWS * D * sizeof(float));
        pipe.InitBuffer(cosFBuf, BT * HALF_ROT * sizeof(float));
        pipe.InitBuffer(sinFBuf, BT * HALF_ROT * sizeof(float));
        pipe.InitBuffer(redBuf, VROWS * 16U * sizeof(float));
        pipe.InitBuffer(invBuf, 512U * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t nblk = AscendC::GetBlockNum();
        const uint32_t N = static_cast<uint32_t>(num_heads);
        const uint32_t nGroups = N / HGRP;
        const uint32_t tTiles = static_cast<uint32_t>((used + BT - 1) / BT);
        const uint32_t tLo = bid * tTiles / nblk;
        const uint32_t tHi = (bid + 1U) * tTiles / nblk;

        auto xF = xFBuf.Get<float>();
        auto sqF = sqFBuf.Get<float>();
        auto cosF = cosFBuf.Get<float>();
        auto sinF = sinFBuf.Get<float>();
        auto redF = redBuf.Get<float>();
        auto invAll = invBuf.Get<float>();
        auto qwF = invAll[256];
        auto kwF = invAll[384];

        if (tLo < tHi) {
            auto tmpW = xF.ReinterpretCast<bfloat16_t>();
            AscendC::DataCopy(tmpW[0], qwGm[0], D);
            AscendC::DataCopy(tmpW[D], kwGm[0], D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(qwF, tmpW[0], AscendC::RoundMode::CAST_NONE, D);
            AscendC::Cast(kwF, tmpW[D], AscendC::RoundMode::CAST_NONE, D);
            AscendC::PipeBarrier<PIPE_V>();
            if (q_scale != 1.0f) {
                AscendC::Muls(qwF, qwF, q_scale, D);
                AscendC::PipeBarrier<PIPE_V>();
            }

            const uint32_t rowBlocks = 3U * N * 8U;
            const uint32_t ropeRowBlocks = static_cast<uint32_t>(rope_stride) / 16U;

            {
                const int64_t t0 = static_cast<int64_t>(tLo) * BT;
                const uint32_t curBt = static_cast<uint32_t>((t0 + BT <= used) ? BT : (used - t0));
                CopyInPart(t0, 0, 0, curBt, N, rowBlocks);
            }

            for (uint32_t ti = tLo; ti < tHi; ++ti) {
                const int64_t t0 = static_cast<int64_t>(ti) * BT;
                const uint32_t curBt = static_cast<uint32_t>((t0 + BT <= used) ? BT : (used - t0));

                LoadAndUnpackRope(t0, curBt, ropeRowBlocks, cosF, sinF, xF);

                for (uint32_t g = 0; g < nGroups; ++g) {
                    const uint32_t h0 = g * HGRP;

                    CopyInPart(t0, h0, 1, curBt, N, rowBlocks);
                    ComputeAndStreamQK(bqGm, t0, h0, curBt, qwF, cosF, sinF, xF, sqF, redF, invAll);

                    CopyInPart(t0, h0, 2, curBt, N, rowBlocks);
                    ComputeAndStreamQK(bkGm, t0, h0, curBt, kwF, cosF, sinF, xF, sqF, redF, invAll);

                    if (g + 1U < nGroups) {
                        CopyInPart(t0, (g + 1U) * HGRP, 0, curBt, N, rowBlocks);
                    } else if (ti + 1U < tHi) {
                        const int64_t nt0 = static_cast<int64_t>(ti + 1U) * BT;
                        const uint32_t nBt = static_cast<uint32_t>((nt0 + BT <= used) ? BT : (used - nt0));
                        CopyInPart(nt0, 0, 0, nBt, N, rowBlocks);
                    }
                    StreamV(t0, h0, curBt, xF);
                }
            }
        }

        // Zero [used..padded) tail across all N heads (supports N=28 and N=56 with any nblk)
        if (padded > used && bid < N) {
            const int64_t tail = padded - used;
            auto zOut = outQueue.AllocTensor<OutElem>();
            AscendC::Duplicate<uint16_t>(zOut.template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0),
                                         VROWS * D);
            AscendC::PipeBarrier<PIPE_ALL>();
            outQueue.EnQue(zOut);
            auto zDeq = outQueue.DeQue<OutElem>();
            for (uint32_t h = bid; h < N; h += nblk) {
                for (int64_t t = 0; t < tail; t += VROWS) {
                    const uint32_t cur = static_cast<uint32_t>((t + VROWS <= tail) ? VROWS : (tail - t));
                    const int64_t gOff = (static_cast<int64_t>(h) * padded + used + t) * D;
                    AscendC::DataCopy(bqGm[gOff], zDeq, cur * D);
                    AscendC::DataCopy(bkGm[gOff], zDeq, cur * D);
                    AscendC::DataCopy(bvGm[gOff], zDeq, cur * D);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            outQueue.FreeTensor(zDeq);
        }
    }

  private:
    __aicore__ inline void LoadAndUnpackRope(int64_t t0, uint32_t curBt, uint32_t ropeRowBlocks,
                                             AscendC::LocalTensor<float>& cosF, AscendC::LocalTensor<float>& sinF,
                                             AscendC::LocalTensor<float>& scratchF)
    {
        // Wait for any prior PIPE_V consumer of scratchF (e.g. StreamV FP16 Cast) before MTE2 overwrites it!
        // Use EVENT_ID3 (disjoint from TQue<VECIN, 2> EVENT_ID0/1) to avoid pipeline event collision.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        auto rawBf = scratchF.ReinterpretCast<bfloat16_t>();
        auto ropeLocal = rawBf[0];
        auto tmpCosBf = rawBf[BT * ROT];
        auto tmpSinBf = rawBf[BT * ROT + BT * HALF_ROT];
        AscendC::DataCopyParams rp{static_cast<uint16_t>(curBt), 6, static_cast<uint16_t>(ropeRowBlocks - 6U), 0};
        AscendC::DataCopy(ropeLocal, ropeGm[t0 * rope_stride], rp);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::DataCopyParams cs{static_cast<uint16_t>(curBt), 3, 3, 0};
        AscendC::DataCopy(tmpCosBf, ropeLocal[0], cs);
        AscendC::DataCopy(tmpSinBf, ropeLocal[HALF_ROT], cs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(cosF, tmpCosBf, AscendC::RoundMode::CAST_NONE, curBt * HALF_ROT);
        AscendC::Cast(sinF, tmpSinBf, AscendC::RoundMode::CAST_NONE, curBt * HALF_ROT);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInPart(int64_t t0, uint32_t h0, uint32_t part, uint32_t curBt, uint32_t N,
                                      uint32_t rowBlocks)
    {
        auto inLocal = inQueue.AllocTensor<bfloat16_t>();
        const int64_t off = (t0 * static_cast<int64_t>(3U * N) + static_cast<int64_t>(part * N + h0)) * D;
        AscendC::DataCopyParams p{static_cast<uint16_t>(curBt), static_cast<uint16_t>(HGRP * 8U),
                                  static_cast<uint16_t>(rowBlocks - HGRP * 8U), 0};
        AscendC::DataCopy(inLocal, qkvGm[off], p);
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void ComputeAndStreamQK(AscendC::GlobalTensor<OutElem>& dstGm, int64_t t0, uint32_t h0,
                                              uint32_t curBt, AscendC::LocalTensor<float>& wF,
                                              AscendC::LocalTensor<float>& cosF, AscendC::LocalTensor<float>& sinF,
                                              AscendC::LocalTensor<float>& xF, AscendC::LocalTensor<float>& sqF,
                                              AscendC::LocalTensor<float>& redF, AscendC::LocalTensor<float>& invAll)
    {
        auto inLocal = inQueue.DeQue<bfloat16_t>();
        const uint32_t nRows = curBt * OH;
        const uint32_t nElem = nRows * D;
        const uint32_t nRot = nRows * HALF_ROT;
        const uint32_t hRot = curBt * HALF_ROT;
        auto varF = invAll[0], invF = invAll[64], nrT1 = invAll[128], nrT2 = invAll[192];

        for (uint32_t k0 = 0; k0 < HGRP; k0 += OH) {
            auto outLocal = outQueue.AllocTensor<OutElem>();
            auto gatherBf = outLocal.template ReinterpretCast<bfloat16_t>();
            if constexpr (HGRP == 1) {
                AscendC::Cast(xF, inLocal, AscendC::RoundMode::CAST_NONE, nElem);
                inQueue.FreeTensor(inLocal);
            } else {
                AscendC::DataCopyParams gatherH{static_cast<uint16_t>(curBt), 8,
                                                static_cast<uint16_t>((HGRP - 1U) * 8U), 0};
                for (uint32_t v = 0; v < OH; ++v) {
                    AscendC::DataCopy(gatherBf[v * curBt * D], inLocal[(k0 + v) * D], gatherH);
                }
                if (k0 + OH >= HGRP) inQueue.FreeTensor(inLocal);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xF, gatherBf, AscendC::RoundMode::CAST_NONE, nElem);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(sqF, xF, xF, nElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float>(redF, sqF, static_cast<uint8_t>(nRows * 2U), 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum<float>(varF, redF, 16, static_cast<uint8_t>(nRows), 1, 1, 2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(varF, varF, 1.0f / 128.0f, nRows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(varF, varF, eps, nRows);
            AscendC::PipeBarrier<PIPE_V>();
            ExactRsqrt(invF, varF, nrT1, nrT2, nRows);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(sqF.ReinterpretCast<uint32_t>(), invF.ReinterpretCast<uint32_t>(),
                          static_cast<uint8_t>((nRows + 7U) / 8U), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            AscendC::Mul<float, false>(xF[0], xF[0], sqF, static_cast<uint64_t>(0), static_cast<uint8_t>(nRows),
                                       AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Mul<float, false>(xF[64], xF[64], sqF, static_cast<uint64_t>(0), static_cast<uint8_t>(nRows),
                                       AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(xF[0], xF[0], wF[0], static_cast<uint64_t>(0), static_cast<uint8_t>(nRows),
                                       AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::Mul<float, false>(xF[64], xF[64], wF[64], static_cast<uint64_t>(0), static_cast<uint8_t>(nRows),
                                       AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
            AscendC::PipeBarrier<PIPE_V>();

            if constexpr (std::is_same_v<OutElem, half>) {
                // Direct FP32 RoPE -> half output (no intermediate BF16 rounding!)
                AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_NONE, nElem);
                AscendC::PipeBarrier<PIPE_V>();
                auto y0F = sqF[0], y1F = sqF[VROWS * HALF_ROT];
                AscendC::DataCopyParams ext48F{static_cast<uint16_t>(nRows), 6, 10, 0};
                AscendC::DataCopy(y0F, xF[0], ext48F);
                AscendC::DataCopy(y1F, xF[HALF_ROT], ext48F);
                AscendC::PipeBarrier<PIPE_V>();

                auto r0F = xF[0], r1F = xF[VROWS * HALF_ROT];
                auto rotOut = xF[2U * VROWS * HALF_ROT].ReinterpretCast<half>();
                for (uint32_t v = 0; v < OH; ++v) {
                    const uint32_t off = v * hRot;
                    AscendC::Mul(r0F[off], y0F[off], cosF, hRot);
                    AscendC::Mul(r1F[off], y1F[off], sinF, hRot);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(r0F, r0F, r1F, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rotOut, r0F, AscendC::RoundMode::CAST_NONE, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopyParams ins48H{static_cast<uint16_t>(nRows), 3, 0, 5};
                AscendC::DataCopy(outLocal[0], rotOut, ins48H);

                for (uint32_t v = 0; v < OH; ++v) {
                    const uint32_t off = v * hRot;
                    AscendC::Mul(r0F[off], y1F[off], cosF, hRot);
                    AscendC::Mul(r1F[off], y0F[off], sinF, hRot);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(r0F, r0F, r1F, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rotOut, r0F, AscendC::RoundMode::CAST_NONE, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(outLocal[HALF_ROT], rotOut, ins48H);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_RINT, nElem);
                AscendC::PipeBarrier<PIPE_V>();
                auto tmpBf = xF.ReinterpretCast<bfloat16_t>();
                auto tmpBf0 = tmpBf[0], tmpBf1 = tmpBf[VROWS * HALF_ROT];
                AscendC::DataCopyParams ext48Bf{static_cast<uint16_t>(nRows), 3, 5, 0};
                AscendC::DataCopy(tmpBf0, outLocal[0], ext48Bf);
                AscendC::DataCopy(tmpBf1, outLocal[HALF_ROT], ext48Bf);
                AscendC::PipeBarrier<PIPE_V>();
                auto y0F = sqF[0], y1F = sqF[VROWS * HALF_ROT];
                AscendC::Cast(y0F, tmpBf0, AscendC::RoundMode::CAST_NONE, nRot);
                AscendC::Cast(y1F, tmpBf1, AscendC::RoundMode::CAST_NONE, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                auto r0F = xF[0], r1F = xF[VROWS * HALF_ROT];
                auto rotBf = xF[2U * VROWS * HALF_ROT].ReinterpretCast<bfloat16_t>();
                for (uint32_t v = 0; v < OH; ++v) {
                    const uint32_t off = v * hRot;
                    AscendC::Mul(r0F[off], y0F[off], cosF, hRot);
                    AscendC::Mul(r1F[off], y1F[off], sinF, hRot);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(r0F, r0F, r1F, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rotBf, r0F, AscendC::RoundMode::CAST_RINT, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopyParams ins48Bf{static_cast<uint16_t>(nRows), 3, 0, 5};
                AscendC::DataCopy(outLocal[0], rotBf, ins48Bf);
                for (uint32_t v = 0; v < OH; ++v) {
                    const uint32_t off = v * hRot;
                    AscendC::Mul(r0F[off], y1F[off], cosF, hRot);
                    AscendC::Mul(r1F[off], y0F[off], sinF, hRot);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(r0F, r0F, r1F, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rotBf, r0F, AscendC::RoundMode::CAST_RINT, nRot);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(outLocal[HALF_ROT], rotBf, ins48Bf);
                AscendC::PipeBarrier<PIPE_V>();
            }

            outQueue.EnQue(outLocal);
            auto deq = outQueue.DeQue<OutElem>();
            for (uint32_t v = 0; v < OH; ++v) {
                const int64_t gOff = (static_cast<int64_t>(h0 + k0 + v) * padded + t0) * D;
                AscendC::DataCopy(dstGm[gOff], deq[v * curBt * D], curBt * D);
            }
            outQueue.FreeTensor(deq);
        }
    }

    __aicore__ inline void StreamV(int64_t t0, uint32_t h0, uint32_t curBt, AscendC::LocalTensor<float>& xF)
    {
        auto inLocal = inQueue.DeQue<bfloat16_t>();
        const uint32_t nElem = curBt * OH * D;
        for (uint32_t k0 = 0; k0 < HGRP; k0 += OH) {
            auto outLocal = outQueue.AllocTensor<OutElem>();
            auto gatherBf = outLocal.template ReinterpretCast<bfloat16_t>();
            if constexpr (HGRP == 1) {
                if constexpr (std::is_same_v<OutElem, half>) {
                    AscendC::Cast(xF, inLocal, AscendC::RoundMode::CAST_NONE, nElem);
                    inQueue.FreeTensor(inLocal);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_NONE, nElem);
                } else {
                    AscendC::DataCopy(outLocal, inLocal, nElem);
                    inQueue.FreeTensor(inLocal);
                }
            } else {
                AscendC::DataCopyParams gatherH{static_cast<uint16_t>(curBt), 8,
                                                static_cast<uint16_t>((HGRP - 1U) * 8U), 0};
                for (uint32_t v = 0; v < OH; ++v) {
                    AscendC::DataCopy(gatherBf[v * curBt * D], inLocal[(k0 + v) * D], gatherH);
                }
                if (k0 + OH >= HGRP) inQueue.FreeTensor(inLocal);
                if constexpr (std::is_same_v<OutElem, half>) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(xF, gatherBf, AscendC::RoundMode::CAST_NONE, nElem);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_NONE, nElem);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            outQueue.EnQue(outLocal);
            auto deq = outQueue.DeQue<OutElem>();
            for (uint32_t v = 0; v < OH; ++v) {
                const int64_t gOff = (static_cast<int64_t>(h0 + k0 + v) * padded + t0) * D;
                AscendC::DataCopy(bvGm[gOff], deq[v * curBt * D], curBt * D);
            }
            outQueue.FreeTensor(deq);
        }
    }

    int64_t used = 0, padded = 0, rope_stride = 0;
    int32_t num_heads = 0;
    float eps = 1e-5f;
    float q_scale = 1.0f;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> xFBuf, sqFBuf, cosFBuf, sinFBuf, redBuf, invBuf;
    AscendC::GlobalTensor<bfloat16_t> qkvGm, ropeGm, qwGm, kwGm;
    AscendC::GlobalTensor<OutElem> bqGm, bkGm, bvGm;
};

// ============================================================================
// Kernel 6: VaeQkvMte2Kernel (BT=8, async outQueue V, 26.37 ms at B=111)
// ============================================================================
template <uint32_t BT, typename SrcT = bfloat16_t, bool UseRowScale = false, bool UseBias = false>
class VaeQkvMte2Kernel {
  public:
    static constexpr uint32_t H = 16, D = 64, STRIDE_H = 192, ROWS = BT * H, MAX_CACHED_S = 288;
    static constexpr uint32_t TILES_PER_CHUNK = 8, SC_CHUNK = BT * TILES_PER_CHUNK; // 64 rows per scale load

    __aicore__ inline VaeQkvMte2Kernel() {}

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR cos_ptr, GM_ADDR sin_ptr, GM_ADDR q_out, GM_ADDR k_out,
                                GM_ADDR v_out, int32_t batch_, int32_t seq_, float eps_, GM_ADDR ag_s = nullptr,
                                float scale_mult_ = 16.0f, GM_ADDR bias = nullptr, bool roundBase_ = false)
    {
        batch = batch_; seq = seq_; eps = eps_; scaleMult = scale_mult_;
        qkvGm.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(qkv));
        cosGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_ptr));
        sinGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin_ptr));
        qOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out));
        kOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_out));
        vOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_out));
        if constexpr (UseRowScale) {
            agScGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ag_s));
        }
        pipe.InitBuffer(inQueue, 2, ROWS * D * sizeof(SrcT));
        pipe.InitBuffer(outQueue, 2, ROWS * D * sizeof(bfloat16_t));
        pipe.InitBuffer(xFBuf, ROWS * D * sizeof(float));
        pipe.InitBuffer(sqFBuf, ROWS * D * sizeof(float));
        pipe.InitBuffer(cosCacheBuf, MAX_CACHED_S * 16U * sizeof(float));
        pipe.InitBuffer(sinCacheBuf, MAX_CACHED_S * 16U * sizeof(float));
        pipe.InitBuffer(cFBuf, BT * 128U * sizeof(float));
        pipe.InitBuffer(invBuf, (512U + SC_CHUNK) * sizeof(float));
        if constexpr (UseBias) {
            roundBase = roundBase_;
            biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias));
            pipe.InitBuffer(biasF, 3U * H * D * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        const uint32_t bid = AscendC::GetBlockIdx(), nblk = AscendC::GetBlockNum();
        const uint32_t S = static_cast<uint32_t>(seq), totalTokens = static_cast<uint32_t>(batch) * S;
        const uint32_t totalTiles = (totalTokens + BT - 1U) / BT;
        const uint32_t lo = bid * totalTiles / nblk, hi = (bid + 1U) * totalTiles / nblk;
        if (lo >= hi) return;

        auto xF = xFBuf.Get<float>(), sqF = sqFBuf.Get<float>();
        auto cosCacheF = cosCacheBuf.Get<float>(), sinCacheF = sinCacheBuf.Get<float>();
        auto cF = cFBuf.Get<float>(), invBufLocal = invBuf.Get<float>();
        auto scLocal = invBufLocal[512];

        const bool cached = (S <= MAX_CACHED_S);
        if (cached) {
            auto tmpBf = xF.ReinterpretCast<bfloat16_t>();
            AscendC::DataCopyParams cp{static_cast<uint16_t>(S), 1, 1, 0};
            AscendC::DataCopy(tmpBf[0], cosGm[0], cp);
            AscendC::DataCopy(tmpBf[MAX_CACHED_S * 16U], sinGm[0], cp);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(cosCacheF, tmpBf[0], AscendC::RoundMode::CAST_NONE, S * 16U);
            AscendC::Cast(sinCacheF, tmpBf[MAX_CACHED_S * 16U], AscendC::RoundMode::CAST_NONE, S * 16U);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if constexpr (UseBias) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            auto tmp = xF.ReinterpretCast<bfloat16_t>();
            auto b = biasF.Get<float>();
            const AscendC::DataCopyParams pack{H, 4, 8, 0};
            for (uint32_t p = 0; p < 3; ++p) AscendC::DataCopy(tmp[p * H * D], biasGm[p * D], pack);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(b, tmp, AscendC::RoundMode::CAST_NONE, 3U * H * D);
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t firstBt = ((lo * BT + BT) <= totalTokens) ? BT : (totalTokens - lo * BT);
        CopyInPart(lo * BT, firstBt, 0);
        for (uint32_t chunkTi = lo; chunkTi < hi; chunkTi += TILES_PER_CHUNK) {
            const uint32_t chunkEndTi = (chunkTi + TILES_PER_CHUNK < hi) ? (chunkTi + TILES_PER_CHUNK) : hi;
            const uint32_t t0First = chunkTi * BT;
            const uint32_t chunkTokEnd = (chunkEndTi * BT <= totalTokens) ? (chunkEndTi * BT) : totalTokens;
            const uint32_t chunkToks = chunkTokEnd - t0First;
            if constexpr (UseRowScale) {
                AscendC::DataCopyPad(scLocal, agScGm[t0First],
                                     AscendC::DataCopyExtParams(1, chunkToks * sizeof(float), 0, 0, 0),
                                     AscendC::DataCopyPadExtParams<float>(false, 0, 0, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
            }
            for (uint32_t ti = chunkTi; ti < chunkEndTi; ++ti) {
                const uint32_t t0 = ti * BT;
                const uint32_t curBt = (t0 + BT <= totalTokens) ? BT : (totalTokens - t0);
                float sr[BT];
                if constexpr (UseRowScale) {
                    const uint32_t scOff = (ti - chunkTi) * BT;
                    for (uint32_t bt = 0; bt < curBt; ++bt) sr[bt] = scLocal.GetValue(scOff + bt) * scaleMult;
                }
                CopyInPart(t0, curBt, 1);
                BuildCosSin(t0, curBt, cached, xF, cosCacheF, sinCacheF, cF);
                ComputeQK(curBt, xF, sqF, cF, invBufLocal, sr, 0);
                CopyOutPart(qOutGm, t0, curBt);

                CopyInPart(t0, curBt, 2);
                ComputeQK(curBt, xF, sqF, cF, invBufLocal, sr, 1);
                CopyOutPart(kOutGm, t0, curBt);

                if (ti + 1U < hi) {
                    const uint32_t nxtT0 = (ti + 1U) * BT;
                    const uint32_t nxtBt = (nxtT0 + BT <= totalTokens) ? BT : (totalTokens - nxtT0);
                    CopyInPart(nxtT0, nxtBt, 0);
                }
                auto inLocal = inQueue.DeQue<SrcT>();
                auto outLocal = outQueue.AllocTensor<bfloat16_t>();
                if constexpr (UseRowScale) {
                    const uint32_t nElem = curBt * H * D;
                    AscendC::Cast(xF, inLocal, AscendC::RoundMode::CAST_NONE, nElem);
                    inQueue.FreeTensor(inLocal);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t bt = 0; bt < curBt; ++bt) {
                        AscendC::Muls(xF[bt * H * D], xF[bt * H * D], sr[bt], H * D);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    if constexpr (UseBias) AddBias(xF, outLocal, curBt, 2);
                    AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_RINT, nElem);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::DataCopy(outLocal, inLocal, curBt * H * D);
                    inQueue.FreeTensor(inLocal);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                outQueue.EnQue(outLocal);
                CopyOutPart(vOutGm, t0, curBt);
            }
            if constexpr (UseRowScale) {
                if (chunkEndTi < hi) {
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                }
            }
        }
    }

  private:
    __aicore__ inline void CopyInPart(uint32_t t0, uint32_t curBt, uint32_t part)
    {
        auto inLocal = inQueue.AllocTensor<SrcT>();
        AscendC::DataCopyParams ext64{static_cast<uint16_t>(curBt * H), 4, 8, 0};
        AscendC::DataCopy(inLocal, qkvGm[static_cast<int64_t>(t0) * H * STRIDE_H + part * D], ext64);
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void BuildCosSin(uint32_t t0, uint32_t curBt, bool cached, AscendC::LocalTensor<float>& xF,
                                       AscendC::LocalTensor<float>& cosCacheF, AscendC::LocalTensor<float>& sinCacheF,
                                       AscendC::LocalTensor<float>& cF)
    {
        const uint32_t S = static_cast<uint32_t>(seq);
        if (cached) {
            uint32_t done = 0U;
            uint32_t srcS = t0 % S;
            while (done < curBt) {
                const uint32_t rem = curBt - done;
                const uint32_t cnt = (srcS + rem <= S) ? rem : (S - srcS);
                const AscendC::DataCopyParams rep{static_cast<uint16_t>(cnt), 2, 0, 6};
                auto cDst = cF[done * 64U];
                auto sDst = cF[BT * 64U + done * 64U];
                AscendC::DataCopy(cDst[0], cosCacheF[srcS * 16U], rep);
                AscendC::DataCopy(cDst[16], cosCacheF[srcS * 16U], rep);
                AscendC::DataCopy(cDst[32], cosCacheF[srcS * 16U], rep);
                AscendC::DataCopy(cDst[48], cosCacheF[srcS * 16U], rep);
                AscendC::DataCopy(sDst[0], sinCacheF[srcS * 16U], rep);
                AscendC::DataCopy(sDst[16], sinCacheF[srcS * 16U], rep);
                AscendC::DataCopy(sDst[32], sinCacheF[srcS * 16U], rep);
                AscendC::DataCopy(sDst[48], sinCacheF[srcS * 16U], rep);
                done += cnt;
                srcS = 0U;
            }
        } else {
            auto tmpBf = xF.ReinterpretCast<bfloat16_t>();
            uint32_t sIdx = t0 % S;
            for (uint32_t bt = 0; bt < curBt; ++bt) {
                AscendC::DataCopy(tmpBf[0], cosGm[sIdx * 32U], 16U);
                AscendC::DataCopy(tmpBf[16], sinGm[sIdx * 32U], 16U);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                auto cos64 = cF[bt * 64U], sin64 = cF[BT * 64U + bt * 64U];
                AscendC::Cast(cos64[0], tmpBf[0], AscendC::RoundMode::CAST_NONE, 16U);
                AscendC::Cast(sin64[0], tmpBf[16], AscendC::RoundMode::CAST_NONE, 16U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(cos64[16], cos64[0], 16U);
                AscendC::DataCopy(sin64[16], sin64[0], 16U);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(cos64[32], cos64[0], 32U);
                AscendC::DataCopy(sin64[32], sin64[0], 32U);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                if (++sIdx == S) sIdx = 0U;
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeQK(uint32_t curBt, AscendC::LocalTensor<float>& xF, AscendC::LocalTensor<float>& sqF,
                                     AscendC::LocalTensor<float>& cF, AscendC::LocalTensor<float>& invBufLocal,
                                     const float* sr, uint32_t part)
    {
        auto inLocal = inQueue.DeQue<SrcT>();
        auto outLocal = outQueue.AllocTensor<bfloat16_t>();
        const uint32_t nRows = curBt * H, nElem = nRows * D, nRot = nRows * 16U;
        AscendC::Cast(xF, inLocal, AscendC::RoundMode::CAST_NONE, nElem);
        inQueue.FreeTensor(inLocal);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (UseBias) {
            for (uint32_t bt = 0; bt < curBt; ++bt)
                AscendC::Muls(xF[bt * H * D], xF[bt * H * D], sr[bt], H * D);
            AscendC::PipeBarrier<PIPE_V>();
            AddBias(xF, outLocal, curBt, part);
            AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_RINT, nElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xF, outLocal, AscendC::RoundMode::CAST_NONE, nElem);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mul(sqF, xF, xF, nElem);
        AscendC::PipeBarrier<PIPE_V>();
        auto varF = invBufLocal[0], invF = invBufLocal[128], nr1 = invBufLocal[256], nr2 = invBufLocal[384];
        AscendC::WholeReduceSum<float>(varF, sqF, 64, static_cast<uint8_t>(nRows), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(varF, varF, 1.0f / 64.0f, nRows);
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (UseRowScale && !UseBias) {
            // Exact RMSNorm scale invariance: RMSNorm(s_r * x; eps) == x / sqrt(mean(x^2) + eps / s_r^2) for s_r > 0
            for (uint32_t bt = 0; bt < curBt; ++bt) {
                const float s2 = sr[bt] * sr[bt];
                const float epsEff = eps / ((s2 > 1e-24f) ? s2 : 1e-24f);
                AscendC::Adds(varF[bt * H], varF[bt * H], epsEff, H);
            }
        } else {
            AscendC::Adds(varF, varF, eps, nRows);
        }
        AscendC::PipeBarrier<PIPE_V>();
        ExactRsqrt(invF, varF, nr1, nr2, nRows);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(sqF.ReinterpretCast<uint32_t>(), invF.ReinterpretCast<uint32_t>(),
                      static_cast<uint8_t>((nRows + 7U) / 8U), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        AscendC::Mul<float, false>(xF, xF, sqF, static_cast<uint64_t>(0), static_cast<uint8_t>(nRows),
                                   AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outLocal, xF, AscendC::RoundMode::CAST_RINT, nElem);
        AscendC::PipeBarrier<PIPE_V>();
        auto tmpBf = xF.ReinterpretCast<bfloat16_t>(), tmpBf0 = tmpBf[0], tmpBf1 = tmpBf[ROWS * 16U];
        AscendC::DataCopyParams ext16Bf{static_cast<uint16_t>(nRows), 1, 3, 0};
        AscendC::DataCopy(tmpBf0, outLocal[0], ext16Bf);
        AscendC::DataCopy(tmpBf1, outLocal[16], ext16Bf);
        AscendC::PipeBarrier<PIPE_V>();
        auto r0F = sqF[0], r1F = sqF[ROWS * 16U], t0F = sqF[2U * ROWS * 16U], t1F = sqF[3U * ROWS * 16U];
        AscendC::Cast(r0F, tmpBf0, AscendC::RoundMode::CAST_NONE, nRot);
        AscendC::Cast(r1F, tmpBf1, AscendC::RoundMode::CAST_NONE, nRot);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        for (uint32_t bt = 0; bt < curBt; ++bt) {
            const uint32_t base = bt * H * 16U;
            AscendC::Mul<float, false>(t0F[base], r0F[base], cF[bt * 64U], static_cast<uint64_t>(0), 4,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
            AscendC::Mul<float, false>(t1F[base], r1F[base], cF[BT * 64U + bt * 64U], static_cast<uint64_t>(0), 4,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(t0F, t0F, t1F, nRot);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmpBf0, t0F, AscendC::RoundMode::CAST_RINT, nRot);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopyParams ins16Bf{static_cast<uint16_t>(nRows), 1, 0, 3};
        AscendC::DataCopy(outLocal[0], tmpBf0, ins16Bf);
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        for (uint32_t bt = 0; bt < curBt; ++bt) {
            const uint32_t base = bt * H * 16U;
            AscendC::Mul<float, false>(t0F[base], r1F[base], cF[bt * 64U], static_cast<uint64_t>(0), 4,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
            AscendC::Mul<float, false>(t1F[base], r0F[base], cF[BT * 64U + bt * 64U], static_cast<uint64_t>(0), 4,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(t0F, t0F, t1F, nRot);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmpBf0, t0F, AscendC::RoundMode::CAST_RINT, nRot);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(outLocal[16], tmpBf0, ins16Bf);
        AscendC::PipeBarrier<PIPE_V>();
        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void AddBias(AscendC::LocalTensor<float> x, AscendC::LocalTensor<bfloat16_t> temp,
                                  uint32_t curBt, uint32_t part)
    {
        const uint32_t nElem = curBt * H * D;
        if (roundBase) {
            AscendC::Cast(temp, x, AscendC::RoundMode::CAST_RINT, nElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(x, temp, AscendC::RoundMode::CAST_NONE, nElem);
            AscendC::PipeBarrier<PIPE_V>();
        }
        auto b = biasF.Get<float>()[part * H * D];
        for (uint32_t bt = 0; bt < curBt; ++bt)
            AscendC::Add(x[bt * H * D], x[bt * H * D], b, H * D);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOutPart(AscendC::GlobalTensor<bfloat16_t>& dstGm, uint32_t t0, uint32_t curBt)
    {
        auto outLocal = outQueue.DeQue<bfloat16_t>();
        AscendC::DataCopy(dstGm[static_cast<int64_t>(t0) * H * D], outLocal, curBt * H * D);
        outQueue.FreeTensor(outLocal);
    }

    int32_t batch = 0, seq = 0;
    float eps = 1e-5f, scaleMult = 16.0f;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> xFBuf, sqFBuf, cosCacheBuf, sinCacheBuf, cFBuf, invBuf;
    AscendC::GlobalTensor<SrcT> qkvGm;
    AscendC::GlobalTensor<bfloat16_t> cosGm, sinGm, qOutGm, kOutGm, vOutGm;
    AscendC::GlobalTensor<float> agScGm;
    AscendC::GlobalTensor<bfloat16_t> biasGm;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> biasF;
    bool roundBase = false;
};

// ============================================================================
// Kernel 7: 100% VECTOR vgather Exact 0-Diff BF16 NCHW -> uint8 NHWC (0.451 ms!)
// ============================================================================
class Bf16NchwToNhwcU8VgatherKernel {
  public:
    static constexpr uint32_t BT = 2048, PAIRS = BT / 2U, OUT_U16 = 3U * PAIRS;
    __aicore__ inline Bf16NchwToNhwcU8VgatherKernel() {}
    __aicore__ inline void Init(GM_ADDR src, GM_ADDR dst, int64_t n_hw_, float s0_, float s1_, float s2_, float m0_,
                                float m1_, float m2_)
    {
        n_hw = n_hw_; s[0] = s0_; s[1] = s1_; s[2] = s2_; m[0] = m0_; m[1] = m1_; m[2] = m2_;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
        pipe.InitBuffer(inQueue, 2, 3U * BT * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, 2, 3U * BT * sizeof(uint8_t));
        pipe.InitBuffer(xFBuf, BT * sizeof(float));
        pipe.InitBuffer(i32Buf, BT * sizeof(int32_t));
        pipe.InitBuffer(tmpBfBuf, BT * sizeof(bfloat16_t));
        pipe.InitBuffer(h16Buf, BT * sizeof(half));
        pipe.InitBuffer(rgbU8Buf, 3U * BT * sizeof(uint8_t));
        pipe.InitBuffer(wBuf, OUT_U16 * sizeof(uint16_t));
        pipe.InitBuffer(t0Buf, PAIRS * sizeof(uint16_t));
        pipe.InitBuffer(t1Buf, PAIRS * sizeof(uint16_t));
        pipe.InitBuffer(maskLoBuf, PAIRS * sizeof(uint16_t));
        pipe.InitBuffer(maskHiBuf, PAIRS * sizeof(uint16_t));
        pipe.InitBuffer(idxTblBuf, OUT_U16 * sizeof(uint32_t));
    }
    __aicore__ inline uint32_t CurCount(int64_t ti) const
    {
        const int64_t rem = n_hw - ti * BT;
        return static_cast<uint32_t>(rem >= BT ? BT : rem);
    }
    __aicore__ inline void Process()
    {
        const uint32_t bid = AscendC::GetBlockIdx(), nblk = AscendC::GetBlockNum();
        const int64_t totalTiles = (n_hw + BT - 1) / BT;
        const int64_t lo = static_cast<int64_t>(bid) * totalTiles / static_cast<int64_t>(nblk);
        const int64_t hi = static_cast<int64_t>(bid + 1U) * totalTiles / static_cast<int64_t>(nblk);
        if (lo >= hi) return;
        auto xF = xFBuf.Get<float>();
        auto i32 = i32Buf.Get<int32_t>();
        auto tmpBf = tmpBfBuf.Get<bfloat16_t>();
        auto h16 = h16Buf.Get<half>();
        auto rgbU8 = rgbU8Buf.Get<uint8_t>();
        auto wLocal = wBuf.Get<uint16_t>(), t0 = t0Buf.Get<uint16_t>(), t1 = t1Buf.Get<uint16_t>();
        auto maskLo = maskLoBuf.Get<uint16_t>(), maskHi = maskHiBuf.Get<uint16_t>();
        auto idxTbl = idxTblBuf.Get<uint32_t>();
        AscendC::Duplicate<uint16_t>(maskLo, static_cast<uint16_t>(0x00FFU), PAIRS);
        AscendC::Duplicate<uint16_t>(maskHi, static_cast<uint16_t>(0xFF00U), PAIRS);
        for (uint32_t i = 0; i < PAIRS; ++i) {
            idxTbl.SetValue(3U * i + 0U, 2U * i);
            idxTbl.SetValue(3U * i + 1U, 2U * (PAIRS + i));
            idxTbl.SetValue(3U * i + 2U, 2U * (2U * PAIRS + i));
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();
        CopyIn(lo * BT, CurCount(lo));
        for (int64_t ti = lo; ti < hi; ++ti) {
            const int64_t off = ti * BT;
            const uint32_t cnt = CurCount(ti);
            if (ti + 1 < hi) CopyIn((ti + 1) * BT, CurCount(ti + 1));
            Compute(cnt, xF, i32, tmpBf, h16, rgbU8, wLocal, t0, t1, maskLo, maskHi, idxTbl);
            CopyOut(off, cnt);
        }
    }
  private:
    __aicore__ inline void CopyIn(int64_t off, uint32_t cnt)
    {
        auto inLocal = inQueue.AllocTensor<bfloat16_t>();
        const uint32_t copyCnt = ((cnt + 15U) / 16U) * 16U;
        AscendC::DataCopy(inLocal[0], srcGm[off], copyCnt);
        AscendC::DataCopy(inLocal[BT], srcGm[n_hw + off], copyCnt);
        AscendC::DataCopy(inLocal[2U * BT], srcGm[2 * n_hw + off], copyCnt);
        inQueue.EnQue(inLocal);
    }
    __aicore__ inline void Compute(uint32_t cnt, AscendC::LocalTensor<float>& xF, AscendC::LocalTensor<int32_t>& i32,
                                   AscendC::LocalTensor<bfloat16_t>& tmpBf, AscendC::LocalTensor<half>& h16,
                                   AscendC::LocalTensor<uint8_t>& rgbU8, AscendC::LocalTensor<uint16_t>& wLocal,
                                   AscendC::LocalTensor<uint16_t>& t0, AscendC::LocalTensor<uint16_t>& t1,
                                   AscendC::LocalTensor<uint16_t>& maskLo, AscendC::LocalTensor<uint16_t>& maskHi,
                                   AscendC::LocalTensor<uint32_t>& idxTbl)
    {
        auto inLocal = inQueue.DeQue<bfloat16_t>();
        auto outLocal = outQueue.AllocTensor<uint8_t>();
        const uint32_t vecCnt = ((cnt + 63U) / 64U) * 64U;
        for (uint32_t c = 0; c < 3U; ++c) {
            AscendC::Cast(xF, inLocal[c * BT], AscendC::RoundMode::CAST_NONE, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(xF, xF, s[c], vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, xF, AscendC::RoundMode::CAST_RINT, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xF, tmpBf, AscendC::RoundMode::CAST_NONE, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(xF, xF, m[c], vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, xF, AscendC::RoundMode::CAST_RINT, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xF, tmpBf, AscendC::RoundMode::CAST_NONE, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(xF, xF, 0.0f, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(xF, xF, 1.0f, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(xF, xF, 255.0f, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(i32, xF, AscendC::RoundMode::CAST_TRUNC, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xF, i32, AscendC::RoundMode::CAST_NONE, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(h16, xF, AscendC::RoundMode::CAST_NONE, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(rgbU8[c * BT], h16, AscendC::RoundMode::CAST_NONE, vecCnt);
            AscendC::PipeBarrier<PIPE_V>();
        }
        inQueue.FreeTensor(inLocal);
        const uint32_t nPairs = vecCnt / 2U;
        auto rP = rgbU8[0].ReinterpretCast<uint16_t>(), gP = rgbU8[BT].ReinterpretCast<uint16_t>(),
             bP = rgbU8[2U * BT].ReinterpretCast<uint16_t>();
        AscendC::And(t0, rP, maskLo, nPairs);
        AscendC::And(t1, gP, maskLo, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(t1, t1, static_cast<uint16_t>(8U), nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(wLocal[0], t0, t1, nPairs);
        AscendC::And(t0, bP, maskLo, nPairs);
        AscendC::And(t1, rP, maskHi, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(wLocal[PAIRS], t0, t1, nPairs);
        AscendC::And(t0, gP, maskHi, nPairs);
        AscendC::And(t1, bP, maskHi, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(t0, t0, static_cast<uint16_t>(8U), nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(wLocal[2U * PAIRS], t0, t1, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(outLocal.ReinterpretCast<uint16_t>(), wLocal, idxTbl, 0U, 3U * nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        outQueue.EnQue(outLocal);
    }
    __aicore__ inline void CopyOut(int64_t off, uint32_t cnt)
    {
        auto outLocal = outQueue.DeQue<uint8_t>();
        AscendC::DataCopy(dstGm[off * 3], outLocal, ((cnt * 3U + 31U) / 32U) * 32U);
        outQueue.FreeTensor(outLocal);
    }
    int64_t n_hw = 0;
    float s[3] = {0.5f, 0.5f, 0.5f}, m[3] = {0.5f, 0.5f, 0.5f};
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> xFBuf, i32Buf, tmpBfBuf, h16Buf, rgbU8Buf, wBuf, t0Buf, t1Buf,
        maskLoBuf, maskHiBuf, idxTblBuf;
    AscendC::GlobalTensor<bfloat16_t> srcGm;
    AscendC::GlobalTensor<uint8_t> dstGm;
};

// ============================================================================
// v16 Kernel 1: VaeTilesBlendToNhwcU8Kernel (40-AIV, exact 0-diff patch blend + uint8 NHWC)
//   Input:  tiles_bf16 [grid_h * grid_w, gh_p * gw_p, 768] BF16 (i.e. [grid_h*grid_w, gh_p, gw_p, 3, 16, 16])
//   Output: out_u8 [out_h, out_w, 3] uint8 where out_h = (grid_h - 1)*(tile_px - overlap_px) + tile_px
//   Exact math: matches image_vae._assemble_tiles (vertical blend on tile (i,j) with (i-1,j), then
//   horizontal blend with unmodified raw (i,j-1)) + ImageNet BF16 pixel_std/mean + clamp[0,1]*255 trunc.
//   Total UB: ~111.0 KB << 192 KB!
// ============================================================================
class VaeTilesBlendToNhwcU8Kernel {
  public:
    static constexpr uint32_t MAX_P = 4;
    static constexpr uint32_t PATCH = 16;
    static constexpr uint32_t PATCH_ELEMS = 768; // 3 * 16 * 16
    static constexpr uint32_t MAX_ELEM = MAX_P * PATCH_ELEMS; // 3072
    static constexpr uint32_t MAX_PIX = MAX_P * 256U; // 1024
    static constexpr uint32_t PAIRS = MAX_PIX / 2U; // 512
    static constexpr uint32_t OUT_U16 = 3U * PAIRS; // 1536
    static constexpr uint32_t MAX_OV_P = 16;

    __aicore__ inline VaeTilesBlendToNhwcU8Kernel() {}

    __aicore__ inline void Init(GM_ADDR tiles_bf16, GM_ADDR out_u8, int32_t grid_h_, int32_t grid_w_,
                                int32_t tile_px_, int32_t overlap_px_, GM_ADDR tiles_odd_bf16 = nullptr)
    {
        gridH = static_cast<uint32_t>(grid_h_);
        gridW = static_cast<uint32_t>(grid_w_);
        tilePx = static_cast<uint32_t>(tile_px_);
        overlapPx = static_cast<uint32_t>(overlap_px_);
        tileP = tilePx >> 4;
        ovP = overlapPx >> 4;
        stepP = tileP - ovP;
        outHp = (gridH - 1U) * stepP + tileP;
        outW = ((gridW - 1U) * stepP + tileP) << 4;
        chunksInner = (stepP + MAX_P - 1U) / MAX_P;
        chunksLast = (tileP + MAX_P - 1U) / MAX_P;
        chunksPerRow = (gridW - 1U) * chunksInner + chunksLast;
        totalChunks = outHp * chunksPerRow;
        tileStrideElems = static_cast<int64_t>(tileP) * static_cast<int64_t>(tileP) * PATCH_ELEMS;
        rowStrideElems = static_cast<int64_t>(tileP) * PATCH_ELEMS;

        // Exact BF16-rounded ImageNet std=(0.229, 0.224, 0.225), mean=(0.485, 0.456, 0.406)
        s[0] = 0.228515625f; s[1] = 0.2236328125f; s[2] = 0.224609375f;
        m[0] = 0.484375f;    m[1] = 0.455078125f;  m[2] = 0.40625f;

        dualMode = (tiles_odd_bf16 != nullptr);
        tilesGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(tiles_bf16));
        if (dualMode) {
            tilesOddGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(tiles_odd_bf16));
        }
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(out_u8));

        pipe.InitBuffer(inQueue, 2, 3U * MAX_ELEM * sizeof(bfloat16_t)); // 36 KB
        pipe.InitBuffer(outQueue, 2, MAX_PIX * 3U * sizeof(uint8_t));    // 6 KB
        pipe.InitBuffer(mainFBuf, MAX_ELEM * sizeof(float));             // 12 KB
        pipe.InitBuffer(auxFBuf, MAX_ELEM * sizeof(float));              // 12 KB
        pipe.InitBuffer(tmpBfBuf, MAX_ELEM * sizeof(bfloat16_t));        // 6 KB
        pipe.InitBuffer(chanFBuf, MAX_PIX * sizeof(float));              // 4 KB
        pipe.InitBuffer(i32Buf, MAX_PIX * sizeof(int32_t));              // 4 KB
        pipe.InitBuffer(rgbU8Buf, 3U * MAX_PIX * sizeof(uint8_t));       // 3 KB
        pipe.InitBuffer(wBuf, OUT_U16 * sizeof(uint16_t));               // 3 KB
        pipe.InitBuffer(t0Buf, PAIRS * sizeof(uint16_t));                // 1 KB
        pipe.InitBuffer(t1Buf, PAIRS * sizeof(uint16_t));                // 1 KB
        pipe.InitBuffer(maskLoBuf, PAIRS * sizeof(uint16_t));            // 1 KB
        pipe.InitBuffer(maskHiBuf, PAIRS * sizeof(uint16_t));            // 1 KB
        pipe.InitBuffer(idxTblBuf, OUT_U16 * sizeof(uint32_t));          // 6 KB
        pipe.InitBuffer(wTableBuf, 512U * sizeof(float));                // 2 KB
        pipe.InitBuffer(wyA768Buf, PATCH_ELEMS * sizeof(float));         // 3 KB
        pipe.InitBuffer(wyB768Buf, PATCH_ELEMS * sizeof(float));         // 3 KB
        pipe.InitBuffer(wxAAllBuf, MAX_OV_P * 64U * sizeof(float));      // 4 KB
        pipe.InitBuffer(wxBAllBuf, MAX_OV_P * 64U * sizeof(float));      // 4 KB
    }

    __aicore__ inline void Process()
    {
        if (gridH == 0U || gridW == 0U || tileP == 0U || stepP == 0U || ovP > MAX_OV_P) return;
        const uint32_t bid = AscendC::GetBlockIdx(), nblk = AscendC::GetBlockNum();
        const uint32_t lo = static_cast<uint32_t>(static_cast<uint64_t>(bid) * totalChunks / nblk);
        const uint32_t hi = static_cast<uint32_t>(static_cast<uint64_t>(bid + 1U) * totalChunks / nblk);
        if (lo >= hi) return;

        auto mainF = mainFBuf.Get<float>();
        auto auxF = auxFBuf.Get<float>();
        auto tmpBf = tmpBfBuf.Get<bfloat16_t>();
        auto chanF = chanFBuf.Get<float>();
        auto i32 = i32Buf.Get<int32_t>();
        auto rgbU8 = rgbU8Buf.Get<uint8_t>();
        auto wLocal = wBuf.Get<uint16_t>(), t0 = t0Buf.Get<uint16_t>(), t1 = t1Buf.Get<uint16_t>();
        auto maskLo = maskLoBuf.Get<uint16_t>(), maskHi = maskHiBuf.Get<uint16_t>();
        auto idxTbl = idxTblBuf.Get<uint32_t>();
        auto wTable = wTableBuf.Get<float>();
        auto wA = wTable[0], wB = wTable[256];
        auto wyA768 = wyA768Buf.Get<float>(), wyB768 = wyB768Buf.Get<float>();
        auto wxAAll = wxAAllBuf.Get<float>(), wxBAll = wxBAllBuf.Get<float>();

        AscendC::Duplicate<uint16_t>(maskLo, static_cast<uint16_t>(0x00FFU), PAIRS);
        AscendC::Duplicate<uint16_t>(maskHi, static_cast<uint16_t>(0xFF00U), PAIRS);
        for (uint32_t i = 0U; i < PAIRS; ++i) {
            idxTbl.SetValue(3U * i + 0U, 2U * i);
            idxTbl.SetValue(3U * i + 1U, 2U * (PAIRS + i));
            idxTbl.SetValue(3U * i + 2U, 2U * (2U * PAIRS + i));
        }
        if (overlapPx > 0U) {
            const uint32_t ovAligned = ((overlapPx + 63U) / 64U) * 64U;
            for (uint32_t k = 0U; k < overlapPx; ++k) {
                wA.SetValue(k, static_cast<float>(static_cast<int32_t>(k)));
            }
            for (uint32_t k = overlapPx; k < ovAligned; ++k) {
                wA.SetValue(k, 0.0f);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
        AscendC::PipeBarrier<PIPE_V>();

        if (overlapPx > 0U) {
            const uint32_t ovAligned = ((overlapPx + 63U) / 64U) * 64U;
            // Exact PyTorch BF16 weights: wb = bf16(bf16(k) / ov), wa = bf16(1 - wb)
            AscendC::Cast(tmpBf, wA, AscendC::RoundMode::CAST_RINT, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(wB, tmpBf, AscendC::RoundMode::CAST_NONE, ovAligned);
            AscendC::Duplicate<float>(chanF, static_cast<float>(static_cast<int32_t>(overlapPx)), ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(wB, wB, chanF, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, wB, AscendC::RoundMode::CAST_RINT, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(wB, tmpBf, AscendC::RoundMode::CAST_NONE, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(wA, wB, -1.0f, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(wA, wA, 1.0f, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, wA, AscendC::RoundMode::CAST_RINT, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(wA, tmpBf, AscendC::RoundMode::CAST_NONE, ovAligned);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t p = 0U; p < ovP; ++p) {
                auto xa = wxAAll[p * 64U];
                auto xb = wxBAll[p * 64U];
                AscendC::DataCopy(xa[0], wA[p * 16U], 16U);
                AscendC::DataCopy(xa[16], wA[p * 16U], 16U);
                AscendC::DataCopy(xa[32], wA[p * 16U], 16U);
                AscendC::DataCopy(xa[48], wA[p * 16U], 16U);
                AscendC::DataCopy(xb[0], wB[p * 16U], 16U);
                AscendC::DataCopy(xb[16], wB[p * 16U], 16U);
                AscendC::DataCopy(xb[32], wB[p * 16U], 16U);
                AscendC::DataCopy(xb[48], wB[p * 16U], 16U);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t prevPy = 0xFFFFFFFFU;
        CopyIn(lo);
        for (uint32_t idx = lo; idx < hi; ++idx) {
            if (idx + 1U < hi) {
                CopyIn(idx + 1U);
            }
            Compute(idx, prevPy, mainF, auxF, tmpBf, chanF, i32, rgbU8, wLocal, t0, t1, maskLo, maskHi, idxTbl, wA,
                    wB, wyA768, wyB768, wxAAll, wxBAll);
            CopyOut(idx);
        }
    }

  private:
    struct ChunkInfo {
        uint32_t yp, ti, py, tj, px0, curP, hCnt;
        bool doV;
    };

    __aicore__ inline ChunkInfo DecodeChunk(uint32_t idx) const
    {
        ChunkInfo c{};
        c.yp = idx / chunksPerRow;
        const uint32_t rem = idx - c.yp * chunksPerRow;
        const uint32_t innerTotal = (gridW - 1U) * chunksInner;
        uint32_t cLoc = 0U, emitP = tileP;
        if (rem < innerTotal) {
            c.tj = rem / chunksInner;
            cLoc = rem - c.tj * chunksInner;
            emitP = stepP;
        } else {
            c.tj = gridW - 1U;
            cLoc = rem - innerTotal;
            emitP = tileP;
        }
        c.px0 = cLoc * MAX_P;
        const uint32_t avail = emitP - c.px0;
        c.curP = (avail >= MAX_P) ? MAX_P : avail;
        uint32_t ti = c.yp / stepP;
        if (ti >= gridH) ti = gridH - 1U;
        c.ti = ti;
        c.py = c.yp - ti * stepP;
        c.doV = (ti > 0U && c.py < ovP);
        if (c.tj > 0U && c.px0 < ovP) {
            const uint32_t hRem = ovP - c.px0;
            c.hCnt = (hRem >= c.curP) ? c.curP : hRem;
        } else {
            c.hCnt = 0U;
        }
        return c;
    }

    __aicore__ inline void CopyTileSlice(AscendC::LocalTensor<bfloat16_t> dst, uint32_t ti, uint32_t tj,
                                         uint32_t py, uint32_t px, uint32_t cnt)
    {
        const int64_t tileIdx = static_cast<int64_t>(ti) * static_cast<int64_t>(gridW) + static_cast<int64_t>(tj);
        const int64_t patchOff =
            static_cast<int64_t>(py) * rowStrideElems + static_cast<int64_t>(px) * PATCH_ELEMS;
        if (dualMode) {
            const int64_t localTile = tileIdx >> 1;
            const auto& gm = ((tileIdx & 1) == 0) ? tilesGm : tilesOddGm;
            AscendC::DataCopy(dst, gm[localTile * tileStrideElems + patchOff], cnt);
        } else {
            AscendC::DataCopy(dst, tilesGm[tileIdx * tileStrideElems + patchOff], cnt);
        }
    }

    __aicore__ inline void CopyIn(uint32_t idx)
    {
        const ChunkInfo c = DecodeChunk(idx);
        auto inLocal = inQueue.AllocTensor<bfloat16_t>();
        CopyTileSlice(inLocal[0], c.ti, c.tj, c.py, c.px0, c.curP * PATCH_ELEMS);
        if (c.doV) {
            CopyTileSlice(inLocal[MAX_ELEM], c.ti - 1U, c.tj, c.py + stepP, c.px0, c.curP * PATCH_ELEMS);
        }
        if (c.hCnt > 0U) {
            CopyTileSlice(inLocal[2U * MAX_ELEM], c.ti, c.tj - 1U, c.py, stepP + c.px0, c.hCnt * PATCH_ELEMS);
        }
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute(uint32_t idx, uint32_t& prevPy, AscendC::LocalTensor<float>& mainF,
                                   AscendC::LocalTensor<float>& auxF, AscendC::LocalTensor<bfloat16_t>& tmpBf,
                                   AscendC::LocalTensor<float>& chanF, AscendC::LocalTensor<int32_t>& i32,
                                   AscendC::LocalTensor<uint8_t>& rgbU8, AscendC::LocalTensor<uint16_t>& wLocal,
                                   AscendC::LocalTensor<uint16_t>& t0, AscendC::LocalTensor<uint16_t>& t1,
                                   AscendC::LocalTensor<uint16_t>& maskLo, AscendC::LocalTensor<uint16_t>& maskHi,
                                   AscendC::LocalTensor<uint32_t>& idxTbl, AscendC::LocalTensor<float>& wA,
                                   AscendC::LocalTensor<float>& wB, AscendC::LocalTensor<float>& wyA768,
                                   AscendC::LocalTensor<float>& wyB768, AscendC::LocalTensor<float>& wxAAll,
                                   AscendC::LocalTensor<float>& wxBAll)
    {
        const ChunkInfo c = DecodeChunk(idx);
        auto inLocal = inQueue.DeQue<bfloat16_t>();
        auto outLocal = outQueue.AllocTensor<uint8_t>();
        const uint32_t mainElem = c.curP * PATCH_ELEMS;

        AscendC::Cast(mainF, inLocal[0], AscendC::RoundMode::CAST_NONE, mainElem);
        if (c.doV) {
            if (c.py != prevPy) {
                for (uint32_t iy = 0U; iy < PATCH; ++iy) {
                    const float va = wA.GetValue(c.py * PATCH + iy);
                    const float vb = wB.GetValue(c.py * PATCH + iy);
                    AscendC::Duplicate<float>(wyA768[iy * PATCH], va, PATCH);
                    AscendC::Duplicate<float>(wyB768[iy * PATCH], vb, PATCH);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::DataCopy(wyA768[256], wyA768[0], 256U);
                AscendC::DataCopy(wyA768[512], wyA768[0], 256U);
                AscendC::DataCopy(wyB768[256], wyB768[0], 256U);
                AscendC::DataCopy(wyB768[512], wyB768[0], 256U);
                AscendC::PipeBarrier<PIPE_V>();
                prevPy = c.py;
            }
            AscendC::Cast(auxF, inLocal[MAX_ELEM], AscendC::RoundMode::CAST_NONE, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t p = 0U; p < c.curP; ++p) {
                AscendC::Mul(auxF[p * PATCH_ELEMS], auxF[p * PATCH_ELEMS], wyA768, PATCH_ELEMS);
                AscendC::Mul(mainF[p * PATCH_ELEMS], mainF[p * PATCH_ELEMS], wyB768, PATCH_ELEMS);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, auxF, AscendC::RoundMode::CAST_RINT, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(auxF, tmpBf, AscendC::RoundMode::CAST_NONE, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, mainF, AscendC::RoundMode::CAST_RINT, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(mainF, tmpBf, AscendC::RoundMode::CAST_NONE, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(mainF, auxF, mainF, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, mainF, AscendC::RoundMode::CAST_RINT, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(mainF, tmpBf, AscendC::RoundMode::CAST_NONE, mainElem);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (c.hCnt > 0U) {
            const uint32_t hElem = c.hCnt * PATCH_ELEMS;
            AscendC::Cast(auxF, inLocal[2U * MAX_ELEM], AscendC::RoundMode::CAST_NONE, hElem);
            inQueue.FreeTensor(inLocal);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            for (uint32_t p = 0U; p < c.hCnt; ++p) {
                const uint32_t px = c.px0 + p;
                AscendC::Mul<float, false>(auxF[p * PATCH_ELEMS], auxF[p * PATCH_ELEMS], wxAAll[px * 64U],
                                           static_cast<uint64_t>(0), 12, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                AscendC::Mul<float, false>(mainF[p * PATCH_ELEMS], mainF[p * PATCH_ELEMS], wxBAll[px * 64U],
                                           static_cast<uint64_t>(0), 12, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, auxF, AscendC::RoundMode::CAST_RINT, hElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(auxF, tmpBf, AscendC::RoundMode::CAST_NONE, hElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, mainF, AscendC::RoundMode::CAST_RINT, hElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(mainF, tmpBf, AscendC::RoundMode::CAST_NONE, hElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(mainF, auxF, mainF, hElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, mainF, AscendC::RoundMode::CAST_RINT, hElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(mainF, tmpBf, AscendC::RoundMode::CAST_NONE, hElem);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            inQueue.FreeTensor(inLocal);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Pad odd curP -> even ubP (2 or 4) so every NHWC output row in UB is 32B-aligned
        const uint32_t ubP = (c.curP + 1U) & ~1U;
        const uint32_t ubPix = ubP * 256U;
        const AscendC::DataCopyParams gatherP{PATCH, 2U, 0U, static_cast<uint16_t>((ubP - 1U) * 2U)};
        auto h16 = tmpBf.ReinterpretCast<half>();

        for (uint32_t ch = 0U; ch < 3U; ++ch) {
            if (c.curP != ubP) {
                AscendC::Duplicate<float>(chanF, 0.0f, ubPix);
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t p = 0U; p < c.curP; ++p) {
                AscendC::DataCopy(chanF[p * PATCH], mainF[p * PATCH_ELEMS + ch * 256U], gatherP);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(chanF, chanF, s[ch], ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, chanF, AscendC::RoundMode::CAST_RINT, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(chanF, tmpBf, AscendC::RoundMode::CAST_NONE, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(chanF, chanF, m[ch], ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf, chanF, AscendC::RoundMode::CAST_RINT, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(chanF, tmpBf, AscendC::RoundMode::CAST_NONE, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(chanF, chanF, 0.0f, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(chanF, chanF, 1.0f, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(chanF, chanF, 255.0f, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(i32, chanF, AscendC::RoundMode::CAST_TRUNC, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(chanF, i32, AscendC::RoundMode::CAST_NONE, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(h16, chanF, AscendC::RoundMode::CAST_NONE, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(rgbU8[ch * MAX_PIX], h16, AscendC::RoundMode::CAST_NONE, ubPix);
            AscendC::PipeBarrier<PIPE_V>();
        }

        const uint32_t nPairs = ubPix >> 1;
        auto rP = rgbU8[0].ReinterpretCast<uint16_t>(), gP = rgbU8[MAX_PIX].ReinterpretCast<uint16_t>(),
             bP = rgbU8[2U * MAX_PIX].ReinterpretCast<uint16_t>();
        AscendC::And(t0, rP, maskLo, nPairs);
        AscendC::And(t1, gP, maskLo, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(t1, t1, static_cast<uint16_t>(8U), nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(wLocal[0], t0, t1, nPairs);
        AscendC::And(t0, bP, maskLo, nPairs);
        AscendC::And(t1, rP, maskHi, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(wLocal[PAIRS], t0, t1, nPairs);
        AscendC::And(t0, gP, maskHi, nPairs);
        AscendC::And(t1, bP, maskHi, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(t0, t0, static_cast<uint16_t>(8U), nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(wLocal[2U * PAIRS], t0, t1, nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(outLocal.ReinterpretCast<uint16_t>(), wLocal, idxTbl, 0U, 3U * nPairs);
        AscendC::PipeBarrier<PIPE_V>();
        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOut(uint32_t idx)
    {
        const ChunkInfo c = DecodeChunk(idx);
        auto outLocal = outQueue.DeQue<uint8_t>();
        const uint32_t ubP = (c.curP + 1U) & ~1U;
        const uint32_t rowBytes = c.curP * 48U;
        const uint32_t ubRowBytes = ubP * 48U;
        const uint32_t y0 = c.yp << 4;
        const uint32_t xPix = (c.tj * stepP + c.px0) << 4;
        const int64_t outStrideBytes = static_cast<int64_t>(outW) * 3;
        const int64_t dstBase = static_cast<int64_t>(y0) * outStrideBytes + static_cast<int64_t>(xPix) * 3;
        if (c.curP == ubP && ((rowBytes & 31U) == 0U) && ((outStrideBytes & 31) == 0) && ((dstBase & 31) == 0)) {
            const uint32_t blkLen = rowBytes >> 5;
            const uint32_t dstGap = static_cast<uint32_t>((outStrideBytes - static_cast<int64_t>(rowBytes)) >> 5);
            if (dstGap <= 65535U) {
                AscendC::DataCopyParams cp{PATCH, static_cast<uint16_t>(blkLen), 0U, static_cast<uint16_t>(dstGap)};
                AscendC::DataCopy(outGm[dstBase], outLocal, cp);
            } else {
                for (uint32_t iy = 0U; iy < PATCH; ++iy) {
                    AscendC::DataCopy(outGm[dstBase + static_cast<int64_t>(iy) * outStrideBytes],
                                      outLocal[iy * ubRowBytes], rowBytes);
                }
            }
        } else {
            for (uint32_t iy = 0U; iy < PATCH; ++iy) {
                AscendC::DataCopyPad(outGm[dstBase + static_cast<int64_t>(iy) * outStrideBytes],
                                     outLocal[iy * ubRowBytes], AscendC::DataCopyExtParams(1U, rowBytes, 0U, 0U, 0U));
            }
        }
        outQueue.FreeTensor(outLocal);
    }

    uint32_t gridH = 0, gridW = 0, tilePx = 0, overlapPx = 0, tileP = 0, ovP = 0, stepP = 0;
    uint32_t outHp = 0, outW = 0, chunksInner = 0, chunksLast = 0, chunksPerRow = 0, totalChunks = 0;
    int64_t tileStrideElems = 0, rowStrideElems = 0;
    float s[3] = {0.228515625f, 0.2236328125f, 0.224609375f};
    float m[3] = {0.484375f, 0.455078125f, 0.40625f};
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> mainFBuf, auxFBuf, tmpBfBuf, chanFBuf, i32Buf, rgbU8Buf, wBuf, t0Buf,
        t1Buf, maskLoBuf, maskHiBuf, idxTblBuf, wTableBuf, wyA768Buf, wyB768Buf, wxAAllBuf, wxBAllBuf;
    bool dualMode = false;
    AscendC::GlobalTensor<bfloat16_t> tilesGm, tilesOddGm;
    AscendC::GlobalTensor<uint8_t> outGm;
};

// ============================================================================
// Pure-BF16 Lossless FRACTAL_NZ Interleave-N (for QKV [Q0,Q1,K0,K1,V0,V1] & FC1 [g0,g1,u0,u1])
// ============================================================================
class Bf16NzInterleaveNKernel {
  public:
    static constexpr uint32_t BLK_ELEMS = 256U;   // 16x16 BF16 fractal block = 512 B
    static constexpr uint32_t CHUNK_BLKS = 128U;  // 128 blocks = 64 KiB/slot (2x64 KiB = 128 KiB UB)
    static constexpr uint32_t CHUNK_ELEMS = CHUNK_BLKS * BLK_ELEMS;

    __aicore__ inline Bf16NzInterleaveNKernel() {}
    __aicore__ inline void Init(GM_ADDR src_a, GM_ADDR src_b, GM_ADDR dst, int64_t n_parts_, int64_t part_blocks_)
    {
        n_parts = n_parts_;
        part_blocks = part_blocks_;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_a));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_b));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst));
        h3_try_disable_l2_cache(aGm);
        h3_try_disable_l2_cache(bGm);
        pipe.InitBuffer(q, 2, CHUNK_ELEMS * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t nblk = AscendC::GetBlockNum();
        const int64_t totalSegs = n_parts * 2;
        const int64_t chunksPerSeg = (part_blocks + CHUNK_BLKS - 1) / CHUNK_BLKS;
        const int64_t totalChunks = totalSegs * chunksPerSeg;
        const int64_t lo = static_cast<int64_t>(bid) * totalChunks / static_cast<int64_t>(nblk);
        const int64_t hi = static_cast<int64_t>(bid + 1U) * totalChunks / static_cast<int64_t>(nblk);
        if (lo >= hi) return;
        int64_t curSide = 0, curSrc = 0, curDst = 0;
        uint32_t curElems = 0;
        Decode(lo, chunksPerSeg, curSide, curSrc, curDst, curElems);
        CopyIn(curSide, curSrc, curElems);
        for (int64_t ci = lo; ci < hi; ++ci) {
            int64_t nxtSide = 0, nxtSrc = 0, nxtDst = 0;
            uint32_t nxtElems = 0;
            if (ci + 1 < hi) {
                Decode(ci + 1, chunksPerSeg, nxtSide, nxtSrc, nxtDst, nxtElems);
                CopyIn(nxtSide, nxtSrc, nxtElems);
            }
            CopyOut(curDst, curElems);
            curSide = nxtSide;
            curSrc = nxtSrc;
            curDst = nxtDst;
            curElems = nxtElems;
        }
    }

  private:
    __aicore__ inline void Decode(int64_t ci, int64_t chunksPerSeg, int64_t& side, int64_t& srcOff,
                                  int64_t& dstOff, uint32_t& elems) const
    {
        const int64_t seg = ci / chunksPerSeg;
        const int64_t cInSeg = ci - seg * chunksPerSeg;
        const int64_t part = seg >> 1;
        side = seg & 1;
        const int64_t blkOff = cInSeg * CHUNK_BLKS;
        const uint32_t blks = static_cast<uint32_t>(
            (blkOff + CHUNK_BLKS <= part_blocks) ? CHUNK_BLKS : (part_blocks - blkOff));
        elems = blks * BLK_ELEMS;
        srcOff = (part * part_blocks + blkOff) * BLK_ELEMS;
        dstOff = ((part * 2 + side) * part_blocks + blkOff) * BLK_ELEMS;
    }

    __aicore__ inline void CopyIn(int64_t side, int64_t srcOff, uint32_t elems)
    {
        auto buf = q.AllocTensor<bfloat16_t>();
        if (side == 0) {
            AscendC::DataCopy(buf, aGm[srcOff], elems);
        } else {
            AscendC::DataCopy(buf, bGm[srcOff], elems);
        }
        q.EnQue(buf);
    }

    __aicore__ inline void CopyOut(int64_t dstOff, uint32_t elems)
    {
        auto out = q.DeQue<bfloat16_t>();
        AscendC::DataCopy(dstGm[dstOff], out, elems);
        q.FreeTensor(out);
    }

    int64_t n_parts = 0, part_blocks = 0;
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, 2> q;
    AscendC::GlobalTensor<bfloat16_t> aGm, bGm, dstGm;
};

// ============================================================================
// Pure-BF16 Lossless FRACTAL_NZ Cat-K (for out_proj & fc2: [N1, K1_half, 256] x 2 -> [N1, 2*K1_half, 256])
// ============================================================================
class Bf16NzCatKKernel {
  public:
    static constexpr uint32_t BLK_ELEMS = 256U;
    static constexpr uint32_t CHUNK_BLKS = 112U; // divides 224 and 448 cleanly! 112*512 B = 56 KiB/slot (2x = 112 KiB)
    static constexpr uint32_t CHUNK_ELEMS = CHUNK_BLKS * BLK_ELEMS;

    __aicore__ inline Bf16NzCatKKernel() {}
    __aicore__ inline void Init(GM_ADDR src_a, GM_ADDR src_b, GM_ADDR dst, int64_t n1_, int64_t k1_half_)
    {
        n1 = n1_;
        k1_half = k1_half_;
        aGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_a));
        bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_b));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst));
        h3_try_disable_l2_cache(aGm);
        h3_try_disable_l2_cache(bGm);
        pipe.InitBuffer(q, 2, CHUNK_ELEMS * sizeof(bfloat16_t));
    }

    __aicore__ inline void Process()
    {
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t nblk = AscendC::GetBlockNum();
        const int64_t chunksPerHalf = (k1_half + CHUNK_BLKS - 1) / CHUNK_BLKS;
        const int64_t tasksPerN = chunksPerHalf * 2;
        const int64_t totalTasks = n1 * tasksPerN;
        const int64_t lo = static_cast<int64_t>(bid) * totalTasks / static_cast<int64_t>(nblk);
        const int64_t hi = static_cast<int64_t>(bid + 1U) * totalTasks / static_cast<int64_t>(nblk);
        if (lo >= hi) return;
        const int64_t k1_full = k1_half * 2;
        int64_t curSide = 0, curSrc = 0, curDst = 0;
        uint32_t curElems = 0;
        Decode(lo, tasksPerN, k1_full, curSide, curSrc, curDst, curElems);
        CopyIn(curSide, curSrc, curElems);
        for (int64_t ti = lo; ti < hi; ++ti) {
            int64_t nxtSide = 0, nxtSrc = 0, nxtDst = 0;
            uint32_t nxtElems = 0;
            if (ti + 1 < hi) {
                Decode(ti + 1, tasksPerN, k1_full, nxtSide, nxtSrc, nxtDst, nxtElems);
                CopyIn(nxtSide, nxtSrc, nxtElems);
            }
            CopyOut(curDst, curElems);
            curSide = nxtSide;
            curSrc = nxtSrc;
            curDst = nxtDst;
            curElems = nxtElems;
        }
    }

  private:
    __aicore__ inline void Decode(int64_t ti, int64_t tasksPerN, int64_t k1_full, int64_t& side, int64_t& srcOff,
                                  int64_t& dstOff, uint32_t& elems) const
    {
        const int64_t ni = ti / tasksPerN;
        const int64_t rem = ti - ni * tasksPerN;
        const int64_t kIdx = rem >> 1;
        side = rem & 1;
        const int64_t k0 = kIdx * CHUNK_BLKS;
        const uint32_t blks = static_cast<uint32_t>(
            (k0 + CHUNK_BLKS <= k1_half) ? CHUNK_BLKS : (k1_half - k0));
        elems = blks * BLK_ELEMS;
        srcOff = (ni * k1_half + k0) * BLK_ELEMS;
        dstOff = (ni * k1_full + side * k1_half + k0) * BLK_ELEMS;
    }

    __aicore__ inline void CopyIn(int64_t side, int64_t srcOff, uint32_t elems)
    {
        auto buf = q.AllocTensor<bfloat16_t>();
        if (side == 0) {
            AscendC::DataCopy(buf, aGm[srcOff], elems);
        } else {
            AscendC::DataCopy(buf, bGm[srcOff], elems);
        }
        q.EnQue(buf);
    }

    __aicore__ inline void CopyOut(int64_t dstOff, uint32_t elems)
    {
        auto out = q.DeQue<bfloat16_t>();
        AscendC::DataCopy(dstGm[dstOff], out, elems);
        q.FreeTensor(out);
    }

    int64_t n1 = 0, k1_half = 0;
    AscendC::TPipe pipe;
    AscendC::TQueBind<AscendC::QuePosition::VECIN, AscendC::QuePosition::VECOUT, 2> q;
    AscendC::GlobalTensor<bfloat16_t> aGm, bGm, dstGm;
};

// ============================================================================
// Pure-BF16 VAE Fused Residual-Scale-Add + RMSNorm (H=1024, ZERO quantization!)
//   mode=0: res_out = bf16(res + br * scale_w); h_out = bf16(rmsnorm(res_out) * norm_w)
//   mode=1: h_out = bf16(rmsnorm(res) * norm_w)
//   mode=2: res_out = bf16(res + br * scale_w)
// ============================================================================
class VaeSrRmsBf16Kernel {
  public:
    static constexpr uint32_t H = 1024U;
    static constexpr uint32_t BT = 6U;

    __aicore__ inline VaeSrRmsBf16Kernel() {}
    __aicore__ inline void Init(GM_ADDR res_out, GM_ADDR h_out, GM_ADDR res, GM_ADDR br, GM_ADDR scale_w,
                                GM_ADDR norm_w, int64_t rows_, float eps_, int32_t mode_)
    {
        rows = rows_; eps = eps_; mode = mode_;
        resOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res_out));
        hOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(h_out));
        resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(res));
        brGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(br));
        scWGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scale_w));
        normWGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w));
        pipe.InitBuffer(inQueue, 2, 2U * BT * H * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, 2, 2U * BT * H * sizeof(bfloat16_t));
        pipe.InitBuffer(scWFBuf, H * sizeof(float));
        pipe.InitBuffer(normWFBuf, H * sizeof(float));
        pipe.InitBuffer(xFBuf, BT * H * sizeof(float));
        pipe.InitBuffer(wFBuf, BT * H * sizeof(float));
        pipe.InitBuffer(redBuf, 1024U * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t nblk = AscendC::GetBlockNum();
        const int64_t totalTiles = (rows + BT - 1) / BT;
        const int64_t lo = static_cast<int64_t>(bid) * totalTiles / static_cast<int64_t>(nblk);
        const int64_t hi = static_cast<int64_t>(bid + 1U) * totalTiles / static_cast<int64_t>(nblk);
        if (lo >= hi) return;

        auto scWF = scWFBuf.Get<float>();
        auto normWF = normWFBuf.Get<float>();
        auto xF = xFBuf.Get<float>();
        auto wF = wFBuf.Get<float>();
        auto redF = redBuf.Get<float>();
        {
            auto tmpBf = xF.ReinterpretCast<bfloat16_t>();
            if (mode == 0 || mode == 2) {
                AscendC::DataCopy(tmpBf, scWGm[0], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(scWF, tmpBf, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (mode == 0 || mode == 1) {
                AscendC::DataCopy(tmpBf, normWGm[0], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Cast(normWF, tmpBf, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        CopyIn(lo * BT, static_cast<uint32_t>((lo * BT + BT <= rows) ? BT : (rows - lo * BT)));
        for (int64_t ti = lo; ti < hi; ++ti) {
            const int64_t t0 = ti * BT;
            const uint32_t curBt = static_cast<uint32_t>((t0 + BT <= rows) ? BT : (rows - t0));
            if (ti + 1 < hi) {
                const int64_t nt0 = (ti + 1) * BT;
                CopyIn(nt0, static_cast<uint32_t>((nt0 + BT <= rows) ? BT : (rows - nt0)));
            }
            Compute(curBt, scWF, normWF, xF, wF, redF);
            CopyOut(t0, curBt);
        }
    }

  private:
    __aicore__ inline void CopyIn(int64_t t0, uint32_t curBt)
    {
        auto inL = inQueue.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inL[0], resGm[t0 * H], curBt * H);
        if (mode == 0 || mode == 2) {
            AscendC::DataCopy(inL[BT * H], brGm[t0 * H], curBt * H);
        }
        inQueue.EnQue(inL);
    }

    __aicore__ inline void Compute(uint32_t curBt, AscendC::LocalTensor<float>& scWF,
                                   AscendC::LocalTensor<float>& normWF, AscendC::LocalTensor<float>& xF,
                                   AscendC::LocalTensor<float>& wF, AscendC::LocalTensor<float>& redF)
    {
        auto inL = inQueue.DeQue<bfloat16_t>();
        auto outL = outQueue.AllocTensor<bfloat16_t>();
        const uint32_t nElem = curBt * H;
        AscendC::Cast(xF, inL[0], AscendC::RoundMode::CAST_NONE, nElem);
        if (mode == 0 || mode == 2) {
            AscendC::Cast(wF, inL[BT * H], AscendC::RoundMode::CAST_NONE, nElem);
        }
        inQueue.FreeTensor(inL);
        AscendC::PipeBarrier<PIPE_V>();
        if (mode == 0 || mode == 2) {
            for (uint32_t bt = 0; bt < curBt; ++bt) AscendC::Mul(wF[bt * H], wF[bt * H], scWF, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(xF, xF, wF, nElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outL[0], xF, AscendC::RoundMode::CAST_RINT, nElem);
            AscendC::PipeBarrier<PIPE_V>();
            if (mode == 2) {
                outQueue.EnQue(outL);
                return;
            }
            AscendC::Cast(xF, outL[0], AscendC::RoundMode::CAST_NONE, nElem);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Mul(wF, xF, xF, nElem);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bt = 0; bt < curBt; ++bt) AscendC::Add(wF[bt * H], wF[bt * H], wF[bt * H + 512U], 512U);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bt = 0; bt < curBt; ++bt) AscendC::Add(wF[bt * H], wF[bt * H], wF[bt * H + 256U], 256U);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bt = 0; bt < curBt; ++bt) AscendC::Add(wF[bt * H], wF[bt * H], wF[bt * H + 128U], 128U);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        const uint64_t zMask = 0U;
        AscendC::Add<float, false>(redF[0], wF[0], wF[64], zMask, static_cast<uint8_t>(curBt),
                                   AscendC::BinaryRepeatParams(1, 1, 1, 8, 128, 128));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float>(redF[512], redF[0], static_cast<uint8_t>(curBt), 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float>(redF[576], redF[512], 1, static_cast<uint8_t>(curBt * 8U), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(redF[576], redF[576], 1.0f / 1024.0f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redF[576], redF[576], eps, 8);
        AscendC::PipeBarrier<PIPE_V>();
        auto invDst = redF[584], nrT1 = redF[600], nrT2 = redF[616];
        ExactRsqrt(invDst, redF[576], nrT1, nrT2, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(redF[640].ReinterpretCast<uint32_t>(), invDst.ReinterpretCast<uint32_t>(),
                      1U, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        for (uint32_t bt = 0; bt < curBt; ++bt) {
            AscendC::Mul<float, false>(xF[bt * H], xF[bt * H], redF[640U + bt * 8U], uint64_t{0}, 16U,
                                       AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t bt = 0; bt < curBt; ++bt) AscendC::Mul(xF[bt * H], xF[bt * H], normWF, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outL[BT * H], xF, AscendC::RoundMode::CAST_RINT, nElem);
        AscendC::PipeBarrier<PIPE_V>();
        outQueue.EnQue(outL);
    }

    __aicore__ inline void CopyOut(int64_t t0, uint32_t curBt)
    {
        auto outL = outQueue.DeQue<bfloat16_t>();
        if (mode == 0 || mode == 2) AscendC::DataCopy(resOutGm[t0 * H], outL[0], curBt * H);
        if (mode == 0 || mode == 1) AscendC::DataCopy(hOutGm[t0 * H], outL[BT * H], curBt * H);
        outQueue.FreeTensor(outL);
    }

    int64_t rows = 0;
    float eps = 1e-6f;
    int32_t mode = 0;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> scWFBuf, normWFBuf, xFBuf, wFBuf, redBuf;
    AscendC::GlobalTensor<bfloat16_t> resOutGm, hOutGm, resGm, brGm, scWGm, normWGm;
};

// ============================================================================
// Kernel 9: Pure-BF16 / FP32 SwiGLU (any half_dim % 64 == 0, zero-alloc out=)
//   Matches SiluAndMul / npu_swiglu(fc1, dim=-1) in FP32 with BF16 RINT rounding:
//   out[r, c] = bf16( (gate / (1 + exp(-gate))) * up )
//   Total UB: 48 KiB << 192 KiB (CHUNK = 2048).
// ============================================================================
template <uint32_t CHUNK = 2048U, bool L2_BYPASS = true>
class SwigluBf16Kernel {
  public:
    __aicore__ inline SwigluBf16Kernel() {}

    __aicore__ inline void Init(GM_ADDR fc1, GM_ADDR out, int64_t rows_, int64_t half_dim_)
    {
        rows = rows_;
        half_dim = half_dim_;
        full_dim = half_dim_ * 2;
        chunks_per_row = (half_dim_ + CHUNK - 1) / CHUNK;
        const int64_t total_chunks = rows_ * chunks_per_row;
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t nblk = AscendC::GetBlockNum();
        lo = static_cast<int64_t>(bid) * total_chunks / static_cast<int64_t>(nblk);
        hi = static_cast<int64_t>(bid + 1U) * total_chunks / static_cast<int64_t>(nblk);
        fc1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(fc1));
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out));
        if constexpr (L2_BYPASS) {
            h3_try_disable_l2_cache(fc1Gm);
            h3_try_disable_l2_cache(outGm);
        }
        pipe.InitBuffer(inQueue, 2, 2U * CHUNK * sizeof(bfloat16_t));
        pipe.InitBuffer(outQueue, 2, CHUNK * sizeof(bfloat16_t));
        pipe.InitBuffer(gateFBuf, CHUNK * sizeof(float));
        pipe.InitBuffer(upFBuf, CHUNK * sizeof(float));
        pipe.InitBuffer(expFBuf, CHUNK * sizeof(float));
        pipe.InitBuffer(numFBuf, CHUNK * sizeof(float));
        pipe.InitBuffer(maskBuf, 512U);
    }

    __aicore__ inline void Process()
    {
        if (lo >= hi) return;
        auto gateF = gateFBuf.Get<float>();
        auto upF = upFBuf.Get<float>();
        auto expF = expFBuf.Get<float>();
        auto numF = numFBuf.Get<float>();
        int64_t curR = 0, curCol = 0;
        uint32_t curCnt = 0;
        Decode(lo, curR, curCol, curCnt);
        CopyIn(curR, curCol, curCnt);
        for (int64_t ci = lo; ci < hi; ++ci) {
            int64_t nxtR = 0, nxtCol = 0;
            uint32_t nxtCnt = 0;
            if (ci + 1 < hi) {
                Decode(ci + 1, nxtR, nxtCol, nxtCnt);
                CopyIn(nxtR, nxtCol, nxtCnt);
            }
            Compute(curCnt, gateF, upF, expF, numF);
            CopyOut(curR, curCol, curCnt);
            curR = nxtR;
            curCol = nxtCol;
            curCnt = nxtCnt;
        }
    }

  private:
    __aicore__ inline void Decode(int64_t ci, int64_t& r, int64_t& col, uint32_t& cur) const
    {
        r = ci / chunks_per_row;
        col = (ci - r * chunks_per_row) * CHUNK;
        cur = static_cast<uint32_t>((col + CHUNK <= half_dim) ? CHUNK : (half_dim - col));
    }

    __aicore__ inline void CopyIn(int64_t r, int64_t col, uint32_t cur)
    {
        if constexpr (CHUNK == 4096U) {
            if (half_dim == 4096) {
                auto inLocal = inQueue.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(inLocal[0], fc1Gm[r * 8192], 8192U);
                inQueue.EnQue(inLocal);
                return;
            }
        }
        const int64_t rowBase = r * full_dim + col;
        auto inLocal = inQueue.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(inLocal[0], fc1Gm[rowBase], cur);
        AscendC::DataCopy(inLocal[CHUNK], fc1Gm[rowBase + half_dim], cur);
        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute(uint32_t cur, AscendC::LocalTensor<float>& gateF,
                                   AscendC::LocalTensor<float>& upF, AscendC::LocalTensor<float>& expF,
                                   AscendC::LocalTensor<float>& numF)
    {
        auto inLocal = inQueue.DeQue<bfloat16_t>();
        auto outLocal = outQueue.AllocTensor<bfloat16_t>();
        AscendC::Cast(gateF, inLocal[0], AscendC::RoundMode::CAST_NONE, cur);
        AscendC::Cast(upF, inLocal[CHUNK], AscendC::RoundMode::CAST_NONE, cur);
        inQueue.FreeTensor(inLocal);
        AscendC::PipeBarrier<PIPE_V>();
        // Overflow-free, clamp-free FP32 SiLU: silu(x) = x * exp(min(x, 0)) / (1 + exp(-|x|)).
        // Exponent arguments are floored only at -104.0f (where FP32 exp(-104.0f) == 0.0f exact),
        // keeping gateF unmutated across all finite BF16 inputs including x < -88.
        auto mask = maskBuf.Get<uint8_t>();
        AscendC::Abs(expF, gateF, cur);
        AscendC::CompareScalar(mask, gateF, 0.0f, AscendC::CMPMODE::LT, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(expF, expF, -1.0f, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(expF, expF, -104.0f, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(expF, expF, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(numF, mask, expF, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(numF, gateF, numF, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(expF, expF, 1.0f, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(numF, numF, expF, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(numF, numF, upF, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outLocal, numF, AscendC::RoundMode::CAST_RINT, cur);
        AscendC::PipeBarrier<PIPE_V>();
        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOut(int64_t r, int64_t col, uint32_t cur)
    {
        auto outLocal = outQueue.DeQue<bfloat16_t>();
        AscendC::DataCopy(outGm[r * half_dim + col], outLocal, cur);
        outQueue.FreeTensor(outLocal);
    }

    int64_t rows = 0, half_dim = 0, full_dim = 0, chunks_per_row = 0, lo = 0, hi = 0;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 2> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> gateFBuf, upFBuf, expFBuf, numFBuf, maskBuf;
    AscendC::GlobalTensor<bfloat16_t> fc1Gm, outGm;
};

} // namespace

extern "C" __global__ __aicore__ void h3_aiv_mod_5376_kernel(
    GM_ADDR res_out, GM_ADDR mod_out, GM_ADDR res, GM_ADDR gate, GM_ADDR branch, GM_ADDR weight, GM_ADDR shift,
    GM_ADDR scale, GM_ADDR indices, int64_t rows, int64_t s_res, int64_t s_gate, int64_t s_br, int64_t s_sh,
    int64_t s_sc, int64_t s_ind, float eps, int32_t mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Mod5376Kernel op;
    op.Init(res_out, mod_out, res, gate, branch, weight, shift, scale, indices, rows, s_res, s_gate, s_br, s_sh, s_sc,
            s_ind, eps, mode);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_qkv_bnsd_bf16_kernel(
    GM_ADDR qkv, GM_ADDR rope, GM_ADDR qw, GM_ADDR kw, GM_ADDR bq, GM_ADDR bk, GM_ADDR bv, int64_t used, int64_t padded,
    int64_t rope_stride, int32_t num_heads, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    QkvBnsdKernel<bfloat16_t, 32, 2, 2> op;
    op.Init(qkv, rope, qw, kw, bq, bk, bv, used, padded, rope_stride, num_heads, eps);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_vae_qkv_bt8_kernel(
    GM_ADDR qkv, GM_ADDR cos_ptr, GM_ADDR sin_ptr, GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, int32_t batch,
    int32_t seq, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    VaeQkvMte2Kernel<8, bfloat16_t, false> op;
    op.Init(qkv, cos_ptr, sin_ptr, q_out, k_out, v_out, batch, seq, eps);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_bf16_nchw_to_nhwc_u8_kernel(
    GM_ADDR src, GM_ADDR dst, int64_t n_hw, float s0, float s1, float s2, float m0, float m1, float m2)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Bf16NchwToNhwcU8VgatherKernel op;
    op.Init(src, dst, n_hw, s0, s1, s2, m0, m1, m2);
    op.Process();
}

void launch_h3_aiv_mod_5376(const Mod5376Args& a)
{
    const uint32_t nb = (a.nblk >= 1U && a.nblk <= AIV_MAX_PROGS) ? a.nblk : AIV_PROGS;
    h3_aiv_mod_5376_kernel<<<nb, nullptr, a.stream>>>(
        reinterpret_cast<uint8_t*>(a.res_out), reinterpret_cast<uint8_t*>(a.mod_out),
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.res)), reinterpret_cast<uint8_t*>(const_cast<void*>(a.gate)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.branch)), reinterpret_cast<uint8_t*>(const_cast<void*>(a.weight)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.shift)), reinterpret_cast<uint8_t*>(const_cast<void*>(a.scale)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.indices)), a.rows, a.stride_res, a.stride_gate, a.stride_branch,
        a.stride_shift, a.stride_scale, a.stride_ind, a.eps, a.mode);
}

void launch_h3_aiv_qkv_bnsd(const QkvBnsdArgs& a)
{
    const uint32_t nb = (a.nblk >= 1U && a.nblk <= AIV_MAX_PROGS) ? a.nblk : AIV_PROGS;
    h3_aiv_qkv_bnsd_bf16_kernel<<<nb, nullptr, a.stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.qkv)), reinterpret_cast<uint8_t*>(const_cast<void*>(a.rope)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(a.kw)),
        reinterpret_cast<uint8_t*>(a.bq), reinterpret_cast<uint8_t*>(a.bk), reinterpret_cast<uint8_t*>(a.bv), a.used,
        a.padded, a.rope_stride, a.num_heads, a.eps);
}

void launch_h3_aiv_vae_qkv_bsnd(const VaeQkvBsndArgs& a)
{
    const uint32_t nb = (a.nblk >= 1U && a.nblk <= AIV_MAX_PROGS) ? a.nblk : AIV_PROGS;
    h3_aiv_vae_qkv_bt8_kernel<<<nb, nullptr, a.stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.qkv)), reinterpret_cast<uint8_t*>(const_cast<void*>(a.cos_ptr)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.sin_ptr)), reinterpret_cast<uint8_t*>(a.q_out),
        reinterpret_cast<uint8_t*>(a.k_out), reinterpret_cast<uint8_t*>(a.v_out), a.batch, a.seq, a.eps);
}

void launch_h3_aiv_bf16_nchw_to_nhwc_u8(const Bf16NchwToNhwcU8Args& a)
{
    const uint32_t nb = (a.nblk >= 1U && a.nblk <= AIV_MAX_PROGS) ? a.nblk : AIV_PROGS;
    h3_aiv_bf16_nchw_to_nhwc_u8_kernel<<<nb, nullptr, a.stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.src)), reinterpret_cast<uint8_t*>(a.dst), a.n_hw, a.s0, a.s1,
        a.s2, a.m0, a.m1, a.m2);
}

extern "C" __global__ __aicore__ void h3_vae_tiles_blend_to_nhwc_u8_kernel(
    GM_ADDR tiles_bf16, GM_ADDR out_u8, int32_t grid_h, int32_t grid_w, int32_t tile_px, int32_t overlap_px)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    VaeTilesBlendToNhwcU8Kernel op;
    op.Init(tiles_bf16, out_u8, grid_h, grid_w, tile_px, overlap_px);
    op.Process();
}

void h3_launch_vae_tiles_blend_to_nhwc_u8(
    void* stream, uint32_t nblk, const void* tiles_bf16, void* out_u8,
    int32_t grid_h, int32_t grid_w, int32_t tile_px, int32_t overlap_px)
{
    if (grid_h <= 0 || grid_w <= 0 || tile_px <= 0 || (tile_px & 15) != 0 || overlap_px < 0 ||
        overlap_px >= tile_px || (overlap_px & 15) != 0 || (overlap_px >> 4) > 16) {
        return;
    }
    const uint32_t nb = (nblk >= 1U && nblk <= AIV_MAX_PROGS) ? nblk : AIV_PROGS;
    h3_vae_tiles_blend_to_nhwc_u8_kernel<<<nb, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(tiles_bf16)), reinterpret_cast<uint8_t*>(out_u8),
        grid_h, grid_w, tile_px, overlap_px);
}

extern "C" __global__ __aicore__ void h3_vae_tiles_blend_to_nhwc_u8_dual_kernel(
    GM_ADDR even_bf16, GM_ADDR odd_bf16, GM_ADDR out_u8, int32_t grid_h, int32_t grid_w, int32_t tile_px,
    int32_t overlap_px)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    VaeTilesBlendToNhwcU8Kernel op;
    op.Init(even_bf16, out_u8, grid_h, grid_w, tile_px, overlap_px, odd_bf16);
    op.Process();
}

void h3_launch_vae_tiles_blend_to_nhwc_u8_dual(
    void* stream, uint32_t nblk, const void* even_bf16, const void* odd_bf16, void* out_u8,
    int32_t grid_h, int32_t grid_w, int32_t tile_px, int32_t overlap_px)
{
    if (grid_h <= 0 || grid_w <= 0 || tile_px <= 0 || (tile_px & 15) != 0 || overlap_px < 0 ||
        overlap_px >= tile_px || (overlap_px & 15) != 0 || (overlap_px >> 4) > 16) {
        return;
    }
    const uint32_t nb = (nblk >= 1U && nblk <= AIV_MAX_PROGS) ? nblk : AIV_PROGS;
    h3_vae_tiles_blend_to_nhwc_u8_dual_kernel<<<nb, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(even_bf16)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(odd_bf16)),
        reinterpret_cast<uint8_t*>(out_u8), grid_h, grid_w, tile_px, overlap_px);
}

extern "C" __global__ __aicore__ void h3_aiv_qkv_bnsd_bf16_scaled_kernel(
    GM_ADDR qkv, GM_ADDR rope, GM_ADDR qw, GM_ADDR kw, GM_ADDR bq, GM_ADDR bk, GM_ADDR bv, int64_t used, int64_t padded,
    int64_t rope_stride, int32_t num_heads, float eps, float q_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    QkvBnsdKernel<bfloat16_t, 32, 2, 2> op;
    op.Init(qkv, rope, qw, kw, bq, bk, bv, used, padded, rope_stride, num_heads, eps, q_scale);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_bf16_nz_interleave_n_kernel(
    GM_ADDR src_a, GM_ADDR src_b, GM_ADDR dst, int64_t n_parts, int64_t part_blocks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Bf16NzInterleaveNKernel op;
    op.Init(src_a, src_b, dst, n_parts, part_blocks);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_bf16_nz_cat_k_kernel(
    GM_ADDR src_a, GM_ADDR src_b, GM_ADDR dst, int64_t n1, int64_t k1_half)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    Bf16NzCatKKernel op;
    op.Init(src_a, src_b, dst, n1, k1_half);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_vae_sr_rms_bf16_kernel(
    GM_ADDR res_out, GM_ADDR h_out, GM_ADDR res, GM_ADDR br, GM_ADDR scale_w, GM_ADDR norm_w, int64_t rows, float eps,
    int32_t mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    VaeSrRmsBf16Kernel op;
    op.Init(res_out, h_out, res, br, scale_w, norm_w, rows, eps, mode);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_swiglu_bf16_kernel(
    GM_ADDR fc1, GM_ADDR out, int64_t rows, int64_t half_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SwigluBf16Kernel<3584U, true> op;
    op.Init(fc1, out, rows, half_dim);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_swiglu_bf16_4096_l2_kernel(
    GM_ADDR fc1, GM_ADDR out, int64_t rows, int64_t half_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SwigluBf16Kernel<4096U, false> op;
    op.Init(fc1, out, rows, half_dim);
    op.Process();
}

extern "C" __global__ __aicore__ void h3_aiv_swiglu_bf16_4096_bypass_kernel(
    GM_ADDR fc1, GM_ADDR out, int64_t rows, int64_t half_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    SwigluBf16Kernel<4096U, true> op;
    op.Init(fc1, out, rows, half_dim);
    op.Process();
}

void h3_launch_qkv_bnsd_bf16_scaled(void* stream, uint32_t nblk, const void* qkv, const void* rope, const void* qw,
                                    const void* kw, void* bq, void* bk, void* bv, int64_t used, int64_t padded,
                                    int64_t rope_stride, int32_t num_heads, float eps, float q_scale)
{
    const uint32_t nb = (nblk >= 1U && nblk <= AIV_MAX_PROGS) ? nblk : AIV_PROGS;
    h3_aiv_qkv_bnsd_bf16_scaled_kernel<<<nb, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(qkv)), reinterpret_cast<uint8_t*>(const_cast<void*>(rope)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(qw)), reinterpret_cast<uint8_t*>(const_cast<void*>(kw)),
        reinterpret_cast<uint8_t*>(bq), reinterpret_cast<uint8_t*>(bk), reinterpret_cast<uint8_t*>(bv), used, padded,
        rope_stride, num_heads, eps, q_scale);
}

void h3_launch_bf16_nz_interleave_n(void* stream, uint32_t nblk, const void* src_a, const void* src_b, void* dst,
                                    int64_t n_parts, int64_t part_blocks)
{
    if (n_parts <= 0 || part_blocks <= 0) return;
    const uint32_t nb = (nblk >= 1U && nblk <= AIV_MAX_PROGS) ? nblk : AIV_PROGS;
    h3_aiv_bf16_nz_interleave_n_kernel<<<nb, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(src_a)), reinterpret_cast<uint8_t*>(const_cast<void*>(src_b)),
        reinterpret_cast<uint8_t*>(dst), n_parts, part_blocks);
}

void h3_launch_bf16_nz_cat_k(void* stream, uint32_t nblk, const void* src_a, const void* src_b, void* dst,
                             int64_t n1, int64_t k1_half)
{
    if (n1 <= 0 || k1_half <= 0) return;
    const uint32_t nb = (nblk >= 1U && nblk <= AIV_MAX_PROGS) ? nblk : AIV_PROGS;
    h3_aiv_bf16_nz_cat_k_kernel<<<nb, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(src_a)), reinterpret_cast<uint8_t*>(const_cast<void*>(src_b)),
        reinterpret_cast<uint8_t*>(dst), n1, k1_half);
}

void h3_launch_vae_sr_rms_bf16(void* stream, uint32_t nblk, void* res_out, void* h_out, const void* res,
                               const void* br, const void* scale_w, const void* norm_w, int64_t rows, float eps,
                               int32_t mode)
{
    if (rows <= 0) return;
    const uint32_t nb = (nblk >= 1U && nblk <= AIV_MAX_PROGS) ? nblk : AIV_PROGS;
    h3_aiv_vae_sr_rms_bf16_kernel<<<nb, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(res_out), reinterpret_cast<uint8_t*>(h_out),
        reinterpret_cast<uint8_t*>(const_cast<void*>(res)), reinterpret_cast<uint8_t*>(const_cast<void*>(br)),
        reinterpret_cast<uint8_t*>(const_cast<void*>(scale_w)), reinterpret_cast<uint8_t*>(const_cast<void*>(norm_w)),
        rows, eps, mode);
}

void launch_h3_aiv_swiglu_bf16(const SwigluBf16Args& a)
{
    if (a.rows <= 0 || a.half_dim <= 0 || (a.half_dim & 63) != 0) return;
    const uint32_t nb = (a.nblk >= 1U && a.nblk <= AIV_MAX_PROGS) ? a.nblk : AIV_PROGS;
    if (a.half_dim == 4096) {
        if (a.l2_bypass == 0) {
            h3_aiv_swiglu_bf16_4096_l2_kernel<<<nb, nullptr, a.stream>>>(
                reinterpret_cast<uint8_t*>(const_cast<void*>(a.fc1)), reinterpret_cast<uint8_t*>(a.out), a.rows,
                a.half_dim);
        } else {
            h3_aiv_swiglu_bf16_4096_bypass_kernel<<<nb, nullptr, a.stream>>>(
                reinterpret_cast<uint8_t*>(const_cast<void*>(a.fc1)), reinterpret_cast<uint8_t*>(a.out), a.rows,
                a.half_dim);
        }
        return;
    }
    h3_aiv_swiglu_bf16_kernel<<<nb, nullptr, a.stream>>>(
        reinterpret_cast<uint8_t*>(const_cast<void*>(a.fc1)), reinterpret_cast<uint8_t*>(a.out), a.rows, a.half_dim);
}
