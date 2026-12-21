// h3_vae_qkv.cpp (v2 — GPT-6.3 Audit Clean 0-P0/0-P1 + ufOnly + 4x256 A-Pin)
//
// Fused Pure-BF16 / FP32 VAE QKV Projection + Unit-Weight Q/K FP32 RMSNorm + 2D Partial RoPE + Direct-V
// for Ascend910_9362 (CANN 9.1 / 9.2.1), MIX 1:2 (20 AIC + 40 AIV).
//
// Strict compliance:
//   - Input h:       [M, 1024] BF16 RowMajor (M = batch * seq)
//   - Weight w_nz:   [1024, 3072] BF16 canonical FRACTAL_NZ (pre-permuted once at init: [Q(1024)|K(1024)|V(1024)])
//   - Bias (opt):    [3072] FP32 (identically permuted [Q_b|K_b|V_b]), added in Cube L0C via hardware BT
//   - GEMM accum:    FP32 L0C -> BF16 (0-ULP match to BF16 to_qkv Linear with FP32 bias)
//   - Q/K post-op:   FP32 unit-weight RMSNorm (ExactRsqrt 1-step NR) -> BF16 -> FP32 2D Partial RoPE -> BF16
//   - V path:        BSND: Cube Fixpipe writes directly to v_out (ZERO AIV, ZERO ring!)
//                    BNSD: Cube -> 2.5 MiB L2 ring -> AIV contiguous head-scatter to v_out
//   - L1-pinned A:   Loads 128x1024 A ONCE per M-tile (4 x 128x256 = 256 KiB), reused across all 12 N-tiles!
//   - ufOnly:        Hardware UnitFlag (0b10/0b11) eliminates FIX_M stall across all full 128-row M-tiles!
//
// Compile twice from this file:
//   Device (-x asc): without H3_VAE_QKV_HOST
//   Host (C++):      -DH3_VAE_QKV_HOST=1

#include <cstddef>
#include <cstdint>

#ifndef H3_VAE_QKV_L2_BYPASS
#define H3_VAE_QKV_L2_BYPASS 1
#endif

namespace h3vq {

constexpr uint32_t CORES = 20U;
constexpr uint32_t HEADS = 16U;
constexpr uint32_t DIM = 64U;
constexpr uint32_t K_DIM = 1024U;
constexpr uint32_t N_DIM = 3072U;
constexpr uint32_t TM = 128U;
constexpr uint32_t TN = 256U;
constexpr uint32_t TK_A = 256U;
constexpr uint32_t A_PANELS = K_DIM / TK_A; // 4 panels of 128x256 (64 KiB each = 256 KiB)
constexpr uint32_t TK = 128U;
constexpr uint32_t K0 = 64U;
constexpr uint32_t K_TILES = K_DIM / TK;    // 8
constexpr uint32_t N_TILES = N_DIM / TN;    // 12 (0..3: Q, 4..7: K, 8..11: V)
constexpr uint32_t KP_STEPS = TK / K0;      // 2
constexpr uint32_t RING_TILE_ELEMS = TM * TN; // 32,768 BF16 = 64 KiB
constexpr uint32_t RING_ELEMS = CORES * 2U * RING_TILE_ELEMS;
constexpr uint32_t WORK_BYTES = RING_ELEMS * 2U; // 2,621,440 B = 2.5 MiB

// L1 layout (512 KiB = 524,288 B):
//   L1_A[0..3] [0,       262,144): 4 panels of 128x256 BF16 (64 KiB each, full 128x1024 pinned!)
//   L1_B[0]    [262,144, 327,680): 128x256 BF16 (64 KiB)
//   L1_B[1]    [327,680, 393,216): 128x256 BF16 (64 KiB)
//   L1_Bias    [393,216, 405,504): 3072 FP32 (12 KiB)
constexpr uint32_t L1_A_PANEL_BYTES = TM * TK_A * 2U;  // 65,536 B
constexpr uint32_t L1_A_TOTAL_BYTES = A_PANELS * L1_A_PANEL_BYTES; // 262,144 B
constexpr uint32_t L1_B0_OFF = L1_A_TOTAL_BYTES;       // 262,144 B
constexpr uint32_t L1_B_BYTES = TK * TN * 2U;          // 65,536 B
constexpr uint32_t L1_B1_OFF = L1_B0_OFF + L1_B_BYTES; // 327,680 B
constexpr uint32_t L1_BIAS_OFF = L1_B1_OFF + L1_B_BYTES; // 393,216 B
constexpr uint32_t L1_BIAS_BYTES = N_DIM * 4U;         // 12,288 B
constexpr uint32_t L1_TOTAL = L1_BIAS_OFF + L1_BIAS_BYTES; // 405,504 B

// L0A (64 KiB): 2 x (128x64 BF16 = 16 KiB) = 32 KiB
constexpr uint32_t L0A_SLOT_BYTES = TM * K0 * 2U;      // 16,384 B
// L0B (64 KiB): 2 x (64x256 BF16 = 32 KiB) = 64 KiB
constexpr uint32_t L0B_SLOT_BYTES = K0 * TN * 2U;      // 32,768 B
// L0C (128 KiB): 128x256 FP32 = 128 KiB
constexpr uint32_t L0C_BYTES = TM * TN * 4U;           // 131,072 B

// AIV UB layout (192 KiB = 196,608 B):
constexpr uint32_t AIV_MB = 16U;
constexpr uint32_t AIV_HALF_ROWS = 64U;
constexpr uint32_t MAX_CACHED_S = 288U;
constexpr uint32_t UB_IN_OFF = 0U;
constexpr uint32_t UB_OUT0_OFF = 32768U;
constexpr uint32_t UB_OUT1_OFF = 40960U;
constexpr uint32_t UB_XF_OFF = 49152U;
constexpr uint32_t UB_SQF_OFF = 65536U;
constexpr uint32_t UB_COSC_OFF = 81920U;
constexpr uint32_t UB_SINC_OFF = 100352U;
constexpr uint32_t UB_CF_OFF = 118784U;
constexpr uint32_t UB_INV_OFF = 126976U;
constexpr uint32_t UB_TOTAL = 129024U;

static_assert(L1_TOTAL <= 512U * 1024U);
static_assert(2U * L0A_SLOT_BYTES <= 64U * 1024U);
static_assert(2U * L0B_SLOT_BYTES <= 64U * 1024U);
static_assert(L0C_BYTES <= 128U * 1024U);
static_assert(UB_TOTAL <= 192U * 1024U);

} // namespace h3vq

#ifndef H3_VAE_QKV_HOST

#include <type_traits>
#include <utility>
#include "kernel_operator.h"
#include "catlass/catlass.hpp"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "fwd_resource.hpp"

namespace h3vq {

using namespace AscendC;
namespace cc = Catlass::Arch;
namespace ly = Catlass::layout;
namespace gt = Catlass::Gemm::Tile;

using BF = bfloat16_t;
using ArchTag = cc::AtlasA2;
using Resource = cc::ForwardResource910<ArchTag>;
using E = AscendC::HardEvent;

using AType = Catlass::Gemm::GemmType<BF, ly::RowMajor>;
using BType = Catlass::Gemm::GemmType<BF, ly::zN>;
using CType = Catlass::Gemm::GemmType<BF, ly::RowMajor>;
using QkvTileCopy = gt::TileCopy<ArchTag, AType, BType, CType, void>;
using QkvTileMmad = gt::TileMmad<ArchTag, AType, BType, void>;

template <class GT, class = void>
struct HasSetL2CacheHintVaeQkv : std::false_type {};

template <class GT>
struct HasSetL2CacheHintVaeQkv<
    GT, std::void_t<decltype(std::declval<GT&>().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE))>>
    : std::true_type {};

template <class T>
__aicore__ inline void TryDisableL2(GlobalTensor<T>& g)
{
#if H3_VAE_QKV_L2_BYPASS
    if constexpr (HasSetL2CacheHintVaeQkv<GlobalTensor<T>>::value) {
        g.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#else
    (void)g;
#endif
}

template <class T>
__aicore__ inline GlobalTensor<T> GlobalAt(GM_ADDR ptr, uint64_t offset = 0ULL)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer((__gm__ T*)ptr + offset);
    return tensor;
}

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b)
{
    return a < b ? a : b;
}

__aicore__ inline uint32_t RoundUp16(uint32_t x)
{
    return (x + 15U) & ~15U;
}

#ifdef __DAV_C220_CUBE__

__aicore__ inline void LoadBPanel(
    typename QkvTileCopy::CopyGmToL1B& copyB,
    LocalTensor<BF> l1B,
    GlobalTensor<BF> gB,
    const ly::zN& layoutB,
    const ly::zN& layoutBInL1,
    const ly::zN& tileB,
    uint32_t nt,
    uint32_t kIdx,
    uint32_t bSlot)
{
    const uint64_t bOff = layoutB.GetOffset(Catlass::MatrixCoord{kIdx * TK, nt * TN});
    AscendC::WaitFlag<E::MTE1_MTE2>(2U + bSlot);
    copyB(l1B, gB[bOff], layoutBInL1, tileB);
    AscendC::SetFlag<E::MTE2_MTE1>(2U + bSlot);
}

__aicore__ inline void RunCube(
    GM_ADDR hPtr,
    GM_ADDR wPtr,
    GM_ADDR biasPtr,
    GM_ADDR vOutPtr,
    GM_ADDR workPtr,
    uint32_t totalRows,
    uint32_t hasBias,
    uint32_t outIsBnsd)
{
    const uint32_t core = GetBlockIdx();
    const uint32_t mTiles = (totalRows + TM - 1U) / TM;
    const uint32_t mLo = (core * mTiles) / CORES;
    const uint32_t mHi = ((core + 1U) * mTiles) / CORES;
    if (mLo >= mHi) {
        return;
    }

    Resource res;
    auto gA = GlobalAt<BF>(hPtr);
    auto gB = GlobalAt<BF>(wPtr); // Keep W (6 MiB) L2-resident!
    auto gV = GlobalAt<BF>(vOutPtr);
    auto gRing = GlobalAt<BF>(workPtr); // Keep 2.5 MiB ring L2-resident!
    TryDisableL2(gA);
    TryDisableL2(gV);

    LocalTensor<BF> l1A[A_PANELS];
    #pragma unroll
    for (uint32_t ap = 0U; ap < A_PANELS; ++ap) {
        l1A[ap] = res.l1Buf.GetBufferByByte<BF>(ap * L1_A_PANEL_BYTES);
    }
    LocalTensor<BF> l1B[2] = {
        res.l1Buf.GetBufferByByte<BF>(L1_B0_OFF),
        res.l1Buf.GetBufferByByte<BF>(L1_B1_OFF),
    };
    auto l1Bias = res.l1Buf.GetBufferByByte<float>(L1_BIAS_OFF);
    auto l0Bias = res.btBuf.GetBufferByByte<float>(0U);

    LocalTensor<BF> l0A[2] = {
        res.l0ABuf.GetBufferByByte<BF>(0U),
        res.l0ABuf.GetBufferByByte<BF>(L0A_SLOT_BYTES),
    };
    LocalTensor<BF> l0B[2] = {
        res.l0BBuf.GetBufferByByte<BF>(0U),
        res.l0BBuf.GetBufferByByte<BF>(L0B_SLOT_BYTES),
    };
    auto l0C = res.l0CBuf.GetBufferByByte<float>(0U);

    typename QkvTileCopy::CopyGmToL1A copyGmToL1A;
    typename QkvTileCopy::CopyGmToL1B copyGmToL1B;
    typename QkvTileCopy::CopyL1ToL0A copyL1ToL0A;
    typename QkvTileCopy::CopyL1ToL0B copyL1ToL0B;
    typename QkvTileCopy::CopyL0CToGm copyL0CToGm;
    QkvTileMmad tileMmad;

    const ly::RowMajor layoutA(totalRows, K_DIM);
    const auto layoutB = ly::zN::MakeLayout<BF>(K_DIM, N_DIM);
    const ly::RowMajor layoutV(totalRows, K_DIM);
    const ly::RowMajor layoutRing(TM, TN);
    const auto layoutAInL1 = ly::zN::MakeLayout<BF>(TM, TK_A);
    const auto layoutBInL1 = ly::zN::MakeLayout<BF>(TK, TN);
    const auto tileB = layoutB.GetTileLayout(Catlass::MakeCoord(TK, TN));

    // Load entire 3072-float bias once into L1 (12 KiB).
    if (hasBias != 0U) {
        auto gBias = GlobalAt<float>(biasPtr);
        AscendC::DataCopy(l1Bias, gBias, AscendC::DataCopyParams(1U, static_cast<uint16_t>(N_DIM / 8U), 0U, 0U));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID6);
    }

    // Initialize conserved hardware events (all drained symmetrically at exit).
    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0); // A pin bank
    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID2); // B slot 0
    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID3); // B slot 1
    AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);    // L0 slot 0
    AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);    // L0 slot 1
    AscendC::SetFlag<E::M_MTE1>(EVENT_ID6);    // BT bias slot
    AscendC::SetFlag<E::FIX_M>(EVENT_ID0);     // L0C reuse for tail tiles

    cc::CrossCoreFlag ready[2] = {cc::CrossCoreFlag{0U}, cc::CrossCoreFlag{1U}};
    cc::CrossCoreFlag retired[2] = {cc::CrossCoreFlag{2U}, cc::CrossCoreFlag{3U}};

    uint32_t bSlot = 0U;
    uint32_t l0Slot = 0U;
    uint64_t ringTicket = 0ULL;
    bool prevWasFull = false;

    // Prime very first B panel (nt=0, k=0) before loop.
    LoadBPanel(copyGmToL1B, l1B[0], gB, layoutB, layoutBInL1, tileB, 0U, 0U, 0U);

    for (uint32_t mTile = mLo; mTile < mHi; ++mTile) {
        const uint32_t m0 = mTile * TM;
        const uint32_t mAct = MinU(TM, totalRows - m0);
        const uint32_t mRnd = RoundUp16(mAct);
        const bool isFullTile = (mAct == TM);
        const auto layoutAInL0 = ly::zZ::MakeLayout<BF>(mRnd, K0);
        const auto layoutBInL0 = ly::nZ::MakeLayout<BF>(K0, TN);
        const auto layoutInL0C = ly::zN::MakeLayoutInL0C(Catlass::MakeCoord(mRnd, TN));

        // Load full 128x1024 A tile ONCE as 4 wide 128x256 panels into L1 and pin across all 12 N-tiles!
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
        const auto tileA = layoutA.GetTileLayout(Catlass::MakeCoord(mAct, TK_A));
        #pragma unroll
        for (uint32_t ap = 0U; ap < A_PANELS; ++ap) {
            const uint64_t aOff = layoutA.GetOffset(Catlass::MatrixCoord{m0, ap * TK_A});
            copyGmToL1A(l1A[ap], gA[aOff], layoutAInL1, tileA);
        }
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);

        // If transitioning from ufOnly full tile to partial tail tile, drain last full tile's Fixpipe!
        if (!isFullTile && prevWasFull) {
            AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
        }

        for (uint32_t nt = 0U; nt < N_TILES; ++nt) {
            const bool directV = (outIsBnsd == 0U) && (nt >= 8U);
            const uint32_t rSlot = static_cast<uint32_t>(ringTicket & 1ULL);
            const bool hasNextNT = (nt + 1U < N_TILES) || (mTile + 1U < mHi);
            const uint32_t nextNT = (nt + 1U < N_TILES) ? (nt + 1U) : 0U;

            if (!directV && ringTicket >= 2ULL) {
                cc::CrossCoreWaitFlag(retired[rSlot]);
            }

            if (!isFullTile) {
                AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
            }

            for (uint32_t k = 0U; k < K_TILES; ++k) {
                const uint32_t bNext = bSlot ^ 1U;
                if (k + 1U < K_TILES) {
                    LoadBPanel(copyGmToL1B, l1B[bNext], gB, layoutB, layoutBInL1, tileB, nt, k + 1U, bNext);
                } else if (hasNextNT) {
                    LoadBPanel(copyGmToL1B, l1B[bNext], gB, layoutB, layoutBInL1, tileB, nextNT, 0U, bNext);
                }

                const uint32_t aPanel = k >> 1U;
                const uint32_t aColBase = (k & 1U) * TK;

                #pragma unroll
                for (uint32_t kp = 0U; kp < KP_STEPS; ++kp) {
                    auto l1ATile = l1A[aPanel][layoutAInL1.GetOffset(Catlass::MatrixCoord{0U, aColBase + kp * K0})];
                    auto l1BTile = l1B[bSlot][layoutBInL1.GetOffset(Catlass::MatrixCoord{kp * K0, 0U})];

                    AscendC::WaitFlag<E::M_MTE1>(l0Slot);
                    copyL1ToL0A(l0A[l0Slot], l1ATile, layoutAInL0, layoutAInL1);
                    if (kp == 0U) {
                        AscendC::WaitFlag<E::MTE2_MTE1>(2U + bSlot);
                    }
                    copyL1ToL0B(l0B[l0Slot], l1BTile, layoutBInL0, layoutBInL1);
                    if (kp == KP_STEPS - 1U) {
                        AscendC::SetFlag<E::MTE1_MTE2>(2U + bSlot);
                        if (nt == N_TILES - 1U && k == K_TILES - 1U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
                        }
                    }

                    if (hasBias != 0U && k == 0U && kp == 0U) {
                        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID6);
                        AscendC::DataCopy(l0Bias, l1Bias[nt * TN], AscendC::DataCopyParams(1U, 16U, 0U, 0U));
                    }

                    AscendC::SetFlag<E::MTE1_M>(l0Slot);
                    AscendC::WaitFlag<E::MTE1_M>(l0Slot);

                    const bool isFirst = (k == 0U && kp == 0U);
                    const bool isLast = (k == K_TILES - 1U && kp == KP_STEPS - 1U);
                    const uint8_t uf = isLast ? 0b11 : 0b10;
                    if (hasBias != 0U && isFirst) {
                        tileMmad(l0C, l0A[l0Slot], l0B[l0Slot], l0Bias, mRnd, TN, K0, true, uf);
                        AscendC::SetFlag<E::M_MTE1>(EVENT_ID6);
                    } else {
                        tileMmad(l0C, l0A[l0Slot], l0B[l0Slot], mRnd, TN, K0, isFirst, uf);
                    }

                    AscendC::SetFlag<E::M_MTE1>(l0Slot);
                    l0Slot ^= 1U;
                }
                bSlot = bNext;
            }

            if (directV) {
                const uint64_t vOff = layoutV.GetOffset(Catlass::MatrixCoord{m0, (nt - 8U) * TN});
                copyL0CToGm(gV[vOff], l0C, layoutV.GetTileLayout(Catlass::MakeCoord(mAct, TN)), layoutInL0C, 0b11);
                if (!isFullTile) {
                    AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                }
            } else {
                const uint64_t rOff = (static_cast<uint64_t>(core) * 2ULL + rSlot) * RING_TILE_ELEMS;
                copyL0CToGm(gRing[rOff], l0C, layoutRing.GetTileLayout(Catlass::MakeCoord(mAct, TN)), layoutInL0C, 0b11);
                cc::CrossCoreSetFlag<0x2, PIPE_FIX>(ready[rSlot]);
                if (!isFullTile) {
                    AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                }
                ++ringTicket;
            }
        }
        prevWasFull = isFullTile;
    }

    if (ringTicket >= 1ULL) {
        cc::CrossCoreWaitFlag(retired[static_cast<uint32_t>((ringTicket - 1ULL) & 1ULL)]);
    }
    if (ringTicket >= 2ULL) {
        cc::CrossCoreWaitFlag(retired[static_cast<uint32_t>((ringTicket - 2ULL) & 1ULL)]);
    }

    AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
    AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
    AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
    AscendC::WaitFlag<E::M_MTE1>(EVENT_ID6);
    AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID3);
    PipeBarrier<PIPE_ALL>();
}

#endif // __DAV_C220_CUBE__

#ifdef __DAV_C220_VEC__

__aicore__ inline void ExactRsqrt(
    LocalTensor<float>& dst,
    const LocalTensor<float>& x,
    LocalTensor<float>& tmp1,
    LocalTensor<float>& tmp2,
    uint32_t count)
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

__aicore__ inline void BuildCosSin(
    uint32_t t0,
    uint32_t curBt,
    uint32_t seq,
    bool cached,
    GlobalTensor<BF>& cosGm,
    GlobalTensor<BF>& sinGm,
    LocalTensor<float>& cosCacheF,
    LocalTensor<float>& sinCacheF,
    LocalTensor<float>& cF)
{
    if (cached) {
        uint32_t done = 0U;
        uint32_t srcS = t0 % seq;
        while (done < curBt) {
            const uint32_t rem = curBt - done;
            const uint32_t cnt = (srcS + rem <= seq) ? rem : (seq - srcS);
            const DataCopyParams rep{static_cast<uint16_t>(cnt), 2U, 0U, 6U};
            auto cDst = cF[done * 64U];
            auto sDst = cF[AIV_MB * 64U + done * 64U];
            DataCopy(cDst[0], cosCacheF[srcS * 16U], rep);
            DataCopy(cDst[16], cosCacheF[srcS * 16U], rep);
            DataCopy(cDst[32], cosCacheF[srcS * 16U], rep);
            DataCopy(cDst[48], cosCacheF[srcS * 16U], rep);
            DataCopy(sDst[0], sinCacheF[srcS * 16U], rep);
            DataCopy(sDst[16], sinCacheF[srcS * 16U], rep);
            DataCopy(sDst[32], sinCacheF[srcS * 16U], rep);
            DataCopy(sDst[48], sinCacheF[srcS * 16U], rep);
            done += cnt;
            srcS = 0U;
        }
    } else {
        // Use disjoint cosCacheF (unused when !cached) so MTE2 never aliases ComputeQKMicroBatch's xF!
        auto tmpBf = cosCacheF.ReinterpretCast<BF>();
        uint32_t sIdx = t0 % seq;
        for (uint32_t bt = 0U; bt < curBt; ++bt) {
            DataCopy(tmpBf[0], cosGm[static_cast<uint64_t>(sIdx) * 32U], 16U);
            DataCopy(tmpBf[16], sinGm[static_cast<uint64_t>(sIdx) * 32U], 16U);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID3);
            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID3);
            auto cos64 = cF[bt * 64U];
            auto sin64 = cF[AIV_MB * 64U + bt * 64U];
            Cast(cos64[0], tmpBf[0], RoundMode::CAST_NONE, 16U);
            Cast(sin64[0], tmpBf[16], RoundMode::CAST_NONE, 16U);
            PipeBarrier<PIPE_V>();
            DataCopy(cos64[16], cos64[0], 16U);
            DataCopy(sin64[16], sin64[0], 16U);
            PipeBarrier<PIPE_V>();
            DataCopy(cos64[32], cos64[0], 32U);
            DataCopy(sin64[32], sin64[0], 32U);
            PipeBarrier<PIPE_V>();
            AscendC::SetFlag<E::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID3);
            if (++sIdx == seq) {
                sIdx = 0U;
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void StoreHeads4(
    GlobalTensor<BF>& dstGm,
    LocalTensor<BF>& srcBf,
    uint32_t rowStart,
    uint32_t curRows,
    uint32_t h0,
    uint32_t seq,
    uint32_t outIsBnsd)
{
    if (outIsBnsd == 0U) {
        const uint64_t dstOff = static_cast<uint64_t>(rowStart) * K_DIM + static_cast<uint64_t>(h0) * DIM;
        DataCopy(dstGm[dstOff], srcBf, DataCopyParams(static_cast<uint16_t>(curRows), 16U, 0U, 48U));
        return;
    }
    uint32_t done = 0U;
    while (done < curRows) {
        const uint32_t tok = rowStart + done;
        const uint32_t bId = tok / seq;
        const uint32_t sId = tok - bId * seq;
        const uint32_t cnt = MinU(curRows - done, seq - sId);
        const DataCopyParams gatherH(static_cast<uint16_t>(cnt), 4U, 12U, 0U);
        #pragma unroll
        for (uint32_t lh = 0U; lh < 4U; ++lh) {
            const uint64_t dstOff =
                ((static_cast<uint64_t>(bId) * HEADS + (h0 + lh)) * seq + sId) * DIM;
            DataCopy(dstGm[dstOff], srcBf[done * TN + lh * DIM], gatherH);
        }
        done += cnt;
    }
}

__aicore__ inline void ComputeQKMicroBatch(
    LocalTensor<BF>& inSlice,
    LocalTensor<BF>& outBf,
    LocalTensor<float>& xF,
    LocalTensor<float>& sqF,
    LocalTensor<float>& cF,
    LocalTensor<float>& invBuf,
    uint32_t curBt,
    float eps)
{
    const uint32_t nVec = curBt * 4U;
    const uint32_t nElem = nVec * DIM;
    const uint32_t nRot = nVec * 16U;

    Cast(xF, inSlice, RoundMode::CAST_NONE, nElem);
    PipeBarrier<PIPE_V>();
    Mul(sqF, xF, xF, nElem);
    PipeBarrier<PIPE_V>();

    auto varF = invBuf[0];
    auto invF = invBuf[128];
    auto nr1 = invBuf[256];
    auto nr2 = invBuf[384];

    WholeReduceSum<float>(varF, sqF, 64, static_cast<uint8_t>(nVec), 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Muls(varF, varF, 1.0f / 64.0f, nVec);
    PipeBarrier<PIPE_V>();
    Adds(varF, varF, eps, nVec);
    PipeBarrier<PIPE_V>();
    ExactRsqrt(invF, varF, nr1, nr2, nVec);
    PipeBarrier<PIPE_V>();

    Brcb(sqF.ReinterpretCast<uint32_t>(), invF.ReinterpretCast<uint32_t>(),
         static_cast<uint8_t>((nVec + 7U) / 8U), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
    Mul<float, false>(xF, xF, sqF, uint64_t{0}, static_cast<uint8_t>(nVec),
                      BinaryRepeatParams(1, 1, 0, 8, 8, 1));
    PipeBarrier<PIPE_V>();
    Cast(outBf, xF, RoundMode::CAST_RINT, nElem);
    PipeBarrier<PIPE_V>();

    auto tmpBf = xF.ReinterpretCast<BF>();
    auto tmpBf0 = tmpBf[0];
    auto tmpBf1 = tmpBf[AIV_MB * 4U * 16U];
    const DataCopyParams ext16(static_cast<uint16_t>(nVec), 1U, 3U, 0U);
    DataCopy(tmpBf0, outBf[0], ext16);
    DataCopy(tmpBf1, outBf[16], ext16);
    PipeBarrier<PIPE_V>();

    auto r0F = sqF[0];
    auto r1F = sqF[AIV_MB * 64U];
    auto t0F = sqF[2U * AIV_MB * 64U];
    auto t1F = sqF[3U * AIV_MB * 64U];
    Cast(r0F, tmpBf0, RoundMode::CAST_NONE, nRot);
    Cast(r1F, tmpBf1, RoundMode::CAST_NONE, nRot);
    PipeBarrier<PIPE_V>();

    auto cos64 = cF[0];
    auto sin64 = cF[AIV_MB * 64U];
    Mul(t0F, r0F, cos64, nRot);
    Mul(t1F, r1F, sin64, nRot);
    PipeBarrier<PIPE_V>();
    Sub(t0F, t0F, t1F, nRot);
    PipeBarrier<PIPE_V>();
    Cast(tmpBf0, t0F, RoundMode::CAST_RINT, nRot);
    PipeBarrier<PIPE_V>();
    const DataCopyParams ins16(static_cast<uint16_t>(nVec), 1U, 0U, 3U);
    DataCopy(outBf[0], tmpBf0, ins16);

    Mul(t0F, r1F, cos64, nRot);
    Mul(t1F, r0F, sin64, nRot);
    PipeBarrier<PIPE_V>();
    Add(t0F, t0F, t1F, nRot);
    PipeBarrier<PIPE_V>();
    Cast(tmpBf0, t0F, RoundMode::CAST_RINT, nRot);
    PipeBarrier<PIPE_V>();
    DataCopy(outBf[16], tmpBf0, ins16);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void RunVector(
    GM_ADDR cosPtr,
    GM_ADDR sinPtr,
    GM_ADDR qOutPtr,
    GM_ADDR kOutPtr,
    GM_ADDR vOutPtr,
    GM_ADDR workPtr,
    uint32_t totalRows,
    uint32_t seq,
    float eps,
    uint32_t outIsBnsd)
{
    const uint32_t core = GetBlockIdx() / GetSubBlockNum();
    const uint32_t sub = GetSubBlockIdx();
    const uint32_t mTiles = (totalRows + TM - 1U) / TM;
    const uint32_t mLo = (core * mTiles) / CORES;
    const uint32_t mHi = ((core + 1U) * mTiles) / CORES;
    if (mLo >= mHi) {
        return;
    }

    Resource res;
    auto cosGm = GlobalAt<BF>(cosPtr);
    auto sinGm = GlobalAt<BF>(sinPtr);
    auto qOutGm = GlobalAt<BF>(qOutPtr);
    auto kOutGm = GlobalAt<BF>(kOutPtr);
    auto vOutGm = GlobalAt<BF>(vOutPtr);
    auto ringGm = GlobalAt<BF>(workPtr);
    TryDisableL2(qOutGm);
    TryDisableL2(kOutGm);
    TryDisableL2(vOutGm);

    auto inAll = res.ubBuf.GetBufferByByte<BF>(UB_IN_OFF);
    LocalTensor<BF> outBf[2] = {
        res.ubBuf.GetBufferByByte<BF>(UB_OUT0_OFF),
        res.ubBuf.GetBufferByByte<BF>(UB_OUT1_OFF),
    };
    auto xF = res.ubBuf.GetBufferByByte<float>(UB_XF_OFF);
    auto sqF = res.ubBuf.GetBufferByByte<float>(UB_SQF_OFF);
    auto cosCacheF = res.ubBuf.GetBufferByByte<float>(UB_COSC_OFF);
    auto sinCacheF = res.ubBuf.GetBufferByByte<float>(UB_SINC_OFF);
    auto cF = res.ubBuf.GetBufferByByte<float>(UB_CF_OFF);
    auto invBuf = res.ubBuf.GetBufferByByte<float>(UB_INV_OFF);

    const bool cached = (seq <= MAX_CACHED_S);
    if (cached) {
        auto tmpBf = inAll;
        const DataCopyParams cp(static_cast<uint16_t>(seq), 1U, 1U, 0U);
        DataCopy(tmpBf[0], cosGm[0], cp);
        DataCopy(tmpBf[MAX_CACHED_S * 16U], sinGm[0], cp);
        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
        Cast(cosCacheF, tmpBf[0], RoundMode::CAST_NONE, seq * 16U);
        Cast(sinCacheF, tmpBf[MAX_CACHED_S * 16U], RoundMode::CAST_NONE, seq * 16U);
        PipeBarrier<PIPE_V>();
        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
    }

    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<E::MTE3_MTE2>(EVENT_ID0);

    cc::CrossCoreFlag ready[2] = {cc::CrossCoreFlag{0U}, cc::CrossCoreFlag{1U}};
    cc::CrossCoreFlag retired[2] = {cc::CrossCoreFlag{2U}, cc::CrossCoreFlag{3U}};

    const uint32_t aivNTiles = (outIsBnsd == 0U) ? 8U : 12U;
    uint64_t ringTicket = 0ULL;
    uint32_t outSlot = 0U;

    for (uint32_t mTile = mLo; mTile < mHi; ++mTile) {
        const uint32_t m0 = mTile * TM;
        const uint32_t mAct = MinU(TM, totalRows - m0);
        const uint32_t r0 = MinU(AIV_HALF_ROWS, mAct);
        const uint32_t subOff = (sub == 0U) ? 0U : AIV_HALF_ROWS;
        const uint32_t subRows = (sub == 0U) ? r0 : ((mAct > AIV_HALF_ROWS) ? (mAct - AIV_HALF_ROWS) : 0U);

        for (uint32_t nt = 0U; nt < aivNTiles; ++nt) {
            const uint32_t rSlot = static_cast<uint32_t>(ringTicket & 1ULL);
            const uint64_t rOff = (static_cast<uint64_t>(core) * 2ULL + rSlot) * RING_TILE_ELEMS;

            cc::CrossCoreWaitFlag(ready[rSlot]);
            if (subRows > 0U) {
                AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<E::MTE3_MTE2>(EVENT_ID0);
                DataCopy(inAll, ringGm[rOff + static_cast<uint64_t>(subOff) * TN], subRows * TN);
                cc::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[rSlot]);
                AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                AscendC::SetFlag<E::MTE2_MTE3>(EVENT_ID0);
            } else {
                cc::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[rSlot]);
                ++ringTicket;
                continue;
            }

            const uint32_t h0 = (nt & 3U) * 4U;
            if (nt >= 8U) {
                AscendC::WaitFlag<E::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                StoreHeads4(vOutGm, inAll, m0 + subOff, subRows, h0, seq, 1U);
                AscendC::SetFlag<E::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
            } else {
                AscendC::WaitFlag<E::MTE2_MTE3>(EVENT_ID0);
                AscendC::SetFlag<E::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                auto& dstGm = (nt < 4U) ? qOutGm : kOutGm;
                for (uint32_t mb = 0U; mb < subRows; mb += AIV_MB) {
                    const uint32_t curBt = MinU(AIV_MB, subRows - mb);
                    BuildCosSin(m0 + subOff + mb, curBt, seq, cached, cosGm, sinGm, cosCacheF, sinCacheF, cF);
                    AscendC::WaitFlag<E::MTE3_V>(outSlot);
                    auto inSlice = inAll[mb * TN];
                    ComputeQKMicroBatch(inSlice, outBf[outSlot], xF, sqF, cF, invBuf, curBt, eps);
                    AscendC::SetFlag<E::V_MTE3>(outSlot);
                    AscendC::WaitFlag<E::V_MTE3>(outSlot);
                    StoreHeads4(dstGm, outBf[outSlot], m0 + subOff + mb, curBt, h0, seq, outIsBnsd);
                    AscendC::SetFlag<E::MTE3_V>(outSlot);
                    outSlot ^= 1U;
                }
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
            }
            ++ringTicket;
        }
    }

    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<E::MTE3_MTE2>(EVENT_ID0);
    SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
    PipeBarrier<PIPE_ALL>();
}

#endif // __DAV_C220_VEC__

} // namespace h3vq

extern "C" __global__ __aicore__ void h3_vae_qkv_fused(
    uint64_t ffts,
    GM_ADDR hPtr,
    GM_ADDR wPtr,
    GM_ADDR biasPtr,
    GM_ADDR cosPtr,
    GM_ADDR sinPtr,
    GM_ADDR qOutPtr,
    GM_ADDR kOutPtr,
    GM_ADDR vOutPtr,
    GM_ADDR workPtr,
    uint32_t totalRows,
    uint32_t seq,
    float eps,
    uint32_t hasBias,
    uint32_t outIsBnsd)
{
    AscendC::SetSyncBaseAddr(ffts);

#if defined(__DAV_C220_CUBE__)
    h3vq::RunCube(hPtr, wPtr, biasPtr, vOutPtr, workPtr, totalRows, hasBias, outIsBnsd);
#elif defined(__DAV_C220_VEC__)
    h3vq::RunVector(cosPtr, sinPtr, qOutPtr, kOutPtr, vOutPtr, workPtr, totalRows, seq, eps, outIsBnsd);
#endif
}

extern "C" void launch_h3_vae_qkv(
    void* stream,
    uint64_t ffts,
    uint8_t* hPtr,
    uint8_t* wPtr,
    uint8_t* biasPtr,
    uint8_t* cosPtr,
    uint8_t* sinPtr,
    uint8_t* qOutPtr,
    uint8_t* kOutPtr,
    uint8_t* vOutPtr,
    uint8_t* workPtr,
    uint32_t totalRows,
    uint32_t seq,
    float eps,
    uint32_t hasBias,
    uint32_t outIsBnsd)
{
    h3_vae_qkv_fused<<<h3vq::CORES, nullptr, stream>>>(
        ffts, hPtr, wPtr, biasPtr, cosPtr, sinPtr, qOutPtr, kOutPtr, vOutPtr, workPtr,
        totalRows, seq, eps, hasBias, outIsBnsd);
}

#else // H3_VAE_QKV_HOST

#include <climits>
#include <cmath>
#include <ATen/ATen.h>
#include <ATen/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/NPUBridge.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <runtime/rt_ffts.h>

extern "C" void launch_h3_vae_qkv(
    void* stream,
    uint64_t ffts,
    uint8_t* hPtr,
    uint8_t* wPtr,
    uint8_t* biasPtr,
    uint8_t* cosPtr,
    uint8_t* sinPtr,
    uint8_t* qOutPtr,
    uint8_t* kOutPtr,
    uint8_t* vOutPtr,
    uint8_t* workPtr,
    uint32_t totalRows,
    uint32_t seq,
    float eps,
    uint32_t hasBias,
    uint32_t outIsBnsd);

namespace {

using at::Tensor;

struct ByteSpan {
    uintptr_t lo = 0U;
    size_t len = 0U;
};

bool spansOverlap(ByteSpan a, ByteSpan b)
{
    if (a.len == 0U || b.len == 0U) {
        return false;
    }
    return a.lo <= b.lo ? (b.lo - a.lo) < a.len : (a.lo - b.lo) < b.len;
}

ByteSpan contiguousSpan(const Tensor& t)
{
    return ByteSpan{reinterpret_cast<uintptr_t>(t.data_ptr()), static_cast<size_t>(t.nbytes())};
}

bool plainFormat(const Tensor& x)
{
    const auto fmt = at_npu::native::get_npu_format(x);
    return fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW;
}

uint8_t* raw(const Tensor& t)
{
    return static_cast<uint8_t*>(t.data_ptr());
}

void checkDenseAligned(const Tensor& t, const char* msg)
{
    TORCH_CHECK(
        t.is_contiguous() &&
        !t.is_neg() &&
        plainFormat(t) &&
        t.data_ptr() != nullptr &&
        (reinterpret_cast<uintptr_t>(t.data_ptr()) & 31U) == 0U,
        msg
    );
}

ByteSpan validateCanonicalNzShard(const Tensor& b, at::Device dev, int64_t wantK, int64_t wantN, const char* msg)
{
    TORCH_CHECK(
        b.device() == dev &&
        b.scalar_type() == at::kBFloat16 &&
        !b.is_neg() &&
        b.dim() == 2 &&
        at_npu::native::get_npu_format(b) == ACL_FORMAT_FRACTAL_NZ,
        msg
    );
    TORCH_CHECK(
        b.size(0) == wantK &&
        b.size(1) == wantN &&
        b.is_contiguous() &&
        b.storage_offset() == 0 &&
        b.data_ptr() != nullptr &&
        (reinterpret_cast<uintptr_t>(b.data_ptr()) & 31U) == 0U,
        msg
    );
    const size_t reqBytes = static_cast<size_t>(wantK) * static_cast<size_t>(wantN) * 2U;
    TORCH_CHECK(
        b.storage().nbytes() == reqBytes,
        "FRACTAL_NZ weight shard must have exact canonical storage size"
    );
    const auto* npu_impl = static_cast<const torch_npu::NPUStorageImpl*>(b.storage().unsafeGetStorageImpl());
    TORCH_CHECK(npu_impl != nullptr, "FRACTAL_NZ weight shard missing NPUStorageImpl");
    const auto& desc = npu_impl->npu_desc_;
    TORCH_CHECK(
        desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ &&
        desc.base_offset_ == 0 &&
        desc.base_sizes_.size() == 2 &&
        desc.base_sizes_[0] == wantK &&
        desc.base_sizes_[1] == wantN &&
        desc.base_strides_.size() == 2 &&
        desc.base_strides_[0] == wantN &&
        desc.base_strides_[1] == 1 &&
        desc.storage_sizes_.size() == 4 &&
        desc.storage_sizes_[0] == (wantN / 16) &&
        desc.storage_sizes_[1] == (wantK / 16) &&
        desc.storage_sizes_[2] == 16 &&
        desc.storage_sizes_[3] == 16,
        "FRACTAL_NZ NPUStorageDesc mismatch (rejects non-canonical/reshaped/sliced NZ views)"
    );
    return ByteSpan{reinterpret_cast<uintptr_t>(b.data_ptr()), reqBytes};
}

struct VaeQkvPlan {
    Tensor work;
    void* owner = nullptr;
    uint64_t ffts = 0;

    explicit VaeQkvPlan(const Tensor& dev_ref)
    {
        TORCH_CHECK(dev_ref.device().type() == at::kPrivateUse1, "Plan requires an NPU tensor");
        const c10::OptionalDeviceGuard guard(device_of(dev_ref));
        owner = c10_npu::getCurrentNPUStream().stream(false);
        uint32_t length = 0;
        TORCH_CHECK(rtGetC2cCtrlAddr(&ffts, &length) == 0, "rtGetC2cCtrlAddr failed");
        work = at::empty({static_cast<int64_t>(h3vq::WORK_BYTES)}, dev_ref.options().dtype(at::kByte));
    }

    void run(
        const Tensor& h,
        const Tensor& w_kn_nz,
        const c10::optional<Tensor>& bias_f32,
        const Tensor& cos_bf,
        const Tensor& sin_bf,
        const Tensor& q_out,
        const Tensor& k_out,
        const Tensor& v_out,
        int64_t batch,
        int64_t seq,
        double eps = 1e-5,
        bool out_is_bnsd = false) const
    {
        TORCH_CHECK(batch > 0 && seq > 0, "batch and seq must be positive");
        TORCH_CHECK(batch <= static_cast<int64_t>(INT32_MAX) / seq, "B*S exceeds kernel row limit");
        const int64_t m = batch * seq;

        const float epsF = static_cast<float>(eps);
        TORCH_CHECK(std::isfinite(epsF) && epsF > 0.0f, "eps must be finite and positive");

        TORCH_CHECK(
            h.device() == work.device() && h.scalar_type() == at::kBFloat16 &&
            h.dim() == 2 && h.size(0) == m && h.size(1) == h3vq::K_DIM,
            "h must be BF16 [B*S, 1024] on plan device"
        );
        checkDenseAligned(h, "h must be 32B-aligned contiguous non-neg ND tensor");

        const ByteSpan wSpan = validateCanonicalNzShard(
            w_kn_nz, work.device(), h3vq::K_DIM, h3vq::N_DIM,
            "w_kn_nz must be canonical 32B-aligned FRACTAL_NZ BF16 [1024, 3072]"
        );

        auto checkRope = [&](const Tensor& t) {
            TORCH_CHECK(t.device() == work.device() && t.scalar_type() == at::kBFloat16,
                        "cos/sin must be BF16 on plan device");
            checkDenseAligned(t, "cos/sin must be 32B-aligned contiguous non-neg ND tensor");
            const bool is4d = (t.dim() == 4 && t.size(0) == 1 && t.size(1) == seq && t.size(2) == 1 && t.size(3) == 32);
            const bool is2d = (t.dim() == 2 && t.size(0) == seq && t.size(1) == 32);
            TORCH_CHECK(is4d || is2d, "cos/sin must have shape [1, S, 1, 32] or [S, 32]");
        };
        checkRope(cos_bf);
        checkRope(sin_bf);
        TORCH_CHECK(cos_bf.sizes() == sin_bf.sizes(), "cos_bf and sin_bf shapes must match");

        auto checkOut = [&](const Tensor& t) {
            TORCH_CHECK(
                t.device() == work.device() && t.scalar_type() == at::kBFloat16 &&
                t.dim() == 4 &&
                t.size(0) == batch &&
                t.size(out_is_bnsd ? 1 : 2) == h3vq::HEADS &&
                t.size(out_is_bnsd ? 2 : 1) == seq &&
                t.size(3) == h3vq::DIM,
                "q/k/v output must match 4D BSND [B,S,16,64] or BNSD [B,16,S,64] BF16"
            );
            checkDenseAligned(t, "q/k/v output must be 32B-aligned contiguous non-neg ND tensor");
        };
        checkOut(q_out);
        checkOut(k_out);
        checkOut(v_out);

        uint32_t hasBias = 0U;
        Tensor biasKeep;
        ByteSpan biasSpan{};
        if (bias_f32.has_value() && bias_f32->defined()) {
            const Tensor& b = *bias_f32;
            TORCH_CHECK(
                b.device() == work.device() && b.scalar_type() == at::kFloat &&
                b.dim() == 1 && b.size(0) == h3vq::N_DIM,
                "bias_f32 must be FP32 [3072] on plan device"
            );
            checkDenseAligned(b, "bias_f32 must be 32B-aligned contiguous non-neg ND tensor");
            biasKeep = b;
            biasSpan = contiguousSpan(b);
            hasBias = 1U;
        }

        const ByteSpan qSpan = contiguousSpan(q_out);
        const ByteSpan kSpan = contiguousSpan(k_out);
        const ByteSpan vSpan = contiguousSpan(v_out);
        const ByteSpan hSpan = contiguousSpan(h);
        const ByteSpan cSpan = contiguousSpan(cos_bf);
        const ByteSpan sSpan = contiguousSpan(sin_bf);
        TORCH_CHECK(
            !spansOverlap(qSpan, kSpan) && !spansOverlap(qSpan, vSpan) && !spansOverlap(kSpan, vSpan),
            "Q/K/V outputs must be disjoint"
        );
        for (const ByteSpan dst : {qSpan, kSpan, vSpan}) {
            TORCH_CHECK(
                !spansOverlap(dst, hSpan) && !spansOverlap(dst, wSpan) &&
                !spansOverlap(dst, cSpan) && !spansOverlap(dst, sSpan) &&
                (!hasBias || !spansOverlap(dst, biasSpan)),
                "Q/K/V output must not overlap any input tensor"
            );
        }

        const c10::OptionalDeviceGuard guard(device_of(h));
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        TORCH_CHECK(stream == owner, "use the NPU stream that created this plan");

        const uint32_t mU = static_cast<uint32_t>(m);
        const uint32_t sU = static_cast<uint32_t>(seq);
        const uint32_t bnsdU = out_is_bnsd ? 1U : 0U;
        const uint64_t ctrl = ffts;
        Tensor scratch = work;

        auto invoke = [=]() -> int {
            uint8_t* biasPtr = hasBias ? raw(biasKeep) : nullptr;
            launch_h3_vae_qkv(
                stream, ctrl, raw(h), raw(w_kn_nz), biasPtr, raw(cos_bf), raw(sin_bf),
                raw(q_out), raw(k_out), raw(v_out), raw(scratch),
                mU, sU, epsF, hasBias, bnsdU);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("h3_vae_qkv_fused", invoke);
    }
};

} // namespace

#ifndef H3_VAE_QKV_MOD_NAME
#define H3_VAE_QKV_MOD_NAME h3_vae_qkv
#endif

PYBIND11_MODULE(H3_VAE_QKV_MOD_NAME, m)
{
    m.attr("l2_bypass") = H3_VAE_QKV_L2_BYPASS;
    pybind11::class_<VaeQkvPlan>(m, "Plan", pybind11::module_local())
        .def(pybind11::init<const at::Tensor&>())
        .def("run", &VaeQkvPlan::run,
             pybind11::arg("h"), pybind11::arg("w_kn_nz"), pybind11::arg("bias_f32"),
             pybind11::arg("cos_bf"), pybind11::arg("sin_bf"),
             pybind11::arg("q_out"), pybind11::arg("k_out"), pybind11::arg("v_out"),
             pybind11::arg("batch"), pybind11::arg("seq"),
             pybind11::arg("eps") = 1e-5, pybind11::arg("out_is_bnsd") = false);
}

#endif // H3_VAE_QKV_HOST
