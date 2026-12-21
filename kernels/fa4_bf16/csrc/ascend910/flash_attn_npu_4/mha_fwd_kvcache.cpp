/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Modified by Minghua Shen, 2026.
 */

#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "fwd_resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/epilogue/block/block_epilogue.hpp"
#include "online_softmax.hpp"
#include "rescale_o.hpp"
#include "init_outputs.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "pv_matmul.hpp"
#include "qk_matmul.hpp"
#include "combine_scale.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "fa_block.h"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"

#include "kernel_common.hpp"
#include "kernel_operator.h"
#include "tilingdata.h"
using namespace Catlass;
using namespace KernelCommon;

#ifndef H3_V49_FC1_128_APIN
#define H3_V49_FC1_128_APIN 0
#endif
#ifndef H3_V50_QKV_L1_APIN
#define H3_V50_QKV_L1_APIN 0
#endif
#ifndef R94_WARM_V
#define R94_WARM_V 0
#endif
#ifndef R95_AB
#define R95_AB 0
#endif
#ifndef R98_PVR8_4SLOT
#define R98_PVR8_4SLOT 0
#endif
#ifndef R98_LATE_SM
#define R98_LATE_SM 0
#endif
#ifndef R110_ZERO_SHIFT_EXP
#define R110_ZERO_SHIFT_EXP 0
#endif
#ifndef R111_FIXPIPE_ATOMIC_O
#define R111_FIXPIPE_ATOMIC_O 0
#endif
#ifndef R110_RUNTIME_GATE
#define R110_RUNTIME_GATE 0
#endif
#ifndef R110_BF16_ROWSUM
#define R110_BF16_ROWSUM 1
#endif
#ifndef R112_QUAD_Q
#define R112_QUAD_Q 0
#endif
#ifndef R112_PREFER_QUAD_Q
#define R112_PREFER_QUAD_Q 0
#endif
#ifndef R118_VEC_REDUCE
#define R118_VEC_REDUCE 1
#endif
#ifndef R117_INTERLEAVE
#define R117_INTERLEAVE 0
#endif
#ifndef R117_ILV_UF
#define R117_ILV_UF 1
#endif
#ifndef R117_ILV_FA16
#define R117_ILV_FA16 0
#endif
#ifndef R117_ILV_57BAR
#define R117_ILV_57BAR 0
#endif
#ifndef R117_ILV_PRELAUNCH
#define R117_ILV_PRELAUNCH 3
#endif
#ifndef R117_ILV_P0PREF
#define R117_ILV_P0PREF 0
#endif
#ifndef R117_ILV_P64MID
#define R117_ILV_P64MID 1
#endif
#ifndef R117_ILV_XHEAD
#define R117_ILV_XHEAD 1
#endif
#ifndef R117_ILV_KEEPKV
#define R117_ILV_KEEPKV 1
#endif
#ifndef R117_ILV_SEGKV
#define R117_ILV_SEGKV 1
#endif

#ifndef R116_KV_OUTER_PIN
#define R116_KV_OUTER_PIN 0
#endif
#if R116_KV_OUTER_PIN < 0 || R116_KV_OUTER_PIN > 1
#error R116_KV_OUTER_PIN_must_be_0_or_1
#endif
#if R116_KV_OUTER_PIN && (!R112_QUAD_Q || !R111_FIXPIPE_ATOMIC_O || !R110_ZERO_SHIFT_EXP || !FA4_BF16_INPLACE_SP)
#error R116_KV_OUTER_PIN_requires_R112_R111_R110_INPLACE_SP
#endif
#ifndef R116_PRELAUNCH
#define R116_PRELAUNCH 2
#endif
#if R116_PRELAUNCH < 2 || R116_PRELAUNCH > 7
#error R116_PRELAUNCH_must_be_in_2_to_7
#endif
#ifndef R116_FIN_DB
#define R116_FIN_DB 0
#endif
#ifndef V47_AO_BN
#define V47_AO_BN 11
#endif
#ifndef V47_AO_GM
#define V47_AO_GM 4
#endif
#ifndef V47_QKV_BN
#define V47_QKV_BN 14
#endif
#ifndef V47_QKV_GM
#define V47_QKV_GM 4
#endif
#ifndef V47_FC1_BN
#define V47_FC1_BN 14
#endif
#ifndef V47_FC1_GM
#define V47_FC1_GM 5
#endif
#ifndef V47_FC2_BN
#define V47_FC2_BN 11
#endif
#ifndef V47_FC2_GM
#define V47_FC2_GM 5
#endif
#if V47_AO_BN < 1 || V47_AO_BN > 21 || V47_AO_GM < 1 || V47_AO_GM > 20
#error V47_AO_BN_GM_out_of_range
#endif
#if V47_QKV_BN < 1 || V47_QKV_BN > 42 || V47_QKV_GM < 1 || V47_QKV_GM > 20
#error V47_QKV_BN_GM_out_of_range
#endif
#if V47_FC1_BN < 1 || V47_FC1_BN > 56 || V47_FC1_GM < 1 || V47_FC1_GM > 20
#error V47_FC1_BN_GM_out_of_range
#endif
#ifndef R117_QK256X64
#define R117_QK256X64 0
#endif
#ifndef R117_EXPLICIT_CEVT
#define R117_EXPLICIT_CEVT 0
#endif
#ifndef R117_STABLE_KV_PIN
#define R117_STABLE_KV_PIN 0
#endif
#ifndef R117_S_FP32
#define R117_S_FP32 0
#endif
#ifndef R117_STRIP_GROUPS
#define R117_STRIP_GROUPS 5
#endif
#ifndef R117_STABLE_FORCE_ALL
#define R117_STABLE_FORCE_ALL 1
#endif
#if R117_QK256X64 < 0 || R117_QK256X64 > 1 || R117_EXPLICIT_CEVT < 0 || R117_EXPLICIT_CEVT > 1
#error R117_QK256X64_and_EXPLICIT_CEVT_must_be_0_or_1
#endif
#ifndef R116_P6_EARLY_Q
#define R116_P6_EARLY_Q 0
#endif
#ifndef V47_FC2_BN
#define V47_FC2_BN 11
#endif
#ifndef V47_FC2_GM
#define V47_FC2_GM 5
#endif
#if R116_P6_EARLY_Q < 0 || R116_P6_EARLY_Q > 1
#error R116_P6_EARLY_Q_must_be_0_or_1
#endif
#if V47_FC2_BN < 1 || V47_FC2_BN > 21 || V47_FC2_GM < 1 || V47_FC2_GM > 20
#error V47_FC2_BN_GM_out_of_range
#endif
#if R116_FIN_DB < 0 || R116_FIN_DB > 1
#error R116_FIN_DB_must_be_0_or_1
#endif
#if R112_QUAD_Q < 0 || R112_QUAD_Q > 1
#error R112_QUAD_Q_must_be_0_or_1
#endif
#if R112_QUAD_Q && (!R111_FIXPIPE_ATOMIC_O || !R110_ZERO_SHIFT_EXP || (R102_QK_M256 != 3) || (R107_PV_M256 != 2) || (R103_TAIL_TURBO < 2) || (R69_M2_L1PIN != 0) || !R95_AB || !V30_DUAL_Q || !FA4_BF16_UNIFIED_256K_L1 || !V45_KV_WEIGHTED_AUX || (R83_UB_BANK_STAGGER != 2))
#error R112_QUAD_Q_requires_R111_R110_Q3_P2_T2_R95_noL1Pin_R83_2_V45
#endif
#if R110_RUNTIME_GATE < 0 || R110_RUNTIME_GATE > 1
#error R110_RUNTIME_GATE_must_be_0_or_1
#endif
#if R110_BF16_ROWSUM < 0 || R110_BF16_ROWSUM > 1
#error R110_BF16_ROWSUM_must_be_0_or_1
#endif
#if R110_RUNTIME_GATE && !R110_ZERO_SHIFT_EXP
#error R110_RUNTIME_GATE_requires_R110_ZERO_SHIFT_EXP
#endif
#if R111_FIXPIPE_ATOMIC_O < 0 || R111_FIXPIPE_ATOMIC_O > 1
#error R111_FIXPIPE_ATOMIC_O_must_be_0_or_1
#endif
#if R111_FIXPIPE_ATOMIC_O && (!R110_ZERO_SHIFT_EXP || (defined(V32_EARLY_PV) && V32_EARLY_PV) || !defined(R107_PV_M256) || (R107_PV_M256 != 2) || !defined(R102_QK_M256) || (R102_QK_M256 != 3) || T016_WRITE_LSE || T019_CUBE_ROWSUM || !V30_DUAL_Q || T016_KV_STACK != 1024 || FA4_BF16_VEC_V2 || !FA4_BF16_S_BF16)
#error R111_FIXPIPE_ATOMIC_O_requires_R110_Q3_P2_noEarlyPv_dualQ_stack1024
#endif
#if R110_ZERO_SHIFT_EXP < 0 || R110_ZERO_SHIFT_EXP > 1
#error R110_ZERO_SHIFT_EXP_must_be_0_or_1
#endif
#if R110_ZERO_SHIFT_EXP && (!V30_DUAL_Q || !V34_BATCH16_1DMA || V30_SP_PANEL != 128 || !FA4_BF16_STATIC || !FA4_BF16_STATE64 || !FA4_BF16_S_BF16 || FA4_BF16_VEC_V2 || !T016_STRICT_MAX || T016_RESCALE_THRESH_X10 != 0 || T016_FP16_SOFTMAX || T016_SAGE_INT8 || T019_CUBE_ROWSUM || T020_FAST_EXP || T016_KV_STACK != 1024)
#error R110_ZERO_SHIFT_EXP_requires_v44_pure_bf16_dualQ_turbo16_strict_stack1024
#endif
#ifndef R107_PV_M256
#define R107_PV_M256 0
#endif
#if R107_PV_M256 < 0 || R107_PV_M256 > 3
#error R107_PV_M256_must_be_0_1_2_or_3
#endif
#ifndef R103_TAIL_TURBO
#define R103_TAIL_TURBO 0
#endif
#if R103_TAIL_TURBO < 0 || R103_TAIL_TURBO > 2
#error R103_TAIL_TURBO_must_be_0_1_or_2
#endif
#if R103_TAIL_TURBO >= 2 && defined(R100_OTMP_ALIAS) && R100_OTMP_ALIAS
#error R103_T2_packed_P1_overlaps_alias_O0
#endif
#if R103_TAIL_TURBO >= 2 && (!V30_DUAL_Q || !V33_AIV_TURBO || V30_SP_PANEL != 128 || !FA4_BF16_UF || !V30_K256 || !V34_BATCH16_1DMA || !FA4_BF16_INPLACE_SP || !V30_DUAL_Q_EARLY_SM || !FA4_BF16_STATIC || !T016_STRICT_MAX || T016_RESCALE_THRESH_X10 != 0 || T016_KV_STACK != 1024)
#error R103_TAIL_TURBO_2_requires_v44_dualQ_aivturbo_sp128_uf_k256_1dma_inplace_earlysm_strict_stack1024
#endif
#ifndef R102_QK_M256
#define R102_QK_M256 0
#endif
#if R102_QK_M256 && (!V30_DUAL_Q || V30_SP_PANEL != 128 || !FA4_BF16_UF || !V30_K256 || !V34_BATCH16_1DMA || T016_KV_STACK != 1024)
#error R102_QK_M256_requires_v44_dualQ_sp128_uf_k256_1dma_stack1024
#endif
#if R98_PVR8_4SLOT && R78_PV_SHARED_L0B != 8
#error R98_PVR8_4SLOT_requires_R78_PV_SHARED_L0B_8
#endif
#if R94_WARM_V || R95_AB || R98_PVR8_4SLOT
#if R78_PV_SHARED_L0B != 8 || R78_PV_UF_EXPLICIT_SYNC || !V30_DUAL_Q_EARLY_SM || V32_EARLY_PV || !V45_KV_WEIGHTED_AUX || !V47_OPT_BNGM || !V35_NBAND_OUTER || !V35_MODE1_BN || !R61_CONST_QK || !FA4_BF16_INPLACE_SP || !FA4_BF16_UNIFIED_256K_L1 || V30_SP_PANEL != 128 || T016_KV_STACK != 1024 || !FA4_BF16_SM_PIPE || FA4_BF16_VEC_V2 || !V30_DUAL_Q || !V30_K256 || !V30_SINGLE_LS || R83_UB_BANK_STAGGER != 2
#error R94_R95_R98_require_v44_production_flags_with_R78_8
#endif
#endif
#ifndef T019_XRAY_STAGE
#define T019_XRAY_STAGE 0
#endif
#ifndef T026_DIAG_FIRST
#define T026_DIAG_FIRST 1
#endif
#ifndef T026_ALL_DM_ONE
#define T026_ALL_DM_ONE 1
#endif
#ifndef T026_L2_BYPASS
#define T026_L2_BYPASS 1
#endif
#ifndef FA4_BF16_STATIC
#define FA4_BF16_STATIC 0
#endif
#ifndef V35_NBAND_OUTER
#define V35_NBAND_OUTER 0
#endif
#ifndef V35_AUX_MODE2_UF_ONLY
#define V35_AUX_MODE2_UF_ONLY 0
#endif
#ifndef V35_MODE1_BN
#define V35_MODE1_BN 0
#endif
#ifndef FA4_BF16_KSTEP
#define FA4_BF16_KSTEP 128
#endif
#ifndef FA4_BF16_DIAG
#define FA4_BF16_DIAG 0
#endif
#ifndef FA4_BF16_CREDIT
#define FA4_BF16_CREDIT 1
#endif
#ifndef FA4_BF16_UF
#define FA4_BF16_UF 0
#endif
#ifndef FA4_BF16_SM_PIPE
#define FA4_BF16_SM_PIPE 0
#endif
#ifndef FA4_BF16_P128_64
#define FA4_BF16_P128_64 0
#endif
#ifndef FA4_BF16_VPREF
#define FA4_BF16_VPREF 0
#endif
#ifndef FA4_BF16_VEC_V2
#define FA4_BF16_VEC_V2 0
#endif
#ifndef V45_KV_WEIGHTED_AUX
#define V45_KV_WEIGHTED_AUX 0
#endif
#ifndef V46_AUX_STAGGER4
#define V46_AUX_STAGGER4 0
#endif
#ifndef V46_AUX_MODE2_XTILE
#define V46_AUX_MODE2_XTILE 0
#endif
#ifndef V46_AUX_LEAN_L0_EV
#define V46_AUX_LEAN_L0_EV 0
#endif
#ifndef V47_OPT_BNGM
#define V47_OPT_BNGM 0
#endif
#ifndef R69_M2_L1PIN
#define R69_M2_L1PIN 0
#endif
#ifndef R74_M2_PIN_GM
#define R74_M2_PIN_GM 0
#endif
#ifndef R74_M2_SKEW_N
#define R74_M2_SKEW_N 0
#endif
#if (R74_M2_PIN_GM != 0) && (R74_M2_PIN_GM != 10) && (R74_M2_PIN_GM != 20)
#error R74_M2_PIN_GM_must_be_0_10_or_20
#endif
#if (R74_M2_PIN_GM || R74_M2_SKEW_N) && (!V35_NBAND_OUTER || !V47_OPT_BNGM || !V46_AUX_MODE2_XTILE)
#error R74_requires_NBAND_V47_XTILE
#endif
#if R74_M2_SKEW_N && (R74_M2_PIN_GM != 20)
#error R74_M2_SKEW_N_requires_R74_M2_PIN_GM_20
#endif

#ifndef R72_MODE2_MIX_POST
#define R72_MODE2_MIX_POST 0
#endif
#if R72_MODE2_MIX_POST
#if !defined(FA4_BF16_STATIC) || !FA4_BF16_STATIC || !defined(FA4_BF16_AUX_GEMM) || !FA4_BF16_AUX_GEMM || \
    !defined(V30_DUAL_Q) || !V30_DUAL_Q || !defined(V46_AUX_MODE2_XTILE) || !V46_AUX_MODE2_XTILE || \
    (defined(T019_XRAY_STAGE) && T019_XRAY_STAGE != 0)
#error R72_MODE2_MIX_POST requires FA4_BF16_STATIC=1 FA4_BF16_AUX_GEMM=1 V30_DUAL_Q=1 V46_AUX_MODE2_XTILE=1 T019_XRAY_STAGE=0
#endif
#endif
namespace SplitFuse {
namespace detail {
template <typename GT, typename = void>
struct HasSetL2CacheHint : std::false_type {};

template <typename GT>
struct HasSetL2CacheHint<
    GT, std::void_t<decltype(std::declval<GT&>().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE))>>
    : std::true_type {};

template <typename GT>
__aicore__ inline void h3_try_disable_l2_cache(GT& gt)
{
#if T026_L2_BYPASS
    if constexpr (HasSetL2CacheHint<GT>::value) {
        gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#else
    (void)gt;
#endif
}
} // namespace detail

template <class BlockMmadQK, class BlockMmadPV, class EpilogueOnlineSoftmax, class EpilogueRescaleO,
          bool PAGED_CACHE_FLAG, FaiKenel::MaskType MASK_TYPE = FaiKenel::MaskType::NO_MASK,
          FaiKenel::inputLayout INPUT_LAYOUT = FaiKenel::inputLayout::BSND, class CombineScale = void>
class FAInferKernel {
  public:
    using ArchTag = typename BlockMmadQK::ArchTag;
    using L1TileShape = typename BlockMmadQK::L1TileShape;
    using ElementQ = typename BlockMmadQK::ElementA;
    using LayoutQ = typename BlockMmadQK::LayoutA;
    using ElementK = typename BlockMmadQK::ElementB;
    using LayoutK = typename BlockMmadQK::LayoutB;
    using ElementS = typename BlockMmadQK::ElementC;
    using LayoutS = typename BlockMmadQK::LayoutC;

    using ElementP = typename BlockMmadPV::ElementA;
    using LayoutP = typename BlockMmadPV::LayoutA;
    using ElementV = typename BlockMmadPV::ElementB;
    using LayoutV = typename BlockMmadPV::LayoutB;

    using ElementMask = typename EpilogueOnlineSoftmax::ElementMask;
    using LayoutMask = typename EpilogueOnlineSoftmax::LayoutMask;

    using ElementO = typename EpilogueRescaleO::ElementOutput;
    using LayoutO = typename EpilogueRescaleO::LayoutOutput;

    using ElementOTmp = typename EpilogueRescaleO::ElementInput;
    using LayoutOTmp = typename EpilogueRescaleO::LayoutInput;

    using ElementLse = typename EpilogueRescaleO::ElementLse;
    using LayoutLse = typename EpilogueRescaleO::LayoutLse;

    using ElementUpdate = typename EpilogueRescaleO::ElementUpdate;
    using LayoutUpdate = typename EpilogueRescaleO::LayoutUpdate;

    static constexpr Epilogue::LseModeT LSE_MODE = EpilogueRescaleO::LSE_MODE;

    // SWA empty-window tiles: init output (0) and lse (inf) without running attention.
    using InitOutDispatchPolicy = Epilogue::EpilogueAtlasA2InitOutWhenZero<LSE_MODE>;
    using OTypeInit = Gemm::GemmType<ElementO, LayoutO>;
    using LseTypeInit = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueInitOut = Epilogue::Block::BlockEpilogue<InitOutDispatchPolicy, OTypeInit, LseTypeInit>;

    static constexpr uint32_t STACK_SLOTS = PRE_LAUNCH + 1;

    struct StackDescriptor {
        uint64_t gmOffsetV;
        uint64_t gmOffsetVSrc;
        uint64_t pvCacheOffset;
        bool isAppendBlock;
        bool doCopyback;
        uint64_t gmOffsetO;
        uint64_t gmOffsetLse;
        uint64_t gmOffsetLseFD;
        uint64_t gmOffsetOFD;
        bool isSplitKV;
        uint64_t blockBOffset;
        uint32_t rowNum;
        uint32_t stackSeqTile;
        uint32_t qSeqlen;
        uint32_t qSBlockSize;
        uint32_t qNBlockSize;
        uint32_t kvSIdx;
        uint32_t kvSLoopNumTotal;
        uint32_t noSkipKvS;
        uint32_t slot;
        uint32_t taskStateSlot;
        bool firstStack;
        bool lastStack;
        int32_t invalidSuffixStartRow;
        int32_t invalidPrefixEndRow;
        int32_t qSBlockIdx;
        int32_t curQNBlockTile;
        bool applySink;
        uint32_t qNStartIdx;
        bool allDmOne;
    };

    struct GlobalTensorBundle {
        AscendC::GlobalTensor<ElementQ>& gQ;
        AscendC::GlobalTensor<ElementK>& gK;
        AscendC::GlobalTensor<ElementV>& gV;
        AscendC::GlobalTensor<ElementMask>& gMask;
        AscendC::GlobalTensor<int32_t>& gBlockTable;
        AscendC::GlobalTensor<int32_t>& gActualQseqlen;
        AscendC::GlobalTensor<int32_t>& gActualKvseqlen;
        AscendC::GlobalTensor<ElementO>& gO;
        AscendC::GlobalTensor<ElementLse>& gLse;
        AscendC::GlobalTensor<ElementLse>& gLseFD;
        AscendC::GlobalTensor<ElementLse>& gOFD;
        AscendC::GlobalTensor<ElementS>& gS;
        AscendC::GlobalTensor<ElementP>& gP;
        AscendC::GlobalTensor<ElementOTmp>& gOTmp;
        AscendC::GlobalTensor<ElementUpdate>& gOUpdate;
        AscendC::GlobalTensor<int32_t>& gSeqUsedQ;
        AscendC::GlobalTensor<int32_t>& gSeqUsedKv;
        // FA4 has no append-KV API. Alias these to K/V so the shared scheduler
        // stays source-compatible while kvNewSeqlen remains zero.
        AscendC::GlobalTensor<ElementK>& gKNew;
        AscendC::GlobalTensor<ElementV>& gVNew;
        AscendC::GlobalTensor<ElementQ>& gQv;
        AscendC::GlobalTensor<float>& gQScale;
        AscendC::GlobalTensor<float>& gKScale;
        AscendC::GlobalTensor<ElementOTmp>& gRowSum;
    };

    bool hasSeqUsedQ = false;
    bool hasSeqUsedKv = false;
    bool hasSink = false;
    AscendC::GlobalTensor<bfloat16_t> gSink;
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
    using AuxAType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using AuxBType = Gemm::GemmType<bfloat16_t, layout::zN>;
    using AuxCType = Gemm::GemmType<bfloat16_t, layout::RowMajor>;
    using AuxTileCopy = Gemm::Tile::TileCopy<ArchTag, AuxAType, AuxBType, AuxCType, void>;
    using AuxTileMmad = Gemm::Tile::TileMmad<ArchTag, AuxAType, AuxBType, void>;
    AscendC::LocalTensor<bfloat16_t> auxL1A_[2];
#if R69_M2_L1PIN
    AscendC::LocalTensor<bfloat16_t> auxPinL1A_[2];
#endif
    AscendC::LocalTensor<bfloat16_t> auxL1B_[2];
#if H3_V50_QKV_L1_APIN
    AscendC::LocalTensor<bfloat16_t> auxQkvPinA_[2];
#endif
#if H3_V49_FC1_128_APIN
    AscendC::LocalTensor<bfloat16_t> auxFc1PinA_[2];
#endif
    AscendC::LocalTensor<bfloat16_t> auxL0A_[2];
    AscendC::LocalTensor<bfloat16_t> auxL0B_[2];
    AscendC::LocalTensor<float> auxL0C_;
    AscendC::LocalTensor<float> auxL1Bias_;
    AscendC::LocalTensor<float> auxL0Bias_;
    AscendC::GlobalTensor<float> gAuxBiasF32_;
    AscendC::GlobalTensor<bfloat16_t> gAuxA_;
    AscendC::GlobalTensor<bfloat16_t> gAuxA1_;
    AscendC::GlobalTensor<bfloat16_t> gAuxB_;
    AscendC::GlobalTensor<bfloat16_t> gAuxB1_;
    AscendC::GlobalTensor<bfloat16_t> gAuxC_;
    typename AuxTileCopy::CopyGmToL1A auxCopyGmToL1A_;
    typename AuxTileCopy::CopyGmToL1B auxCopyGmToL1B_;
    typename AuxTileCopy::CopyL1ToL0A auxCopyL1ToL0A_;
    typename AuxTileCopy::CopyL1ToL0B auxCopyL1ToL0B_;
    typename AuxTileCopy::CopyL0CToGm auxCopyL0CToGm_;
    AuxTileMmad auxTileMmad_;
#endif
    uint32_t auxM_ = 0U;
    uint32_t auxK_ = 0U;
    uint32_t auxN_ = 0U;
    uint32_t auxMode_ = 0U;
    uint32_t auxSplit_ = 0U;
    uint32_t qPairBegin_ = 0U;
    uint32_t qPairEnd_ = 0U;
#if R72_MODE2_MIX_POST
    static constexpr uint32_t R72_AUX_MODE_POST = 3U;
    static constexpr uint32_t R72_POST_MAGIC = 0x52373200U;
    uint32_t auxPostKind_ = 0U;
    uint32_t auxPostRowBase_ = 0U;
    uint32_t auxPostRowEnd_ = 0U;
    uint32_t auxPostUsed_ = 0U;
    uint32_t auxPostPadded_ = 0U;
    uint32_t auxPostRopeStride_ = 0U;
    float auxPostEps_ = 0.0f;
    float auxPostQScale_ = 1.0f;
    uint32_t auxPostFlags_ = 0U;
    AscendC::GlobalTensor<bfloat16_t> gAuxRing_;
    AscendC::GlobalTensor<bfloat16_t> gAuxPostOut_;
    AscendC::GlobalTensor<bfloat16_t> gAuxPost0_;
    AscendC::GlobalTensor<bfloat16_t> gAuxPost1_;
    AscendC::GlobalTensor<bfloat16_t> gAuxPost2_;
#endif
#endif

    // *Used* lengths from seqused; cu uses the forward's leading-zero format.
    __aicore__ inline uint32_t QSeqLenOf(uint32_t bIdx, AscendC::GlobalTensor<int32_t>& gCuSeq,
                                         AscendC::GlobalTensor<int32_t>& gSeqUsed) const
    {
        if (hasSeqUsedQ)
            return static_cast<uint32_t>(gSeqUsed.GetValue(bIdx));
        return static_cast<uint32_t>(gCuSeq.GetValue(bIdx + 1) - gCuSeq.GetValue(bIdx));
    }

    __aicore__ inline uint32_t KvSeqLenOf(uint32_t bIdx, AscendC::GlobalTensor<int32_t>& gCuSeq,
                                          AscendC::GlobalTensor<int32_t>& gSeqUsed) const
    {
        if (hasSeqUsedKv)
            return static_cast<uint32_t>(gSeqUsed.GetValue(bIdx));
        return static_cast<uint32_t>(gCuSeq.GetValue(bIdx + 1) - gCuSeq.GetValue(bIdx));
    }

    __aicore__ inline FAInferKernel() {}

    __aicore__ inline void operator()(FAIKernelParams const& params)
    {
        __gm__ FAInferStaticTilingData* fATilingData = reinterpret_cast<__gm__ FAInferStaticTilingData*>(params.tiling);
#if R118_CERT_ENABLE
        certDevice_ = params.certDevice;
        certPass_ = params.certPass;
        certProducers_ = params.certProducers;
#endif
        __gm__ FAInferRuntimeData* fARuntimeData = reinterpret_cast<__gm__ FAInferRuntimeData*>(params.runtime);
        mm1OutSize = fATilingData->mm1OutSize;
        smOnlineOutSize = fATilingData->smOnlineOutSize;
        mm2OutSize = fATilingData->mm2OutSize;
        batch = fATilingData->batch;
        qHeads = fATilingData->numHeads;
        kvHeads = fATilingData->kvHeads;
        embed = fATilingData->embeddingSize;
        embedV = fATilingData->embeddingSizeV;
        mlaAbsorbed = params.qv != nullptr;
        embedQK = mlaAbsorbed ? (embed + embedV) : embed;
        pagedBlockSize = fARuntimeData->blockSize;
        // Metadata may infer capacity from the used KV length. The page
        // table can reserve more pages or be a view with a larger stride.
        blockTableStride = params.blockTableStride;
        maxNumBlocksPerBatch = static_cast<uint32_t>(blockTableStride);
        firstBatchTaskNum = fATilingData->firstBatchTaskNum;
        totalTaskNum = fATilingData->totalTaskNum;
        blockSize = fARuntimeData->blockSize;
        maskType = fARuntimeData->maskType;
        windowSizeLeft = fARuntimeData->windowSizeLeft;
        windowSizeRight = fARuntimeData->windowSizeRight;
        scaleValue = fARuntimeData->scaleValue;
        softcapValue = fARuntimeData->softcapValue;
        maxQSeqlen = fATilingData->maxQSeqlen;
        const uint32_t maxKvSeqlen = fATilingData->maxKvSeqlen;
        // BNSD only: allocated per-head KV plane length (k.size(2)); 0 otherwise.
        kvSeqlenAllocated = static_cast<uint32_t>(params.kvSeqlenAllocated);
        flashDecodeFlag = fATilingData->flashDecodeFlag;
        // Reusable scheduler metadata may still raise flashDecodeFlag for a
        // SWA shape (q<=16, long KV). Split-KV combine of the fully-masked
        // prefix tiles is wrong, so local/SWA never runs FD.
        if (maskType == static_cast<uint32_t>(FaiKenel::MaskType::MASK_BAND)) {
            flashDecodeFlag = 0U;
        }

#if T016_STATIC_HD
        // The private host binding has validated all three tensors and owns the lengths.
        batch = 1U;
#if T016_SAGE_INT8 > 0
        qHeads = kvHeads = 28U;
#endif
        embed = embedV = embedQK = 128U;
        pagedBlockSize = blockSize = 128U;
        maskType = flashDecodeFlag = 0U;
        mlaAbsorbed = false;
#endif
        // FD workspace sizing: reserve head of workspace for gLseFD/gOFD.
        uint64_t Lsesize = 0;
        uint64_t Losize = 0;
        if (flashDecodeFlag != 0U) {
            Lsesize = fATilingData->splitLseTotalSize;
            Losize = fATilingData->splitOTotalSize;
        }

        AscendC::GlobalTensor<ElementQ> gQ;
        gQ.SetGlobalBuffer((__gm__ ElementQ*)params.q);
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
        r116GQRaw_.SetGlobalBuffer((__gm__ ElementQ*)params.q);
        r116WsBase_ = params.workSpace + Lsesize + Losize;
#endif
        detail::h3_try_disable_l2_cache(gQ);
        AscendC::GlobalTensor<ElementQ> gQv;
        gQv.SetGlobalBuffer((__gm__ ElementQ*)params.qv);
        AscendC::GlobalTensor<ElementK> gK;
        gK.SetGlobalBuffer((__gm__ ElementK*)params.k);
        AscendC::GlobalTensor<ElementV> gV;
        gV.SetGlobalBuffer((__gm__ ElementV*)params.v);
        AscendC::GlobalTensor<ElementMask> gMask;
        gMask.SetGlobalBuffer((__gm__ ElementMask*)params.mask);
        AscendC::GlobalTensor<int32_t> gBlockTable;
        gBlockTable.SetGlobalBuffer((__gm__ int32_t*)(params.blockTables));
        AscendC::GlobalTensor<int32_t> gActualQseqlen;
        gActualQseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualQseqlen);
        AscendC::GlobalTensor<int32_t> gActualKvseqlen;
        gActualKvseqlen.SetGlobalBuffer((__gm__ int32_t*)params.actualKvseqlen);
        AscendC::GlobalTensor<int32_t> gSeqUsedQ;
        gSeqUsedQ.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedQ);
        AscendC::GlobalTensor<int32_t> gSeqUsedKv;
        gSeqUsedKv.SetGlobalBuffer((__gm__ int32_t*)params.seqUsedKv);
        hasSeqUsedQ = params.seqUsedQ != nullptr;
        hasSeqUsedKv = params.seqUsedKv != nullptr;
        hasSink = (params.sink != nullptr) && (params.vMean == nullptr);
        if (hasSink) {
            gSink.SetGlobalBuffer((__gm__ bfloat16_t*)params.sink);
        }
        AscendC::GlobalTensor<ElementO> gO;
        gO.SetGlobalBuffer((__gm__ ElementO*)params.o);
        detail::h3_try_disable_l2_cache(gO);
        AscendC::GlobalTensor<ElementLse> gLse;
        gLse.SetGlobalBuffer((__gm__ ElementLse*)params.lse);

        AscendC::GlobalTensor<ElementLse> gLseFD;
        AscendC::GlobalTensor<ElementLse> gOFD;
        if (flashDecodeFlag != 0U) {
            gLseFD.SetGlobalBuffer((__gm__ ElementLse*)(params.workSpace));
            gOFD.SetGlobalBuffer((__gm__ ElementLse*)(params.workSpace + Lsesize));
        }

        AscendC::GlobalTensor<ElementS> gS;
        gS.SetGlobalBuffer((__gm__ ElementS*)(params.workSpace + Lsesize + Losize));
        AscendC::GlobalTensor<ElementP> gP;
#if defined(FA4_BF16_INPLACE_SP) && FA4_BF16_INPLACE_SP && FA4_BF16_S_BF16 && T016_SAGE_INT8 == 0 && T016_FP16_SOFTMAX == 0
        gP.SetGlobalBuffer((__gm__ ElementP*)(params.workSpace + Lsesize + Losize));
#else
        gP.SetGlobalBuffer((__gm__ ElementP*)(params.workSpace + Lsesize + Losize + mm1OutSize));
#endif
        AscendC::GlobalTensor<ElementOTmp> gOTmp;
        gOTmp.SetGlobalBuffer(
            (__gm__ ElementOTmp*)(params.workSpace + Lsesize + Losize + mm1OutSize + smOnlineOutSize));
        AscendC::GlobalTensor<ElementUpdate> gOUpdate;
        gOUpdate.SetGlobalBuffer(
            (__gm__ ElementUpdate*)(params.workSpace + Lsesize + Losize + mm1OutSize + smOnlineOutSize + mm2OutSize));

        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        const uint64_t rowSumByteOff =
            Lsesize + Losize + mm1OutSize + smOnlineOutSize + mm2OutSize + fATilingData->UpdateSize;
        AscendC::GlobalTensor<ElementOTmp> gRowSum;
        gRowSum.SetGlobalBuffer((__gm__ ElementOTmp*)(params.workSpace + rowSumByteOff));
        const uint64_t onesByteOff = rowSumByteOff + static_cast<uint64_t>(coreNum) * (128ULL * 32ULL * 4ULL) * STACK_SLOTS;
        AscendC::GlobalTensor<ElementV> gOnes;
        gOnes.SetGlobalBuffer((__gm__ ElementV*)(params.workSpace + onesByteOff));

        AscendC::GlobalTensor<float> gQScale;
        gQScale.SetGlobalBuffer((__gm__ float*)params.qScale);
        AscendC::GlobalTensor<float> gKScale;
        gKScale.SetGlobalBuffer((__gm__ float*)params.kScale);
        AscendC::GlobalTensor<float> gVScale;
        gVScale.SetGlobalBuffer((__gm__ float*)params.vScale);
        AscendC::GlobalTensor<float> gVMean;
        gVMean.SetGlobalBuffer((__gm__ float*)params.vMean);

        GlobalTensorBundle globalTensors{
            gQ,   gK, gV, gMask, gBlockTable, gActualQseqlen, gActualKvseqlen, gO, gLse, gLseFD,
            gOFD, gS, gP, gOTmp, gOUpdate,    gSeqUsedQ,      gSeqUsedKv,      gK, gV,   gQv,
            gQScale, gKScale, gRowSum};
#ifdef __DAV_C220_CUBE__
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);

        // D>256: Q resident + K/P shared 2-stage (256-wide slices) + V 2-stage
        // (128-wide slices) = 384 KB of the 512 KB L1 budget.
        const bool headDimSplit = embedQK > NUM_256;
        // 256-wide slice (dSliceNum 4 -> 2). kPVDyn follows kDyn because the
        // K/P region is shared, and vSegLen follows the PV K chunk.
        uint32_t kDynNum = NUM_256;
        uint32_t nDynNum = NUM_128;
        uint32_t qL1DynNum = RoundUp(embedQK, FaiKenel::BLOCK_SIZE);
        uint32_t kPVDynNum = NUM_256;
        uint32_t vL1Stages = DOUBLE_BUFFER;
        uint32_t vSegLen = NUM_256;
        uint32_t vSliceWidth = NUM_128;
        if (!headDimSplit) {
            if constexpr (std::is_same_v<ElementQ, int8_t> && std::is_same_v<ElementV, int8_t>) {
                // Compact INT8 L1 layout for D<=128:
                //   Q: [0, 16 KB), K/P shared ping-pong: [16 KB, 80 KB) (2 x 32 KB),
                //   V resident: [80 KB, 80 KB + KV_STACK*128 B) (<= 336 KB at KV_STACK=2048).
                kDynNum = RoundUp(embed, NUM_128);
                qL1DynNum = kDynNum;
                nDynNum = L1_MAX_N_NUM;
                kPVDynNum = NUM_256;
#if T016_KV_STACK > 2048
                vL1Stages = 2U;
                vSegLen = NUM_256;
#else
                vL1Stages = 1U;
                vSegLen = MAX_KV_STACK_LEN;
#endif
                vSliceWidth = embedV;
            } else {
                // Preserve the production <=256 layout byte for byte.
                kDynNum = RoundUp(embed, NUM_128);
                kDynNum = kDynNum < NUM_256 ? NUM_256 : kDynNum;
                uint32_t maxQKPL1Size = L1_MAX_SIZE - embedV * MAX_KV_STACK_LEN * sizeof(ElementV);
                uint32_t maxQL1Size = Q_TILE_CEIL * kDynNum * sizeof(ElementQ);
                uint32_t maxNDynNum =
                    ((maxQKPL1Size - maxQL1Size) / kDynNum / sizeof(ElementV) / DOUBLE_BUFFER) / NUM_32 * NUM_32;
                nDynNum = maxNDynNum < L1_MAX_N_NUM ? maxNDynNum : L1_MAX_N_NUM;
                nDynNum = L1_MAX_N_NUM % nDynNum != 0 ? RoundDown((nDynNum - 1), NUM_32) : nDynNum;
                qL1DynNum = kDynNum;
                kPVDynNum = std::is_same_v<ElementP, int8_t> ? NUM_256 : (nDynNum * kDynNum / BlockMmadPV::L1TileShape::M);
#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC
                vL1Stages = 2U;
                vSegLen = 512U;
#else
                vL1Stages = 1U;
                vSegLen = MAX_KV_STACK_LEN;
#endif
                vSliceWidth = embedV;
            }
        }

        uint32_t L1_QK_SIZE = BlockMmadQK::L1TileShape::M * qL1DynNum * sizeof(ElementQ);
        blockMmadQK.SetPingPongState(&pingPongState);
        blockMmadPV.SetPingPongState(&pingPongState);
        // MLA absorbed: QK K source is the latent cache (v), so QK pages
        // use the value page stride; rope tail stride set in SetMlaRopeK.
        keyPageStride = fARuntimeData->keyPageStride;
        blockMmadQK.SetPageStride(mlaAbsorbed ? fARuntimeData->valuePageStride : fARuntimeData->keyPageStride);
        blockMmadPV.SetPageStride(fARuntimeData->valuePageStride);
        blockMmadQK.init(resource, nDynNum, kDynNum, MAX_KV_STACK_LEN, 0, qL1DynNum);
        blockMmadPV.init(resource, nDynNum, kPVDynNum, MAX_KV_STACK_LEN, L1_QK_SIZE, vL1Stages, vSegLen, vSliceWidth);
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
        if constexpr (std::is_same_v<ElementQ, bfloat16_t>) {
            // 1-to-1 L1 bank match with FA4 (Q @ [0..64K) NEVER TOUCHED!):
            //   auxL1A[0..1] @ [64K,128K)/[128K,192K) == FA4 K/P[0..1] (EVENT_ID0,1)
            //   auxL1B[0..1] @ [192K,320K)/[320K,448K) == FA4 V[0..1]  (EVENT_ID4,5)
            //   auxL0A[0..1] @ [0,32K)/[32K,64K) == FA4 l0A[0..1] (M_MTE1 0,1)
            //   auxL0B[0..1] @ [0,32K)/[32K,64K) == FA4 l0B[0..1] (M_MTE1 2,3)
#if defined(FA4_BF16_UNIFIED_256K_L1) && FA4_BF16_UNIFIED_256K_L1
            // Unified 256K-bank-separated L1: Stage0=[64K,256K) Lower, Stage1=[256K,448K) Upper, Q@[0,64K) untouched!
            auxL1A_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(65536U);
            auxL1B_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(131072U);
            auxL1A_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(262144U);
            auxL1B_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(327680U);
#else
            auxL1A_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(65536U);
            auxL1A_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(131072U);
            auxL1B_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(196608U);
            auxL1B_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(327680U);
#endif
#if R69_M2_L1PIN
            static_assert(ArchTag::L1_SIZE >= 524288U, "R69 pinned A requires 512 KiB L1");
            auxPinL1A_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(0U);
            auxPinL1A_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(458752U);
#endif
#if H3_V49_FC1_128_APIN
            static_assert(ArchTag::L1_SIZE >= 524288U, "FC1_128_APIN requires 512 KiB L1");
            auxFc1PinA_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(0U);
            auxFc1PinA_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(458752U);
#endif
#if H3_V50_QKV_L1_APIN
            static_assert(ArchTag::L1_SIZE >= 524288U, "QKV_L1_APIN requires 512 KiB L1");
            auxQkvPinA_[0] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(0U);
            auxQkvPinA_[1] = resource.l1Buf.template GetBufferByByte<bfloat16_t>(458752U);
#endif
            auxL0A_[0] = resource.l0ABuf.template GetBufferByByte<bfloat16_t>(0U);
            auxL0A_[1] = resource.l0ABuf.template GetBufferByByte<bfloat16_t>(32768U);
            auxL0B_[0] = resource.l0BBuf.template GetBufferByByte<bfloat16_t>(0U);
            auxL0B_[1] = resource.l0BBuf.template GetBufferByByte<bfloat16_t>(32768U);
            auxL0C_ = resource.l0CBuf.template GetBufferByByte<float>(0U);
            auxL1Bias_ = resource.l1Buf.template GetBufferByByte<float>(458752U);
            auxL0Bias_ = resource.btBuf.template GetBufferByByte<float>(0U);
            if (params.vMean != nullptr && params.qScale != nullptr && params.kScale != nullptr && params.vScale != nullptr) {
                AscendC::GlobalTensor<uint32_t> gAuxDesc;
                gAuxDesc.SetGlobalBuffer((__gm__ uint32_t*)params.vMean);
                auxM_ = gAuxDesc.GetValue(0);
                auxK_ = gAuxDesc.GetValue(1);
                auxN_ = gAuxDesc.GetValue(2);
                auxMode_ = gAuxDesc.GetValue(3);
                auxSplit_ = gAuxDesc.GetValue(4);
                qPairBegin_ = gAuxDesc.GetValue(5);
                qPairEnd_ = gAuxDesc.GetValue(6);
                gAuxA_.SetGlobalBuffer((__gm__ bfloat16_t*)params.qScale);
#if R72_MODE2_MIX_POST && V46_AUX_MODE2_XTILE
                if (auxSplit_ == 5U && params.auxPostPtr0 != nullptr) {
                    gAuxA1_.SetGlobalBuffer((__gm__ bfloat16_t*)params.auxPostPtr0);
                }
#endif
                gAuxB_.SetGlobalBuffer((__gm__ bfloat16_t*)params.kScale);
                if (auxSplit_ != 0U && params.sink != nullptr) {
                    gAuxB1_.SetGlobalBuffer((__gm__ bfloat16_t*)params.sink);
                }
                gAuxC_.SetGlobalBuffer((__gm__ bfloat16_t*)params.vScale);
#if R72_MODE2_MIX_POST
                if (auxMode_ == R72_AUX_MODE_POST && qPairEnd_ == R72_POST_MAGIC) {
                    LoadR72PostDesc(gAuxDesc, gVMean, params, Lsesize + Losize);
                }
#endif
            }
        }
#endif
        if constexpr (std::is_same_v<ElementK, ElementV> &&
                      (std::is_same_v<ElementQ, int8_t> || std::is_same_v<ElementQ, bfloat16_t>)) {
            blockMmadQK.SetL1VPrefetchBuf(blockMmadPV.GetL1VBase());
        }
        if constexpr (std::is_same_v<ElementP, int8_t> && T019_CUBE_ROWSUM) {
            blockMmadPV.LoadOnesToL1(gOnes);
        }
#endif
#ifdef __DAV_C220_VEC__
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);

        // The v4 running-max freeze costs accuracy once a Q block spans
        // several KV stacks; single-stack shapes keep the cheaper path.
        const bool exactMaxNeeded =
            std::is_same_v<ElementP, int8_t> || ((embed > NUM_256) && (maxKvSeqlen > MAX_KV_STACK_LEN));
        const float rescaleThreshold =
#if (defined(FA4_BF16_STATIC) && FA4_BF16_STATIC) || (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            0.0f;
#else
            (T016_STRICT_MAX || exactMaxNeeded) ? 0.0f : (static_cast<float>(T016_RESCALE_THRESH_X10) * 0.1f);
#endif
        epilogueOnlineSoftmax.init(resource, scaleValue, softcapValue, rescaleThreshold);
        epilogueRescaleO.init(resource);
        if constexpr (std::is_same_v<ElementOTmp, int32_t>) {
            epilogueRescaleO.SetVScaleMean(gVScale, gVMean, params.vMean != nullptr);
        }

        coreIdx = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
        if constexpr (std::is_same_v<ElementQ, bfloat16_t>) {
            if (params.vMean != nullptr) {
                AscendC::GlobalTensor<uint32_t> gAuxDesc;
                gAuxDesc.SetGlobalBuffer((__gm__ uint32_t*)params.vMean);
                auxMode_ = gAuxDesc.GetValue(3);
                qPairBegin_ = gAuxDesc.GetValue(5);
                qPairEnd_ = gAuxDesc.GetValue(6);
#if R72_MODE2_MIX_POST
                if (auxMode_ == R72_AUX_MODE_POST) {
                    if (params.qScale != nullptr && params.kScale != nullptr && params.vScale != nullptr) {
                        if (qPairEnd_ == R72_POST_MAGIC) {
                            auxM_ = gAuxDesc.GetValue(0);
                            auxK_ = gAuxDesc.GetValue(1);
                            auxN_ = gAuxDesc.GetValue(2);
                            auxSplit_ = gAuxDesc.GetValue(4);
                            LoadR72PostDesc(gAuxDesc, gVMean, params, Lsesize + Losize);
                        }
                    } else {
                        // Mirror Cube M:527 predicate symmetrically so Cube & Vec never diverge
                        auxMode_ = 0U;
                    }
                }
#endif
            }
        }
#endif
#endif
        uint32_t softmaxPingPongFlag = 0;
        // Addressing is derived from the (compile-time) input layout.
        //   BSND / TND: Q/K are (..., S, H*D) row-major; the sequence step is
        //     H*D (= strideQ/strideK/strideV) and the head step is D.
        //   BNSD: Q/K are (B, H, S, D) with one contiguous plane per head; the
        //     sequence step is D and the head step is the per-head plane size
        //     (maxQSeqlen * D for Q, kvSeqlenAllocated * D for K/V).
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            strideQ = static_cast<uint64_t>(embed);
            qHeadStride = static_cast<uint64_t>(kvSeqlenAllocated) * embed;
            strideQv = static_cast<uint64_t>(embedV);
            qvHeadStride = static_cast<uint64_t>(kvSeqlenAllocated) * embedV;
            strideK = PAGED_CACHE_FLAG ? fARuntimeData->keyTokenStride : static_cast<uint64_t>(embed);
            strideV = PAGED_CACHE_FLAG ? fARuntimeData->valueTokenStride : static_cast<uint64_t>(embedV);
            kvHeadStrideK =
                PAGED_CACHE_FLAG ? fARuntimeData->keyHeadStride : static_cast<uint64_t>(kvSeqlenAllocated) * embed;
            kvHeadStrideV =
                PAGED_CACHE_FLAG ? fARuntimeData->valueHeadStride : static_cast<uint64_t>(kvSeqlenAllocated) * embedV;
        } else {
            strideQ = static_cast<uint64_t>(qHeads * embed);
            qHeadStride = static_cast<uint64_t>(embed);
            strideQv = static_cast<uint64_t>(qHeads * embedV);
            qvHeadStride = static_cast<uint64_t>(embedV);
            strideK = PAGED_CACHE_FLAG ? fARuntimeData->keyTokenStride : static_cast<uint64_t>(kvHeads * embed);
            strideV = PAGED_CACHE_FLAG ? fARuntimeData->valueTokenStride : static_cast<uint64_t>(kvHeads * embedV);
            kvHeadStrideK = PAGED_CACHE_FLAG ? fARuntimeData->keyHeadStride : static_cast<uint64_t>(embed);
            kvHeadStrideV = PAGED_CACHE_FLAG ? fARuntimeData->valueHeadStride : static_cast<uint64_t>(embedV);
        }
        // Q/K/V are read with the input layout's strides (BNSD stays zero-copy), but
        // O is always addressed with BSND semantics so the returned tensor is a
        // contiguous (B, S, H, D) block regardless of the input layout. The head
        // plane is D wide and the token (row) stride is H*D in BSND.
        strideO = static_cast<uint64_t>(qHeads * embedV);
        oHeadStride = static_cast<uint64_t>(embedV);
        oRowStride = static_cast<uint64_t>(qHeads * embedV);
        embedRound = RoundUp(embed, FaiKenel::BLOCK_SIZE);
        embedRoundV = RoundUp(embedV, FaiKenel::BLOCK_SIZE);
        groupSize = qHeads / kvHeads;
        fusedTask = (fATilingData->fusedTask != 0U) && !PAGED_CACHE_FLAG && (flashDecodeFlag == 0U);

#if T016_STATIC_HD
        fusedTask = false; // both metadata paths give one head per task for B=1
#endif
        totalQTokens = 0;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            // LSE is (num_heads, q.size(0)). Host passes that length; it may
            // exceed cu_seqlens_q[-1] when the packed tail is unused.
            totalQTokens = static_cast<uint32_t>(fARuntimeData->totalQTokens);
        }

#if R118_CERT_ENABLE
#if !defined(R72_MODE2_MIX_POST) || !R72_MODE2_MIX_POST || !defined(FA4_BF16_STATIC) || !FA4_BF16_STATIC || !defined(R110_RUNTIME_GATE) || !R110_RUNTIME_GATE
#error R118_CERT_ENABLE_requires_R72_MODE2_MIX_POST_FA4_BF16_STATIC_and_R110_RUNTIME_GATE
#endif
        if (certPass_ == R118_PASS_REDUCE) {
#ifdef __DAV_C220_VEC__
            if (AscendC::GetBlockIdx() == 0U && certDevice_ != nullptr) {
                const uint32_t liveKV = static_cast<uint32_t>(gActualKvseqlen.GetValue(0));
                RunR118ReduceHeads(liveKV);
            }
#endif
        } else {
#endif
#if R72_MODE2_MIX_POST
        if (auxMode_ == R72_AUX_MODE_POST) {
            if constexpr (!PAGED_CACHE_FLAG && MASK_TYPE == FaiKenel::MaskType::NO_MASK &&
                          INPUT_LAYOUT == FaiKenel::inputLayout::BNSD && LSE_MODE == Epilogue::LseModeT::NONE &&
                          std::is_same_v<ElementQ, bfloat16_t> && std::is_same_v<ElementK, bfloat16_t> &&
                          std::is_same_v<ElementV, bfloat16_t> && std::is_same_v<ElementP, bfloat16_t> &&
                          std::is_same_v<ElementO, bfloat16_t> &&
                          (std::is_same_v<ElementS, float> || std::is_same_v<ElementS, bfloat16_t>) &&
                          std::is_same_v<ElementOTmp, float> && std::is_same_v<ElementUpdate, float>) {
                RunAuxMode3PostDispatch(coreIdx, coreNum, globalTensors);
            }
        } else {
#endif
#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC && T016_STATIC_HD && T016_HEAD_MAJOR && \
    T016_SAGE_INT8 >= 2 && T016_FP16_SOFTMAX && T019_CUBE_ROWSUM == 0 && \
    T016_KV_STACK == 2048 && !T025_VPREF
        bool ranStaticSage = false;
        if constexpr (!PAGED_CACHE_FLAG && MASK_TYPE == FaiKenel::MaskType::NO_MASK &&
                      INPUT_LAYOUT == FaiKenel::inputLayout::BNSD && LSE_MODE == Epilogue::LseModeT::NONE &&
                      std::is_same_v<ElementQ, int8_t> && std::is_same_v<ElementK, int8_t> &&
                      std::is_same_v<ElementV, int8_t> && std::is_same_v<ElementS, half> &&
                      std::is_same_v<ElementP, int8_t> && std::is_same_v<ElementOTmp, int32_t> &&
                      std::is_same_v<ElementO, bfloat16_t>) {
            const uint32_t liveKV = static_cast<uint32_t>(gActualKvseqlen.GetValue(0));
            constexpr uint32_t kScaleBlock = T019_QK_N256 ? 256U : 128U;
            if (maxQSeqlen > 0U && maxQSeqlen == liveKV && liveKV <= kvSeqlenAllocated &&
                liveKV <= 256U * kScaleBlock && totalTaskNum == 28U * CeilDiv(liveKV, 128U) &&
                firstBatchTaskNum == totalTaskNum && !hasSeqUsedQ && !hasSeqUsedKv && !hasSink &&
                !mlaAbsorbed && !fusedTask && maskType == 0U && flashDecodeFlag == 0U) {
                RunStaticSage28x128Loop(coreIdx, coreNum, liveKV, globalTensors, softmaxPingPongFlag);
                ranStaticSage = true;
            }
        }
        if (!ranStaticSage) {
#endif

#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC
        bool ranStaticBf16 = false;
        if constexpr (!PAGED_CACHE_FLAG && MASK_TYPE == FaiKenel::MaskType::NO_MASK &&
                      INPUT_LAYOUT == FaiKenel::inputLayout::BNSD && LSE_MODE == Epilogue::LseModeT::NONE &&
                      std::is_same_v<ElementQ, bfloat16_t> && std::is_same_v<ElementK, bfloat16_t> &&
                      std::is_same_v<ElementV, bfloat16_t> && std::is_same_v<ElementP, bfloat16_t> &&
                      std::is_same_v<ElementO, bfloat16_t> &&
                      (std::is_same_v<ElementS, float> || std::is_same_v<ElementS, bfloat16_t>) &&
                      std::is_same_v<ElementOTmp, float> && std::is_same_v<ElementUpdate, float>) {
            const uint32_t liveKV = static_cast<uint32_t>(gActualKvseqlen.GetValue(0));
            if (batch == 1U && qHeads == kvHeads && (qHeads == 28U || qHeads == 56U) && embed == 128U &&
                embedV == 128U && liveKV >= 256U && liveKV <= 32768U && maxQSeqlen == liveKV &&
                maxKvSeqlen == liveKV && liveKV <= kvSeqlenAllocated &&
                totalTaskNum == qHeads * CeilDiv(liveKV, 128U) && firstBatchTaskNum == totalTaskNum &&
                !hasSeqUsedQ && !hasSeqUsedKv && !hasSink && !mlaAbsorbed && !fusedTask && maskType == 0U &&
                flashDecodeFlag == 0U) {
                RunStaticBF16Loop<FA4_BF16_DIAG != 0, FA4_BF16_KSTEP, FA4_BF16_CREDIT != 0>(
                    coreIdx, coreNum, liveKV, globalTensors, softmaxPingPongFlag,
                    fARuntimeData->numBlocks, fARuntimeData->softcapValue);
                ranStaticBf16 = true;
            }
        }
        if (!ranStaticBf16) {
#endif

        StackDescriptor descriptors[STACK_SLOTS];
        uint32_t issuedStackCount = 0;
        uint32_t taskStateSequence = 0;

        const bool idleCoreFD =
            (flashDecodeFlag != 0U) && (fATilingData->needCoreNum != 0U) && (coreIdx >= fATilingData->needCoreNum);
        if (flashDecodeFlag != 0U && !idleCoreFD) {
            uint32_t startBIdx = fATilingData->coreInfo[coreIdx].startBIdx;
            uint32_t startN1Idx = fATilingData->coreInfo[coreIdx].startN1Idx;
            uint32_t startS1Idx = fATilingData->coreInfo[coreIdx].startS1Idx;
            uint32_t startS2Idx = fATilingData->coreInfo[coreIdx].startS2Idx;
            uint32_t endBIdx = fATilingData->coreInfo[coreIdx].endBIdx;
            uint32_t endN1Idx = fATilingData->coreInfo[coreIdx].endN1Idx;
            uint32_t endS1Idx = fATilingData->coreInfo[coreIdx].endS1Idx;
            uint32_t endS2Idx = fATilingData->coreInfo[coreIdx].endS2Idx;
            uint64_t gmOffsetLseFD = fATilingData->coreInfo[coreIdx].firstSplitKVTaskLseOffset;
            uint64_t gmOffsetOFD = fATilingData->coreInfo[coreIdx].firstSplitKVTaskOOffset;

            for (uint32_t BIdx = startBIdx; BIdx <= endBIdx; BIdx++) {
                uint32_t qSeqlenCur = fATilingData->maxQSeqlen;
                uint32_t kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
                if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                    qSeqlenCur = QSeqLenOf(BIdx, gActualQseqlen, gSeqUsedQ);
                    if constexpr (!PAGED_CACHE_FLAG) {
                        kvSeqlenCur = KvSeqLenOf(BIdx, gActualKvseqlen, gSeqUsedKv);
                    }
                }

                uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                uint32_t curKSBlockNumTmp = CeilDiv(kvSeqlenCur, MAX_KV_STACK_LEN);

                int32_t stN1IdxNow = (BIdx == startBIdx) ? (int32_t)startN1Idx : 0;
                int32_t enN1IdxNow = (BIdx == endBIdx) ? (int32_t)endN1Idx : (int32_t)curQNBlockNumTmp - 1;

                for (int32_t n1Idx = stN1IdxNow; n1Idx <= enN1IdxNow; n1Idx++) {
                    int32_t stS1IdxNow = (BIdx == startBIdx && n1Idx == stN1IdxNow) ? (int32_t)startS1Idx : 0;
                    int32_t enS1IdxNow =
                        (BIdx == endBIdx && n1Idx == enN1IdxNow) ? (int32_t)endS1Idx : (int32_t)curQSBlockNumTmp - 1;

                    for (int32_t s1Idx = stS1IdxNow; s1Idx <= enS1IdxNow; s1Idx++) {
                        int32_t stS2IdxNow =
                            (BIdx == startBIdx && n1Idx == stN1IdxNow && s1Idx == stS1IdxNow) ? (int32_t)startS2Idx : 0;
                        int32_t enS2IdxNow = (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow)
                                                 ? (int32_t)endS2Idx
                                                 : (int32_t)curKSBlockNumTmp;
                        bool isSplitKV = (enS2IdxNow - stS2IdxNow) > 0 &&
                                         (enS2IdxNow - stS2IdxNow) < static_cast<int32_t>(curKSBlockNumTmp);

                        // Only the last task on this core drains the delayed PV stack;
                        // the others hand their tail over to the next task so the QK/PV
                        // pipeline never restarts (same rule as v3).
                        uint32_t pipelineDrain = 0;
                        if (BIdx == endBIdx && n1Idx == enN1IdxNow && s1Idx == enS1IdxNow) {
                            pipelineDrain = PRE_LAUNCH;
                        }

                        const uint32_t currentTaskStateSlot = taskStateSequence % STACK_SLOTS;
                        const bool hasTaskWork = runMainLoop(
                            coreIdx, BIdx, qSeqlenCur, kvSeqlenCur, (uint32_t)n1Idx, (uint32_t)s1Idx, isSplitKV,
                            stS2IdxNow, enS2IdxNow, gmOffsetLseFD, gmOffsetOFD, globalTensors, descriptors,
                            currentTaskStateSlot, issuedStackCount, pipelineDrain, softmaxPingPongFlag);
                        taskStateSequence += static_cast<uint32_t>(hasTaskWork);

                        if (isSplitKV) {
                            uint32_t qSBlockSizeTmp = (s1Idx == static_cast<int32_t>(curQSBlockNumTmp - 1U))
                                                          ? (qSeqlenCur - s1Idx * curQSBlockTileTmp)
                                                          : curQSBlockTileTmp;
                            uint32_t qNBlockIdxCurGroupTmp = n1Idx % qNBlockNumPerGroupTmp;
                            uint32_t qNBlockSizeTmp = (qNBlockIdxCurGroupTmp == (qNBlockNumPerGroupTmp - 1U))
                                                          ? (groupSize - qNBlockIdxCurGroupTmp * curQNBlockTileTmp)
                                                          : curQNBlockTileTmp;
                            gmOffsetLseFD += qSBlockSizeTmp * qNBlockSizeTmp;
                            gmOffsetOFD += qSBlockSizeTmp * qNBlockSizeTmp * embedV;
                        }
                    }
                }
            }
        } else if (flashDecodeFlag == 0U) {
            uint32_t curBatchTmp = 0;
            uint32_t preTotalTaskNumTmp = 0;
            uint32_t curTotalTaskNumTmp = firstBatchTaskNum;
            uint32_t cachedBatch = 0xFFFFFFFFU;
            uint32_t qSeqlenCur = 0;
            uint32_t kvSeqlenCur = 0;
            // Resolve batch 0 Q length here since the firstBatchTaskNum seed skips the while advance for batch 0
            qSeqlenCur = fATilingData->maxQSeqlen;
            if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                qSeqlenCur = QSeqLenOf(0, gActualQseqlen, gSeqUsedQ);
            }
            fa_fused::TaskShape fusedShape{};
            if (fusedTask) {
                if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                    fusedShape = fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, coreNum, false);
                } else {
                    fusedShape.normQBlocks = fATilingData->fusedNormQBlocks;
                    fusedShape.normHeadTile = fATilingData->fusedNormHeadTile;
                    fusedShape.normHeadBlocks = fATilingData->fusedNormHeadBlocks;
                    fusedShape.normTasks = fATilingData->fusedNormTasks;
                    fusedShape.tailRows = fATilingData->fusedTailRows;
                    fusedShape.tailHeadTile = fATilingData->fusedTailHeadTile;
                    fusedShape.tailHeadBlocks = fATilingData->fusedTailHeadBlocks;
                    fusedShape.totalTasks = fATilingData->fusedTotalTasks;
                    if (fusedShape.totalTasks == 0U) {
                        fusedShape = fa_fused::MakeTaskShape(maxQSeqlen, qHeads, kvHeads, batch, coreNum, true);
                    }
                }
            }
            for (uint32_t taskIdx = coreIdx; taskIdx < totalTaskNum; taskIdx += uint32_t(coreNum)) {
                while (taskIdx >= curTotalTaskNumTmp) {
                    ++curBatchTmp;
                    preTotalTaskNumTmp = curTotalTaskNumTmp;
                    qSeqlenCur = fATilingData->maxQSeqlen;
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                        qSeqlenCur = QSeqLenOf(curBatchTmp, gActualQseqlen, gSeqUsedQ);
                    }

                    if (fusedTask) {
                        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                            curTotalTaskNumTmp +=
                                fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, coreNum, false).totalTasks;
                        } else {
                            curTotalTaskNumTmp += fusedShape.totalTasks;
                        }
                    } else {
                        // GetQSBlockTile is a constant independent of kvSeqlen so the kv
                        // length is resolved in the cachedBatch gate below, not here. If this
                        // function ever becomes kv dependent move the kv resolution back.
                        uint32_t curQNBlockTileTmp = GetQNBlockTile(qSeqlenCur, groupSize);
                        uint32_t qNBlockNumPerGroupTmp = CeilDiv(groupSize, curQNBlockTileTmp);
                        uint32_t curQNBlockNumTmp = qNBlockNumPerGroupTmp * kvHeads;
                        uint32_t curQSBlockTileTmp = GetQSBlockTile(kvSeqlenCur);
                        uint32_t curQSBlockNumTmp = CeilDiv(qSeqlenCur, curQSBlockTileTmp);
                        curTotalTaskNumTmp += curQNBlockNumTmp * curQSBlockNumTmp;
                    }
                }

                if (curBatchTmp != cachedBatch) {
                    kvSeqlenCur = static_cast<uint32_t>(gActualKvseqlen.GetValue(curBatchTmp));
                    if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                        if constexpr (!PAGED_CACHE_FLAG) {
                            kvSeqlenCur = KvSeqLenOf(curBatchTmp, gActualKvseqlen, gSeqUsedKv);
                        }
                    }
                    cachedBatch = curBatchTmp;
                    if (fusedTask) {
                        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
                            fusedShape = fa_fused::MakeTaskShape(qSeqlenCur, qHeads, kvHeads, batch, coreNum, false);
                        }
                    }
                }
                uint32_t curQNBlockTileCur = GetQNBlockTile(qSeqlenCur, groupSize);
                uint32_t qNBlockNumPerGroupCur = CeilDiv(groupSize, curQNBlockTileCur);
                uint32_t curQNBlockNumCur = qNBlockNumPerGroupCur * kvHeads;

                uint32_t taskIdxCurBatch = taskIdx - preTotalTaskNumTmp;
                uint32_t qSBlockIdxCur;
                uint32_t qNBlockIdxCur;
                uint32_t fusedHeadTile = 0;
#if T016_HEAD_MAJOR
                const uint32_t qTiles = CeilDiv(qSeqlenCur, Q_TILE_CEIL);
                qNBlockIdxCur = taskIdxCurBatch / qTiles;
                qSBlockIdxCur = taskIdxCurBatch % qTiles;
#else
                if (fusedTask) {
                    if (taskIdxCurBatch < fusedShape.normTasks) {
                        qSBlockIdxCur = taskIdxCurBatch / fusedShape.normHeadBlocks;
                        qNBlockIdxCur = taskIdxCurBatch % fusedShape.normHeadBlocks;
                        fusedHeadTile = fusedShape.normHeadTile;
                    } else {
                        qSBlockIdxCur = fusedShape.normQBlocks;
                        qNBlockIdxCur = taskIdxCurBatch - fusedShape.normTasks;
                        fusedHeadTile = fusedShape.tailHeadTile;
                    }
                } else {
                    qSBlockIdxCur = taskIdxCurBatch / curQNBlockNumCur;
                    qNBlockIdxCur = taskIdxCurBatch - qSBlockIdxCur * curQNBlockNumCur;
                }

#endif
                uint32_t pipelineDrain = 0;
                if (taskIdx + uint32_t(coreNum) >= totalTaskNum) {
                    pipelineDrain = PRE_LAUNCH;
                }

                const uint32_t currentTaskStateSlot = taskStateSequence % STACK_SLOTS;
                const bool hasTaskWork =
                    runMainLoop(coreIdx, curBatchTmp, qSeqlenCur, kvSeqlenCur, qNBlockIdxCur, qSBlockIdxCur, false, 0,
                                0, 0, 0, globalTensors, descriptors, currentTaskStateSlot, issuedStackCount,
                                pipelineDrain, softmaxPingPongFlag, fusedHeadTile);
                taskStateSequence += static_cast<uint32_t>(hasTaskWork);
            }
        }

#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC
        }
#endif

#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC && T016_STATIC_HD && T016_HEAD_MAJOR && \
    T016_SAGE_INT8 >= 2 && T016_FP16_SOFTMAX && T019_CUBE_ROWSUM == 0 && \
    T016_KV_STACK == 2048 && !T025_VPREF
        }
#endif
#if R72_MODE2_MIX_POST
        }
#endif
#if R118_CERT_ENABLE
        }
#endif

#ifdef __DAV_C220_CUBE__
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID7);

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID7);
#endif
#ifdef __DAV_C220_VEC__
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID7);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
#endif
        AscendC::PipeBarrier<PIPE_ALL>();

        if (flashDecodeFlag != 0U) {
            AscendC::SyncAll();
#ifdef __DAV_C220_VEC__
            CombineScale combineScale;
            combineScale.init(resource);
            combineScale(qHeads, fATilingData->totalSplitNodeNum, embedV, fATilingData->splitInfo, gLseFD, gOFD, gO,
                         gActualQseqlen, INPUT_LAYOUT == FaiKenel::inputLayout::TND, maxQSeqlen,
                         (LSE_MODE == Epilogue::LseModeT::OUT_ONLY), gLse, totalQTokens);
#endif
        }
    }

    __aicore__ __attribute__((noinline)) static void ResolveInGroupHeadSlice(uint32_t qNBlockIdx, uint32_t headTile,
                                                                             uint32_t groupSize, uint32_t& qNStartIdx,
                                                                             uint32_t& qNBlockSize, uint32_t& kvNIdx)
    {
        uint32_t numSubPerGroup = CeilDiv(groupSize, headTile);
        uint32_t subIdx = qNBlockIdx % numSubPerGroup;
        kvNIdx = qNBlockIdx / numSubPerGroup;
        qNStartIdx = kvNIdx * groupSize + subIdx * headTile;
        qNBlockSize = AscendC::Std::min(headTile, groupSize - subIdx * headTile);
    }

#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC
    struct BF16Stack {
        uint32_t head, qTile, rows, kv, cols, state;
        bool first, last;
    };

#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__

    struct V40Job {
        uint32_t kind, tile, mt, nt, mAct;
        int64_t aRowOff;
#if R95_AB
        bool loadV;
#endif
        AscendC::GlobalTensor<ElementV> v;
    };

#if R94_WARM_V
    __aicore__ inline void R94IssueV0(V40Job& j)
    {
        blockMmadPV.IssueVBF16(j.v, 1024U, 0U);
    }
#endif
    __aicore__ inline void V40IssueAuxB(V40Job& j)
    {
        using E = AscendC::HardEvent;
        const auto B = layout::zN::template MakeLayout<bfloat16_t>(
            auxK_, auxSplit_ >= 2U ? (auxN_ >> 1U) : auxN_);
        const auto d = DecodeAuxTileDesc(j.tile, j.mt, j.nt,
            layout::RowMajor(auxM_, auxK_), B, layout::RowMajor(auxM_, auxN_));
        j.aRowOff = d.aRowOff;
        j.mAct = d.mAct;
        auto src = (d.useB1Fixed ? gAuxB1_ : gAuxB_)[d.bColOff];
        const auto panel = layout::zN::template MakeLayout<bfloat16_t>(256U, 256U);
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID5);
        auxCopyGmToL1B_(auxL1B_[1], src, panel, B.GetTileLayout(MakeCoord(256U, d.nAct)));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID5);
    }

    __aicore__ inline void V40IssueAuxA(const V40Job& j)
    {
        using E = AscendC::HardEvent;
        const layout::RowMajor layoutA(auxM_, auxK_);
        const auto panel = layout::zN::template MakeLayout<bfloat16_t>(128U, 256U);
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
        auxCopyGmToL1A_(auxL1A_[1], gAuxA_[j.aRowOff], panel, layoutA.GetTileLayout(MakeCoord(j.mAct, 256U)));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);
    }
    template <bool Fixed21 = false, bool LeanB = false>
    __aicore__ inline void RunAuxGemmTile(uint32_t tileIdx, uint32_t mTiles, uint32_t nTiles, V40Job* job = nullptr)
    {
        using E = AscendC::HardEvent;
        static_assert(!LeanB || Fixed21, "LeanB requires Fixed21");
        constexpr uint32_t TM = 128U;
        constexpr uint32_t TN = 256U;
        constexpr uint32_t TK = 256U;
        constexpr uint32_t K0 = 64U;
        uint32_t mTile = 0U;
        uint32_t nTile = 0U;
#if V35_NBAND_OUTER
        const bool modeOk = (auxMode_ == 2U) || (V35_MODE1_BN > 0);
        const bool isQkvFc1 = modeOk && (auxK_ == 5376U) && (auxN_ == 21504U || auxN_ == 28672U || auxN_ == 10752U || auxN_ == 14336U);
        const bool isFc2 = (auxMode_ == 2U) && (auxK_ == 14336U) && (auxN_ == 5376U);
#if V47_OPT_BNGM
        const bool isQkvN = (auxN_ == 21504U || auxN_ == 10752U);
        const bool isAo = (auxMode_ == 2U) && (auxK_ == 7168U || auxK_ == 3584U) && (auxN_ == 5376U);
        if (isQkvFc1 || isFc2 || isAo) {
            constexpr uint32_t aoBN = static_cast<uint32_t>(V47_AO_BN);
            constexpr uint32_t aoGM = static_cast<uint32_t>(V47_AO_GM);
            constexpr uint32_t qkvBN = static_cast<uint32_t>(V47_QKV_BN);
            constexpr uint32_t qkvGM = static_cast<uint32_t>(V47_QKV_GM);
            constexpr uint32_t fc1BN = static_cast<uint32_t>(V47_FC1_BN);
            constexpr uint32_t fc1GM = static_cast<uint32_t>(V47_FC1_GM);
            constexpr uint32_t fc2BN = static_cast<uint32_t>(V47_FC2_BN);
            constexpr uint32_t fc2GM = static_cast<uint32_t>(V47_FC2_GM);
            const uint32_t BN = isAo
                ? aoBN
                : (isFc2 ? fc2BN
                         : ((auxMode_ == 1U) ? 12U
                                             : (isQkvN ? qkvBN : ((mTiles <= 48U) ? 7U : fc1BN))));
            const uint32_t GM = isAo
                ? aoGM
                : (isFc2 ? fc2GM
                         : ((auxMode_ == 1U) ? 5U
                                             : (isQkvN ? qkvGM : ((mTiles <= 48U) ? 3U : fc1GM))));
#else
        if (isQkvFc1 || isFc2) {
            const uint32_t BN = isFc2 ? 11U : ((auxMode_ == 1U) ? static_cast<uint32_t>(V35_MODE1_BN) : ((mTiles <= 48U) ? 14U : 28U));
            constexpr uint32_t GM = 5U;
#endif
            const uint32_t band = tileIdx / (BN * mTiles);
            const uint32_t nBase = band * BN;
            const uint32_t w = AscendC::Std::min(BN, nTiles - nBase);
            const uint32_t u = tileIdx - band * BN * mTiles;
            const uint32_t grp = u / (GM * w);
            const uint32_t mBase = grp * GM;
            const uint32_t h = AscendC::Std::min(GM, mTiles - mBase);
            const uint32_t v = u - grp * GM * w;
            const uint32_t m = mBase + (v % h);
            mTile = (band & 1U) ? (mTiles - 1U - m) : m;
            nTile = nBase + (v / h);
        } else
#endif
        {
            constexpr uint32_t BAND_M = FA4_BF16_AUX_BM;
            constexpr uint32_t GRP_N = FA4_BF16_AUX_GN;
            const uint32_t bandTiles = BAND_M * nTiles;
            const uint32_t bandIdx = tileIdx / bandTiles;
            const uint32_t bandM0 = bandIdx * BAND_M;
            const uint32_t h = AscendC::Std::min(BAND_M, mTiles - bandM0);
            const uint32_t u = tileIdx - bandIdx * bandTiles;
            const uint32_t nGrp = u / (h * GRP_N);
            const uint32_t nG0 = nGrp * GRP_N;
            const uint32_t w = AscendC::Std::min(GRP_N, nTiles - nG0);
            const uint32_t rem = u - nGrp * (h * GRP_N);
            mTile = bandM0 + (rem / w);
            nTile = nG0 + (rem % w);
        }

        const uint32_t m0 = mTile * TM;
        const uint32_t n0 = nTile * TN;
        const uint32_t mAct = Fixed21 ? TM : AscendC::Std::min(TM, auxM_ - m0);
        const uint32_t nAct = Fixed21 ? TN : AscendC::Std::min(TN, auxN_ - n0);
        const uint32_t mRnd = RoundUp(mAct, 16U);
        const uint32_t nRnd = RoundUp(nAct, 16U);
        const uint32_t kTiles = Fixed21 ? 21U : CeilDiv(auxK_, TK);

        const layout::RowMajor layoutA(auxM_, auxK_);
        const uint32_t bRows = (auxSplit_ == 1U) ? (auxK_ >> 1U) : auxK_;
        const uint32_t bCols = (auxSplit_ >= 2U) ? (auxN_ >> 1U) : auxN_;
        const auto layoutB = layout::zN::template MakeLayout<bfloat16_t>(bRows, bCols);
        const layout::RowMajor layoutC(auxM_, auxN_);
        const auto layoutAInL1 = layout::zN::template MakeLayout<bfloat16_t>(TM, TK);
        const auto layoutBInL1 = layout::zN::template MakeLayout<bfloat16_t>(TK, TN);
        const auto layoutInL0C = layout::zN::MakeLayoutInL0C(MakeCoord(mRnd, nRnd));

        auto gmA = gAuxA_[layoutA.GetOffset(MatrixCoord{m0, 0U})];
        uint32_t bN0 = n0;
        bool useB1Fixed = false;
        if (auxSplit_ == 2U || auxSplit_ == 3U) {
            const uint32_t halfSecTiles = nTiles / (2U * auxSplit_);
            const uint32_t secStride = 2U * halfSecTiles;
            const uint32_t sec = nTile / secStride;
            const uint32_t inSec = nTile - sec * secStride;
            useB1Fixed = (inSec >= halfSecTiles);
            const uint32_t localNTile = sec * halfSecTiles + (useB1Fixed ? (inSec - halfSecTiles) : inSec);
            bN0 = localNTile * TN;
        }
        const uint32_t kHalfTiles = (!Fixed21 && auxSplit_ == 1U) ? (bRows / TK) : kTiles;
        const int64_t bColOff = layoutB.GetOffset(MatrixCoord{0U, bN0});
        auto gmB = (useB1Fixed ? gAuxB1_ : gAuxB_)[bColOff];
        auto gmB1K = gAuxB1_[bColOff];
        auto gmC = gAuxC_[layoutC.GetOffset(MatrixCoord{m0, n0})];
        detail::h3_try_disable_l2_cache(gmC);

        // Exact 1-to-1 events with FA4: L1A uses EVENT_ID0,1; L1B uses EVENT_ID4,5 (Q @ EVENT_ID3 untouched!)
        uint32_t l1Id = job ? 1U : 0U;
        uint32_t l0Id = 0U;
        uint32_t kAct = Fixed21 ? TK : AscendC::Std::min(TK, auxK_);

#if R95_AB
        if (!job) {
#endif
        AscendC::WaitFlag<E::MTE1_MTE2>(l1Id);
        auxCopyGmToL1A_(auxL1A_[l1Id], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(mAct, kAct)));
        AscendC::SetFlag<E::MTE2_MTE1>(l1Id);
#if R95_AB
        }
#endif
        if (!job) {
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID4);
        auxCopyGmToL1B_(auxL1B_[0], gmB, layoutBInL1, layoutB.GetTileLayout(MakeCoord(kAct, nAct)));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID4);
        }

#if V35_AUX_MODE2_UF_ONLY && defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
        const bool ufOnly = (auxMode_ == 2U) && ((auxM_ % 128U) == 0U) && ((auxN_ % 256U) == 0U) && ((auxK_ % 256U) == 0U);
#else
        constexpr bool ufOnly = false;
#endif
        if (!ufOnly) {
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
        }

        for (uint32_t kLoop = 0U; kLoop < kTiles; ++kLoop) {
            const uint32_t l1Next = 1U - l1Id;
            uint32_t kActNext = 0U;
            if (kLoop + 1U < kTiles) {
                const uint32_t kNextIdx = kLoop + 1U;
                const uint32_t kOffNext = kNextIdx * TK;
                kActNext = Fixed21 ? TK : AscendC::Std::min(TK, auxK_ - kOffNext);
                auto gmANext = gmA[layoutA.GetOffset(MatrixCoord{0U, kOffNext})];
                auto gmBNext = (kNextIdx < kHalfTiles)
                                   ? gmB[layoutB.GetOffset(MatrixCoord{kOffNext, 0U})]
                                   : gmB1K[layoutB.GetOffset(MatrixCoord{(kNextIdx - kHalfTiles) * TK, 0U})];
                AscendC::WaitFlag<E::MTE1_MTE2>(l1Next);
                auxCopyGmToL1A_(auxL1A_[l1Next], gmANext, layoutAInL1, layoutA.GetTileLayout(MakeCoord(mAct, kActNext)));
                AscendC::SetFlag<E::MTE2_MTE1>(l1Next);
                AscendC::WaitFlag<E::MTE1_MTE2>(4U + l1Next);
                auxCopyGmToL1B_(auxL1B_[l1Next], gmBNext, layoutBInL1, layoutB.GetTileLayout(MakeCoord(kActNext, nAct)));
                AscendC::SetFlag<E::MTE2_MTE1>(4U + l1Next);
#if R95_AB
            } else if (job && job->loadV) {
#else
            } else if (job) {
#endif
                blockMmadPV.IssueVBF16(job->v, 1024U, 0U);
            }
            const uint32_t kParts = Fixed21 ? 4U : CeilDiv(kAct, K0);
            #pragma unroll 4
            for (uint32_t kp = 0U; kp < kParts; ++kp) {
                const uint32_t kPartAct = Fixed21 ? K0 : AscendC::Std::min(K0, kAct - kp * K0);
                const auto layoutAInL0 = layout::zZ::template MakeLayout<bfloat16_t>(mRnd, kPartAct);
                const auto layoutBInL0 = layout::nZ::template MakeLayout<bfloat16_t>(kPartAct, nRnd);
                auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
                auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];

                AscendC::WaitFlag<E::M_MTE1>(l0Id);
                if (kp == 0U) {
                    AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                }
                auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                if (kp + 1U == kParts) {
                    AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                }

                if (!LeanB || (kLoop == 0U && kp < 2U)) {
                    AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
                }
                if (kp == 0U) {
                    AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                }
                auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                if (kp + 1U == kParts) {
                    AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                }

                AscendC::SetFlag<E::MTE1_M>(l0Id);
                AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                const uint8_t auxUf = ((kLoop + 1U == kTiles) && (kp + 1U == kParts)) ? 0b11 : 0b10;
                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], mRnd, nRnd, kPartAct, (kLoop == 0U && kp == 0U), auxUf);
#else
                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], mRnd, nRnd, kPartAct, (kLoop == 0U && kp == 0U), 0U);
#endif
                AscendC::SetFlag<E::M_MTE1>(l0Id);
                if (!LeanB || (kLoop == 20U && kp >= 2U)) {
                    AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
                }
                l0Id = 1U - l0Id;
            }
            l1Id = l1Next;
            kAct = kActNext;
        }

#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
        auxCopyL0CToGm_(gmC, auxL0C_, layoutC.GetTileLayout(MakeCoord(mAct, nAct)), layoutInL0C, 0b11);
#else
        AscendC::SetFlag<E::M_FIX>(EVENT_ID0);
        AscendC::WaitFlag<E::M_FIX>(EVENT_ID0);
        auxCopyL0CToGm_(gmC, auxL0C_, layoutC.GetTileLayout(MakeCoord(mAct, nAct)), layoutInL0C, 0U);
#endif
        if (!ufOnly) {
            AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
            AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
        }
    }

#if V46_AUX_MODE2_XTILE
    struct AuxTileDesc {
        uint32_t mAct, nAct, mRnd, nRnd;
        int64_t aRowOff, bColOff, cOff;
        bool useB1Fixed;
    };

    __aicore__ inline AuxTileDesc DecodeAuxTileDesc(
        uint32_t tileIdx, uint32_t mTiles, uint32_t nTiles,
        const layout::RowMajor& layoutA, const layout::zN& layoutB, const layout::RowMajor& layoutC) const
    {
        constexpr uint32_t TM = 128U, TN = 256U;
        uint32_t mTile = 0U, nTile = 0U;
#if V35_NBAND_OUTER
        const bool isQkvFc1 = (auxK_ == 5376U) &&
                              (auxN_ == 21504U || auxN_ == 28672U || auxN_ == 10752U || auxN_ == 14336U);
        const bool isFc2 = (auxK_ == 14336U) && (auxN_ == 5376U);
#if V47_OPT_BNGM
        const bool isQkvN = (auxN_ == 21504U || auxN_ == 10752U);
        const bool isAo = (auxK_ == 7168U || auxK_ == 3584U) && (auxN_ == 5376U);
        if (isQkvFc1 || isFc2 || isAo) {
            constexpr uint32_t aoBN = static_cast<uint32_t>(V47_AO_BN);
            constexpr uint32_t aoGM = static_cast<uint32_t>(V47_AO_GM);
            constexpr uint32_t qkvBN = static_cast<uint32_t>(V47_QKV_BN);
            constexpr uint32_t qkvGM = static_cast<uint32_t>(V47_QKV_GM);
            constexpr uint32_t fc1BN = static_cast<uint32_t>(V47_FC1_BN);
            constexpr uint32_t fc1GM = static_cast<uint32_t>(V47_FC1_GM);
            constexpr uint32_t fc2BN = static_cast<uint32_t>(V47_FC2_BN);
            constexpr uint32_t fc2GM = static_cast<uint32_t>(V47_FC2_GM);
            const uint32_t BN = isAo ? aoBN : (isFc2 ? fc2BN : ((auxMode_ == 1U) ? 12U : (isQkvN ? qkvBN : ((mTiles <= 48U) ? 7U : fc1BN))));
#if R74_M2_PIN_GM != 0
            const bool pinShape = (auxMode_ == 2U) && (auxK_ == 5376U) &&
                                  (auxN_ == 21504U || auxN_ == 28672U) && (auxM_ >= 2560U);
            const uint32_t baseGM = isAo ? aoGM : (isFc2 ? fc2GM : ((auxMode_ == 1U) ? 5U : (isQkvN ? qkvGM : ((mTiles <= 48U) ? 3U : fc1GM))));
            const uint32_t GM = pinShape ? static_cast<uint32_t>(R74_M2_PIN_GM) : baseGM;
#else
            const uint32_t GM = isAo ? aoGM : (isFc2 ? fc2GM : ((auxMode_ == 1U) ? 5U : (isQkvN ? qkvGM : ((mTiles <= 48U) ? 3U : fc1GM))));
#endif
#else
        if (isQkvFc1 || isFc2) {
            const uint32_t BN = isFc2 ? 11U : ((mTiles <= 48U) ? 14U : 28U);
            constexpr uint32_t GM = 5U;
#endif
            const uint32_t band = tileIdx / (BN * mTiles);
            const uint32_t nBase = band * BN;
            const uint32_t w = AscendC::Std::min(BN, nTiles - nBase);
            const uint32_t u = tileIdx - band * BN * mTiles;
            const uint32_t grp = u / (GM * w);
            const uint32_t mBase = grp * GM;
            const uint32_t h = AscendC::Std::min(GM, mTiles - mBase);
            const uint32_t v = u - grp * GM * w;
            const uint32_t m = mBase + (v % h);
            mTile = (band & 1U) ? (mTiles - 1U - m) : m;
#if V47_OPT_BNGM && R74_M2_SKEW_N
            uint32_t col = v / h;
            if (pinShape && h == 20U) {
                const uint32_t laneGroup = (v % h) / 5U;
                col = (col + laneGroup) % w;
            }
            nTile = nBase + col;
#else
            nTile = nBase + (v / h);
#endif
        } else
#endif
        {
            constexpr uint32_t BAND_M = FA4_BF16_AUX_BM, GRP_N = FA4_BF16_AUX_GN;
            const uint32_t bandTiles = BAND_M * nTiles;
            const uint32_t bandIdx = tileIdx / bandTiles;
            const uint32_t bandM0 = bandIdx * BAND_M;
            const uint32_t h = AscendC::Std::min(BAND_M, mTiles - bandM0);
            const uint32_t u = tileIdx - bandIdx * bandTiles;
            const uint32_t nGrp = u / (h * GRP_N);
            const uint32_t nG0 = nGrp * GRP_N;
            const uint32_t w = AscendC::Std::min(GRP_N, nTiles - nG0);
            const uint32_t rem = u - nGrp * (h * GRP_N);
            mTile = bandM0 + (rem / w);
            nTile = nG0 + (rem % w);
        }
        const uint32_t m0 = mTile * TM, n0 = nTile * TN;
        const uint32_t mAct = AscendC::Std::min(TM, auxM_ - m0);
        const uint32_t nAct = AscendC::Std::min(TN, auxN_ - n0);
        uint32_t bN0 = n0;
        bool useB1Fixed = false;
        if (auxSplit_ == 2U || auxSplit_ == 3U) {
            const uint32_t halfSecTiles = nTiles / (2U * auxSplit_);
            const uint32_t secStride = 2U * halfSecTiles;
            const uint32_t sec = nTile / secStride;
            const uint32_t inSec = nTile - sec * secStride;
            useB1Fixed = (inSec >= halfSecTiles);
            const uint32_t localNTile = sec * halfSecTiles + (useB1Fixed ? (inSec - halfSecTiles) : inSec);
            bN0 = localNTile * TN;
        }
        return AuxTileDesc{
            mAct, nAct, RoundUp(mAct, 16U), RoundUp(nAct, 16U),
            layoutA.GetOffset(MatrixCoord{m0, 0U}),
            layoutB.GetOffset(MatrixCoord{0U, bN0}),
            layoutC.GetOffset(MatrixCoord{m0, n0}),
            useB1Fixed,
        };
    }

    template <uint32_t K_TILES, bool K_SPLIT, bool A_SPLIT = false>
    __aicore__ inline void LoadAuxMode2Panel(
        uint32_t l1Slot, const AuxTileDesc& d, uint32_t kIdx,
        const layout::RowMajor& layoutA, const layout::zN& layoutB,
        const layout::zN& layoutAInL1, const layout::zN& layoutBInL1, const layout::zN& tileB256,
        bool skipPinnedA = false)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TK = 256U;
        constexpr uint32_t K_HALF = K_SPLIT ? (K_TILES >> 1U) : K_TILES;
        const uint32_t kOff = kIdx * TK;
        auto gmA = (A_SPLIT && kIdx >= K_HALF)
                       ? gAuxA1_[d.aRowOff + layoutA.GetOffset(MatrixCoord{0U, (kIdx - K_HALF) * TK})]
                       : gAuxA_[d.aRowOff + layoutA.GetOffset(MatrixCoord{0U, kOff})];
#if R69_M2_L1PIN
        auto gmB = (K_SPLIT && kIdx >= K_HALF)
                       ? gAuxB1_[d.bColOff + layoutB.GetOffset(MatrixCoord{(kIdx - K_HALF) * TK, 0U})]
                       : (d.useB1Fixed ? gAuxB1_ : gAuxB_)[d.bColOff + layoutB.GetOffset(MatrixCoord{kOff, 0U})];
        if (kIdx < 2U) {
            if (!skipPinnedA) {
                const uint32_t pinEv = 2U + kIdx;
                AscendC::WaitFlag<E::MTE1_MTE2>(pinEv);
                auxCopyGmToL1A_(auxPinL1A_[kIdx], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
                AscendC::SetFlag<E::MTE2_MTE1>(pinEv);
            }
        } else {
            AscendC::WaitFlag<E::MTE1_MTE2>(l1Slot);
            auxCopyGmToL1A_(auxL1A_[l1Slot], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
            AscendC::SetFlag<E::MTE2_MTE1>(l1Slot);
        }
#else
        (void)skipPinnedA;
        auto gmB = (K_SPLIT && kIdx >= K_HALF)
                       ? gAuxB1_[d.bColOff + layoutB.GetOffset(MatrixCoord{(kIdx - K_HALF) * TK, 0U})]
                       : (d.useB1Fixed ? gAuxB1_ : gAuxB_)[d.bColOff + layoutB.GetOffset(MatrixCoord{kOff, 0U})];
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
        AscendC::WaitFlag<E::MTE1_MTE2>(l1Slot);
        auxCopyGmToL1A_(auxL1A_[l1Slot], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(l1Slot);
#else
        AscendC::WaitFlag<E::MTE1_MTE2>(l1Slot);
        auxCopyGmToL1A_(auxL1A_[l1Slot], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
        AscendC::SetFlag<E::MTE2_MTE1>(l1Slot);
        AscendC::WaitFlag<E::MTE1_MTE2>(4U + l1Slot);
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(4U + l1Slot);
#endif
#endif
#if R69_M2_L1PIN
        AscendC::WaitFlag<E::MTE1_MTE2>(4U + l1Slot);
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(4U + l1Slot);
#endif
    }

    template <uint32_t K_TILES, bool K_SPLIT, bool A_SPLIT = false>
    __aicore__ __attribute__((noinline)) void RunAuxMode2FixedK(uint32_t core, uint32_t cores, uint32_t mTiles, uint32_t nTiles)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TM = 128U, TN = 256U, TK = 256U, K0 = 64U;
        const uint32_t auxTotal = mTiles * nTiles;
        if (core >= auxTotal) {
            return;
        }
        const layout::RowMajor layoutA(auxM_, A_SPLIT ? (auxK_ >> 1U) : auxK_);
        const uint32_t bRows = K_SPLIT ? (auxK_ >> 1U) : auxK_;
        const uint32_t bCols = (auxSplit_ == 2U || auxSplit_ == 3U) ? (auxN_ >> 1U) : auxN_;
        const auto layoutB = layout::zN::template MakeLayout<bfloat16_t>(bRows, bCols);
        const layout::RowMajor layoutC(auxM_, auxN_);
        const auto layoutAInL1 = layout::zN::template MakeLayout<bfloat16_t>(TM, TK);
        const auto layoutBInL1 = layout::zN::template MakeLayout<bfloat16_t>(TK, TN);
        const auto tileB256 = layoutB.GetTileLayout(MakeCoord(TK, TN));

#if V35_AUX_MODE2_UF_ONLY && defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
        const bool ufOnly = ((auxM_ % 64U) == 0U) && ((auxN_ % 256U) == 0U);
#else
        constexpr bool ufOnly = false;
#endif

        uint32_t l1Id = 0U;
        uint32_t l0Id = 0U;
#if R69_M2_L1PIN
        bool curHit = false;
#endif
        AuxTileDesc cur = DecodeAuxTileDesc(core, mTiles, nTiles, layoutA, layoutB, layoutC);
        LoadAuxMode2Panel<K_TILES, K_SPLIT, A_SPLIT>(0U, cur, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);

        for (uint32_t t = core; t < auxTotal; t += cores) {
            const bool hasNext = (t + cores < auxTotal);
            AuxTileDesc nxt{};
            if (hasNext) {
                nxt = DecodeAuxTileDesc(t + cores, mTiles, nTiles, layoutA, layoutB, layoutC);
            }
#if R69_M2_L1PIN
            const bool nxtHit = hasNext && (nxt.aRowOff == cur.aRowOff);
#endif
            const auto layoutAInL0 = layout::zZ::template MakeLayout<bfloat16_t>(cur.mRnd, K0);
            const auto layoutBInL0 = layout::nZ::template MakeLayout<bfloat16_t>(K0, cur.nRnd);
            const auto layoutInL0C = layout::zN::MakeLayoutInL0C(MakeCoord(cur.mRnd, cur.nRnd));
            auto gmC = gAuxC_[cur.cOff];
#if !(defined(H3_V49_MODE2_C_L2_CACHE) && H3_V49_MODE2_C_L2_CACHE)
            detail::h3_try_disable_l2_cache(gmC);
#endif

            if (!ufOnly) {
                AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
            }

            for (uint32_t kLoop = 0U; kLoop < K_TILES; ++kLoop) {
                const uint32_t l1Next = 1U - l1Id;
                if (kLoop + 1U < K_TILES) {
#if R69_M2_L1PIN
                    const bool skipNextA = (kLoop == 0U) && curHit;
                    LoadAuxMode2Panel<K_TILES, K_SPLIT, A_SPLIT>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256, skipNextA);
#else
                    LoadAuxMode2Panel<K_TILES, K_SPLIT, A_SPLIT>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
#endif
                } else if (hasNext) {
#if R69_M2_L1PIN
                    LoadAuxMode2Panel<K_TILES, K_SPLIT, A_SPLIT>(l1Next, nxt, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256, nxtHit);
#else
                    LoadAuxMode2Panel<K_TILES, K_SPLIT, A_SPLIT>(l1Next, nxt, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
#endif
                }
                #pragma unroll
                for (uint32_t kp = 0U; kp < 4U; ++kp) {
#if R69_M2_L1PIN
                    auto l1ATile = (kLoop < 2U ? auxPinL1A_[kLoop] : auxL1A_[l1Id])[layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
#else
                    auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
#endif
                    auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];

                    AscendC::WaitFlag<E::M_MTE1>(l0Id);
#if !R69_M2_L1PIN && defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
#if !V46_AUX_LEAN_L0_EV
                    AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                    if (kp == 0U) {
                        AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                    }
                    auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                    auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                    if (kp == 3U) {
                        AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                    }
#else
                    if (kp == 0U) {
#if R69_M2_L1PIN
                        if (kLoop < 2U) {
                            if (!curHit) {
                                AscendC::WaitFlag<E::MTE2_MTE1>(2U + kLoop);
                            }
                        } else {
                            AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                        }
#else
                        AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
#endif
                    }
                    auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                    if (kp == 3U) {
#if R69_M2_L1PIN
                        if (kLoop < 2U) {
                            if (!nxtHit) {
                                AscendC::SetFlag<E::MTE1_MTE2>(2U + kLoop);
                            }
                        } else {
                            AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                        }
#else
                        AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
#endif
                    }
#if !V46_AUX_LEAN_L0_EV
                    AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                    if (kp == 0U) {
                        AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                    }
                    auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                    if (kp == 3U) {
                        AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                    }
#endif

                    AscendC::SetFlag<E::MTE1_M>(l0Id);
                    AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                    const uint8_t auxUf = ((kLoop + 1U == K_TILES) && (kp == 3U)) ? 0b11 : 0b10;
                    auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                 (kLoop == 0U && kp == 0U), auxUf);
#else
                    auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                 (kLoop == 0U && kp == 0U), 0U);
#endif
                    AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
                    AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
                    l0Id = 1U - l0Id;
                }
                l1Id = l1Next;
            }

#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
            auxCopyL0CToGm_(gmC, auxL0C_, layoutC.GetTileLayout(MakeCoord(cur.mAct, cur.nAct)), layoutInL0C, 0b11);
#else
            AscendC::SetFlag<E::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<E::M_FIX>(EVENT_ID0);
            auxCopyL0CToGm_(gmC, auxL0C_, layoutC.GetTileLayout(MakeCoord(cur.mAct, cur.nAct)), layoutInL0C, 0U);
#endif
            if (!ufOnly) {
                AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
            }
            cur = nxt;
#if R69_M2_L1PIN
            curHit = nxtHit;
#endif
        }
    }
#endif
#endif
#endif
#if R72_MODE2_MIX_POST && defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM && V46_AUX_MODE2_XTILE
    __aicore__ inline void LoadR72PostDesc(
        AscendC::GlobalTensor<uint32_t>& gAuxDesc,
        AscendC::GlobalTensor<float>& gAuxDescF,
        FAIKernelParams const& params, uint64_t ringByteOff)
    {
        const uint32_t kind = gAuxDesc.GetValue(7);
        const uint32_t rowBase = gAuxDesc.GetValue(8);
        const uint32_t rowEnd = gAuxDesc.GetValue(9);
        const uint32_t used = gAuxDesc.GetValue(10);
        const uint32_t padded = gAuxDesc.GetValue(11);
        const uint32_t ropeStride = gAuxDesc.GetValue(12);
        const uint32_t flags = gAuxDesc.GetValue(15);

        // Identical validation predicate on BOTH Cube & Vec (prevents one-sided wait/OOB!)
        const bool baseOk = (params.workSpace != nullptr) && (flashDecodeFlag == 0U) &&
                            (auxK_ == 5376U || auxK_ == 1024U) && (auxM_ >= 16U) && ((auxM_ % 16U) == 0U) &&
                            (auxN_ >= 256U) && ((auxN_ % 256U) == 0U);
        // M-05 FIXED: overflow-free uint32 ceil division (immune to auxM_ + 127 wraparound!)
        const uint32_t mTiles = baseOk ? ((auxM_ / 128U) + static_cast<uint32_t>((auxM_ % 128U) != 0U)) : 0U;
        const uint32_t nTiles = baseOk ? (auxN_ / 256U) : 0U;
        const bool tilesOk = baseOk && (mTiles > 0U) && (nTiles > 0U) && (mTiles <= (0xFFFFFFFFU / nTiles));
        const bool splitOk = (auxSplit_ == 0U) ||
                             ((auxSplit_ == 2U || auxSplit_ == 3U) && (params.sink != nullptr) &&
                              ((auxN_ % (512U * auxSplit_)) == 0U));
        bool kindOk = false;
        if (tilesOk && splitOk) {
            if (kind == 4U) {
                kindOk = (auxK_ == 5376U) && ((auxN_ - 256U) / 16U <= 65535U);
            } else if (kind == 1U) {
                kindOk = (auxK_ == 5376U) && (auxN_ == 10752U || auxN_ == 21504U) &&
                         (auxN_ == qHeads * 384U) &&
                         (auxSplit_ == 0U || auxSplit_ == 3U) &&
                         (params.auxPostPtr0 != nullptr) && (params.auxPostPtr1 != nullptr) &&
                         (params.auxPostPtr2 != nullptr) &&
                         (ropeStride >= 96U) && ((ropeStride % 16U) == 0U) &&
                         (((ropeStride / 16U) - 6U) <= 65535U) &&
                         (used > 0U) && (padded >= used) && (padded <= kvSeqlenAllocated) &&
                         (rowBase <= padded) && (auxM_ <= (padded - rowBase)) &&
                         (rowEnd == (rowBase + auxM_));
            } else if (kind == 2U) {
                const uint32_t bMode = (flags >> 14U) & 3U;
                const bool biasOk = (bMode == 0U) ||
                                    ((bMode == 1U) && (auxK_ == 1024U) && (auxN_ == 8192U) && (auxSplit_ == 0U) &&
                                     (params.auxPostPtr2 != nullptr));
                kindOk = biasOk &&
                         (((auxK_ == 5376U) &&
                           ((auxN_ == 14336U && auxSplit_ == 0U) || (auxN_ == 28672U && auxSplit_ == 2U))) ||
                          (auxK_ == 1024U && auxN_ == 8192U && auxSplit_ == 0U));
            } else if (kind == 3U) {
                kindOk = (auxK_ == 5376U) &&
                         ((auxN_ == 14336U && auxSplit_ == 0U) || (auxN_ == 28672U && auxSplit_ == 2U)) &&
                         (params.auxPostPtr0 != nullptr) && (params.auxPostPtr1 != nullptr);
            }
        }
        if (kind == 5U && auxM_ >= 1U && (auxK_ == 1024U || auxK_ == 4096U) && auxN_ == 1024U && auxSplit_ == 0U) {
            const uint32_t bMode = (flags >> 14U) & 3U;
            const uint32_t endMode = flags & 3U;
            const bool biasOk = (bMode == 0U) || ((bMode == 1U) && (params.auxPostPtr2 != nullptr));
            kindOk = biasOk && (endMode == 0U || endMode == 2U) &&
                     (rowBase == 0U) && (rowEnd == used) &&
                     (used > 0U) && (used <= auxM_) && (padded == auxM_) &&
                     (params.auxPostPtr0 != nullptr) &&
                     (endMode == 2U || params.auxPostPtr1 != nullptr);
        }
        if (!kindOk) {
            auxPostKind_ = 0U;
            return;
        }
        auxPostKind_ = kind;
        auxPostRowBase_ = rowBase;
        auxPostRowEnd_ = rowEnd;
        auxPostUsed_ = used;
        auxPostPadded_ = padded;
        auxPostRopeStride_ = ropeStride;
        auxPostFlags_ = flags;
        gAuxRing_.SetGlobalBuffer((__gm__ bfloat16_t*)(params.workSpace + ringByteOff));
#ifdef __DAV_C220_CUBE__
        if (params.auxPostPtr2 != nullptr) {
            gAuxBiasF32_.SetGlobalBuffer((__gm__ float*)params.auxPostPtr2);
        }
#endif
#ifdef __DAV_C220_VEC__
        // M-02: Read IEEE-754 float words 13/14 directly via GlobalTensor<float> (zero union UB!)
        if (kind == 1U || kind == 5U) {
            auxPostEps_ = gAuxDescF.GetValue(13);
            if (kind == 1U) {
                auxPostQScale_ = gAuxDescF.GetValue(14);
            }
        }
        gAuxPostOut_.SetGlobalBuffer((__gm__ bfloat16_t*)params.vScale);
        if (params.auxPostPtr0 != nullptr) {
            gAuxPost0_.SetGlobalBuffer((__gm__ bfloat16_t*)params.auxPostPtr0);
        }
        if (params.auxPostPtr1 != nullptr) {
            gAuxPost1_.SetGlobalBuffer((__gm__ bfloat16_t*)params.auxPostPtr1);
        }
        if (params.auxPostPtr2 != nullptr) {
            gAuxPost2_.SetGlobalBuffer((__gm__ bfloat16_t*)params.auxPostPtr2);
        }
#else
        (void)gAuxDescF;
#endif
    }

    __aicore__ inline void DecodeAuxSingleCoordR72(uint32_t tileIdx, uint32_t mTiles, uint32_t nTiles,
                                                   uint32_t& mTile, uint32_t& nTile) const
    {
        mTile = 0U;
        nTile = 0U;
#if V35_NBAND_OUTER
        const bool isQkvFc1 = (auxK_ == 5376U) &&
                              (auxN_ == 21504U || auxN_ == 28672U || auxN_ == 10752U || auxN_ == 14336U);
        const bool isFc2 = (auxK_ == 14336U) && (auxN_ == 5376U);
#if V47_OPT_BNGM
        const bool isQkvN = (auxN_ == 21504U || auxN_ == 10752U);
        const bool isAo = (auxK_ == 7168U || auxK_ == 3584U) && (auxN_ == 5376U);
        if (isQkvFc1 || isFc2 || isAo) {
#ifndef R69_M2_CFG
#define R69_M2_CFG 0
#endif
            constexpr uint32_t aoBN = static_cast<uint32_t>(V47_AO_BN);
            constexpr uint32_t aoGM = static_cast<uint32_t>(V47_AO_GM);
            constexpr uint32_t qkvBN = static_cast<uint32_t>(V47_QKV_BN);
            constexpr uint32_t qkvGM = static_cast<uint32_t>(V47_QKV_GM);
            constexpr uint32_t fc1BN = static_cast<uint32_t>(V47_FC1_BN);
            constexpr uint32_t fc1GM = static_cast<uint32_t>(V47_FC1_GM);
            constexpr uint32_t fc2BN = static_cast<uint32_t>(V47_FC2_BN);
            constexpr uint32_t fc2GM = static_cast<uint32_t>(V47_FC2_GM);
            const uint32_t oldBN = isAo ? aoBN : (isFc2 ? fc2BN : ((auxMode_ == 1U) ? 12U : (isQkvN ? qkvBN : ((mTiles <= 48U) ? 7U : fc1BN))));
            const uint32_t oldGM = isAo ? aoGM : (isFc2 ? fc2GM : ((auxMode_ == 1U) ? 5U : (isQkvN ? qkvGM : ((mTiles <= 48U) ? 3U : fc1GM))));
            // 6.1: Mirror Part 2 R69_M2_CFG identically on Cube & Vec (`N=21504` fullProj only; `N=10752` stays 14/4)
            const bool fullProj = (isAo && auxK_ == 7168U) || isFc2 ||
                                  (auxK_ == 5376U && (auxN_ == 21504U || auxN_ == 28672U));
            const bool tuneM2 = (auxMode_ == 2U || auxMode_ == R72_AUX_MODE_POST) && fullProj;
            uint32_t BN = oldBN;
            uint32_t GM = oldGM;
            if (tuneM2) {
#if R69_M2_CFG == 1
                BN = (isAo || isFc2) ? 21U : 42U;
                GM = isAo ? 4U : 3U;
#elif R69_M2_CFG == 2
                BN = (isAo || isFc2) ? 21U : 7U;
                GM = (isAo || isQkvN) ? 4U : 3U;
#elif R69_M2_CFG == 3
                BN = 7U;
                GM = 3U;
#elif R69_M2_CFG == 4
                BN = (isAo || isFc2) ? 21U : 7U;
                GM = isAo ? 4U : 5U;
#elif R69_M2_CFG == 5
                BN = (isAo || isFc2) ? 21U : 42U;
                GM = isAo ? 4U : 5U;
#elif R69_M2_CFG == 6
                BN = isFc2 ? 11U : (isAo ? 21U : 42U);
                GM = isAo ? 4U : 5U;
#endif
            }
#else
        if (isQkvFc1 || isFc2) {
            const uint32_t BN = isFc2 ? 11U : ((mTiles <= 48U) ? 14U : 28U);
            constexpr uint32_t GM = 5U;
#endif
            const uint32_t band = tileIdx / (BN * mTiles);
            const uint32_t nBase = band * BN;
            const uint32_t w = AscendC::Std::min(BN, nTiles - nBase);
            const uint32_t u = tileIdx - band * BN * mTiles;
            const uint32_t grp = u / (GM * w);
            const uint32_t mBase = grp * GM;
            const uint32_t h = AscendC::Std::min(GM, mTiles - mBase);
            const uint32_t v = u - grp * GM * w;
            const uint32_t m = mBase + (v % h);
            mTile = (band & 1U) ? (mTiles - 1U - m) : m;
            nTile = nBase + (v / h);
        } else
#endif
        {
            constexpr uint32_t BAND_M = FA4_BF16_AUX_BM, GRP_N = FA4_BF16_AUX_GN;
            const uint32_t bandTiles = BAND_M * nTiles;
            const uint32_t bandIdx = tileIdx / bandTiles;
            const uint32_t bandM0 = bandIdx * BAND_M;
            const uint32_t h = AscendC::Std::min(BAND_M, mTiles - bandM0);
            const uint32_t u = tileIdx - bandIdx * bandTiles;
            const uint32_t nGrp = u / (h * GRP_N);
            const uint32_t nG0 = nGrp * GRP_N;
            const uint32_t w = AscendC::Std::min(GRP_N, nTiles - nG0);
            const uint32_t rem = u - nGrp * (h * GRP_N);
            mTile = bandM0 + (rem / w);
            nTile = nG0 + (rem % w);
        }
    }

    __aicore__ inline void DecodeAuxPairedCoordR72(uint32_t pairIdx, uint32_t mTiles, uint32_t nPairs,
                                                   uint32_t pairBN, uint32_t pairGM,
                                                   uint32_t& mTile, uint32_t& gTile) const
    {
        const uint32_t BN = (pairBN > 0U && pairBN <= nPairs) ? pairBN : nPairs;
        const uint32_t GM = (pairGM > 0U) ? pairGM : 5U;
        const uint32_t band = pairIdx / (BN * mTiles);
        const uint32_t nBase = band * BN;
        const uint32_t w = AscendC::Std::min(BN, nPairs - nBase);
        const uint32_t u = pairIdx - band * BN * mTiles;
        const uint32_t grp = u / (GM * w);
        const uint32_t mBase = grp * GM;
        const uint32_t h = AscendC::Std::min(GM, mTiles - mBase);
        const uint32_t v = u - grp * GM * w;
        const uint32_t m = mBase + (v % h);
        mTile = (band & 1U) ? (mTiles - 1U - m) : m;
        gTile = nBase + (v / h);
    }

#ifdef __DAV_C220_CUBE__
    // C-09 FIXED: Private unpinned panel loader immune to Part 2 R69_M2_L1PIN mutations on LoadAuxMode2Panel!
#if H3_V49_FC1_128_APIN
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
#error H3_V49_FC1_128_APIN requires H3_V49_GEMM_MTE2_COALESCE=0
#endif
    template <uint32_t PIN_IDX>
    __aicore__ inline void LoadAuxFc1Pin01(
        uint32_t l1Slot, const AuxTileDesc& d, bool skipPinA,
        const layout::RowMajor& layoutA, const layout::zN& layoutB,
        const layout::zN& layoutAInL1, const layout::zN& layoutBInL1, const layout::zN& tileB256)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TK = 256U;
        constexpr uint32_t kOff = PIN_IDX * TK;
        constexpr uint32_t pinEv = 2U + PIN_IDX;
        auto gmB = (d.useB1Fixed ? gAuxB1_ : gAuxB_)[d.bColOff + layoutB.GetOffset(MatrixCoord{kOff, 0U})];
        if (!skipPinA) {
            auto gmA = gAuxA_[d.aRowOff + layoutA.GetOffset(MatrixCoord{0U, kOff})];
            AscendC::WaitFlag<E::MTE1_MTE2>(pinEv);
            auxCopyGmToL1A_(auxFc1PinA_[PIN_IDX], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
            AscendC::SetFlag<E::MTE2_MTE1>(pinEv);
        }
        AscendC::WaitFlag<E::MTE1_MTE2>(4U + l1Slot);
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(4U + l1Slot);
    }

    template <uint32_t PIN_IDX>
    __aicore__ inline void RunAuxFc1PinKStep(
        uint32_t l1Id, uint32_t& l0Id, const AuxTileDesc& cur, bool isGateHalf,
        const layout::zZ& layoutAInL0, const layout::nZ& layoutBInL0,
        const layout::zN& layoutAInL1, const layout::zN& layoutBInL1)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t K0 = 64U;
        constexpr uint32_t pinEv = 2U + PIN_IDX;
        auto& pinBuf = auxFc1PinA_[PIN_IDX];
        #pragma unroll
        for (uint32_t kp = 0U; kp < 4U; ++kp) {
            auto l1ATile = pinBuf[layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
            auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
            AscendC::WaitFlag<E::M_MTE1>(l0Id);
            if (kp == 0U && isGateHalf) {
                AscendC::WaitFlag<E::MTE2_MTE1>(pinEv);
            }
            auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
            if (kp == 3U && !isGateHalf) {
                AscendC::SetFlag<E::MTE1_MTE2>(pinEv);
            }
#if !V46_AUX_LEAN_L0_EV
            AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
            if (kp == 0U) {
                AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
            }
            auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
            if (kp == 3U) {
                AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
            }
            AscendC::SetFlag<E::MTE1_M>(l0Id);
            AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                         (PIN_IDX == 0U && kp == 0U), 0b10);
#else
            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                         (PIN_IDX == 0U && kp == 0U), 0U);
#endif
            AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
            AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
            l0Id = 1U - l0Id;
        }
    }
#endif

#if H3_V50_QKV_L1_APIN
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
#error H3_V50_QKV_L1_APIN requires H3_V49_GEMM_MTE2_COALESCE=0
#endif
    template <uint32_t PIN_IDX>
    __aicore__ inline void LoadAuxQkvPin01(
        uint32_t l1Slot, const AuxTileDesc& d, bool skipPinA,
        const layout::RowMajor& layoutA, const layout::zN& layoutB,
        const layout::zN& layoutAInL1, const layout::zN& layoutBInL1, const layout::zN& tileB256)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TK = 256U;
        constexpr uint32_t kOff = PIN_IDX * TK;
        constexpr uint32_t pinEv = 2U + PIN_IDX;
        auto gmB = (d.useB1Fixed ? gAuxB1_ : gAuxB_)[d.bColOff + layoutB.GetOffset(MatrixCoord{kOff, 0U})];
        if (!skipPinA) {
            auto gmA = gAuxA_[d.aRowOff + layoutA.GetOffset(MatrixCoord{0U, kOff})];
            AscendC::WaitFlag<E::MTE1_MTE2>(pinEv);
            auxCopyGmToL1A_(auxQkvPinA_[PIN_IDX], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
            AscendC::SetFlag<E::MTE2_MTE1>(pinEv);
        }
        AscendC::WaitFlag<E::MTE1_MTE2>(4U + l1Slot);
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(4U + l1Slot);
    }

    template <uint32_t PIN_IDX>
    __aicore__ inline void RunAuxQkvPinKStep(
        uint32_t l1Id, uint32_t& l0Id, const AuxTileDesc& cur, bool doWaitPin, bool doSetPin,
        const layout::zZ& layoutAInL0, const layout::nZ& layoutBInL0,
        const layout::zN& layoutAInL1, const layout::zN& layoutBInL1)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t K0 = 64U;
        constexpr uint32_t pinEv = 2U + PIN_IDX;
        auto& pinBuf = auxQkvPinA_[PIN_IDX];
        #pragma unroll
        for (uint32_t kp = 0U; kp < 4U; ++kp) {
            auto l1ATile = pinBuf[layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
            auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
            AscendC::WaitFlag<E::M_MTE1>(l0Id);
            if (kp == 0U && doWaitPin) {
                AscendC::WaitFlag<E::MTE2_MTE1>(pinEv);
            }
            auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
            if (kp == 3U && doSetPin) {
                AscendC::SetFlag<E::MTE1_MTE2>(pinEv);
            }
#if !V46_AUX_LEAN_L0_EV
            AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
            if (kp == 0U) {
                AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
            }
            auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
            if (kp == 3U) {
                AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
            }
            AscendC::SetFlag<E::MTE1_M>(l0Id);
            AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                         (PIN_IDX == 0U && kp == 0U), 0b10);
#else
            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                         (PIN_IDX == 0U && kp == 0U), 0U);
#endif
            AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
            AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
            l0Id = 1U - l0Id;
        }
    }
#endif

    template <uint32_t K_TILES, bool K_SPLIT>
    __aicore__ inline void LoadAuxMode2PanelR72(
        uint32_t l1Slot, const AuxTileDesc& d, uint32_t kIdx,
        const layout::RowMajor& layoutA, const layout::zN& layoutB,
        const layout::zN& layoutAInL1, const layout::zN& layoutBInL1, const layout::zN& tileB256)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TK = 256U;
        constexpr uint32_t K_HALF = K_SPLIT ? (K_TILES >> 1U) : K_TILES;
        const uint32_t kOff = kIdx * TK;
        auto gmA = gAuxA_[d.aRowOff + layoutA.GetOffset(MatrixCoord{0U, kOff})];
        auto gmB = (K_SPLIT && kIdx >= K_HALF)
                       ? gAuxB1_[d.bColOff + layoutB.GetOffset(MatrixCoord{(kIdx - K_HALF) * TK, 0U})]
                       : (d.useB1Fixed ? gAuxB1_ : gAuxB_)[d.bColOff + layoutB.GetOffset(MatrixCoord{kOff, 0U})];
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
        AscendC::WaitFlag<E::MTE1_MTE2>(l1Slot);
        auxCopyGmToL1A_(auxL1A_[l1Slot], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(l1Slot);
#else
        AscendC::WaitFlag<E::MTE1_MTE2>(l1Slot);
        auxCopyGmToL1A_(auxL1A_[l1Slot], gmA, layoutAInL1, layoutA.GetTileLayout(MakeCoord(d.mAct, TK)));
        AscendC::SetFlag<E::MTE2_MTE1>(l1Slot);
        AscendC::WaitFlag<E::MTE1_MTE2>(4U + l1Slot);
        auxCopyGmToL1B_(auxL1B_[l1Slot], gmB, layoutBInL1, tileB256);
        AscendC::SetFlag<E::MTE2_MTE1>(4U + l1Slot);
#endif
    }

    __aicore__ inline AuxTileDesc MakeAuxDescFromCoordR72(
        uint32_t mTile, uint32_t nTile, uint32_t nTiles,
        const layout::RowMajor& layoutA, const layout::zN& layoutB, const layout::RowMajor& layoutC) const
    {
        constexpr uint32_t TM = 128U, TN = 256U;
        const uint32_t m0 = mTile * TM, n0 = nTile * TN;
        const uint32_t mAct = AscendC::Std::min(TM, auxM_ - m0);
        const uint32_t nAct = AscendC::Std::min(TN, auxN_ - n0);
        uint32_t bN0 = n0;
        bool useB1Fixed = false;
        if (auxSplit_ == 2U || auxSplit_ == 3U) {
            const uint32_t halfSecTiles = nTiles / (2U * auxSplit_);
            const uint32_t secStride = 2U * halfSecTiles;
            const uint32_t sec = nTile / secStride;
            const uint32_t inSec = nTile - sec * secStride;
            useB1Fixed = (inSec >= halfSecTiles);
            const uint32_t localNTile = sec * halfSecTiles + (useB1Fixed ? (inSec - halfSecTiles) : inSec);
            bN0 = localNTile * TN;
        }
        return AuxTileDesc{
            mAct, nAct, RoundUp(mAct, 16U), RoundUp(nAct, 16U),
            layoutA.GetOffset(MatrixCoord{m0, 0U}),
            layoutB.GetOffset(MatrixCoord{0U, bN0}),
            layoutC.GetOffset(MatrixCoord{m0, n0}),
            useB1Fixed,
        };
    }

    template <uint32_t K_TILES, bool K_SPLIT>
    __aicore__ __attribute__((noinline)) void RunAuxMode2FixedKRingSingle(
        uint32_t core, uint32_t cores, uint32_t mTiles, uint32_t nTiles)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TM = 128U, TN = 256U, TK = 256U, K0 = 64U;
        const uint32_t auxTotal = mTiles * nTiles;
        if (core >= auxTotal) {
            return;
        }
        const uint32_t myTickets = 1U + (auxTotal - 1U - core) / cores;
        const layout::RowMajor layoutA(auxM_, auxK_);
        const uint32_t bRows = K_SPLIT ? (auxK_ >> 1U) : auxK_;
        const uint32_t bCols = (auxSplit_ >= 2U) ? (auxN_ >> 1U) : auxN_;
        const auto layoutB = layout::zN::template MakeLayout<bfloat16_t>(bRows, bCols);
        const layout::RowMajor layoutC(auxM_, auxN_);
        const layout::RowMajor layoutRing(TM, TN);
        const auto layoutAInL1 = layout::zN::template MakeLayout<bfloat16_t>(TM, TK);
        const auto layoutBInL1 = layout::zN::template MakeLayout<bfloat16_t>(TK, TN);
        const auto tileB256 = layoutB.GetTileLayout(MakeCoord(TK, TN));
#if V35_AUX_MODE2_UF_ONLY && defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
        const bool ufOnly = ((auxM_ % 64U) == 0U) && ((auxN_ % 256U) == 0U);
#else
        constexpr bool ufOnly = false;
#endif
        Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
        Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};

        uint32_t l1Id = 0U, l0Id = 0U;
        uint32_t m0t = 0U, n0t = 0U;
        DecodeAuxSingleCoordR72(core, mTiles, nTiles, m0t, n0t);
        AuxTileDesc cur = MakeAuxDescFromCoordR72(m0t, n0t, nTiles, layoutA, layoutB, layoutC);
#if H3_V50_QKV_L1_APIN
        constexpr bool QKV_PIN_EN = (!K_SPLIT && K_TILES == 21U);
        bool aPinned = false;
        if constexpr (QKV_PIN_EN) {
            LoadAuxQkvPin01<0U>(0U, cur, false, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
        } else {
            LoadAuxMode2PanelR72<K_TILES, K_SPLIT>(0U, cur, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
        }
#else
        LoadAuxMode2PanelR72<K_TILES, K_SPLIT>(0U, cur, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
#endif

        for (uint32_t j = 0U; j < myTickets; ++j) {
            const uint32_t slot = j & 1U;
            if (j >= 2U) {
                Arch::CrossCoreWaitFlag(retired[slot]);
            }
            const bool hasNext = (j + 1U < myTickets);
            AuxTileDesc nxt{};
            if (hasNext) {
                uint32_t mnt = 0U, nnt = 0U;
                DecodeAuxSingleCoordR72(core + (j + 1U) * cores, mTiles, nTiles, mnt, nnt);
                nxt = MakeAuxDescFromCoordR72(mnt, nnt, nTiles, layoutA, layoutB, layoutC);
            }
            const auto layoutAInL0 = layout::zZ::template MakeLayout<bfloat16_t>(cur.mRnd, K0);
            const auto layoutBInL0 = layout::nZ::template MakeLayout<bfloat16_t>(K0, cur.nRnd);
            const auto layoutInL0C = layout::zN::MakeLayoutInL0C(MakeCoord(cur.mRnd, cur.nRnd));
            // L2-cached per-AIC double-buffered ring (NO h3_try_disable_l2_cache!)
            auto gmRing = gAuxRing_[(static_cast<uint64_t>(core) * 2ULL + slot) * 32768ULL];

            if (!ufOnly) {
                AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
            }
#if H3_V50_QKV_L1_APIN
            if constexpr (QKV_PIN_EN) {
                const bool keepPin = hasNext && (nxt.aRowOff == cur.aRowOff) && (nxt.mAct == cur.mAct);
                const bool doWaitPin = !aPinned;
                const bool doSetPin = !keepPin;
                // Peeled kLoop = 0 (reads pinA[0], prefetches k=1 into pinA[1])
                {
                    const uint32_t l1Next0 = 1U - l1Id;
                    LoadAuxQkvPin01<1U>(l1Next0, cur, aPinned, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    RunAuxQkvPinKStep<0U>(l1Id, l0Id, cur, doWaitPin, doSetPin, layoutAInL0, layoutBInL0, layoutAInL1, layoutBInL1);
                    l1Id = l1Next0;
                }
                // Peeled kLoop = 1 (reads pinA[1], prefetches k=2 into normal auxL1A_)
                {
                    const uint32_t l1Next1 = 1U - l1Id;
                    LoadAuxMode2PanelR72<K_TILES, false>(l1Next1, cur, 2U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    RunAuxQkvPinKStep<1U>(l1Id, l0Id, cur, doWaitPin, doSetPin, layoutAInL0, layoutBInL0, layoutAInL1, layoutBInL1);
                    l1Id = l1Next1;
                }
                // Zero-branch steady-state loop kLoop = 2..20 (90.5% of MACs, compile-time initC=false)
                for (uint32_t kLoop = 2U; kLoop < K_TILES; ++kLoop) {
                    const uint32_t l1Next = 1U - l1Id;
                    if (kLoop + 1U < K_TILES) {
                        LoadAuxMode2PanelR72<K_TILES, false>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    } else if (hasNext) {
                        LoadAuxQkvPin01<0U>(l1Next, nxt, keepPin, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    }
                    #pragma unroll
                    for (uint32_t kp = 0U; kp < 4U; ++kp) {
                        auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
                        auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
                        AscendC::WaitFlag<E::M_MTE1>(l0Id);
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                        }
                        auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                        }
#if !V46_AUX_LEAN_L0_EV
                        AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                        }
                        auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                        }
                        AscendC::SetFlag<E::MTE1_M>(l0Id);
                        AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                        const uint8_t auxUf = ((kLoop + 1U == K_TILES) && (kp == 3U)) ? 0b11 : 0b10;
                        auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, auxUf);
#else
                        auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, 0U);
#endif
                        AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
                        AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
                        l0Id = 1U - l0Id;
                    }
                    l1Id = l1Next;
                }
                aPinned = keepPin;
            } else
#endif
            for (uint32_t kLoop = 0U; kLoop < K_TILES; ++kLoop) {
                const uint32_t l1Next = 1U - l1Id;
                if (kLoop + 1U < K_TILES) {
                    LoadAuxMode2PanelR72<K_TILES, K_SPLIT>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                } else if (hasNext) {
                    LoadAuxMode2PanelR72<K_TILES, K_SPLIT>(l1Next, nxt, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                }
                #pragma unroll
                for (uint32_t kp = 0U; kp < 4U; ++kp) {
                    auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
                    auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
                    AscendC::WaitFlag<E::M_MTE1>(l0Id);
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
#if !V46_AUX_LEAN_L0_EV
                    AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                    if (kp == 0U) {
                        AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                    }
                    auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                    auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                    if (kp == 3U) {
                        AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                    }
#else
                    if (kp == 0U) {
                        AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                    }
                    auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                    if (kp == 3U) {
                        AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                    }
#if !V46_AUX_LEAN_L0_EV
                    AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                    if (kp == 0U) {
                        AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                    }
                    auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                    if (kp == 3U) {
                        AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                    }
#endif
                    AscendC::SetFlag<E::MTE1_M>(l0Id);
                    AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                    const uint8_t auxUf = ((kLoop + 1U == K_TILES) && (kp == 3U)) ? 0b11 : 0b10;
                    auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                 (kLoop == 0U && kp == 0U), auxUf);
#else
                    auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                 (kLoop == 0U && kp == 0U), 0U);
#endif
                    AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
                    AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
                    l0Id = 1U - l0Id;
                }
                l1Id = l1Next;
            }
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
            auxCopyL0CToGm_(gmRing, auxL0C_, layoutRing.GetTileLayout(MakeCoord(cur.mAct, TN)), layoutInL0C, 0b11);
#else
            AscendC::SetFlag<E::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<E::M_FIX>(EVENT_ID0);
            auxCopyL0CToGm_(gmRing, auxL0C_, layoutRing.GetTileLayout(MakeCoord(cur.mAct, TN)), layoutInL0C, 0U);
#endif
            if (!ufOnly) {
                AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(ready[slot]);
            cur = nxt;
        }
    }

    template <uint32_t K_TILES, bool USE_BT = false>
    __aicore__ __attribute__((noinline)) void RunAuxMode2FixedKRingPairedFc1(
        uint32_t core, uint32_t cores, uint32_t mTiles, uint32_t nTiles)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TM = 128U, TN = 256U, TK = 256U, K0 = 64U;
        const uint32_t nPairs = nTiles >> 1U;
        const uint32_t pairTotal = mTiles * nPairs;
        if (core >= pairTotal) {
            return;
        }
        const uint32_t myTickets = 1U + (pairTotal - 1U - core) / cores;
        const uint32_t pairBN = (auxPostFlags_ >> 2U) & 0x3FU;
        const uint32_t pairGM = (auxPostFlags_ >> 8U) & 0x3FU;
        const layout::RowMajor layoutA(auxM_, auxK_);
        const uint32_t bCols = (auxSplit_ >= 2U) ? (auxN_ >> 1U) : auxN_;
        const auto layoutB = layout::zN::template MakeLayout<bfloat16_t>(auxK_, bCols);
        const layout::RowMajor layoutC(auxM_, auxN_);
        const layout::RowMajor layoutRing(TM, TN);
        const auto layoutAInL1 = layout::zN::template MakeLayout<bfloat16_t>(TM, TK);
        const auto layoutBInL1 = layout::zN::template MakeLayout<bfloat16_t>(TK, TN);
        const auto tileB256 = layoutB.GetTileLayout(MakeCoord(TK, TN));
#if V35_AUX_MODE2_UF_ONLY && defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
        const bool ufOnly = ((auxM_ % 64U) == 0U) && ((auxN_ % 256U) == 0U);
#else
        constexpr bool ufOnly = false;
#endif
        Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
        Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};

        if constexpr (USE_BT) {
            // Load all 8,192 FP32 biases (32 KiB) ONCE into L1 [448K..480K) (disjoint from auxL1A/B [64K..448K))!
            // Note: Init (L576) already sets M_MTE1(EVENT_ID6) and Cleanup (L1105) drains it -> exact 1-token balance!
            AscendC::DataCopy(auxL1Bias_, gAuxBiasF32_, AscendC::DataCopyParams(1U, static_cast<uint16_t>(auxN_ / 8U), 0U, 0U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID6);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID6);
        }
        uint32_t l1Id = 0U, l0Id = 0U;
        uint32_t m0t = 0U, g0t = 0U;
        DecodeAuxPairedCoordR72(core, mTiles, nPairs, pairBN, pairGM, m0t, g0t);
        uint32_t curG = g0t;
        AuxTileDesc curGate = MakeAuxDescFromCoordR72(m0t, g0t, nTiles, layoutA, layoutB, layoutC);
        AuxTileDesc curUp = MakeAuxDescFromCoordR72(m0t, g0t + nPairs, nTiles, layoutA, layoutB, layoutC);
#if H3_V49_FC1_128_APIN
        if constexpr (!USE_BT && K_TILES == 21U) {
            LoadAuxFc1Pin01<0U>(0U, curGate, false, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
        } else {
            LoadAuxMode2PanelR72<K_TILES, false>(0U, curGate, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
        }
#else
        LoadAuxMode2PanelR72<K_TILES, false>(0U, curGate, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
#endif

        for (uint32_t j = 0U; j < myTickets; ++j) {
            const uint32_t slot = j & 1U;
            if (j >= 2U) {
                Arch::CrossCoreWaitFlag(retired[slot]);
            }
            const bool hasNext = (j + 1U < myTickets);
            AuxTileDesc nxtGate{}, nxtUp{};
            uint32_t nxtG = 0U;
            if (hasNext) {
                uint32_t mnt = 0U, gnt = 0U;
                DecodeAuxPairedCoordR72(core + (j + 1U) * cores, mTiles, nPairs, pairBN, pairGM, mnt, gnt);
                nxtG = gnt;
                nxtGate = MakeAuxDescFromCoordR72(mnt, gnt, nTiles, layoutA, layoutB, layoutC);
                nxtUp = MakeAuxDescFromCoordR72(mnt, gnt + nPairs, nTiles, layoutA, layoutB, layoutC);
            }
            const uint64_t ringBase = (static_cast<uint64_t>(core) * 2ULL + slot) * 65536ULL;
            for (uint32_t half = 0U; half < 2U; ++half) {
                const AuxTileDesc& cur = (half == 0U) ? curGate : curUp;
                const bool hasPref = (half == 0U) || hasNext;
                const AuxTileDesc& prefDesc = (half == 0U) ? curUp : nxtGate;
                const auto layoutAInL0 = layout::zZ::template MakeLayout<bfloat16_t>(cur.mRnd, K0);
                const auto layoutBInL0 = layout::nZ::template MakeLayout<bfloat16_t>(K0, cur.nRnd);
                const auto layoutInL0C = layout::zN::MakeLayoutInL0C(MakeCoord(cur.mRnd, cur.nRnd));
                auto gmRing = gAuxRing_[ringBase + static_cast<uint64_t>(half) * 32768ULL];

                if (!ufOnly) {
                    AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
                    AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
                }
#if H3_V49_FC1_128_APIN
                if constexpr (!USE_BT && K_TILES == 21U) {
                    const bool isGateHalf = (half == 0U);
                    // Peeled kLoop = 0 (reads pinA[0], prefetches k=1 into pinA[1])
                    {
                        const uint32_t l1Next0 = 1U - l1Id;
                        LoadAuxFc1Pin01<1U>(l1Next0, cur, !isGateHalf, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                        RunAuxFc1PinKStep<0U>(l1Id, l0Id, cur, isGateHalf, layoutAInL0, layoutBInL0, layoutAInL1, layoutBInL1);
                        l1Id = l1Next0;
                    }
                    // Peeled kLoop = 1 (reads pinA[1], prefetches k=2 into normal auxL1A_)
                    {
                        const uint32_t l1Next1 = 1U - l1Id;
                        LoadAuxMode2PanelR72<K_TILES, false>(l1Next1, cur, 2U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                        RunAuxFc1PinKStep<1U>(l1Id, l0Id, cur, isGateHalf, layoutAInL0, layoutBInL0, layoutAInL1, layoutBInL1);
                        l1Id = l1Next1;
                    }
                    // Zero-branch steady-state loop kLoop = 2..20 (90.5% of MACs, compile-time initC=false)
                    for (uint32_t kLoop = 2U; kLoop < K_TILES; ++kLoop) {
                        const uint32_t l1Next = 1U - l1Id;
                        if (kLoop + 1U < K_TILES) {
                            LoadAuxMode2PanelR72<K_TILES, false>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                        } else if (hasPref) {
                            LoadAuxFc1Pin01<0U>(l1Next, prefDesc, isGateHalf, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                        }
                        #pragma unroll
                        for (uint32_t kp = 0U; kp < 4U; ++kp) {
                            auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
                            auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
                            AscendC::WaitFlag<E::M_MTE1>(l0Id);
                            if (kp == 0U) {
                                AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                            }
                            auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                            if (kp == 3U) {
                                AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                            }
#if !V46_AUX_LEAN_L0_EV
                            AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                            if (kp == 0U) {
                                AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                            }
                            auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                            if (kp == 3U) {
                                AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                            }
                            AscendC::SetFlag<E::MTE1_M>(l0Id);
                            AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                            const uint8_t auxUf = ((kLoop + 1U == K_TILES) && (kp == 3U)) ? 0b11 : 0b10;
                            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, auxUf);
#else
                            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, 0U);
#endif
                            AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
                            AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
                            l0Id = 1U - l0Id;
                        }
                        l1Id = l1Next;
                    }
                } else
#endif
                for (uint32_t kLoop = 0U; kLoop < K_TILES; ++kLoop) {
                    const uint32_t l1Next = 1U - l1Id;
                    if (kLoop + 1U < K_TILES) {
                        LoadAuxMode2PanelR72<K_TILES, false>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    } else if (hasPref) {
                        LoadAuxMode2PanelR72<K_TILES, false>(l1Next, prefDesc, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    }
                    #pragma unroll
                    for (uint32_t kp = 0U; kp < 4U; ++kp) {
                        auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
                        auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
                        AscendC::WaitFlag<E::M_MTE1>(l0Id);
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
#if !V46_AUX_LEAN_L0_EV
                        AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                        }
                        auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                        auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                        }
#else
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                        }
                        auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                        }
#if !V46_AUX_LEAN_L0_EV
                        AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                        }
                        auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                        }
#endif
                        if constexpr (USE_BT) {
                            if (kLoop == 0U && kp == 0U) {
                                const uint32_t biasOff = (curG + half * nPairs) * TN;
                                AscendC::WaitFlag<E::M_MTE1>(EVENT_ID6);
                                AscendC::DataCopy(auxL0Bias_, auxL1Bias_[biasOff], AscendC::DataCopyParams(1U, 16U, 0U, 0U));
                            }
                        }
                        AscendC::SetFlag<E::MTE1_M>(l0Id);
                        AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                        const uint8_t auxUf = ((kLoop + 1U == K_TILES) && (kp == 3U)) ? 0b11 : 0b10;
                        if constexpr (USE_BT) {
                            if (kLoop == 0U && kp == 0U) {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], auxL0Bias_, cur.mRnd, cur.nRnd, K0, true, auxUf);
                                AscendC::SetFlag<E::M_MTE1>(EVENT_ID6);
                            } else {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, auxUf);
                            }
                        } else {
                            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                         (kLoop == 0U && kp == 0U), auxUf);
                        }
#else
                        if constexpr (USE_BT) {
                            if (kLoop == 0U && kp == 0U) {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], auxL0Bias_, cur.mRnd, cur.nRnd, K0, true, 0U);
                                AscendC::SetFlag<E::M_MTE1>(EVENT_ID6);
                            } else {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, 0U);
                            }
                        } else {
                            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                         (kLoop == 0U && kp == 0U), 0U);
                        }
#endif
                        AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
                        AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
                        l0Id = 1U - l0Id;
                    }
                    l1Id = l1Next;
                }
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                auxCopyL0CToGm_(gmRing, auxL0C_, layoutRing.GetTileLayout(MakeCoord(cur.mAct, TN)), layoutInL0C, 0b11);
#else
                AscendC::SetFlag<E::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<E::M_FIX>(EVENT_ID0);
                auxCopyL0CToGm_(gmRing, auxL0C_, layoutRing.GetTileLayout(MakeCoord(cur.mAct, TN)), layoutInL0C, 0U);
#endif
                if (!ufOnly) {
                    AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                    AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
                }
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(ready[slot]);
            curGate = nxtGate;
            curUp = nxtUp;
            curG = nxtG;
        }
    }

    template <uint32_t K_TILES, bool USE_BT = false>
    __aicore__ __attribute__((noinline)) void RunAuxMode2FixedKRingVae1024(
        uint32_t core, uint32_t cores, uint32_t mTiles)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t TM = 128U, TN = 256U, TK = 256U, K0 = 64U, NTILES = 4U;
        if (core >= mTiles) {
            return;
        }
        const uint32_t myTickets = 1U + (mTiles - 1U - core) / cores;
        const layout::RowMajor layoutA(auxM_, auxK_);
        const auto layoutB = layout::zN::template MakeLayout<bfloat16_t>(auxK_, auxN_);
        const layout::RowMajor layoutC(auxM_, auxN_);
        const layout::RowMajor layoutRing(TM, TN);
        const auto layoutAInL1 = layout::zN::template MakeLayout<bfloat16_t>(TM, TK);
        const auto layoutBInL1 = layout::zN::template MakeLayout<bfloat16_t>(TK, TN);
        const auto tileB256 = layoutB.GetTileLayout(MakeCoord(TK, TN));
#if V35_AUX_MODE2_UF_ONLY && defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
        const bool ufOnly = ((auxM_ % 64U) == 0U);
#else
        constexpr bool ufOnly = false;
#endif
        Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
        Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};

        if constexpr (USE_BT) {
            AscendC::DataCopy(auxL1Bias_, gAuxBiasF32_, AscendC::DataCopyParams(1U, static_cast<uint16_t>(auxN_ / 8U), 0U, 0U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID6);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID6);
        }
        uint32_t l1Id = 0U, l0Id = 0U;
        AuxTileDesc cur = MakeAuxDescFromCoordR72(core, 0U, NTILES, layoutA, layoutB, layoutC);
        LoadAuxMode2PanelR72<K_TILES, false>(0U, cur, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);

        for (uint32_t j = 0U; j < myTickets; ++j) {
            const uint32_t slot = j & 1U;
            if (j >= 2U) {
                Arch::CrossCoreWaitFlag(retired[slot]);
            }
            const uint32_t mTile = core + j * cores;
            const bool hasNextM = (j + 1U < myTickets);
            const uint32_t nextMTile = core + (j + 1U) * cores;
            const uint64_t ringBase = (static_cast<uint64_t>(core) * 2ULL + slot) * 131072ULL;

            for (uint32_t nt = 0U; nt < NTILES; ++nt) {
                const bool hasPref = (nt + 1U < NTILES) || hasNextM;
                AuxTileDesc prefDesc{};
                if (nt + 1U < NTILES) {
                    prefDesc = MakeAuxDescFromCoordR72(mTile, nt + 1U, NTILES, layoutA, layoutB, layoutC);
                } else if (hasNextM) {
                    prefDesc = MakeAuxDescFromCoordR72(nextMTile, 0U, NTILES, layoutA, layoutB, layoutC);
                }
                const auto layoutAInL0 = layout::zZ::template MakeLayout<bfloat16_t>(cur.mRnd, K0);
                const auto layoutBInL0 = layout::nZ::template MakeLayout<bfloat16_t>(K0, cur.nRnd);
                const auto layoutInL0C = layout::zN::MakeLayoutInL0C(MakeCoord(cur.mRnd, cur.nRnd));
                // 100% contiguous LayoutC(mAct, 256, 256) per panel (ZERO strided Fixpipe cliff!)
                auto gmRing = gAuxRing_[ringBase + static_cast<uint64_t>(nt) * 32768ULL];

                if (!ufOnly) {
                    AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
                    AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
                }
                for (uint32_t kLoop = 0U; kLoop < K_TILES; ++kLoop) {
                    const uint32_t l1Next = 1U - l1Id;
                    if (kLoop + 1U < K_TILES) {
                        LoadAuxMode2PanelR72<K_TILES, false>(l1Next, cur, kLoop + 1U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    } else if (hasPref) {
                        LoadAuxMode2PanelR72<K_TILES, false>(l1Next, prefDesc, 0U, layoutA, layoutB, layoutAInL1, layoutBInL1, tileB256);
                    }
                    #pragma unroll
                    for (uint32_t kp = 0U; kp < 4U; ++kp) {
                        auto l1ATile = auxL1A_[l1Id][layoutAInL1.GetOffset(MatrixCoord{0U, kp * K0})];
                        auto l1BTile = auxL1B_[l1Id][layoutBInL1.GetOffset(MatrixCoord{kp * K0, 0U})];
                        AscendC::WaitFlag<E::M_MTE1>(l0Id);
#if defined(H3_V49_GEMM_MTE2_COALESCE) && H3_V49_GEMM_MTE2_COALESCE
#if !V46_AUX_LEAN_L0_EV
                        AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                        }
                        auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                        auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                        }
#else
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(l1Id);
                        }
                        auxCopyL1ToL0A_(auxL0A_[l0Id], l1ATile, layoutAInL0, layoutAInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(l1Id);
                        }
#if !V46_AUX_LEAN_L0_EV
                        AscendC::WaitFlag<E::M_MTE1>(2U + l0Id);
#endif
                        if (kp == 0U) {
                            AscendC::WaitFlag<E::MTE2_MTE1>(4U + l1Id);
                        }
                        auxCopyL1ToL0B_(auxL0B_[l0Id], l1BTile, layoutBInL0, layoutBInL1);
                        if (kp == 3U) {
                            AscendC::SetFlag<E::MTE1_MTE2>(4U + l1Id);
                        }
#endif
                        if constexpr (USE_BT) {
                            if (kLoop == 0U && kp == 0U) {
                                const uint32_t biasOff = nt * TN;
                                AscendC::WaitFlag<E::M_MTE1>(EVENT_ID6);
                                AscendC::DataCopy(auxL0Bias_, auxL1Bias_[biasOff], AscendC::DataCopyParams(1U, 16U, 0U, 0U));
                            }
                        }
                        AscendC::SetFlag<E::MTE1_M>(l0Id);
                        AscendC::WaitFlag<E::MTE1_M>(l0Id);
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                        const uint8_t auxUf = ((kLoop + 1U == K_TILES) && (kp == 3U)) ? 0b11 : 0b10;
                        if constexpr (USE_BT) {
                            if (kLoop == 0U && kp == 0U) {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], auxL0Bias_, cur.mRnd, cur.nRnd, K0, true, auxUf);
                                AscendC::SetFlag<E::M_MTE1>(EVENT_ID6);
                            } else {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, auxUf);
                            }
                        } else {
                            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                         (kLoop == 0U && kp == 0U), auxUf);
                        }
#else
                        if constexpr (USE_BT) {
                            if (kLoop == 0U && kp == 0U) {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], auxL0Bias_, cur.mRnd, cur.nRnd, K0, true, 0U);
                                AscendC::SetFlag<E::M_MTE1>(EVENT_ID6);
                            } else {
                                auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0, false, 0U);
                            }
                        } else {
                            auxTileMmad_(auxL0C_, auxL0A_[l0Id], auxL0B_[l0Id], cur.mRnd, cur.nRnd, K0,
                                         (kLoop == 0U && kp == 0U), 0U);
                        }
#endif
                        AscendC::SetFlag<E::M_MTE1>(l0Id);
#if !V46_AUX_LEAN_L0_EV
                        AscendC::SetFlag<E::M_MTE1>(2U + l0Id);
#endif
                        l0Id = 1U - l0Id;
                    }
                    l1Id = l1Next;
                }
#if defined(FA4_BF16_AUX_UF) && FA4_BF16_AUX_UF
                auxCopyL0CToGm_(gmRing, auxL0C_, layoutRing.GetTileLayout(MakeCoord(cur.mAct, TN)), layoutInL0C, 0b11);
#else
                AscendC::SetFlag<E::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<E::M_FIX>(EVENT_ID0);
                auxCopyL0CToGm_(gmRing, auxL0C_, layoutRing.GetTileLayout(MakeCoord(cur.mAct, TN)), layoutInL0C, 0U);
#endif
                if (!ufOnly) {
                    AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                    AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
                }
                if (hasPref) {
                    cur = prefDesc;
                }
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(ready[slot]);
        }
    }

#endif

#ifdef __DAV_C220_VEC__
    static __aicore__ inline void R72ExactRsqrt(
        AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& x,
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

    __aicore__ __attribute__((noinline)) void RunAuxMode2AivRingIdentity(
        uint32_t core, uint32_t cores, uint32_t mTiles, uint32_t nTiles)
    {
        using E = AscendC::HardEvent;
        const uint32_t lane = AscendC::GetSubBlockIdx();
        const uint32_t auxTotal = mTiles * nTiles;
        if (core >= auxTotal) {
            return;
        }
        const uint32_t myTickets = 1U + (auxTotal - 1U - core) / cores;
        auto buf0 = resource.ubBuf.template GetBufferByByte<bfloat16_t>(0U);
        auto buf1 = resource.ubBuf.template GetBufferByByte<bfloat16_t>(32768U);
        Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
        Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};
        const uint16_t dstStride = static_cast<uint16_t>((auxN_ - 256U) / 16U);
        detail::h3_try_disable_l2_cache(gAuxPostOut_);

        for (uint32_t j = 0U; j < myTickets; ++j) {
            const uint32_t slot = j & 1U;
            Arch::CrossCoreWaitFlag(ready[slot]);
            uint32_t mTile = 0U, nTile = 0U;
            DecodeAuxSingleCoordR72(core + j * cores, mTiles, nTiles, mTile, nTile);
            const uint32_t row0 = mTile * 128U + lane * 64U;
            const uint32_t valid = (row0 < auxM_) ? AscendC::Std::min(64U, auxM_ - row0) : 0U;
            auto ringSlot = gAuxRing_[(static_cast<uint64_t>(core) * 2ULL + slot) * 32768ULL];
            auto ub = (slot == 0U) ? buf0 : buf1;
            if (valid > 0U) {
                AscendC::WaitFlag<E::MTE3_MTE2>(slot == 0U ? EVENT_ID0 : EVENT_ID2);
                AscendC::DataCopy(ub, ringSlot[static_cast<uint64_t>(lane) * 64ULL * 256ULL], valid * 256U);
                AscendC::SetFlag<E::MTE2_MTE3>(slot == 0U ? EVENT_ID0 : EVENT_ID2);
            }
            if (j + 2U < myTickets) {
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
            }
            if (valid > 0U) {
                AscendC::WaitFlag<E::MTE2_MTE3>(slot == 0U ? EVENT_ID0 : EVENT_ID2);
                AscendC::DataCopyParams outP{static_cast<uint16_t>(valid), 16U, 0U, dstStride};
                AscendC::DataCopy(gAuxPostOut_[static_cast<uint64_t>(row0) * auxN_ + static_cast<uint64_t>(nTile) * 256ULL], ub, outP);
                AscendC::SetFlag<E::MTE3_MTE2>(slot == 0U ? EVENT_ID0 : EVENT_ID2);
            }
        }
    }


#if R118_CERT_ENABLE
    // [V48_R118_DEVICE_HELPERS]
    // Dedicated 64 KiB R118CertBuffer layout (all offsets 32B/512B aligned, disjoint writers):
    //   [0,    64)    Header (16 x u32): written ONLY by R118ReduceHeads
    //                 [0..1]=safeHeadMask, [2..3]=nonFiniteHeadMask, [4]=statusFlags,
    //                 [5]=numHeads, [6]=expectedProducers, [7]=actualDone, [8]=safeCount,
    //                 [9]=unsafeCount, [10]=reducedGen, [11]=seqLen
    //   [64,   384)   Host Threshold Config (80 x u32): read-only on device
    //                 [16..79]=float prodSqThresh[64], [80]=0x52313138U, [81]=threshSeqLen,
    //                 [82]=threshNumHeads, [83]=csM1Bits
    //   [512,  1408)  Per-head diagnostics (56 x 4 x u32 = 896 B): written ONLY by R118ReduceHeads
    //   [1536, 3584)  Producer doneFlags (64 x 8 x u32 = 2048 B): AIV bid writes doneFlags[bid][0] = gen
    //   [4096, 61440) Per-AIV partials (64 x 56 x 4 x u32 = 57344 B): AIV bid writes row bid once
    static constexpr uint32_t R118_THRESH_MAGIC = 0x52313138U;
    static constexpr uint32_t R118_FLAG_NONFINITE = 1U;
    static constexpr uint32_t R118_FLAG_HUGE_MAG = 2U;
    static constexpr uint32_t R118_FLAG_INCOMPLETE_COV = 4U;

    static constexpr uint32_t R118_OFF_HDR_U32 = 0U;
    static constexpr uint32_t R118_OFF_THRESH_U32 = 16U;
    static constexpr uint32_t R118_OFF_DIAG_U32 = 128U;
    static constexpr uint32_t R118_OFF_DONE_U32 = 384U;
    static constexpr uint32_t R118_OFF_PART_U32 = 1024U;
    static constexpr uint32_t R118_MAX_HEADS = 56U;
    static constexpr uint32_t R118_MAX_PRODUCERS = 64U;
    static constexpr uint32_t R118_ROW_U32 = R118_MAX_HEADS * 4U; // 224 u32 = 896 B

    static __aicore__ inline uint32_t R118FloatToBits(float f)
    {
        uint32_t u = 0U;
        __builtin_memcpy(&u, &f, sizeof(u));
        return u;
    }

    static __aicore__ inline float R118BitsToFloat(uint32_t u)
    {
        float f = 0.0f;
        __builtin_memcpy(&f, &u, sizeof(f));
        return f;
    }

    static __aicore__ inline bool R118BitsFiniteNonNeg(uint32_t u)
    {
        return ((u & 0x80000000U) == 0U) && (((u >> 23U) & 0xFFU) < 0xFFU);
    }

    static __aicore__ inline uint32_t R118VBucket(float vAbsMax)
    {
        const uint32_t bits = R118FloatToBits(vAbsMax);
        const uint32_t exp = (bits >> 23U) & 0xFFU;
        const uint32_t mant = bits & 0x7FFFFFU;
        if (exp < 127U) {
            return 0U;
        }
        const uint32_t e = (exp - 127U) + ((mant != 0U) ? 1U : 0U);
        return (e < 63U) ? e : 63U;
    }

#ifdef __DAV_C220_VEC__
    // Runs on AIV inside RunAuxMode2AivQkvBnsd after outUb[bt] is finalized (READ-ONLY on outUb[bt]).
    // Overlaps PIPE_V certificate reduction directly with MTE3 GM store of outUb[bt]!
    __aicore__ inline void UpdateR118CertSlice(
        AscendC::LocalTensor<bfloat16_t>& outSliceBf,
        uint32_t head0, uint32_t part, uint32_t curBt,
        AscendC::LocalTensor<float>& xF,
        AscendC::LocalTensor<float>& sqF,
        AscendC::LocalTensor<float>& redF,
        AscendC::LocalTensor<float>& varF,
        AscendC::LocalTensor<uint16_t>& certExpMask,
        AscendC::LocalTensor<float>& certPartF,
        AscendC::LocalTensor<uint32_t>& certPartU,
        AscendC::LocalTensor<float>& certScratchF)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t D = 128U, OH = 2U;
        const uint32_t nHeadElem = curBt * D;      // <= 32 * 128 = 4096
        const uint32_t tagCnt = curBt * 2U;        // <= 64 (64-float chunks)
        const uint64_t tagMask = (tagCnt >= 64U) ? UINT64_MAX : ((1ULL << tagCnt) - 1ULL);
        const uint64_t rowMask = (curBt >= 64U) ? UINT64_MAX : ((1ULL << curBt) - 1ULL);
        auto tagU16 = sqF.template ReinterpretCast<uint16_t>();
        auto tagBf = tagU16.template ReinterpretCast<bfloat16_t>();

        for (uint32_t v = 0U; v < OH; ++v) {
            const uint32_t h = head0 + v;
            if (h >= R118_MAX_HEADS) {
                continue;
            }
            const uint32_t hOff = h * 4U;
            auto headBf = outSliceBf[v * nHeadElem];
            auto rawU16 = headBf.template ReinterpretCast<uint16_t>();

            // Step 1: Bitwise exponent classification: tag = (raw_bf16 & 0x7F80u) >> 1.
            // Finite exp<=186 (|x|<2^60): tag <= 2^-34 (5.820766e-11f)
            // Finite exp>=187 (|x|>=2^60): tag in [1.5*2^-34, 1.0f]
            // +/-Inf or ANY NaN (exp==255): tag == 0x3FC0 -> exact 1.5f
            AscendC::And(tagU16, rawU16, certExpMask, nHeadElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ShiftRight(tagU16, tagU16, static_cast<uint16_t>(1U), nHeadElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xF, tagBf, AscendC::RoundMode::CAST_NONE, nHeadElem);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::WholeReduceMax<float, false>(
                redF, xF, static_cast<int32_t>(0), static_cast<uint8_t>(tagCnt), 1U, 1U, 8U,
                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, tagMask);
            AscendC::WholeReduceMax<float, false>(
                certScratchF, redF, static_cast<int32_t>(0), 1U, 1U, 1U, 8U,
                AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::SetFlag<E::V_S>(EVENT_ID0);
            AscendC::WaitFlag<E::V_S>(EVENT_ID0);
            const float maxTag = certScratchF.GetValue(0U);

            uint32_t fl = certPartU.GetValue(hOff + 3U);
            if (maxTag > 1.0f) {
                fl |= R118_FLAG_NONFINITE;
            }
            if (maxTag > 7.2759576e-11f) { // exact 1.25 * 2^-34 separates |x|<2^60 from |x|>=2^60
                fl |= R118_FLAG_HUGE_MAG;
            }
            certPartU.SetValue(hOff + 3U, fl);
            if ((fl & (R118_FLAG_NONFINITE | R118_FLAG_HUGE_MAG)) != 0U) {
                continue;
            }

            // Step 2: Guaranteed finite & |x|<2^60 -> exact FP32 squared-norm (Q/K) or abs-max (V) with 0 overflow!
            AscendC::Cast(xF, headBf, AscendC::RoundMode::CAST_NONE, nHeadElem);
            AscendC::PipeBarrier<PIPE_V>();
            if (part < 2U) {
                AscendC::Mul(sqF, xF, xF, nHeadElem);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float>(redF, sqF, static_cast<uint8_t>(tagCnt), 64, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(varF, redF, 16, static_cast<uint8_t>(curBt), 1, 1, 2);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(0ULL, rowMask);
                AscendC::WholeReduceMax<float, false>(
                    certScratchF, varF, static_cast<int32_t>(0), 1U, 1U, 1U, 8U,
                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                AscendC::SetFlag<E::V_S>(EVENT_ID0);
                AscendC::WaitFlag<E::V_S>(EVENT_ID0);
                const float sliceSq = certScratchF.GetValue(0U);
                const float prevSq = certPartF.GetValue(hOff + part);
                if (sliceSq > prevSq) {
                    certPartF.SetValue(hOff + part, sliceSq);
                }
            } else {
                AscendC::Abs(sqF, xF, nHeadElem);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                AscendC::WholeReduceMax<float, false>(
                    redF, sqF, static_cast<int32_t>(0), static_cast<uint8_t>(tagCnt), 1U, 1U, 8U,
                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(0ULL, tagMask);
                AscendC::WholeReduceMax<float, false>(
                    certScratchF, redF, static_cast<int32_t>(0), 1U, 1U, 1U, 8U,
                    AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                AscendC::SetFlag<E::V_S>(EVENT_ID0);
                AscendC::WaitFlag<E::V_S>(EVENT_ID0);
                const float sliceV = certScratchF.GetValue(0U);
                const float prevV = certPartF.GetValue(hOff + 2U);
                if (sliceV > prevV) {
                    certPartF.SetValue(hOff + 2U, sliceV);
                }
            }
        }
    }

    // Runs on AIV bid==0 (launchBlockDim==1, certPass==2U).
    // Uses UB [0, 118912) < 192 KiB. Binary-tree vector Max<int32_t> + Or<uint16_t> with
    // exact per-head scalar fallback on any non-finite/negative fault (100% bit-exact!).
    __aicore__ __attribute__((noinline)) void RunR118ReduceHeads(uint32_t liveKV)
    {
        static_assert(118912U <= ArchTag::UB_SIZE, "R118ReduceHeads UB exceeds ArchTag::UB_SIZE");
        const uint32_t expectedProducers = certProducers_ & 0xFFU;
        const uint32_t expectedGen = certProducers_ >> 8U;

        auto hdrUb = resource.ubBuf.template GetBufferByByte<uint32_t>(0U);       // [0, 512)
        auto accUbU = resource.ubBuf.template GetBufferByByte<uint32_t>(512U);    // [512, 1408)
        auto accUbF = resource.ubBuf.template GetBufferByByte<float>(512U);
        auto doneUb = resource.ubBuf.template GetBufferByByte<uint32_t>(1536U);   // [1536, 3584)
        auto allPartU = resource.ubBuf.template GetBufferByByte<uint32_t>(4096U); // [4096, 61440)
        auto outHdrU = resource.ubBuf.template GetBufferByByte<uint32_t>(61440U); // [61440, 61504)
#if defined(R118_VEC_REDUCE) && R118_VEC_REDUCE
        auto workMaxI = resource.ubBuf.template GetBufferByByte<int32_t>(61568U);   // [61568, 90240) 32*224*4B
        auto workOrU16 = resource.ubBuf.template GetBufferByByte<uint16_t>(90240U); // [90240, 118912) 32*448*2B
        auto workOrU = resource.ubBuf.template GetBufferByByte<uint32_t>(90240U);
#endif

        AscendC::GlobalTensor<uint32_t> gCertU;
        gCertU.SetGlobalBuffer((__gm__ uint32_t*)certDevice_);

        const bool cfgOk = (expectedProducers >= 1U) && (expectedProducers <= R118_MAX_PRODUCERS) &&
                           (expectedGen != 0U) && (qHeads == 28U || qHeads == 56U);
        const uint32_t nLoadProd = cfgOk ? expectedProducers : 1U;

        AscendC::DataCopy(hdrUb, gCertU[R118_OFF_HDR_U32], 128U);
        AscendC::DataCopy(doneUb, gCertU[R118_OFF_DONE_U32], R118_MAX_PRODUCERS * 8U);
        AscendC::DataCopy(allPartU, gCertU[R118_OFF_PART_U32], nLoadProd * R118_ROW_U32);
#if defined(R118_VEC_REDUCE) && R118_VEC_REDUCE
        AscendC::Duplicate<uint32_t>(accUbU, 0U, R118_ROW_U32);
        AscendC::Duplicate<uint32_t>(outHdrU, 0U, 16U);
        AscendC::PipeBarrier<PIPE_ALL>();
#else
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t k = 0U; k < R118_ROW_U32; ++k) {
            accUbU.SetValue(k, 0U);
        }
        for (uint32_t k = 0U; k < 16U; ++k) {
            outHdrU.SetValue(k, 0U);
        }
#endif

        uint32_t statusFlags = 1U; // bit0 = reduced_ok
        uint32_t actualDone = 0U;
        if (cfgOk) {
            for (uint32_t p = 0U; p < expectedProducers; ++p) {
                if (doneUb.GetValue(p * 8U) == expectedGen) {
                    ++actualDone;
                }
            }
        }
        const uint32_t threshMagic = hdrUb.GetValue(R118_OFF_THRESH_U32 + 64U);
        const uint32_t threshSeqLen = hdrUb.GetValue(R118_OFF_THRESH_U32 + 65U);
        const uint32_t threshHeads = hdrUb.GetValue(R118_OFF_THRESH_U32 + 66U);
        const bool threshOk = (threshMagic == R118_THRESH_MAGIC) && (threshSeqLen == liveKV) &&
                              (threshHeads == qHeads);
        if (!threshOk) {
            statusFlags |= 64U;
        }
        bool allComplete = cfgOk && threshOk && (actualDone == expectedProducers);
        if (!cfgOk || (actualDone != expectedProducers)) {
            statusFlags |= 2U;
        }

        if (cfgOk) {
#if defined(R118_VEC_REDUCE) && R118_VEC_REDUCE
            auto allPartI = allPartU.template ReinterpretCast<int32_t>();
            auto allPartU16 = allPartU.template ReinterpretCast<uint16_t>();
            if (expectedProducers > 1U) {
                uint32_t cur = expectedProducers;
                const uint32_t half0 = cur >> 1U;
                const uint32_t rem0 = cur - half0;
                const uint32_t cnt32_0 = half0 * R118_ROW_U32;
                AscendC::Max<int32_t>(workMaxI, allPartI, allPartI[rem0 * R118_ROW_U32], cnt32_0);
                AscendC::Or<uint16_t>(workOrU16, allPartU16, allPartU16[rem0 * R118_ROW_U32 * 2U], cnt32_0 * 2U);
                if ((cur & 1U) != 0U) {
                    const uint32_t mid32 = half0 * R118_ROW_U32;
                    const uint32_t mid16 = mid32 * 2U;
                    AscendC::Adds<int32_t>(workMaxI[mid32], allPartI[mid32], int32_t{0}, R118_ROW_U32);
                    AscendC::Or<uint16_t>(workOrU16[mid16], allPartU16[mid16], allPartU16[mid16], R118_ROW_U32 * 2U);
                }
                AscendC::PipeBarrier<PIPE_V>();
                cur = rem0;
                while (cur > 1U) {
                    const uint32_t hStep = cur >> 1U;
                    const uint32_t rStep = cur - hStep;
                    const uint32_t c32 = hStep * R118_ROW_U32;
                    AscendC::Max<int32_t>(workMaxI, workMaxI, workMaxI[rStep * R118_ROW_U32], c32);
                    AscendC::Or<uint16_t>(workOrU16, workOrU16, workOrU16[rStep * R118_ROW_U32 * 2U], c32 * 2U);
                    AscendC::PipeBarrier<PIPE_V>();
                    cur = rStep;
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            }
            auto maxSrcI = (expectedProducers > 1U) ? workMaxI : allPartI;
            auto orSrcU = (expectedProducers > 1U) ? workOrU : allPartU;
            for (uint32_t h = 0U; h < qHeads; ++h) {
                const uint32_t off = h * 4U;
                const uint32_t qOr = orSrcU.GetValue(off + 0U);
                const uint32_t kOr = orSrcU.GetValue(off + 1U);
                const uint32_t vOr = orSrcU.GetValue(off + 2U);
                const uint32_t flOr = orSrcU.GetValue(off + 3U);
                const int32_t qMax = maxSrcI.GetValue(off + 0U);
                const int32_t kMax = maxSrcI.GetValue(off + 1U);
                const int32_t vMax = maxSrcI.GetValue(off + 2U);
                const bool badAny =
                    (((qOr | kOr | vOr) & 0x80000000U) != 0U) ||
                    (qMax >= 0x7F800000) || (kMax >= 0x7F800000) || (vMax >= 0x7F800000);
                if (!badAny) {
                    accUbU.SetValue(off + 0U, static_cast<uint32_t>(qMax));
                    accUbU.SetValue(off + 1U, static_cast<uint32_t>(kMax));
                    accUbU.SetValue(off + 2U, static_cast<uint32_t>(vMax));
                    accUbU.SetValue(off + 3U, flOr);
                } else {
                    // Exact per-head scalar fallback on non-finite/negative fault (bit-exact diag!)
                    for (uint32_t p = 0U; p < expectedProducers; ++p) {
                        const uint32_t pBase = p * R118_ROW_U32;
                        const uint32_t qBits = allPartU.GetValue(pBase + off + 0U);
                        const uint32_t kBits = allPartU.GetValue(pBase + off + 1U);
                        const uint32_t vBits = allPartU.GetValue(pBase + off + 2U);
                        uint32_t fl = accUbU.GetValue(off + 3U) | allPartU.GetValue(pBase + off + 3U);
                        if (!R118BitsFiniteNonNeg(qBits) || !R118BitsFiniteNonNeg(kBits) || !R118BitsFiniteNonNeg(vBits)) {
                            fl |= R118_FLAG_NONFINITE;
                        } else {
                            const float qv = R118BitsToFloat(qBits);
                            const float kv = R118BitsToFloat(kBits);
                            const float vv = R118BitsToFloat(vBits);
                            if (qv > accUbF.GetValue(off + 0U)) accUbF.SetValue(off + 0U, qv);
                            if (kv > accUbF.GetValue(off + 1U)) accUbF.SetValue(off + 1U, kv);
                            if (vv > accUbF.GetValue(off + 2U)) accUbF.SetValue(off + 2U, vv);
                        }
                        accUbU.SetValue(off + 3U, fl);
                    }
                }
            }
#else
            for (uint32_t p = 0U; p < expectedProducers; ++p) {
                const uint32_t pBase = p * R118_ROW_U32;
                for (uint32_t h = 0U; h < qHeads; ++h) {
                    const uint32_t off = h * 4U;
                    const uint32_t qBits = allPartU.GetValue(pBase + off + 0U);
                    const uint32_t kBits = allPartU.GetValue(pBase + off + 1U);
                    const uint32_t vBits = allPartU.GetValue(pBase + off + 2U);
                    uint32_t fl = accUbU.GetValue(off + 3U) | allPartU.GetValue(pBase + off + 3U);
                    if (!R118BitsFiniteNonNeg(qBits) || !R118BitsFiniteNonNeg(kBits) || !R118BitsFiniteNonNeg(vBits)) {
                        fl |= R118_FLAG_NONFINITE;
                    } else {
                        const float qv = R118BitsToFloat(qBits);
                        const float kv = R118BitsToFloat(kBits);
                        const float vv = R118BitsToFloat(vBits);
                        if (qv > accUbF.GetValue(off + 0U)) accUbF.SetValue(off + 0U, qv);
                        if (kv > accUbF.GetValue(off + 1U)) accUbF.SetValue(off + 1U, kv);
                        if (vv > accUbF.GetValue(off + 2U)) accUbF.SetValue(off + 2U, vv);
                    }
                    accUbU.SetValue(off + 3U, fl);
                }
            }
#endif
        }

        for (uint32_t h = 0U; h < qHeads; ++h) {
            if ((accUbU.GetValue(h * 4U + 3U) & R118_FLAG_INCOMPLETE_COV) != 0U) {
                allComplete = false;
                statusFlags |= 2U;
            }
        }

        // Conservative FP32 upper bound U(x) = x*(1+2^-13) + 2^-116 (strictly >= exact (1+2^-14)*x + 2^-117,
        // and 2^-116 = 1024*FLT_MIN is immune to FTZ).
        constexpr float U_MUL = 1.0001220703125f;       // 1 + 2^-13
        constexpr float U_ADD = 1.2037062152420224e-35f; // 2^-116

        uint64_t safeMask = 0ULL;
        uint64_t nfMask = 0ULL;
        uint32_t safeCount = 0U;

        if (cfgOk) {
            for (uint32_t h = 0U; h < qHeads; ++h) {
                const uint32_t off = h * 4U;
                const uint32_t fl = accUbU.GetValue(off + 3U);
                if ((fl & R118_FLAG_NONFINITE) != 0U) {
                    nfMask |= (1ULL << h);
                    statusFlags |= 4U;
                    continue;
                }
                if ((fl & R118_FLAG_HUGE_MAG) != 0U) {
                    statusFlags |= 8U;
                    continue;
                }
                if (!allComplete || fl != 0U) {
                    continue;
                }
                const float sQ = accUbF.GetValue(off + 0U);
                const float sK = accUbF.GetValue(off + 1U);
                const float vMax = accUbF.GetValue(off + 2U);
                const float uQ = sQ * U_MUL + U_ADD;
                const float uK = sK * U_MUL + U_ADD;
                const float prod = uQ * uK;
                const uint32_t prodBits = R118FloatToBits(prod);
                if (!R118BitsFiniteNonNeg(prodBits)) {
                    statusFlags |= 8U;
                    continue;
                }
                const uint32_t bucket = R118VBucket(vMax);
                const uint32_t threshBits = hdrUb.GetValue(R118_OFF_THRESH_U32 + bucket);
                const float thresh = R118BitsToFloat(threshBits);
                if (R118BitsFiniteNonNeg(threshBits) && (prod <= thresh)) {
                    safeMask |= (1ULL << h);
                    ++safeCount;
                }
            }
        }

        outHdrU.SetValue(0U, static_cast<uint32_t>(safeMask & 0xFFFFFFFFULL));
        outHdrU.SetValue(1U, static_cast<uint32_t>(safeMask >> 32U));
        outHdrU.SetValue(2U, static_cast<uint32_t>(nfMask & 0xFFFFFFFFULL));
        outHdrU.SetValue(3U, static_cast<uint32_t>(nfMask >> 32U));
        outHdrU.SetValue(4U, statusFlags);
        outHdrU.SetValue(5U, qHeads);
        outHdrU.SetValue(6U, expectedProducers);
        outHdrU.SetValue(7U, actualDone);
        outHdrU.SetValue(8U, safeCount);
        outHdrU.SetValue(9U, (qHeads >= safeCount) ? (qHeads - safeCount) : 0U);
        outHdrU.SetValue(10U, expectedGen);
        outHdrU.SetValue(11U, liveKV);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(gCertU[R118_OFF_DIAG_U32], accUbU, R118_ROW_U32);
        AscendC::DataCopy(gCertU[R118_OFF_HDR_U32], outHdrU, 16U);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
#endif
#endif

    __aicore__ __attribute__((noinline)) void RunAuxMode2AivQkvBnsd(
        uint32_t core, uint32_t cores, uint32_t mTiles, uint32_t nTiles, GlobalTensorBundle& g)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t BT = 32U, D = 128U, OH = 2U, VROWS = BT * OH, ROT = 96U, HALF_ROT = 48U;
        const uint32_t lane = AscendC::GetSubBlockIdx();
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t auxTotal = mTiles * nTiles;
        const uint32_t numHeads = auxN_ / 384U;
        const uint32_t tilesPerPart = nTiles / 3U;
        const float eps = auxPostEps_;
        const float qScale = auxPostQScale_;
        const uint32_t ropeRowBlocks = auxPostRopeStride_ / 16U;
        const bool doZeroTail = (auxPostFlags_ & 1U) != 0U;

        // Exact Round 9 §4.5 UB byte map [0, 161792) < 192 KiB; zero TPipe; conserves all 17 FA4 AIV HardEvents!
        static_assert(149504U + 12288U <= ArchTag::UB_SIZE, "R72 QKV UB exceeds ArchTag::UB_SIZE");
        AscendC::LocalTensor<bfloat16_t> inUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(0U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(16384U),
        };
        AscendC::LocalTensor<bfloat16_t> outUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(32768U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(49152U),
        };
        auto xF = resource.ubBuf.template GetBufferByByte<float>(65536U);
        auto sqF = resource.ubBuf.template GetBufferByByte<float>(98304U);
#if defined(H3_V49_QKV_ROPE_CACHE) && H3_V49_QKV_ROPE_CACHE
        static_assert(183296U <= ArchTag::UB_SIZE, "V49 QKV RoPE cache UB exceeds ArchTag::UB_SIZE");
        AscendC::LocalTensor<float> cosCache[2] = {
            resource.ubBuf.template GetBufferByByte<float>(131072U),
            resource.ubBuf.template GetBufferByByte<float>(137216U),
        };
        AscendC::LocalTensor<float> sinCache[2] = {
            resource.ubBuf.template GetBufferByByte<float>(171008U),
            resource.ubBuf.template GetBufferByByte<float>(177152U),
        };
        uint32_t ropeCachedRow[2] = {0U, 0U};
        uint32_t ropeCachedCnt[2] = {0U, 0U};
        bool ropeCacheValid[2] = {false, false};
#else
        auto cosF = resource.ubBuf.template GetBufferByByte<float>(131072U);
        auto sinF = resource.ubBuf.template GetBufferByByte<float>(137216U);
#endif
        auto redF = resource.ubBuf.template GetBufferByByte<float>(143360U);
        auto invAll = resource.ubBuf.template GetBufferByByte<float>(147456U);
        auto ropeScratchBf = resource.ubBuf.template GetBufferByByte<bfloat16_t>(149504U);
        auto varF = invAll[0], invF = invAll[64], nrT1 = invAll[128], nrT2 = invAll[192];
        auto qwF = invAll[256], kwF = invAll[384];
#if R118_CERT_ENABLE
        static_assert(162752U + 8192U <= ArchTag::UB_SIZE, "R118 QKV cert UB exceeds ArchTag::UB_SIZE");
        const uint32_t certGen = certProducers_ >> 8U;
        const bool certActive = (certPass_ == R118_PASS_PRODUCE) && (certDevice_ != nullptr) &&
                                (certGen != 0U) && (bid < R118_MAX_PRODUCERS);
        auto certPartF = resource.ubBuf.template GetBufferByByte<float>(161792U);       // 896 B
        auto certPartU = resource.ubBuf.template GetBufferByByte<uint32_t>(161792U);    // 896 B
        auto certScratchF = resource.ubBuf.template GetBufferByByte<float>(162688U);    // 64 B
        auto certScratchU = resource.ubBuf.template GetBufferByByte<uint32_t>(162688U); // 64 B
        auto certExpMask = resource.ubBuf.template GetBufferByByte<uint16_t>(162752U);  // 8192 B (4096 u16)
        if (certActive) {
            AscendC::Duplicate<uint32_t>(certPartU, 0U, R118_ROW_U32);
            AscendC::Duplicate<uint16_t>(certExpMask, static_cast<uint16_t>(0x7F80U), 4096U);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (auxPostRowBase_ != 0U || auxPostRowEnd_ < auxPostUsed_) {
                certPartU.SetValue(3U, R118_FLAG_INCOMPLETE_COV);
            }
        }
#endif

        detail::h3_try_disable_l2_cache(g.gQ);
        detail::h3_try_disable_l2_cache(g.gK);
        detail::h3_try_disable_l2_cache(g.gV);

        if (core < auxTotal) {
            const uint32_t myTickets = 1U + (auxTotal - 1U - core) / cores;
            // Load Q/K RMSNorm weights once & pre-multiply qwF *= qScale (exact 0-ULP contract!)
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(inUb[0][0], gAuxPost1_[0], D);
            AscendC::DataCopy(inUb[0][D], gAuxPost2_[0], D);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID2);
            AscendC::Cast(qwF, inUb[0][0], AscendC::RoundMode::CAST_NONE, D);
            AscendC::Cast(kwF, inUb[0][D], AscendC::RoundMode::CAST_NONE, D);
            AscendC::PipeBarrier<PIPE_V>();
            if (qScale != 1.0f) {
                AscendC::Muls(qwF, qwF, qScale, D);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);

            Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
            Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};

            for (uint32_t j = 0U; j < myTickets; ++j) {
                const uint32_t slot = j & 1U;
                Arch::CrossCoreWaitFlag(ready[slot]);
                uint32_t mTile = 0U, nTile = 0U;
                DecodeAuxSingleCoordR72(core + j * cores, mTiles, nTiles, mTile, nTile);
                const uint32_t part = nTile / tilesPerPart;
                const uint32_t inPart = nTile - part * tilesPerPart;
                const uint32_t head0 = 2U * inPart;
                const uint32_t rowBaseLane = auxPostRowBase_ + mTile * 128U + lane * 64U;
                auto ringSlot = gAuxRing_[(static_cast<uint64_t>(core) * 2ULL + slot) * 32768ULL];

                uint32_t validArr[2] = {0U, 0U};
                uint32_t t0Arr[2] = {0U, 0U};
                for (uint32_t bt = 0U; bt < 2U; ++bt) {
                    const uint32_t t0 = rowBaseLane + bt * BT;
                    t0Arr[bt] = t0;
                    const uint32_t lim = (auxPostRowEnd_ < auxPostUsed_) ? auxPostRowEnd_ : auxPostUsed_;
                    const uint32_t valid = (t0 < lim) ? AscendC::Std::min(BT, lim - t0) : 0U;
                    validArr[bt] = valid;
                    if (valid > 0U) {
                        AscendC::WaitFlag<E::V_MTE2>(bt);
                        AscendC::DataCopy(inUb[bt], ringSlot[(static_cast<uint64_t>(lane) * 64ULL + bt * BT) * 256ULL],
                                          valid * 256U);
                        AscendC::SetFlag<E::MTE2_V>(bt);
                    }
                }
                // Release ring slot immediately after both ring MTE2s issued (including zero-row lanes!)
                if (j + 2U < myTickets) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                }

                for (uint32_t bt = 0U; bt < 2U; ++bt) {
                    const uint32_t curBt = validArr[bt];
                    if (curBt == 0U) {
                        continue;
                    }
                    const uint32_t t0 = t0Arr[bt];
                    const uint32_t nRows = curBt * OH;
                    const uint32_t nElem = nRows * D;
                    const uint32_t nRot = nRows * HALF_ROT;
                    const uint32_t hRot = curBt * HALF_ROT;

                    AscendC::WaitFlag<E::MTE2_V>(bt);
                    AscendC::WaitFlag<E::MTE3_V>(bt);
                    AscendC::DataCopyParams gatherH{static_cast<uint16_t>(curBt), 8U, 8U, 0U};
                    AscendC::DataCopy(outUb[bt][0], inUb[bt][0], gatherH);
                    AscendC::DataCopy(outUb[bt][curBt * D], inUb[bt][D], gatherH);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<E::V_MTE2>(bt);

                    if (part < 2U) {
#if defined(H3_V49_QKV_ROPE_CACHE) && H3_V49_QKV_ROPE_CACHE
                        auto cosF = cosCache[bt];
                        auto sinF = sinCache[bt];
                        const bool ropeHit = ropeCacheValid[bt] && (ropeCachedRow[bt] == t0) && (ropeCachedCnt[bt] == curBt);
                        // Keep V_MTE2(EVENT_ID3) wait unconditional to stay paired with SetFlag at ropeScratchBf release!
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID3);
                        if (!ropeHit) {
                            AscendC::DataCopyParams rp{static_cast<uint16_t>(curBt), 6U,
                                                       static_cast<uint16_t>(ropeRowBlocks - 6U), 0U};
                            AscendC::DataCopy(ropeScratchBf[0], gAuxPost0_[static_cast<uint64_t>(t0) * auxPostRopeStride_], rp);
                            AscendC::SetFlag<E::MTE2_V>(EVENT_ID3);
                            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID3);
                            AscendC::DataCopyParams cs{static_cast<uint16_t>(curBt), 3U, 3U, 0U};
                            AscendC::DataCopy(ropeScratchBf[BT * ROT], ropeScratchBf[0], cs);
                            AscendC::DataCopy(ropeScratchBf[BT * ROT + BT * HALF_ROT], ropeScratchBf[HALF_ROT], cs);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Cast(cosF, ropeScratchBf[BT * ROT], AscendC::RoundMode::CAST_NONE, hRot);
                            AscendC::Cast(sinF, ropeScratchBf[BT * ROT + BT * HALF_ROT], AscendC::RoundMode::CAST_NONE, hRot);
                            AscendC::PipeBarrier<PIPE_V>();
                            ropeCachedRow[bt] = t0;
                            ropeCachedCnt[bt] = curBt;
                            ropeCacheValid[bt] = true;
                        }
#else
                        // Load & unpack RoPE for [t0, t0 + curBt) into dedicated 12 KiB ropeScratchBf
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID3);
                        AscendC::DataCopyParams rp{static_cast<uint16_t>(curBt), 6U,
                                                   static_cast<uint16_t>(ropeRowBlocks - 6U), 0U};
                        AscendC::DataCopy(ropeScratchBf[0], gAuxPost0_[static_cast<uint64_t>(t0) * auxPostRopeStride_], rp);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID3);
                        AscendC::WaitFlag<E::MTE2_V>(EVENT_ID3);
                        AscendC::DataCopyParams cs{static_cast<uint16_t>(curBt), 3U, 3U, 0U};
                        AscendC::DataCopy(ropeScratchBf[BT * ROT], ropeScratchBf[0], cs);
                        AscendC::DataCopy(ropeScratchBf[BT * ROT + BT * HALF_ROT], ropeScratchBf[HALF_ROT], cs);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(cosF, ropeScratchBf[BT * ROT], AscendC::RoundMode::CAST_NONE, hRot);
                        AscendC::Cast(sinF, ropeScratchBf[BT * ROT + BT * HALF_ROT], AscendC::RoundMode::CAST_NONE, hRot);
                        AscendC::PipeBarrier<PIPE_V>();
#endif

                        // Exact 15-step 0-ULP QK RMSNorm + BF16 RINT + RoPE contract (mirrors h3_aiv_kernels.cpp:535-641)
                        AscendC::Cast(xF, outUb[bt], AscendC::RoundMode::CAST_NONE, nElem);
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
                        R72ExactRsqrt(invF, varF, nrT1, nrT2, nRows);
                        AscendC::PipeBarrier<PIPE_V>();
                        // C-05 FIXED: explicit `.template` on dependent LocalTensor expressions!
                        AscendC::Brcb(sqF.template ReinterpretCast<uint32_t>(),
                                      invF.template ReinterpretCast<uint32_t>(),
                                      static_cast<uint8_t>((nRows + 7U) / 8U), AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                        AscendC::Mul<float, false>(xF[0], xF[0], sqF, static_cast<uint64_t>(0),
                                                   static_cast<uint8_t>(nRows),
                                                   AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                        AscendC::Mul<float, false>(xF[64], xF[64], sqF, static_cast<uint64_t>(0),
                                                   static_cast<uint8_t>(nRows),
                                                   AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
                        AscendC::PipeBarrier<PIPE_V>();
                        auto wF = (part == 0U) ? qwF : kwF;
                        AscendC::Mul<float, false>(xF[0], xF[0], wF[0], static_cast<uint64_t>(0),
                                                   static_cast<uint8_t>(nRows),
                                                   AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                        AscendC::Mul<float, false>(xF[64], xF[64], wF[64], static_cast<uint64_t>(0),
                                                   static_cast<uint8_t>(nRows),
                                                   AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                        AscendC::PipeBarrier<PIPE_V>();
                        // Explicit pre-RoPE BF16 CAST_RINT (mandatory for 0-ULP match!)
                        AscendC::Cast(outUb[bt], xF, AscendC::RoundMode::CAST_RINT, nElem);
                        AscendC::PipeBarrier<PIPE_V>();
                        auto tmpBf0 = ropeScratchBf[0];
                        auto tmpBf1 = ropeScratchBf[VROWS * HALF_ROT];
                        AscendC::DataCopyParams ext48Bf{static_cast<uint16_t>(nRows), 3U, 5U, 0U};
                        AscendC::DataCopy(tmpBf0, outUb[bt][0], ext48Bf);
                        AscendC::DataCopy(tmpBf1, outUb[bt][HALF_ROT], ext48Bf);
                        AscendC::PipeBarrier<PIPE_V>();
                        auto y0F = sqF[0], y1F = sqF[VROWS * HALF_ROT];
                        AscendC::Cast(y0F, tmpBf0, AscendC::RoundMode::CAST_NONE, nRot);
                        AscendC::Cast(y1F, tmpBf1, AscendC::RoundMode::CAST_NONE, nRot);
                        AscendC::PipeBarrier<PIPE_V>();
                        // Retain release after final ropeScratchBf read (verified race-free!)
                        AscendC::SetFlag<E::V_MTE2>(EVENT_ID3);
                        auto r0F = xF[0], r1F = xF[VROWS * HALF_ROT];
                        auto rotBf = xF[2U * VROWS * HALF_ROT].template ReinterpretCast<bfloat16_t>();
                        for (uint32_t v = 0U; v < OH; ++v) {
                            const uint32_t off = v * hRot;
                            AscendC::Mul(r0F[off], y0F[off], cosF, hRot);
                            AscendC::Mul(r1F[off], y1F[off], sinF, hRot);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(r0F, r0F, r1F, nRot);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(rotBf, r0F, AscendC::RoundMode::CAST_RINT, nRot);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::DataCopyParams ins48Bf{static_cast<uint16_t>(nRows), 3U, 0U, 5U};
                        AscendC::DataCopy(outUb[bt][0], rotBf, ins48Bf);
                        for (uint32_t v = 0U; v < OH; ++v) {
                            const uint32_t off = v * hRot;
                            AscendC::Mul(r0F[off], y1F[off], cosF, hRot);
                            AscendC::Mul(r1F[off], y0F[off], sinF, hRot);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(r0F, r0F, r1F, nRot);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(rotBf, r0F, AscendC::RoundMode::CAST_RINT, nRot);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::DataCopy(outUb[bt][HALF_ROT], rotBf, ins48Bf);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::SetFlag<E::V_MTE3>(bt);
                    AscendC::WaitFlag<E::V_MTE3>(bt);
                    auto& dstGm = (part == 0U) ? g.gQ : ((part == 1U) ? g.gK : g.gV);
                    for (uint32_t v = 0U; v < OH; ++v) {
                        const uint64_t gOff = (static_cast<uint64_t>(head0 + v) * auxPostPadded_ + t0) * D;
                        AscendC::DataCopy(dstGm[gOff], outUb[bt][v * curBt * D], curBt * D);
                    }
                    AscendC::SetFlag<E::MTE3_V>(bt);
#if R118_CERT_ENABLE
                    if (certActive) {
                        UpdateR118CertSlice(outUb[bt], head0, part, curBt,
                                            xF, sqF, redF, varF, certExpMask,
                                            certPartF, certPartU, certScratchF);
                    }
#endif
                }
            }
        }

        // Zero [used, padded) across all heads across all AIVs (only when doZeroTail=1)
        if (doZeroTail && auxPostPadded_ > auxPostUsed_ && bid < numHeads) {
            const uint32_t tail = auxPostPadded_ - auxPostUsed_;
            const uint32_t nAiv = cores * AscendC::GetSubBlockNum();
            AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
            AscendC::Duplicate<uint16_t>(outUb[0].template ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0U),
                                         VROWS * D);
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
            for (uint32_t h = bid; h < numHeads; h += nAiv) {
                for (uint32_t t = 0U; t < tail; t += VROWS) {
                    const uint32_t cur = (t + VROWS <= tail) ? VROWS : (tail - t);
                    const uint64_t gOff = (static_cast<uint64_t>(h) * auxPostPadded_ + auxPostUsed_ + t) * D;
                    AscendC::DataCopy(g.gQ[gOff], outUb[0], cur * D);
                    AscendC::DataCopy(g.gK[gOff], outUb[0], cur * D);
                    AscendC::DataCopy(g.gV[gOff], outUb[0], cur * D);
                }
            }
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
        }
#if R118_CERT_ENABLE
        if (certActive) {
            certScratchU.SetValue(0U, certGen);
            for (uint32_t k = 1U; k < 8U; ++k) {
                certScratchU.SetValue(k, 0U);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::GlobalTensor<uint32_t> gCertU;
            gCertU.SetGlobalBuffer((__gm__ uint32_t*)certDevice_);
            AscendC::DataCopy(gCertU[R118_OFF_PART_U32 + bid * R118_ROW_U32], certPartU, R118_ROW_U32);
            AscendC::PipeBarrier<PIPE_MTE3>();
            AscendC::DataCopy(gCertU[R118_OFF_DONE_U32 + bid * 8U], certScratchU, 8U);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
#endif
    }

    static __aicore__ inline void R72ComputeSwiGluBT16(
        const AscendC::LocalTensor<bfloat16_t>& gateBf, const AscendC::LocalTensor<bfloat16_t>& upBf,
        AscendC::LocalTensor<bfloat16_t>& outBf, AscendC::LocalTensor<float>& gateF,
        AscendC::LocalTensor<float>& upF, AscendC::LocalTensor<float>& expF,
        AscendC::LocalTensor<float>& numF, AscendC::LocalTensor<uint8_t>& mask, uint32_t cur)
    {
        // Exact 0-ULP match with SwigluBf16Kernel::Compute (h3_aiv_kernels.cpp:2079-2108)
        AscendC::Cast(gateF, gateBf, AscendC::RoundMode::CAST_NONE, cur);
        AscendC::Cast(upF, upBf, AscendC::RoundMode::CAST_NONE, cur);
        AscendC::PipeBarrier<PIPE_V>();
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
#if !(defined(H3_V49_FC1_SWIGLU_PIPE) && H3_V49_FC1_SWIGLU_PIPE)
        AscendC::PipeBarrier<PIPE_V>();
#endif
        AscendC::Adds(expF, expF, 1.0f, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(numF, numF, expF, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(numF, numF, upF, cur);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf, numF, AscendC::RoundMode::CAST_RINT, cur);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ __attribute__((noinline)) void RunAuxMode2AivSwiGlu(
        uint32_t core, uint32_t cores, uint32_t mTiles, uint32_t nTiles, bool withCompanion)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t BT = 16U, TN = 256U;
        const uint32_t lane = AscendC::GetSubBlockIdx();
        const uint32_t nPairs = nTiles >> 1U;
        const uint32_t pairTotal = mTiles * nPairs;
        if (core >= pairTotal) {
            return;
        }
        const uint32_t myTickets = 1U + (pairTotal - 1U - core) / cores;
        const uint32_t pairBN = (auxPostFlags_ >> 2U) & 0x3FU;
        const uint32_t pairGM = (auxPostFlags_ >> 8U) & 0x3FU;
        const uint32_t halfDim = auxN_ >> 1U;
        const uint16_t dstStride = static_cast<uint16_t>((halfDim - TN) / 16U);
        const uint16_t compSrcStride = static_cast<uint16_t>((auxN_ - TN) / 16U);

        // Exact Round 9 §5.5 UB byte map [0, 115200) = 112.5 KiB < 192 KiB; zero TPipe!
        static_assert(114688U + 512U <= ArchTag::UB_SIZE, "R72 SwiGLU UB exceeds ArchTag::UB_SIZE");
        AscendC::LocalTensor<bfloat16_t> gateUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(0U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(16384U),
        };
        AscendC::LocalTensor<bfloat16_t> upUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(8192U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(24576U),
        };
        AscendC::LocalTensor<bfloat16_t> outUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(32768U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(40960U),
        };
        auto gateF = resource.ubBuf.template GetBufferByByte<float>(49152U);
        auto upF = resource.ubBuf.template GetBufferByByte<float>(65536U);
        auto expF = resource.ubBuf.template GetBufferByByte<float>(81920U);
        auto numF = resource.ubBuf.template GetBufferByByte<float>(98304U);
        auto mask = resource.ubBuf.template GetBufferByByte<uint8_t>(114688U);

        detail::h3_try_disable_l2_cache(gAuxPostOut_);
        if (withCompanion) {
            detail::h3_try_disable_l2_cache(gAuxPost0_);
            detail::h3_try_disable_l2_cache(gAuxPost1_);
        }

        Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
        Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};

        for (uint32_t j = 0U; j < myTickets; ++j) {
            const uint32_t slot = j & 1U;
            Arch::CrossCoreWaitFlag(ready[slot]);
            uint32_t mTile = 0U, gTile = 0U;
            DecodeAuxPairedCoordR72(core + j * cores, mTiles, nPairs, pairBN, pairGM, mTile, gTile);
            const uint32_t row0 = mTile * 128U + lane * 64U;
            const uint32_t validLane = (row0 < auxM_) ? AscendC::Std::min(64U, auxM_ - row0) : 0U;
            const uint32_t nSub = (validLane + BT - 1U) / BT;
            const uint64_t ringBase = (static_cast<uint64_t>(core) * 2ULL + slot) * 65536ULL;

            if (nSub == 0U) {
                if (j + 2U < myTickets) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                }
                continue;
            }
#if defined(H3_V49_FC1_SWIGLU_PIPE) && H3_V49_FC1_SWIGLU_PIPE
            {
                const uint32_t cRows0 = AscendC::Std::min(BT, validLane);
                const uint32_t cElems0 = cRows0 * TN;
                const uint64_t locOff0 = static_cast<uint64_t>(lane) * 64ULL * TN;
                AscendC::WaitFlag<E::V_MTE2>(0U);
                AscendC::DataCopy(gateUb[0], gAuxRing_[ringBase + locOff0], cElems0);
                AscendC::DataCopy(upUb[0], gAuxRing_[ringBase + 32768ULL + locOff0], cElems0);
                AscendC::SetFlag<E::MTE2_V>(0U);
                if (1U == nSub && j + 2U < myTickets) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                }
            }
            for (uint32_t sb = 0U; sb < nSub; ++sb) {
                if (sb + 1U < nSub) {
                    const uint32_t nxt = sb + 1U;
                    const uint32_t pn = nxt & 1U;
                    const uint32_t rOffN = nxt * BT;
                    const uint32_t cRowsN = AscendC::Std::min(BT, validLane - rOffN);
                    const uint32_t cElemsN = cRowsN * TN;
                    const uint64_t locOffN = (static_cast<uint64_t>(lane) * 64ULL + rOffN) * TN;
                    AscendC::WaitFlag<E::V_MTE2>(pn);
                    AscendC::DataCopy(gateUb[pn], gAuxRing_[ringBase + locOffN], cElemsN);
                    AscendC::DataCopy(upUb[pn], gAuxRing_[ringBase + 32768ULL + locOffN], cElemsN);
                    AscendC::SetFlag<E::MTE2_V>(pn);
                    if (nxt + 1U == nSub && j + 2U < myTickets) {
                        Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                    }
                }
                const uint32_t pp = sb & 1U;
                const uint32_t rOff = sb * BT;
                const uint32_t curRows = AscendC::Std::min(BT, validLane - rOff);
                const uint32_t curElems = curRows * TN;
                AscendC::WaitFlag<E::MTE2_V>(pp);
                AscendC::WaitFlag<E::MTE3_V>(pp);
                R72ComputeSwiGluBT16(gateUb[pp], upUb[pp], outUb[pp], gateF, upF, expF, numF, mask, curElems);
                AscendC::SetFlag<E::V_MTE2>(pp);
                AscendC::SetFlag<E::V_MTE3>(pp);
                AscendC::WaitFlag<E::V_MTE3>(pp);
                AscendC::DataCopyParams outP{static_cast<uint16_t>(curRows), 16U, 0U, dstStride};
                AscendC::DataCopy(
                    gAuxPostOut_[static_cast<uint64_t>(row0 + rOff) * halfDim + static_cast<uint64_t>(gTile) * TN],
                    outUb[pp], outP);
                AscendC::SetFlag<E::MTE3_V>(pp);
            }
#else
            for (uint32_t sb = 0U; sb < nSub; ++sb) {
                const uint32_t pp = sb & 1U;
                const uint32_t rOff = sb * BT;
                const uint32_t curRows = AscendC::Std::min(BT, validLane - rOff);
                const uint32_t curElems = curRows * TN;
                const uint64_t localRowOff = (static_cast<uint64_t>(lane) * 64ULL + rOff) * TN;
                AscendC::WaitFlag<E::V_MTE2>(pp);
                AscendC::DataCopy(gateUb[pp], gAuxRing_[ringBase + localRowOff], curElems);
                AscendC::DataCopy(upUb[pp], gAuxRing_[ringBase + 32768ULL + localRowOff], curElems);
                AscendC::SetFlag<E::MTE2_V>(pp);
                if (sb + 1U == nSub && j + 2U < myTickets) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                }
                AscendC::WaitFlag<E::MTE2_V>(pp);
                AscendC::WaitFlag<E::MTE3_V>(pp);
                R72ComputeSwiGluBT16(gateUb[pp], upUb[pp], outUb[pp], gateF, upF, expF, numF, mask, curElems);
                AscendC::SetFlag<E::V_MTE2>(pp);
                AscendC::SetFlag<E::V_MTE3>(pp);
                AscendC::WaitFlag<E::V_MTE3>(pp);
                AscendC::DataCopyParams outP{static_cast<uint16_t>(curRows), 16U, 0U, dstStride};
                AscendC::DataCopy(
                    gAuxPostOut_[static_cast<uint64_t>(row0 + rOff) * halfDim + static_cast<uint64_t>(gTile) * TN],
                    outUb[pp], outP);
                AscendC::SetFlag<E::MTE3_V>(pp);
            }
#endif

            if (withCompanion) {
                // Companion SW0: process identical (mTile, gTile) on fc1_0 -> mlp0 inside the 86k-cycle Cube window!
                for (uint32_t sb = 0U; sb < nSub; ++sb) {
                    const uint32_t pp = sb & 1U;
                    const uint32_t rOff = sb * BT;
                    const uint32_t curRows = AscendC::Std::min(BT, validLane - rOff);
                    const uint32_t curElems = curRows * TN;
                    const uint64_t srcGateOff =
                        static_cast<uint64_t>(row0 + rOff) * auxN_ + static_cast<uint64_t>(gTile) * TN;
                    AscendC::WaitFlag<E::V_MTE2>(pp);
                    AscendC::DataCopyParams inP{static_cast<uint16_t>(curRows), 16U, compSrcStride, 0U};
                    AscendC::DataCopy(gateUb[pp], gAuxPost0_[srcGateOff], inP);
                    AscendC::DataCopy(upUb[pp], gAuxPost0_[srcGateOff + halfDim], inP);
                    AscendC::SetFlag<E::MTE2_V>(pp);
                    AscendC::WaitFlag<E::MTE2_V>(pp);
                    AscendC::WaitFlag<E::MTE3_V>(pp);
                    R72ComputeSwiGluBT16(gateUb[pp], upUb[pp], outUb[pp], gateF, upF, expF, numF, mask, curElems);
                    AscendC::SetFlag<E::V_MTE2>(pp);
                    AscendC::SetFlag<E::V_MTE3>(pp);
                    AscendC::WaitFlag<E::V_MTE3>(pp);
                    AscendC::DataCopyParams outP{static_cast<uint16_t>(curRows), 16U, 0U, dstStride};
                    AscendC::DataCopy(
                        gAuxPost1_[static_cast<uint64_t>(row0 + rOff) * halfDim + static_cast<uint64_t>(gTile) * TN],
                        outUb[pp], outP);
                    AscendC::SetFlag<E::MTE3_V>(pp);
                }
            }
        }
    }
#endif

#ifdef __DAV_C220_VEC__

    __aicore__ __attribute__((noinline)) void RunAuxMode2AivVaeSrRms(
        uint32_t core, uint32_t cores, uint32_t mTiles, GlobalTensorBundle& g)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t H = 1024U, BT = 4U;
        if (core >= mTiles) {
            return;
        }
        const uint32_t lane = AscendC::GetSubBlockIdx();
        const uint32_t myTickets = 1U + (mTiles - 1U - core) / cores;
        const uint32_t endMode = auxPostFlags_ & 3U; // 0: res_out + h_out; 2: res_out only
        const float eps = auxPostEps_;

        // 108 KiB << 192 KiB disjoint UB map; zero TPipe!
        static_assert(110592U <= ArchTag::UB_SIZE, "R72 VAE SrRms UB exceeds ArchTag::UB_SIZE");
        AscendC::LocalTensor<bfloat16_t> brUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(0U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(8192U),
        };
        AscendC::LocalTensor<bfloat16_t> resUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(16384U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(24576U),
        };
        AscendC::LocalTensor<bfloat16_t> outResUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(32768U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(40960U),
        };
        AscendC::LocalTensor<bfloat16_t> outHUb[2] = {
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(49152U),
            resource.ubBuf.template GetBufferByByte<bfloat16_t>(57344U),
        };
        auto xF = resource.ubBuf.template GetBufferByByte<float>(65536U);
        auto wF = resource.ubBuf.template GetBufferByByte<float>(81920U);
        auto scWF = resource.ubBuf.template GetBufferByByte<float>(98304U);
        auto normWF = resource.ubBuf.template GetBufferByByte<float>(102400U);
        auto redF = resource.ubBuf.template GetBufferByByte<float>(106496U);

        detail::h3_try_disable_l2_cache(gAuxPostOut_);

        // Load scale_w (gAuxPost0_) and norm_w (gAuxPost1_) ONCE at kernel entry
        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(brUb[0], gAuxPost0_[0], H);
        if (endMode == 0U) {
            AscendC::DataCopy(resUb[0], gAuxPost1_[0], H);
        }
        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
        AscendC::Cast(scWF, brUb[0], AscendC::RoundMode::CAST_NONE, H);
        if (endMode == 0U) {
            AscendC::Cast(normWF, resUb[0], AscendC::RoundMode::CAST_NONE, H);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);

        Arch::CrossCoreFlag ready[2] = {Arch::CrossCoreFlag{6U}, Arch::CrossCoreFlag{7U}};
        Arch::CrossCoreFlag retired[2] = {Arch::CrossCoreFlag{4U}, Arch::CrossCoreFlag{5U}};
        // 4 contiguous 128x256 panels (stride 32768 bf16) -> 1 DataCopy per row assembles exact 1024 bf16!
        const AscendC::DataCopyParams gatherRow(4U, 16U, 2032U, 0U);

        for (uint32_t j = 0U; j < myTickets; ++j) {
            const uint32_t slot = j & 1U;
            Arch::CrossCoreWaitFlag(ready[slot]);
            const uint32_t mTile = core + j * cores;
            const uint32_t row0 = mTile * 128U + lane * 64U;
            const uint32_t validLane = (row0 < auxPostUsed_) ? AscendC::Std::min(64U, auxPostUsed_ - row0) : 0U;
            const uint32_t nSub = (validLane + BT - 1U) / BT;
            const uint64_t ringBase = (static_cast<uint64_t>(core) * 2ULL + slot) * 131072ULL;

            if (nSub == 0U) {
                if (j + 2U < myTickets) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                }
                continue;
            }
            for (uint32_t sb = 0U; sb < nSub; ++sb) {
                const uint32_t pp = sb & 1U;
                const uint32_t rOff = sb * BT;
                const uint32_t curBt = AscendC::Std::min(BT, validLane - rOff);
                const uint32_t nElem = curBt * H;
                const uint64_t t0 = static_cast<uint64_t>(row0 + rOff);

                AscendC::WaitFlag<E::V_MTE2>(pp);
                for (uint32_t r = 0U; r < curBt; ++r) {
                    const uint64_t rowInTile = static_cast<uint64_t>(lane * 64U + rOff + r);
                    AscendC::DataCopy(brUb[pp][r * H], gAuxRing_[ringBase + rowInTile * 256ULL], gatherRow);
                }
                if (sb + 1U == nSub && j + 2U < myTickets) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired[slot]);
                }
                AscendC::DataCopy(resUb[pp], g.gQ[t0 * H], nElem);
                AscendC::SetFlag<E::MTE2_V>(pp);

                AscendC::WaitFlag<E::MTE2_V>(pp);
                AscendC::WaitFlag<E::MTE3_V>(pp);
                // Exact 0-ULP match with VaeSrRmsBf16Kernel::Compute (h3_aiv_kernels.cpp:1907-1963)
                AscendC::Cast(xF, resUb[pp], AscendC::RoundMode::CAST_NONE, nElem);
                AscendC::Cast(wF, brUb[pp], AscendC::RoundMode::CAST_NONE, nElem);
                AscendC::SetFlag<E::V_MTE2>(pp);
                AscendC::PipeBarrier<PIPE_V>();

                for (uint32_t bt = 0U; bt < curBt; ++bt) {
                    AscendC::Mul(wF[bt * H], wF[bt * H], scWF, H);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(xF, xF, wF, nElem);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outResUb[pp], xF, AscendC::RoundMode::CAST_RINT, nElem);
                AscendC::PipeBarrier<PIPE_V>();

                if (endMode == 0U) {
                    AscendC::Cast(xF, outResUb[pp], AscendC::RoundMode::CAST_NONE, nElem);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(wF, xF, xF, nElem);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t bt = 0U; bt < curBt; ++bt) {
                        AscendC::Add(wF[bt * H], wF[bt * H], wF[bt * H + 512U], 512U);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t bt = 0U; bt < curBt; ++bt) {
                        AscendC::Add(wF[bt * H], wF[bt * H], wF[bt * H + 256U], 256U);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t bt = 0U; bt < curBt; ++bt) {
                        AscendC::Add(wF[bt * H], wF[bt * H], wF[bt * H + 128U], 128U);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    AscendC::Add<float, false>(redF[0], wF[0], wF[64], uint64_t{0}, static_cast<uint8_t>(curBt),
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 128, 128));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float>(redF[512], redF[0], static_cast<uint8_t>(curBt), 64, 1, 1, 8);
                    AscendC::Duplicate<float>(redF[576], 0.0f, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float>(redF[576], redF[512], 1, static_cast<uint8_t>(curBt * 8U), 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(redF[576], redF[576], 1.0f / 1024.0f, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(redF[576], redF[576], eps, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    auto invDst = redF[584], nrT1 = redF[600], nrT2 = redF[616];
                    R72ExactRsqrt(invDst, redF[576], nrT1, nrT2, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(redF[640].template ReinterpretCast<uint32_t>(),
                                  invDst.template ReinterpretCast<uint32_t>(),
                                  1U, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    for (uint32_t bt = 0U; bt < curBt; ++bt) {
                        AscendC::Mul<float, false>(xF[bt * H], xF[bt * H], redF[640U + bt * 8U], uint64_t{0}, 16U,
                                                   AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t bt = 0U; bt < curBt; ++bt) {
                        AscendC::Mul(xF[bt * H], xF[bt * H], normWF, H);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outHUb[pp], xF, AscendC::RoundMode::CAST_RINT, nElem);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<E::V_MTE3>(pp);
                AscendC::WaitFlag<E::V_MTE3>(pp);
                AscendC::DataCopy(g.gQ[t0 * H], outResUb[pp], nElem);
                if (endMode == 0U) {
                    AscendC::DataCopy(gAuxPostOut_[t0 * H], outHUb[pp], nElem);
                }
                AscendC::SetFlag<E::MTE3_V>(pp);
            }
        }
    }

#endif

    __aicore__ inline void RunAuxMode3PostDispatch(uint32_t core, uint32_t cores, GlobalTensorBundle& g)
    {
        if (auxPostKind_ == 0U) {
            return;
        }
        const uint32_t auxMTiles = (auxM_ / 128U) + static_cast<uint32_t>((auxM_ % 128U) != 0U);
        const uint32_t auxNTiles = auxN_ / 256U;
        if (auxMTiles == 0U || auxNTiles == 0U) {
            return;
        }
#ifdef __DAV_C220_CUBE__
        (void)g;
        if (auxPostKind_ == 1U || auxPostKind_ == 4U) {
            RunAuxMode2FixedKRingSingle<21U, false>(core, cores, auxMTiles, auxNTiles);
        } else if (auxPostKind_ == 2U || auxPostKind_ == 3U) {
            if (auxK_ == 1024U) {
                if (((auxPostFlags_ >> 14U) & 3U) == 1U) {
                    RunAuxMode2FixedKRingPairedFc1<4U, true>(core, cores, auxMTiles, auxNTiles);
                } else {
                    RunAuxMode2FixedKRingPairedFc1<4U, false>(core, cores, auxMTiles, auxNTiles);
                }
            } else {
                RunAuxMode2FixedKRingPairedFc1<21U, false>(core, cores, auxMTiles, auxNTiles);
            }
        } else if (auxPostKind_ == 5U) {
            const bool hasBias = (((auxPostFlags_ >> 14U) & 3U) == 1U);
            if (auxK_ == 4096U) {
                if (hasBias) {
                    RunAuxMode2FixedKRingVae1024<16U, true>(core, cores, auxMTiles);
                } else {
                    RunAuxMode2FixedKRingVae1024<16U, false>(core, cores, auxMTiles);
                }
            } else {
                if (hasBias) {
                    RunAuxMode2FixedKRingVae1024<4U, true>(core, cores, auxMTiles);
                } else {
                    RunAuxMode2FixedKRingVae1024<4U, false>(core, cores, auxMTiles);
                }
            }
        }
#endif
#ifdef __DAV_C220_VEC__
        if (auxPostKind_ == 4U) {
            RunAuxMode2AivRingIdentity(core, cores, auxMTiles, auxNTiles);
        } else if (auxPostKind_ == 1U) {
            RunAuxMode2AivQkvBnsd(core, cores, auxMTiles, auxNTiles, g);
        } else if (auxPostKind_ == 2U || auxPostKind_ == 3U) {
            RunAuxMode2AivSwiGlu(core, cores, auxMTiles, auxNTiles, auxPostKind_ == 3U);
        } else if (auxPostKind_ == 5U) {
            RunAuxMode2AivVaeSrRms(core, cores, auxMTiles, g);
        }
#endif
    }
#endif

#if defined(V30_DUAL_Q) && V30_DUAL_Q
    struct BF16PairStack {
        uint32_t head, qt0, qt1, rows0, rows1, kv, cols, stateBase;
        bool hasQ1, first, last;
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        bool atomicO, r111Split;
#endif
    };

#ifndef R61_PANELS
#define R61_PANELS 0U
#endif
#ifndef R61_CONST_QK
#define R61_CONST_QK 0
#endif
#ifndef R61_FIX_A
#define R61_FIX_A 0
#endif
#ifndef R61_B_ITER
#define R61_B_ITER 6U
#endif
    static_assert(R61_PANELS <= 2U, "R61_PANELS must be 0, 1, or 2");
    __aicore__ inline bool R61Prime(uint32_t seq) const
    {
        return (R61_PANELS > 0U) && MAX_KV_STACK_LEN == 1024U && (qHeads == 56U || qHeads == 28U) &&
               (seq >= 4U * MAX_KV_STACK_LEN) && (auxMode_ == 0U || auxMode_ == 1U);
    }

#if defined(R103_TAIL_TURBO) && R103_TAIL_TURBO
#if R103_TAIL_TURBO >= 2
    __aicore__ inline bool CanRunR103ShortTail(
        bool hasQ1, uint32_t rows0, uint32_t rows1, uint32_t cols, bool singleStack) const
    {
        static_assert(FA4_BF16_STATIC && T016_STRICT_MAX && T016_RESCALE_THRESH_X10 == 0,
                      "R103 short-tail requires strict max (rescaleThreshold == 0.0f)");
        const bool geomOk = hasQ1 && rows0 == 128U && rows1 == 128U && cols > 0U && cols <= 128U &&
                            !singleStack && (scaleValue == 1.0f);
#ifdef __DAV_C220_VEC__
        return geomOk && epilogueOnlineSoftmax.CanRunTurboPair();
#else
        return geomOk;
#endif
    }
#endif
#ifdef __DAV_C220_CUBE__
    __aicore__ __attribute__((noinline)) void RunFallbackQKPair(
        AscendC::GlobalTensor<ElementK> gKTile, AscendC::GlobalTensor<ElementS> gS0,
        AscendC::GlobalTensor<ElementS> gS1, uint32_t rows0, uint32_t rows1, uint32_t cols, bool hasQ1)
    {
        blockMmadQK.RunQKPairOverlappedBF16(gKTile, gS0, gS1, rows0, rows1, cols, hasQ1);
    }

    __aicore__ __attribute__((noinline)) void RunFallbackPVPair(
        AscendC::GlobalTensor<ElementP> gP0, AscendC::GlobalTensor<ElementP> gP1,
        AscendC::GlobalTensor<ElementV> gVStack, AscendC::GlobalTensor<ElementOTmp> gO0,
        AscendC::GlobalTensor<ElementOTmp> gO1, uint32_t rows0, uint32_t rows1, uint32_t cols, bool hasQ1)
    {
        if (hasQ1) {
            blockMmadPV.template RunPVSharedVBF16<true, false, true>(gP0, gVStack, gO0, rows0, cols, softmaxReady);
#if V32_EARLY_PV && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
            blockMmadPV.template RunPVSharedVBF16<false, true, (V30_DUAL_Q_EARLY_SM != 0)>(
                gP1, gVStack, gO1, rows1, cols, softmaxReady);
        } else {
            blockMmadPV.template RunPVSharedVBF16<true, true, true>(gP0, gVStack, gO0, rows0, cols, softmaxReady);
        }
    }
#endif
#ifdef __DAV_C220_VEC__
    __aicore__ __attribute__((noinline)) void RunFallbackSoftmaxPair(
        GlobalTensorBundle& g, uint64_t sp0, uint64_t sp1, uint32_t rows0, uint32_t rows1,
        uint32_t cols, bool isFirst, uint32_t slot0, uint32_t slot1, uint32_t stateBase,
        bool hasQ1, uint32_t& smPing)
    {
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN;
        epilogueOnlineSoftmax(g.gP[sp0], g.gS[sp0], LayoutP(rows0, cols, W), LayoutS(rows0, cols, W),
                              GemmCoord{rows0, cols, D}, isFirst, 0U, rows0, 1U, slot0, stateBase, qkReady,
                              smPing, false, false, false, false);
#if defined(V30_DUAL_Q_EARLY_SM) && V30_DUAL_Q_EARLY_SM && T019_XRAY_STAGE != 3
        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
        if (hasQ1) {
            epilogueOnlineSoftmax(g.gP[sp1], g.gS[sp1], LayoutP(rows1, cols, W), LayoutS(rows1, cols, W),
                                  GemmCoord{rows1, cols, D}, isFirst, 0U, rows1, 1U, slot1, stateBase + 1U,
                                  qkReady, smPing, false, false, false, true);
#if defined(V30_DUAL_Q_EARLY_SM) && V30_DUAL_Q_EARLY_SM && T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
        }
#if !(defined(V30_DUAL_Q_EARLY_SM) && V30_DUAL_Q_EARLY_SM) && T019_XRAY_STAGE != 3
        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
    }
#endif
#endif

#if R107_PV_M256
#if !defined(R102_QK_M256) || !R102_QK_M256
#error R107_PV_M256_requires_R102_QK_M256
#endif
#if !V30_DUAL_Q || V30_SP_PANEL != 128 || !FA4_BF16_UF || !FA4_BF16_UNIFIED_256K_L1 || T016_KV_STACK != 1024 || (R78_PV_SHARED_L0B != 8)
#error R107_PV_M256_requires_v44_dualQ_sp128_uf_l1_256k_stack1024_r78_8
#endif
#if (R107_PV_M256 == 1 || R107_PV_M256 == 3) && ((defined(R100_OTMP_ALIAS) && R100_OTMP_ALIAS) || ((!defined(R100_OTMP_LAYOUT) || (R100_OTMP_LAYOUT == 0)) && defined(R100_OTMP_PAD_BYTES) && (R100_OTMP_PAD_BYTES != 0)))
#error R107_PV_M256_1_or_3_requires_contiguous_ot0_ot1_pair
#endif
#endif

    template <bool Credit, uint32_t R110Mode = 1U>
    __aicore__ inline void ConsumeBF16PairStack(GlobalTensorBundle& g, const BF16PairStack& x, uint32_t pairT,
                                                uint32_t pairCount, uint32_t core, uint32_t seq,
                                                Arch::CrossCoreFlag& retired, bool warmV = false)
    {
        (void)warmV;
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN, PAIR_SLOTS = 3U, LOGICAL_SLOTS = 6U;
        const uint32_t pSlot = pairT % PAIR_SLOTS;
        const uint32_t slot0 = 2U * pSlot;
        const uint32_t slot1 = slot0 + 1U;
        const uint64_t ws0 = static_cast<uint64_t>(core) * LOGICAL_SLOTS + slot0;
        const uint64_t ws1 = static_cast<uint64_t>(core) * LOGICAL_SLOTS + slot1;
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        const bool useR111 = (R110Mode >= 1U) && x.atomicO;
        const uint32_t oSlot0 = useR111
            ? x.stateBase
            : (x.r111Split ? ((pSlot < 2U) ? (x.stateBase + pSlot) : ((x.stateBase == 0U) ? 5U : 4U)) : slot0);
        const uint32_t oSlot1 = useR111 ? (x.stateBase + 1U) : slot1;
        const uint64_t oWs0 = static_cast<uint64_t>(core) * LOGICAL_SLOTS + oSlot0;
        const uint64_t oWs1 = static_cast<uint64_t>(core) * LOGICAL_SLOTS + oSlot1;
#else
        constexpr bool useR111 = false;
        const uint64_t oWs0 = ws0;
        const uint64_t oWs1 = ws1;
#endif
#ifdef __DAV_C220_CUBE__
        (void)pairT;
        (void)pairCount;
        (void)seq;
        (void)retired;
        auto gVStack = g.gV[static_cast<uint64_t>(x.head) * kvHeadStrideV + static_cast<uint64_t>(x.kv) * W * D];

#if R102_QK_M256
        if (x.hasQ1 && x.rows0 == D && x.rows1 == D && x.cols == W && (scaleValue == 1.0f)) {
#else
        if (x.hasQ1 && x.rows0 == D && x.rows1 == D && x.cols == W && !(x.first && x.last)) {
#endif
            const uint32_t fullKv = seq / W;
            const uint64_t nextK = (R61Prime(seq) && x.kv + 3U < fullKv)
                ? (static_cast<uint64_t>(x.head) * kvHeadStrideK + static_cast<uint64_t>(x.kv + 3U) * W * D)
                : 0ULL;
#if R102_QK_M256
            const uint64_t pvP1 = ws0 * D * W + 16384ULL;
#else
            const uint64_t pvP1 = ws1 * D * W;
#endif
            blockMmadPV.RunPVPairSharedVBF16(g.gP[ws0*D*W], g.gP[pvP1], gVStack,
                g.gOTmp[oWs0*D*D], g.gOTmp[oWs1*D*D], softmaxReady, warmV,
                blockMmadQK, g.gK, nextK, R61_PANELS, useR111 && (!x.first));
#if defined(R103_TAIL_TURBO) && (R103_TAIL_TURBO >= 2)
        } else if (CanRunR103ShortTail(x.hasQ1, x.rows0, x.rows1, x.cols, x.first && x.last)) {
            blockMmadPV.RunPVShortTailPairBF16(
                g.gP[ws0 * D * W], gVStack, g.gOTmp[oWs0 * D * D], g.gOTmp[oWs1 * D * D],
                x.cols, softmaxReady, useR111 && (!x.first));
#endif
#if defined(R103_TAIL_TURBO) && R103_TAIL_TURBO
        } else {
            RunFallbackPVPair(g.gP[ws0 * D * W], g.gP[ws1 * D * W], gVStack,
                              g.gOTmp[oWs0 * D * D], g.gOTmp[oWs1 * D * D],
                              x.rows0, x.rows1, x.cols, x.hasQ1);
        }
#else
        } else if (x.hasQ1) {
            blockMmadPV.template RunPVSharedVBF16<true, false, true>(
                g.gP[ws0 * D * W], gVStack, g.gOTmp[ws0 * D * D], x.rows0, x.cols, softmaxReady);
#if V32_EARLY_PV && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
            blockMmadPV.template RunPVSharedVBF16<false, true, (V30_DUAL_Q_EARLY_SM != 0)>(
                g.gP[ws1 * D * W], gVStack, g.gOTmp[ws1 * D * D], x.rows1, x.cols, softmaxReady);
        } else {
            blockMmadPV.template RunPVSharedVBF16<true, true, true>(
                g.gP[ws0 * D * W], gVStack, g.gOTmp[ws0 * D * D], x.rows0, x.cols, softmaxReady);
        }
#endif
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        if (!useR111 || x.last) {
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
        }
#endif
#endif
#ifdef __DAV_C220_VEC__
        if (!useR111 || x.last) {
            const bool roFirst = useR111 ? true : x.first;
            const uint32_t q0_0 = x.qt0 * D;
            const uint64_t o0 = static_cast<uint64_t>(q0_0) * qHeads * D + static_cast<uint64_t>(x.head) * D;
            auto gOOut0 = g.gO[o0];
            detail::h3_try_disable_l2_cache(gOOut0);
#if defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP
            const bool r110ZeroShiftDm1 =
                (R110Mode >= 1U) && (!useR111) && x.hasQ1 && (x.rows0 == 128U) && (x.rows1 == 128U) && (x.cols == 1024U) &&
                (!x.first) && epilogueOnlineSoftmax.CanRunTurboPair();
            epilogueRescaleO.SelectGoBank(0U);
            epilogueRescaleO.SetAllDmOne(r110ZeroShiftDm1);
#else
            epilogueRescaleO.SelectGoBank(0U);
            epilogueRescaleO.SetAllDmOne(false);
#endif
            epilogueRescaleO(gOOut0, g.gOTmp[oWs0 * D * D], g.gOUpdate[static_cast<uint64_t>(core) * D * D], g.gLse,
                             LayoutO(seq, qHeads * D), LayoutOTmp(x.rows0, D, D), LayoutUpdate(x.rows0, D, D),
                             LayoutLse(qHeads, seq), GemmCoord{x.rows0, D, x.cols}, pvReady, x.rows0, 1U, roFirst, x.last,
                             slot0, x.stateBase, D, typename EpilogueRescaleO::SplitKVParams{}, 0, static_cast<int32_t>(seq),
                             seq, x.qt0, 1U, false, false, x.head, {}, false);
            if (x.hasQ1) {
                const uint32_t q0_1 = x.qt1 * D;
                const uint64_t o1 = static_cast<uint64_t>(q0_1) * qHeads * D + static_cast<uint64_t>(x.head) * D;
                auto gOOut1 = g.gO[o1];
                detail::h3_try_disable_l2_cache(gOOut1);
#if defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP
                epilogueRescaleO.SelectGoBank(1U);
                epilogueRescaleO.SetAllDmOne(r110ZeroShiftDm1);
#else
                epilogueRescaleO.SelectGoBank(1U);
                epilogueRescaleO.SetAllDmOne(false);
#endif
                epilogueRescaleO(gOOut1, g.gOTmp[oWs1 * D * D], g.gOUpdate[static_cast<uint64_t>(core) * D * D], g.gLse,
                                 LayoutO(seq, qHeads * D), LayoutOTmp(x.rows1, D, D), LayoutUpdate(x.rows1, D, D),
                                 LayoutLse(qHeads, seq), GemmCoord{x.rows1, D, x.cols}, pvReady, x.rows1, 1U, roFirst, x.last,
                                 slot1, x.stateBase + 1U, D, typename EpilogueRescaleO::SplitKVParams{}, 0,
                                 static_cast<int32_t>(seq), seq, x.qt1, 1U, false, false, x.head, {},
#if V32_EARLY_PV
                                 false);
#else
                                 true);
#endif
            }
        }
#if T019_XRAY_STAGE != 3
        if constexpr (Credit) {
            if (pairT + PAIR_SLOTS < pairCount) {
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired);
            }
        }
#else
        (void)pairCount;
        (void)retired;
#endif
#endif
    }

    template <bool DiagFirst, bool Credit, uint32_t R110Mode = 1U>
    __aicore__ inline void RunStaticBF16DualQLoop(uint32_t core, uint32_t cores, uint32_t seq, GlobalTensorBundle& g,
                                                  uint32_t& smPing, float r110Shift = 0.0f,
                                                  uint64_t headMask = ~0ULL)
    {
        static_assert(FA4_BF16_PRELAUNCH == 5 && STACK_SLOTS == 6,
                      "V30_DUAL_Q requires FA4_BF16_PRELAUNCH=5 (6 logical slots = 3 pair slots)");
        static_assert(T016_SAGE_INT8 == 0 && T016_FP16_SOFTMAX == 0 && T016_STRICT_MAX && T016_STATIC_HD &&
                      !T016_WRITE_LSE && T019_CUBE_ROWSUM == 0 && FA4_BF16_S_BF16 == 1 && FA4_BF16_VEC_V2 == 0);
#if T019_XRAY_STAGE == 1 || T019_XRAY_STAGE == 2 || T019_XRAY_STAGE == 4
#ifdef __DAV_C220_VEC__
        (void)core; (void)cores; (void)seq; (void)g; (void)smPing;
        return;
#endif
#elif T019_XRAY_STAGE == 3
#ifdef __DAV_C220_CUBE__
        (void)core; (void)cores; (void)seq; (void)g; (void)smPing;
        return;
#endif
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
        if (auxMode_ == 2U) {
#ifdef __DAV_C220_CUBE__
            const uint32_t auxMTiles = CeilDiv(auxM_, 128U);
            const uint32_t auxNTiles = CeilDiv(auxN_, 256U);
#if V46_AUX_MODE2_XTILE
            const bool nAligned = ((auxN_ % 256U) == 0U);
            if (nAligned && auxK_ == 3584U && auxSplit_ == 0U) {
                RunAuxMode2FixedK<14U, false>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 5376U && auxSplit_ != 1U) {
                RunAuxMode2FixedK<21U, false>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 7168U && auxSplit_ == 5U) {
                RunAuxMode2FixedK<28U, true, true>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 7168U && auxSplit_ == 1U) {
                RunAuxMode2FixedK<28U, true>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 14336U && auxSplit_ == 1U) {
                RunAuxMode2FixedK<56U, true>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 7168U && auxSplit_ == 0U) {
                RunAuxMode2FixedK<28U, false>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 14336U && auxSplit_ == 0U) {
                RunAuxMode2FixedK<56U, false>(core, cores, auxMTiles, auxNTiles);
            } else
#endif
            {
                const uint32_t auxTotal = auxMTiles * auxNTiles;
                for (uint32_t t = core; t < auxTotal; t += cores) {
                    RunAuxGemmTile(t, auxMTiles, auxNTiles);
                }
            }
#endif
            return;
        }
#endif
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN, PAIR_SLOTS = 3U, LOGICAL_SLOTS = 6U;
        const uint32_t nq = CeilDiv(seq, D);
        const uint32_t nk = CeilDiv(seq, W);
        const uint32_t tail = seq - (nk - 1U) * W;
        const uint32_t npFull = nq / 2U;
        const bool hasTail = ((nq & 1U) != 0U);
        const uint32_t npPerHead = npFull + (hasTail ? 1U : 0U);
        const uint32_t qb = (qPairBegin_ < npPerHead) ? qPairBegin_ : 0U;
        const uint32_t qe = (qPairEnd_ > qb && qPairEnd_ <= npPerHead) ? qPairEnd_ : npPerHead;
        const uint32_t segPairs = (qe <= npFull) ? (qe - qb) : ((qb < npFull) ? (npFull - qb) : 0U);
        const bool segHasTail = hasTail && (qe == npPerHead);
        const uint32_t segPerHead = segPairs + (segHasTail ? 1U : 0U);
#if defined(V32_INHEAD_TAIL) && V32_INHEAD_TAIL
        const bool useInHead = segHasTail && (segPerHead >= cores);
#else
        constexpr bool useInHead = false;
#endif
        uint32_t activeIds[64];
        uint32_t nActiveHeads = 0U;
        for (uint32_t h = 0U; h < qHeads && h < 64U; ++h) {
            if (((headMask >> h) & 1ULL) != 0ULL) {
                activeIds[nActiveHeads++] = h;
            }
        }
        const uint32_t totalGroupsAll = nActiveHeads * segPerHead;
        const uint32_t totalPairs = nActiveHeads * segPairs;
        const uint32_t totalTails = segHasTail ? nActiveHeads : 0U;
        const uint32_t myPairs = (core < totalPairs) ? (1U + (totalPairs - 1U - core) / cores) : 0U;
        const uint32_t startCore = totalPairs % cores;
        const uint32_t firstTail = (core + cores - startCore) % cores;
        const uint32_t myTails = (firstTail < totalTails) ? (1U + (totalTails - 1U - firstTail) / cores) : 0U;
        const uint32_t myGroups = useInHead
            ? ((core < totalGroupsAll) ? (1U + (totalGroupsAll - 1U - core) / cores) : 0U)
            : (myPairs + myTails);
        const uint32_t pairCount = myGroups * nk;
        // Safety for nk==1 (S<=1024): effPre=1 prevents GM/GL 4-slot wrap; for nk>=2: effPre=2 (4 logical ahead!).
        const uint32_t effPre = (nk >= 2U) ? 2U : 1U;
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        const bool r111TailOk = (tail == W) || ((R103_TAIL_TURBO >= 2) && (tail > 0U) && (tail <= 128U));
        const bool r111KernelEligible = (R110Mode >= 1U) && (nk >= 2U) && r111TailOk && (scaleValue == 1.0f) &&
                                        (((nq & 1U) != 0U) || ((seq % D) == 0U));
#endif
        (void)r110Shift;

#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
        const bool doAux = (auxMode_ == 1U) && (auxM_ > 0U) && (auxK_ > 0U) && (auxN_ > 0U);
        const uint32_t auxMTiles = doAux ? CeilDiv(auxM_, 128U) : 0U;
        const uint32_t auxNTiles = doAux ? CeilDiv(auxN_, 256U) : 0U;
        const uint32_t auxTotal = auxMTiles * auxNTiles;
        const uint32_t myAuxTiles = (doAux && core < auxTotal) ? (1U + (auxTotal - 1U - core) / cores) : 0U;
#if V45_KV_WEIGHTED_AUX
        uint64_t auxTotalWeight = 0ULL;
        uint64_t auxAccWeight = 0ULL;
        uint32_t auxIssued = 0U;
        if (doAux && myAuxTiles > 0U && myGroups > 0U) {
            const uint32_t alignedColsSum = (nk - 1U) * RoundUp(W, 16U) + RoundUp(tail, 16U);
            for (uint32_t g2 = 0U; g2 < myGroups; ++g2) {
                uint32_t r0 = 0U, r1 = 0U;
                bool hq1 = false;
                if (useInHead) {
                    const uint32_t gTask = core + g2 * cores;
                    const uint32_t hd = gTask / segPerHead;
                    const uint32_t grpInHead = gTask - hd * segPerHead;
                    const uint32_t tailGrp = (hd % cores + cores - ((hd * segPerHead) % cores)) % cores;
                    if (grpInHead == tailGrp) {
                        r0 = seq - (nq - 1U) * D;
                    } else {
                        hq1 = true;
                        const uint32_t pInHead = qb + ((grpInHead < tailGrp) ? grpInHead : (grpInHead - 1U));
                        const uint32_t q0 = pInHead * 2U;
                        r0 = AscendC::Std::min(D, seq - q0 * D);
                        r1 = AscendC::Std::min(D, seq - (q0 + 1U) * D);
                    }
                } else if (g2 < myPairs) {
                    hq1 = true;
                    const uint32_t pTask = core + g2 * cores;
                    const uint32_t hd = pTask / segPairs;
                    const uint32_t pInHead = qb + (pTask - hd * segPairs);
                    const uint32_t q0 = pInHead * 2U;
                    r0 = AscendC::Std::min(D, seq - q0 * D);
                    r1 = AscendC::Std::min(D, seq - (q0 + 1U) * D);
                } else {
                    r0 = seq - (nq - 1U) * D;
                }
                auxTotalWeight += static_cast<uint64_t>(RoundUp(r0, 16U) + (hq1 ? RoundUp(r1, 16U) : 0U)) * alignedColsSum;
            }
#if V46_AUX_STAGGER4
            const uint64_t phaseNum = static_cast<uint64_t>(7U - 2U * ((core / 5U) & 3U));
            auxAccWeight = (auxTotalWeight * phaseNum) >> 3U;
#else
            auxAccWeight = auxTotalWeight >> 1U;
#endif
        }
#else
        const uint32_t commonLogicalTasks = (qHeads * nq) / cores;
        const uint32_t commonLogicalStacks = commonLogicalTasks * nk;
        const uint32_t auxRounds = doAux ? CeilDiv(auxTotal, cores) : 0U;
        uint32_t auxRound = 0U;
        uint32_t auxNextIssue = commonLogicalStacks + 1U;
        uint32_t auxRem = 0U;
        uint32_t auxStepQ = 0U;
        uint32_t auxStepRem = 0U;
        const uint32_t auxDen = (auxRounds > 0U) ? (2U * auxRounds) : 1U;
        if (doAux && commonLogicalStacks > 0U && auxRounds > 0U) {
            auxNextIssue = commonLogicalStacks / auxDen;
            auxRem = commonLogicalStacks % auxDen;
            auxStepQ = commonLogicalStacks / auxRounds;
            auxStepRem = 2U * (commonLogicalStacks % auxRounds);
        }
        uint32_t logicalIssued = 0U;
#endif
#endif
#endif
        if (myGroups == 0U) {
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
            for (uint32_t a = 0U; a < myAuxTiles; ++a) {
                RunAuxGemmTile(core + a * cores, auxMTiles, auxNTiles);
            }
#endif
#endif
            return;
        }

        const uint64_t base = static_cast<uint64_t>(core) * LOGICAL_SLOTS;
        BF16PairStack ring[PAIR_SLOTS];
        Arch::CrossCoreFlag retired{4};

        uint32_t pairIssued = 0U;
        for (uint32_t gIdx = 0U; gIdx < myGroups; ++gIdx) {
            bool hasQ1 = false;
            uint32_t head = 0U, qt0 = 0U, qt1 = 0U, rows0 = 0U, rows1 = 0U;
            if (useInHead) {
                const uint32_t gTask = core + gIdx * cores;
                head = gTask / segPerHead;
                const uint32_t grpInHead = gTask - head * segPerHead;
                const uint32_t tailGrp = (head % cores + cores - ((head * segPerHead) % cores)) % cores;
                if (grpInHead == tailGrp) {
                    hasQ1 = false;
                    qt0 = nq - 1U;
                    qt1 = qt0;
                    rows0 = seq - qt0 * D;
                    rows1 = 0U;
                } else {
                    hasQ1 = true;
                    const uint32_t pInHead = qb + ((grpInHead < tailGrp) ? grpInHead : (grpInHead - 1U));
                    qt0 = pInHead * 2U;
                    qt1 = qt0 + 1U;
                    rows0 = AscendC::Std::min(D, seq - qt0 * D);
                    rows1 = AscendC::Std::min(D, seq - qt1 * D);
                }
            } else if (gIdx < myPairs) {
                hasQ1 = true;
                const uint32_t pTask = core + gIdx * cores;
                head = pTask / segPairs;
                const uint32_t pInHead = qb + (pTask - head * segPairs);
                qt0 = pInHead * 2U;
                qt1 = qt0 + 1U;
                rows0 = AscendC::Std::min(D, seq - qt0 * D);
                rows1 = AscendC::Std::min(D, seq - qt1 * D);
            } else {
                hasQ1 = false;
                const uint32_t tIdx = firstTail + (gIdx - myPairs) * cores;
                head = tIdx;
                qt0 = nq - 1U;
                qt1 = qt0;
                rows0 = seq - qt0 * D;
                rows1 = 0U;
            }
            head = activeIds[head];
            const uint32_t stateBase = 2U * (gIdx & 1U);
            const uint32_t pairWidth = hasQ1 ? 2U : 1U;
            (void)pairWidth;
#ifdef __DAV_C220_CUBE__
#if T019_XRAY_STAGE != 4
            auto gQ0 = g.gQ[static_cast<uint64_t>(head) * qHeadStride + static_cast<uint64_t>(qt0) * D * D];
            auto gQ1 = g.gQ[static_cast<uint64_t>(head) * qHeadStride + static_cast<uint64_t>(qt1) * D * D];
            detail::h3_try_disable_l2_cache(gQ0);
            detail::h3_try_disable_l2_cache(gQ1);
            blockMmadQK.BeginQPairBF16(gQ0, rows0, gQ1, rows1, hasQ1);
#endif
#endif
            for (uint32_t j = 0U; j < nk; ++j, ++pairIssued) {
                const uint32_t pSlot = pairIssued % PAIR_SLOTS;
                const uint32_t slot0 = 2U * pSlot;
                const uint32_t slot1 = slot0 + 1U;
                const uint32_t phys = j;
                const uint32_t cols = (phys + 1U == nk) ? tail : W;
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
                const bool grpAtomicO = r111KernelEligible && hasQ1 && (rows0 == D) && (rows1 == D);
                ring[pSlot] = BF16PairStack{head, qt0, qt1, rows0, rows1, phys, cols, stateBase, hasQ1, j == 0U,
                                            j + 1U == nk, grpAtomicO, r111KernelEligible};
#else
                ring[pSlot] = BF16PairStack{head, qt0, qt1, rows0, rows1, phys, cols, stateBase, hasQ1, j == 0U,
                                            j + 1U == nk};
#endif
                const uint64_t sp0 = (base + slot0) * D * W;
                const uint64_t sp1 = (base + slot1) * D * W;
                bool warmV = false;
#ifdef __DAV_C220_CUBE__
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                if constexpr (Credit) {
                    if (pairIssued >= PAIR_SLOTS) {
                        Arch::CrossCoreWaitFlag(retired);
                    }
                }
#endif
#if T019_XRAY_STAGE != 4

                V40Job job{};
                if (doAux && myAuxTiles > 0U && auxTotalWeight > 0ULL) {
                    const uint32_t w = (RoundUp(rows0, 16U) +
                        (hasQ1 ? RoundUp(rows1, 16U) : 0U)) * RoundUp(cols, 16U);
                    auxAccWeight += static_cast<uint64_t>(w) * myAuxTiles;
                    if (effPre == 2U && pairIssued >= 2U &&
#if R102_QK_M256
                        (nk > 1U) && (scaleValue == 1.0f) &&
#endif
                        hasQ1 && rows0 == D && rows1 == D && cols == W &&
                        auxIssued < myAuxTiles && auxAccWeight >= auxTotalWeight &&
                        (auxAccWeight - auxTotalWeight) < auxTotalWeight &&
                        auxK_ == 5376U && auxSplit_ != 1U &&
                        (auxN_ == 21504U || auxN_ == 28672U || auxN_ == 10752U || auxN_ == 14336U)) {
                        const auto& x = ring[(pairIssued - 2U) % PAIR_SLOTS];
#if R95_AB
                        job.kind = 2U;
                        job.tile = core + auxIssued * cores;
                        job.mt = auxMTiles;
                        job.nt = auxNTiles;
                        job.loadV = x.hasQ1 && x.rows0 == D && x.rows1 == D &&
                                    x.cols == W && !(x.first && x.last);
                        if (job.loadV) {
                            job.v = g.gV[uint64_t(x.head) * kvHeadStrideV +
                                         uint64_t(x.kv) * W * D];
                            warmV = true;
                        }
#else
                        if (x.hasQ1 && x.rows0 == D && x.rows1 == D && x.cols == W && !(x.first && x.last)) {
                            job.kind = 2U;
                            job.tile = core + auxIssued * cores;
                            job.mt = auxMTiles;
                            job.nt = auxNTiles;
                            job.v = g.gV[static_cast<uint64_t>(x.head) * kvHeadStrideV +
                                         static_cast<uint64_t>(x.kv) * W * D];
                            warmV = true;
                        }
#endif
                    }
                }
#if R94_WARM_V
                const bool idleAux = !doAux || auxIssued == myAuxTiles ||
                                     auxAccWeight < auxTotalWeight;
                if (idleAux && effPre == 2U && pairIssued >= 2U &&
                    hasQ1 && rows0 == D && rows1 == D && cols == W) {
                    const auto& prev = ring[(pairIssued - 2U) % PAIR_SLOTS];
                    if (prev.hasQ1 && prev.rows0 == D && prev.rows1 == D &&
                        prev.cols == W && !(prev.first && prev.last)) {
                        job.kind = 1U;
                        job.v = g.gV[uint64_t(prev.head) * kvHeadStrideV +
                                     uint64_t(prev.kv) * W * D];
                        warmV = true;
                    }
                }
#endif
#if R102_QK_M256
                const bool useConstQk = hasQ1 && rows0 == D && rows1 == D && cols == 1024U && W == 1024U &&
                    (scaleValue == 1.0f);
                const uint64_t qkS1 = sp0 + 16384ULL;
#else
                const bool useConstQk = (job.kind == 2U) ||
                    ((R61_CONST_QK || R61_PANELS > 0U) && hasQ1 && rows0 == D && rows1 == D && cols == 1024U && W == 1024U);
                const uint64_t qkS1 = sp1;
#endif
                if (useConstQk) {
                    const uint32_t fullKv = seq / W;
                    const uint32_t primed = (R61Prime(seq) && j >= 3U && j < fullKv) ? R61_PANELS : 0U;
#if R95_AB
                    blockMmadQK.template RunQKPairAuxPrefetchBF16<3U, true>(
#else
                    blockMmadQK.template RunQKPairAuxPrefetchBF16<R61_B_ITER, false>(
#endif
                        g.gK[static_cast<uint64_t>(head) * kvHeadStrideK + static_cast<uint64_t>(phys) * W * D],
                        g.gS[sp0], g.gS[qkS1], *this, job, primed);
#if defined(R103_TAIL_TURBO) && (R103_TAIL_TURBO >= 2)
                } else if (CanRunR103ShortTail(hasQ1, rows0, rows1, cols, nk <= 1U)) {
                    blockMmadQK.RunQKShortTailPairBF16(
                        g.gK[static_cast<uint64_t>(head) * kvHeadStrideK + static_cast<uint64_t>(phys) * W * D],
                        g.gS[sp0], cols);
#endif
#if defined(R103_TAIL_TURBO) && R103_TAIL_TURBO
                } else {
                    RunFallbackQKPair(
                        g.gK[static_cast<uint64_t>(head) * kvHeadStrideK + static_cast<uint64_t>(phys) * W * D],
                        g.gS[sp0], g.gS[sp1], rows0, rows1, cols, hasQ1);
                }
#else
                } else {
                blockMmadQK.RunQKPairOverlappedBF16(
                    g.gK[static_cast<uint64_t>(head) * kvHeadStrideK + static_cast<uint64_t>(phys) * W * D],
                    g.gS[sp0], g.gS[sp1], rows0, rows1, cols, hasQ1);
                }
#endif
                if (j + 1U == nk) {
                    blockMmadQK.EndQBF16();
                }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#if V45_KV_WEIGHTED_AUX
                if (doAux && myAuxTiles > 0U && auxTotalWeight > 0ULL) {
                    while (auxIssued < myAuxTiles && auxAccWeight >= auxTotalWeight) {
                        const uint32_t tile = core + auxIssued * cores;
                        V40Job* j0 = job.kind == 2U ? &job : nullptr;
#if R61_FIX_A > 0
                        const bool fixed21 = (auxK_ == 5376U) && ((auxM_ & 127U) == 0U) &&
                                             ((auxN_ & 255U) == 0U) && (auxSplit_ != 1U);
                        if (fixed21) {
                            RunAuxGemmTile<true, (R61_FIX_A >= 2)>(tile, auxMTiles, auxNTiles, j0);
                        } else
#endif
                        {
                            RunAuxGemmTile(tile, auxMTiles, auxNTiles, j0);
                        }
                        auxAccWeight -= auxTotalWeight;
                        ++auxIssued;
                    }
                }
#else
                const uint32_t logicalEnd = logicalIssued + pairWidth;
                while (auxRound < auxRounds && auxNextIssue < logicalEnd) {
                    const uint32_t auxTile = auxRound * cores + core;
                    if (auxTile < auxTotal) {
                        RunAuxGemmTile(auxTile, auxMTiles, auxNTiles);
                    }
                    ++auxRound;
                    auxNextIssue += auxStepQ;
                    auxRem += auxStepRem;
                    if (auxRem >= auxDen) {
                        auxRem -= auxDen;
                        ++auxNextIssue;
                    }
                }
                logicalIssued = logicalEnd;
#endif
#endif
#endif
#ifdef __DAV_C220_VEC__
#if V33_SM_PAIR_PIPE && V30_DUAL_Q && V30_SP_PANEL == 128
#if R102_QK_M256
                if (hasQ1 && rows0 == 128U && rows1 == 128U && cols == 1024U &&
                    epilogueOnlineSoftmax.CanRunTurboPair()) {
                    const uint64_t sm1 = sp0 + 16384ULL;
                    epilogueOnlineSoftmax.template RunTurboPair<R110Mode>(g.gP[sp0], g.gS[sp0], g.gP[sm1], g.gS[sm1],
                                                      slot0, stateBase, j == 0U, qkReady, softmaxReady, smPing, r110Shift);
#else
                if (hasQ1 && rows0 == 128U && rows1 == 128U && cols == 1024U &&
                    epilogueOnlineSoftmax.CanRunTurboPair()) {
                    epilogueOnlineSoftmax.RunTurboPair(g.gP[sp0], g.gS[sp0], g.gP[sp1], g.gS[sp1],
                                                      slot0, stateBase, j == 0U, qkReady, softmaxReady, smPing);
#endif
#if defined(R103_TAIL_TURBO) && (R103_TAIL_TURBO >= 2)
                } else if (CanRunR103ShortTail(hasQ1, rows0, rows1, cols, nk <= 1U)) {
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
                    epilogueOnlineSoftmax.RunShortTailPair(
                        g.gP[sp0], g.gS[sp0], cols, slot0, stateBase, j == 0U, qkReady, softmaxReady, grpAtomicO, (R110Mode == 2U) ? r110Shift : 0.0f);
#else
                    epilogueOnlineSoftmax.RunShortTailPair(
                        g.gP[sp0], g.gS[sp0], cols, slot0, stateBase, j == 0U, qkReady, softmaxReady);
#endif
#endif
                } else
#endif
                {
#if defined(R103_TAIL_TURBO) && R103_TAIL_TURBO
                    RunFallbackSoftmaxPair(g, sp0, sp1, rows0, rows1, cols, j == 0U, slot0, slot1,
                                           stateBase, hasQ1, smPing);
#else
                    epilogueOnlineSoftmax(g.gP[sp0], g.gS[sp0], LayoutP(rows0, cols, W), LayoutS(rows0, cols, W),
                                          GemmCoord{rows0, cols, D}, j == 0U, 0U, rows0, 1U, slot0, stateBase, qkReady,
                                          smPing, false, false, false, false);
#if defined(V30_DUAL_Q_EARLY_SM) && V30_DUAL_Q_EARLY_SM && T019_XRAY_STAGE != 3
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
                    if (hasQ1) {
                        epilogueOnlineSoftmax(g.gP[sp1], g.gS[sp1], LayoutP(rows1, cols, W), LayoutS(rows1, cols, W),
                                              GemmCoord{rows1, cols, D}, j == 0U, 0U, rows1, 1U, slot1, stateBase + 1U,
                                              qkReady, smPing, false, false, false, true);
#if defined(V30_DUAL_Q_EARLY_SM) && V30_DUAL_Q_EARLY_SM && T019_XRAY_STAGE != 3
                        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
                    }
#if !(defined(V30_DUAL_Q_EARLY_SM) && V30_DUAL_Q_EARLY_SM) && T019_XRAY_STAGE != 3
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
#endif
                }
#endif
#if T019_XRAY_STAGE != 1
                if (pairIssued >= effPre) {
                    const uint32_t pvPairT = pairIssued - effPre;
                    ConsumeBF16PairStack<Credit, R110Mode>(g, ring[pvPairT % PAIR_SLOTS], pvPairT, pairCount, core, seq, retired, warmV);
                }
#endif
            }
        }
#if T019_XRAY_STAGE != 1
        for (uint32_t t = (pairCount > effPre) ? (pairCount - effPre) : 0U; t < pairCount; ++t) {
            ConsumeBF16PairStack<Credit, R110Mode>(g, ring[t % PAIR_SLOTS], t, pairCount, core, seq, retired);
        }
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
#if V45_KV_WEIGHTED_AUX
        while (auxIssued < myAuxTiles) {
            RunAuxGemmTile(core + auxIssued * cores, auxMTiles, auxNTiles);
            ++auxIssued;
        }
#else
        while (auxRound < auxRounds) {
            const uint32_t auxTile = auxRound * cores + core;
            if (auxTile < auxTotal) {
                RunAuxGemmTile(auxTile, auxMTiles, auxNTiles);
            }
            ++auxRound;
        }
#endif
#endif
#endif
    }
#endif

#if defined(R112_QUAD_Q) && R112_QUAD_Q
    struct BF16QuadStack {
        uint32_t head, qt0, rows0, kv, cols, stateBase, qBank, kvIdx;
        bool isQuad, first, last;
    };

    template <uint32_t R110Mode>
    __aicore__ inline void ConsumeBF16QuadStack(GlobalTensorBundle& g, const BF16QuadStack& x, uint32_t quadT,
                                                uint32_t core, uint32_t seq, bool warmV = false)
    {
        (void)warmV;
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN, LOGICAL_SLOTS = 8U;
        const uint32_t qSlot = quadT & 1U;
        const uint64_t coreBase = static_cast<uint64_t>(core) * LOGICAL_SLOTS;
        const uint64_t spB0 = (coreBase + qSlot * 4U + 0U) * D * W;
        const uint64_t spA0 = (coreBase + qSlot * 4U + 2U) * D * W;
        const uint64_t oBase = coreBase + x.qBank * 4U;
        const uint64_t oA0 = (oBase + 0U) * D * D;
        const uint64_t oA1 = (oBase + 1U) * D * D;
        const uint64_t oB0 = (oBase + 2U) * D * D;
        const uint64_t oB1 = (oBase + 3U) * D * D;
#ifdef __DAV_C220_CUBE__
        auto gVStack = g.gV[static_cast<uint64_t>(x.head) * kvHeadStrideV + static_cast<uint64_t>(x.kv) * W * D];
        if (x.isQuad) {
            const bool doAtomic = !x.first;
            if (x.cols == W) {
                const uint32_t fullKv = seq / W;
                const uint64_t nextK = (R61Prime(seq) && x.kv + 2U < fullKv)
                    ? (static_cast<uint64_t>(x.head) * kvHeadStrideK + static_cast<uint64_t>(x.kv + 2U) * W * D)
                    : 0ULL;
                // Pass 1 (Pair B = Q2,Q3): load V ONCE into L1 and keep V pinned!
                blockMmadPV.template RunPVPairSharedVBF16<BlockMmadQK, true, false>(
                    g.gP[spB0], g.gP[spB0 + 16384ULL], gVStack,
                    g.gOTmp[oB0], g.gOTmp[oB1], softmaxReady, warmV,
                    blockMmadQK, g.gK, 0ULL, 0U, doAtomic);
                // Pass 2 (Pair A = Q0,Q1): 0 bytes V GM/L2 traffic — 100% L1 reuse + prefetch nextK!
                blockMmadPV.template RunPVPairSharedVBF16<BlockMmadQK, false, true>(
                    g.gP[spA0], g.gP[spA0 + 16384ULL], gVStack,
                    g.gOTmp[oA0], g.gOTmp[oA1], softmaxReady, true,
                    blockMmadQK, g.gK, nextK, R61_PANELS, doAtomic);
            } else {
                blockMmadPV.RunPVShortTailQuadBF16(
                    g.gP[spB0], g.gP[spA0], gVStack,
                    g.gOTmp[oB0], g.gOTmp[oB1], g.gOTmp[oA0], g.gOTmp[oA1],
                    x.cols, softmaxReady, doAtomic);
            }
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            if (x.last) {
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
            }
#endif
        } else {
            const uint64_t oTail = (oBase + (x.kvIdx & 3U)) * D * D;
            RunFallbackPVPair(g.gP[spB0], g.gP[spB0], gVStack,
                              g.gOTmp[oTail], g.gOTmp[oTail],
                              x.rows0, 0U, x.cols, false);
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
        }
#endif
#ifdef __DAV_C220_VEC__
        const uint64_t oUpd = static_cast<uint64_t>(core) * D * D;
        if (x.isQuad) {
            if (x.last) {
                // Q2 (Pair B, slot 0, gl in gmUbTensor[stateBase]) -> waits pvReady ONCE!
                const uint32_t qts[4] = {x.qt0 + 2U, x.qt0 + 3U, x.qt0 + 0U, x.qt0 + 1U};
                const uint64_t ots[4] = {oB0, oB1, oA0, oA1};
                const uint32_t glBanks[4] = {1U, 1U, 0U, 0U};
                const uint32_t stSlots[4] = {x.stateBase, x.stateBase + 1U, x.stateBase, x.stateBase + 1U};
                for (uint32_t kq = 0U; kq < 4U; ++kq) {
                    const uint64_t outOff =
                        static_cast<uint64_t>(qts[kq] * D) * qHeads * D + static_cast<uint64_t>(x.head) * D;
                    auto gOOut = g.gO[outOff];
                    detail::h3_try_disable_l2_cache(gOOut);
                    epilogueRescaleO.SelectGoBank(kq & 1U);
                    epilogueRescaleO.SelectGlBank(glBanks[kq]);
                    epilogueRescaleO.SetAllDmOne(false);
                    epilogueRescaleO(gOOut, g.gOTmp[ots[kq]], g.gOUpdate[oUpd], g.gLse,
                                     LayoutO(seq, qHeads * D), LayoutOTmp(D, D, D), LayoutUpdate(D, D, D),
                                     LayoutLse(qHeads, seq), GemmCoord{D, D, x.cols}, pvReady, D, 1U,
                                     true, true, 0U, stSlots[kq], D, typename EpilogueRescaleO::SplitKVParams{},
                                     0, static_cast<int32_t>(seq), seq, qts[kq], 1U, false, false, x.head, {},
                                     kq > 0U);
                }
                epilogueRescaleO.SelectGlBank(0U);
            }
        } else {
            const uint64_t oTail = (oBase + (x.kvIdx & 3U)) * D * D;
            const uint32_t dmSlot = (x.kvIdx % 3U) * 2U;
            const uint64_t outOff =
                static_cast<uint64_t>(x.qt0 * D) * qHeads * D + static_cast<uint64_t>(x.head) * D;
            auto gOOut = g.gO[outOff];
            detail::h3_try_disable_l2_cache(gOOut);
            epilogueRescaleO.SelectGoBank(0U);
            epilogueRescaleO.SelectGlBank(0U);
            epilogueRescaleO.SetAllDmOne(false);
            epilogueRescaleO(gOOut, g.gOTmp[oTail], g.gOUpdate[oUpd], g.gLse,
                             LayoutO(seq, qHeads * D), LayoutOTmp(x.rows0, D, D), LayoutUpdate(x.rows0, D, D),
                             LayoutLse(qHeads, seq), GemmCoord{x.rows0, D, x.cols}, pvReady, x.rows0, 1U,
                             x.first, x.last, dmSlot, x.stateBase, D, typename EpilogueRescaleO::SplitKVParams{},
                             0, static_cast<int32_t>(seq), seq, x.qt0, 1U, false, false, x.head, {}, false);
        }
#endif
    }

#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
    template <uint32_t R110Mode>
    __aicore__ __attribute__((noinline)) void RunStaticBF16KvOuterPinLoop(
        uint32_t core, uint32_t cores, uint32_t seq, GlobalTensorBundle& g, float r110Shift = 0.0f,
        uint64_t headMask = ~0ULL)
    {
        static_assert(R110Mode >= 1U && R112_QUAD_Q && R111_FIXPIPE_ATOMIC_O && R110_ZERO_SHIFT_EXP);
        uint32_t safeIds[64];
        uint32_t M = 0U;
        for (uint32_t h = 0U; h < qHeads && h < 64U; ++h) {
            if (((headMask >> h) & 1ULL) != 0ULL) {
                safeIds[M++] = h;
            }
        }
        if (M == 0U) {
            return;
        }
        constexpr uint32_t D = 128U;
        constexpr uint32_t PRELAUNCH = static_cast<uint32_t>(R116_PRELAUNCH);
        constexpr uint32_t SP_SLOTS_U32 = PRELAUNCH + 1U;
        constexpr uint64_t SP_SLOTS = static_cast<uint64_t>(SP_SLOTS_U32);
        constexpr uint64_t SP_SLOT_ELEMS = 7ULL * 32768ULL;          // 229,376 bf16 = 448 KiB (Core-19 tail pitch=128 safe)
        constexpr uint64_t SP_TOTAL_BYTES = 20ULL * SP_SLOTS * SP_SLOT_ELEMS * 2ULL;
        const uint32_t seqAlign = RoundUp(seq, 64U);
        const uint64_t oSlotElems = static_cast<uint64_t>(seqAlign) * D;              // <= 8.125 MiB
        const uint64_t oTotalBytes = 2ULL * oSlotElems * 4ULL;                        // <= 16.25 MiB (64 KiB aligned)
        const uint64_t lHeadElems = 20ULL * static_cast<uint64_t>(seqAlign);          // <= 1.27 MiB (2.54 MiB total)
        // Total workspace <= 26.25 + 16.25 + 2.54 = 45.04 MiB << 51.25 MiB existing p0.workspace!

        AscendC::GlobalTensor<bfloat16_t> gS16;
        AscendC::GlobalTensor<bfloat16_t> gP16;
        AscendC::GlobalTensor<float> gOAcc;
        AscendC::GlobalTensor<float> gLPerCore;
        gS16.SetGlobalBuffer((__gm__ bfloat16_t*)r116WsBase_);
        gP16.SetGlobalBuffer((__gm__ bfloat16_t*)r116WsBase_);
        gOAcc.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES));
        gLPerCore.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES + oTotalBytes));

        const uint32_t kvBlk = RoundUp(CeilDiv(seq, cores), 64U);  // <= 832 for seq <= 16640, cores == 20
        const uint32_t activeCores = AscendC::Std::min(cores, CeilDiv(seq, kvBlk));
        const uint32_t kvStart = core * kvBlk;
        const uint32_t myCols = (kvStart < seq) ? AscendC::Std::min(kvBlk, seq - kvStart) : 0U;
        const uint32_t fullQ = seq / D;
        const uint32_t remQ = seq - fullQ * D;
        const uint32_t nPairs = fullQ / 2U;
        const uint32_t nTailTiles = (fullQ & 1U) + ((remQ > 0U) ? 1U : 0U);
        const uint32_t nQGroups = nPairs + nTailTiles;

        Arch::CrossCoreFlag headDoneFlag{4U};
        Arch::CrossCoreFlag slotFreeFlag{5U};

#ifdef __DAV_C220_VEC__
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t vCore = core * 2U + subIdx;
        const uint32_t vCores = cores * 2U;
        // Zero BOTH double-buffered O head slots at kernel entry (ZERO gL zeroing needed!)
        epilogueOnlineSoftmax.ZeroKvOuterSlotsBF16(gOAcc, seq, vCore, vCores);
        Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
#endif
#ifdef __DAV_C220_CUBE__
        // L2-bypassed views of gK & gV (read ONCE per head into 416 KiB L1!)
        AscendC::GlobalTensor<ElementK> gKBypass = g.gK;
        AscendC::GlobalTensor<ElementV> gVBypass = g.gV;
        detail::h3_try_disable_l2_cache(gKBypass);
        detail::h3_try_disable_l2_cache(gVBypass);
        // Prefetch first safe head K_pin IN PARALLEL with ZeroKvOuterSlotsBF16 before waiting slotFreeFlag!
        if (myCols > 0U && M > 0U) {
            const uint32_t firstHead = safeIds[0U];
            blockMmadQK.LoadKvOuterKPinBF16(
                gKBypass[static_cast<uint64_t>(firstHead) * kvHeadStrideK + static_cast<uint64_t>(kvStart) * D],
                myCols);
        }
        // Wait for initial zeroing of both O head slots
        Arch::CrossCoreWaitFlag(slotFreeFlag);
#if defined(R117_QK256X64) && R117_QK256X64
        uint32_t cBank = 0U;
#endif
#endif

        for (uint32_t j = 0U; j < M; ++j) {
            const uint32_t head = safeIds[j];
            const uint32_t hSlot = j & 1U;
            auto gOSlot = gOAcc[hSlot * oSlotElems];
            auto gLSlotCore = gLPerCore[hSlot * lHeadElems + static_cast<uint64_t>(core) * seqAlign];

#ifdef __DAV_C220_CUBE__
            if (j >= 2U) {
                // Ensure AIV finished finalizing & zeroing hSlot from logical j - 2!
                Arch::CrossCoreWaitFlag(slotFreeFlag);
            }
            if (myCols > 0U) {
                auto gVSlice = gVBypass[static_cast<uint64_t>(head) * kvHeadStrideV +
                                        static_cast<uint64_t>(kvStart) * D];
                // V_pin loads hidden behind QK(0), QK(1), QK(2) (PRELAUNCH=2!)
                blockMmadPV.LoadKvOuterVPinBF16(gVSlice, myCols);

                const uint64_t hQOff = static_cast<uint64_t>(head) * qHeadStride;
                const bool isCore832 = (myCols == 832U);
                bool qPrimed = false;
                uint32_t grpHist[SP_SLOTS_U32] = {};
                uint32_t qSlot = 0U;
                uint32_t pSlot = 0U;
                for (uint32_t t = 0U; t < nQGroups; ++t) {
                    const uint32_t grp = (t + core * 3U) % nQGroups;
                    grpHist[qSlot] = grp;
                    const bool isPair = (grp < nPairs);
                    const uint32_t tailIdx = grp - nPairs;
                    const uint32_t qt0 = isPair ? (grp * 2U) : (nPairs * 2U + tailIdx);
                    const uint32_t rows0 = isPair ? D : (((fullQ & 1U) != 0U && tailIdx == 0U) ? D : remQ);
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS;
                    if (++qSlot == SP_SLOTS_U32) {
                        qSlot = 0U;
                    }

                    const bool doPV = (t >= PRELAUNCH);
                    const uint32_t pGrp = doPV ? grpHist[pSlot] : 0U;
                    const bool pIsPair = doPV && (pGrp < nPairs);
                    const uint64_t pSpOff = doPV
                                                ? ((static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS)
                                                : 0ULL;
                    const bool isFastPair = isCore832 && isPair;
                    const bool pIsFastPair = isCore832 && pIsPair;

                    auto gQ0 = r116GQRaw_[hQOff + static_cast<uint64_t>(qt0) * D * D];
                    if (isFastPair) {
                        blockMmadQK.RunKvOuterQK832BF16(
                            gQ0, gS16[spOff], t == 0U, t + 1U == nQGroups, qPrimed, qkReady
#if defined(R117_QK256X64) && R117_QK256X64
                            , cBank
#endif
                        );
                        qPrimed = false;
                    } else {
                        auto gQ1 = r116GQRaw_[hQOff + static_cast<uint64_t>(qt0 + (isPair ? 1U : 0U)) * D * D];
                        blockMmadQK.RunKvOuterQKBF16(
                            gQ0, gQ1, rows0, isPair, myCols, gS16[spOff],
                            t == 0U, t + 1U == nQGroups, qkReady
#if defined(R117_QK256X64) && R117_QK256X64
                            , cBank
#endif
                        );
                    }

                    // Prefetch next safe head's K_pin IMMEDIATELY after last QK releases EV4 (hidden behind PRELAUNCH drain PVs!)
                    if ((t + 1U == nQGroups) && (j + 1U < M)) {
                        const uint32_t nextHead = safeIds[j + 1U];
                        auto gNextK = gKBypass[static_cast<uint64_t>(nextHead) * kvHeadStrideK +
                                               static_cast<uint64_t>(kvStart) * D];
                        blockMmadQK.LoadKvOuterKPinBF16(gNextK, myCols);
                    }

                    if (doPV) {
                        if (++pSlot == SP_SLOTS_U32) {
                            pSlot = 0U;
                        }
                        const uint32_t pTailIdx = pGrp - nPairs;
                        const uint32_t pQt0 = pIsPair ? (pGrp * 2U) : (nPairs * 2U + pTailIdx);
                        const uint32_t pRows0 = pIsPair ? D : (((fullQ & 1U) != 0U && pTailIdx == 0U) ? D : remQ);
                        const uint64_t o0Off = static_cast<uint64_t>(pQt0 * D) * D;
                        const uint64_t o1Off = static_cast<uint64_t>((pQt0 + (pIsPair ? 1U : 0U)) * D) * D;
                        if (pIsFastPair) {
                            const uint32_t nextGrp = (t + 1U < nQGroups) ? ((t + 1U + core * 3U) % nQGroups) : nPairs;
                            const bool prefNextQ = (t + 1U < nQGroups) && (nextGrp < nPairs);
                            const uint64_t nextQOff = prefNextQ ? (hQOff + static_cast<uint64_t>(nextGrp * 2U) * D * D) : 0ULL;
                            blockMmadPV.RunKvOuterPV832BF16(
                                gP16[pSpOff], gOSlot[o0Off], gOSlot[o1Off],
                                t == PRELAUNCH, false, prefNextQ, r116GQRaw_[nextQOff], softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                                , cBank
#endif
                            );
                            qPrimed = prefNextQ;
                        } else {
                            blockMmadPV.RunKvOuterPVBF16(
                                gP16[pSpOff], gOSlot[o0Off], gOSlot[o1Off], pRows0, pIsPair, myCols,
                                t == PRELAUNCH, false, softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                                , cBank
#endif
                            );
                        }
                    }
                }
                // Drain final min(PRELAUNCH, nQGroups) PVs of this head & release V_pin on last!
                const uint32_t drainCnt = (nQGroups >= PRELAUNCH) ? PRELAUNCH : nQGroups;
                for (uint32_t d = 0U; d < drainCnt; ++d) {
                    const uint32_t pGrp = grpHist[pSlot];
                    const bool pIsPair = (pGrp < nPairs);
                    const uint32_t pTailIdx = pGrp - nPairs;
                    const uint32_t pQt0 = pIsPair ? (pGrp * 2U) : (nPairs * 2U + pTailIdx);
                    const uint32_t pRows0 = pIsPair ? D : (((fullQ & 1U) != 0U && pTailIdx == 0U) ? D : remQ);
                    const uint64_t pSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS;
                    if (++pSlot == SP_SLOTS_U32) {
                        pSlot = 0U;
                    }
                    const uint64_t o0Off = static_cast<uint64_t>(pQt0 * D) * D;
                    const uint64_t o1Off = static_cast<uint64_t>((pQt0 + (pIsPair ? 1U : 0U)) * D) * D;
                    if (isCore832 && pIsPair) {
                        blockMmadPV.RunKvOuterPV832BF16(
                            gP16[pSpOff], gOSlot[o0Off], gOSlot[o1Off],
                            (nQGroups <= PRELAUNCH) && (d == 0U), (d + 1U == drainCnt), false,
                            r116GQRaw_[0U], softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                            , cBank
#endif
                        );
                    } else {
                        blockMmadPV.RunKvOuterPVBF16(
                            gP16[pSpOff], gOSlot[o0Off], gOSlot[o1Off], pRows0, pIsPair, myCols,
                            (nQGroups <= PRELAUNCH) && (d == 0U), (d + 1U == drainCnt), softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                            , cBank
#endif
                        );
                    }
                }
            }
            // Signal paired AIV that ALL Cube PIPE_FIX atomics for this head hit L2!
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(headDoneFlag);
#endif

#ifdef __DAV_C220_VEC__
            if (myCols > 0U) {
                const uint32_t finTrig = (nQGroups > PRELAUNCH) ? PRELAUNCH : (nQGroups - 1U);
                uint32_t qSlot = 0U;
                for (uint32_t t = 0U; t < nQGroups; ++t) {
                    const uint32_t grp = (t + core * 3U) % nQGroups;
                    const bool isPair = (grp < nPairs);
                    const uint32_t tailIdx = grp - nPairs;
                    const uint32_t qt0 = isPair ? (grp * 2U) : (nPairs * 2U + tailIdx);
                    const uint32_t rows0 = isPair ? D : (((fullQ & 1U) != 0U && tailIdx == 0U) ? D : remQ);
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS;
                    if (++qSlot == SP_SLOTS_U32) {
                        qSlot = 0U;
                    }
                    epilogueOnlineSoftmax.template RunKvOuterSoftmaxBF16<R110Mode>(
                        gP16[spOff], gS16[spOff], gLSlotCore, qt0 * D, rows0, isPair,
                        myCols, qkReady, softmaxReady, r110Shift);

                    // V7 Deep-Prelaunch Deferred Finalize of head-1 at t==finTrig: primes (PRELAUNCH+1)
                    // softmaxReady tokens for Cube so FinalizeAndZero(head-1) + 2x CrossCoreBarrier
                    // hides 100% behind Cube PV(0..PRELAUNCH) + QK(PRELAUNCH+1..2*PRELAUNCH+1)!
                    if (j >= 1U && t == finTrig) {
                        const uint32_t prevHead = safeIds[j - 1U];
                        const uint32_t prevSlot = (j - 1U) & 1U;
                        const bool needZero = ((j - 1U) + 2U < M);
                        Arch::CrossCoreWaitFlag(headDoneFlag);
                        Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                        epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                            gOAcc[prevSlot * oSlotElems], gLPerCore[prevSlot * lHeadElems],
                            g.gO, prevHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
                        if (needZero) {
                            Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                        }
                    }
                }
            } else if (j >= 1U) {
                const uint32_t prevHead = safeIds[j - 1U];
                const uint32_t prevSlot = (j - 1U) & 1U;
                const bool needZero = ((j - 1U) + 2U < M);
                Arch::CrossCoreWaitFlag(headDoneFlag);
                Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                    gOAcc[prevSlot * oSlotElems], gLPerCore[prevSlot * lHeadElems],
                    g.gO, prevHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
                if (needZero) {
                    Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                }
            }
#endif
        }
#ifdef __DAV_C220_VEC__
        if (M > 0U) {
            const uint32_t lastHead = safeIds[M - 1U];
            const uint32_t lastSlot = (M - 1U) & 1U;
            Arch::CrossCoreWaitFlag(headDoneFlag);
            Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
            epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                gOAcc[lastSlot * oSlotElems], gLPerCore[lastSlot * lHeadElems],
                g.gO, lastHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, false);
        }
#endif
    }
#endif


#if defined(R117_INTERLEAVE) && R117_INTERLEAVE && defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
#ifdef __DAV_C220_CUBE__
    template <bool Odd, uint32_t S>
    __aicore__ static constexpr uint32_t Ilv7PhysPanel()
    {
#if defined(R117_ILV_P64MID) && R117_ILV_P64MID
        // Odd==false (orderA): {0, 6, 1, 2, 3, 4, 5}
        // Odd==true  (orderB): {5, 6, 1, 2, 3, 4, 0}
        if constexpr (S == 0U) {
            return Odd ? 5U : 0U;
        } else if constexpr (S == 1U) {
            return 6U;
        } else if constexpr (S == 6U) {
            return Odd ? 0U : 5U;
        } else {
            return S - 1U;
        }
#else
        return S;
#endif
    }

    template <bool Odd, uint32_t S>
    __aicore__ static constexpr uint32_t Ilv7PanelW()
    {
        return (Ilv7PhysPanel<Odd, S>() == 6U) ? 64U : 128U;
    }

    template <bool Odd, uint32_t S>
    __aicore__ inline void Ilv7Fused832MidStep(
        AscendC::GlobalTensor<bfloat16_t>& sNext,
        AscendC::GlobalTensor<bfloat16_t>& pPrev,
        AscendC::GlobalTensor<float>& oAccPrev,
        bool waitKBack, bool releaseKPin, bool waitVBack, bool releaseVPin,
        bool prefNextQ, AscendC::GlobalTensor<ElementQ>& gNextQ,
        bool prefNextP, AscendC::GlobalTensor<bfloat16_t>& pNext,
        bool keepKV,
        Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& smReady)
    {
        static_assert(S >= 1U && S <= 6U, "Ilv7Fused832MidStep is for S=1..6");
        constexpr uint32_t PP = Ilv7PhysPanel<Odd, S>();
        constexpr uint32_t W = Ilv7PanelW<Odd, S>();
        constexpr bool SEGKV_EN = (R117_ILV_SEGKV != 0);
        constexpr bool NEXT_ODD = (R117_ILV_KEEPKV != 0) ? (!Odd) : false;

        blockMmadQK.MmadAndStoreIlv7QK(
            sNext[PP * 16384U], 128U, 128U, W, W, false, (S == 6U), false, (S == 6U) && keepKV);
        if constexpr (S == 6U) {
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
            (void)qkReady;
#endif
        }
        blockMmadPV.MmadIlv7PV(128U, W, false, (S == 6U), false, (S == 6U) && keepKV);
        if constexpr (S + 2U < 7U) {
            constexpr uint32_t PP2 = Ilv7PhysPanel<Odd, S + 2U>();
            constexpr uint32_t W2 = Ilv7PanelW<Odd, S + 2U>();
            blockMmadPV.LoadIlv2PPanelToL1((S + 2U) & 1U, pPrev[PP2 * 16384U], 128U, W2, W2);
        }
#if defined(R117_ILV_P0PREF) && R117_ILV_P0PREF
        if constexpr (S == 3U) {
            if (prefNextQ) {
                blockMmadQK.LoadIlv2QToL1(gNextQ, 128U);
            }
        }
#else
        if constexpr (S == 5U) {
            if (prefNextQ) {
                blockMmadQK.LoadIlv2QToL1(gNextQ, 128U);
            }
        }
#endif
        if constexpr (S < 6U) {
            constexpr uint32_t NPP = Ilv7PhysPanel<Odd, S + 1U>();
            constexpr uint32_t NW = Ilv7PanelW<Odd, S + 1U>();
            // Under SEGKV_EN, S==2 loads NPP==2 (first panel of Back segment {2,3,4,5}) -> wait EV6/EV7!
            const bool wkBack = SEGKV_EN && (S == 2U) && waitKBack;
            const bool wvBack = SEGKV_EN && (S == 2U) && waitVBack;
            blockMmadQK.LoadIlv7KPanelToL0(NPP, NW, false, wkBack, (S == 5U) && releaseKPin, SEGKV_EN);
            blockMmadPV.LoadIlv7VPanelToL0(NPP, NW, false, wvBack, (S == 5U) && releaseVPin, SEGKV_EN);
            blockMmadPV.LoadIlv2PPanelToL0((S + 1U) & 1U, 128U, 128U, NW);
#if defined(R117_ILV_P0PREF) && R117_ILV_P0PREF
            if constexpr (S == 5U) {
                if (prefNextP) {
                    constexpr uint32_t NP0 = Ilv7PhysPanel<NEXT_ODD, 0U>();
                    constexpr uint32_t NW0 = Ilv7PanelW<NEXT_ODD, 0U>();
                    constexpr uint32_t NP1 = Ilv7PhysPanel<NEXT_ODD, 1U>();
                    constexpr uint32_t NW1 = Ilv7PanelW<NEXT_ODD, 1U>();
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                    Arch::CrossCoreWaitFlag(smReady);
#else
                    (void)smReady;
#endif
                    blockMmadPV.LoadIlv2PPanelToL1(0U, pNext[NP0 * 16384U], 128U, NW0, NW0);
                    blockMmadPV.LoadIlv2PPanelToL1(1U, pNext[NP1 * 16384U], 128U, NW1, NW1);
                }
            }
#else
            (void)prefNextP;
            (void)pNext;
            (void)smReady;
#endif
        } else {
            blockMmadPV.StoreIlv2OAtomic(oAccPrev, 128U);
            constexpr uint32_t NP0 = Ilv7PhysPanel<NEXT_ODD, 0U>();
            constexpr uint32_t NW0 = Ilv7PanelW<NEXT_ODD, 0U>();
            if (prefNextQ) {
                blockMmadQK.LoadIlv2QToL0(128U, 128U);
                if (!keepKV) {
                    blockMmadQK.LoadIlv2KPanelToL0(NP0, NW0, false, false);
                }
            }
#if defined(R117_ILV_P0PREF) && R117_ILV_P0PREF
            if (prefNextP) {
                if (!keepKV) {
                    blockMmadPV.LoadIlv2VPanelToL0(NP0, NW0, false, false);
                }
                blockMmadPV.LoadIlv2PPanelToL0(0U, 128U, 128U, NW0);
            }
#endif
        }
    }

    template <bool Odd>
    __aicore__ __attribute__((noinline)) void RunIlv7Fused832BF16(
        AscendC::GlobalTensor<ElementQ> gQNext, AscendC::GlobalTensor<bfloat16_t> sNext,
        AscendC::GlobalTensor<bfloat16_t> pPrev, AscendC::GlobalTensor<float> oAccPrev,
        bool waitKPin, bool releaseKPin, bool waitVPin, bool releaseVPin,
        bool l0Primed, bool p0Primed, bool reuseKV, bool keepKV,
        bool prefNextQ, AscendC::GlobalTensor<ElementQ> gQNext2,
        bool prefNextP, AscendC::GlobalTensor<bfloat16_t> pNext,
        Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& smReady)
    {
        constexpr uint32_t P0 = Ilv7PhysPanel<Odd, 0U>();
        constexpr uint32_t W0 = Ilv7PanelW<Odd, 0U>();
        constexpr uint32_t P1 = Ilv7PhysPanel<Odd, 1U>();
        constexpr uint32_t W1 = Ilv7PanelW<Odd, 1U>();
        constexpr uint32_t P2 = Ilv7PhysPanel<Odd, 2U>();
        constexpr uint32_t W2 = Ilv7PanelW<Odd, 2U>();

        if (!l0Primed) {
            blockMmadQK.LoadIlv2QToL1(gQNext, 128U);
            blockMmadQK.LoadIlv2QToL0(128U, 128U);
            blockMmadQK.LoadIlv2KPanelToL0(P0, W0, waitKPin, false);
        }
        blockMmadQK.MmadAndStoreIlv7QK(
            sNext[P0 * 16384U], 128U, 128U, W0, W0, true, false, reuseKV, false);
        if (!p0Primed) {
            blockMmadPV.LoadIlv2VPanelToL0(P0, W0, waitVPin, false);
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            Arch::CrossCoreWaitFlag(smReady);
#else
            (void)smReady;
#endif
            blockMmadPV.LoadIlv2PPanelToL1(0U, pPrev[P0 * 16384U], 128U, W0, W0);
            blockMmadPV.LoadIlv2PPanelToL1(1U, pPrev[P1 * 16384U], 128U, W1, W1);
            blockMmadPV.LoadIlv2PPanelToL0(0U, 128U, 128U, W0);
        } else {
            blockMmadPV.LoadIlv2PPanelToL1(0U, pPrev[P2 * 16384U], 128U, W2, W2);
        }

        blockMmadPV.MmadIlv7PV(128U, W0, true, false, reuseKV, false);
        if (!p0Primed) {
            blockMmadPV.LoadIlv2PPanelToL1(0U, pPrev[P2 * 16384U], 128U, W2, W2);
        }
        blockMmadQK.LoadIlv2KPanelToL0(P1, W1, false, false);
        blockMmadPV.LoadIlv2VPanelToL0(P1, W1, false, false);
        blockMmadPV.LoadIlv2PPanelToL0(1U, 128U, 128U, W1);

        Ilv7Fused832MidStep<Odd, 1U>(sNext, pPrev, oAccPrev, waitKPin, releaseKPin, waitVPin, releaseVPin, prefNextQ, gQNext2, prefNextP, pNext, keepKV, qkReady, smReady);
        Ilv7Fused832MidStep<Odd, 2U>(sNext, pPrev, oAccPrev, waitKPin, releaseKPin, waitVPin, releaseVPin, prefNextQ, gQNext2, prefNextP, pNext, keepKV, qkReady, smReady);
        Ilv7Fused832MidStep<Odd, 3U>(sNext, pPrev, oAccPrev, waitKPin, releaseKPin, waitVPin, releaseVPin, prefNextQ, gQNext2, prefNextP, pNext, keepKV, qkReady, smReady);
        Ilv7Fused832MidStep<Odd, 4U>(sNext, pPrev, oAccPrev, waitKPin, releaseKPin, waitVPin, releaseVPin, prefNextQ, gQNext2, prefNextP, pNext, keepKV, qkReady, smReady);
        Ilv7Fused832MidStep<Odd, 5U>(sNext, pPrev, oAccPrev, waitKPin, releaseKPin, waitVPin, releaseVPin, prefNextQ, gQNext2, prefNextP, pNext, keepKV, qkReady, smReady);
        Ilv7Fused832MidStep<Odd, 6U>(sNext, pPrev, oAccPrev, waitKPin, releaseKPin, waitVPin, releaseVPin, prefNextQ, gQNext2, prefNextP, pNext, keepKV, qkReady, smReady);
    }

    __aicore__ __attribute__((noinline)) void RunIlv2FusedGenBF16(
        AscendC::GlobalTensor<ElementQ> gQNext, AscendC::GlobalTensor<bfloat16_t> sNext,
        AscendC::GlobalTensor<bfloat16_t> pPrev, AscendC::GlobalTensor<float> oAccPrev,
        uint32_t qRows, uint32_t pRows, uint32_t myCols,
        bool waitKPin, bool releaseKPin, bool waitVPin, bool releaseVPin,
        Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& smReady)
    {
        constexpr bool SEGKV_EN = (R117_ILV_SEGKV != 0);
        const bool useSeg = SEGKV_EN && (myCols == 832U);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const uint32_t qRnd = RoundUp(qRows, 16U);
        const uint32_t pRnd = RoundUp(pRows, 16U);
        const uint32_t w0 = AscendC::Std::min(128U, myCols);
        const uint32_t pitch0 = (w0 == 64U) ? 64U : 128U;

        blockMmadQK.LoadIlv2QToL1(gQNext, qRows);
        blockMmadQK.LoadIlv2QToL0(qRows, qRnd);
        blockMmadQK.LoadIlv7KPanelToL0(0U, w0, waitKPin, false, releaseKPin && (nPanels == 1U), useSeg);
        blockMmadPV.LoadIlv7VPanelToL0(0U, w0, waitVPin, false, releaseVPin && (nPanels == 1U), useSeg);
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#else
        (void)smReady;
#endif
        blockMmadPV.LoadIlv2PPanelToL1(0U, pPrev[0U], pRows, w0, pitch0);
        if (nPanels > 1U) {
            const uint32_t w1 = AscendC::Std::min(128U, myCols - 128U);
            const uint32_t pitch1 = (w1 == 64U) ? 64U : 128U;
            blockMmadPV.LoadIlv2PPanelToL1(1U, pPrev[16384U], pRows, w1, pitch1);
        }
        blockMmadPV.LoadIlv2PPanelToL0(0U, pRows, pRnd, w0);

        for (uint32_t p = 0U; p < nPanels; ++p) {
            const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
            const uint32_t pitch = (w == 64U) ? 64U : 128U;
            blockMmadQK.MmadAndStoreIlv2QK(
                sNext[p * 16384U], qRows, qRnd, w, pitch, (p == 0U), (p + 1U == nPanels));
            if (p + 1U == nPanels) {
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
                (void)qkReady;
#endif
            }
            blockMmadPV.MmadIlv2PV(pRnd, w, (p == 0U), (p + 1U == nPanels));
            if (p + 2U < nPanels) {
                const uint32_t w2 = AscendC::Std::min(128U, myCols - (p + 2U) * 128U);
                const uint32_t pitch2 = (w2 == 64U) ? 64U : 128U;
                blockMmadPV.LoadIlv2PPanelToL1((p + 2U) & 1U, pPrev[(p + 2U) * 16384U], pRows, w2, pitch2);
            }
            if (p + 1U < nPanels) {
                const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                // Under useSeg, p+1 == 2 is panel 2 (first panel of Back segment {2,3,4,5})!
                const bool wkBack = useSeg && (p + 1U == 2U) && waitKPin;
                const bool wvBack = useSeg && (p + 1U == 2U) && waitVPin;
                blockMmadQK.LoadIlv7KPanelToL0(p + 1U, nw, false, wkBack, releaseKPin && (p + 2U == nPanels), useSeg);
                blockMmadPV.LoadIlv7VPanelToL0(p + 1U, nw, false, wvBack, releaseVPin && (p + 2U == nPanels), useSeg);
                blockMmadPV.LoadIlv2PPanelToL0((p + 1U) & 1U, pRows, pRnd, nw);
            } else {
                blockMmadPV.StoreIlv2OAtomic(oAccPrev, pRows);
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunIlv2QKOnlyBF16(
        AscendC::GlobalTensor<ElementQ> gQ, AscendC::GlobalTensor<bfloat16_t> sNext,
        uint32_t qRows, uint32_t myCols,
        bool waitKPin, bool releaseKPin, Arch::CrossCoreFlag& qkReady)
    {
        constexpr bool SEGKV_EN = (R117_ILV_SEGKV != 0);
        const bool useSeg = SEGKV_EN && (myCols == 832U);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const uint32_t qRnd = RoundUp(qRows, 16U);
        const uint32_t w0 = AscendC::Std::min(128U, myCols);

        blockMmadQK.LoadIlv2QToL1(gQ, qRows);
        blockMmadQK.LoadIlv2QToL0(qRows, qRnd);
        blockMmadQK.LoadIlv7KPanelToL0(0U, w0, waitKPin, false, releaseKPin && (nPanels == 1U), useSeg);

        for (uint32_t p = 0U; p < nPanels; ++p) {
            const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
            const uint32_t pitch = (w == 64U) ? 64U : 128U;
            blockMmadQK.MmadAndStoreIlv4QKBank(
                p & 1U, sNext[p * 16384U], qRows, qRnd, w, pitch, (p == 0U), (p + 1U == nPanels));
            if (p + 1U < nPanels) {
                const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                const bool wkBack = useSeg && (p + 1U == 2U) && waitKPin;
                blockMmadQK.LoadIlv7KPanelToL0(p + 1U, nw, false, wkBack, releaseKPin && (p + 2U == nPanels), useSeg);
            }
        }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
        (void)qkReady;
#endif
    }

    __aicore__ __attribute__((noinline)) void RunIlv2PVOnlyBF16(
        AscendC::GlobalTensor<bfloat16_t> pPrev, AscendC::GlobalTensor<float> oAccPrev,
        uint32_t pRows, uint32_t myCols,
        bool waitVPin, bool releaseVPin, Arch::CrossCoreFlag& smReady)
    {
        constexpr bool SEGKV_EN = (R117_ILV_SEGKV != 0);
        const bool useSeg = SEGKV_EN && (myCols == 832U);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const uint32_t pRnd = RoundUp(pRows, 16U);
        const uint32_t w0 = AscendC::Std::min(128U, myCols);
        const uint32_t pitch0 = (w0 == 64U) ? 64U : 128U;

        blockMmadPV.LoadIlv7VPanelToL0(0U, w0, waitVPin, false, releaseVPin && (nPanels == 1U), useSeg);
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#else
        (void)smReady;
#endif
        blockMmadPV.LoadIlv2PPanelToL1(0U, pPrev[0U], pRows, w0, pitch0);
        if (nPanels > 1U) {
            const uint32_t w1 = AscendC::Std::min(128U, myCols - 128U);
            const uint32_t pitch1 = (w1 == 64U) ? 64U : 128U;
            blockMmadPV.LoadIlv2PPanelToL1(1U, pPrev[16384U], pRows, w1, pitch1);
        }
        blockMmadPV.LoadIlv2PPanelToL0(0U, pRows, pRnd, w0);

        for (uint32_t p = 0U; p < nPanels; ++p) {
            const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
            blockMmadPV.MmadIlv2PV(pRnd, w, (p == 0U), (p + 1U == nPanels));
            if (p + 2U < nPanels) {
                const uint32_t w2 = AscendC::Std::min(128U, myCols - (p + 2U) * 128U);
                const uint32_t pitch2 = (w2 == 64U) ? 64U : 128U;
                blockMmadPV.LoadIlv2PPanelToL1((p + 2U) & 1U, pPrev[(p + 2U) * 16384U], pRows, w2, pitch2);
            }
            if (p + 1U < nPanels) {
                const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                const bool wvBack = useSeg && (p + 1U == 2U) && waitVPin;
                blockMmadPV.LoadIlv7VPanelToL0(p + 1U, nw, false, wvBack, releaseVPin && (p + 2U == nPanels), useSeg);
                blockMmadPV.LoadIlv2PPanelToL0((p + 1U) & 1U, pRows, pRnd, nw);
            } else {
                blockMmadPV.StoreIlv2OAtomic(oAccPrev, pRows);
            }
        }
    }

    __aicore__ inline void LoadKPinDispatch(AscendC::GlobalTensor<ElementK> kSlice, uint32_t myCols)
    {
#if defined(R117_ILV_SEGKV) && R117_ILV_SEGKV
        if (myCols == 832U) {
            blockMmadQK.LoadKvOuterKPinSeg832BF16(kSlice);
            return;
        }
#endif
        blockMmadQK.LoadKvOuterKPinBF16(kSlice, myCols);
    }

    __aicore__ inline void LoadVPinDispatch(AscendC::GlobalTensor<ElementV> vSlice, uint32_t myCols)
    {
#if defined(R117_ILV_SEGKV) && R117_ILV_SEGKV
        if (myCols == 832U) {
            blockMmadPV.LoadKvOuterVPinSeg832BF16(vSlice);
            return;
        }
#endif
        blockMmadPV.LoadKvOuterVPinBF16(vSlice, myCols);
    }
#endif

    template <uint32_t R110Mode>
    __aicore__ __attribute__((noinline)) void RunInterleaveKvOuterPinLoop(
        uint32_t core, uint32_t cores, uint32_t seq, GlobalTensorBundle& g, float r110Shift = 0.0f,
        uint64_t headMask = ~0ULL)
    {
        static_assert(R110Mode >= 1U && R112_QUAD_Q && R111_FIXPIPE_ATOMIC_O && R110_ZERO_SHIFT_EXP);
        uint32_t safeIds[64];
        uint32_t M = 0U;
        for (uint32_t h = 0; h < qHeads && h < 64U; ++h) {
            if (((headMask >> h) & 1ULL) != 0ULL) {
                safeIds[M++] = h;
            }
        }
        if (M == 0U) {
            return;
        }
        constexpr uint32_t D = 128U;
        constexpr uint32_t PRELAUNCH = static_cast<uint32_t>(R117_ILV_PRELAUNCH);
        static_assert(PRELAUNCH >= 2U && PRELAUNCH <= 6U, "R117_ILV_PRELAUNCH out of workspace range");
        constexpr uint32_t SP_SLOTS_U32 = PRELAUNCH + 1U;
        constexpr uint64_t SP_SLOTS = static_cast<uint64_t>(SP_SLOTS_U32);
        constexpr uint64_t SP_SLOT_ELEMS = 7ULL * 16384ULL;
        constexpr uint64_t SP_TOTAL_BYTES = 20ULL * SP_SLOTS * SP_SLOT_ELEMS * 2ULL;
        const uint32_t seqAlign = RoundUp(seq, 64U);
        const uint64_t oSlotElems = static_cast<uint64_t>(seqAlign) * D;
        const uint64_t oTotalBytes = 2ULL * oSlotElems * 4ULL;
        const uint64_t lHeadElems = 20ULL * static_cast<uint64_t>(seqAlign);

        AscendC::GlobalTensor<bfloat16_t> gS16;
        AscendC::GlobalTensor<bfloat16_t> gP16;
        AscendC::GlobalTensor<float> gOAcc;
        AscendC::GlobalTensor<float> gLPerCore;
        gS16.SetGlobalBuffer((__gm__ bfloat16_t*)r116WsBase_);
        gP16.SetGlobalBuffer((__gm__ bfloat16_t*)r116WsBase_);
        gOAcc.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES));
        gLPerCore.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES + oTotalBytes));

        const uint32_t kvBlk = RoundUp(CeilDiv(seq, cores), 64U);
        const uint32_t activeCores = AscendC::Std::min(cores, CeilDiv(seq, kvBlk));
        const uint32_t kvStart = core * kvBlk;
        const uint32_t myCols = (kvStart < seq) ? AscendC::Std::min(kvBlk, seq - kvStart) : 0U;
#if defined(R117_ILV_SP_SKEW) && R117_ILV_SP_SKEW
        const uint64_t spSkewElems = (myCols == 832U && core < 20U) ? (static_cast<uint64_t>(core) * 256ULL) : 0ULL;
#else
        constexpr uint64_t spSkewElems = 0ULL;
#endif
        const uint32_t nQ = CeilDiv(seq, D);
        const uint32_t fullQ = seq / D;
        const uint32_t remQ = seq - fullQ * D;

        Arch::CrossCoreFlag headDoneFlag{4U};
        Arch::CrossCoreFlag slotFreeFlag{5U};

#ifdef __DAV_C220_VEC__
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t vCore = core * 2U + subIdx;
        const uint32_t vCores = cores * 2U;
        epilogueOnlineSoftmax.ZeroKvOuterSlotsBF16(gOAcc, seq, vCore, vCores);
        Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
        Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
#endif
#ifdef __DAV_C220_CUBE__
        AscendC::GlobalTensor<ElementK> gKBypass = g.gK;
        AscendC::GlobalTensor<ElementV> gVBypass = g.gV;
        detail::h3_try_disable_l2_cache(gKBypass);
        detail::h3_try_disable_l2_cache(gVBypass);
        if (myCols > 0U && M > 0U) {
            const uint32_t firstHead = safeIds[0U];
            LoadKPinDispatch(
                gKBypass[static_cast<uint64_t>(firstHead) * kvHeadStrideK + static_cast<uint64_t>(kvStart) * D],
                myCols);
        }
        Arch::CrossCoreWaitFlag(slotFreeFlag);
#endif

// V8_TRUE_XHEAD_57BAR
#if defined(R117_ILV_XHEAD) && R117_ILV_XHEAD
#if defined(R117_ILV_57BAR) && R117_ILV_57BAR
        static_assert(R117_ILV_FA16 == 0, "V8 XHEAD 57BAR requires FA16=0");
#endif
#ifdef __DAV_C220_CUBE__
        if (myCols > 0U) {
            constexpr bool KEEPKV_EN = (R117_ILV_KEEPKV != 0);
            const bool isCore832 = (myCols == 832U);
            bool l0Primed = false;
            bool p0Primed = false;
            bool kvOdd = false;
            bool reuseKV = false;
            uint32_t grpHist[SP_SLOTS_U32] = {};
            uint32_t headIdxHist[SP_SLOTS_U32] = {};
            uint32_t pTileHist[SP_SLOTS_U32] = {};
            uint32_t qSlot = 0U;
            uint32_t pSlot = 0U;

            LoadVPinDispatch(
                gVBypass[static_cast<uint64_t>(safeIds[0U]) * kvHeadStrideV + static_cast<uint64_t>(kvStart) * D],
                myCols);

            for (uint32_t j = 0U; j < M; ++j) {
                const uint32_t head = safeIds[j];
                const uint64_t hQOff = static_cast<uint64_t>(head) * qHeadStride;
                for (uint32_t t = 0U; t < nQ; ++t) {
                    const uint32_t grp = (t + core * 7U) % nQ;
                    grpHist[qSlot] = grp;
                    headIdxHist[qSlot] = j;
                    pTileHist[qSlot] = t;
                    const uint32_t qRows = (grp < fullQ) ? D : remQ;
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS + spSkewElems;
                    if (++qSlot == SP_SLOTS_U32) {
                        qSlot = 0U;
                    }
                    auto gQCur = r116GQRaw_[hQOff + static_cast<uint64_t>(grp) * D * D];

                    if (j == 0U && t < PRELAUNCH) {
                        RunIlv2QKOnlyBF16(
                            gQCur, gS16[spOff], qRows, myCols, (t == 0U), (t + 1U == nQ), qkReady);
                    } else {
                        const uint32_t pGrp = grpHist[pSlot];
                        const uint32_t pHeadIdx = headIdxHist[pSlot];
                        const uint32_t pTileInHead = pTileHist[pSlot];
                        const uint32_t pRows = (pGrp < fullQ) ? D : remQ;
                        const uint64_t pSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS + spSkewElems;
                        const uint32_t nextPSlot = (pSlot + 1U == SP_SLOTS_U32) ? 0U : (pSlot + 1U);
                        const uint64_t nextPSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + nextPSlot) * SP_SLOT_ELEMS + spSkewElems;
                        const uint64_t oOff = static_cast<uint64_t>(pGrp * D) * D;
                        auto gOPrevSlot = gOAcc[(pHeadIdx & 1U) * oSlotElems];

                        const bool isFirstPV = (pTileInHead == 0U);
                        const bool isLastPV = (pTileInHead + 1U == nQ);
                        if (isFirstPV && pHeadIdx >= 2U) {
                            Arch::CrossCoreWaitFlag(slotFreeFlag);
                        }

                        if (isCore832 && qRows == D && pRows == D) {
                            const bool hasNextSameHead = (t + 1U < nQ);
                            const uint32_t nextGrp = hasNextSameHead ? ((t + 1U + core * 7U) % nQ) : fullQ;
                            const uint32_t nextPGrp = hasNextSameHead ? grpHist[nextPSlot] : fullQ;
                            const bool canPrime = hasNextSameHead && (!isLastPV) && (nextGrp < fullQ) && (nextPGrp < fullQ);
                            const bool prefNextQ = canPrime;
#if defined(R117_ILV_P0PREF) && R117_ILV_P0PREF
                            const bool prefNextP = canPrime;
#else
                            const bool prefNextP = false;
#endif
                            const bool keepKV = KEEPKV_EN && prefNextQ && prefNextP;
                            const uint64_t nextQOff = prefNextQ
                                ? (hQOff + static_cast<uint64_t>(nextGrp) * D * D) : 0ULL;
                            if (!KEEPKV_EN || !kvOdd) {
                                RunIlv7Fused832BF16<false>(
                                    gQCur, gS16[spOff], gP16[pSpOff], gOPrevSlot[oOff],
                                    (t == 0U), (t + 1U == nQ), isFirstPV, isLastPV,
                                    l0Primed, p0Primed, reuseKV, keepKV,
                                    prefNextQ, r116GQRaw_[nextQOff],
                                    prefNextP, gP16[nextPSpOff], qkReady, softmaxReady);
                            } else {
                                RunIlv7Fused832BF16<true>(
                                    gQCur, gS16[spOff], gP16[pSpOff], gOPrevSlot[oOff],
                                    (t == 0U), (t + 1U == nQ), isFirstPV, isLastPV,
                                    l0Primed, p0Primed, reuseKV, keepKV,
                                    prefNextQ, r116GQRaw_[nextQOff],
                                    prefNextP, gP16[nextPSpOff], qkReady, softmaxReady);
                            }
                            l0Primed = prefNextQ;
                            p0Primed = prefNextP;
                            reuseKV = keepKV;
                            kvOdd = keepKV ? (!kvOdd) : false;
                        } else {
                            RunIlv2FusedGenBF16(
                                gQCur, gS16[spOff], gP16[pSpOff], gOPrevSlot[oOff],
                                qRows, pRows, myCols,
                                (t == 0U), (t + 1U == nQ), isFirstPV, isLastPV,
                                qkReady, softmaxReady);
                            l0Primed = false;
                            p0Primed = false;
                            reuseKV = false;
                            kvOdd = false;
                        }
                        pSlot = nextPSlot;

                        if (isLastPV) {
                            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(headDoneFlag);
                            LoadVPinDispatch(
                                gVBypass[static_cast<uint64_t>(head) * kvHeadStrideV +
                                         static_cast<uint64_t>(kvStart) * D],
                                myCols);
                        }
                    }

                    if ((t + 1U == nQ) && (j + 1U < M)) {
                        const uint32_t nextHead = safeIds[j + 1U];
                        LoadKPinDispatch(
                            gKBypass[static_cast<uint64_t>(nextHead) * kvHeadStrideK +
                                     static_cast<uint64_t>(kvStart) * D],
                            myCols);
                    }
                }
            }

            auto gOLastSlot = gOAcc[((M - 1U) & 1U) * oSlotElems];
            for (uint32_t d = 0U; d < PRELAUNCH; ++d) {
                const uint32_t pGrp = grpHist[pSlot];
                const uint32_t pRows = (pGrp < fullQ) ? D : remQ;
                const uint64_t pSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS + spSkewElems;
                if (++pSlot == SP_SLOTS_U32) {
                    pSlot = 0U;
                }
                const uint64_t oOff = static_cast<uint64_t>(pGrp * D) * D;
                RunIlv2PVOnlyBF16(
                    gP16[pSpOff], gOLastSlot[oOff], pRows, myCols,
                    false, (d + 1U == PRELAUNCH), softmaxReady);
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(headDoneFlag);
        } else {
            for (uint32_t j = 0U; j < M; ++j) {
                if (j >= 2U) {
                    Arch::CrossCoreWaitFlag(slotFreeFlag);
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(headDoneFlag);
            }
        }
#endif
#ifdef __DAV_C220_VEC__
#if defined(R117_ILV_57BAR) && R117_ILV_57BAR
        uint32_t qSlotCont = 0U;
        const uint32_t finTrig57 = (nQ >= PRELAUNCH) ? (PRELAUNCH - 1U) : (nQ - 1U);
        for (uint32_t j = 0U; j < M; ++j) {
            const uint32_t lSlot = j % 3U;
            auto gLSlotCore = gLPerCore[static_cast<uint64_t>(lSlot) * lHeadElems + static_cast<uint64_t>(core) * seqAlign];
            const uint32_t iterations = (myCols > 0U) ? nQ : 1U;
            for (uint32_t t = 0U; t < iterations; ++t) {
                if (myCols > 0U) {
                    const uint32_t grp = (t + core * 7U) % nQ;
                    const uint32_t qRows = (grp < fullQ) ? D : remQ;
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlotCont) * SP_SLOT_ELEMS + spSkewElems;
                    if (++qSlotCont == SP_SLOTS_U32) {
                        qSlotCont = 0U;
                    }
                    epilogueOnlineSoftmax.template RunIlv2Softmax128BF16<R110Mode>(
                        gP16[spOff], gS16[spOff], gLSlotCore, grp * D, qRows,
                        myCols, qkReady, softmaxReady, r110Shift);
                }
                const bool finalizeNow = (j >= 1U) && (myCols == 0U || t == finTrig57);
                if (!finalizeNow) {
                    continue;
                }
                const uint32_t prev = j - 1U;
                const uint32_t prevOSlot = prev & 1U;
                const uint32_t prevLSlot = prev % 3U;
                const bool needZero = (j + 1U < M);
                Arch::CrossCoreWaitFlag(headDoneFlag);
                Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                if (j >= 2U) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                }
                epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                    gOAcc[static_cast<uint64_t>(prevOSlot) * oSlotElems],
                    gLPerCore[static_cast<uint64_t>(prevLSlot) * lHeadElems],
                    g.gO, safeIds[prev], qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
            }
        }
#else
        uint32_t qSlotCont = 0U;
        for (uint32_t j = 0U; j < M; ++j) {
            const uint32_t lSlot = j & 1U;
            auto gLSlotCore = gLPerCore[static_cast<uint64_t>(lSlot) * lHeadElems + static_cast<uint64_t>(core) * seqAlign];
            if (myCols > 0U) {
                const uint32_t finTrig = (nQ > PRELAUNCH) ? PRELAUNCH : (nQ - 1U);
                for (uint32_t t = 0U; t < nQ; ++t) {
                    const uint32_t grp = (t + core * 7U) % nQ;
                    const uint32_t qRows = (grp < fullQ) ? D : remQ;
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlotCont) * SP_SLOT_ELEMS + spSkewElems;
                    if (++qSlotCont == SP_SLOTS_U32) {
                        qSlotCont = 0U;
                    }
                    epilogueOnlineSoftmax.template RunIlv2Softmax128BF16<R110Mode>(
                        gP16[spOff], gS16[spOff], gLSlotCore, grp * D, qRows,
                        myCols, qkReady, softmaxReady, r110Shift);

                    if (j >= 1U && t == finTrig) {
                        const uint32_t prevHead = safeIds[j - 1U];
                        const uint32_t prevOSlot = (j - 1U) & 1U;
                        const bool needZero = ((j - 1U) + 2U < M);
                        Arch::CrossCoreWaitFlag(headDoneFlag);
                        Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
#if defined(R117_ILV_FA16) && R117_ILV_FA16
                        AscendC::PipeBarrier<PIPE_ALL>();
#endif
                        epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                            gOAcc[prevOSlot * oSlotElems],
                            gLPerCore[static_cast<uint64_t>(prevOSlot) * lHeadElems],
                            g.gO, prevHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
#if defined(R117_ILV_FA16) && (R117_ILV_FA16 == 2)
                        AscendC::PipeBarrier<PIPE_ALL>();
#endif
                        if (needZero) {
                            Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                        }
                    }
                }
            } else if (j >= 1U) {
                const uint32_t prevHead = safeIds[j - 1U];
                const uint32_t prevOSlot = (j - 1U) & 1U;
                const bool needZero = ((j - 1U) + 2U < M);
                Arch::CrossCoreWaitFlag(headDoneFlag);
                Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
#if defined(R117_ILV_FA16) && R117_ILV_FA16
                AscendC::PipeBarrier<PIPE_ALL>();
#endif
                epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                    gOAcc[prevOSlot * oSlotElems],
                    gLPerCore[static_cast<uint64_t>(prevOSlot) * lHeadElems],
                    g.gO, prevHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
                if (needZero) {
                    Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                }
            }
        }
#endif
#endif
#else
        for (uint32_t j = 0U; j < M; ++j) {
            const uint32_t head = safeIds[j];
            const uint32_t oSlot = j & 1U;
            const uint32_t lSlot = j & 1U;
            auto gOSlot = gOAcc[oSlot * oSlotElems];
            auto gLSlotCore = gLPerCore[static_cast<uint64_t>(lSlot) * lHeadElems + static_cast<uint64_t>(core) * seqAlign];

#ifdef __DAV_C220_CUBE__
            if (j >= 2U) {
                Arch::CrossCoreWaitFlag(slotFreeFlag);
            }
            if (myCols > 0U) {
                constexpr bool KEEPKV_EN = (R117_ILV_KEEPKV != 0);
                LoadVPinDispatch(
                    gVBypass[static_cast<uint64_t>(head) * kvHeadStrideV + static_cast<uint64_t>(kvStart) * D],
                    myCols);

                const uint64_t hQOff = static_cast<uint64_t>(head) * qHeadStride;
                const bool isCore832 = (myCols == 832U);
                bool l0Primed = false;
                bool p0Primed = false;
                bool kvOdd = false;
                bool reuseKV = false;
                uint32_t grpHist[SP_SLOTS_U32] = {};
                uint32_t qSlot = 0U;
                uint32_t pSlot = 0U;

                for (uint32_t t = 0U; t < nQ; ++t) {
                    const uint32_t grp = (t + core * 7U) % nQ;
                    grpHist[qSlot] = grp;
                    const uint32_t qRows = (grp < fullQ) ? D : remQ;
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS + spSkewElems;
                    if (++qSlot == SP_SLOTS_U32) {
                        qSlot = 0U;
                    }
                    auto gQCur = r116GQRaw_[hQOff + static_cast<uint64_t>(grp) * D * D];

                    if (t < PRELAUNCH) {
                        RunIlv2QKOnlyBF16(
                            gQCur, gS16[spOff], qRows, myCols, (t == 0U), (t + 1U == nQ), qkReady);
                    } else {
                        const uint32_t pGrp = grpHist[pSlot];
                        const uint32_t pRows = (pGrp < fullQ) ? D : remQ;
                        const uint64_t pSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS + spSkewElems;
                        const uint32_t nextPSlot = (pSlot + 1U == SP_SLOTS_U32) ? 0U : (pSlot + 1U);
                        const uint64_t nextPSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + nextPSlot) * SP_SLOT_ELEMS + spSkewElems;
                        const uint64_t oOff = static_cast<uint64_t>(pGrp * D) * D;
                        if (isCore832 && qRows == D && pRows == D) {
                            const bool hasNext = (t + 1U < nQ);
                            const uint32_t nextGrp = hasNext ? ((t + 1U + core * 7U) % nQ) : fullQ;
                            const uint32_t nextPGrp = hasNext ? grpHist[nextPSlot] : fullQ;
                            const bool prefNextQ = hasNext && (nextGrp < fullQ) && (nextPGrp < fullQ);
#if defined(R117_ILV_P0PREF) && R117_ILV_P0PREF
                            const bool prefNextP = prefNextQ;
#else
                            const bool prefNextP = false;
#endif
                            const bool keepKV = KEEPKV_EN && prefNextQ && prefNextP;
                            const uint64_t nextQOff = prefNextQ
                                ? (hQOff + static_cast<uint64_t>(nextGrp) * D * D) : 0ULL;
                            if (!KEEPKV_EN || !kvOdd) {
                                RunIlv7Fused832BF16<false>(
                                    gQCur, gS16[spOff], gP16[pSpOff], gOSlot[oOff],
                                    (t == 0U), (t + 1U == nQ), (t == PRELAUNCH), false,
                                    l0Primed, p0Primed, reuseKV, keepKV,
                                    prefNextQ, r116GQRaw_[nextQOff],
                                    prefNextP, gP16[nextPSpOff], qkReady, softmaxReady);
                            } else {
                                RunIlv7Fused832BF16<true>(
                                    gQCur, gS16[spOff], gP16[pSpOff], gOSlot[oOff],
                                    (t == 0U), (t + 1U == nQ), (t == PRELAUNCH), false,
                                    l0Primed, p0Primed, reuseKV, keepKV,
                                    prefNextQ, r116GQRaw_[nextQOff],
                                    prefNextP, gP16[nextPSpOff], qkReady, softmaxReady);
                            }
                            l0Primed = prefNextQ;
                            p0Primed = prefNextP;
                            reuseKV = keepKV;
                            kvOdd = keepKV ? (!kvOdd) : false;
                        } else {
                            RunIlv2FusedGenBF16(
                                gQCur, gS16[spOff], gP16[pSpOff], gOSlot[oOff],
                                qRows, pRows, myCols,
                                (t == 0U), (t + 1U == nQ), (t == PRELAUNCH), false,
                                qkReady, softmaxReady);
                            l0Primed = false;
                            p0Primed = false;
                            reuseKV = false;
                            kvOdd = false;
                        }
                        pSlot = nextPSlot;
                    }

                    if ((t + 1U == nQ) && (j + 1U < M)) {
                        const uint32_t nextHead = safeIds[j + 1U];
                        LoadKPinDispatch(
                            gKBypass[static_cast<uint64_t>(nextHead) * kvHeadStrideK +
                                     static_cast<uint64_t>(kvStart) * D],
                            myCols);
                    }
                }

                const uint32_t drainCnt = (nQ >= PRELAUNCH) ? PRELAUNCH : nQ;
                for (uint32_t d = 0U; d < drainCnt; ++d) {
                    const uint32_t pGrp = grpHist[pSlot];
                    const uint32_t pRows = (pGrp < fullQ) ? D : remQ;
                    const uint64_t pSpOff = (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS + spSkewElems;
                    if (++pSlot == SP_SLOTS_U32) {
                        pSlot = 0U;
                    }
                    const uint64_t oOff = static_cast<uint64_t>(pGrp * D) * D;
                    RunIlv2PVOnlyBF16(
                        gP16[pSpOff], gOSlot[oOff], pRows, myCols,
                        (nQ <= PRELAUNCH) && (d == 0U), (d + 1U == drainCnt), softmaxReady);
                }
            }
            Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(headDoneFlag);
#endif

#ifdef __DAV_C220_VEC__
            if (myCols > 0U) {
                const uint32_t finTrig = (nQ > PRELAUNCH) ? PRELAUNCH : (nQ - 1U);
                uint32_t qSlot = 0U;
                for (uint32_t t = 0U; t < nQ; ++t) {
                    const uint32_t grp = (t + core * 7U) % nQ;
                    const uint32_t qRows = (grp < fullQ) ? D : remQ;
                    const uint64_t spOff = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS + spSkewElems;
                    if (++qSlot == SP_SLOTS_U32) {
                        qSlot = 0U;
                    }
                    epilogueOnlineSoftmax.template RunIlv2Softmax128BF16<R110Mode>(
                        gP16[spOff], gS16[spOff], gLSlotCore, grp * D, qRows,
                        myCols, qkReady, softmaxReady, r110Shift);

                    if (j >= 1U && t == finTrig) {
                        const uint32_t prevHead = safeIds[j - 1U];
                        const uint32_t prevOSlot = (j - 1U) & 1U;
                        const bool needZero = ((j - 1U) + 2U < M);
                        Arch::CrossCoreWaitFlag(headDoneFlag);
                        Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
#if defined(R117_ILV_FA16) && R117_ILV_FA16
                        AscendC::PipeBarrier<PIPE_ALL>();
#endif
                        epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                            gOAcc[prevOSlot * oSlotElems],
                            gLPerCore[static_cast<uint64_t>(prevOSlot) * lHeadElems],
                            g.gO, prevHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
#if defined(R117_ILV_FA16) && (R117_ILV_FA16 == 2)
                        AscendC::PipeBarrier<PIPE_ALL>();
#endif
                        if (needZero) {
                            Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                        }
                    }
                }
            } else if (j >= 1U) {
                const uint32_t prevHead = safeIds[j - 1U];
                const uint32_t prevOSlot = (j - 1U) & 1U;
                const bool needZero = ((j - 1U) + 2U < M);
                Arch::CrossCoreWaitFlag(headDoneFlag);
                Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
#if defined(R117_ILV_FA16) && R117_ILV_FA16
                AscendC::PipeBarrier<PIPE_ALL>();
#endif
                epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                    gOAcc[prevOSlot * oSlotElems],
                    gLPerCore[static_cast<uint64_t>(prevOSlot) * lHeadElems],
                    g.gO, prevHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, needZero);
                if (needZero) {
                    Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(slotFreeFlag);
                }
            }
#endif
        }
#endif
#ifdef __DAV_C220_VEC__
        if (M > 0U) {
            const uint32_t lastHead = safeIds[M - 1U];
            const uint32_t lastOSlot = (M - 1U) & 1U;
            Arch::CrossCoreWaitFlag(headDoneFlag);
            Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
#if defined(R117_ILV_FA16) && R117_ILV_FA16
            AscendC::PipeBarrier<PIPE_ALL>();
#endif
#if defined(R117_ILV_57BAR) && R117_ILV_57BAR && defined(R117_ILV_XHEAD) && R117_ILV_XHEAD
            const uint32_t lastLSlot = (M - 1U) % 3U;
#else
            const uint32_t lastLSlot = lastOSlot;
#endif
            epilogueOnlineSoftmax.FinalizeAndZeroKvOuterHeadBF16(
                gOAcc[lastOSlot * oSlotElems],
                gLPerCore[static_cast<uint64_t>(lastLSlot) * lHeadElems],
                g.gO, lastHead, qHeads, seq, seqAlign, activeCores, vCore, vCores, false);
        }
#endif
    }
#endif

#if defined(R117_STABLE_KV_PIN) && R117_STABLE_KV_PIN
    __aicore__ inline static uint32_t R117GroupQRow0(uint32_t grp, uint32_t nPairs)
    {
        const uint32_t qt0 = (grp < nPairs) ? (grp * 2U) : (nPairs * 2U + (grp - nPairs));
        return qt0 * 128U;
    }

    __aicore__ inline static uint32_t R117GroupStrip(uint32_t grp, uint32_t nPairs, uint32_t stripRows)
    {
        return R117GroupQRow0(grp, nPairs) / stripRows;
    }

    __aicore__ inline static bool R117IsFirstOfStrip(uint32_t grp, uint32_t nPairs, uint32_t stripRows)
    {
        return (grp == 0U) || (R117GroupStrip(grp, nPairs, stripRows) != R117GroupStrip(grp - 1U, nPairs, stripRows));
    }

    __aicore__ inline static bool R117IsLastOfStrip(
        uint32_t grp, uint32_t nQGroups, uint32_t nPairs, uint32_t stripRows)
    {
        return (grp + 1U == nQGroups) ||
               (R117GroupStrip(grp + 1U, nPairs, stripRows) != R117GroupStrip(grp, nPairs, stripRows));
    }

#ifdef __DAV_C220_VEC__
    __aicore__ inline void R117DoFinalizeStrip(
        AscendC::GlobalTensor<float>& gOPriv, AscendC::GlobalTensor<float>& gMStrip,
        AscendC::GlobalTensor<float>& gLStrip, AscendC::GlobalTensor<ElementO>& gOOut,
        uint64_t oBankElems, uint64_t mlBankElems, uint32_t stripRowsCfg,
        uint32_t fHead, uint32_t fStrip, uint32_t fGs, uint32_t totalStrips,
        uint32_t seq, uint32_t activeCores, uint32_t vCore, uint32_t vCores,
        Arch::CrossCoreFlag& stripDoneFlag, Arch::CrossCoreFlag& stripFreeFlag)
    {
        const uint32_t oBank = fGs & 1U;
        const uint32_t mlBank = fGs & 3U;
        const uint32_t stripRowStart = fStrip * stripRowsCfg;
        const uint32_t stripRows = AscendC::Std::min(stripRowsCfg, seq - stripRowStart);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(stripDoneFlag);
        Arch::CrossCoreBarrier<0x0, PIPE_MTE3>();
#else
        (void)stripDoneFlag;
#endif
        epilogueOnlineSoftmax.FinalizeStableKvOuterStripBF16(
            gOPriv[oBank * oBankElems], gMStrip[mlBank * mlBankElems], gLStrip[mlBank * mlBankElems],
            gOOut, fHead, qHeads, stripRowStart, stripRows, stripRowsCfg, activeCores, vCore, vCores);
        if (fGs + 2U < totalStrips) {
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreBarrier<0x0, PIPE_MTE2>();
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(stripFreeFlag);
#else
            (void)stripFreeFlag;
#endif
        }
    }
#endif

    __aicore__ __attribute__((noinline)) void RunStableKvOuterPinLoop(
        uint32_t core, uint32_t cores, uint32_t seq, GlobalTensorBundle& g)
    {
        static_assert(R116_KV_OUTER_PIN && R112_QUAD_Q && R116_PRELAUNCH >= 2);
#if T019_XRAY_STAGE == 1 || T019_XRAY_STAGE == 2 || T019_XRAY_STAGE == 4
#ifdef __DAV_C220_VEC__
        (void)core; (void)cores; (void)seq; (void)g;
        return;
#endif
#elif T019_XRAY_STAGE == 3
#ifdef __DAV_C220_CUBE__
        (void)core; (void)cores; (void)seq; (void)g;
        return;
#endif
#endif
        constexpr uint32_t D = 128U;
        constexpr uint32_t PRELAUNCH = static_cast<uint32_t>(R116_PRELAUNCH);
        constexpr uint32_t SP_SLOTS_U32 = PRELAUNCH + 1U;
        constexpr uint64_t SP_SLOTS = static_cast<uint64_t>(SP_SLOTS_U32);
        constexpr uint64_t SP_SLOT_ELEMS = 7ULL * 32768ULL;
        constexpr bool S_FP32 = (R117_S_FP32 != 0);
        constexpr uint64_t S_ELEM_BYTES = S_FP32 ? 4ULL : 2ULL;
        constexpr uint64_t SP_TOTAL_BYTES = 20ULL * SP_SLOTS * SP_SLOT_ELEMS * S_ELEM_BYTES;
        constexpr uint32_t STRIP_ROWS = static_cast<uint32_t>(R117_STRIP_GROUPS) * 256U;
        constexpr uint64_t O_TILE_CORE_ELEMS = 136ULL * D; // 68 KiB (= 17 * 4 KiB) breaks 20-way 2^k L2/HBM set aliasing!
        constexpr uint64_t O_TILE_SLAB_ELEMS = 20ULL * O_TILE_CORE_ELEMS;
        constexpr uint64_t O_BANK_ELEMS = (static_cast<uint64_t>(STRIP_ROWS) / 128ULL) * O_TILE_SLAB_ELEMS;
        constexpr uint64_t O_TOTAL_BYTES = 2ULL * O_BANK_ELEMS * 4ULL;
        constexpr uint64_t ML_CORE_ELEMS = static_cast<uint64_t>(STRIP_ROWS);
        constexpr uint64_t ML_BANK_ELEMS = 20ULL * ML_CORE_ELEMS;
        constexpr uint64_t M_TOTAL_BYTES = 4ULL * ML_BANK_ELEMS * 4ULL;

        using SElemT = std::conditional_t<S_FP32, float, bfloat16_t>;
        AscendC::GlobalTensor<SElemT> gS;
        AscendC::GlobalTensor<bfloat16_t> gP16;
        AscendC::GlobalTensor<float> gOPriv;
        AscendC::GlobalTensor<float> gMStrip;
        AscendC::GlobalTensor<float> gLStrip;
        gS.SetGlobalBuffer((__gm__ SElemT*)r116WsBase_);
        gP16.SetGlobalBuffer((__gm__ bfloat16_t*)r116WsBase_);
        gOPriv.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES));
        gMStrip.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES + O_TOTAL_BYTES));
        gLStrip.SetGlobalBuffer((__gm__ float*)(r116WsBase_ + SP_TOTAL_BYTES + O_TOTAL_BYTES + M_TOTAL_BYTES));

        const uint32_t kvBlk = RoundUp(CeilDiv(seq, cores), 64U);
        const uint32_t activeCores = AscendC::Std::min(cores, CeilDiv(seq, kvBlk));
        const uint32_t kvStart = core * kvBlk;
        const uint32_t myCols = (kvStart < seq) ? AscendC::Std::min(kvBlk, seq - kvStart) : 0U;
        const uint32_t fullQ = seq / D;
        const uint32_t remQ = seq - fullQ * D;
        const uint32_t nPairs = fullQ / 2U;
        const uint32_t nTailTiles = (fullQ & 1U) + ((remQ > 0U) ? 1U : 0U);
        const uint32_t nQGroups = nPairs + nTailTiles;
        const uint32_t nStrips = CeilDiv(seq, STRIP_ROWS);
        const uint32_t totalStrips = qHeads * nStrips;

        Arch::CrossCoreFlag stripDoneFlag{4U};
        Arch::CrossCoreFlag stripFreeFlag{5U};

#ifdef __DAV_C220_CUBE__
        AscendC::GlobalTensor<ElementK> gKBypass = g.gK;
        AscendC::GlobalTensor<ElementV> gVBypass = g.gV;
        detail::h3_try_disable_l2_cache(gKBypass);
        detail::h3_try_disable_l2_cache(gVBypass);
        if (myCols > 0U && qHeads > 0U) {
            blockMmadQK.LoadKvOuterKPinBF16(gKBypass[static_cast<uint64_t>(kvStart) * D], myCols);
        }
#if defined(R117_QK256X64) && R117_QK256X64
        uint32_t cBank = 0U;
#endif
        for (uint32_t head = 0U; head < qHeads; ++head) {
            if (myCols == 0U) {
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                for (uint32_t s = 0U; s < nStrips; ++s) {
                    const uint32_t gs = head * nStrips + s;
                    if (gs >= 2U) {
                        Arch::CrossCoreWaitFlag(stripFreeFlag);
                    }
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(stripDoneFlag);
                }
#endif
                continue;
            }
            auto gVSlice = gVBypass[static_cast<uint64_t>(head) * kvHeadStrideV +
                                    static_cast<uint64_t>(kvStart) * D];
            blockMmadPV.LoadKvOuterVPinBF16(gVSlice, myCols);

            const uint64_t hQOff = static_cast<uint64_t>(head) * qHeadStride;
            const bool isCore832 = (myCols == 832U);
            bool qPrimed = false;
            uint32_t qSlot = 0U;
            uint32_t pSlot = 0U;
            for (uint32_t t = 0U; t < nQGroups; ++t) {
                const uint32_t grp = t;
                const bool isPair = (grp < nPairs);
                const uint32_t tailIdx = grp - nPairs;
                const uint32_t qt0 = isPair ? (grp * 2U) : (nPairs * 2U + tailIdx);
                const uint32_t rows0 = isPair ? D : (((fullQ & 1U) != 0U && tailIdx == 0U) ? D : remQ);
                const uint64_t spOffS = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS;
                if (++qSlot == SP_SLOTS_U32) {
                    qSlot = 0U;
                }

                auto gQ0 = r116GQRaw_[hQOff + static_cast<uint64_t>(qt0) * D * D];
                if (isCore832 && isPair) {
                    blockMmadQK.RunKvOuterQK832BF16(
                        gQ0, gS[spOffS], t == 0U, t + 1U == nQGroups, qPrimed, qkReady
#if defined(R117_QK256X64) && R117_QK256X64
                        , cBank
#endif
                    );
                    qPrimed = false;
                } else {
                    auto gQ1 = r116GQRaw_[hQOff + static_cast<uint64_t>(qt0 + (isPair ? 1U : 0U)) * D * D];
                    blockMmadQK.RunKvOuterQKBF16(
                        gQ0, gQ1, rows0, isPair, myCols, gS[spOffS],
                        t == 0U, t + 1U == nQGroups, qkReady
#if defined(R117_QK256X64) && R117_QK256X64
                        , cBank
#endif
                    );
                }

                if ((t + 1U == nQGroups) && (head + 1U < qHeads)) {
                    auto gNextK = gKBypass[static_cast<uint64_t>(head + 1U) * kvHeadStrideK +
                                           static_cast<uint64_t>(kvStart) * D];
                    blockMmadQK.LoadKvOuterKPinBF16(gNextK, myCols);
                }

                if (t >= PRELAUNCH) {
                    const uint32_t pGrp = t - PRELAUNCH;
                    const bool pIsPair = (pGrp < nPairs);
                    const uint32_t pTailIdx = pGrp - nPairs;
                    const uint32_t pQt0 = pIsPair ? (pGrp * 2U) : (nPairs * 2U + pTailIdx);
                    const uint32_t pRows0 = pIsPair ? D : (((fullQ & 1U) != 0U && pTailIdx == 0U) ? D : remQ);
                    const uint32_t pStrip = R117GroupStrip(pGrp, nPairs, STRIP_ROWS);
                    const uint32_t pGs = head * nStrips + pStrip;
                    const uint32_t oBank = pGs & 1U;
                    const uint32_t pLocRow0 = pQt0 * D - pStrip * STRIP_ROWS;
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                    if (R117IsFirstOfStrip(pGrp, nPairs, STRIP_ROWS) && pGs >= 2U) {
                        Arch::CrossCoreWaitFlag(stripFreeFlag);
                    }
#endif
                    const uint64_t pSpOffP =
                        (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS * (S_FP32 ? 2ULL : 1ULL);
                    if (++pSlot == SP_SLOTS_U32) {
                        pSlot = 0U;
                    }
                    const uint64_t oBankBase = oBank * O_BANK_ELEMS;
                    const uint64_t o0Off = oBankBase + static_cast<uint64_t>(pLocRow0 >> 7U) * O_TILE_SLAB_ELEMS +
                                           static_cast<uint64_t>(core) * O_TILE_CORE_ELEMS;
                    const uint64_t o1Off =
                        oBankBase + static_cast<uint64_t>((pLocRow0 + (pIsPair ? D : 0U)) >> 7U) * O_TILE_SLAB_ELEMS +
                        static_cast<uint64_t>(core) * O_TILE_CORE_ELEMS;
                    if (isCore832 && pIsPair) {
                        const bool prefNextQ = (t + 1U < nQGroups) && ((t + 1U) < nPairs);
                        const uint64_t nextQOff = prefNextQ ? (hQOff + static_cast<uint64_t>((t + 1U) * 2U) * D * D) : 0ULL;
                        blockMmadPV.template RunKvOuterPV832BF16<false, S_FP32>(
                            gP16[pSpOffP], gOPriv[o0Off], gOPriv[o1Off],
                            t == PRELAUNCH, false, prefNextQ, r116GQRaw_[nextQOff], softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                            , cBank
#endif
                        );
                        qPrimed = prefNextQ;
                    } else {
                        blockMmadPV.template RunKvOuterPVBF16<false, S_FP32>(
                            gP16[pSpOffP], gOPriv[o0Off], gOPriv[o1Off], pRows0, pIsPair, myCols,
                            t == PRELAUNCH, false, softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                            , cBank
#endif
                        );
                    }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                    if (R117IsLastOfStrip(pGrp, nQGroups, nPairs, STRIP_ROWS)) {
                        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(stripDoneFlag);
                    }
#endif
                }
            }
            const uint32_t drainCnt = (nQGroups >= PRELAUNCH) ? PRELAUNCH : nQGroups;
            for (uint32_t d = 0U; d < drainCnt; ++d) {
                const uint32_t pGrp = nQGroups - drainCnt + d;
                const bool pIsPair = (pGrp < nPairs);
                const uint32_t pTailIdx = pGrp - nPairs;
                const uint32_t pQt0 = pIsPair ? (pGrp * 2U) : (nPairs * 2U + pTailIdx);
                const uint32_t pRows0 = pIsPair ? D : (((fullQ & 1U) != 0U && pTailIdx == 0U) ? D : remQ);
                const uint32_t pStrip = R117GroupStrip(pGrp, nPairs, STRIP_ROWS);
                const uint32_t pGs = head * nStrips + pStrip;
                const uint32_t oBank = pGs & 1U;
                const uint32_t pLocRow0 = pQt0 * D - pStrip * STRIP_ROWS;
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                if (R117IsFirstOfStrip(pGrp, nPairs, STRIP_ROWS) && pGs >= 2U) {
                    Arch::CrossCoreWaitFlag(stripFreeFlag);
                }
#endif
                const uint64_t pSpOffP =
                    (static_cast<uint64_t>(core) * SP_SLOTS + pSlot) * SP_SLOT_ELEMS * (S_FP32 ? 2ULL : 1ULL);
                if (++pSlot == SP_SLOTS_U32) {
                    pSlot = 0U;
                }
                const uint64_t oBankBase = oBank * O_BANK_ELEMS;
                const uint64_t o0Off = oBankBase + static_cast<uint64_t>(pLocRow0 >> 7U) * O_TILE_SLAB_ELEMS +
                                       static_cast<uint64_t>(core) * O_TILE_CORE_ELEMS;
                const uint64_t o1Off =
                    oBankBase + static_cast<uint64_t>((pLocRow0 + (pIsPair ? D : 0U)) >> 7U) * O_TILE_SLAB_ELEMS +
                    static_cast<uint64_t>(core) * O_TILE_CORE_ELEMS;
                if (isCore832 && pIsPair) {
                    blockMmadPV.template RunKvOuterPV832BF16<false, S_FP32>(
                        gP16[pSpOffP], gOPriv[o0Off], gOPriv[o1Off],
                        (nQGroups <= PRELAUNCH) && (d == 0U), (d + 1U == drainCnt), false,
                        r116GQRaw_[0U], softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                        , cBank
#endif
                    );
                } else {
                    blockMmadPV.template RunKvOuterPVBF16<false, S_FP32>(
                        gP16[pSpOffP], gOPriv[o0Off], gOPriv[o1Off], pRows0, pIsPair, myCols,
                        (nQGroups <= PRELAUNCH) && (d == 0U), (d + 1U == drainCnt), softmaxReady
#if defined(R117_QK256X64) && R117_QK256X64
                        , cBank
#endif
                    );
                }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
                if (R117IsLastOfStrip(pGrp, nQGroups, nPairs, STRIP_ROWS)) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(stripDoneFlag);
                }
#endif
            }
        }
#if T019_XRAY_STAGE == 1 || T019_XRAY_STAGE == 2 || T019_XRAY_STAGE == 4
        (void)stripDoneFlag;
        (void)stripFreeFlag;
        (void)totalStrips;
#endif
#endif

#ifdef __DAV_C220_VEC__
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t vCore = core * 2U + subIdx;
        const uint32_t vCores = cores * 2U;

        // CRITICAL SYNC FIX: Trigger strip finalization at t = lastOfStrip + PRELAUNCH + 1 (NOT + PRELAUNCH)!
        // At t = lastOfStrip + PRELAUNCH, Cube has ONLY finished QK(t) and has NOT finished PV(lastOfStrip) yet!
        // Waiting 1 extra group guarantees Cube ALREADY set stripDoneFlag (0-cycle wait!) AND AIV already emitted
        // PRELAUNCH ready softmax tokens so FinalizeStrip runs 100% in parallel with Cube!
        constexpr uint32_t FIN_LAG = PRELAUNCH + 1U;
        constexpr uint32_t DEF_CAP = PRELAUNCH + 3U;
        uint32_t defHead[DEF_CAP] = {};
        uint32_t defStrip[DEF_CAP] = {};
        uint32_t defGs[DEF_CAP] = {};
        uint32_t defRd = 0U;
        uint32_t defWr = 0U;

        for (uint32_t head = 0U; head < qHeads; ++head) {
            uint32_t qSlot = 0U;
            for (uint32_t t = 0U; t < nQGroups; ++t) {
                const uint32_t grp = t;
                const bool isPair = (grp < nPairs);
                const uint32_t tailIdx = grp - nPairs;
                const uint32_t qt0 = isPair ? (grp * 2U) : (nPairs * 2U + tailIdx);
                const uint32_t rows0 = isPair ? D : (((fullQ & 1U) != 0U && tailIdx == 0U) ? D : remQ);
                const uint32_t strip = R117GroupStrip(grp, nPairs, STRIP_ROWS);
                const uint32_t gs = head * nStrips + strip;
                const uint32_t mlBank = gs & 3U;
                const uint32_t locRow0 = qt0 * D - strip * STRIP_ROWS;
                const uint64_t spOffS = (static_cast<uint64_t>(core) * SP_SLOTS + qSlot) * SP_SLOT_ELEMS;
                const uint64_t spOffP = spOffS * (S_FP32 ? 2ULL : 1ULL);
                if (++qSlot == SP_SLOTS_U32) {
                    qSlot = 0U;
                }
                if (myCols > 0U) {
                    auto gMCore = gMStrip[mlBank * ML_BANK_ELEMS + static_cast<uint64_t>(core) * ML_CORE_ELEMS];
                    auto gLCore = gLStrip[mlBank * ML_BANK_ELEMS + static_cast<uint64_t>(core) * ML_CORE_ELEMS];
                    epilogueOnlineSoftmax.template RunStableKvOuterSoftmaxBF16<S_FP32>(
                        gP16[spOffP], gS[spOffS], gMCore, gLCore, locRow0, rows0, isPair,
                        myCols, qkReady, softmaxReady);
                }

                // Pop 1 deferred strip from prev head starting at t=1 (after SM(0)+SM(1) primed for Cube, 0-cycle stripDoneFlag wait!)
                if (defRd < defWr && t >= 1U) {
                    const uint32_t idx = defRd % DEF_CAP;
                    ++defRd;
                    R117DoFinalizeStrip(
                        gOPriv, gMStrip, gLStrip, g.gO, O_BANK_ELEMS, ML_BANK_ELEMS, STRIP_ROWS,
                        defHead[idx], defStrip[idx], defGs[idx], totalStrips, seq, activeCores,
                        vCore, vCores, stripDoneFlag, stripFreeFlag);
                }
                // Trigger in-head strip finalization at t = lastOfStrip + PRELAUNCH + 1 (PV(lastOfStrip) ALREADY done!)
                if (t >= FIN_LAG) {
                    const uint32_t pGrp = t - FIN_LAG;
                    if (R117IsLastOfStrip(pGrp, nQGroups, nPairs, STRIP_ROWS)) {
                        const uint32_t fStrip = R117GroupStrip(pGrp, nPairs, STRIP_ROWS);
                        R117DoFinalizeStrip(
                            gOPriv, gMStrip, gLStrip, g.gO, O_BANK_ELEMS, ML_BANK_ELEMS, STRIP_ROWS,
                            head, fStrip, head * nStrips + fStrip, totalStrips, seq, activeCores,
                            vCore, vCores, stripDoneFlag, stripFreeFlag);
                    }
                }
            }
            // End-of-head drain window: any strip whose oBank is reused WITHIN this head (fStrip + 2 < nStrips)
            // MUST finalize before entering head+1; only the last <=2 strips (fStrip + 2 >= nStrips) defer to head+1!
            const uint32_t drainCnt = (nQGroups >= FIN_LAG) ? FIN_LAG : nQGroups;
            for (uint32_t d = 0U; d < drainCnt; ++d) {
                const uint32_t pGrp = nQGroups - drainCnt + d;
                if (R117IsLastOfStrip(pGrp, nQGroups, nPairs, STRIP_ROWS)) {
                    const uint32_t fStrip = R117GroupStrip(pGrp, nPairs, STRIP_ROWS);
                    if (fStrip + 2U < nStrips) {
                        R117DoFinalizeStrip(
                            gOPriv, gMStrip, gLStrip, g.gO, O_BANK_ELEMS, ML_BANK_ELEMS, STRIP_ROWS,
                            head, fStrip, head * nStrips + fStrip, totalStrips, seq, activeCores,
                            vCore, vCores, stripDoneFlag, stripFreeFlag);
                    } else {
                        const uint32_t idx = defWr % DEF_CAP;
                        defHead[idx] = head;
                        defStrip[idx] = fStrip;
                        defGs[idx] = head * nStrips + fStrip;
                        ++defWr;
                    }
                }
            }
        }
        while (defRd < defWr) {
            const uint32_t idx = defRd % DEF_CAP;
            ++defRd;
            R117DoFinalizeStrip(
                gOPriv, gMStrip, gLStrip, g.gO, O_BANK_ELEMS, ML_BANK_ELEMS, STRIP_ROWS,
                defHead[idx], defStrip[idx], defGs[idx], totalStrips, seq, activeCores,
                vCore, vCores, stripDoneFlag, stripFreeFlag);
        }
#endif
    }
#endif

    template <bool DiagFirst, bool Credit, uint32_t R110Mode>
    __aicore__ inline void RunStaticBF16QuadQLoop(uint32_t core, uint32_t cores, uint32_t seq, GlobalTensorBundle& g,
                                                  uint32_t& smPing, float r110Shift = 0.0f,
                                                  uint64_t headMask = ~0ULL)
    {
        static_assert(!Credit && R110Mode >= 1U && R111_FIXPIPE_ATOMIC_O && R102_QK_M256 == 3 &&
                      R107_PV_M256 == 2 && R103_TAIL_TURBO >= 2);
#if T019_XRAY_STAGE == 1 || T019_XRAY_STAGE == 2 || T019_XRAY_STAGE == 4
#ifdef __DAV_C220_VEC__
        (void)core; (void)cores; (void)seq; (void)g; (void)smPing; (void)r110Shift;
        return;
#endif
#elif T019_XRAY_STAGE == 3
#ifdef __DAV_C220_CUBE__
        (void)core; (void)cores; (void)seq; (void)g; (void)smPing; (void)r110Shift;
        return;
#endif
#endif
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN, LOGICAL_SLOTS = 8U;
        const uint32_t nq = CeilDiv(seq, D);
        const uint32_t nk = CeilDiv(seq, W);
        const uint32_t tail = seq - (nk - 1U) * W;
        const uint32_t npFull = nq / 2U;
        const bool hasTail = ((nq & 1U) != 0U);
        const uint32_t npPerHead = npFull + (hasTail ? 1U : 0U);
        const uint32_t qb = (qPairBegin_ < npPerHead) ? qPairBegin_ : 0U;
        const uint32_t qe = (qPairEnd_ > qb && qPairEnd_ <= npPerHead) ? qPairEnd_ : npPerHead;
        const uint32_t segPairs = (qe <= npFull) ? (qe - qb) : ((qb < npFull) ? (npFull - qb) : 0U);
        const uint32_t segQuads = segPairs >> 1U;
        const uint32_t qQuadBegin = qb >> 1U;
        const bool segHasTail = hasTail && (qe == npPerHead);
        const uint32_t segPerHead = segQuads + (segHasTail ? 1U : 0U);
#if defined(V32_INHEAD_TAIL) && V32_INHEAD_TAIL
        const bool useInHead = segHasTail && (segPerHead >= cores);
#else
        constexpr bool useInHead = false;
#endif
        uint32_t activeIds[64];
        uint32_t nActiveHeads = 0U;
        for (uint32_t h = 0U; h < qHeads && h < 64U; ++h) {
            if (((headMask >> h) & 1ULL) != 0ULL) {
                activeIds[nActiveHeads++] = h;
            }
        }
        const uint32_t totalGroupsAll = nActiveHeads * segPerHead;
        const uint32_t totalQuads = nActiveHeads * segQuads;
        const uint32_t totalTails = segHasTail ? nActiveHeads : 0U;
        const uint32_t myQuads = (core < totalQuads) ? (1U + (totalQuads - 1U - core) / cores) : 0U;
        const uint32_t startCore = totalQuads % cores;
        const uint32_t firstTail = (core + cores - startCore) % cores;
        const uint32_t myTails = (firstTail < totalTails) ? (1U + (totalTails - 1U - firstTail) / cores) : 0U;
        const uint32_t myGroups = useInHead
            ? ((core < totalGroupsAll) ? (1U + (totalGroupsAll - 1U - core) / cores) : 0U)
            : (myQuads + myTails);
        const uint32_t quadCount = myGroups * nk;

#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
        const bool doAux = (auxMode_ == 1U) && (auxM_ > 0U) && (auxK_ > 0U) && (auxN_ > 0U);
        const uint32_t auxMTiles = doAux ? CeilDiv(auxM_, 128U) : 0U;
        const uint32_t auxNTiles = doAux ? CeilDiv(auxN_, 256U) : 0U;
        const uint32_t auxTotal = auxMTiles * auxNTiles;
        const uint32_t myAuxTiles = (doAux && core < auxTotal) ? (1U + (auxTotal - 1U - core) / cores) : 0U;
        uint64_t auxTotalWeight = 0ULL;
        uint64_t auxAccWeight = 0ULL;
        uint32_t auxIssued = 0U;
        if (doAux && myAuxTiles > 0U && myGroups > 0U) {
            const uint32_t alignedColsSum = (nk - 1U) * RoundUp(W, 16U) + RoundUp(tail, 16U);
            for (uint32_t g2 = 0U; g2 < myGroups; ++g2) {
                bool iq = false;
                uint32_t r0 = 0U;
                if (useInHead) {
                    const uint32_t gTask = core + g2 * cores;
                    const uint32_t hd = gTask / segPerHead;
                    const uint32_t grpInHead = gTask - hd * segPerHead;
                    const uint32_t tailGrp = (hd % cores + cores - ((hd * segPerHead) % cores)) % cores;
                    if (grpInHead == tailGrp) {
                        r0 = seq - (nq - 1U) * D;
                    } else {
                        iq = true;
                    }
                } else if (g2 < myQuads) {
                    iq = true;
                } else {
                    r0 = seq - (nq - 1U) * D;
                }
                auxTotalWeight += static_cast<uint64_t>(iq ? (4U * D) : RoundUp(r0, 16U)) * alignedColsSum;
            }
#if V46_AUX_STAGGER4
            const uint64_t phaseNum = static_cast<uint64_t>(7U - 2U * ((core / 5U) & 3U));
            auxAccWeight = (auxTotalWeight * phaseNum) >> 3U;
#else
            auxAccWeight = auxTotalWeight >> 1U;
#endif
        }
#endif
#endif
        if (myGroups == 0U) {
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
            for (uint32_t a = 0U; a < myAuxTiles; ++a) {
                RunAuxGemmTile(core + a * cores, auxMTiles, auxNTiles);
            }
#endif
#endif
            return;
        }

        const uint64_t coreBase = static_cast<uint64_t>(core) * LOGICAL_SLOTS;
        BF16QuadStack ring[2];
        uint32_t quadIssued = 0U;

        for (uint32_t gIdx = 0U; gIdx < myGroups; ++gIdx) {
            bool isQuad = false;
            uint32_t head = 0U, qt0 = 0U, rows0 = D;
            if (useInHead) {
                const uint32_t gTask = core + gIdx * cores;
                const uint32_t hIdx = gTask / segPerHead;
                head = activeIds[hIdx];
                const uint32_t grpInHead = gTask - hIdx * segPerHead;
                const uint32_t tailGrp = (hIdx % cores + cores - ((hIdx * segPerHead) % cores)) % cores;
                if (grpInHead == tailGrp) {
                    isQuad = false;
                    qt0 = nq - 1U;
                    rows0 = seq - qt0 * D;
                } else {
                    isQuad = true;
                    const uint32_t qInHead = qQuadBegin + ((grpInHead < tailGrp) ? grpInHead : (grpInHead - 1U));
                    qt0 = qInHead * 4U;
                    rows0 = D;
                }
            } else if (gIdx < myQuads) {
                isQuad = true;
                const uint32_t qTask = core + gIdx * cores;
                const uint32_t hIdx = qTask / segQuads;
                head = activeIds[hIdx];
                const uint32_t qInHead = qQuadBegin + (qTask - hIdx * segQuads);
                qt0 = qInHead * 4U;
                rows0 = D;
            } else {
                isQuad = false;
                const uint32_t hIdx = firstTail + (gIdx - myQuads) * cores;
                head = activeIds[hIdx];
                qt0 = nq - 1U;
                rows0 = seq - qt0 * D;
            }
            const uint32_t qBank = gIdx & 1U;
            const uint32_t stateBase = 2U * qBank;

#ifdef __DAV_C220_CUBE__
#if T019_XRAY_STAGE != 4
            const uint64_t hOff = static_cast<uint64_t>(head) * qHeadStride;
            auto gQ0 = g.gQ[hOff + static_cast<uint64_t>(qt0) * D * D];
            detail::h3_try_disable_l2_cache(gQ0);
            if (isQuad) {
                auto gQ1 = g.gQ[hOff + static_cast<uint64_t>(qt0 + 1U) * D * D];
                auto gQ2 = g.gQ[hOff + static_cast<uint64_t>(qt0 + 2U) * D * D];
                auto gQ3 = g.gQ[hOff + static_cast<uint64_t>(qt0 + 3U) * D * D];
                detail::h3_try_disable_l2_cache(gQ1);
                detail::h3_try_disable_l2_cache(gQ2);
                detail::h3_try_disable_l2_cache(gQ3);
                blockMmadQK.BeginQQuadBF16(gQ0, gQ1, gQ2, gQ3);
            } else {
                blockMmadQK.BeginQPairBF16(gQ0, rows0, gQ0, 0U, false);
            }
#endif
#endif

            for (uint32_t j = 0U; j < nk; ++j, ++quadIssued) {
                const uint32_t qSlot = quadIssued & 1U;
                const uint32_t cols = (j + 1U == nk) ? tail : W;
                ring[qSlot] = BF16QuadStack{head, qt0, rows0, j, cols, stateBase, qBank, j, isQuad, j == 0U, j + 1U == nk};
                const uint64_t spB0 = (coreBase + qSlot * 4U + 0U) * D * W;
                const uint64_t spA0 = (coreBase + qSlot * 4U + 2U) * D * W;
                bool warmV = false;

#ifdef __DAV_C220_CUBE__
#if T019_XRAY_STAGE != 4
                V40Job job{};
                if (doAux && myAuxTiles > 0U && auxTotalWeight > 0ULL) {
                    const uint32_t w = (isQuad ? (4U * D) : RoundUp(rows0, 16U)) * RoundUp(cols, 16U);
                    auxAccWeight += static_cast<uint64_t>(w) * myAuxTiles;
                    if (quadIssued >= 1U && isQuad && cols == W &&
                        auxIssued < myAuxTiles && auxAccWeight >= auxTotalWeight &&
                        auxK_ == 5376U && auxSplit_ != 1U &&
                        (auxN_ == 21504U || auxN_ == 28672U || auxN_ == 10752U || auxN_ == 14336U)) {
                        const auto& prev = ring[(quadIssued - 1U) & 1U];
                        const bool singleAux = (auxAccWeight - auxTotalWeight) < auxTotalWeight;
                        job.kind = 2U;
                        job.tile = core + auxIssued * cores;
                        job.mt = auxMTiles;
                        job.nt = auxNTiles;
                        job.loadV = singleAux && prev.isQuad && prev.cols == W;
                        if (job.loadV) {
                            job.v = g.gV[static_cast<uint64_t>(prev.head) * kvHeadStrideV +
                                         static_cast<uint64_t>(prev.kv) * W * D];
                            warmV = true;
                        }
                    }
                }
#if R94_WARM_V
                const bool idleAux = !doAux || auxIssued == myAuxTiles || auxAccWeight < auxTotalWeight;
                if (idleAux && quadIssued >= 1U && isQuad && cols == W) {
                    const auto& prev = ring[(quadIssued - 1U) & 1U];
                    if (prev.isQuad && prev.cols == W) {
                        job.kind = 1U;
                        job.v = g.gV[static_cast<uint64_t>(prev.head) * kvHeadStrideV +
                                     static_cast<uint64_t>(prev.kv) * W * D];
                        warmV = true;
                    }
                }
#endif
                auto gKTile = g.gK[static_cast<uint64_t>(head) * kvHeadStrideK + static_cast<uint64_t>(j) * W * D];
                if (isQuad) {
                    if (cols == W) {
                        const uint32_t fullKv = seq / W;
                        const uint32_t primed = (T019_XRAY_STAGE != 1 && R61Prime(seq) && j >= 2U && j < fullKv) ? R61_PANELS : 0U;
#if R95_AB
                        blockMmadQK.template RunQKQuadAuxPrefetchBF16<3U, true>(
                            gKTile, g.gS[spB0], g.gS[spA0], *this, job, primed, qkReady);
#else
                        blockMmadQK.template RunQKQuadAuxPrefetchBF16<R61_B_ITER, false>(
                            gKTile, g.gS[spB0], g.gS[spA0], *this, job, primed, qkReady);
#endif
                    } else {
                        blockMmadQK.RunQKShortTailQuadBF16(gKTile, g.gS[spB0], g.gS[spA0], cols, qkReady);
                    }
                } else {
                    RunFallbackQKPair(gKTile, g.gS[spB0], g.gS[spB0], rows0, 0U, cols, false);
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
                    Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
                }
                if (j + 1U == nk) {
                    blockMmadQK.EndQBF16();
                }
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
                if (doAux && myAuxTiles > 0U && auxTotalWeight > 0ULL) {
                    bool firstAux = true;
                    while (auxIssued < myAuxTiles && auxAccWeight >= auxTotalWeight) {
                        const uint32_t tile = core + auxIssued * cores;
                        V40Job* j0 = (firstAux && job.kind == 2U) ? &job : nullptr;
                        firstAux = false;
                        RunAuxGemmTile(tile, auxMTiles, auxNTiles, j0);
                        auxAccWeight -= auxTotalWeight;
                        ++auxIssued;
                    }
                }
#endif
#endif

#ifdef __DAV_C220_VEC__
                if (isQuad) {
                    if (cols == W) {
                        // Pair B (Q2, Q3) arrives FIRST -> gl stored in gmUbTensor[stateBase, stateBase+1]!
                        epilogueOnlineSoftmax.template RunTurboPair<R110Mode>(
                            g.gP[spB0], g.gS[spB0], g.gP[spB0 + 16384ULL], g.gS[spB0 + 16384ULL],
                            0U, stateBase, j == 0U, qkReady, softmaxReady, smPing, r110Shift,
                            /*useGmAsGl=*/true, /*skipGmInit=*/true);
                        // Pair A (Q0, Q1) arrives SECOND -> gl stored in glUbTensor[stateBase, stateBase+1]!
                        epilogueOnlineSoftmax.template RunTurboPair<R110Mode>(
                            g.gP[spA0], g.gS[spA0], g.gP[spA0 + 16384ULL], g.gS[spA0 + 16384ULL],
                            0U, stateBase, j == 0U, qkReady, softmaxReady, smPing, r110Shift,
                            /*useGmAsGl=*/false, /*skipGmInit=*/true);
                    } else {
                        const float tailShift = (R110Mode == 2U) ? r110Shift : 0.0f;
                        epilogueOnlineSoftmax.RunShortTailPair(
                            g.gP[spB0], g.gS[spB0], cols, 0U, stateBase, j == 0U, qkReady, softmaxReady,
                            /*r111ZeroShift=*/true, tailShift, /*useGmAsGl=*/true);
                        epilogueOnlineSoftmax.RunShortTailPair(
                            g.gP[spA0], g.gS[spA0], cols, 0U, stateBase, j == 0U, qkReady, softmaxReady,
                            /*r111ZeroShift=*/true, tailShift, /*useGmAsGl=*/false);
                    }
                } else {
                    const uint32_t dmSlot = (j % 3U) * 2U;
                    RunFallbackSoftmaxPair(g, spB0, spB0, rows0, 0U, cols, j == 0U,
                                           dmSlot, dmSlot + 1U, stateBase, false, smPing);
                }
#endif

#if T019_XRAY_STAGE != 1
                if (quadIssued >= 1U) {
                    const uint32_t pvQuadT = quadIssued - 1U;
                    ConsumeBF16QuadStack<R110Mode>(g, ring[pvQuadT & 1U], pvQuadT, core, seq, warmV);
                }
#endif
            }
        }
#if T019_XRAY_STAGE != 1
        if (quadCount > 0U) {
            const uint32_t lastT = quadCount - 1U;
            ConsumeBF16QuadStack<R110Mode>(g, ring[lastT & 1U], lastT, core, seq, false);
        }
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
        while (auxIssued < myAuxTiles) {
            RunAuxGemmTile(core + auxIssued * cores, auxMTiles, auxNTiles);
            ++auxIssued;
        }
#endif
#endif
    }
#endif

    template <bool DiagFirst, uint32_t Kstep, bool Credit = true>
    __aicore__ inline void RunStaticBF16Loop(uint32_t core, uint32_t cores, uint32_t seq, GlobalTensorBundle& g,
                                             uint32_t& smPing, uint32_t r110Mode = 1U, float r110Shift = 0.0f)
    {
#if defined(V30_DUAL_Q) && V30_DUAL_Q
        uint64_t r118HeadMask = (qHeads >= 64U) ? ~0ULL : ((1ULL << qHeads) - 1ULL);
        bool r118MaskedCall = false;
        bool r118ForceM0 = false;
#if R118_CERT_ENABLE
        if (certPass_ == R118_PASS_FA_SAFE || certPass_ == R118_PASS_FA_UNSAFE) {
            r118MaskedCall = true;
            uint64_t safeMask = 0ULL;
            if (certDevice_ != nullptr) {
                AscendC::GlobalTensor<uint32_t> gCertH;
                gCertH.SetGlobalBuffer((__gm__ uint32_t*)certDevice_);
                const uint32_t maskLo = gCertH.GetValue(0U);
                const uint32_t maskHi = gCertH.GetValue(1U);
                const uint32_t stFlags = gCertH.GetValue(4U);
                const uint32_t hdrHeads = gCertH.GetValue(5U);
                const uint32_t hdrGen = gCertH.GetValue(10U);
                const uint32_t hdrSeq = gCertH.GetValue(11U);
                const uint32_t expectGen = certProducers_ >> 8U;
                const bool hdrOk = (expectGen != 0U) && (hdrGen == expectGen) &&
                                   ((stFlags & 1U) != 0U) && (hdrHeads == qHeads) && (hdrSeq == seq);
                if (hdrOk) {
                    safeMask = (static_cast<uint64_t>(maskHi) << 32U) | static_cast<uint64_t>(maskLo);
                    safeMask &= r118HeadMask;
                }
            }
            if (certPass_ == R118_PASS_FA_SAFE) {
                r118HeadMask = safeMask;
                if (r118HeadMask == 0ULL) {
                    return;
                }
            } else {
                r118HeadMask = r118HeadMask ^ safeMask;
                r118ForceM0 = true;
                if (r118HeadMask == 0ULL) {
                    return;
                }
            }
        }
#endif
#if defined(R112_QUAD_Q) && R112_QUAD_Q
        const uint32_t r112EffMode =
#if defined(R110_RUNTIME_GATE) && R110_RUNTIME_GATE
            r110Mode;
#else
            1U;
#endif
        const uint32_t r112Nq = CeilDiv(seq, 128U);
        const uint32_t r112Nk = CeilDiv(seq, MAX_KV_STACK_LEN);
        const uint32_t r112Tail = seq - (r112Nk - 1U) * MAX_KV_STACK_LEN;
        const uint32_t r112NpFull = r112Nq / 2U;
        const uint32_t r112NpPerHead = r112NpFull + (r112Nq & 1U);
        const uint32_t r112Qb = (qPairBegin_ < r112NpPerHead) ? qPairBegin_ : 0U;
        const uint32_t r112Qe = (qPairEnd_ > r112Qb && qPairEnd_ <= r112NpPerHead) ? qPairEnd_ : r112NpPerHead;
        const uint32_t r112SegPairs = (r112Qe <= r112NpFull) ? (r112Qe - r112Qb) : ((r112Qb < r112NpFull) ? (r112NpFull - r112Qb) : 0U);
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
#if defined(R117_STABLE_KV_PIN) && R117_STABLE_KV_PIN
        const bool r117StableModeMatch =
            (R117_STABLE_FORCE_ALL == 1) ||
            ((R117_STABLE_FORCE_ALL == 0) && (r112EffMode >= 1U)) ||
            ((R117_STABLE_FORCE_ALL == 2) && (r112EffMode == 0U));
        const bool r117StableEligible =
            (!r118MaskedCall) && (auxMode_ == 0U) && r117StableModeMatch && (cores == 20U) &&
            (scaleValue == 1.0f) && (seq >= 2048U) && (seq <= 16640U) &&
            (qHeads == kvHeads) && (r112Qb == 0U) && (r112Qe == r112NpPerHead);
        if (r117StableEligible) {
            RunStableKvOuterPinLoop(core, cores, seq, g);
            return;
        }
#endif
#if defined(R112_PREFER_QUAD_Q) && R112_PREFER_QUAD_Q
        const bool r112EligiblePre =
            (!r118ForceM0) && (auxMode_ != 2U) && (r112EffMode >= 1U) && (r112Nk >= 2U) &&
            ((r112Tail == MAX_KV_STACK_LEN) || (r112Tail > 0U && r112Tail <= 128U)) &&
            (scaleValue == 1.0f) && ((r112Nq % 4U) <= 1U) &&
            (((r112Nq & 1U) != 0U) || ((seq % 128U) == 0U)) &&
            ((r112Qb & 1U) == 0U) && ((r112SegPairs & 1U) == 0U) && (r112SegPairs >= 2U);
        if (r112EligiblePre) {
            if (r112EffMode == 2U) {
                RunStaticBF16QuadQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 2U>(core, cores, seq, g, smPing, r110Shift, r118HeadMask);
            } else {
                RunStaticBF16QuadQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 1U>(core, cores, seq, g, smPing, 0.0f, r118HeadMask);
            }
            return;
        }
#endif
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE
        const bool ilvDepthOk = (r112Nq > static_cast<uint32_t>(R117_ILV_PRELAUNCH));
#else
        constexpr bool ilvDepthOk = true;
#endif
        const bool r116Eligible =
            (!r118ForceM0) && (auxMode_ == 0U) && (r112EffMode >= 1U) && (cores == 20U) &&
            (scaleValue == 1.0f) && (seq >= 2048U) && (seq <= 16640U) && ilvDepthOk &&
            (qHeads == kvHeads) && (r112Qb == 0U) && (r112Qe == r112NpPerHead);
        if (r116Eligible) {
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE
            if (r112EffMode == 2U) {
                RunInterleaveKvOuterPinLoop<2U>(core, cores, seq, g, r110Shift, r118HeadMask);
            } else {
                RunInterleaveKvOuterPinLoop<1U>(core, cores, seq, g, 0.0f, r118HeadMask);
            }
#else
            if (r112EffMode == 2U) {
                RunStaticBF16KvOuterPinLoop<2U>(core, cores, seq, g, r110Shift, r118HeadMask);
            } else {
                RunStaticBF16KvOuterPinLoop<1U>(core, cores, seq, g, 0.0f, r118HeadMask);
            }
#endif
            return;
        }
#endif
        const bool r112Eligible =
            (!r118ForceM0) && (auxMode_ != 2U) && (r112EffMode >= 1U) && (r112Nk >= 2U) &&
            ((r112Tail == MAX_KV_STACK_LEN) || (r112Tail > 0U && r112Tail <= 128U)) &&
            (scaleValue == 1.0f) && ((r112Nq % 4U) <= 1U) &&
            (((r112Nq & 1U) != 0U) || ((seq % 128U) == 0U)) &&
            ((r112Qb & 1U) == 0U) && ((r112SegPairs & 1U) == 0U) && (r112SegPairs >= 2U);
        if (r112Eligible) {
            if (r112EffMode == 2U) {
                RunStaticBF16QuadQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 2U>(core, cores, seq, g, smPing, r110Shift, r118HeadMask);
            } else {
                RunStaticBF16QuadQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 1U>(core, cores, seq, g, smPing, 0.0f, r118HeadMask);
            }
            return;
        }
#endif
#if defined(R110_RUNTIME_GATE) && R110_RUNTIME_GATE
        if (!r118ForceM0 && r110Mode == 1U) {
            RunStaticBF16DualQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 1U>(core, cores, seq, g, smPing, 0.0f, r118HeadMask);
        } else if (!r118ForceM0 && r110Mode == 2U) {
            RunStaticBF16DualQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 2U>(core, cores, seq, g, smPing, r110Shift, r118HeadMask);
        } else {
            RunStaticBF16DualQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0), 0U>(core, cores, seq, g, smPing, 0.0f, r118HeadMask);
        }
#else
        (void)r110Mode;
        (void)r110Shift;
        RunStaticBF16DualQLoop<DiagFirst, (V30_DUAL_Q_CREDIT != 0),
#if defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP
                               1U
#else
                               0U
#endif
                               >(core, cores, seq, g, smPing, 0.0f);
#endif
        return;
#endif
        (void)r110Mode;
        (void)r110Shift;
        static_assert(T016_SAGE_INT8 == 0 && T016_FP16_SOFTMAX == 0 && T016_STRICT_MAX && T016_STATIC_HD &&
                      !T016_WRITE_LSE && T019_CUBE_ROWSUM == 0);
        static_assert(Q_TILE_CEIL == 128 && PRE_LAUNCH >= 2 && PRE_LAUNCH <= 8 && STACK_SLOTS == PRE_LAUNCH + 1);
        static_assert(MAX_KV_STACK_LEN == 512 || MAX_KV_STACK_LEN == 1024);
        static_assert(std::is_same_v<ElementQ, bfloat16_t> && std::is_same_v<ElementK, bfloat16_t> &&
                      std::is_same_v<ElementV, bfloat16_t> && std::is_same_v<ElementP, bfloat16_t> &&
                      std::is_same_v<ElementO, bfloat16_t> &&
                      (std::is_same_v<ElementS, float> || std::is_same_v<ElementS, bfloat16_t>) &&
                      std::is_same_v<ElementOTmp, float> && std::is_same_v<ElementUpdate, float>);
#if T019_XRAY_STAGE == 1 || T019_XRAY_STAGE == 2
#ifdef __DAV_C220_VEC__
        (void)core;
        (void)cores;
        (void)seq;
        (void)g;
        (void)smPing;
        return;
#endif
#elif T019_XRAY_STAGE == 3
#ifdef __DAV_C220_CUBE__
        (void)core;
        (void)cores;
        (void)seq;
        (void)g;
        (void)smPing;
        return;
#endif
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
        if (auxMode_ == 2U) {
#ifdef __DAV_C220_CUBE__
            const uint32_t auxMTiles = CeilDiv(auxM_, 128U);
            const uint32_t auxNTiles = CeilDiv(auxN_, 256U);
#if V46_AUX_MODE2_XTILE
            const bool nAligned = ((auxN_ % 256U) == 0U);
            if (nAligned && auxK_ == 3584U && auxSplit_ == 0U) {
                RunAuxMode2FixedK<14U, false>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 5376U && auxSplit_ != 1U) {
                RunAuxMode2FixedK<21U, false>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 7168U && auxSplit_ == 5U) {
                RunAuxMode2FixedK<28U, true, true>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 7168U && auxSplit_ == 1U) {
                RunAuxMode2FixedK<28U, true>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 14336U && auxSplit_ == 1U) {
                RunAuxMode2FixedK<56U, true>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 7168U && auxSplit_ == 0U) {
                RunAuxMode2FixedK<28U, false>(core, cores, auxMTiles, auxNTiles);
            } else if (nAligned && auxK_ == 14336U && auxSplit_ == 0U) {
                RunAuxMode2FixedK<56U, false>(core, cores, auxMTiles, auxNTiles);
            } else
#endif
            {
                const uint32_t auxTotal = auxMTiles * auxNTiles;
                for (uint32_t t = core; t < auxTotal; t += cores) {
                    RunAuxGemmTile(t, auxMTiles, auxNTiles);
                }
            }
#endif
            return;
        }
#endif
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN, R = STACK_SLOTS;
        const uint32_t nq = CeilDiv(seq, D);
        const uint32_t nk = CeilDiv(seq, W);
        const uint32_t effPre = (nk >= PRE_LAUNCH) ? PRE_LAUNCH : 2U;
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
        const bool doAux = (auxMode_ == 1U) && (auxM_ > 0U) && (auxK_ > 0U) && (auxN_ > 0U);
        const uint32_t auxMTiles = doAux ? CeilDiv(auxM_, 128U) : 0U;
        const uint32_t auxNTiles = doAux ? CeilDiv(auxN_, 256U) : 0U;
        const uint32_t auxTotal = auxMTiles * auxNTiles;
        const uint32_t myAuxTiles = (doAux && core < auxTotal) ? (1U + (auxTotal - 1U - core) / cores) : 0U;
        uint32_t auxDone = 0U;
        uint32_t auxSlotSeen = 0U;
#endif
#endif
        if (core >= qHeads * nq) {
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
            while (auxDone < myAuxTiles) {
                RunAuxGemmTile(core + auxDone * cores, auxMTiles, auxNTiles);
                ++auxDone;
            }
#endif
#endif
            return;
        }
        const uint32_t tail = seq - (nk - 1U) * W;
        const uint32_t tasks = 1U + (qHeads * nq - 1U - core) / cores;
        const uint32_t count = tasks * nk;
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
#if defined(V30_UNIF_AUX) && V30_UNIF_AUX
        const uint32_t commonTasks = (qHeads * nq) / cores;
        const uint32_t commonStacks = commonTasks * nk;
        const uint32_t auxRounds = doAux ? CeilDiv(auxTotal, cores) : 0U;
        uint32_t auxRound = 0U;
        uint32_t auxNextIssue = count + 1U;
        uint32_t auxRem = 0U;
        uint32_t auxStepQ = 0U;
        uint32_t auxStepRem = 0U;
        const uint32_t auxDen = (auxRounds > 0U) ? (2U * auxRounds) : 1U;
        if (doAux && commonStacks > 0U && auxRounds > 0U) {
            auxNextIssue = commonStacks / auxDen;
            auxRem = commonStacks % auxDen;
            auxStepQ = commonStacks / auxRounds;
            auxStepRem = 2U * (commonStacks % auxRounds);
        }
#else
        const uint32_t auxSlotsPerTask = (nk >= 8U) ? static_cast<uint32_t>(FA4_BF16_AUX_SLOTS) : 1U;
        const uint32_t totalAuxSlots = tasks * auxSlotsPerTask;
        const uint32_t lastFullJ = (tail < W && nk >= 2U) ? (nk - 2U) : (nk - 1U);
        const uint32_t midFullJ = (nk >= 8U) ? (lastFullJ / 2U) : 9999U;
#endif
#endif
#endif
        const uint64_t base = static_cast<uint64_t>(core) * R;
        BF16Stack ring[R];
#ifdef __DAV_C220_VEC__
        bool stackAllDmOne[R] = {};
#endif
        Arch::CrossCoreFlag retired{4};

        uint32_t issued = 0U;
        for (uint32_t local = 0U; local < tasks; ++local) {
            const uint32_t task = core + local * cores;
            const uint32_t head = task / nq;
            const uint32_t qt = task - head * nq;
            const uint32_t q0 = qt * D;
            const uint32_t rows = AscendC::Std::min(D, seq - q0);
            const uint32_t d = q0 / W;
            const uint32_t start = (DiagFirst && d < nk - static_cast<uint32_t>(tail != W)) ? d : 0U;
#ifdef __DAV_C220_CUBE__
            auto gQTile = g.gQ[static_cast<uint64_t>(head) * qHeadStride + static_cast<uint64_t>(q0) * D];
            detail::h3_try_disable_l2_cache(gQTile);
            blockMmadQK.BeginQBF16(gQTile, rows);
#endif
            for (uint32_t j = 0U; j < nk; ++j, ++issued) {
                const uint32_t slot = issued % R;
                uint32_t phys = start + j;
                if (phys >= nk) {
                    phys -= nk;
                }
                const uint32_t cols = (phys + 1U == nk) ? tail : W;
                ring[slot] = BF16Stack{head, qt, rows, phys, cols, local % 3U, j == 0U, j + 1U == nk};
                const uint64_t sp = (base + slot) * D * W;
#ifdef __DAV_C220_CUBE__
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
                if constexpr (Credit) {
                    if (issued >= R) {
                        Arch::CrossCoreWaitFlag(retired);
                    }
                }
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#if defined(V30_UNIF_AUX) && V30_UNIF_AUX
                const bool auxThisIter = (auxRound < auxRounds && issued == auxNextIssue);
#else
                const bool isAuxSlot = (myAuxTiles > 0U && (j == lastFullJ || (auxSlotsPerTask >= 2U && j == midFullJ)));
                const uint32_t nextAuxTarget = isAuxSlot ? (((auxSlotSeen + 1U) * myAuxTiles) / totalAuxSlots) : auxDone;
                const bool auxThisIter = isAuxSlot && (nextAuxTarget > auxDone);
#endif
#else
                constexpr bool auxThisIter = false;
#endif
#if defined(FA4_BF16_VPREF) && FA4_BF16_VPREF && T019_XRAY_STAGE != 1
                bool vPrefThisIter = false;
                if (!auxThisIter && issued >= effPre) {
                    const BF16Stack& pvNext = ring[(issued - effPre) % R];
                    blockMmadQK.ArmVPrefetchBF16(
                        g.gV[static_cast<uint64_t>(pvNext.head) * kvHeadStrideV +
                             static_cast<uint64_t>(pvNext.kv) * W * D],
                        pvNext.cols);
                    vPrefThisIter = true;
                }
#endif
                blockMmadQK.RunQKOverlappedBF16(
                    g.gK[static_cast<uint64_t>(head) * kvHeadStrideK + static_cast<uint64_t>(phys) * W * D], g.gS[sp],
                    rows, cols);
                if (j + 1U == nk) {
                    blockMmadQK.EndQBF16();
                }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#if defined(V30_UNIF_AUX) && V30_UNIF_AUX
                if (auxThisIter) {
#if !(defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP)
                    if (j + 1U != nk) {
                        blockMmadQK.EndQBF16();
                    }
#endif
                    while (auxRound < auxRounds && issued == auxNextIssue) {
                        const uint32_t auxTile = auxRound * cores + core;
                        if (auxTile < auxTotal) {
                            RunAuxGemmTile(auxTile, auxMTiles, auxNTiles);
                        }
                        ++auxRound;
                        auxNextIssue += auxStepQ;
                        auxRem += auxStepRem;
                        if (auxRem >= auxDen) {
                            auxRem -= auxDen;
                            ++auxNextIssue;
                        }
                    }
#if !(defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP)
                    if (j + 1U != nk) {
                        blockMmadQK.ReloadQFromL1BF16(rows);
                    }
#endif
                }
#else
                if (isAuxSlot) {
                    ++auxSlotSeen;
                    if (auxThisIter) {
#if !(defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP)
                        if (j + 1U != nk) {
                            blockMmadQK.EndQBF16();
                        }
#endif
                        while (auxDone < nextAuxTarget) {
                            RunAuxGemmTile(core + auxDone * cores, auxMTiles, auxNTiles);
                            ++auxDone;
                        }
#if !(defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP)
                        if (j + 1U != nk) {
                            blockMmadQK.ReloadQFromL1BF16(rows);
                        }
#endif
                    }
                }
#endif
#endif
#endif
#ifdef __DAV_C220_VEC__
                epilogueOnlineSoftmax(g.gP[sp], g.gS[sp], LayoutP(rows, cols, W), LayoutS(rows, cols, W),
                                      GemmCoord{rows, cols, D}, j == 0U, 0U, rows, 1U, slot, local % 3U, qkReady,
                                      smPing);
                stackAllDmOne[slot] = epilogueOnlineSoftmax.LastAllDmOne();
#if T019_XRAY_STAGE != 3
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
#endif
#if T019_XRAY_STAGE != 1
                if (issued >= effPre) {
                    const uint32_t pvSlot = (issued - effPre) % R;
#ifdef __DAV_C220_CUBE__
#if defined(FA4_BF16_VPREF) && FA4_BF16_VPREF
                    if (vPrefThisIter) {
                        blockMmadPV.SetVPrefetchedBF16(true, ring[pvSlot].cols > 512U);
                    }
#endif
                    constexpr bool pvAllDmOne = false;
#elif defined(__DAV_C220_VEC__)
                    const bool pvAllDmOne = stackAllDmOne[pvSlot];
#else
                    constexpr bool pvAllDmOne = false;
#endif
                    ConsumeBF16Stack<Kstep, Credit>(g, ring[pvSlot], issued - effPre, count, core, seq, retired,
                                                    pvAllDmOne);
                }
#endif
            }
        }
#if T019_XRAY_STAGE != 1
        for (uint32_t t = (count > effPre) ? (count - effPre) : 0U; t < count; ++t) {
            const uint32_t pvSlot = t % R;
#ifdef __DAV_C220_VEC__
            const bool pvAllDmOne = stackAllDmOne[pvSlot];
#else
            constexpr bool pvAllDmOne = false;
#endif
            ConsumeBF16Stack<Kstep, Credit>(g, ring[pvSlot], t, count, core, seq, retired, pvAllDmOne);
        }
#endif
#if defined(FA4_BF16_AUX_GEMM) && FA4_BF16_AUX_GEMM
#ifdef __DAV_C220_CUBE__
#if defined(V30_UNIF_AUX) && V30_UNIF_AUX
        while (auxRound < auxRounds) {
            const uint32_t auxTile = auxRound * cores + core;
            if (auxTile < auxTotal) {
                RunAuxGemmTile(auxTile, auxMTiles, auxNTiles);
            }
            ++auxRound;
        }
#else
        while (auxDone < myAuxTiles) {
            RunAuxGemmTile(core + auxDone * cores, auxMTiles, auxNTiles);
            ++auxDone;
        }
#endif
#endif
#endif
    }

    template <uint32_t Kstep, bool Credit>
    __aicore__ inline void ConsumeBF16Stack(GlobalTensorBundle& g, const BF16Stack& x, uint32_t t, uint32_t count,
                                            uint32_t core, uint32_t seq, Arch::CrossCoreFlag& retired,
                                            bool allDmOne = false)
    {
        constexpr uint32_t D = 128U, W = MAX_KV_STACK_LEN, R = STACK_SLOTS;
        const uint32_t slot = t % R;
        const uint64_t ws = static_cast<uint64_t>(core) * R + slot;
#ifdef __DAV_C220_CUBE__
        (void)t;
        (void)count;
        (void)seq;
        (void)retired;
        (void)allDmOne;
        blockMmadPV.template RunPVOverlappedBF16<Kstep>(
            g.gP[ws * D * W], g.gV[static_cast<uint64_t>(x.head) * kvHeadStrideV + static_cast<uint64_t>(x.kv) * W * D],
            g.gOTmp[ws * D * D], x.rows, x.cols, softmaxReady);
#if T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#endif
#ifdef __DAV_C220_VEC__
        const uint32_t q0 = x.qTile * D;
        const uint64_t o = static_cast<uint64_t>(q0) * qHeads * D + static_cast<uint64_t>(x.head) * D;
        auto gOOut = g.gO[o];
        detail::h3_try_disable_l2_cache(gOOut);
        epilogueRescaleO.SetAllDmOne(allDmOne);
        epilogueRescaleO(gOOut, g.gOTmp[ws * D * D], g.gOUpdate[static_cast<uint64_t>(core) * D * D], g.gLse,
                         LayoutO(seq, qHeads * D), LayoutOTmp(x.rows, D, D), LayoutUpdate(x.rows, D, D),
                         LayoutLse(qHeads, seq), GemmCoord{x.rows, D, x.cols}, pvReady, x.rows, 1U, x.first, x.last,
                         slot, x.state, D, typename EpilogueRescaleO::SplitKVParams{}, 0, static_cast<int32_t>(seq), seq,
                         x.qTile, 1U, false, false, x.head);
#if T019_XRAY_STAGE != 3
        if constexpr (Credit) {
            if (t + R < count) {
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE2>(retired);
            }
        }
#else
        (void)count;
        (void)retired;
#endif
#endif
    }
#endif

#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC && T016_STATIC_HD && T016_HEAD_MAJOR && \
    T016_SAGE_INT8 >= 2 && T016_FP16_SOFTMAX && T019_CUBE_ROWSUM == 0 && \
    T016_KV_STACK == 2048 && !T025_VPREF
    // PV may lag one task (two for 1-stack lengths). Retain the immutable
    // task-level addresses, not a copy of generic state for every KV stack.
    struct Sage28x128Task {
        uint32_t rows;
        uint32_t startStack;
#ifdef __DAV_C220_CUBE__
        uint64_t headV;
#endif
#ifdef __DAV_C220_VEC__
        uint32_t head;
        uint32_t qTile;
        uint64_t out;
        uint64_t lse;
#endif
    };

    static constexpr uint32_t SAGE_D = 128U;
    static constexpr uint32_t SAGE_H = 28U;
    static constexpr uint32_t SAGE_PITCH = SAGE_D * MAX_KV_STACK_LEN;
    static constexpr uint32_t SAGE_O_ELEMS = SAGE_D * SAGE_D;

    __aicore__ inline static uint32_t NextSageSlot(uint32_t slot)
    {
        return slot + 1U == STACK_SLOTS ? 0U : slot + 1U;
    }

    __aicore__ inline static uint32_t MapSagePhysStack(uint32_t startStack, uint32_t logicalStep, uint32_t nStacks)
    {
#if T026_DIAG_FIRST
        const uint32_t sum = startStack + logicalStep;
        return (sum >= nStacks) ? (sum - nStacks) : sum;
#else
        (void)startStack;
        (void)nStacks;
        return logicalStep;
#endif
    }

    __aicore__ inline void ConsumeStaticSage28x128Stack(
        GlobalTensorBundle& g, const Sage28x128Task& task, uint32_t coreIdx,
        uint32_t seq, uint32_t nStacks, uint32_t cols,
        uint32_t physKvStack, bool isFirstStep, bool isLastStep,
        uint32_t stackSlot, uint32_t taskSlot, bool allDmOne)
    {
        const uint64_t tmp = (static_cast<uint64_t>(coreIdx) * STACK_SLOTS + stackSlot) * SAGE_O_ELEMS;
        const LayoutOTmp layoutTmp(task.rows, SAGE_D, SAGE_D);
        const GemmCoord shapePV{task.rows, SAGE_D, cols};
#ifdef __DAV_C220_CUBE__
        (void)isFirstStep;
        (void)isLastStep;
        (void)allDmOne;
        const LayoutP layoutP(task.rows, cols, MAX_KV_STACK_LEN);
        const LayoutV layoutV(MAX_KV_STACK_LEN, SAGE_D);
        const uint64_t prob = (static_cast<uint64_t>(coreIdx) * STACK_SLOTS + stackSlot) * SAGE_PITCH;
        uint32_t denseBlockSize = SAGE_D;
        uint32_t pvNIdx = physKvStack;
        blockMmadPV(g.gP[prob], g.gV[task.headV], g.gOTmp[tmp], g.gBlockTable, layoutP, layoutV,
                    layoutTmp, shapePV, pvNIdx, nStacks, denseBlockSize, seq, SAGE_D,
                    MAX_KV_STACK_LEN / SAGE_D, softmaxReady);
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#ifdef __DAV_C220_VEC__
        (void)physKvStack;
        const LayoutO layoutO(seq, SAGE_H * SAGE_D);
        const LayoutLse layoutLse(SAGE_H, seq);
        const LayoutUpdate layoutUpdate(task.rows, SAGE_D, SAGE_D);
        auto gOOut = g.gO[task.out];
        detail::h3_try_disable_l2_cache(gOOut);
        epilogueRescaleO.SetAllDmOne(allDmOne);
        epilogueRescaleO(gOOut, g.gOTmp[tmp], g.gOUpdate[static_cast<uint64_t>(coreIdx) * SAGE_O_ELEMS],
                        g.gLse[task.lse], layoutO, layoutTmp, layoutUpdate, layoutLse, shapePV, pvReady,
                        task.rows, 1U, isFirstStep, isLastStep, stackSlot, taskSlot, SAGE_D,
                        typename EpilogueRescaleO::SplitKVParams(), 0, static_cast<int32_t>(seq), seq,
                        task.qTile, 1U, false, false, task.head);
#endif
    }

    __aicore__ inline void RunStaticSage28x128Loop(
        uint32_t coreIdx, uint32_t coreNum, uint32_t seq, GlobalTensorBundle& g,
        uint32_t& softmaxPingPongFlag)
    {
        static_assert(PRE_LAUNCH == 2 && STACK_SLOTS == 3 && Q_TILE_CEIL == SAGE_D,
                      "Sage28x128 cursor and workspace require two delayed stacks and Q128");
        const uint32_t qTiles = CeilDiv(seq, SAGE_D);
        const uint32_t nStacks = CeilDiv(seq, MAX_KV_STACK_LEN);
        const uint32_t tail = seq - (nStacks - 1U) * MAX_KV_STACK_LEN;
        const uint32_t lastRows = seq - (qTiles - 1U) * SAGE_D;
        const uint64_t scoreBase = static_cast<uint64_t>(coreIdx) * STACK_SLOTS * SAGE_PITCH;
#if T019_XRAY_STAGE == 1
        // Diagnostic QK-only X-ray stage: AIC executes QK + Fixpipe only; AIV returns cleanly.
        (void)softmaxPingPongFlag;
#ifdef __DAV_C220_CUBE__
        uint32_t issueSlot = 0U;
        constexpr uint32_t kScaleBlock = T019_QK_N256 ? 256U : 128U;
        const uint32_t allocKSc = CeilDiv(kvSeqlenAllocated, kScaleBlock);
        const uint32_t allocQSc = CeilDiv(kvSeqlenAllocated, SAGE_D);
        const uint32_t liveKSc = CeilDiv(seq, kScaleBlock);
        uint32_t cachedHead = SAGE_H;
        const LayoutK layoutK(SAGE_D, MAX_KV_STACK_LEN);
        for (uint32_t taskIdx = coreIdx; taskIdx < SAGE_H * qTiles; taskIdx += coreNum) {
            const uint32_t head = taskIdx / qTiles;
            const uint32_t qTile = taskIdx - head * qTiles;
            const uint32_t rows = qTile + 1U == qTiles ? lastRows : SAGE_D;
            const uint32_t qStart = qTile * SAGE_D;
#if T026_DIAG_FIRST
            const uint32_t maxDiagStack = (tail == MAX_KV_STACK_LEN) ? nStacks : (nStacks - 1U);
            const uint32_t diagStack = qTile >> 4U;
            const uint32_t startStack = (diagStack < maxDiagStack) ? diagStack : 0U;
#else
            const uint32_t startStack = 0U;
#endif
            const uint64_t headQ = static_cast<uint64_t>(head) * qHeadStride;
            const uint64_t headK = static_cast<uint64_t>(head) * kvHeadStrideK;
            auto query = g.gQ[headQ + static_cast<uint64_t>(qStart) * SAGE_D];
            detail::h3_try_disable_l2_cache(query);
            const auto key = g.gK[headK];
            const LayoutQ layoutQ(rows, SAGE_D, static_cast<uint32_t>(qHeadStride));
            uint32_t singleHead = 1U;
            if (cachedHead != head) {
                blockMmadQK.CacheStaticKScale(g.gKScale[static_cast<uint64_t>(head) * allocKSc], liveKSc);
                cachedHead = head;
            }
            blockMmadQK.SetStaticQBlkScale(g.gQScale.GetValue(static_cast<uint64_t>(head) * allocQSc + qTile));
            blockMmadQK.loadQGM(query, layoutQ, rows, singleHead, SAGE_D);
            for (uint32_t kvStep = 0U; kvStep < nStacks; ++kvStep) {
                const bool last = kvStep + 1U == nStacks;
                uint32_t physKvStack = MapSagePhysStack(startStack, kvStep, nStacks);
                const uint32_t cols = (physKvStack + 1U == nStacks) ? tail : MAX_KV_STACK_LEN;
                const uint64_t score = scoreBase + issueSlot * SAGE_PITCH;
                const LayoutS layoutS(rows, cols, MAX_KV_STACK_LEN);
                const GemmCoord shapeQK{rows, cols, SAGE_D};
                blockMmadQK(query, key, g.gS[score], g.gBlockTable, layoutQ, layoutK, layoutS,
                            shapeQK, physKvStack, nStacks, SAGE_D, SAGE_D);
                if (last) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
                issueSlot = NextSageSlot(issueSlot);
            }
        }
#endif
        return;
#endif
        Sage28x128Task tasks[STACK_SLOTS];
#ifdef __DAV_C220_VEC__
        bool stackAllDmOne[STACK_SLOTS] = {false, false, false};
#endif
        uint32_t issueSlot = 0U;
        uint32_t issueTaskSlot = 0U;
        uint32_t pvStack = 0U;
        uint32_t pvSlot = 0U;
        uint32_t pvTaskSlot = 0U;
        uint32_t fill = 0U;

#ifdef __DAV_C220_CUBE__
        constexpr uint32_t kScaleBlock = T019_QK_N256 ? 256U : 128U;
        const uint32_t allocKSc = CeilDiv(kvSeqlenAllocated, kScaleBlock);
        const uint32_t allocQSc = CeilDiv(kvSeqlenAllocated, SAGE_D);
        const uint32_t liveKSc = CeilDiv(seq, kScaleBlock);
        uint32_t cachedHead = SAGE_H;
        const LayoutK layoutK(SAGE_D, MAX_KV_STACK_LEN);
#endif
        for (uint32_t taskIdx = coreIdx; taskIdx < SAGE_H * qTiles; taskIdx += coreNum) {
            const uint32_t head = taskIdx / qTiles;
            const uint32_t qTile = taskIdx - head * qTiles;
            const uint32_t rows = qTile + 1U == qTiles ? lastRows : SAGE_D;
            const uint32_t qStart = qTile * SAGE_D;
#if T026_DIAG_FIRST
            // Start on the self-diagonal 2048-col stack so kvStep==0 establishes the true row max
            // while guaranteeing kvStep==0 always has a full 2048-col stack when tail < 2048.
            const uint32_t maxDiagStack = (tail == MAX_KV_STACK_LEN) ? nStacks : (nStacks - 1U);
            const uint32_t diagStack = qTile >> 4U;
            const uint32_t startStack = (diagStack < maxDiagStack) ? diagStack : 0U;
#else
            const uint32_t startStack = 0U;
#endif
            Sage28x128Task& task = tasks[issueTaskSlot];
            task.rows = rows;
            task.startStack = startStack;
#ifdef __DAV_C220_CUBE__
            const uint64_t headQ = static_cast<uint64_t>(head) * qHeadStride;
            const uint64_t headK = static_cast<uint64_t>(head) * kvHeadStrideK;
            task.headV = static_cast<uint64_t>(head) * kvHeadStrideV;
            auto query = g.gQ[headQ + static_cast<uint64_t>(qStart) * SAGE_D];
            detail::h3_try_disable_l2_cache(query);
            const auto key = g.gK[headK];
            const LayoutQ layoutQ(rows, SAGE_D, static_cast<uint32_t>(qHeadStride));
            uint32_t singleHead = 1U;
            if (cachedHead != head) {
                blockMmadQK.CacheStaticKScale(g.gKScale[static_cast<uint64_t>(head) * allocKSc], liveKSc);
                cachedHead = head;
            }
            blockMmadQK.SetStaticQBlkScale(g.gQScale.GetValue(static_cast<uint64_t>(head) * allocQSc + qTile));
            blockMmadQK.loadQGM(query, layoutQ, rows, singleHead, SAGE_D);
#endif
#ifdef __DAV_C220_VEC__
            task.head = head;
            task.qTile = qTile;
            task.out = static_cast<uint64_t>(qStart) * SAGE_H * SAGE_D + head * SAGE_D;
            task.lse = static_cast<uint64_t>(head) * seq + qStart;
#endif
            for (uint32_t kvStep = 0U; kvStep < nStacks; ++kvStep) {
                const bool last = kvStep + 1U == nStacks;
                uint32_t physKvStack = MapSagePhysStack(startStack, kvStep, nStacks);
                const uint32_t cols = (physKvStack + 1U == nStacks) ? tail : MAX_KV_STACK_LEN;
                const uint64_t score = scoreBase + issueSlot * SAGE_PITCH;
                const LayoutS layoutS(rows, cols, MAX_KV_STACK_LEN);
                const GemmCoord shapeQK{rows, cols, SAGE_D};
#ifdef __DAV_C220_CUBE__
                blockMmadQK(query, key, g.gS[score], g.gBlockTable, layoutQ, layoutK, layoutS,
                            shapeQK, physKvStack, nStacks, SAGE_D, SAGE_D);
                if (last) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
#ifdef __DAV_C220_VEC__
                const LayoutP layoutP(rows, cols, MAX_KV_STACK_LEN);
                epilogueOnlineSoftmax(g.gP[score], g.gS[score], layoutP, layoutS, shapeQK, kvStep == 0U,
                                      0U, rows, 1U, issueSlot, issueTaskSlot, qkReady, softmaxPingPongFlag);
                stackAllDmOne[issueSlot] = epilogueOnlineSoftmax.LastAllDmOne();
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
                issueSlot = NextSageSlot(issueSlot);
                if (fill == PRE_LAUNCH) {
                    const Sage28x128Task& pvTask = tasks[pvTaskSlot];
                    const bool pvLast = pvStack + 1U == nStacks;
                    const uint32_t physPvStack = MapSagePhysStack(pvTask.startStack, pvStack, nStacks);
                    const uint32_t pvCols = (physPvStack + 1U == nStacks) ? tail : MAX_KV_STACK_LEN;
#ifdef __DAV_C220_VEC__
                    const bool pvAllDmOne = stackAllDmOne[pvSlot];
#else
                    const bool pvAllDmOne = false;
#endif
                    ConsumeStaticSage28x128Stack(g, pvTask, coreIdx, seq, nStacks, pvCols, physPvStack,
                                                 pvStack == 0U, pvLast, pvSlot, pvTaskSlot, pvAllDmOne);
                    pvSlot = NextSageSlot(pvSlot);
                    pvStack = pvLast ? 0U : pvStack + 1U;
                    pvTaskSlot = pvLast ? NextSageSlot(pvTaskSlot) : pvTaskSlot;
                } else {
                    ++fill;
                }
            }
            issueTaskSlot = NextSageSlot(issueTaskSlot);
        }
        // Exactly the remaining one or two real PV/RO stacks; no synthetic QK or SM.
        for (uint32_t i = 0U; i < fill; ++i) {
            const Sage28x128Task& pvTask = tasks[pvTaskSlot];
            const bool pvLast = pvStack + 1U == nStacks;
            const uint32_t physPvStack = MapSagePhysStack(pvTask.startStack, pvStack, nStacks);
            const uint32_t pvCols = (physPvStack + 1U == nStacks) ? tail : MAX_KV_STACK_LEN;
#ifdef __DAV_C220_VEC__
            const bool pvAllDmOne = stackAllDmOne[pvSlot];
#else
            const bool pvAllDmOne = false;
#endif
            ConsumeStaticSage28x128Stack(g, pvTask, coreIdx, seq, nStacks, pvCols, physPvStack,
                                         pvStack == 0U, pvLast, pvSlot, pvTaskSlot, pvAllDmOne);
            pvSlot = NextSageSlot(pvSlot);
            pvStack = pvLast ? 0U : pvStack + 1U;
            pvTaskSlot = pvLast ? NextSageSlot(pvTaskSlot) : pvTaskSlot;
        }
    }
#endif

    __aicore__ inline bool runMainLoop(uint32_t coreIdx, uint32_t BIdx, uint32_t qSeqlen, uint32_t kvSeqlenCur,
                                       uint32_t qNBlockIdx, uint32_t qSBlockIdx, bool isSplitKV, int32_t stS2IdxNow,
                                       int32_t enS2IdxNow, uint64_t gmOffsetLseFD, uint64_t gmOffsetOFD,
                                       GlobalTensorBundle& globalTensors, StackDescriptor (&descriptors)[STACK_SLOTS],
                                       const uint32_t& currentTaskStateSlot, uint32_t& issuedStackCount,
                                       uint32_t pipelineDrain, uint32_t& softmaxPingPongFlag,
                                       uint32_t fusedHeadTile = 0U)
    {
#if T019_XRAY_STAGE == 1 || T019_XRAY_STAGE == 2
#ifdef __DAV_C220_VEC__
        return false;
#endif
#elif T019_XRAY_STAGE == 3
#ifdef __DAV_C220_CUBE__
        return false;
#endif
#endif
        auto& gQ = globalTensors.gQ;
        auto& gK = globalTensors.gK;
        auto& gV = globalTensors.gV;
        auto& gMask = globalTensors.gMask;
        auto& gBlockTable = globalTensors.gBlockTable;
        auto& gActualQseqlen = globalTensors.gActualQseqlen;
        auto& gActualKvseqlen = globalTensors.gActualKvseqlen;
        auto& gO = globalTensors.gO;
        auto& gLse = globalTensors.gLse;
        auto& gLseFD = globalTensors.gLseFD;
        auto& gOFD = globalTensors.gOFD;
        auto& gS = globalTensors.gS;
        auto& gP = globalTensors.gP;
        auto& gOTmp = globalTensors.gOTmp;
        auto& gOUpdate = globalTensors.gOUpdate;
        auto& gKNew = globalTensors.gKNew;
        auto& gVNew = globalTensors.gVNew;
        auto& gQv = globalTensors.gQv;

        const bool appendKVFlag = (kvNewSeqlen != 0U);
        // Per batch KV length from the caller, already includes the appended new KV
        uint32_t kvSeqlen = kvSeqlenCur;
        uint32_t kvSeqlenOld = appendKVFlag ? (kvSeqlenCur - kvNewSeqlen) : kvSeqlenCur;
        uint32_t prevQSeqlenSum = 0;
        uint32_t prevKvSeqlenSum = 0;

        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            prevQSeqlenSum = static_cast<uint32_t>(gActualQseqlen.GetValue(BIdx));
            if constexpr (!PAGED_CACHE_FLAG) {
                prevKvSeqlenSum =
                    appendKVFlag ? BIdx * kvCacheSeqlen : static_cast<uint32_t>(gActualKvseqlen.GetValue(BIdx));
            }
        } else {
            // BSND / BNSD: Q/O/LSE per-batch storage step is maxQSeqlen.
            prevQSeqlenSum = BIdx * maxQSeqlen;
            if constexpr (!PAGED_CACHE_FLAG) {
                if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
                    // BNSD K/V are per-(batch, head) planes of constant pitch, so the
                    // batch step is a constant (handled in kBOffset/vBOffset below)
                    // and does not depend on the per-batch used KV length.
                    prevKvSeqlenSum = 0;
                } else if (appendKVFlag) {
                    // Capacity-aligned cache: cache batch occupies [BIdx * kvCacheSeqlen, ...).
                    prevKvSeqlenSum = BIdx * kvCacheSeqlen;
                } else {
                    // BSND K seqlens are not variable, just multiply by the batch index to get the offset.
                    prevKvSeqlenSum = static_cast<uint32_t>(gActualKvseqlen.GetValue(0)) * BIdx;
                }
            }
        }

        uint64_t qBOffset = 0;
        uint64_t kBOffset = 0;
        uint64_t vBOffset = 0;
        uint64_t blockBOffset = 0;
        uint64_t oBOffset = 0;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            // BNSD: each batch is a fixed set of qHeads / kvHeads planes; the batch
            // base is the plane size times the head count (no dependence on the
            // per-batch used sequence lengths). O is not affected: it is written as
            // contiguous BSND and uses the formula below.
            qBOffset = static_cast<uint64_t>(BIdx) * qHeads * qHeadStride;
            if constexpr (!PAGED_CACHE_FLAG) {
                kBOffset = static_cast<uint64_t>(BIdx) * kvHeads * kvHeadStrideK;
                vBOffset = static_cast<uint64_t>(BIdx) * kvHeads * kvHeadStrideV;
            } else {
                blockBOffset = static_cast<uint64_t>(BIdx) * blockTableStride;
            }
        } else {
            qBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQ;
            if constexpr (!PAGED_CACHE_FLAG) {
                kBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideK;
                vBOffset = static_cast<uint64_t>(prevKvSeqlenSum) * strideV;
            } else {
                blockBOffset = static_cast<uint64_t>(BIdx) * blockTableStride;
            }
        }
        // O is always contiguous BSND: one batch is prevQSeqlenSum rows of strideO.
        oBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideO;
        // LSE flat offset depends on the output layout the host allocates:
        //   BSND -> (batch, num_heads, seqlen) batch-major: head stride = maxQSeqlen,
        //           each batch occupies prevQSeqlenSum * qHeads elements.
        //   BNSD -> same as BSND: LSE is host-allocated as (batch, num_heads, seqlen)
        //           and the per-batch Q base step is maxQSeqlen.
        //   TND  -> (num_heads, total_q) head-major: head stride = totalQTokens,
        //           per-batch tokens are concatenated along the fast dim, so the
        //           per-batch offset is just prevQSeqlenSum (not scaled by qHeads).
        uint64_t lseBOffset;
        uint32_t lseHeadStride;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::TND) {
            lseBOffset = static_cast<uint64_t>(prevQSeqlenSum);
            lseHeadStride = totalQTokens;
        } else {
            lseBOffset = static_cast<uint64_t>(prevQSeqlenSum) * qHeads;
            lseHeadStride = maxQSeqlen;
        }

        uint32_t curQNBlockTile = fusedHeadTile != 0U ? fusedHeadTile : GetQNBlockTile(qSeqlen, groupSize);
        uint32_t qNBlockNumPerGroup = CeilDiv(groupSize, curQNBlockTile);
        uint32_t curQSBlockTile = GetQSBlockTile(kvSeqlen);
        uint32_t curQSBlockNum = CeilDiv(qSeqlen, curQSBlockTile);
        uint32_t curKSBlockNum = CeilDiv(kvSeqlen, MAX_KV_STACK_LEN);
        if (appendKVFlag) {
            curKSBlockNum = CeilDiv(kvSeqlenOld, MAX_KV_STACK_LEN) + CeilDiv(kvNewSeqlen, MAX_KV_STACK_LEN);
        }

        uint32_t kvNIdx;
        uint32_t qNStartIdx;
        uint32_t qNBlockSize;
        if (fusedHeadTile != 0U) {
            qNStartIdx = qNBlockIdx * curQNBlockTile;
            kvNIdx = qNStartIdx / groupSize;
            qNBlockSize = AscendC::Std::min(curQNBlockTile, qHeads - qNStartIdx);
            if (groupSize != 1U && curQNBlockTile < groupSize) {
                ResolveInGroupHeadSlice(qNBlockIdx, curQNBlockTile, groupSize, qNStartIdx, qNBlockSize, kvNIdx);
            }
        } else {
            uint32_t qNBlockIdxCurGroup = qNBlockIdx % qNBlockNumPerGroup;
            kvNIdx = qNBlockIdx / qNBlockNumPerGroup;
            qNStartIdx = kvNIdx * groupSize + qNBlockIdxCurGroup * curQNBlockTile;
            qNBlockSize = (qNBlockIdxCurGroup == (qNBlockNumPerGroup - 1U))
                              ? (groupSize - qNBlockIdxCurGroup * curQNBlockTile)
                              : curQNBlockTile;
        }
        uint32_t lseTokenOffset = qSBlockIdx * curQSBlockTile;

        uint64_t gmOffsetQ = qBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQ +
                             static_cast<uint64_t>(qNStartIdx) * qHeadStride;
        // MLA absorbed: latent query shares Q's token/head indexing but its
        // own pitch; BNSD batch base adds qHeads, BSND/TND use token stride.
        uint64_t qvBOffset;
        if constexpr (INPUT_LAYOUT == FaiKenel::inputLayout::BNSD) {
            qvBOffset = static_cast<uint64_t>(BIdx) * qHeads * qvHeadStride;
        } else {
            qvBOffset = static_cast<uint64_t>(prevQSeqlenSum) * strideQv;
        }
        uint64_t gmOffsetQv = qvBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideQv +
                              static_cast<uint64_t>(qNStartIdx) * qvHeadStride;
        uint64_t gmOffsetK = kBOffset + static_cast<uint64_t>(kvNIdx) * kvHeadStrideK;
        uint64_t gmOffsetV = vBOffset + static_cast<uint64_t>(kvNIdx) * kvHeadStrideV;
        // newkv are (b, s_new, h_k, d); batch b starts at b * kvNewSeqlen tokens.
        uint64_t gmOffsetKNew =
            appendKVFlag ? static_cast<uint64_t>(BIdx) * kvNewSeqlen * strideK + static_cast<uint64_t>(kvNIdx * embed)
                         : 0;
        uint64_t gmOffsetVNew =
            appendKVFlag ? static_cast<uint64_t>(BIdx) * kvNewSeqlen * strideV + static_cast<uint64_t>(kvNIdx * embedV)
                         : 0;
        uint64_t gmOffsetO = oBOffset + static_cast<uint64_t>(qSBlockIdx * curQSBlockTile) * strideO +
                             static_cast<uint64_t>(qNStartIdx) * oHeadStride;
        uint64_t gmOffsetLse =
            lseBOffset + static_cast<uint64_t>(qNStartIdx) * lseHeadStride + static_cast<uint64_t>(lseTokenOffset);

        uint32_t qSBlockSize =
            (qSBlockIdx == (curQSBlockNum - 1U)) ? (qSeqlen - qSBlockIdx * curQSBlockTile) : curQSBlockTile;
        uint32_t rowNum = qSBlockSize * qNBlockSize;
        uint32_t segN = AscendC::Std::min(qNBlockSize, groupSize);
        uint32_t segNum = CeilDiv(qNBlockSize, segN);
        uint32_t segRows = qSBlockSize * segN;
        uint32_t segL1Stride = RoundUp(segRows, FaiKenel::BLOCK_SIZE) * embedRound;

        uint32_t noSkipKvS = kvSeqlen;
        uint32_t kvSLoopNumTotal = 0;
        uint32_t kvStart = 0;
        int64_t windowSizeLeftStartLen = 0;
        int64_t windowSizeLeftEndLen = 0;
        int64_t windowSizeRightStartLen = 0;
        int64_t windowSizeRightEndLen = 0;
        bool notPreMask = true;
        bool notNextMask = true;
        int32_t invalidSuffixStartRow = 0;     // 0 disables suffix clearing.
        int32_t invalidPrefixEndRow = qSeqlen; // qSeqlen disables prefix clearing.
        bool startsWithMaskTile = false;
        bool startsWithMaskThenNomaskFlag = false;
        if (maskType == 1U) {
            int64_t diffS = static_cast<int64_t>(kvSeqlen) - static_cast<int64_t>(qSeqlen);
            int64_t causalKvEnd = static_cast<int64_t>((qSBlockIdx + 1U) * curQSBlockTile) + diffS;
            causalKvEnd = causalKvEnd < 0 ? 0 : causalKvEnd;
            noSkipKvS = AscendC::Std::min(causalKvEnd, static_cast<int64_t>(kvSeqlen));
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
            invalidPrefixEndRow = qSeqlen > kvSeqlen ? static_cast<int32_t>(qSeqlen - kvSeqlen) : invalidPrefixEndRow;
        } else if (maskType == 2U) {
            // Apply the API's bottom-right window to the actual sequence.
            // Do arithmetic in signed 64-bit before clipping or converting to
            // block indices; declared ragged bounds can be much larger than Q/K.
            const int64_t qLength = static_cast<int64_t>(qSeqlen);
            const int64_t kvLength = static_cast<int64_t>(kvSeqlen);
            const int64_t seqDiff = kvLength - qLength;
            const int64_t qBlockBase = static_cast<int64_t>(qSBlockIdx) * curQSBlockTile;
            notPreMask = windowSizeLeft < 0 || windowSizeLeft >= kvLength - 1;
            notNextMask = windowSizeRight < 0 || windowSizeRight >= qLength - 1;
            if (!notPreMask) {
                const int64_t leftOrigin = seqDiff - windowSizeLeft;
                windowSizeLeftStartLen = qBlockBase + leftOrigin;
                windowSizeLeftEndLen = windowSizeLeftStartLen + qSBlockSize;
                const int64_t firstKey =
                    AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeLeftStartLen));
                kvStart = static_cast<uint32_t>(firstKey) / MAX_KV_STACK_LEN;
                if (windowSizeLeftEndLen > kvLength) {
                    invalidSuffixStartRow = static_cast<int32_t>(
                        AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, kvLength - leftOrigin)));
                }
            }
            if (!notNextMask) {
                const int64_t rightOrigin = seqDiff + windowSizeRight;
                windowSizeRightStartLen = qBlockBase + rightOrigin;
                // Exclusive upper bound: the inclusive end of the last row + 1.
                windowSizeRightEndLen = windowSizeRightStartLen + qSBlockSize;
                const int64_t endKey =
                    AscendC::Std::min(kvLength, AscendC::Std::max(int64_t{0}, windowSizeRightEndLen));
                noSkipKvS = static_cast<uint32_t>(endKey);
                if (windowSizeRightStartLen < 0) {
                    invalidPrefixEndRow =
                        static_cast<int32_t>(AscendC::Std::min(qLength, AscendC::Std::max(int64_t{0}, -rightOrigin)));
                }
            }
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
        } else {
            noSkipKvS = kvSeqlen;
            kvSLoopNumTotal = CeilDiv(noSkipKvS, MAX_KV_STACK_LEN);
        }

        // Match FA GPU split-KV: n_block_min/max = split ∩ window (do not overwrite SWA).
        uint32_t winKvStart = kvStart;
        uint32_t winKvEnd = kvSLoopNumTotal;
        uint32_t kvEnd = winKvEnd;

        // Append-KV phase split: [0, kvStartOld) reads the cache,
        // [kvStartOld, kvEnd) reads newkv and writes it back to the cache
        // (writeback must run even for fully-masked tiles).
        uint32_t kvStartOld = 0;
        uint32_t kvLoopNumTotalNew = 0;
        uint32_t kvSLoopNumTotalOld = kvSLoopNumTotal;
        if (appendKVFlag) {
            kvStartOld = CeilDiv(kvSeqlenOld, MAX_KV_STACK_LEN);
            kvSLoopNumTotalOld =
                CeilDiv(AscendC::Std::max((int64_t)0, AscendC::Std::min(static_cast<int64_t>(noSkipKvS),
                                                                        static_cast<int64_t>(kvSeqlenOld))),
                        (int64_t)MAX_KV_STACK_LEN);
            kvLoopNumTotalNew = CeilDiv(kvNewSeqlen, MAX_KV_STACK_LEN);
            kvSLoopNumTotal = kvSLoopNumTotalOld + kvLoopNumTotalNew;
            kvEnd = kvSLoopNumTotal;
            // winKvEnd must be the per-phase total (v3 captures it after
            // the append update) so the FD fdEnd fallback covers old+new.
            winKvEnd = kvSLoopNumTotal;
        }

        // FD cap runs AFTER the append update (v3 order): the coreInfo S2
        // slice is final and must not be overridden by append's kvEnd.
        if (flashDecodeFlag != 0U) {
            uint32_t fdStart = static_cast<uint32_t>(stS2IdxNow);
            uint32_t fdEnd =
                (enS2IdxNow == static_cast<int32_t>(curKSBlockNum)) ? winKvEnd : static_cast<uint32_t>(enS2IdxNow);
            kvStart = AscendC::Std::max(fdStart, winKvStart);
            kvEnd = AscendC::Std::min(fdEnd, winKvEnd);
        }

        int32_t stackSeqCount = 0;
        uint32_t preKVNum = PRE_LAUNCH;
        uint32_t blockStackNum = (MAX_KV_STACK_LEN - 1 + pagedBlockSize) / pagedBlockSize;
        uint32_t stackSeqTile = MAX_KV_STACK_LEN;
        uint32_t stackSeqTilePad = MAX_KV_STACK_LEN;
        uint32_t taskStackCount = 0;

        // Keep issuedStackCount across tasks: the two delayed PV stacks of the
        // previous task are consumed by this task's loop, so a task with only one
        // or two KV stacks never pays a full pipeline drain. The last task on the
        // core flushes the ring via pipelineDrain.

        const bool taskOwnsSink = hasSink && (stS2IdxNow == 0);
        const bool isEmptyTask = kvStart >= kvEnd;
        if (__builtin_expect(isEmptyTask, false)) {
#ifdef __DAV_C220_VEC__
            if (!isSplitKV) {
                LayoutO layoutOInit(qSeqlen, static_cast<uint32_t>(oRowStride));
                LayoutLse layoutLseInit(qHeads, lseHeadStride);
                EpilogueInitOut epilogueInitOut(resource);
                epilogueInitOut(gO[gmOffsetO], gLse[gmOffsetLse], layoutOInit, layoutLseInit, qSBlockSize, qNBlockSize,
                                embedV, static_cast<uint32_t>(oHeadStride));
                if (taskOwnsSink) {
                    // gLse is the full BNS/NT buffer. lseBOffset is the batch base;
                    // head and token offsets are applied inside the overwrite.
                    epilogueRescaleO.OverwriteEmptyTaskLse(gLse[lseBOffset], lseHeadStride, qSBlockIdx * curQSBlockTile,
                                                           qSBlockSize, qNBlockSize, qNStartIdx, gSink);
                }
            } else if (taskOwnsSink) {
                epilogueRescaleO.OverwriteEmptySplitLse(gLseFD[gmOffsetLseFD], qSBlockSize, qNBlockSize, qNStartIdx,
                                                        gSink);
            }
#endif
            if (pipelineDrain == 0) {
                return false;
            }
            // A final empty task still drains the preceding tasks' delayed PV.
            kvStart = kvEnd;
        }

#ifdef __DAV_C220_CUBE__
        // layoutQTemp carries the per-head plane pitch as its row stride (used by
        // the Nd2Nz load as the source row distance): embed for BSND / TND,
        // maxQSeqlen * embed for BNSD. The token stride (distance between Q
        // token groups) is strideQ (qHeads * embed for BSND / TND, embed for BNSD).
        LayoutQ layoutQTemp(rowNum, embedQK, static_cast<uint32_t>(qHeadStride));
        LayoutK layoutKTemp(strideK, stackSeqTile);
        LayoutK layoutKLatent(strideV, stackSeqTile);
        LayoutV layoutVTemp(stackSeqTile, strideV);
        if (!isEmptyTask) {
            blockMmadQK.resetBlockStart(kvStart, pagedBlockSize);
#if T016_SAGE_INT8
            constexpr uint32_t K_SCALE_BLK = (T016_SAGE_INT8 >= 2 && T019_QK_N256) ? 256U : 128U;
            const uint32_t kBlkPerHead = CeilDiv(kvSeqlenAllocated, K_SCALE_BLK);
            const uint32_t qBlkPerHead = CeilDiv(kvSeqlenAllocated, 128U);
            const float qBlkSc =
                globalTensors.gQScale.GetValue(static_cast<uint64_t>(qNStartIdx) * qBlkPerHead + qSBlockIdx);
            blockMmadQK.SetKScale(globalTensors.gKScale[static_cast<uint64_t>(kvNIdx) * kBlkPerHead], qBlkSc);
#endif
            if constexpr (std::is_same_v<ElementK, ElementV>) {
                if (mlaAbsorbed) {
                    blockMmadQK.SetMlaLatentDim(embedV);
                    blockMmadQK.SetMlaLatentQ(static_cast<uint32_t>(qvHeadStride), static_cast<uint32_t>(strideQv));
                    blockMmadQK.SetMlaRopeQ(gQ[gmOffsetQ], static_cast<uint32_t>(qHeadStride),
                                            static_cast<uint32_t>(strideQ));
                    blockMmadQK.SetMlaRopeK(gK[gmOffsetK], static_cast<uint32_t>(strideK), keyPageStride);
                    blockMmadQK.loadQGM(gQv[gmOffsetQv], layoutQTemp, rowNum, qNBlockSize,
                                        static_cast<uint32_t>(strideQv));
                } else {
                    for (uint32_t seg = 0; seg < segNum; ++seg) {
                        LayoutQ layoutSegmentQ(segRows, embed, static_cast<uint32_t>(qHeadStride));
                        blockMmadQK.loadQGM(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                            layoutSegmentQ, segRows, segN, static_cast<uint32_t>(strideQ),
                                            seg * segL1Stride, seg == 0, seg + 1 == segNum);
                    }
                }
            } else {
                for (uint32_t seg = 0; seg < segNum; ++seg) {
                    LayoutQ layoutSegmentQ(segRows, embed, static_cast<uint32_t>(qHeadStride));
                    blockMmadQK.loadQGM(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                        layoutSegmentQ, segRows, segN, static_cast<uint32_t>(strideQ),
                                        seg * segL1Stride, seg == 0, seg + 1 == segNum);
                }
            }
        }
#endif
#ifdef __DAV_C220_VEC__
        // Causal mask bounds are task invariants: hoist them out of the per-tile
        // loop so each KV tile only compares against the cached values.
        int64_t causalTriUp = 0;
        uint32_t causalTriDown = 0;
        uint32_t causalLastNoMaskTile = 0;
        if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
            causalTriUp = static_cast<int64_t>(noSkipKvS) - static_cast<int64_t>(qSBlockSize);
            causalTriDown = static_cast<uint32_t>(noSkipKvS);
            if (causalTriUp + 1U == kvSeqlen) {
                causalLastNoMaskTile = kvSLoopNumTotal - 1U;
            } else if (causalTriUp + 1U == kvSeqlenOld) {
                causalLastNoMaskTile = kvStartOld - 1U;
            } else if (causalTriUp + 1U < kvSeqlenOld) {
                causalLastNoMaskTile = (causalTriUp + 1U) / MAX_KV_STACK_LEN - 1U;
            } else {
                causalLastNoMaskTile = kvStartOld + (causalTriUp + 1U - kvSeqlenOld) / MAX_KV_STACK_LEN - 1U;
            }
        }
#endif
        for (uint32_t kvSIdx = kvStart; kvSIdx < kvEnd + pipelineDrain; kvSIdx++) {
#ifdef __DAV_C220_CUBE__
            bool vPrefetchedThisIter = false;
#endif
            if (kvSIdx < kvEnd) {
                const bool isAppendBlock = appendKVFlag && (kvSIdx >= kvStartOld);
                const bool doCopyback = isAppendBlock && (qSBlockIdx == (BIdx % curQSBlockNum));
                const uint32_t kvSIdxLocal = isAppendBlock ? kvSIdx - kvStartOld : kvSIdx;
                auto gQKSrc = isAppendBlock ? gKNew : gK;
                const uint64_t qkSrcOffset = isAppendBlock ? gmOffsetKNew : gmOffsetK;
                const uint64_t qkCacheOffset =
                    doCopyback ? static_cast<uint64_t>(kvSeqlenOld) + kvSIdxLocal * MAX_KV_STACK_LEN : 0;
                const uint32_t curStackTileMod = issuedStackCount % STACK_SLOTS;
                StackDescriptor& desc = descriptors[curStackTileMod];
                // Bound split tails by the fixed QK/PV workspace capacity.
                desc.stackSeqTile = AscendC::Std::min(
                    MAX_KV_STACK_LEN, GetStackSeqTile(isAppendBlock, kvSIdx, kvSIdxLocal, kvLoopNumTotalNew,
                                                      kvSLoopNumTotalOld, noSkipKvS, kvSeqlenOld, kvNewSeqlen));

                desc.gmOffsetV = gmOffsetV;
                // Delayed PV retains this stack's source, cache destination and writeback owner.
                desc.gmOffsetVSrc = isAppendBlock ? gmOffsetVNew : gmOffsetV;
                desc.pvCacheOffset = qkCacheOffset;
                desc.isAppendBlock = isAppendBlock;
                desc.doCopyback = doCopyback;
                desc.gmOffsetO = gmOffsetO;
                desc.gmOffsetLse = gmOffsetLse;
                desc.gmOffsetLseFD = gmOffsetLseFD;
                desc.gmOffsetOFD = gmOffsetOFD;
                desc.isSplitKV = isSplitKV;
                desc.blockBOffset = blockBOffset;
                desc.rowNum = rowNum;
                desc.qSeqlen = qSeqlen;
                desc.qSBlockSize = qSBlockSize;
                desc.qNBlockSize = qNBlockSize;
                desc.kvSIdx = kvSIdxLocal;
                desc.kvSLoopNumTotal = kvSLoopNumTotal;
                desc.noSkipKvS = noSkipKvS;
                desc.slot = curStackTileMod;
                desc.taskStateSlot = currentTaskStateSlot;
                desc.firstStack = taskStackCount == 0;
                desc.lastStack = kvSIdx + 1 >= kvEnd;
                desc.invalidSuffixStartRow = invalidSuffixStartRow;
                desc.invalidPrefixEndRow = invalidPrefixEndRow;
                desc.qSBlockIdx = qSBlockIdx;
                desc.curQNBlockTile = curQNBlockTile;
                desc.applySink = taskOwnsSink;
                desc.qNStartIdx = qNStartIdx;
                uint64_t gmOffsetS = static_cast<uint64_t>(coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS +
                                                           curStackTileMod * WORKSPACE_BLOCK_SIZE_DB);
                GemmCoord actualBlockShapeQK{rowNum, desc.stackSeqTile, embedQK};
                LayoutS layOutS(rowNum, desc.stackSeqTile, stackSeqTilePad);
#ifdef __DAV_C220_CUBE__
                if constexpr (std::is_same_v<ElementK, ElementV>) {
                    AscendC::GlobalTensor<ElementK> gQKSrcLatent = mlaAbsorbed ? gV[gmOffsetV] : gQKSrc[qkSrcOffset];
                    LayoutK layoutQKSrc = mlaAbsorbed ? layoutKLatent : layoutKTemp;
                    const uint32_t qkStrideKV = mlaAbsorbed ? static_cast<uint32_t>(strideV) : strideK;
                    if constexpr (PAGED_CACHE_FLAG) {
                        blockMmadQK(gQ[gmOffsetQ], gQKSrcLatent, gS[gmOffsetS],
                                    isAppendBlock ? gBlockTable : gBlockTable[blockBOffset], layoutQTemp, layoutQKSrc,
                                    layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal, pagedBlockSize,
                                    qkStrideKV, doCopyback, gK[gmOffsetK], qkCacheOffset, gBlockTable,
                                    isAppendBlock ? pagedBlockSize : 0U, static_cast<uint32_t>(blockBOffset));
                    } else {
                        if (mlaAbsorbed) {
                            blockMmadQK(gQ[gmOffsetQ], gQKSrcLatent, gS[gmOffsetS], gBlockTable, layoutQTemp,
                                        layoutQKSrc, layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal,
                                        pagedBlockSize, qkStrideKV, doCopyback, gK[gmOffsetK], qkCacheOffset);
                        } else if (segNum == 1U) {
#if T024_PV_V4CHUNK && T025_VPREF && T019_XRAY_STAGE != 1
                            if constexpr (std::is_same_v<ElementQ, int8_t> && T019_CUBE_ROWSUM == 0) {
                                if (issuedStackCount >= PRE_LAUNCH) {
                                    const StackDescriptor& pvNext =
                                        descriptors[(issuedStackCount - PRE_LAUNCH) % STACK_SLOTS];
                                    if (pvNext.qNBlockSize <= groupSize) {
                                        auto gPVSrcPre = pvNext.isAppendBlock ? gVNew : gV;
                                        const uint64_t vPreOff =
                                            pvNext.gmOffsetVSrc +
                                            static_cast<uint64_t>(pvNext.kvSIdx) * MAX_KV_STACK_LEN * strideV;
                                        blockMmadQK.ArmVPrefetch(gPVSrcPre[vPreOff], pvNext.stackSeqTile,
                                                                 static_cast<uint32_t>(strideV));
                                        vPrefetchedThisIter = true;
                                    } else {
                                        blockMmadQK.ClearVPrefetch();
                                    }
                                } else {
                                    blockMmadQK.ClearVPrefetch();
                                }
                            }
#endif
                            blockMmadQK(gQ[gmOffsetQ], gQKSrc[qkSrcOffset], gS[gmOffsetS], gBlockTable, layoutQTemp,
                                        layoutKTemp, layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal,
                                        pagedBlockSize, strideK, doCopyback, gK[gmOffsetK], qkCacheOffset);
                        } else {
                            LayoutQ layoutSegmentQ(segRows, embed, static_cast<uint32_t>(qHeadStride));
                            LayoutS layoutSegmentS(segRows, desc.stackSeqTile, stackSeqTilePad);
                            GemmCoord segmentShapeQK{segRows, desc.stackSeqTile, embed};
                            for (uint32_t seg = 0; seg < segNum; ++seg) {
                                uint64_t kHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideK;
                                blockMmadQK(gQ[gmOffsetQ + static_cast<uint64_t>(seg * segN) * qHeadStride],
                                            gQKSrc[qkSrcOffset + kHeadOffset],
                                            gS[gmOffsetS + seg * segRows * stackSeqTilePad], gBlockTable,
                                            layoutSegmentQ, layoutKTemp, layoutSegmentS, segmentShapeQK, kvSIdxLocal,
                                            kvSLoopNumTotal, pagedBlockSize, strideK, doCopyback,
                                            gK[gmOffsetK + kHeadOffset], qkCacheOffset,
                                            AscendC::GlobalTensor<int32_t>(), 0, 0, seg * segL1Stride);
                            }
                        }
                    }
                } else {
                    blockMmadQK(gQ[gmOffsetQ], gQKSrc[qkSrcOffset], gS[gmOffsetS], gBlockTable, layoutQTemp,
                                layoutKTemp, layOutS, actualBlockShapeQK, kvSIdxLocal, kvSLoopNumTotal, pagedBlockSize,
                                strideK, doCopyback, gK[gmOffsetK], qkCacheOffset);
                }
                if (kvSIdx == kvEnd - 1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
                }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
#endif
#ifdef __DAV_C220_VEC__
                LayoutP layOutP(rowNum, desc.stackSeqTile, stackSeqTilePad);
                LayoutMask layOutMask(COMP_TRIU_MASK_DIM_LEN, COMP_TRIU_MASK_DIM_LEN);
                uint64_t gmOffsetP = gmOffsetS;
                uint32_t kvSStartIdx =
                    isAppendBlock ? kvSeqlenOld + kvSIdxLocal * MAX_KV_STACK_LEN : kvSIdx * MAX_KV_STACK_LEN;
                uint32_t kvSEndIdx = kvSStartIdx + desc.stackSeqTile;
                if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_CAUSAL) {
                    const int64_t triUp = causalTriUp;
                    const uint32_t triDown = causalTriDown;
                    bool doTriUMask = triUp < static_cast<int64_t>(kvSEndIdx - 1U);
                    // A single call site per branch: the softmax body is fully
                    // inlined, so duplicating the call for the flash-decode flag
                    // doubles the per-tile instruction footprint (icache pressure).
                    const bool isFlashDecode = (flashDecodeFlag != 0U);
                    if (doTriUMask) {
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gMask, layOutP, layOutS, layOutMask,
                                              actualBlockShapeQK, desc.firstStack, qSBlockSize, qNBlockSize,
                                              curStackTileMod, desc.taskStateSlot, qkReady, softmaxPingPongFlag, triUp,
                                              triDown, kvSStartIdx, kvSEndIdx, isFlashDecode ? isSplitKV : false);
                    } else {
                        const uint32_t lastNoMaskTile = causalLastNoMaskTile;
                        const int32_t lastNoMaskStackId =
                            isFlashDecode ? ((int32_t)lastNoMaskTile - (int32_t)kvStart) : (int32_t)lastNoMaskTile;
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                              desc.firstStack, (stackSeqCount == lastNoMaskStackId), qSBlockSize,
                                              qNBlockSize, curStackTileMod, desc.taskStateSlot, qkReady,
                                              softmaxPingPongFlag, isFlashDecode ? isSplitKV : false, false, false);
                    }
                } else if constexpr (MASK_TYPE == FaiKenel::MaskType::MASK_SWA) {
                    // StartLen can be negative when Sq>>Sk; compare in int64 so
                    // it is not promoted against uint32 kvSStartIdx/kvSEndIdx.
                    int64_t kvStartI = static_cast<int64_t>(kvSStartIdx);
                    int64_t kvEndI = static_cast<int64_t>(kvSEndIdx);
                    bool doTriUPreMask =
                        (maskType != 2 || notPreMask)
                            ? false
                            : (windowSizeLeftStartLen >= kvStartI && windowSizeLeftStartLen < kvEndI) ||
                                  (windowSizeLeftEndLen > kvStartI && windowSizeLeftEndLen <= kvEndI) ||
                                  (windowSizeLeftStartLen <= kvStartI && windowSizeLeftEndLen >= kvEndI);
                    bool doTriUNextMask =
                        (maskType != 2 || notNextMask)
                            ? false
                            : (windowSizeRightStartLen >= kvStartI && windowSizeRightStartLen < kvEndI) ||
                                  (windowSizeRightEndLen > kvStartI && windowSizeRightEndLen <= kvEndI) ||
                                  (windowSizeRightStartLen <= kvStartI && windowSizeRightEndLen >= kvEndI);
                    bool doTriUMask = (doTriUPreMask || doTriUNextMask);
                    if (doTriUMask) {
                        startsWithMaskTile = true;
                        startsWithMaskThenNomaskFlag = true;
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], gMask, layOutP, layOutS, layOutMask,
                                              actualBlockShapeQK, desc.firstStack, qSBlockSize, qNBlockSize,
                                              curStackTileMod, desc.taskStateSlot, qkReady, softmaxPingPongFlag,
                                              kvSStartIdx, doTriUPreMask, doTriUNextMask, windowSizeLeftStartLen,
                                              windowSizeLeftEndLen, windowSizeRightStartLen, windowSizeRightEndLen,
                                              (flashDecodeFlag != 0U) ? isSplitKV : false);
                    } else {
                        bool isLastNoMaskStackTile =
                            notNextMask || (windowSizeRightStartLen >= kvSeqlen) || (windowSizeRightStartLen < 0);
                        uint32_t kvSeqlenLimit = isLastNoMaskStackTile ? kvSeqlen : windowSizeRightStartLen;
                        uint32_t alignedKvSeqlenLimit = isLastNoMaskStackTile
                                                            ? RoundUp(kvSeqlenLimit, MAX_KV_STACK_LEN)
                                                            : RoundDown(kvSeqlenLimit, MAX_KV_STACK_LEN);
                        uint32_t noMaskStackSeqNum =
                            (alignedKvSeqlenLimit - kvStart * MAX_KV_STACK_LEN) / MAX_KV_STACK_LEN;
                        epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                              desc.firstStack, (stackSeqCount == noMaskStackSeqNum - 1), qSBlockSize,
                                              qNBlockSize, curStackTileMod, desc.taskStateSlot, qkReady,
                                              softmaxPingPongFlag, (flashDecodeFlag != 0U) ? isSplitKV : false,
                                              startsWithMaskTile, startsWithMaskThenNomaskFlag);
                        startsWithMaskTile = false;
                    }
                } else {
                    epilogueOnlineSoftmax(gP[gmOffsetP], gS[gmOffsetS], layOutP, layOutS, actualBlockShapeQK,
                                          desc.firstStack, 0, qSBlockSize, qNBlockSize, curStackTileMod,
                                          desc.taskStateSlot, qkReady, softmaxPingPongFlag,
                                          (flashDecodeFlag != 0U) ? isSplitKV : false, false, false);
                }
                desc.allDmOne = epilogueOnlineSoftmax.LastAllDmOne();
#if T019_XRAY_STAGE != 3
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
#endif
            }
#if T019_XRAY_STAGE != 1
            if (issuedStackCount >= PRE_LAUNCH) {
                StackDescriptor& pvDesc = descriptors[(issuedStackCount - PRE_LAUNCH) % STACK_SLOTS];
                constexpr uint64_t O_BLOCK_STRIDE =
                    T016_STATIC_HD ? (static_cast<uint64_t>(128) * 128U) : WORKSPACE_BLOCK_SIZE_DB;
                uint64_t gmOffsetOTmp =
                    static_cast<uint64_t>(coreIdx * O_BLOCK_STRIDE * STACK_SLOTS + pvDesc.slot * O_BLOCK_STRIDE);
                constexpr uint64_t ROWSUM_STRIDE = 128ULL * 32ULL;
                const uint64_t gmOffsetRowSum =
                    static_cast<uint64_t>(coreIdx) * ROWSUM_STRIDE * STACK_SLOTS + static_cast<uint64_t>(pvDesc.slot) * ROWSUM_STRIDE;
                GemmCoord actualBlockShapePV{pvDesc.rowNum, embedV, pvDesc.stackSeqTile};
                LayoutOTmp layoutOTmp(pvDesc.rowNum, embedV, embedRoundV);
#ifdef __DAV_C220_CUBE__
                if constexpr (std::is_same_v<ElementP, int8_t> && T019_CUBE_ROWSUM) {
                    blockMmadPV.SetRowSumOut(globalTensors.gRowSum[gmOffsetRowSum]);
                }
                auto gPVSrc = pvDesc.isAppendBlock ? gVNew : gV;
                LayoutP layoutPTemp(pvDesc.rowNum, pvDesc.stackSeqTile, stackSeqTilePad);
                uint64_t gmOffsetP =
                    coreIdx * WORKSPACE_BLOCK_SIZE_DB * STACK_SLOTS + pvDesc.slot * WORKSPACE_BLOCK_SIZE_DB;
                if constexpr (PAGED_CACHE_FLAG) {
                    // Delayed PV derives its page cursor from its own stack, not the current QK task.
                    blockMmadPV.resetBlockStart(pvDesc.kvSIdx, pagedBlockSize);
                    blockMmadPV(gP[gmOffsetP], gPVSrc[pvDesc.gmOffsetVSrc], gOTmp[gmOffsetOTmp],
                                pvDesc.isAppendBlock ? gBlockTable : gBlockTable[pvDesc.blockBOffset], layoutPTemp,
                                layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx, pvDesc.kvSLoopNumTotal,
                                pagedBlockSize, pvDesc.noSkipKvS, strideV, blockStackNum, softmaxReady,
                                pvDesc.doCopyback, gV[pvDesc.gmOffsetV], pvDesc.pvCacheOffset, gBlockTable,
                                pvDesc.isAppendBlock ? pagedBlockSize : 0U, static_cast<uint32_t>(pvDesc.blockBOffset));
                } else if (pvDesc.qNBlockSize <= groupSize) {
#if T024_PV_V4CHUNK
                    blockMmadPV.SetVChunk0Prefetched(vPrefetchedThisIter);
#endif
                    blockMmadPV(gP[gmOffsetP], gPVSrc[pvDesc.gmOffsetVSrc], gOTmp[gmOffsetOTmp], gBlockTable,
                                layoutPTemp, layoutVTemp, layoutOTmp, actualBlockShapePV, pvDesc.kvSIdx,
                                pvDesc.kvSLoopNumTotal, pagedBlockSize, pvDesc.noSkipKvS, strideV, blockStackNum,
                                softmaxReady, pvDesc.doCopyback, gV[pvDesc.gmOffsetV], pvDesc.pvCacheOffset);
                } else {
                    uint32_t pvSegN = AscendC::Std::min(pvDesc.qNBlockSize, groupSize);
                    uint32_t pvSegNum = CeilDiv(pvDesc.qNBlockSize, pvSegN);
                    uint32_t pvSegRows = pvDesc.qSBlockSize * pvSegN;
                    LayoutP layoutSegmentP(pvSegRows, pvDesc.stackSeqTile, stackSeqTilePad);
                    LayoutOTmp layoutSegmentO(pvSegRows, embedV, embedRoundV);
                    GemmCoord segmentShapePV{pvSegRows, embedV, pvDesc.stackSeqTile};
                    for (uint32_t seg = 0; seg < pvSegNum; ++seg) {
                        uint64_t vHeadOffset = static_cast<uint64_t>(seg) * kvHeadStrideV;
                        blockMmadPV(gP[gmOffsetP + seg * pvSegRows * stackSeqTilePad],
                                    gPVSrc[pvDesc.gmOffsetVSrc + vHeadOffset],
                                    gOTmp[gmOffsetOTmp + seg * pvSegRows * embedRoundV], gBlockTable, layoutSegmentP,
                                    layoutVTemp, layoutSegmentO, segmentShapePV, pvDesc.kvSIdx, pvDesc.kvSLoopNumTotal,
                                    pagedBlockSize, pvDesc.noSkipKvS, strideV, blockStackNum, softmaxReady,
                                    pvDesc.doCopyback, gV[pvDesc.gmOffsetV + vHeadOffset], pvDesc.pvCacheOffset,
                                    AscendC::GlobalTensor<int32_t>(), 0, 0, seg == 0);
                    }
                }
#if T019_XRAY_STAGE != 2
                Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(pvReady);
#endif
#endif
#ifdef __DAV_C220_VEC__
                if constexpr (std::is_same_v<ElementOTmp, int32_t> && T019_CUBE_ROWSUM) {
                    epilogueRescaleO.SetRowSumIn(globalTensors.gRowSum[gmOffsetRowSum]);
                }
                epilogueRescaleO.SetAllDmOne(pvDesc.allDmOne);
                LayoutO layoutO(pvDesc.qSeqlen, static_cast<uint32_t>(oRowStride));
                LayoutUpdate layoutUpdate(pvDesc.rowNum, embedV, embedRoundV);
                // Head-major LSE: (num_heads, headStride). stride(0)=headStride is
                // maxQSeqlen (BSND) or totalQTokens (TND) — the correct per-layout head
                // stride, so rescale_o.hpp's gLse[qNIdx * layoutLse.stride(0)] lands right.
                LayoutLse layoutLse(qHeads, (INPUT_LAYOUT == FaiKenel::inputLayout::TND) ? totalQTokens : maxQSeqlen);
                uint64_t gmOffsetUpdate = static_cast<uint64_t>(coreIdx * O_BLOCK_STRIDE);

                if (flashDecodeFlag != 0U) {
                    LayoutLse layoutgmLse(pvDesc.qSBlockSize, pvDesc.qNBlockSize);
                    LayoutLse layoutgmLo(pvDesc.qSBlockSize, embedV * pvDesc.qNBlockSize);
                    typename EpilogueRescaleO::SplitKVParams splitParams;
                    splitParams.isSplitkv = pvDesc.isSplitKV;
                    splitParams.gCombineLse = gLseFD[pvDesc.gmOffsetLseFD];
                    splitParams.gCombineo = gOFD[pvDesc.gmOffsetOFD];
                    splitParams.layoutgmLse = &layoutgmLse;
                    splitParams.layoutgmLo = &layoutgmLo;

                    epilogueRescaleO(gO[pvDesc.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate],
                                     gLse[pvDesc.gmOffsetLse], layoutO, layoutOTmp, layoutUpdate, layoutLse,
                                     actualBlockShapePV, pvReady, pvDesc.qSBlockSize, pvDesc.qNBlockSize,
                                     pvDesc.firstStack, pvDesc.lastStack, pvDesc.slot, pvDesc.taskStateSlot,
                                     static_cast<uint32_t>(oHeadStride), splitParams, 0, 0, 0, 0, 1, hasSink,
                                     pvDesc.applySink && pvDesc.lastStack, pvDesc.qNStartIdx, gSink);
                } else {
                    epilogueRescaleO(
                        gO[pvDesc.gmOffsetO], gOTmp[gmOffsetOTmp], gOUpdate[gmOffsetUpdate], gLse[pvDesc.gmOffsetLse],
                        layoutO, layoutOTmp, layoutUpdate, layoutLse, actualBlockShapePV, pvReady, pvDesc.qSBlockSize,
                        pvDesc.qNBlockSize, pvDesc.firstStack, pvDesc.lastStack, pvDesc.slot, pvDesc.taskStateSlot,
                        static_cast<uint32_t>(oHeadStride), typename EpilogueRescaleO::SplitKVParams(),
                        pvDesc.invalidSuffixStartRow, pvDesc.invalidPrefixEndRow, pvDesc.qSeqlen, pvDesc.qSBlockIdx,
                        pvDesc.curQNBlockTile, hasSink, pvDesc.applySink && pvDesc.lastStack, pvDesc.qNStartIdx, gSink);
                }
#endif
            }
#endif
            stackSeqCount++;
            ++issuedStackCount;
            ++taskStackCount;
        }
        return !isEmptyTask;
    }

  private:
    uint64_t mm1OutSize;
    uint64_t smOnlineOutSize;
    uint64_t mm2OutSize;
    uint32_t batch;
    uint32_t qHeads;
    uint32_t kvHeads;
    uint32_t embed;
    uint32_t embedV;
    // MLA absorbed decode: QK runs over [latent(embedV) | rope(embed)].
    bool mlaAbsorbed = false;
    uint32_t embedQK = 0;
    uint32_t pagedBlockSize;
    uint64_t blockTableStride;
    uint32_t maxNumBlocksPerBatch;
    uint32_t firstBatchTaskNum;
    uint32_t totalTaskNum;
    uint32_t blockSize;
    uint32_t maskType;
    int64_t windowSizeLeft;
    int64_t windowSizeRight;
    float scaleValue;
    float softcapValue;
    uint32_t totalQTokens;
    uint32_t maxQSeqlen;
    // BNSD only: allocated per-head KV plane length (k.size(2)); 0 otherwise.
    uint32_t kvSeqlenAllocated;
    uint32_t flashDecodeFlag;
    static constexpr uint32_t kvNewSeqlen = 0;
    static constexpr uint32_t kvCacheSeqlen = 0;

    // Sequence-step strides (row pitch of the sequence dim).
    uint64_t strideQ;
    uint64_t strideO;
    uint64_t strideK;
    uint64_t strideV;
    // Per-head plane pitches (layout dependent).
    uint64_t qHeadStride;
    uint64_t oHeadStride;
    // MLA absorbed: packed pitch of the latent query.
    uint64_t strideQv;
    uint64_t qvHeadStride;
    // MLA absorbed: rope K cache page stride; latent K uses value stride.
    uint64_t keyPageStride;
    uint64_t kvHeadStrideK;
    uint64_t kvHeadStrideV;
    // Output row pitch: qHeads * embedV (contiguous BSND for every input layout).
    uint64_t oRowStride;
    uint32_t embedRound;
    uint32_t embedRoundV;
    uint32_t groupSize;
    bool fusedTask = false;

    Arch::ForwardResource910<ArchTag> resource;
    Arch::CrossCoreFlag qkReady{QK_READY_ID};
    Arch::CrossCoreFlag softmaxReady{SOFTMAX_READY_ID};
    Arch::CrossCoreFlag pvReady{PV_READY_ID};
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
    AscendC::GlobalTensor<ElementQ> r116GQRaw_;
    GM_ADDR r116WsBase_ = nullptr;
#endif
#if R118_CERT_ENABLE
    static constexpr uint32_t R118_PASS_NONE = 0U;
    static constexpr uint32_t R118_PASS_PRODUCE = 1U;
    static constexpr uint32_t R118_PASS_REDUCE = 2U;
    static constexpr uint32_t R118_PASS_FA_SAFE = 3U;
    static constexpr uint32_t R118_PASS_FA_UNSAFE = 4U;
    GM_ADDR certDevice_ = nullptr;
    uint32_t certPass_ = 0U;
    uint32_t certProducers_ = 0U;
#endif
    Gemm::Block::BlockPingPongState pingPongState;

    BlockMmadQK blockMmadQK;
    BlockMmadPV blockMmadPV;
    EpilogueOnlineSoftmax epilogueOnlineSoftmax;
    EpilogueRescaleO epilogueRescaleO;
};
} // namespace SplitFuse

namespace SplitFuse {
template <class ArchTag, class AType, class BType, class CType>
struct TileCopySageQK {
    using ElementA = typename AType::Element;
    using ElementB = typename BType::Element;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using CopyGmToL1A = Gemm::Tile::CopyGmToL1<ArchTag, AType>;
    using CopyGmToL1B = Gemm::Tile::CopyGmToL1<ArchTag, BType>;
    using CopyL1ToL0A = Gemm::Tile::CopyL1ToL0A<ArchTag, typename Gemm::helper::L1ATypeSelector<AType>::L1AType>;
    using CopyL1ToL0B = Gemm::Tile::CopyL1ToL0B<ArchTag, typename Gemm::helper::L1BTypeSelector<BType>::L1BType>;
    using CopyL0CToGm =
        Gemm::Tile::CopyL0CToGm<ArchTag, ElementAccumulator, CType, Gemm::Tile::ScaleGranularity::PER_TENSOR>;
};

template <typename InputDtypeQ = half, typename InputDtypeKv = half, typename IntermCalcPrec = float,
          bool PagedCacheFlag = false, FaiKenel::MaskType maskCategory = FaiKenel::MaskType::NO_MASK,
          FaiKenel::inputLayout inLayout = FaiKenel::inputLayout::TND,
          Epilogue::LseModeT lseMode = Epilogue::LseModeT::NONE, bool HAS_SOFTCAP = false,
          typename OutputDtype = InputDtypeQ, typename SoftmaxDtype = IntermCalcPrec,
          typename InputDtypeV = InputDtypeKv, typename InputDtypeP = InputDtypeQ>
__global__ __aicore__ void FAInfer(uint64_t fftsAddr, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR mask,
                                   GM_ADDR blockTables, GM_ADDR o, GM_ADDR lse, GM_ADDR actualQseqlen,
                                   GM_ADDR actualKvseqlen, GM_ADDR workspace, GM_ADDR tiling, GM_ADDR runtime,
                                   uint64_t blockTableStride, GM_ADDR seqUsedQ, GM_ADDR seqUsedKv,
                                   int64_t kvSeqlenAllocated, GM_ADDR sink, GM_ADDR qv = nullptr,
#if R72_MODE2_MIX_POST && R118_CERT_ENABLE
                                   GM_ADDR qScale = nullptr, GM_ADDR kScale = nullptr,
                                   GM_ADDR vScale = nullptr, GM_ADDR vMean = nullptr,
                                   GM_ADDR auxPostPtr0 = nullptr, GM_ADDR auxPostPtr1 = nullptr,
                                   GM_ADDR auxPostPtr2 = nullptr,
                                   GM_ADDR certDevice = nullptr, uint32_t certPass = 0U,
                                   uint32_t certProducers = 0U)
{
#elif R72_MODE2_MIX_POST
                                   GM_ADDR qScale = nullptr, GM_ADDR kScale = nullptr,
                                   GM_ADDR vScale = nullptr, GM_ADDR vMean = nullptr,
                                   GM_ADDR auxPostPtr0 = nullptr, GM_ADDR auxPostPtr1 = nullptr,
                                   GM_ADDR auxPostPtr2 = nullptr)
{
#elif R118_CERT_ENABLE
                                   GM_ADDR qScale = nullptr, GM_ADDR kScale = nullptr,
                                   GM_ADDR vScale = nullptr, GM_ADDR vMean = nullptr,
                                   GM_ADDR certDevice = nullptr, uint32_t certPass = 0U,
                                   uint32_t certProducers = 0U)
{
#else
                                   GM_ADDR qScale = nullptr, GM_ADDR kScale = nullptr,
                                   GM_ADDR vScale = nullptr, GM_ADDR vMean = nullptr)
{
#endif
    AscendC::SetSyncBaseAddr(fftsAddr);

    using ArchTag = Arch::AtlasA2;
    static_assert(ArchTag::UB_SIZE >= 184320U && ArchTag::L1_SIZE >= 458752U,
                  "T016 work buffers exceed arch budget");
    static_assert(ArchTag::L0A_SIZE / 2 >= 32768U && ArchTag::L0B_SIZE / 2 >= 32768U &&
                  ArchTag::L0C_SIZE / 2 >= 65536U, "T016 ping-pong stages exceed arch budget");
    using ElementQ = InputDtypeQ;
    using LayoutQ = layout::RowMajor;
    using ElementK = InputDtypeKv;
    using LayoutK = layout::ColumnMajor;
    using ElementV = InputDtypeV;
    using LayoutV = layout::RowMajor;
    using ElementS = SoftmaxDtype;
    using LayoutS = layout::RowMajor;
    using ElementP = InputDtypeP;
    using LayoutP = layout::RowMajor;
    using ElementO = OutputDtype;
    using LayoutO = layout::RowMajor;
    using ElementLse = float;
    using LayoutLse = layout::RowMajor;
    using ElementMask = uint8_t;
    using LayoutMask = layout::RowMajor;
    using ElementOTmp = IntermCalcPrec;
    using LayoutOTmp = layout::RowMajor;
    using ElementUpdate = float;
    using LayoutUpdate = layout::RowMajor;

    using L1TileShapeQK = std::conditional_t<
        (std::is_same_v<ElementQ, int8_t> && T016_SAGE_INT8 >= 2 && T019_QK_N256 != 0),
        GemmShape<Q_TILE_CEIL, 256, 128>, GemmShape<Q_TILE_CEIL, 128, 128>>;
    using L0TileShapeQK = std::conditional_t<
        (std::is_same_v<ElementQ, int8_t> && T016_SAGE_INT8 >= 2 && T019_QK_N256 != 0),
        GemmShape<64, 256, 128>, GemmShape<128, 128, 128>>;
    // Only BNSD can push the fused Q head pitch (maxQSeqlen * embed) past the
    // uint16_t Nd2NzParams::srcDValue limit; BSND / TND carry head_size there
    // (<= 256), so their QK block keeps the plain single-copy load.
    using DispatchPolicyQK = Gemm::MmadAtlasA2FAIQKT<PagedCacheFlag, false, inLayout == FaiKenel::inputLayout::BNSD>;
    using QType = Gemm::GemmType<ElementQ, LayoutQ>;
    using KType = Gemm::GemmType<ElementK, LayoutK>;
    using SType = Gemm::GemmType<ElementS, LayoutS>;
    using TileCopyQK = std::conditional_t<
        std::is_same_v<ElementQ, int8_t>, TileCopySageQK<ArchTag, QType, KType, SType>,
        Gemm::Tile::TileCopy<ArchTag, QType, KType, SType, void>>;
    using BlockMmadQK = Gemm::Block::BlockMmad<DispatchPolicyQK, L1TileShapeQK, L0TileShapeQK, QType, KType, SType,
                                               void, TileCopyQK>;

    using OnlineSoftmaxCalcDtype =
        std::conditional_t<std::is_same_v<SoftmaxDtype, bfloat16_t>, float, SoftmaxDtype>;
    using DispatchPolicyOnlineSoftmax =
        Epilogue::EpilogueAtlasA2OnlineSoftmaxT<lseMode, OnlineSoftmaxCalcDtype, HAS_SOFTCAP>;
    using PType = Gemm::GemmType<ElementP, LayoutP>;
    using maskType = Gemm::GemmType<ElementMask, LayoutMask>;
    using EpilogueOnlineSoftmax = Epilogue::Block::BlockEpilogue<DispatchPolicyOnlineSoftmax, PType, SType, maskType>;

    using L1TileShapePV = GemmShape<128, 128, 256>;
    using L0TileShapePV = std::conditional_t<
        std::is_same_v<ElementP, int8_t> && (T019_CUBE_ROWSUM == 0), GemmShape<128, 128, 256>, GemmShape<128, 128, 128>>;
    using DispatchPolicyPV = Gemm::MmadAtlasA2FAIPVT<PagedCacheFlag, false>;
    using VType = Gemm::GemmType<ElementV, LayoutV>;
    using OTmpType = Gemm::GemmType<ElementOTmp, LayoutOTmp>;
    using BlockMmadPV = Gemm::Block::BlockMmad<DispatchPolicyPV, L1TileShapePV, L0TileShapePV, PType, VType, OTmpType>;

    using DispatchPolicyRescaleO = Epilogue::EpilogueAtlasA2RescaleOT<lseMode, float>;
    using OType = Gemm::GemmType<ElementO, LayoutO>;
    using OUpdateType = Gemm::GemmType<ElementUpdate, LayoutUpdate>;
    using LseType = Gemm::GemmType<ElementLse, LayoutLse>;
    using EpilogueRescaleO =
        Epilogue::Block::BlockEpilogue<DispatchPolicyRescaleO, OType, OTmpType, OUpdateType, LseType>;

    using SplitInfoType = splitNode[25];
    using CombineScale = Epilogue::Block::CombineScale<OType, LseType, SplitInfoType>;
    using FAInferKernelType = FAInferKernel<BlockMmadQK, BlockMmadPV, EpilogueOnlineSoftmax, EpilogueRescaleO,
                                            PagedCacheFlag, maskCategory, inLayout, CombineScale>;

    FAIKernelParams params{
        q,    k,         v,      mask,    blockTables,      actualQseqlen, actualKvseqlen, o,
#if R72_MODE2_MIX_POST && R118_CERT_ENABLE
        lse,  workspace, tiling, runtime, blockTableStride, seqUsedQ,      seqUsedKv,      kvSeqlenAllocated,
        sink, qv,        qScale, kScale,  vScale,           vMean,         auxPostPtr0,    auxPostPtr1,
        auxPostPtr2, certDevice, certPass, certProducers};
#elif R72_MODE2_MIX_POST
        lse,  workspace, tiling, runtime, blockTableStride, seqUsedQ,      seqUsedKv,      kvSeqlenAllocated,
        sink, qv,        qScale, kScale,  vScale,           vMean,         auxPostPtr0,    auxPostPtr1,
        auxPostPtr2};
#elif R118_CERT_ENABLE
        lse,  workspace, tiling, runtime, blockTableStride, seqUsedQ,      seqUsedKv,      kvSeqlenAllocated,
        sink, qv,        qScale, kScale,  vScale,           vMean,         certDevice,     certPass,
        certProducers};
#else
        lse,  workspace, tiling, runtime, blockTableStride, seqUsedQ,      seqUsedKv,      kvSeqlenAllocated,
        sink, qv,        qScale, kScale,  vScale,           vMean};
#endif
    FAInferKernelType flashAttnInfer;
    flashAttnInfer(params);
}
} // namespace SplitFuse
