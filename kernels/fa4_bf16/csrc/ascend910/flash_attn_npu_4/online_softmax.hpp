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

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ONLINE_SOFTMAX_NO_MASK_HPP_T
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_ONLINE_SOFTMAX_NO_MASK_HPP_T

#include "catlass/catlass.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/epilogue/dispatch_policy.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "fa_block.h"

#ifndef T026_DIAG_FIRST
#define T026_DIAG_FIRST 1
#endif
#ifndef T026_ALL_DM_ONE
#define T026_ALL_DM_ONE 1
#endif
#ifndef T026_HOIST_VEC
#define T026_HOIST_VEC 1
#endif
#ifndef T026_QK_TILED_STRIDE
#define T026_QK_TILED_STRIDE 0
#endif

#ifndef V33_AIV_TURBO
#define V33_AIV_TURBO 0
#endif
#ifndef V33_EARLY_S_RELEASE
#define V33_EARLY_S_RELEASE V33_AIV_TURBO
#endif
#ifndef V33_SM_PAIR_PIPE
#define V33_SM_PAIR_PIPE V33_AIV_TURBO
#endif
#ifndef V33_LOCKSTEP_ROWSUM
#define V33_LOCKSTEP_ROWSUM V33_AIV_TURBO
#endif
#ifndef V33_SUB8
#define V33_SUB8 0
#endif
#ifndef V34_BATCH16_1DMA
#define V34_BATCH16_1DMA 0
#endif
#if V30_DUAL_Q && V33_LOCKSTEP_ROWSUM && !V33_SM_PAIR_PIPE
#error "V33_LOCKSTEP_ROWSUM requires V33_SM_PAIR_PIPE"
#endif


#ifndef V49_GROUP_SCALAR_ADDS
#define V49_GROUP_SCALAR_ADDS 0
#endif

#if V49_GROUP_SCALAR_ADDS < 0 || V49_GROUP_SCALAR_ADDS > 5
#error "bad V49 mode"
#endif

#if V49_GROUP_SCALAR_ADDS && !(V34_BATCH16_1DMA && V30_DUAL_Q && V33_SM_PAIR_PIPE && V30_SP_PANEL == 128)
#error "V49 requires the v38 Dual-Q path"
#endif

#if V49_GROUP_SCALAR_ADDS == 5 && T019_XRAY_STAGE != 3
#error "unprotected benchmark only"
#endif

#ifndef R83_UB_BANK_STAGGER
#define R83_UB_BANK_STAGGER 0
#endif

#if R83_UB_BANK_STAGGER < 0 || R83_UB_BANK_STAGGER > 2
#error "R83_UB_BANK_STAGGER must be 0, 1, or 2"
#endif

#if R83_UB_BANK_STAGGER && !(V34_BATCH16_1DMA && V30_DUAL_Q && V30_SP_PANEL == 128 && V49_GROUP_SCALAR_ADDS == 3 && FA4_BF16_PRELAUNCH == 5 && !FA4_BF16_VEC_V2 && !T016_SAGE_INT8)
#error "R83_UB_BANK_STAGGER requires V34/V49 Mode-3 Dual-Q BF16 production layout"
#endif

#ifndef R70_V49_PIPE
#define R70_V49_PIPE 0
#endif
#ifndef R78_V49_PREFETCH2
#define R78_V49_PREFETCH2 0
#endif
#if (R70_V49_PIPE || R78_V49_PREFETCH2) && (V49_GROUP_SCALAR_ADDS != 3 || T019_XRAY_STAGE != 0)
#error R70_V49_PIPE_and_R78_V49_PREFETCH2_require_V49_mode_3_and_stage_0
#endif
#if R78_V49_PREFETCH2 && !R70_V49_PIPE
#error R78_V49_PREFETCH2_requires_R70_V49_PIPE
#endif
#ifndef R81_V49_MULS2
#define R81_V49_MULS2 0
#endif
#ifndef R81_V49_UNIF_MAX
#define R81_V49_UNIF_MAX 0
#endif
#ifndef R81_V49_WHOLE_MAX
#define R81_V49_WHOLE_MAX 0
#endif
#if (R81_V49_MULS2 || R81_V49_UNIF_MAX || R81_V49_WHOLE_MAX) && (V49_GROUP_SCALAR_ADDS != 3)
#error R81_V49_optimizations_require_V49_GROUP_SCALAR_ADDS_3
#endif
namespace Catlass::Epilogue::Block {

template <class OutputType_, class InputType_, class MaskType_, LseModeT LSE_MODE_, bool HAS_SOFTCAP_>
class BlockEpilogue<EpilogueAtlasA2OnlineSoftmaxT<LSE_MODE_, float, HAS_SOFTCAP_>, OutputType_, InputType_, MaskType_> {
  public:
    using DispatchPolicy = EpilogueAtlasA2OnlineSoftmaxT<LSE_MODE_, float, HAS_SOFTCAP_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element;
    using ElementInput = typename InputType_::Element;
    using ElementMask = typename MaskType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = typename InputType_::Layout;
    using LayoutMask = typename MaskType_::Layout;

    static constexpr LseModeT LSE_MODE = DispatchPolicy::LSE_MODE;

    static constexpr uint32_t BLOCK_SIZE_IN_BYTE = 32;
    static constexpr uint32_t REPEAT_SIZE_IN_BYTE = 256;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t HALF_VECTOR_SIZE = 128;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t UB_UINT8_VECTOR_SIZE = 1024;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 16384;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = 8192;

    static constexpr uint32_t DIRECT_REDUCED_OFFSET = 6 * UB_UINT8_VECTOR_SIZE / sizeof(float);
    static constexpr uint32_t ROW_OPS_SPEC_MASK_32 = 32;
    static constexpr uint32_t ROW_OPS_SPEC_MASK_4 = 4;
    static constexpr uint32_t MAX_ROW_NUM_SUB_CORE = 256;
    static constexpr uint32_t DM_SLOT_STRIDE = (FA4_BF16_PRELAUNCH > 2) ? 64U : MAX_ROW_NUM_SUB_CORE;
    static_assert(FA4_BF16_PRELAUNCH * DM_SLOT_STRIDE + 64U <= 2U * MAX_ROW_NUM_SUB_CORE + 64U,
                  "dmUbTensor ring exceeds 576-float budget");
    static constexpr int64_t UB_FLOAT_LINE_SIZE = 64;
    static constexpr uint32_t TASK_STATE_SLOTS = 3;
    static constexpr uint32_t TASK_GM_UB_TENSOR_OFFSET =
        11 * UB_UINT8_BLOCK_SIZE + 4 * UB_UINT8_VECTOR_SIZE + 2 * REPEAT_SIZE_IN_BYTE;
    static constexpr uint32_t TASK_GL_UB_TENSOR_OFFSET =
        TASK_GM_UB_TENSOR_OFFSET + TASK_STATE_SLOTS * MAX_ROW_NUM_SUB_CORE * sizeof(float);

    __aicore__ inline BlockEpilogue() {}

    __aicore__ inline ~BlockEpilogue() {}

    __aicore__ inline bool LastAllDmOne() const
    {
        return lastAllDmOne_;
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, float scaleValue_, float softcapValue_,
                                float rescaleThreshold_ = 4.0f)
    {
        // Allocate UB space
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 4 * UB_UINT8_BLOCK_SIZE;
#if R83_UB_BANK_STAGGER
        // R83: Swap GO0 [98304,131072) and S0/S1/LO [131328,164096) with +256B pad (BG 8..15!).
        static_assert(LSE_MODE_ == LseModeT::NONE && !HAS_SOFTCAP_,
                      "R83_UB_BANK_STAGGER requires LSE_MODE==NONE and !HAS_SOFTCAP");
        constexpr uint32_t RM0_UB_TENSOR_OFFSET = 8U * UB_UINT8_BLOCK_SIZE + 256U;       // 131328 (BG 8..15, Bank 24..31)
        constexpr uint32_t RM1_UB_TENSOR_OFFSET = RM0_UB_TENSOR_OFFSET + 16384U;        // 147712 (BG 8..15, Bank 8..15)
        constexpr uint32_t RS1_UB_TENSOR_OFFSET = RM1_UB_TENSOR_OFFSET + 8192U;
        constexpr uint32_t MASK_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t MASK32_UB_TENSOR_OFFSET = 4 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t MASK16_UB_TENSOR_OFFSET = 5 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t TV_UB_TENSOR_OFFSET = RM1_UB_TENSOR_OFFSET + 16384U;         // 164096 (BG 8..15, Bank 40..47)
        constexpr uint32_t LM_UB_TENSOR_OFFSET = TV_UB_TENSOR_OFFSET + 8192U;           // 172288
        constexpr uint32_t SOFTCAP_UB_TENSOR_OFFSET = RM0_UB_TENSOR_OFFSET;
#else
        constexpr uint32_t RM0_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t RM1_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t RS1_UB_TENSOR_OFFSET = 7 * UB_UINT8_BLOCK_SIZE + 8 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t MASK_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t MASK32_UB_TENSOR_OFFSET = 4 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t MASK16_UB_TENSOR_OFFSET = 5 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 8 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t SOFTCAP_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE;
#endif

        constexpr uint32_t HM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t LL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + REPEAT_SIZE_IN_BYTE;
#if R83_UB_BANK_STAGGER >= 2
        // Mode 2: compact v49Box_ [176640, 176896) (256B, g*8 stride) -> shift GM/GL/Brc/Gidx/P0 by -256B so P0 & Brc are BG 8..15!
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 176896U;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 177920U;
#elif defined(V30_DUAL_Q) && V30_DUAL_Q && defined(V34_BATCH16_1DMA) && V34_BATCH16_1DMA
        // V34_BATCH16_1DMA: place GM/GL in unused bf16Alpha [177152, 179200) to open contiguous 16 KiB P0 at [180224, 196608).
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 177152U;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 178176U;
#elif defined(V30_DUAL_Q) && V30_DUAL_Q
        // 4 x 64 FP32 task state slots for Dual-Q (pair 0/1 x u 0/1) in free [180224, 182272).
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE + 4 * REPEAT_SIZE_IN_BYTE;
#else
        constexpr uint32_t GM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 2 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 5 * REPEAT_SIZE_IN_BYTE;
#endif
        constexpr uint32_t DM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 8 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t BF16_ALPHA_UB_TENSOR_OFFSET = (FA4_BF16_PRELAUNCH > 2)
            ? (DM_UB_TENSOR_OFFSET + 8U * FLOAT_VECTOR_SIZE * sizeof(float))
            : (DM_UB_TENSOR_OFFSET + (2U * MAX_ROW_NUM_SUB_CORE + FLOAT_VECTOR_SIZE) * sizeof(float));

#if !R83_UB_BANK_STAGGER
        static_assert(RM0_UB_TENSOR_OFFSET == 98304U && RM1_UB_TENSOR_OFFSET == 114688U &&
                          RS1_UB_TENSOR_OFFSET == 122880U && RS1_UB_TENSOR_OFFSET + 8192U == 8U * UB_UINT8_BLOCK_SIZE,
                      "FA4_BF16_VEC_V2 rm0/rm1/rs1 scratch must stay inside [96KB, 128KB)");
#endif
        static_assert(BF16_ALPHA_UB_TENSOR_OFFSET +
                              ((FA4_BF16_PRELAUNCH > 2) ? 8U : 3U) * FLOAT_VECTOR_SIZE * sizeof(float) <=
                          MASK_UB_TENSOR_OFFSET,
                      "FA4_BF16_VEC_V2 alpha ring overlaps DM or rs0/mask");
        static_assert(MASK_UB_TENSOR_OFFSET + 16384U <= ArchTag::UB_SIZE,
                      "FA4_BF16_VEC_V2 rs0 exceeds ArchTag::UB_SIZE");

#if V34_BATCH16_1DMA && V30_DUAL_Q && V30_SP_PANEL == 128
        static_assert(sizeof(float) == 4 && sizeof(bfloat16_t) == 2 && MAX_UB_S_ELEM_NUM == 8192U);
#if R83_UB_BANK_STAGGER
        constexpr uint32_t R83_V49TRUE_OFF = 172544U;
        constexpr uint32_t R83_TURBOBRC_OFF  = (R83_UB_BANK_STAGGER >= 2) ? 178944U : 179200U;
        constexpr uint32_t R83_TURBOGIDX_OFF = (R83_UB_BANK_STAGGER >= 2) ? 179456U : 179712U;
        constexpr uint32_t R83_TURBOP0_OFF   = (R83_UB_BANK_STAGGER >= 2) ? 179968U : 180224U;
        constexpr uint32_t R83_V49BOX_BYTES  = (R83_UB_BANK_STAGGER >= 2) ? 256U : 512U;
        static_assert(LS_UB_TENSOR_OFFSET == 0U && LP_UB_TENSOR_OFFSET == 65536U &&
                      RM0_UB_TENSOR_OFFSET == 131328U && RM1_UB_TENSOR_OFFSET == 147712U);
        static_assert((RM0_UB_TENSOR_OFFSET % 512U) == 256U && (RM1_UB_TENSOR_OFFSET % 512U) == 256U &&
                      (TV_UB_TENSOR_OFFSET % 512U) == 256U);
        static_assert(TV_UB_TENSOR_OFFSET == 164096U && LM_UB_TENSOR_OFFSET == 172288U &&
                      R83_V49TRUE_OFF == LM_UB_TENSOR_OFFSET + 256U &&
                      R83_V49TRUE_OFF + 512U == HM_UB_TENSOR_OFFSET &&
                      HM_UB_TENSOR_OFFSET == 173056U && LL_UB_TENSOR_OFFSET == 173312U);
        static_assert(DM_UB_TENSOR_OFFSET == 175104U && DM_SLOT_STRIDE == 64U &&
                      DM_UB_TENSOR_OFFSET + 6U * 256U == 176640U &&
                      176640U + R83_V49BOX_BYTES == GM_UB_TENSOR_OFFSET &&
                      GM_UB_TENSOR_OFFSET + 1024U == GL_UB_TENSOR_OFFSET &&
                      GL_UB_TENSOR_OFFSET + 1024U == R83_TURBOBRC_OFF &&
                      R83_TURBOBRC_OFF + 512U == R83_TURBOGIDX_OFF &&
                      R83_TURBOGIDX_OFF + 512U == R83_TURBOP0_OFF &&
                      R83_TURBOP0_OFF + 16384U <= ArchTag::UB_SIZE);
        static_assert((R83_UB_BANK_STAGGER < 2) ||
                      ((R83_TURBOBRC_OFF % 512U) == 256U && (R83_TURBOP0_OFF % 512U) == 256U));
        turboMx2_  = resource.ubBuf.template GetBufferByByte<float>(173568U);
        turboMx3_  = resource.ubBuf.template GetBufferByByte<float>(174592U);
        turboBrc_  = resource.ubBuf.template GetBufferByByte<float>(R83_TURBOBRC_OFF);
        turboGidx_ = resource.ubBuf.template GetBufferByByte<uint32_t>(R83_TURBOGIDX_OFF);
        turboP0_   = resource.ubBuf.template GetBufferByByte<bfloat16_t>(R83_TURBOP0_OFF);

#if V49_GROUP_SCALAR_ADDS
        static_assert(FA4_BF16_PRELAUNCH == 5 && DM_SLOT_STRIDE == 64U);
        v49True_ = resource.ubBuf.template GetBufferByByte<float>(R83_V49TRUE_OFF);
        v49Box_ = resource.ubBuf.template GetBufferByByte<float>(176640U);
#endif
#else
        static_assert(LS_UB_TENSOR_OFFSET == 0U && LP_UB_TENSOR_OFFSET == 65536U &&
                      RM0_UB_TENSOR_OFFSET == 98304U && RM1_UB_TENSOR_OFFSET == 114688U);
        static_assert(TV_UB_TENSOR_OFFSET == 163840U && LM_UB_TENSOR_OFFSET == 172032U &&
                      HM_UB_TENSOR_OFFSET == 173056U && LL_UB_TENSOR_OFFSET == 173312U);
        static_assert(DM_UB_TENSOR_OFFSET == 175104U && DM_SLOT_STRIDE == 64U &&
                      (FA4_BF16_PRELAUNCH + 1U) * 256U <= 2048U);
        static_assert(GM_UB_TENSOR_OFFSET == 177152U && GL_UB_TENSOR_OFFSET == 178176U &&
                      180224U + 16384U <= ArchTag::UB_SIZE);
        turboMx2_  = resource.ubBuf.template GetBufferByByte<float>(173568U);
        turboMx3_  = resource.ubBuf.template GetBufferByByte<float>(174592U);
        turboBrc_  = resource.ubBuf.template GetBufferByByte<float>(179200U);
        turboGidx_ = resource.ubBuf.template GetBufferByByte<uint32_t>(179712U);
        turboP0_   = resource.ubBuf.template GetBufferByByte<bfloat16_t>(180224U);

#if V49_GROUP_SCALAR_ADDS
        static_assert(FA4_BF16_PRELAUNCH == 5 && DM_SLOT_STRIDE == 64U);
        static_assert(LM_UB_TENSOR_OFFSET + 256U == 172288U &&
                      172288U + 512U <= HM_UB_TENSOR_OFFSET);
        static_assert(DM_UB_TENSOR_OFFSET + 6U * 256U == 176640U &&
                      176640U + 512U == GM_UB_TENSOR_OFFSET);

        v49True_ = resource.ubBuf.template GetBufferByByte<float>(172288U);
        v49Box_ = resource.ubBuf.template GetBufferByByte<float>(176640U);
#endif
#endif

#ifdef __DAV_C220_VEC__
        for (uint32_t h = 0U; h < 2U; ++h) {
            for (uint32_t j = 0U; j < 64U; ++j) {
                const uint32_t r = j >> 3U;
                const uint32_t p = (j & 7U) >> 1U;
                const uint32_t k = j & 1U;
                turboGidx_.SetValue(h * 64U + j, (h * 64U + p * 16U + r * 2U + k) * 4U);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
#endif
#elif V33_SM_PAIR_PIPE && V30_DUAL_Q && V30_SP_PANEL == 128
        constexpr uint32_t sum1 = GL_UB_TENSOR_OFFSET + 4U * 64U * sizeof(float);
        constexpr uint32_t sum2 = sum1 + 1024U * sizeof(float);
        constexpr uint32_t sum3 = sum2 + 128U * sizeof(float);
        constexpr uint32_t end = sum3 + 64U * sizeof(float);
        static_assert(sizeof(float) == 4 && sizeof(bfloat16_t) == 2 && MAX_UB_S_ELEM_NUM == 8192U);
        static_assert(LS_UB_TENSOR_OFFSET == 0U && LP_UB_TENSOR_OFFSET == 65536U &&
                      RM0_UB_TENSOR_OFFSET == 98304U && RM1_UB_TENSOR_OFFSET == 114688U);
        static_assert(TV_UB_TENSOR_OFFSET == 163840U && LM_UB_TENSOR_OFFSET == 172032U &&
                      HM_UB_TENSOR_OFFSET == 173056U && LL_UB_TENSOR_OFFSET == 173312U);
        static_assert(DM_UB_TENSOR_OFFSET == 175104U && DM_SLOT_STRIDE == 64U &&
                      (FA4_BF16_PRELAUNCH + 1U) * 256U <= 2048U &&
                      BF16_ALPHA_UB_TENSOR_OFFSET == 177152U);
        static_assert(GM_UB_TENSOR_OFFSET == 180224U && GL_UB_TENSOR_OFFSET == 181248U &&
                      sum1 == 182272U && sum2 == 186368U && sum3 == 186880U &&
                      end == 187136U && end <= ArchTag::UB_SIZE);
        turboSum_ = resource.ubBuf.template GetBufferByByte<float>(sum1);
#endif
        scaleValue = scaleValue_;
        softcapValue = softcapValue_;
        rescaleThreshold = rescaleThreshold_;
        lsUbTensor = resource.ubBuf.template GetBufferByByte<float>(LS_UB_TENSOR_OFFSET);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(LP_UB_TENSOR_OFFSET);
        rm0UbTensor = resource.ubBuf.template GetBufferByByte<float>(RM0_UB_TENSOR_OFFSET);
        rm1UbTensor = resource.ubBuf.template GetBufferByByte<float>(RM1_UB_TENSOR_OFFSET);
        rs1UbTensor = resource.ubBuf.template GetBufferByByte<float>(RS1_UB_TENSOR_OFFSET);
        rs0UbTensor = resource.ubBuf.template GetBufferByByte<float>(MASK_UB_TENSOR_OFFSET);
        bf16AlphaUbTensor = resource.ubBuf.template GetBufferByByte<float>(BF16_ALPHA_UB_TENSOR_OFFSET);
        maskUbTensor = resource.ubBuf.template GetBufferByByte<ElementMask>(MASK_UB_TENSOR_OFFSET);
        maskUbTensor16 = resource.ubBuf.template GetBufferByByte<half>(MASK16_UB_TENSOR_OFFSET);
        maskUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(MASK32_UB_TENSOR_OFFSET);
        softcapUbTensor = resource.ubBuf.template GetBufferByByte<float>(SOFTCAP_UB_TENSOR_OFFSET);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE && defined(R117_ILV_FA16) && (R117_ILV_FA16 == 1)
        static_assert(178176U <= ArchTag::UB_SIZE, "FA16 Mode 1 UB overflow");
        static_assert((53504U % 512U) == 256U && (80128U % 512U) == 256U &&
                      (106752U % 512U) == 256U && (133376U % 512U) == 256U);
        fa16Ls0_ = resource.ubBuf.template GetBufferByByte<float>(0U);
        fa16P0_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(53504U);
        fa16P1_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(80128U);
        fa16S0_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(106752U);
        fa16S1_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(133376U);
        fa16Sh_  = resource.ubBuf.template GetBufferByByte<float>(164096U);
        fa16Mx_  = resource.ubBuf.template GetBufferByByte<float>(173568U);
        fa16Gl_  = resource.ubBuf.template GetBufferByByte<float>(177920U);
#elif defined(R117_INTERLEAVE) && R117_INTERLEAVE && defined(R117_ILV_FA16) && (R117_ILV_FA16 == 2)
        static_assert(194560U <= ArchTag::UB_SIZE, "FA16 Mode 2 UB overflow");
        static_assert((53248U % 512U) == 0U && (106752U % 512U) == 256U &&
                      (133376U % 512U) == 256U && (160000U % 512U) == 256U &&
                      (186624U % 512U) == 256U && (193536U % 512U) == 0U &&
                      (194304U % 512U) == 256U);
        fa16Ls0_ = resource.ubBuf.template GetBufferByByte<float>(0U);
        fa16Ls1_ = resource.ubBuf.template GetBufferByByte<float>(53248U);
        fa16P0_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(106752U);
        fa16P1_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(133376U);
        fa16S0_  = resource.ubBuf.template GetBufferByByte<bfloat16_t>(160000U);
        fa16Sh_  = resource.ubBuf.template GetBufferByByte<float>(186624U);
        fa16Mx_  = resource.ubBuf.template GetBufferByByte<float>(193536U);
        fa16Gl_  = resource.ubBuf.template GetBufferByByte<float>(194304U);
#endif
    }

    __aicore__ inline void SetVecMask(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t one = 1;
        uint64_t temp = len % FLOAT_VECTOR_SIZE;
        for (int64_t i = 0; i < temp; i++) {
            mask |= one << i;
        }

        if (len == VECTOR_SIZE || len == 0) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

    __aicore__ inline void SetBlockReduceMask(int32_t len)
    {
        if (len > 8 || len < 1) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            return;
        }
        uint64_t subMask = ((uint64_t)1 << len) - 1;
        uint64_t maskValue = (subMask << 48) + (subMask << 32) + (subMask << 16) + subMask + (subMask << 56) +
                             (subMask << 40) + (subMask << 24) + (subMask << 8);
        AscendC::SetVectorMask<int8_t>(maskValue, maskValue);
    }

    __aicore__ inline void Rowsum512(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                     const AscendC::LocalTensor<float>& scratch, uint32_t numRowsRound,
                                     uint32_t numElemsAligned)
    {
        const auto reduced = scratch[UB_UINT8_VECTOR_SIZE];
        AscendC::BlockReduceSum<float, false>(scratch, srcUb, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE, 0, 1,
                                              1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(
            reduced, scratch, numRowsRound * numElemsAligned / FLOAT_BLOCK_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(
            outUb, reduced, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void NarrowSum(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                    const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound,
                                    uint32_t numElems, uint32_t numElemsAligned)
    {
        const uint32_t partialRowBlocks = CeilDiv(numElems, FLOAT_VECTOR_SIZE);
        const auto reduced = partial[DIRECT_REDUCED_OFFSET];
        for (uint32_t v = 0; v < numElems; v += FLOAT_VECTOR_SIZE) {
            const uint32_t valid = AscendC::Std::min(numElems - v, FLOAT_VECTOR_SIZE);
            const uint64_t mask = valid == FLOAT_VECTOR_SIZE ? UINT64_MAX : ((1ULL << valid) - 1ULL);
            AscendC::SetVectorMask<int8_t>(0, mask);
            AscendC::BlockReduceSum<float, false>(partial[v / FLOAT_BLOCK_SIZE], srcUb[v], numRowsRound, 0,
                                                  partialRowBlocks, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Exclude unwritten tail slots instead of initializing shared scratch.
        const uint32_t validSlots = (partialRowBlocks - 1) * FLOAT_BLOCK_SIZE +
                                    CeilDiv(numElems - (partialRowBlocks - 1) * FLOAT_VECTOR_SIZE, FLOAT_BLOCK_SIZE);
        SetVecMask(validSlots);
        AscendC::BlockReduceSum<float, false>(reduced, partial, numRowsRound, 0, 1, 1, partialRowBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        SetBlockReduceMask(partialRowBlocks);
        AscendC::BlockReduceSum<float, false>(outUb, reduced, numRowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    }

    __aicore__ inline void Rowsum(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                  const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound, uint32_t numElems,
                                  uint32_t numElemsAligned)
    {
#if T016_REDUCE_OPT
        if (numElems == 512U && numElemsAligned == 512U) {
            Rowsum512(srcUb, outUb, partial, numRowsRound, numElemsAligned);
            return;
        }
#endif
        if (numElems == 1024U && numElemsAligned == 1024U) {
#if defined(V30_AIV_FOLD) && V30_AIV_FOLD >= 1 && defined(V30_SINGLE_LS) && V30_SINGLE_LS && !(defined(V30_DUAL_Q) && V30_DUAL_Q)
            if (numRowsRound == 8U) {
                auto fold = lsUbTensor[MAX_UB_S_ELEM_NUM];
                const auto bp = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
                #pragma unroll
                for (uint32_t r = 0U; r < 8U; ++r) {
                    AscendC::Add<float, false>(fold[r * 512U], srcUb[r * 1024U], srcUb[r * 1024U + 512U], uint64_t{0}, 8U, bp);
                }
                AscendC::PipeBarrier<PIPE_V>();
#if V30_AIV_FOLD >= 2
                #pragma unroll
                for (uint32_t r = 0U; r < 8U; ++r) {
                    AscendC::Add<float, false>(fold[4096U + r * 256U], fold[r * 512U], fold[r * 512U + 256U], uint64_t{0}, 4U, bp);
                }
                AscendC::PipeBarrier<PIPE_V>();
                auto stage2 = partial[512];
                AscendC::BlockReduceSum<float, false>(partial, fold[4096U], 32, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(stage2, partial, 4, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(partial, stage2, stage2[2], uint64_t{0}, 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                // Actually 8 rows x 4 floats = 32 floats in stage2: fold 4->1 via WholeReduceSum or BlockReduceSum mask=4!
                SetBlockReduceMask(4);
                AscendC::BlockReduceSum<float, false>(outUb, stage2, 1, 0, 1, 1, 4);
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                AscendC::PipeBarrier<PIPE_V>();
                return;
#else
                Rowsum512(fold, outUb, partial, 8U, 512U);
                return;
#endif
            }
#endif
            // 8 aligned rows, 8192 FP32 scores. All scratch offsets are in floats.
            auto stage2 = partial[1024];
            auto stage3 = partial[1152];
            AscendC::BlockReduceSum<float, false>(partial, srcUb, numRowsRound * 16U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(stage2, partial, numRowsRound * 2U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#if T016_REDUCE_OPT
            // 8 rows x 16 partials. Each of the eight 32-byte lanes folds
            // two adjacent blocks of ONE row, then reduces its eight values.
            AscendC::Add<float, false>(stage3, stage2, stage2[8], (uint64_t)0, 1,
                                            AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, stage3, 1, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#else
            SetVecMask(16);
            AscendC::BlockReduceSum<float, false>(stage3, stage2, numRowsRound, 0, 1, 1, 2);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask(2);
            AscendC::BlockReduceSum<float, false>(outUb, stage3, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
#endif
            return;
        }
        if (numElems > 512U) {
            auto right = partial[1408];
            NarrowSum(srcUb, outUb, partial, numRowsRound, 512, numElemsAligned);
            NarrowSum(srcUb[512], right, partial, numRowsRound, numElems - 512, numElemsAligned);
            SetVecMask(numRowsRound);
            AscendC::Add<float, false>(outUb, outUb, right, (uint64_t)0, 1,
                                             AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            return;
        }
        NarrowSum(srcUb, outUb, partial, numRowsRound, numElems, numElemsAligned);
    }

    __aicore__ inline void Rowmax512(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                     const AscendC::LocalTensor<float>& scratch, uint32_t numRowsRound,
                                     uint32_t numElemsAligned)
    {
        const auto reduced = scratch[UB_UINT8_VECTOR_SIZE];
        AscendC::BlockReduceMax<float, false>(scratch, srcUb, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE, 0, 1,
                                              1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float, false>(
            reduced, scratch, numRowsRound * numElemsAligned / FLOAT_BLOCK_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<float, false>(
            outUb, reduced, numRowsRound * numElemsAligned / FLOAT_VECTOR_SIZE / FLOAT_VECTOR_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void NarrowMax(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                    const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound,
                                    uint32_t numElems, uint32_t numElemsAligned)
    {
        const uint32_t partialRowBlocks = CeilDiv(numElems, FLOAT_VECTOR_SIZE);
        const auto reduced = partial[DIRECT_REDUCED_OFFSET];
        for (uint32_t v = 0; v < numElems; v += FLOAT_VECTOR_SIZE) {
            const uint32_t valid = AscendC::Std::min(numElems - v, FLOAT_VECTOR_SIZE);
            const uint64_t mask = valid == FLOAT_VECTOR_SIZE ? UINT64_MAX : ((1ULL << valid) - 1ULL);
            AscendC::SetVectorMask<int8_t>(0, mask);
            AscendC::BlockReduceMax<float, false>(partial[v / FLOAT_BLOCK_SIZE], srcUb[v], numRowsRound, 0,
                                                  partialRowBlocks, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Exclude unwritten tail slots instead of initializing shared scratch.
        const uint32_t validSlots = (partialRowBlocks - 1) * FLOAT_BLOCK_SIZE +
                                    CeilDiv(numElems - (partialRowBlocks - 1) * FLOAT_VECTOR_SIZE, FLOAT_BLOCK_SIZE);
        SetVecMask(validSlots);
        AscendC::BlockReduceMax<float, false>(reduced, partial, numRowsRound, 0, 1, 1, partialRowBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        SetBlockReduceMask(partialRowBlocks);
        AscendC::BlockReduceMax<float, false>(outUb, reduced, numRowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    }

    __aicore__ inline void Rowmax(const AscendC::LocalTensor<float>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                  const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound, uint32_t numElems,
                                  uint32_t numElemsAligned)
    {
#if T016_REDUCE_OPT
        if (numElems == 512U && numElemsAligned == 512U) {
            Rowmax512(srcUb, outUb, partial, numRowsRound, numElemsAligned);
            return;
        }
#endif
        if (numElems == 1024U && numElemsAligned == 1024U) {
#if defined(V30_AIV_FOLD) && V30_AIV_FOLD >= 1 && defined(V30_SINGLE_LS) && V30_SINGLE_LS && !(defined(V30_DUAL_Q) && V30_DUAL_Q)
            if (numRowsRound == 8U) {
                auto fold = lsUbTensor[MAX_UB_S_ELEM_NUM];
                const auto bp = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
                #pragma unroll
                for (uint32_t r = 0U; r < 8U; ++r) {
                    AscendC::Max<float, false>(fold[r * 512U], srcUb[r * 1024U], srcUb[r * 1024U + 512U], uint64_t{0}, 8U, bp);
                }
                AscendC::PipeBarrier<PIPE_V>();
                Rowmax512(fold, outUb, partial, 8U, 512U);
                return;
            }
#endif
            // 8 aligned rows, 8192 FP32 scores. All scratch offsets are in floats.
            auto stage2 = partial[1024];
            auto stage3 = partial[1152];
            AscendC::BlockReduceMax<float, false>(partial, srcUb, numRowsRound * 16U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(stage2, partial, numRowsRound * 2U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#if T016_REDUCE_OPT
            // 8 rows x 16 partials. Each of the eight 32-byte lanes folds
            // two adjacent blocks of ONE row, then reduces its eight values.
            AscendC::Max<float, false>(stage3, stage2, stage2[8], (uint64_t)0, 1,
                                            AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(outUb, stage3, 1, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#else
            SetVecMask(16);
            AscendC::BlockReduceMax<float, false>(stage3, stage2, numRowsRound, 0, 1, 1, 2);
            AscendC::PipeBarrier<PIPE_V>();
            SetBlockReduceMask(2);
            AscendC::BlockReduceMax<float, false>(outUb, stage3, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
#endif
            return;
        }
        if (numElems > 512U) {
            auto right = partial[1408];
            NarrowMax(srcUb, outUb, partial, numRowsRound, 512, numElemsAligned);
            NarrowMax(srcUb[512], right, partial, numRowsRound, numElems - 512, numElemsAligned);
            SetVecMask(numRowsRound);
            AscendC::Max<float, false>(outUb, outUb, right, (uint64_t)0, 1,
                                             AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            return;
        }
        NarrowMax(srcUb, outUb, partial, numRowsRound, numElems, numElemsAligned);
    }

    __aicore__ inline void OperatePreMaskUb(uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        UpCastMask<half, ElementMask>(maskUbTensor16, maskUbTensor, rowNumCurLoop, columnNumRound);
        UpCastMask<float, half>(maskUbTensor32, maskUbTensor16, rowNumCurLoop, columnNumRound);
        uint32_t repeatTimes = CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE);
        AscendC::UnaryRepeatParams repeatParams(1, 1, 8, 8);
        AscendC::Adds<float, false>(maskUbTensor32, maskUbTensor32, -1.0f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs<float, false>(maskUbTensor32, maskUbTensor32, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void OperateNextMaskUb(uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        UpCastMask<half, ElementMask>(maskUbTensor16, maskUbTensor, rowNumCurLoop, columnNumRound);
        UpCastMask<float, half>(maskUbTensor32, maskUbTensor16, rowNumCurLoop, columnNumRound);
    }

    __aicore__ inline void CopySGmToUb(AscendC::GlobalTensor<ElementInput> gInput, uint32_t sUbOffset,
                                       uint32_t rowNumCurLoop, uint32_t columnNumRound, uint32_t columnNumPad)
    {
        if constexpr (std::is_same_v<ElementInput, bfloat16_t>) {
            static_assert(MAX_UB_S_ELEM_NUM == 8192U && BLOCK_SIZE == 16U,
                          "FA4_BF16_S_BF16 expects 32KB float slot (8192 elems) and 16-elem BF16 block");
#if !(defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            if constexpr (!HAS_SOFTCAP_ && LSE_MODE_ == LseModeT::NONE) {
                auto sBf16 = rm0UbTensor.template ReinterpretCast<bfloat16_t>()[sUbOffset];
                AscendC::DataCopy(sBf16, gInput,
                                  AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / BLOCK_SIZE,
                                                          (columnNumPad - columnNumRound) / BLOCK_SIZE, 0));
                return;
            }
#endif
            auto sBf16 = lsUbTensor[sUbOffset].template ReinterpretCast<bfloat16_t>()[MAX_UB_S_ELEM_NUM];
            AscendC::DataCopy(sBf16, gInput,
                              AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / BLOCK_SIZE,
                                                      (columnNumPad - columnNumRound) / BLOCK_SIZE, 0));
        } else {
            AscendC::DataCopy(lsUbTensor[sUbOffset], gInput,
                              AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / FLOAT_BLOCK_SIZE,
                                                      (columnNumPad - columnNumRound) / FLOAT_BLOCK_SIZE, 0));
        }
    }

#if defined(V30_SP_PANEL) && (V30_SP_PANEL == 256 || V30_SP_PANEL == 128)
    __aicore__ inline void CopySGmToUbPanel(AscendC::GlobalTensor<ElementInput> gInputBase, uint32_t rowOffsetIoGm,
                                            uint32_t sUbOffset, uint32_t rowNumCurLoop)
    {
        if constexpr (std::is_same_v<ElementInput, bfloat16_t> && !HAS_SOFTCAP_ && LSE_MODE_ == LseModeT::NONE &&
                      FA4_BF16_VEC_V2 == 0) {
            auto sBf16 = rm0UbTensor.template ReinterpretCast<bfloat16_t>()[sUbOffset];
#if V30_SP_PANEL == 256
            #pragma unroll
            for (uint32_t p = 0U; p < 4U; ++p) {
                AscendC::DataCopy(sBf16[p * 256U], gInputBase[p * 32768U + rowOffsetIoGm * 256U],
                                  AscendC::DataCopyParams(rowNumCurLoop, 16U, 0U, 48U));
            }
#else
            #pragma unroll
            for (uint32_t p = 0U; p < 8U; ++p) {
                AscendC::DataCopy(sBf16[p * 128U], gInputBase[p * 16384U + rowOffsetIoGm * 128U],
                                  AscendC::DataCopyParams(rowNumCurLoop, 8U, 0U, 56U));
            }
#endif
        }
    }
#endif

    __aicore__ inline void CopyMaskGmToUb(AscendC::GlobalTensor<ElementMask> gMask, uint32_t columnNum,
                                          uint32_t columnNumRound, uint32_t maskStride, uint32_t tokenNumPerHead,
                                          uint32_t proTokenIdx, uint32_t proTokenNum, uint32_t integralHeadNum,
                                          uint32_t epiTokenNum, bool /*isNextMask*/)
    {
        uint32_t maskRowLen = RoundUp(columnNum, (uint32_t)8) * sizeof(ElementMask);
        uint32_t innerUbRowOffset = 0;
        if (proTokenNum != 0) {
            AscendC::DataCopyPad(maskUbTensor[innerUbRowOffset], gMask[proTokenIdx * maskStride],
                                 AscendC::DataCopyExtParams(proTokenNum, columnNum * sizeof(ElementMask),
                                                            (maskStride - columnNum) * sizeof(ElementMask), 0, 0),
                                 AscendC::DataCopyPadExtParams<ElementMask>(false, 0, 0, 0));
            innerUbRowOffset += proTokenNum * columnNumRound;
        }
        for (uint32_t headIdx = 0; headIdx < integralHeadNum; headIdx++) {
            AscendC::DataCopyPad(maskUbTensor[innerUbRowOffset], gMask,
                                 AscendC::DataCopyExtParams(tokenNumPerHead, columnNum * sizeof(ElementMask),
                                                            (maskStride - columnNum) * sizeof(ElementMask), 0, 0),
                                 AscendC::DataCopyPadExtParams<ElementMask>(false, 0, 0, 0));
            innerUbRowOffset += tokenNumPerHead * columnNumRound;
        }
        if (epiTokenNum != 0) {
            AscendC::DataCopyPad(maskUbTensor[innerUbRowOffset], gMask,
                                 AscendC::DataCopyExtParams(epiTokenNum, columnNum * sizeof(ElementMask),
                                                            (maskStride - columnNum) * sizeof(ElementMask), 0, 0),
                                 AscendC::DataCopyPadExtParams<ElementMask>(false, 0, 0, 0));
        }
    }

    __aicore__ inline void ScaleS(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        constexpr bool singleLs = ((V30_SINGLE_LS != 0) || (V30_DUAL_Q != 0)) &&
                                  std::is_same_v<ElementInput, bfloat16_t> &&
                                  !HAS_SOFTCAP_ && (LSE_MODE_ == LseModeT::NONE) && (FA4_BF16_VEC_V2 == 0);
        const uint32_t lsOff = singleLs ? 0U : sUbOffset;
        if constexpr (std::is_same_v<ElementInput, bfloat16_t>) {
            static_assert(MAX_UB_S_ELEM_NUM == 8192U && 64U * FLOAT_VECTOR_SIZE == 4096U,
                          "FA4_BF16_S_BF16 UpCastS expects 8192-elem slot and 8KB tvUbTensor");
            auto sF32 = lsUbTensor[lsOff];
            const uint32_t reps = CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE);
#if !(defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            if constexpr (!HAS_SOFTCAP_ && LSE_MODE_ == LseModeT::NONE) {
                auto sBf16 = rm0UbTensor.template ReinterpretCast<bfloat16_t>()[sUbOffset];
                AscendC::Cast<float, bfloat16_t, false>(sF32, sBf16, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, static_cast<uint8_t>(reps),
                                                        AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::PipeBarrier<PIPE_V>();
            } else
#endif
            {
                auto sBf16 = sF32.template ReinterpretCast<bfloat16_t>()[MAX_UB_S_ELEM_NUM];
                if (reps <= 64U) {
                    // Strictly disjoint: dst [0, 16KB) vs src [16KB, 24KB).
                    AscendC::Cast<float, bfloat16_t, false>(sF32, sBf16, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, static_cast<uint8_t>(reps),
                                                            AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    // Stage upper half [24KB, 32KB) into disjoint 8KB tvUbTensor so every Cast is 100% non-overlapping.
                    const uint32_t tailReps = reps - 64U;
                    AscendC::DataCopy(tvUbTensor, sF32[6144U],
                                      AscendC::DataCopyParams(1, static_cast<uint16_t>(tailReps * 4U), 0, 0));
                    AscendC::Cast<float, bfloat16_t, false>(sF32, sBf16, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, static_cast<uint8_t>(64U),
                                                            AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast<float, bfloat16_t, false>(sF32[4096U], tvUbTensor.template ReinterpretCast<bfloat16_t>(),
                                                            AscendC::RoundMode::CAST_NONE, uint64_t{0},
                                                            static_cast<uint8_t>(tailReps),
                                                            AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }
#if T016_SKIP_SCALE
        if (scaleValue == 1.0f) {
            return;
        }
#endif
        AscendC::Muls<float, false>(lsUbTensor[lsOff], lsUbTensor[lsOff], scaleValue, uint64_t{0},
                                    CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE),
                                    AscendC::UnaryRepeatParams(1, 1, 8, 8));

        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplySoftcap(uint32_t sUbOffset, uint32_t rowNumCurLoop,
                                                          uint32_t columnNumRound)
    {
        uint32_t repeatTimes = CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE);
        AscendC::UnaryRepeatParams repeatParams(1, 1, 8, 8);
        AscendC::BinaryRepeatParams binaryParams(1, 1, 1, 8, 8, 8);
        auto sTile = lsUbTensor[sUbOffset];
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::Mins<float, false>(sTile, sTile, 17.6f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Exp<float, false>(sTile, sTile, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Adds<float, false>(softcapUbTensor, sTile, -1.0f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Adds<float, false>(sTile, sTile, 1.0f, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::Div<float, false>(sTile, softcapUbTensor, sTile, (uint64_t)0, repeatTimes, binaryParams);
        AscendC::Muls<float, false>(sTile, sTile, softcapValue, (uint64_t)0, repeatTimes, repeatParams);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
    }

    template <typename ElementMaskDst, typename ElementMaskSrc>
    __aicore__ inline void UpCastMask(const AscendC::LocalTensor<ElementMaskDst>& maskUbTensorDst,
                                      const AscendC::LocalTensor<ElementMaskSrc>& maskUbTensorSrc,
                                      uint32_t rowNumCurLoop, uint32_t columnNumRound)
    {
        AscendC::Cast<ElementMaskDst, ElementMaskSrc, false>(
            maskUbTensorDst, maskUbTensorSrc, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
            CeilDiv(rowNumCurLoop * columnNumRound, (uint32_t)(REPEAT_SIZE_IN_BYTE / sizeof(ElementMaskDst))),
            AscendC::UnaryRepeatParams(1, 1, 8, 4));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ApplyMask(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound,
                                     uint32_t maskColumnRound, uint32_t addMaskUbOffset)
    {
        AscendC::Muls<float, false>(maskUbTensor32, maskUbTensor32, (float)-3e38, (uint64_t)0,
                                    CeilDiv(rowNumCurLoop * maskColumnRound, FLOAT_VECTOR_SIZE),
                                    AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        if (maskColumnRound == columnNumRound) {
            AscendC::Add<float, false>(lsUbTensor[sUbOffset], lsUbTensor[sUbOffset], maskUbTensor32, (uint64_t)0,
                                       CeilDiv(rowNumCurLoop * maskColumnRound, FLOAT_VECTOR_SIZE),
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        } else {
            // Trim the mask span so it never crosses the tile into the next row's UB
            uint32_t maskAddNum = AscendC::Std::min(maskColumnRound, columnNumRound - addMaskUbOffset);
            uint32_t loop = maskAddNum / FLOAT_VECTOR_SIZE;
            for (uint32_t i = 0; i < loop; i++) {
                AscendC::Add<float, false>(lsUbTensor[sUbOffset][addMaskUbOffset + i * FLOAT_VECTOR_SIZE],
                                           lsUbTensor[sUbOffset][addMaskUbOffset + i * FLOAT_VECTOR_SIZE],
                                           maskUbTensor32[i * FLOAT_VECTOR_SIZE], (uint64_t)0, rowNumCurLoop,
                                           AscendC::BinaryRepeatParams(1, 1, 1, columnNumRound / FLOAT_BLOCK_SIZE,
                                                                       columnNumRound / FLOAT_BLOCK_SIZE,
                                                                       maskColumnRound / FLOAT_BLOCK_SIZE));
            }
            if (maskAddNum % FLOAT_VECTOR_SIZE > 0) {
                SetVecMask(maskAddNum % FLOAT_VECTOR_SIZE);
                AscendC::Add<float, false>(lsUbTensor[sUbOffset][addMaskUbOffset + loop * FLOAT_VECTOR_SIZE],
                                           lsUbTensor[sUbOffset][addMaskUbOffset + loop * FLOAT_VECTOR_SIZE],
                                           maskUbTensor32[loop * FLOAT_VECTOR_SIZE], (uint64_t)0, rowNumCurLoop,
                                           AscendC::BinaryRepeatParams(1, 1, 1, columnNumRound / FLOAT_BLOCK_SIZE,
                                                                       columnNumRound / FLOAT_BLOCK_SIZE,
                                                                       maskColumnRound / FLOAT_BLOCK_SIZE));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CalcLocalRowMax(uint32_t sUbOffset, uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                           uint32_t columnNumRound, uint32_t rowOffset)
    {
        // *** lm = rowmax(ls32)
        Rowmax(lsUbTensor[sUbOffset], lmUbTensor[rowOffset], tvUbTensor, rowNumCurLoopRound, columnNum, columnNumRound);
    }

    __aicore__ inline void UpdateGlobalRowMax(uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                              uint32_t columnNumRound, uint32_t dmUbOffsetCurCycle,
                                              uint32_t stateRowOffset, uint32_t rowOffset, uint32_t isFirstStackTile)
    {
#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC
        if (isFirstStackTile == 0U && rescaleThreshold == 0.0f) {
            auto h = hmUbTensor[rowOffset];
            auto g = gmUbTensor[stateRowOffset];
            auto d = dmUbTensor[dmUbOffsetCurCycle];
            const uint64_t mask = (rowNumCurLoop == 64U) ? UINT64_MAX : ((uint64_t{1} << rowNumCurLoop) - 1U);
            AscendC::SetVectorMask<int8_t>(0ULL, mask);
            const auto bin = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
            AscendC::Max<float, false>(h, lmUbTensor[rowOffset], g, uint64_t{0}, 1, bin);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(d, g, h, uint64_t{0}, 1, bin);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(d, d, uint64_t{0}, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::DataCopy(g, h, AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
#endif
        if (isFirstStackTile) {
            AscendC::DataCopy(hmUbTensor[rowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::DataCopy(gmUbTensor[stateRowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
            return;
        } else {
            SetVecMask(rowNumCurLoop);
            // Compute hm directly before the correction gm - hm. Reconstructing
            // hm from gm - min(0, gm - max(lm, gm) + threshold) loses the finite
            // maximum when gm=-3e38 after a fully masked tile. That can overflow
            // the FP16 probabilities when the next tile has valid keys.
            if (rescaleThreshold > 0.0f) {
                // hm = max(gm, lm - threshold).
                AscendC::Adds<float, false>(hmUbTensor[rowOffset], lmUbTensor[rowOffset], -rescaleThreshold,
                                            (uint64_t)0, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max<float, false>(hmUbTensor[rowOffset], hmUbTensor[rowOffset], gmUbTensor[stateRowOffset],
                                           (uint64_t)0, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                AscendC::Max<float, false>(hmUbTensor[rowOffset], lmUbTensor[rowOffset], gmUbTensor[stateRowOffset],
                                           (uint64_t)0, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(dmUbTensor[dmUbOffsetCurCycle], gmUbTensor[stateRowOffset],
                                       hmUbTensor[rowOffset], (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** dm = exp(dm)
            AscendC::Exp<float, false>(dmUbTensor[dmUbOffsetCurCycle], dmUbTensor[dmUbOffsetCurCycle], (uint64_t)0, 1,
                                       AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        AscendC::PipeBarrier<PIPE_V>();
        // *** gm = hm
        AscendC::DataCopy(gmUbTensor[stateRowOffset], hmUbTensor[rowOffset],
                          AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CalcExp(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                   uint32_t columnNum, uint32_t columnNumRound, uint32_t rowOffset)
    {
        // *** hm_block = expand_to_block(hm), 存放于 tv
        AscendC::Brcb(tvUbTensor.template ReinterpretCast<uint32_t>(),
                      hmUbTensor[rowOffset].template ReinterpretCast<uint32_t>(), rowNumCurLoopRound / FLOAT_BLOCK_SIZE,
                      AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        auto sTile = lsUbTensor[sUbOffset];
        // *** ls = ls - hm_block
#if T016_SUB_OPT
#if V33_SUB8 && V30_DUAL_Q && T016_KV_STACK == 1024
        if (columnNum == 1024U && columnNumRound == 1024U && rowNumCurLoop == 8U) {
            // One broadcast block per row. Hold src1 fixed across all 16 repeats.
            #pragma unroll
            for (uint32_t row = 0U; row < 8U; ++row) {
                AscendC::Sub<float, false>(sTile[row * 1024U], sTile[row * 1024U], tvUbTensor[row * 8U],
                                           uint64_t{0}, 16U, AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0));
            }
        } else
#endif
        if (columnNum == T016_KV_STACK) {
            constexpr uint32_t copies = T016_KV_STACK / 512;
            auto factors = tvUbTensor[1024].template ReinterpretCast<uint32_t>();
            for (uint32_t j = 0; j < copies; ++j) {
                AscendC::Brcb(factors[j * FLOAT_BLOCK_SIZE],
                              tvUbTensor.template ReinterpretCast<uint32_t>(), rowNumCurLoopRound,
                              AscendC::BrcbRepeatParams(copies, 8 * copies));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(sTile, sTile, tvUbTensor[1024], (uint64_t)0,
                                       rowNumCurLoop * (T016_KV_STACK / FLOAT_VECTOR_SIZE),
                                       AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
        } else
#endif
        {
            for (uint32_t subIdx = 0; subIdx < columnNum / FLOAT_VECTOR_SIZE; ++subIdx) {
                AscendC::Sub<float, false>(sTile[subIdx * FLOAT_VECTOR_SIZE], sTile[subIdx * FLOAT_VECTOR_SIZE], tvUbTensor,
                                           (uint64_t)0, rowNumCurLoop,
                                           AscendC::BinaryRepeatParams(1, 1, 0, columnNumRound / FLOAT_BLOCK_SIZE,
                                                                       columnNumRound / FLOAT_BLOCK_SIZE, 1));
            }
            if (columnNum % FLOAT_VECTOR_SIZE > 0) {
                SetVecMask(columnNum % FLOAT_VECTOR_SIZE);
                AscendC::Sub<float, false>(sTile[columnNum / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                           sTile[columnNum / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                           (uint64_t)0, rowNumCurLoop,
                                           AscendC::BinaryRepeatParams(1, 1, 0, columnNumRound / FLOAT_BLOCK_SIZE,
                                                                       columnNumRound / FLOAT_BLOCK_SIZE, 1));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        // *** ls = exp(ls)
        AscendC::Exp<float, false>(sTile, sTile, (uint64_t)0,
                                   CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE),
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CalcLocalRowSum(uint32_t sUbOffset, uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                           uint32_t columnNumRound, uint32_t rowOffset)
    {
        // *** ll = rowsum(ls32)
        Rowsum(lsUbTensor[sUbOffset], llUbTensor[rowOffset], tvUbTensor, rowNumCurLoopRound, columnNum, columnNumRound);
    }

    __aicore__ inline void UpdateGlobalRowSum(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                              uint32_t dmUbOffsetCurCycle, uint32_t stateRowOffset, uint32_t rowOffset,
                                              uint32_t isFirstStackTile)
    {
        if (isFirstStackTile) {
            // *** gl = ll
            AscendC::DataCopy(glUbTensor[stateRowOffset], llUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            SetVecMask(rowNumCurLoop);
            auto glTile = glUbTensor[stateRowOffset];
            auto dmTile = dmUbTensor[dmUbOffsetCurCycle];
            auto llTile = llUbTensor[rowOffset];
            // *** gl = dm * gl
            AscendC::Mul<float, false>(glTile, dmTile, glTile, (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** gl = ll + gl
            AscendC::Add<float, false>(glTile, glTile, llTile, (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
    }

    __aicore__ inline void DownCastP(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound,
                                     uint32_t lsUbOffset = UINT32_MAX)
    {
        const uint32_t srcOff = (lsUbOffset == UINT32_MAX) ? sUbOffset : lsUbOffset;
        // *** lp = castfp32to16(ls)
        if (std::is_same<ElementOutput, bfloat16_t>::value) {
            AscendC::Cast<ElementOutput, float, false>(
                lpUbTensor[sUbOffset], lsUbTensor[srcOff], AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE), AscendC::UnaryRepeatParams(1, 1, 4, 8));
        } else {
            AscendC::Cast<ElementOutput, float, false>(
                lpUbTensor[sUbOffset], lsUbTensor[srcOff], AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE), AscendC::UnaryRepeatParams(1, 1, 4, 8));
        }
    }

    __aicore__ inline void CopyPUbToGm(AscendC::GlobalTensor<ElementOutput> gOutput, uint32_t sUbOffset,
                                       uint32_t rowNumCurLoop, uint32_t columnNumRound, uint32_t columnNumPad)
    {
        AscendC::DataCopy(gOutput, lpUbTensor[sUbOffset],
                          AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / BLOCK_SIZE, 0,
                                                  (columnNumPad - columnNumRound) / BLOCK_SIZE));
    }

#if defined(V30_SP_PANEL) && (V30_SP_PANEL == 256 || V30_SP_PANEL == 128)
    __aicore__ inline void CopyPUbToGmPanel(AscendC::GlobalTensor<ElementOutput> gOutputBase, uint32_t rowOffsetIoGm,
                                            uint32_t sUbOffset, uint32_t rowNumCurLoop)
    {
#if V30_SP_PANEL == 256
        #pragma unroll
        for (uint32_t p = 0U; p < 4U; ++p) {
            AscendC::DataCopy(gOutputBase[p * 32768U + rowOffsetIoGm * 256U], lpUbTensor[sUbOffset + p * 256U],
                              AscendC::DataCopyParams(rowNumCurLoop, 16U, 48U, 0U));
        }
#else
        #pragma unroll
        for (uint32_t p = 0U; p < 8U; ++p) {
            AscendC::DataCopy(gOutputBase[p * 16384U + rowOffsetIoGm * 128U], lpUbTensor[sUbOffset + p * 128U],
                              AscendC::DataCopyParams(rowNumCurLoop, 8U, 56U, 0U));
        }
#endif
    }
#endif

    template <bool doTriUMask>
    __aicore__ inline void
    SubCoreCompute(AscendC::GlobalTensor<ElementOutput> gOutput, const LayoutOutput& layoutOutput, uint32_t rowOffset,
                   uint32_t isFirstStackTile, uint32_t isLastNoMaskStackTile, uint32_t isFirstRowLoop,
                   uint32_t isLastRowLoop, uint32_t columnNumRound, uint32_t pingpongFlag, uint32_t curStackTileMod,
                   uint32_t taskStateSlot, bool isSplitKV, bool startsWithMaskThenNomaskFlag = false,
                   bool deferBf16State = false, bool isPanelSp = false, uint32_t rowOffsetIoGm = 0U)
    {
        uint32_t rowNumCurLoop = layoutOutput.shape(0);
        uint32_t rowNumCurLoopRound = RoundUp(rowNumCurLoop, FLOAT_BLOCK_SIZE);
        uint32_t columnNum = layoutOutput.shape(1);
        uint32_t columnNumPad = layoutOutput.stride(0);
        uint32_t sUbOffset = pingpongFlag * MAX_UB_S_ELEM_NUM;
        constexpr bool singleLs = ((V30_SINGLE_LS != 0) || (V30_DUAL_Q != 0)) &&
                                  std::is_same_v<ElementInput, bfloat16_t> &&
                                  !HAS_SOFTCAP_ && (LSE_MODE_ == LseModeT::NONE) && (FA4_BF16_VEC_V2 == 0);
        const uint32_t lsOff = singleLs ? 0U : sUbOffset;
        uint32_t dmUbOffsetCurCycle = curStackTileMod * DM_SLOT_STRIDE + rowOffset;
        uint32_t stateRowOffset = taskStateSlot * 64 + rowOffset;

        // The cross-task WAR guard on lseStagingUbTensor (MTE3_V with the
        // taskStateSlot event) lives in the LSE epilogue, at the point where the
        // staging buffer is rewritten. Waiting here instead would stall this
        // task's first softmax tile behind the previous tasks' LSE stores.
        if constexpr (!doTriUMask) {
            if (isLastNoMaskStackTile && isLastRowLoop) {
                if (!startsWithMaskThenNomaskFlag) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            }
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
        }

#if V33_EARLY_S_RELEASE && V30_DUAL_Q && V30_SP_PANEL == 128 && FA4_BF16_SM_PIPE
        const bool releaseNow = !doTriUMask && isPanelSp && deferBf16State;
        if (releaseNow) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
        }
#else
        constexpr bool releaseNow = false;
#endif
        CalcLocalRowMax(lsOff, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
        if (!deferBf16State) {
            UpdateGlobalRowMax(rowNumCurLoop, rowNumCurLoopRound, columnNum, columnNumRound, dmUbOffsetCurCycle,
                               stateRowOffset, rowOffset, isFirstStackTile);
        } else if (isFirstStackTile) {
            AscendC::DataCopy(hmUbTensor[rowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            SetVecMask(rowNumCurLoop);
            AscendC::Max<float, false>(hmUbTensor[rowOffset], lmUbTensor[rowOffset], gmUbTensor[stateRowOffset],
                                        uint64_t{0}, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        }

        CalcExp(lsOff, rowNumCurLoop, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
        if constexpr (!doTriUMask) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
        }

        DownCastP(sUbOffset, rowNumCurLoop, columnNumRound, lsOff);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);

#if defined(FA4_BF16_SM_PIPE) && FA4_BF16_SM_PIPE
        if constexpr (!doTriUMask) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
#if defined(V30_SP_PANEL) && (V30_SP_PANEL == 256 || V30_SP_PANEL == 128)
            if (isPanelSp) {
                CopyPUbToGmPanel(gOutput, rowOffsetIoGm, sUbOffset, rowNumCurLoop);
            } else {
                CopyPUbToGm(gOutput, sUbOffset, rowNumCurLoop, columnNumRound, columnNumPad);
            }
#else
            (void)isPanelSp;
            (void)rowOffsetIoGm;
            CopyPUbToGm(gOutput, sUbOffset, rowNumCurLoop, columnNumRound, columnNumPad);
#endif
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
            CalcLocalRowSum(lsOff, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
            if (!releaseNow) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
            }
            if (!deferBf16State) {
                UpdateGlobalRowSum(lsOff, rowNumCurLoop, rowNumCurLoopRound, dmUbOffsetCurCycle, stateRowOffset,
                                   rowOffset, isFirstStackTile);
            }
            return;
        }
#endif

        CalcLocalRowSum(lsOff, rowNumCurLoopRound, columnNum, columnNumRound, rowOffset);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
        CopyPUbToGm(gOutput, sUbOffset, rowNumCurLoop, columnNumRound, columnNumPad);

        if constexpr (doTriUMask) {
            // Mask conversion aliases both P buffers; release both after the P store.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
        }
        if (!deferBf16State) {
            UpdateGlobalRowSum(sUbOffset, rowNumCurLoop, rowNumCurLoopRound, dmUbOffsetCurCycle, stateRowOffset,
                               rowOffset, isFirstStackTile);
        }
    }

    // The score still uses max(old_m, local_m) and the same FP32 row sum.
    // Batch only the correction and state stores across independent rows.
#if V33_SM_PAIR_PIPE && V30_DUAL_Q && V30_SP_PANEL == 128
    __aicore__ inline bool CanRunTurboPair() const
    {
        return scaleValue == 1.0f && rescaleThreshold == 0.0f && AscendC::GetSubBlockNum() == 2U;
    }

    __aicore__ inline void TurboLoad(AscendC::GlobalTensor<ElementInput> s, uint32_t row, uint32_t pp)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::V_MTE2>(pp);
        CopySGmToUbPanel(s, row, pp * MAX_UB_S_ELEM_NUM, 8U);
        AscendC::SetFlag<E::MTE2_V>(pp);
    }

#if V34_BATCH16_1DMA && V30_DUAL_Q && V30_SP_PANEL == 128
    __aicore__ inline void LoadPanel1Dma(AscendC::LocalTensor<bfloat16_t> dst,
                                         AscendC::GlobalTensor<ElementInput> gBase, uint32_t rowOffsetIoGm)
    {
        if constexpr (std::is_same_v<ElementInput, bfloat16_t>) {
#if defined(R102_QK_M256) && R102_QK_M256
            AscendC::DataCopy(dst, gBase[rowOffsetIoGm * 128U], AscendC::DataCopyParams(8U, 64U, 1984U, 0U));
#else
            AscendC::DataCopy(dst, gBase[rowOffsetIoGm * 128U], AscendC::DataCopyParams(8U, 64U, 960U, 0U));
#endif
        }
    }

    __aicore__ inline void StorePanel1Dma(AscendC::GlobalTensor<ElementOutput> gBase, uint32_t rowOffsetIoGm,
                                          AscendC::LocalTensor<bfloat16_t> src)
    {
        if constexpr (std::is_same_v<ElementOutput, bfloat16_t>) {
#if defined(R102_QK_M256) && R102_QK_M256
            AscendC::DataCopy(gBase[rowOffsetIoGm * 128U], src, AscendC::DataCopyParams(8U, 64U, 0U, 1984U));
#else
            AscendC::DataCopy(gBase[rowOffsetIoGm * 128U], src, AscendC::DataCopyParams(8U, 64U, 0U, 960U));
#endif
        }
    }


#if V49_GROUP_SCALAR_ADDS

    template<uint32_t R>
    __aicore__ inline void V49Rows(uint32_t row)
    {
        const auto fold =
            AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16);

        AscendC::Max<float, false>(
            turboMx3_, turboMx2_, turboMx2_[64U],
            uint64_t{0}, R / 8U, fold);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Gather(
            turboBrc_, turboMx3_, turboGidx_, 0U, R * 8U);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::BlockReduceMax<float, false>(
            lmUbTensor[row], turboBrc_,
            R / 8U, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    template<uint32_t R, uint32_t Ev>
    __aicore__ inline void V49Send(
        uint32_t i, uint32_t base, bool first)
    {
        const auto bc =
            AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        const auto un =
            AscendC::UnaryRepeatParams(1, 1, 8, 8);

        const uint32_t row = i & 63U;
#if R83_UB_BANK_STAGGER >= 2
        const uint32_t boxIdx = i >> 1U;
#else
        const uint32_t boxIdx = i;
#endif
        auto tmp = turboBrc_;
        auto gm = gmUbTensor[64U * base + i];

#if V49_GROUP_SCALAR_ADDS >= 3

        static_assert(R == 16U);

#if V49_GROUP_SCALAR_ADDS == 4
        V49Rows<16U>(row);
#endif

        // 256 -> 32 maxima.
        AscendC::BlockReduceMax<float, false>(
            tmp, turboMx2_, 4U, 0, 1, 1, 8);

        AscendC::SetVectorMask<int8_t>(0ULL, 0xffffULL);

#if V49_GROUP_SCALAR_ADDS != 5
        // Negative representatives from one panel of each half.
#if R81_V49_MULS2
        AscendC::Muls<float, false>(
            tmp[32U], turboMx2_, -1.0f,
            uint64_t{0}, 2U, AscendC::UnaryRepeatParams(1, 1, 2, 16));
#else
        AscendC::Muls<float, false>(
            tmp[32U], turboMx2_, -1.0f,
            uint64_t{0}, 1U, un);
        AscendC::Muls<float, false>(
            tmp[48U], turboMx2_[128U], -1.0f,
            uint64_t{0}, 1U, un);
#endif
#endif

        AscendC::PipeBarrier<PIPE_V>();

#if R81_V49_UNIF_MAX
        const bool cachedUniform = !first && ((v49Uniform_ & (1U << (i >> 4U))) != 0U);
        if (!first && !cachedUniform) {
            AscendC::Max<float, false>(
                tmp, tmp, gm, uint64_t{0}, 1U, bc);
            AscendC::PipeBarrier<PIPE_V>();
        }
#else
        if (!first) {
            AscendC::Max<float, false>(
                tmp, tmp, gm, uint64_t{0}, 1U, bc);
            AscendC::PipeBarrier<PIPE_V>();
        }
#endif

#if V49_GROUP_SCALAR_ADDS == 5
        AscendC::SetVectorMask<int8_t>(0ULL, 0xffffffffULL);
#elif R81_V49_WHOLE_MAX
        AscendC::SetVectorMask<int8_t>(0ULL, 0xffffffffULL);
#else
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
#endif

#else

        V49Rows<R>(row);
        auto t = v49True_[i];
        const auto cp =
            AscendC::DataCopyParams(1, R / 8U, 0, 0);

        if (first) {
            AscendC::DataCopy(t, lmUbTensor[row], cp);
        } else {
            AscendC::SetVectorMask<int8_t>(
                0ULL, (1ULL << R) - 1ULL);

            AscendC::Max<float, false>(
                t, t, lmUbTensor[row],
                uint64_t{0}, 1U, bc);

            AscendC::SetVectorMask<int8_t>(
                UINT64_MAX, UINT64_MAX);
        }

        AscendC::PipeBarrier<PIPE_V>();

        AscendC::DataCopy(tmp, t, cp);

        AscendC::SetVectorMask<int8_t>(
            0ULL, (1ULL << R) - 1ULL);

        AscendC::Muls<float, false>(
            tmp[R], t, -1.0f, uint64_t{0}, 1U, un);

        AscendC::PipeBarrier<PIPE_V>();

        AscendC::SetVectorMask<int8_t>(
            0ULL, (1ULL << (2U * R)) - 1ULL);

#endif

#if R81_V49_WHOLE_MAX
        AscendC::WholeReduceMax<float, false>(
            v49Box_[boxIdx], tmp, static_cast<int32_t>(0), 2U, 1U, 1U, 4U,
            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
#else
        AscendC::BlockReduceMax<float, false>(
            v49Box_[boxIdx], tmp, 1U, 0, 1, 1, 8);
#endif

        AscendC::SetVectorMask<int8_t>(
            UINT64_MAX, UINT64_MAX);

        AscendC::SetFlag<AscendC::HardEvent::V_S>(Ev);
    }

    template<uint32_t R, uint32_t Ev>
    __aicore__ inline void V49Use(
        uint32_t i,
        uint32_t base,
        bool first,
        AscendC::LocalTensor<float> x)
    {
        constexpr uint32_t n =
            V49_GROUP_SCALAR_ADDS >= 3 ? 4U : R / 8U;

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(Ev);
#if R83_UB_BANK_STAGGER >= 2
        const uint32_t boxIdx = i >> 1U;
#else
        const uint32_t boxIdx = i;
#endif

#if R81_V49_WHOLE_MAX
        (void)n;
        float c = v49Box_.GetValue(boxIdx);
        const float neg = v49Box_.GetValue(boxIdx + 1U);
#if R81_V49_UNIF_MAX
        const uint32_t grpIdx = i >> 4U;
        const uint32_t grpBit = 1U << grpIdx;
        if (!first && ((v49Uniform_ & grpBit) != 0U)) {
            const float oldCenter = v49Ref_[grpIdx];
            c = c > oldCenter ? c : oldCenter;
        }
#endif
        const bool fast = c + neg <= 40.0f;
#else
        float c = v49Box_.GetValue(boxIdx);

        #pragma unroll
        for (uint32_t j = 1; j < n; ++j) {
            const float a = v49Box_.GetValue(boxIdx + j);
            c = c > a ? c : a;
        }

#if V49_GROUP_SCALAR_ADDS == 5

        constexpr bool fast = true;

#else

        float neg = v49Box_.GetValue(boxIdx + n);

        #pragma unroll
        for (uint32_t j = 1; j < n; ++j) {
            const float a = v49Box_.GetValue(boxIdx + n + j);
            neg = neg > a ? neg : a;
        }

#if R81_V49_UNIF_MAX
        const uint32_t grpIdx = i >> 4U;
        const uint32_t grpBit = 1U << grpIdx;
        if (!first && ((v49Uniform_ & grpBit) != 0U)) {
            const float oldCenter = v49Ref_[grpIdx];
            c = c > oldCenter ? c : oldCenter;
        }
#endif
        const bool fast = c + neg <= 40.0f;

#endif
#endif

        const uint32_t row = i & 63U;
        auto h = hmUbTensor[row];
        auto y = lpUbTensor.template ReinterpretCast<float>();

        const auto un =
            AscendC::UnaryRepeatParams(1, 1, 8, 8);

        if (fast) {
#if R81_V49_UNIF_MAX
            v49Ref_[grpIdx] = c;
            v49Uniform_ |= grpBit;
#endif
            AscendC::SetVectorMask<int8_t>(
                0ULL, (1ULL << R) - 1ULL);

            AscendC::Duplicate<float, false>(
                h, c, uint64_t{0}, 1, 1, 8);

            AscendC::SetVectorMask<int8_t>(
                UINT64_MAX, UINT64_MAX);

            AscendC::Adds<float, false>(
                x, x, -c, uint64_t{0}, 128U, un);

            if constexpr (R == 16U) {
                AscendC::Adds<float, false>(
                    y, y, -c, uint64_t{0}, 128U, un);
            }

        } else {
#if R81_V49_UNIF_MAX
            v49Uniform_ &= ~grpBit;
#endif

#if V49_GROUP_SCALAR_ADDS == 3
            V49Rows<16U>(row);
#endif

            if (first) {
                AscendC::DataCopy(
                    h, lmUbTensor[row],
                    AscendC::DataCopyParams(
                        1, R / 8U, 0, 0));
            } else {
                AscendC::SetVectorMask<int8_t>(
                    0ULL, (1ULL << R) - 1ULL);

                AscendC::Max<float, false>(
                    h, lmUbTensor[row],
                    gmUbTensor[64U * base + i],
                    uint64_t{0}, 1U,
                    AscendC::BinaryRepeatParams(
                        1, 1, 1, 8, 8, 8));

                AscendC::SetVectorMask<int8_t>(
                    UINT64_MAX, UINT64_MAX);
            }

            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Max<float, false>(
                turboBrc_, h, h,
                uint64_t{0}, R / 8U,
                AscendC::BinaryRepeatParams(
                    1, 0, 0, 8, 1, 1));

            AscendC::PipeBarrier<PIPE_V>();

            auto f =
                tvUbTensor.template ReinterpretCast<uint32_t>();
            auto b =
                turboBrc_.template ReinterpretCast<uint32_t>();

            AscendC::Brcb(
                f, b, R,
                AscendC::BrcbRepeatParams(2, 16));

            AscendC::Brcb(
                f[8U], b, R,
                AscendC::BrcbRepeatParams(2, 16));

            AscendC::PipeBarrier<PIPE_V>();

            const auto sub =
                AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1);

            AscendC::Sub<float, false>(
                x, x, tvUbTensor, uint64_t{0}, 128U, sub);

            if constexpr (R == 16U) {
                AscendC::Sub<float, false>(
                    y, y, tvUbTensor[1024U],
                    uint64_t{0}, 128U, sub);
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
    }

#endif

    template <uint32_t R110Mode =
#if defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP
        1U
#else
        0U
#endif
    >
    __aicore__ inline void RunTurboPair16(
        AscendC::GlobalTensor<ElementOutput> p0, AscendC::GlobalTensor<ElementInput> s0,
        AscendC::GlobalTensor<ElementOutput> p1, AscendC::GlobalTensor<ElementInput> s1,
        uint32_t slot0, uint32_t stateBase, bool first, Arch::CrossCoreFlag& qkReady,
        Arch::CrossCoreFlag& softmaxReady, uint32_t& smPing, float r110Shift = 0.0f,
        bool useGmAsGl = false, bool skipGmInit = false)
    {
        static_assert(FA4_BF16_STATIC && FA4_BF16_STATE64 && FA4_BF16_SM_PIPE &&
                      FA4_BF16_S_BF16 && !FA4_BF16_VEC_V2 && V30_DUAL_Q_EARLY_SM &&
                      T016_KV_STACK == 1024 && T016_REDUCE_OPT && T016_SKIP_SCALE &&
                      T016_STRICT_MAX && T016_RESCALE_THRESH_X10 == 0 && !T020_FAST_EXP &&
                      !T016_FP16_SOFTMAX && !T016_SAGE_INT8 && !T019_CUBE_ROWSUM);
        static_assert(std::is_same_v<ElementInput, bfloat16_t> &&
                      std::is_same_v<ElementOutput, bfloat16_t> &&
                      LSE_MODE_ == LseModeT::NONE && !HAS_SOFTCAP_);
        using E = AscendC::HardEvent;

        const auto binary  = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        const auto pFold64 = AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16);
        const auto bcast2  = AscendC::BinaryRepeatParams(1, 0, 0, 8, 1, 1);
        const auto subP    = AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1);
        const auto un      = AscendC::UnaryRepeatParams(1, 1, 8, 8);
        const auto copy64  = AscendC::DataCopyParams(1, 8, 0, 0);

        auto ls0  = lsUbTensor;
        auto ls1  = lpUbTensor.template ReinterpretCast<float>();
        auto s0Ub = rm0UbTensor.template ReinterpretCast<bfloat16_t>();
        auto s1Ub = rm1UbTensor.template ReinterpretCast<bfloat16_t>();
        auto sh8  = tvUbTensor;
        auto facU = sh8.template ReinterpretCast<uint32_t>();
        auto brcU = turboBrc_.template ReinterpretCast<uint32_t>();
        auto gm0  = gmUbTensor[stateBase * 64U];
#if defined(R112_QUAD_Q) && R112_QUAD_Q
        auto glBank = useGmAsGl ? gmUbTensor : glUbTensor;
        auto gl0  = glBank[stateBase * 64U];
#else
        (void)useGmAsGl;
        auto gl0  = glUbTensor[stateBase * 64U];
#endif
        auto dm0  = dmUbTensor[slot0 * DM_SLOT_STRIDE];

        const uint32_t baseRow = AscendC::GetSubBlockIdx() * 64U;
        lastAllDmOne_ = false;
#if R81_V49_UNIF_MAX
        if (first) {
            v49Uniform_ = 0U;
        }
#endif
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);

        // Drain any prior fallback's lpUbTensor stores before reusing lpUbTensor as LS1.
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

        // Prefetch group 0 (Q0 rows 0..7 -> s0Ub, rows 8..15 -> s1Ub)
        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(qkReady);
#endif
        LoadPanel1Dma(s0Ub, s0, baseRow);
        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
        LoadPanel1Dma(s1Ub, s0, baseRow + 8U);
        AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

#if defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP
        if constexpr (R110Mode >= 1U) {
            (void)slot0;
            (void)bcast2;
            (void)subP;
            (void)facU;
            (void)brcU;
            (void)dm0;
            const float cShift = (R110Mode == 2U) ? r110Shift : 0.0f;
            const float negShift = -cShift;
            if (first && !skipGmInit) {
                AscendC::Duplicate<float, false>(gm0, cShift, uint64_t{0}, 1, 1, 8);
                AscendC::Duplicate<float, false>(gmUbTensor[(stateBase + 1U) * 64U], cShift, uint64_t{0}, 1, 1, 8);
            }

            for (uint32_t g = 0U; g < 8U; ++g) {
                const uint32_t q = g >> 2U;
                const uint32_t row16 = (g & 3U) * 16U;
                const uint32_t prevRow16 = ((g - 1U) & 3U) * 16U;
                const bool bridge = (g == 4U);
                auto gP = (q == 0U) ? p0 : p1;

                // Step 1: Cast(s0Ub -> ls0) || prev BRedSum2(sh8 -> mx2) + prefetch next s0Ub
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                if (g > 0U) {
                    AscendC::BlockReduceSum<float, false>(turboMx2_, sh8, 32, 0, 1, 1, 8);
                }
                if (g < 7U) {
                    const uint32_t ng = g + 1U;
                    auto gSn = (ng < 4U) ? s0 : s1;
                    const uint32_t nRow = baseRow + (ng & 3U) * 16U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    LoadPanel1Dma(s0Ub, gSn, nRow);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls0, ls0, negShift, uint64_t{0}, 128U, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Step 2: Exp(ls0) || prev Add(mx2 -> mx3) || Cast(s1Ub -> ls1) + prefetch next s1Ub
                AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, 128U, un);
                if (g > 0U) {
                    AscendC::Add<float, false>(turboMx3_, turboMx2_, turboMx2_[64U], uint64_t{0}, 2, pFold64);
                }
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                if (g < 7U) {
                    const uint32_t ng = g + 1U;
                    auto gSn = (ng < 4U) ? s0 : s1;
                    const uint32_t nRow = baseRow + (ng & 3U) * 16U + 8U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                    LoadPanel1Dma(s1Ub, gSn, nRow);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls1, ls1, negShift, uint64_t{0}, 128U, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Step 3: Cast(ls0 -> turboP0_) [+ exact BF16-P upcast for 0-bias RowSum] + Store1Dma(half 0)
                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(turboP0_, ls0, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 4, 8));
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<float, bfloat16_t, false>(ls0, turboP0_, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
#endif
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                StorePanel1Dma(gP, baseRow + row16, turboP0_);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                if (g > 0U) {
                    AscendC::Gather(turboBrc_, turboMx3_, turboGidx_, 0U, 128U);
                }

                // Step 4: Exp(ls1) + BRedSum1(ls0 -> sh8) (overlaps 100% with Store1Dma(half 0)!)
                AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, 128U, un);
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
#endif
                AscendC::BlockReduceSum<float, false>(sh8, ls0, 128, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                // Step 5: prev BRedSum4(brc -> ll[prevRow16]) + Q0 bridge gl0 update || Cast(ls1 -> turboP0_) + Store1Dma(half 1)
                if (g > 0U) {
                    AscendC::BlockReduceSum<float, false>(llUbTensor[prevRow16], turboBrc_, 2, 0, 1, 1, 8);
                }
                if (bridge) {
                    AscendC::PipeBarrier<PIPE_V>();
                    if (first) {
                        AscendC::DataCopy(gl0, llUbTensor, copy64);
                    } else {
                        AscendC::Add<float, false>(gl0, gl0, llUbTensor, uint64_t{0}, 1, binary);
                    }
                }
                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(turboP0_, ls1, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 4, 8));
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<float, bfloat16_t, false>(ls1, turboP0_, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
#endif
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                StorePanel1Dma(gP, baseRow + row16 + 8U, turboP0_);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
#if T019_XRAY_STAGE != 3
                if (g == 3U || g == 7U) {
                    Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
                }
#endif
                // Step 6: BRedSum1(ls1 -> sh8[1024]) (overlaps 100% with Store1Dma(half 1)!)
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
#endif
                AscendC::BlockReduceSum<float, false>(sh8[1024U], ls1, 128, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Epilogue: finish Q1's last 16-row Rowsum (ll[48..63]) + gl1 update (ZERO Sub/Exp/Mul!)
            AscendC::BlockReduceSum<float, false>(turboMx2_, sh8, 32, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(turboMx3_, turboMx2_, turboMx2_[64U], uint64_t{0}, 2, pFold64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Gather(turboBrc_, turboMx3_, turboGidx_, 0U, 128U);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(llUbTensor[48U], turboBrc_, 2, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#if defined(R112_QUAD_Q) && R112_QUAD_Q
            auto gl1 = glBank[(stateBase + 1U) * 64U];
#else
            auto gl1 = glUbTensor[(stateBase + 1U) * 64U];
#endif
            if (first) {
                AscendC::DataCopy(gl1, llUbTensor, copy64);
            } else {
                AscendC::Add<float, false>(gl1, gl1, llUbTensor, uint64_t{0}, 1, binary);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
            smPing += 16U;
            return;
        }
#endif
        (void)r110Shift;
        (void)skipGmInit;

        for (uint32_t g = 0U; g < 8U; ++g) {
            const uint32_t q = g >> 2U;
            const uint32_t row16 = (g & 3U) * 16U;
            const uint32_t prevRow16 = ((g - 1U) & 3U) * 16U;
            const bool bridge = (g == 4U);
            auto gP = (q == 0U) ? p0 : p1;

            // Step 1: Cast(s0Ub->ls0) + Cast(s1Ub->ls1) || prev BRedSum2(sh8->mx2) || Q0 bridge Sub(dm0)
            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                    uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
            if (g > 0U) {
                AscendC::BlockReduceSum<float, false>(turboMx2_, sh8, 32, 0, 1, 1, 8);
            }
            if (bridge && !first) {
                AscendC::Sub<float, false>(dm0, gm0, hmUbTensor, uint64_t{0}, 1, binary);
            }

#if V49_GROUP_SCALAR_ADDS

            const uint32_t i = g * 16U;

#if V49_GROUP_SCALAR_ADDS == 1
            constexpr uint32_t R = 8U;
#else
            constexpr uint32_t R = 16U;

            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);

            AscendC::Cast<float, bfloat16_t, false>(
                ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                uint64_t{0}, 128U,
                AscendC::UnaryRepeatParams(1, 1, 8, 4));

            AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
#endif

            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceMax<float, false>(
                sh8, ls0, 128, 0, 1, 1, 8);

            if constexpr (R == 16U) {
                AscendC::BlockReduceMax<float, false>(
                    sh8[1024U], ls1, 128, 0, 1, 1, 8);
            }

            if (g > 0U) {
                AscendC::Add<float, false>(
                    turboMx3_, turboMx2_, turboMx2_[64U],
                    uint64_t{0}, 2, pFold64);
            }

            if (bridge) {
                if (!first) {
                    AscendC::Exp<float, false>(
                        dm0, dm0, uint64_t{0}, 1, un);
                }
                AscendC::DataCopy(gm0, hmUbTensor, copy64);
            }

            AscendC::PipeBarrier<PIPE_V>();

            if (g > 0U) {
#if R70_V49_PIPE
                AscendC::Gather(
                    v49True_, turboMx3_,
                    turboGidx_, 0U, 128U);
#else
                AscendC::Gather(
                    turboBrc_, turboMx3_,
                    turboGidx_, 0U, 128U);
#endif
            }

            if (bridge && !first) {
                AscendC::Mul<float, false>(
                    gl0, dm0, gl0, uint64_t{0}, 1, binary);
            }

            AscendC::BlockReduceMax<float, false>(
                turboMx2_, sh8, 2U * R, 0, 1, 1, 8);

            AscendC::PipeBarrier<PIPE_V>();

#if R70_V49_PIPE
            V49Send<R, EVENT_ID6>(i, stateBase, first);
            if (g < 7U) {
                const uint32_t ng = g + 1U;
                auto gSn = (ng < 4U) ? s0 : s1;
                const uint32_t nRow = baseRow + (ng & 3U) * 16U;
                AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                LoadPanel1Dma(s0Ub, gSn, nRow);
                AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
#if R78_V49_PREFETCH2
                AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                LoadPanel1Dma(s1Ub, gSn, nRow + 8U);
                AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
#endif
            }
            if (g > 0U) {
                AscendC::BlockReduceSum<float, false>(
                    llUbTensor[prevRow16], v49True_,
                    2, 0, 1, 1, 8);
            }
            if (bridge) {
                AscendC::PipeBarrier<PIPE_V>();
                if (first) {
                    AscendC::DataCopy(
                        gl0, llUbTensor, copy64);
                } else {
                    AscendC::Add<float, false>(
                        gl0, gl0, llUbTensor,
                        uint64_t{0}, 1, binary);
                }
            }
#else
            if (g > 0U) {
                AscendC::BlockReduceSum<float, false>(
                    llUbTensor[prevRow16], turboBrc_,
                    2, 0, 1, 1, 8);

                AscendC::PipeBarrier<PIPE_V>();
            }

            if (bridge) {
                if (first) {
                    AscendC::DataCopy(
                        gl0, llUbTensor, copy64);
                } else {
                    AscendC::Add<float, false>(
                        gl0, gl0, llUbTensor,
                        uint64_t{0}, 1, binary);
                }
                AscendC::PipeBarrier<PIPE_V>();
            }

            V49Send<R, EVENT_ID6>(i, stateBase, first);
#endif

#if V49_GROUP_SCALAR_ADDS == 1

            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);

            AscendC::Cast<float, bfloat16_t, false>(
                ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                uint64_t{0}, 128U,
                AscendC::UnaryRepeatParams(1, 1, 8, 4));

            AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);

            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceMax<float, false>(
                sh8[1024U], ls1, 128, 0, 1, 1, 8);

            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceMax<float, false>(
                turboMx2_, sh8[1024U], 16, 0, 1, 1, 8);

            AscendC::PipeBarrier<PIPE_V>();

            V49Send<8U, EVENT_ID7>(
                i + 8U, stateBase, first);

#endif

            V49Use<R, EVENT_ID6>(
                i, stateBase, first, ls0);

#else

            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
            AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                    uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
            AscendC::PipeBarrier<PIPE_V>();

            // Step 2: BRedMax1(ls0, ls1 -> sh8) || prev Sum Add(mx2 -> mx3) || Q0 bridge Exp(dm0) & Copy(gm0=hm)
            AscendC::BlockReduceMax<float, false>(sh8, ls0, 128, 0, 1, 1, 8);
            AscendC::BlockReduceMax<float, false>(sh8[1024U], ls1, 128, 0, 1, 1, 8);
            if (g > 0U) {
                AscendC::Add<float, false>(turboMx3_, turboMx2_, turboMx2_[64U], uint64_t{0}, 2, pFold64);
            }
            if (bridge) {
                if (!first) {
                    AscendC::Exp<float, false>(dm0, dm0, uint64_t{0}, 1, un);
                }
                AscendC::DataCopy(gm0, hmUbTensor, copy64);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Step 3: BRedMax2(sh8 -> mx2) || prev Sum Gather(mx3 -> brc) || Q0 bridge Mul(gl0 *= dm0)
            if (g > 0U) {
                AscendC::Gather(turboBrc_, turboMx3_, turboGidx_, 0U, 128U);
            }
            if (bridge && !first) {
                AscendC::Mul<float, false>(gl0, dm0, gl0, uint64_t{0}, 1, binary);
            }
            AscendC::BlockReduceMax<float, false>(turboMx2_, sh8, 32, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            // Step 4a: Max 8p->4p (mx2 -> mx3) || prev Sum BRedSum4(brc -> ll[prevRow16])
            if (g > 0U) {
                AscendC::BlockReduceSum<float, false>(llUbTensor[prevRow16], turboBrc_, 2, 0, 1, 1, 8);
            }
            AscendC::Max<float, false>(turboMx3_, turboMx2_, turboMx2_[64U], uint64_t{0}, 2, pFold64);
            AscendC::PipeBarrier<PIPE_V>();

            // Step 4b: Gather Max (mx3 -> brc) || Q0 bridge final gl0 update (ll[0..63] is now complete!)
            AscendC::Gather(turboBrc_, turboMx3_, turboGidx_, 0U, 128U);
            if (bridge) {
                if (first) {
                    AscendC::DataCopy(gl0, llUbTensor, copy64);
                } else {
                    AscendC::Add<float, false>(gl0, gl0, llUbTensor, uint64_t{0}, 1, binary);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Step 4c: BRedMax4 + GlobalMax (16 rows exact mask!)
            if (first) {
                AscendC::BlockReduceMax<float, false>(hmUbTensor[row16], turboBrc_, 2, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::BlockReduceMax<float, false>(lmUbTensor[row16], turboBrc_, 2, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t stateRow = (stateBase + q) * 64U + row16;
                AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFULL);
                AscendC::Max<float, false>(hmUbTensor[row16], lmUbTensor[row16], gmUbTensor[stateRow],
                                           uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }

            // Step 4d: SubPanelOneInst (1-call replicate hm[0..7]x8 & hm[8..15]x8 -> 2x Brcb(16) -> Sub(ls0, ls1))
            AscendC::Max<float, false>(turboBrc_, hmUbTensor[row16], hmUbTensor[row16], uint64_t{0}, 2U, bcast2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(facU[0], brcU, 16U, AscendC::BrcbRepeatParams(2, 16));
            AscendC::Brcb(facU[8], brcU, 16U, AscendC::BrcbRepeatParams(2, 16));
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Sub<float, false>(ls0, ls0, sh8, uint64_t{0}, 128U, subP);
            AscendC::Sub<float, false>(ls1, ls1, sh8[1024U], uint64_t{0}, 128U, subP);
            AscendC::PipeBarrier<PIPE_V>();
#endif

            // Step 5: Spaced S(g+1) prefetch + Exp(ls0) + DownCastP(p0, ls0) + Store1Dma(half 0)
            //         overlapped with Exp(ls1) + BRedSum1(ls0) = 440 cyc > 343 cyc 1-DMA store (ZERO MTE3 stall!)
#if !R70_V49_PIPE
            if (g < 7U) {
                const uint32_t ng = g + 1U;
                auto gSn = (ng < 4U) ? s0 : s1;
                const uint32_t nRow = baseRow + (ng & 3U) * 16U;
                AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                LoadPanel1Dma(s0Ub, gSn, nRow);
                AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            }
#endif
            AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, 128U, un);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
            AscendC::Cast<bfloat16_t, float, false>(turboP0_, ls0, AscendC::RoundMode::CAST_RINT,
                                                    uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
            StorePanel1Dma(gP, baseRow + row16, turboP0_);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

#if !R78_V49_PREFETCH2
            if (g < 7U) {
                const uint32_t ng = g + 1U;
                auto gSn = (ng < 4U) ? s0 : s1;
                const uint32_t nRow = baseRow + (ng & 3U) * 16U + 8U;
                AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                LoadPanel1Dma(s1Ub, gSn, nRow);
                AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
            }
#endif

#if V49_GROUP_SCALAR_ADDS == 1
            V49Use<8U, EVENT_ID7>(
                i + 8U, stateBase, first, ls1);
#endif

            AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, 128U, un);
            AscendC::BlockReduceSum<float, false>(sh8, ls0, 128, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
            AscendC::Cast<bfloat16_t, float, false>(turboP0_, ls1, AscendC::RoundMode::CAST_RINT,
                                                    uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
            StorePanel1Dma(gP, baseRow + row16 + 8U, turboP0_);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
#if T019_XRAY_STAGE != 3
            if (g == 3U || g == 7U) {
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
            }
#endif
            AscendC::BlockReduceSum<float, false>(sh8[1024U], ls1, 128, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Epilogue: finish Q1's last 16-row Rowsum (ll[48..63]) + CommitFullBf16State(Q1)
        AscendC::BlockReduceSum<float, false>(turboMx2_, sh8, 32, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(turboMx3_, turboMx2_, turboMx2_[64U], uint64_t{0}, 2, pFold64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Gather(turboBrc_, turboMx3_, turboGidx_, 0U, 128U);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(llUbTensor[48U], turboBrc_, 2, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        CommitFullBf16State(slot0 + 1U, stateBase + 1U, first);


#if V49_GROUP_SCALAR_ADDS
        AscendC::SetFlag<E::S_V>(EVENT_ID6);
        AscendC::WaitFlag<E::S_V>(EVENT_ID6);
#endif

        // Restore MTE3_V(1) so entry/exit event invariants match standard fallback 100%!
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        smPing += 16U;
    }
#endif

    template <uint32_t R110Mode =
#if defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP
        1U
#else
        0U
#endif
    >
    __aicore__ inline void RunTurboPair(
        AscendC::GlobalTensor<ElementOutput> p0, AscendC::GlobalTensor<ElementInput> s0,
        AscendC::GlobalTensor<ElementOutput> p1, AscendC::GlobalTensor<ElementInput> s1,
        uint32_t slot0, uint32_t stateBase, bool first, Arch::CrossCoreFlag& qkReady,
        Arch::CrossCoreFlag& softmaxReady, uint32_t& smPing, float r110Shift = 0.0f,
        bool useGmAsGl = false, bool skipGmInit = false)
    {
#if V34_BATCH16_1DMA && V30_DUAL_Q && V30_SP_PANEL == 128
        RunTurboPair16<R110Mode>(p0, s0, p1, s1, slot0, stateBase, first, qkReady, softmaxReady, smPing,
                                 r110Shift, useGmAsGl, skipGmInit);
        return;
#endif
        (void)useGmAsGl;
        (void)skipGmInit;
        (void)r110Shift;
        static_assert(FA4_BF16_STATIC && FA4_BF16_STATE64 && FA4_BF16_SM_PIPE &&
                      FA4_BF16_S_BF16 && !FA4_BF16_VEC_V2 && V30_DUAL_Q_EARLY_SM &&
                      T016_KV_STACK == 1024 && T016_REDUCE_OPT && T016_SKIP_SCALE &&
                      T016_STRICT_MAX && T016_RESCALE_THRESH_X10 == 0 && !T020_FAST_EXP &&
                      !T016_FP16_SOFTMAX && !T016_SAGE_INT8 && !T019_CUBE_ROWSUM);
        static_assert(std::is_same_v<ElementInput, bfloat16_t> &&
                      std::is_same_v<ElementOutput, bfloat16_t> &&
                      LSE_MODE_ == LseModeT::NONE && !HAS_SOFTCAP_);
        using E = AscendC::HardEvent;
#if V33_LOCKSTEP_ROWSUM
        const auto fold = AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16);
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        const auto copy64 = AscendC::DataCopyParams(1, 8, 0, 0);
        auto rs1 = turboSum_;
        auto rs2 = turboSum_[1024U];
        auto rs3 = turboSum_[1152U];
        auto mx1 = tvUbTensor;
        auto mx2 = tvUbTensor[1024U];
        auto mx3 = tvUbTensor[1152U];
        auto gm0 = gmUbTensor[stateBase * 64U];
        auto gl0 = glUbTensor[stateBase * 64U];
        auto dm0 = dmUbTensor[slot0 * DM_SLOT_STRIDE];
#endif
        const uint32_t baseRow = AscendC::GetSubBlockIdx() * 64U;
        const uint32_t start = smPing & 1U;
        lastAllDmOne_ = false;
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(qkReady);
#endif
        TurboLoad(s0, baseRow, start);
        TurboLoad(s0, baseRow + 8U, start ^ 1U);

        for (uint32_t t = 0U; t < 16U; ++t) {
            const uint32_t pp = start ^ (t & 1U);
            const uint32_t off = pp * MAX_UB_S_ELEM_NUM;
            const uint32_t row = (t & 7U) * 8U;
            AscendC::WaitFlag<E::MTE2_V>(pp);
#if !V33_LOCKSTEP_ROWSUM
            ScaleS(off, 8U, 1024U);
            const uint32_t q = t >> 3U;
            const bool lastRow = row == 56U;
            SubCoreCompute<false>(t < 8U ? p0 : p1, LayoutOutput(8U, 1024U, 1024U), row,
                                  first, 0U, row == 0U, lastRow, 1024U, pp, slot0 + q, stateBase + q,
                                  false, false, true, true, baseRow + row);
            if (t < 14U) {
                const uint32_t next = t + 2U;
                TurboLoad(next < 8U ? s0 : s1, baseRow + (next & 7U) * 8U, pp);
            }
            if (lastRow) {
                CommitFullBf16State(slot0 + q, stateBase + q, first);
#if T019_XRAY_STAGE != 3
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
            }
#else
            const bool bridge = t == 8U;
            auto src = rm0UbTensor.template ReinterpretCast<bfloat16_t>()[off];
            AscendC::Cast<float, bfloat16_t, false>(lsUbTensor, src, AscendC::RoundMode::CAST_NONE,
                                                   uint64_t{0}, 128U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
#if V33_EARLY_S_RELEASE
            // Neither reductions nor the state update ever read src.
            AscendC::SetFlag<E::V_MTE2>(pp);
            if (t < 14U) {
                const uint32_t next = t + 2U;
                TurboLoad(next < 8U ? s0 : s1, baseRow + (next & 7U) * 8U, pp);
            }
#endif
            if (t != 0U) {
                AscendC::BlockReduceSum<float, false>(rs2, rs1, 16, 0, 1, 1, 8);
            }
            if (bridge && !first) {
                AscendC::Sub<float, false>(dm0, gm0, hmUbTensor, uint64_t{0}, 1, binary);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceMax<float, false>(mx1, lsUbTensor, 128, 0, 1, 1, 8);
            if (t != 0U) {
                AscendC::Add<float, false>(rs3, rs2, rs2[8U], uint64_t{0}, 1, fold);
            }
            if (bridge) {
                if (!first) {
                    AscendC::Exp<float, false>(dm0, dm0, uint64_t{0}, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                }
                AscendC::DataCopy(gm0, hmUbTensor, copy64);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::BlockReduceMax<float, false>(mx2, mx1, 16, 0, 1, 1, 8);
            if (t != 0U) {
                AscendC::BlockReduceSum<float, false>(llUbTensor[((t - 1U) & 7U) * 8U], rs3, 1, 0, 1, 1, 8);
            }
            if (bridge && !first) {
                AscendC::Mul<float, false>(gl0, dm0, gl0, uint64_t{0}, 1, binary);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Max<float, false>(mx3, mx2, mx2[8U], uint64_t{0}, 1, fold);
            if (bridge) {
                // ll[56..63] is ready now. Q1 cannot write ll[0..7] before t=9.
                if (first) {
                    AscendC::DataCopy(gl0, llUbTensor, copy64);
                } else {
                    AscendC::Add<float, false>(gl0, gl0, llUbTensor, uint64_t{0}, 1, binary);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (first) {
                AscendC::BlockReduceMax<float, false>(hmUbTensor[row], mx3, 1, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::BlockReduceMax<float, false>(lmUbTensor[row], mx3, 1, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t stateRow = (stateBase + (t >> 3U)) * 64U + row;
                AscendC::SetVectorMask<int8_t>(0ULL, 0xffULL);
                AscendC::Max<float, false>(hmUbTensor[row], lmUbTensor[row], gmUbTensor[stateRow],
                                           uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
            CalcExp(0U, 8U, 8U, 1024U, 1024U, row);
            AscendC::WaitFlag<E::MTE3_V>(pp);
            DownCastP(off, 8U, 1024U, 0U);
            AscendC::SetFlag<E::V_MTE3>(pp);
            AscendC::WaitFlag<E::V_MTE3>(pp);
            CopyPUbToGmPanel(t < 8U ? p0 : p1, baseRow + row, off, 8U);
            AscendC::SetFlag<E::MTE3_V>(pp);
#if T019_XRAY_STAGE != 3
            // PV reads P only. RescaleO runs on this AIV after the full pair returns.
            if (t == 7U || t == 15U) {
                Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
            }
#endif
            AscendC::BlockReduceSum<float, false>(rs1, lsUbTensor, 128, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();  // rs1 RAW and single-LS WAR before next Cast
#if !V33_EARLY_S_RELEASE
            AscendC::SetFlag<E::V_MTE2>(pp);
            if (t < 14U) {
                const uint32_t next = t + 2U;
                TurboLoad(next < 8U ? s0 : s1, baseRow + (next & 7U) * 8U, pp);
            }
#endif
#endif
        }
#if V33_LOCKSTEP_ROWSUM
        AscendC::BlockReduceSum<float, false>(rs2, rs1, 16, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(rs3, rs2, rs2[8U], uint64_t{0}, 1, fold);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(llUbTensor[56U], rs3, 1, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        CommitFullBf16State(slot0 + 1U, stateBase + 1U, first);
#endif
        smPing += 16U;
    }

#if defined(R103_TAIL_TURBO) && (R103_TAIL_TURBO >= 2) && V34_BATCH16_1DMA && V30_DUAL_Q && V30_SP_PANEL == 128
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
    __aicore__ inline void MaskKvOuterTailCols8(
        AscendC::LocalTensor<float>& ls, uint32_t nPanels, uint32_t lastW)
    {
        if (lastW >= 128U) {
            return;
        }
        auto tailP = ls[(nPanels - 1U) * 1024U];
        if (lastW >= 64U) {
            const uint64_t m = (~0ULL) << (lastW - 64U);
            AscendC::SetVectorMask<int8_t>(0ULL, m);
            AscendC::Duplicate<float, false>(tailP[64U], 0.0f, uint64_t{0}, 8, 1, 16);
        } else {
            const uint64_t m = (lastW == 0U) ? UINT64_MAX : ((~0ULL) << lastW);
            AscendC::SetVectorMask<int8_t>(0ULL, m);
            AscendC::Duplicate<float, false>(tailP, 0.0f, uint64_t{0}, 8, 1, 16);
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::Duplicate<float, false>(tailP[64U], 0.0f, uint64_t{0}, 8, 1, 16);
        }
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadKvOuterFast64(
        AscendC::LocalTensor<bfloat16_t>& dst, AscendC::GlobalTensor<ElementInput>& sBase,
        uint32_t q, uint32_t row, uint32_t nFull, bool hasRem64, const AscendC::DataCopyParams& loadFull)
    {
        if (nFull > 0U) {
            AscendC::DataCopy(dst, sBase[static_cast<uint64_t>(q) * 16384ULL + row * 128U], loadFull);
        }
        if (hasRem64) {
            AscendC::DataCopy(
                dst[nFull * 1024U],
                sBase[static_cast<uint64_t>(nFull) * 32768ULL + static_cast<uint64_t>(q) * 8192ULL + row * 64U],
                AscendC::DataCopyParams(1U, 32U, 0U, 0U));
        }
    }

    __aicore__ inline void StoreKvOuterFast64(
        AscendC::GlobalTensor<ElementOutput>& pBase, AscendC::LocalTensor<bfloat16_t>& src,
        uint32_t q, uint32_t row, uint32_t nFull, bool hasRem64, const AscendC::DataCopyParams& storeFull)
    {
        if (nFull > 0U) {
            AscendC::DataCopy(pBase[static_cast<uint64_t>(q) * 16384ULL + row * 128U], src, storeFull);
        }
        if (hasRem64) {
            AscendC::DataCopy(
                pBase[static_cast<uint64_t>(nFull) * 32768ULL + static_cast<uint64_t>(q) * 8192ULL + row * 64U],
                src[nFull * 1024U], AscendC::DataCopyParams(1U, 32U, 0U, 0U));
        }
    }

    __aicore__ inline void FinishKvOuterFast64Sum8(
        AscendC::LocalTensor<float>& out8, AscendC::LocalTensor<float>& sh8,
        AscendC::LocalTensor<float>& mx2, uint32_t nFull, bool hasRem64)
    {
        // Reduces sh8 (output of 1x BlockReduceSum(sh8, ls, reps8)) into 8 exact FP32 row sums in ~13 vector repeats!
        // ZERO SetVectorMask, ZERO Gather, ZERO 16-rep full-width Adds!
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        if (nFull == 6U) {
            AscendC::Add<float, false>(sh8, sh8, sh8[256U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sh8, sh8, sh8[512U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sh8, sh8, sh8[128U], uint64_t{0}, 2, binary);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (nFull >= 2U) {
            for (uint32_t p = 1U; p < nFull; ++p) {
                AscendC::Add<float, false>(sh8, sh8, sh8[p * 128U], uint64_t{0}, 2, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (nFull >= 1U) {
            // 8 rows x 16 partials -> 8 rows x 8 partials in 1 single vector repeat (no mask)!
            AscendC::Add<float, false>(mx2, sh8, sh8[8U], uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            if (hasRem64) {
                AscendC::Add<float, false>(mx2, mx2, sh8[nFull * 128U], uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::BlockReduceSum<float, false>(out8, mx2, 1, 0, 1, 1, 8);
        } else {
            AscendC::BlockReduceSum<float, false>(out8, sh8, 1, 0, 1, 1, 8);
        }
    }

    __aicore__ inline void ReduceKvOuterRowSum8(
        AscendC::LocalTensor<float>& out8, AscendC::LocalTensor<float>& ls,
        AscendC::LocalTensor<float>& sh8, AscendC::LocalTensor<float>& mx2, uint32_t nPanels)
    {
        const uint8_t reps8 = static_cast<uint8_t>(nPanels * 16U);
        AscendC::BlockReduceSum<float, false>(sh8, ls, reps8, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        FinishKvOuterFast64Sum8(out8, sh8, mx2, nPanels, false);
        AscendC::PipeBarrier<PIPE_V>();
    }

#if defined(R117_INTERLEAVE) && R117_INTERLEAVE
    __aicore__ inline void LoadIlv2Fast64(
        AscendC::LocalTensor<bfloat16_t>& dst, AscendC::GlobalTensor<ElementInput>& sBase,
        uint32_t row, uint32_t nFull, bool hasRem64, const AscendC::DataCopyParams& loadFull)
    {
        if (nFull > 0U) {
            AscendC::DataCopy(dst, sBase[row * 128U], loadFull);
        }
        if (hasRem64) {
            AscendC::DataCopy(
                dst[nFull * 1024U],
                sBase[static_cast<uint64_t>(nFull) * 16384ULL + row * 64U],
                AscendC::DataCopyParams(1U, 32U, 0U, 0U));
        }
    }

    __aicore__ inline void StoreIlv2Fast64(
        AscendC::GlobalTensor<ElementOutput>& pBase, AscendC::LocalTensor<bfloat16_t>& src,
        uint32_t row, uint32_t nFull, bool hasRem64, const AscendC::DataCopyParams& storeFull)
    {
        if (nFull > 0U) {
            AscendC::DataCopy(pBase[row * 128U], src, storeFull);
        }
        if (hasRem64) {
            AscendC::DataCopy(
                pBase[static_cast<uint64_t>(nFull) * 16384ULL + row * 64U],
                src[nFull * 1024U], AscendC::DataCopyParams(1U, 32U, 0U, 0U));
        }
    }

#if defined(R117_ILV_FA16) && R117_ILV_FA16
    __aicore__ inline void LoadIlv4Fast16(
        AscendC::LocalTensor<bfloat16_t>& dst, AscendC::GlobalTensor<ElementInput>& sBase,
        uint32_t row, const AscendC::DataCopyParams& loadFull16)
    {
        AscendC::DataCopy(dst, sBase[row * 128U], loadFull16);
        AscendC::DataCopy(
            dst[12288U],
            sBase[6ULL * 16384ULL + row * 64U],
            AscendC::DataCopyParams(1U, 64U, 0U, 0U));
    }

    __aicore__ inline void StoreIlv4Fast16(
        AscendC::GlobalTensor<ElementOutput>& pBase, AscendC::LocalTensor<bfloat16_t>& src,
        uint32_t row, const AscendC::DataCopyParams& storeFull16)
    {
        AscendC::DataCopy(pBase[row * 128U], src, storeFull16);
        AscendC::DataCopy(
            pBase[6ULL * 16384ULL + row * 64U],
            src[12288U],
            AscendC::DataCopyParams(1U, 64U, 0U, 0U));
    }

    __aicore__ inline void FinishKvOuterFast64Sum16(
        AscendC::LocalTensor<float>& out16, AscendC::LocalTensor<float>& sh,
        AscendC::LocalTensor<float>& mx)
    {
        // Bit-for-bit identical FP32 reduction tree to FinishKvOuterFast64Sum8 for 16 rows x 832 cols!
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        AscendC::Add<float, false>(sh, sh, sh[512U], uint64_t{0}, 8U, binary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(sh, sh, sh[1024U], uint64_t{0}, 8U, binary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(sh, sh, sh[256U], uint64_t{0}, 4U, binary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(mx, sh, sh[8U], uint64_t{0}, 2U,
                                   AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(mx, mx, sh[1536U], uint64_t{0}, 2U, binary);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(out16, mx, 2U, 0, 1, 1, 8);
    }
#endif

    template <uint32_t R110Mode>
    __aicore__ __attribute__((noinline)) void RunIlv2Softmax128BF16(
        AscendC::GlobalTensor<ElementOutput> pBase, AscendC::GlobalTensor<ElementInput> sBase,
        AscendC::GlobalTensor<float> gLSlot, uint32_t qRow0, uint32_t rows0,
        uint32_t myCols, Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& softmaxReady,
        float r110Shift = 0.0f)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementInput, bfloat16_t> && std::is_same_v<ElementOutput, bfloat16_t>);
        const uint32_t nFull = myCols / 128U;
        const uint32_t rem = myCols - nFull * 128U;
        const bool isFast64 = (rem == 0U || rem == 64U);
        const bool hasRem64 = (rem == 64U);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const uint32_t lastW = myCols - (nPanels - 1U) * 128U;
        const uint8_t repsFast = static_cast<uint8_t>((myCols * 8U) / 64U);
        const uint8_t reps8 = static_cast<uint8_t>(nPanels * 16U);
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t baseRow = subIdx * 64U;
        const auto un = AscendC::UnaryRepeatParams(1, 1, 8, 8);
        const auto loadFull = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 64U, 960U, 0U);
        const auto storeFull = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 64U, 0U, 960U);
        const auto loadP = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 64U, 960U, 0U);
        const auto storeP = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 64U, 0U, 960U);
        const auto copy64 = AscendC::DataCopyParams(1, 8, 0, 0);

        auto ls0 = lsUbTensor;
        auto ls1 = lpUbTensor.template ReinterpretCast<float>();
        auto p0Ub = turboP0_;
        auto p1Ub = lsUbTensor[8256U].template ReinterpretCast<bfloat16_t>();
        auto s0Ub = rm0UbTensor.template ReinterpretCast<bfloat16_t>();
        auto s1Ub = rm1UbTensor.template ReinterpretCast<bfloat16_t>();
        auto sh8_0 = tvUbTensor;
        auto sh8_1 = tvUbTensor[1024U];
        auto glOut0 = glUbTensor[0U];

        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID1);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(qkReady);
#else
        (void)qkReady;
#endif
#if defined(R117_ILV_FA16) && (R117_ILV_FA16 == 1)
        if (rows0 == 128U && nFull == 6U && hasRem64) {
            // TRUE 16-ROW SOFTMAX MODE 1: Single-FP32 (53248B) + Double-S/P (178.5 KiB UB, BG-staggered)
            constexpr uint8_t REPS16 = 208U;
            const auto loadFull16 = AscendC::DataCopyParams(6U, 128U, 896U, 0U);
            const auto storeFull16 = AscendC::DataCopyParams(6U, 128U, 0U, 896U);

            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            LoadIlv4Fast16(fa16S0_, sBase, baseRow, loadFull16);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
            LoadIlv4Fast16(fa16S1_, sBase, baseRow + 16U, loadFull16);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

            for (uint32_t g = 0U; g < 4U; ++g) {
                const uint32_t row16 = g * 16U;
                const bool odd = (g & 1U) != 0U;
                auto sUb = odd ? fa16S1_ : fa16S0_;
                auto pUb = odd ? fa16P1_ : fa16P0_;

                if (!odd) {
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                }
                AscendC::Cast<float, bfloat16_t, false>(fa16Ls0_, sUb, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                if (!odd) {
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    if (g < 2U) {
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                        LoadIlv4Fast16(fa16S0_, sBase, baseRow + (g + 2U) * 16U, loadFull16);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    }
                } else {
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                    if (g < 2U) {
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                        LoadIlv4Fast16(fa16S1_, sBase, baseRow + (g + 2U) * 16U, loadFull16);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(fa16Ls0_, fa16Ls0_, -r110Shift, uint64_t{0}, REPS16, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(fa16Ls0_, fa16Ls0_, uint64_t{0}, REPS16, un);
                AscendC::PipeBarrier<PIPE_V>();

                if (!odd) {
                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                    AscendC::Cast<bfloat16_t, float, false>(pUb, fa16Ls0_, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                    StoreIlv4Fast16(pBase, pUb, baseRow + row16, storeFull16);
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                    AscendC::Cast<bfloat16_t, float, false>(pUb, fa16Ls0_, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                    StoreIlv4Fast16(pBase, pUb, baseRow + row16, storeFull16);
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
                }

                // Overlap FP32 BlockReduceSum + FinishSum16 in PIPE_V with MTE3 P store!
                AscendC::BlockReduceSum<float, false>(fa16Sh_, fa16Ls0_, REPS16, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                auto dstGl = fa16Gl_[row16];
                FinishKvOuterFast64Sum16(dstGl, fa16Sh_, fa16Mx_);
                AscendC::PipeBarrier<PIPE_V>();
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gLSlot[qRow0 + baseRow], fa16Gl_, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        } else
#elif defined(R117_ILV_FA16) && (R117_ILV_FA16 == 2)
        if (rows0 == 128U && nFull == 6U && hasRem64) {
            // TRUE 16-ROW SOFTMAX MODE 2: Dual-FP32 (106496B) + Single-S + Double-P (194560 B = 190 KiB UB, BG-staggered)
            // Overlaps Exp(curLs) + Cast(nxtLs, s0Ub16) with ZERO PipeBarrier between them!
            constexpr uint8_t REPS16 = 208U;
            const auto loadFull16 = AscendC::DataCopyParams(6U, 128U, 896U, 0U);
            const auto storeFull16 = AscendC::DataCopyParams(6U, 128U, 0U, 896U);

            // Prime g=0 into fa16Ls0_ and prefetch g=1 into fa16S0_!
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            LoadIlv4Fast16(fa16S0_, sBase, baseRow, loadFull16);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::Cast<float, bfloat16_t, false>(fa16Ls0_, fa16S0_, AscendC::RoundMode::CAST_NONE,
                                                    uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            LoadIlv4Fast16(fa16S0_, sBase, baseRow + 16U, loadFull16);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint32_t g = 0U; g < 4U; ++g) {
                const uint32_t row16 = g * 16U;
                const bool odd = (g & 1U) != 0U;
                auto curLs = odd ? fa16Ls1_ : fa16Ls0_;
                auto nxtLs = odd ? fa16Ls0_ : fa16Ls1_;
                auto pUb = odd ? fa16P1_ : fa16P0_;

                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(curLs, curLs, -r110Shift, uint64_t{0}, REPS16, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(curLs, curLs, uint64_t{0}, REPS16, un);
                if (g < 3U) {
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::Cast<float, bfloat16_t, false>(nxtLs, fa16S0_, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    if (g < 2U) {
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                        LoadIlv4Fast16(fa16S0_, sBase, baseRow + (g + 2U) * 16U, loadFull16);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();

                if (!odd) {
                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                    AscendC::Cast<bfloat16_t, float, false>(pUb, curLs, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                    StoreIlv4Fast16(pBase, pUb, baseRow + row16, storeFull16);
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                    AscendC::Cast<bfloat16_t, float, false>(pUb, curLs, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, REPS16, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                    StoreIlv4Fast16(pBase, pUb, baseRow + row16, storeFull16);
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
                }

                AscendC::BlockReduceSum<float, false>(fa16Sh_, curLs, REPS16, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                auto dstGl = fa16Gl_[row16];
                FinishKvOuterFast64Sum16(dstGl, fa16Sh_, fa16Mx_);
                AscendC::PipeBarrier<PIPE_V>();
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gLSlot[qRow0 + baseRow], fa16Gl_, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        } else
#endif
        if (rows0 == 128U && isFast64) {
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            LoadIlv2Fast64(s0Ub, sBase, baseRow, nFull, hasRem64, loadFull);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
            LoadIlv2Fast64(s1Ub, sBase, baseRow + 8U, nFull, hasRem64, loadFull);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

            for (uint32_t g = 0U; g < 4U; ++g) {
                const uint32_t row16 = g * 16U;
                const uint32_t prevRow16 = (g - 1U) * 16U;

                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                if (g < 3U) {
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    LoadIlv2Fast64(s0Ub, sBase, baseRow + (g + 1U) * 16U, nFull, hasRem64, loadFull);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                }
                if (g > 0U) {
                    auto dstPrev1 = glOut0[prevRow16 + 8U];
                    FinishKvOuterFast64Sum8(dstPrev1, sh8_1, turboMx2_, nFull, hasRem64);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls0, ls0, -r110Shift, uint64_t{0}, repsFast, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, repsFast, un);
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                if (g < 3U) {
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                    LoadIlv2Fast64(s1Ub, sBase, baseRow + (g + 1U) * 16U + 8U, nFull, hasRem64, loadFull);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls1, ls1, -r110Shift, uint64_t{0}, repsFast, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                StoreIlv2Fast64(pBase, p0Ub, baseRow + row16, nFull, hasRem64, storeFull);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, repsFast, un);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(sh8_0, ls0, repsFast, 0, 1, 1, 8);

                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::Cast<bfloat16_t, float, false>(p1Ub, ls1, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                StoreIlv2Fast64(pBase, p1Ub, baseRow + row16 + 8U, nFull, hasRem64, storeFull);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::PipeBarrier<PIPE_V>();
                auto dstGl0 = glOut0[row16];
                FinishKvOuterFast64Sum8(dstGl0, sh8_0, turboMx2_, nFull, hasRem64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(sh8_1, ls1, repsFast, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }
            auto dstLast1 = glOut0[56U];
            FinishKvOuterFast64Sum8(dstLast1, sh8_1, turboMx2_, nFull, hasRem64);
            AscendC::PipeBarrier<PIPE_V>();
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gLSlot[qRow0 + baseRow], glOut0, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
#if defined(R117_ILV_MASKED_TAIL) && R117_ILV_MASKED_TAIL
        } else if (rows0 == 128U && nPanels <= 7U) {
            // Core-19 non-64 tail ping-pong path (myCols % 64 != 0, never touches FA16 UB views -> 0 PIPE_ALL!).
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(s0Ub, sBase[baseRow * 128U], loadP);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
            AscendC::DataCopy(s1Ub, sBase[(baseRow + 8U) * 128U], loadP);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

            for (uint32_t g = 0U; g < 4U; ++g) {
                const uint32_t row16 = g * 16U;

                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                if (g < 3U) {
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    AscendC::DataCopy(s0Ub, sBase[(baseRow + (g + 1U) * 16U) * 128U], loadP);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                }
                AscendC::PipeBarrier<PIPE_V>();
                MaskKvOuterTailCols8(ls0, nPanels, lastW);
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls0, ls0, -r110Shift, uint64_t{0}, reps8, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, reps8, un);
                AscendC::PipeBarrier<PIPE_V>();
                MaskKvOuterTailCols8(ls0, nPanels, lastW);

                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(pBase[(baseRow + row16) * 128U], p0Ub, storeP);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                if (g < 3U) {
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(s1Ub, sBase[(baseRow + (g + 1U) * 16U + 8U) * 128U], loadP);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                MaskKvOuterTailCols8(ls1, nPanels, lastW);
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls1, ls1, -r110Shift, uint64_t{0}, reps8, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, reps8, un);
                AscendC::PipeBarrier<PIPE_V>();
                MaskKvOuterTailCols8(ls1, nPanels, lastW);

                auto dstGl0 = glOut0[row16];
                ReduceKvOuterRowSum8(dstGl0, ls0, sh8_0, turboMx2_, nPanels);

                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::Cast<bfloat16_t, float, false>(p1Ub, ls1, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(pBase[(baseRow + row16 + 8U) * 128U], p1Ub, storeP);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);

                auto dstGl1 = glOut0[row16 + 8U];
                ReduceKvOuterRowSum8(dstGl1, ls1, sh8_1, turboMx2_, nPanels);
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gLSlot[qRow0 + baseRow], glOut0, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
#endif
        } else {
#if defined(R117_ILV_FA16) && R117_ILV_FA16
            // Drain any in-flight FA16 MTE3 P stores before slow-path reuses overlapping UB views (runs <=1x/head!).
            AscendC::PipeBarrier<PIPE_ALL>();
#endif
            const uint32_t rCnt = (rows0 > baseRow) ? AscendC::Std::min(64U, rows0 - baseRow) : 0U;
            if (rCnt > 0U) {
                AscendC::Duplicate<float, false>(glOut0, 0.0f, uint64_t{0}, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t nR8 = CeilDiv(rCnt, 8U);
                const uint8_t curReps = isFast64 ? repsFast : reps8;
                for (uint32_t rg = 0U; rg < nR8; ++rg) {
                    const uint32_t rLoc = rg * 8U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    if (isFast64) {
                        LoadIlv2Fast64(s0Ub, sBase, baseRow + rLoc, nFull, hasRem64, loadFull);
                    } else {
                        AscendC::DataCopy(s0Ub, sBase[(baseRow + rLoc) * 128U], loadP);
                    }
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    AscendC::PipeBarrier<PIPE_V>();
                    if constexpr (R110Mode == 2U) {
                        AscendC::Adds<float, false>(ls0, ls0, -r110Shift, uint64_t{0}, curReps, un);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, curReps, un);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (!isFast64) {
                        MaskKvOuterTailCols8(ls0, nPanels, lastW);
                    }
                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                    AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                    if (isFast64) {
                        StoreIlv2Fast64(pBase, p0Ub, baseRow + rLoc, nFull, hasRem64, storeFull);
                    } else {
                        AscendC::DataCopy(pBase[(baseRow + rLoc) * 128U], p0Ub, storeP);
                    }
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

                    auto dstGl = glOut0[rLoc];
                    if (isFast64) {
                        AscendC::BlockReduceSum<float, false>(sh8_0, ls0, curReps, 0, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        FinishKvOuterFast64Sum8(dstGl, sh8_0, turboMx2_, nFull, hasRem64);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        ReduceKvOuterRowSum8(dstGl, ls0, sh8_0, turboMx2_, nPanels);
                    }
                }
                if (rCnt < 64U) {
                    const uint64_t deadM = (~0ULL) << rCnt;
                    AscendC::SetVectorMask<int8_t>(0ULL, deadM);
                    AscendC::Duplicate<float, false>(glOut0, 0.0f, uint64_t{0}, 1, 1, 8);
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            if (rCnt > 0U) {
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
                AscendC::DataCopy(gLSlot[qRow0 + baseRow], glOut0, copy64);
            }
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
#if defined(R117_ILV_FA16) && (R117_ILV_FA16 == 2)
            // Drain else-path MTE3 (p0Ub/glOut0 at [177920..193280)) before next tile's MTE2 loads fa16S0_ ([160000..186624))!
            AscendC::PipeBarrier<PIPE_ALL>();
#endif
        }
        (void)r110Shift;
    }
#endif

    template <uint32_t R110Mode>
    __aicore__ __attribute__((noinline)) void RunKvOuterSoftmaxBF16(
        AscendC::GlobalTensor<ElementOutput> pBase, AscendC::GlobalTensor<ElementInput> sBase,
        AscendC::GlobalTensor<float> gLSlot, uint32_t qRow0, uint32_t rows0, bool hasQ1,
        uint32_t myCols, Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& softmaxReady,
        float r110Shift = 0.0f)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementInput, bfloat16_t> && std::is_same_v<ElementOutput, bfloat16_t>);
        const uint32_t nFull = myCols / 128U;
        const uint32_t rem = myCols - nFull * 128U;
        const bool isFast64 = (rem == 0U || rem == 64U);
        const bool hasRem64 = (rem == 64U);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const uint32_t lastW = myCols - (nPanels - 1U) * 128U;
        const uint8_t repsFast = static_cast<uint8_t>((myCols * 8U) / 64U);  // 104 for myCols=832 (ZERO dead cols!)
        const uint8_t reps8 = static_cast<uint8_t>(nPanels * 16U);          // <= 112 for Core-19 non-64 tail
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t baseRow = subIdx * 64U;
        const auto un = AscendC::UnaryRepeatParams(1, 1, 8, 8);
        const auto loadFull = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 64U, 1984U, 0U);
        const auto storeFull = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 64U, 0U, 1984U);
        const auto loadP = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 64U, 1984U, 0U);
        const auto storeP = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 64U, 0U, 1984U);
        const auto copy64 = AscendC::DataCopyParams(1, 8, 0, 0);

        auto ls0 = lsUbTensor;
        auto ls1 = lpUbTensor.template ReinterpretCast<float>();
        // Double-buffered BF16 P staging (100% UB Bank-Group disjoint!):
        // p0Ub=turboP0_ (179968B, BG8..15 vs ls0 0B BG0..7), p1Ub=lsUbTensor[8256] (33024B, BG8..15 vs ls1 65536B BG0..7)!
        auto p0Ub = turboP0_;
        auto p1Ub = lsUbTensor[8256U].template ReinterpretCast<bfloat16_t>();
        auto s0Ub = rm0UbTensor.template ReinterpretCast<bfloat16_t>();
        auto s1Ub = rm1UbTensor.template ReinterpretCast<bfloat16_t>();
        auto sh8_0 = tvUbTensor;
        auto sh8_1 = tvUbTensor[1024U];
        auto glOut0 = glUbTensor[0U];
        auto glOut1 = glUbTensor[64U];

        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        // Drain any prior gLSlot MTE3 atomic store before overwriting glOut0/glOut1!
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID1);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(qkReady);
#else
        (void)qkReady;
#endif
        if (hasQ1 && isFast64) {
            // V2 ULTRA-FAST 16-row interleaved double-buffered pipeline (100% of Cores 0..18 on 4K!):
            // ZERO dead columns (104 reps vs 112), ZERO MaskKvOuterTailCols8, ZERO MTE3_V stalls!
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            LoadKvOuterFast64(s0Ub, sBase, 0U, baseRow, nFull, hasRem64, loadFull);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
            LoadKvOuterFast64(s1Ub, sBase, 0U, baseRow + 8U, nFull, hasRem64, loadFull);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

            for (uint32_t g = 0U; g < 8U; ++g) {
                const uint32_t q = g >> 2U;
                const uint32_t row16 = (g & 3U) * 16U;
                const uint32_t prevQ = (g - 1U) >> 2U;
                const uint32_t prevRow16 = ((g - 1U) & 3U) * 16U;
                auto curGl = (q == 0U) ? glOut0 : glOut1;
                auto prevGl = (prevQ == 0U) ? glOut0 : glOut1;

                // Step 1: Cast(s0Ub -> ls0) + prefetch next s0Ub || finish prev Half-1 RowSum!
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                if (g < 7U) {
                    const uint32_t ng = g + 1U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    LoadKvOuterFast64(s0Ub, sBase, ng >> 2U, baseRow + (ng & 3U) * 16U, nFull, hasRem64, loadFull);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                }
                if (g > 0U) {
                    auto dstPrev1 = prevGl[prevRow16 + 8U];
                    FinishKvOuterFast64Sum8(dstPrev1, sh8_1, turboMx2_, nFull, hasRem64);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls0, ls0, -r110Shift, uint64_t{0}, repsFast, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Step 2: Exp(ls0) || Cast(s1Ub -> ls1) + prefetch next s1Ub (100% disjoint UB!)
                AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, repsFast, un);
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                if (g < 7U) {
                    const uint32_t ng = g + 1U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                    LoadKvOuterFast64(s1Ub, sBase, ng >> 2U, baseRow + (ng & 3U) * 16U + 8U, nFull, hasRem64, loadFull);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls1, ls1, -r110Shift, uint64_t{0}, repsFast, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                // Step 3: Cast(ls0 -> p0Ub) + Store(p0Ub, EV0) || Exp(ls1) + BF16-RowSum(ls0) + BRedSum(ls0 -> sh8_0)!
                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                StoreKvOuterFast64(pBase, p0Ub, q, baseRow + row16, nFull, hasRem64, storeFull);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, repsFast, un);
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<float, bfloat16_t, false>(ls0, p0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
#endif
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(sh8_0, ls0, repsFast, 0, 1, 1, 8);

                // Step 4: Cast(ls1 -> p1Ub) + Store(p1Ub, EV2 — ZERO stall on p0Ub!) || BF16-RowSum(ls1) + BRedSum(ls1 -> sh8_1) + Finish(sh8_0 -> curGl[row16])!
                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::Cast<bfloat16_t, float, false>(p1Ub, ls1, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                StoreKvOuterFast64(pBase, p1Ub, q, baseRow + row16 + 8U, nFull, hasRem64, storeFull);
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::PipeBarrier<PIPE_V>();
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::Cast<float, bfloat16_t, false>(ls1, p1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
#endif
                auto dstGl0 = curGl[row16];
                FinishKvOuterFast64Sum8(dstGl0, sh8_0, turboMx2_, nFull, hasRem64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceSum<float, false>(sh8_1, ls1, repsFast, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
            }
            // Finish final g=7 Half-1 RowSum into glOut1[56..63]
            auto dstLast1 = glOut1[56U];
            FinishKvOuterFast64Sum8(dstLast1, sh8_1, turboMx2_, nFull, hasRem64);
            AscendC::PipeBarrier<PIPE_V>();
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gLSlot[qRow0 + baseRow], glOut0, copy64);
            AscendC::DataCopy(gLSlot[qRow0 + 128U + baseRow], glOut1, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        } else if (hasQ1) {
            // Core-19 non-64 tail path (myCols % 64 != 0, finishes ~24% earlier than Cores 0..18!)
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(s0Ub, sBase[baseRow * 128U], loadP);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
            AscendC::DataCopy(s1Ub, sBase[(baseRow + 8U) * 128U], loadP);
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

            for (uint32_t g = 0U; g < 8U; ++g) {
                const uint32_t q = g >> 2U;
                const uint32_t row16 = (g & 3U) * 16U;
                const uint64_t qOff = static_cast<uint64_t>(q) * 16384ULL;
                auto curGl = (q == 0U) ? glOut0 : glOut1;

                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                if (g < 7U) {
                    const uint32_t ng = g + 1U;
                    const uint64_t nqOff = static_cast<uint64_t>(ng >> 2U) * 16384ULL;
                    const uint32_t nRow = baseRow + (ng & 3U) * 16U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    AscendC::DataCopy(s0Ub, sBase[nqOff + nRow * 128U], loadP);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls0, ls0, -r110Shift, uint64_t{0}, reps8, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, reps8, un);
                AscendC::PipeBarrier<PIPE_V>();
                MaskKvOuterTailCols8(ls0, nPanels, lastW);

                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(pBase[qOff + (baseRow + row16) * 128U], p0Ub, storeP);
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<float, bfloat16_t, false>(ls0, p0Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::PipeBarrier<PIPE_V>();
#endif
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                if (g < 7U) {
                    const uint32_t ng = g + 1U;
                    const uint64_t nqOff = static_cast<uint64_t>(ng >> 2U) * 16384ULL;
                    const uint32_t nRow = baseRow + (ng & 3U) * 16U + 8U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(s1Ub, sBase[nqOff + nRow * 128U], loadP);
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (R110Mode == 2U) {
                    AscendC::Adds<float, false>(ls1, ls1, -r110Shift, uint64_t{0}, reps8, un);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, reps8, un);
                AscendC::PipeBarrier<PIPE_V>();
                MaskKvOuterTailCols8(ls1, nPanels, lastW);

                auto dstGl0 = curGl[row16];
                ReduceKvOuterRowSum8(dstGl0, ls0, sh8_0, turboMx2_, nPanels);

                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::Cast<bfloat16_t, float, false>(p1Ub, ls1, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(pBase[qOff + (baseRow + row16 + 8U) * 128U], p1Ub, storeP);
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<float, bfloat16_t, false>(ls1, p1Ub, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::PipeBarrier<PIPE_V>();
#endif
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);

                auto dstGl1 = curGl[row16 + 8U];
                ReduceKvOuterRowSum8(dstGl1, ls1, sh8_1, turboMx2_, nPanels);
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gLSlot[qRow0 + baseRow], glOut0, copy64);
            AscendC::DataCopy(gLSlot[qRow0 + 128U + baseRow], glOut1, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        } else {
            // Single-Q tail (rows0 = 1..128, e.g., 42..120)
            const uint32_t rCnt = (rows0 > baseRow) ? AscendC::Std::min(64U, rows0 - baseRow) : 0U;
            if (rCnt > 0U) {
                AscendC::Duplicate<float, false>(glOut0, 0.0f, uint64_t{0}, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t nR8 = CeilDiv(rCnt, 8U);
                const uint8_t curReps = isFast64 ? repsFast : reps8;
                for (uint32_t rg = 0U; rg < nR8; ++rg) {
                    const uint32_t rLoc = rg * 8U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    if (isFast64) {
                        LoadKvOuterFast64(s0Ub, sBase, 0U, baseRow + rLoc, nFull, hasRem64, loadFull);
                    } else {
                        AscendC::DataCopy(s0Ub, sBase[(baseRow + rLoc) * 128U], loadP);
                    }
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    AscendC::PipeBarrier<PIPE_V>();
                    if constexpr (R110Mode == 2U) {
                        AscendC::Adds<float, false>(ls0, ls0, -r110Shift, uint64_t{0}, curReps, un);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, curReps, un);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (!isFast64) {
                        MaskKvOuterTailCols8(ls0, nPanels, lastW);
                    }

                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                    AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                    if (isFast64) {
                        StoreKvOuterFast64(pBase, p0Ub, 0U, baseRow + rLoc, nFull, hasRem64, storeFull);
                    } else {
                        AscendC::DataCopy(pBase[(baseRow + rLoc) * 128U], p0Ub, storeP);
                    }
#if defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast<float, bfloat16_t, false>(ls0, p0Ub, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::PipeBarrier<PIPE_V>();
#endif
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

                    auto dstGl = glOut0[rLoc];
                    if (isFast64) {
                        AscendC::BlockReduceSum<float, false>(sh8_0, ls0, curReps, 0, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        FinishKvOuterFast64Sum8(dstGl, sh8_0, turboMx2_, nFull, hasRem64);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        ReduceKvOuterRowSum8(dstGl, ls0, sh8_0, turboMx2_, nPanels);
                    }
                }
                if (rCnt < 64U) {
                    const uint64_t deadM = (~0ULL) << rCnt;
                    AscendC::SetVectorMask<int8_t>(0ULL, deadM);
                    AscendC::Duplicate<float, false>(glOut0, 0.0f, uint64_t{0}, 1, 1, 8);
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#endif
            if (rCnt > 0U) {
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
                AscendC::DataCopy(gLSlot[qRow0 + baseRow], glOut0, copy64);
            }
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        }
        (void)r110Shift;
    }


#if defined(R117_STABLE_KV_PIN) && R117_STABLE_KV_PIN
    __aicore__ inline void MaskKvOuterTailCols8Val(
        AscendC::LocalTensor<float>& ls, uint32_t nPanels, uint32_t lastW, float fillVal)
    {
        if (lastW >= 128U) {
            return;
        }
        auto tailP = ls[(nPanels - 1U) * 1024U];
        if (lastW >= 64U) {
            const uint64_t m = (~0ULL) << (lastW - 64U);
            AscendC::SetVectorMask<int8_t>(0ULL, m);
            AscendC::Duplicate<float, false>(tailP[64U], fillVal, uint64_t{0}, 8, 1, 16);
        } else {
            const uint64_t m = (lastW == 0U) ? UINT64_MAX : ((~0ULL) << lastW);
            AscendC::SetVectorMask<int8_t>(0ULL, m);
            AscendC::Duplicate<float, false>(tailP, fillVal, uint64_t{0}, 8, 1, 16);
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::Duplicate<float, false>(tailP[64U], fillVal, uint64_t{0}, 8, 1, 16);
        }
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FinishKvOuterFast64Max8(
        AscendC::LocalTensor<float>& out8, AscendC::LocalTensor<float>& sh8,
        AscendC::LocalTensor<float>& mx2, uint32_t nFull, bool hasRem64)
    {
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        if (nFull == 6U) {
            AscendC::Max<float, false>(sh8, sh8, sh8[256U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(sh8, sh8, sh8[512U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(sh8, sh8, sh8[128U], uint64_t{0}, 2, binary);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (nFull >= 2U) {
            for (uint32_t p = 1U; p < nFull; ++p) {
                AscendC::Max<float, false>(sh8, sh8, sh8[p * 128U], uint64_t{0}, 2, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (nFull >= 1U) {
            AscendC::Max<float, false>(mx2, sh8, sh8[8U], uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            if (hasRem64) {
                AscendC::Max<float, false>(mx2, mx2, sh8[nFull * 128U], uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::BlockReduceMax<float, false>(out8, mx2, 1, 0, 1, 1, 8);
        } else {
            AscendC::BlockReduceMax<float, false>(out8, sh8, 1, 0, 1, 1, 8);
        }
    }

    __aicore__ inline void FinishKvOuterFast64Max8Pair(
        AscendC::LocalTensor<float>& out0, AscendC::LocalTensor<float>& sh0,
        AscendC::LocalTensor<float>& out1, AscendC::LocalTensor<float>& sh1,
        AscendC::LocalTensor<float>& mx2, uint32_t nFull, bool hasRem64)
    {
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        auto mx2_0 = mx2[0U];
        auto mx2_1 = mx2[64U];
        if (nFull == 6U) {
            AscendC::Max<float, false>(sh0, sh0, sh0[256U], uint64_t{0}, 4, binary);
            AscendC::Max<float, false>(sh1, sh1, sh1[256U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(sh0, sh0, sh0[512U], uint64_t{0}, 4, binary);
            AscendC::Max<float, false>(sh1, sh1, sh1[512U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(sh0, sh0, sh0[128U], uint64_t{0}, 2, binary);
            AscendC::Max<float, false>(sh1, sh1, sh1[128U], uint64_t{0}, 2, binary);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (nFull >= 2U) {
            for (uint32_t p = 1U; p < nFull; ++p) {
                AscendC::Max<float, false>(sh0, sh0, sh0[p * 128U], uint64_t{0}, 2, binary);
                AscendC::Max<float, false>(sh1, sh1, sh1[p * 128U], uint64_t{0}, 2, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (nFull >= 1U) {
            const auto strided2 = AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16);
            AscendC::Max<float, false>(mx2_0, sh0, sh0[8U], uint64_t{0}, 1, strided2);
            AscendC::Max<float, false>(mx2_1, sh1, sh1[8U], uint64_t{0}, 1, strided2);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasRem64) {
                AscendC::Max<float, false>(mx2_0, mx2_0, sh0[nFull * 128U], uint64_t{0}, 1, binary);
                AscendC::Max<float, false>(mx2_1, mx2_1, sh1[nFull * 128U], uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::BlockReduceMax<float, false>(out0, mx2_0, 1, 0, 1, 1, 8);
            AscendC::BlockReduceMax<float, false>(out1, mx2_1, 1, 0, 1, 1, 8);
        } else {
            AscendC::BlockReduceMax<float, false>(out0, sh0, 1, 0, 1, 1, 8);
            AscendC::BlockReduceMax<float, false>(out1, sh1, 1, 0, 1, 1, 8);
        }
    }

    __aicore__ inline void FinishKvOuterFast64Sum8Pair(
        AscendC::LocalTensor<float>& out0, AscendC::LocalTensor<float>& sh0,
        AscendC::LocalTensor<float>& out1, AscendC::LocalTensor<float>& sh1,
        AscendC::LocalTensor<float>& mx2, uint32_t nFull, bool hasRem64)
    {
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        auto mx2_0 = mx2[0U];
        auto mx2_1 = mx2[64U];
        if (nFull == 6U) {
            AscendC::Add<float, false>(sh0, sh0, sh0[256U], uint64_t{0}, 4, binary);
            AscendC::Add<float, false>(sh1, sh1, sh1[256U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sh0, sh0, sh0[512U], uint64_t{0}, 4, binary);
            AscendC::Add<float, false>(sh1, sh1, sh1[512U], uint64_t{0}, 4, binary);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sh0, sh0, sh0[128U], uint64_t{0}, 2, binary);
            AscendC::Add<float, false>(sh1, sh1, sh1[128U], uint64_t{0}, 2, binary);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (nFull >= 2U) {
            for (uint32_t p = 1U; p < nFull; ++p) {
                AscendC::Add<float, false>(sh0, sh0, sh0[p * 128U], uint64_t{0}, 2, binary);
                AscendC::Add<float, false>(sh1, sh1, sh1[p * 128U], uint64_t{0}, 2, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (nFull >= 1U) {
            const auto strided2 = AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16);
            AscendC::Add<float, false>(mx2_0, sh0, sh0[8U], uint64_t{0}, 1, strided2);
            AscendC::Add<float, false>(mx2_1, sh1, sh1[8U], uint64_t{0}, 1, strided2);
            AscendC::PipeBarrier<PIPE_V>();
            if (hasRem64) {
                AscendC::Add<float, false>(mx2_0, mx2_0, sh0[nFull * 128U], uint64_t{0}, 1, binary);
                AscendC::Add<float, false>(mx2_1, mx2_1, sh1[nFull * 128U], uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::BlockReduceSum<float, false>(out0, mx2_0, 1, 0, 1, 1, 8);
            AscendC::BlockReduceSum<float, false>(out1, mx2_1, 1, 0, 1, 1, 8);
        } else {
            AscendC::BlockReduceSum<float, false>(out0, sh0, 1, 0, 1, 1, 8);
            AscendC::BlockReduceSum<float, false>(out1, sh1, 1, 0, 1, 1, 8);
        }
    }

    __aicore__ inline void SubKvOuterBroadcast8(
        AscendC::LocalTensor<float>& ls, AscendC::LocalTensor<float>& m8,
        uint32_t nFull, bool hasRem64, bool isFast64, uint32_t nPanels)
    {
        auto brcU = turboBrc_.template ReinterpretCast<uint32_t>();
        auto mU = m8.template ReinterpretCast<uint32_t>();
        // Expand 8 row maxima into 16 blocks [m0*8, m0*8, m1*8, m1*8, ..., m7*8, m7*8] (128 floats in turboBrc_)
        AscendC::Brcb(brcU, mU, 1, AscendC::BrcbRepeatParams(2, 16));
        AscendC::Brcb(brcU[8U], mU, 1, AscendC::BrcbRepeatParams(2, 16));
        AscendC::PipeBarrier<PIPE_V>();

        const auto sub128 = AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1);
        const uint32_t n128 = isFast64 ? nFull : nPanels;
        if (n128 == 6U) {
            AscendC::Sub<float, false>(ls[0U], ls[0U], turboBrc_, uint64_t{0}, 16U, sub128);
            AscendC::Sub<float, false>(ls[1024U], ls[1024U], turboBrc_, uint64_t{0}, 16U, sub128);
            AscendC::Sub<float, false>(ls[2048U], ls[2048U], turboBrc_, uint64_t{0}, 16U, sub128);
            AscendC::Sub<float, false>(ls[3072U], ls[3072U], turboBrc_, uint64_t{0}, 16U, sub128);
            AscendC::Sub<float, false>(ls[4096U], ls[4096U], turboBrc_, uint64_t{0}, 16U, sub128);
            AscendC::Sub<float, false>(ls[5120U], ls[5120U], turboBrc_, uint64_t{0}, 16U, sub128);
        } else {
            for (uint32_t p = 0U; p < n128; ++p) {
                AscendC::Sub<float, false>(ls[p * 1024U], ls[p * 1024U], turboBrc_, uint64_t{0}, 16U, sub128);
            }
        }
        if (isFast64 && hasRem64) {
            AscendC::Sub<float, false>(ls[nFull * 1024U], ls[nFull * 1024U], turboBrc_, uint64_t{0}, 8U,
                                       AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 2));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadKvOuterFast64F32(
        AscendC::LocalTensor<float>& dst, AscendC::GlobalTensor<float>& sBase,
        uint32_t q, uint32_t row, uint32_t nFull, bool hasRem64, const AscendC::DataCopyParams& loadFullF32)
    {
        if (nFull > 0U) {
            AscendC::DataCopy(dst, sBase[static_cast<uint64_t>(q) * 16384ULL + row * 128U], loadFullF32);
        }
        if (hasRem64) {
            AscendC::DataCopy(
                dst[nFull * 1024U],
                sBase[static_cast<uint64_t>(nFull) * 32768ULL + static_cast<uint64_t>(q) * 8192ULL + row * 64U],
                AscendC::DataCopyParams(1U, 64U, 0U, 0U));
        }
    }

    __aicore__ inline void StoreKvOuterRowInplaceP16(
        AscendC::GlobalTensor<bfloat16_t>& pBase, AscendC::LocalTensor<bfloat16_t>& src,
        uint32_t q, uint32_t row, uint32_t n128, bool hasRem64)
    {
        const uint64_t qOff128 = static_cast<uint64_t>(q) * 32768ULL;
        for (uint32_t p = 0U; p < n128; ++p) {
            AscendC::DataCopy(pBase[static_cast<uint64_t>(p) * 65536ULL + qOff128 + row * 256U],
                              src[p * 1024U], AscendC::DataCopyParams(8U, 8U, 0U, 8U));
        }
        if (hasRem64) {
            AscendC::DataCopy(
                pBase[static_cast<uint64_t>(n128) * 65536ULL + static_cast<uint64_t>(q) * 16384ULL + row * 128U],
                src[n128 * 1024U], AscendC::DataCopyParams(8U, 4U, 0U, 4U));
        }
    }

    template <bool SIsFp32>
    __aicore__ __attribute__((noinline)) void RunStableKvOuterSoftmaxBF16(
        AscendC::GlobalTensor<bfloat16_t> pBase,
        AscendC::GlobalTensor<std::conditional_t<SIsFp32, float, bfloat16_t>> sBase,
        AscendC::GlobalTensor<float> gMStripCore, AscendC::GlobalTensor<float> gLStripCore,
        uint32_t locRow0, uint32_t rows0, bool hasQ1, uint32_t myCols,
        Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& softmaxReady)
    {
        using E = AscendC::HardEvent;
        constexpr float NEG_MAX = -3.402823466e+38f;
        const uint32_t nFull = myCols / 128U;
        const uint32_t rem = myCols - nFull * 128U;
        const bool isFast64 = (rem == 0U || rem == 64U);
        const bool hasRem64 = (rem == 64U);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const uint32_t lastW = myCols - (nPanels - 1U) * 128U;
        const uint8_t repsFast = static_cast<uint8_t>((myCols * 8U) / 64U);
        const uint8_t reps8 = static_cast<uint8_t>(nPanels * 16U);
        const uint32_t subIdx = AscendC::GetSubBlockIdx();
        const uint32_t baseRow = subIdx * 64U;
        const auto un = AscendC::UnaryRepeatParams(1, 1, 8, 8);
        const auto loadFull16 = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 64U, 1984U, 0U);
        const auto storeFull16 = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 64U, 0U, 1984U);
        const auto loadP16 = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 64U, 1984U, 0U);
        const auto storeP16 = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 64U, 0U, 1984U);
        const auto loadFullF32 = AscendC::DataCopyParams(static_cast<uint16_t>(nFull), 128U, 3968U, 0U);
        const auto loadPF32 = AscendC::DataCopyParams(static_cast<uint16_t>(nPanels), 128U, 3968U, 0U);
        const auto copy64 = AscendC::DataCopyParams(1, 8, 0, 0);

        auto ls0 = lsUbTensor;
        auto ls1 = lpUbTensor.template ReinterpretCast<float>();
        auto p0Ub = turboP0_;
        auto p1Ub = lsUbTensor[8256U].template ReinterpretCast<bfloat16_t>();
        auto s0Ub = rm0UbTensor.template ReinterpretCast<bfloat16_t>();
        auto s1Ub = rm1UbTensor.template ReinterpretCast<bfloat16_t>();
        auto sh8_0 = tvUbTensor;
        auto sh8_1 = tvUbTensor[1024U];
        auto gmOut0 = gmUbTensor[0U];
        auto gmOut1 = gmUbTensor[64U];
        auto glOut0 = glUbTensor[0U];
        auto glOut1 = glUbTensor[64U];

        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID1);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(qkReady);
#else
        (void)qkReady;
#endif
        if (hasQ1 && isFast64) {
            // Double-buffered 16-row exact local-max FP32 softmax (100% of Cores 0..18 on 4K!)
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            if constexpr (SIsFp32) {
                LoadKvOuterFast64F32(ls0, sBase, 0U, baseRow, nFull, hasRem64, loadFullF32);
            } else {
                LoadKvOuterFast64(s0Ub, sBase, 0U, baseRow, nFull, hasRem64, loadFull16);
            }
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
            if constexpr (SIsFp32) {
                LoadKvOuterFast64F32(ls1, sBase, 0U, baseRow + 8U, nFull, hasRem64, loadFullF32);
            } else {
                LoadKvOuterFast64(s1Ub, sBase, 0U, baseRow + 8U, nFull, hasRem64, loadFull16);
            }
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

            for (uint32_t g = 0U; g < 8U; ++g) {
                const uint32_t q = g >> 2U;
                const uint32_t row16 = (g & 3U) * 16U;
                auto curGm = (q == 0U) ? gmOut0 : gmOut1;
                auto curGl = (q == 0U) ? glOut0 : glOut1;

                // ---- Interleaved Half 0 + Half 1 (cuts PipeBarrier<PIPE_V> by ~44% and hides MTE2/MTE3!) ----
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                if constexpr (!SIsFp32) {
                    AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    if (g < 7U) {
                        const uint32_t ng = g + 1U;
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                        LoadKvOuterFast64(s0Ub, sBase, ng >> 2U, baseRow + (ng & 3U) * 16U, nFull, hasRem64, loadFull16);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    }
                }
                AscendC::WaitFlag<E::MTE2_V>(EVENT_ID1);
                if constexpr (!SIsFp32) {
                    AscendC::Cast<float, bfloat16_t, false>(ls1, s1Ub, AscendC::RoundMode::CAST_NONE,
                                                            uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                    if (g < 7U) {
                        const uint32_t ng = g + 1U;
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                        LoadKvOuterFast64(s1Ub, sBase, ng >> 2U, baseRow + (ng & 3U) * 16U + 8U, nFull, hasRem64, loadFull16);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::BlockReduceMax<float, false>(sh8_0, ls0, repsFast, 0, 1, 1, 8);
                AscendC::BlockReduceMax<float, false>(sh8_1, ls1, repsFast, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                auto dstGm0 = curGm[row16];
                auto dstGm1 = curGm[row16 + 8U];
                FinishKvOuterFast64Max8Pair(dstGm0, sh8_0, dstGm1, sh8_1, turboMx2_, nFull, hasRem64);
                AscendC::PipeBarrier<PIPE_V>();

                // Half 0 Sub -> overlap Exp(ls0) with Brcb(dstGm1)!
                SubKvOuterBroadcast8(ls0, dstGm0, nFull, hasRem64, true, nPanels);
                {
                    auto brcU = turboBrc_.template ReinterpretCast<uint32_t>();
                    auto mU1 = dstGm1.template ReinterpretCast<uint32_t>();
                    AscendC::Brcb(brcU, mU1, 1, AscendC::BrcbRepeatParams(2, 16));
                    AscendC::Brcb(brcU[8U], mU1, 1, AscendC::BrcbRepeatParams(2, 16));
                }
                AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, repsFast, un);
                AscendC::PipeBarrier<PIPE_V>();

                // Half 1 Sub overlapped with Cast(ls0->p0) + Store(p0)!
                {
                    const auto sub128 = AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1);
                    if (nFull == 6U) {
                        AscendC::Sub<float, false>(ls1[0U], ls1[0U], turboBrc_, uint64_t{0}, 16U, sub128);
                        AscendC::Sub<float, false>(ls1[1024U], ls1[1024U], turboBrc_, uint64_t{0}, 16U, sub128);
                        AscendC::Sub<float, false>(ls1[2048U], ls1[2048U], turboBrc_, uint64_t{0}, 16U, sub128);
                        AscendC::Sub<float, false>(ls1[3072U], ls1[3072U], turboBrc_, uint64_t{0}, 16U, sub128);
                        AscendC::Sub<float, false>(ls1[4096U], ls1[4096U], turboBrc_, uint64_t{0}, 16U, sub128);
                        AscendC::Sub<float, false>(ls1[5120U], ls1[5120U], turboBrc_, uint64_t{0}, 16U, sub128);
                    } else {
                        for (uint32_t p = 0U; p < nFull; ++p) {
                            AscendC::Sub<float, false>(ls1[p * 1024U], ls1[p * 1024U], turboBrc_, uint64_t{0}, 16U, sub128);
                        }
                    }
                    if (hasRem64) {
                        AscendC::Sub<float, false>(ls1[nFull * 1024U], ls1[nFull * 1024U], turboBrc_, uint64_t{0}, 8U,
                                                   AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 2));
                    }
                }
                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                if constexpr (SIsFp32) {
                    StoreKvOuterRowInplaceP16(pBase, p0Ub, q, baseRow + row16, nFull, hasRem64);
                } else {
                    StoreKvOuterFast64(pBase, p0Ub, q, baseRow + row16, nFull, hasRem64, storeFull16);
                }
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_V>();

                // Half 1 Exp overlapped with strict FP32 RowSum(ls0)!
                AscendC::Exp<float, false>(ls1, ls1, uint64_t{0}, repsFast, un);
                AscendC::BlockReduceSum<float, false>(sh8_0, ls0, repsFast, 0, 1, 1, 8);
                if constexpr (SIsFp32) {
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    if (g < 7U) {
                        const uint32_t ng = g + 1U;
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                        LoadKvOuterFast64F32(ls0, sBase, ng >> 2U, baseRow + (ng & 3U) * 16U, nFull, hasRem64, loadFullF32);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();

                // Cast(ls1->p1) + Store(p1) overlapped with strict FP32 RowSum(ls1)!
                AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::Cast<bfloat16_t, float, false>(p1Ub, ls1, AscendC::RoundMode::CAST_RINT,
                                                        uint64_t{0}, repsFast, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID2);
                if constexpr (SIsFp32) {
                    StoreKvOuterRowInplaceP16(pBase, p1Ub, q, baseRow + row16 + 8U, nFull, hasRem64);
                } else {
                    StoreKvOuterFast64(pBase, p1Ub, q, baseRow + row16 + 8U, nFull, hasRem64, storeFull16);
                }
                AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
                AscendC::BlockReduceSum<float, false>(sh8_1, ls1, repsFast, 0, 1, 1, 8);
                if constexpr (SIsFp32) {
                    AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
                    if (g < 7U) {
                        const uint32_t ng = g + 1U;
                        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
                        LoadKvOuterFast64F32(ls1, sBase, ng >> 2U, baseRow + (ng & 3U) * 16U + 8U, nFull, hasRem64, loadFullF32);
                        AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
                auto dstGl0 = curGl[row16];
                auto dstGl1 = curGl[row16 + 8U];
                FinishKvOuterFast64Sum8Pair(dstGl0, sh8_0, dstGl1, sh8_1, turboMx2_, nFull, hasRem64);
                AscendC::PipeBarrier<PIPE_V>();
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gMStripCore[locRow0 + baseRow], gmOut0, copy64);
            AscendC::DataCopy(gMStripCore[locRow0 + 128U + baseRow], gmOut1, copy64);
            AscendC::DataCopy(gLStripCore[locRow0 + baseRow], glOut0, copy64);
            AscendC::DataCopy(gLStripCore[locRow0 + 128U + baseRow], glOut1, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        } else if (hasQ1) {
            // Non-64 tail core (e.g., Core-19 myCols=632)
            for (uint32_t g = 0U; g < 8U; ++g) {
                const uint32_t q = g >> 2U;
                const uint32_t row16 = (g & 3U) * 16U;
                const uint64_t qOff = static_cast<uint64_t>(q) * 16384ULL;
                auto curGm = (q == 0U) ? gmOut0 : gmOut1;
                auto curGl = (q == 0U) ? glOut0 : glOut1;

                for (uint32_t h = 0U; h < 2U; ++h) {
                    const uint32_t rSub = row16 + h * 8U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    if constexpr (SIsFp32) {
                        AscendC::DataCopy(ls0, sBase[qOff + (baseRow + rSub) * 128U], loadPF32);
                    } else {
                        AscendC::DataCopy(s0Ub, sBase[qOff + (baseRow + rSub) * 128U], loadP16);
                    }
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                    if constexpr (!SIsFp32) {
                        AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                                uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    MaskKvOuterTailCols8Val(ls0, nPanels, lastW, NEG_MAX);
                    AscendC::BlockReduceMax<float, false>(sh8_0, ls0, reps8, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    auto dstGm = curGm[rSub];
                    FinishKvOuterFast64Max8(dstGm, sh8_0, turboMx2_, nPanels, false);
                    AscendC::PipeBarrier<PIPE_V>();
                    SubKvOuterBroadcast8(ls0, dstGm, nFull, false, false, nPanels);
                    AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, reps8, un);
                    AscendC::PipeBarrier<PIPE_V>();
                    MaskKvOuterTailCols8Val(ls0, nPanels, lastW, 0.0f);

                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                    AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, reps8, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                    if constexpr (SIsFp32) {
                        StoreKvOuterRowInplaceP16(pBase, p0Ub, q, baseRow + rSub, nPanels, false);
                    } else {
                        AscendC::DataCopy(pBase[qOff + (baseRow + rSub) * 128U], p0Ub, storeP16);
                    }
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                    auto dstGl = curGl[rSub];
                    ReduceKvOuterRowSum8(dstGl, ls0, sh8_0, turboMx2_, nPanels);
                    if constexpr (SIsFp32) {
                        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    }
                }
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gMStripCore[locRow0 + baseRow], gmOut0, copy64);
            AscendC::DataCopy(gMStripCore[locRow0 + 128U + baseRow], gmOut1, copy64);
            AscendC::DataCopy(gLStripCore[locRow0 + baseRow], glOut0, copy64);
            AscendC::DataCopy(gLStripCore[locRow0 + 128U + baseRow], glOut1, copy64);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        } else {
            // Single-Q tail (rows0 = 1..128)
            const uint32_t rCnt = (rows0 > baseRow) ? AscendC::Std::min(64U, rows0 - baseRow) : 0U;
            if (rCnt > 0U) {
                AscendC::Duplicate<float, false>(gmOut0, NEG_MAX, uint64_t{0}, 1, 1, 8);
                AscendC::Duplicate<float, false>(glOut0, 0.0f, uint64_t{0}, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t nR8 = CeilDiv(rCnt, 8U);
                const uint8_t curReps = isFast64 ? repsFast : reps8;
                for (uint32_t rg = 0U; rg < nR8; ++rg) {
                    const uint32_t rLoc = rg * 8U;
                    AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
                    if constexpr (SIsFp32) {
                        if (isFast64) {
                            LoadKvOuterFast64F32(ls0, sBase, 0U, baseRow + rLoc, nFull, hasRem64, loadFullF32);
                        } else {
                            AscendC::DataCopy(ls0, sBase[(baseRow + rLoc) * 128U], loadPF32);
                        }
                    } else {
                        if (isFast64) {
                            LoadKvOuterFast64(s0Ub, sBase, 0U, baseRow + rLoc, nFull, hasRem64, loadFull16);
                        } else {
                            AscendC::DataCopy(s0Ub, sBase[(baseRow + rLoc) * 128U], loadP16);
                        }
                    }
                    AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);
                    if constexpr (!SIsFp32) {
                        AscendC::Cast<float, bfloat16_t, false>(ls0, s0Ub, AscendC::RoundMode::CAST_NONE,
                                                                uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (!isFast64) {
                        MaskKvOuterTailCols8Val(ls0, nPanels, lastW, NEG_MAX);
                    }
                    AscendC::BlockReduceMax<float, false>(sh8_0, ls0, curReps, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    auto dstGm = gmOut0[rLoc];
                    FinishKvOuterFast64Max8(dstGm, sh8_0, turboMx2_, isFast64 ? nFull : nPanels, isFast64 && hasRem64);
                    AscendC::PipeBarrier<PIPE_V>();
                    SubKvOuterBroadcast8(ls0, dstGm, nFull, hasRem64, isFast64, nPanels);
                    AscendC::Exp<float, false>(ls0, ls0, uint64_t{0}, curReps, un);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (!isFast64) {
                        MaskKvOuterTailCols8Val(ls0, nPanels, lastW, 0.0f);
                    }
                    AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
                    AscendC::Cast<bfloat16_t, float, false>(p0Ub, ls0, AscendC::RoundMode::CAST_RINT,
                                                            uint64_t{0}, curReps, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
                    if constexpr (SIsFp32) {
                        StoreKvOuterRowInplaceP16(pBase, p0Ub, 0U, baseRow + rLoc, isFast64 ? nFull : nPanels,
                                                  isFast64 && hasRem64);
                    } else {
                        if (isFast64) {
                            StoreKvOuterFast64(pBase, p0Ub, 0U, baseRow + rLoc, nFull, hasRem64, storeFull16);
                        } else {
                            AscendC::DataCopy(pBase[(baseRow + rLoc) * 128U], p0Ub, storeP16);
                        }
                    }
                    AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
                    auto dstGl = glOut0[rLoc];
                    if (isFast64) {
                        AscendC::BlockReduceSum<float, false>(sh8_0, ls0, curReps, 0, 1, 1, 8);
                        AscendC::PipeBarrier<PIPE_V>();
                        FinishKvOuterFast64Sum8(dstGl, sh8_0, turboMx2_, nFull, hasRem64);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        ReduceKvOuterRowSum8(dstGl, ls0, sh8_0, turboMx2_, nPanels);
                    }
                    if constexpr (SIsFp32) {
                        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
                    }
                }
            }
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            if (rCnt > 0U) {
                AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
                AscendC::DataCopy(gMStripCore[locRow0 + baseRow], gmOut0, copy64);
                AscendC::DataCopy(gLStripCore[locRow0 + baseRow], glOut0, copy64);
            }
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
        }
    }

    template <uint32_t Slot>
    __aicore__ inline void StableFinLoadSlotBF16(
        AscendC::GlobalTensor<float>& gOBank, AscendC::GlobalTensor<float>& gMBank, AscendC::GlobalTensor<float>& gLBank,
        uint32_t ch, uint32_t stripRows, uint32_t stripStrideRows, uint32_t activeCores)
    {
        using E = AscendC::HardEvent;
        constexpr auto IO_EV = (Slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        auto oPart = lsUbTensor[Slot * 20480U];               // Slot0: [0..80 KiB), Slot1: [80..160 KiB)
        auto mAll = tvUbTensor[Slot * 512U];                  // Slot0: [0..256), Slot1: [512..768)
        auto lAll = tvUbTensor[Slot * 512U + 256U];           // Slot0: [256..512), Slot1: [768..1024)
        const uint32_t locR0 = ch * 8U;
        const uint32_t rAct = AscendC::Std::min(8U, stripRows - locR0);
        // Tile-Major gOPriv[oBank][qTile_128][core][136][128]: 68 KiB (= 17 * 4 KiB, prime-17!) breaks ALL 2^k L2/HBM aliasing!
        const uint32_t qTile = locR0 >> 7U;
        const uint32_t rInTile = locR0 & 127U;
        const uint64_t oTileOff =
            static_cast<uint64_t>(qTile) * (20ULL * 136ULL * 128ULL) + static_cast<uint64_t>(rInTile) * 128ULL;

        AscendC::WaitFlag<E::V_MTE2>(IO_EV);
        AscendC::DataCopy(
            oPart, gOBank[oTileOff],
            AscendC::DataCopyParams(static_cast<uint16_t>(activeCores),
                                    static_cast<uint16_t>(rAct * 16U),
                                    static_cast<uint16_t>((136U - rAct) * 16U), 0U));
        const AscendC::DataCopyParams mlParams(
            static_cast<uint16_t>(activeCores), 1U, static_cast<uint16_t>((stripStrideRows - 8U) / 8U), 0U);
        AscendC::DataCopy(mAll, gMBank[locR0], mlParams);
        AscendC::DataCopy(lAll, gLBank[locR0], mlParams);
        AscendC::SetFlag<E::MTE2_V>(IO_EV);
    }

    template <uint32_t Slot>
    __aicore__ inline void StableFinComputeStoreSlotBF16(
        AscendC::GlobalTensor<bfloat16_t>& gOOut, uint32_t ch, uint32_t head, uint32_t qHeads,
        uint32_t stripRowStart, uint32_t stripRows, uint32_t activeCores, uint16_t oDstStride)
    {
        using E = AscendC::HardEvent;
        constexpr auto IO_EV = (Slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        constexpr auto OUT_EV = (Slot == 0U) ? EVENT_ID0 : EVENT_ID2;
        auto oPart = lsUbTensor[Slot * 20480U];
        auto mAll = tvUbTensor[Slot * 512U];
        auto lAll = tvUbTensor[Slot * 512U + 256U];
        auto wAll = tvUbTensor[1024U];
        auto max8 = tvUbTensor[1280U];
        auto den8 = tvUbTensor[1344U];
        auto one8 = tvUbTensor[1408U];
        auto inv8 = tvUbTensor[1472U];
        auto wlAll = tvUbTensor[1536U];
        auto p0F = turboP0_.template ReinterpretCast<float>();
        auto brcAll = p0F[0U];                                 // 20*64 = 1280 floats (5 KiB)
        auto oAcc0 = p0F[1280U];                               // 8*128 = 1024 floats (4 KiB)
        auto oAcc1 = p0F[2304U];                               // 8*128 = 1024 floats (4 KiB)
        auto outUb = (Slot == 0U) ? turboP0_[6656U] : turboMx2_.template ReinterpretCast<bfloat16_t>();
        const auto bin1 = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        const auto bcastRow = AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1);
        const auto un1 = AscendC::UnaryRepeatParams(1, 1, 8, 8);

        const uint32_t locR0 = ch * 8U;
        const uint32_t rAct = AscendC::Std::min(8U, stripRows - locR0);
        const uint32_t coreOElems = rAct * 128U;

        AscendC::WaitFlag<E::MTE2_V>(IO_EV);

        // 1. Exact global max M[0..7] = max_{c=0..activeCores-1} m_c[0..7]
        if (activeCores == 20U) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::Max<float, false>(wAll, mAll, mAll[64U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFFFFFULL);
            AscendC::Max<float, false>(wAll, wAll, mAll[128U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(wAll, wAll, wAll[32U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFULL);
            AscendC::Max<float, false>(wAll, wAll, wAll[16U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFULL);
            AscendC::Max<float, false>(max8, wAll, wAll[8U], uint64_t{0}, 1, bin1);
        } else {
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFULL);
            AscendC::Adds<float, false>(max8, mAll, 0.0f, uint64_t{0}, 1, un1);
            for (uint32_t c = 1U; c < activeCores; ++c) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max<float, false>(max8, max8, mAll[c * 8U], uint64_t{0}, 1, bin1);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();

        // 2. w_c = exp_fp32(m_c - M) and wl_c = w_c * l_c (masked strictly to activeCores*8 lanes!)
        const uint32_t full8 = activeCores / 8U;
        const uint32_t remC = activeCores - full8 * 8U;
        if (full8 > 0U) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            for (uint32_t k = 0U; k < full8; ++k) {
                AscendC::Sub<float, false>(wAll[k * 64U], mAll[k * 64U], max8, uint64_t{0}, 1, bcastRow);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(wAll, wAll, uint64_t{0}, static_cast<uint8_t>(full8), un1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(wlAll, wAll, lAll, uint64_t{0}, static_cast<uint8_t>(full8), bin1);
        }
        if (remC > 0U) {
            const uint32_t off = full8 * 64U;
            const uint64_t remMask = (remC * 8U == 64U) ? UINT64_MAX : ((1ULL << (remC * 8U)) - 1ULL);
            AscendC::SetVectorMask<int8_t>(0ULL, remMask);
            AscendC::Sub<float, false>(wAll[off], mAll[off], max8, uint64_t{0}, 1, bcastRow);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp<float, false>(wAll[off], wAll[off], uint64_t{0}, 1, un1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(wlAll[off], wAll[off], lAll[off], uint64_t{0}, 1, bin1);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // 3. den8 = sum_c wl_c (always in [1, S] -> strictly positive & finite!), inv8 = 1 / den8
        if (activeCores == 20U) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::Add<float, false>(wlAll, wlAll, wlAll[64U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFFFFFULL);
            AscendC::Add<float, false>(wlAll, wlAll, wlAll[128U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(wlAll, wlAll, wlAll[32U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFULL);
            AscendC::Add<float, false>(wlAll, wlAll, wlAll[16U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFULL);
            AscendC::Add<float, false>(den8, wlAll, wlAll[8U], uint64_t{0}, 1, bin1);
        } else {
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFULL);
            AscendC::Adds<float, false>(den8, wlAll, 0.0f, uint64_t{0}, 1, un1);
            for (uint32_t c = 1U; c < activeCores; ++c) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(den8, den8, wlAll[c * 8U], uint64_t{0}, 1, bin1);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div<float, false>(inv8, one8, den8, uint64_t{0}, 1, bin1);
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Normalize weights: w_c *= inv8, then expand all activeCores weights in ONE Brcb!
        if (full8 > 0U) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            for (uint32_t k = 0U; k < full8; ++k) {
                AscendC::Mul<float, false>(wAll[k * 64U], wAll[k * 64U], inv8, uint64_t{0}, 1, bcastRow);
            }
        }
        if (remC > 0U) {
            const uint32_t off = full8 * 64U;
            const uint64_t remMask = (remC * 8U == 64U) ? UINT64_MAX : ((1ULL << (remC * 8U)) - 1ULL);
            AscendC::SetVectorMask<int8_t>(0ULL, remMask);
            AscendC::Mul<float, false>(wAll[off], wAll[off], inv8, uint64_t{0}, 1, bcastRow);
        }
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(brcAll.template ReinterpretCast<uint32_t>(), wAll.template ReinterpretCast<uint32_t>(),
                      static_cast<uint8_t>(activeCores), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();

        // 5. Deterministic 2-way Mul/MulAddDst reduction across all activeCores private O slices!
        const auto oMulP = AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1);
        const uint8_t rRep = static_cast<uint8_t>(rAct);
        AscendC::Mul<float, false>(oAcc0[0U], oPart[0U], brcAll[0U], uint64_t{0}, rRep, oMulP);
        AscendC::Mul<float, false>(oAcc0[64U], oPart[64U], brcAll[0U], uint64_t{0}, rRep, oMulP);
        if (activeCores > 1U) {
            AscendC::Mul<float, false>(oAcc1[0U], oPart[coreOElems], brcAll[64U], uint64_t{0}, rRep, oMulP);
            AscendC::Mul<float, false>(oAcc1[64U], oPart[coreOElems + 64U], brcAll[64U], uint64_t{0}, rRep, oMulP);
            for (uint32_t c = 2U; c < activeCores; c += 2U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst<float, float, false>(
                    oAcc0[0U], oPart[c * coreOElems], brcAll[c * 64U], uint64_t{0}, rRep, oMulP);
                AscendC::MulAddDst<float, float, false>(
                    oAcc0[64U], oPart[c * coreOElems + 64U], brcAll[c * 64U], uint64_t{0}, rRep, oMulP);
                if (c + 1U < activeCores) {
                    const uint32_t c1 = c + 1U;
                    AscendC::MulAddDst<float, float, false>(
                        oAcc1[0U], oPart[c1 * coreOElems], brcAll[c1 * 64U], uint64_t{0}, rRep, oMulP);
                    AscendC::MulAddDst<float, float, false>(
                        oAcc1[64U], oPart[c1 * coreOElems + 64U], brcAll[c1 * 64U], uint64_t{0}, rRep, oMulP);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(oAcc0, oAcc0, oAcc1, uint64_t{0}, static_cast<uint8_t>(rAct * 2U), bin1);
        }
        // Release MTE2 read buffer immediately after last oPart consumption!
        AscendC::SetFlag<E::V_MTE2>(IO_EV);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<E::MTE3_V>(OUT_EV);
        AscendC::Cast<bfloat16_t, float, false>(outUb, oAcc0, AscendC::RoundMode::CAST_RINT,
                                                uint64_t{0}, static_cast<uint8_t>(rAct * 2U),
                                                AscendC::UnaryRepeatParams(1, 1, 4, 8));
        AscendC::SetFlag<E::V_MTE3>(OUT_EV);
        AscendC::WaitFlag<E::V_MTE3>(OUT_EV);
        const uint64_t outOff = static_cast<uint64_t>(stripRowStart + locR0) * qHeads * 128ULL +
                                static_cast<uint64_t>(head) * 128ULL;
        AscendC::DataCopy(gOOut[outOff], outUb,
                          AscendC::DataCopyParams(static_cast<uint16_t>(rAct), 8U, 0U, oDstStride));
        AscendC::SetFlag<E::MTE3_V>(OUT_EV);
    }

    __aicore__ __attribute__((noinline)) void FinalizeStableKvOuterStripBF16(
        AscendC::GlobalTensor<float> gOBank, AscendC::GlobalTensor<float> gMBank, AscendC::GlobalTensor<float> gLBank,
        AscendC::GlobalTensor<bfloat16_t> gOOut, uint32_t head, uint32_t qHeads,
        uint32_t stripRowStart, uint32_t stripRows, uint32_t stripStrideRows,
        uint32_t activeCores, uint32_t vCore, uint32_t vCores)
    {
        using E = AscendC::HardEvent;
        auto one8 = tvUbTensor[1408U];
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::Duplicate<float, false>(one8, 1.0f, uint64_t{0}, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t nChunks = CeilDiv(stripRows, 8U);
        const uint16_t oDstStride = static_cast<uint16_t>((qHeads - 1U) * 8U);
        if (vCore < nChunks) {
            StableFinLoadSlotBF16<0U>(gOBank, gMBank, gLBank, vCore, stripRows, stripStrideRows, activeCores);
            uint32_t iter = 0U;
            for (uint32_t ch = vCore; ch < nChunks; ch += vCores, ++iter) {
                const uint32_t nextCh = ch + vCores;
                if ((iter & 1U) == 0U) {
                    if (nextCh < nChunks) {
                        StableFinLoadSlotBF16<1U>(gOBank, gMBank, gLBank, nextCh, stripRows, stripStrideRows, activeCores);
                    }
                    StableFinComputeStoreSlotBF16<0U>(gOOut, ch, head, qHeads, stripRowStart, stripRows, activeCores, oDstStride);
                } else {
                    if (nextCh < nChunks) {
                        StableFinLoadSlotBF16<0U>(gOBank, gMBank, gLBank, nextCh, stripRows, stripStrideRows, activeCores);
                    }
                    StableFinComputeStoreSlotBF16<1U>(gOOut, ch, head, qHeads, stripRowStart, stripRows, activeCores, oDstStride);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<E::V_MTE2>(EVENT_ID1);
    }
#endif

    __aicore__ __attribute__((noinline)) void ZeroKvOuterSlotsBF16(
        AscendC::GlobalTensor<float> gOAccBase, uint32_t seq, uint32_t vCore, uint32_t vCores)
    {
        using E = AscendC::HardEvent;
        auto zeroUb = lpUbTensor.template ReinterpretCast<float>();  // 64 KiB, we use 16 KiB (4096 floats = 32x128)
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::Duplicate<float, false>(zeroUb, 0.0f, uint64_t{0}, 64, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);

        const uint32_t seqL = RoundUp(seq, 64U);
        const uint64_t oSlotElems = static_cast<uint64_t>(seqL) * 128ULL;
        const uint32_t nChunks = CeilDiv(seq, 32U);
        for (uint32_t s = 0U; s < 2U; ++s) {
            for (uint32_t ch = vCore; ch < nChunks; ch += vCores) {
                const uint32_t r0 = ch * 32U;
                const uint32_t rAct = AscendC::Std::min(32U, seq - r0);
                AscendC::DataCopy(gOAccBase[s * oSlotElems + static_cast<uint64_t>(r0) * 128ULL],
                                  zeroUb, AscendC::DataCopyParams(1, static_cast<uint16_t>(rAct * 16U), 0, 0));
            }
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID3);
    }

#if defined(R116_FIN_DB) && R116_FIN_DB
    template <uint32_t Slot>
    __aicore__ inline void FinLoadZeroSlotBF16(
        AscendC::GlobalTensor<float>& gOSlot, AscendC::GlobalTensor<float>& gLHead,
        uint32_t ch, uint32_t seq, uint32_t seqAlign, uint32_t activeCores, bool needZero)
    {
        using E = AscendC::HardEvent;
        constexpr auto IO_EV = (Slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        auto oUb = lsUbTensor[Slot * 4096U];                         // Slot0: [0..16K), Slot1: [16K..32K)
        auto zeroUb = lpUbTensor.template ReinterpretCast<float>();  // [64K..80K), pre-zeroed 16 KiB
        auto glAllUb = (Slot == 0U) ? rm0UbTensor : rm1UbTensor;     // Slot0: rm0, Slot1: rm1 (<=2.5K each)
        const uint32_t r0 = ch * 32U;
        const uint32_t rAct = AscendC::Std::min(32U, seq - r0);
        const uint32_t rRnd = RoundUp(rAct, 8U);

        AscendC::WaitFlag<E::V_MTE2>(IO_EV);
        AscendC::DataCopy(oUb, gOSlot[static_cast<uint64_t>(r0) * 128ULL],
                          AscendC::DataCopyParams(1, static_cast<uint16_t>(rAct * 16U), 0, 0));
        AscendC::DataCopy(glAllUb, gLHead[r0],
                          AscendC::DataCopyParams(static_cast<uint16_t>(activeCores),
                                                  static_cast<uint16_t>(rRnd / 8U),
                                                  static_cast<uint16_t>((seqAlign - rRnd) / 8U), 0U));
        AscendC::SetFlag<E::MTE2_V>(IO_EV);
        if (needZero) {
            AscendC::SetFlag<E::MTE2_MTE3>(IO_EV);
            AscendC::WaitFlag<E::MTE2_MTE3>(IO_EV);
            AscendC::DataCopy(gOSlot[static_cast<uint64_t>(r0) * 128ULL], zeroUb,
                              AscendC::DataCopyParams(1, static_cast<uint16_t>(rAct * 16U), 0, 0));
        }
    }

    template <uint32_t Slot>
    __aicore__ inline void FinComputeStoreSlotBF16(
        AscendC::GlobalTensor<bfloat16_t>& gOOut, uint32_t ch, uint32_t head, uint32_t qHeads,
        uint32_t seq, uint32_t activeCores, uint16_t oDstStride)
    {
        using E = AscendC::HardEvent;
        constexpr auto IO_EV = (Slot == 0U) ? EVENT_ID0 : EVENT_ID1;
        constexpr auto OUT_EV = (Slot == 0U) ? EVENT_ID0 : EVENT_ID2;
        auto oUb = lsUbTensor[Slot * 4096U];
        auto glAllUb = (Slot == 0U) ? rm0UbTensor : rm1UbTensor;
        auto outUb = (Slot == 0U) ? turboP0_ : lsUbTensor[8256U].template ReinterpretCast<bfloat16_t>();
        auto glBrc = tvUbTensor;
        auto oneUb = tvUbTensor[512U];
        auto invGlUb = tvUbTensor[576U];
        const auto bin1 = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);

        const uint32_t r0 = ch * 32U;
        const uint32_t rAct = AscendC::Std::min(32U, seq - r0);
        const uint32_t rRnd = RoundUp(rAct, 8U);

        AscendC::WaitFlag<E::MTE2_V>(IO_EV);
        if (rAct == 32U && activeCores == 20U) {
            AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[256U], uint64_t{0}, 4, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[512U], uint64_t{0}, 2, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[128U], uint64_t{0}, 2, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[64U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFFFFFULL);
            AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[32U], uint64_t{0}, 1, bin1);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::SetVectorMask<int8_t>(0ULL, (1ULL << rAct) - 1ULL);
            for (uint32_t c = 1U; c < activeCores; ++c) {
                AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[c * rRnd], uint64_t{0}, 1, bin1);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        AscendC::Div<float, false>(invGlUb, oneUb, glAllUb, uint64_t{0}, 1, bin1);
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(glBrc.ReinterpretCast<uint32_t>(), invGlUb.ReinterpretCast<uint32_t>(),
                      static_cast<uint8_t>(rRnd / 8U), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul<float, false>(oUb, oUb, glBrc, uint64_t{0}, static_cast<uint8_t>(rAct),
                                   AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
        AscendC::Mul<float, false>(oUb[64U], oUb[64U], glBrc, uint64_t{0}, static_cast<uint8_t>(rAct),
                                   AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<E::MTE3_V>(OUT_EV);
        AscendC::Cast<bfloat16_t, float, false>(outUb, oUb, AscendC::RoundMode::CAST_RINT,
                                                uint64_t{0}, static_cast<uint8_t>(rAct * 2U),
                                                AscendC::UnaryRepeatParams(1, 1, 4, 8));
        AscendC::SetFlag<E::V_MTE2>(IO_EV);
        AscendC::SetFlag<E::V_MTE3>(OUT_EV);
        AscendC::WaitFlag<E::V_MTE3>(OUT_EV);
        const uint64_t outOff = static_cast<uint64_t>(r0) * qHeads * 128ULL + static_cast<uint64_t>(head) * 128ULL;
        AscendC::DataCopy(gOOut[outOff], outUb,
                          AscendC::DataCopyParams(static_cast<uint16_t>(rAct), 8U, 0U, oDstStride));
        AscendC::SetFlag<E::MTE3_V>(OUT_EV);
    }
#endif

    __aicore__ __attribute__((noinline)) void FinalizeAndZeroKvOuterHeadBF16(
        AscendC::GlobalTensor<float> gOSlot, AscendC::GlobalTensor<float> gLHead,
        AscendC::GlobalTensor<bfloat16_t> gOOut, uint32_t head, uint32_t qHeads,
        uint32_t seq, uint32_t seqAlign, uint32_t activeCores,
        uint32_t vCore, uint32_t vCores, bool needZero)
    {
        using E = AscendC::HardEvent;
        auto zeroUb = lpUbTensor.template ReinterpretCast<float>();  // [64K..80K), pre-zeroed 16 KiB
        auto oneUb = tvUbTensor[512U];

        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::Duplicate<float, false>(oneUb, 1.0f, uint64_t{0}, 1, 1, 8);
        if (needZero) {
            AscendC::Duplicate<float, false>(zeroUb, 0.0f, uint64_t{0}, 64, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID1);
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }

        const uint32_t nChunks = CeilDiv(seq, 32U);
        const uint16_t oDstStride = static_cast<uint16_t>((qHeads - 1U) * 8U);
#if defined(R116_FIN_DB) && R116_FIN_DB
        if (vCore < nChunks) {
            FinLoadZeroSlotBF16<0U>(gOSlot, gLHead, vCore, seq, seqAlign, activeCores, needZero);
            uint32_t iter = 0U;
            for (uint32_t ch = vCore; ch < nChunks; ch += vCores, ++iter) {
                const uint32_t nextCh = ch + vCores;
                if ((iter & 1U) == 0U) {
                    if (nextCh < nChunks) {
                        FinLoadZeroSlotBF16<1U>(gOSlot, gLHead, nextCh, seq, seqAlign, activeCores, needZero);
                    }
                    FinComputeStoreSlotBF16<0U>(gOOut, ch, head, qHeads, seq, activeCores, oDstStride);
                } else {
                    if (nextCh < nChunks) {
                        FinLoadZeroSlotBF16<0U>(gOSlot, gLHead, nextCh, seq, seqAlign, activeCores, needZero);
                    }
                    FinComputeStoreSlotBF16<1U>(gOOut, ch, head, qHeads, seq, activeCores, oDstStride);
                }
            }
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID2);
#else
        auto oUb = lsUbTensor;                                       // [0..16K), holds 32x128 FP32
        auto glAllUb = rm0UbTensor;                                  // [131K..147K), holds activeCores x 32 floats (<=2.5K)
        auto glBrc = tvUbTensor;                                     // [0..255]
        auto invGlUb = tvUbTensor[576U];
        const auto bin1 = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        for (uint32_t ch = vCore; ch < nChunks; ch += vCores) {
            const uint32_t r0 = ch * 32U;
            const uint32_t rAct = AscendC::Std::min(32U, seq - r0);
            const uint32_t rRnd = RoundUp(rAct, 8U);

            AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(oUb, gOSlot[static_cast<uint64_t>(r0) * 128ULL],
                              AscendC::DataCopyParams(1, static_cast<uint16_t>(rAct * 16U), 0, 0));
            // 1 single strided DMA loads ALL activeCores' private non-atomic gL rows into glAllUb!
            AscendC::DataCopy(glAllUb, gLHead[r0],
                              AscendC::DataCopyParams(static_cast<uint16_t>(activeCores),
                                                      static_cast<uint16_t>(rRnd / 8U),
                                                      static_cast<uint16_t>((seqAlign - rRnd) / 8U), 0U));
            AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);
            if (needZero) {
                AscendC::SetFlag<E::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<E::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(gOSlot[static_cast<uint64_t>(r0) * 128ULL], zeroUb,
                                  AscendC::DataCopyParams(1, static_cast<uint16_t>(rAct * 16U), 0, 0));
            }
            AscendC::WaitFlag<E::MTE2_V>(EVENT_ID0);

            // Sum non-atomic per-core gL (5-step tree for 20x32 fast path, general loop for tails), then 1/gl * Mul!
            if (rAct == 32U && activeCores == 20U) {
                AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[256U], uint64_t{0}, 4, bin1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[512U], uint64_t{0}, 2, bin1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[128U], uint64_t{0}, 2, bin1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[64U], uint64_t{0}, 1, bin1);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(0ULL, 0xFFFFFFFFULL);
                AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[32U], uint64_t{0}, 1, bin1);
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::SetVectorMask<int8_t>(0ULL, (1ULL << rAct) - 1ULL);
                for (uint32_t c = 1U; c < activeCores; ++c) {
                    AscendC::Add<float, false>(glAllUb, glAllUb, glAllUb[c * rRnd], uint64_t{0}, 1, bin1);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            AscendC::Div<float, false>(invGlUb, oneUb, glAllUb, uint64_t{0}, 1, bin1);
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(glBrc.ReinterpretCast<uint32_t>(), invGlUb.ReinterpretCast<uint32_t>(),
                          static_cast<uint8_t>(rRnd / 8U), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul<float, false>(oUb, oUb, glBrc, uint64_t{0}, static_cast<uint8_t>(rAct),
                                       AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Mul<float, false>(oUb[64U], oUb[64U], glBrc, uint64_t{0}, static_cast<uint8_t>(rAct),
                                       AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
            AscendC::Cast<bfloat16_t, float, false>(turboP0_, oUb, AscendC::RoundMode::CAST_RINT,
                                                    uint64_t{0}, static_cast<uint8_t>(rAct * 2U),
                                                    AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::SetFlag<E::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
            const uint64_t outOff = static_cast<uint64_t>(r0) * qHeads * 128ULL + static_cast<uint64_t>(head) * 128ULL;
            AscendC::DataCopy(gOOut[outOff], turboP0_,
                              AscendC::DataCopyParams(static_cast<uint16_t>(rAct), 8U, 0U, oDstStride));
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
#endif
    }
#endif

    __aicore__ __attribute__((noinline)) void RunShortTailPair(
        AscendC::GlobalTensor<ElementOutput> p0, AscendC::GlobalTensor<ElementInput> s0,
        uint32_t cols, uint32_t slot0, uint32_t stateBase, bool first,
        Arch::CrossCoreFlag& qkReady, Arch::CrossCoreFlag& softmaxReady, bool r111ZeroShift = false, float r110Shift = 0.0f, bool useGmAsGl = false)
    {
        static_assert(FA4_BF16_STATIC && FA4_BF16_STATE64 && FA4_BF16_SM_PIPE &&
                      FA4_BF16_S_BF16 && !FA4_BF16_VEC_V2 && V30_DUAL_Q_EARLY_SM &&
                      T016_KV_STACK == 1024 && T016_SKIP_SCALE && T016_STRICT_MAX &&
                      T016_RESCALE_THRESH_X10 == 0 && !T020_FAST_EXP &&
                      !T016_FP16_SOFTMAX && !T016_SAGE_INT8 && !T019_CUBE_ROWSUM);
        static_assert(std::is_same_v<ElementInput, bfloat16_t> &&
                      std::is_same_v<ElementOutput, bfloat16_t> &&
                      LSE_MODE_ == LseModeT::NONE && !HAS_SOFTCAP_);
        using E = AscendC::HardEvent;

        const uint32_t pitch = RoundUp(cols, BLOCK_SIZE);
        const uint32_t blocks = (64U * pitch) / BLOCK_SIZE;
        const uint8_t reps = static_cast<uint8_t>(pitch);
        const uint32_t baseRow = AscendC::GetSubBlockIdx() * 64U;
        const uint64_t q0Off = static_cast<uint64_t>(baseRow) * pitch;
        const uint64_t q1Off = static_cast<uint64_t>(128U + baseRow) * pitch;

        auto s0Ub = rm0UbTensor.template ReinterpretCast<bfloat16_t>();
        auto s1Ub = rm1UbTensor.template ReinterpretCast<bfloat16_t>();
        const auto copyBlocks = AscendC::DataCopyParams(1U, static_cast<uint16_t>(blocks), 0U, 0U);
        const auto binary = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);

        lastAllDmOne_ = false;
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE3_V>(EVENT_ID1);
        AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);

        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID0);
#if T019_XRAY_STAGE != 3
        Arch::CrossCoreWaitFlag(qkReady);
#else
        (void)qkReady;
#endif
        AscendC::DataCopy(s0Ub, s0[q0Off], copyBlocks);
        AscendC::SetFlag<E::MTE2_V>(EVENT_ID0);

        AscendC::WaitFlag<E::V_MTE2>(EVENT_ID1);
        AscendC::DataCopy(s1Ub, s0[q1Off], copyBlocks);
        AscendC::SetFlag<E::MTE2_V>(EVENT_ID1);

        for (uint32_t q = 0U; q < 2U; ++q) {
            const uint32_t ev = (q == 0U) ? EVENT_ID0 : EVENT_ID1;
            auto srcUb = (q == 0U) ? s0Ub : s1Ub;
            const uint64_t gmOff = (q == 0U) ? q0Off : q1Off;

            AscendC::WaitFlag<E::MTE2_V>(ev);
            AscendC::Cast<float, bfloat16_t, false>(lsUbTensor, srcUb, AscendC::RoundMode::CAST_NONE,
                                                    uint64_t{0}, reps, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetFlag<E::V_MTE2>(ev);
            AscendC::PipeBarrier<PIPE_V>();

#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
            if (r111ZeroShift && !first) {
                if (r110Shift != 0.0f) {
                    AscendC::Adds<float, false>(lsUbTensor, lsUbTensor, -r110Shift, uint64_t{0}, reps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Exp<float, false>(lsUbTensor, lsUbTensor, uint64_t{0}, reps,
                                           AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
            } else
#else
            (void)r111ZeroShift;
            (void)r110Shift;
#endif
            {
                if (first) {
                    NarrowMax(lsUbTensor, hmUbTensor, tvUbTensor, 64U, cols, pitch);
                } else {
                    NarrowMax(lsUbTensor, lmUbTensor, tvUbTensor, 64U, cols, pitch);
                    AscendC::Max<float, false>(hmUbTensor, lmUbTensor, gmUbTensor[(stateBase + q) * 64U],
                                               uint64_t{0}, 1, binary);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                CalcExp(0U, 64U, 64U, cols, pitch, 0U);
            }

            AscendC::WaitFlag<E::MTE3_V>(EVENT_ID0);
            AscendC::Cast<bfloat16_t, float, false>(turboP0_, lsUbTensor, AscendC::RoundMode::CAST_RINT,
                                                    uint64_t{0}, reps, AscendC::UnaryRepeatParams(1, 1, 4, 8));
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O && defined(R110_BF16_ROWSUM) && R110_BF16_ROWSUM
            if (r111ZeroShift && !first) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<float, bfloat16_t, false>(lsUbTensor, turboP0_, AscendC::RoundMode::CAST_NONE,
                                                        uint64_t{0}, reps, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                AscendC::PipeBarrier<PIPE_V>();
            }
#endif
            AscendC::SetFlag<E::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<E::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(p0[gmOff], turboP0_, copyBlocks);
            AscendC::SetFlag<E::MTE3_V>(EVENT_ID0);
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreSetFlag<0x2, PIPE_MTE3>(softmaxReady);
#else
            (void)softmaxReady;
#endif
            NarrowSum(lsUbTensor, llUbTensor, tvUbTensor, 64U, cols, pitch);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
            if (r111ZeroShift && !first) {
#if defined(R112_QUAD_Q) && R112_QUAD_Q
                auto glQ = (useGmAsGl ? gmUbTensor : glUbTensor)[(stateBase + q) * 64U];
#else
                (void)useGmAsGl;
                auto glQ = glUbTensor[(stateBase + q) * 64U];
#endif
                AscendC::Add<float, false>(glQ, glQ, llUbTensor, uint64_t{0}, 1, binary);
                AscendC::PipeBarrier<PIPE_V>();
            } else
#endif
            {
                CommitFullBf16State(slot0 + q, stateBase + q, first);
            }
        }

        AscendC::SetFlag<E::MTE3_V>(EVENT_ID1);
    }
#endif
#endif

    __aicore__ inline void CommitFullBf16State(uint32_t stackSlot, uint32_t taskSlot, bool first)
    {
        auto gm = gmUbTensor[taskSlot * 64U];
        auto gl = glUbTensor[taskSlot * 64U];
        auto dm = dmUbTensor[stackSlot * DM_SLOT_STRIDE];
        const auto copy64 = AscendC::DataCopyParams(1, 8, 0, 0);
        const auto bp = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        if (first) {
            AscendC::DataCopy(gm, hmUbTensor, copy64);
            AscendC::DataCopy(gl, llUbTensor, copy64);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        AscendC::Sub<float, false>(dm, gm, hmUbTensor, uint64_t{0}, 1, bp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp<float, false>(dm, dm, uint64_t{0}, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::DataCopy(gm, hmUbTensor, copy64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul<float, false>(gl, dm, gl, uint64_t{0}, 1, bp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(gl, gl, llUbTensor, uint64_t{0}, 1, bp);
        AscendC::PipeBarrier<PIPE_V>();
    }

#if defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2
    __aicore__ inline void SetVecMask64(uint32_t len)
    {
        if (len == 0U || len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        } else {
            AscendC::SetVectorMask<int8_t>(uint64_t{0}, (static_cast<uint64_t>(1) << len) - 1U);
        }
    }

    template <uint32_t W>
    __aicore__ inline void RunRowmaxTree(const AscendC::LocalTensor<float>& src,
                                         const AscendC::LocalTensor<float>& out, uint32_t rowsRound)
    {
        static_assert(W == 512U || W == 1024U);
        const auto bp = AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16);
        if constexpr (W == 512U) {
            AscendC::Max<float, false>(rm0UbTensor, src[0], src[64], uint64_t{0}, rowsRound * 4U, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(rm1UbTensor, rm0UbTensor[0], rm0UbTensor[64], uint64_t{0}, rowsRound * 2U, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(rm0UbTensor, rm1UbTensor[0], rm1UbTensor[64], uint64_t{0}, rowsRound, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(rm1UbTensor, rm0UbTensor, rowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(out, rm1UbTensor, rowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Max<float, false>(rm0UbTensor, src[0], src[64], uint64_t{0}, rowsRound * 8U, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(rm1UbTensor, rm0UbTensor[0], rm0UbTensor[64], uint64_t{0}, rowsRound * 4U, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(rm0UbTensor, rm1UbTensor[0], rm1UbTensor[64], uint64_t{0}, rowsRound * 2U, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(rm1UbTensor, rm0UbTensor[0], rm0UbTensor[64], uint64_t{0}, rowsRound, bp);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(rm0UbTensor, rm1UbTensor, rowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(out, rm0UbTensor, rowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    template <uint32_t W>
    __aicore__ inline void CalcExpLocalMaxFull(uint32_t sUbOffset, uint32_t rowNumCurLoop,
                                               uint32_t rowNumCurLoopRound, uint32_t rowOffset)
    {
        static_assert(W == 512U || W == 1024U);
        constexpr uint32_t copies = W / 512U;
        AscendC::Brcb(tvUbTensor.template ReinterpretCast<uint32_t>(),
                      lmUbTensor[rowOffset].template ReinterpretCast<uint32_t>(),
                      rowNumCurLoopRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        auto factors = tvUbTensor[1024].template ReinterpretCast<uint32_t>();
        for (uint32_t j = 0U; j < copies; ++j) {
            AscendC::Brcb(factors[j * FLOAT_BLOCK_SIZE], tvUbTensor.template ReinterpretCast<uint32_t>(),
                          rowNumCurLoopRound, AscendC::BrcbRepeatParams(copies, 8 * copies));
        }
        AscendC::PipeBarrier<PIPE_V>();
        auto sTile = lsUbTensor[sUbOffset];
        AscendC::Sub<float, false>(sTile, sTile, tvUbTensor[1024], uint64_t{0},
                                   rowNumCurLoop * (W / FLOAT_VECTOR_SIZE),
                                   AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
        AscendC::PipeBarrier<PIPE_V>();
#if T019_XRAY_STAGE != 4
        AscendC::Exp<float, false>(sTile, sTile, uint64_t{0}, rowNumCurLoop * (W / FLOAT_VECTOR_SIZE),
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline void CalcExpLocalMaxGeneral(uint32_t sUbOffset, uint32_t rowNumCurLoop,
                                                  uint32_t rowNumCurLoopRound, uint32_t columnNum,
                                                  uint32_t columnNumRound, uint32_t rowOffset)
    {
        AscendC::Brcb(tvUbTensor.template ReinterpretCast<uint32_t>(),
                      lmUbTensor[rowOffset].template ReinterpretCast<uint32_t>(),
                      rowNumCurLoopRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        auto sTile = lsUbTensor[sUbOffset];
        if (columnNum == 512U && columnNumRound == 512U) {
            auto factors = tvUbTensor[1024].template ReinterpretCast<uint32_t>();
            AscendC::Brcb(factors, tvUbTensor.template ReinterpretCast<uint32_t>(), rowNumCurLoopRound,
                          AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(sTile, sTile, tvUbTensor[1024], uint64_t{0}, rowNumCurLoop * 8U,
                                       AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
        } else if (columnNum == 1024U && columnNumRound == 1024U) {
            auto factors = tvUbTensor[1024].template ReinterpretCast<uint32_t>();
            for (uint32_t j = 0U; j < 2U; ++j) {
                AscendC::Brcb(factors[j * FLOAT_BLOCK_SIZE], tvUbTensor.template ReinterpretCast<uint32_t>(),
                              rowNumCurLoopRound, AscendC::BrcbRepeatParams(2, 16));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub<float, false>(sTile, sTile, tvUbTensor[1024], uint64_t{0}, rowNumCurLoop * 16U,
                                       AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
        } else {
            const uint32_t rowBlkStride = columnNumRound / FLOAT_BLOCK_SIZE;
            for (uint32_t subIdx = 0U; subIdx < columnNum / FLOAT_VECTOR_SIZE; ++subIdx) {
                AscendC::Sub<float, false>(sTile[subIdx * FLOAT_VECTOR_SIZE], sTile[subIdx * FLOAT_VECTOR_SIZE],
                                           tvUbTensor, uint64_t{0}, rowNumCurLoop,
                                           AscendC::BinaryRepeatParams(1, 1, 0, rowBlkStride, rowBlkStride, 1));
            }
            if (columnNum % FLOAT_VECTOR_SIZE > 0U) {
                SetVecMask64(columnNum % FLOAT_VECTOR_SIZE);
                AscendC::Sub<float, false>(sTile[(columnNum / FLOAT_VECTOR_SIZE) * FLOAT_VECTOR_SIZE],
                                           sTile[(columnNum / FLOAT_VECTOR_SIZE) * FLOAT_VECTOR_SIZE], tvUbTensor, uint64_t{0},
                                           rowNumCurLoop,
                                           AscendC::BinaryRepeatParams(1, 1, 0, rowBlkStride, rowBlkStride, 1));
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
#if T019_XRAY_STAGE != 4
        AscendC::Exp<float, false>(sTile, sTile, uint64_t{0}, CeilDiv(rowNumCurLoop * columnNumRound, FLOAT_VECTOR_SIZE),
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline void UpdateGlobalState64(uint32_t rowCount, uint32_t rowCountRound, uint32_t dmOff,
                                               uint32_t alphaOff, uint32_t stateOff, uint32_t isFirstStackTile)
    {
        if (isFirstStackTile) {
            lastAllDmOne_ = false;
            AscendC::DataCopy(gmUbTensor[stateOff], lmUbTensor,
                              AscendC::DataCopyParams(1, rowCountRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::DataCopy(glUbTensor[stateOff], llUbTensor,
                              AscendC::DataCopyParams(1, rowCountRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        auto hm = hmUbTensor;
        auto gm = gmUbTensor[stateOff];
        auto gl = glUbTensor[stateOff];
        auto dm = dmUbTensor[dmOff];
        auto al = bf16AlphaUbTensor[alphaOff];
        auto lm = lmUbTensor;
        auto ll = llUbTensor;
        const bool needMask = (rowCount < FLOAT_VECTOR_SIZE);
        if (needMask) {
            SetVecMask64(rowCount);
        }
        const auto bin = AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8);
        const auto un = AscendC::UnaryRepeatParams(1, 1, 8, 8);

        AscendC::Max<float, false>(hm, lm, gm, uint64_t{0}, 1, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(dm, gm, hm, uint64_t{0}, 1, bin);
        AscendC::Sub<float, false>(al, lm, hm, uint64_t{0}, 1, bin);
        AscendC::PipeBarrier<PIPE_V>();

        // Overlap diff_dm reduction, gm = hm copy, and alpha = exp(lm - hm) on disjoint UB regions.
        AscendC::BlockReduceSum<float, false>(tvUbTensor, dm, 1, 0, 1, 1, 8);
        AscendC::DataCopy(gm, hm, AscendC::DataCopyParams(1, rowCountRound / FLOAT_BLOCK_SIZE, 0, 0));
        AscendC::Exp<float, false>(al, al, uint64_t{0}, 1, un);
        AscendC::PipeBarrier<PIPE_V>();

        // Scale ll *= alpha under the full rowCount mask before narrowing mask for the 8->1 sum.
        AscendC::Mul<float, false>(ll, ll, al, uint64_t{0}, 1, bin);
        const uint32_t numBlocks = CeilDiv(rowCount, FLOAT_BLOCK_SIZE);
        SetVecMask64(numBlocks);
        AscendC::BlockReduceSum<float, false>(tvUbTensor[FLOAT_BLOCK_SIZE], tvUbTensor, 1, 0, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        const bool allDmOne = (tvUbTensor.GetValue(FLOAT_BLOCK_SIZE) == 0.0f);
        lastAllDmOne_ = allDmOne;

        SetVecMask64(rowCount);
        if (allDmOne) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(gl, gl, ll, uint64_t{0}, 1, bin);
            if (needMask) {
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        AscendC::Exp<float, false>(dm, dm, uint64_t{0}, 1, un);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul<float, false>(gl, dm, gl, uint64_t{0}, 1, bin);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<float, false>(gl, gl, ll, uint64_t{0}, 1, bin);
        if (needMask) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    template <uint32_t W>
    __aicore__ inline void
    RunVecV2FullStack(AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
                      const LayoutOutput& layoutOutput, const LayoutInput& layoutInput,
                      uint32_t rowActualThisSubBlock, uint32_t rowOffsetThisSubBlock, uint32_t columnNumPad,
                      uint32_t isFirstStackTile, uint32_t curStackTileMod, uint32_t taskStateSlot,
                      Arch::CrossCoreFlag qkReady, uint32_t& softmaxPingPongFlag)
    {
        using E = AscendC::HardEvent;
        static_assert(W == 512U || W == 1024U);
        constexpr uint32_t R_TILE = (W == 512U) ? 16U : 8U;
        const uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, R_TILE);
        const uint32_t basePP = softmaxPingPongFlag;
        const uint32_t pp0 = basePP & 1U;
        const uint32_t pp1 = 1U - pp0;
        const uint32_t sOff0 = pp0 * MAX_UB_S_ELEM_NUM;
        const uint32_t sOff1 = pp1 * MAX_UB_S_ELEM_NUM;
        const auto bp = AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16);

        // Prologue: prefetch tile 0 and tile 1, then reduce Rowmax(tile 0).
        {
            const uint32_t r0 = R_TILE;
            AscendC::WaitFlag<E::V_MTE2>(pp0);
#if T019_XRAY_STAGE != 3
            Arch::CrossCoreWaitFlag(qkReady);
#else
            (void)qkReady;
#endif
            CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOffsetThisSubBlock, 0))], sOff0, r0, W,
                        columnNumPad);
            AscendC::SetFlag<E::MTE2_V>(pp0);

            const uint32_t r1 = (rowLoopNum == 2U) ? (rowActualThisSubBlock - R_TILE) : R_TILE;
            AscendC::WaitFlag<E::V_MTE2>(pp1);
            CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOffsetThisSubBlock + R_TILE, 0))], sOff1, r1, W,
                        columnNumPad);
            AscendC::SetFlag<E::MTE2_V>(pp1);

            AscendC::WaitFlag<E::MTE2_V>(pp0);
            ScaleS(sOff0, r0, W);
            RunRowmaxTree<W>(lsUbTensor[sOff0], lmUbTensor, r0);
        }

        for (uint32_t k = 0U; k < rowLoopNum; ++k) {
            const uint32_t ppCur = (basePP + k) & 1U;
            const uint32_t ppNext = 1U - ppCur;
            const uint32_t sOffCur = ppCur * MAX_UB_S_ELEM_NUM;
            const uint32_t sOffNext = ppNext * MAX_UB_S_ELEM_NUM;
            const uint32_t rowOffCur = k * R_TILE;
            const uint32_t rCur = (k + 1U == rowLoopNum) ? (rowActualThisSubBlock - rowOffCur) : R_TILE;
            const uint32_t rCurRound = RoundUp(rCur, FLOAT_BLOCK_SIZE);

            // 1. Local-max shifted exp(S - lm) in FP32.
            CalcExpLocalMaxFull<W>(sOffCur, rCur, rCurRound, rowOffCur);

            // 2. DownCast FP32 -> BF16 and immediately issue MTE3 CopyP to overlap Rowmax/Rowsum.
            AscendC::WaitFlag<E::MTE3_V>(ppCur);
            DownCastP(sOffCur, rCur, W);
            AscendC::SetFlag<E::V_MTE3>(ppCur);
            AscendC::WaitFlag<E::V_MTE3>(ppCur);
            CopyPUbToGm(gOutput[layoutOutput.GetOffset(MatrixCoord(rowOffCur + rowOffsetThisSubBlock, 0))], sOffCur,
                        rCur, W, columnNumPad);
            AscendC::SetFlag<E::MTE3_V>(ppCur);

            // 3. Lockstep-interleaved Rowmax(tile k+1) + Rowsum(tile k) with early ls[ppCur] release after Stage 1.
            auto sCur = lsUbTensor[sOffCur];
            if (k + 1U < rowLoopNum) {
                const uint32_t rowOffNext = (k + 1U) * R_TILE;
                const uint32_t rNext = (k + 2U == rowLoopNum) ? (rowActualThisSubBlock - rowOffNext) : R_TILE;
                const uint32_t rNextRound = RoundUp(rNext, FLOAT_BLOCK_SIZE);
                auto sNext = lsUbTensor[sOffNext];

                AscendC::WaitFlag<E::MTE2_V>(ppNext);
                ScaleS(sOffNext, rNext, W);

                AscendC::Max<float, false>(rm0UbTensor, sNext[0], sNext[64], uint64_t{0}, rNextRound * (W / 128U), bp);
                AscendC::Add<float, false>(rs0UbTensor, sCur[0], sCur[64], uint64_t{0}, rCurRound * (W / 128U), bp);
                // Stage 1 is the last consumer of ls[ppCur]: release immediately and prefetch tile k+2!
                AscendC::SetFlag<E::V_MTE2>(ppCur);
                if (k + 2U < rowLoopNum) {
                    const uint32_t rowOff2 = (k + 2U) * R_TILE;
                    const uint32_t r2 = (k + 3U == rowLoopNum) ? (rowActualThisSubBlock - rowOff2) : R_TILE;
                    AscendC::WaitFlag<E::V_MTE2>(ppCur);
                    CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOff2 + rowOffsetThisSubBlock, 0))],
                                sOffCur, r2, W, columnNumPad);
                    AscendC::SetFlag<E::MTE2_V>(ppCur);
                }
                AscendC::PipeBarrier<PIPE_V>();

                if constexpr (W == 512U) {
                    AscendC::Max<float, false>(rm1UbTensor, rm0UbTensor[0], rm0UbTensor[64], uint64_t{0}, rNextRound * 2U, bp);
                    AscendC::Add<float, false>(rs1UbTensor, rs0UbTensor[0], rs0UbTensor[64], uint64_t{0}, rCurRound * 2U, bp);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Max<float, false>(rm0UbTensor, rm1UbTensor[0], rm1UbTensor[64], uint64_t{0}, rNextRound, bp);
                    AscendC::Add<float, false>(rs0UbTensor, rs1UbTensor[0], rs1UbTensor[64], uint64_t{0}, rCurRound, bp);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::BlockReduceMax<float, false>(rm1UbTensor, rm0UbTensor, rNextRound, 0, 1, 1, 8);
                    AscendC::BlockReduceSum<float, false>(rs1UbTensor, rs0UbTensor, rCurRound, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::BlockReduceMax<float, false>(lmUbTensor[rowOffNext], rm1UbTensor,
                                                          rNextRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::BlockReduceSum<float, false>(llUbTensor[rowOffCur], rs1UbTensor,
                                                          rCurRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::Max<float, false>(rm1UbTensor, rm0UbTensor[0], rm0UbTensor[64], uint64_t{0}, rNextRound * 4U, bp);
                    AscendC::Add<float, false>(rs1UbTensor, rs0UbTensor[0], rs0UbTensor[64], uint64_t{0}, rCurRound * 4U, bp);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Max<float, false>(rm0UbTensor, rm1UbTensor[0], rm1UbTensor[64], uint64_t{0}, rNextRound * 2U, bp);
                    AscendC::Add<float, false>(rs0UbTensor, rs1UbTensor[0], rs1UbTensor[64], uint64_t{0}, rCurRound * 2U, bp);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Max<float, false>(rm1UbTensor, rm0UbTensor[0], rm0UbTensor[64], uint64_t{0}, rNextRound, bp);
                    AscendC::Add<float, false>(rs1UbTensor, rs0UbTensor[0], rs0UbTensor[64], uint64_t{0}, rCurRound, bp);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::BlockReduceMax<float, false>(rm0UbTensor, rm1UbTensor, rNextRound, 0, 1, 1, 8);
                    AscendC::BlockReduceSum<float, false>(rs0UbTensor, rs1UbTensor, rCurRound, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::BlockReduceMax<float, false>(lmUbTensor[rowOffNext], rm0UbTensor,
                                                          rNextRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::BlockReduceSum<float, false>(llUbTensor[rowOffCur], rs0UbTensor,
                                                          rCurRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            } else {
                AscendC::Add<float, false>(rs0UbTensor, sCur[0], sCur[64], uint64_t{0}, rCurRound * (W / 128U), bp);
                AscendC::SetFlag<E::V_MTE2>(ppCur);
                AscendC::PipeBarrier<PIPE_V>();

                if constexpr (W == 512U) {
                    AscendC::Add<float, false>(rs1UbTensor, rs0UbTensor[0], rs0UbTensor[64], uint64_t{0}, rCurRound * 2U, bp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add<float, false>(rs0UbTensor, rs1UbTensor[0], rs1UbTensor[64], uint64_t{0}, rCurRound, bp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float, false>(rs1UbTensor, rs0UbTensor, rCurRound, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float, false>(llUbTensor[rowOffCur], rs1UbTensor,
                                                          rCurRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::Add<float, false>(rs1UbTensor, rs0UbTensor[0], rs0UbTensor[64], uint64_t{0}, rCurRound * 4U, bp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add<float, false>(rs0UbTensor, rs1UbTensor[0], rs1UbTensor[64], uint64_t{0}, rCurRound * 2U, bp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add<float, false>(rs1UbTensor, rs0UbTensor[0], rs0UbTensor[64], uint64_t{0}, rCurRound, bp);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float, false>(rs0UbTensor, rs1UbTensor, rCurRound, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float, false>(llUbTensor[rowOffCur], rs0UbTensor,
                                                          rCurRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
        }
        softmaxPingPongFlag += rowLoopNum;
        UpdateGlobalState64(rowActualThisSubBlock, RoundUp(rowActualThisSubBlock, FLOAT_BLOCK_SIZE),
                            curStackTileMod * DM_SLOT_STRIDE, curStackTileMod * FLOAT_VECTOR_SIZE,
                            taskStateSlot * FLOAT_VECTOR_SIZE, isFirstStackTile);
    }

    __aicore__ inline void
    RunVecV2General(AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
                    const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, uint32_t rowActualThisSubBlock,
                    uint32_t rowOffsetThisSubBlock, uint32_t rowNumTile, uint32_t rowLoopNum, uint32_t columnNum,
                    uint32_t columnNumRound, uint32_t columnNumPad, uint32_t isFirstStackTile,
                    uint32_t curStackTileMod, uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                    uint32_t& softmaxPingPongFlag)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t preLoad = 1U;
        for (uint32_t rowLoopIdx = 0U; rowLoopIdx < rowLoopNum + preLoad; ++rowLoopIdx) {
            if (rowLoopIdx < rowLoopNum) {
                const uint32_t pp = softmaxPingPongFlag & 1U;
                const uint32_t rowOff = rowLoopIdx * rowNumTile;
                const uint32_t rCur =
                    (rowLoopIdx + 1U == rowLoopNum) ? (rowActualThisSubBlock - rowOff) : rowNumTile;
                AscendC::WaitFlag<E::V_MTE2>(pp);
                if (rowLoopIdx == 0U) {
#if T019_XRAY_STAGE != 3
                    Arch::CrossCoreWaitFlag(qkReady);
#else
                    (void)qkReady;
#endif
                }
                CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOff + rowOffsetThisSubBlock, 0))],
                            pp * MAX_UB_S_ELEM_NUM, rCur, columnNumRound, columnNumPad);
                AscendC::SetFlag<E::MTE2_V>(pp);
            }
            if (rowLoopIdx >= preLoad) {
                const uint32_t delayedIdx = rowLoopIdx - preLoad;
                const uint32_t pp = (softmaxPingPongFlag - 1U) & 1U;
                const uint32_t sOff = pp * MAX_UB_S_ELEM_NUM;
                const uint32_t rowOff = delayedIdx * rowNumTile;
                const uint32_t rCur =
                    (delayedIdx + 1U == rowLoopNum) ? (rowActualThisSubBlock - rowOff) : rowNumTile;
                const uint32_t rCurRound = RoundUp(rCur, FLOAT_BLOCK_SIZE);

                AscendC::WaitFlag<E::MTE2_V>(pp);
                ScaleS(sOff, rCur, columnNumRound);
                Rowmax(lsUbTensor[sOff], lmUbTensor[rowOff], tvUbTensor, rCurRound, columnNum, columnNumRound);
                CalcExpLocalMaxGeneral(sOff, rCur, rCurRound, columnNum, columnNumRound, rowOff);

                AscendC::WaitFlag<E::MTE3_V>(pp);
                DownCastP(sOff, rCur, columnNumRound);
                AscendC::SetFlag<E::V_MTE3>(pp);
                AscendC::WaitFlag<E::V_MTE3>(pp);
                CopyPUbToGm(gOutput[layoutOutput.GetOffset(MatrixCoord(rowOff + rowOffsetThisSubBlock, 0))], sOff,
                            rCur, columnNumRound, columnNumPad);
                AscendC::SetFlag<E::MTE3_V>(pp);

                Rowsum(lsUbTensor[sOff], llUbTensor[rowOff], tvUbTensor, rCurRound, columnNum, columnNumRound);
                AscendC::SetFlag<E::V_MTE2>(pp);
            }
            if (rowLoopIdx < rowLoopNum) {
                ++softmaxPingPongFlag;
            }
        }
        UpdateGlobalState64(rowActualThisSubBlock, RoundUp(rowActualThisSubBlock, FLOAT_BLOCK_SIZE),
                            curStackTileMod * DM_SLOT_STRIDE, curStackTileMod * FLOAT_VECTOR_SIZE,
                            taskStateSlot * FLOAT_VECTOR_SIZE, isFirstStackTile);
    }
#endif

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      uint32_t isFirstStackTile, uint32_t isLastNoMaskStackTile, uint32_t qSBlockSize,
                                      uint32_t qNBlockSize, uint32_t curStackTileMod, uint32_t taskStateSlot,
                                      Arch::CrossCoreFlag qkReady, uint32_t& softmaxPingPongFlag,
                                      bool isSplitKV = false, bool startsWithMaskTile = false,
                                      bool startsWithMaskThenNomaskFlag = false, bool skipReadyWait = false)
    {
        lastAllDmOne_ = false;
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE);
        uint32_t columnNumPad = layoutInput.stride(0);

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t qNThisSubBlock = (qNBlockSize == 1)   ? 0
                                  : (subBlockIdx == 1) ? (qNBlockSize - qNSplitSubBlock)
                                                       : qNSplitSubBlock;
        uint32_t rowSplitSubBlock = (qNBlockSize == 1) ? (qSBlockSize / 2) : (qSBlockSize * qNSplitSubBlock);
        uint32_t rowActualThisSubBlock = (subBlockIdx == 1) ? (rowNum - rowSplitSubBlock) : rowSplitSubBlock;
        uint32_t rowOffsetThisSubBlock = subBlockIdx * rowSplitSubBlock;
        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        // The idle vector core must still consume this stack's QK-ready flag.
        if (rowActualThisSubBlock == 0) {
#if T019_XRAY_STAGE != 3
            if (!skipReadyWait) {
                Arch::CrossCoreWaitFlag(qkReady);
            }
#else
            (void)qkReady;
            (void)skipReadyWait;
#endif
            return;
        }

#if defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2
        if constexpr (LSE_MODE == LseModeT::NONE && !HAS_SOFTCAP_ && std::is_same_v<ElementOutput, bfloat16_t>) {
            if (!isSplitKV && !startsWithMaskTile && rowActualThisSubBlock <= FLOAT_VECTOR_SIZE) {
                if (columnNum == 512U && columnNumRound == 512U && rowNumTile == 16U && rowLoopNum >= 2U) {
                    RunVecV2FullStack<512U>(gOutput, gInput, layoutOutput, layoutInput, rowActualThisSubBlock,
                                            rowOffsetThisSubBlock, columnNumPad, isFirstStackTile, curStackTileMod,
                                            taskStateSlot, qkReady, softmaxPingPongFlag);
                    return;
                }
                if (columnNum == 1024U && columnNumRound == 1024U && rowNumTile == 8U && rowLoopNum >= 2U) {
                    RunVecV2FullStack<1024U>(gOutput, gInput, layoutOutput, layoutInput, rowActualThisSubBlock,
                                             rowOffsetThisSubBlock, columnNumPad, isFirstStackTile, curStackTileMod,
                                             taskStateSlot, qkReady, softmaxPingPongFlag);
                    return;
                }
                RunVecV2General(gOutput, gInput, layoutOutput, layoutInput, rowActualThisSubBlock,
                                rowOffsetThisSubBlock, rowNumTile, rowLoopNum, columnNum, columnNumRound,
                                columnNumPad, isFirstStackTile, curStackTileMod, taskStateSlot, qkReady,
                                softmaxPingPongFlag);
                return;
            }
        }
#endif

#if defined(FA4_BF16_STATE64) && FA4_BF16_STATE64
        const bool deferBf16State =
            LSE_MODE == LseModeT::NONE && !HAS_SOFTCAP_ &&
            (std::is_same_v<ElementInput, bfloat16_t> || std::is_same_v<ElementInput, float>) &&
            std::is_same_v<ElementOutput, bfloat16_t> && !isSplitKV && !startsWithMaskTile &&
            !startsWithMaskThenNomaskFlag && rescaleThreshold == 0.0f &&
            qNBlockSize == 1U && rowActualThisSubBlock == 64U &&
            ((columnNum == 1024U && rowNumTile == 8U) || (columnNum == 512U && rowNumTile == 16U));
#else
        constexpr bool deferBf16State = false;
#endif
#if defined(V30_SP_PANEL) && (V30_SP_PANEL == 256 || V30_SP_PANEL == 128)
        const bool isPanelSp = (rowNum == 128U && columnNum == 1024U && columnNumPad == 1024U &&
                                qNBlockSize == 1U && !startsWithMaskTile &&
                                std::is_same_v<ElementInput, bfloat16_t> &&
                                std::is_same_v<ElementOutput, bfloat16_t> &&
                                !HAS_SOFTCAP_ && LSE_MODE_ == LseModeT::NONE && FA4_BF16_VEC_V2 == 0);
#else
        constexpr bool isPanelSp = false;
#endif
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                if (startsWithMaskTile && rowLoopIdx == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                }
                // Delay QK-ready until the first S load to overlap scalar setup.
                if (rowLoopIdx == 0) {
#if T019_XRAY_STAGE != 3
                    if (!skipReadyWait) {
                        Arch::CrossCoreWaitFlag(qkReady);
                    }
#else
                    (void)qkReady;
                    (void)skipReadyWait;
#endif
                }
#if defined(V30_SP_PANEL) && (V30_SP_PANEL == 256 || V30_SP_PANEL == 128)
                if (isPanelSp) {
                    CopySGmToUbPanel(gInput, rowOffsetIoGm, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop);
                } else {
                    CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                                columnNumPad);
                }
#else
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
#endif
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                SubCoreCompute<false>(isPanelSp ? gOutput : gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop,
                                      isFirstStackTile, isLastNoMaskStackTile, (delayedRowLoopIdx == 0),
                                      (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound, pingpongFlag,
                                      curStackTileMod, taskStateSlot, isSplitKV, startsWithMaskThenNomaskFlag,
                                      deferBf16State, isPanelSp, rowOffsetIoGm);
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
        if (deferBf16State) {
            CommitFullBf16State(curStackTileMod, taskStateSlot, isFirstStackTile != 0U);
        }
    }

    __aicore__ inline void
    operator()(AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
               AscendC::GlobalTensor<ElementMask> gMask, const LayoutOutput& layoutOutput,
               const LayoutInput& layoutInput, const LayoutInput& layoutMask, GemmCoord actualBlockShape,
               uint32_t isFirstStackTile, uint32_t qSBlockSize, uint32_t qNBlockSize, uint32_t curStackTileMod,
               uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady, uint32_t& softmaxPingPongFlag, int64_t triUp,
               uint32_t triDown, uint32_t kvSStartIdx, uint32_t kvSEndIdx, bool isSplitKV = false)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE_IN_BYTE);
        uint32_t columnNumPad = layoutInput.stride(0);
        uint32_t maskStride = layoutMask.stride(0);
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t qNThisSubBlock = (qNBlockSize == 1)   ? 0
                                  : (subBlockIdx == 1) ? (qNBlockSize - qNSplitSubBlock)
                                                       : qNSplitSubBlock;
        uint32_t rowSplitSubBlock = (qNBlockSize == 1) ? (qSBlockSize / 2) : (qSBlockSize * qNSplitSubBlock);
        uint32_t rowActualThisSubBlock = (subBlockIdx == 1) ? (rowNum - rowSplitSubBlock) : rowSplitSubBlock;
        uint32_t rowOffsetThisSubBlock = subBlockIdx * rowSplitSubBlock;

        uint32_t tokenNumPerHeadThisSubBlock = Min(qSBlockSize, rowActualThisSubBlock);
        uint32_t maskOffsetThisSubBlock = (qNBlockSize == 1) ? rowOffsetThisSubBlock : 0;

        uint32_t gmOffsetMaskRow;
        uint32_t gmOffsetMaskColumn;
        uint32_t maskColumn;
        uint32_t addMaskUbOffset;
        int64_t diagColLocal = triUp - static_cast<int64_t>(kvSStartIdx);
        if (diagColLocal >= 0) {
            uint32_t diagU = static_cast<uint32_t>(diagColLocal);
            addMaskUbOffset = RoundDown(diagU, BLOCK_SIZE_IN_BYTE);
            gmOffsetMaskRow = diagU - addMaskUbOffset;
            gmOffsetMaskColumn = 0;
            maskColumn = columnNum - addMaskUbOffset;
        } else {
            gmOffsetMaskRow = 0;
            // A diagonal farther left than this Q tile masks every element.
            // Use an equivalent in-range all-one triangle slice, including
            // append writeback blocks far beyond the causal visible range.
            gmOffsetMaskColumn =
                static_cast<uint32_t>(AscendC::Std::min(-diagColLocal, static_cast<int64_t>(qSBlockSize)));
            maskColumn = columnNum;
            addMaskUbOffset = 0;
        }
        uint32_t maskColumnRound = RoundUp(maskColumn, BLOCK_SIZE_IN_BYTE);

        int64_t offsetMask =
            layoutMask.GetOffset(MatrixCoord(gmOffsetMaskRow + maskOffsetThisSubBlock, gmOffsetMaskColumn));
        auto gMaskThisSubBlock = gMask[offsetMask];
        auto layoutMaskThisSubBlock = layoutMask;

        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }
        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                // loop 0 mask load before cross core sync
                if (rowLoopIdx == 0) {
                    // the token idx of the start token of the prologue part
                    uint32_t proTokenIdx = rowOffsetCurLoop % tokenNumPerHeadThisSubBlock;
                    // the token num of the prologue part
                    uint32_t proTokenNum =
                        Min(rowNumCurLoop, (tokenNumPerHeadThisSubBlock - proTokenIdx)) % tokenNumPerHeadThisSubBlock;
                    // the token num of the epilogue part
                    uint32_t integralHeadNum = (rowNumCurLoop - proTokenNum) / tokenNumPerHeadThisSubBlock;
                    // the number of integral heads within a cycle
                    uint32_t epiTokenNum = rowNumCurLoop - proTokenNum - integralHeadNum * tokenNumPerHeadThisSubBlock;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                    CopyMaskGmToUb(gMaskThisSubBlock, maskColumn, maskColumnRound, maskStride,
                                   tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum, epiTokenNum,
                                   false);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                // EVENT_ID2 starts set; also wait for both unmasked P stores before mask conversion.
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                UpCastMask<half, ElementMask>(maskUbTensor16, maskUbTensor, rowNumCurLoop, columnNumRound);
                UpCastMask<float, half>(maskUbTensor32, maskUbTensor16, rowNumCurLoop, columnNumRound);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                if constexpr (HAS_SOFTCAP_) {
                    ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                }
                ApplyMask((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound, maskColumnRound,
                          addMaskUbOffset);
                // P and mask share UB: finish SubCoreCompute (CopyP + Set EVENT_ID0)
                // before prefetching the next mask tile.
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                SubCoreCompute<true>(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile, 0,
                                     (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound,
                                     pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV);
                // next loop mask load (after P copy releases shared UB via EVENT_ID0)
                if (rowLoopIdx < rowLoopNum) {
                    uint32_t nextRowOffsetCurLoop = rowLoopIdx * rowNumTile;
                    uint32_t nextRowNumCurLoop =
                        (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - nextRowOffsetCurLoop) : rowNumTile;
                    uint32_t proTokenIdx = nextRowOffsetCurLoop % tokenNumPerHeadThisSubBlock;
                    uint32_t proTokenNum = Min(nextRowNumCurLoop, (tokenNumPerHeadThisSubBlock - proTokenIdx)) %
                                           tokenNumPerHeadThisSubBlock;
                    uint32_t integralHeadNum = (nextRowNumCurLoop - proTokenNum) / tokenNumPerHeadThisSubBlock;
                    uint32_t epiTokenNum =
                        nextRowNumCurLoop - proTokenNum - integralHeadNum * tokenNumPerHeadThisSubBlock;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                    CopyMaskGmToUb(gMaskThisSubBlock, maskColumn, maskColumnRound, maskStride,
                                   tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum, epiTokenNum,
                                   false);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

    __aicore__ inline void
    operator()(AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
               AscendC::GlobalTensor<ElementMask> gMask, const LayoutOutput& layoutOutput,
               const LayoutInput& layoutInput, const LayoutInput& layoutMask, GemmCoord actualBlockShape,
               uint32_t isFirstStackTile, uint32_t qSBlockSize, uint32_t qNBlockSize, uint32_t curStackTileMod,
               uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady, uint32_t& softmaxPingPongFlag, int64_t kvSStartIdx,
               bool doTriUPreMask, bool doTriUNextMask, int64_t preTokenStartLen, int64_t preTokenEndLen,
               int64_t nextTokenStartLen, int64_t nextTokenEndLen, bool isSplitKV = false)
    {
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        uint32_t columnNumRound = RoundUp(columnNum, BLOCK_SIZE_IN_BYTE);
        uint32_t columnNumPad = layoutInput.stride(0);
        uint32_t maskStride = layoutMask.stride(0);
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t qNThisSubBlock = (qNBlockSize == 1)   ? 0
                                  : (subBlockIdx == 1) ? (qNBlockSize - qNSplitSubBlock)
                                                       : qNSplitSubBlock;
        uint32_t rowSplitSubBlock = (qNBlockSize == 1) ? (qSBlockSize / 2) : (qSBlockSize * qNSplitSubBlock);
        uint32_t rowActualThisSubBlock = (subBlockIdx == 1) ? (rowNum - rowSplitSubBlock) : rowSplitSubBlock;
        uint32_t rowOffsetThisSubBlock = subBlockIdx * rowSplitSubBlock;

        uint32_t tokenNumPerHeadThisSubBlock = Min(qSBlockSize, rowActualThisSubBlock);
        uint32_t maskOffsetThisSubBlock = (qNBlockSize == 1) ? rowOffsetThisSubBlock : 0;

        uint32_t addMaskUbOffset = 0;

        uint32_t gmOffsetMaskRowPre = 0;
        uint32_t gmOffsetMaskColumnPre = 0;
        uint32_t maskColumnPre = 0;

        uint32_t gmOffsetMaskRowNext = 0;
        uint32_t gmOffsetMaskColumnNext = 0;
        uint32_t maskColumnNext = 0;
        if (doTriUPreMask) {
            if (preTokenStartLen > kvSStartIdx) {
                gmOffsetMaskRowPre = preTokenStartLen - kvSStartIdx - 1;
                gmOffsetMaskColumnPre = 0;
                maskColumnPre = columnNumRound;
            } else {
                gmOffsetMaskRowPre = 0;
                gmOffsetMaskColumnPre = kvSStartIdx - preTokenStartLen + 1;
                maskColumnPre = columnNumRound;
            }
        }
        if (doTriUNextMask) {
            if (nextTokenStartLen > kvSStartIdx) {
                gmOffsetMaskRowNext = nextTokenStartLen - kvSStartIdx;
                gmOffsetMaskColumnNext = 0;
                maskColumnNext = columnNumRound;
            } else {
                gmOffsetMaskRowNext = 0;
                gmOffsetMaskColumnNext = kvSStartIdx - nextTokenStartLen;
                maskColumnNext = columnNumRound;
            }
        }
        uint32_t columnNumRoundPre = RoundUp(maskColumnPre, BLOCK_SIZE_IN_BYTE);
        int64_t offsetMaskPre =
            layoutMask.GetOffset(MatrixCoord(gmOffsetMaskRowPre + maskOffsetThisSubBlock, gmOffsetMaskColumnPre));
        auto gMaskThisSubBlockPre = gMask[offsetMaskPre];

        uint32_t columnNumRoundNext = RoundUp(maskColumnNext, BLOCK_SIZE_IN_BYTE);
        int64_t offsetMaskNext =
            layoutMask.GetOffset(MatrixCoord(gmOffsetMaskRowNext + maskOffsetThisSubBlock, gmOffsetMaskColumnNext));
        auto gMaskThisSubBlockNext = gMask[offsetMaskNext];
        uint32_t maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1;

        if (rowActualThisSubBlock == 0) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }

        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; rowLoopIdx++) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                // loop 0 mask load before cross core sync
                if (rowLoopIdx == 0) {
                    // the token idx of the start token of the prologue part
                    uint32_t proTokenIdx = rowOffsetCurLoop % tokenNumPerHeadThisSubBlock;
                    // the token num of the prologue part
                    uint32_t proTokenNum =
                        Min(rowNumCurLoop, (tokenNumPerHeadThisSubBlock - proTokenIdx)) % tokenNumPerHeadThisSubBlock;
                    // the token num of the epilogue part
                    uint32_t integralHeadNum = (rowNumCurLoop - proTokenNum) / tokenNumPerHeadThisSubBlock;
                    // the number of integral heads within a cycle
                    uint32_t epiTokenNum = rowNumCurLoop - proTokenNum - integralHeadNum * tokenNumPerHeadThisSubBlock;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                    if (doTriUPreMask && doTriUNextMask) {
                        CopyMaskGmToUb(gMaskThisSubBlockPre, maskColumnPre, columnNumRoundPre, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, false);
                    } else if (doTriUPreMask) {
                        CopyMaskGmToUb(gMaskThisSubBlockPre, maskColumnPre, columnNumRoundPre, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, false);
                    } else if (doTriUNextMask) {
                        CopyMaskGmToUb(gMaskThisSubBlockNext, maskColumnNext, columnNumRoundNext, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, true);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    Arch::CrossCoreWaitFlag(qkReady);
                }
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                CopySGmToUb(gInputCurLoop, (pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound,
                            columnNumPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1) % 2;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                // SWA mask conversion must wait for the aliased P staging buffers.
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                if (doTriUPreMask && doTriUNextMask) {
                    OperatePreMaskUb(rowNumCurLoop, columnNumRound);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                    ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                    if constexpr (HAS_SOFTCAP_) {
                        ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                    }
                    ApplyMask((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound, columnNumRoundPre,
                              addMaskUbOffset);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
                    if (doTriUNextMask) {
                        uint32_t proTokenIdx = rowOffsetCurLoop % tokenNumPerHeadThisSubBlock;
                        // the token num of the prologue part
                        uint32_t proTokenNum = Min(rowNumCurLoop, (tokenNumPerHeadThisSubBlock - proTokenIdx)) %
                                               tokenNumPerHeadThisSubBlock;
                        // the token num of the epilogue part
                        uint32_t integralHeadNum = (rowNumCurLoop - proTokenNum) / tokenNumPerHeadThisSubBlock;
                        // the number of integral heads within a cycle
                        uint32_t epiTokenNum =
                            rowNumCurLoop - proTokenNum - integralHeadNum * tokenNumPerHeadThisSubBlock;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
                        CopyMaskGmToUb(gMaskThisSubBlockNext, maskColumnNext, columnNumRoundNext, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, true);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
                        OperateNextMaskUb(rowNumCurLoop, columnNumRound);
                        ApplyMask((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound, columnNumRoundNext,
                                  addMaskUbOffset);
                    }
                } else if (doTriUPreMask) {
                    OperatePreMaskUb(rowNumCurLoop, columnNumRound);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                    ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                    if constexpr (HAS_SOFTCAP_) {
                        ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                    }
                    ApplyMask((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound, columnNumRoundPre,
                              addMaskUbOffset);
                } else if (doTriUNextMask) {
                    OperateNextMaskUb(rowNumCurLoop, columnNumRound);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                    ScaleS((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                    if constexpr (HAS_SOFTCAP_) {
                        ApplySoftcap((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound);
                    }
                    ApplyMask((pingpongFlag * MAX_UB_S_ELEM_NUM), rowNumCurLoop, columnNumRound, columnNumRoundNext,
                              addMaskUbOffset);
                }
                // P and mask share UB: finish SubCoreCompute (CopyP + Set EVENT_ID0)
                // before prefetching the next mask tile.
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput.GetTileLayout(MatrixCoord(rowNumCurLoop, columnNum));
                SubCoreCompute<true>(gOutputCurLoop, layoutOutputCurLoop, rowOffsetCurLoop, isFirstStackTile, 0,
                                     (delayedRowLoopIdx == 0), (delayedRowLoopIdx == rowLoopNum - 1), columnNumRound,
                                     pingpongFlag, curStackTileMod, taskStateSlot, isSplitKV, false);
                // next loop mask load (after P copy releases shared UB via EVENT_ID0)
                if (rowLoopIdx < rowLoopNum) {
                    uint32_t nextRowOffsetCurLoop = rowLoopIdx * rowNumTile;
                    uint32_t nextRowNumCurLoop =
                        (rowLoopIdx == rowLoopNum - 1) ? (rowActualThisSubBlock - nextRowOffsetCurLoop) : rowNumTile;
                    uint32_t proTokenIdx = nextRowOffsetCurLoop % tokenNumPerHeadThisSubBlock;
                    uint32_t proTokenNum = Min(nextRowNumCurLoop, (tokenNumPerHeadThisSubBlock - proTokenIdx)) %
                                           tokenNumPerHeadThisSubBlock;
                    uint32_t integralHeadNum = (nextRowNumCurLoop - proTokenNum) / tokenNumPerHeadThisSubBlock;
                    uint32_t epiTokenNum =
                        nextRowNumCurLoop - proTokenNum - integralHeadNum * tokenNumPerHeadThisSubBlock;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
                    if (doTriUPreMask && doTriUNextMask) {
                        CopyMaskGmToUb(gMaskThisSubBlockPre, maskColumnPre, columnNumRoundPre, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, false);
                    } else if (doTriUPreMask) {
                        CopyMaskGmToUb(gMaskThisSubBlockPre, maskColumnPre, columnNumRoundPre, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, false);
                    } else if (doTriUNextMask) {
                        CopyMaskGmToUb(gMaskThisSubBlockNext, maskColumnNext, columnNumRoundNext, maskStride,
                                       tokenNumPerHeadThisSubBlock, proTokenIdx, proTokenNum, integralHeadNum,
                                       epiTokenNum, true);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
    }

  private:
    float scaleValue;
    float softcapValue;
    // FA4 阈值跳过:当某行新旧 rowmax 的增量(自然对数域,已含 scale)不超过该阈值时,
    // 保持旧 rowmax 作为平移基准,从而令 correction dm=exp(0)=1,跳过对 gl/O 的 rescale。
    // <=0 表示关闭该优化,退回逐块更新的原始行为。阈值语义见 op-notes/FAV4.md。
    float rescaleThreshold{0.0f};
#if V34_BATCH16_1DMA && V30_DUAL_Q && V30_SP_PANEL == 128
    AscendC::LocalTensor<float> turboMx2_;
    AscendC::LocalTensor<float> turboMx3_;
    AscendC::LocalTensor<float> turboBrc_;
    AscendC::LocalTensor<uint32_t> turboGidx_;
    AscendC::LocalTensor<bfloat16_t> turboP0_;

#if V49_GROUP_SCALAR_ADDS
    AscendC::LocalTensor<float> v49True_, v49Box_;
#if R81_V49_UNIF_MAX
    float v49Ref_[8];
    uint32_t v49Uniform_ = 0U;
#endif
#endif

#endif
#if V33_SM_PAIR_PIPE && V30_DUAL_Q && V30_SP_PANEL == 128
    AscendC::LocalTensor<float> turboSum_;
#endif
    AscendC::LocalTensor<float> lsUbTensor;
    AscendC::LocalTensor<ElementOutput> lpUbTensor;
    AscendC::LocalTensor<float> rm0UbTensor;
    AscendC::LocalTensor<float> rm1UbTensor;
    AscendC::LocalTensor<float> rs0UbTensor;
    AscendC::LocalTensor<float> rs1UbTensor;
    AscendC::LocalTensor<float> bf16AlphaUbTensor;
    AscendC::LocalTensor<ElementMask> maskUbTensor;
    AscendC::LocalTensor<half> maskUbTensor16;
    AscendC::LocalTensor<float> maskUbTensor32;
    AscendC::LocalTensor<float> lmUbTensor;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> softcapUbTensor;
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE && defined(R117_ILV_FA16) && R117_ILV_FA16
    AscendC::LocalTensor<float> fa16Ls0_;
#if R117_ILV_FA16 == 2
    AscendC::LocalTensor<float> fa16Ls1_;
#else
    AscendC::LocalTensor<bfloat16_t> fa16S1_;
#endif
    AscendC::LocalTensor<bfloat16_t> fa16S0_;
    AscendC::LocalTensor<bfloat16_t> fa16P0_;
    AscendC::LocalTensor<bfloat16_t> fa16P1_;
    AscendC::LocalTensor<float> fa16Sh_;
    AscendC::LocalTensor<float> fa16Mx_;
    AscendC::LocalTensor<float> fa16Gl_;
#endif
    bool lastAllDmOne_ = false;
};

// T018-FP16-W1024: 128-lane half Online Softmax (FP16 S/P, in-place Exp<half>, FP32 gm/gl/dm/O).
template <class OutputType_, class InputType_, class MaskType_, LseModeT LSE_MODE_, bool HAS_SOFTCAP_>
class BlockEpilogue<EpilogueAtlasA2OnlineSoftmaxT<LSE_MODE_, half, HAS_SOFTCAP_>, OutputType_, InputType_, MaskType_> {
  public:
    using DispatchPolicy = EpilogueAtlasA2OnlineSoftmaxT<LSE_MODE_, half, HAS_SOFTCAP_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using ElementOutput = typename OutputType_::Element; // half
    using ElementInput = typename InputType_::Element;   // half
    using ElementMask = typename MaskType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = typename InputType_::Layout;
    using LayoutMask = typename MaskType_::Layout;

    static constexpr LseModeT LSE_MODE = DispatchPolicy::LSE_MODE;

    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t HALF_BLOCK_SIZE = 16;
    static constexpr uint32_t INT8_BLOCK_SIZE = 32;
    static constexpr uint32_t HALF_VECTOR_SIZE = 128;
    static constexpr uint32_t REPEAT_SIZE_IN_BYTE = 256;
    static constexpr uint32_t UB_UINT8_VECTOR_SIZE = 1024;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 16384;
    static constexpr uint32_t MAX_UB_S_ELEM_NUM = 16384; // 16 rows x 1024 half = 32 KB per pingpong slot
    static constexpr uint32_t MAX_TAIL_F32_ELEMS = 8192; // 32 KB scratch at [65536, 98304) for non-1024 tails
    static constexpr uint32_t DIRECT_REDUCED_OFFSET = 6 * UB_UINT8_VECTOR_SIZE / sizeof(float);
    static constexpr uint32_t MAX_ROW_NUM_SUB_CORE = 256;
    static constexpr uint32_t ALPHA_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE; // [180224, 183296): 3 x 256 float
    static constexpr float LOG_P_SCALE = 4.8203125f; // exp(4.8203125) = 124.004 <= 127 (zero Muls, cancels in go/gl!)

    __aicore__ inline BlockEpilogue() {}
    __aicore__ inline ~BlockEpilogue() {}

    __aicore__ inline bool LastAllDmOne() const
    {
        return lastAllDmOne_;
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, float scaleValue_, float softcapValue_,
                                float rescaleThreshold_ = 0.0f)
    {
        constexpr uint32_t LS_UB_TENSOR_OFFSET = 0;                       // [0, 65536): 2 x 32KB half pingpong
        constexpr uint32_t TAIL_F32_UB_OFFSET = 4 * UB_UINT8_BLOCK_SIZE;  // [65536, 98304): 32KB float tail scratch
        constexpr uint32_t LP_UB_TENSOR_OFFSET = 6 * UB_UINT8_BLOCK_SIZE; // [98304, 131072): 2 x 16KB int8 P pingpong
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t LM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 8 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE;
        constexpr uint32_t LL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 2 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 5 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t DM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 8 * REPEAT_SIZE_IN_BYTE;

        scaleValue = scaleValue_;
        softcapValue = softcapValue_;
        rescaleThreshold = rescaleThreshold_;
        lsUbTensor = resource.ubBuf.template GetBufferByByte<half>(LS_UB_TENSOR_OFFSET);
        tailF32UbTensor = resource.ubBuf.template GetBufferByByte<float>(TAIL_F32_UB_OFFSET);
        lpUbTensor = resource.ubBuf.template GetBufferByByte<ElementOutput>(LP_UB_TENSOR_OFFSET);
        lmUbTensor = resource.ubBuf.template GetBufferByByte<float>(LM_UB_TENSOR_OFFSET);
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        alphaUbTensor = resource.ubBuf.template GetBufferByByte<float>(ALPHA_UB_TENSOR_OFFSET);
        llUbTensor = resource.ubBuf.template GetBufferByByte<float>(LL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
        // [184320, 196608): 12 KB free UB above vMeanUbTensor (183808..184320), disjoint from all live state.
        extraHalfUbTensor = resource.ubBuf.template GetBufferByByte<half>(184320U);
    }

    __aicore__ inline void SetVecMaskF32(uint32_t len)
    {
        if (len == 0U || len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        } else {
            AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(0), (static_cast<uint64_t>(1) << len) - 1U);
        }
    }

    __aicore__ inline void SetVecMaskHalf(uint32_t len)
    {
        if (len == 0U || len >= HALF_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            uint32_t hi = len - FLOAT_VECTOR_SIZE;
            uint64_t hiMask = (hi >= 64U) ? UINT64_MAX : ((static_cast<uint64_t>(1) << hi) - 1U);
            AscendC::SetVectorMask<int8_t>(hiMask, UINT64_MAX);
        } else {
            AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(0), (static_cast<uint64_t>(1) << len) - 1U);
        }
    }

    __aicore__ inline void SetBlockReduceMaskF32(uint32_t len)
    {
        if (len > 8U || len < 1U) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            return;
        }
        uint64_t subMask = (static_cast<uint64_t>(1) << len) - 1U;
        uint64_t maskValue = (subMask << 48) + (subMask << 32) + (subMask << 16) + subMask + (subMask << 56) +
                             (subMask << 40) + (subMask << 24) + (subMask << 8);
        AscendC::SetVectorMask<int8_t>(maskValue, maskValue);
    }

    __aicore__ inline void SetVcgMaskHalf(uint32_t len)
    {
        if (len >= 16U || len < 1U) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            return;
        }
        uint64_t subMask = (static_cast<uint64_t>(1) << len) - 1U;
        uint64_t maskValue = (subMask << 48) | (subMask << 32) | (subMask << 16) | subMask;
        AscendC::SetVectorMask<int8_t>(maskValue, maskValue);
    }

    __aicore__ inline void NarrowMaxF32(const AscendC::LocalTensor<float>& srcUb,
                                        const AscendC::LocalTensor<float>& outUb,
                                        const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound,
                                        uint32_t numElems, uint32_t numElemsAligned)
    {
        const uint32_t partialRowBlocks = CeilDiv(numElems, FLOAT_VECTOR_SIZE);
        const auto reduced = partial[DIRECT_REDUCED_OFFSET];
        for (uint32_t v = 0; v < numElems; v += FLOAT_VECTOR_SIZE) {
            const uint32_t valid = AscendC::Std::min(numElems - v, FLOAT_VECTOR_SIZE);
            const uint64_t mask = (valid == FLOAT_VECTOR_SIZE) ? UINT64_MAX : ((static_cast<uint64_t>(1) << valid) - 1U);
            AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(0), mask);
            AscendC::BlockReduceMax<float, false>(partial[v / FLOAT_BLOCK_SIZE], srcUb[v], numRowsRound, 0,
                                                  partialRowBlocks, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t validSlots = (partialRowBlocks - 1U) * FLOAT_BLOCK_SIZE +
                                    CeilDiv(numElems - (partialRowBlocks - 1U) * FLOAT_VECTOR_SIZE, FLOAT_BLOCK_SIZE);
        SetVecMaskF32(validSlots);
        AscendC::BlockReduceMax<float, false>(reduced, partial, numRowsRound, 0, 1, 1, partialRowBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        SetBlockReduceMaskF32(partialRowBlocks);
        AscendC::BlockReduceMax<float, false>(outUb, reduced, numRowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
    }

    __aicore__ inline void NarrowSumF32(const AscendC::LocalTensor<float>& srcUb,
                                        const AscendC::LocalTensor<float>& outUb,
                                        const AscendC::LocalTensor<float>& partial, uint32_t numRowsRound,
                                        uint32_t numElems, uint32_t numElemsAligned)
    {
        const uint32_t partialRowBlocks = CeilDiv(numElems, FLOAT_VECTOR_SIZE);
        const auto reduced = partial[DIRECT_REDUCED_OFFSET];
        for (uint32_t v = 0; v < numElems; v += FLOAT_VECTOR_SIZE) {
            const uint32_t valid = AscendC::Std::min(numElems - v, FLOAT_VECTOR_SIZE);
            const uint64_t mask = (valid == FLOAT_VECTOR_SIZE) ? UINT64_MAX : ((static_cast<uint64_t>(1) << valid) - 1U);
            AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(0), mask);
            AscendC::BlockReduceSum<float, false>(partial[v / FLOAT_BLOCK_SIZE], srcUb[v], numRowsRound, 0,
                                                  partialRowBlocks, 1, numElemsAligned / FLOAT_BLOCK_SIZE);
        }
        AscendC::PipeBarrier<PIPE_V>();
        const uint32_t validSlots = (partialRowBlocks - 1U) * FLOAT_BLOCK_SIZE +
                                    CeilDiv(numElems - (partialRowBlocks - 1U) * FLOAT_VECTOR_SIZE, FLOAT_BLOCK_SIZE);
        SetVecMaskF32(validSlots);
        AscendC::BlockReduceSum<float, false>(reduced, partial, numRowsRound, 0, 1, 1, partialRowBlocks);
        AscendC::PipeBarrier<PIPE_V>();
        SetBlockReduceMaskF32(partialRowBlocks);
        AscendC::BlockReduceSum<float, false>(outUb, reduced, numRowsRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
    }

    __aicore__ inline void MaskInvalidTailCols(const AscendC::LocalTensor<half>& sTile, uint32_t numRows,
                                               uint32_t columnNum, uint32_t columnNumRound, half fillVal)
    {
        if (columnNum >= columnNumRound) {
            return;
        }
        const uint32_t blk32 = (columnNum / 32U) * 32U;
        const uint32_t loBit = columnNum - blk32;
        const uint32_t hiBit = columnNumRound - blk32; // <= 32
        const uint64_t hiMask = (hiBit >= 64U) ? UINT64_MAX : ((static_cast<uint64_t>(1) << hiBit) - 1U);
        const uint64_t loMask = (static_cast<uint64_t>(1) << loBit) - 1U;
        const uint64_t invMask = hiMask ^ loMask;
        AscendC::SetVectorMask<int8_t>(static_cast<uint64_t>(0), invMask);
        AscendC::Duplicate<half, false>(sTile[blk32], fillVal, static_cast<uint64_t>(0), numRows, 1,
                                        columnNumRound / HALF_BLOCK_SIZE);
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RowmaxHalf(const AscendC::LocalTensor<half>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                      uint32_t numRowsRound, uint32_t numElems, uint32_t numElemsAligned)
    {
        auto b = tailF32UbTensor.template ReinterpretCast<half>();
        auto b0 = b[0];
#ifdef T021_RS_SHIFT32
        auto b1 = b[8192 + 16];
#else
        auto b1 = b[8192];
#endif
        auto stage2Half = tvUbTensor.template ReinterpretCast<half>();
        auto outHalf = stage2Half[1024];

#if T016_KV_STACK == 4096
        if (numElems == 4096U && numElemsAligned == 4096U) {
            constexpr uint32_t R4 = 4U;
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), R4 * 16U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R4 * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), R4 * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R4 * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), R4,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(stage2Half, b0, R4, 0, 2, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(8U);
            AscendC::BlockReduceMax<half, false>(outHalf, stage2Half, 1, 0, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
#endif
        if (numElems == 2048U && numElemsAligned == 2048U) {
#if T019_FAST_REDUCE == 1
            // Direct contiguous 16-to-1 BlockReduceMax<half> (srcRepStride=8, zero stride-16 bank conflict)
            // numRowsRound*16 repeats -> numRowsRound*128 half contiguous in b0 (<= 1024 half)
            AscendC::BlockReduceMax<half, false>(b0, srcUb, numRowsRound * 16U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(stage2Half, b0, numRowsRound, 0, 2, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(8U);
            AscendC::BlockReduceMax<half, false>(outHalf, stage2Half, numRowsRound / 8U, 0, 1, 1, 8);
#if T020_FAST_SHIFT
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            }
#endif
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
#elif T019_FAST_REDUCE == 3 || T019_FAST_REDUCE == 4
#if T019_FAST_REDUCE == 4
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[16], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
#else
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
#endif
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound / 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound / 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound / 8U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(outHalf, b0, numRowsRound / 8U, 0, 1, 1, 8);
#if T020_FAST_SHIFT
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            }
#endif
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
#else
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(stage2Half, b1, numRowsRound, 0, 2, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(8U);
            AscendC::BlockReduceMax<half, false>(outHalf, stage2Half, numRowsRound / 8U, 0, 1, 1, 8);
#if T020_FAST_SHIFT
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            }
#endif
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
#endif
            return;
        }
        if (numElems == 1024U && numElemsAligned == 1024U) {
#if T019_FAST_REDUCE == 1
            // numRowsRound*8 repeats -> numRowsRound*64 half contiguous in b0 (<= 1024 half = 2KB)
            AscendC::BlockReduceMax<half, false>(b0, srcUb, numRowsRound * 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            auto st2 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32, b0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(st2, f32, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, false>(outUb, st2, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#elif T019_FAST_REDUCE == 3 || T019_FAST_REDUCE == 4
#if T019_FAST_REDUCE == 4
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[16], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
#else
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
#endif
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound / 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound / 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound / 8U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(outHalf, b1, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
#else
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(stage2Half, b0, numRowsRound, 0, 2, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(8U);
            AscendC::BlockReduceMax<half, false>(outHalf, stage2Half, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
#endif
            return;
        }
        if (numElems == 512U && numElemsAligned == 512U) {
            AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(stage2Half, b1, numRowsRound, 0, 2, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(8U);
            AscendC::BlockReduceMax<half, false>(outHalf, stage2Half, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        if (numElems == 256U && numElemsAligned == 256U) {
            // numRowsRound*2 repeats -> numRowsRound*16 half contiguous -> numRowsRound/8 repeats -> numRowsRound half
            AscendC::BlockReduceMax<half, false>(b0, srcUb, numRowsRound * 2U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<half, false>(outHalf, b0, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        if (numElemsAligned <= 128U) {
            // Fast FP16 tail path (e.g., S=16450 tail: numElems=66, numElemsAligned=96) — zero FP32 cast!
            MaskInvalidTailCols(srcUb, numRowsRound, numElems, numElemsAligned, static_cast<half>(-65504.0f));
            const uint32_t nBlk = numElemsAligned / HALF_BLOCK_SIZE;
            SetVecMaskHalf(numElemsAligned);
            AscendC::BlockReduceMax<half, false>(stage2Half, srcUb, numRowsRound, 0, 2, 1, nBlk);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(nBlk);
            AscendC::BlockReduceMax<half, false>(outHalf, stage2Half, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        // Arbitrary tail (supports any numElems <= 2048 in 512-col chunks, always <= 32KB FP32 scratch)
        auto right = tvUbTensor[1408];
        if (numElemsAligned <= 1024U) {
            AscendC::Cast<float, half, false>(tailF32UbTensor, srcUb, AscendC::RoundMode::CAST_NONE,
                                              static_cast<uint64_t>(0),
                                              CeilDiv(numRowsRound * numElemsAligned, FLOAT_VECTOR_SIZE),
                                              AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            if (numElems > 512U) {
                NarrowMaxF32(tailF32UbTensor, outUb, tvUbTensor, numRowsRound, 512U, numElemsAligned);
                NarrowMaxF32(tailF32UbTensor[512], right, tvUbTensor, numRowsRound, numElems - 512U, numElemsAligned);
                SetVecMaskF32(numRowsRound);
                AscendC::Max<float, false>(outUb, outUb, right, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                return;
            }
            NarrowMaxF32(tailF32UbTensor, outUb, tvUbTensor, numRowsRound, numElems, numElemsAligned);
            return;
        }
        // 1024 < numElemsAligned <= 2048: row-strided 512-col chunks (numRowsRound <= 8 -> <= 4096 floats per chunk)
        for (uint32_t colBase = 0U; colBase < numElems; colBase += 512U) {
            const uint32_t chunkElems = AscendC::Std::min(512U, numElems - colBase);
            const uint32_t chunkAligned = RoundUp(chunkElems, FLOAT_VECTOR_SIZE);
            const uint32_t safeRows = AscendC::Std::min(numRowsRound, MAX_UB_S_ELEM_NUM / numElemsAligned);
            for (uint32_t r = 0U; r < safeRows; ++r) {
                AscendC::Cast<float, half, false>(
                    tailF32UbTensor[r * chunkAligned], srcUb[r * numElemsAligned + colBase],
                    AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0), chunkAligned / FLOAT_VECTOR_SIZE,
                    AscendC::UnaryRepeatParams(1, 1, 8, 4));
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (colBase == 0U) {
                NarrowMaxF32(tailF32UbTensor, outUb, tvUbTensor, numRowsRound, chunkElems, chunkAligned);
            } else {
                NarrowMaxF32(tailF32UbTensor, right, tvUbTensor, numRowsRound, chunkElems, chunkAligned);
                SetVecMaskF32(numRowsRound);
                AscendC::Max<float, false>(outUb, outUb, right, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
        }
    }

    __aicore__ inline void RowsumHalf(const AscendC::LocalTensor<half>& srcUb, const AscendC::LocalTensor<float>& outUb,
                                      uint32_t numRowsRound, uint32_t numElems, uint32_t numElemsAligned,
                                      uint32_t sUbOffsetForScratch = 0U)
    {
#if T020_ALL_OOP
        auto b = (numElems == 2048U && numElemsAligned == 2048U) ? lsUbTensor[sUbOffsetForScratch]
                                                                 : tailF32UbTensor.template ReinterpretCast<half>();
#else
        (void)sUbOffsetForScratch;
        auto b = tailF32UbTensor.template ReinterpretCast<half>();
#endif
#ifdef T021_RS_SHIFT32
        auto b0 = b[16];        // +32B bank shift
        auto b1 = b[8192 + 32]; // +64B bank shift
#else
        auto b0 = b[0];    // [0..16383] B
        auto b1 = b[8192]; // [16384..32767] B
#endif

#if T016_KV_STACK == 4096
        if (numElems == 4096U && numElemsAligned == 4096U) {
            constexpr uint32_t R4 = 4U;
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), R4 * 16U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R4 * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), R4 * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R4 * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), R4,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            // b0 holds 4*128 half (max 32*124=3968) -> BlockReduceSum<half> -> 4*8 half (max 512*124=63,488 < 65,504).
            AscendC::BlockReduceSum<half, false>(b1, b0, R4, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            AscendC::Cast<float, half, false>(f32, b1, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0), 1,
                                              AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, f32, 1, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
#endif
        if (numElems == 2048U && numElemsAligned == 2048U) {
#if T019_FAST_REDUCE == 1
            // 16-to-1 contiguous BlockReduceSum<half>: max = 16*124 = 1984
            AscendC::BlockReduceSum<half, false>(b0, srcUb, numRowsRound * 16U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            // 16-to-1 again: numRowsRound*8 half (max = 256*124 = 31744 < 65504, zero FP16 overflow!)
            AscendC::BlockReduceSum<half, false>(b1, b0, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            AscendC::Cast<float, half, false>(f32, b1, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound / 8U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, f32, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#elif T019_FAST_REDUCE == 3 || T019_FAST_REDUCE == 4
#if T019_FAST_REDUCE == 4
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[16], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
#else
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
#endif
            AscendC::PipeBarrier<PIPE_V>();
            // 128 -> 64 -> 32 -> 16 in half (max 128*124=15872 < 65504, zero overflow), then exact FP32 final 16 -> 1!
            AscendC::Add<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound / 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound / 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound / 8U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            auto f64 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32, b0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound / 4U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(f64, f32[0], f32[8], static_cast<uint64_t>(0), numRowsRound / 8U,
                                       AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, f64, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#elif T019_FAST_REDUCE == 2
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            // b1 holds numRowsRound*128 half (max 16*124=1984) -> BlockReduceSum<half> -> numRowsRound*8 half (max 31744)
            AscendC::BlockReduceSum<half, false>(b0, b1, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            AscendC::Cast<float, half, false>(f32, b0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound / 8U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, f32, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#else
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 8U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            auto f32Sum = tailF32UbTensor[0];
            auto f64 = tailF32UbTensor[2048];
            auto st2 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32Sum, b1, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound * 2U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(f64, f32Sum[0], f32Sum[64], static_cast<uint64_t>(0), numRowsRound,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(st2, f64, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, st2, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#endif
            return;
        }
        if (numElems == 1024U && numElemsAligned == 1024U) {
#if T019_FAST_REDUCE == 1
            // numRowsRound*8 repeats -> numRowsRound*64 half (max 16*124=1984)
            AscendC::BlockReduceSum<half, false>(b0, srcUb, numRowsRound * 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            auto st2 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32, b0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(st2, f32, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, st2, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#elif T019_FAST_REDUCE == 3 || T019_FAST_REDUCE == 4
#if T019_FAST_REDUCE == 4
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[16], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
#else
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
#endif
            AscendC::PipeBarrier<PIPE_V>();
            // 128 -> 64 -> 32 -> 16 in half (max 64*124=7936 < 65504), then exact FP32 final 16 -> 1!
            AscendC::Add<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound / 2U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), numRowsRound / 4U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), numRowsRound / 8U,
                                      AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[0];
            auto f64 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32, b1, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound / 4U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(f64, f32[0], f32[8], static_cast<uint64_t>(0), numRowsRound / 8U,
                                       AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, f64, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#elif T019_FAST_REDUCE == 2
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            // b0 holds numRowsRound*128 half (max 8*124=992) -> BlockReduceSum<half> -> numRowsRound*8 half (max 15872)
            AscendC::BlockReduceSum<half, false>(b1, b0, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            auto f32 = tailF32UbTensor[2048];
            AscendC::Cast<float, half, false>(f32, b1, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound / 8U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, f32, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#else
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 4U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            auto f32Sum = tailF32UbTensor[2048];
            auto f64 = tailF32UbTensor[4096];
            auto st2 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32Sum, b0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound * 2U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(f64, f32Sum[0], f32Sum[64], static_cast<uint64_t>(0), numRowsRound,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(st2, f64, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, st2, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
#endif
            return;
        }
        if (numElems == 512U && numElemsAligned == 512U) {
            AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), numRowsRound * 2U,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), numRowsRound,
                                      AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            auto f32Sum = tailF32UbTensor[0];
            auto f64 = tailF32UbTensor[6144];
            auto st2 = tvUbTensor[0];
            AscendC::Cast<float, half, false>(f32Sum, b1, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              numRowsRound * 2U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(f64, f32Sum[0], f32Sum[64], static_cast<uint64_t>(0), numRowsRound,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(st2, f64, numRowsRound, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceSum<float, false>(outUb, st2, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        if (numElems == 256U && numElemsAligned == 256U) {
            auto outHalf = tvUbTensor.template ReinterpretCast<half>()[1024];
            AscendC::BlockReduceSum<half, false>(b0, srcUb, numRowsRound * 2U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            // max = 256*124 = 31744 < 65504 -> exact in FP16!
            AscendC::BlockReduceSum<half, false>(outHalf, b0, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        if (numElemsAligned <= 128U) {
            // Invalid columns [numElems, numElemsAligned) were zeroed by CalcExpHalf; max sum = 128*124 = 15872 < 65504.
            auto outHalf = tvUbTensor.template ReinterpretCast<half>()[1024];
            const uint32_t nBlk = numElemsAligned / HALF_BLOCK_SIZE;
            SetVecMaskHalf(numElemsAligned);
            AscendC::BlockReduceSum<half, false>(b0, srcUb, numRowsRound, 0, 2, 1, nBlk);
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(nBlk);
            AscendC::BlockReduceSum<half, false>(outHalf, b0, numRowsRound / 8U, 0, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            SetVecMaskF32(numRowsRound);
            AscendC::Cast<float, half, false>(outUb, outHalf, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                              1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        auto right = tvUbTensor[1408];
        if (numElemsAligned <= 1024U) {
            AscendC::Cast<float, half, false>(tailF32UbTensor, srcUb, AscendC::RoundMode::CAST_NONE,
                                              static_cast<uint64_t>(0),
                                              CeilDiv(numRowsRound * numElemsAligned, FLOAT_VECTOR_SIZE),
                                              AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();
            if (numElems > 512U) {
                NarrowSumF32(tailF32UbTensor, outUb, tvUbTensor, numRowsRound, 512U, numElemsAligned);
                NarrowSumF32(tailF32UbTensor[512], right, tvUbTensor, numRowsRound, numElems - 512U, numElemsAligned);
                SetVecMaskF32(numRowsRound);
                AscendC::Add<float, false>(outUb, outUb, right, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                return;
            }
            NarrowSumF32(tailF32UbTensor, outUb, tvUbTensor, numRowsRound, numElems, numElemsAligned);
            return;
        }
        for (uint32_t colBase = 0U; colBase < numElems; colBase += 512U) {
            const uint32_t chunkElems = AscendC::Std::min(512U, numElems - colBase);
            const uint32_t chunkAligned = RoundUp(chunkElems, FLOAT_VECTOR_SIZE);
            const uint32_t safeRows = AscendC::Std::min(numRowsRound, MAX_UB_S_ELEM_NUM / numElemsAligned);
            for (uint32_t r = 0U; r < safeRows; ++r) {
                AscendC::Cast<float, half, false>(
                    tailF32UbTensor[r * chunkAligned], srcUb[r * numElemsAligned + colBase],
                    AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0), chunkAligned / FLOAT_VECTOR_SIZE,
                    AscendC::UnaryRepeatParams(1, 1, 8, 4));
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (colBase == 0U) {
                NarrowSumF32(tailF32UbTensor, outUb, tvUbTensor, numRowsRound, chunkElems, chunkAligned);
            } else {
                NarrowSumF32(tailF32UbTensor, right, tvUbTensor, numRowsRound, chunkElems, chunkAligned);
                SetVecMaskF32(numRowsRound);
                AscendC::Add<float, false>(outUb, outUb, right, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
        }
    }

#if defined(SOL_TAIL_FAST) && SOL_TAIL_FAST && T020_FAST_EXP == 0
    // Single-shot exact FP16 tail reduction for 1..255 columns (<=64 rows in one 32 KiB UB slot).
    template <bool IsMax>
    __aicore__ inline void ReduceSmallTailHalf(const AscendC::LocalTensor<half>& out,
                                               const AscendC::LocalTensor<half>& s, uint32_t rows,
                                               uint32_t cols, uint32_t colsRound)
    {
        auto lo = tailF32UbTensor.template ReinterpretCast<half>();
        auto hi = lo[1024U];
        const uint32_t stride = colsRound / HALF_BLOCK_SIZE;
        const uint32_t first = AscendC::Std::min(cols, HALF_VECTOR_SIZE);
        SetVecMaskHalf(first);
        if constexpr (IsMax) {
            AscendC::BlockReduceMax<half, false>(lo, s, rows, 0, 2, 1, stride);
        } else {
            AscendC::BlockReduceSum<half, false>(lo, s, rows, 0, 2, 1, stride);
        }
        if (cols > HALF_VECTOR_SIZE) {
            const uint32_t second = cols - HALF_VECTOR_SIZE;
            SetVecMaskHalf(second);
            if constexpr (IsMax) {
                AscendC::BlockReduceMax<half, false>(hi, s[HALF_VECTOR_SIZE], rows, 0, 2, 1, stride);
            } else {
                AscendC::BlockReduceSum<half, false>(hi, s[HALF_VECTOR_SIZE], rows, 0, 2, 1, stride);
            }
            AscendC::PipeBarrier<PIPE_V>();
            SetVcgMaskHalf(CeilDiv(second, HALF_BLOCK_SIZE));
            if constexpr (IsMax) {
                AscendC::Max<half, false>(lo, lo, hi, static_cast<uint64_t>(0), rows / 8U,
                                          AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            } else {
                AscendC::Add<half, false>(lo, lo, hi, static_cast<uint64_t>(0), rows / 8U,
                                          AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        SetVcgMaskHalf(CeilDiv(first, HALF_BLOCK_SIZE));
        if constexpr (IsMax) {
            AscendC::BlockReduceMax<half, false>(out, lo, rows / 8U, 0, 1, 1, 8);
        } else {
            AscendC::BlockReduceSum<half, false>(out, lo, rows / 8U, 0, 1, 1, 8);
        }
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RunSmallTailExact(AscendC::GlobalTensor<ElementOutput> gOutput,
                                            AscendC::GlobalTensor<ElementInput> gInput,
                                            uint32_t rows, uint32_t cols, uint32_t colsRound, uint32_t colsPad,
                                            uint32_t isFirst, uint32_t stackMod, uint32_t stateSlot,
                                            Arch::CrossCoreFlag qkReady, uint32_t& pingPong)
    {
        const uint32_t pp = pingPong & 1U;
        const uint32_t offset = pp * MAX_UB_S_ELEM_NUM;
        const uint32_t rowsRound = RoundUp(rows, FLOAT_BLOCK_SIZE);
        const uint32_t reps = CeilDiv(rows * colsRound, HALF_VECTOR_SIZE);
        auto s = lsUbTensor[offset];
        auto reduced = tvUbTensor.template ReinterpretCast<half>();
        auto broadcast = tvUbTensor[128].template ReinterpretCast<half>();

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pp);
        Arch::CrossCoreWaitFlag(qkReady);
        CopySGmToUb(gInput, offset, rows, colsRound, colsPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pp);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pp);
        ScaleS(offset, rows, colsRound, 0U);
        ReduceSmallTailHalf<true>(reduced, s, rowsRound, cols, colsRound);

        SetVecMaskF32(rowsRound);
        AscendC::Cast<float, half, false>(lmUbTensor, reduced, AscendC::RoundMode::CAST_NONE,
                                          static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::Brcb(broadcast.template ReinterpretCast<uint16_t>(), reduced.template ReinterpretCast<uint16_t>(),
                      rowsRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t stride = colsRound / HALF_BLOCK_SIZE;
        const auto subParams = AscendC::BinaryRepeatParams(1, 1, 0, stride, stride, 1);
        SetVecMaskHalf(AscendC::Std::min(cols, HALF_VECTOR_SIZE));
        AscendC::Sub<half, false>(s, s, broadcast, static_cast<uint64_t>(0), rows, subParams);
        if (cols > HALF_VECTOR_SIZE) {
            SetVecMaskHalf(cols - HALF_VECTOR_SIZE);
            AscendC::Sub<half, false>(s[HALF_VECTOR_SIZE], s[HALF_VECTOR_SIZE], broadcast,
                                      static_cast<uint64_t>(0), rows, subParams);
        }
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        if (cols != colsRound) {
            MaskInvalidTailCols(s, rows, cols, colsRound, static_cast<half>(-65504.0f));
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Adds<half, false>(s, s, static_cast<half>(LOG_P_SCALE), static_cast<uint64_t>(0), reps,
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp<half, false>(s, s, static_cast<uint64_t>(0), reps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pp);
        AscendC::Cast<int8_t, half, false>(lpUbTensor[offset], s, AscendC::RoundMode::CAST_RINT,
                                           static_cast<uint64_t>(0), reps, AscendC::UnaryRepeatParams(1, 1, 4, 8));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pp);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pp);
        CopyPUbToGm(gOutput, offset, rows, colsRound, colsPad);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pp);

        ReduceSmallTailHalf<false>(reduced, s, rowsRound, cols, colsRound);
        SetVecMaskF32(rowsRound);
        AscendC::Cast<float, half, false>(llUbTensor, reduced, AscendC::RoundMode::CAST_NONE,
                                          static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 4));
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pp);
        bool allDmOne = false;
        UpdateGlobalRowMax(rows, rowsRound, stackMod * MAX_ROW_NUM_SUB_CORE, stateSlot * 64U, 0U, isFirst, &allDmOne);
        lastAllDmOne_ = allDmOne;
        UpdateGlobalRowSum(rows, rowsRound, stackMod * MAX_ROW_NUM_SUB_CORE, stateSlot * 64U, 0U, isFirst, allDmOne);
        ++pingPong;
        if constexpr (T019_INPLACE_LO == 0) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
    }
#endif

    __aicore__ inline void CopySGmToUb(AscendC::GlobalTensor<ElementInput> gInput, uint32_t sUbOffset,
                                       uint32_t rowNumCurLoop, uint32_t columnNumRound, uint32_t columnNumPad)
    {
        AscendC::DataCopy(lsUbTensor[sUbOffset], gInput,
                          AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / HALF_BLOCK_SIZE,
                                                  (columnNumPad - columnNumRound) / HALF_BLOCK_SIZE, 0));
    }

#if T026_QK_TILED_STRIDE
    __aicore__ inline void CopySGmToUbTiled256(AscendC::GlobalTensor<ElementInput> gInputBase, uint32_t sUbOffset,
                                               uint32_t rowStart, uint32_t rowNumCurLoop)
    {
        for (uint32_t t = 0U; t < 8U; ++t) {
            AscendC::DataCopy(
                lsUbTensor[sUbOffset + t * 256U],
                gInputBase[static_cast<uint64_t>(t) * (128U * 256U) + static_cast<uint64_t>(rowStart) * 256U],
                AscendC::DataCopyParams(static_cast<uint16_t>(rowNumCurLoop), 256U / HALF_BLOCK_SIZE, 0,
                                        (2048U - 256U) / HALF_BLOCK_SIZE));
        }
    }
#endif

    __aicore__ inline void CopyPUbToGm(AscendC::GlobalTensor<ElementOutput> gOutput, uint32_t sUbOffset,
                                       uint32_t rowNumCurLoop, uint32_t columnNumRound, uint32_t columnNumPad)
    {
        if constexpr (std::is_same_v<ElementOutput, int8_t>) {
            AscendC::DataCopy(gOutput, lpUbTensor[sUbOffset],
                              AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / INT8_BLOCK_SIZE, 0,
                                                      (columnNumPad - columnNumRound) / INT8_BLOCK_SIZE));
        } else {
            AscendC::DataCopy(gOutput, lsUbTensor[sUbOffset],
                              AscendC::DataCopyParams(rowNumCurLoop, columnNumRound / HALF_BLOCK_SIZE, 0,
                                                      (columnNumPad - columnNumRound) / HALF_BLOCK_SIZE));
        }
    }

    __aicore__ inline void ScaleS(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t columnNumRound,
                                  uint32_t /*rowOffsetCurLoop*/)
    {
#if T016_SAGE_INT8
        // Per-128-Q-block * Per-K-block * (1/sqrt(128)) is 100% fused into hardware Fixpipe DEQF16 -> 0.00 ms on AIV!
        return;
#endif
#if T016_SKIP_SCALE
        if (scaleValue == 1.0f) {
            return;
        }
#endif
        AscendC::Muls<half, false>(lsUbTensor[sUbOffset], lsUbTensor[sUbOffset], static_cast<half>(scaleValue),
                                   static_cast<uint64_t>(0),
                                   CeilDiv(rowNumCurLoop * columnNumRound, HALF_VECTOR_SIZE),
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadQScaleTask(AscendC::GlobalTensor<float> gQScaleTask, uint32_t qSBlockSize,
                                          uint32_t rowNum)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t rowSplitSubBlock = qSBlockSize / 2U;
        uint32_t rowActualThisSubBlock = (subBlockIdx == 1U) ? (rowNum - rowSplitSubBlock) : rowSplitSubBlock;
        uint32_t rowOffsetThisSubBlock = subBlockIdx * rowSplitSubBlock;
        for (uint32_t i = 0; i < rowActualThisSubBlock; ++i) {
            qScLocal[i] = static_cast<half>(gQScaleTask.GetValue(rowOffsetThisSubBlock + i));
        }
    }

    __aicore__ inline void UpdateGlobalRowMax(uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                              uint32_t dmUbOffsetCurCycle, uint32_t stateRowOffset, uint32_t rowOffset,
                                              uint32_t isFirstStackTile, bool* outAllDmOne = nullptr)
    {
        if (isFirstStackTile) {
            if (outAllDmOne != nullptr) {
                *outAllDmOne = false;
            }
            AscendC::DataCopy(hmUbTensor[rowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::DataCopy(gmUbTensor[stateRowOffset], lmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
#if T026_HOIST_VEC
        const bool needMask = (rowNumCurLoop < FLOAT_VECTOR_SIZE);
        if (needMask) {
            SetVecMaskF32(rowNumCurLoop);
        }
#else
        SetVecMaskF32(rowNumCurLoop);
#endif
        if (rescaleThreshold > 0.0f) {
            AscendC::Adds<float, false>(hmUbTensor[rowOffset], lmUbTensor[rowOffset], -rescaleThreshold,
                                        static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max<float, false>(hmUbTensor[rowOffset], hmUbTensor[rowOffset], gmUbTensor[stateRowOffset],
                                       static_cast<uint64_t>(0), 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        } else {
            AscendC::Max<float, false>(hmUbTensor[rowOffset], lmUbTensor[rowOffset], gmUbTensor[stateRowOffset],
                                       static_cast<uint64_t>(0), 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(dmUbTensor[dmUbOffsetCurCycle], gmUbTensor[stateRowOffset], hmUbTensor[rowOffset],
                                   static_cast<uint64_t>(0), 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
            AscendC::Sub<float, false>(alphaUbTensor[dmUbOffsetCurCycle], lmUbTensor[rowOffset], hmUbTensor[rowOffset],
                                       static_cast<uint64_t>(0), 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        }
        AscendC::PipeBarrier<PIPE_V>();
#if T020_FAST_EXP == 1 || T020_FAST_EXP == 2 || T020_FAST_EXP == 3
        constexpr float kT020InvScale =
            (T020_FAST_EXP == 3)
                ? (0.6931471805599453f / 64.0f)
                : ((T020_FAST_EXP == 2) ? (0.6931471805599453f / 512.0f) : (0.6931471805599453f / 1024.0f));
#endif
#if T026_ALL_DM_ONE && T026_DIAG_FIRST
        if (outAllDmOne != nullptr) {
            // diff = gm - hm <= 0.0f for all valid rows; sum(diff) == 0.0f iff every valid row has dm == 1.0f.
            AscendC::BlockReduceSum<float, false>(tvUbTensor, dmUbTensor[dmUbOffsetCurCycle], 1, 0, 1, 1, 8);
            AscendC::DataCopy(gmUbTensor[stateRowOffset], hmUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
#if T020_FAST_EXP == 1 || T020_FAST_EXP == 2 || T020_FAST_EXP == 3
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                AscendC::Muls<float, false>(alphaUbTensor[dmUbOffsetCurCycle], alphaUbTensor[dmUbOffsetCurCycle],
                                            kT020InvScale, static_cast<uint64_t>(0), 1,
                                            AscendC::UnaryRepeatParams(1, 1, 8, 8));
            }
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                AscendC::Exp<float, false>(alphaUbTensor[dmUbOffsetCurCycle], alphaUbTensor[dmUbOffsetCurCycle],
                                           static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            }
#else
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                AscendC::Exp<float, false>(alphaUbTensor[dmUbOffsetCurCycle], alphaUbTensor[dmUbOffsetCurCycle],
                                           static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            }
            AscendC::PipeBarrier<PIPE_V>();
#endif
            const uint32_t numBlocks = CeilDiv(rowNumCurLoop, FLOAT_BLOCK_SIZE);
            SetVecMaskF32(numBlocks);
            AscendC::BlockReduceSum<float, false>(tvUbTensor[FLOAT_BLOCK_SIZE], tvUbTensor, 1, 0, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            const bool allDmOne = (tvUbTensor.GetValue(FLOAT_BLOCK_SIZE) == 0.0f);
            *outAllDmOne = allDmOne;
            if (allDmOne) {
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                return;
            }
            SetVecMaskF32(rowNumCurLoop);
#if T020_FAST_EXP == 1 || T020_FAST_EXP == 2 || T020_FAST_EXP == 3
            AscendC::Muls<float, false>(dmUbTensor[dmUbOffsetCurCycle], dmUbTensor[dmUbOffsetCurCycle], kT020InvScale,
                                        static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
#endif
            AscendC::Exp<float, false>(dmUbTensor[dmUbOffsetCurCycle], dmUbTensor[dmUbOffsetCurCycle],
                                       static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
#else
        if (outAllDmOne != nullptr) {
            *outAllDmOne = false;
        }
#endif
#if T020_FAST_EXP == 1 || T020_FAST_EXP == 2 || T020_FAST_EXP == 3
        AscendC::Muls<float, false>(dmUbTensor[dmUbOffsetCurCycle], dmUbTensor[dmUbOffsetCurCycle], kT020InvScale,
                                    static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
            AscendC::Muls<float, false>(alphaUbTensor[dmUbOffsetCurCycle], alphaUbTensor[dmUbOffsetCurCycle],
                                        kT020InvScale, static_cast<uint64_t>(0), 1,
                                        AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
        AscendC::PipeBarrier<PIPE_V>();
#endif
        AscendC::Exp<float, false>(dmUbTensor[dmUbOffsetCurCycle], dmUbTensor[dmUbOffsetCurCycle],
                                   static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
            AscendC::Exp<float, false>(alphaUbTensor[dmUbOffsetCurCycle], alphaUbTensor[dmUbOffsetCurCycle],
                                       static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
#if T026_HOIST_VEC
        AscendC::DataCopy(gmUbTensor[stateRowOffset], hmUbTensor[rowOffset],
                          AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
        if (needMask) {
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        }
        AscendC::PipeBarrier<PIPE_V>();
#else
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(gmUbTensor[stateRowOffset], hmUbTensor[rowOffset],
                          AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

#if SOL_V3_VEC && T020_FAST_EXP == 0 && !(defined(SOL_POST_EXP) && SOL_POST_EXP)
    // All S are already dequantized by Fixpipe. Subtract the rounded half maximum
    // BEFORE exp, so near-max differences survive even when |S| is large.
    // bcast contains one 32B block per row, repeating its half maximum.
    __aicore__ inline void ExpShiftedExact(const AscendC::LocalTensor<half>& s,
                                          const AscendC::LocalTensor<half>& scratch,
                                          const AscendC::LocalTensor<half>& bcast,
                                          uint32_t rows, uint32_t cols, uint32_t pitch)
    {
        const uint32_t rowReps = cols / HALF_VECTOR_SIZE;
        const uint32_t last = cols % HALF_VECTOR_SIZE;
        const uint32_t rowBlocks = pitch / HALF_BLOCK_SIZE;
        if (pitch == 2048U && cols == 2048U) {
            // One instruction per row, broadcasting the same half across all 16 repeats.
            const auto bp = AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 0);
            for (uint32_t r = 0U; r < rows; ++r) {
                AscendC::Sub<half, false>(scratch[r * 2048U], s[r * 2048U],
                                          bcast[r * HALF_BLOCK_SIZE], static_cast<uint64_t>(0), 16U, bp);
            }
        } else {
            const auto bp = AscendC::BinaryRepeatParams(1, 1, 0, rowBlocks, rowBlocks, 1);
            for (uint32_t j = 0U; j < rowReps; ++j) {
                const uint32_t start = j * HALF_VECTOR_SIZE;
                AscendC::Sub<half, false>(scratch[start], s[start], bcast, static_cast<uint64_t>(0), rows, bp);
            }
            if (last != 0U) {
                const uint32_t start = rowReps * HALF_VECTOR_SIZE;
                SetVecMaskHalf(last);
                AscendC::Sub<half, false>(scratch[start], s[start], bcast, static_cast<uint64_t>(0), rows, bp);
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
        }
        if (cols != pitch) {
            // Invalid columns underflow to zero; they never participate in the maximum.
            MaskInvalidTailCols(scratch, rows, cols, pitch, static_cast<half>(-65504.0f));
        } else {
            AscendC::PipeBarrier<PIPE_V>();
        }
        const auto up = AscendC::UnaryRepeatParams(1, 1, 8, 8);
        const uint32_t reps = CeilDiv(rows * pitch, HALF_VECTOR_SIZE);
        AscendC::Exp<half, false>(s, scratch, static_cast<uint64_t>(0), reps, up);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls<half, false>(s, s, static_cast<half>(124.0f), static_cast<uint64_t>(0), reps, up);
        AscendC::PipeBarrier<PIPE_V>();
    }
#endif

    __aicore__ inline void CalcExpHalf(uint32_t sUbOffset, uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                       uint32_t columnNum, uint32_t columnNumRound, uint32_t rowOffset)
    {
        auto sTile = lsUbTensor[sUbOffset];
        auto scratchHalf = tailF32UbTensor.template ReinterpretCast<half>();
        constexpr bool useLocalMax = std::is_same_v<ElementOutput, int8_t> && (T019_NO_ALPHA == 0);
        auto& maxRefUb = useLocalMax ? lmUbTensor : hmUbTensor;

#if SOL_V3_VEC && T020_FAST_EXP == 0 && !(defined(SOL_POST_EXP) && SOL_POST_EXP)
        if constexpr (useLocalMax) {
            auto halfTmp = tvUbTensor.template ReinterpretCast<half>();
            auto bcast = halfTmp[128U];
            SetVecMaskF32(rowNumCurLoopRound);
            AscendC::Cast<half, float, false>(halfTmp, maxRefUb[rowOffset], AscendC::RoundMode::CAST_NONE,
                                               static_cast<uint64_t>(0), 1U, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(bcast.template ReinterpretCast<uint16_t>(), halfTmp.template ReinterpretCast<uint16_t>(),
                          rowNumCurLoopRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            ExpShiftedExact(sTile, scratchHalf, bcast, rowNumCurLoop, columnNum, columnNumRound);
            return;
        }
#endif

#if T020_FAST_EXP == 1
#ifdef T023_UNB_FASTEXP
        constexpr float kShiftConst = 22393.0f;
#else
        constexpr float kShiftConst = 22437.0f;
#endif
        constexpr float kFloorVal = (T020_EXP_FLOOR == 1) ? 1024.0f : 0.0f;
#elif T020_FAST_EXP == 2
#ifdef T023_UNB_FASTEXP
        constexpr float kShiftConst = 11196.5f;
#else
        constexpr float kShiftConst = 11218.5f;
#endif
        constexpr float kFloorVal = (T020_EXP_FLOOR == 1) ? 512.0f : 0.0f;
#elif T020_FAST_EXP == 3
#ifdef T023_UNB_FASTEXP
        constexpr float kShiftConst = 1399.5625f;
#else
        constexpr float kShiftConst = 1402.3125f;
#endif
        constexpr float kFloorVal = (T020_EXP_FLOOR == 1) ? 64.0f : 0.0f;
#else
        constexpr float kShiftConst = LOG_P_SCALE;
#endif
        constexpr bool useOutPlaceShift = (T020_ADDS_OPT == 2) || (T020_ALL_OOP == 1);
        auto dstShift = useOutPlaceShift ? scratchHalf : sTile;

        const bool useAddsFast =
            (columnNum == 4096U && columnNumRound == 4096U) ||
            (columnNum == 2048U && columnNumRound == 2048U) || (columnNum == 1024U && columnNumRound == 1024U) ||
            (columnNum == 512U && columnNumRound == 512U);

        if (useAddsFast) {
            const uint32_t repsPerRow = columnNumRound / HALF_VECTOR_SIZE;
#if T020_FAST_SHIFT
            if (useLocalMax && columnNum == 4096U && columnNumRound == 4096U) {
                auto outHalf = tvUbTensor.template ReinterpretCast<half>()[1024];
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                if (rowNumCurLoop == 4U) {
                    const float m0 = static_cast<float>(outHalf.GetValue(0));
                    const float m1 = static_cast<float>(outHalf.GetValue(1));
                    const float m2 = static_cast<float>(outHalf.GetValue(2));
                    const float m3 = static_cast<float>(outHalf.GetValue(3));
                    lmUbTensor.SetValue(rowOffset + 0U, m0);
                    lmUbTensor.SetValue(rowOffset + 1U, m1);
                    lmUbTensor.SetValue(rowOffset + 2U, m2);
                    lmUbTensor.SetValue(rowOffset + 3U, m3);
                    const half h0 = static_cast<half>(kShiftConst - m0);
                    const half h1 = static_cast<half>(kShiftConst - m1);
                    const half h2 = static_cast<half>(kShiftConst - m2);
                    const half h3 = static_cast<half>(kShiftConst - m3);
                    AscendC::Adds<half, false>(dstShift[0 * 4096U], sTile[0 * 4096U], h0, static_cast<uint64_t>(0), 32U,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[1 * 4096U], sTile[1 * 4096U], h1, static_cast<uint64_t>(0), 32U,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[2 * 4096U], sTile[2 * 4096U], h2, static_cast<uint64_t>(0), 32U,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[3 * 4096U], sTile[3 * 4096U], h3, static_cast<uint64_t>(0), 32U,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                } else {
                    for (uint32_t r = 0U; r < rowNumCurLoop; ++r) {
                        const float mr = static_cast<float>(outHalf.GetValue(r));
                        lmUbTensor.SetValue(rowOffset + r, mr);
                        const half hr = static_cast<half>(kShiftConst - mr);
                        AscendC::Adds<half, false>(dstShift[r * 4096U], sTile[r * 4096U], hr, static_cast<uint64_t>(0),
                                                   32U, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
            } else if (useLocalMax && columnNum == 2048U && columnNumRound == 2048U) {
                auto outHalf = tvUbTensor.template ReinterpretCast<half>()[1024];
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                if (rowNumCurLoop == 8U) {
                    const half h0 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(0)));
                    const half h1 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(1)));
                    const half h2 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(2)));
                    const half h3 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(3)));
                    const half h4 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(4)));
                    const half h5 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(5)));
                    const half h6 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(6)));
                    const half h7 = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(7)));
                    AscendC::Adds<half, false>(dstShift[0 * columnNumRound], sTile[0 * columnNumRound], h0,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[1 * columnNumRound], sTile[1 * columnNumRound], h1,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[2 * columnNumRound], sTile[2 * columnNumRound], h2,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[3 * columnNumRound], sTile[3 * columnNumRound], h3,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[4 * columnNumRound], sTile[4 * columnNumRound], h4,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[5 * columnNumRound], sTile[5 * columnNumRound], h5,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[6 * columnNumRound], sTile[6 * columnNumRound], h6,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[7 * columnNumRound], sTile[7 * columnNumRound], h7,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                } else {
                    for (uint32_t r = 0; r < rowNumCurLoop; ++r) {
                        const half hr = static_cast<half>(kShiftConst - static_cast<float>(outHalf.GetValue(r)));
                        AscendC::Adds<half, false>(dstShift[r * columnNumRound], sTile[r * columnNumRound], hr,
                                                   static_cast<uint64_t>(0), repsPerRow,
                                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
            } else
#endif
            {
                auto shiftF32 = tvUbTensor[1536];
                auto shiftH16 = tvUbTensor[1600].template ReinterpretCast<half>();
                SetVecMaskF32(rowNumCurLoopRound);
                AscendC::Muls<float, false>(shiftF32, maxRefUb[rowOffset], -1.0f, static_cast<uint64_t>(0), 1,
                                            AscendC::UnaryRepeatParams(1, 1, 8, 8));
                if constexpr (std::is_same_v<ElementOutput, int8_t>) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds<float, false>(shiftF32, shiftF32, kShiftConst, static_cast<uint64_t>(0), 1,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<half, float, false>(shiftH16, shiftF32, AscendC::RoundMode::CAST_NONE,
                                                  static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 4, 8));
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                if (rowNumCurLoop == 8U) {
                    const half h0 = shiftH16.GetValue(0);
                    const half h1 = shiftH16.GetValue(1);
                    const half h2 = shiftH16.GetValue(2);
                    const half h3 = shiftH16.GetValue(3);
                    const half h4 = shiftH16.GetValue(4);
                    const half h5 = shiftH16.GetValue(5);
                    const half h6 = shiftH16.GetValue(6);
                    const half h7 = shiftH16.GetValue(7);
                    AscendC::Adds<half, false>(dstShift[0 * columnNumRound], sTile[0 * columnNumRound], h0,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[1 * columnNumRound], sTile[1 * columnNumRound], h1,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[2 * columnNumRound], sTile[2 * columnNumRound], h2,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[3 * columnNumRound], sTile[3 * columnNumRound], h3,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[4 * columnNumRound], sTile[4 * columnNumRound], h4,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[5 * columnNumRound], sTile[5 * columnNumRound], h5,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[6 * columnNumRound], sTile[6 * columnNumRound], h6,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Adds<half, false>(dstShift[7 * columnNumRound], sTile[7 * columnNumRound], h7,
                                               static_cast<uint64_t>(0), repsPerRow,
                                               AscendC::UnaryRepeatParams(1, 1, 8, 8));
                } else {
                    for (uint32_t r = 0; r < rowNumCurLoop; ++r) {
                        const half negHm = shiftH16.GetValue(r);
                        AscendC::Adds<half, false>(dstShift[r * columnNumRound], sTile[r * columnNumRound], negHm,
                                                   static_cast<uint64_t>(0), repsPerRow,
                                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
            auto hm16 = tvUbTensor.template ReinterpretCast<half>();
            auto brc16U16 = tvUbTensor[128].template ReinterpretCast<uint16_t>();
            auto brc16Half = tvUbTensor[128].template ReinterpretCast<half>();
            SetVecMaskF32(rowNumCurLoopRound);
            if constexpr (std::is_same_v<ElementOutput, int8_t>) {
                auto lmShifted = tvUbTensor[256];
                AscendC::Adds<float, false>(lmShifted, maxRefUb[rowOffset], -kShiftConst, static_cast<uint64_t>(0), 1,
                                            AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast<half, float, false>(hm16, lmShifted, AscendC::RoundMode::CAST_NONE,
                                                  static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            } else {
                AscendC::Cast<half, float, false>(hm16, maxRefUb[rowOffset], AscendC::RoundMode::CAST_NONE,
                                                  static_cast<uint64_t>(0), 1, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            }
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Brcb(brc16U16, hm16.template ReinterpretCast<uint16_t>(), rowNumCurLoopRound / FLOAT_BLOCK_SIZE,
                          AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t rowStrideBlk = columnNumRound / HALF_BLOCK_SIZE;
            for (uint32_t subIdx = 0; subIdx < columnNum / HALF_VECTOR_SIZE; ++subIdx) {
                AscendC::Sub<half, false>(dstShift[subIdx * HALF_VECTOR_SIZE], sTile[subIdx * HALF_VECTOR_SIZE],
                                          brc16Half, static_cast<uint64_t>(0), rowNumCurLoop,
                                          AscendC::BinaryRepeatParams(1, 1, 0, rowStrideBlk, rowStrideBlk, 1));
            }
            if (columnNum % HALF_VECTOR_SIZE > 0U) {
                SetVecMaskHalf(columnNum % HALF_VECTOR_SIZE);
                AscendC::Sub<half, false>(dstShift[(columnNum / HALF_VECTOR_SIZE) * HALF_VECTOR_SIZE],
                                          sTile[(columnNum / HALF_VECTOR_SIZE) * HALF_VECTOR_SIZE], brc16Half,
                                          static_cast<uint64_t>(0), rowNumCurLoop,
                                          AscendC::BinaryRepeatParams(1, 1, 0, rowStrideBlk, rowStrideBlk, 1));
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        const uint32_t expReps = CeilDiv(rowNumCurLoop * columnNumRound, HALF_VECTOR_SIZE);
#if T020_FAST_EXP == 1
#if T020_ALL_OOP
        AscendC::Maxs<half, false>(sTile, scratchHalf, static_cast<half>(kFloorVal), static_cast<uint64_t>(0), expReps,
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        if (columnNum == 2048U && columnNumRound == 2048U) {
            AscendC::Cast<int16_t, half, false>(scratchHalf.template ReinterpretCast<int16_t>(), sTile,
                                                AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0), expReps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
        } else {
            AscendC::Cast<int16_t, half, false>(sTile.template ReinterpretCast<int16_t>(), sTile,
                                                AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0), expReps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
#else
        if constexpr (useOutPlaceShift) {
            AscendC::Maxs<half, false>(sTile, scratchHalf, static_cast<half>(kFloorVal), static_cast<uint64_t>(0),
                                       expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<int16_t, half, false>(sTile.template ReinterpretCast<int16_t>(), sTile,
                                                AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0), expReps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
        } else {
            AscendC::Maxs<half, false>(scratchHalf, sTile, static_cast<half>(kFloorVal), static_cast<uint64_t>(0),
                                       expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<int16_t, half, false>(sTile.template ReinterpretCast<int16_t>(), scratchHalf,
                                                AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0), expReps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
#endif
#elif T020_FAST_EXP == 2 || T020_FAST_EXP == 3
        constexpr float kMulUp = (T020_FAST_EXP == 3) ? 16.0f : 2.0f;
        if constexpr (useOutPlaceShift) {
            AscendC::Maxs<half, false>(sTile, scratchHalf, static_cast<half>(kFloorVal), static_cast<uint64_t>(0),
                                       expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls<half, false>(scratchHalf, sTile, static_cast<half>(kMulUp), static_cast<uint64_t>(0),
                                       expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<int16_t, half, false>(sTile.template ReinterpretCast<int16_t>(), scratchHalf,
                                                AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0), expReps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
        } else {
            AscendC::Maxs<half, false>(scratchHalf, sTile, static_cast<half>(kFloorVal), static_cast<uint64_t>(0),
                                       expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls<half, false>(sTile, scratchHalf, static_cast<half>(kMulUp), static_cast<uint64_t>(0),
                                       expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast<int16_t, half, false>(sTile.template ReinterpretCast<int16_t>(), sTile,
                                                AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0), expReps,
                                                AscendC::UnaryRepeatParams(1, 1, 8, 8));
        }
#else
        AscendC::Exp<half, false>(sTile, dstShift, static_cast<uint64_t>(0), expReps,
                                  AscendC::UnaryRepeatParams(1, 1, 8, 8));
#endif
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (std::is_same_v<ElementOutput, int8_t>) {
            MaskInvalidTailCols(sTile, rowNumCurLoopRound, columnNum, columnNumRound, static_cast<half>(0.0f));
        }
    }

    __aicore__ inline void UpdateGlobalRowSum(uint32_t rowNumCurLoop, uint32_t rowNumCurLoopRound,
                                              uint32_t dmUbOffsetCurCycle, uint32_t stateRowOffset, uint32_t rowOffset,
                                              uint32_t isFirstStackTile, bool allDmOne = false)
    {
        if (isFirstStackTile) {
            AscendC::DataCopy(glUbTensor[stateRowOffset], llUbTensor[rowOffset],
                              AscendC::DataCopyParams(1, rowNumCurLoopRound / FLOAT_BLOCK_SIZE, 0, 0));
            AscendC::PipeBarrier<PIPE_V>();
        } else {
#if T026_HOIST_VEC
            const bool needMask = (rowNumCurLoop < FLOAT_VECTOR_SIZE);
            if (needMask) {
                SetVecMaskF32(rowNumCurLoop);
            }
#else
            SetVecMaskF32(rowNumCurLoop);
#endif
            auto glTile = glUbTensor[stateRowOffset];
            auto llTile = llUbTensor[rowOffset];
            if (!allDmOne) {
                auto dmTile = dmUbTensor[dmUbOffsetCurCycle];
                AscendC::Mul<float, false>(glTile, dmTile, glTile, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
            if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0) {
                auto alphaTile = alphaUbTensor[dmUbOffsetCurCycle];
                AscendC::Mul<float, false>(llTile, alphaTile, llTile, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            }
            if (!allDmOne || (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0)) {
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Add<float, false>(glTile, glTile, llTile, static_cast<uint64_t>(0), 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
#if T026_HOIST_VEC
            if (needMask) {
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
#else
            AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
#endif
        }
    }

#if T026_HOIST_VEC && T019_FAST_REDUCE == 2
    __aicore__ inline void RowsumHalf2048PartialToSlot(const AscendC::LocalTensor<half>& srcUb,
                                                       const AscendC::LocalTensor<half>& dstPartialHalf,
                                                       uint32_t sUbOffsetForScratch = 0U)
    {
#if T020_ALL_OOP
        auto b = lsUbTensor[sUbOffsetForScratch];
#else
        (void)sUbOffsetForScratch;
        auto b = tailF32UbTensor.template ReinterpretCast<half>();
#endif
#ifdef T021_RS_SHIFT32
        auto b0 = b[16];
        auto b1 = b[8192 + 32];
#else
        auto b0 = b[0];
        auto b1 = b[8192];
#endif
        // [167936, 169984): 2 KB inside tvUbTensor, disjoint from stage2Half ([163840, 164096)) and scratchHalf.
        auto tvB1 = tvUbTensor[1024U].template ReinterpretCast<half>();
        constexpr uint32_t R8 = 8U;
        AscendC::Add<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), R8 * 8U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R8 * 4U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), R8 * 2U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add<half, false>(tvB1, b0[0], b0[128], static_cast<uint64_t>(0), R8,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        // Writes 64 half (128 B) into dstPartialHalf; tvB1 is untouched by next group's vadds/Exp/Rowmax.
        AscendC::BlockReduceSum<half, false>(dstPartialHalf, tvB1, R8, 0, 1, 1, 8);
    }
#endif

    __aicore__ inline void RunRowmax2048ToSlot(const AscendC::LocalTensor<half>& srcUb,
                                               const AscendC::LocalTensor<half>& outH,
                                               const AscendC::LocalTensor<half>& tmpBuf)
    {
        auto b0 = tmpBuf[0];
#ifdef T021_RS_SHIFT32
        auto b1 = tmpBuf[8192 + 16];
#else
        auto b1 = tmpBuf[8192];
#endif
        auto stage2Half = tvUbTensor.template ReinterpretCast<half>();
        constexpr uint32_t R8 = 8U;
        AscendC::Max<half, false>(b0, srcUb[0], srcUb[128], static_cast<uint64_t>(0), R8 * 8U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R8 * 4U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<half, false>(b0, b1[0], b1[128], static_cast<uint64_t>(0), R8 * 2U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<half, false>(b1, b0[0], b0[128], static_cast<uint64_t>(0), R8,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
#if T019_FAST_REDUCE == 3
        AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), R8 / 2U,
                                  AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<half, false>(b1, b0[0], b0[16], static_cast<uint64_t>(0), R8 / 4U,
                                  AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max<half, false>(b0, b1[0], b1[16], static_cast<uint64_t>(0), R8 / 8U,
                                  AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax<half, false>(outH, b0, 1, 0, 1, 1, 8);
#if !(SOL_V3_VEC && T024_INTERLEAVE_VEC && T019_FAST_REDUCE == 3 && T020_FAST_EXP == 0 && \
      !(defined(SOL_POST_EXP) && SOL_POST_EXP))
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
#endif
        AscendC::PipeBarrier<PIPE_V>();
#else
        AscendC::BlockReduceMax<half, false>(stage2Half, b1, R8, 0, 2, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        SetVcgMaskHalf(8U);
        AscendC::BlockReduceMax<half, false>(outH, stage2Half, 1, 0, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
#if !T026_HOIST_VEC
        AscendC::PipeBarrier<PIPE_V>();
#endif
#endif
    }

    __aicore__ inline void RunRowmaxRowsumInterleaved2048(const AscendC::LocalTensor<half>& srcMax,
                                                          const AscendC::LocalTensor<half>& outMax,
                                                          const AscendC::LocalTensor<half>& rmTmp,
                                                          const AscendC::LocalTensor<half>& srcSum,
                                                          const AscendC::LocalTensor<float>& outSum,
                                                          const AscendC::LocalTensor<half>& rs0)
    {
        auto rm0 = rmTmp[0];
#ifdef T021_RS_SHIFT32
        auto rm1 = rmTmp[8192 + 16];
#else
        auto rm1 = rmTmp[8192];
#endif
        auto rs1 = extraHalfUbTensor[16]; // [184352, 192544): 8 KB + 32B bank shift
        auto rsF32 = extraHalfUbTensor[4608].template ReinterpretCast<float>(); // starts at 193536
#if T019_FAST_REDUCE != 3
        auto stage2Half = tvUbTensor.template ReinterpretCast<half>();
#endif
        constexpr uint32_t R8 = 8U;

        // Lockstep-interleaved 2048->1 trees. Keep the reduction-3 arithmetic tree,
        // including its FP32 combine before the final rowsum.
        AscendC::Max<half, false>(rm0, srcMax[0], srcMax[128], static_cast<uint64_t>(0), R8 * 8U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::Add<half, false>(rs0, srcSum[0], srcSum[128], static_cast<uint64_t>(0), R8 * 8U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max<half, false>(rm1, rm0[0], rm0[128], static_cast<uint64_t>(0), R8 * 4U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::Add<half, false>(rs1, rs0[0], rs0[128], static_cast<uint64_t>(0), R8 * 4U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max<half, false>(rm0, rm1[0], rm1[128], static_cast<uint64_t>(0), R8 * 2U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::Add<half, false>(rs0, rs1[0], rs1[128], static_cast<uint64_t>(0), R8 * 2U,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max<half, false>(rm1, rm0[0], rm0[128], static_cast<uint64_t>(0), R8,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::Add<half, false>(rs1, rs0[0], rs0[128], static_cast<uint64_t>(0), R8,
                                  AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();

#if T019_FAST_REDUCE == 3
        const auto narrow = AscendC::BinaryRepeatParams(1, 2, 2, 8, 16, 16);
        AscendC::Max<half, false>(rm0, rm1[0], rm1[16], static_cast<uint64_t>(0), R8 / 2U, narrow);
        AscendC::Add<half, false>(rs0, rs1[0], rs1[16], static_cast<uint64_t>(0), R8 / 2U, narrow);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max<half, false>(rm1, rm0[0], rm0[16], static_cast<uint64_t>(0), R8 / 4U, narrow);
        AscendC::Add<half, false>(rs1, rs0[0], rs0[16], static_cast<uint64_t>(0), R8 / 4U, narrow);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Max<half, false>(rm0, rm1[0], rm1[16], static_cast<uint64_t>(0), R8 / 8U, narrow);
        AscendC::Add<half, false>(rs0, rs1[0], rs1[16], static_cast<uint64_t>(0), R8 / 8U, narrow);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast<float, half, false>(rsF32, rs0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                          R8 / 4U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
        AscendC::BlockReduceMax<half, false>(outMax, rm0, 1U, 0, 1, 1, 8);
#if !(SOL_V3_VEC && T024_INTERLEAVE_VEC && T019_FAST_REDUCE == 3 && T020_FAST_EXP == 0 && \
      !(defined(SOL_POST_EXP) && SOL_POST_EXP))
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
#endif
        AscendC::PipeBarrier<PIPE_V>();

        auto rsF64 = tvUbTensor[0];
        AscendC::Add<float, false>(rsF64, rsF32[0], rsF32[8], static_cast<uint64_t>(0), R8 / 8U, narrow);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum<float, false>(outSum, rsF64, 1U, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
#else
        AscendC::BlockReduceMax<half, false>(stage2Half, rm1, R8, 0, 2, 1, 8);
        AscendC::BlockReduceSum<half, false>(rs0, rs1, R8, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast<float, half, false>(rsF32, rs0, AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0), 1U,
                                          AscendC::UnaryRepeatParams(1, 1, 8, 4));
        SetVcgMaskHalf(8U);
        AscendC::BlockReduceMax<half, false>(outMax, stage2Half, 1, 0, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::BlockReduceSum<float, false>(outSum, rsF32, 1U, 0, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
#endif
    }

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementOutput> gOutput,
                                      AscendC::GlobalTensor<ElementInput> gInput, const LayoutOutput& layoutOutput,
                                      const LayoutInput& layoutInput, GemmCoord actualBlockShape,
                                      uint32_t isFirstStackTile, uint32_t /*isLastNoMaskStackTile*/,
                                      uint32_t qSBlockSize, uint32_t qNBlockSize, uint32_t curStackTileMod,
                                      uint32_t taskStateSlot, Arch::CrossCoreFlag qkReady,
                                      uint32_t& softmaxPingPongFlag, bool /*isSplitKV*/ = false,
                                      bool /*startsWithMaskTile*/ = false,
                                      bool /*startsWithMaskThenNomaskFlag*/ = false)
    {
        lastAllDmOne_ = false;
        uint32_t rowNum = actualBlockShape.m();
        uint32_t columnNum = actualBlockShape.n();
        constexpr uint32_t COL_ALIGN = std::is_same_v<ElementOutput, int8_t> ? INT8_BLOCK_SIZE : HALF_BLOCK_SIZE;
        uint32_t columnNumRound = RoundUp(columnNum, COL_ALIGN);
        uint32_t columnNumPad = layoutInput.stride(0);
#if T026_QK_TILED_STRIDE && defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T019_QK_N256 && T019_CUBE_ROWSUM == 0
        const bool useTiled256S =
            (columnNum == 2048U && columnNumRound == 2048U && columnNumPad == 2048U && rowNum <= 128U);
#endif

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t rowSplitSubBlock = (qNBlockSize == 1U) ? (qSBlockSize / 2U) : (qSBlockSize * qNSplitSubBlock);
        uint32_t rowActualThisSubBlock = (subBlockIdx == 1U) ? (rowNum - rowSplitSubBlock) : rowSplitSubBlock;
        uint32_t rowOffsetThisSubBlock = subBlockIdx * rowSplitSubBlock;

#if defined(SOL_TAIL_FAST) && SOL_TAIL_FAST && T020_FAST_EXP == 0
        if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0 && T019_CUBE_ROWSUM == 0) {
            if (columnNum > 0U && columnNum < 256U &&
                rowActualThisSubBlock > 0U && rowActualThisSubBlock <= FLOAT_VECTOR_SIZE) {
                const MatrixCoord origin(rowOffsetThisSubBlock, 0);
                RunSmallTailExact(gOutput[layoutOutput.GetOffset(origin)], gInput[layoutInput.GetOffset(origin)],
                                  rowActualThisSubBlock, columnNum, columnNumRound, columnNumPad, isFirstStackTile,
                                  curStackTileMod, taskStateSlot, qkReady, softmaxPingPongFlag);
                return;
            }
        }
#endif

        const bool isFast4096 = (T016_KV_STACK == 4096) && (columnNum == 4096U && columnNumRound == 4096U);
        const bool fastHalfTile =
            isFast4096 ||
            (columnNum == 2048U && columnNumRound == 2048U) || (columnNum == 1024U && columnNumRound == 1024U) ||
            (columnNum == 512U && columnNumRound == 512U) || (columnNum == 256U && columnNumRound == 256U) ||
            (columnNumRound <= 128U);
        uint32_t maxRowNumPerLoop = 0U;
        if (fastHalfTile) {
            maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        } else if (columnNumRound <= 1024U) {
            maxRowNumPerLoop = MAX_TAIL_F32_ELEMS / columnNumRound;
        } else {
            // 1024 < columnNumRound <= 4096: processed in 512-col FP32 chunks, bounded by 16384-half S buffer.
            maxRowNumPerLoop = MAX_UB_S_ELEM_NUM / columnNumRound;
        }
        uint32_t rowNumTile = isFast4096 ? 4U : RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);
        if (rowNumTile == 0U) {
            rowNumTile = 4U; // 2048 < columnNumRound < 4096 tail
        }
        rowNumTile = AscendC::Std::min(rowNumTile, FLOAT_VECTOR_SIZE);
        uint32_t rowLoopNum = CeilDiv(rowActualThisSubBlock, rowNumTile);
        uint32_t preLoad = 1U;

        if (rowActualThisSubBlock == 0U) {
            Arch::CrossCoreWaitFlag(qkReady);
            return;
        }

        constexpr bool deferGlobalMax = std::is_same_v<ElementOutput, int8_t> && (T019_NO_ALPHA == 0);
        constexpr bool cubeRowSum = std::is_same_v<ElementOutput, int8_t> && (T019_CUBE_ROWSUM != 0);
        const bool hoistRowState = deferGlobalMax && (rowActualThisSubBlock <= FLOAT_VECTOR_SIZE);

#ifdef T023_PIPESOFT
        if constexpr (std::is_same_v<ElementOutput, int8_t> && T019_NO_ALPHA == 0 && T019_CUBE_ROWSUM == 0) {
            if (columnNum == 2048U && columnNumRound == 2048U && rowNumTile == 8U && rowLoopNum >= 2U && hoistRowState) {
                auto stage2Half = tvUbTensor.template ReinterpretCast<half>();
                auto outSlot0 = stage2Half[1024];
                auto outSlot1 = stage2Half[1040];
                auto scratchHalf = tailF32UbTensor.template ReinterpretCast<half>();

#if T020_FAST_EXP == 1
#ifdef T023_UNB_FASTEXP
                constexpr float kShiftC = 22393.0f;
#else
                constexpr float kShiftC = 22437.0f;
#endif
                constexpr float kFloorV = (T020_EXP_FLOOR == 1) ? 1024.0f : 0.0f;
#elif T020_FAST_EXP == 2
#ifdef T023_UNB_FASTEXP
                constexpr float kShiftC = 11196.5f;
#else
                constexpr float kShiftC = 11218.5f;
#endif
                constexpr float kFloorV = (T020_EXP_FLOOR == 1) ? 512.0f : 0.0f;
#elif T020_FAST_EXP == 3
#ifdef T023_UNB_FASTEXP
                constexpr float kShiftC = 1399.5625f;
#else
                constexpr float kShiftC = 1402.3125f;
#endif
                constexpr float kFloorV = (T020_EXP_FLOOR == 1) ? 64.0f : 0.0f;
#else
                constexpr float kShiftC = LOG_P_SCALE;
#endif
#ifndef T023_SPREAD_X10
#define T023_SPREAD_X10 20
#endif
                const uint32_t basePP = softmaxPingPongFlag;
                const uint32_t pp0 = basePP & 1U;
                const uint32_t pp1 = 1U - pp0;
                constexpr bool useHoistPipe =
                    (T026_HOIST_VEC != 0) && (T024_INTERLEAVE_VEC == 0) && (T019_FAST_REDUCE == 2);
                {
                    const uint32_t r0 = rowNumTile;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pp0);
                    Arch::CrossCoreWaitFlag(qkReady);
#if T026_QK_TILED_STRIDE && defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T019_QK_N256 && T019_CUBE_ROWSUM == 0
                    if (useTiled256S) {
                        CopySGmToUbTiled256(gInput, pp0 * MAX_UB_S_ELEM_NUM, rowOffsetThisSubBlock, r0);
                    } else
#endif
                    {
                        CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOffsetThisSubBlock, 0))],
                                    pp0 * MAX_UB_S_ELEM_NUM, r0, 2048U, columnNumPad);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pp0);

                    const uint32_t r1 = (rowLoopNum == 2U) ? (rowActualThisSubBlock - rowNumTile) : rowNumTile;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pp1);
#if T026_QK_TILED_STRIDE && defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T019_QK_N256 && T019_CUBE_ROWSUM == 0
                    if (useTiled256S) {
                        CopySGmToUbTiled256(gInput, pp1 * MAX_UB_S_ELEM_NUM, rowOffsetThisSubBlock + rowNumTile, r1);
                    } else
#endif
                    {
                        CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOffsetThisSubBlock + rowNumTile, 0))],
                                    pp1 * MAX_UB_S_ELEM_NUM, r1, 2048U, columnNumPad);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pp1);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pp0);
                    auto out0 = useHoistPipe ? extraHalfUbTensor[512U] : ((pp0 == 0U) ? outSlot0 : outSlot1);
                    RunRowmax2048ToSlot(lsUbTensor[pp0 * MAX_UB_S_ELEM_NUM], out0, scratchHalf);
                }

                for (uint32_t k = 0U; k < rowLoopNum; ++k) {
                    const uint32_t ppCur = (basePP + k) & 1U;
                    const uint32_t ppNext = 1U - ppCur;
                    const uint32_t sOffCur = ppCur * MAX_UB_S_ELEM_NUM;
                    const uint32_t rowOffsetCur = k * rowNumTile;
                    const uint32_t rCur = (k + 1U == rowLoopNum) ? (rowActualThisSubBlock - rowOffsetCur) : rowNumTile;
                    const uint32_t rCurRound = RoundUp(rCur, FLOAT_BLOCK_SIZE);
                    auto sTile = lsUbTensor[sOffCur];
                    auto outCur = useHoistPipe ? extraHalfUbTensor[512U + k * 16U]
                                               : ((ppCur == 0U) ? outSlot0 : outSlot1);

#if SOL_V3_VEC && T024_INTERLEAVE_VEC && T019_FAST_REDUCE == 3 && T020_FAST_EXP == 0 && \
    !(defined(SOL_POST_EXP) && SOL_POST_EXP)
                    auto broadcast = stage2Half[128U];
                    // Cast/broadcast are independent except for their shared max source.
                    SetVecMaskF32(rCurRound);
                    AscendC::Cast<float, half, false>(lmUbTensor[rowOffsetCur], outCur, AscendC::RoundMode::CAST_NONE,
                                                      static_cast<uint64_t>(0), 1U, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    AscendC::Brcb(broadcast.template ReinterpretCast<uint16_t>(), outCur.template ReinterpretCast<uint16_t>(),
                                  1U, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    ExpShiftedExact(sTile, scratchHalf, broadcast, rCur, 2048U, 2048U);
#else
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
#if defined(SOL_POST_EXP) && SOL_POST_EXP
                    {
                        constexpr float kPostShift = 15.1953125f;
                        __ubuf__ half* __restrict__ dPtr = reinterpret_cast<__ubuf__ half*>(scratchHalf.GetPhyAddr());
                        __ubuf__ half* __restrict__ sPtr = reinterpret_cast<__ubuf__ half*>(sTile.GetPhyAddr());
                        if (rCur == 8U) {
                            const float m0 = static_cast<float>(outCur.GetValue(0));
                            const float m1 = static_cast<float>(outCur.GetValue(1));
                            const float m2 = static_cast<float>(outCur.GetValue(2));
                            const float m3 = static_cast<float>(outCur.GetValue(3));
                            const float m4 = static_cast<float>(outCur.GetValue(4));
                            const float m5 = static_cast<float>(outCur.GetValue(5));
                            const float m6 = static_cast<float>(outCur.GetValue(6));
                            const float m7 = static_cast<float>(outCur.GetValue(7));
                            if constexpr (!useHoistPipe) {
                                lmUbTensor.SetValue(rowOffsetCur + 0U, m0);
                                lmUbTensor.SetValue(rowOffsetCur + 1U, m1);
                                lmUbTensor.SetValue(rowOffsetCur + 2U, m2);
                                lmUbTensor.SetValue(rowOffsetCur + 3U, m3);
                                lmUbTensor.SetValue(rowOffsetCur + 4U, m4);
                                lmUbTensor.SetValue(rowOffsetCur + 5U, m5);
                                lmUbTensor.SetValue(rowOffsetCur + 6U, m6);
                                lmUbTensor.SetValue(rowOffsetCur + 7U, m7);
                            }
                            const bool w0 = (m0 < -256.0f) || (m0 > 256.0f);
                            const bool w1 = (m1 < -256.0f) || (m1 > 256.0f);
                            const bool w2 = (m2 < -256.0f) || (m2 > 256.0f);
                            const bool w3 = (m3 < -256.0f) || (m3 > 256.0f);
                            const bool w4 = (m4 < -256.0f) || (m4 > 256.0f);
                            const bool w5 = (m5 < -256.0f) || (m5 > 256.0f);
                            const bool w6 = (m6 < -256.0f) || (m6 > 256.0f);
                            const bool w7 = (m7 < -256.0f) || (m7 > 256.0f);
                            vadds(dPtr + 0U * 2048U, sPtr + 0U * 2048U, static_cast<half>(w0 ? -m0 : (kPostShift - m0)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 1U * 2048U, sPtr + 1U * 2048U, static_cast<half>(w1 ? -m1 : (kPostShift - m1)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 2U * 2048U, sPtr + 2U * 2048U, static_cast<half>(w2 ? -m2 : (kPostShift - m2)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 3U * 2048U, sPtr + 3U * 2048U, static_cast<half>(w3 ? -m3 : (kPostShift - m3)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 4U * 2048U, sPtr + 4U * 2048U, static_cast<half>(w4 ? -m4 : (kPostShift - m4)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 5U * 2048U, sPtr + 5U * 2048U, static_cast<half>(w5 ? -m5 : (kPostShift - m5)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 6U * 2048U, sPtr + 6U * 2048U, static_cast<half>(w6 ? -m6 : (kPostShift - m6)), 16, 1, 1, 8, 8);
                            vadds(dPtr + 7U * 2048U, sPtr + 7U * 2048U, static_cast<half>(w7 ? -m7 : (kPostShift - m7)), 16, 1, 1, 8, 8);
                            if (w0 || w1 || w2 || w3 || w4 || w5 || w6 || w7) {
                                AscendC::PipeBarrier<PIPE_V>();
                                half hPost = static_cast<half>(kPostShift);
                                if (w0) vadds(dPtr + 0U * 2048U, dPtr + 0U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w1) vadds(dPtr + 1U * 2048U, dPtr + 1U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w2) vadds(dPtr + 2U * 2048U, dPtr + 2U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w3) vadds(dPtr + 3U * 2048U, dPtr + 3U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w4) vadds(dPtr + 4U * 2048U, dPtr + 4U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w5) vadds(dPtr + 5U * 2048U, dPtr + 5U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w6) vadds(dPtr + 6U * 2048U, dPtr + 6U * 2048U, hPost, 16, 1, 1, 8, 8);
                                if (w7) vadds(dPtr + 7U * 2048U, dPtr + 7U * 2048U, hPost, 16, 1, 1, 8, 8);
                            }
                        } else {
                            uint32_t wideMask = 0U;
                            for (uint32_t r = 0U; r < rCur; ++r) {
                                const float mr = static_cast<float>(outCur.GetValue(r));
                                if constexpr (!useHoistPipe) {
                                    lmUbTensor.SetValue(rowOffsetCur + r, mr);
                                }
                                const bool wide = (mr < -256.0f) || (mr > 256.0f);
                                wideMask |= static_cast<uint32_t>(wide) << r;
                                vadds(dPtr + r * 2048U, sPtr + r * 2048U, static_cast<half>(wide ? -mr : (kPostShift - mr)), 16, 1, 1, 8, 8);
                            }
                            if (wideMask != 0U) {
                                AscendC::PipeBarrier<PIPE_V>();
                                half hPost = static_cast<half>(kPostShift);
                                for (uint32_t r = 0U; r < rCur; ++r) {
                                    if ((wideMask >> r) & 1U) vadds(dPtr + r * 2048U, dPtr + r * 2048U, hPost, 16, 1, 1, 8, 8);
                                }
                            }
                        }
                    }
#else
                    if (rCur == 8U) {
                        const float m0 = static_cast<float>(outCur.GetValue(0));
                        const float m1 = static_cast<float>(outCur.GetValue(1));
                        const float m2 = static_cast<float>(outCur.GetValue(2));
                        const float m3 = static_cast<float>(outCur.GetValue(3));
                        const float m4 = static_cast<float>(outCur.GetValue(4));
                        const float m5 = static_cast<float>(outCur.GetValue(5));
                        const float m6 = static_cast<float>(outCur.GetValue(6));
                        const float m7 = static_cast<float>(outCur.GetValue(7));
                        if constexpr (!useHoistPipe) {
                            lmUbTensor.SetValue(rowOffsetCur + 0U, m0);
                            lmUbTensor.SetValue(rowOffsetCur + 1U, m1);
                            lmUbTensor.SetValue(rowOffsetCur + 2U, m2);
                            lmUbTensor.SetValue(rowOffsetCur + 3U, m3);
                            lmUbTensor.SetValue(rowOffsetCur + 4U, m4);
                            lmUbTensor.SetValue(rowOffsetCur + 5U, m5);
                            lmUbTensor.SetValue(rowOffsetCur + 6U, m6);
                            lmUbTensor.SetValue(rowOffsetCur + 7U, m7);
                        }
                        __ubuf__ half* __restrict__ dPtr = reinterpret_cast<__ubuf__ half*>(scratchHalf.GetPhyAddr());
                        __ubuf__ half* __restrict__ sPtr = reinterpret_cast<__ubuf__ half*>(sTile.GetPhyAddr());
                        half h0 = static_cast<half>(kShiftC - m0);
                        half h1 = static_cast<half>(kShiftC - m1);
                        half h2 = static_cast<half>(kShiftC - m2);
                        half h3 = static_cast<half>(kShiftC - m3);
                        half h4 = static_cast<half>(kShiftC - m4);
                        half h5 = static_cast<half>(kShiftC - m5);
                        half h6 = static_cast<half>(kShiftC - m6);
                        half h7 = static_cast<half>(kShiftC - m7);
                        vadds(dPtr + 0U * 2048U, sPtr + 0U * 2048U, h0, 16, 1, 1, 8, 8);
                        vadds(dPtr + 1U * 2048U, sPtr + 1U * 2048U, h1, 16, 1, 1, 8, 8);
                        vadds(dPtr + 2U * 2048U, sPtr + 2U * 2048U, h2, 16, 1, 1, 8, 8);
                        vadds(dPtr + 3U * 2048U, sPtr + 3U * 2048U, h3, 16, 1, 1, 8, 8);
                        vadds(dPtr + 4U * 2048U, sPtr + 4U * 2048U, h4, 16, 1, 1, 8, 8);
                        vadds(dPtr + 5U * 2048U, sPtr + 5U * 2048U, h5, 16, 1, 1, 8, 8);
                        vadds(dPtr + 6U * 2048U, sPtr + 6U * 2048U, h6, 16, 1, 1, 8, 8);
                        vadds(dPtr + 7U * 2048U, sPtr + 7U * 2048U, h7, 16, 1, 1, 8, 8);
                    } else {
                        for (uint32_t r = 0U; r < rCur; ++r) {
                            const float mr = static_cast<float>(outCur.GetValue(r));
                            if constexpr (!useHoistPipe) {
                                lmUbTensor.SetValue(rowOffsetCur + r, mr);
                            }
                            AscendC::Adds<half, false>(scratchHalf[r * 2048U], sTile[r * 2048U],
                                                       static_cast<half>(kShiftC - mr), static_cast<uint64_t>(0), 16U,
                                                       AscendC::UnaryRepeatParams(1, 1, 8, 8));
                        }
                    }
#endif
                    AscendC::PipeBarrier<PIPE_V>();
#endif

                    const uint32_t expReps = rCur * 16U;
#if T024_GP_TILE256
                    const bool tile256P = (rowNum >= 18U) && (rowNum <= 128U);
#else
                    constexpr bool tile256P = false;
#endif
#if (T020_FAST_EXP == 1 || T020_FAST_EXP == 2 || T020_FAST_EXP == 3) && T020_ALL_OOP == 1
                    AscendC::Maxs<half, false>(sTile, scratchHalf, static_cast<half>(kFloorV), static_cast<uint64_t>(0),
                                               expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
#if T020_FAST_EXP == 2 || T020_FAST_EXP == 3
                    constexpr float kMulUpPipe = (T020_FAST_EXP == 3) ? 16.0f : 2.0f;
                    AscendC::Muls<half, false>(sTile, sTile, static_cast<half>(kMulUpPipe), static_cast<uint64_t>(0),
                                               expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
#endif
                    AscendC::Cast<int16_t, half, false>(scratchHalf.template ReinterpretCast<int16_t>(), sTile,
                                                        AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0),
                                                        expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
#if T024_INTERLEAVE_VEC
                    if (k == 0U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ppCur);
                    }
#else
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ppCur);
#endif
                    AscendC::Cast<int8_t, half, false>(lpUbTensor[sOffCur], scratchHalf, AscendC::RoundMode::CAST_RINT,
                                                       static_cast<uint64_t>(0), expReps,
                                                       AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ppCur);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ppCur);
                    if (tile256P) {
                        const uint32_t rowBase = rowOffsetCur + rowOffsetThisSubBlock;
                        for (uint32_t t = 0U; t < 8U; ++t) {
                            AscendC::DataCopy(gOutput[t * (128U * 256U) + rowBase * 256U],
                                              lpUbTensor[sOffCur + t * 256U],
                                              AscendC::DataCopyParams(rCur, 256U / INT8_BLOCK_SIZE,
                                                                      (2048U - 256U) / INT8_BLOCK_SIZE, 0));
                        }
                    } else {
                        int64_t offsetOutput =
                            layoutOutput.GetOffset(MatrixCoord(rowOffsetCur + rowOffsetThisSubBlock, 0));
                        CopyPUbToGm(gOutput[offsetOutput], sOffCur, rCur, 2048U, columnNumPad);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ppCur);

#if T024_INTERLEAVE_VEC
                    if (k + 1U < rowLoopNum) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ppNext);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ppNext);
                        auto rs0Next = lpUbTensor[ppNext * MAX_UB_S_ELEM_NUM].template ReinterpretCast<half>();
                        RunRowmaxRowsumInterleaved2048(lsUbTensor[ppNext * MAX_UB_S_ELEM_NUM],
                                                       (ppNext == 0U) ? outSlot0 : outSlot1, sTile, scratchHalf,
                                                       llUbTensor[rowOffsetCur], rs0Next);
                    } else {
                        RowsumHalf(scratchHalf, llUbTensor[rowOffsetCur], rCurRound, 2048U, 2048U, sOffCur);
                    }
#else
                    if (k + 1U < rowLoopNum) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ppNext);
                        auto outNext = useHoistPipe ? extraHalfUbTensor[512U + (k + 1U) * 16U]
                                                    : ((ppNext == 0U) ? outSlot0 : outSlot1);
                        RunRowmax2048ToSlot(lsUbTensor[ppNext * MAX_UB_S_ELEM_NUM], outNext, sTile);
                    }
#if T026_HOIST_VEC && T019_FAST_REDUCE == 2
                    RowsumHalf2048PartialToSlot(scratchHalf, extraHalfUbTensor[k * 64U], sOffCur);
#else
                    RowsumHalf(scratchHalf, llUbTensor[rowOffsetCur], rCurRound, 2048U, 2048U, sOffCur);
#endif
#endif
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ppCur);
#else
#if defined(SOL_POST_EXP) && SOL_POST_EXP
                    AscendC::Maxs<half, false>(sTile, scratchHalf, static_cast<half>(0.0f), static_cast<uint64_t>(0),
                                               expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls<half, false>(scratchHalf, sTile, static_cast<half>(1477.0f), static_cast<uint64_t>(0),
                                               expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast<int16_t, half, false>(sTile.template ReinterpretCast<int16_t>(), scratchHalf,
                                                        AscendC::RoundMode::CAST_RINT, static_cast<uint64_t>(0),
                                                        expReps, AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
#elif !(SOL_V3_VEC && T024_INTERLEAVE_VEC && T019_FAST_REDUCE == 3 && T020_FAST_EXP == 0)
                    AscendC::Exp<half, false>(sTile, scratchHalf, static_cast<uint64_t>(0), expReps,
                                              AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
#endif
#if T024_INTERLEAVE_VEC
                    if (k == 0U) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ppCur);
                    }
#else
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ppCur);
#endif
                    AscendC::Cast<int8_t, half, false>(lpUbTensor[sOffCur], sTile, AscendC::RoundMode::CAST_RINT,
                                                       static_cast<uint64_t>(0), expReps,
                                                       AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ppCur);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ppCur);
                    if (tile256P) {
                        const uint32_t rowBase = rowOffsetCur + rowOffsetThisSubBlock;
                        for (uint32_t t = 0U; t < 8U; ++t) {
                            AscendC::DataCopy(gOutput[t * (128U * 256U) + rowBase * 256U],
                                              lpUbTensor[sOffCur + t * 256U],
                                              AscendC::DataCopyParams(rCur, 256U / INT8_BLOCK_SIZE,
                                                                      (2048U - 256U) / INT8_BLOCK_SIZE, 0));
                        }
                    } else {
                        int64_t offsetOutput =
                            layoutOutput.GetOffset(MatrixCoord(rowOffsetCur + rowOffsetThisSubBlock, 0));
                        CopyPUbToGm(gOutput[offsetOutput], sOffCur, rCur, 2048U, columnNumPad);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ppCur);

#if T024_INTERLEAVE_VEC
                    if (k + 1U < rowLoopNum) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ppNext);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ppNext);
                        auto rs0Next = lpUbTensor[ppNext * MAX_UB_S_ELEM_NUM].template ReinterpretCast<half>();
                        RunRowmaxRowsumInterleaved2048(lsUbTensor[ppNext * MAX_UB_S_ELEM_NUM],
                                                       (ppNext == 0U) ? outSlot0 : outSlot1, scratchHalf, sTile,
                                                       llUbTensor[rowOffsetCur], rs0Next);
                    } else {
                        RowsumHalf(sTile, llUbTensor[rowOffsetCur], rCurRound, 2048U, 2048U, sOffCur);
                    }
#else
                    if (k + 1U < rowLoopNum) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ppNext);
                        auto outNext = useHoistPipe ? extraHalfUbTensor[512U + (k + 1U) * 16U]
                                                    : ((ppNext == 0U) ? outSlot0 : outSlot1);
                        RunRowmax2048ToSlot(lsUbTensor[ppNext * MAX_UB_S_ELEM_NUM], outNext, scratchHalf);
                    }
#if T026_HOIST_VEC && T019_FAST_REDUCE == 2
                    RowsumHalf2048PartialToSlot(sTile, extraHalfUbTensor[k * 64U], sOffCur);
#else
                    RowsumHalf(sTile, llUbTensor[rowOffsetCur], rCurRound, 2048U, 2048U, sOffCur);
#endif
#endif
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ppCur);
#endif
                    if (k + 2U < rowLoopNum) {
                        const uint32_t rowOff2 = (k + 2U) * rowNumTile;
                        const uint32_t r2 =
                            (k + 3U == rowLoopNum) ? (rowActualThisSubBlock - rowOff2) : rowNumTile;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ppCur);
#if T026_QK_TILED_STRIDE && defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T019_QK_N256 && T019_CUBE_ROWSUM == 0
                        if (useTiled256S) {
                            CopySGmToUbTiled256(gInput, sOffCur, rowOff2 + rowOffsetThisSubBlock, r2);
                        } else
#endif
                        {
                            CopySGmToUb(gInput[layoutInput.GetOffset(MatrixCoord(rowOff2 + rowOffsetThisSubBlock, 0))],
                                        sOffCur, r2, 2048U, columnNumPad);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ppCur);
                    }
                }
                softmaxPingPongFlag += rowLoopNum;
                if constexpr (useHoistPipe) {
                    // Batched Cast<f32,half> for partial rowsums + rowmaxes, then 8-rep BlockReduceSum<f32>.
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast<float, half, false>(tailF32UbTensor, extraHalfUbTensor,
                                                      AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                                      rowLoopNum, AscendC::UnaryRepeatParams(1, 1, 8, 4));
                    SetVecMaskF32(FLOAT_BLOCK_SIZE);
                    AscendC::Cast<float, half, false>(lmUbTensor, extraHalfUbTensor[512U],
                                                      AscendC::RoundMode::CAST_NONE, static_cast<uint64_t>(0),
                                                      rowLoopNum, AscendC::UnaryRepeatParams(1, 1, 1, 1));
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceSum<float, false>(llUbTensor, tailF32UbTensor, rowLoopNum, 0, 1, 1, 8);
                } else {
#if !(SOL_V3_VEC && T024_INTERLEAVE_VEC && T019_FAST_REDUCE == 3 && T020_FAST_EXP == 0 && \
      !(defined(SOL_POST_EXP) && SOL_POST_EXP))
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
#endif
                }
                const uint32_t allRowsRound = RoundUp(rowActualThisSubBlock, FLOAT_BLOCK_SIZE);
                bool allDmOne = false;
                UpdateGlobalRowMax(rowActualThisSubBlock, allRowsRound, curStackTileMod * MAX_ROW_NUM_SUB_CORE,
                                   taskStateSlot * 64U, 0U, isFirstStackTile, &allDmOne);
                lastAllDmOne_ = allDmOne;
                UpdateGlobalRowSum(rowActualThisSubBlock, allRowsRound, curStackTileMod * MAX_ROW_NUM_SUB_CORE,
                                   taskStateSlot * 64U, 0U, isFirstStackTile, allDmOne);
                if constexpr (T019_INPLACE_LO == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
                return;
            }
        }
#endif

        for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoopNum + preLoad; ++rowLoopIdx) {
            if (rowLoopIdx < rowLoopNum) {
                uint32_t pingpongFlag = softmaxPingPongFlag % 2U;
                uint32_t rowOffsetCurLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (rowLoopIdx == rowLoopNum - 1U) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;

                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gInputCurLoop = gInput[offsetInput];

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                if constexpr (!std::is_same_v<ElementOutput, int8_t>) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(2U + pingpongFlag);
                }
                if (rowLoopIdx == 0U) {
                    Arch::CrossCoreWaitFlag(qkReady);
                }
#if T026_QK_TILED_STRIDE && defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T019_QK_N256 && T019_CUBE_ROWSUM == 0
                if (useTiled256S) {
                    CopySGmToUbTiled256(gInput, pingpongFlag * MAX_UB_S_ELEM_NUM, rowOffsetIoGm, rowNumCurLoop);
                } else
#endif
                {
                    CopySGmToUb(gInputCurLoop, pingpongFlag * MAX_UB_S_ELEM_NUM, rowNumCurLoop, columnNumRound,
                                columnNumPad);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
            }
            if (rowLoopIdx >= preLoad) {
                uint32_t delayedRowLoopIdx = rowLoopIdx - preLoad;
                uint32_t pingpongFlag = (softmaxPingPongFlag - 1U) % 2U;
                uint32_t rowOffsetCurLoop = delayedRowLoopIdx * rowNumTile;
                uint32_t rowOffsetIoGm = rowOffsetCurLoop + rowOffsetThisSubBlock;
                uint32_t rowNumCurLoop =
                    (delayedRowLoopIdx == rowLoopNum - 1U) ? (rowActualThisSubBlock - rowOffsetCurLoop) : rowNumTile;
                uint32_t rowNumCurLoopRound = RoundUp(rowNumCurLoop, FLOAT_BLOCK_SIZE);
                uint32_t sUbOffset = pingpongFlag * MAX_UB_S_ELEM_NUM;
                uint32_t dmUbOffsetCurCycle = curStackTileMod * MAX_ROW_NUM_SUB_CORE + rowOffsetCurLoop;
                uint32_t stateRowOffset = taskStateSlot * 64U + rowOffsetCurLoop;

                int64_t offsetOutput = layoutOutput.GetOffset(MatrixCoord(rowOffsetIoGm, 0));
                auto gOutputCurLoop = gOutput[offsetOutput];

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(pingpongFlag);
                ScaleS(sUbOffset, rowNumCurLoop, columnNumRound, rowOffsetCurLoop);
                auto lmDst =
                    (rowNumTile == 4U && !isFast4096) ? tvUbTensor[1152U + delayedRowLoopIdx * 8U] : lmUbTensor[rowOffsetCurLoop];
                RowmaxHalf(lsUbTensor[sUbOffset], lmDst, rowNumCurLoopRound, columnNum, columnNumRound);
                if (rowNumTile == 4U && !isFast4096) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                    for (uint32_t r = 0U; r < rowNumCurLoop; ++r) {
                        const float v = lmDst.GetValue(r);
                        lmUbTensor.SetValue(rowOffsetCurLoop + r, v);
                        lmUbTensor.SetValue(64U + r, v); // 32B-aligned scratch copy for CalcExpHalf tail
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
                }
                if constexpr (!deferGlobalMax) {
                    UpdateGlobalRowMax(rowNumCurLoop, rowNumCurLoopRound, dmUbOffsetCurCycle, stateRowOffset,
                                       rowOffsetCurLoop, isFirstStackTile);
                }
                CalcExpHalf(sUbOffset, rowNumCurLoop, rowNumCurLoopRound, columnNum, columnNumRound,
                            (rowNumTile == 4U && !isFast4096) ? 64U : rowOffsetCurLoop);
                if constexpr (std::is_same_v<ElementOutput, int8_t>) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
#if T020_ALL_OOP && T020_FAST_EXP == 1
                    auto pSrcHalf = (columnNum == 2048U && columnNumRound == 2048U)
                                        ? tailF32UbTensor.template ReinterpretCast<half>()
                                        : lsUbTensor[sUbOffset];
#else
                    auto pSrcHalf = lsUbTensor[sUbOffset];
#endif
                    AscendC::Cast<int8_t, half, false>(
                        lpUbTensor[sUbOffset], pSrcHalf, AscendC::RoundMode::CAST_RINT,
                        static_cast<uint64_t>(0), CeilDiv(rowNumCurLoop * columnNumRound, HALF_VECTOR_SIZE),
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
                    CopyPUbToGm(gOutputCurLoop, sUbOffset, rowNumCurLoop, columnNumRound, columnNumPad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(pingpongFlag);
                } else {
                    // Issue MTE3 store of P IMMEDIATELY so CopyPUbToGm overlaps 100% with RowsumHalf on PIPE_V!
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(pingpongFlag);
                    CopyPUbToGm(gOutputCurLoop, sUbOffset, rowNumCurLoop, columnNumRound, columnNumPad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(2U + pingpongFlag);
                }
                if constexpr (!cubeRowSum) {
#if T020_ALL_OOP && T020_FAST_EXP == 1
                    auto rsSrc = (columnNum == 2048U && columnNumRound == 2048U)
                                     ? tailF32UbTensor.template ReinterpretCast<half>()
                                     : lsUbTensor[sUbOffset];
                    RowsumHalf(rsSrc, llUbTensor[rowOffsetCurLoop], rowNumCurLoopRound, columnNum, columnNumRound,
                               sUbOffset);
#else
                    auto llDst =
                        (rowNumTile == 4U) ? tvUbTensor[1024U + delayedRowLoopIdx * 8U] : llUbTensor[rowOffsetCurLoop];
                    RowsumHalf(lsUbTensor[sUbOffset], llDst, rowNumCurLoopRound, columnNum, columnNumRound, sUbOffset);
#endif
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(pingpongFlag);
                if (!hoistRowState) {
                    if constexpr (deferGlobalMax) {
                        UpdateGlobalRowMax(rowNumCurLoop, rowNumCurLoopRound, dmUbOffsetCurCycle, stateRowOffset,
                                           rowOffsetCurLoop, isFirstStackTile);
                    }
                    if constexpr (!cubeRowSum) {
                        UpdateGlobalRowSum(rowNumCurLoop, rowNumCurLoopRound, dmUbOffsetCurCycle, stateRowOffset,
                                           rowOffsetCurLoop, isFirstStackTile);
                    }
                }
            }
            if (rowLoopIdx < rowLoopNum) {
                softmaxPingPongFlag++;
            }
        }
        if (rowNumTile == 4U) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            auto llTmp = tvUbTensor[1024U];
            for (uint32_t lp = 0U; lp < rowLoopNum; ++lp) {
                const uint32_t baseR = lp * 4U;
                const uint32_t nR = AscendC::Std::min(4U, rowActualThisSubBlock - baseR);
                for (uint32_t r = 0U; r < nR; ++r) {
                    llUbTensor.SetValue(baseR + r, llTmp.GetValue(lp * 8U + r));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID5);
        }
        if (hoistRowState) {
            const uint32_t allRowsRound = RoundUp(rowActualThisSubBlock, FLOAT_BLOCK_SIZE);
            bool allDmOne = false;
            UpdateGlobalRowMax(rowActualThisSubBlock, allRowsRound, curStackTileMod * MAX_ROW_NUM_SUB_CORE,
                               taskStateSlot * 64U, 0U, isFirstStackTile, cubeRowSum ? nullptr : &allDmOne);
            lastAllDmOne_ = allDmOne;
            if constexpr (!cubeRowSum) {
                UpdateGlobalRowSum(rowActualThisSubBlock, allRowsRound, curStackTileMod * MAX_ROW_NUM_SUB_CORE,
                                   taskStateSlot * 64U, 0U, isFirstStackTile, allDmOne);
            }
        }
        if constexpr (std::is_same_v<ElementOutput, int8_t> && (T019_INPLACE_LO == 0)) {
            // Only needed when RescaleO reuses [98304, 131072) as loUbTensor.
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
    }

  private:
    float scaleValue;
    float softcapValue;
    float rescaleThreshold{0.0f};
    AscendC::LocalTensor<half> lsUbTensor;
    AscendC::LocalTensor<float> tailF32UbTensor;
    AscendC::LocalTensor<ElementOutput> lpUbTensor;
    AscendC::LocalTensor<float> lmUbTensor;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> alphaUbTensor;
    AscendC::LocalTensor<float> llUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<half> extraHalfUbTensor;
    half qScLocal[64];
    bool lastAllDmOne_ = false;
};

} // namespace Catlass::Epilogue::Block

#endif
