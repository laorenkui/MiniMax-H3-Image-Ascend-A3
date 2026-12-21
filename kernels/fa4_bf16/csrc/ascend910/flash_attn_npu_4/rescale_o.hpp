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

#ifndef CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_NO_SPLIT_ROW_HPP_T
#define CATLASS_EPILOGUE_BLOCK_BLOCK_EPILOGUE_RESCALE_O_NO_SPLIT_ROW_HPP_T

#include "catlass/catlass.hpp"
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
#ifndef T026_L2_BYPASS
#define T026_L2_BYPASS 1
#endif
#ifndef R83_UB_BANK_STAGGER
#define R83_UB_BANK_STAGGER 0
#endif

namespace Catlass::Epilogue::Block {

namespace detail {
template <typename GT, typename = void>
struct HasSetL2CacheHintRo : std::false_type {};

template <typename GT>
struct HasSetL2CacheHintRo<
    GT, std::void_t<decltype(std::declval<GT&>().SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE))>>
    : std::true_type {};

template <typename GT>
__aicore__ inline void h3_try_disable_l2_cache_ro(GT& gt)
{
#if T026_L2_BYPASS
    if constexpr (HasSetL2CacheHintRo<GT>::value) {
        gt.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#else
    (void)gt;
#endif
}
} // namespace detail

template <class OutputType_, class InputType_, class UpdateType_, class LseType_, LseModeT LSE_MODE_>
class BlockEpilogue<EpilogueAtlasA2RescaleOT<LSE_MODE_, float>, OutputType_, InputType_, UpdateType_, LseType_> {
  public:
    using DispatchPolicy = EpilogueAtlasA2RescaleOT<LSE_MODE_, float>;
    using ArchTag = typename DispatchPolicy::ArchTag;

    using ElementOutput = typename OutputType_::Element;
    using ElementInput = typename InputType_::Element;
    using ElementUpdate = typename UpdateType_::Element;
    using ElementLse = typename LseType_::Element;

    using LayoutOutput = typename OutputType_::Layout;
    using LayoutInput = typename InputType_::Layout;
    using LayoutUpdate = typename UpdateType_::Layout;
    using LayoutLse = typename LseType_::Layout;

    static constexpr LseModeT LSE_MODE = DispatchPolicy::LSE_MODE;

    static constexpr uint32_t HALF_ELENUM_PER_BLK = 16;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t HALF_ELENUM_PER_VECCALC = 128;
    static constexpr uint32_t FLOAT_ELENUM_PER_VECCALC = 64;
    static constexpr uint32_t HALF_ELENUM_PER_LINE = 256;
    static constexpr uint32_t FLOAT_ELENUM_PER_LINE = 128;
    static constexpr uint32_t MULTIPLIER = 2;
    static constexpr uint32_t FLOAT_BLOCK_SIZE = 8;
    static constexpr uint32_t REPEAT_SIZE_IN_BYTE = 256;
    static constexpr float LSE_OUT_INI = std::numeric_limits<float>::infinity();
    static constexpr uint32_t FLOAT_VECTOR_SIZE = 64;
    static constexpr uint32_t UB_UINT8_VECTOR_SIZE = 1024;
    static constexpr uint32_t UB_UINT8_BLOCK_SIZE = 16384;
    static constexpr uint32_t HALF_DM_UB_SIZE = 64;
    static constexpr uint32_t HALF_LL_UB_SIZE = 256;
    static constexpr uint32_t VECTOR_SIZE = 128;
    static constexpr uint32_t NUM4 = 4;
    static constexpr uint32_t MAX_UB_O_ELEM_NUM = 8192;
    static constexpr uint32_t MAX_ROW_NUM_SUB_CORE = 256;
    static constexpr uint32_t DM_SLOT_STRIDE = (FA4_BF16_PRELAUNCH > 2) ? 64U : MAX_ROW_NUM_SUB_CORE;
    static_assert(FA4_BF16_PRELAUNCH * DM_SLOT_STRIDE + 64U <= 2U * MAX_ROW_NUM_SUB_CORE + 64U,
                  "rescale_o dmUbTensor ring exceeds 576-float budget");
    static constexpr uint32_t SIZE_OF_16BIT = 2;

    // Scalar + broadcast LSE: [177920, 180224), between live DM rows and raw masks.
    static constexpr uint32_t LSE_STAGING_ELEMENTS = FLOAT_VECTOR_SIZE * (1 + FLOAT_BLOCK_SIZE);
    static constexpr uint32_t LSE_STAGING_UB_OFFSET = 11 * UB_UINT8_BLOCK_SIZE - LSE_STAGING_ELEMENTS * sizeof(float);

    struct SplitKVParams {
        bool isSplitkv = false;
        AscendC::GlobalTensor<ElementLse> gCombineLse;
        AscendC::GlobalTensor<ElementLse> gCombineo;
        const LayoutLse* layoutgmLse = nullptr;
        const LayoutInput* layoutgmLo = nullptr;
    };

    __aicore__ inline BlockEpilogue() {}

    __aicore__ inline ~BlockEpilogue() {}

#if defined(V30_DUAL_Q) && V30_DUAL_Q
    __aicore__ inline void SelectGoBank(uint32_t bank)
    {
        goUbTensor32 = goUbTensor32Bank_[bank];
        goUbTensor16 = goUbTensor16Bank_[bank];
    }
#if defined(R112_QUAD_Q) && R112_QUAD_Q
    __aicore__ inline void SelectGlBank(uint32_t bank)
    {
        glUbTensor = glUbTensorBank_[bank];
    }
#endif
#endif

    template <class Resource>
    __aicore__ inline void init(Resource& resource)
    {
        // Allocate UB space
        constexpr uint32_t LO_I32_UB_TENSOR_OFFSET = 4 * UB_UINT8_BLOCK_SIZE; // [65536, 98304): int32 O_tmp staging
#if R83_UB_BANK_STAGGER
        // R83: Match OnlineSoftmax UB Bank-Group Stagger layout 100%!
        // GO0=[98304,131072) (BG 0..7), GO1=[32768,65536) (BG 0..7),
        // LO=[131328,164096) (BG 8..15 -> 0% read-read bankgroup_cflt on Add(go,go,lo)!),
        // TV=[164096,172288) (BG 8..15).
        static_assert(T016_SAGE_INT8 == 0 && V30_DUAL_Q && V34_BATCH16_1DMA && LSE_MODE_ == LseModeT::NONE,
                      "R83_UB_BANK_STAGGER in RescaleO requires V34 Dual-Q BF16 layout");
        constexpr uint32_t LO_UB_TENSOR_OFFSET = 8U * UB_UINT8_BLOCK_SIZE + 256U; // 131328 (BG 8..15, Bank 24..31)
        constexpr uint32_t GO_UB_TENSOR_OFFSET = 6U * UB_UINT8_BLOCK_SIZE;        // 98304  (BG 0..7,  Bank 0..7)
        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10U * UB_UINT8_BLOCK_SIZE + 256U; // 164096 (BG 8..15, Bank 40..47)
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE;
#if R83_UB_BANK_STAGGER >= 2
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 176896U;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 177920U;
#else
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 177152U;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 178176U;
#endif
        constexpr uint32_t GO1_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE;
        static_assert(GO1_UB_TENSOR_OFFSET == 32768U && GO_UB_TENSOR_OFFSET == 98304U &&
                      LO_UB_TENSOR_OFFSET == 131328U && TV_UB_TENSOR_OFFSET == 164096U &&
                      (LO_UB_TENSOR_OFFSET % 512U) == 256U && (GO_UB_TENSOR_OFFSET % 512U) == 0U &&
                      (GO1_UB_TENSOR_OFFSET % 512U) == 0U && (TV_UB_TENSOR_OFFSET % 512U) == 256U &&
                      GO_UB_TENSOR_OFFSET + 32768U <= LO_UB_TENSOR_OFFSET &&
                      LO_UB_TENSOR_OFFSET + 32768U == TV_UB_TENSOR_OFFSET);
#else
        constexpr uint32_t LO_UB_TENSOR_OFFSET =
            (T016_SAGE_INT8 >= 2 && T019_INPLACE_LO) ? LO_I32_UB_TENSOR_OFFSET : (6 * UB_UINT8_BLOCK_SIZE);
        constexpr uint32_t GO_UB_TENSOR_OFFSET = 8 * UB_UINT8_BLOCK_SIZE;

        constexpr uint32_t TV_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t HM_UB_TENSOR_OFFSET = 10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE;
#if defined(V30_DUAL_Q) && V30_DUAL_Q && defined(V34_BATCH16_1DMA) && V34_BATCH16_1DMA
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 177152U;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 178176U;
        constexpr uint32_t GO1_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE;
#elif defined(V30_DUAL_Q) && V30_DUAL_Q
        constexpr uint32_t GM_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE + 4 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GO1_UB_TENSOR_OFFSET = 2 * UB_UINT8_BLOCK_SIZE; // [32768, 65536): freed 2nd LS slot!
#else
        constexpr uint32_t GM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 2 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t GL_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 5 * REPEAT_SIZE_IN_BYTE;
#endif
#endif
        constexpr uint32_t DM_UB_TENSOR_OFFSET =
            10 * UB_UINT8_BLOCK_SIZE + 9 * UB_UINT8_VECTOR_SIZE + 8 * REPEAT_SIZE_IN_BYTE;
        constexpr uint32_t BF16_ALPHA_UB_TENSOR_OFFSET = (FA4_BF16_PRELAUNCH > 2)
            ? (DM_UB_TENSOR_OFFSET + 8U * FLOAT_VECTOR_SIZE * sizeof(float))
            : (DM_UB_TENSOR_OFFSET + (2U * MAX_ROW_NUM_SUB_CORE + FLOAT_VECTOR_SIZE) * sizeof(float));
        constexpr uint32_t ALPHA_UB_TENSOR_OFFSET = 11 * UB_UINT8_BLOCK_SIZE;
        constexpr uint32_t VSCALE_UB_TENSOR_OFFSET = ALPHA_UB_TENSOR_OFFSET + 3 * MAX_ROW_NUM_SUB_CORE * sizeof(float);
        constexpr uint32_t VMEAN_UB_TENSOR_OFFSET = VSCALE_UB_TENSOR_OFFSET + 128U * sizeof(float);

        static_assert(BF16_ALPHA_UB_TENSOR_OFFSET +
                              ((FA4_BF16_PRELAUNCH > 2) ? 8U : 3U) * FLOAT_VECTOR_SIZE * sizeof(float) <=
                          ALPHA_UB_TENSOR_OFFSET,
                      "FA4_BF16_VEC_V2 alpha ring overlaps DM or rs0/mask");

        loI32UbTensor = resource.ubBuf.template GetBufferByByte<int32_t>(LO_I32_UB_TENSOR_OFFSET);
        rowSumRawUbTensor = resource.ubBuf.template GetBufferByByte<int32_t>(0U); // [0, 8192): dead lsUbTensor during RescaleO
        loUbTensor = resource.ubBuf.template GetBufferByByte<float>(LO_UB_TENSOR_OFFSET);
        dmUbTensor = resource.ubBuf.template GetBufferByByte<float>(DM_UB_TENSOR_OFFSET);
        bf16AlphaUbTensor = resource.ubBuf.template GetBufferByByte<float>(BF16_ALPHA_UB_TENSOR_OFFSET);
        alphaUbTensor = resource.ubBuf.template GetBufferByByte<float>(ALPHA_UB_TENSOR_OFFSET);
        vScaleUbTensor = resource.ubBuf.template GetBufferByByte<float>(VSCALE_UB_TENSOR_OFFSET);
        vMeanUbTensor = resource.ubBuf.template GetBufferByByte<float>(VMEAN_UB_TENSOR_OFFSET);
        glUbTensor = resource.ubBuf.template GetBufferByByte<float>(GL_UB_TENSOR_OFFSET);
        tvUbTensor = resource.ubBuf.template GetBufferByByte<float>(TV_UB_TENSOR_OFFSET);
        goUbTensor16 = resource.ubBuf.template GetBufferByByte<ElementOutput>(GO_UB_TENSOR_OFFSET);
        goUbTensor32 = resource.ubBuf.template GetBufferByByte<float>(GO_UB_TENSOR_OFFSET);
#if defined(V30_DUAL_Q) && V30_DUAL_Q
        goUbTensor16Bank_[0] = goUbTensor16;
        goUbTensor32Bank_[0] = goUbTensor32;
        goUbTensor16Bank_[1] = resource.ubBuf.template GetBufferByByte<ElementOutput>(GO1_UB_TENSOR_OFFSET);
        goUbTensor32Bank_[1] = resource.ubBuf.template GetBufferByByte<float>(GO1_UB_TENSOR_OFFSET);
#endif
        hmUbTensor = resource.ubBuf.template GetBufferByByte<float>(HM_UB_TENSOR_OFFSET);
        gmUbTensor = resource.ubBuf.template GetBufferByByte<float>(GM_UB_TENSOR_OFFSET);
#if defined(R112_QUAD_Q) && R112_QUAD_Q
        glUbTensorBank_[0] = glUbTensor;
        glUbTensorBank_[1] = gmUbTensor;
#endif
        static_assert(DM_UB_TENSOR_OFFSET + (2 * MAX_ROW_NUM_SUB_CORE + FLOAT_VECTOR_SIZE) * sizeof(float) <=
                          LSE_STAGING_UB_OFFSET,
                      "LSE staging overlaps live DM rows");
        lseStagingUbTensor = resource.ubBuf.template GetBufferByByte<float>(LSE_STAGING_UB_OFFSET);
    }

    __aicore__ inline void SetVScaleMean(AscendC::GlobalTensor<float> gVScale, AscendC::GlobalTensor<float> gVMean,
                                         bool hasVMean)
    {
        gVScale_ = gVScale;
        gVMean_ = gVMean;
        hasVMean_ = hasVMean;
#if SOL_V3_VEC
        cachedVHead_ = ~0U;
#endif
    }

    __aicore__ inline void SetRowSumIn(AscendC::GlobalTensor<ElementInput> gRowSum)
    {
        gRowSum_ = gRowSum;
    }

    __aicore__ inline void SetAllDmOne(bool allDmOne)
    {
        allDmOne_ = allDmOne;
    }

    __aicore__ inline void SetMask(int32_t len)
    {
        uint64_t mask = 0;
        uint64_t one = 1;
        uint64_t temp = static_cast<uint64_t>(len) % static_cast<uint64_t>(FLOAT_VECTOR_SIZE);
        for (uint64_t i = 0; i < temp; i++) {
            mask |= one << i;
        }

        if (len == VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        } else if (len >= FLOAT_VECTOR_SIZE) {
            AscendC::SetVectorMask<int8_t>(mask, (uint64_t)-1);
        } else {
            AscendC::SetVectorMask<int8_t>(0x0, mask);
        }
    }

#if T016_IDENTITY_O
    __aicore__ inline bool AllFactorsOne(uint32_t offset, uint32_t rows)
    {
        // Directly inspect the consumed ring slot. No scratch, mask-changing
        // count API, approximate reduction, or read of rounded padding.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        bool identity = true;
        for (uint32_t i = 0; i < rows; ++i) {
            if (dmUbTensor.GetValue(offset + i) != 1.0f) {
                identity = false;
                break;
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        return identity;
    }
#endif

    __aicore__ inline void InvalidLineLSEProcess(uint32_t qNThisSubBlock, int32_t invalidSuffixStartRow,
                                                 uint32_t qSBlockIdx, uint32_t inRowOffsetThisSubBlock,
                                                 uint32_t totalRowNum, int32_t invalidPrefixEndRow, uint32_t qSeqlen,
                                                 uint32_t qSThisSubBlock,
                                                 const AscendC::LocalTensor<float>& lseUbTensor)
    {
        if (totalRowNum == 0U || (invalidSuffixStartRow == 0 && invalidPrefixEndRow == qSeqlen)) {
            return;
        }
        const uint32_t headCount = qNThisSubBlock == 0U ? 1U : qNThisSubBlock;
        const uint32_t rowsPerHead = qNThisSubBlock == 0U ? totalRowNum : qSThisSubBlock;
        const int64_t tokenStart =
            static_cast<int64_t>(qSBlockIdx) * VECTOR_SIZE + (qNThisSubBlock == 0U ? inRowOffsetThisSubBlock : 0U);
        uint64_t headMask = 0;
        if (invalidPrefixEndRow >= 0 && invalidPrefixEndRow != qSeqlen && invalidPrefixEndRow > tokenStart) {
            const uint32_t prefixRows = AscendC::Std::min(static_cast<int64_t>(rowsPerHead),
                                                          static_cast<int64_t>(invalidPrefixEndRow) - tokenStart);
            headMask |= ~uint64_t{0} >> (FLOAT_VECTOR_SIZE - prefixRows);
        }
        if (invalidSuffixStartRow > 0 && invalidSuffixStartRow < tokenStart + rowsPerHead) {
            const uint32_t suffixStart = invalidSuffixStartRow > tokenStart ? invalidSuffixStartRow - tokenStart : 0U;
            const uint32_t suffixRows = rowsPerHead - suffixStart;
            headMask |= (~uint64_t{0} >> (FLOAT_VECTOR_SIZE - suffixRows)) << suffixStart;
        }
        if (headMask == 0U) {
            return;
        }
        uint64_t invalidMask = 0;
        for (uint32_t headIdx = 0; headIdx < headCount; ++headIdx) {
            invalidMask |= headMask << (headIdx * rowsPerHead);
        }
        // Each vector owns at most 64 rows; mask from the aligned base even for unaligned heads.
        uint64_t mask[2] = {invalidMask, 0};
        AscendC::Duplicate<float>(lseUbTensor, LSE_OUT_INI, mask, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ClearInvalidOutputRows(uint32_t ubRowOffset, uint32_t tokenStart, uint32_t tokenNum,
                                                  int32_t invalidSuffixStartRow, int32_t invalidPrefixEndRow,
                                                  uint32_t qSeqlen, uint32_t embedRound)
    {
        if (tokenNum == 0U) {
            return;
        }

        // invalidSuffixStartRow marks an invalid suffix [invalidSuffixStartRow, qSeqlen).
        if (invalidSuffixStartRow > 0) {
            uint32_t suffixStart = static_cast<uint32_t>(invalidSuffixStartRow);
            uint32_t localStart = 0U;
            if (tokenStart < suffixStart) {
                uint32_t validPrefix = suffixStart - tokenStart;
                localStart = validPrefix < tokenNum ? validPrefix : tokenNum;
            }
            if (localStart < tokenNum) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate<ElementOutput>(goUbTensor16[(ubRowOffset + localStart) * embedRound],
                                                  static_cast<ElementOutput>(0), (tokenNum - localStart) * embedRound);
            }
        }

        // invalidPrefixEndRow marks an invalid prefix [0, invalidPrefixEndRow).
        if (invalidPrefixEndRow >= 0 && invalidPrefixEndRow != static_cast<int32_t>(qSeqlen)) {
            uint32_t prefixEnd = static_cast<uint32_t>(invalidPrefixEndRow);
            uint32_t localEnd = 0U;
            if (tokenStart < prefixEnd) {
                uint32_t invalidPrefix = prefixEnd - tokenStart;
                localEnd = invalidPrefix < tokenNum ? invalidPrefix : tokenNum;
            }
            if (localEnd > 0U) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate<ElementOutput>(goUbTensor16[ubRowOffset * embedRound], static_cast<ElementOutput>(0),
                                                  localEnd * embedRound);
            }
        }
    }

    // oHiddenSize is the output row pitch (qHeads * embedV for BSND, embedV for
    // BNSD); oHeadStride is the step between adjacent heads in GM (embedV for
    // BSND, maxQSeqlen * embedV for BNSD).
    __aicore__ inline void CopyOToGm(AscendC::GlobalTensor<ElementOutput> gOutput, uint32_t proTokenIdx,
                                     uint32_t proTokenNum, uint32_t epiTokenNum, uint32_t integralHeadNum,
                                     uint32_t qSThisSubBlock, uint32_t embed, uint32_t embedRound, uint32_t oHiddenSize,
                                     uint32_t oHeadStride)
    {
        uint32_t innerOGmOffset = 0;
        uint32_t innerGOUbOffset = 0;
#if T026_HOIST_VEC || (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
        const uint32_t dstGapElems = oHiddenSize - embed;
        const bool useFastDataCopy =
            (embed == 128U) && (embedRound == 128U) && ((dstGapElems % BLOCK_SIZE) == 0U) &&
            ((dstGapElems / BLOCK_SIZE) <= 65535U);
#endif
        if (proTokenNum != 0U) {
            auto dst = gOutput[innerOGmOffset + proTokenIdx * oHiddenSize];
            detail::h3_try_disable_l2_cache_ro(dst);
#if T026_HOIST_VEC || (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            if (useFastDataCopy) {
                AscendC::DataCopy(dst, goUbTensor16[innerGOUbOffset],
                                  AscendC::DataCopyParams(static_cast<uint16_t>(proTokenNum),
                                                          static_cast<uint16_t>(embed / BLOCK_SIZE), 0,
                                                          static_cast<uint16_t>(dstGapElems / BLOCK_SIZE)));
            } else
#endif
            {
                AscendC::DataCopyPad(dst, goUbTensor16[innerGOUbOffset],
                                     AscendC::DataCopyExtParams(proTokenNum, embed * SIZE_OF_16BIT, 0,
                                                                (oHiddenSize - embed) * SIZE_OF_16BIT, 0));
            }
            innerOGmOffset += oHeadStride;
            innerGOUbOffset += proTokenNum * embedRound;
        }
        for (uint32_t qN_idx = 0; qN_idx < integralHeadNum; qN_idx++) {
            auto dst = gOutput[innerOGmOffset];
            detail::h3_try_disable_l2_cache_ro(dst);
#if T026_HOIST_VEC || (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            if (useFastDataCopy) {
                AscendC::DataCopy(dst, goUbTensor16[innerGOUbOffset],
                                  AscendC::DataCopyParams(static_cast<uint16_t>(qSThisSubBlock),
                                                          static_cast<uint16_t>(embed / BLOCK_SIZE), 0,
                                                          static_cast<uint16_t>(dstGapElems / BLOCK_SIZE)));
            } else
#endif
            {
                AscendC::DataCopyPad(dst, goUbTensor16[innerGOUbOffset],
                                     AscendC::DataCopyExtParams(qSThisSubBlock, embed * SIZE_OF_16BIT, 0,
                                                                (oHiddenSize - embed) * SIZE_OF_16BIT, 0));
            }
            innerOGmOffset += oHeadStride;
            innerGOUbOffset += qSThisSubBlock * embedRound;
        }
        if (epiTokenNum != 0U) {
            auto dst = gOutput[innerOGmOffset];
            detail::h3_try_disable_l2_cache_ro(dst);
#if T026_HOIST_VEC || (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            if (useFastDataCopy) {
                AscendC::DataCopy(dst, goUbTensor16[innerGOUbOffset],
                                  AscendC::DataCopyParams(static_cast<uint16_t>(epiTokenNum),
                                                          static_cast<uint16_t>(embed / BLOCK_SIZE), 0,
                                                          static_cast<uint16_t>(dstGapElems / BLOCK_SIZE)));
            } else
#endif
            {
                AscendC::DataCopyPad(dst, goUbTensor16[innerGOUbOffset],
                                     AscendC::DataCopyExtParams(epiTokenNum, embed * SIZE_OF_16BIT, 0,
                                                                (oHiddenSize - embed) * SIZE_OF_16BIT, 0));
            }
        }
    }

    // FD-only: fp32 variant of CopyOToGm used when writing partial O into
    // splitParams.gCombineo (needs higher precision before the combine-scale step).
    __aicore__ inline void CopyOToGmFp32(AscendC::GlobalTensor<float> gOutput, uint32_t proTokenIdx,
                                         uint32_t proTokenNum, uint32_t epiTokenNum, uint32_t integralHeadNum,
                                         uint32_t qSThisSubBlock, uint32_t embed, uint32_t embedRound,
                                         uint32_t oHiddenSize, uint32_t oHiddenSize_gmlo)
    {
        uint32_t innerOGmOffset = 0;
        uint32_t innerGOUbOffset = 0;
        uint32_t blockLen = embed * sizeof(float);
        uint32_t blockLenAligned = (blockLen + 31) / 32 * 32;
        uint32_t srcStride = (embedRound * sizeof(float) - blockLenAligned) / 32;
        if (proTokenNum != 0U) {
            AscendC::DataCopyPad(gOutput[innerOGmOffset + proTokenIdx * oHiddenSize_gmlo],
                                 goUbTensor32[innerGOUbOffset],
                                 AscendC::DataCopyExtParams(proTokenNum, blockLen, srcStride,
                                                            (oHiddenSize_gmlo - embed) * sizeof(float), 0));
            innerOGmOffset += embed;
            innerGOUbOffset += proTokenNum * embedRound;
        }
        for (uint32_t qN_idx = 0; qN_idx < integralHeadNum; qN_idx++) {
            AscendC::DataCopyPad(gOutput[innerOGmOffset], goUbTensor32[innerGOUbOffset],
                                 AscendC::DataCopyExtParams(qSThisSubBlock, blockLen, srcStride,
                                                            (oHiddenSize_gmlo - embed) * sizeof(float), 0));
            innerOGmOffset += embed;
            innerGOUbOffset += qSThisSubBlock * embedRound;
        }
        if (epiTokenNum != 0U) {
            AscendC::DataCopyPad(gOutput[innerOGmOffset], goUbTensor32[innerGOUbOffset],
                                 AscendC::DataCopyExtParams(epiTokenNum, blockLen, srcStride,
                                                            (oHiddenSize_gmlo - embed) * sizeof(float), 0));
        }
    }

    // Cross-task WAR guard for lseStagingUbTensor (one staging buffer, reused by
    // every task's LSE epilogue). The MTE3 store of task i reads the staging
    // buffer, and a later task's epilogue rewrites it with Ln; with STACK_SLOTS
    // task-state slots the rewrite lands >= 2 tasks later, so the wait belongs at
    // the writer (epilogue), not at the next task's first softmax tile.
    __aicore__ inline uint32_t TaskStateEventId(uint32_t taskStateSlot)
    {
        return taskStateSlot == 0 ? EVENT_ID4 : (taskStateSlot == 1 ? EVENT_ID6 : EVENT_ID7);
    }

    // SplitKV writes per-split partial LSE; the combine epilogue rescales
    // gCombineo against gLseFD, never the final gLse.
    __aicore__ inline void CopyLseToGmSplitKV(AscendC::GlobalTensor<ElementLse> gCombineLse, uint32_t qNThisSubBlock,
                                              uint32_t qSBlockSize, uint32_t totalRowNum, uint32_t qHeads_gmlse)
    {
        auto lseBroadcastUbTensor = lseStagingUbTensor[FLOAT_VECTOR_SIZE];
        if (qNThisSubBlock == 0U) {
            AscendC::DataCopyPad(
                gCombineLse, lseBroadcastUbTensor,
                AscendC::DataCopyExtParams(totalRowNum, sizeof(float), 0, (qHeads_gmlse - 1) * sizeof(float), 0));
            return;
        }
        for (uint32_t qNIdx = 0; qNIdx < qNThisSubBlock; qNIdx++) {
            AscendC::DataCopyPad(
                gCombineLse[qNIdx], lseBroadcastUbTensor[qNIdx * qSBlockSize * FLOAT_BLOCK_SIZE],
                AscendC::DataCopyExtParams(qSBlockSize, sizeof(float), 0, (qHeads_gmlse - 1) * sizeof(float), 0));
        }
    }

    __aicore__ inline void CopyLseToGm(AscendC::GlobalTensor<ElementLse> gLse, const LayoutLse& layoutLse,
                                       uint32_t qNThisSubBlock, uint32_t qSThisSubBlock, uint32_t totalRowNum)
    {
        uint32_t lseHeadCount = (qNThisSubBlock == 0U) ? 1U : qNThisSubBlock;
        uint32_t lseSeqLen = totalRowNum / lseHeadCount;
        uint32_t lseHeadStrideGm = layoutLse.stride(0);
        bool isLseContiguous = (lseHeadCount == 1U) || (lseHeadStrideGm == lseSeqLen);

        if (isLseContiguous) {
            AscendC::DataCopyPad(gLse, lseStagingUbTensor,
                                 AscendC::DataCopyExtParams(1, totalRowNum * sizeof(float), 0, 0, 0));
        } else if (lseSeqLen % FLOAT_BLOCK_SIZE == 0U) {
            AscendC::DataCopyPad(gLse, lseStagingUbTensor,
                                 AscendC::DataCopyExtParams(lseHeadCount, lseSeqLen * sizeof(float), 0,
                                                            (lseHeadStrideGm - lseSeqLen) * sizeof(float), 0));
        } else {
            // FA4 already has aligned broadcast rows in UB. Scatter them directly;
            // the FA3 GM staging round-trip regresses TND varlen workloads on FA4.
            auto lseBroadcastUbTensor = lseStagingUbTensor[FLOAT_VECTOR_SIZE];
            for (uint32_t sIdx = 0; sIdx < lseSeqLen; ++sIdx) {
                AscendC::DataCopyPad(gLse[sIdx], lseBroadcastUbTensor[sIdx * FLOAT_BLOCK_SIZE],
                                     AscendC::DataCopyExtParams(lseHeadCount, sizeof(float), lseSeqLen - 1U,
                                                                (lseHeadStrideGm - 1U) * sizeof(float), 0));
            }
        }
    }

    __aicore__ inline void AcquireInt32Scratch(bool vMte2PreArmed = false)
    {
        // PIPE_V must finish preceding SM/RO accesses to [65536, 98304).
#if SOL_V3_VEC
        // Fresh per-call fence. V_MTE2(7) has no live producer outside this pair.
        if (!vMte2PreArmed) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
#else
        (void)vMte2PreArmed;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
#endif
    }

    __aicore__ inline void ReleaseInt32Scratch()
    {
#if !SOL_V3_VEC
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
#endif
    }

    __aicore__ inline void
    SubCoreCompute(AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
                   AscendC::GlobalTensor<ElementUpdate> gUpdate, AscendC::GlobalTensor<ElementLse> gLse,
                   const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, const LayoutUpdate& layoutUpdate,
                   const LayoutLse& layoutLse, uint32_t qNThisSubBlock, uint32_t qSThisSubBlock, uint32_t totalRowNum,
                   uint32_t isFirstStackTile, uint32_t isLastStackTile, uint32_t curStackTileMod,
                   uint32_t taskStateSlot, uint32_t needRowLoop, uint32_t isLastRowLoop, uint32_t rowOffsetLoop,
                   const SplitKVParams& splitParams, uint32_t rowOffsetCurLoop, int32_t invalidSuffixStartRow,
                   int32_t invalidPrefixEndRow, uint32_t qSeqlen, uint32_t qSBlockIdx, uint32_t rowNum,
                   uint32_t inRowOffsetThisSubBlock, uint32_t curQNBlockTile, uint32_t oHeadStride,
                   bool vMte2PreArmed = false)
    {
        // In the D128 single-row-loop MLA path both broadcasts fit side by side in tv.
        // Their consumers are independent of the lo cast until the MLA.
        constexpr bool pairBroadcasts =
#if SOL_V3_VEC && T024_RESCALE_MLA && !T016_IDENTITY_O
            std::is_same_v<ElementInput, int32_t> && T019_NO_ALPHA == 0 && T019_CUBE_ROWSUM == 0;
#else
            false;
#endif
        uint32_t curRowNum = layoutInput.shape(0);
        uint32_t embed = layoutInput.shape(1);
        uint32_t embedRound = layoutInput.stride(0);
        uint32_t curRowNumRound = RoundUp(curRowNum, FLOAT_BLOCK_SIZE);
        uint32_t qSBlockSize = layoutOutput.shape(0);
        uint32_t oHiddenSize = layoutOutput.shape(1);
        uint32_t qHeads = layoutLse.shape(0);
        uint32_t dmUbOffsetCurStackTile = curStackTileMod * DM_SLOT_STRIDE + rowOffsetLoop;
        uint32_t stateRowOffset = taskStateSlot * 64 + rowOffsetLoop;
        auto lseUbTensor = lseStagingUbTensor;
        auto lseBroadcastUbTensor = lseUbTensor[FLOAT_VECTOR_SIZE];

        // FD: read partial-O / partial-LSE hidden dims from splitParams layouts.
        uint32_t oHiddenSize_gmlo = 0;
        uint32_t qHeads_gmlse = 0;
        if (splitParams.isSplitkv) {
            oHiddenSize_gmlo = splitParams.layoutgmLo->shape(1);
            qHeads_gmlse = splitParams.layoutgmLse->shape(1);
        }

        if constexpr (std::is_same_v<ElementInput, int32_t> && T019_CUBE_ROWSUM) {
            // Issue 1 single contiguous 8 KB GM->UB burst (curRowNum * 32 int32) overlapped with loI32 & go*dm!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::DataCopy(rowSumRawUbTensor, gRowSum_[static_cast<uint64_t>(rowOffsetCurLoop) * 32U],
                              AscendC::DataCopyParams(1, static_cast<uint16_t>(curRowNum * 4U), 0, 0));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        }
#if defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2
        constexpr bool kBf16VecV2Eligible =
            (LSE_MODE_ == LseModeT::NONE) && std::is_same_v<ElementInput, float> &&
            std::is_same_v<ElementOutput, bfloat16_t>;
        const bool useBf16VecV2 = kBf16VecV2Eligible && !splitParams.isSplitkv && (totalRowNum <= FLOAT_VECTOR_SIZE);
        const bool leanEvent6 = useBf16VecV2 && (needRowLoop == 0U);
        constexpr bool useBf16DirectS = false;
#elif defined(FA4_BF16_S_BF16) && FA4_BF16_S_BF16
        constexpr bool useBf16VecV2 = false;
        constexpr bool kBf16DirectSEligible =
            (LSE_MODE_ == LseModeT::NONE) && std::is_same_v<ElementInput, float> &&
            std::is_same_v<ElementOutput, bfloat16_t>;
        const bool useBf16DirectS = kBf16DirectSEligible && !splitParams.isSplitkv && (totalRowNum <= FLOAT_VECTOR_SIZE);
#if defined(R61_FIX_C) && R61_FIX_C
        const bool leanEvent6 = (V30_DUAL_Q != 0) && useBf16DirectS && (embed == 128U) &&
                                !needRowLoop && !isFirstStackTile && !isLastStackTile;
#else
        constexpr bool leanEvent6 = false;
#endif
#else
        constexpr bool useBf16VecV2 = false;
        constexpr bool leanEvent6 = false;
        constexpr bool useBf16DirectS = false;
#endif
        if (!isFirstStackTile) {
            if constexpr (std::is_same_v<ElementInput, int32_t>) {
                AcquireInt32Scratch(vMte2PreArmed);
                AscendC::DataCopy(loI32UbTensor, gInput,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
            } else if (useBf16VecV2 || useBf16DirectS) {
                // OnlineSoftmax uses [96KB, 128KB) as reduction/sBf16 scratch on PIPE_V: fence with fresh V_MTE2(EVENT_ID7).
                if (!vMte2PreArmed) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                }
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                AscendC::DataCopy(loUbTensor, gInput,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                AscendC::DataCopy(loUbTensor, gInput,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }
        if (!leanEvent6 || isFirstStackTile) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        }
        if (!isFirstStackTile) {
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            if (needRowLoop) {
                AscendC::DataCopy(goUbTensor32, gUpdate,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (useBf16VecV2) {
                if constexpr (std::is_same_v<ElementInput, float>) {
                    const uint32_t alphaOff = curStackTileMod * FLOAT_VECTOR_SIZE + rowOffsetLoop;
                    const bool skipDm = allDmOne_;
                    if (!skipDm) {
                        // Pair Brcb(dm) and Brcb(alpha) side by side in tvUbTensor while lo loads via MTE2.
                        AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                      dmUbTensor[dmUbOffsetCurStackTile].ReinterpretCast<uint32_t>(),
                                      curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                        AscendC::Brcb(tvUbTensor[512U].ReinterpretCast<uint32_t>(),
                                      bf16AlphaUbTensor[alphaOff].ReinterpretCast<uint32_t>(),
                                      curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                            AscendC::Mul<float, false>(
                                goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE],
                                tvUbTensor, (uint64_t)0, curRowNum,
                                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                            embedRound / FLOAT_BLOCK_SIZE, 1));
                        }
                        if (embed % FLOAT_VECTOR_SIZE > 0) {
                            SetMask(embed % FLOAT_VECTOR_SIZE);
                            AscendC::Mul<float, false>(
                                goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                curRowNum,
                                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                            embedRound / FLOAT_BLOCK_SIZE, 1));
                            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        AscendC::PipeBarrier<PIPE_V>();
                        auto alphaBroadcast = tvUbTensor[512U];
                        for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                            AscendC::MulAddDst<float, float, false>(
                                goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], loUbTensor[vmul_idx * FLOAT_VECTOR_SIZE],
                                alphaBroadcast, (uint64_t)0, curRowNum,
                                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                            embedRound / FLOAT_BLOCK_SIZE, 1));
                        }
                        if (embed % FLOAT_VECTOR_SIZE > 0) {
                            SetMask(embed % FLOAT_VECTOR_SIZE);
                            AscendC::MulAddDst<float, float, false>(
                                goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                loUbTensor[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], alphaBroadcast, (uint64_t)0,
                                curRowNum,
                                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                            embedRound / FLOAT_BLOCK_SIZE, 1));
                            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        // Exact allDmOne: skip go *= dm completely; overlap Brcb(alpha) with lo GM load, then MulAddDst.
                        AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                      bf16AlphaUbTensor[alphaOff].ReinterpretCast<uint32_t>(),
                                      curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                            AscendC::MulAddDst<float, float, false>(
                                goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], loUbTensor[vmul_idx * FLOAT_VECTOR_SIZE],
                                tvUbTensor, (uint64_t)0, curRowNum,
                                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                            embedRound / FLOAT_BLOCK_SIZE, 1));
                        }
                        if (embed % FLOAT_VECTOR_SIZE > 0) {
                            SetMask(embed % FLOAT_VECTOR_SIZE);
                            AscendC::MulAddDst<float, float, false>(
                                goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                loUbTensor[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                curRowNum,
                                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                            embedRound / FLOAT_BLOCK_SIZE, 1));
                            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            } else {
#if (T026_ALL_DM_ONE && T026_DIAG_FIRST) || (defined(R110_ZERO_SHIFT_EXP) && R110_ZERO_SHIFT_EXP)
            const bool skipDm = (T019_CUBE_ROWSUM == 0) && allDmOne_;
#else
            constexpr bool skipDm = false;
#endif
            const bool canPairBroadcasts =
                pairBroadcasts && !skipDm && embed == 128U && curRowNumRound <= FLOAT_VECTOR_SIZE;
            if (!skipDm) {
#if T016_IDENTITY_O
                if (!AllFactorsOne(dmUbOffsetCurStackTile, curRowNum)) {
#endif
                AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                              dmUbTensor[dmUbOffsetCurStackTile].ReinterpretCast<uint32_t>(),
                              curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                if (canPairBroadcasts) {
                    AscendC::Brcb(tvUbTensor[512U].template ReinterpretCast<uint32_t>(),
                                  alphaUbTensor[dmUbOffsetCurStackTile].template ReinterpretCast<uint32_t>(),
                                  curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                }
                AscendC::PipeBarrier<PIPE_V>();
                // *** go = go * dm_block
                for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                    AscendC::Mul<float, false>(goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE],
                                               goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                               curRowNum,
                                               AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                           embedRound / FLOAT_BLOCK_SIZE, 1));
                }
                if (embed % FLOAT_VECTOR_SIZE > 0) {
                    SetMask(embed % FLOAT_VECTOR_SIZE);
                    AscendC::Mul<float, false>(goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                               goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                               (uint64_t)0, curRowNum,
                                               AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                           embedRound / FLOAT_BLOCK_SIZE, 1));
                    AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                }
                if (!canPairBroadcasts) {
                    AscendC::PipeBarrier<PIPE_V>();
                }
#if T016_IDENTITY_O
                }
#endif
            }
            if constexpr (std::is_same_v<ElementInput, int32_t> && T019_CUBE_ROWSUM) {
                // Consume already-landed contiguous rowSumRawUbTensor on PIPE_V (zero MTE2 stall!)
                auto tmpI32 = tvUbTensor[512].template ReinterpretCast<int32_t>();
                auto tmpF = tvUbTensor[1024];
                auto llLocal = tvUbTensor[1536];
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::DataCopy(tmpI32, rowSumRawUbTensor,
                                  AscendC::DataCopyParams(static_cast<uint16_t>(curRowNum), 1, 3, 0));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::Cast<float, int32_t, false>(tmpF, tmpI32, AscendC::RoundMode::CAST_NONE,
                                                     static_cast<uint64_t>(0), curRowNumRound / FLOAT_BLOCK_SIZE,
                                                     AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BlockReduceMax<float, false>(llLocal, tmpF, curRowNumRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                SetMask(static_cast<int32_t>(curRowNum));
                auto glTile = glUbTensor[stateRowOffset];
                AscendC::Mul<float, false>(glTile, dmUbTensor[dmUbOffsetCurStackTile], glTile, static_cast<uint64_t>(0),
                                           1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                if constexpr (T019_NO_ALPHA == 0) {
                    AscendC::Mul<float, false>(llLocal, alphaUbTensor[dmUbOffsetCurStackTile], llLocal,
                                               static_cast<uint64_t>(0), 1,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add<float, false>(glTile, glTile, llLocal, static_cast<uint64_t>(0), 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
            }
#if T024_RESCALE_MLA
            if constexpr (std::is_same_v<ElementInput, int32_t> && T019_NO_ALPHA == 0 && T019_CUBE_ROWSUM == 0) {
                if (!canPairBroadcasts) {
                    // Overlap Brcb(alpha) with the GM load of loI32.
                    AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                  alphaUbTensor[dmUbOffsetCurStackTile].ReinterpretCast<uint32_t>(),
                                  curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                }
            }
#endif
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if constexpr (std::is_same_v<ElementInput, int32_t>) {
                AscendC::Cast<float, int32_t, false>(
                    loUbTensor, loI32UbTensor, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                    (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                    AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (T019_NO_ALPHA == 0) {
#if T024_RESCALE_MLA
                    if constexpr (T019_CUBE_ROWSUM != 0) {
                        AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                      alphaUbTensor[dmUbOffsetCurStackTile].ReinterpretCast<uint32_t>(),
                                      curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    auto alphaBroadcast = canPairBroadcasts ? tvUbTensor[512U] : tvUbTensor;
                    for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                        AscendC::MulAddDst<float, float, false>(
                            goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], loUbTensor[vmul_idx * FLOAT_VECTOR_SIZE],
                            alphaBroadcast, (uint64_t)0, curRowNum,
                            AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                        embedRound / FLOAT_BLOCK_SIZE, 1));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    ReleaseInt32Scratch();
#else
                    AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                                  alphaUbTensor[dmUbOffsetCurStackTile].ReinterpretCast<uint32_t>(),
                                  curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
                        AscendC::Mul<float, false>(loUbTensor[vmul_idx * FLOAT_VECTOR_SIZE],
                                                   loUbTensor[vmul_idx * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                                   curRowNum,
                                                   AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                               embedRound / FLOAT_BLOCK_SIZE, 1));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add<float, false>(goUbTensor32, goUbTensor32, loUbTensor, (uint64_t)0,
                                               (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    ReleaseInt32Scratch();
#endif
                } else {
                    AscendC::Add<float, false>(goUbTensor32, goUbTensor32, loUbTensor, (uint64_t)0,
                                               (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    ReleaseInt32Scratch();
                }
            } else {
                // *** go = lo + go
                AscendC::Add<float, false>(goUbTensor32, goUbTensor32, loUbTensor, (uint64_t)0,
                                           (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                if (useBf16DirectS) {
                    // Drain PIPE_V read of loUbTensor before next OnlineSoftmax loads sBf16 via MTE2 into [96KB, 128KB).
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                }
            }
            }
        } else {
            // *** go = lo
            if constexpr (std::is_same_v<ElementInput, int32_t>) {
                AcquireInt32Scratch(vMte2PreArmed);
                AscendC::DataCopy(loI32UbTensor, gInput,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if constexpr (T019_CUBE_ROWSUM) {
                    auto tmpI32 = tvUbTensor[512].template ReinterpretCast<int32_t>();
                    auto tmpF = tvUbTensor[1024];
                    auto llLocal = tvUbTensor[1536];
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::SetVectorMask<int8_t>(UINT64_MAX, UINT64_MAX);
                    AscendC::DataCopy(tmpI32, rowSumRawUbTensor,
                                      AscendC::DataCopyParams(static_cast<uint16_t>(curRowNum), 1, 3, 0));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast<float, int32_t, false>(tmpF, tmpI32, AscendC::RoundMode::CAST_NONE,
                                                         static_cast<uint64_t>(0), curRowNumRound / FLOAT_BLOCK_SIZE,
                                                         AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::BlockReduceMax<float, false>(llLocal, tmpF, curRowNumRound / FLOAT_BLOCK_SIZE, 0, 1, 1, 8);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::DataCopy(glUbTensor[stateRowOffset], llLocal,
                                      AscendC::DataCopyParams(1, curRowNumRound / FLOAT_BLOCK_SIZE, 0, 0));
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast<float, int32_t, false>(
                    goUbTensor32, loI32UbTensor, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                    (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                    AscendC::UnaryRepeatParams(1, 1, 8, 8));
                AscendC::PipeBarrier<PIPE_V>();
                ReleaseInt32Scratch();
            } else {
                AscendC::DataCopy(goUbTensor32, gInput,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
        }

        if (!isLastStackTile) {
            if (needRowLoop) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                AscendC::DataCopy(gUpdate, goUbTensor32,
                                  AscendC::DataCopyParams(1, curRowNum * embedRound / FLOAT_BLOCK_SIZE, 0, 0));
            }
        } else {
            uint32_t proTokenIdx = rowOffsetLoop % qSThisSubBlock;
            uint32_t proTokenNum = AscendC::Std::min(curRowNum, (qSThisSubBlock - proTokenIdx)) % qSThisSubBlock;
            uint32_t integralHeadNum = (curRowNum - proTokenNum) / qSThisSubBlock;
            uint32_t epiTokenNum = curRowNum - proTokenNum - integralHeadNum * qSThisSubBlock;
            if (applySink_) {
                ApplyLearnableSink(curRowNum, stateRowOffset, rowOffsetLoop, embed, embedRound, qSThisSubBlock);
            }
#if T024_RESCALE_MLA || (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2)
            // Exact IEEE-754 1.0f / gl on 1 repeat (<=64 rows), then 128 fast Mul repeats instead of 128 slow Div repeats!
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            {
                auto oneUb = tvUbTensor[512];
                auto invGlUb = tvUbTensor[576];
                AscendC::Duplicate<float, false>(oneUb, 1.0f, (uint64_t)0, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                if (curRowNum < FLOAT_VECTOR_SIZE) {
                    SetMask(static_cast<int32_t>(curRowNum));
                }
                AscendC::Div<float, false>(invGlUb, oneUb, glUbTensor[stateRowOffset], (uint64_t)0, 1,
                                           AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                if (curRowNum < FLOAT_VECTOR_SIZE) {
                    AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(), invGlUb.ReinterpretCast<uint32_t>(),
                              curRowNumRound / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
            }
            for (uint32_t vdiv_idx = 0; vdiv_idx < embed / FLOAT_VECTOR_SIZE; ++vdiv_idx) {
                AscendC::Mul<float, false>(goUbTensor32[vdiv_idx * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[vdiv_idx * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                           curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
            }
            if (embed % FLOAT_VECTOR_SIZE > 0) {
                SetMask(embed % FLOAT_VECTOR_SIZE);
                AscendC::Mul<float, false>(goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                           (uint64_t)0, curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
            AscendC::PipeBarrier<PIPE_V>();
#else
            // *** gl_block = expand_to_block(gl)
            AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(),
                          glUbTensor.ReinterpretCast<uint32_t>()[stateRowOffset], curRowNumRound / FLOAT_BLOCK_SIZE,
                          AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            // *** go = go / gl_block
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            for (uint32_t vdiv_idx = 0; vdiv_idx < embed / FLOAT_VECTOR_SIZE; ++vdiv_idx) {
                AscendC::Div<float, false>(goUbTensor32[vdiv_idx * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[vdiv_idx * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0,
                                           curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
            }
            if (embed % FLOAT_VECTOR_SIZE > 0) {
                SetMask(embed % FLOAT_VECTOR_SIZE);
                AscendC::Div<float, false>(goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                                           goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor,
                                           (uint64_t)0, curRowNum,
                                           AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE,
                                                                       embedRound / FLOAT_BLOCK_SIZE, 1));
                AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            }
            AscendC::PipeBarrier<PIPE_V>();
#endif
            if constexpr (std::is_same_v<ElementInput, int32_t>) {
#if SOL_V3_VEC
                // [183296, 184320) is outside both the SM scratch and alpha ring.
                // SetVScaleMean invalidates the cache when the GM sources change.
                const bool cacheV = (embed == 128U && qNBlockSize_ == 1U && !splitParams.isSplitkv && !hasSink_);
                if (!cacheV || cachedVHead_ != qNStartIdx_) {
                    // Same fresh fence as the INT32 load; no launch seed on ID7.
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
#else
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
#endif
                    AscendC::DataCopy(vScaleUbTensor, gVScale_[qNStartIdx_ * embed],
                                      AscendC::DataCopyParams(1, embed / FLOAT_BLOCK_SIZE, 0, 0));
                    if (hasVMean_) {
                        AscendC::DataCopy(vMeanUbTensor, gVMean_[qNStartIdx_ * embed],
                                          AscendC::DataCopyParams(1, embed / FLOAT_BLOCK_SIZE, 0, 0));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
#if SOL_V3_VEC
                    cachedVHead_ = cacheV ? qNStartIdx_ : ~0U;
                }
#endif
                for (uint32_t c = 0; c < embed / FLOAT_VECTOR_SIZE; ++c) {
                    AscendC::Mul<float, false>(goUbTensor32[c * FLOAT_VECTOR_SIZE],
                                               goUbTensor32[c * FLOAT_VECTOR_SIZE], vScaleUbTensor[c * FLOAT_VECTOR_SIZE],
                                               (uint64_t)0, curRowNum,
                                               AscendC::BinaryRepeatParams(1, 1, 1, embedRound / FLOAT_BLOCK_SIZE,
                                                                           embedRound / FLOAT_BLOCK_SIZE, 0));
                }
                AscendC::PipeBarrier<PIPE_V>();
                if (hasVMean_) {
                    for (uint32_t c = 0; c < embed / FLOAT_VECTOR_SIZE; ++c) {
                        AscendC::Add<float, false>(goUbTensor32[c * FLOAT_VECTOR_SIZE],
                                                   goUbTensor32[c * FLOAT_VECTOR_SIZE],
                                                   vMeanUbTensor[c * FLOAT_VECTOR_SIZE], (uint64_t)0, curRowNum,
                                                   AscendC::BinaryRepeatParams(1, 1, 1, embedRound / FLOAT_BLOCK_SIZE,
                                                                               embedRound / FLOAT_BLOCK_SIZE, 0));
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            // *** go = castfp32to16(go)
            // FD: skip the fp32->fp16 cast when writing to splitParams.gCombineo
            // (partial O must stay fp32 for numerically-safe combine).
            if (!splitParams.isSplitkv) {
                if (std::is_same<ElementOutput, bfloat16_t>::value) {
                    AscendC::Cast<ElementOutput, float, false>(
                        goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_RINT, (uint64_t)0,
                        (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                } else {
                    AscendC::Cast<ElementOutput, float, false>(
                        goUbTensor16, goUbTensor32, AscendC::RoundMode::CAST_NONE, (uint64_t)0,
                        (curRowNum * embedRound + FLOAT_VECTOR_SIZE - 1) / FLOAT_VECTOR_SIZE,
                        AscendC::UnaryRepeatParams(1, 1, 4, 8));
                }
            }
            uint32_t rowStart = qSBlockIdx * VECTOR_SIZE + rowOffsetCurLoop;
            uint32_t subBlockStart = (qNThisSubBlock == 0U) ? rowStart : qSBlockIdx * VECTOR_SIZE + proTokenIdx;
            if (!splitParams.isSplitkv) {
                if (qNThisSubBlock == 0U) {
                    ClearInvalidOutputRows(0U, rowStart, curRowNum, invalidSuffixStartRow, invalidPrefixEndRow, qSeqlen,
                                           embedRound);
                } else {
                    uint32_t innerGOUbRowOffset = 0U;
                    uint32_t qBlockStart = qSBlockIdx * VECTOR_SIZE;
                    if (proTokenNum != 0U) {
                        ClearInvalidOutputRows(innerGOUbRowOffset, subBlockStart, proTokenNum, invalidSuffixStartRow,
                                               invalidPrefixEndRow, qSeqlen, embedRound);
                        innerGOUbRowOffset += proTokenNum;
                    }
                    for (uint32_t qNIdx = 0U; qNIdx < integralHeadNum; qNIdx++) {
                        ClearInvalidOutputRows(innerGOUbRowOffset, qBlockStart, qSThisSubBlock, invalidSuffixStartRow,
                                               invalidPrefixEndRow, qSeqlen, embedRound);
                        innerGOUbRowOffset += qSThisSubBlock;
                    }
                    if (epiTokenNum != 0U) {
                        ClearInvalidOutputRows(innerGOUbRowOffset, qBlockStart, epiTokenNum, invalidSuffixStartRow,
                                               invalidPrefixEndRow, qSeqlen, embedRound);
                    }
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

            // ***move O to GM: FD SplitKV writes partial fp32 O into gCombineo;
            // otherwise writes fp16 O directly to gOutput.
            if (splitParams.isSplitkv) {
                CopyOToGmFp32(splitParams.gCombineo, proTokenIdx, proTokenNum, epiTokenNum, integralHeadNum,
                              qSThisSubBlock, embed, embedRound, oHiddenSize, oHiddenSize_gmlo);
            } else {
                CopyOToGm(gOutput, proTokenIdx, proTokenNum, epiTokenNum, integralHeadNum, qSThisSubBlock, embed,
                          embedRound, oHiddenSize, oHeadStride);
            }

            if constexpr (LSE_MODE_ == LseModeT::OUT_ONLY) {
                if (isLastRowLoop) {
                    // WAR: the LSE store of the matching task-state slot may still be
                    // draining on MTE3; wait right before the staging buffer is rewritten.
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(TaskStateEventId(taskStateSlot));
                    AscendC::PipeBarrier<PIPE_V>();
                    // *** lse = ln(gl) + gm
                    AscendC::Ln<float, false>(lseUbTensor, glUbTensor[taskStateSlot * 64], (uint64_t)0,
                                              CeilDiv(totalRowNum, FLOAT_VECTOR_SIZE),
                                              AscendC::UnaryRepeatParams(1, 1, 8, 8));
                    AscendC::Add<float, false>(lseUbTensor, lseUbTensor, gmUbTensor[taskStateSlot * 64], (uint64_t)0,
                                               CeilDiv(totalRowNum, FLOAT_VECTOR_SIZE),
                                               AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));

                    if (!hasSink_) {
                        InvalidLineLSEProcess(qNThisSubBlock, invalidSuffixStartRow, qSBlockIdx,
                                              inRowOffsetThisSubBlock, totalRowNum, invalidPrefixEndRow, qSeqlen,
                                              qSThisSubBlock, lseUbTensor);
                    }
                    AscendC::Brcb(lseBroadcastUbTensor.ReinterpretCast<uint32_t>(),
                                  lseUbTensor.ReinterpretCast<uint32_t>(), CeilDiv(totalRowNum, FLOAT_BLOCK_SIZE),
                                  AscendC::BrcbRepeatParams(1, 8));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);

                    if (splitParams.isSplitkv) {
                        CopyLseToGmSplitKV(splitParams.gCombineLse, qNThisSubBlock, qSBlockSize, totalRowNum,
                                           qHeads_gmlse);
                    } else {
                        CopyLseToGm(gLse, layoutLse, qNThisSubBlock, qSThisSubBlock, totalRowNum);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(TaskStateEventId(taskStateSlot));
                }
            } else {
                // FD SplitKV must still write partial LSE even when LSE_MODE != OUT_ONLY,
                // because the combine epilogue requires per-split LSE for rescaling.
                if (false) { // Private dense kernel always has numSplits=1.
                    if (isLastRowLoop) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(TaskStateEventId(taskStateSlot));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Ln<float, false>(lseUbTensor, glUbTensor[taskStateSlot * 64], (uint64_t)0,
                                                  CeilDiv(totalRowNum, FLOAT_VECTOR_SIZE),
                                                  AscendC::UnaryRepeatParams(1, 1, 8, 8));

                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add<float, false>(lseUbTensor, lseUbTensor, gmUbTensor[taskStateSlot * 64],
                                                   (uint64_t)0, CeilDiv(totalRowNum, FLOAT_VECTOR_SIZE),
                                                   AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
                        AscendC::PipeBarrier<PIPE_V>();

                        AscendC::Brcb(lseBroadcastUbTensor.ReinterpretCast<uint32_t>(),
                                      lseUbTensor.ReinterpretCast<uint32_t>(), CeilDiv(totalRowNum, FLOAT_BLOCK_SIZE),
                                      AscendC::BrcbRepeatParams(1, 8));
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);

                        CopyLseToGmSplitKV(splitParams.gCombineLse, qNThisSubBlock, qSBlockSize, totalRowNum,
                                           qHeads_gmlse);
                        uint32_t taskStateEventId = TaskStateEventId(taskStateSlot);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(taskStateEventId);
                    }
                }
            }
        }
        if (!leanEvent6 || isLastStackTile) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID6);
        }
    }

    // Fold one bfloat16 sink logit per query head into the running max / sum
    // before O is normalized. Rows that never saw a finite score (gm == -inf,
    // or a fully masked -3e38) pick up LSE = sink and a zero output.
    __aicore__ inline void ApplyLearnableSink(uint32_t curRowNum, uint32_t stateRowOffset, uint32_t rowOffsetLoop,
                                              uint32_t embed, uint32_t embedRound, uint32_t qSThisSubBlock)
    {
        if (curRowNum == 0U) {
            return;
        }
        uint32_t aligned = RoundUp(curRowNum, FLOAT_BLOCK_SIZE);
        AscendC::LocalTensor<float> sinkRows = loUbTensor;
        AscendC::LocalTensor<float> oldMax = loUbTensor[MAX_ROW_NUM_SUB_CORE];
        AscendC::LocalTensor<float> scale = loUbTensor[MAX_ROW_NUM_SUB_CORE * 2];

        for (uint32_t row = 0; row < curRowNum; ++row) {
            uint32_t head = qNStartIdx_;
            if (qNBlockSize_ > 1U) {
                uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
                uint32_t subBlockNum = AscendC::GetSubBlockNum();
                uint32_t qNSplit = qNBlockSize_ / subBlockNum;
                uint32_t headInSub = (rowOffsetLoop + row) / qSThisSubBlock;
                head = qNStartIdx_ + subBlockIdx * qNSplit + headInSub;
            }
            sinkRows.SetValue(row, AscendC::ToFloat(gSink_.GetValue(head)));
        }
        for (uint32_t row = curRowNum; row < aligned; ++row) {
            sinkRows.SetValue(row, 0.0f);
            scale.SetValue(row, 1.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        for (uint32_t off = 0; off < curRowNum; off += FLOAT_VECTOR_SIZE) {
            uint32_t n = AscendC::Std::min(FLOAT_VECTOR_SIZE, curRowNum - off);
            SetMask(static_cast<int32_t>(n));
            AscendC::Adds<float, false>(oldMax[off], gmUbTensor[stateRowOffset + off], 0.0f, (uint64_t)0, 1,
                                        AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Max<float, false>(gmUbTensor[stateRowOffset + off], oldMax[off], sinkRows[off], (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::Sub<float, false>(scale[off], oldMax[off], gmUbTensor[stateRowOffset + off], (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::Exp<float, false>(scale[off], scale[off], (uint64_t)0, 1, AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Mul<float, false>(glUbTensor[stateRowOffset + off], glUbTensor[stateRowOffset + off], scale[off],
                                       (uint64_t)0, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::Sub<float, false>(sinkRows[off], sinkRows[off], gmUbTensor[stateRowOffset + off], (uint64_t)0, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::Exp<float, false>(sinkRows[off], sinkRows[off], (uint64_t)0, 1,
                                       AscendC::UnaryRepeatParams(1, 1, 8, 8));
            AscendC::Add<float, false>(glUbTensor[stateRowOffset + off], glUbTensor[stateRowOffset + off],
                                       sinkRows[off], (uint64_t)0, 1, AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);

        AscendC::Brcb(tvUbTensor.ReinterpretCast<uint32_t>(), scale.ReinterpretCast<uint32_t>(),
                      aligned / FLOAT_BLOCK_SIZE, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t vmul_idx = 0; vmul_idx < embed / FLOAT_VECTOR_SIZE; ++vmul_idx) {
            AscendC::Mul<float, false>(
                goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], goUbTensor32[vmul_idx * FLOAT_VECTOR_SIZE], tvUbTensor,
                (uint64_t)0, curRowNum,
                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE, embedRound / FLOAT_BLOCK_SIZE, 1));
        }
        if (embed % FLOAT_VECTOR_SIZE > 0) {
            SetMask(static_cast<int32_t>(embed % FLOAT_VECTOR_SIZE));
            AscendC::Mul<float, false>(
                goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE],
                goUbTensor32[embed / FLOAT_VECTOR_SIZE * FLOAT_VECTOR_SIZE], tvUbTensor, (uint64_t)0, curRowNum,
                AscendC::BinaryRepeatParams(1, 1, 0, embedRound / FLOAT_BLOCK_SIZE, embedRound / FLOAT_BLOCK_SIZE, 1));
            AscendC::SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WriteRepeatedScalar(AscendC::GlobalTensor<float> dst, float value, uint32_t count,
                                               uint32_t stride)
    {
        if (count == 0U) {
            return;
        }
        for (uint32_t off = 0; off < count; off += FLOAT_VECTOR_SIZE) {
            uint32_t n = AscendC::Std::min(FLOAT_VECTOR_SIZE, count - off);
            AscendC::Duplicate(lseStagingUbTensor, value, n);
            AscendC::PipeBarrier<PIPE_ALL>();
            // stride=1 must be one contiguous block. blockCount=n / blockLen=4
            // with dstStride=0 only lands one 32B burst (8 floats) on MTE3.
            if (stride <= 1U) {
                AscendC::DataCopyPad(dst[off], lseStagingUbTensor,
                                     AscendC::DataCopyExtParams(1, n * sizeof(float), 0, 0, 0));
            } else {
                AscendC::DataCopyPad(dst[off * stride], lseStagingUbTensor,
                                     AscendC::DataCopyExtParams(n, sizeof(float), 0, (stride - 1U) * sizeof(float), 0));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // Non-split empty tile: O is already 0. Replace the +inf LSE with the sink logit.
    __aicore__ inline void OverwriteEmptyTaskLse(AscendC::GlobalTensor<float> gLse, uint32_t lseHeadStride,
                                                 uint32_t tokenStart, uint32_t qSBlockSize, uint32_t qNBlockSize,
                                                 uint32_t qNStartIdx, AscendC::GlobalTensor<bfloat16_t> gSink)
    {
        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();
        if (qNBlockSize <= 1U) {
            uint32_t tokenSplit = qSBlockSize / subBlockNum;
            uint32_t tokenCount =
                (subBlockIdx == subBlockNum - 1U) ? (qSBlockSize - subBlockIdx * tokenSplit) : tokenSplit;
            if (tokenCount == 0U) {
                return;
            }
            float sink = AscendC::ToFloat(gSink.GetValue(qNStartIdx));
            WriteRepeatedScalar(gLse[qNStartIdx * lseHeadStride + tokenStart + subBlockIdx * tokenSplit], sink,
                                tokenCount, 1U);
            return;
        }
        uint32_t qNSplit = qNBlockSize / subBlockNum;
        uint32_t headBegin = subBlockIdx * qNSplit;
        uint32_t headCount = (subBlockIdx == subBlockNum - 1U) ? (qNBlockSize - headBegin) : qNSplit;
        for (uint32_t localHead = 0; localHead < headCount; ++localHead) {
            float sink = AscendC::ToFloat(gSink.GetValue(qNStartIdx + headBegin + localHead));
            WriteRepeatedScalar(gLse[(qNStartIdx + headBegin + localHead) * lseHeadStride + tokenStart], sink,
                                qSBlockSize, 1U);
        }
    }

    // First SplitKV chunk produced no tiles. Partial O stays 0; partial LSE becomes the sink.
    // Layout is (qS, qN) row-major, matching rescale's gCombineLse stores.
    __aicore__ inline void OverwriteEmptySplitLse(AscendC::GlobalTensor<float> gPartial, uint32_t qSBlockSize,
                                                  uint32_t qNBlockSize, uint32_t qNStartIdx,
                                                  AscendC::GlobalTensor<bfloat16_t> gSink)
    {
        if (AscendC::GetSubBlockIdx() != 0U) {
            return;
        }
        for (uint32_t localHead = 0; localHead < qNBlockSize; ++localHead) {
            float sink = AscendC::ToFloat(gSink.GetValue(qNStartIdx + localHead));
            WriteRepeatedScalar(gPartial[localHead], sink, qSBlockSize, qNBlockSize);
        }
    }

    __aicore__ inline void
    operator()(AscendC::GlobalTensor<ElementOutput> gOutput, AscendC::GlobalTensor<ElementInput> gInput,
               AscendC::GlobalTensor<ElementUpdate> gUpdate, AscendC::GlobalTensor<ElementLse> gLse,
               const LayoutOutput& layoutOutput, const LayoutInput& layoutInput, const LayoutUpdate& layoutUpdate,
               const LayoutLse& layoutLse, GemmCoord actualBlockShape, Arch::CrossCoreFlag pvReady,
               uint32_t qSBlockSize, uint32_t qNBlockSize, uint32_t isFirstStackTile, uint32_t isLastStackTile,
               uint32_t curStackTileMod, uint32_t taskStateSlot, uint32_t oHeadStride,
               const SplitKVParams& splitParams = SplitKVParams(), int32_t invalidSuffixStartRow = 0,
               int32_t invalidPrefixEndRow = 0, uint32_t qSeqlen = 0, uint32_t qSBlockIdx = 0,
               uint32_t curQNBlockTile = 1, bool hasSink = false, bool applySink = false, uint32_t qNStartIdx = 0,
               AscendC::GlobalTensor<bfloat16_t> gSink = {}, bool skipReadyWait = false)
    {
        hasSink_ = hasSink;
        applySink_ = applySink;
        qNStartIdx_ = qNStartIdx;
        qNBlockSize_ = qNBlockSize;
        gSink_ = gSink;
        (void)curQNBlockTile;
        uint32_t rowNum = actualBlockShape.m();
        uint32_t embed = actualBlockShape.n();
        uint32_t embedRoundV = (layoutInput.stride(0) == 0) ? BLOCK_SIZE : layoutInput.stride(0);
        uint32_t maxRowNumPerLoop = MAX_UB_O_ELEM_NUM / embedRoundV;
        uint32_t rowNumTile = RoundDown(maxRowNumPerLoop, FLOAT_BLOCK_SIZE);

        uint32_t subBlockIdx = AscendC::GetSubBlockIdx();
        uint32_t subBlockNum = AscendC::GetSubBlockNum();

        uint32_t qNSplitSubBlock = qNBlockSize / subBlockNum;
        uint32_t qNThisSubBlock = (qNBlockSize == 1U)   ? 0
                                  : (subBlockIdx == 1U) ? (qNBlockSize - qNSplitSubBlock)
                                                        : qNSplitSubBlock;
        uint32_t inRowSplitSubBlock =
            (qNBlockSize == 1U) ? (qSBlockSize / subBlockNum) : (qSBlockSize * qNSplitSubBlock);
        uint32_t inRowActualThisSubBlock = (subBlockIdx == 1U) ? (rowNum - inRowSplitSubBlock) : inRowSplitSubBlock;
        uint32_t inRowOffsetThisSubBlock = subBlockIdx * inRowSplitSubBlock;
        uint32_t outRowOffsetThisSubBlock = (qNBlockSize == 1U) ? inRowOffsetThisSubBlock : 0;
        uint32_t outColOffsetThisSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock * oHeadStride;
        uint32_t qSThisSubBlock = (qNBlockSize == 1U) ? inRowActualThisSubBlock : qSBlockSize;
        int64_t outOffsetSubBlock =
            layoutOutput.GetOffset(MatrixCoord(outRowOffsetThisSubBlock, outColOffsetThisSubBlock));

        // FD: resolve per-subblock offset for the partial O buffer (gCombineo).
        int64_t gmlooutOffsetSubBlock = 0;
        if (splitParams.isSplitkv) {
            gmlooutOffsetSubBlock =
                splitParams.layoutgmLo->GetOffset(MatrixCoord(outRowOffsetThisSubBlock, outColOffsetThisSubBlock));
        }

        uint32_t outLseRowOffsetThisSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock; // row = heads
        uint32_t outLseColOffsetThisSubBlock = (qNBlockSize == 1U) ? inRowOffsetThisSubBlock : 0; // col = sequence
        int64_t offsetLse = layoutLse.GetOffset(MatrixCoord(outLseRowOffsetThisSubBlock, outLseColOffsetThisSubBlock));
        auto gLseThisSubBlock = gLse[offsetLse];
        auto layoutOutLseThisSubBlock = layoutLse;

        // FD: resolve per-subblock offset into the partial LSE buffer (gCombineLse).
        int64_t gmLseoffsetLse = 0;
        if (splitParams.isSplitkv) {
            outLseRowOffsetThisSubBlock = (qNBlockSize == 1U) ? inRowOffsetThisSubBlock : 0;
            outLseColOffsetThisSubBlock = (qNBlockSize == 1U) ? 0 : subBlockIdx * qNSplitSubBlock;
            gmLseoffsetLse = splitParams.layoutgmLse->GetOffset(
                MatrixCoord(outLseRowOffsetThisSubBlock, outLseColOffsetThisSubBlock));
        }

        // Forward a mutable copy of splitParams into SubCoreCompute so we can
        // rewrite gCombineLse/gCombineo to the subblock-local slice.
        SplitKVParams blockParams = splitParams;
        if (splitParams.isSplitkv) {
            blockParams.gCombineLse = splitParams.gCombineLse[gmLseoffsetLse];
        }

        // Idle vectors must consume PV-ready to avoid leaving a stale flag for the next task.
        if (inRowActualThisSubBlock == 0U) {
#if T019_XRAY_STAGE != 3
            if (!skipReadyWait) {
                Arch::CrossCoreWaitFlag(pvReady);
            }
#else
            (void)pvReady;
            (void)skipReadyWait;
#endif
            allDmOne_ = false;
            return;
        }

        if (inRowActualThisSubBlock > 0U) {
            uint32_t rowLoop = CeilDiv(inRowActualThisSubBlock, rowNumTile);
            uint32_t needRowLoop = (rowLoop > 1U) ? 1 : 0;

            // The rows of each cycle consist of multiple heads with several tokens.
            // There are several integral heads, one prologue head, one epilogue head.
            uint32_t qSRemian = qSThisSubBlock;
            for (uint32_t rowLoopIdx = 0; rowLoopIdx < rowLoop; rowLoopIdx++) {
                uint32_t rowOffsetLoop = rowLoopIdx * rowNumTile;
                uint32_t rowOffsetCurLoop = inRowOffsetThisSubBlock + rowOffsetLoop;
                uint32_t rowActualCurLoop =
                    (rowLoopIdx == (rowLoop - 1U)) ? inRowActualThisSubBlock - rowLoopIdx * rowNumTile : rowNumTile;

                int64_t offsetOutput =
                    static_cast<int64_t>(rowLoopIdx * rowNumTile / qSThisSubBlock * oHeadStride) + outOffsetSubBlock;

                // FD: advance gCombineo to the current row-loop's tile offset.
                int64_t gmloffset = 0;
                if (splitParams.isSplitkv) {
                    gmloffset =
                        static_cast<int64_t>(rowLoopIdx * rowNumTile / qSThisSubBlock * embed) + gmlooutOffsetSubBlock;
                    blockParams.gCombineo = splitParams.gCombineo[gmloffset];
                }

                auto gOutputCurLoop = gOutput[offsetOutput];
                auto layoutOutputCurLoop = layoutOutput;
                int64_t offsetInput = layoutInput.GetOffset(MatrixCoord(rowOffsetCurLoop, 0));
                auto gInputCurLoop = gInput[offsetInput];
                auto layoutInputCurLoop = layoutInput.GetTileLayout(MatrixCoord(rowActualCurLoop, embed));

                // Fixed 64-row vector partitions prevent cross-task O-update overwrites.
                int64_t offsetUpdate =
                    layoutUpdate.GetOffset(MatrixCoord(subBlockIdx * FLOAT_VECTOR_SIZE + rowOffsetLoop, 0));
                auto gUpdateCurLoop = gUpdate[offsetUpdate];
                auto layoutUpdateCurLoop = layoutUpdate.GetTileLayout(MatrixCoord(rowActualCurLoop, embed));

                bool vMte2PreArmed = false;
                if (rowLoopIdx == 0) {
#if T026_HOIST_VEC && SOL_V3_VEC
                    if constexpr (std::is_same_v<ElementInput, int32_t>) {
                        // Signal V_MTE2(7) before waiting on pvReady so PIPE_V drains during the cross-core wait.
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                        vMte2PreArmed = true;
                    }
#endif
#if (defined(FA4_BF16_VEC_V2) && FA4_BF16_VEC_V2) || (defined(FA4_BF16_S_BF16) && FA4_BF16_S_BF16)
                    if constexpr (LSE_MODE_ == LseModeT::NONE && std::is_same_v<ElementInput, float> &&
                                  std::is_same_v<ElementOutput, bfloat16_t>) {
                        if (!isFirstStackTile && !splitParams.isSplitkv &&
                            inRowActualThisSubBlock <= FLOAT_VECTOR_SIZE) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID7);
                            vMte2PreArmed = true;
                        }
                    }
#endif
#if T019_XRAY_STAGE != 3
                    if (!skipReadyWait) {
                        Arch::CrossCoreWaitFlag(pvReady);
                    }
#else
                    (void)pvReady;
                    (void)skipReadyWait;
#endif
                }
                SubCoreCompute(gOutputCurLoop, gInputCurLoop, gUpdateCurLoop, gLseThisSubBlock, layoutOutputCurLoop,
                               layoutInputCurLoop, layoutUpdateCurLoop, layoutOutLseThisSubBlock, qNThisSubBlock,
                               qSThisSubBlock, inRowActualThisSubBlock, isFirstStackTile, isLastStackTile,
                               curStackTileMod, taskStateSlot, needRowLoop, (rowLoopIdx == rowLoop - 1U), rowOffsetLoop,
                               blockParams, rowOffsetCurLoop, invalidSuffixStartRow, invalidPrefixEndRow, qSeqlen,
                               qSBlockIdx, rowNum, inRowOffsetThisSubBlock, curQNBlockTile, oHeadStride,
                               vMte2PreArmed);
            }
        }
        allDmOne_ = false;
    }

  private:
    AscendC::LocalTensor<int32_t> loI32UbTensor;
    AscendC::LocalTensor<int32_t> rowSumRawUbTensor;
    AscendC::LocalTensor<float> loUbTensor;
    AscendC::LocalTensor<float> dmUbTensor;
    AscendC::LocalTensor<float> bf16AlphaUbTensor;
    AscendC::LocalTensor<float> alphaUbTensor;
    AscendC::LocalTensor<float> vScaleUbTensor;
    AscendC::LocalTensor<float> vMeanUbTensor;
    AscendC::LocalTensor<float> hmUbTensor;
    AscendC::LocalTensor<float> glUbTensor;
    AscendC::LocalTensor<float> tvUbTensor;
    AscendC::LocalTensor<ElementOutput> goUbTensor16;
    AscendC::LocalTensor<float> goUbTensor32;
#if defined(V30_DUAL_Q) && V30_DUAL_Q
    AscendC::LocalTensor<ElementOutput> goUbTensor16Bank_[2];
    AscendC::LocalTensor<float> goUbTensor32Bank_[2];
#if defined(R112_QUAD_Q) && R112_QUAD_Q
    AscendC::LocalTensor<float> glUbTensorBank_[2];
#endif
#endif
    AscendC::LocalTensor<float> gmUbTensor;
    AscendC::LocalTensor<float> lseStagingUbTensor;
    bool hasSink_ = false;
    bool applySink_ = false;
    bool hasVMean_ = false;
    bool allDmOne_ = false;
#if SOL_V3_VEC
    uint32_t cachedVHead_ = ~0U;
#endif
    uint32_t qNStartIdx_ = 0;
    uint32_t qNBlockSize_ = 1;
    AscendC::GlobalTensor<bfloat16_t> gSink_;
    AscendC::GlobalTensor<float> gVScale_;
    AscendC::GlobalTensor<float> gVMean_;
    AscendC::GlobalTensor<ElementInput> gRowSum_;
};

} // namespace Catlass::Epilogue::Block

#endif
