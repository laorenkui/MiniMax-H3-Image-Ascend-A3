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

#ifndef CATLASS_GEMM_BLOCK_MMAD_QK_HPP_T
#define CATLASS_GEMM_BLOCK_MMAD_QK_HPP_T

#include "catlass/catlass.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "fa_block.h"
#include "copy_l1_to_l0.hpp"

#ifndef T026_QK_TILED_STRIDE
#define T026_QK_TILED_STRIDE 0
#endif
#ifndef T026_QK_CFG_NZ
#define T026_QK_CFG_NZ 0
#endif
#ifndef T026_QK_K256_N128_PP
#define T026_QK_K256_N128_PP 0
#endif

namespace Catlass::Gemm::Block {

template <bool PAGED_CACHE_FLAG_, bool ENABLE_UNIT_FLAG_, bool ND2NZ_SPLIT_HEADS_, class L1TileShape_,
          class L0TileShape_, class AType_, class BType_, class CType_, class BiasType_, class TileCopy_,
          class TileMmad_>
struct BlockMmad<MmadAtlasA2FAIQKT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, ND2NZ_SPLIT_HEADS_>, L1TileShape_,
                 L0TileShape_, AType_, BType_, CType_, BiasType_, TileCopy_, TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FAIQKT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_, ND2NZ_SPLIT_HEADS_>;
    using ArchTag = typename DispatchPolicy::ArchTag;
    using L1TileShape = L1TileShape_;
    using L0TileShape = L0TileShape_;
    using ElementA = typename AType_::Element;
    using LayoutA = typename AType_::Layout;
    using ElementB = typename BType_::Element;
    using LayoutB = typename BType_::Layout;
    using ElementC = typename CType_::Element;
    using LayoutC = typename CType_::Layout;
    using TileMmad = TileMmad_;
    using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
    using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
    using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
    using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;
    using ElementAccumulator =
        typename Gemm::helper::ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
    using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
    using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
    using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
    using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
    using LayoutCInL0 = layout::zN;

    using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
    using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

    static constexpr uint32_t STAGES = DispatchPolicy::STAGES;
    static constexpr uint32_t L1A_SIZE = L1TileShape::M * L1TileShape::K * sizeof(ElementA);
    static constexpr uint32_t L1B_SIZE = L1TileShape::N * L1TileShape::K * sizeof(ElementB);
    static constexpr uint32_t L0A_SIZE = ArchTag::L0A_SIZE;
    static constexpr uint32_t L0B_SIZE = ArchTag::L0B_SIZE;
    static constexpr uint32_t L0C_SIZE = ArchTag::L0C_SIZE;
    static constexpr uint32_t L0A_PINGPONG_BUF_SIZE = L0A_SIZE / STAGES;
    static constexpr uint32_t L0B_PINGPONG_BUF_SIZE = L0B_SIZE / STAGES;
    static constexpr uint32_t L0C_PINGPONG_BUF_SIZE = L0C_SIZE / STAGES;
    static constexpr uint32_t BLOCK_SIZE = 16;
    static constexpr uint32_t EMBED_SPLIT_SIZE = 128;
    static constexpr uint32_t UNIT_BLOCK_STACK_NUM = 4;
    static constexpr uint32_t KV_BASE_BLOCK = 512;
    static constexpr uint32_t KV_SPLIT_SIZE = 128;
    static constexpr uint32_t COORD_DIM0 = 0;
    static constexpr uint32_t COORD_DIM1 = 1;
    static constexpr uint32_t COORD_DIM2 = 2;
    static constexpr uint32_t ND2NZ_SRC_D_LIMIT = 65535U;
    static constexpr bool SPLIT_Q_HEADS = DispatchPolicy::ND2NZ_SPLIT_HEADS;

    static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only support RowMajor yet!");

    __aicore__ inline BlockMmad() {}

    __aicore__ inline ~BlockMmad() {}

    __aicore__ inline void SetPingPongState(BlockPingPongState* state)
    {
        pingPongState = state;
    }

    __aicore__ inline void SetPageStride(uint64_t stride)
    {
        pageStride = stride;
    }

    __aicore__ inline void SetKScale(AscendC::GlobalTensor<float> gKScaleIn, float qBlkScaleIn = 1.0f)
    {
        gKScaleHead = gKScaleIn;
#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC
        useStaticKScale_ = false;
#endif
        qBlkScale = qBlkScaleIn;
    }

#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC
    __aicore__ inline void CacheStaticKScale(AscendC::GlobalTensor<float> headScale, uint32_t usedBlocks)
    {
        // The static dispatch bounds usedBlocks by 256 and uses the allocated
        // pitch for the head base. Only the live blocks are read.
        for (uint32_t i = 0U; i < usedBlocks; ++i) {
            staticKScale_[i] = headScale.GetValue(i);
        }
        useStaticKScale_ = true;
    }

    __aicore__ inline void SetStaticQBlkScale(float qScale)
    {
        qBlkScale = qScale;
    }
#endif

    __aicore__ inline float GetKScale(uint32_t idx)
    {
#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC
        if (useStaticKScale_) {
            return staticKScale_[idx];
        }
#endif
        return gKScaleHead.GetValue(idx);
    }

    __aicore__ inline void SetL1VPrefetchBuf(AscendC::LocalTensor<ElementB> l1V0)
    {
        l1VPrefetchTensor = l1V0;
    }

    __aicore__ inline void ArmVPrefetch(AscendC::GlobalTensor<ElementB> gVIn, uint32_t vRowsIn, uint32_t vStrideIn)
    {
        hasVPrefetch = true;
        gVPrefetch = gVIn;
        vPrefetchRows = vRowsIn;
        vPrefetchStride = vStrideIn;
    }

    __aicore__ inline void ClearVPrefetch()
    {
        hasVPrefetch = false;
    }

    // MLA absorbed decode: QK head dim is [latent | rope]. gA/gB and the
    // K source hold the latent, rope is separate; one 576-wide QK spans both.
    __aicore__ inline void SetMlaLatentQ(uint32_t headStride, uint32_t tokenStride)
    {
        mlaLatentQHeadStride = headStride;
        mlaLatentQStride = tokenStride;
    }

    __aicore__ inline void SetMlaRopeQ(AscendC::GlobalTensor<ElementA> g, uint32_t headStride, uint32_t tokenStride)
    {
        mlaRopeQ = g;
        mlaRopeQHeadStride = headStride;
        mlaRopeQStride = tokenStride;
    }

    __aicore__ inline void SetMlaRopeK(AscendC::GlobalTensor<ElementB> g, uint32_t tokenStride, uint64_t pageStrideIn)
    {
        mlaAbsorbed = true;
        mlaRopeK = g;
        mlaRopeKStride = tokenStride;
        mlaRopeKPageStride = pageStrideIn;
    }

    __aicore__ inline void SetMlaLatentDim(uint32_t dim)
    {
        mlaLatentDim = dim;
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, uint32_t nDyn, uint32_t kDyn, uint32_t KVStackLen = 512,
                                uint32_t l1BufAddrStart = 0, uint32_t qDyn = 0)
    {
        maxKVStackLen = KVStackLen;
        // Q is resident for the whole task; qDyn defaults to the KV tile width
        // so the <=256 layout is unchanged.
        const uint32_t qTileWidth = (qDyn == 0U) ? kDyn : qDyn;
        // Allocate L1 memory space. Keep stage stride aligned to PV's L1 A bank
        // (32 KB for int8_t P in Sage-FULL, 64 KB for half P in Sage-QK) so QK bank 1
        // never overlaps PV bank 0 or PV's V resident buffer!
        constexpr uint32_t kMinStageBytes = (T016_SAGE_INT8 >= 2) ? 32768U : 65536U;
        const uint32_t kStageBytes =
            (nDyn * kDyn * sizeof(ElementB) < kMinStageBytes) ? kMinStageBytes : (nDyn * kDyn * sizeof(ElementB));
        l1ATensor = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart);
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
        if constexpr (std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t>) {
            static_assert(ArchTag::L1_SIZE >= 524288U, "R116_KV_OUTER_PIN requires 512 KiB L1");
            r116L1KPin_ = resource.l1Buf.template GetBufferByByte<ElementB>(0U);
            r116L1QP_[0] = resource.l1Buf.template GetBufferByByte<ElementA>(425984U);  // 416 KiB
            r116L1QP_[1] = resource.l1Buf.template GetBufferByByte<ElementA>(458752U);  // 448 KiB
            r116L1QP_[2] = resource.l1Buf.template GetBufferByByte<ElementA>(491520U);  // 480 KiB
        }
#endif
        for (uint32_t i = 0; i < STAGES; i++) {
#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC && defined(FA4_BF16_UNIFIED_256K_L1) && FA4_BF16_UNIFIED_256K_L1
            if constexpr (std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t>) {
                l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(i == 0U ? 65536U : 262144U);
            } else
#endif
            {
                l1BTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(
                    l1BufAddrStart + L1TileShape::M * qTileWidth * sizeof(ElementA) + kStageBytes * i);
            }
            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
        }
        l1NDynamic = nDyn;
        l1KDynamic = kDyn;
    }

    // Stage one Q head-dim segment into columns [segStart, segStart +
    // segWidth) of the L1 zN block; keeps the parent stride for C0 landing.
    __aicore__ inline void loadQSegmentToL1(AscendC::GlobalTensor<ElementA> gSrc, uint32_t segStart, uint32_t segWidth,
                                            uint32_t srcHeadStride, uint32_t srcTokenStride, uint32_t rowNum,
                                            uint32_t rowNumRound, uint32_t singleGroupHeads,
                                            LayoutAInL1 const& layoutAInL1)
    {
        LayoutAInL1 layoutSeg = layoutAInL1.GetTileLayout(MakeCoord(rowNum, segWidth));
        MatrixCoord dstCoord{0, segStart};
        auto dst = l1ATensor[layoutAInL1.GetOffset(dstCoord)];
        uint32_t tokenNumPerGroup = rowNum / singleGroupHeads;
        if (singleGroupHeads == 1U) {
            LayoutA denseSrc(rowNum, segWidth, srcTokenStride);
            copyGmToL1A(dst, gSrc, layoutSeg, denseSrc);
        } else if constexpr (SPLIT_Q_HEADS) {
            if (srcHeadStride <= ND2NZ_SRC_D_LIMIT && srcTokenStride <= ND2NZ_SRC_D_LIMIT) {
                LayoutA headSrc(singleGroupHeads, segWidth, srcHeadStride);
                copyGmToL1A(dst, gSrc, layoutSeg, headSrc, tokenNumPerGroup, srcTokenStride, tokenNumPerGroup,
                            BLOCK_SIZE, rowNumRound);
            } else {
                // The head pitch (BNSD: maxQSeqlen * embed) exceeds Nd2NzParams::srcDValue (uint16_t)
                LayoutA denseSrc(tokenNumPerGroup, segWidth, srcTokenStride);
                for (uint32_t h = 0; h < singleGroupHeads; ++h) {
                    auto dstH = dst[static_cast<uint32_t>(
                        layoutAInL1.GetOffset(MakeCoord(static_cast<uint32_t>(h * tokenNumPerGroup), 0U)))];
                    copyGmToL1A(dstH, gSrc[static_cast<uint64_t>(h) * srcHeadStride], layoutSeg, denseSrc);
                }
            }
        } else {
            LayoutA headSrc(singleGroupHeads, segWidth, srcHeadStride);
            copyGmToL1A(dst, gSrc, layoutSeg, headSrc, tokenNumPerGroup, srcTokenStride, tokenNumPerGroup, BLOCK_SIZE,
                        rowNumRound);
        }
    }

    // layoutA carries the per-head plane pitch in its row stride (stride(0)):
    // embed for BSND / TND, maxQSeqlen * embed for BNSD. That value is the
    // Nd2Nz source row distance (srcDValue). srcNdStride is the distance
    // between successive token groups (= the Q token stride): qHeads * embed
    // for BSND / TND, embed for BNSD.
    __aicore__ inline void loadQGM(AscendC::GlobalTensor<ElementA> gA, LayoutA layoutA, uint32_t rowNum,
                                   uint32_t& singleGroupHeads, uint32_t srcNdStride, uint32_t qL1Offset = 0,
                                   bool firstSegment = true, bool lastSegment = true)
    {
        uint32_t embed = layoutA.shape(1);
        uint32_t rowNumRound = RoundUp(rowNum, L1AAlignHelper::M_ALIGNED);
        uint32_t tokenNumPerGroup = rowNum / singleGroupHeads;
        auto layoutSingleANd = layoutA.GetTileLayout(MakeCoord(singleGroupHeads, embed));
        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);
        if (firstSegment) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
        }
        auto l1Q = l1ATensor[qL1Offset];
        if (mlaAbsorbed) {
            // Absorbed decode: gA is the latent (nope) query, mlaRopeQ the
            // rope query; both fill one 576-wide block, latent first.
            loadQSegmentToL1(gA, 0U, mlaLatentDim, mlaLatentQHeadStride, mlaLatentQStride, rowNum, rowNumRound,
                             singleGroupHeads, layoutAInL1);
            loadQSegmentToL1(mlaRopeQ, mlaLatentDim, embed - mlaLatentDim, mlaRopeQHeadStride, mlaRopeQStride, rowNum,
                             rowNumRound, singleGroupHeads, layoutAInL1);
        } else if (singleGroupHeads == 1U) {
            // One head per task (MHA / GQA head-slice): the Q tile is a single dense
            // ND block, so one ND2NZ covers all rows. The multi-group form below
            // emits one ND2NZ per token group, which is far less MTE2 efficient.
            LayoutA denseSrc(rowNum, embed, srcNdStride);
            copyGmToL1A(l1Q, gA, layoutAInL1, denseSrc);
        } else if constexpr (SPLIT_Q_HEADS) {
            if (static_cast<uint64_t>(layoutA.stride(0)) <= ND2NZ_SRC_D_LIMIT && srcNdStride <= ND2NZ_SRC_D_LIMIT) {
                copyGmToL1A(l1Q, gA, layoutAInL1, layoutSingleANd, tokenNumPerGroup, srcNdStride, tokenNumPerGroup,
                            BLOCK_SIZE, rowNumRound);
            } else {
                // Same per-head copy as loadQSegmentToL1, over the whole embed width.
                LayoutA denseSrc(tokenNumPerGroup, embed, srcNdStride);
                uint32_t srcHeadStride = static_cast<uint32_t>(layoutA.stride(0));
                for (uint32_t h = 0; h < singleGroupHeads; ++h) {
                    auto dstH = l1Q[static_cast<uint32_t>(
                        layoutAInL1.GetOffset(MakeCoord(static_cast<uint32_t>(h * tokenNumPerGroup), 0U)))];
                    copyGmToL1A(dstH, gA[static_cast<uint64_t>(h) * srcHeadStride], layoutAInL1, denseSrc);
                }
            }
        } else {
            copyGmToL1A(l1Q, gA, layoutAInL1, layoutSingleANd, tokenNumPerGroup, srcNdStride, tokenNumPerGroup,
                        BLOCK_SIZE, rowNumRound);
        }
        if (lastSegment) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
        }
    }

    __aicore__ inline void setBlockParam(uint32_t stackSeqTile, uint32_t& blockStart, uint32_t& blockEnd,
                                         uint32_t& curBlockTotalNum, uint32_t blockSize)
    {
        if (stackSeqTile >= blockStart && blockSize != 0) {
            blockEnd =
                ((stackSeqTile - blockStart) % blockSize == 0) ? blockSize : (stackSeqTile - blockStart) % blockSize;
            curBlockTotalNum = (((stackSeqTile - blockStart) + blockSize - 1) / blockSize) + 1;
        } else {
            curBlockTotalNum = 1;
            blockStart = stackSeqTile;
            blockEnd = stackSeqTile + blockStartOffset;
        }
    }

    __aicore__ inline void getBlockShape(GemmCoord& actualShape, uint32_t nL1Idx, uint32_t nL1Loop,
                                         uint32_t stackSeqTile)
    {
        uint32_t nSplitSize = l1NDynamic;
        if (nL1Idx == nL1Loop - 1U) {
            nSplitSize = stackSeqTile - nL1Idx * l1NDynamic;
        }
        actualShape[COORD_DIM1] = nSplitSize;
    }

    __aicore__ inline void getBlockShape(GemmCoord& actualShape, uint32_t& blockStartOffset, uint32_t& l1NResDynamic,
                                         uint32_t& kvL1Len, uint32_t& nowLen, uint32_t& blockSize)
    {
        nowLen = (blockSize - blockStartOffset < l1NResDynamic - kvL1Len) ? blockSize - blockStartOffset
                                                                          : l1NResDynamic - kvL1Len;
        actualShape[COORD_DIM1] = nowLen;
    }

    __aicore__ inline void getKVOffset(uint64_t& kOffset, uint32_t nIdx, uint32_t nowNIdx, uint32_t strideKV)
    {
        kOffset = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV +
                  static_cast<uint64_t>(nowNIdx) * l1NDynamic * strideKV;
    }

    __aicore__ inline void getKVOffset(AscendC::GlobalTensor<int32_t>& gBlockTable, uint64_t& kOffset, uint32_t nowNIdx,
                                       uint32_t startOffset, uint32_t strideKV, uint32_t blockSize)
    {
        uint32_t blockTableId = gBlockTable.GetValue(nowNIdx);
        kOffset = static_cast<uint64_t>(blockTableId) * pageStride + static_cast<uint64_t>(startOffset) * strideKV;
    }

    __aicore__ inline void resetBlockStart(uint32_t kvStart, uint32_t pagedBlockSize)
    {
        blockStartOffset = kvStart * maxKVStackLen % pagedBlockSize;
    }

    __aicore__ inline void updateBlockOffset(uint32_t nowLen, uint32_t& curBlockIdx, uint32_t blockSize)
    {
        if (blockStartOffset + nowLen == blockSize) {
            blockStartOffset = 0;
            curBlockIdx++;
        } else {
            blockStartOffset += nowLen;
        }
    }

#if (defined(FA4_BF16_STATIC) && FA4_BF16_STATIC) || (defined(FA4_BF16_QK_AHEAD) && FA4_BF16_QK_AHEAD)
    __aicore__ inline void ArmVPrefetchBF16(AscendC::GlobalTensor<ElementB> gVIn, uint32_t vColsIn)
    {
        hasVPrefetch = true;
        gVPrefetch = gVIn;
        vPrefetchRows = vColsIn;
        vPrefetchStride = 128U;
    }

    __aicore__ inline void IssueVPrefetchChunkBF16(uint32_t chunk)
    {
        using E = AscendC::HardEvent;
        if constexpr (std::is_same_v<ElementA, ElementB>) {
            const uint32_t live = AscendC::Std::min(512U, vPrefetchRows - chunk * 512U);
            const uint32_t ev = EVENT_ID4 + chunk;
            AscendC::WaitFlag<E::MTE1_MTE2>(ev);
            copyGmToL1A(l1VPrefetchTensor[chunk * 512U * 128U],
                        gVPrefetch[static_cast<uint64_t>(chunk) * 512U * 128U],
                        LayoutAInL1::template MakeLayout<ElementB>(live, 128U),
                        LayoutA(live, 128U, 128U));
            AscendC::SetFlag<E::MTE2_MTE1>(ev);
        }
    }

    __aicore__ inline void BeginQBF16(AscendC::GlobalTensor<ElementA> q, uint32_t m)
    {
        using E = AscendC::HardEvent;
        uint32_t one = 1U;
        loadQGM(q, LayoutA(m, 128U, 128U), m, one, 128U);
#if !(defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP)
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(m, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(m, 128U));
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID3);
#endif
    }

    __aicore__ inline void EndQBF16()
    {
#if defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
#else
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
#endif
    }

    __aicore__ inline void ReloadQFromL1BF16(uint32_t m)
    {
#if !(defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP)
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(m, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(m, 128U));
#else
        (void)m;
#endif
    }

    __aicore__ inline void IssueKBF16(AscendC::GlobalTensor<ElementB> k, uint32_t i, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t slot = i & 1U;
        const uint32_t live = AscendC::Std::min(128U, n - i * 128U);
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
        copyGmToL1B(l1BTensor[slot], k[static_cast<uint64_t>(i) * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, live),
                    LayoutB(128U, live));
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    __aicore__ inline void StageKToL0BBF16(uint32_t i, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t b = i & 1U;
        const uint32_t live = AscendC::Std::min(128U, n - i * 128U);
        AscendC::WaitFlag<E::M_MTE1>(2U + b);
        AscendC::WaitFlag<E::MTE2_MTE1>(b);
        copyL1ToL0B(l0BTensor[b], l1BTensor[b],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, live),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, live));
        AscendC::SetFlag<E::MTE1_MTE2>(b);
        AscendC::SetFlag<E::MTE1_M>(b);
    }

    __aicore__ inline void IssueK256BF16(AscendC::GlobalTensor<ElementB> k, uint32_t panel, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t slot = panel & 1U;
        const uint32_t k0 = panel * 256U;
        const uint32_t kW = AscendC::Std::min(256U, n - k0);
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
        copyGmToL1B(l1BTensor[slot], k[static_cast<uint64_t>(k0) * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, kW),
                    LayoutB(128U, kW));
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    __aicore__ inline void StageK256ToL0BBF16(uint32_t i, uint32_t nt, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t panel = i >> 1U;
        const uint32_t pSlot = panel & 1U;
        const uint32_t half = i & 1U;
        const uint32_t kW = AscendC::Std::min(256U, n - panel * 256U);
        const uint32_t live = AscendC::Std::min(128U, n - i * 128U);
        const auto kL1 = LayoutBInL1::template MakeLayout<ElementB>(128U, kW);
        const uint32_t srcOff = (half == 0U) ? 0U : static_cast<uint32_t>(kL1.GetOffset(MakeCoord(0U, 128U)));
        AscendC::WaitFlag<E::M_MTE1>(2U + half);
        if (half == 0U) {
            AscendC::WaitFlag<E::MTE2_MTE1>(pSlot);
        }
        copyL1ToL0B(l0BTensor[half], l1BTensor[pSlot][srcOff],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, live), kL1);
        if (half == 1U || i + 1U == nt) {
            AscendC::SetFlag<E::MTE1_MTE2>(pSlot);
        }
        AscendC::SetFlag<E::MTE1_M>(half);
    }

    __aicore__ inline void RunQKOverlappedBF16(AscendC::GlobalTensor<ElementB> k, AscendC::GlobalTensor<ElementC> s,
                                              uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        constexpr bool useK256 = (FA4_BF16_UNIFIED_256K_L1 != 0) && (V30_K256 != 0);
        const uint32_t nt = CeilDiv(n, 128U);
        const uint32_t nPanels = useK256 ? CeilDiv(n, 256U) : 0U;
        const uint32_t mAlign = RoundUp(m, 16U);
#if defined(FA4_BF16_VPREF) && FA4_BF16_VPREF && T019_XRAY_STAGE != 1
        const bool doVPref = hasVPrefetch;
        hasVPrefetch = false;
        const uint32_t v0Iter = (nt >= 4U) ? (nt - 3U) : 0U;
        const uint32_t v1Iter = (nt >= 3U) ? (nt - 2U) : (nt - 1U);
#endif
        if constexpr (useK256) {
            IssueK256BF16(k, 0U, n);
            if (nPanels > 1U) {
                IssueK256BF16(k, 1U, n);
            }
        } else {
            IssueKBF16(k, 0U, n);
            if (nt > 1U) {
                IssueKBF16(k, 1U, n);
            }
        }
#if defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(m, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(m, 128U));
#endif
        if constexpr (useK256) {
            StageK256ToL0BBF16(0U, nt, n);
        } else {
            StageKToL0BBF16(0U, n);
            if (nt > 2U) {
                IssueKBF16(k, 2U, n);
            }
        }
        for (uint32_t i = 0U; i < nt; ++i) {
            const uint32_t b = i & 1U;
            const uint32_t c = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - c;
            const uint32_t live = AscendC::Std::min(128U, n - i * 128U);

            if (i + 1U < nt) {
                if constexpr (useK256) {
                    StageK256ToL0BBF16(i + 1U, nt, n);
                    if (((i + 1U) & 1U) == 1U) {
                        const uint32_t nextPanel = ((i + 1U) >> 1U) + 2U;
                        if (nextPanel < nPanels) {
                            IssueK256BF16(k, nextPanel, n);
                        }
                    }
                } else {
                    StageKToL0BBF16(i + 1U, n);
                    if (i + 3U < nt) {
                        IssueKBF16(k, i + 3U, n);
                    }
                }
            }
#if defined(FA4_BF16_VPREF) && FA4_BF16_VPREF && T019_XRAY_STAGE != 1
            if (doVPref) {
                if (i == v0Iter) {
                    IssueVPrefetchChunkBF16(0U);
                }
                if (vPrefetchRows > 512U && i == v1Iter) {
                    IssueVPrefetchChunkBF16(1U);
                }
            }
#endif

            AscendC::WaitFlag<E::FIX_M>(c);
            AscendC::WaitFlag<E::MTE1_M>(b);
#if defined(FA4_BF16_UF) && FA4_BF16_UF
            tileMmad(l0CTensor[c], l0ATensor[0], l0BTensor[b], mAlign, live, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
#if defined(V30_SP_PANEL) && V30_SP_PANEL == 256
            if (m == 128U && n == 1024U) {
                copyL0CToGm(s[(i >> 1U) * 32768U + (i & 1U) * 128U], l0CTensor[c], LayoutC(128U, 128U, 256U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            } else {
                copyL0CToGm(s[i * 128U], l0CTensor[c], LayoutC(m, live, MAX_KV_STACK_LEN),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, live)), 0b11);
            }
#elif defined(V30_SP_PANEL) && V30_SP_PANEL == 128
            if (m == 128U && n == 1024U) {
                copyL0CToGm(s[i * 16384U], l0CTensor[c], LayoutC(128U, 128U, 128U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            } else {
                copyL0CToGm(s[i * 128U], l0CTensor[c], LayoutC(m, live, MAX_KV_STACK_LEN),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, live)), 0b11);
            }
#else
            copyL0CToGm(s[i * 128U], l0CTensor[c], LayoutC(m, live, MAX_KV_STACK_LEN),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, live)), 0b11);
#endif
#else
            tileMmad(l0CTensor[c], l0ATensor[0], l0BTensor[b], mAlign, live, 128U, true);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            AscendC::SetFlag<E::M_FIX>(c);
            AscendC::WaitFlag<E::M_FIX>(c);
            copyL0CToGm(s[i * 128U], l0CTensor[c], LayoutC(m, live, MAX_KV_STACK_LEN),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, live)));
#endif
            AscendC::SetFlag<E::FIX_M>(c);
        }
#if defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
#endif
    }

#if defined(V30_DUAL_Q) && V30_DUAL_Q
    __aicore__ inline void BeginQPairBF16(AscendC::GlobalTensor<ElementA> q0, uint32_t m0,
                                          AscendC::GlobalTensor<ElementA> q1, uint32_t m1, bool hasQ1)
    {
        uint32_t one = 1U;
        loadQGM(q0, LayoutA(m0, 128U, 128U), m0, one, 128U, 0U, true, !hasQ1);
        if (hasQ1) {
            loadQGM(q1, LayoutA(m1, 128U, 128U), m1, one, 128U, 16384U, false, true);
        }
    }


    template <uint32_t B_ITER, bool A_PREF, class Owner, class Job>
    __aicore__ inline void RunQKPairAuxPrefetchBF16(AscendC::GlobalTensor<ElementB> k,
                                                    AscendC::GlobalTensor<ElementC> s0,
                                                    AscendC::GlobalTensor<ElementC> s1,
                                                    Owner& owner, Job& job, uint32_t primed = 0U)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        static_assert(FA4_BF16_PV_L0APP != 0 && FA4_BF16_UNIFIED_256K_L1 != 0 && V30_K256 != 0 &&
                      FA4_BF16_UF != 0 && V30_SP_PANEL == 128,
                      "RunQKPairAuxPrefetchBF16 requires DualQ+K256+UF+SP128");
        constexpr uint32_t n = 1024U;
        constexpr uint32_t nt = 8U;
        constexpr uint32_t nPanels = 4U;
#if defined(R102_QK_M256) && R102_QK_M256 >= 2
        // R102 QK M256x128x128: contiguous zZ(256,128) in L0A[0..64K), double-buffered K in L0B,
        // full 128 KiB L0C -> single 256x128 BF16 Fixpipe into interleaved [panel][q0|q1][128][128]!
        (void)s1;
        if (primed == 0U) {
            IssueK256BF16(k, 0U, n);
        }
        if (primed < 2U) {
            IssueK256BF16(k, 1U, n);
        }
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[16384U],
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        StageK256ToL0BBF16(0U, nt, n);

        // Drain both L0C halves before owning full 128 KiB L0C.
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);

        for (uint32_t i = 0U; i < nt; ++i) {
            const uint32_t b = i & 1U;
            if (i + 1U < nt) {
                StageK256ToL0BBF16(i + 1U, nt, n);
                if (((i + 1U) & 1U) == 1U) {
                    const uint32_t nextPanel = ((i + 1U) >> 1U) + 2U;
                    if (nextPanel < nPanels) {
                        IssueK256BF16(k, nextPanel, n);
                    }
                }
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
#if R102_QK_M256 == 2
            if (i > 0U) {
                AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
            }
#endif
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[b], 256U, 128U, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            copyL0CToGm(s0[i * 32768U], l0CTensor[0], LayoutC(256U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(256U, 128U)), 0b11);
#if R102_QK_M256 == 2
            AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
            if (i + 1U == nt) {
                AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
            }
#else
            if (i + 1U == nt) {
                AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
            }
#endif
#if R94_WARM_V
            if (i == 4U && job.kind == 1U) {
                owner.R94IssueV0(job);
            }
#endif
            if (i == B_ITER && job.kind == 2U) {
                owner.V40IssueAuxB(job);
            }
            if constexpr (A_PREF) {
                if (i == 6U && job.kind == 2U) {
                    owner.V40IssueAuxA(job);
                }
            }
        }
#else
#if defined(R63_Q0_FIRST) && R63_Q0_FIRST
        const bool q0First = primed != 0U;
#else
        constexpr bool q0First = false;
#endif

        if (primed == 0U) {
            IssueK256BF16(k, 0U, n);
        }
        if (primed < 2U) {
            IssueK256BF16(k, 1U, n);
        }
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        if (!q0First) {
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            copyL1ToL0A(l0ATensor[1], l1ATensor[16384U],
                        LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        }
        StageK256ToL0BBF16(0U, nt, n);

        for (uint32_t i = 0U; i < nt; ++i) {
            const uint32_t b = i & 1U;
            if (i + 1U < nt && !(q0First && i == 0U)) {
                StageK256ToL0BBF16(i + 1U, nt, n);
                if (((i + 1U) & 1U) == 1U) {
                    const uint32_t nextPanel = ((i + 1U) >> 1U) + 2U;
                    if (nextPanel < nPanels) {
                        IssueK256BF16(k, nextPanel, n);
                    }
                }
            }
            AscendC::WaitFlag<E::MTE1_M>(b);

            const uint32_t c0 = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - c0;
            AscendC::WaitFlag<E::FIX_M>(c0);
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[b], 128U, 128U, 128U, true, 0b11);
            if (q0First && i == 0U) {
                AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
                copyL1ToL0A(l0ATensor[1], l1ATensor[16384U],
                            LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                            LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
                AscendC::SetFlag<E::MTE1_M>(EVENT_ID2);
                StageK256ToL0BBF16(1U, nt, n);
                IssueK256BF16(k, 2U, n);
            }
#if defined(R102_QK_M256) && R102_QK_M256 == 1
            copyL0CToGm(s0[i * 32768U], l0CTensor[c0], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
#else
            copyL0CToGm(s0[i * 16384U], l0CTensor[c0], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
#endif
            AscendC::SetFlag<E::FIX_M>(c0);

            const uint32_t c1 = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - c1;
            AscendC::WaitFlag<E::FIX_M>(c1);
            if (q0First && i == 0U) {
                AscendC::WaitFlag<E::MTE1_M>(EVENT_ID2);
            }
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[b], 128U, 128U, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
#if defined(R102_QK_M256) && R102_QK_M256 == 1
            copyL0CToGm(s1[i * 32768U], l0CTensor[c1], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
#else
            copyL0CToGm(s1[i * 16384U], l0CTensor[c1], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
#endif
            AscendC::SetFlag<E::FIX_M>(c1);

#if R94_WARM_V
            if (i == 4U && job.kind == 1U) {
                owner.R94IssueV0(job);
            }
#endif
            if (i == B_ITER && job.kind == 2U) {
                owner.V40IssueAuxB(job);
            }
            if constexpr (A_PREF) {
                if (i == 6U && job.kind == 2U) {
                    owner.V40IssueAuxA(job);
                }
            }
        }
#endif
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
    }

    __aicore__ inline void RunQKPairOverlappedBF16(AscendC::GlobalTensor<ElementB> k,
                                                   AscendC::GlobalTensor<ElementC> s0,
                                                   AscendC::GlobalTensor<ElementC> s1,
                                                   uint32_t m0, uint32_t m1, uint32_t n, bool hasQ1)
    {
        if (!hasQ1) {
            RunQKOverlappedBF16(k, s0, m0, n);
            return;
        }
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        static_assert(FA4_BF16_PV_L0APP != 0 && FA4_BF16_UNIFIED_256K_L1 != 0 && V30_K256 != 0 && FA4_BF16_UF != 0,
                      "V30_DUAL_Q requires PV_L0APP, UNIFIED_256K_L1, V30_K256, FA4_BF16_UF");
        const uint32_t nt = CeilDiv(n, 128U);
        const uint32_t nPanels = CeilDiv(n, 256U);
        const uint32_t m0Align = RoundUp(m0, 16U);
        const uint32_t m1Align = RoundUp(m1, 16U);

        IssueK256BF16(k, 0U, n);
        if (nPanels > 1U) {
            IssueK256BF16(k, 1U, n);
        }
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(m0, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(m0, 128U));
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[16384U],
                    LayoutAInL0::template MakeLayout<ElementA>(m1, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(m1, 128U));
        StageK256ToL0BBF16(0U, nt, n);

        for (uint32_t i = 0U; i < nt; ++i) {
            const uint32_t b = i & 1U;
            const uint32_t live = AscendC::Std::min(128U, n - i * 128U);
            if (i + 1U < nt) {
                StageK256ToL0BBF16(i + 1U, nt, n);
                if (((i + 1U) & 1U) == 1U) {
                    const uint32_t nextPanel = ((i + 1U) >> 1U) + 2U;
                    if (nextPanel < nPanels) {
                        IssueK256BF16(k, nextPanel, n);
                    }
                }
            }
            AscendC::WaitFlag<E::MTE1_M>(b);

            const uint32_t c0 = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - c0;
            AscendC::WaitFlag<E::FIX_M>(c0);
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[b], m0Align, live, 128U, true, 0b11);
#if defined(V30_SP_PANEL) && V30_SP_PANEL == 256
            if (m0 == 128U && n == 1024U) {
                copyL0CToGm(s0[(i >> 1U) * 32768U + (i & 1U) * 128U], l0CTensor[c0], LayoutC(128U, 128U, 256U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            } else {
                copyL0CToGm(s0[i * 128U], l0CTensor[c0], LayoutC(m0, live, MAX_KV_STACK_LEN),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m0, live)), 0b11);
            }
#elif defined(V30_SP_PANEL) && V30_SP_PANEL == 128
            if (m0 == 128U && n == 1024U) {
                copyL0CToGm(s0[i * 16384U], l0CTensor[c0], LayoutC(128U, 128U, 128U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            } else {
                copyL0CToGm(s0[i * 128U], l0CTensor[c0], LayoutC(m0, live, MAX_KV_STACK_LEN),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m0, live)), 0b11);
            }
#else
            copyL0CToGm(s0[i * 128U], l0CTensor[c0], LayoutC(m0, live, MAX_KV_STACK_LEN),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(m0, live)), 0b11);
#endif
            AscendC::SetFlag<E::FIX_M>(c0);

            const uint32_t c1 = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - c1;
            AscendC::WaitFlag<E::FIX_M>(c1);
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[b], m1Align, live, 128U, true, 0b11);
            // Release L0B[b] ONLY after both Q0 and Q1 have finished reading K-half b!
            AscendC::SetFlag<E::M_MTE1>(2U + b);
#if defined(V30_SP_PANEL) && V30_SP_PANEL == 256
            if (m1 == 128U && n == 1024U) {
                copyL0CToGm(s1[(i >> 1U) * 32768U + (i & 1U) * 128U], l0CTensor[c1], LayoutC(128U, 128U, 256U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            } else {
                copyL0CToGm(s1[i * 128U], l0CTensor[c1], LayoutC(m1, live, MAX_KV_STACK_LEN),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m1, live)), 0b11);
            }
#elif defined(V30_SP_PANEL) && V30_SP_PANEL == 128
            if (m1 == 128U && n == 1024U) {
                copyL0CToGm(s1[i * 16384U], l0CTensor[c1], LayoutC(128U, 128U, 128U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            } else {
                copyL0CToGm(s1[i * 128U], l0CTensor[c1], LayoutC(m1, live, MAX_KV_STACK_LEN),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m1, live)), 0b11);
            }
#else
            copyL0CToGm(s1[i * 128U], l0CTensor[c1], LayoutC(m1, live, MAX_KV_STACK_LEN),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(m1, live)), 0b11);
#endif
            AscendC::SetFlag<E::FIX_M>(c1);
        }
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
    }

#if defined(R103_TAIL_TURBO) && (R103_TAIL_TURBO >= 2)
    __aicore__ __attribute__((noinline)) void RunQKShortTailPairBF16(
        AscendC::GlobalTensor<ElementB> k, AscendC::GlobalTensor<ElementC> s0, uint32_t cols)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        static_assert(FA4_BF16_PV_L0APP != 0 && FA4_BF16_UNIFIED_256K_L1 != 0 && V30_K256 != 0 && FA4_BF16_UF != 0,
                      "RunQKShortTailPairBF16 requires PV_L0APP, UNIFIED_256K_L1, V30_K256, FA4_BF16_UF");
        const uint32_t pitch = RoundUp(cols, 16U);

        // Single K tile (cols <= 128) GM->L1B[0], overlap Q0/Q1 L1A->L0A[0/1], then L1B[0]->L0B[0].
        IssueK256BF16(k, 0U, cols);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor,
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[16384U],
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        StageK256ToL0BBF16(0U, 1U, cols);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);

        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        pingPongState->l0CPingPongFlag = 1U - c0;
        AscendC::WaitFlag<E::FIX_M>(c0);
        tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[0], 128U, cols, 128U, true, 0b11);
        copyL0CToGm(s0, l0CTensor[c0], LayoutC(128U, cols, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, cols)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c0);

        const uint32_t c1 = pingPongState->l0CPingPongFlag;
        pingPongState->l0CPingPongFlag = 1U - c1;
        AscendC::WaitFlag<E::FIX_M>(c1);
        tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[0], 128U, cols, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID2);
        copyL0CToGm(s0[128U * pitch], l0CTensor[c1], LayoutC(128U, cols, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, cols)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c1);

        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
    }

#if defined(R112_QUAD_Q) && R112_QUAD_Q
    __aicore__ inline void BeginQQuadBF16(
        AscendC::GlobalTensor<ElementA> q0, AscendC::GlobalTensor<ElementA> q1,
        AscendC::GlobalTensor<ElementA> q2, AscendC::GlobalTensor<ElementA> q3)
    {
        static_assert(ArchTag::L1_SIZE >= 524288U, "R112_QUAD_Q requires 512 KiB L1");
        uint32_t one = 1U;
        // Pair A (Q0,Q1) -> [0K, 64K), Pair B (Q2,Q3) -> [448K, 512K) (elements 229376, 245760)!
        loadQGM(q0, LayoutA(128U, 128U, 128U), 128U, one, 128U, 0U, true, false);
        loadQGM(q1, LayoutA(128U, 128U, 128U), 128U, one, 128U, 16384U, false, false);
        loadQGM(q2, LayoutA(128U, 128U, 128U), 128U, one, 128U, 229376U, false, false);
        loadQGM(q3, LayoutA(128U, 128U, 128U), 128U, one, 128U, 245760U, false, true);
    }

    template <bool ConsumeKReady, bool ReleaseK>
    __aicore__ inline void StageK256QuadToL0BBF16(uint32_t i)
    {
        using E = AscendC::HardEvent;
        const uint32_t panel = i >> 1U;
        const uint32_t pSlot = panel & 1U;
        const uint32_t half = i & 1U;
        const auto kL1 = LayoutBInL1::template MakeLayout<ElementB>(128U, 256U);
        const uint32_t srcOff = (half == 0U) ? 0U : static_cast<uint32_t>(kL1.GetOffset(MakeCoord(0U, 128U)));
        AscendC::WaitFlag<E::M_MTE1>(2U + half);
        if constexpr (ConsumeKReady) {
            if (half == 0U) {
                AscendC::WaitFlag<E::MTE2_MTE1>(pSlot);
            }
        }
        copyL1ToL0B(l0BTensor[half], l1BTensor[pSlot][srcOff],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, 128U), kL1);
        if constexpr (ReleaseK) {
            if (half == 1U) {
                AscendC::SetFlag<E::MTE1_MTE2>(pSlot);
            }
        }
        AscendC::SetFlag<E::MTE1_M>(half);
    }

    template <uint32_t B_ITER, bool A_PREF, class Owner, class Job>
    __aicore__ inline void RunQKQuadAuxPrefetchBF16(
        AscendC::GlobalTensor<ElementB> k,
        AscendC::GlobalTensor<ElementC> sB, AscendC::GlobalTensor<ElementC> sA,
        Owner& owner, Job& job, uint32_t primed, Arch::CrossCoreFlag& qkReady)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        static_assert(R102_QK_M256 == 3 && FA4_BF16_UNIFIED_256K_L1 != 0 && V30_K256 != 0 && FA4_BF16_UF != 0,
                      "RunQKQuadAuxPrefetchBF16 requires Q3 + UNIFIED_256K_L1 + K256 + UF");
        constexpr uint32_t n = 1024U;
        const auto qL0 = LayoutAInL0::template MakeLayout<ElementA>(128U, 128U);
        const auto qL1 = LayoutAInL1::template MakeLayout<ElementA>(128U, 128U);

        // Issue K panels 0 & 1 ONCE for BOTH Pair A and Pair B (-50% K GM->L1 traffic!)
        if (primed == 0U) {
            IssueK256BF16(k, 0U, n);
        }
        if (primed < 2U) {
            IssueK256BF16(k, 1U, n);
        }

        // Phase 1: Pair A (Q0|Q1) x K[0..3] (Consume K ready, HOLD K panels 0 & 1 in L1!)
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor, qL0, qL1);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[16384U], qL0, qL1);
        StageK256QuadToL0BBF16<true, false>(0U);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);

        for (uint32_t i = 0U; i < 4U; ++i) {
            const uint32_t b = i & 1U;
            if (i + 1U < 4U) {
                StageK256QuadToL0BBF16<true, false>(i + 1U);
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[b], 256U, 128U, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            copyL0CToGm(sA[i * 32768U], l0CTensor[0], LayoutC(256U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(256U, 128U)), 0b11);
        }
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);

        // Phase 2: Pair B (Q2|Q3 @ [448K,512K)) x K[0..3] (Reuse K[0..1] from L1, release -> Issue K[2..3]!)
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor[229376U], qL0, qL1);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[245760U], qL0, qL1);
        StageK256QuadToL0BBF16<false, true>(0U);

        for (uint32_t i = 0U; i < 4U; ++i) {
            const uint32_t b = i & 1U;
            if (i + 1U < 4U) {
                StageK256QuadToL0BBF16<false, true>(i + 1U);
                if (i == 0U) {
                    IssueK256BF16(k, 2U, n);
                } else if (i == 2U) {
                    IssueK256BF16(k, 3U, n);
                }
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[b], 256U, 128U, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            copyL0CToGm(sB[i * 32768U], l0CTensor[0], LayoutC(256U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(256U, 128U)), 0b11);
        }

        // Phase 3: Pair B (ALREADY in L0A — 0 L0A reload!) x K[4..7] (Consume K[2..3], HOLD in L1!)
        StageK256QuadToL0BBF16<true, false>(4U);
        for (uint32_t i = 4U; i < 8U; ++i) {
            const uint32_t b = i & 1U;
            if (i + 1U < 8U) {
                StageK256QuadToL0BBF16<true, false>(i + 1U);
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[b], 256U, 128U, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            copyL0CToGm(sB[i * 32768U], l0CTensor[0], LayoutC(256U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(256U, 128U)), 0b11);
        }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        // Pair B (sB[0..7]) is 100% ready -> wake AIV OnlineSoftmax(Pair B) IMMEDIATELY during Phase 4!
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
        (void)qkReady;
#endif
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);

        // Phase 4: Pair A (Q0|Q1) x K[4..7] (Reuse K[2..3] from L1, release, issue warmV / Aux B & A!)
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor, qL0, qL1);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[16384U], qL0, qL1);
        StageK256QuadToL0BBF16<false, true>(4U);

        for (uint32_t i = 4U; i < 8U; ++i) {
            const uint32_t b = i & 1U;
            if (i + 1U < 8U) {
                StageK256QuadToL0BBF16<false, true>(i + 1U);
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[b], 256U, 128U, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            copyL0CToGm(sA[i * 32768U], l0CTensor[0], LayoutC(256U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(256U, 128U)), 0b11);
            if (i == 7U) {
                AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
            }
#if R94_WARM_V
            if (i == 5U && job.kind == 1U) {
                owner.R94IssueV0(job);
            }
#endif
            if (i == (B_ITER < 5U ? 5U : B_ITER) && job.kind == 2U) {
                owner.V40IssueAuxB(job);
            }
            if constexpr (A_PREF) {
                if (i == 6U && job.kind == 2U) {
                    owner.V40IssueAuxA(job);
                }
            }
        }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
    }

    __aicore__ __attribute__((noinline)) void RunQKShortTailQuadBF16(
        AscendC::GlobalTensor<ElementB> k,
        AscendC::GlobalTensor<ElementC> sB, AscendC::GlobalTensor<ElementC> sA,
        uint32_t cols, Arch::CrossCoreFlag& qkReady)
    {
        using E = AscendC::HardEvent;
        const uint32_t pitch = RoundUp(cols, 16U);
        const auto qL0 = LayoutAInL0::template MakeLayout<ElementA>(128U, 128U);
        const auto qL1 = LayoutAInL1::template MakeLayout<ElementA>(128U, 128U);

        // Single K tile (cols <= 128) GM->L1B[0]->L0B[0], reused across ALL 4 Q tiles (Q2, Q3, Q0, Q1)!
        IssueK256BF16(k, 0U, cols);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor[229376U], qL0, qL1);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[245760U], qL0, qL1);
        StageK256ToL0BBF16(0U, 1U, cols);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);

        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;

        // Pair B (Q2, Q3)
        AscendC::WaitFlag<E::FIX_M>(c0);
        tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[0], 128U, cols, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        copyL0CToGm(sB, l0CTensor[c0], LayoutC(128U, cols, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, cols)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c0);

        AscendC::WaitFlag<E::FIX_M>(c1);
        tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[0], 128U, cols, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        copyL0CToGm(sB[128U * pitch], l0CTensor[c1], LayoutC(128U, cols, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, cols)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c1);
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
        (void)qkReady;
#endif

        // Pair A (Q0, Q1) sharing the SAME L0B[0]!
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor, qL0, qL1);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[16384U], qL0, qL1);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);

        AscendC::WaitFlag<E::FIX_M>(c0);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
        tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[0], 128U, cols, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        copyL0CToGm(sA, l0CTensor[c0], LayoutC(128U, cols, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, cols)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c0);

        AscendC::WaitFlag<E::FIX_M>(c1);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
        tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[0], 128U, cols, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID2);
        copyL0CToGm(sA[128U * pitch], l0CTensor[c1], LayoutC(128U, cols, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, cols)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c1);
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#endif
    }
#endif
#endif
#endif
#endif

#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE
    __aicore__ inline void LoadIlv2QToL1(AscendC::GlobalTensor<ElementA> gQ, uint32_t rows)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID3);
        copyGmToL1A(r116L1QP_[0], gQ,
                    LayoutAInL1::template MakeLayout<ElementA>(rows, 128U),
                    LayoutA(rows, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID3);
    }

    __aicore__ inline void LoadIlv2QToL0(uint32_t rows, uint32_t mRnd)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID3);
        copyL1ToL0A(l0ATensor[0], r116L1QP_[0],
                    LayoutAInL0::template MakeLayout<ElementA>(mRnd, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(rows, 128U));
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID3);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);
    }

    __aicore__ inline void LoadIlv2KPanelToL0(uint32_t panelIdx, uint32_t w, bool waitKPin, bool releaseKPin)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID3);
        if (waitKPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID4);
        }
        copyL1ToL0B(l0BTensor[0], r116L1KPin_[panelIdx * 16384U],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, w),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, w));
        if (releaseKPin) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
        }
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID3);
    }

    template <class SDstT = ElementC>
    __aicore__ inline void MmadAndStoreIlv4QKBank(
        uint32_t cBank, AscendC::GlobalTensor<SDstT> sDst, uint32_t mAct, uint32_t mRnd,
        uint32_t w, uint32_t pitch, bool waitQ, bool releaseQ)
    {
        using E = AscendC::HardEvent;
        if (waitQ) {
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
        }
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID3);
        AscendC::WaitFlag<E::FIX_M>(cBank);
        tileMmad(l0CTensor[cBank], l0ATensor[0], l0BTensor[0], mRnd, w, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID3);
        if (releaseQ) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        }
        StoreKvOuterS(sDst, l0CTensor[cBank], mAct, w, pitch, 0b11);
        AscendC::SetFlag<E::FIX_M>(cBank);
    }

    template <class SDstT = ElementC>
    __aicore__ inline void MmadAndStoreIlv2QK(
        AscendC::GlobalTensor<SDstT> sDst, uint32_t mAct, uint32_t mRnd, uint32_t w, uint32_t pitch,
        bool waitQ, bool releaseQ)
    {
        using E = AscendC::HardEvent;
        if (waitQ) {
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
        }
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID3);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
#if defined(R117_ILV_UF) && R117_ILV_UF
        tileMmad(l0CTensor[1], l0ATensor[0], l0BTensor[0], mRnd, w, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID3);
        if (releaseQ) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        }
        StoreKvOuterS(sDst, l0CTensor[1], mAct, w, pitch, 0b11);
        AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
#else
        tileMmad(l0CTensor[1], l0ATensor[0], l0BTensor[0], mRnd, w, 128U, true, 0U);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID3);
        if (releaseQ) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        }
        AscendC::SetFlag<E::M_FIX>(EVENT_ID1);
        AscendC::WaitFlag<E::M_FIX>(EVENT_ID1);
        StoreKvOuterS(sDst, l0CTensor[1], mAct, w, pitch, 0U);
        AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
#endif
    }

    __aicore__ inline void LoadKvOuterKPinSeg832BF16(AscendC::GlobalTensor<ElementB> kSlice)
    {
        using E = AscendC::HardEvent;
        // Front segment {0, 6, 1} = 80 KiB (needed by orderA steps 0..2 & Gen steps 0..1) -> EV4
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID4);
        copyGmToL1B(r116L1KPin_[0U * 16384U], kSlice[0ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U));
        copyGmToL1B(r116L1KPin_[6U * 16384U], kSlice[6ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 64U), LayoutB(128U, 64U));
        copyGmToL1B(r116L1KPin_[1U * 16384U], kSlice[1ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID4);
        // Back segment {2, 3, 4, 5} = 128 KiB -> EV6 (overlaps behind 2,560 cy of {0, 6, 1}!)
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID6);
        copyGmToL1B(r116L1KPin_[2U * 16384U], kSlice[2ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U));
        copyGmToL1B(r116L1KPin_[3U * 16384U], kSlice[3ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U));
        copyGmToL1B(r116L1KPin_[4U * 16384U], kSlice[4ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U));
        copyGmToL1B(r116L1KPin_[5U * 16384U], kSlice[5ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID6);
    }

    __aicore__ inline void LoadIlv7KPanelToL0(
        uint32_t panelIdx, uint32_t w, bool waitFront, bool waitBack, bool releaseKPin, bool releaseBack)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID3);
        if (waitFront) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID4);
        }
        if (waitBack) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID6);
        }
        copyL1ToL0B(l0BTensor[0], r116L1KPin_[panelIdx * 16384U],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, w),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, w));
        if (releaseKPin) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
            if (releaseBack) {
                AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID6);
            }
        }
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID3);
    }

    template <class SDstT = ElementC>
    __aicore__ inline void MmadAndStoreIlv7QK(
        AscendC::GlobalTensor<SDstT> sDst, uint32_t mAct, uint32_t mRnd, uint32_t w, uint32_t pitch,
        bool waitQ, bool releaseQ, bool reuseK, bool keepK)
    {
        using E = AscendC::HardEvent;
        if (waitQ) {
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
        }
        if (!reuseK) {
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID3);
        }
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
#if defined(R117_ILV_UF) && R117_ILV_UF
        tileMmad(l0CTensor[1], l0ATensor[0], l0BTensor[0], mRnd, w, 128U, true, 0b11);
        if (!keepK) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID3);
        }
        if (releaseQ) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        }
        StoreKvOuterS(sDst, l0CTensor[1], mAct, w, pitch, 0b11);
        AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
#else
        tileMmad(l0CTensor[1], l0ATensor[0], l0BTensor[0], mRnd, w, 128U, true, 0U);
        if (!keepK) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID3);
        }
        if (releaseQ) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        }
        AscendC::SetFlag<E::M_FIX>(EVENT_ID1);
        AscendC::WaitFlag<E::M_FIX>(EVENT_ID1);
        StoreKvOuterS(sDst, l0CTensor[1], mAct, w, pitch, 0U);
        AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
#endif
    }
#endif

    __aicore__ inline void LoadKvOuterKPinBF16(AscendC::GlobalTensor<ElementB> kSlice, uint32_t myCols)
    {
        using E = AscendC::HardEvent;
#if defined(R117_QK256X64) && R117_QK256X64
        const uint32_t nPanels = CeilDiv(myCols, 64U);
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID4);
        for (uint32_t i = 0U; i < nPanels; ++i) {
            const uint32_t w = AscendC::Std::min(64U, myCols - i * 64U);
            copyGmToL1B(r116L1KPin_[i * 8192U], kSlice[static_cast<uint64_t>(i * 64U) * 128U],
                        LayoutBInL1::template MakeLayout<ElementB>(128U, w), LayoutB(128U, w));
        }
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID4);
#else
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID4);
        for (uint32_t p = 0U; p < nPanels; ++p) {
            const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
            copyGmToL1B(r116L1KPin_[p * 16384U], kSlice[static_cast<uint64_t>(p * 128U) * 128U],
                        LayoutBInL1::template MakeLayout<ElementB>(128U, w), LayoutB(128U, w));
        }
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID4);
#endif
    }

#if defined(R117_STABLE_KV_PIN) && R117_STABLE_KV_PIN && defined(R117_S_FP32) && R117_S_FP32
    using CopyL0CToGmF32_ = Gemm::Tile::CopyL0CToGm<ArchTag, ElementAccumulator, Gemm::GemmType<float, layout::RowMajor>>;
    CopyL0CToGmF32_ copyL0CToGmF32_;
#endif

    template <class SDstT>
    __aicore__ inline void StoreKvOuterS(
        AscendC::GlobalTensor<SDstT> dst, AscendC::LocalTensor<ElementAccumulator> const& src,
        uint32_t m, uint32_t n, uint32_t pitch, uint8_t uf)
    {
#if defined(R117_STABLE_KV_PIN) && R117_STABLE_KV_PIN && defined(R117_S_FP32) && R117_S_FP32
        if constexpr (std::is_same_v<SDstT, float>) {
            copyL0CToGmF32_(dst, src, layout::RowMajor(m, n, pitch),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, n)), uf);
        } else {
            copyL0CToGm(dst, src, LayoutC(m, n, pitch),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, n)), uf);
        }
#else
        copyL0CToGm(dst, src, LayoutC(m, n, pitch),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, n)), uf);
#endif
    }

#if defined(R117_QK256X64) && R117_QK256X64
    template <uint32_t I, uint32_t CSTART, class SDstT = ElementC>
    __aicore__ inline void KvOuterQK832Step64(
        AscendC::GlobalTensor<SDstT>& sBase, bool releaseKPin)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t B = I & 1U;
        constexpr uint32_t NB = 1U - B;
        constexpr uint32_t C = CSTART ^ (I & 1U);
        constexpr uint32_t P = I >> 1U;
        constexpr uint32_t HALF = I & 1U;
        constexpr uint32_t PITCH = (I == 12U) ? 64U : 128U;
        constexpr uint32_t DST_OFF = P * 32768U + HALF * 64U;
        if constexpr (I < 12U) {
            AscendC::WaitFlag<E::M_MTE1>(2U + NB);
            copyL1ToL0B(l0BTensor[NB], r116L1KPin_[(I + 1U) * 8192U],
                        LayoutBInL0::template MakeLayout<ElementB>(128U, 64U),
                        LayoutBInL1::template MakeLayout<ElementB>(128U, 64U));
            if constexpr (I == 11U) {
                if (releaseKPin) {
                    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
                }
            }
            AscendC::SetFlag<E::MTE1_M>(NB);
        }
        AscendC::WaitFlag<E::MTE1_M>(B);
        AscendC::WaitFlag<E::FIX_M>(C);
#if defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
        tileMmad(l0CTensor[C], l0ATensor[0], l0BTensor[B], 256U, 64U, 128U, true, 0U);
        AscendC::SetFlag<E::M_MTE1>(2U + B);
        AscendC::SetFlag<E::M_FIX>(C);
        AscendC::WaitFlag<E::M_FIX>(C);
        StoreKvOuterS(sBase[DST_OFF], l0CTensor[C], 256U, 64U, PITCH, 0U);
        AscendC::SetFlag<E::FIX_M>(C);
#else
        tileMmad(l0CTensor[C], l0ATensor[0], l0BTensor[B], 256U, 64U, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(2U + B);
        StoreKvOuterS(sBase[DST_OFF], l0CTensor[C], 256U, 64U, PITCH, 0b11);
        AscendC::SetFlag<E::FIX_M>(C);
#endif
    }

    template <uint32_t CSTART, class SDstT = ElementC>
    __aicore__ inline void KvOuterQK832Unroll64(
        AscendC::GlobalTensor<SDstT>& sBase, bool releaseKPin)
    {
        KvOuterQK832Step64<0U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<1U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<2U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<3U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<4U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<5U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<6U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<7U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<8U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<9U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<10U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<11U, CSTART>(sBase, releaseKPin);
        KvOuterQK832Step64<12U, CSTART>(sBase, releaseKPin);
    }
#endif

    template <uint32_t P, class SDstT = ElementC>
    __aicore__ inline void KvOuterQK832Step(
        AscendC::GlobalTensor<SDstT>& sBase, bool releaseKPin)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t B = P & 1U;
        constexpr uint32_t NB = 1U - B;
        constexpr uint32_t W = (P == 6U) ? 64U : 128U;
        constexpr uint32_t PITCH = (P == 6U) ? 64U : 128U;
        if constexpr (P < 6U) {
            constexpr uint32_t NW = (P == 5U) ? 64U : 128U;
            AscendC::WaitFlag<E::M_MTE1>(2U + NB);
            copyL1ToL0B(l0BTensor[NB], r116L1KPin_[(P + 1U) * 16384U],
                        LayoutBInL0::template MakeLayout<ElementB>(128U, NW),
                        LayoutBInL1::template MakeLayout<ElementB>(128U, NW));
            if constexpr (P == 5U) {
                if (releaseKPin) {
                    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
                }
            }
            AscendC::SetFlag<E::MTE1_M>(NB);
        }
        AscendC::WaitFlag<E::MTE1_M>(B);
        tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[B], 256U, W, 128U, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(2U + B);
        StoreKvOuterS(sBase[P * 32768U], l0CTensor[0], 256U, W, PITCH, 0b11);
    }

    template <class SDstT = ElementC>
    __aicore__ __attribute__((noinline)) void RunKvOuterQK832BF16(
        AscendC::GlobalTensor<ElementA> gQ0, AscendC::GlobalTensor<SDstT> sBase,
        bool waitKPin, bool releaseKPin, bool qPrimed, Arch::CrossCoreFlag& qkReady
#if defined(R117_QK256X64) && R117_QK256X64
        , uint32_t& cBank
#endif
        )
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        const auto qL1 = LayoutAInL1::template MakeLayout<ElementA>(256U, 128U);
        const auto qL0 = LayoutAInL0::template MakeLayout<ElementA>(256U, 128U);

        // V5/V8 Fast832: single 64 KiB Q DMA (0 latency if qPrimed by prev PV!) + single 64 KiB L1->L0A!
#if defined(R116_P6_EARLY_Q) && R116_P6_EARLY_Q
        if (!qPrimed) {
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
            copyGmToL1A(r116L1QP_[0], gQ0, qL1, LayoutA(256U, 128U, 128U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[0], qL0, qL1);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID1);
        } else {
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID1);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[1], qL0, qL1);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID1);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID2);
        }
#else
        if (!qPrimed) {
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
            copyGmToL1A(r116L1QP_[0], gQ0, qL1, LayoutA(256U, 128U, 128U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
        }
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], r116L1QP_[0], qL0, qL1);
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID1);
#endif

        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID2);
        if (waitKPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID4);
        }
#if defined(R117_QK256X64) && R117_QK256X64
        copyL1ToL0B(l0BTensor[0], r116L1KPin_[0],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, 64U),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 64U));
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

        // 13x(256x64) Dual-L0C ping-pong with continuous odd-13 C-bank handoff (ZERO phase-boundary drain!)
        if (cBank == 0U) {
            KvOuterQK832Unroll64<0U>(sBase, releaseKPin);
            cBank = 1U;
        } else {
            KvOuterQK832Unroll64<1U>(sBase, releaseKPin);
            cBank = 0U;
        }
#else
        copyL1ToL0B(l0BTensor[0], r116L1KPin_[0],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, 128U),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U));
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

        AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);

        // Compile-time unrolled 7 panels (6x128 + 1x64): ZERO dynamic WaitFlag switch tables, ZERO smReady stall!
        KvOuterQK832Step<0U>(sBase, releaseKPin);
        KvOuterQK832Step<1U>(sBase, releaseKPin);
        KvOuterQK832Step<2U>(sBase, releaseKPin);
        KvOuterQK832Step<3U>(sBase, releaseKPin);
        KvOuterQK832Step<4U>(sBase, releaseKPin);
        KvOuterQK832Step<5U>(sBase, releaseKPin);
        KvOuterQK832Step<6U>(sBase, releaseKPin);

        AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
#endif
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
        (void)qkReady;
#endif
    }

    template <class SDstT = ElementC>
    __aicore__ __attribute__((noinline)) void RunKvOuterQKBF16(
        AscendC::GlobalTensor<ElementA> gQ0, AscendC::GlobalTensor<ElementA> gQ1,
        uint32_t rows0, bool hasQ1, uint32_t myCols,
        AscendC::GlobalTensor<SDstT> sBase,
        bool waitKPin, bool releaseKPin, Arch::CrossCoreFlag& qkReady
#if defined(R117_QK256X64) && R117_QK256X64
        , uint32_t& cBank
#endif
        )
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        const auto qL1Full = LayoutAInL1::template MakeLayout<ElementA>(128U, 128U);
        const auto qL0Full = LayoutAInL0::template MakeLayout<ElementA>(128U, 128U);

        if (hasQ1) {
            // Load Q0 -> l1QP[0] -> L0A[0] and Q1 -> l1QP[1] -> L0A[1] BEFORE WaitFlag(FIX_M) to hide prev PV Fixpipe!
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            copyGmToL1A(r116L1QP_[0], gQ0, qL1Full, LayoutA(128U, 128U, 128U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
            copyGmToL1A(r116L1QP_[1], gQ1, qL1Full, LayoutA(128U, 128U, 128U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);

            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[0], qL0Full, qL1Full);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);

            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID1);
            copyL1ToL0A(l0ATensor[1], r116L1QP_[1], qL0Full, qL1Full);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID1);
        } else {
            const uint32_t mRnd = RoundUp(rows0, 16U);
            const auto qL1Tail = LayoutAInL1::template MakeLayout<ElementA>(rows0, 128U);
            const auto qL0Tail = LayoutAInL0::template MakeLayout<ElementA>(mRnd, 128U);
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            copyGmToL1A(r116L1QP_[0], gQ0, qL1Tail, LayoutA(rows0, 128U, 128U));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[0], qL0Tail, qL1Tail);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
        }

#if defined(R117_QK256X64) && R117_QK256X64
        (void)nPanels;
        const uint32_t nPanels64 = CeilDiv(myCols, 64U);
        const uint32_t w0 = AscendC::Std::min(64U, myCols);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID2);
        if (waitKPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID4);
        }
        copyL1ToL0B(l0BTensor[0], r116L1KPin_[0],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, w0),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, w0));
        if (releaseKPin && nPanels64 == 1U) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
        }
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

        const uint32_t mAct = hasQ1 ? 256U : rows0;
        const uint32_t mRnd = hasQ1 ? 256U : RoundUp(rows0, 16U);
        for (uint32_t i = 0U; i < nPanels64; ++i) {
            const uint32_t b = i & 1U;
            const uint32_t c = cBank;
            cBank = 1U - cBank;
            const uint32_t p = i >> 1U;
            const uint32_t half = i & 1U;
            const uint32_t w128 = AscendC::Std::min(128U, myCols - p * 128U);
            const uint32_t pitch128 = (w128 == 64U) ? 64U : 128U;
            const uint32_t w64 = AscendC::Std::min(64U, myCols - i * 64U);
            if (i + 1U < nPanels64) {
                const uint32_t nb = 1U - b;
                const uint32_t nw = AscendC::Std::min(64U, myCols - (i + 1U) * 64U);
                AscendC::WaitFlag<E::M_MTE1>(2U + nb);
                copyL1ToL0B(l0BTensor[nb], r116L1KPin_[(i + 1U) * 8192U],
                            LayoutBInL0::template MakeLayout<ElementB>(128U, nw),
                            LayoutBInL1::template MakeLayout<ElementB>(128U, nw));
                if (releaseKPin && (i + 2U == nPanels64)) {
                    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
                }
                AscendC::SetFlag<E::MTE1_M>(nb);
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            AscendC::WaitFlag<E::FIX_M>(c);
#if defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
            tileMmad(l0CTensor[c], l0ATensor[0], l0BTensor[b], mRnd, w64, 128U, true, 0U);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            AscendC::SetFlag<E::M_FIX>(c);
            AscendC::WaitFlag<E::M_FIX>(c);
            StoreKvOuterS(sBase[p * 32768U + half * 64U], l0CTensor[c], mAct, w64, pitch128, 0U);
            AscendC::SetFlag<E::FIX_M>(c);
#else
            tileMmad(l0CTensor[c], l0ATensor[0], l0BTensor[b], mRnd, w64, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            StoreKvOuterS(sBase[p * 32768U + half * 64U], l0CTensor[c], mAct, w64, pitch128, 0b11);
            AscendC::SetFlag<E::FIX_M>(c);
#endif
        }
#else
        // Stage K[0] from pinned L1 -> L0B[0] (still before WaitFlag(FIX_M)!)
        const uint32_t w0 = AscendC::Std::min(128U, myCols);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID2);
        if (waitKPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID4);
        }
        copyL1ToL0B(l0BTensor[0], r116L1KPin_[0],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, w0),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, w0));
        if (releaseKPin && nPanels == 1U) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
        }
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

        // Wait prev Fixpipe right before first MMAD (hidden behind Q + K[0] loads!)
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);

        const uint32_t mAct = hasQ1 ? 256U : rows0;
        const uint32_t mRnd = hasQ1 ? 256U : RoundUp(rows0, 16U);
        for (uint32_t p = 0U; p < nPanels; ++p) {
            const uint32_t b = p & 1U;
            const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
            const uint32_t pitch = (w == 64U) ? 64U : 128U;
            if (p + 1U < nPanels) {
                const uint32_t nb = 1U - b;
                const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                AscendC::WaitFlag<E::M_MTE1>(2U + nb);
                copyL1ToL0B(l0BTensor[nb], r116L1KPin_[(p + 1U) * 16384U],
                            LayoutBInL0::template MakeLayout<ElementB>(128U, nw),
                            LayoutBInL1::template MakeLayout<ElementB>(128U, nw));
                if (releaseKPin && (p + 2U == nPanels)) {
                    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID4);
                }
                AscendC::SetFlag<E::MTE1_M>(nb);
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[b], mRnd, w, 128U, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            StoreKvOuterS(sBase[p * 32768U], l0CTensor[0], mAct, w, pitch, 0b11);
        }
        AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
        AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
#endif
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        if (hasQ1) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        }
#if T019_XRAY_STAGE != 1 && T019_XRAY_STAGE != 2
        Arch::CrossCoreSetFlag<0x2, PIPE_FIX>(qkReady);
#else
        (void)qkReady;
#endif
    }
#endif

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                                      AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable,
                                      LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape,
                                      uint32_t nIdx, uint32_t nLoop, uint32_t blockSize, uint32_t strideKV,
                                      bool = false, AscendC::GlobalTensor<ElementB> = AscendC::GlobalTensor<ElementB>(),
                                      uint64_t = 0, AscendC::GlobalTensor<int32_t> = AscendC::GlobalTensor<int32_t>(),
                                      uint32_t = 0, uint32_t = 0, uint32_t qL1Offset = 0)
    {
        uint32_t rowNum = actualOriShape[COORD_DIM0];
        uint32_t stackSeqTile = actualOriShape[COORD_DIM1];
        uint32_t embed = actualOriShape[COORD_DIM2];

        // D>256 streams K in l1KDynamic-wide head-dim slices.
        if (embed > EMBED_SPLIT_SIZE * 2U) {
            headDimSplitQK(gA, gB, gC, gBlockTable, layoutA, layoutB, layoutC, actualOriShape, nIdx, blockSize,
                           strideKV, qL1Offset);
            return;
        }

#if defined(FA4_BF16_QK_AHEAD) && FA4_BF16_QK_AHEAD && T016_STATIC_HD && T016_KV_STACK == 1024 && !FA4_BF16_VPREF
        if constexpr (!PAGED_CACHE_FLAG_ && SPLIT_Q_HEADS && std::is_same_v<ElementA, bfloat16_t> &&
                      std::is_same_v<ElementB, bfloat16_t> && std::is_same_v<ElementC, bfloat16_t> &&
                      L1TileShape::M == 128U && L0TileShape::M == 128U && L0TileShape::N == 128U &&
                      L0TileShape::K == 128U) {
            if (rowNum != 0U && rowNum <= 128U && embed == 128U && strideKV == 128U && qL1Offset == 0U &&
                stackSeqTile != 0U && stackSeqTile <= 1024U && l1NDynamic == 128U &&
                layoutC.stride(0) == 1024U) {
                using E = AscendC::HardEvent;
                // loadQGM in runMainLoop already published the Q tile to L1.
                // The first B issue's MTE1_M also orders this L0A copy.
                AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
                copyL1ToL0A(l0ATensor[0], l1ATensor,
                             LayoutAInL0::template MakeLayout<ElementA>(rowNum, 128U),
                             LayoutAInL1::template MakeLayout<ElementA>(rowNum, 128U));
                RunQKOverlappedBF16(gB[static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV], gC,
                                    rowNum, stackSeqTile);
                EndQBF16();
                return;
            }
        }
#endif

#if defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T019_CUBE_ROWSUM == 0
        if constexpr (!PAGED_CACHE_FLAG_ && SPLIT_Q_HEADS && std::is_same_v<ElementA, int8_t> &&
                      std::is_same_v<ElementB, int8_t> && L1TileShape::M == 128U &&
                      (L1TileShape::N == 128U || L1TileShape::N == 256U)) {
            if (rowNum > 0U && rowNum <= 128U && embed == 128U && strideKV == 128U &&
                stackSeqTile > 0U && stackSeqTile <= 2048U && l1NDynamic == L1TileShape::N && maxKVStackLen == 2048U) {
                RunQKOverlapped(gB, gC, layoutB, layoutC, rowNum, stackSeqTile, nIdx, qL1Offset);
                return;
            }
        }
#endif

#if T024_QK_M64_L0CPP
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t>) {
            const uint32_t nL1Loop = CeilDiv(stackSeqTile, l1NDynamic);
            const uint32_t kBlkBase = nIdx * (maxKVStackLen / l1NDynamic);
            float kScCache[32];
#if T020_FAST_EXP == 1
            constexpr float kT020Mul = 1024.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 2
            constexpr float kT020Mul = 512.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 3
            constexpr float kT020Mul = 64.0f * 1.4426950408889634f;
#else
            constexpr float kT020Mul = 1.0f;
#endif
            for (uint32_t i = 0; i < nL1Loop; ++i) {
                kScCache[i] = qBlkScale * GetKScale(kBlkBase + i) * kT020Mul;
            }
            const LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);
            const uint64_t kBaseOff = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
            const uint32_t mTop = (rowNum > 64U) ? 64U : rowNum;
            const uint32_t mTopAlign = RoundUp(mTop, BLOCK_SIZE);
            const bool hasBot = (rowNum > 64U);
            const uint32_t mBot = hasBot ? (rowNum - 64U) : 0U;
            const uint32_t mBotAlign = RoundUp(mBot, BLOCK_SIZE);

            // 1) Issue K[0] GM->L1 FIRST so it overlaps L1->L0A(Q_top, Q_bot)!
            uint32_t kSlot = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - kSlot;
            const uint32_t n0 = (0U < nL1Loop - 1U) ? l1NDynamic : stackSeqTile;
            const LayoutBInL1 lB0 = LayoutBInL1::template MakeLayout<ElementB>(embed, n0);
            const auto lBT0 = layoutB.GetTileLayout(MakeCoord(embed, n0));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kSlot);
            copyGmToL1B(l1BTensor[kSlot], gB[kBaseOff], lB0, lBT0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kSlot);

            // 2) Stage Q_top (<=8KB) -> L0A[0] and Q_bot (<=8KB) -> L0A[1], both resident for all K tiles.
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], l1ATensor[qL1Offset],
                        LayoutAInL0::template MakeLayout<ElementA>(mTop, embed), layoutAInL1);
            if (hasBot) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
                auto l1QBot = l1ATensor[qL1Offset + layoutAInL1.GetOffset(MatrixCoord{64U, 0U})];
                copyL1ToL0A(l0ATensor[1], l1QBot,
                            LayoutAInL0::template MakeLayout<ElementA>(mBot, embed), layoutAInL1);
            }

            // 3) Prologue L1->L0B(K[0]) -> L0B[0]
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kSlot);
            copyL1ToL0B(l0BTensor[0], l1BTensor[kSlot],
                        LayoutBInL0::template MakeLayout<ElementB>(embed, n0), lB0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kSlot);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

            for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
                const uint32_t nActual = (nL1Idx < nL1Loop - 1U) ? l1NDynamic : (stackSeqTile - nL1Idx * l1NDynamic);
                const uint32_t bSlot = nL1Idx & 1U;
                uint32_t nextKSlot = kSlot;
                uint32_t nNext = 0U;
                if (nL1Idx + 1U < nL1Loop) {
                    nextKSlot = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - nextKSlot;
                    nNext = ((nL1Idx + 1U) < nL1Loop - 1U) ? l1NDynamic : (stackSeqTile - (nL1Idx + 1U) * l1NDynamic);
                    const LayoutBInL1 lBN = LayoutBInL1::template MakeLayout<ElementB>(embed, nNext);
                    const auto lBTN = layoutB.GetTileLayout(MakeCoord(embed, nNext));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextKSlot);
                    copyGmToL1B(l1BTensor[nextKSlot],
                                gB[kBaseOff + static_cast<uint64_t>(nL1Idx + 1U) * l1NDynamic * strideKV], lBN, lBTN);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextKSlot);
                } else if (hasVPrefetch) {
                    // PIPE_MTE2 is completely idle on the final QK tile: prefetch pending PV's V[0] (<=64KB)!
                    const uint32_t vAct0 = (vPrefetchRows > 512U) ? 512U : vPrefetchRows;
                    const uint32_t vPad0 = RoundUp(vAct0, 32U);
                    const LayoutAInL1 lV0 = LayoutAInL1::template MakeLayout<ElementB>(vPad0, embed);
                    const LayoutA lV0Gm(vAct0, embed, static_cast<int64_t>(vPrefetchStride));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
                    copyGmToL1A(l1VPrefetchTensor, gVPrefetch, lV0, lV0Gm);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
                }

                // Top half (rows [0, mTop)) on L0C[cTop]
                const uint32_t cTop = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - cTop;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(bSlot);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cTop);
                tileMmad(l0CTensor[cTop], l0ATensor[0], l0BTensor[bSlot], mTopAlign, nActual, embed, true, 0b11);
                if (!hasBot) {
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
                }
                {
                    MatrixCoord gmCTop{0U, nL1Idx * l1NDynamic};
                    LayoutC layoutCTop = layoutC.GetTileLayout(MakeCoord(mTop, nActual));
                    auto l0CTopLayout = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mTop, nActual));
                    copyL0CToGm.params.scale = kScCache[nL1Idx];
                    copyL0CToGm(gC[layoutC.GetOffset(gmCTop)], l0CTensor[cTop], layoutCTop, l0CTopLayout, 0b11);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cTop);
                }

                // Prefetch K[n+1] L1->L0B[1-bSlot] BEFORE Q_bot MMAD so it overlaps Q_bot + Fixpipe(Q_top)!
                if (nL1Idx + 1U < nL1Loop) {
                    const uint32_t nextBSlot = 1U - bSlot;
                    const LayoutBInL1 lBN1 = LayoutBInL1::template MakeLayout<ElementB>(embed, nNext);
                    const LayoutBInL0 lBN0 = LayoutBInL0::template MakeLayout<ElementB>(embed, nNext);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(nextBSlot + 2U);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(nextKSlot);
                    copyL1ToL0B(l0BTensor[nextBSlot], l1BTensor[nextKSlot], lBN0, lBN1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(nextKSlot);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(nextBSlot);
                }

                // Bottom half (rows [64, rowNum)) on L0C[cBot] (ping-ponged with cTop!)
                if (hasBot) {
                    const uint32_t cBot = pingPongState->l0CPingPongFlag;
                    pingPongState->l0CPingPongFlag = 1U - cBot;
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cBot);
                    tileMmad(l0CTensor[cBot], l0ATensor[1], l0BTensor[bSlot], mBotAlign, nActual, embed, true, 0b11);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
                    MatrixCoord gmCBot{64U, nL1Idx * l1NDynamic};
                    LayoutC layoutCBot = layoutC.GetTileLayout(MakeCoord(mBot, nActual));
                    auto l0CBotLayout = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mBot, nActual));
                    copyL0CToGm.params.scale = kScCache[nL1Idx];
                    copyL0CToGm(gC[layoutC.GetOffset(gmCBot)], l0CTensor[cBot], layoutCBot, l0CBotLayout, 0b11);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cBot);
                }
                kSlot = nextKSlot;
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            if (hasBot) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID1);
            }
            return;
        }
#elif defined(T021_QK_M128_UF)
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t>) {
            const uint32_t nL1Loop = CeilDiv(stackSeqTile, l1NDynamic);
            const uint32_t kBlkBase = nIdx * (maxKVStackLen / l1NDynamic);
            float kScCache[32];
#if T020_FAST_EXP == 1
            constexpr float kT020Mul = 1024.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 2
            constexpr float kT020Mul = 512.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 3
            constexpr float kT020Mul = 64.0f * 1.4426950408889634f;
#else
            constexpr float kT020Mul = 1.0f;
#endif
            for (uint32_t i = 0; i < nL1Loop; ++i) {
                kScCache[i] = qBlkScale * GetKScale(kBlkBase + i) * kT020Mul;
            }
            const LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);
            const uint64_t kBaseOff = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
            // Single-stage 128KB L0C (M<=128, N<=256, K=128): Q resident in L0A[0] (16KB), K ping-ponged in L0B[0..1].
            const uint32_t mL0Align = RoundUp(rowNum, BLOCK_SIZE);
            const LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, embed);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], l1ATensor[qL1Offset], layoutAInL0, layoutAInL1);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);

#if !T025_LATE_FIXM
            // Drain any pending PV Fixpipe on both L0C halves before using full 128KB L0C.
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
#endif

            // Prologue: load K[0] GM->L1
            uint32_t kSlot = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - kSlot;
            {
                const uint32_t n0 = (0U < nL1Loop - 1U) ? l1NDynamic : stackSeqTile;
                const LayoutBInL1 lB0 = LayoutBInL1::template MakeLayout<ElementB>(embed, n0);
                const auto lBT0 = layoutB.GetTileLayout(MakeCoord(embed, n0));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(kSlot);
                copyGmToL1B(l1BTensor[kSlot], gB[kBaseOff], lB0, lBT0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(kSlot);
            }

            for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
                const uint32_t nActual = (nL1Idx < nL1Loop - 1U) ? l1NDynamic : (stackSeqTile - nL1Idx * l1NDynamic);
                uint32_t nextKSlot = kSlot;
                if (nL1Idx + 1U < nL1Loop) {
                    nextKSlot = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - nextKSlot;
                    const uint32_t nNext =
                        ((nL1Idx + 1U) < nL1Loop - 1U) ? l1NDynamic : (stackSeqTile - (nL1Idx + 1U) * l1NDynamic);
                    const LayoutBInL1 lBN = LayoutBInL1::template MakeLayout<ElementB>(embed, nNext);
                    const auto lBTN = layoutB.GetTileLayout(MakeCoord(embed, nNext));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextKSlot);
                    copyGmToL1B(l1BTensor[nextKSlot],
                                gB[kBaseOff + static_cast<uint64_t>(nL1Idx + 1U) * l1NDynamic * strideKV], lBN, lBTN);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextKSlot);
                } else if (hasVPrefetch) {
                    const uint32_t vAct0 = (vPrefetchRows > 512U) ? 512U : vPrefetchRows;
                    const uint32_t vPad0 = RoundUp(vAct0, 32U);
                    const LayoutAInL1 lV0 = LayoutAInL1::template MakeLayout<ElementB>(vPad0, embed);
                    const LayoutA lV0Gm(vAct0, embed, static_cast<int64_t>(vPrefetchStride));
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
                    copyGmToL1A(l1VPrefetchTensor, gVPrefetch, lV0, lV0Gm);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
                }
                const uint32_t bSlot = nL1Idx & 1U;
                const LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(embed, nActual);
                const LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(embed, nActual);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(kSlot);
                copyL1ToL0B(l0BTensor[bSlot], l1BTensor[kSlot], layoutBInL0, layoutBInL1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(kSlot);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);

#if T025_LATE_FIXM
                if (nL1Idx == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                }
#endif
                tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[bSlot], mL0Align, nActual, embed, true, 0b11);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
                MatrixCoord gmCTileCoord{0U, nL1Idx * l1NDynamic};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(rowNum, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, nActual));
                copyL0CToGm.params.scale = kScCache[nL1Idx];
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[0], layoutCTile, layoutInL0C, 0b11);
                kSlot = nextKSlot;
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            return;
        }
#endif
        GemmCoord actualShape{rowNum, 0, embed};
        uint64_t gBOffset = 0;

        LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);

        uint32_t tileNNumPerBaseBlock = blockSize / l1NDynamic;
        uint32_t nL1Loop = CeilDiv(stackSeqTile, l1NDynamic);
        float kScCache[32];
        if constexpr (std::is_same_v<ElementA, int8_t>) {
            const uint32_t kBlkBase = nIdx * (maxKVStackLen / l1NDynamic);
#if T020_FAST_EXP == 1
            constexpr float kT020ScaleMul = 1024.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 2
            constexpr float kT020ScaleMul = 512.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 3
            constexpr float kT020ScaleMul = 64.0f * 1.4426950408889634f;
#else
            constexpr float kT020ScaleMul = 1.0f;
#endif
            for (uint32_t i = 0; i < nL1Loop; ++i) {
                kScCache[i] = qBlkScale * GetKScale(kBlkBase + i) * kT020ScaleMul;
            }
        }
        uint32_t curBlockIdx = 0;
        uint32_t blockStart = 0;
        uint32_t blockEnd = 0;
        uint32_t curBlockTotalNum = 0;
        if constexpr (PAGED_CACHE_FLAG_) {
            blockStart = blockSize - blockStartOffset;
            setBlockParam(stackSeqTile, blockStart, blockEnd, curBlockTotalNum, blockSize);
        }
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            uint32_t mActual = actualShape.m();
            uint32_t kActual = actualShape.k();
            uint32_t nActual = actualShape.n();
            LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
            l1KPingPongFlag = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - pingPongState->l1PingPongFlag;
            if constexpr (PAGED_CACHE_FLAG_) {
                uint32_t l1NResDynamic = (nL1Idx < (nL1Loop - 1)) ? l1NDynamic : (stackSeqTile - nL1Idx * l1NDynamic);
                layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(embed, l1NResDynamic);
                uint32_t kvL1Len = 0;
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                while (kvL1Len < l1NResDynamic) {
                    uint32_t nowLen = 0;
                    uint32_t curBlockSize = (curBlockIdx < (curBlockTotalNum - 1)) ? blockSize : blockEnd;
                    uint32_t nowNIdx = nIdx * maxKVStackLen / blockSize + curBlockIdx;
                    getBlockShape(actualShape, blockStartOffset, l1NResDynamic, kvL1Len, nowLen, curBlockSize);
                    getKVOffset(gBlockTable, gBOffset, nowNIdx, blockStartOffset, strideKV, blockSize);
                    auto layoutBTile = layoutB.GetTileLayout(MakeCoord(embed, nowLen));
                    MatrixCoord l1BTileCoord{0, kvL1Len};
                    auto l1BTile = l1BTensor[l1KPingPongFlag][layoutBInL1.GetOffset(l1BTileCoord)];
                    copyGmToL1B(l1BTile, gB[gBOffset], layoutBInL1, layoutBTile);
                    kvL1Len += nowLen;
                    updateBlockOffset(nowLen, curBlockIdx, blockSize);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                mActual = actualShape.m();
                kActual = actualShape.k();
                nActual = l1NResDynamic;
            } else {
                getBlockShape(actualShape, nL1Idx, nL1Loop, stackSeqTile);
                getKVOffset(gBOffset, nIdx, nL1Idx, strideKV);
                mActual = actualShape.m();
                kActual = actualShape.k();
                nActual = actualShape.n();
                layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);

                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kActual, nActual));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                copyGmToL1B(l1BTensor[l1KPingPongFlag], gB[gBOffset], layoutBInL1, layoutBTile);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
            }
            uint32_t mL0Loop = CeilDiv(mActual, L0TileShape::M);
            uint32_t kL0Loop = CeilDiv(kActual, L0TileShape::K);
            for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; mL0Idx++) {
                uint32_t mL0Actual = (mL0Idx < mL0Loop - 1U) ? L0TileShape::M : (mActual - mL0Idx * L0TileShape::M);
                l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                    l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                    pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;
                    uint32_t kL0Actual = (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kActual - kL0Idx * L0TileShape::K);

                    LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0Actual, kL0Actual);
                    MatrixCoord l1ATileCoord{mL0Idx * L0TileShape::M, kL0Idx * L0TileShape::K};
                    auto l1ATile = l1ATensor[qL1Offset + layoutAInL1.GetOffset(l1ATileCoord)];

                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    copyL1ToL0A(l0ATensor[l0ABPingPongFlag], l1ATile, layoutAInL0, layoutAInL1);

                    LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nActual);
                    MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                    auto l1BTile = l1BTensor[l1KPingPongFlag][layoutBInL1.GetOffset(l1BTileCoord)];
                    if ((mL0Idx == 0U) && (kL0Idx == 0U)) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                    copyL1ToL0B(l0BTensor[l0ABPingPongFlag], l1BTile, layoutBInL0, layoutBInL1);
                    if ((mL0Idx == mL0Loop - 1U) && (kL0Idx == kL0Loop - 1U)) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                    }

                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                    bool initMmad = (kL0Idx == 0U);
                    uint32_t mL0Align = (mL0Actual + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
                    tileMmad(l0CTensor[l0CPingPongFlag], l0ATensor[l0ABPingPongFlag], l0BTensor[l0ABPingPongFlag],
                             mL0Align, nActual, kL0Actual, initMmad);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL0Idx * L0TileShape::M, nL1Idx * l1NDynamic};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL0Actual, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0Actual, nActual));
                if constexpr (std::is_same_v<ElementA, int8_t>) {
                    copyL0CToGm.params.scale = kScCache[nL1Idx];
                }
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[l0CPingPongFlag], layoutCTile, layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
            }
        }
    }

#if defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP
    __aicore__ inline uint32_t QKTileN(uint32_t i, uint32_t stackSeqTile) const
    {
        const uint32_t left = stackSeqTile - i * L1TileShape::N;
        return left < L1TileShape::N ? left : L1TileShape::N;
    }

    __aicore__ inline void IssueQKTileToL1(AscendC::GlobalTensor<ElementB> gB, const LayoutB& layoutB,
                                          uint32_t nActual, uint32_t l1Slot)
    {
        const auto l1Layout = LayoutBInL1::template MakeLayout<ElementB>(128U, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Slot);
        copyGmToL1B(l1BTensor[l1Slot], gB, l1Layout, layoutB.GetTileLayout(MakeCoord(128U, nActual)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Slot);
    }

    __aicore__ inline void IssueQKTileToL0(uint32_t nActual, uint32_t l1Slot, uint32_t bSlot)
    {
        const auto l1Layout = LayoutBInL1::template MakeLayout<ElementB>(128U, nActual);
        const auto l0Layout = LayoutBInL0::template MakeLayout<ElementB>(128U, nActual);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1Slot);
        copyL1ToL0B(l0BTensor[bSlot], l1BTensor[l1Slot], l0Layout, l1Layout);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1Slot);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(bSlot);
    }

#if T026_QK_K256_N128_PP
    __aicore__ inline void IssueQKHalfToL0(uint32_t h, uint32_t totalHalves, uint32_t stackSeqTile, uint32_t initialK)
    {
        const uint32_t kTile = h >> 1U;
        const bool isRight = (h & 1U) != 0U;
        const uint32_t l1Slot = (initialK + kTile) & 1U;
        const uint32_t bSlot = h & 1U;
        const uint32_t nTile = QKTileN(kTile, stackSeqTile);
        const uint32_t nHalf = isRight ? (nTile - 128U) : (nTile > 128U ? 128U : nTile);
        const bool isLastOfKTile = isRight || (h + 1U == totalHalves);
        const auto l1Layout = LayoutBInL1::template MakeLayout<ElementB>(128U, nTile);
        const auto l0Layout = LayoutBInL0::template MakeLayout<ElementB>(128U, nHalf);
        const uint32_t srcOff = isRight ? static_cast<uint32_t>(l1Layout.GetOffset(MatrixCoord{0U, 128U})) : 0U;
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
        if (!isRight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1Slot);
        }
        copyL1ToL0B(l0BTensor[bSlot], l1BTensor[l1Slot][srcOff], l0Layout, l1Layout);
        if (isLastOfKTile) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1Slot);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(bSlot);
    }

    __aicore__ inline void RunQKOverlappedK256N128PP(AscendC::GlobalTensor<ElementB> gB,
                                                     AscendC::GlobalTensor<ElementC> gC, const LayoutB& layoutB,
                                                     const LayoutC& layoutC, uint32_t rowNum, uint32_t stackSeqTile,
                                                     uint32_t nIdx, uint32_t qL1Offset)
    {
        constexpr uint32_t N = 256U;
        const uint32_t tileCount = CeilDiv(stackSeqTile, N);
        const uint32_t totalHalves = CeilDiv(stackSeqTile, 128U);
        const uint32_t kBlkBase = nIdx * (2048U / N);
        const uint64_t kBaseOff = static_cast<uint64_t>(nIdx) * 2048U * 128U;
        const uint32_t mL0Align = RoundUp(rowNum, BLOCK_SIZE);
        const uint32_t initialK = pingPongState->l1PingPongFlag;
        const uint32_t initialC = pingPongState->l0CPingPongFlag;
        pingPongState->l1PingPongFlag = (initialK + tileCount) & 1U;
        pingPongState->l0CPingPongFlag = (initialC + totalHalves) & 1U;

        IssueQKTileToL1(gB[kBaseOff], layoutB, QKTileN(0U, stackSeqTile), initialK);
        const auto qL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, 128U);
        const auto qL0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, 128U);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor[qL1Offset], qL0, qL1);
        if (tileCount > 1U) {
            IssueQKTileToL1(gB[kBaseOff + N * 128U], layoutB, QKTileN(1U, stackSeqTile), 1U - initialK);
        }
        // First MTE1_M release also covers Q in L0A[0].
        IssueQKHalfToL0(0U, totalHalves, stackSeqTile, initialK);

#if T020_FAST_EXP == 1
        constexpr float kExpMul = 1024.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 2
        constexpr float kExpMul = 512.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 3
        constexpr float kExpMul = 64.0f * 1.4426950408889634f;
#else
        constexpr float kExpMul = 1.0f;
#endif
        const bool tiled256 = (T026_QK_TILED_STRIDE != 0) && (stackSeqTile == 2048U);
        for (uint32_t h = 0U; h < totalHalves; ++h) {
            const uint32_t kTile = h >> 1U;
            const bool isRight = (h & 1U) != 0U;
            const uint32_t bSlot = h & 1U;
            const uint32_t cSlot = (initialC + h) & 1U;
            const uint32_t nTile = QKTileN(kTile, stackSeqTile);
            const uint32_t nHalf = isRight ? (nTile - 128U) : (nTile > 128U ? 128U : nTile);

            if (h + 1U < totalHalves) {
                // Queue next 128-col half L1->L0B[1-bSlot] before waiting on current MTE1_M.
                IssueQKHalfToL0(h + 1U, totalHalves, stackSeqTile, initialK);
                // When h was left half of kTile, h+1 just released l1Slot of kTile -> prefetch kTile+2!
                if (!isRight && kTile + 2U < tileCount) {
                    IssueQKTileToL1(gB[kBaseOff + (kTile + 2U) * N * 128U], layoutB,
                                    QKTileN(kTile + 2U, stackSeqTile), (initialK + kTile + 2U) & 1U);
                }
            } else if (hasVPrefetch) {
                const uint32_t vAct0 = (vPrefetchRows > 512U) ? 512U : vPrefetchRows;
                const auto vL1 = LayoutAInL1::template MakeLayout<ElementB>(RoundUp(vAct0, 32U), 128U);
                const LayoutA vGm(vAct0, 128U, static_cast<int64_t>(vPrefetchStride));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
                copyGmToL1A(l1VPrefetchTensor, gVPrefetch, vL1, vGm);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(bSlot);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cSlot);
            tileMmad(l0CTensor[cSlot], l0ATensor[0], l0BTensor[bSlot], mL0Align, nHalf, 128U, true);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cSlot);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cSlot);

            const auto cL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, nHalf));
#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC
            const float scale = qBlkScale * GetKScale(kBlkBase + kTile) * kExpMul;
#else
            const float scale = qBlkScale * gKScaleHead.GetValue(kBlkBase + kTile) * kExpMul;
#endif
#if T026_QK_CFG_NZ
            if constexpr (std::is_same_v<ElementAccumulator, int32_t> && std::is_same_v<ElementC, half>) {
                using CopyL0CToGmNzT = Gemm::Tile::CopyL0CToGm<
                    ArchTag, ElementAccumulator, Gemm::GemmType<ElementC, layout::zN>,
                    Gemm::Tile::ScaleGranularity::PER_TENSOR>;
                CopyL0CToGmNzT copyL0CToGmNz;
                const auto cNz = layout::zN::template MakeLayout<ElementC>(rowNum, nHalf);
                copyL0CToGmNz.params.scale = scale;
                copyL0CToGmNz(gC[static_cast<uint64_t>(h) * (128U * 128U)], l0CTensor[cSlot], cNz, cL0, 0U);
            }
#else
            copyL0CToGm.params.scale = scale;
            if (tiled256) {
                const LayoutC cTile(rowNum, nHalf, 256U);
                const uint64_t dstOff =
                    static_cast<uint64_t>(kTile) * (128U * 256U) + (isRight ? 128U : 0U);
                copyL0CToGm(gC[dstOff], l0CTensor[cSlot], cTile, cL0, 0U);
            } else {
                const auto cTile = layoutC.GetTileLayout(MakeCoord(rowNum, nHalf));
                copyL0CToGm(gC[layoutC.GetOffset(MakeCoord(0U, h * 128U))], l0CTensor[cSlot], cTile, cL0, 0U);
            }
#endif
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    }
#endif

    __aicore__ inline void RunQKOverlapped(AscendC::GlobalTensor<ElementB> gB, AscendC::GlobalTensor<ElementC> gC,
                                          const LayoutB& layoutB, const LayoutC& layoutC, uint32_t rowNum,
                                          uint32_t stackSeqTile, uint32_t nIdx, uint32_t qL1Offset)
    {
        constexpr uint32_t N = L1TileShape::N;
#if T026_QK_K256_N128_PP
        if constexpr (N == 256U) {
            RunQKOverlappedK256N128PP(gB, gC, layoutB, layoutC, rowNum, stackSeqTile, nIdx, qL1Offset);
            return;
        }
#endif
        constexpr bool FULL_L0C = (N == 256U);
        const uint32_t tileCount = CeilDiv(stackSeqTile, N);
        const uint32_t kBlkBase = nIdx * (2048U / N);
        const uint64_t kBaseOff = static_cast<uint64_t>(nIdx) * 2048U * 128U;
        const uint32_t mL0Align = RoundUp(rowNum, BLOCK_SIZE);
        const uint32_t initialK = pingPongState->l1PingPongFlag;
        const uint32_t initialC = pingPongState->l0CPingPongFlag;
        pingPongState->l1PingPongFlag = (initialK + tileCount) & 1U;
        if constexpr (!FULL_L0C) {
            pingPongState->l0CPingPongFlag = (initialC + tileCount) & 1U;
        }

        IssueQKTileToL1(gB[kBaseOff], layoutB, QKTileN(0U, stackSeqTile), initialK);
        const auto qL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, 128U);
        const auto qL0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, 128U);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor[qL1Offset], qL0, qL1);
        if (tileCount > 1U) {
            IssueQKTileToL1(gB[kBaseOff + N * 128U], layoutB, QKTileN(1U, stackSeqTile), 1U - initialK);
        }
        // The first MTE1_M release also covers Q; no separate Q ready event.
        IssueQKTileToL0(QKTileN(0U, stackSeqTile), initialK, 0U);

#if T020_FAST_EXP == 1
        constexpr float kExpMul = 1024.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 2
        constexpr float kExpMul = 512.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 3
        constexpr float kExpMul = 64.0f * 1.4426950408889634f;
#else
        constexpr float kExpMul = 1.0f;
#endif
        const bool tiled256 = (T026_QK_TILED_STRIDE != 0) && FULL_L0C && (stackSeqTile == 2048U);
        for (uint32_t i = 0U; i < tileCount; ++i) {
            const uint32_t bSlot = i & 1U;
            const uint32_t nActual = QKTileN(i, stackSeqTile);
            if (i + 2U < tileCount) {
                IssueQKTileToL1(gB[kBaseOff + (i + 2U) * N * 128U], layoutB,
                                QKTileN(i + 2U, stackSeqTile), (initialK + i + 2U) & 1U);
            }
            if (i + 1U < tileCount) {
                // Queue the next input DMA before the Cube's current wait. MTE1 can
                // keep running after it releases bSlot: the next B slot is disjoint.
                IssueQKTileToL0(QKTileN(i + 1U, stackSeqTile), (initialK + i + 1U) & 1U, 1U - bSlot);
            } else if (hasVPrefetch) {
                const uint32_t vAct0 = (vPrefetchRows > 512U) ? 512U : vPrefetchRows;
                const auto vL1 = LayoutAInL1::template MakeLayout<ElementB>(RoundUp(vAct0, 32U), 128U);
                const LayoutA vGm(vAct0, 128U, static_cast<int64_t>(vPrefetchStride));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
                copyGmToL1A(l1VPrefetchTensor, gVPrefetch, vL1, vGm);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(bSlot);
            const uint32_t cSlot = FULL_L0C ? 0U : ((initialC + i) & 1U);
            if constexpr (FULL_L0C) {
                if (i == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
                }
                // N256 really uses 128 KiB; retain the existing unit-flag
                // handshake for reuse of this single full-width accumulator.
                tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[bSlot], mL0Align, nActual, 128U, true, 0b11);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cSlot);
                tileMmad(l0CTensor[cSlot], l0ATensor[0], l0BTensor[bSlot], mL0Align, nActual, 128U, true);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bSlot + 2U);
            if constexpr (!FULL_L0C) {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(cSlot);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(cSlot);
            }
            const auto cL0 = LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, nActual));
#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC
            const float scale = qBlkScale * GetKScale(kBlkBase + i) * kExpMul;
#else
            const float scale = qBlkScale * gKScaleHead.GetValue(kBlkBase + i) * kExpMul;
#endif
#if T026_QK_CFG_NZ
            if constexpr (std::is_same_v<ElementAccumulator, int32_t> && std::is_same_v<ElementC, half>) {
                using CopyL0CToGmNzT = Gemm::Tile::CopyL0CToGm<
                    ArchTag, ElementAccumulator, Gemm::GemmType<ElementC, layout::zN>,
                    Gemm::Tile::ScaleGranularity::PER_TENSOR>;
                CopyL0CToGmNzT copyL0CToGmNz;
                const auto cNz = layout::zN::template MakeLayout<ElementC>(rowNum, nActual);
                copyL0CToGmNz.params.scale = scale;
                copyL0CToGmNz(gC[static_cast<uint64_t>(i) * (128U * N)], l0CTensor[cSlot], cNz, cL0,
                              FULL_L0C ? 0b11 : 0U);
            }
#else
            copyL0CToGm.params.scale = scale;
            if (tiled256) {
                const LayoutC cTile(rowNum, 256U, 256U);
                copyL0CToGm(gC[static_cast<uint64_t>(i) * (128U * 256U)], l0CTensor[cSlot], cTile, cL0,
                            FULL_L0C ? 0b11 : 0U);
            } else {
                const auto cTile = layoutC.GetTileLayout(MakeCoord(rowNum, nActual));
                copyL0CToGm(gC[layoutC.GetOffset(MakeCoord(0U, i * N))], l0CTensor[cSlot], cTile, cL0,
                            FULL_L0C ? 0b11 : 0U);
            }
#endif
            if constexpr (!FULL_L0C) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
            }
        }
        if constexpr (FULL_L0C) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID1);
        }
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
    }
#endif

    // Stage one head-dim slice of K into the shared K/P slot (D>256 path).
    __aicore__ inline void copyKHeadDimSliceToL1(AscendC::GlobalTensor<ElementB> gB,
                                                 AscendC::GlobalTensor<int32_t> gBlockTable, LayoutB layoutB,
                                                 uint32_t rowBase, uint32_t blockSize, uint32_t strideKV,
                                                 uint32_t dSlice, uint32_t kActual, uint32_t nActual, uint32_t stage)
    {
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
        // MLA absorbed: head dim is [latent | rope]; latent slices come from
        // gB and the rope tail from a separate tensor with its own pitches.
        AscendC::GlobalTensor<ElementB> src = gB;
        uint32_t srcStride = strideKV;
        uint64_t srcPageStride = pageStride;
        uint32_t dOffset = dSlice * l1KDynamic;
        if (mlaAbsorbed && dOffset >= mlaLatentDim) {
            src = mlaRopeK;
            srcStride = mlaRopeKStride;
            srcPageStride = mlaRopeKPageStride;
            dOffset -= mlaLatentDim;
        }
        if constexpr (PAGED_CACHE_FLAG_) {
            uint32_t pageIdx = rowBase / blockSize;
            uint32_t pageOff = rowBase % blockSize;
            uint32_t dstRow = 0U;
            while (dstRow < nActual) {
                const uint32_t segLen = AscendC::Std::min(nActual - dstRow, blockSize - pageOff);
                const uint32_t blockTableId = gBlockTable.GetValue(pageIdx);
                const uint64_t gOffset = static_cast<uint64_t>(blockTableId) * srcPageStride +
                                         static_cast<uint64_t>(pageOff) * srcStride + dOffset;
                auto layoutBTile = mlaAbsorbed ? LayoutB(kActual, segLen, srcStride)
                                               : layoutB.GetTileLayout(MakeCoord(kActual, segLen));
                MatrixCoord l1BTileCoord{0, dstRow};
                auto l1BTile = l1BTensor[stage][layoutBInL1.GetOffset(l1BTileCoord)];
                copyGmToL1B(l1BTile, src[gOffset], layoutBInL1, layoutBTile);
                dstRow += segLen;
                ++pageIdx;
                pageOff = 0U;
            }
        } else {
            const uint64_t gOffset = static_cast<uint64_t>(rowBase) * srcStride + dOffset;
            auto layoutBTile =
                mlaAbsorbed ? LayoutB(kActual, nActual, srcStride) : layoutB.GetTileLayout(MakeCoord(kActual, nActual));
            copyGmToL1B(l1BTensor[stage], src[gOffset], layoutBInL1, layoutBTile);
        }
    }

    __aicore__ inline __attribute__((noinline)) void
    headDimSplitQK(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                   AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable, LayoutA layoutA,
                   LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape, uint32_t nIdx, uint32_t blockSize,
                   uint32_t strideKV, uint32_t qL1Offset = 0)
    {
        const uint32_t rowNum = actualOriShape[COORD_DIM0];
        const uint32_t stackSeqTile = actualOriShape[COORD_DIM1];
        const uint32_t embed = actualOriShape[COORD_DIM2];
        const uint32_t dSliceNum = CeilDiv(embed, l1KDynamic);
        const uint32_t nL1Loop = CeilDiv(stackSeqTile, l1NDynamic);
        const uint32_t mL0Loop = CeilDiv(rowNum, L0TileShape::M);
        const LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, embed);

        // D>256 has many inner L1 tiles (nL1 x dSlice). Shared QK/PV ping-pong
        // was built for one L1 occupancy per call and desynchronizes event 0/1
        // across those extra loops (dense D=512 decode NaN / overflow). Keep the
        // same local cadence as the pre-pipeline 512 path.
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            const uint32_t nActual = (nL1Idx < nL1Loop - 1U) ? l1NDynamic : (stackSeqTile - nL1Idx * l1NDynamic);
            const uint32_t rowBase = nIdx * maxKVStackLen + nL1Idx * l1NDynamic;

            for (uint32_t mL0Idx = 0; mL0Idx < mL0Loop; ++mL0Idx) {
                const uint32_t mL0Actual =
                    (mL0Idx < mL0Loop - 1U) ? L0TileShape::M : (rowNum - mL0Idx * L0TileShape::M);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                for (uint32_t dSlice = 0; dSlice < dSliceNum; ++dSlice) {
                    const uint32_t kActual = (dSlice < dSliceNum - 1U) ? l1KDynamic : (embed - dSlice * l1KDynamic);
                    const uint32_t kL0Loop = CeilDiv(kActual, L0TileShape::K);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                    copyKHeadDimSliceToL1(gB, gBlockTable, layoutB, rowBase, blockSize, strideKV, dSlice, kActual,
                                          nActual, l1KPingPongFlag);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);

                    for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; ++kL0Idx) {
                        const uint32_t kL0Actual =
                            (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kActual - kL0Idx * L0TileShape::K);
                        const uint32_t kGlobalOffset = dSlice * l1KDynamic + kL0Idx * L0TileShape::K;

                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL0Actual, kL0Actual);
                        MatrixCoord l1ATileCoord{mL0Idx * L0TileShape::M, kGlobalOffset};
                        auto l1ATile = l1ATensor[qL1Offset + layoutAInL1.GetOffset(l1ATileCoord)];

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        copyL1ToL0A(l0ATensor[l0ABPingPongFlag], l1ATile, layoutAInL0, layoutAInL1);

                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nActual);
                        MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kActual, nActual);
                        auto l1BTile = l1BTensor[l1KPingPongFlag][layoutBInL1.GetOffset(l1BTileCoord)];
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1KPingPongFlag);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        copyL1ToL0B(l0BTensor[l0ABPingPongFlag], l1BTile, layoutBInL0, layoutBInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1KPingPongFlag);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        const uint32_t mL0Align = RoundUp(mL0Actual, BLOCK_SIZE);
                        tileMmad(l0CTensor[l0CPingPongFlag], l0ATensor[l0ABPingPongFlag], l0BTensor[l0ABPingPongFlag],
                                 mL0Align, nActual, kL0Actual, (dSlice == 0U && kL0Idx == 0U));
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        l0ABPingPongFlag = 1U - l0ABPingPongFlag;
                    }
                }

                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL0Idx * L0TileShape::M, nL1Idx * l1NDynamic};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL0Actual, nActual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL0Actual, nActual));
                if constexpr (std::is_same_v<ElementA, int8_t>) {
                    const uint32_t kBlkIdx = nIdx * (maxKVStackLen / l1NDynamic) + nL1Idx;
#if T020_FAST_EXP == 1
                    constexpr float kT020ScaleMul2 = 1024.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 2
                    constexpr float kT020ScaleMul2 = 512.0f * 1.4426950408889634f;
#elif T020_FAST_EXP == 3
                    constexpr float kT020ScaleMul2 = 64.0f * 1.4426950408889634f;
#else
                    constexpr float kT020ScaleMul2 = 1.0f;
#endif
                    copyL0CToGm.params.scale = qBlkScale * GetKScale(kBlkIdx) * kT020ScaleMul2;
                }
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[l0CPingPongFlag], layoutCTile, layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                l0CPingPongFlag = 1U - l0CPingPongFlag;
            }
            l1KPingPongFlag = 1U - l1KPingPongFlag;
        }
    }

  protected:
    /// Data members
    AscendC::LocalTensor<ElementA> l1ATensor;
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
    AscendC::LocalTensor<ElementB> r116L1KPin_;
    AscendC::LocalTensor<ElementA> r116L1QP_[3];
#endif
    AscendC::LocalTensor<ElementB> l1BTensor[STAGES];
    AscendC::LocalTensor<ElementA> l0ATensor[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensor[STAGES];
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[STAGES];

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;

    BlockPingPongState* pingPongState = nullptr;
    uint32_t l1KPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;

    uint32_t l1MDynamic = 0;
    uint32_t l1NDynamic = 0;
    uint32_t l1KDynamic = 0;

    uint32_t blockStartOffset = 0;
    uint32_t maxKVStackLen = 0;
    uint64_t pageStride = 0;

    // MLA split-source state (see SetMlaLatentQ / SetMlaRopeQ / SetMlaRopeK).
    bool mlaAbsorbed = false;
    uint32_t mlaLatentDim = 0;
    uint32_t mlaLatentQHeadStride = 0;
    uint32_t mlaLatentQStride = 0;
    AscendC::GlobalTensor<ElementA> mlaRopeQ;
    uint32_t mlaRopeQHeadStride = 0;
    uint32_t mlaRopeQStride = 0;
    AscendC::GlobalTensor<ElementB> mlaRopeK;
    uint32_t mlaRopeKStride = 0;
    uint64_t mlaRopeKPageStride = 0;
    AscendC::GlobalTensor<float> gKScaleHead;
    float qBlkScale = 1.0f;
#if defined(SOL_SAGE_LEAN_SYNC) && SOL_SAGE_LEAN_SYNC
    float staticKScale_[256];
    bool useStaticKScale_ = false;
#endif
    AscendC::LocalTensor<ElementB> l1VPrefetchTensor;
    AscendC::GlobalTensor<ElementB> gVPrefetch;
    uint32_t vPrefetchRows = 0U;
    uint32_t vPrefetchStride = 0U;
    bool hasVPrefetch = false;
};

} // namespace Catlass::Gemm::Block

#endif
