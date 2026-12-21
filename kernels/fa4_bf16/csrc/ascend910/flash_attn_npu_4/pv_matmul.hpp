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

#ifndef CATLASS_GEMM_BLOCK_MMAD_PV_HPP_T
#define CATLASS_GEMM_BLOCK_MMAD_PV_HPP_T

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

namespace Catlass::Gemm::Block {

template <bool PAGED_CACHE_FLAG_, bool ENABLE_UNIT_FLAG_, class L1TileShape_, class L0TileShape_, class AType_,
          class BType_, class CType_, class BiasType_, class TileCopy_, class TileMmad_>
struct BlockMmad<MmadAtlasA2FAIPVT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>, L1TileShape_, L0TileShape_, AType_, BType_,
                 CType_, BiasType_, TileCopy_, TileMmad_> {
  public:
    // Type Aliases
    using DispatchPolicy = MmadAtlasA2FAIPVT<PAGED_CACHE_FLAG_, ENABLE_UNIT_FLAG_>;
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
    static constexpr uint32_t LOAB_BLOCK = 1;
    static constexpr uint32_t COORD_DIM0 = 0;
    static constexpr uint32_t COORD_DIM1 = 1;
    static constexpr uint32_t COORD_DIM2 = 2;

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

    __aicore__ inline void SetRowSumOut(AscendC::GlobalTensor<ElementC> gRowSumIn)
    {
        gRowSumOut = gRowSumIn;
    }

    __aicore__ inline AscendC::LocalTensor<ElementB> GetL1VBase() const
    {
        return l1BTensor;
    }

    __aicore__ inline void SetVChunk0Prefetched(bool prefetched)
    {
        vChunk0Prefetched_ = prefetched;
    }

    __aicore__ inline void SetVPrefetchedBF16(bool p0, bool p1 = false)
    {
        vPrefetched0_ = p0;
        vPrefetched1_ = p1;
    }

    __aicore__ inline void issueVChunk(AscendC::GlobalTensor<ElementB>& gB, const LayoutB& layoutB, uint64_t vBaseOff,
                                       uint32_t stackSeqTile, uint32_t embed, uint32_t strideKV, uint32_t c)
    {
        const uint32_t vStart = c * 512U;
        const uint32_t vAct = (vStart + 512U <= stackSeqTile) ? 512U : (stackSeqTile - vStart);
        const uint32_t vPad = RoundUp(vAct, 32U);
        const uint32_t ev = EVENT_ID4 + c;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev);
        copyGmToL1B(l1BTensor[c * 65536U], gB[vBaseOff + static_cast<uint64_t>(vStart) * strideKV],
                    LayoutBInL1::template MakeLayout<ElementB>(vPad, embed),
                    layoutB.GetTileLayout(MakeCoord(vAct, embed)));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev);
    }

#if defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T024_PV_V4CHUNK
    template <bool P512>
    __aicore__ inline void IssuePVPanel(AscendC::GlobalTensor<ElementA> gA, const LayoutA& layoutA, uint32_t panel,
                                        uint32_t slot, uint32_t rows, uint32_t stack, bool tile256P)
    {
        const uint32_t col = panel * (P512 ? 512U : 256U);
        const uint32_t width = P512 ? 512U : RoundUp(AscendC::Std::min(stack - col, 256U), 32U);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        if constexpr (P512) {
#if defined(SOL_V3_PV_P512) && SOL_V3_PV_P512
            copyGmToL1A(l1P512Tensor[slot * 65536U], gA[layoutA.GetOffset(MakeCoord(0U, col))],
                        LayoutAInL1::template MakeLayout<ElementA>(rows, width),
                        layoutA.GetTileLayout(MakeCoord(rows, width)));
#endif
        } else if (tile256P) {
            copyGmToL1A(l1ATensor[slot], gA[panel * (128U * 256U)],
                        LayoutAInL1::template MakeLayout<ElementA>(rows, width), LayoutA(rows, width, width));
        } else {
            copyGmToL1A(l1ATensor[slot], gA[layoutA.GetOffset(MakeCoord(0U, col))],
                        LayoutAInL1::template MakeLayout<ElementA>(rows, width),
                        layoutA.GetTileLayout(MakeCoord(rows, width)));
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }

    __aicore__ inline uint32_t PVWidth(uint32_t i, uint32_t stack) const
    {
        return RoundUp(AscendC::Std::min(stack - i * 256U, 256U), 32U);
    }

    __aicore__ inline void IssuePVVToL0(uint32_t i, uint32_t abSlot, uint32_t stack, uint32_t kTiles)
    {
        const uint32_t chunk = i >> 1U;
        const bool first = (i & 1U) == 0U;
        const uint32_t vPad = RoundUp(AscendC::Std::min(stack - chunk * 512U, 512U), 32U);
        const auto l1Layout = LayoutBInL1::template MakeLayout<ElementB>(vPad, 128U);
        const auto l0Layout = LayoutBInL0::template MakeLayout<ElementB>(PVWidth(i, stack), 128U);
        auto vTile = l1BTensor[chunk * 65536U + (first ? 0U : l1Layout.GetOffset(MatrixCoord{256U, 0U}))];
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
        if (first) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4 + chunk);
        }
        copyL1ToL0B(l0BTensor[abSlot], vTile, l0Layout, l1Layout);
        if (!first || i + 1U == kTiles) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4 + chunk);
        }
    }

    template <bool P512>
    __aicore__ inline void IssuePVPToL0(uint32_t i, uint32_t pSlot, uint32_t abSlot, uint32_t rows, uint32_t stack)
    {
        const uint32_t width = PVWidth(i, stack);
        const auto l1Layout = LayoutAInL1::template MakeLayout<ElementA>(rows, width);
        const auto l0Layout = LayoutAInL0::template MakeLayout<ElementA>(rows, width);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot);
        if constexpr (P512) {
#if defined(SOL_V3_PV_P512) && SOL_V3_PV_P512
            const uint32_t half = i & 1U;
            if (half == 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);
            }
            copyL1ToL0A(l0ATensor[abSlot], l1P512Tensor[pSlot * 65536U + half * 32768U], l0Layout, l1Layout);
            if (half != 0U) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);
            }
#endif
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);
            copyL1ToL0A(l0ATensor[abSlot], l1ATensor[pSlot], l0Layout, l1Layout);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(abSlot);
    }

    template <bool P512>
    __aicore__ inline void RunPVOverlapped(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                                          AscendC::GlobalTensor<ElementC> gC, const LayoutA& layoutA,
                                          const LayoutB& layoutB, const LayoutC& layoutC, uint32_t rows, uint32_t stack,
                                          uint32_t nIdx, Arch::CrossCoreFlag softmaxFlag, bool firstSegment)
    {
        const uint32_t kTiles = CeilDiv(stack, 256U);
        const uint32_t vChunks = CeilDiv(stack, 512U);
        const uint32_t pPanels = P512 ? vChunks : kTiles;
        const uint64_t vBase = static_cast<uint64_t>(nIdx) * 2048U * 128U;
        const uint32_t c = pingPongState->l0CPingPongFlag;
        const uint32_t p = pingPongState->l1PingPongFlag;
        const uint32_t ab = pingPongState->l0ABPingPongFlag;
        pingPongState->l0CPingPongFlag = 1U - c;
        pingPongState->l1PingPongFlag = (p + pPanels) & 1U;
        pingPongState->l0ABPingPongFlag = (ab + kTiles) & 1U;
#if T024_GP_TILE256
        const bool tile256P = !P512 && stack == 2048U && rows >= 18U;
#else
        constexpr bool tile256P = false;
#endif
        if (!vChunk0Prefetched_) {
            issueVChunk(gB, layoutB, vBase, stack, 128U, 128U, 0U);
        }
        if (vChunks > 1U) {
            issueVChunk(gB, layoutB, vBase, stack, 128U, 128U, 1U);
        }
        // V has no producer on AIV. Stage its first half before waiting for P.
        IssuePVVToL0(0U, ab, stack, kTiles);
#if T019_XRAY_STAGE != 2
        if (firstSegment) {
            Arch::CrossCoreWaitFlag(softmaxFlag);
        }
#endif
        IssuePVPanel<P512>(gA, layoutA, 0U, p, rows, stack, tile256P);
        IssuePVPToL0<P512>(0U, p, ab, rows, stack);
        if (pPanels > 1U) {
            IssuePVPanel<P512>(gA, layoutA, 1U, 1U - p, rows, stack, tile256P);
        }

        const uint32_t mL0Align = RoundUp(rows, BLOCK_SIZE);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(c);
        for (uint32_t i = 0U; i < kTiles; ++i) {
            const uint32_t slot = (ab + i) & 1U;
            const uint32_t chunk = i >> 1U;
            if ((i & 1U) == 0U && chunk + 2U < vChunks) {
                issueVChunk(gB, layoutB, vBase, stack, 128U, 128U, chunk + 2U);
            }
            const uint32_t panel = P512 ? chunk : i;
            if ((!P512 || (i & 1U) != 0U) && panel + 2U < pPanels) {
                IssuePVPanel<P512>(gA, layoutA, panel + 2U, (p + panel + 2U) & 1U, rows, stack, tile256P);
            }
            if (i + 1U < kTiles) {
                const uint32_t nextPanel = P512 ? ((i + 1U) >> 1U) : i + 1U;
                IssuePVVToL0(i + 1U, 1U - slot, stack, kTiles);
                IssuePVPToL0<P512>(i + 1U, (p + nextPanel) & 1U, 1U - slot, rows, stack);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
#ifdef T021_PV_UF
            const uint8_t uf = (i + 1U == kTiles) ? 0b11 : 0b10;
#else
            constexpr uint8_t uf = 0U;
#endif
            tileMmad(l0CTensor[c], l0ATensor[slot], l0BTensor[slot], mL0Align, 128U, PVWidth(i, stack), i == 0U, uf);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot + 2U);
        }
#ifdef T021_PV_UF
        constexpr uint8_t fixUf = 0b11;
#else
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        constexpr uint8_t fixUf = 0U;
#endif
        copyL0CToGm(gC, l0CTensor[c], layoutC.GetTileLayout(MakeCoord(rows, 128U)),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(rows, 128U)), fixUf);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(c);
    }
#endif

    __aicore__ inline void LoadOnesToL1(AscendC::GlobalTensor<ElementB> gOnes)
    {
        if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
            LayoutBInL1 layoutOnesL1 = LayoutBInL1::template MakeLayout<ElementB>(128U, 32U);
            LayoutB layoutOnesGm(128U, 32U, 32U);
            copyGmToL1B(l1OnesTensor, gOnes, layoutOnesL1, layoutOnesGm);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
        }
    }

    template <class Resource>
    __aicore__ inline void init(Resource& resource, uint32_t nDyn, uint32_t kDyn, uint32_t KVStackLen = 512,
                                uint32_t l1BufAddrStart = 0, uint32_t vL1Stages = 0, uint32_t vSegLen = 0,
                                uint32_t vSliceWidth = 0)
    {
        maxKVStackLen = KVStackLen;
        // Allocate L1 memory space
        const uint32_t vBase = l1BufAddrStart + L1TileShape::M * kDyn * sizeof(ElementA) * STAGES;
        l1BTensor = resource.l1Buf.template GetBufferByByte<ElementB>(vBase);
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
        if constexpr (std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t>) {
            static_assert(ArchTag::L1_SIZE >= 524288U, "R116_KV_OUTER_PIN requires 512 KiB L1");
            r116L1VPin_ = resource.l1Buf.template GetBufferByByte<ElementB>(212992U);   // 208 KiB
            r116L1QP_[0] = resource.l1Buf.template GetBufferByByte<ElementA>(425984U);  // 416 KiB
            r116L1QP_[1] = resource.l1Buf.template GetBufferByByte<ElementA>(458752U);  // 448 KiB
            r116L1QP_[2] = resource.l1Buf.template GetBufferByByte<ElementA>(491520U);  // 480 KiB
        }
#endif
        if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
            // 256 x 32 int8 constant-1 tile at [400 KB, 408 KB), disjoint from Q/K/P/V [0, 344 KB).
            l1OnesTensor = resource.l1Buf.template GetBufferByByte<ElementB>(409600U);
        }
        // D>256 streams V through a dedicated multi-stage pool; vL1Stages==0
        // keeps the <=256 single resident buffer unchanged.
        l1VStages = (vL1Stages == 0U) ? 1U : vL1Stages;
        l1VSegLen = (vSegLen == 0U) ? KVStackLen : vSegLen;
        l1VSliceWidth = vSliceWidth;
#if defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T024_PV_V4CHUNK && \
    defined(SOL_V3_PV_P512) && SOL_V3_PV_P512
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t> &&
                      std::is_same_v<ElementB, int8_t> && T019_CUBE_ROWSUM == 0) {
            constexpr uint32_t poolBytes = 4U * 65536U + 2U * 65536U;
            static_assert(poolBytes <= ArchTag::L1_SIZE);
            p512Fits_ = KVStackLen == 2048U && kDyn == 256U && l1VStages == 1U &&
                        l1VSegLen == 2048U && vSliceWidth == 128U && vBase <= ArchTag::L1_SIZE - poolBytes;
            if (p512Fits_) {
                l1P512Tensor = resource.l1Buf.template GetBufferByByte<ElementA>(vBase + 4U * 65536U);
            }
        }
#endif
        for (uint32_t i = 0; i < STAGES; i++) {
#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC && defined(FA4_BF16_UNIFIED_256K_L1) && FA4_BF16_UNIFIED_256K_L1
            if constexpr (std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t>) {
                l1ATensor[i] = resource.l1Buf.template GetBufferByByte<ElementA>(i == 0U ? 65536U : 262144U);
                l1VTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(i == 0U ? 131072U : 327680U);
            } else
#endif
            {
                l1VTensor[i] = resource.l1Buf.template GetBufferByByte<ElementB>(vBase + i * l1VSegLen * l1VSliceWidth *
                                                                                             sizeof(ElementB));
                l1ATensor[i] = resource.l1Buf.template GetBufferByByte<ElementA>(l1BufAddrStart + L1TileShape::M * kDyn *
                                                                                                      sizeof(ElementA) * i);
            }
            l0ATensor[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_PINGPONG_BUF_SIZE * i);
            if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
                // Pack V L0B ping-pong into [0, 32 KB) (2 x 16 KB for K_L0=128, N=128) and keep ones_32 resident at [32 KB, 36 KB)!
                l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(16384U * i);
            } else {
                l0BTensor[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_PINGPONG_BUF_SIZE * i);
            }
            l0CTensor[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(L0C_PINGPONG_BUF_SIZE * i);
        }
        if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
            l0BOnesTensor = resource.l0BBuf.template GetBufferByByte<ElementB>(32768U);
        }
        l1NDynamic = nDyn;
        l1KDynamic = kDyn;
    }

    __aicore__ inline void resetBlockStart(uint32_t kvStart, uint32_t pagedBlockSize)
    {
        blockStartOffset = kvStart * maxKVStackLen % pagedBlockSize;
    }

    __aicore__ inline void getBlockShape(GemmCoord& actualShape, uint32_t& nowLen)
    {
        actualShape[COORD_DIM2] = nowLen;
    }

    __aicore__ inline void getKVOffset(uint64_t& kOffset, uint32_t nIdx, uint32_t& strideKV)
    {
        kOffset = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
    }

    __aicore__ inline void getKVOffset(AscendC::GlobalTensor<int32_t>& gBlockTable, uint64_t& kOffset,
                                       uint32_t blockStartOffset, uint32_t nowNIdx, uint32_t& strideKV,
                                       uint32_t& blockSize)
    {
        uint32_t blockTableId = gBlockTable.GetValue(nowNIdx);
        kOffset = static_cast<uint64_t>(blockTableId) * pageStride + static_cast<uint64_t>(blockStartOffset) * strideKV;
    }

    __aicore__ inline void setBlockParam(uint32_t stackSeqTile, uint32_t& blockStart, uint32_t& blockEnd,
                                         uint32_t& curBlockTotalNum, uint32_t blockSize)
    {
        if (stackSeqTile >= blockStart && blockSize != 0) {
            blockEnd =
                ((stackSeqTile - blockStart) % blockSize == 0) ? blockSize : (stackSeqTile - blockStart) % blockSize;
            curBlockTotalNum = (((stackSeqTile - blockStart) + blockSize - 1) / blockSize) + 1;
        } else {
            blockStart = stackSeqTile;
            blockEnd = stackSeqTile + blockStartOffset;
            curBlockTotalNum = 1;
        }
    }

    __aicore__ inline void updateBlockOffset(uint32_t nowLen, uint32_t& curBlockIdx, uint32_t blockSize)
    {
        if (blockStartOffset + nowLen == blockSize) {
            blockStartOffset = 0;
        } else {
            blockStartOffset += nowLen;
        }
        curBlockIdx++;
    }

#if defined(FA4_BF16_STATIC) && FA4_BF16_STATIC
    __aicore__ inline void IssueVBF16(AscendC::GlobalTensor<ElementB> v, uint32_t n, uint32_t chunk)
    {
        using E = AscendC::HardEvent;
        const uint32_t live = AscendC::Std::min(512U, n - chunk * 512U);
        const uint32_t ev = EVENT_ID4 + chunk;
        AscendC::WaitFlag<E::MTE1_MTE2>(ev);
        copyGmToL1B(l1VTensor[chunk], v[static_cast<uint64_t>(chunk) * 512U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(live, 128U),
                    LayoutB(live, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(ev);
    }

#if defined(V30_DUAL_Q) && V30_DUAL_Q
    __aicore__ inline void IssueV0HalfBF16(AscendC::GlobalTensor<ElementB> v, uint32_t part)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t D = 128U;
        constexpr uint32_t H = 256U;
        const uint32_t row = part * H;
        const auto full = LayoutBInL1::template MakeLayout<ElementB>(512U, D);
        if (part == 0U) {
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID4);
        }
        copyGmToL1B(l1VTensor[0][full.GetOffset(MakeCoord(row, 0U))], v[row * D],
                    full.GetTileLayout(MakeCoord(H, D)), LayoutB(H, D, D));
        AscendC::SetFlag<E::MTE2_MTE1>(part == 0U ? EVENT_ID4 : EVENT_ID6);
    }

    template <uint32_t Kstep, bool ConsumeVReady, bool ReleaseV>
    __aicore__ inline void StageVSharedBF16(uint32_t i, uint32_t n, bool splitV0 = false)
    {
        using E = AscendC::HardEvent;
        const uint32_t k0 = i * Kstep;
        const uint32_t chunk = k0 / 512U;
        const uint32_t within = k0 % 512U;
        const uint32_t cv = AscendC::Std::min(512U, n - chunk * 512U);
        const uint32_t live = AscendC::Std::min(Kstep, n - k0);
        const uint32_t b = i & 1U;
        const uint32_t ev = EVENT_ID4 + chunk;
        const auto v1 = LayoutBInL1::template MakeLayout<ElementB>(cv, 128U);
        AscendC::WaitFlag<E::M_MTE1>(2U + b);
        if constexpr (ConsumeVReady) {
            if (within == 0U) {
                AscendC::WaitFlag<E::MTE2_MTE1>(ev);
            } else if (splitV0 && chunk == 0U && within == 256U) {
                AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID6);
            }
        }
        copyL1ToL0B(l0BTensor[b], l1VTensor[chunk][v1.GetOffset(MakeCoord(within, 0U))],
                    LayoutBInL0::template MakeLayout<ElementB>(live, 128U), v1);
        if constexpr (ReleaseV) {
            if (within + live == cv) {
                AscendC::SetFlag<E::MTE1_MTE2>(ev);
            }
        }
    }


#ifndef R78_PV_SHARED_L0B
#define R78_PV_SHARED_L0B 0
#endif
#ifndef R78_PV_UF_EXPLICIT_SYNC
#define R78_PV_UF_EXPLICIT_SYNC 0
#endif
#if (R78_PV_SHARED_L0B != 0) && (R78_PV_SHARED_L0B != 4) && (R78_PV_SHARED_L0B != 8)
#error R78_PV_SHARED_L0B_must_be_0_4_or_8
#endif
#if (R78_PV_UF_EXPLICIT_SYNC != 0) && (R78_PV_UF_EXPLICIT_SYNC != 1)
#error R78_PV_UF_EXPLICIT_SYNC_must_be_0_or_1
#endif
#if R78_PV_UF_EXPLICIT_SYNC && (R78_PV_SHARED_L0B == 0)
#error R78_PV_UF_EXPLICIT_SYNC_requires_R78_PV_SHARED_L0B
#endif
#if (R78_PV_SHARED_L0B != 0) && defined(R63_PV_SPLIT_V0) && R63_PV_SPLIT_V0
#error R78_PV_SHARED_L0B_incompatible_with_R63_PV_SPLIT_V0
#endif
#if (R78_PV_SHARED_L0B != 0) && (!defined(FA4_BF16_PV_L0APP) || !FA4_BF16_PV_L0APP || !defined(FA4_BF16_UF) || !FA4_BF16_UF)
#error R78_PV_SHARED_L0B_requires_PV_L0APP_and_FA4_BF16_UF
#endif
#if !V30_DUAL_Q_EARLY_SM || V32_EARLY_PV || V30_SP_PANEL != 128 || !V45_KV_WEIGHTED_AUX || !V47_OPT_BNGM || !V46_AUX_MODE2_XTILE || (T019_XRAY_STAGE != 0 && T019_XRAY_STAGE != 2)
#error V40_requires_v38_DualQ_stage_0_or_2
#endif
#if R78_PV_SHARED_L0B != 0
    __aicore__ inline void IssueP128SlotBF16(AscendC::GlobalTensor<ElementA> p, uint32_t k, uint32_t slot)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
#if defined(R102_QK_M256) && R102_QK_M256
        copyGmToL1A(l1ATensor[slot], p[k * 32768U],
#else
        copyGmToL1A(l1ATensor[slot], p[k * 16384U],
#endif
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U),
                    LayoutA(128U, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    __aicore__ inline void StageP128SlotBF16(uint32_t slot)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(slot);
        AscendC::WaitFlag<E::MTE2_MTE1>(slot);
        copyL1ToL0A(l0ATensor[slot], l1ATensor[slot],
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        AscendC::SetFlag<E::MTE1_MTE2>(slot);
        AscendC::SetFlag<E::MTE1_M>(slot);
    }
#if defined(R98_PVR8_4SLOT) && R98_PVR8_4SLOT
    __aicore__ inline void IssueP128Slot4BF16(AscendC::GlobalTensor<ElementA> p, uint32_t k, uint32_t slot)
    {
        using E = AscendC::HardEvent;
        const uint32_t half = k & 1U;
        const uint32_t ev = half ? (EVENT_ID6 + slot) : slot;
        AscendC::WaitFlag<E::MTE1_MTE2>(ev);
#if defined(R102_QK_M256) && R102_QK_M256
        copyGmToL1A(l1ATensor[slot][half * 16384U], p[k * 32768U],
#else
        copyGmToL1A(l1ATensor[slot][half * 16384U], p[k * 16384U],
#endif
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U),
                    LayoutA(128U, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(ev);
    }

    __aicore__ inline void StageP128Slot4BF16(uint32_t slot, uint32_t k)
    {
        using E = AscendC::HardEvent;
        const uint32_t half = k & 1U;
        const uint32_t ev = half ? (EVENT_ID6 + slot) : slot;
        AscendC::WaitFlag<E::M_MTE1>(slot);
        AscendC::WaitFlag<E::MTE2_MTE1>(ev);
        copyL1ToL0A(l0ATensor[slot], l1ATensor[slot][half * 16384U],
                    LayoutAInL0::template MakeLayout<ElementA>(128U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, 128U));
        // Hold EV0/EV1 across k==6 until k==7 finishes reading upper 32 KiB [96K/288K), then release BOTH!
        if (k != 6U) {
            AscendC::SetFlag<E::MTE1_MTE2>(ev);
        }
        if (k == 7U) {
            AscendC::SetFlag<E::MTE1_MTE2>(slot);
        }
        AscendC::SetFlag<E::MTE1_M>(slot);
    }
#endif
#endif

#if defined(R107_PV_M256) && R107_PV_M256
#if R107_PV_M256 < 0 || R107_PV_M256 > 3
#error R107_PV_M256_must_be_0_1_2_or_3
#endif
#if !defined(R102_QK_M256) || !R102_QK_M256
#error R107_PV_M256_requires_R102_QK_M256
#endif
#if (R78_PV_SHARED_L0B != 8) || !defined(FA4_BF16_UF) || !FA4_BF16_UF || !defined(FA4_BF16_UNIFIED_256K_L1) || !FA4_BF16_UNIFIED_256K_L1
#error R107_PV_M256_requires_R78_8_UF_UNIFIED_256K_L1
#endif
    __aicore__ inline void IssueP256BF16(AscendC::GlobalTensor<ElementA> p0, uint32_t k, uint32_t slot)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
        copyGmToL1A(l1ATensor[slot], p0[k * 32768U],
                    LayoutAInL1::template MakeLayout<ElementA>(256U, 128U),
                    LayoutA(256U, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    __aicore__ inline void StageP256BF16(uint32_t slot)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_MTE1>(slot);
        copyL1ToL0A(l0ATensor[0], l1ATensor[slot],
                    LayoutAInL0::template MakeLayout<ElementA>(256U, 128U),
                    LayoutAInL1::template MakeLayout<ElementA>(256U, 128U));
        AscendC::SetFlag<E::MTE1_MTE2>(slot);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);
    }

    template <uint32_t QIdx>
    __aicore__ inline void StageP256HalfBF16(uint32_t l1Slot)
    {
        using E = AscendC::HardEvent;
        static_assert(QIdx == 0U || QIdx == 1U);
        const auto pL1 = LayoutAInL1::template MakeLayout<ElementA>(256U, 128U);
        const auto pL0 = LayoutAInL0::template MakeLayout<ElementA>(128U, 128U);
        AscendC::WaitFlag<E::M_MTE1>(QIdx);
        if constexpr (QIdx == 0U) {
            AscendC::WaitFlag<E::MTE2_MTE1>(l1Slot);
            copyL1ToL0A(l0ATensor[0], l1ATensor[l1Slot], pL0, pL1);
        } else {
            copyL1ToL0A(l0ATensor[1], l1ATensor[l1Slot][2048U], pL0, pL1);
            AscendC::SetFlag<E::MTE1_MTE2>(l1Slot);
        }
        AscendC::SetFlag<E::MTE1_M>(QIdx);
    }
#endif

    template <class QK, bool ConsumeV = true, bool ReleaseV = true>
    __aicore__ inline void RunPVPairSharedVBF16(
        AscendC::GlobalTensor<ElementA> p0, AscendC::GlobalTensor<ElementA> p1,
        AscendC::GlobalTensor<ElementB> v, AscendC::GlobalTensor<ElementC> o0,
        AscendC::GlobalTensor<ElementC> o1, Arch::CrossCoreFlag sm, bool warm,
        QK& qk, AscendC::GlobalTensor<typename QK::ElementB> keys, uint64_t next, uint32_t panels, bool atomicAdd = false)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t M = 128U, N = 1024U;
#if R78_PV_SHARED_L0B == 8
#if defined(R107_PV_M256) && (R107_PV_M256 == 1 || R107_PV_M256 == 3)
        // R107 PV M256x128x128 (P1=P-first MTE2, P3=V1-before-sm):
        // Single 64 KiB GM->L1 P[k] DMA (EV0/EV1 double-buffered in l1ATensor[0/1]),
        // single 64 KiB L1->L0A LoadData3Dv2 into full L0A[0..64K),
        // single 256x128x128 MMAD accumulating k=0..7 in full 128 KiB L0C[0..128K),
        // single 256x128 FP32 Fixpipe into contiguous o0|o1 at k==7!
        (void)p1;
        (void)o1;
        if (!warm) {
            IssueVBF16(v, N, 0U);
        }
        StageVSharedBF16<128U, true, true>(0U, N);
#if R107_PV_M256 == 3
        IssueVBF16(v, N, 1U);
#endif
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP256BF16(p0, 0U, 0U);
        IssueP256BF16(p0, 1U, 1U);
#if R107_PV_M256 == 1
        IssueVBF16(v, N, 1U);
#endif
        StageVSharedBF16<128U, true, true>(1U, N);
        StageP256BF16(0U);
        IssueP256BF16(p0, 2U, 0U);

        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t vb = k & 1U;
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
            tileMmad(l0CTensor[0], l0ATensor[0], l0BTensor[vb],
                     256U, 128U, 128U, k == 0U, k == 7U ? 0b11 : 0b10);
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::SetFlag<E::M_MTE1>(2U + vb);
            if (k == 7U) {
                copyL0CToGm(o0, l0CTensor[0], LayoutC(256U, 128U, 128U),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(256U, 128U)), 0b11);
                AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
                AscendC::SetFlag<E::FIX_M>(EVENT_ID1);
                AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
            }
            if (k + 1U < 8U) {
                const uint32_t nextSlot = (k + 1U) & 1U;
                StageP256BF16(nextSlot);
                if (k + 3U < 8U) {
                    IssueP256BF16(p0, k + 3U, nextSlot);
                } else if (k == 5U && next != 0ULL && 0U < panels) {
                    qk.IssueK256BF16(keys[next], 0U, N);
                } else if (k == 6U && next != 0ULL && 1U < panels) {
                    qk.IssueK256BF16(keys[next], 1U, N);
                }
            }
            if (k + 2U < 8U) {
                StageVSharedBF16<128U, true, true>(k + 2U, N);
            }
        }
#elif defined(R107_PV_M256) && (R107_PV_M256 == 2)
        // R107 P2 Zero-L0A-Stall Hybrid:
        // Single 64 KiB GM->L1 P[k] DMA (16 -> 8 P DMAs, P[0..1] ahead of V[1], nextK at k==5),
        // sliced Q0/Q1 out of zN(256,128) into double-buffered l0ATensor[0/1] for 100% MTE1/M overlap!
        (void)p1;
        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;
        if constexpr (ConsumeV) {
            if (!warm) {
                IssueVBF16(v, N, 0U);
            }
        }
        StageVSharedBF16<128U, ConsumeV, ReleaseV>(0U, N);
        AscendC::WaitFlag<E::FIX_M>(c0);
        AscendC::WaitFlag<E::FIX_M>(c1);
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP256BF16(p0, 0U, 0U);
        IssueP256BF16(p0, 1U, 1U);
        if constexpr (ConsumeV) {
            IssueVBF16(v, N, 1U);
        }
        StageP256HalfBF16<0U>(0U);
        StageVSharedBF16<128U, ConsumeV, ReleaseV>(1U, N);
        StageP256HalfBF16<1U>(0U);
        IssueP256BF16(p0, 2U, 0U);

        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t vb = k & 1U;
            const uint32_t nextSlot = (k + 1U) & 1U;
            AscendC::WaitFlag<E::MTE1_M>(0U);
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[vb],
                     M, M, M, k == 0U, k == 7U ? 0b11 : 0b10);
            AscendC::SetFlag<E::M_MTE1>(0U);
            if (k == 7U) {
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
                if (atomicAdd) {
                    AscendC::SetAtomicAdd<float>();
                }
#else
                (void)atomicAdd;
#endif
                copyL0CToGm(o0, l0CTensor[c0], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
                if (atomicAdd) {
                    AscendC::SetAtomicNone();
                }
#endif
                AscendC::SetFlag<E::FIX_M>(c0);
            }
            if (k + 1U < 8U) {
                StageP256HalfBF16<0U>(nextSlot);
            }

            AscendC::WaitFlag<E::MTE1_M>(1U);
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[vb],
                     M, M, M, k == 0U, k == 7U ? 0b11 : 0b10);
            AscendC::SetFlag<E::M_MTE1>(1U);
            AscendC::SetFlag<E::M_MTE1>(2U + vb);
            if (k == 7U) {
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
                if (atomicAdd) {
                    AscendC::SetAtomicAdd<float>();
                }
#endif
                copyL0CToGm(o1, l0CTensor[c1], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
                if (atomicAdd) {
                    AscendC::SetAtomicNone();
                }
#endif
                AscendC::SetFlag<E::FIX_M>(c1);
            }
            if (k + 2U < 8U) {
                StageVSharedBF16<128U, ConsumeV, ReleaseV>(k + 2U, N);
            }
            if (k + 1U < 8U) {
                StageP256HalfBF16<1U>(nextSlot);
                if (k + 3U < 8U) {
                    IssueP256BF16(p0, k + 3U, nextSlot);
                } else if (k == 5U && next != 0ULL && 0U < panels) {
                    qk.IssueK256BF16(keys[next], 0U, N);
                } else if (k == 6U && next != 0ULL && 1U < panels) {
                    qk.IssueK256BF16(keys[next], 1U, N);
                }
            }
        }
#elif defined(R98_PVR8_4SLOT) && R98_PVR8_4SLOT
        // R98 PV-R8-4Slot: 1x shared-L0B V (all 8 panels) + 2x double-buffered L1A per Q!
        // p0 ping-pongs [64K,96K) (EV0) & [96K,128K) (EV6); p1 ping-pongs [256K,288K) (EV1) & [288K,320K) (EV7).
        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;
        if (!warm) {
            IssueVBF16(v, N, 0U);
        }
        StageVSharedBF16<128U, true, true>(0U, N);
        IssueVBF16(v, N, 1U);
        AscendC::WaitFlag<E::FIX_M>(c0);
        AscendC::WaitFlag<E::FIX_M>(c1);
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP128Slot4BF16(p0, 0U, 0U);
        IssueP128Slot4BF16(p0, 1U, 0U);
        StageP128Slot4BF16(0U, 0U);
        StageVSharedBF16<128U, true, true>(1U, N);
#if !(defined(R98_LATE_SM) && R98_LATE_SM)
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP128Slot4BF16(p1, 0U, 1U);
        IssueP128Slot4BF16(p1, 1U, 1U);
        StageP128Slot4BF16(1U, 0U);
#endif

        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t vb = k & 1U;
            AscendC::WaitFlag<E::MTE1_M>(0U);
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[vb],
                     M, M, M, k == 0U, k == 7U ? 0b11 : 0b10);
            AscendC::SetFlag<E::M_MTE1>(0U);
#if defined(R98_LATE_SM) && R98_LATE_SM
            if (k == 0U) {
#if T019_XRAY_STAGE == 0
                Arch::CrossCoreWaitFlag(sm);
#endif
                IssueP128Slot4BF16(p1, 0U, 1U);
                IssueP128Slot4BF16(p1, 1U, 1U);
                StageP128Slot4BF16(1U, 0U);
            }
#endif
            if (k == 7U) {
                copyL0CToGm(o0, l0CTensor[c0], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
                AscendC::SetFlag<E::FIX_M>(c0);
            }
            if (k + 1U < 8U) {
                StageP128Slot4BF16(0U, k + 1U);
            }
            if (k + 2U < 8U) {
                IssueP128Slot4BF16(p0, k + 2U, 0U);
            } else if (k == 6U && next != 0ULL && 0U < panels) {
                qk.IssueK256BF16(keys[next], 0U, N);
            }

            AscendC::WaitFlag<E::MTE1_M>(1U);
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[vb],
                     M, M, M, k == 0U, k == 7U ? 0b11 : 0b10);
            AscendC::SetFlag<E::M_MTE1>(1U);
            AscendC::SetFlag<E::M_MTE1>(2U + vb);
            if (k == 7U) {
                copyL0CToGm(o1, l0CTensor[c1], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
                AscendC::SetFlag<E::FIX_M>(c1);
            }
            if (k + 2U < 8U) {
                StageVSharedBF16<128U, true, true>(k + 2U, N);
            }
            if (k + 1U < 8U) {
                StageP128Slot4BF16(1U, k + 1U);
            }
            if (k + 2U < 8U) {
                IssueP128Slot4BF16(p1, k + 2U, 1U);
            } else if (k == 6U && next != 0ULL && 1U < panels) {
                qk.IssueK256BF16(keys[next], 1U, N);
            }
        }
#else
        // PV-R8: All 8 V panels (k=0..7) staged L1->L0B ONCE and consumed by both Q0 and Q1!
        // Preserves exact K=0..7 FP32 accumulation order per Q (strict bitwise 0-ULP).
        // Slot 0 (L1A[0], L0A[0]) dedicated to p0[k]; Slot 1 (L1A[1], L0A[1]) dedicated to p1[k].
        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;
        if (!warm) {
            IssueVBF16(v, N, 0U);
        }
        StageVSharedBF16<128U, true, true>(0U, N);
        IssueVBF16(v, N, 1U);
        AscendC::WaitFlag<E::FIX_M>(c0);
        AscendC::WaitFlag<E::FIX_M>(c1);
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP128SlotBF16(p0, 0U, 0U);
        StageP128SlotBF16(0U);
        IssueP128SlotBF16(p0, 1U, 0U);
        StageVSharedBF16<128U, true, true>(1U, N);
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP128SlotBF16(p1, 0U, 1U);
        StageP128SlotBF16(1U);
        IssueP128SlotBF16(p1, 1U, 1U);

        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t vb = k & 1U;
            AscendC::WaitFlag<E::MTE1_M>(0U);
#if R78_PV_UF_EXPLICIT_SYNC
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[vb],
                     M, M, M, k == 0U, 0U);
#else
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[vb],
                     M, M, M, k == 0U, k == 7U ? 0b11 : 0b10);
#endif
            AscendC::SetFlag<E::M_MTE1>(0U);
            if (k == 7U) {
#if R78_PV_UF_EXPLICIT_SYNC
                AscendC::SetFlag<E::M_FIX>(c0);
                AscendC::WaitFlag<E::M_FIX>(c0);
                copyL0CToGm(o0, l0CTensor[c0], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0U);
#else
                copyL0CToGm(o0, l0CTensor[c0], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
#endif
                AscendC::SetFlag<E::FIX_M>(c0);
            }
            if (k + 1U < 8U) {
                StageP128SlotBF16(0U);
            }
            if (k + 2U < 8U) {
                IssueP128SlotBF16(p0, k + 2U, 0U);
            } else if (k == 6U && next != 0ULL && 0U < panels) {
                qk.IssueK256BF16(keys[next], 0U, N);
            }

            AscendC::WaitFlag<E::MTE1_M>(1U);
#if R78_PV_UF_EXPLICIT_SYNC
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[vb],
                     M, M, M, k == 0U, 0U);
#else
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[vb],
                     M, M, M, k == 0U, k == 7U ? 0b11 : 0b10);
#endif
            AscendC::SetFlag<E::M_MTE1>(1U);
            AscendC::SetFlag<E::M_MTE1>(2U + vb);
            if (k == 7U) {
#if R78_PV_UF_EXPLICIT_SYNC
                AscendC::SetFlag<E::M_FIX>(c1);
                AscendC::WaitFlag<E::M_FIX>(c1);
                copyL0CToGm(o1, l0CTensor[c1], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0U);
#else
                copyL0CToGm(o1, l0CTensor[c1], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
#endif
                AscendC::SetFlag<E::FIX_M>(c1);
            }
            if (k + 2U < 8U) {
                StageVSharedBF16<128U, true, true>(k + 2U, N);
            }
            if (k + 1U < 8U) {
                StageP128SlotBF16(1U);
            }
            if (k + 2U < 8U) {
                IssueP128SlotBF16(p1, k + 2U, 1U);
            } else if (k == 6U && next != 0ULL && 1U < panels) {
                qk.IssueK256BF16(keys[next], 1U, N);
            }
        }
#endif
#elif R78_PV_SHARED_L0B == 4
        // PV-R4: Phase 1 Q0 k=0..2 BEFORE waiting 2nd sm at k==2 (then Q0 k=3),
        // Phase 2 Q1 k=0..3 (releases V[0..512) at k=3), Phase 3 k=4..7 shared-L0B V for Q0 & Q1!
        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;
        if (!warm) {
            IssueVBF16(v, N, 0U);
        }
        StageVSharedBF16<128U, true, false>(0U, N);
#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssueP128SlotBF16(p0, 0U, 0U);
        IssueP128SlotBF16(p0, 1U, 1U);
        IssueVBF16(v, N, 1U);
        StageP128SlotBF16(0U);
        IssueP128SlotBF16(p0, 2U, 0U);
        StageVSharedBF16<128U, true, false>(1U, N);
        StageP128SlotBF16(1U);
        IssueP128SlotBF16(p0, 3U, 1U);
        AscendC::WaitFlag<E::FIX_M>(c0);

        // Phase 1: Q0 k = 0..3 (l0C[c0] stays open for Phase 3; 2nd sm waited at k == 2)
        for (uint32_t k = 0U; k < 4U; ++k) {
            const uint32_t b = k & 1U;
            AscendC::WaitFlag<E::MTE1_M>(b);
#if R78_PV_UF_EXPLICIT_SYNC
            tileMmad(l0CTensor[c0], l0ATensor[b], l0BTensor[b],
                     M, M, M, k == 0U, 0U);
#else
            tileMmad(l0CTensor[c0], l0ATensor[b], l0BTensor[b],
                     M, M, M, k == 0U, 0b10);
#endif
            AscendC::SetFlag<E::M_MTE1>(b);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            if (k < 2U) {
                StageVSharedBF16<128U, true, false>(k + 2U, N);
                StageP128SlotBF16(b);
            } else if (k == 2U) {
                StageVSharedBF16<128U, false, false>(0U, N);
#if T019_XRAY_STAGE == 0
                Arch::CrossCoreWaitFlag(sm);
#endif
                IssueP128SlotBF16(p1, 0U, 0U);
                StageP128SlotBF16(0U);
                IssueP128SlotBF16(p1, 2U, 0U);
            } else {
                StageVSharedBF16<128U, false, false>(1U, N);
                IssueP128SlotBF16(p1, 1U, 1U);
                StageP128SlotBF16(1U);
                IssueP128SlotBF16(p1, 3U, 1U);
            }
        }

        // Phase 2: Q1 k = 0..3 (l0C[c1] stays open for Phase 3; releases l1V[0] when V[3] staged!)
        AscendC::WaitFlag<E::FIX_M>(c1);
        for (uint32_t k = 0U; k < 4U; ++k) {
            const uint32_t b = k & 1U;
            AscendC::WaitFlag<E::MTE1_M>(b);
#if R78_PV_UF_EXPLICIT_SYNC
            tileMmad(l0CTensor[c1], l0ATensor[b], l0BTensor[b],
                     M, M, M, k == 0U, 0U);
#else
            tileMmad(l0CTensor[c1], l0ATensor[b], l0BTensor[b],
                     M, M, M, k == 0U, 0b10);
#endif
            AscendC::SetFlag<E::M_MTE1>(b);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            if (k < 2U) {
                StageVSharedBF16<128U, false, true>(k + 2U, N);
                StageP128SlotBF16(b);
            } else if (k == 2U) {
                StageVSharedBF16<128U, true, true>(4U, N);
                IssueP128SlotBF16(p0, 4U, 0U);
                StageP128SlotBF16(0U);
                IssueP128SlotBF16(p0, 5U, 0U);
            } else {
                StageVSharedBF16<128U, true, true>(5U, N);
                IssueP128SlotBF16(p1, 4U, 1U);
                StageP128SlotBF16(1U);
                IssueP128SlotBF16(p1, 5U, 1U);
            }
        }

        // Phase 3: Shared-L0B V for k = 4..7 (V[4..7] staged ONCE for both Q0 and Q1!)
        for (uint32_t k = 4U; k < 8U; ++k) {
            const uint32_t vb = k & 1U;
            AscendC::WaitFlag<E::MTE1_M>(0U);
#if R78_PV_UF_EXPLICIT_SYNC
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[vb],
                     M, M, M, false, 0U);
#else
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[vb],
                     M, M, M, false, k == 7U ? 0b11 : 0b10);
#endif
            AscendC::SetFlag<E::M_MTE1>(0U);
            if (k == 7U) {
#if R78_PV_UF_EXPLICIT_SYNC
                AscendC::SetFlag<E::M_FIX>(c0);
                AscendC::WaitFlag<E::M_FIX>(c0);
                copyL0CToGm(o0, l0CTensor[c0], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0U);
#else
                copyL0CToGm(o0, l0CTensor[c0], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
#endif
                AscendC::SetFlag<E::FIX_M>(c0);
            }
            if (k + 1U < 8U) {
                StageP128SlotBF16(0U);
            }
            if (k + 2U < 8U) {
                IssueP128SlotBF16(p0, k + 2U, 0U);
            } else if (k == 6U && next != 0ULL && 0U < panels) {
                qk.IssueK256BF16(keys[next], 0U, N);
            }

            AscendC::WaitFlag<E::MTE1_M>(1U);
#if R78_PV_UF_EXPLICIT_SYNC
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[vb],
                     M, M, M, false, 0U);
#else
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[vb],
                     M, M, M, false, k == 7U ? 0b11 : 0b10);
#endif
            AscendC::SetFlag<E::M_MTE1>(1U);
            AscendC::SetFlag<E::M_MTE1>(2U + vb);
            if (k == 7U) {
#if R78_PV_UF_EXPLICIT_SYNC
                AscendC::SetFlag<E::M_FIX>(c1);
                AscendC::WaitFlag<E::M_FIX>(c1);
                copyL0CToGm(o1, l0CTensor[c1], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0U);
#else
                copyL0CToGm(o1, l0CTensor[c1], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
#endif
                AscendC::SetFlag<E::FIX_M>(c1);
            }
            if (k + 2U < 8U) {
                StageVSharedBF16<128U, true, true>(k + 2U, N);
            }
            if (k + 1U < 8U) {
                StageP128SlotBF16(1U);
            }
            if (k + 2U < 8U) {
                IssueP128SlotBF16(p1, k + 2U, 1U);
            } else if (k == 6U && next != 0ULL && 1U < panels) {
                qk.IssueK256BF16(keys[next], 1U, N);
            }
        }
#else
#if defined(R63_PV_SPLIT_V0) && R63_PV_SPLIT_V0
        const bool splitV0 = !warm;
#else
        constexpr bool splitV0 = false;
#endif
        if (splitV0) IssueV0HalfBF16(v, 0U);
        else if (!warm) IssueVBF16(v, N, 0U);
        StageVSharedBF16<128U, true, false>(0U, N, splitV0);

#if T019_XRAY_STAGE == 0
        Arch::CrossCoreWaitFlag(sm);
#endif
        IssuePBF16<128U>(p0, 0U, M, N);
        IssuePBF16<128U>(p0, 1U, M, N);
        if (splitV0) IssueV0HalfBF16(v, 1U);
        else IssueVBF16(v, N, 1U);
        StagePBF16<128U>(0U, M, N);
        if (!splitV0) {
            IssuePBF16<128U>(p0, 2U, M, N);
            StageVSharedBF16<128U, true, false>(1U, N);
            StagePBF16<128U>(1U, M, N);
            IssuePBF16<128U>(p0, 3U, M, N);
        }

        uint32_t c = 0U;
        for (uint32_t t = 0; t < 16U; ++t) {
            const uint32_t i = t & 7U, b = t & 1U;
            if (i == 0U) {
                c = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - c;
                AscendC::WaitFlag<E::FIX_M>(c);
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            tileMmad(l0CTensor[c], l0ATensor[b], l0BTensor[b],
                     M, M, M, i == 0U, i == 7U ? 0b11 : 0b10);
            AscendC::SetFlag<E::M_MTE1>(b);
            AscendC::SetFlag<E::M_MTE1>(2U + b);

            if (i == 7U) {
                auto dst = t == 7U ? o0 : o1;
                copyL0CToGm(dst, l0CTensor[c], LayoutC(M, M, M),
                            LayoutCInL0::MakeLayoutInL0C(MakeCoord(M, M)), 0b11);
                AscendC::SetFlag<E::FIX_M>(c);
            }
            if (splitV0 && t == 0U) {
                IssuePBF16<128U>(p0, 2U, M, N);
                StageVSharedBF16<128U, true, false>(1U, N, true);
                StagePBF16<128U>(1U, M, N);
                IssuePBF16<128U>(p0, 3U, M, N);
                IssueVBF16(v, N, 1U);
            }
            if (t < 14U) {
                const uint32_t j = (t + 2U) & 7U;
                if (t < 6U) StageVSharedBF16<128U, true, false>(j, N, splitV0);
                else StageVSharedBF16<128U, false, true>(j, N);
                StagePBF16<128U>(j, M, N);
                if (next != 0ULL && t >= 12U && (t - 12U) < panels) {
                    qk.IssueK256BF16(keys[next], t - 12U, N);
                }
            }
#if T019_XRAY_STAGE == 0
            if (t == 4U) Arch::CrossCoreWaitFlag(sm);
#endif
            if (t < 4U) IssuePBF16<128U>(p0, t + 4U, M, N);
            else if (t < 12U) IssuePBF16<128U>(p1, t - 4U, M, N);
        }
#endif
    }
    template <bool ConsumeVReady, bool ReleaseV, bool WaitSmReady>
    __aicore__ inline void RunPVSharedVBF16(AscendC::GlobalTensor<ElementA> p, AscendC::GlobalTensor<ElementB> v,
                                            AscendC::GlobalTensor<ElementC> out, uint32_t m, uint32_t n,
                                            Arch::CrossCoreFlag smReady)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        static_assert(FA4_BF16_PV_L0APP != 0 && FA4_BF16_UNIFIED_256K_L1 != 0 && FA4_BF16_UF != 0,
                      "RunPVSharedVBF16 requires PV_L0APP, UNIFIED_256K_L1, FA4_BF16_UF");
        constexpr bool useP128Direct = (V30_SP_PANEL == 128) || (V30_P256 == 0);
        const uint32_t nt = CeilDiv(n, 128U);
        const uint32_t nPanels = CeilDiv(n, 256U);
        const uint32_t mAlign = RoundUp(m, 16U);

        if constexpr (ConsumeVReady) {
            IssueVBF16(v, n, 0U);
        }
        StageVSharedBF16<128U, ConsumeVReady, ReleaseV>(0U, n);
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        if constexpr (WaitSmReady) {
            Arch::CrossCoreWaitFlag(smReady);
        } else {
            (void)smReady;
        }
#else
        (void)smReady;
#endif
        if constexpr (useP128Direct) {
            IssuePBF16<128U>(p, 0U, m, n);
            if (nt > 1U) {
                IssuePBF16<128U>(p, 1U, m, n);
            }
            if constexpr (ConsumeVReady) {
                if (n > 512U) {
                    IssueVBF16(v, n, 1U);
                }
            }
            StagePBF16<128U>(0U, m, n);
            if (nt > 2U) {
                IssuePBF16<128U>(p, 2U, m, n);
            }
            if (nt > 1U) {
                StageVSharedBF16<128U, ConsumeVReady, ReleaseV>(1U, n);
                StagePBF16<128U>(1U, m, n);
                if (nt > 3U) {
                    IssuePBF16<128U>(p, 3U, m, n);
                }
            }
        } else {
            IssueP256BF16(p, 0U, m, n);
            if (nPanels > 1U) {
                IssueP256BF16(p, 1U, m, n);
            }
            if constexpr (ConsumeVReady) {
                if (n > 512U) {
                    IssueVBF16(v, n, 1U);
                }
            }
            StageP256BF16(0U, nt, m, n);
            if (nt > 1U) {
                StageVSharedBF16<128U, ConsumeVReady, ReleaseV>(1U, n);
                StageP256BF16(1U, nt, m, n);
                if (nPanels > 2U) {
                    IssueP256BF16(p, 2U, m, n);
                }
            }
        }

        const uint32_t c = pingPongState->l0CPingPongFlag;
        pingPongState->l0CPingPongFlag = 1U - c;
        AscendC::WaitFlag<E::FIX_M>(c);
        for (uint32_t i = 0U; i < nt; ++i) {
            const uint32_t b = i & 1U;
            const uint32_t live = AscendC::Std::min(128U, n - i * 128U);
            AscendC::WaitFlag<E::MTE1_M>(b);
            const uint8_t uf = (i + 1U == nt) ? 0b11 : 0b10;
            tileMmad(l0CTensor[c], l0ATensor[b], l0BTensor[b], mAlign, 128U, live, i == 0U, uf);
            AscendC::SetFlag<E::M_MTE1>(b);
            AscendC::SetFlag<E::M_MTE1>(2U + b);
            if (i + 2U < nt) {
                StageVSharedBF16<128U, ConsumeVReady, ReleaseV>(i + 2U, n);
                if constexpr (useP128Direct) {
                    StagePBF16<128U>(i + 2U, m, n);
                    if (i + 4U < nt) {
                        IssuePBF16<128U>(p, i + 4U, m, n);
                    }
                } else {
                    StageP256BF16(i + 2U, nt, m, n);
                    if (((i + 2U) & 1U) == 1U) {
                        const uint32_t nextPanel = ((i + 2U) >> 1U) + 2U;
                        if (nextPanel < nPanels) {
                            IssueP256BF16(p, nextPanel, m, n);
                        }
                    }
                }
            }
        }
        copyL0CToGm(out, l0CTensor[c], LayoutC(m, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, 128U)), 0b11);
        AscendC::SetFlag<E::FIX_M>(c);
    }

#if defined(R103_TAIL_TURBO) && (R103_TAIL_TURBO >= 2)
#if defined(R100_OTMP_ALIAS) && R100_OTMP_ALIAS
#error R103_T2_packed_P1_overlaps_alias_O0
#endif
    __aicore__ __attribute__((noinline)) void RunPVShortTailPairBF16(
        AscendC::GlobalTensor<ElementA> p0, AscendC::GlobalTensor<ElementB> v,
        AscendC::GlobalTensor<ElementC> o0, AscendC::GlobalTensor<ElementC> o1,
        uint32_t cols, Arch::CrossCoreFlag smReady, bool atomicAdd = false)
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        static_assert(FA4_BF16_PV_L0APP != 0 && FA4_BF16_UNIFIED_256K_L1 != 0 && FA4_BF16_UF != 0,
                      "RunPVShortTailPairBF16 requires PV_L0APP, UNIFIED_256K_L1, FA4_BF16_UF");
        const uint32_t pitch = RoundUp(cols, 16U);
        const auto pL1Layout = LayoutAInL1::template MakeLayout<ElementA>(128U, cols);
        const auto pL0Layout = LayoutAInL0::template MakeLayout<ElementA>(128U, cols);
        const auto pGmLayout = LayoutA(128U, cols, pitch);

        // Load V(cols x 128) ONCE GM->L1V[0]->L0B[0] and share L0B[0] across Q0 and Q1!
        IssueVBF16(v, cols, 0U);
        StageVSharedBF16<128U, true, true>(0U, cols);

#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#else
        (void)smReady;
#endif
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
        copyGmToL1A(l1ATensor[0], p0, pL1Layout, pGmLayout);
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], l1ATensor[0], pL0Layout, pL1Layout);
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;
        AscendC::WaitFlag<E::FIX_M>(c0);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
        tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[0], 128U, 128U, cols, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        if (atomicAdd) {
            AscendC::SetAtomicAdd<float>();
        }
#else
        (void)atomicAdd;
#endif
        copyL0CToGm(o0, l0CTensor[c0], LayoutC(128U, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        if (atomicAdd) {
            AscendC::SetAtomicNone();
        }
#endif
        AscendC::SetFlag<E::FIX_M>(c0);

#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#endif
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
        copyGmToL1A(l1ATensor[1], p0[128U * pitch], pL1Layout, pGmLayout);
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID1);
        copyL1ToL0A(l0ATensor[1], l1ATensor[1], pL0Layout, pL1Layout);
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID1);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);

        AscendC::WaitFlag<E::FIX_M>(c1);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
        tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[0], 128U, 128U, cols, true, 0b11);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID2);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        if (atomicAdd) {
            AscendC::SetAtomicAdd<float>();
        }
#endif
        copyL0CToGm(o1, l0CTensor[c1], LayoutC(128U, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
#if defined(R111_FIXPIPE_ATOMIC_O) && R111_FIXPIPE_ATOMIC_O
        if (atomicAdd) {
            AscendC::SetAtomicNone();
        }
#endif
        AscendC::SetFlag<E::FIX_M>(c1);
    }

#if defined(R112_QUAD_Q) && R112_QUAD_Q
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE
    __aicore__ inline void LoadIlv2PPanelToL1(
        uint32_t l1Slot, AscendC::GlobalTensor<ElementA> pSrc, uint32_t rows, uint32_t w, uint32_t pitch)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::MTE1_MTE2>(l1Slot);
        copyGmToL1A(r116L1QP_[1U + l1Slot], pSrc,
                    LayoutAInL1::template MakeLayout<ElementA>(rows, w),
                    LayoutA(rows, w, pitch));
        AscendC::SetFlag<E::MTE2_MTE1>(l1Slot);
    }

    __aicore__ inline void LoadIlv2PPanelToL0(uint32_t l1Slot, uint32_t rows, uint32_t mRnd, uint32_t w)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<E::MTE2_MTE1>(l1Slot);
        copyL1ToL0A(l0ATensor[1], r116L1QP_[1U + l1Slot],
                    LayoutAInL0::template MakeLayout<ElementA>(mRnd, w),
                    LayoutAInL1::template MakeLayout<ElementA>(rows, w));
        AscendC::SetFlag<E::MTE1_MTE2>(l1Slot);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);
    }

    __aicore__ inline void LoadIlv2VPanelToL0(uint32_t panelIdx, uint32_t w, bool waitVPin, bool releaseVPin)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID5);
        if (waitVPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID5);
        }
        copyL1ToL0B(l0BTensor[1], r116L1VPin_[panelIdx * 16384U],
                    LayoutBInL0::template MakeLayout<ElementB>(w, 128U),
                    LayoutBInL1::template MakeLayout<ElementB>(w, 128U));
        if (releaseVPin) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID5);
        }
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID5);
    }

    __aicore__ inline void MmadIlv2PV(uint32_t mRnd, uint32_t w, bool isFirst, bool isLast = false)
    {
        using E = AscendC::HardEvent;
        if (isFirst) {
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        }
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID5);
#if defined(R117_ILV_UF) && (R117_ILV_UF >= 2)
        const uint8_t uf = isLast ? 0b11 : 0U;
#else
        (void)isLast;
        constexpr uint8_t uf = 0U;
#endif
        tileMmad(l0CTensor[0], l0ATensor[1], l0BTensor[1], mRnd, 128U, w, isFirst, uf);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID5);
    }

    __aicore__ inline void StoreIlv2OAtomic(AscendC::GlobalTensor<ElementC> oAcc, uint32_t rows)
    {
        using E = AscendC::HardEvent;
#if defined(R117_ILV_UF) && (R117_ILV_UF >= 2)
        AscendC::SetAtomicAdd<float>();
        copyL0CToGm(oAcc, l0CTensor[0], LayoutC(rows, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(rows, 128U)), 0b11);
        AscendC::SetAtomicNone();
        AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
#else
        AscendC::SetFlag<E::M_FIX>(EVENT_ID0);
        AscendC::WaitFlag<E::M_FIX>(EVENT_ID0);
        AscendC::SetAtomicAdd<float>();
        copyL0CToGm(oAcc, l0CTensor[0], LayoutC(rows, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(rows, 128U)), 0U);
        AscendC::SetAtomicNone();
        AscendC::SetFlag<E::FIX_M>(EVENT_ID0);
#endif
    }

    __aicore__ inline void LoadKvOuterVPinSeg832BF16(AscendC::GlobalTensor<ElementB> vSlice)
    {
        using E = AscendC::HardEvent;
        // Front segment {0, 6, 1} = 80 KiB -> EV5
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID5);
        copyGmToL1B(r116L1VPin_[0U * 16384U], vSlice[0ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U, 128U));
        copyGmToL1B(r116L1VPin_[6U * 16384U], vSlice[6ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(64U, 128U), LayoutB(64U, 128U, 128U));
        copyGmToL1B(r116L1VPin_[1U * 16384U], vSlice[1ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID5);
        // Back segment {2, 3, 4, 5} = 128 KiB -> EV7
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID7);
        copyGmToL1B(r116L1VPin_[2U * 16384U], vSlice[2ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U, 128U));
        copyGmToL1B(r116L1VPin_[3U * 16384U], vSlice[3ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U, 128U));
        copyGmToL1B(r116L1VPin_[4U * 16384U], vSlice[4ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U, 128U));
        copyGmToL1B(r116L1VPin_[5U * 16384U], vSlice[5ULL * 128U * 128U],
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U), LayoutB(128U, 128U, 128U));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID7);
    }

    __aicore__ inline void LoadIlv7VPanelToL0(
        uint32_t panelIdx, uint32_t w, bool waitFront, bool waitBack, bool releaseVPin, bool releaseBack)
    {
        using E = AscendC::HardEvent;
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID5);
        if (waitFront) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID5);
        }
        if (waitBack) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID7);
        }
        copyL1ToL0B(l0BTensor[1], r116L1VPin_[panelIdx * 16384U],
                    LayoutBInL0::template MakeLayout<ElementB>(w, 128U),
                    LayoutBInL1::template MakeLayout<ElementB>(w, 128U));
        if (releaseVPin) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID5);
            if (releaseBack) {
                AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID7);
            }
        }
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID5);
    }

    __aicore__ inline void MmadIlv7PV(
        uint32_t mRnd, uint32_t w, bool isFirst, bool isLast, bool reuseV, bool keepV)
    {
        using E = AscendC::HardEvent;
        if (isFirst) {
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        }
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
        if (!reuseV) {
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID5);
        }
#if defined(R117_ILV_UF) && (R117_ILV_UF >= 2)
        const uint8_t uf = isLast ? 0b11 : 0U;
#else
        (void)isLast;
        constexpr uint8_t uf = 0U;
#endif
        tileMmad(l0CTensor[0], l0ATensor[1], l0BTensor[1], mRnd, 128U, w, isFirst, uf);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        if (!keepV) {
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID5);
        }
    }
#endif

    __aicore__ inline void LoadKvOuterVPinBF16(AscendC::GlobalTensor<ElementB> vSlice, uint32_t myCols)
    {
        using E = AscendC::HardEvent;
        const uint32_t nPanels = CeilDiv(myCols, 128U);
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID5);
        for (uint32_t p = 0U; p < nPanels; ++p) {
            const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
            copyGmToL1B(r116L1VPin_[p * 16384U], vSlice[static_cast<uint64_t>(p * 128U) * 128U],
                        LayoutBInL1::template MakeLayout<ElementB>(w, 128U), LayoutB(w, 128U, 128U));
        }
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID5);
    }

    // R117_STABLE_PV: AtomicO=false writes private FP32 O (0 atomics!); StridedP=true reads row-in-place P16 (2x pitch)
    template <uint32_t P, uint32_t C0_BANK = 0U, bool AtomicO = true, bool StridedP = false>
    __aicore__ inline void KvOuterPV832Step(
        AscendC::GlobalTensor<ElementA>& pBase,
        AscendC::GlobalTensor<ElementC>& oAcc0, AscendC::GlobalTensor<ElementC>& oAcc1,
        bool releaseVPin, bool prefNextQ, AscendC::GlobalTensor<ElementA>& gNextQ)
    {
        using E = AscendC::HardEvent;
        constexpr uint32_t P_STRIDE = StridedP ? 65536U : 32768U;
        constexpr uint32_t P_SCALE = StridedP ? 2U : 1U;
        constexpr uint32_t B = P & 1U;
        constexpr uint32_t NB = 1U - B;
        constexpr uint32_t C1_BANK = 1U - C0_BANK;
        constexpr uint32_t W = (P == 6U) ? 64U : 128U;
        constexpr bool IS_FIRST = (P == 0U);
        constexpr bool IS_LAST = (P == 6U);
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
        constexpr uint8_t UF = 0U;
        constexpr uint8_t UF_FIX = 0U;
#else
        constexpr uint8_t UF = IS_LAST ? 0b11 : 0b10;
        constexpr uint8_t UF_FIX = 0b11;
#endif
        constexpr uint32_t P1_SLOT = (2U * P + 1U) % 3U;
        constexpr uint32_t NP0_SLOT = (2U * P + 2U) % 3U;
        constexpr uint32_t NP1_SLOT = (2U * P + 3U) % 3U;

        // 1. Q0 MMAD(P) fires IMMEDIATELY (0 wait on P1[P] L1->L0A or P0[P+1] GM->L1)!
#if defined(R117_QK256X64) && R117_QK256X64
        if constexpr (IS_FIRST) {
            AscendC::WaitFlag<E::FIX_M>(C0_BANK);
        }
#endif
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
        tileMmad(l0CTensor[C0_BANK], l0ATensor[0], l0BTensor[B], 128U, 128U, W, IS_FIRST, UF);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
        if constexpr (IS_LAST) {
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
            AscendC::SetFlag<E::M_FIX>(C0_BANK);
            AscendC::WaitFlag<E::M_FIX>(C0_BANK);
#endif
            if constexpr (AtomicO) {
                AscendC::SetAtomicAdd<float>();
            }
            copyL0CToGm(oAcc0, l0CTensor[C0_BANK], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), UF_FIX);
            if constexpr (AtomicO) {
                AscendC::SetAtomicNone();
            }
            AscendC::SetFlag<E::FIX_M>(C0_BANK);
        }

        // 2. Overlap P0[P+1] GM->L1 (TRUE 3-slot constexpr ring!) & P1[P] L1->L0A with Q0 MMAD(P)!
#if defined(R116_P6_EARLY_Q) && R116_P6_EARLY_Q
        if constexpr (P == 5U) {
            // Pack BOTH 16 KiB halves P0[6] & P1[6] into QP[0] ([416K,448K)) so QP[1..2] ([448K,512K)) free for next Q!
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            copyGmToL1A(r116L1QP_[0], pBase[6U * P_STRIDE],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 64U), LayoutA(128U, 64U, 64U * P_SCALE));
            copyGmToL1A(r116L1QP_[0][8192U], pBase[6U * P_STRIDE + 8192U * P_SCALE],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 64U), LayoutA(128U, 64U, 64U * P_SCALE));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
        } else if constexpr (!IS_LAST) {
            AscendC::WaitFlag<E::MTE1_MTE2>(NP0_SLOT);
            copyGmToL1A(r116L1QP_[NP0_SLOT], pBase[(P + 1U) * P_STRIDE],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 128U), LayoutA(128U, 128U, 128U * P_SCALE));
            AscendC::SetFlag<E::MTE2_MTE1>(NP0_SLOT);
        }
        if constexpr (IS_LAST) {
            // P1[6] was already loaded into QP[0][8192] & waited via EV0 in P==5 Step 4 -> consume & release EV0!
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            copyL1ToL0A(l0ATensor[1], r116L1QP_[0][8192U],
                        LayoutAInL0::template MakeLayout<ElementA>(128U, 64U),
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 64U));
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);
        } else {
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<E::MTE2_MTE1>(P1_SLOT);
            copyL1ToL0A(l0ATensor[1], r116L1QP_[P1_SLOT],
                        LayoutAInL0::template MakeLayout<ElementA>(128U, W),
                        LayoutAInL1::template MakeLayout<ElementA>(128U, W));
            AscendC::SetFlag<E::MTE1_MTE2>(P1_SLOT);
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);
        }
        if constexpr (P == 5U) {
            // P0[5] freed EV1 at P==4 and P1[5] just freed EV2 -> launch 64 KiB next Q DMA into QP[1..2] 768 cycles early!
            if (prefNextQ) {
                AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID2);
                copyGmToL1A(r116L1QP_[1], gNextQ,
                            LayoutAInL1::template MakeLayout<ElementA>(256U, 128U),
                            LayoutA(256U, 128U, 128U));
                AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);
            }
        }
#else
        if constexpr (!IS_LAST) {
            constexpr uint32_t NW = (P == 5U) ? 64U : 128U;
            constexpr uint32_t NPITCH = (P == 5U) ? 64U : 128U;
            AscendC::WaitFlag<E::MTE1_MTE2>(NP0_SLOT);
            copyGmToL1A(r116L1QP_[NP0_SLOT], pBase[(P + 1U) * P_STRIDE],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, NW), LayoutA(128U, NW, NPITCH * P_SCALE));
            AscendC::SetFlag<E::MTE2_MTE1>(NP0_SLOT);
        }
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::WaitFlag<E::MTE2_MTE1>(P1_SLOT);
        copyL1ToL0A(l0ATensor[1], r116L1QP_[P1_SLOT],
                    LayoutAInL0::template MakeLayout<ElementA>(128U, W),
                    LayoutAInL1::template MakeLayout<ElementA>(128U, W));
        AscendC::SetFlag<E::MTE1_MTE2>(P1_SLOT);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);

        // At P == 6: P1[6] just freed EV1 and P0[6] already freed EV0 -> prefetch next Q (64 KiB) hidden behind Q1 MMAD(6) + oAcc0/1!
        if constexpr (IS_LAST) {
            if (prefNextQ) {
                AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
                copyGmToL1A(r116L1QP_[0], gNextQ,
                            LayoutAInL1::template MakeLayout<ElementA>(256U, 128U),
                            LayoutA(256U, 128U, 128U));
                AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
            }
        }
#endif

        // 3. Q1 MMAD(P) fires IMMEDIATELY (0 wait on P0[P+1] GM->L1)!
#if defined(R117_QK256X64) && R117_QK256X64
        if constexpr (IS_FIRST) {
            // Defer WaitFlag<FIX_M>(C1_BANK) until AFTER Q0 MMAD(0) (512 cyc) to hide prev QK's last Fixpipe!
            AscendC::WaitFlag<E::FIX_M>(C1_BANK);
        }
#endif
        AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
        tileMmad(l0CTensor[C1_BANK], l0ATensor[1], l0BTensor[B], 128U, 128U, W, IS_FIRST, UF);
        AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
        AscendC::SetFlag<E::M_MTE1>(2U + B);
        if constexpr (IS_LAST) {
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
            AscendC::SetFlag<E::M_FIX>(C1_BANK);
            AscendC::WaitFlag<E::M_FIX>(C1_BANK);
#endif
            if constexpr (AtomicO) {
                AscendC::SetAtomicAdd<float>();
            }
            copyL0CToGm(oAcc1, l0CTensor[C1_BANK], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), UF_FIX);
            if constexpr (AtomicO) {
                AscendC::SetAtomicNone();
            }
            AscendC::SetFlag<E::FIX_M>(C1_BANK);
        }

        // 4. Overlap P1[P+1] GM->L1 + V[P+1] L1->L0B + P0[P+1] L1->L0A with Q1 MMAD(P)!
        if constexpr (!IS_LAST) {
            constexpr uint32_t NW = (P == 5U) ? 64U : 128U;
            constexpr uint32_t NPITCH = (P == 5U) ? 64U : 128U;
#if defined(R116_P6_EARLY_Q) && R116_P6_EARLY_Q
            if constexpr (P < 5U) {
                AscendC::WaitFlag<E::MTE1_MTE2>(NP1_SLOT);
                copyGmToL1A(r116L1QP_[NP1_SLOT], pBase[(P + 1U) * P_STRIDE + 128U * NPITCH * P_SCALE],
                            LayoutAInL1::template MakeLayout<ElementA>(128U, NW), LayoutA(128U, NW, NPITCH * P_SCALE));
                AscendC::SetFlag<E::MTE2_MTE1>(NP1_SLOT);
            }
#else
            AscendC::WaitFlag<E::MTE1_MTE2>(NP1_SLOT);
            copyGmToL1A(r116L1QP_[NP1_SLOT], pBase[(P + 1U) * P_STRIDE + 128U * NPITCH * P_SCALE],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, NW), LayoutA(128U, NW, NPITCH * P_SCALE));
            AscendC::SetFlag<E::MTE2_MTE1>(NP1_SLOT);
#endif

            AscendC::WaitFlag<E::M_MTE1>(2U + NB);
            copyL1ToL0B(l0BTensor[NB], r116L1VPin_[(P + 1U) * 16384U],
                        LayoutBInL0::template MakeLayout<ElementB>(NW, 128U),
                        LayoutBInL1::template MakeLayout<ElementB>(NW, 128U));
            if constexpr (P == 5U) {
                if (releaseVPin) {
                    AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID5);
                }
            }

            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_MTE1>(NP0_SLOT);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[NP0_SLOT],
                        LayoutAInL0::template MakeLayout<ElementA>(128U, NW),
                        LayoutAInL1::template MakeLayout<ElementA>(128U, NW));
#if defined(R116_P6_EARLY_Q) && R116_P6_EARLY_Q
            // At P==5, keep EV0 locked until P1[6] in QP[0][8192] is consumed at P==6 Step 2!
            if constexpr (P < 5U) {
                AscendC::SetFlag<E::MTE1_MTE2>(NP0_SLOT);
            }
#else
            AscendC::SetFlag<E::MTE1_MTE2>(NP0_SLOT);
#endif
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);
        }
    }

    template <bool AtomicO = true, bool StridedP = false>
    __aicore__ __attribute__((noinline)) void RunKvOuterPV832BF16(
        AscendC::GlobalTensor<ElementA> pBase,
        AscendC::GlobalTensor<ElementC> oAcc0, AscendC::GlobalTensor<ElementC> oAcc1,
        bool waitVPin, bool releaseVPin, bool prefNextQ,
        AscendC::GlobalTensor<ElementA> gNextQ, Arch::CrossCoreFlag& smReady
#if defined(R117_QK256X64) && R117_QK256X64
        , uint32_t& cBank
#endif
        )
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementC, float>);

        // V5 Fast832: TRUE 3-slot 32 KiB constexpr ring (ZERO dynamic WaitFlag switches, ZERO %3,
        // ZERO single-buffer stall!) + hidden 64 KiB nextQ prefetch at P==6!
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID2);
        if (waitVPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID5);
        }
        copyL1ToL0B(l0BTensor[0], r116L1VPin_[0],
                    LayoutBInL0::template MakeLayout<ElementB>(128U, 128U),
                    LayoutBInL1::template MakeLayout<ElementB>(128U, 128U));

#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#else
        (void)smReady;
#endif

        constexpr uint32_t P_SCALE = StridedP ? 2U : 1U;
        const auto pL1Full = LayoutAInL1::template MakeLayout<ElementA>(128U, 128U);
        const auto pL0Full = LayoutAInL0::template MakeLayout<ElementA>(128U, 128U);
        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
        copyGmToL1A(r116L1QP_[0], pBase[0U], pL1Full, LayoutA(128U, 128U, 128U * P_SCALE));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);

        AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
        copyGmToL1A(r116L1QP_[1], pBase[16384U * P_SCALE], pL1Full, LayoutA(128U, 128U, 128U * P_SCALE));
        AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);

        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
        copyL1ToL0A(l0ATensor[0], r116L1QP_[0], pL0Full, pL1Full);
        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
        AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

#if defined(R117_QK256X64) && R117_QK256X64
        // Q0 uses older C bank (cBank), Q1 uses newer C bank (1-cBank); oAcc0 releases before oAcc1 -> cBank unchanged!
        if (cBank == 0U) {
            KvOuterPV832Step<0U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<1U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<2U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<3U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<4U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<5U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<6U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        } else {
            KvOuterPV832Step<0U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<1U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<2U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<3U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<4U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<5U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
            KvOuterPV832Step<6U, 1U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        }
#else
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);

        KvOuterPV832Step<0U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        KvOuterPV832Step<1U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        KvOuterPV832Step<2U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        KvOuterPV832Step<3U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        KvOuterPV832Step<4U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        KvOuterPV832Step<5U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
        KvOuterPV832Step<6U, 0U, AtomicO, StridedP>(pBase, oAcc0, oAcc1, releaseVPin, prefNextQ, gNextQ);
#endif
    }

    template <bool AtomicO = true, bool StridedP = false>
    __aicore__ __attribute__((noinline)) void RunKvOuterPVBF16(
        AscendC::GlobalTensor<ElementA> pBase,
        AscendC::GlobalTensor<ElementC> oAcc0, AscendC::GlobalTensor<ElementC> oAcc1,
        uint32_t rows0, bool hasQ1, uint32_t myCols,
        bool waitVPin, bool releaseVPin, Arch::CrossCoreFlag& smReady
#if defined(R117_QK256X64) && R117_QK256X64
        , uint32_t& cBank
#endif
        )
    {
        using E = AscendC::HardEvent;
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementC, float>);
        const uint32_t nPanels = CeilDiv(myCols, 128U);

        // Wait V_pin ONCE on first PV of head (already completely hidden behind QK(0) + QK(1)!)
        const uint32_t w0 = AscendC::Std::min(128U, myCols);
        AscendC::WaitFlag<E::M_MTE1>(EVENT_ID2);
        if (waitVPin) {
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID5);
        }
        copyL1ToL0B(l0BTensor[0], r116L1VPin_[0],
                    LayoutBInL0::template MakeLayout<ElementB>(w0, 128U),
                    LayoutBInL1::template MakeLayout<ElementB>(w0, 128U));
        if (releaseVPin && nPanels == 1U) {
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID5);
        }

#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#else
        (void)smReady;
#endif

        constexpr uint32_t P_STRIDE = StridedP ? 65536U : 32768U;
        constexpr uint32_t P_SCALE = StridedP ? 2U : 1U;
        if (hasQ1) {
            // 3-stage ring l1QP[0..2] (EV0/1/2) for P0[p] & P1[p], sharing V[p] in L0B[p&1] across BOTH Q0 & Q1!
            const uint32_t pitch0 = ((w0 == 64U) ? 64U : 128U) * P_SCALE;
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            copyGmToL1A(r116L1QP_[0], pBase[0U],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, w0), LayoutA(128U, w0, pitch0));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);

            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
            copyGmToL1A(r116L1QP_[1], pBase[128U * pitch0],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, w0), LayoutA(128U, w0, pitch0));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);

            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[0],
                        LayoutAInL0::template MakeLayout<ElementA>(128U, w0),
                        LayoutAInL1::template MakeLayout<ElementA>(128U, w0));
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

#if defined(R117_QK256X64) && R117_QK256X64
            const uint32_t c0 = cBank;
            const uint32_t c1 = 1U - c0;
#else
            constexpr uint32_t c0 = 0U;
            constexpr uint32_t c1 = 1U;
            // Wait prev QK Fixpipe right before first MMAD!
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<E::FIX_M>(EVENT_ID1);
#endif

            for (uint32_t p = 0U; p < nPanels; ++p) {
                const uint32_t b = p & 1U;
                const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
                const bool isFirst = (p == 0U);
                const bool isLast = (p + 1U == nPanels);
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
                const uint8_t uf = 0U;
                constexpr uint8_t ufFix = 0U;
#else
                const uint8_t uf = isLast ? 0b11 : 0b10;
                constexpr uint8_t ufFix = 0b11;
#endif
                const uint32_t p1Slot = (2U * p + 1U) % 3U;

                // V3 Zero-Bubble Order: Q0 MMAD fires IMMEDIATELY (0 wait on P1[p] L1->L0A or P0[p+1] GM->L1)!
#if defined(R117_QK256X64) && R117_QK256X64
                if (isFirst) {
                    AscendC::WaitFlag<E::FIX_M>(c0);
                }
#endif
                AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
                tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[b], 128U, 128U, w, isFirst, uf);
                AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
                if (isLast) {
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
                    AscendC::SetFlag<E::M_FIX>(c0);
                    AscendC::WaitFlag<E::M_FIX>(c0);
#endif
                    if constexpr (AtomicO) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    copyL0CToGm(oAcc0, l0CTensor[c0], LayoutC(128U, 128U, 128U),
                                LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), ufFix);
                    if constexpr (AtomicO) {
                        AscendC::SetAtomicNone();
                    }
                    AscendC::SetFlag<E::FIX_M>(c0);
                }

                // Overlap P0[p+1] GM->L1 & P1[p] L1->L0A with Q0 MMAD!
                if (!isLast) {
                    const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                    const uint32_t nPitch = ((nw == 64U) ? 64U : 128U) * P_SCALE;
                    const uint32_t np0Slot = (2U * p + 2U) % 3U;
                    AscendC::WaitFlag<E::MTE1_MTE2>(np0Slot);
                    copyGmToL1A(r116L1QP_[np0Slot], pBase[(p + 1U) * P_STRIDE],
                                LayoutAInL1::template MakeLayout<ElementA>(128U, nw), LayoutA(128U, nw, nPitch));
                    AscendC::SetFlag<E::MTE2_MTE1>(np0Slot);
                }
                AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
                AscendC::WaitFlag<E::MTE2_MTE1>(p1Slot);
                copyL1ToL0A(l0ATensor[1], r116L1QP_[p1Slot],
                            LayoutAInL0::template MakeLayout<ElementA>(128U, w),
                            LayoutAInL1::template MakeLayout<ElementA>(128U, w));
                AscendC::SetFlag<E::MTE1_MTE2>(p1Slot);
                AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);

                // Q1 MMAD fires IMMEDIATELY (0 wait on P0[p+1] GM->L1)!
#if defined(R117_QK256X64) && R117_QK256X64
                if (isFirst) {
                    AscendC::WaitFlag<E::FIX_M>(c1);
                }
#endif
                AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
                tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[b], 128U, 128U, w, isFirst, uf);
                AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
                AscendC::SetFlag<E::M_MTE1>(2U + b);
                if (isLast) {
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
                    AscendC::SetFlag<E::M_FIX>(c1);
                    AscendC::WaitFlag<E::M_FIX>(c1);
#endif
                    if constexpr (AtomicO) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    copyL0CToGm(oAcc1, l0CTensor[c1], LayoutC(128U, 128U, 128U),
                                LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), ufFix);
                    if constexpr (AtomicO) {
                        AscendC::SetAtomicNone();
                    }
                    AscendC::SetFlag<E::FIX_M>(c1);
                }

                // Overlap P1[p+1] GM->L1 + V[p+1] L1->L0B + P0[p+1] L1->L0A with Q1 MMAD!
                if (!isLast) {
                    const uint32_t nb = 1U - b;
                    const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                    const uint32_t nPitch = ((nw == 64U) ? 64U : 128U) * P_SCALE;
                    const uint32_t np0Slot = (2U * p + 2U) % 3U;
                    const uint32_t np1Slot = (2U * p + 3U) % 3U;
                    AscendC::WaitFlag<E::MTE1_MTE2>(np1Slot);
                    copyGmToL1A(r116L1QP_[np1Slot], pBase[(p + 1U) * P_STRIDE + 128U * nPitch],
                                LayoutAInL1::template MakeLayout<ElementA>(128U, nw), LayoutA(128U, nw, nPitch));
                    AscendC::SetFlag<E::MTE2_MTE1>(np1Slot);

                    AscendC::WaitFlag<E::M_MTE1>(2U + nb);
                    copyL1ToL0B(l0BTensor[nb], r116L1VPin_[(p + 1U) * 16384U],
                                LayoutBInL0::template MakeLayout<ElementB>(nw, 128U),
                                LayoutBInL1::template MakeLayout<ElementB>(nw, 128U));
                    if (releaseVPin && (p + 2U == nPanels)) {
                        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID5);
                    }

                    AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
                    AscendC::WaitFlag<E::MTE2_MTE1>(np0Slot);
                    copyL1ToL0A(l0ATensor[0], r116L1QP_[np0Slot],
                                LayoutAInL0::template MakeLayout<ElementA>(128U, nw),
                                LayoutAInL1::template MakeLayout<ElementA>(128U, nw));
                    AscendC::SetFlag<E::MTE1_MTE2>(np0Slot);
                    AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);
                }
            }
        } else {
            // Single-Q tail (rows0 = 1..128, e.g., 42..120) — zero fallback, exact same pinned V!
            const uint32_t mRnd = RoundUp(rows0, 16U);
            const uint32_t pitch0 = ((w0 == 64U) ? 64U : 128U) * P_SCALE;
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            copyGmToL1A(r116L1QP_[0], pBase[0U],
                        LayoutAInL1::template MakeLayout<ElementA>(rows0, w0), LayoutA(rows0, w0, pitch0));
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], r116L1QP_[0],
                        LayoutAInL0::template MakeLayout<ElementA>(mRnd, w0),
                        LayoutAInL1::template MakeLayout<ElementA>(rows0, w0));
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

#if defined(R117_QK256X64) && R117_QK256X64
            const uint32_t c0 = cBank;
            cBank = 1U - c0;
#else
            constexpr uint32_t c0 = 0U;
#endif
            AscendC::WaitFlag<E::FIX_M>(c0);
            for (uint32_t p = 0U; p < nPanels; ++p) {
                const uint32_t b = p & 1U;
                const uint32_t w = AscendC::Std::min(128U, myCols - p * 128U);
                const bool isFirst = (p == 0U);
                const bool isLast = (p + 1U == nPanels);
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
                const uint8_t uf = 0U;
#else
                const uint8_t uf = isLast ? 0b11 : 0b10;
#endif
                if (!isLast) {
                    const uint32_t nb = 1U - b;
                    const uint32_t nw = AscendC::Std::min(128U, myCols - (p + 1U) * 128U);
                    const uint32_t nPitch = ((nw == 64U) ? 64U : 128U) * P_SCALE;
                    AscendC::WaitFlag<E::MTE1_MTE2>(nb);
                    copyGmToL1A(r116L1QP_[nb], pBase[(p + 1U) * P_STRIDE],
                                LayoutAInL1::template MakeLayout<ElementA>(rows0, nw), LayoutA(rows0, nw, nPitch));
                    AscendC::SetFlag<E::MTE2_MTE1>(nb);
                    AscendC::WaitFlag<E::M_MTE1>(2U + nb);
                    copyL1ToL0B(l0BTensor[nb], r116L1VPin_[(p + 1U) * 16384U],
                                LayoutBInL0::template MakeLayout<ElementB>(nw, 128U),
                                LayoutBInL1::template MakeLayout<ElementB>(nw, 128U));
                    if (releaseVPin && (p + 2U == nPanels)) {
                        AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID5);
                    }
                    AscendC::WaitFlag<E::M_MTE1>(nb);
                    AscendC::WaitFlag<E::MTE2_MTE1>(nb);
                    copyL1ToL0A(l0ATensor[nb], r116L1QP_[nb],
                                LayoutAInL0::template MakeLayout<ElementA>(mRnd, nw),
                                LayoutAInL1::template MakeLayout<ElementA>(rows0, nw));
                    AscendC::SetFlag<E::MTE1_MTE2>(nb);
                    AscendC::SetFlag<E::MTE1_M>(nb);
                }
                AscendC::WaitFlag<E::MTE1_M>(b);
                tileMmad(l0CTensor[c0], l0ATensor[b], l0BTensor[b], mRnd, 128U, w, isFirst, uf);
                AscendC::SetFlag<E::M_MTE1>(b);
                AscendC::SetFlag<E::M_MTE1>(2U + b);
            }
#if defined(R117_QK256X64) && R117_QK256X64 && defined(R117_EXPLICIT_CEVT) && R117_EXPLICIT_CEVT
            AscendC::SetFlag<E::M_FIX>(c0);
            AscendC::WaitFlag<E::M_FIX>(c0);
            constexpr uint8_t ufFixS = 0U;
#else
            constexpr uint8_t ufFixS = 0b11;
#endif
            if constexpr (AtomicO) {
                AscendC::SetAtomicAdd<float>();
            }
            copyL0CToGm(oAcc0, l0CTensor[c0], LayoutC(rows0, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rows0, 128U)), ufFixS);
            if constexpr (AtomicO) {
                AscendC::SetAtomicNone();
            }
            AscendC::SetFlag<E::FIX_M>(c0);
        }
    }
#endif

    __aicore__ __attribute__((noinline)) void RunPVShortTailQuadBF16(
        AscendC::GlobalTensor<ElementA> pB, AscendC::GlobalTensor<ElementA> pA,
        AscendC::GlobalTensor<ElementB> v,
        AscendC::GlobalTensor<ElementC> oB0, AscendC::GlobalTensor<ElementC> oB1,
        AscendC::GlobalTensor<ElementC> oA0, AscendC::GlobalTensor<ElementC> oA1,
        uint32_t cols, Arch::CrossCoreFlag smReady, bool atomicAdd)
    {
        using E = AscendC::HardEvent;
        const uint32_t pitch = RoundUp(cols, 16U);
        const auto pL1Layout = LayoutAInL1::template MakeLayout<ElementA>(128U, cols);
        const auto pL0Layout = LayoutAInL0::template MakeLayout<ElementA>(128U, cols);
        const auto pGmLayout = LayoutA(128U, cols, pitch);

        // Load V(cols x 128) ONCE GM->L1V[0]->L0B[0] and reuse across ALL 4 Q tiles (Q2, Q3, Q0, Q1)!
        IssueVBF16(v, cols, 0U);
        StageVSharedBF16<128U, true, true>(0U, cols);

        const uint32_t c0 = pingPongState->l0CPingPongFlag;
        const uint32_t c1 = 1U - c0;

        for (uint32_t half = 0U; half < 2U; ++half) {
            auto pBase = (half == 0U) ? pB : pA;
            auto o0 = (half == 0U) ? oB0 : oA0;
            auto o1 = (half == 0U) ? oB1 : oA1;

#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            Arch::CrossCoreWaitFlag(smReady);
#else
            (void)smReady;
#endif
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID0);
            copyGmToL1A(l1ATensor[0], pBase, pL1Layout, pGmLayout);
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID0);
            copyL1ToL0A(l0ATensor[0], l1ATensor[0], pL0Layout, pL1Layout);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID0);

            AscendC::WaitFlag<E::FIX_M>(c0);
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID0);
            tileMmad(l0CTensor[c0], l0ATensor[0], l0BTensor[0], 128U, 128U, cols, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID0);
            if (atomicAdd) { AscendC::SetAtomicAdd<float>(); }
            copyL0CToGm(o0, l0CTensor[c0], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            if (atomicAdd) { AscendC::SetAtomicNone(); }
            AscendC::SetFlag<E::FIX_M>(c0);

#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
            Arch::CrossCoreWaitFlag(smReady);
#endif
            AscendC::WaitFlag<E::MTE1_MTE2>(EVENT_ID1);
            copyGmToL1A(l1ATensor[1], pBase[128U * pitch], pL1Layout, pGmLayout);
            AscendC::SetFlag<E::MTE2_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<E::M_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<E::MTE2_MTE1>(EVENT_ID1);
            copyL1ToL0A(l0ATensor[1], l1ATensor[1], pL0Layout, pL1Layout);
            AscendC::SetFlag<E::MTE1_MTE2>(EVENT_ID1);
            AscendC::SetFlag<E::MTE1_M>(EVENT_ID1);

            AscendC::WaitFlag<E::FIX_M>(c1);
            AscendC::WaitFlag<E::MTE1_M>(EVENT_ID1);
            tileMmad(l0CTensor[c1], l0ATensor[1], l0BTensor[0], 128U, 128U, cols, true, 0b11);
            AscendC::SetFlag<E::M_MTE1>(EVENT_ID1);
            if (half == 1U) {
                AscendC::SetFlag<E::M_MTE1>(EVENT_ID2);
            }
            if (atomicAdd) { AscendC::SetAtomicAdd<float>(); }
            copyL0CToGm(o1, l0CTensor[c1], LayoutC(128U, 128U, 128U),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(128U, 128U)), 0b11);
            if (atomicAdd) { AscendC::SetAtomicNone(); }
            AscendC::SetFlag<E::FIX_M>(c1);
        }
    }
#endif
#endif
#endif

    template <uint32_t Kstep>
    __aicore__ inline void StageVBF16(uint32_t i, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t k0 = i * Kstep;
        const uint32_t chunk = k0 / 512U;
        const uint32_t within = k0 % 512U;
        const uint32_t cv = AscendC::Std::min(512U, n - chunk * 512U);
        const uint32_t live = AscendC::Std::min(Kstep, n - k0);
        const uint32_t b = i & 1U;
        const uint32_t ev = EVENT_ID4 + chunk;
        const auto v1 = LayoutBInL1::template MakeLayout<ElementB>(cv, 128U);
        AscendC::WaitFlag<E::M_MTE1>(2U + b);
        if (within == 0U) {
            AscendC::WaitFlag<E::MTE2_MTE1>(ev);
        }
        copyL1ToL0B(l0BTensor[b], l1VTensor[chunk][v1.GetOffset(MakeCoord(within, 0U))],
                    LayoutBInL0::template MakeLayout<ElementB>(live, 128U), v1);
        if (within + live == cv) {
            AscendC::SetFlag<E::MTE1_MTE2>(ev);
        }
    }

    template <uint32_t Kstep>
    __aicore__ inline void IssuePBF16(AscendC::GlobalTensor<ElementA> p, uint32_t i, uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t slot = i & 1U;
        const uint32_t k0 = i * Kstep;
        const uint32_t live = AscendC::Std::min(Kstep, n - k0);
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
#if defined(V30_SP_PANEL) && V30_SP_PANEL == 128
        if (Kstep == 128U && m == 128U && n == 1024U) {
            copyGmToL1A(l1ATensor[slot], p[i * 16384U],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 128U),
                        LayoutA(128U, 128U, 128U));
        } else {
            copyGmToL1A(l1ATensor[slot], p[k0],
                        LayoutAInL1::template MakeLayout<ElementA>(m, live),
                        LayoutA(m, live, MAX_KV_STACK_LEN));
        }
#else
        copyGmToL1A(l1ATensor[slot], p[k0],
                    LayoutAInL1::template MakeLayout<ElementA>(m, live),
                    LayoutA(m, live, MAX_KV_STACK_LEN));
#endif
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    template <uint32_t Kstep>
    __aicore__ inline void StagePBF16(uint32_t i, uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t b = i & 1U;
        const uint32_t live = AscendC::Std::min(Kstep, n - i * Kstep);
#if defined(FA4_BF16_PV_L0APP) && FA4_BF16_PV_L0APP
        if constexpr (Kstep == 128U) {
            AscendC::WaitFlag<E::M_MTE1>(b);
            AscendC::WaitFlag<E::MTE2_MTE1>(b);
            copyL1ToL0A(l0ATensor[b], l1ATensor[b],
                        LayoutAInL0::template MakeLayout<ElementA>(m, live),
                        LayoutAInL1::template MakeLayout<ElementA>(m, live));
            AscendC::SetFlag<E::MTE1_MTE2>(b);
            AscendC::SetFlag<E::MTE1_M>(b);
            return;
        }
#endif
        const uint32_t aev = (Kstep == 64U && b == 1U) ? EVENT_ID4 : EVENT_ID1;
        const uint32_t aoff = (Kstep == 64U) ? (b * 128U * 64U) : 0U;
        AscendC::WaitFlag<E::M_MTE1>(aev);
        AscendC::WaitFlag<E::MTE2_MTE1>(b);
        copyL1ToL0A(l0ATensor[1][aoff], l1ATensor[b],
                    LayoutAInL0::template MakeLayout<ElementA>(m, live),
                    LayoutAInL1::template MakeLayout<ElementA>(m, live));
        AscendC::SetFlag<E::MTE1_MTE2>(b);
        AscendC::SetFlag<E::MTE1_M>(b);
    }

    __aicore__ inline void IssueP128BF16(AscendC::GlobalTensor<ElementA> p, uint32_t panel, uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t slot = panel & 1U;
        const uint32_t k0 = panel * 128U;
        const uint32_t pW = AscendC::Std::min(128U, n - k0);
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
#if defined(V30_SP_PANEL) && V30_SP_PANEL == 256
        if (m == 128U && n == 1024U) {
            copyGmToL1A(l1ATensor[slot], p[panel * 32768U],
                        LayoutAInL1::template MakeLayout<ElementA>(128U, 256U),
                        LayoutA(128U, 256U, 256U));
        } else {
            copyGmToL1A(l1ATensor[slot], p[k0],
                        LayoutAInL1::template MakeLayout<ElementA>(m, pW),
                        LayoutA(m, pW, MAX_KV_STACK_LEN));
        }
#elif defined(V30_SP_PANEL) && V30_SP_PANEL == 128
        if (m == 128U && n == 1024U) {
            const auto halfL1 = LayoutAInL1::template MakeLayout<ElementA>(128U, 128U);
            copyGmToL1A(l1ATensor[slot], p[(panel * 2U) * 16384U], halfL1, LayoutA(128U, 128U, 128U));
            copyGmToL1A(l1ATensor[slot][16384U], p[(panel * 2U + 1U) * 16384U], halfL1, LayoutA(128U, 128U, 128U));
        } else {
            copyGmToL1A(l1ATensor[slot], p[k0],
                        LayoutAInL1::template MakeLayout<ElementA>(m, pW),
                        LayoutA(m, pW, MAX_KV_STACK_LEN));
        }
#else
        copyGmToL1A(l1ATensor[slot], p[k0],
                    LayoutAInL1::template MakeLayout<ElementA>(m, pW),
                    LayoutA(m, pW, MAX_KV_STACK_LEN));
#endif
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    __aicore__ inline void StageP128BF16(uint32_t i, uint32_t nt, uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t panel = i >> 1U;
        const uint32_t pSlot = panel & 1U;
        const uint32_t half = i & 1U;
        const uint32_t aev = (half == 1U) ? EVENT_ID4 : EVENT_ID1;
        const uint32_t aoff = half * 128U * 64U;
        const uint32_t pW = AscendC::Std::min(128U, n - panel * 128U);
        const uint32_t live = AscendC::Std::min(64U, n - i * 64U);
        const auto pL1 = LayoutAInL1::template MakeLayout<ElementA>(m, pW);
        const uint32_t srcOff = (half == 0U) ? 0U : static_cast<uint32_t>(pL1.GetOffset(MakeCoord(0U, 64U)));
        AscendC::WaitFlag<E::M_MTE1>(aev);
        if (half == 0U) {
            AscendC::WaitFlag<E::MTE2_MTE1>(pSlot);
        }
        copyL1ToL0A(l0ATensor[1][aoff], l1ATensor[pSlot][srcOff],
                    LayoutAInL0::template MakeLayout<ElementA>(m, live), pL1);
        if (half == 1U || i + 1U == nt) {
            AscendC::SetFlag<E::MTE1_MTE2>(pSlot);
        }
        AscendC::SetFlag<E::MTE1_M>(half);
    }

    __aicore__ inline void IssueP256BF16(AscendC::GlobalTensor<ElementA> p, uint32_t panel, uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t slot = panel & 1U;
        const uint32_t k0 = panel * 256U;
        const uint32_t pW = AscendC::Std::min(256U, n - k0);
        AscendC::WaitFlag<E::MTE1_MTE2>(slot);
        copyGmToL1A(l1ATensor[slot], p[k0],
                    LayoutAInL1::template MakeLayout<ElementA>(m, pW),
                    LayoutA(m, pW, MAX_KV_STACK_LEN));
        AscendC::SetFlag<E::MTE2_MTE1>(slot);
    }

    __aicore__ inline void StageP256BF16(uint32_t i, uint32_t nt, uint32_t m, uint32_t n)
    {
        using E = AscendC::HardEvent;
        const uint32_t panel = i >> 1U;
        const uint32_t pSlot = panel & 1U;
        const uint32_t half = i & 1U;
        const uint32_t pW = AscendC::Std::min(256U, n - panel * 256U);
        const uint32_t live = AscendC::Std::min(128U, n - i * 128U);
        const auto pL1 = LayoutAInL1::template MakeLayout<ElementA>(m, pW);
        const uint32_t srcOff = (half == 0U) ? 0U : static_cast<uint32_t>(pL1.GetOffset(MakeCoord(0U, 128U)));
        AscendC::WaitFlag<E::M_MTE1>(half);
        if (half == 0U) {
            AscendC::WaitFlag<E::MTE2_MTE1>(pSlot);
        }
        copyL1ToL0A(l0ATensor[half], l1ATensor[pSlot][srcOff],
                    LayoutAInL0::template MakeLayout<ElementA>(m, live), pL1);
        if (half == 1U || i + 1U == nt) {
            AscendC::SetFlag<E::MTE1_MTE2>(pSlot);
        }
        AscendC::SetFlag<E::MTE1_M>(half);
    }

    template <uint32_t Kstep>
    __aicore__ inline void RunPVOverlappedBF16(AscendC::GlobalTensor<ElementA> p, AscendC::GlobalTensor<ElementB> v,
                                              AscendC::GlobalTensor<ElementC> out, uint32_t m, uint32_t n,
                                              Arch::CrossCoreFlag smReady)
    {
        using E = AscendC::HardEvent;
        static_assert(Kstep == 128U || Kstep == 64U);
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementAccumulator, float>);
        constexpr bool useP128 = (Kstep == 64U) && (FA4_BF16_P128_64 != 0);
        constexpr bool useP256 =
            (Kstep == 128U) && (FA4_BF16_PV_L0APP != 0) && (FA4_BF16_UNIFIED_256K_L1 != 0) && (V30_P256 != 0);
        const bool vPref0 = vPrefetched0_;
        const bool vPref1 = vPrefetched1_;
        vPrefetched0_ = false;
        vPrefetched1_ = false;
        const uint32_t nt = CeilDiv(n, Kstep);
        const uint32_t mAlign = RoundUp(m, 16U);
        if (!vPref0) {
            IssueVBF16(v, n, 0U);
        }
        StageVBF16<Kstep>(0U, n);
#if T019_XRAY_STAGE != 2 && T019_XRAY_STAGE != 4
        Arch::CrossCoreWaitFlag(smReady);
#else
        (void)smReady;
#endif
        if constexpr (useP128) {
            const uint32_t nPanels = CeilDiv(n, 128U);
            IssueP128BF16(p, 0U, m, n);
            if (nPanels > 1U) {
                IssueP128BF16(p, 1U, m, n);
            }
            if (n > 512U && !vPref1) {
                IssueVBF16(v, n, 1U);
            }
            StageP128BF16(0U, nt, m, n);
            if (nt > 1U) {
                StageVBF16<64U>(1U, n);
                StageP128BF16(1U, nt, m, n);
                if (nPanels > 2U) {
                    IssueP128BF16(p, 2U, m, n);
                }
            }
        } else if constexpr (useP256) {
            const uint32_t nPanels = CeilDiv(n, 256U);
            IssueP256BF16(p, 0U, m, n);
            if (nPanels > 1U) {
                IssueP256BF16(p, 1U, m, n);
            }
            if (n > 512U && !vPref1) {
                IssueVBF16(v, n, 1U);
            }
            StageP256BF16(0U, nt, m, n);
            if (nt > 1U) {
                StageVBF16<128U>(1U, n);
                StageP256BF16(1U, nt, m, n);
                if (nPanels > 2U) {
                    IssueP256BF16(p, 2U, m, n);
                }
            }
        } else {
            // True 1-ahead P L1 prefetch: issue P[0] AND P[1] before tileMmad(0)!
            IssuePBF16<Kstep>(p, 0U, m, n);
            if (nt > 1U) {
                IssuePBF16<Kstep>(p, 1U, m, n);
            }
            if (n > 512U && !vPref1) {
                IssueVBF16(v, n, 1U);
            }
            StagePBF16<Kstep>(0U, m, n);
            if (nt > 2U) {
                IssuePBF16<Kstep>(p, 2U, m, n);
            }
            constexpr bool l0aPP = (Kstep == 128U) && (FA4_BF16_PV_L0APP != 0);
            if constexpr (Kstep == 64U || l0aPP) {
                if (nt > 1U) {
                    StageVBF16<Kstep>(1U, n);
                    StagePBF16<Kstep>(1U, m, n);
                    if (nt > 3U) {
                        IssuePBF16<Kstep>(p, 3U, m, n);
                    }
                }
            }
        }

        constexpr bool l0aPPLoop = (Kstep == 128U) && (FA4_BF16_PV_L0APP != 0);
        const uint32_t c = pingPongState->l0CPingPongFlag;
        pingPongState->l0CPingPongFlag = 1U - c;
        AscendC::WaitFlag<E::FIX_M>(c);
        const uint32_t nPanelsLoop = useP128 ? CeilDiv(n, 128U) : (useP256 ? CeilDiv(n, 256U) : 0U);
        for (uint32_t i = 0U; i < nt; ++i) {
            const uint32_t b = i & 1U;
            const uint32_t live = AscendC::Std::min(Kstep, n - i * Kstep);
            if constexpr (Kstep == 128U && !l0aPPLoop) {
                if (i + 1U < nt) {
                    StageVBF16<Kstep>(i + 1U, n);
                }
            }
            AscendC::WaitFlag<E::MTE1_M>(b);
            if constexpr (l0aPPLoop) {
#if defined(FA4_BF16_UF) && FA4_BF16_UF
                const uint8_t uf = (i + 1U == nt) ? 0b11 : 0b10;
                tileMmad(l0CTensor[c], l0ATensor[b], l0BTensor[b], mAlign, 128U, live, i == 0U, uf);
#else
                tileMmad(l0CTensor[c], l0ATensor[b], l0BTensor[b], mAlign, 128U, live, i == 0U);
#endif
                AscendC::SetFlag<E::M_MTE1>(b);
                AscendC::SetFlag<E::M_MTE1>(2U + b);
            } else {
                const uint32_t aev = (Kstep == 64U && b == 1U) ? EVENT_ID4 : EVENT_ID1;
                const uint32_t aoff = (Kstep == 64U) ? (b * 128U * 64U) : 0U;
#if defined(FA4_BF16_UF) && FA4_BF16_UF
                const uint8_t uf = (i + 1U == nt) ? 0b11 : 0b10;
                tileMmad(l0CTensor[c], l0ATensor[1][aoff], l0BTensor[b], mAlign, 128U, live, i == 0U, uf);
#else
                tileMmad(l0CTensor[c], l0ATensor[1][aoff], l0BTensor[b], mAlign, 128U, live, i == 0U);
#endif
                AscendC::SetFlag<E::M_MTE1>(aev);
                AscendC::SetFlag<E::M_MTE1>(2U + b);
            }
            if constexpr (useP128) {
                if (i + 2U < nt) {
                    StageVBF16<64U>(i + 2U, n);
                    StageP128BF16(i + 2U, nt, m, n);
                    if (((i + 2U) & 1U) == 1U) {
                        const uint32_t nextPanel = ((i + 2U) >> 1U) + 2U;
                        if (nextPanel < nPanelsLoop) {
                            IssueP128BF16(p, nextPanel, m, n);
                        }
                    }
                }
            } else if constexpr (useP256) {
                if (i + 2U < nt) {
                    StageVBF16<128U>(i + 2U, n);
                    StageP256BF16(i + 2U, nt, m, n);
                    if (((i + 2U) & 1U) == 1U) {
                        const uint32_t nextPanel = ((i + 2U) >> 1U) + 2U;
                        if (nextPanel < nPanelsLoop) {
                            IssueP256BF16(p, nextPanel, m, n);
                        }
                    }
                }
            } else if constexpr (Kstep == 64U || l0aPPLoop) {
                if (i + 2U < nt) {
                    StageVBF16<Kstep>(i + 2U, n);
                    StagePBF16<Kstep>(i + 2U, m, n);
                    if (i + 4U < nt) {
                        IssuePBF16<Kstep>(p, i + 4U, m, n);
                    }
                }
            } else {
                if (i + 1U < nt) {
                    StagePBF16<Kstep>(i + 1U, m, n);
                    if (i + 3U < nt) {
                        IssuePBF16<Kstep>(p, i + 3U, m, n);
                    }
                }
            }
        }
#if defined(FA4_BF16_UF) && FA4_BF16_UF
        copyL0CToGm(out, l0CTensor[c], LayoutC(m, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, 128U)), 0b11);
#else
        AscendC::SetFlag<E::M_FIX>(c);
        AscendC::WaitFlag<E::M_FIX>(c);
        copyL0CToGm(out, l0CTensor[c], LayoutC(m, 128U, 128U),
                    LayoutCInL0::MakeLayoutInL0C(MakeCoord(m, 128U)));
#endif
        AscendC::SetFlag<E::FIX_M>(c);
    }
#endif

    __aicore__ inline void operator()(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                                      AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable,
                                      LayoutA layoutA, LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape,
                                      uint32_t& nIdx, uint32_t& nLoop, uint32_t& blockSize, uint32_t kvSeqlen,
                                      uint32_t strideKV, uint32_t blockStackNum, Arch::CrossCoreFlag softmaxFlag,
                                      bool = false, AscendC::GlobalTensor<ElementB> = AscendC::GlobalTensor<ElementB>(),
                                      uint64_t = 0, AscendC::GlobalTensor<int32_t> = AscendC::GlobalTensor<int32_t>(),
                                      uint32_t = 0, uint32_t = 0, bool firstSegment = true)
    {
        uint32_t rowNum = actualOriShape[COORD_DIM0];
        uint32_t embed = actualOriShape[COORD_DIM1];
        uint32_t stackSeqTile = actualOriShape[COORD_DIM2];

        if (embed > EMBED_SPLIT_SIZE * 2U) {
            headDimSplitPV(gA, gB, gC, gBlockTable, layoutA, layoutB, layoutC, actualOriShape, nIdx, blockSize,
                           strideKV, softmaxFlag, firstSegment);
            return;
        }

        GemmCoord actualShape{rowNum, embed, 0};
        uint64_t gBOffset = 0;

#if defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T024_PV_V4CHUNK
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t> &&
                      std::is_same_v<ElementB, int8_t> && T019_CUBE_ROWSUM == 0) {
            if (rowNum > 0U && rowNum <= 128U && embed == 128U && strideKV == 128U && stackSeqTile > 0U &&
                stackSeqTile <= 2048U && l1KDynamic == 256U && l1VStages == 1U && maxKVStackLen == 2048U) {
#if defined(SOL_V3_PV_P512) && SOL_V3_PV_P512 && !T024_GP_TILE256
                if (p512Fits_ && rowNum == 128U && stackSeqTile == 2048U) {
                    RunPVOverlapped<true>(gA, gB, gC, layoutA, layoutB, layoutC, rowNum, stackSeqTile, nIdx,
                                          softmaxFlag, firstSegment);
                    return;
                }
#endif
                RunPVOverlapped<false>(gA, gB, gC, layoutA, layoutB, layoutC, rowNum, stackSeqTile, nIdx,
                                       softmaxFlag, firstSegment);
                return;
            }
        }
#endif

#if T024_PV_V4CHUNK
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM == 0) {
            const uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
            const uint32_t vChunkNum = CeilDiv(stackSeqTile, 512U);
            const uint32_t mL0Align = RoundUp(rowNum, BLOCK_SIZE);
            const uint64_t vBaseOff = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
#if T024_GP_TILE256
            const bool tile256P = (stackSeqTile == 2048U) && (rowNum >= 18U) && (rowNum <= 128U);
#else
            constexpr bool tile256P = false;
#endif
            if (!vChunk0Prefetched_) {
                issueVChunk(gB, layoutB, vBaseOff, stackSeqTile, embed, strideKV, 0U);
            }
            if (vChunkNum > 1U) {
                issueVChunk(gB, layoutB, vBaseOff, stackSeqTile, embed, strideKV, 1U);
            }

            const uint32_t cSlot = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - cSlot;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cSlot);

            if (firstSegment) {
                Arch::CrossCoreWaitFlag(softmaxFlag);
            }
            const uint32_t k0Act = (0U < kL1Loop - 1U) ? l1KDynamic : stackSeqTile;
            const uint32_t k0Pad = RoundUp(k0Act, 32U);
            uint32_t pSlot = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - pSlot;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);
            if (tile256P) {
                copyGmToL1A(l1ATensor[pSlot], gA,
                            LayoutAInL1::template MakeLayout<ElementA>(rowNum, 256U),
                            LayoutA(rowNum, 256U, 256U));
            } else {
                copyGmToL1A(l1ATensor[pSlot], gA,
                            LayoutAInL1::template MakeLayout<ElementA>(rowNum, k0Pad),
                            layoutA.GetTileLayout(MakeCoord(rowNum, k0Pad)));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);

            for (uint32_t kL1Idx = 0U; kL1Idx < kL1Loop; ++kL1Idx) {
                const uint32_t kL1Actual = (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                const uint32_t kL1Pad = RoundUp(kL1Actual, 32U);
                const uint32_t c = kL1Idx >> 1U;
                const bool isFirstHalf = (kL1Idx & 1U) == 0U;
                const bool isLastHalf = ((kL1Idx & 1U) == 1U) || (kL1Idx + 1U == kL1Loop);

                if (isFirstHalf && (c + 2U < vChunkNum)) {
                    issueVChunk(gB, layoutB, vBaseOff, stackSeqTile, embed, strideKV, c + 2U);
                }
                uint32_t nextPSlot = pSlot;
                if (kL1Idx + 1U < kL1Loop) {
                    const uint32_t kNextAct =
                        ((kL1Idx + 1U) < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - (kL1Idx + 1U) * l1KDynamic);
                    const uint32_t kNextPad = RoundUp(kNextAct, 32U);
                    nextPSlot = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - nextPSlot;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextPSlot);
                    if (tile256P) {
                        copyGmToL1A(l1ATensor[nextPSlot],
                                    gA[static_cast<uint64_t>(kL1Idx + 1U) * (128U * 256U)],
                                    LayoutAInL1::template MakeLayout<ElementA>(rowNum, 256U),
                                    LayoutA(rowNum, 256U, 256U));
                    } else {
                        copyGmToL1A(l1ATensor[nextPSlot],
                                    gA[layoutA.GetOffset(MakeCoord(0U, (kL1Idx + 1U) * l1KDynamic))],
                                    LayoutAInL1::template MakeLayout<ElementA>(rowNum, kNextPad),
                                    layoutA.GetTileLayout(MakeCoord(rowNum, kNextPad)));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextPSlot);
                }

                const uint32_t abSlot = pingPongState->l0ABPingPongFlag;
                pingPongState->l0ABPingPongFlag = 1U - abSlot;

                // Issue V L1->L0B FIRST (overlaps P[k] GM->L1 and shrinks srcStride 64 -> 16!)
                const uint32_t vStart = c * 512U;
                const uint32_t vAct = (vStart + 512U <= stackSeqTile) ? 512U : (stackSeqTile - vStart);
                const uint32_t vPad = RoundUp(vAct, 32U);
                const LayoutBInL1 lBChunk = LayoutBInL1::template MakeLayout<ElementB>(vPad, embed);
                const LayoutBInL0 lB0 = LayoutBInL0::template MakeLayout<ElementB>(kL1Pad, embed);
                auto l1VBase = l1BTensor[c * 65536U];
                auto l1VTile = isFirstHalf ? l1VBase : l1VBase[lBChunk.GetOffset(MatrixCoord{256U, 0U})];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
                if (isFirstHalf) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4 + c);
                }
                copyL1ToL0B(l0BTensor[abSlot], l1VTile, lB0, lBChunk);
                if (isLastHalf) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4 + c);
                }

                // Then load P L1->L0A
                const LayoutAInL1 lA1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, kL1Pad);
                const LayoutAInL0 lA0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, kL1Pad);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);
                copyL1ToL0A(l0ATensor[abSlot], l1ATensor[pSlot], lA0, lA1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(abSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(abSlot);
#ifdef T021_PV_UF
                const uint8_t pvUf = (kL1Idx + 1U == kL1Loop) ? 0b11 : 0b10;
                tileMmad(l0CTensor[cSlot], l0ATensor[abSlot], l0BTensor[abSlot], mL0Align, embed, kL1Pad,
                         kL1Idx == 0U, pvUf);
#else
                tileMmad(l0CTensor[cSlot], l0ATensor[abSlot], l0BTensor[abSlot], mL0Align, embed, kL1Pad,
                         kL1Idx == 0U);
#endif
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(abSlot);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
                pSlot = nextPSlot;
            }
#ifdef T021_PV_UF
            copyL0CToGm(gC, l0CTensor[cSlot], layoutC.GetTileLayout(MakeCoord(rowNum, embed)),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, embed)), 0b11);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
#else
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            copyL0CToGm(gC, l0CTensor[cSlot], layoutC.GetTileLayout(MakeCoord(rowNum, embed)),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, embed)));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
#endif
            return;
        }
#elif defined(T022_PV_VRES_FAST)
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM == 0) {
            const uint32_t vL1Rows = RoundUp(stackSeqTile, 32U);
            const LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(vL1Rows, embed);
            const uint64_t vBaseOff = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
#if T024_GP_TILE256
            const bool tile256P = (stackSeqTile == 2048U) && (rowNum >= 18U) && (rowNum <= 128U);
#else
            constexpr bool tile256P = false;
#endif
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
            copyGmToL1B(l1BTensor, gB[vBaseOff], layoutBInL1, layoutB.GetTileLayout(MakeCoord(stackSeqTile, embed)));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);

            const uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
            const uint32_t mL0Align = RoundUp(rowNum, BLOCK_SIZE);
            const uint32_t cSlot = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - cSlot;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cSlot);

            if (firstSegment) {
                Arch::CrossCoreWaitFlag(softmaxFlag);
            }
            const uint32_t k0Act = (0U < kL1Loop - 1U) ? l1KDynamic : stackSeqTile;
            const uint32_t k0Pad = RoundUp(k0Act, 32U);
            uint32_t pSlot = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - pSlot;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);
            if (tile256P) {
                copyGmToL1A(l1ATensor[pSlot], gA, LayoutAInL1::template MakeLayout<ElementA>(rowNum, 256U),
                            LayoutA(rowNum, 256U, 256U));
            } else {
                copyGmToL1A(l1ATensor[pSlot], gA, LayoutAInL1::template MakeLayout<ElementA>(rowNum, k0Pad),
                            layoutA.GetTileLayout(MakeCoord(rowNum, k0Pad)));
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);

            for (uint32_t kL1Idx = 0U; kL1Idx < kL1Loop; ++kL1Idx) {
                const uint32_t kL1Actual = (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                const uint32_t kL1Pad = RoundUp(kL1Actual, 32U);
                uint32_t nextPSlot = pSlot;
                if (kL1Idx + 1U < kL1Loop) {
                    const uint32_t kNextAct =
                        ((kL1Idx + 1U) < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - (kL1Idx + 1U) * l1KDynamic);
                    const uint32_t kNextPad = RoundUp(kNextAct, 32U);
                    nextPSlot = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - nextPSlot;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextPSlot);
                    if (tile256P) {
                        copyGmToL1A(l1ATensor[nextPSlot],
                                    gA[static_cast<uint64_t>(kL1Idx + 1U) * (128U * 256U)],
                                    LayoutAInL1::template MakeLayout<ElementA>(rowNum, 256U),
                                    LayoutA(rowNum, 256U, 256U));
                    } else {
                        copyGmToL1A(l1ATensor[nextPSlot],
                                    gA[layoutA.GetOffset(MakeCoord(0U, (kL1Idx + 1U) * l1KDynamic))],
                                    LayoutAInL1::template MakeLayout<ElementA>(rowNum, kNextPad),
                                    layoutA.GetTileLayout(MakeCoord(rowNum, kNextPad)));
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextPSlot);
                }

                const uint32_t abSlot = pingPongState->l0ABPingPongFlag;
                pingPongState->l0ABPingPongFlag = 1U - abSlot;
                const LayoutAInL1 lA1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, kL1Pad);
                const LayoutAInL0 lA0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, kL1Pad);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);
                copyL1ToL0A(l0ATensor[abSlot], l1ATensor[pSlot], lA0, lA1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);

                const LayoutBInL0 lB0 = LayoutBInL0::template MakeLayout<ElementB>(kL1Pad, embed);
                auto l1BTile = l1BTensor[layoutBInL1.GetOffset(MatrixCoord{kL1Idx * l1KDynamic, 0U})];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
                copyL1ToL0B(l0BTensor[abSlot], l1BTile, lB0, layoutBInL1);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
#ifdef T021_PV_UF
                const uint8_t pvUf = (kL1Idx + 1U == kL1Loop) ? 0b11 : 0b10;
                tileMmad(l0CTensor[cSlot], l0ATensor[abSlot], l0BTensor[abSlot], mL0Align, embed, kL1Pad,
                         kL1Idx == 0U, pvUf);
#else
                tileMmad(l0CTensor[cSlot], l0ATensor[abSlot], l0BTensor[abSlot], mL0Align, embed, kL1Pad,
                         kL1Idx == 0U);
#endif
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(abSlot);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
                pSlot = nextPSlot;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
#ifdef T021_PV_UF
            copyL0CToGm(gC, l0CTensor[cSlot], layoutC.GetTileLayout(MakeCoord(rowNum, embed)),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, embed)), 0b11);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
#else
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            copyL0CToGm(gC, l0CTensor[cSlot], layoutC.GetTileLayout(MakeCoord(rowNum, embed)),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, embed)));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
#endif
            return;
        }
#endif
#ifdef T021_PV_STREAM_V_FAST
        if constexpr (!PAGED_CACHE_FLAG_ && std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM == 0) {
            const uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
            const uint32_t mL0Align = RoundUp(rowNum, BLOCK_SIZE);
            auto l1V0 = l1BTensor[0];
            auto l1V1 = l1BTensor[l1KDynamic * embed];
            const uint64_t vBaseOff = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV;
            const uint32_t cSlot = pingPongState->l0CPingPongFlag;
            pingPongState->l0CPingPongFlag = 1U - cSlot;
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(cSlot);

            // Prologue: preload V[0] before waiting for softmaxFlag.
            const uint32_t k0Act = (0U < kL1Loop - 1U) ? l1KDynamic : stackSeqTile;
            const uint32_t k0Pad = RoundUp(k0Act, 32U);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
            copyGmToL1B(l1V0, gB[vBaseOff], LayoutBInL1::template MakeLayout<ElementB>(k0Pad, embed),
                        layoutB.GetTileLayout(MakeCoord(k0Act, embed)));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);

            if (firstSegment) {
                Arch::CrossCoreWaitFlag(softmaxFlag);
            }
            uint32_t pSlot = pingPongState->l1PingPongFlag;
            pingPongState->l1PingPongFlag = 1U - pSlot;
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);
            copyGmToL1A(l1ATensor[pSlot], gA, LayoutAInL1::template MakeLayout<ElementA>(rowNum, k0Pad),
                        layoutA.GetTileLayout(MakeCoord(rowNum, k0Pad)));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);

            for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; ++kL1Idx) {
                const uint32_t kL1Actual = (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                const uint32_t kL1Pad = RoundUp(kL1Actual, 32U);
                const uint32_t vEv = (kL1Idx & 1U) ? EVENT_ID5 : EVENT_ID4;
                auto l1VCur = (kL1Idx & 1U) ? l1V1 : l1V0;

                // Prefetch V[k+1] and P[k+1] before MTE1/M of k.
                uint32_t nextPSlot = pSlot;
                if (kL1Idx + 1U < kL1Loop) {
                    const uint32_t kNextAct =
                        ((kL1Idx + 1U) < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - (kL1Idx + 1U) * l1KDynamic);
                    const uint32_t kNextPad = RoundUp(kNextAct, 32U);
                    const uint32_t nVEv = ((kL1Idx + 1U) & 1U) ? EVENT_ID5 : EVENT_ID4;
                    auto l1VN = ((kL1Idx + 1U) & 1U) ? l1V1 : l1V0;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nVEv);
                    copyGmToL1B(l1VN, gB[vBaseOff + static_cast<uint64_t>(kL1Idx + 1U) * l1KDynamic * strideKV],
                                LayoutBInL1::template MakeLayout<ElementB>(kNextPad, embed),
                                layoutB.GetTileLayout(MakeCoord(kNextAct, embed)));
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nVEv);

                    nextPSlot = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - nextPSlot;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(nextPSlot);
                    copyGmToL1A(l1ATensor[nextPSlot],
                                gA[layoutA.GetOffset(MakeCoord(0U, (kL1Idx + 1U) * l1KDynamic))],
                                LayoutAInL1::template MakeLayout<ElementA>(rowNum, kNextPad),
                                layoutA.GetTileLayout(MakeCoord(rowNum, kNextPad)));
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(nextPSlot);
                }

                const uint32_t abSlot = pingPongState->l0ABPingPongFlag;
                pingPongState->l0ABPingPongFlag = 1U - abSlot;
                const LayoutAInL1 lA1 = LayoutAInL1::template MakeLayout<ElementA>(rowNum, kL1Pad);
                const LayoutAInL0 lA0 = LayoutAInL0::template MakeLayout<ElementA>(rowNum, kL1Pad);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(pSlot);
                copyL1ToL0A(l0ATensor[abSlot], l1ATensor[pSlot], lA0, lA1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(pSlot);

                const LayoutBInL1 lB1 = LayoutBInL1::template MakeLayout<ElementB>(kL1Pad, embed);
                const LayoutBInL0 lB0 = LayoutBInL0::template MakeLayout<ElementB>(kL1Pad, embed);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(vEv);
                copyL1ToL0B(l0BTensor[abSlot], l1VCur, lB0, lB1);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(vEv);

                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
#ifdef T021_PV_UF
                const uint8_t pvUf = (kL1Idx + 1U == kL1Loop) ? 0b11 : 0b10;
                tileMmad(l0CTensor[cSlot], l0ATensor[abSlot], l0BTensor[abSlot], mL0Align, embed, kL1Pad,
                         kL1Idx == 0U, pvUf);
#else
                tileMmad(l0CTensor[cSlot], l0ATensor[abSlot], l0BTensor[abSlot], mL0Align, embed, kL1Pad,
                         kL1Idx == 0U);
#endif
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(abSlot);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(abSlot + 2U);
                pSlot = nextPSlot;
            }
#ifdef T021_PV_UF
            copyL0CToGm(gC, l0CTensor[cSlot], layoutC.GetTileLayout(MakeCoord(rowNum, embed)),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, embed)), 0b11);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
#else
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            copyL0CToGm(gC, l0CTensor[cSlot], layoutC.GetTileLayout(MakeCoord(rowNum, embed)),
                        LayoutCInL0::MakeLayoutInL0C(MakeCoord(rowNum, embed)));
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(cSlot);
#endif
            return;
        }
#endif
        const uint32_t vL1Rows = std::is_same_v<ElementB, int8_t> ? RoundUp(stackSeqTile, 32U) : stackSeqTile;
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(vL1Rows, embed);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
        if constexpr (PAGED_CACHE_FLAG_) {
            uint32_t curBlockIdx = 0;
            uint32_t blockStart = blockSize - blockStartOffset;
            uint32_t blockEnd = 0;
            uint32_t curBlockTotalNum = 0;
            setBlockParam(stackSeqTile, blockStart, blockEnd, curBlockTotalNum, blockSize);
            while (curBlockIdx < curBlockTotalNum) {
                uint32_t nowLen = (curBlockIdx < (curBlockTotalNum - 1)) ? (blockSize - blockStartOffset)
                                                                         : (blockEnd - blockStartOffset);
                uint32_t nowNIdx = nIdx * maxKVStackLen / blockSize + curBlockIdx;
                getBlockShape(actualShape, nowLen);
                getKVOffset(gBlockTable, gBOffset, blockStartOffset, nowNIdx, strideKV, blockSize);
                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(actualShape.k(), actualShape.n()));
                uint32_t curBlockSize = (curBlockIdx > 0) ? ((curBlockIdx - 1) * blockSize + blockStart) : 0;
                MatrixCoord l1BTileCoord{curBlockSize, 0};
                auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BTileCoord)];
                copyGmToL1B(l1BTile, gB[gBOffset], layoutBInL1, layoutBTile);
                updateBlockOffset(nowLen, curBlockIdx, blockSize);
            }
        } else {
            getBlockShape(actualShape, stackSeqTile);
            getKVOffset(gBOffset, nIdx, strideKV);
            auto layoutBTile = layoutB.GetTileLayout(MakeCoord(actualShape.k(), actualShape.n()));
            copyGmToL1B(l1BTensor, gB[gBOffset], layoutBInL1, layoutBTile);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        uint32_t mL1Loop = CeilDiv(rowNum, L1TileShape::M);
        uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
        uint32_t nL1Loop = CeilDiv(embed, L0TileShape::N);

        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; nL1Idx++) {
            uint32_t nL1Actual = (nL1Idx < nL1Loop - 1U) ? L0TileShape::N : (embed - nL1Idx * L0TileShape::N);
            for (uint32_t mL1Idx = 0; mL1Idx < mL1Loop; mL1Idx++) {
                uint32_t mL1Actual = (mL1Idx < mL1Loop - 1U) ? L1TileShape::M : (rowNum - mL1Idx * L1TileShape::M);
                l0CPingPongFlag = pingPongState->l0CPingPongFlag;
                pingPongState->l0CPingPongFlag = 1U - pingPongState->l0CPingPongFlag;
                const uint32_t l0CSumSlot = 1U - l0CPingPongFlag;
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
                    // Acquire both QK L0B slots (0..32KB and 32..64KB) ONCE before the PV K-loop,
                    // stage 4 KB ones_32 into L0B[32KB] ONCE, and run full 2-stage L0B ping-pong inside [0..32KB)!
                    AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CSumSlot);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                    LayoutBInL1 layoutOnesL1 = LayoutBInL1::template MakeLayout<ElementB>(128U, 32U);
                    LayoutBInL0 layoutOnesL0 = LayoutBInL0::template MakeLayout<ElementB>(128U, 32U);
                    copyL1ToL0B(l0BOnesTensor, l1OnesTensor, layoutOnesL0, layoutOnesL1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                }
                for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; kL1Idx++) {
                    uint32_t kL1Actual = (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                    uint32_t kL1Pad = std::is_same_v<ElementA, int8_t> ? RoundUp(kL1Actual, 32U) : kL1Actual;
                    l1PPingPongFlag = pingPongState->l1PingPongFlag;
                    pingPongState->l1PingPongFlag = 1U - pingPongState->l1PingPongFlag;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                    MatrixCoord gmATileCoord{mL1Idx * L1TileShape::M, kL1Idx * l1KDynamic};
                    auto gmTileA = gA[layoutA.GetOffset(gmATileCoord)];
                    auto layoutTileA = layoutA.GetTileLayout(MakeCoord(mL1Actual, kL1Pad));
                    LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mL1Actual, kL1Pad);
                    // Overlap scalar address/layout setup with the preceding softmax.
#if T019_XRAY_STAGE != 2
                    if (firstSegment && nL1Idx == 0U && mL1Idx == 0U && kL1Idx == 0U) {
                        Arch::CrossCoreWaitFlag(softmaxFlag);
                    }
#endif
                    copyGmToL1A(l1ATensor[l1PPingPongFlag], gmTileA, layoutAInL1, layoutTileA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);

                    uint32_t kL0Loop = CeilDiv(kL1Pad, L0TileShape::K);
                    for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
                        uint32_t kL0Actual =
                            (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kL1Pad - kL0Idx * L0TileShape::K);
                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL1Actual, kL0Actual);
                        MatrixCoord l1ATileCoord{0, kL0Idx * L0TileShape::K};
                        auto l1ATile = l1ATensor[l1PPingPongFlag][layoutAInL1.GetOffset(l1ATileCoord)];

                        l0ABPingPongFlag = pingPongState->l0ABPingPongFlag;
                        pingPongState->l0ABPingPongFlag = 1U - pingPongState->l0ABPingPongFlag;

                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);
                        }
                        copyL1ToL0A(l0ATensor[l0ABPingPongFlag], l1ATile, layoutAInL0, layoutAInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                        }

                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nL1Actual);
                        MatrixCoord l1BTileCoord{kL1Idx * l1KDynamic + kL0Idx * L0TileShape::K,
                                                 L0TileShape::N * nL1Idx};
                        auto l1BTile = l1BTensor[layoutBInL1.GetOffset(l1BTileCoord)];

                        if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 4U);
                        } else {
                            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        }
                        copyL1ToL0B(l0BTensor[l0ABPingPongFlag], l1BTile, layoutBInL0, layoutBInL1);

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        bool initMmad = (kL1Idx == 0U) && (kL0Idx == 0U);
                        uint32_t mL0Align = (mL1Actual + BLOCK_SIZE - 1U) / BLOCK_SIZE * BLOCK_SIZE;
                        tileMmad(l0CTensor[l0CPingPongFlag], l0ATensor[l0ABPingPongFlag], l0BTensor[l0ABPingPongFlag],
                                 mL0Align, nL1Actual, kL0Actual, initMmad);
                        if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 4U);
                            tileMmad(l0CTensor[l0CSumSlot], l0ATensor[l0ABPingPongFlag], l0BOnesTensor,
                                     mL0Align, 32U, kL0Actual, initMmad);
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                    }
                }
                if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
                    // Release QK L0B slots (0..32KB and 32..64KB) after all PV + P@ones MMADs finish.
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID2);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL1Idx * L0TileShape::M, L0TileShape::N * nL1Idx};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[l0CPingPongFlag], layoutCTile, layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                if constexpr (std::is_same_v<ElementA, int8_t> && T019_CUBE_ROWSUM) {
                    LayoutC layoutSumTile(mL1Actual, 32U, 32U);
                    auto layoutSumL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, 32U));
                    copyL0CToGm(gRowSumOut, l0CTensor[l0CSumSlot], layoutSumTile, layoutSumL0C);
                    AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CSumSlot);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    }

    // Stage one (KV chunk, head-dim slice) tile of V into the V pool.
    __aicore__ inline void copyVHeadDimSliceToL1(AscendC::GlobalTensor<ElementB> gB,
                                                 AscendC::GlobalTensor<int32_t> gBlockTable, LayoutB layoutB,
                                                 uint32_t nIdx, uint32_t blockSize, uint32_t strideKV,
                                                 uint32_t kChunkIdx, uint32_t kChunkLen, uint32_t nSliceIdx,
                                                 uint32_t nSliceLen, uint32_t stage)
    {
        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kChunkLen, nSliceLen);
        if constexpr (PAGED_CACHE_FLAG_) {
            const uint32_t rowBase = nIdx * maxKVStackLen + kChunkIdx * l1KDynamic;
            uint32_t pageIdx = rowBase / blockSize;
            uint32_t pageOff = rowBase % blockSize;
            uint32_t dstRow = 0U;
            while (dstRow < kChunkLen) {
                const uint32_t segLen = AscendC::Std::min(kChunkLen - dstRow, blockSize - pageOff);
                const uint32_t blockTableId = gBlockTable.GetValue(pageIdx);
                const uint64_t gOffset = static_cast<uint64_t>(blockTableId) * pageStride +
                                         static_cast<uint64_t>(pageOff) * strideKV + nSliceIdx * l1VSliceWidth;
                auto layoutBTile = layoutB.GetTileLayout(MakeCoord(segLen, nSliceLen));
                MatrixCoord l1BTileCoord{dstRow, 0};
                auto l1BTile = l1VTensor[stage][layoutBInL1.GetOffset(l1BTileCoord)];
                copyGmToL1B(l1BTile, gB[gOffset], layoutBInL1, layoutBTile);
                dstRow += segLen;
                ++pageIdx;
                pageOff = 0U;
            }
        } else {
            const uint64_t gOffset = static_cast<uint64_t>(nIdx) * maxKVStackLen * strideKV +
                                     static_cast<uint64_t>(kChunkIdx) * l1KDynamic * strideKV +
                                     static_cast<uint64_t>(nSliceIdx) * l1VSliceWidth;
            auto layoutBTile = layoutB.GetTileLayout(MakeCoord(kChunkLen, nSliceLen));
            copyGmToL1B(l1VTensor[stage], gB[gOffset], layoutBInL1, layoutBTile);
        }
    }

    __aicore__ inline __attribute__((noinline)) void
    headDimSplitPV(AscendC::GlobalTensor<ElementA> gA, AscendC::GlobalTensor<ElementB> gB,
                   AscendC::GlobalTensor<ElementC> gC, AscendC::GlobalTensor<int32_t> gBlockTable, LayoutA layoutA,
                   LayoutB layoutB, LayoutC layoutC, GemmCoord actualOriShape, uint32_t nIdx, uint32_t blockSize,
                   uint32_t strideKV, Arch::CrossCoreFlag softmaxFlag, bool firstSegment = true)
    {
        const uint32_t rowNum = actualOriShape[COORD_DIM0];
        const uint32_t embed = actualOriShape[COORD_DIM1];
        const uint32_t stackSeqTile = actualOriShape[COORD_DIM2];
        const uint32_t mL1Loop = CeilDiv(rowNum, L1TileShape::M);
        const uint32_t kL1Loop = CeilDiv(stackSeqTile, l1KDynamic);
        const uint32_t nL1Loop = CeilDiv(embed, L0TileShape::N);

#if T019_XRAY_STAGE != 2
        if (firstSegment) {
            Arch::CrossCoreWaitFlag(softmaxFlag);
        }
#endif

        // D>256 has many inner L1 tiles. Shared QK/PV ping-pong desynchronizes
        // event 0/1 across those extra loops; keep the pre-pipeline local cadence.
        for (uint32_t nL1Idx = 0; nL1Idx < nL1Loop; ++nL1Idx) {
            const uint32_t nL1Actual = (nL1Idx < nL1Loop - 1U) ? L0TileShape::N : (embed - nL1Idx * L0TileShape::N);
            for (uint32_t mL1Idx = 0; mL1Idx < mL1Loop; ++mL1Idx) {
                const uint32_t mL1Actual =
                    (mL1Idx < mL1Loop - 1U) ? L1TileShape::M : (rowNum - mL1Idx * L1TileShape::M);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);

                for (uint32_t kL1Idx = 0; kL1Idx < kL1Loop; ++kL1Idx) {
                    const uint32_t kL1Actual =
                        (kL1Idx < kL1Loop - 1U) ? l1KDynamic : (stackSeqTile - kL1Idx * l1KDynamic);
                    const uint32_t vStage = kL1Idx % l1VStages;

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                    LayoutAInL1 layoutAInL1 = LayoutAInL1::template MakeLayout<ElementA>(mL1Actual, kL1Actual);
                    MatrixCoord gmATileCoord{mL1Idx * L1TileShape::M, kL1Idx * l1KDynamic};
                    auto gmTileA = gA[layoutA.GetOffset(gmATileCoord)];
                    auto layoutTileA = layoutA.GetTileLayout(MakeCoord(mL1Actual, kL1Actual));
                    copyGmToL1A(l1ATensor[l1PPingPongFlag], gmTileA, layoutAInL1, layoutTileA);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(5U + vStage);
                    copyVHeadDimSliceToL1(gB, gBlockTable, layoutB, nIdx, blockSize, strideKV, kL1Idx, kL1Actual,
                                          nL1Idx, nL1Actual, vStage);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(5U + vStage);

                    const uint32_t kL0Loop = CeilDiv(kL1Actual, L0TileShape::K);
                    for (uint32_t kL0Idx = 0; kL0Idx < kL0Loop; ++kL0Idx) {
                        const uint32_t kL0Actual =
                            (kL0Idx < kL0Loop - 1U) ? L0TileShape::K : (kL1Actual - kL0Idx * L0TileShape::K);

                        LayoutAInL0 layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mL1Actual, kL0Actual);
                        MatrixCoord l1ATileCoord{0, kL0Idx * L0TileShape::K};
                        auto l1ATile = l1ATensor[l1PPingPongFlag][layoutAInL1.GetOffset(l1ATileCoord)];
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1PPingPongFlag);
                        }
                        copyL1ToL0A(l0ATensor[l0ABPingPongFlag], l1ATile, layoutAInL0, layoutAInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1PPingPongFlag);
                        }

                        LayoutBInL0 layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kL0Actual, nL1Actual);
                        MatrixCoord l1BTileCoord{kL0Idx * L0TileShape::K, 0};
                        LayoutBInL1 layoutBInL1 = LayoutBInL1::template MakeLayout<ElementB>(kL1Actual, nL1Actual);
                        auto l1BTile = l1VTensor[vStage][layoutBInL1.GetOffset(l1BTileCoord)];
                        if (kL0Idx == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(5U + vStage);
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        copyL1ToL0B(l0BTensor[l0ABPingPongFlag], l1BTile, layoutBInL0, layoutBInL1);
                        if (kL0Idx == kL0Loop - 1U) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(5U + vStage);
                        }

                        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                        const uint32_t mL0Align = RoundUp(mL1Actual, BLOCK_SIZE);
                        tileMmad(l0CTensor[l0CPingPongFlag], l0ATensor[l0ABPingPongFlag], l0BTensor[l0ABPingPongFlag],
                                 mL0Align, nL1Actual, kL0Actual, (kL1Idx == 0U && kL0Idx == 0U));
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag);
                        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0ABPingPongFlag + 2U);
                        l0ABPingPongFlag = 1U - l0ABPingPongFlag;
                    }
                    l1PPingPongFlag = 1U - l1PPingPongFlag;
                }

                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                MatrixCoord gmCTileCoord{mL1Idx * L0TileShape::M, L0TileShape::N * nL1Idx};
                LayoutC layoutCTile = layoutC.GetTileLayout(MakeCoord(mL1Actual, nL1Actual));
                auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mL1Actual, nL1Actual));
                copyL0CToGm(gC[layoutC.GetOffset(gmCTileCoord)], l0CTensor[l0CPingPongFlag], layoutCTile, layoutInL0C);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0CPingPongFlag);
                l0CPingPongFlag = 1U - l0CPingPongFlag;
            }
        }
    }

  protected:
    AscendC::LocalTensor<ElementA> l1ATensor[STAGES];
#if defined(SOL_V3_CUBE_PP) && SOL_V3_CUBE_PP && T024_PV_V4CHUNK && \
    defined(SOL_V3_PV_P512) && SOL_V3_PV_P512
    AscendC::LocalTensor<ElementA> l1P512Tensor;
    bool p512Fits_ = false;
#endif
    AscendC::LocalTensor<ElementB> l1BTensor;
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
    AscendC::LocalTensor<ElementB> r116L1VPin_;
    AscendC::LocalTensor<ElementA> r116L1QP_[3];
#endif
    AscendC::LocalTensor<ElementB> l1OnesTensor;
    AscendC::LocalTensor<ElementB> l1VTensor[STAGES];
    AscendC::GlobalTensor<ElementC> gRowSumOut;
    AscendC::LocalTensor<ElementA> l0ATensor[STAGES];
    AscendC::LocalTensor<ElementB> l0BTensor[STAGES];
    AscendC::LocalTensor<ElementB> l0BOnesTensor;
    AscendC::LocalTensor<ElementAccumulator> l0CTensor[STAGES];

    TileMmad tileMmad;
    CopyGmToL1A copyGmToL1A;
    CopyGmToL1B copyGmToL1B;
    CopyL1ToL0A copyL1ToL0A;
    CopyL1ToL0B copyL1ToL0B;
    CopyL0CToGm copyL0CToGm;

    BlockPingPongState* pingPongState = nullptr;
    uint32_t l1PPingPongFlag = 0;
    uint32_t l0CPingPongFlag = 0;
    uint32_t l0ABPingPongFlag = 0;

    uint32_t l1MDynamic = 0;
    uint32_t l1NDynamic = 0;
    uint32_t l1KDynamic = 0;

    uint32_t l1VStages = 1U;
    uint32_t l1VSegLen = 0U;
    uint32_t l1VSliceWidth = 0U;

    uint32_t blockStartOffset = 0;
    uint32_t maxKVStackLen = 0;
    uint64_t pageStride = 0;
    bool vChunk0Prefetched_ = false;
    bool vPrefetched0_ = false;
    bool vPrefetched1_ = false;
};

} // namespace Catlass::Gemm::Block

#endif
