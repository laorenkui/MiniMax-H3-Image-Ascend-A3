// Copyright (c) 2026, Minghua Shen.

#ifndef FA_METADATA_ARGS_H
#define FA_METADATA_ARGS_H

#include "t016_config.h"
#include <cstdint>
#include <type_traits>
#include "tilingdata.h"

static_assert(std::is_trivially_copyable<FAInferStaticTilingData>::value, "static tiling must be trivially copyable");
static_assert(std::is_standard_layout<FAInferStaticTilingData>::value, "static tiling must have a stable layout");
static_assert(sizeof(FAInferStaticTilingData) == 2368, "static metadata ABI changed; update Python fake size");
static_assert(std::is_trivially_copyable<FAInferRuntimeData>::value, "runtime tiling must be trivially copyable");
static_assert(std::is_standard_layout<FAInferRuntimeData>::value, "runtime tiling must have a stable layout");
static_assert(sizeof(FAInferRuntimeData) == 96, "runtime tiling ABI changed");

namespace fa_metadata {
constexpr uint32_t MASK_DIM = 2048;
constexpr uint64_t MASK_BYTES = static_cast<uint64_t>(MASK_DIM) * MASK_DIM;

// scheduler_metadata is static-tiling-only. The 2048x2048 compressed triu(1)
// mask is generated locally on the device by MakeDeviceTriuMask when required.
inline uint64_t TilingOffset(bool /*has_mask*/)
{
    return 0;
}
inline uint64_t MetadataBytes(bool /*has_mask*/)
{
    return sizeof(FAInferStaticTilingData);
}

constexpr uint64_t WORKSPACE_BLOCK_SIZE_DB = static_cast<uint64_t>(128) * T016_KV_STACK;
constexpr uint64_t WORKSPACE_O_BLOCK_SIZE =
    T016_STATIC_HD ? (static_cast<uint64_t>(128) * 128U) : WORKSPACE_BLOCK_SIZE_DB;
#if defined(R112_QUAD_Q) && R112_QUAD_Q
constexpr uint64_t PRELAUNCH_NUM =
    ((static_cast<uint64_t>(FA4_BF16_PRELAUNCH) + 1ULL) < 8ULL) ? 8ULL : (static_cast<uint64_t>(FA4_BF16_PRELAUNCH) + 1ULL);
#else
constexpr uint64_t PRELAUNCH_NUM = static_cast<uint64_t>(FA4_BF16_PRELAUNCH) + 1ULL;
#endif
inline uint64_t Mm1OutSize(uint64_t blockDim)
{
    return blockDim * WORKSPACE_BLOCK_SIZE_DB * ((T016_FP16_SOFTMAX || FA4_BF16_S_BF16) ? 2U : 4U) * PRELAUNCH_NUM;
}
inline uint64_t SmOnlineOutSize(uint64_t blockDim)
{
#if defined(FA4_BF16_INPLACE_SP) && FA4_BF16_INPLACE_SP && FA4_BF16_S_BF16 && T016_SAGE_INT8 == 0 && T016_FP16_SOFTMAX == 0
    (void)blockDim;
    return 0ULL;
#else
    return blockDim * WORKSPACE_BLOCK_SIZE_DB * (T016_SAGE_INT8 >= 2 ? 1U : 2U) * PRELAUNCH_NUM;
#endif
}
inline uint64_t Mm2OutSize(uint64_t blockDim)
{
    return blockDim * WORKSPACE_O_BLOCK_SIZE * 4 * PRELAUNCH_NUM;
}
inline uint64_t UpdateOutSize(uint64_t blockDim)
{
    return blockDim * WORKSPACE_O_BLOCK_SIZE * 4;
}
inline uint64_t RowSumOutSize(uint64_t blockDim)
{
    return (T016_SAGE_INT8 >= 2 && T019_CUBE_ROWSUM) ? (blockDim * (128ULL * 32ULL * 4ULL) * PRELAUNCH_NUM) : 0ULL;
}
inline uint64_t OnesBufSize()
{
    return (T016_SAGE_INT8 >= 2 && T019_CUBE_ROWSUM) ? (256ULL * 32ULL) : 0ULL;
}
#ifndef R116_PRELAUNCH
#define R116_PRELAUNCH 2
#endif
#if R116_PRELAUNCH < 2 || R116_PRELAUNCH > 7
#error R116_PRELAUNCH_must_be_in_2_to_7
#endif
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
constexpr uint64_t R116_SP_SLOTS_CFG = static_cast<uint64_t>(R116_PRELAUNCH) + 1ULL;
constexpr uint64_t R116_SP_SLOT_ELEMS_CFG = 7ULL * 32768ULL;
#ifndef R117_STABLE_KV_PIN
#define R117_STABLE_KV_PIN 0
#endif
#ifndef R117_S_FP32
#define R117_S_FP32 0
#endif
#ifndef R117_STRIP_GROUPS
#define R117_STRIP_GROUPS 5
#endif
#if R117_STRIP_GROUPS != 2 && R117_STRIP_GROUPS != 4 && R117_STRIP_GROUPS != 5 && R117_STRIP_GROUPS != 8 && R117_STRIP_GROUPS != 10
#error R117_STRIP_GROUPS_must_be_in_2_4_5_8_10
#endif
inline uint64_t R116WorkSpaceSize(uint64_t blockDim)
{
    const uint64_t spBytes = blockDim * R116_SP_SLOTS_CFG * R116_SP_SLOT_ELEMS_CFG * 2ULL;
    const uint64_t oBytes = 2ULL * 16640ULL * 128ULL * 4ULL;
    const uint64_t lBytes = 2ULL * blockDim * 16640ULL * 4ULL;
    const uint64_t legacyRaw = spBytes + oBytes + lBytes;
    uint64_t raw = legacyRaw;
    // V8_TRUE_XHEAD_57BAR
#if defined(R117_INTERLEAVE) && R117_INTERLEAVE
#ifndef R117_ILV_PRELAUNCH
#define R117_ILV_PRELAUNCH 3
#endif
    constexpr uint64_t ilvSlots = static_cast<uint64_t>(R117_ILV_PRELAUNCH) + 1ULL;
    const uint64_t ilvSpBytes = blockDim * ilvSlots * 7ULL * 16384ULL * 2ULL;
    const uint64_t ilvOBytes = 2ULL * 16640ULL * 128ULL * 4ULL;
#if defined(R117_ILV_57BAR) && R117_ILV_57BAR
    constexpr uint64_t ilvLBanks = 3ULL;
#else
    constexpr uint64_t ilvLBanks = 2ULL;
#endif
    const uint64_t ilvLBytes = ilvLBanks * blockDim * 16640ULL * 4ULL;
    const uint64_t ilvRaw = ilvSpBytes + ilvOBytes + ilvLBytes;
    if (ilvRaw > raw) {
        raw = ilvRaw;
    }
#endif
#if R117_STABLE_KV_PIN
    const uint64_t sElemBytes = R117_S_FP32 ? 4ULL : 2ULL;
    const uint64_t stSpBytes = blockDim * R116_SP_SLOTS_CFG * R116_SP_SLOT_ELEMS_CFG * sElemBytes;
    const uint64_t stripRows = static_cast<uint64_t>(R117_STRIP_GROUPS) * 256ULL;
    const uint64_t stOBytes = 2ULL * blockDim * (stripRows / 128ULL) * 136ULL * 128ULL * 4ULL;
    const uint64_t stMlBytes = 4ULL * 2ULL * blockDim * stripRows * 4ULL;
    const uint64_t stRaw = stSpBytes + stOBytes + stMlBytes;
    if (stRaw > raw) {
        raw = stRaw;
    }
#endif
    return ((raw + 511ULL) / 512ULL) * 512ULL;
}
#endif
inline uint64_t WorkSpaceSize(uint64_t blockDim)
{
    const uint64_t base = Mm1OutSize(blockDim) + SmOnlineOutSize(blockDim) + Mm2OutSize(blockDim) +
                          UpdateOutSize(blockDim) + RowSumOutSize(blockDim) + OnesBufSize();
#if defined(R116_KV_OUTER_PIN) && R116_KV_OUTER_PIN
    const uint64_t r116Need = R116WorkSpaceSize(blockDim);
    return (r116Need > base) ? r116Need : base;
#else
    return base;
#endif
}
} // namespace fa_metadata

// Static-tiling-only metadata arguments. Per-call values (page/block sizes,
// scale/softcap, mask/window) are carried in FAInferRuntimeData and are never
// serialized into the reusable scheduler metadata.
struct FAMetadataArgs {
    uint64_t seqlensQAddr;
    uint64_t cacheSeqlensAddr;
    uint64_t metaOutAddr;
    uint32_t batch;
    uint32_t numHeads;
    uint32_t numHeadsK;
    uint32_t embeddingSize;
    uint32_t embeddingSizeV;
    uint32_t maxQSeqlen;
    uint32_t blockDim;
    uint32_t isVarlen;
    uint32_t isVarlenKv;
    uint32_t numSplits;
    // 1 when the call is sliding-window / local attention after host window
    // rewrite. FD must stay off: SWA valid keys sit in the last KV stacks, and
    // split-KV combine of the empty prefix tiles is wrong. Matches host tiling.
    uint32_t isLocal;
};

// CPU-computed launch payload. AICPU writes only this small, private runtime
// buffer; reusable static metadata is neither read nor modified. Writing it
// through AICPU (rather than a synchronous host->device memcpy) keeps the
// explicit-metadata forward path capture-safe under NPU graph capture.
struct FARuntimeArgs {
    uint64_t runtimeAddr;
    FAInferRuntimeData runtime;
};

#endif
