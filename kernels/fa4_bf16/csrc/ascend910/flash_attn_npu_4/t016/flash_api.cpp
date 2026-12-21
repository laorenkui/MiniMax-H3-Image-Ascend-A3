// Private inference-only entry. Plan construction is outside timing and graph capture.
#include <ATen/ATen.h>
#include <array>
#include <cmath>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <ATen/DeviceGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <runtime/rt_ffts.h>
#include <tiling/platform/platform_ascendc.h>
#include "../aicpu_launch.hpp"
#include "../fa_metadata_args.h"
#include "catlass/catlass.hpp"
#include "../fwd_dispatch.hpp"

#ifndef R72_MODE2_MIX_POST
#define R72_MODE2_MIX_POST 0
#endif
#ifndef R110_RUNTIME_GATE
#define R110_RUNTIME_GATE 0
#endif
#ifndef R110_BF16_ROWSUM
#define R110_BF16_ROWSUM 1
#endif
#ifndef R118_CERT_ENABLE
#define R118_CERT_ENABLE 0
#endif
#if R72_MODE2_MIX_POST
#include <torch_npu/csrc/core/NPUBridge.h>
#endif
namespace {
constexpr float scale128 = 0.08838834764831845f;
using at::Tensor;

template <typename T>
Tensor deviceCopy(const T& value, at::Device device)
{
    auto bytes = at::from_blob(const_cast<T*>(&value), {sizeof(T)}, at::kByte);
    return bytes.to(device, at::kByte, false, true);
}

bool plainFormat(const Tensor& x)
{
    const auto format = at_npu::native::get_npu_format(x);
    return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW;
}

void checkInput(const Tensor& x)
{
    TORCH_CHECK(x.device().type() == at::kPrivateUse1 && x.scalar_type() == at::kBFloat16 &&
                x.is_contiguous() && !x.is_neg() && x.dim() == 4 && x.size(0) == 1 &&
                (x.size(1) == 28 || x.size(1) == 56) && x.size(2) >= 256 && x.size(3) == 128,
                "expected contiguous BF16 NPU [1,28|56,S>=256,128]");
    TORCH_CHECK(plainFormat(x), "Q/K/V require dense physical storage");
    TORCH_CHECK(x.size(2) <= UINT32_MAX / 128U, "BNSD head stride exceeds the kernel ABI");
}

bool overlaps(const Tensor& a, const Tensor& b)
{
    auto first = reinterpret_cast<uintptr_t>(a.data_ptr());
    auto second = reinterpret_cast<uintptr_t>(b.data_ptr());
    return first <= second ? second - first < a.nbytes() : first - second < b.nbytes();
}


#if R118_CERT_ENABLE
// [V48_R118_HOST_CERT]
// Explicit one-shot device certificate object binding exact QKV spans/shapes/stream/generation
// across producer (plans[0].run_with_gemm_qkv_post) and consumer (plans[1].run_certified).
struct R118Cert {
    static constexpr int64_t BUF_BYTES = 65536;
    static constexpr uint32_t THRESH_MAGIC = 0x52313138U;
    static constexpr double QK_ROUND_FACTOR = 1.04;
    static constexpr double PV_LOG_CAP = 87.0;
    static constexpr double EXP_UNDERFLOW_CAP = 85.0;
    static constexpr double EPS_DOT = 1e-4;
    static constexpr double EPS_EXP_ACC = 0.05;

    Tensor buf; // 64 KiB contiguous uint8 NPU tensor, 512B aligned
    at::Device dev;
    aclrtStream stream = nullptr;
    uintptr_t qLo = 0, kLo = 0, vLo = 0;
    size_t qLen = 0, kLen = 0, vLen = 0;
    int64_t heads = 0;
    int64_t used = 0;
    int64_t padded = 0;
    uint32_t expectedProducers = 0U;
    uint32_t generation = 0U;
    uint64_t qkvWriteEpoch = 0ULL;
    bool fullCoverage = false;
    bool valid = false;
    bool consumed = true;

    using StorageEpochKey = std::pair<int, uintptr_t>;
    static std::mutex& epochMutex() { static std::mutex mu; return mu; }
    static std::map<StorageEpochKey, uint64_t>& epochMap() { static std::map<StorageEpochKey, uint64_t> mp; return mp; }
    static StorageEpochKey storageKey(const Tensor& t)
    {
        const void* base = t.has_storage() ? t.storage().data_ptr().get() : nullptr;
        const uintptr_t addr = (base != nullptr) ? reinterpret_cast<uintptr_t>(base)
                                                 : reinterpret_cast<uintptr_t>(t.data_ptr());
        return StorageEpochKey{static_cast<int>(t.device().index()), addr};
    }
    static uint64_t bumpQkvWriteEpochLocked(const Tensor& q, const Tensor& k, const Tensor& v)
    {
        static uint64_t seq = 0ULL;
        const StorageEpochKey kq = storageKey(q);
        const StorageEpochKey kk = storageKey(k);
        const StorageEpochKey kv = storageKey(v);
        auto& mp = epochMap();
        if (mp.size() > 65536U - 3U) {
            mp.clear(); // Fail-closed strict cap (<=65536 after 3 inserts): cleared keys see mp.end() -> M0
        }
        const uint64_t e = ++seq;
        mp[kq] = e;
        mp[kk] = e;
        mp[kv] = e;
        return e;
    }
    static bool checkQkvWriteEpochLocked(const Tensor& q, const Tensor& k, const Tensor& v, uint64_t expect)
    {
        if (expect == 0ULL) {
            return false;
        }
        const StorageEpochKey kq = storageKey(q);
        const StorageEpochKey kk = storageKey(k);
        const StorageEpochKey kv = storageKey(v);
        auto& mp = epochMap();
        auto iq = mp.find(kq);
        auto ik = mp.find(kk);
        auto iv = mp.find(kv);
        return (iq != mp.end() && iq->second == expect) &&
               (ik != mp.end() && ik->second == expect) &&
               (iv != mp.end() && iv->second == expect);
    }
    std::array<uint32_t, 3> lastThreshKey = {0U, 0U, 0U};
    std::map<std::array<uint32_t, 3>, Tensor> threshCache;

    explicit R118Cert(const Tensor& device_ref) : dev(device_ref.device())
    {
        TORCH_CHECK(dev.type() == at::kPrivateUse1, "R118Cert requires an NPU reference tensor");
        const c10::OptionalDeviceGuard guard(dev);
        buf = at::zeros({BUF_BYTES}, device_ref.options().dtype(at::kByte));
        TORCH_CHECK((reinterpret_cast<uintptr_t>(buf.data_ptr()) % 512U) == 0U,
                    "R118Cert buffer must be 512-byte aligned");
    }

    static uint32_t f32Bits(float f)
    {
        uint32_t u = 0U;
        __builtin_memcpy(&u, &f, sizeof(u));
        return u;
    }

    static float roundDownF32(double x)
    {
        if (!std::isfinite(x) || x <= 0.0) {
            return -1.0f;
        }
        float f = static_cast<float>(x);
        if (!std::isfinite(f) || f <= 0.0f) {
            return -1.0f;
        }
        if (static_cast<double>(f) > x) {
            f = std::nextafterf(f, 0.0f);
        }
        // Extra 1 ULP conservative safety step downward
        f = std::nextafterf(f, 0.0f);
        return (f >= 0.0f) ? f : -1.0f;
    }

    static std::array<uint32_t, 80> buildThreshBlob(int64_t seqLen, int64_t numHeads, double csM1)
    {
        std::array<uint32_t, 80> blob{};
        const double logN = std::log(static_cast<double>(seqLen > 1 ? seqLen : 1));
        const double logP = std::log(1.0 + 1.0 / 256.0);
        const double ln2 = std::log(2.0);
        const double mulSafety = 1.0 + std::ldexp(1.0, -22); // covers FP32 RN in uQ * uK
        for (int e = 0; e < 64; ++e) {
            if (e == 63 || !std::isfinite(csM1) || csM1 <= 0.0) {
                blob[e] = f32Bits(-1.0f);
                continue;
            }
            const double pvCap = PV_LOG_CAP - logN - static_cast<double>(e) * ln2 - logP - EPS_EXP_ACC;
            double bCap = csM1;
            if (EXP_UNDERFLOW_CAP < bCap) bCap = EXP_UNDERFLOW_CAP;
            if (pvCap < bCap) bCap = pvCap;
            bCap -= EPS_DOT;
            if (bCap <= 0.0) {
                blob[e] = f32Bits(-1.0f);
                continue;
            }
            const double ratio = bCap / QK_ROUND_FACTOR;
            const double t64 = (ratio * ratio) / mulSafety;
            blob[e] = f32Bits(roundDownF32(t64));
        }
        blob[64] = THRESH_MAGIC;
        blob[65] = static_cast<uint32_t>(seqLen);
        blob[66] = static_cast<uint32_t>(numHeads);
        blob[67] = f32Bits(static_cast<float>(csM1));
        return blob;
    }

    void ensureThresholds(int64_t seqLen, int64_t numHeads, double csM1)
    {
        const float csF = static_cast<float>(csM1);
        const std::array<uint32_t, 3> key = {
            static_cast<uint32_t>(seqLen),
            static_cast<uint32_t>(numHeads),
            f32Bits(csF),
        };
        if (lastThreshKey == key) {
            return;
        }
        auto it = threshCache.find(key);
        if (it == threshCache.end()) {
            auto blob = buildThreshBlob(seqLen, numHeads, static_cast<double>(csF));
            it = threshCache.emplace(key, deviceCopy(blob, dev)).first;
        }
        buf.narrow(0, 64, 320).copy_(it->second, true);
        lastThreshKey = key;
    }

    uint32_t nextGeneration()
    {
        ++generation;
        if (generation == 0U || generation > 0x00FFFFFFU) {
            buf.narrow(0, 1536, 2048).zero_();
            generation = 1U;
        }
        return generation;
    }

    void invalidateLocked()
    {
        valid = false;
        consumed = true;
        fullCoverage = false;
    }

    void invalidate()
    {
        std::lock_guard<std::mutex> lk(epochMutex());
        invalidateLocked();
    }

    pybind11::dict read_diag() const
    {
        const c10::OptionalDeviceGuard guard(dev);
        Tensor host = buf.narrow(0, 0, 1408).to(at::kCPU, at::kByte, false, true);
        const auto* u32 = reinterpret_cast<const uint32_t*>(host.data_ptr<uint8_t>());
        const auto* f32 = reinterpret_cast<const float*>(host.data_ptr<uint8_t>());
        const uint64_t safeMask = (static_cast<uint64_t>(u32[1]) << 32U) | static_cast<uint64_t>(u32[0]);
        const uint64_t nfMask = (static_cast<uint64_t>(u32[3]) << 32U) | static_cast<uint64_t>(u32[2]);
        const uint32_t nH = (u32[5] <= 56U) ? u32[5] : 56U;
        pybind11::list q2L, k2L, vL, flL;
        for (uint32_t h = 0U; h < nH; ++h) {
            const uint32_t base = 128U + h * 4U;
            q2L.append(f32[base + 0U]);
            k2L.append(f32[base + 1U]);
            vL.append(f32[base + 2U]);
            flL.append(u32[base + 3U]);
        }
        pybind11::dict d;
        d["safe_mask"] = safeMask;
        d["nonfinite_mask"] = nfMask;
        d["status_flags"] = u32[4];
        d["num_heads"] = u32[5];
        d["expected_producers"] = u32[6];
        d["actual_producers_done"] = u32[7];
        d["safe_count"] = u32[8];
        d["unsafe_count"] = u32[9];
        d["reduced_gen"] = u32[10];
        d["seq_len"] = u32[11];
        d["valid"] = valid;
        d["consumed"] = consumed;
        d["generation"] = generation;
        d["head_q2_max"] = q2L;
        d["head_k2_max"] = k2L;
        d["head_v_abs_max"] = vL;
        d["head_flags"] = flL;
        return d;
    }
};
#endif

struct Plan {
    int64_t seqlen;
    int64_t actual_seqlen;
    int64_t heads;
    FwdLaunchArgs args{};
    Tensor lengths, metadata, regular, prescaled, workspace, lse;
    mutable std::map<std::array<uint32_t, 7>, Tensor> aux_descs;
    mutable std::map<std::array<uint32_t, 3>, Tensor> r110_rts;
    static uint32_t rtFloatBits(float f)
    {
        uint32_t u = 0U;
        __builtin_memcpy(&u, &f, sizeof(u));
        return u;
    }
    uint8_t* selectRuntimePtr(float scaleValue, int64_t r110_mode, double logit_shift, at::Device dev) const
    {
        TORCH_CHECK(r110_mode == 0 || r110_mode == 1 || r110_mode == 2,
                    "r110_mode must be 0 (shifted), 1 (zero-shift), or 2 (constant-shift)");
        if (r110_mode == 0) {
            return (scaleValue == 1.0f ? prescaled : regular).data_ptr<uint8_t>();
        }
        const float shiftF = (r110_mode == 2) ? static_cast<float>(logit_shift) : 0.0f;
        const std::array<uint32_t, 3> rkey = {
            rtFloatBits(scaleValue), static_cast<uint32_t>(r110_mode), rtFloatBits(shiftF),
        };
        auto it = r110_rts.find(rkey);
        if (it == r110_rts.end()) {
            FAInferRuntimeData rt{};
            rt.numBlocks = static_cast<uint32_t>(r110_mode);
            rt.blockSize = 128U;
            rt.scaleValue = scaleValue;
            rt.softcapValue = shiftF;
            it = r110_rts.emplace(rkey, deviceCopy(rt, dev)).first;
        }
        return it->second.data_ptr<uint8_t>();
    }
#if R72_MODE2_MIX_POST
    mutable std::map<std::array<uint32_t, 16>, Tensor> aux_post_descs;
    static constexpr uint32_t R72_AUX_MODE_POST = 3U;
    static constexpr uint32_t R72_POST_MAGIC = 0x52373200U;
    struct ByteSpan {
        uintptr_t lo;
        size_t len;
    };
    static bool spansOverlap(ByteSpan a, ByteSpan b)
    {
        if (a.len == 0U || b.len == 0U) {
            return false;
        }
        return a.lo <= b.lo ? (b.lo - a.lo) < a.len : (a.lo - b.lo) < b.len;
    }
    static ByteSpan contiguousSpan(const Tensor& t)
    {
        return ByteSpan{reinterpret_cast<uintptr_t>(t.data_ptr()), t.nbytes()};
    }
    static ByteSpan validateCanonicalNzShard(const Tensor& b, at::Device dev, int64_t wantK, int64_t wantN,
                                             const char* msg)
    {
        TORCH_CHECK(b.device() == dev && b.scalar_type() == at::kBFloat16 && !b.is_neg() && b.dim() == 2 &&
                        at_npu::native::get_npu_format(b) == ACL_FORMAT_FRACTAL_NZ,
                    msg);
        TORCH_CHECK(b.size(0) == wantK && b.size(1) == wantN && b.is_contiguous() && b.storage_offset() == 0 &&
                        b.data_ptr() != nullptr,
                    msg);
        // H-04 / H-04b FIXED: Canonical 16x16-aligned BF16 FRACTAL_NZ [wantK, wantN] occupies exact wantK * wantN * 2 B
        // AND must have matching NPUStorageDesc base_sizes_={wantK,wantN}, base_strides_={wantN,1}, base_offset_==0,
        // and physical 4D fractal storage_sizes_={wantN/16, wantK/16, 16, 16}.
        // Rejects undersized broadcast views, row-sliced views, AND equal-capacity reshaped NZ views (e.g. [2688,512]->[5376,256])!
        const size_t reqBytes = static_cast<size_t>(wantK) * static_cast<size_t>(wantN) * 2U;
        TORCH_CHECK(b.storage().nbytes() == reqBytes,
                    "FRACTAL_NZ weight shard must have exact canonical storage size (no broadcast or sliced NZ views)");
        const auto* npu_impl = static_cast<const torch_npu::NPUStorageImpl*>(b.storage().unsafeGetStorageImpl());
        TORCH_CHECK(npu_impl != nullptr, "FRACTAL_NZ weight shard missing NPUStorageImpl");
        const auto& desc = npu_impl->npu_desc_;
        TORCH_CHECK(desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ && desc.base_offset_ == 0 &&
                        desc.base_sizes_.size() == 2 && desc.base_sizes_[0] == wantK && desc.base_sizes_[1] == wantN &&
                        desc.base_strides_.size() == 2 && desc.base_strides_[0] == wantN &&
                        desc.base_strides_[1] == 1 && desc.storage_sizes_.size() == 4 &&
                        desc.storage_sizes_[0] == (wantN / 16) && desc.storage_sizes_[1] == (wantK / 16) &&
                        desc.storage_sizes_[2] == 16 && desc.storage_sizes_[3] == 16,
                    "FRACTAL_NZ NPUStorageDesc mismatch (rejects equal-capacity reshaped/transposed NZ views)");
        return ByteSpan{reinterpret_cast<uintptr_t>(b.data_ptr()), reqBytes};
    }
    static ByteSpan strided2DSpan(const Tensor& t, int64_t rows, int64_t cols)
    {
        if (rows <= 0 || cols <= 0) {
            return ByteSpan{0U, 0U};
        }
        const uint64_t elems =
            static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(t.stride(0)) + static_cast<uint64_t>(cols);
        return ByteSpan{reinterpret_cast<uintptr_t>(t.data_ptr()),
                        static_cast<size_t>(elems * static_cast<uint64_t>(t.element_size()))};
    }
    static uint32_t floatToBits(float f)
    {
        uint32_t u = 0U;
        __builtin_memcpy(&u, &f, sizeof(u));
        return u;
    }
    ByteSpan validateRingWorkspace(int64_t ws_need) const
    {
        TORCH_CHECK(workspace.is_contiguous() && workspace.scalar_type() == at::kByte &&
                        workspace.device() == lengths.device() && workspace.numel() >= ws_need,
                    "workspace too small or mutated for R72 ring");
        TORCH_CHECK(workspace.data_ptr<uint8_t>() == args.workspaceDevice && args.workspaceDevice != nullptr,
                    "workspace storage pointer diverged from Plan::args.workspaceDevice");
        TORCH_CHECK((reinterpret_cast<uintptr_t>(args.workspaceDevice) % 512U) == 0U,
                    "workspace base address must be 512-byte aligned for R72 ring");
        return ByteSpan{reinterpret_cast<uintptr_t>(args.workspaceDevice), static_cast<size_t>(ws_need)};
    }
#endif

    Plan(const Tensor& q, bool aicpu, const c10::optional<Tensor>& shared_workspace = c10::nullopt)
    {
        checkInput(q);
        const c10::OptionalDeviceGuard guard(device_of(q));
        heads = q.size(1);
        seqlen = q.size(2);
        actual_seqlen = seqlen;
        const auto stream = c10_npu::getCurrentNPUStream();
        args.aclStream = stream.stream(false);
        args.kv_seqlen_allocated = seqlen;
        args.launchBlockDim = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        TORCH_CHECK(args.launchBlockDim > 0, "no AIC cores");
        uint32_t fftsLength = 0;
        TORCH_CHECK(rtGetC2cCtrlAddr(&args.fftsAddr, &fftsLength) == 0, "rtGetC2cCtrlAddr failed");
        auto bytes = q.options().dtype(at::kByte);
        lengths = at::full({1}, seqlen, q.options().dtype(at::kInt));
        uint32_t n = args.launchBlockDim;
        const int64_t ws_bytes = static_cast<int64_t>(fa_metadata::WorkSpaceSize(n));
        if (shared_workspace.has_value()) {
            const Tensor& sw = shared_workspace.value();
            TORCH_CHECK(sw.device() == q.device() && sw.scalar_type() == at::kByte && sw.is_contiguous() &&
                            sw.numel() >= ws_bytes,
                        "shared_workspace must be contiguous uint8 NPU tensor >= WorkSpaceSize");
            workspace = sw;
        } else {
            workspace = at::empty({ws_bytes}, bytes);
        }
#if R72_MODE2_MIX_POST
        TORCH_CHECK((reinterpret_cast<uintptr_t>(workspace.data_ptr()) % 512U) == 0U,
                    "workspace must be 512-byte aligned for R72 ring");
#endif
        if (aicpu) {
            metadata = at::empty({sizeof(FAInferStaticTilingData)}, bytes);
            FAMetadataArgs md{};
            md.batch = 1;
            md.numHeads = md.numHeadsK = heads;
            md.embeddingSize = md.embeddingSizeV = 128;
            md.maxQSeqlen = seqlen;
            md.blockDim = n;
            md.numSplits = 1;
            md.cacheSeqlensAddr = reinterpret_cast<uint64_t>(lengths.data_ptr());
            md.metaOutAddr = reinterpret_cast<uint64_t>(metadata.data_ptr());
            auto init = [md, owner = args.aclStream]() mutable -> int {
                fa_aicpu::fa_metadata_v4_launch(&md, sizeof(md), owner);
                return 0;
            };
            at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_metadata", init);
        } else {
            FAInferStaticTilingData md{};
            md.batch = md.numSplits = 1;
            md.numHeads = md.kvHeads = heads;
            md.embeddingSize = md.embeddingSizeV = 128;
            md.maxQSeqlen = md.maxKvSeqlen = seqlen;
            md.totalTaskNum = md.firstBatchTaskNum = heads * ((seqlen + 127) / 128);
            md.mm1OutSize = fa_metadata::Mm1OutSize(n);
            md.smOnlineOutSize = fa_metadata::SmOnlineOutSize(n);
            md.mm2OutSize = fa_metadata::Mm2OutSize(n);
            md.UpdateSize = fa_metadata::UpdateOutSize(n);
            md.workSpaceSize = fa_metadata::WorkSpaceSize(n);
            metadata = deviceCopy(md, q.device());
        }
        FAInferRuntimeData rt{};
        rt.blockSize = 128;
        rt.scaleValue = scale128;
        regular = deviceCopy(rt, q.device());
        rt.scaleValue = 1.0f;
        prescaled = deviceCopy(rt, q.device());
        (void)selectRuntimePtr(1.0f, 1, 0.0, q.device());
        (void)selectRuntimePtr(1.0f, 2, 20.0, q.device());
#if T016_WRITE_LSE
        lse = at::empty({1, heads, seqlen}, q.options().dtype(at::kFloat));
        args.softmaxLseDevice = static_cast<uint8_t*>(lse.data_ptr());
#endif
        args.workspaceDevice = workspace.data_ptr<uint8_t>();
        args.tilingDevice = metadata.data_ptr<uint8_t>();
        args.kvSeqDevice = static_cast<uint8_t*>(lengths.data_ptr());
    }

    void set_actual_seqlen(int64_t actual_s)
    {
        TORCH_CHECK(actual_s >= 256 && actual_s <= seqlen,
                    "actual_s must be in [256, allocated seqlen]");
        const c10::OptionalDeviceGuard guard(device_of(lengths));
        actual_seqlen = actual_s;
        lengths.fill_(static_cast<int32_t>(actual_s));
        const uint32_t n = args.launchBlockDim;
        FAInferStaticTilingData md{};
        md.batch = md.numSplits = 1;
        md.numHeads = md.kvHeads = static_cast<uint32_t>(heads);
        md.embeddingSize = md.embeddingSizeV = 128;
        md.maxQSeqlen = md.maxKvSeqlen = static_cast<uint32_t>(actual_s);
        md.totalTaskNum = md.firstBatchTaskNum = static_cast<uint32_t>(heads) * static_cast<uint32_t>((actual_s + 127) / 128);
        md.mm1OutSize = fa_metadata::Mm1OutSize(n);
        md.smOnlineOutSize = fa_metadata::SmOnlineOutSize(n);
        md.mm2OutSize = fa_metadata::Mm2OutSize(n);
        md.UpdateSize = fa_metadata::UpdateOutSize(n);
        md.workSpaceSize = fa_metadata::WorkSpaceSize(n);
        auto bytes = at::from_blob(reinterpret_cast<uint8_t*>(&md), {sizeof(md)}, at::kByte);
        metadata.copy_(bytes, false);
    }

    void run(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, double scale,
             int64_t r110_mode = 0, double logit_shift = 0.0) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan device, head count, or length mismatch");
        }
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({1,seqlen,heads,128}), "expected contiguous BF16 NPU [1,S,H,128]");
        TORCH_CHECK(!out.is_neg() && plainFormat(out), "out requires dense physical storage");
        TORCH_CHECK(!overlaps(q,k) && !overlaps(q,v) && !overlaps(k,v) && !overlaps(q,out) &&
                    !overlaps(k,out) && !overlaps(v,out), "Q/K/V/out byte ranges must be disjoint");
        const float scaleValue = static_cast<float>(scale);
        TORCH_CHECK(scaleValue == 1.0f || scaleValue == scale128, "expected scale=1 or 1/sqrt(128)");
        const c10::OptionalDeviceGuard guard(device_of(q));
        auto stream = c10_npu::getCurrentNPUStream();
        TORCH_CHECK(stream.stream(false) == args.aclStream, "use the stream that created the plan");
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = selectRuntimePtr(scaleValue, r110_mode, logit_shift, q.device());
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(out.data_ptr());
        auto invoke = [launch]() -> int {
            launch_fwd_dispatch(0, launch);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer", invoke);
    }

#if R118_CERT_ENABLE
    void reduce_cert_only(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out,
                          R118Cert& cert, double cs_m1 = 75.0) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan device, head count, or length mismatch");
        }
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({1, seqlen, heads, 128}), "expected contiguous BF16 NPU [1,S,H,128]");
        TORCH_CHECK(cert.dev == q.device() && cert.buf.is_contiguous() && cert.buf.numel() >= R118Cert::BUF_BYTES,
                    "R118Cert device/buffer mismatch");
        const c10::OptionalDeviceGuard guard(device_of(q));
        auto stream = c10_npu::getCurrentNPUStream();
        TORCH_CHECK(stream.stream(false) == args.aclStream, "use the stream that created the plan");
        std::lock_guard<std::mutex> epochLk(R118Cert::epochMutex());
        TORCH_CHECK(cert.stream == nullptr || cert.stream == args.aclStream,
                    "R118Cert cross-stream mismatch in reduce_cert_only");
        cert.ensureThresholds(actual_seqlen, heads, cs_m1);
        const uint32_t expProd = (cert.expectedProducers >= 1U && cert.expectedProducers <= 64U)
                                     ? cert.expectedProducers
                                     : (args.launchBlockDim * 2U);
        const uint32_t gen = (cert.generation != 0U) ? cert.generation : 1U;
        FwdLaunchArgs launch = args;
        launch.launchBlockDim = 1U;
        launch.runtimeDevice = prescaled.data_ptr<uint8_t>();
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(out.data_ptr());
        launch.certDevice = cert.buf.data_ptr<uint8_t>();
        launch.certPass = 2U;
        launch.certProducers = (gen << 8U) | (expProd & 0xFFU);
        auto invoke = [launch]() -> int { launch_fwd_dispatch(0, launch); return 0; };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r118_reduce", invoke);
    }

    void run_certified(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, double scale,
                       R118Cert& cert, double cs_m1 = 75.0, bool force_m0 = false) const
    {
        std::unique_lock<std::mutex> epochLk(R118Cert::epochMutex());
        // Consume one-shot certificate unconditionally on entry (fail-closed against replay).
        const bool wasValid = cert.valid && !cert.consumed && cert.fullCoverage;
        cert.consumed = true;
        cert.valid = false;

        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan device, head count, or length mismatch");
        }
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({1, seqlen, heads, 128}), "expected contiguous BF16 NPU [1,S,H,128]");
        TORCH_CHECK(!out.is_neg() && plainFormat(out), "out requires dense physical storage");
        TORCH_CHECK(!overlaps(q, k) && !overlaps(q, v) && !overlaps(k, v) && !overlaps(q, out) &&
                    !overlaps(k, out) && !overlaps(v, out), "Q/K/V/out byte ranges must be disjoint");
        const float scaleValue = static_cast<float>(scale);
        TORCH_CHECK(scaleValue == 1.0f || scaleValue == scale128, "expected scale=1 or 1/sqrt(128)");
        const c10::OptionalDeviceGuard guard(device_of(q));
        auto stream = c10_npu::getCurrentNPUStream();
        TORCH_CHECK(stream.stream(false) == args.aclStream, "use the stream that created the plan");

        const bool spanMatch =
            wasValid &&
            cert.dev == q.device() &&
            cert.stream == args.aclStream &&
            cert.buf.is_contiguous() &&
            cert.buf.numel() >= R118Cert::BUF_BYTES &&
            !overlaps(cert.buf, q) && !overlaps(cert.buf, k) && !overlaps(cert.buf, v) &&
            !overlaps(cert.buf, out) && !overlaps(cert.buf, workspace) &&
            cert.qLo == reinterpret_cast<uintptr_t>(q.data_ptr()) && cert.qLen == q.nbytes() &&
            cert.kLo == reinterpret_cast<uintptr_t>(k.data_ptr()) && cert.kLen == k.nbytes() &&
            cert.vLo == reinterpret_cast<uintptr_t>(v.data_ptr()) && cert.vLen == v.nbytes() &&
            cert.heads == heads &&
            cert.padded == seqlen &&
            cert.used == actual_seqlen &&
            cert.generation != 0U &&
            R118Cert::checkQkvWriteEpochLocked(q, k, v, cert.qkvWriteEpoch) &&
            cert.expectedProducers >= 1U && cert.expectedProducers <= 64U;

        if (force_m0 || !spanMatch || scaleValue != 1.0f || !std::isfinite(cs_m1) || cs_m1 <= 0.0) {
            epochLk.unlock();
            run(q, k, v, out, scale, 0, 0.0);
            return;
        }

        // Hold epochLk across ensureThresholds + reduce/safe/unsafe enqueues so no concurrent
        // producer can interleave a qkv_post write between epoch validation and FA_PASS_SAFE enqueue!
        cert.ensureThresholds(actual_seqlen, heads, cs_m1);
        const uint32_t certTag = (cert.generation << 8U) | (cert.expectedProducers & 0xFFU);
        uint8_t* certPtr = cert.buf.data_ptr<uint8_t>();

        // 1. Reduce per-AIV partials -> immutable safeHeadMask
        {
            FwdLaunchArgs red = args;
            red.launchBlockDim = 1U;
            red.runtimeDevice = prescaled.data_ptr<uint8_t>();
            red.qDevice = static_cast<uint8_t*>(q.data_ptr());
            red.kDevice = static_cast<uint8_t*>(k.data_ptr());
            red.vDevice = static_cast<uint8_t*>(v.data_ptr());
            red.oDevice = static_cast<uint8_t*>(out.data_ptr());
            red.certDevice = certPtr;
            red.certPass = 2U;
            red.certProducers = certTag;
            auto invoke = [red]() -> int { launch_fwd_dispatch(0, red); return 0; };
            at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r118_reduce", invoke);
        }
        // 2. FA_PASS_SAFE: KvPin<1U> (or DualQ<1U> for S<2048) on certified safe heads
        {
            FwdLaunchArgs safe = args;
            safe.runtimeDevice = selectRuntimePtr(1.0f, 1, 0.0, q.device());
            safe.qDevice = static_cast<uint8_t*>(q.data_ptr());
            safe.kDevice = static_cast<uint8_t*>(k.data_ptr());
            safe.vDevice = static_cast<uint8_t*>(v.data_ptr());
            safe.oDevice = static_cast<uint8_t*>(out.data_ptr());
            safe.certDevice = certPtr;
            safe.certPass = 3U;
            safe.certProducers = certTag;
            auto invoke = [safe]() -> int { launch_fwd_dispatch(0, safe); return 0; };
            at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r118_safe", invoke);
        }
        // 3. FA_PASS_UNSAFE: DualQ<0U> on remaining unsafe heads (or all heads if reducer failed)
        {
            FwdLaunchArgs uns = args;
            uns.runtimeDevice = selectRuntimePtr(1.0f, 0, 0.0, q.device());
            uns.qDevice = static_cast<uint8_t*>(q.data_ptr());
            uns.kDevice = static_cast<uint8_t*>(k.data_ptr());
            uns.vDevice = static_cast<uint8_t*>(v.data_ptr());
            uns.oDevice = static_cast<uint8_t*>(out.data_ptr());
            uns.certDevice = certPtr;
            uns.certPass = 4U;
            uns.certProducers = certTag;
            auto invoke = [uns]() -> int { launch_fwd_dispatch(0, uns); return 0; };
            at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r118_unsafe", invoke);
        }
    }
#endif

    void run_with_gemm(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, double scale,
                       const Tensor& aux_a, const Tensor& aux_b_nz, Tensor aux_c, int64_t mode = 1,
                       int64_t q_pair_begin = 0, int64_t q_pair_end = 0,
                       int64_t r110_mode = 0, double logit_shift = 0.0) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan device, head count, or length mismatch");
        }
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({1, seqlen, heads, 128}), "expected contiguous BF16 NPU [1,S,H,128]");
        TORCH_CHECK(!out.is_neg() && plainFormat(out), "out requires dense physical storage");
        TORCH_CHECK(aux_a.device() == q.device() && aux_a.scalar_type() == at::kBFloat16 && aux_a.is_contiguous() &&
                    aux_a.dim() == 2 && plainFormat(aux_a), "aux_a must be contiguous ND BF16 [M,K]");
        TORCH_CHECK(aux_b_nz.device() == q.device() && aux_b_nz.scalar_type() == at::kBFloat16 && aux_b_nz.dim() == 2 &&
                    at_npu::native::get_npu_format(aux_b_nz) == ACL_FORMAT_FRACTAL_NZ,
                    "aux_b_nz must be FRACTAL_NZ (format=29) BF16 [K,N]");
        TORCH_CHECK(aux_c.device() == q.device() && aux_c.scalar_type() == at::kBFloat16 && aux_c.is_contiguous() &&
                    aux_c.dim() == 2 && plainFormat(aux_c), "aux_c must be contiguous ND BF16 [M,N]");
        const int64_t M = aux_a.size(0);
        const int64_t K = aux_a.size(1);
        const int64_t N = aux_b_nz.size(1);
        TORCH_CHECK(aux_b_nz.size(0) == K && aux_c.size(0) == M && aux_c.size(1) == N,
                    "aux GEMM shape mismatch");
        TORCH_CHECK(M >= 16 && K >= 16 && N >= 16 && (M % 16) == 0 && (K % 16) == 0 && (N % 16) == 0,
                    "aux GEMM M,K,N must be positive multiples of 16");
        TORCH_CHECK(mode == 1 || mode == 2, "mode must be 1 (co-sched) or 2 (gemm-only)");
        const float scaleValue = static_cast<float>(scale);
        TORCH_CHECK(scaleValue == 1.0f || scaleValue == scale128, "expected scale=1 or 1/sqrt(128)");
        const c10::OptionalDeviceGuard guard(device_of(q));
        auto stream = c10_npu::getCurrentNPUStream();
        TORCH_CHECK(stream.stream(false) == args.aclStream, "use the stream that created the plan");
        TORCH_CHECK(q_pair_begin >= 0 && q_pair_end >= 0, "q_pair_begin/end must be >= 0");
        const std::array<uint32_t, 7> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            static_cast<uint32_t>(mode), 0U,
            static_cast<uint32_t>(q_pair_begin), static_cast<uint32_t>(q_pair_end),
        };
        auto it = aux_descs.find(key);
        if (it == aux_descs.end()) {
            it = aux_descs.emplace(key, deviceCopy(key, q.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = selectRuntimePtr(scaleValue, r110_mode, logit_shift, q.device());
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(out.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b_nz.data_ptr());
        launch.vScaleDevice = static_cast<uint8_t*>(aux_c.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        auto invoke = [launch]() -> int {
            launch_fwd_dispatch(0, launch);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_aux_gemm", invoke);
    }

    void run_with_gemm_dual(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, double scale,
                            const Tensor& aux_a, const Tensor& aux_b0_nz, const Tensor& aux_b1_nz, Tensor aux_c,
                            int64_t mode = 2, int64_t split_mode = 1,
                            int64_t q_pair_begin = 0, int64_t q_pair_end = 0,
                            int64_t r110_mode = 0, double logit_shift = 0.0) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan device, head count, or length mismatch");
        }
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({1, seqlen, heads, 128}), "expected contiguous BF16 NPU [1,S,H,128]");
        TORCH_CHECK(!out.is_neg() && plainFormat(out), "out requires dense physical storage");
        TORCH_CHECK(aux_a.device() == q.device() && aux_a.scalar_type() == at::kBFloat16 && aux_a.is_contiguous() &&
                    aux_a.dim() == 2 && plainFormat(aux_a), "aux_a must be contiguous ND BF16 [M,K]");
        for (auto b : {&aux_b0_nz, &aux_b1_nz}) {
            TORCH_CHECK(b->device() == q.device() && b->scalar_type() == at::kBFloat16 && b->dim() == 2 &&
                        at_npu::native::get_npu_format(*b) == ACL_FORMAT_FRACTAL_NZ,
                        "aux_b shards must be FRACTAL_NZ (format=29) BF16");
        }
        TORCH_CHECK(aux_c.device() == q.device() && aux_c.scalar_type() == at::kBFloat16 && aux_c.is_contiguous() &&
                    aux_c.dim() == 2 && plainFormat(aux_c), "aux_c must be contiguous ND BF16 [M,N]");
        const int64_t M = aux_a.size(0);
        const int64_t K = aux_a.size(1);
        const int64_t N = aux_c.size(1);
        TORCH_CHECK(aux_c.size(0) == M && M >= 16 && K >= 16 && N >= 16 && (M % 16) == 0 && (K % 16) == 0 &&
                        (N % 16) == 0,
                    "dual aux GEMM shape mismatch");
        TORCH_CHECK(mode == 1 || mode == 2, "mode must be 1 or 2");
        TORCH_CHECK(split_mode == 1 || split_mode == 2 || split_mode == 3,
                    "split_mode must be 1 (K-cat), 2 or 3 (N-interleave)");
        if (split_mode == 1) {
            TORCH_CHECK((K % 512) == 0 && aux_b0_nz.size(0) == K / 2 && aux_b1_nz.size(0) == K / 2 &&
                            aux_b0_nz.size(1) == N && aux_b1_nz.size(1) == N,
                        "K-cat shard shape mismatch");
        } else {
            TORCH_CHECK((N % (512 * split_mode)) == 0 && aux_b0_nz.size(0) == K && aux_b1_nz.size(0) == K &&
                            aux_b0_nz.size(1) == N / 2 && aux_b1_nz.size(1) == N / 2,
                        "N-interleave shard shape mismatch");
        }
        const float scaleValue = static_cast<float>(scale);
        TORCH_CHECK(scaleValue == 1.0f || scaleValue == scale128, "expected scale=1 or 1/sqrt(128)");
        const c10::OptionalDeviceGuard guard(device_of(q));
        auto stream = c10_npu::getCurrentNPUStream();
        TORCH_CHECK(stream.stream(false) == args.aclStream, "use the stream that created the plan");
        TORCH_CHECK(q_pair_begin >= 0 && q_pair_end >= 0, "q_pair_begin/end must be >= 0");
        const std::array<uint32_t, 7> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            static_cast<uint32_t>(mode), static_cast<uint32_t>(split_mode),
            static_cast<uint32_t>(q_pair_begin), static_cast<uint32_t>(q_pair_end),
        };
        auto it = aux_descs.find(key);
        if (it == aux_descs.end()) {
            it = aux_descs.emplace(key, deviceCopy(key, q.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = selectRuntimePtr(scaleValue, r110_mode, logit_shift, q.device());
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(out.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b0_nz.data_ptr());
        launch.sinkDevice = static_cast<uint8_t*>(aux_b1_nz.data_ptr());
        launch.vScaleDevice = static_cast<uint8_t*>(aux_c.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        auto invoke = [launch]() -> int {
            launch_fwd_dispatch(0, launch);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_aux_gemm_dual", invoke);
    }
#if R72_MODE2_MIX_POST && V46_AUX_MODE2_XTILE
    void run_with_gemm_dual_ab(const Tensor& q, const Tensor& k, const Tensor& v, Tensor out, double scale,
                               const Tensor& aux_a0, const Tensor& aux_a1,
                               const Tensor& aux_b0_nz, const Tensor& aux_b1_nz, Tensor aux_c) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "dual_ab plan device, head count, or length mismatch");
        }
        TORCH_CHECK(actual_seqlen >= 256 && actual_seqlen <= 32768,
                    "dual_ab requires actual_seqlen in [256, 32768]");
        TORCH_CHECK(out.device() == q.device() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
                    out.sizes() == at::IntArrayRef({1, seqlen, heads, 128}), "expected contiguous BF16 NPU [1,S,H,128]");
        TORCH_CHECK(!out.is_neg() && plainFormat(out), "out requires dense physical storage");
        for (auto a : {&aux_a0, &aux_a1}) {
            TORCH_CHECK(a->device() == q.device() && a->scalar_type() == at::kBFloat16 && a->is_contiguous() &&
                        !a->is_neg() && a->dim() == 2 && plainFormat(*a),
                        "aux_a0/aux_a1 must be contiguous ND BF16 [M, 3584]");
        }
        const int64_t M = aux_a0.size(0);
        const int64_t Kh = aux_a0.size(1);
        const int64_t K = Kh * 2;
        TORCH_CHECK(aux_a1.size(0) == M && aux_a1.size(1) == Kh && Kh == 3584 &&
                    M >= 16 && (M % 16) == 0 && M <= static_cast<int64_t>(UINT32_MAX),
                    "dual_ab A shape mismatch (expected [M, 3584] with M%16==0)");
        TORCH_CHECK(aux_c.device() == q.device() && aux_c.scalar_type() == at::kBFloat16 && aux_c.is_contiguous() &&
                    !aux_c.is_neg() && aux_c.dim() == 2 && plainFormat(aux_c) &&
                    aux_c.size(0) == M && aux_c.size(1) == 5376,
                    "dual_ab aux_c must be contiguous ND BF16 [M, 5376]");
        const int64_t N = aux_c.size(1);
        const ByteSpan sB0 = validateCanonicalNzShard(aux_b0_nz, q.device(), Kh, N, "dual_ab FRACTAL_NZ B0 mismatch");
        const ByteSpan sB1 = validateCanonicalNzShard(aux_b1_nz, q.device(), Kh, N, "dual_ab FRACTAL_NZ B1 mismatch");
        const ByteSpan sA0 = contiguousSpan(aux_a0);
        const ByteSpan sA1 = contiguousSpan(aux_a1);
        const ByteSpan sC = contiguousSpan(aux_c);
        for (const ByteSpan& iSp : {sA0, sA1, sB0, sB1}) {
            TORCH_CHECK(!spansOverlap(sC, iSp), "dual_ab aux_c overlaps live input");
        }
        const float scaleValue = static_cast<float>(scale);
        TORCH_CHECK(scaleValue == 1.0f || scaleValue == scale128, "expected scale=1 or 1/sqrt(128)");
        const c10::OptionalDeviceGuard guard(device_of(q));
        TORCH_CHECK(c10_npu::getCurrentNPUStream().stream(false) == args.aclStream, "use the stream that created the plan");
        const std::array<uint32_t, 7> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            2U, 5U, 0U, 0U,
        };
        auto it = aux_descs.find(key);
        if (it == aux_descs.end()) {
            it = aux_descs.emplace(key, deviceCopy(key, q.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = selectRuntimePtr(scaleValue, 0, 0.0, q.device());
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(out.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a0.data_ptr());
        launch.auxPostPtr0 = static_cast<uint8_t*>(aux_a1.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b0_nz.data_ptr());
        launch.sinkDevice = static_cast<uint8_t*>(aux_b1_nz.data_ptr());
        launch.vScaleDevice = static_cast<uint8_t*>(aux_c.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        auto invoke = [launch]() -> int {
            launch_fwd_dispatch(0, launch);
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_aux_gemm_dual_ab", invoke);
    }
#endif
#if R72_MODE2_MIX_POST
    void run_with_gemm_ring_test(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& aux_a, const Tensor& aux_b0_nz, const Tensor& aux_b1_nz,
                                 Tensor aux_c, int64_t split_mode = 3) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan mismatch");
        }
        TORCH_CHECK(seqlen >= 256 && seqlen <= 32768, "Plan seqlen must be in [256, 32768]");
        TORCH_CHECK(aux_a.device() == q.device() && aux_a.scalar_type() == at::kBFloat16 && aux_a.is_contiguous() &&
                    !aux_a.is_neg() && aux_a.dim() == 2 && plainFormat(aux_a),
                    "aux_a must be contiguous ND BF16 [M,5376]");
        TORCH_CHECK(aux_c.device() == q.device() && aux_c.scalar_type() == at::kBFloat16 && aux_c.is_contiguous() &&
                    !aux_c.is_neg() && aux_c.dim() == 2 && plainFormat(aux_c),
                    "aux_c must be contiguous ND BF16 [M,N]");
        const int64_t M = aux_a.size(0), K = aux_a.size(1), N = aux_c.size(1);
        TORCH_CHECK(K == 5376 && M >= 16 && (M % 16) == 0 && M <= static_cast<int64_t>(UINT32_MAX) &&
                    N >= 256 && (N % 256) == 0 && N <= static_cast<int64_t>(UINT32_MAX) &&
                    ((N - 256) / 16) <= static_cast<int64_t>(UINT16_MAX) && aux_c.size(0) == M,
                    "ring_test shape or DataCopyParams dstStride out of bounds");
        const int64_t mTiles = (M + 127) / 128;
        const int64_t nTiles = N / 256;
        TORCH_CHECK(mTiles <= static_cast<int64_t>(UINT32_MAX) / nTiles, "ring_test tile count overflow");
        TORCH_CHECK(split_mode == 0 || split_mode == 2 || split_mode == 3, "invalid split_mode");
        ByteSpan sB0{0U, 0U};
        ByteSpan sB1{0U, 0U};
        if (split_mode == 0) {
            sB0 = validateCanonicalNzShard(aux_b0_nz, q.device(), K, N, "ring_test single FRACTAL_NZ B0 mismatch");
        } else {
            TORCH_CHECK((N % (512 * split_mode)) == 0, "ring_test N must be divisible by 512*split_mode");
            sB0 = validateCanonicalNzShard(aux_b0_nz, q.device(), K, N / 2, "ring_test dual FRACTAL_NZ B0 mismatch");
            sB1 = validateCanonicalNzShard(aux_b1_nz, q.device(), K, N / 2, "ring_test dual FRACTAL_NZ B1 mismatch");
        }
        const int64_t ws_need = static_cast<int64_t>(args.launchBlockDim) * 2LL * 65536LL;
        const ByteSpan ringSpan = validateRingWorkspace(ws_need);
        const ByteSpan sA = contiguousSpan(aux_a);
        const ByteSpan sC = contiguousSpan(aux_c);
        TORCH_CHECK(aux_a.data_ptr() != nullptr && aux_c.data_ptr() != nullptr,
                    "ring_test received null tensor data pointer");
        TORCH_CHECK(!spansOverlap(sC, ringSpan), "aux_c overlaps R72 ring workspace");
        for (const ByteSpan& oSp : {sC, ringSpan}) {
            for (const ByteSpan& iSp : {sA, sB0, sB1}) {
                TORCH_CHECK(!spansOverlap(oSp, iSp), "ring_test output/workspace overlaps live input");
            }
        }
        const c10::OptionalDeviceGuard guard(device_of(q));
        TORCH_CHECK(c10_npu::getCurrentNPUStream().stream(false) == args.aclStream, "stream mismatch");
        const std::array<uint32_t, 16> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            R72_AUX_MODE_POST, static_cast<uint32_t>(split_mode), 0U, R72_POST_MAGIC,
            4U, 0U, static_cast<uint32_t>(M), static_cast<uint32_t>(M), static_cast<uint32_t>(seqlen),
            0U, 0U, 0U, 0U,
        };
        auto it = aux_post_descs.find(key);
        if (it == aux_post_descs.end()) {
            it = aux_post_descs.emplace(key, deviceCopy(key, q.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = prescaled.data_ptr<uint8_t>();
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(aux_c.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b0_nz.data_ptr());
        launch.sinkDevice = (split_mode >= 2) ? static_cast<uint8_t*>(aux_b1_nz.data_ptr()) : nullptr;
        launch.vScaleDevice = static_cast<uint8_t*>(aux_c.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        launch.auxPostPtr0 = nullptr;
        launch.auxPostPtr1 = nullptr;
        launch.auxPostPtr2 = nullptr;
        auto invoke = [launch]() -> int { launch_fwd_dispatch(0, launch); return 0; };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r72_ring_test", invoke);
    }

    void run_with_gemm_qkv_post(Tensor bq, Tensor bk, Tensor bv,
                                const Tensor& aux_a, const Tensor& aux_b0_nz, const Tensor& aux_b1_nz,
                                const Tensor& rope, const Tensor& qw, const Tensor& kw,
                                int64_t used, int64_t padded, double eps, double q_scale,
                                int64_t split_mode = 3, int64_t row_base = 0, bool do_zero_tail = true
#if R118_CERT_ENABLE
                                , R118Cert* cert = nullptr
#endif
                                ) const
    {
        for (auto x : {&bq, &bk, &bv}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "bq/bk/bv must match plan");
        }
        TORCH_CHECK(seqlen >= 256 && seqlen <= 32768, "Plan seqlen must be in [256, 32768]");
        TORCH_CHECK(aux_a.device() == bq.device() && aux_a.scalar_type() == at::kBFloat16 && aux_a.is_contiguous() &&
                    !aux_a.is_neg() && aux_a.dim() == 2 && plainFormat(aux_a),
                    "aux_a must be contiguous ND BF16 [M,5376]");
        const int64_t rs = rope.stride(0);
        TORCH_CHECK(rope.device() == bq.device() && rope.scalar_type() == at::kBFloat16 && !rope.is_neg() &&
                    plainFormat(rope) && rope.dim() == 2 && rope.size(1) == 96 && rope.stride(1) == 1 &&
                    rs >= 96 && (rs % 16) == 0 && (rs / 16 - 6) <= static_cast<int64_t>(UINT16_MAX),
                    "rope must be ND BF16 [>=used,96] with stride(0) in [96, 1048656] and stride%16==0");
        TORCH_CHECK(qw.device() == bq.device() && kw.device() == bq.device() &&
                    qw.scalar_type() == at::kBFloat16 && kw.scalar_type() == at::kBFloat16 &&
                    !qw.is_neg() && !kw.is_neg() && plainFormat(qw) && plainFormat(kw) &&
                    qw.is_contiguous() && kw.is_contiguous() && qw.numel() >= 128 && kw.numel() >= 128,
                    "qw/kw must be contiguous ND BF16 numel>=128");
        const int64_t M = aux_a.size(0), K = aux_a.size(1), N = heads * 384;
        TORCH_CHECK(K == 5376 && M >= 16 && (M % 16) == 0 && (N == 10752 || N == 21504),
                    "QKV GEMM shape mismatch");
        TORCH_CHECK(split_mode == 0 || split_mode == 3, "QKV split_mode must be 0 or 3");
        ByteSpan sB0{0U, 0U};
        ByteSpan sB1{0U, 0U};
        if (split_mode == 3) {
            sB0 = validateCanonicalNzShard(aux_b0_nz, bq.device(), K, N / 2, "QKV dual FRACTAL_NZ B0 mismatch");
            sB1 = validateCanonicalNzShard(aux_b1_nz, bq.device(), K, N / 2, "QKV dual FRACTAL_NZ B1 mismatch");
        } else {
            sB0 = validateCanonicalNzShard(aux_b0_nz, bq.device(), K, N, "QKV single FRACTAL_NZ B0 mismatch");
        }
        TORCH_CHECK(row_base >= 0 && used > 0 && padded >= used && padded == seqlen &&
                    row_base <= padded && M <= (padded - row_base) && rope.size(0) >= used,
                    "QKV row_base/used/padded mismatch");
        const int64_t ws_need = static_cast<int64_t>(args.launchBlockDim) * 2LL * 65536LL;
        const ByteSpan ringSpan = validateRingWorkspace(ws_need);
        const ByteSpan sQ = contiguousSpan(bq);
        const ByteSpan sK = contiguousSpan(bk);
        const ByteSpan sV = contiguousSpan(bv);
        const ByteSpan sA = contiguousSpan(aux_a);
        const ByteSpan sRope = strided2DSpan(rope, used, 96);
        const ByteSpan sQw{reinterpret_cast<uintptr_t>(qw.data_ptr()), 128U * 2U};
        const ByteSpan sKw{reinterpret_cast<uintptr_t>(kw.data_ptr()), 128U * 2U};
        TORCH_CHECK(!spansOverlap(sQ, sK) && !spansOverlap(sQ, sV) && !spansOverlap(sK, sV) &&
                    !spansOverlap(sQ, ringSpan) && !spansOverlap(sK, ringSpan) && !spansOverlap(sV, ringSpan),
                    "bq/bk/bv/workspace must be mutually disjoint");
        for (const ByteSpan& oSp : {sQ, sK, sV, ringSpan}) {
            for (const ByteSpan& iSp : {sA, sB0, sB1, sRope, sQw, sKw}) {
                TORCH_CHECK(!spansOverlap(oSp, iSp), "qkv_post output/workspace overlaps live input");
            }
        }
        const c10::OptionalDeviceGuard guard(device_of(bq));
        TORCH_CHECK(c10_npu::getCurrentNPUStream().stream(false) == args.aclStream, "stream mismatch");
        const std::array<uint32_t, 16> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            R72_AUX_MODE_POST, static_cast<uint32_t>(split_mode), 0U, R72_POST_MAGIC,
            1U, static_cast<uint32_t>(row_base), static_cast<uint32_t>(row_base + M),
            static_cast<uint32_t>(used), static_cast<uint32_t>(padded),
            static_cast<uint32_t>(rs),
            floatToBits(static_cast<float>(eps)), floatToBits(static_cast<float>(q_scale)),
            do_zero_tail ? 1U : 0U,
        };
#if R118_CERT_ENABLE
        std::lock_guard<std::mutex> epochLk(R118Cert::epochMutex());
#endif
        auto it = aux_post_descs.find(key);
        if (it == aux_post_descs.end()) {
            it = aux_post_descs.emplace(key, deviceCopy(key, bq.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = prescaled.data_ptr<uint8_t>();
        launch.qDevice = static_cast<uint8_t*>(bq.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(bk.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(bv.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(bq.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b0_nz.data_ptr());
        launch.sinkDevice = (split_mode == 3) ? static_cast<uint8_t*>(aux_b1_nz.data_ptr()) : nullptr;
        // Must be non-null so mha_fwd_kvcache.cpp:527 enters aux descriptor load (never written in postKind==1)
        launch.vScaleDevice = static_cast<uint8_t*>(bq.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        launch.auxPostPtr0 = static_cast<uint8_t*>(rope.data_ptr());
        launch.auxPostPtr1 = static_cast<uint8_t*>(qw.data_ptr());
        launch.auxPostPtr2 = static_cast<uint8_t*>(kw.data_ptr());
#if R118_CERT_ENABLE
        uint32_t certGen = 0U;
        uint32_t expProd = 0U;
        bool fullCov = false;
        if (cert != nullptr) {
            TORCH_CHECK(cert->stream == nullptr || cert->stream == args.aclStream,
                        "R118Cert cannot be rebound across NPU streams");
            cert->invalidateLocked();
            TORCH_CHECK(cert->dev == bq.device() && cert->buf.is_contiguous() && cert->buf.numel() >= R118Cert::BUF_BYTES,
                        "R118Cert device/buffer mismatch");
            const ByteSpan sCert = contiguousSpan(cert->buf);
            for (const ByteSpan& sp : {sQ, sK, sV, ringSpan, sA, sB0, sB1, sRope, sQw, sKw}) {
                TORCH_CHECK(!spansOverlap(sCert, sp), "R118Cert buffer overlaps live QKV/workspace tensor");
            }
            expProd = args.launchBlockDim * 2U;
            TORCH_CHECK(expProd >= 1U && expProd <= 64U, "R118Cert unexpected AIV producer count");
            certGen = cert->nextGeneration();
            fullCov = (row_base == 0) && ((row_base + M) >= used);
            launch.certDevice = cert->buf.data_ptr<uint8_t>();
            launch.certPass = 1U;
            launch.certProducers = (certGen << 8U) | (expProd & 0xFFU);
        }
        // P0-R3 FIX: serialize aux_post_descs + epoch bump + RunOpApiV2 enqueue + cert publish atomically under epochMutex()!
        // Bumping BEFORE RunOpApiV2 also fails closed on prior certs even if RunOpApiV2 throws.
        const uint64_t curWriteEpoch = R118Cert::bumpQkvWriteEpochLocked(bq, bk, bv);
#endif
        auto invoke = [launch]() -> int { launch_fwd_dispatch(0, launch); return 0; };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r72_qkv_post", invoke);
#if R118_CERT_ENABLE
        if (cert != nullptr) {
            cert->stream = args.aclStream;
            cert->qLo = sQ.lo; cert->qLen = sQ.len;
            cert->kLo = sK.lo; cert->kLen = sK.len;
            cert->vLo = sV.lo; cert->vLen = sV.len;
            cert->heads = heads;
            cert->used = used;
            cert->padded = padded;
            cert->expectedProducers = expProd;
            cert->qkvWriteEpoch = curWriteEpoch;
            cert->fullCoverage = fullCov;
            cert->valid = fullCov;
            cert->consumed = false;
        }
#endif
    }

    void run_with_gemm_fc1_post(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Tensor& aux_a, const Tensor& aux_b0_nz, const Tensor& aux_b1_nz,
                                Tensor out_mlp, int64_t split_mode = 2,
                                int64_t pair_bn = 21, int64_t pair_gm = 5,
                                const c10::optional<Tensor>& companion_fc1 = c10::nullopt,
                                const c10::optional<Tensor>& companion_mlp = c10::nullopt,
                                const c10::optional<Tensor>& bias_f32 = c10::nullopt) const
    {
        for (auto x : {&q, &k, &v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "plan mismatch");
        }
        TORCH_CHECK(seqlen >= 256 && seqlen <= 32768, "Plan seqlen must be in [256, 32768]");
        TORCH_CHECK(aux_a.device() == q.device() && aux_a.scalar_type() == at::kBFloat16 && aux_a.is_contiguous() &&
                    !aux_a.is_neg() && aux_a.dim() == 2 && plainFormat(aux_a),
                    "aux_a must be contiguous ND BF16 [M,1024 or 5376]");
        TORCH_CHECK(out_mlp.device() == q.device() && out_mlp.scalar_type() == at::kBFloat16 &&
                    out_mlp.is_contiguous() && !out_mlp.is_neg() && out_mlp.dim() == 2 && plainFormat(out_mlp),
                    "out_mlp must be contiguous ND BF16 [M,N/2]");
        const int64_t M = aux_a.size(0), K = aux_a.size(1), halfN = out_mlp.size(1);
        TORCH_CHECK(halfN == 4096 || halfN == 7168 || halfN == 14336,
                    "FC1 out_mlp width must be 4096 (VAE), 7168 (W4), or 14336 (B4)");
        const int64_t N = halfN * 2;
        TORCH_CHECK((K == 1024 || K == 5376) && M >= 16 && (M % 16) == 0 && M <= static_cast<int64_t>(UINT32_MAX) &&
                    out_mlp.size(0) == M, "FC1 fused shape mismatch");
        const int64_t mTiles = (M + 127) / 128;
        const int64_t nTiles = N / 256;
        TORCH_CHECK(mTiles <= static_cast<int64_t>(UINT32_MAX) / nTiles, "FC1 tile count overflow");
        TORCH_CHECK(split_mode == 0 || split_mode == 2, "FC1 split_mode must be 0 (W4/VAE FC1) or 2 (B4 FC1)");
        ByteSpan sB0{0U, 0U};
        ByteSpan sB1{0U, 0U};
        if (split_mode == 2) {
            TORCH_CHECK(K == 5376 && N == 28672, "B4 FC1 dual split requires K=5376, N=28672");
            sB0 = validateCanonicalNzShard(aux_b0_nz, q.device(), K, halfN, "FC1 dual FRACTAL_NZ B0 mismatch");
            sB1 = validateCanonicalNzShard(aux_b1_nz, q.device(), K, halfN, "FC1 dual FRACTAL_NZ B1 mismatch");
        } else {
            TORCH_CHECK((K == 5376 && N == 14336) || (K == 1024 && N == 8192),
                        "Single-split FC1 requires (K=5376,N=14336) or (K=1024,N=8192)");
            sB0 = validateCanonicalNzShard(aux_b0_nz, q.device(), K, N, "Single-split FC1 FRACTAL_NZ B0 mismatch");
        }
        const bool hasComp = companion_fc1.has_value() || companion_mlp.has_value();
        TORCH_CHECK(!hasComp || K == 5376, "FC1 companion requires K=5376");
        ByteSpan sCf{0U, 0U};
        ByteSpan sCm{0U, 0U};
        if (hasComp) {
            TORCH_CHECK(companion_fc1.has_value() && companion_mlp.has_value(), "both companion tensors required");
            const Tensor& cf = companion_fc1.value();
            const Tensor& cm = companion_mlp.value();
            TORCH_CHECK(cf.device() == q.device() && cm.device() == q.device() &&
                        cf.scalar_type() == at::kBFloat16 && cm.scalar_type() == at::kBFloat16 &&
                        !cf.is_neg() && !cm.is_neg() && cf.is_contiguous() && cm.is_contiguous() &&
                        plainFormat(cf) && plainFormat(cm) && cf.dim() == 2 && cm.dim() == 2 &&
                        cf.size(0) == M && cf.size(1) == N && cm.size(0) == M && cm.size(1) == halfN,
                        "companion SW0 shape mismatch");
            sCf = contiguousSpan(cf);
            sCm = contiguousSpan(cm);
        }
        TORCH_CHECK(pair_bn >= 1 && pair_bn <= 63 && pair_gm >= 1 && pair_gm <= 63, "pair_bn/gm out of 1..63");
        const bool hasBias = bias_f32.has_value();
        ByteSpan sBias{0U, 0U};
        if (hasBias) {
            TORCH_CHECK(K == 1024 && N == 8192 && split_mode == 0 && !hasComp,
                        "R106-BT bias_f32 requires VAE K=1024, N=8192, split_mode=0, no companion");
            const Tensor& bf = bias_f32.value();
            TORCH_CHECK(bf.device() == q.device() && bf.scalar_type() == at::kFloat && bf.is_contiguous() &&
                        !bf.is_neg() && plainFormat(bf) && bf.dim() == 1 && bf.size(0) == N,
                        "R106-BT bias_f32 must be contiguous ND FP32 [8192]");
            sBias = contiguousSpan(bf);
        }
        const int64_t ws_need = static_cast<int64_t>(args.launchBlockDim) * 2LL * 131072LL;
        const ByteSpan ringSpan = validateRingWorkspace(ws_need);
        const ByteSpan sA = contiguousSpan(aux_a);
        const ByteSpan sOut = contiguousSpan(out_mlp);
        TORCH_CHECK(!spansOverlap(sOut, ringSpan) && !spansOverlap(sOut, sCm) && !spansOverlap(sCm, ringSpan),
                    "out_mlp / companion_mlp / workspace must be mutually disjoint");
        for (const ByteSpan& oSp : {sOut, sCm, ringSpan}) {
            for (const ByteSpan& iSp : {sA, sB0, sB1, sCf, sBias}) {
                TORCH_CHECK(!spansOverlap(oSp, iSp),
                            "fc1_post output/workspace overlaps live input (move mlp1 to slab_b!)");
            }
        }
        const c10::OptionalDeviceGuard guard(device_of(q));
        TORCH_CHECK(c10_npu::getCurrentNPUStream().stream(false) == args.aclStream, "stream mismatch");
        const uint32_t flags = (hasComp ? 2U : 0U) | (static_cast<uint32_t>(pair_bn) << 2U) |
                               (static_cast<uint32_t>(pair_gm) << 8U) | (hasBias ? (1U << 14U) : 0U);
        const std::array<uint32_t, 16> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            R72_AUX_MODE_POST, static_cast<uint32_t>(split_mode), 0U, R72_POST_MAGIC,
            hasComp ? 3U : 2U, 0U, static_cast<uint32_t>(M), static_cast<uint32_t>(M), static_cast<uint32_t>(seqlen),
            0U, 0U, 0U, flags,
        };
        auto it = aux_post_descs.find(key);
        if (it == aux_post_descs.end()) {
            it = aux_post_descs.emplace(key, deviceCopy(key, q.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = prescaled.data_ptr<uint8_t>();
        launch.qDevice = static_cast<uint8_t*>(q.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(out_mlp.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b0_nz.data_ptr());
        launch.sinkDevice = (split_mode == 2) ? static_cast<uint8_t*>(aux_b1_nz.data_ptr()) : nullptr;
        launch.vScaleDevice = static_cast<uint8_t*>(out_mlp.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        launch.auxPostPtr0 = hasComp ? static_cast<uint8_t*>(companion_fc1.value().data_ptr()) : nullptr;
        launch.auxPostPtr1 = hasComp ? static_cast<uint8_t*>(companion_mlp.value().data_ptr()) : nullptr;
        launch.auxPostPtr2 = hasBias ? static_cast<uint8_t*>(bias_f32.value().data_ptr()) : nullptr;
        auto invoke = [launch]() -> int { launch_fwd_dispatch(0, launch); return 0; };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r72_fc1_post", invoke);
    }

    void run_with_gemm_vae_sr_rms(Tensor res_io, const Tensor& dummy_k, const Tensor& dummy_v,
                                  const Tensor& aux_a, const Tensor& aux_b_nz, Tensor h_out,
                                  const Tensor& scale_w, const Tensor& norm_w,
                                  double eps, int64_t end_mode = 0,
                                  const c10::optional<Tensor>& bias_f32 = c10::nullopt) const
    {
        for (auto x : {&dummy_k, &dummy_v}) {
            checkInput(*x);
            TORCH_CHECK(x->device() == lengths.device() && x->size(1) == heads && x->size(2) == seqlen,
                        "vae_sr_rms plan mismatch");
        }
        TORCH_CHECK(end_mode == 0 || end_mode == 2, "vae_sr_rms end_mode must be 0 or 2");
        TORCH_CHECK(aux_a.device() == lengths.device() && aux_a.scalar_type() == at::kBFloat16 &&
                    aux_a.is_contiguous() && !aux_a.is_neg() && aux_a.dim() == 2 && plainFormat(aux_a),
                    "aux_a must be contiguous ND BF16 [M, 1024|4096]");
        const int64_t M = aux_a.size(0), K = aux_a.size(1), N = 1024;
        TORCH_CHECK((K == 1024 || K == 4096) && M >= 1 && M <= static_cast<int64_t>(UINT32_MAX),
                    "vae_sr_rms shape mismatch");
        TORCH_CHECK(res_io.device() == lengths.device() && res_io.scalar_type() == at::kBFloat16 &&
                    res_io.is_contiguous() && !res_io.is_neg() && res_io.dim() == 2 && plainFormat(res_io) &&
                    res_io.size(1) == N && res_io.size(0) >= 1 && res_io.size(0) <= M,
                    "res_io must be contiguous ND BF16 [used<=M, 1024]");
        const int64_t used = res_io.size(0);
        TORCH_CHECK(h_out.device() == lengths.device() && h_out.scalar_type() == at::kBFloat16 &&
                    h_out.is_contiguous() && !h_out.is_neg() && h_out.dim() == 2 && plainFormat(h_out) &&
                    h_out.size(1) == N && h_out.size(0) >= used,
                    "h_out must be contiguous ND BF16 [>=used, 1024]");
        TORCH_CHECK(scale_w.device() == lengths.device() && scale_w.scalar_type() == at::kBFloat16 &&
                    scale_w.is_contiguous() && !scale_w.is_neg() && plainFormat(scale_w) && scale_w.numel() >= N,
                    "scale_w must be contiguous BF16 >=1024");
        TORCH_CHECK(norm_w.device() == lengths.device() && norm_w.scalar_type() == at::kBFloat16 &&
                    norm_w.is_contiguous() && !norm_w.is_neg() && plainFormat(norm_w) && norm_w.numel() >= N,
                    "norm_w must be contiguous BF16 >=1024");
        const ByteSpan sB = validateCanonicalNzShard(aux_b_nz, lengths.device(), K, N, "vae_sr_rms FRACTAL_NZ B mismatch");
        const bool hasBias = bias_f32.has_value();
        ByteSpan sBias{0U, 0U};
        if (hasBias) {
            const Tensor& bf = bias_f32.value();
            TORCH_CHECK(bf.device() == lengths.device() && bf.scalar_type() == at::kFloat && bf.is_contiguous() &&
                        !bf.is_neg() && plainFormat(bf) && bf.dim() == 1 && bf.size(0) == N,
                        "vae_sr_rms bias_f32 must be contiguous ND FP32 [1024]");
            sBias = contiguousSpan(bf);
        }
        const int64_t ws_need = static_cast<int64_t>(args.launchBlockDim) * 2LL * 262144LL;
        const ByteSpan ringSpan = validateRingWorkspace(ws_need);
        const ByteSpan sA = contiguousSpan(aux_a);
        const ByteSpan sRes = contiguousSpan(res_io);
        const ByteSpan sH = contiguousSpan(h_out);
        const ByteSpan sSc{reinterpret_cast<uintptr_t>(scale_w.data_ptr()), 1024U * 2U};
        const ByteSpan sNw{reinterpret_cast<uintptr_t>(norm_w.data_ptr()), 1024U * 2U};
        TORCH_CHECK(!spansOverlap(sRes, ringSpan) && !spansOverlap(sH, ringSpan) && !spansOverlap(sRes, sH),
                    "res_io / h_out / workspace must be mutually disjoint");
        for (const ByteSpan& oSp : {sRes, sH, ringSpan}) {
            for (const ByteSpan& iSp : {sA, sB, sSc, sNw, sBias}) {
                TORCH_CHECK(!spansOverlap(oSp, iSp), "vae_sr_rms output/workspace overlaps live input");
            }
        }
        const c10::OptionalDeviceGuard guard(device_of(aux_a));
        TORCH_CHECK(c10_npu::getCurrentNPUStream().stream(false) == args.aclStream, "stream mismatch");
        const uint32_t flags = static_cast<uint32_t>(end_mode) | (hasBias ? (1U << 14U) : 0U);
        const std::array<uint32_t, 16> key = {
            static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(N),
            R72_AUX_MODE_POST, 0U, 0U, R72_POST_MAGIC,
            5U, 0U, static_cast<uint32_t>(used), static_cast<uint32_t>(used), static_cast<uint32_t>(M),
            0U, floatToBits(static_cast<float>(eps)), 0U, flags,
        };
        auto it = aux_post_descs.find(key);
        if (it == aux_post_descs.end()) {
            it = aux_post_descs.emplace(key, deviceCopy(key, aux_a.device())).first;
        }
        FwdLaunchArgs launch = args;
        launch.runtimeDevice = prescaled.data_ptr<uint8_t>();
        launch.qDevice = static_cast<uint8_t*>(res_io.data_ptr());
        launch.kDevice = static_cast<uint8_t*>(dummy_k.data_ptr());
        launch.vDevice = static_cast<uint8_t*>(dummy_v.data_ptr());
        launch.oDevice = static_cast<uint8_t*>(h_out.data_ptr());
        launch.qScaleDevice = static_cast<uint8_t*>(aux_a.data_ptr());
        launch.kScaleDevice = static_cast<uint8_t*>(aux_b_nz.data_ptr());
        launch.sinkDevice = nullptr;
        launch.vScaleDevice = static_cast<uint8_t*>(h_out.data_ptr());
        launch.vMeanDevice = it->second.data_ptr<uint8_t>();
        launch.auxPostPtr0 = static_cast<uint8_t*>(scale_w.data_ptr());
        launch.auxPostPtr1 = static_cast<uint8_t*>(norm_w.data_ptr());
        launch.auxPostPtr2 = hasBias ? static_cast<uint8_t*>(bias_f32.value().data_ptr()) : nullptr;
        auto invoke = [launch]() -> int { launch_fwd_dispatch(0, launch); return 0; };
        at_npu::native::OpCommand::RunOpApiV2("ascendc_fa_infer_r72_vae_sr_rms", invoke);
    }

#endif
};
}
#ifndef T016_PYMOD_NAME
#define T016_PYMOD_NAME h3_fa4_npu
#endif
PYBIND11_MODULE(T016_PYMOD_NAME, m)
{
#if R118_CERT_ENABLE
    pybind11::class_<R118Cert>(m, "R118Cert", pybind11::module_local())
        .def(pybind11::init<const Tensor&>(), pybind11::arg("device_ref"))
        .def_readonly("valid", &R118Cert::valid)
        .def_readonly("consumed", &R118Cert::consumed)
        .def_readonly("generation", &R118Cert::generation)
        .def("invalidate", &R118Cert::invalidate)
        .def("read_diag", &R118Cert::read_diag);
#endif
    pybind11::class_<Plan>(m, "Plan", pybind11::module_local())
        .def(pybind11::init<const Tensor&, bool, const c10::optional<Tensor>&>(), pybind11::arg("q"),
             pybind11::arg("aicpu") = true, pybind11::arg("shared_workspace") = pybind11::none())
        .def_readonly("workspace", &Plan::workspace)
        .def("set_actual_seqlen", &Plan::set_actual_seqlen, pybind11::arg("actual_s"))
        .def("run",&Plan::run, pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
             pybind11::arg("out"), pybind11::arg("scale") = static_cast<double>(scale128),
             pybind11::arg("r110_mode") = 0, pybind11::arg("logit_shift") = 0.0)
#if R118_CERT_ENABLE
        .def("reduce_cert_only", &Plan::reduce_cert_only, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("out"), pybind11::arg("cert"),
             pybind11::arg("cs_m1") = 75.0)
        .def("run_certified", &Plan::run_certified, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("out"), pybind11::arg("scale"), pybind11::arg("cert"),
             pybind11::arg("cs_m1") = 75.0, pybind11::arg("force_m0") = false)
#endif
        .def("run_with_gemm", &Plan::run_with_gemm, pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
             pybind11::arg("out"), pybind11::arg("scale"), pybind11::arg("aux_a"), pybind11::arg("aux_b_nz"),
             pybind11::arg("aux_c"), pybind11::arg("mode") = 1,
             pybind11::arg("q_pair_begin") = 0, pybind11::arg("q_pair_end") = 0,
             pybind11::arg("r110_mode") = 0, pybind11::arg("logit_shift") = 0.0)
#if R72_MODE2_MIX_POST && V46_AUX_MODE2_XTILE
        .def("run_with_gemm_dual_ab", &Plan::run_with_gemm_dual_ab, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("out"), pybind11::arg("scale"),
             pybind11::arg("aux_a0"), pybind11::arg("aux_a1"),
             pybind11::arg("aux_b0_nz"), pybind11::arg("aux_b1_nz"), pybind11::arg("aux_c"))
#endif
        .def("run_with_gemm_dual", &Plan::run_with_gemm_dual, pybind11::arg("q"), pybind11::arg("k"),
             pybind11::arg("v"), pybind11::arg("out"), pybind11::arg("scale"), pybind11::arg("aux_a"),
             pybind11::arg("aux_b0_nz"), pybind11::arg("aux_b1_nz"), pybind11::arg("aux_c"),
             pybind11::arg("mode") = 2, pybind11::arg("split_mode") = 1,
#if R72_MODE2_MIX_POST
             pybind11::arg("q_pair_begin") = 0, pybind11::arg("q_pair_end") = 0,
             pybind11::arg("r110_mode") = 0, pybind11::arg("logit_shift") = 0.0)
        .def("run_with_gemm_ring_test", &Plan::run_with_gemm_ring_test,
             pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
             pybind11::arg("aux_a"), pybind11::arg("aux_b0_nz"), pybind11::arg("aux_b1_nz"),
             pybind11::arg("aux_c"), pybind11::arg("split_mode") = 3)
        .def("run_with_gemm_qkv_post", &Plan::run_with_gemm_qkv_post,
             pybind11::arg("bq"), pybind11::arg("bk"), pybind11::arg("bv"),
             pybind11::arg("aux_a"), pybind11::arg("aux_b0_nz"), pybind11::arg("aux_b1_nz"),
             pybind11::arg("rope"), pybind11::arg("qw"), pybind11::arg("kw"),
             pybind11::arg("used"), pybind11::arg("padded"), pybind11::arg("eps"), pybind11::arg("q_scale"),
             pybind11::arg("split_mode") = 3, pybind11::arg("row_base") = 0, pybind11::arg("do_zero_tail") = true
#if R118_CERT_ENABLE
             , pybind11::arg("cert") = nullptr
#endif
             )
        .def("run_with_gemm_fc1_post", &Plan::run_with_gemm_fc1_post,
             pybind11::arg("q"), pybind11::arg("k"), pybind11::arg("v"),
             pybind11::arg("aux_a"), pybind11::arg("aux_b0_nz"), pybind11::arg("aux_b1_nz"),
             pybind11::arg("out_mlp"), pybind11::arg("split_mode") = 2,
             pybind11::arg("pair_bn") = 21, pybind11::arg("pair_gm") = 5,
             pybind11::arg("companion_fc1") = pybind11::none(), pybind11::arg("companion_mlp") = pybind11::none(),
             pybind11::arg("bias_f32") = pybind11::none())
        .def("run_with_gemm_vae_sr_rms", &Plan::run_with_gemm_vae_sr_rms,
             pybind11::arg("res_io"), pybind11::arg("dummy_k"), pybind11::arg("dummy_v"),
             pybind11::arg("aux_a"), pybind11::arg("aux_b_nz"), pybind11::arg("h_out"),
             pybind11::arg("scale_w"), pybind11::arg("norm_w"),
             pybind11::arg("eps"), pybind11::arg("end_mode") = 0,
             pybind11::arg("bias_f32") = pybind11::none());
#else
             pybind11::arg("q_pair_begin") = 0, pybind11::arg("q_pair_end") = 0,
             pybind11::arg("r110_mode") = 0, pybind11::arg("logit_shift") = 0.0);
#endif
#ifndef R116_FIN_DB
#define R116_FIN_DB 0
#endif
    m.attr("r110_runtime_gate_enabled") = pybind11::bool_(R110_RUNTIME_GATE != 0);
    m.attr("r118_cert_enabled") = pybind11::bool_(R118_CERT_ENABLE != 0);
    m.attr("r110_bf16_rowsum_enabled") = pybind11::bool_(R110_BF16_ROWSUM != 0);
    m.attr("r106_bt_bias_enabled") = pybind11::bool_(true);
    m.attr("r116_prelaunch") = pybind11::int_(R116_PRELAUNCH);
#ifndef R116_P6_EARLY_Q
#define R116_P6_EARLY_Q 0
#endif
#ifndef V47_FC2_BN
#define V47_FC2_BN 11
#endif
#ifndef V47_FC2_GM
#define V47_FC2_GM 5
#endif
#ifndef R117_QK256X64
#define R117_QK256X64 0
#endif
#ifndef R117_EXPLICIT_CEVT
#define R117_EXPLICIT_CEVT 0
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
    m.attr("r116_fin_db") = pybind11::int_(R116_FIN_DB);
    m.attr("v47_ao_bn") = pybind11::int_(V47_AO_BN);
    m.attr("v47_ao_gm") = pybind11::int_(V47_AO_GM);
    m.attr("v47_qkv_bn") = pybind11::int_(V47_QKV_BN);
    m.attr("v47_qkv_gm") = pybind11::int_(V47_QKV_GM);
    m.attr("v47_fc1_bn") = pybind11::int_(V47_FC1_BN);
    m.attr("v47_fc1_gm") = pybind11::int_(V47_FC1_GM);
    m.attr("r117_qk256x64") = pybind11::int_(R117_QK256X64);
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
    m.attr("r117_explicit_cevt") = pybind11::int_(R117_EXPLICIT_CEVT);
    m.attr("r117_stable_kv_pin") = pybind11::int_(R117_STABLE_KV_PIN);
    m.attr("r117_s_fp32") = pybind11::int_(R117_S_FP32);
    m.attr("r117_strip_groups") = pybind11::int_(R117_STRIP_GROUPS);
    m.attr("r117_stable_force_all") = pybind11::int_(R117_STABLE_FORCE_ALL);
    m.attr("r116_p6_early_q") = pybind11::int_(R116_P6_EARLY_Q);
    m.attr("v47_fc2_bn") = pybind11::int_(V47_FC2_BN);
    m.attr("v47_fc2_gm") = pybind11::int_(V47_FC2_GM);
}
