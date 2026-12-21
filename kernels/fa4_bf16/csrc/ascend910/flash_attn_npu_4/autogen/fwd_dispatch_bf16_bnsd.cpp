// Private T016, one mixed-core specialization and the AICPU launch shim.
#include "../t016_config.h"
#include <limits>
#include "../fwd_dispatch.hpp"
#include "../mha_fwd_kvcache.cpp"
#include "../aicpu_launch.cpp"

#ifndef R72_MODE2_MIX_POST
#define R72_MODE2_MIX_POST 0
#endif
#ifndef R118_CERT_ENABLE
#define R118_CERT_ENABLE 0
#endif /*V48_R118_LAUNCH*/
void launch_fwd_dispatch(uint32_t, const FwdLaunchArgs& a)
{
    constexpr auto mode = T016_WRITE_LSE ? Catlass::Epilogue::LseModeT::OUT_ONLY
                                         : Catlass::Epilogue::LseModeT::NONE;
#if FA4_BF16_S_BF16
    SplitFuse::FAInfer<bfloat16_t, bfloat16_t, float, false, FaiKenel::MaskType::NO_MASK,
                       FaiKenel::inputLayout::BNSD, mode, false, bfloat16_t, bfloat16_t>
        <<<a.launchBlockDim, nullptr, a.aclStream>>>(
            a.fftsAddr, a.qDevice, a.kDevice, a.vDevice, nullptr, nullptr, a.oDevice, a.softmaxLseDevice,
            a.qSeqDevice, a.kvSeqDevice, a.workspaceDevice, a.tilingDevice, a.runtimeDevice, 0,
            nullptr, a.sequsedKVDevice, a.kv_seqlen_allocated, a.sinkDevice, nullptr,
#if R72_MODE2_MIX_POST && R118_CERT_ENABLE
            a.qScaleDevice, a.kScaleDevice, a.vScaleDevice, a.vMeanDevice,
            a.auxPostPtr0, a.auxPostPtr1, a.auxPostPtr2,
            a.certDevice, a.certPass, a.certProducers);
#elif R72_MODE2_MIX_POST
            a.qScaleDevice, a.kScaleDevice, a.vScaleDevice, a.vMeanDevice,
            a.auxPostPtr0, a.auxPostPtr1, a.auxPostPtr2);
#elif R118_CERT_ENABLE
            a.qScaleDevice, a.kScaleDevice, a.vScaleDevice, a.vMeanDevice,
            a.certDevice, a.certPass, a.certProducers);
#else
            a.qScaleDevice, a.kScaleDevice, a.vScaleDevice, a.vMeanDevice);
#endif
#else
    SplitFuse::FAInfer<bfloat16_t, bfloat16_t, float, false, FaiKenel::MaskType::NO_MASK,
                       FaiKenel::inputLayout::BNSD, mode, false><<<a.launchBlockDim, nullptr, a.aclStream>>>(
        a.fftsAddr, a.qDevice, a.kDevice, a.vDevice, nullptr, nullptr, a.oDevice, a.softmaxLseDevice,
        a.qSeqDevice, a.kvSeqDevice, a.workspaceDevice, a.tilingDevice, a.runtimeDevice, 0,
        nullptr, a.sequsedKVDevice, a.kv_seqlen_allocated, a.sinkDevice, nullptr,
#if R72_MODE2_MIX_POST
        a.qScaleDevice, a.kScaleDevice, a.vScaleDevice, a.vMeanDevice,
        a.auxPostPtr0, a.auxPostPtr1, a.auxPostPtr2);
#else
        a.qScaleDevice, a.kScaleDevice, a.vScaleDevice, a.vMeanDevice);
#endif
#endif
}
