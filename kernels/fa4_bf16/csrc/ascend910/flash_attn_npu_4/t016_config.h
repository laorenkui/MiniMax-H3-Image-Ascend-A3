#pragma once

#ifndef T016_KV_STACK
#define T016_KV_STACK 512
#endif
#ifndef T016_SKIP_SCALE
#define T016_SKIP_SCALE 1
#endif
#ifndef T016_SUB_OPT
#define T016_SUB_OPT 1
#endif
#ifndef T016_REDUCE_OPT
#define T016_REDUCE_OPT 1
#endif
#ifndef T016_STRICT_MAX
#define T016_STRICT_MAX 1
#endif
#ifndef T016_IDENTITY_O
#define T016_IDENTITY_O 0
#endif
#ifndef T016_WRITE_LSE
#define T016_WRITE_LSE 0
#endif
#ifndef T016_HEAD_MAJOR
#define T016_HEAD_MAJOR 1
#endif
#ifndef T016_STATIC_HD
#define T016_STATIC_HD 1
#endif
#ifndef T016_FP16_SOFTMAX
#define T016_FP16_SOFTMAX 0
#endif
#ifndef T016_RESCALE_THRESH_X10
#define T016_RESCALE_THRESH_X10 0
#endif
#ifndef T016_SAGE_INT8
#define T016_SAGE_INT8 0
#endif
#ifndef T019_QK_N256
#define T019_QK_N256 0
#endif
#ifndef T019_FAST_REDUCE
#define T019_FAST_REDUCE 1
#endif
#ifndef T019_INPLACE_LO
#define T019_INPLACE_LO 1
#endif
#ifndef T019_NO_ALPHA
#define T019_NO_ALPHA 0
#endif
#ifndef T019_CUBE_ROWSUM
#define T019_CUBE_ROWSUM 0
#endif
#ifndef T020_FAST_EXP
#define T020_FAST_EXP 0
#endif
#ifndef T020_EXP_FLOOR
#define T020_EXP_FLOOR 0
#endif
#ifndef T020_ADDS_OPT
#define T020_ADDS_OPT 0
#endif
#ifndef T020_FAST_SHIFT
#define T020_FAST_SHIFT 0
#endif
#ifndef T020_ALL_OOP
#define T020_ALL_OOP 0
#endif
#ifndef T024_QK_M64_L0CPP
#define T024_QK_M64_L0CPP 0
#endif
#ifndef T024_PV_V4CHUNK
#define T024_PV_V4CHUNK 0
#endif
#ifndef T024_INTERLEAVE_VEC
#define T024_INTERLEAVE_VEC 0
#endif
#ifndef T024_GP_TILE256
#define T024_GP_TILE256 0
#endif
#ifndef T024_RESCALE_MLA
#define T024_RESCALE_MLA 0
#endif
#ifndef T025_LATE_FIXM
#define T025_LATE_FIXM 0
#endif
#ifndef T025_VPREF
#define T025_VPREF 0
#endif
#ifndef T019_XRAY_STAGE
#define T019_XRAY_STAGE 0
#endif
#ifndef FA4_BF16_STATIC
#define FA4_BF16_STATIC 0
#endif
#ifndef FA4_BF16_P128_64
#define FA4_BF16_P128_64 0
#endif
#ifndef FA4_BF16_KSTEP
#if FA4_BF16_P128_64
#define FA4_BF16_KSTEP 64
#else
#define FA4_BF16_KSTEP 128
#endif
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
#ifndef FA4_BF16_VPREF
#define FA4_BF16_VPREF 0
#endif
#ifndef FA4_BF16_VEC_V2
#define FA4_BF16_VEC_V2 0
#endif
#ifndef FA4_BF16_S_BF16
#define FA4_BF16_S_BF16 0
#endif
#ifndef FA4_BF16_PV_L0APP
#define FA4_BF16_PV_L0APP 0
#endif
#ifndef FA4_BF16_PRELAUNCH
#define FA4_BF16_PRELAUNCH 2
#endif
#ifndef FA4_BF16_AUX_GEMM
#define FA4_BF16_AUX_GEMM 0
#endif
#ifndef FA4_BF16_AUX_UF
#define FA4_BF16_AUX_UF 1
#endif
#ifndef FA4_BF16_AUX_BM
#define FA4_BF16_AUX_BM 8
#endif
#ifndef FA4_BF16_AUX_GN
#define FA4_BF16_AUX_GN 4
#endif
#ifndef FA4_BF16_AUX_SLOTS
#define FA4_BF16_AUX_SLOTS 2
#endif
#ifndef FA4_BF16_INPLACE_SP
#define FA4_BF16_INPLACE_SP 0
#endif
#ifndef FA4_BF16_UNIFIED_256K_L1
#define FA4_BF16_UNIFIED_256K_L1 1
#endif
#ifndef V30_UNIF_AUX
#define V30_UNIF_AUX 0
#endif
#ifndef V30_P256
#define V30_P256 0
#endif
#ifndef V30_K256
#define V30_K256 0
#endif
#ifndef V30_SINGLE_LS
#define V30_SINGLE_LS 0
#endif
#ifndef V30_DUAL_Q
#define V30_DUAL_Q 0
#endif
#ifndef V30_DUAL_Q_CREDIT
#define V30_DUAL_Q_CREDIT 1
#endif
#ifndef V30_SP_PANEL
#define V30_SP_PANEL 0
#endif
#ifndef V30_AIV_FOLD
#define V30_AIV_FOLD 0
#endif
#ifndef V30_DUAL_Q_EARLY_SM
#define V30_DUAL_Q_EARLY_SM 0
#endif
static_assert(T016_KV_STACK == 512 || T016_KV_STACK == 1024 || T016_KV_STACK == 2048 || T016_KV_STACK == 4096,
              "unsupported stack width");
static_assert(T016_SAGE_INT8 == 0 && T016_FP16_SOFTMAX == 0 && T016_RESCALE_THRESH_X10 == 0 && T019_XRAY_STAGE == 0 &&
                  T020_FAST_EXP == 0 && T020_EXP_FLOOR == 0 && T016_IDENTITY_O == 0,
              "strict zero-quantization pure-BF16/FP32 compliance invariant");
