#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
default_model=/models/MiniMax-H3-Image
if [[ ! -d $default_model && -d /home/model_weights/MiniMax-H3-Image ]]; then
    default_model=/home/model_weights/MiniMax-H3-Image
fi
MODEL_DIR=${MODEL_DIR:-$default_model}
MODEL_PORT=${MODEL_PORT:-18089}
while (( $# )); do
    case "$1" in
        --model-dir|--port)
            if (( $# < 2 )) || [[ -z $2 || $2 == --* ]]; then
                echo "Missing value for $1" >&2
                exit 2
            fi
            if [[ $1 == --port ]]; then MODEL_PORT=$2; else MODEL_DIR=$2; fi
            shift 2 ;;
        --model-dir=*) MODEL_DIR=${1#*=}; shift ;;
        --port=*) MODEL_PORT=${1#*=}; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -d $MODEL_DIR ]] || { echo "Model directory unavailable: $MODEL_DIR" >&2; exit 2; }
[[ $MODEL_PORT =~ ^[0-9]{1,5}$ ]] && (( 10#$MODEL_PORT > 0 && 10#$MODEL_PORT <= 65535 )) || {
    echo "Invalid port: $MODEL_PORT" >&2; exit 2;
}
export H3_OPT_LEVEL=${H3_OPT_LEVEL:-3}
case "$H3_OPT_LEVEL" in 0|1|2|3) ;; *) echo "Invalid H3_OPT_LEVEL" >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-auto}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-2}
if [[ ${PER_STREAM_QUEUE:-0} == 1 ]]; then
    export PER_STREAM_QUEUE=1
fi
export ATB_MATMUL_SHUFFLE_K_ENABLE=${ATB_MATMUL_SHUFFLE_K_ENABLE:-1}
export ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE=${ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE:-1}
export H3_LAZY_SHARDS=${H3_LAZY_SHARDS:-1}
export H3_TEXT_EMBED_CPU=${H3_TEXT_EMBED_CPU:-1}
export H3_TEXT_EMBED_FULL_MMAP=${H3_TEXT_EMBED_FULL_MMAP:-1}
export H3_EARLY_PAIR0_RELEASE=${H3_EARLY_PAIR0_RELEASE:-1}
export H3_EARLY_W1_SHELL=${H3_EARLY_W1_SHELL:-1}
export H3_DIT_BATCH_IDLE_GAP_MS=${H3_DIT_BATCH_IDLE_GAP_MS:-250}
export H3_DIT_BATCH_EARLY_GAP_MS=${H3_DIT_BATCH_EARLY_GAP_MS:-420}
export H3_DIT_BATCH_ADAPTIVE_EARLY=0
export H3_DIT_BATCH_MIN_EARLY_MS=${H3_DIT_BATCH_MIN_EARLY_MS:-180}
export H3_R110_MODE=${H3_R110_MODE:-auto}
export H3_DECOUPLED_R72=${H3_DECOUPLED_R72:-1}
export H3_DECOUPLED_R72_W4=${H3_DECOUPLED_R72_W4:-1}
export H3_W4_R72_TQKV=${H3_W4_R72_TQKV:-1}
export H3_R113_SLAB_RECLAIM=${H3_R113_SLAB_RECLAIM:-1}
unset H3_DP_RES_LAYERS
export H3_DP_MAX_RES_LAYERS=${H3_DP_MAX_RES_LAYERS:-25}
export H3_DP_HBM_RESERVE_GB=${H3_DP_HBM_RESERVE_GB:-3.6}
export H3_B4_DECOUPLED_AP=${H3_B4_DECOUPLED_AP:-2}
export H3_VAE_R72_W1=${H3_VAE_R72_W1:-1}
export H3_VAE_R72_BN=${H3_VAE_R72_BN:-16}
export H3_VAE_R72_GM=${H3_VAE_R72_GM:-2}
export H3_B1_R110_GATE=${H3_B1_R110_GATE:-1}
export H3_B1_R72_QKV=${H3_B1_R72_QKV:-1}
export H3_ASYNC_CPU_NOISE=${H3_ASYNC_CPU_NOISE:-1}
export H3_PNG_STREAMING=${H3_PNG_STREAMING:-0}
export H3_PNG_THREADS=${H3_PNG_THREADS:-16}
export H3_RANK1_DIRECT_SHM=${H3_RANK1_DIRECT_SHM:-1}
export H3_EARLY_PAIR1_RELEASE=${H3_EARLY_PAIR1_RELEASE:-0}
export H3_QWEN_VARLEN=${H3_QWEN_VARLEN:-1}
export H3_R110_CS_M1=${H3_R110_CS_M1:-75.0}
export H3_R110_CS_M2=0.0
export H3_R110_M2_SHIFT=${H3_R110_M2_SHIFT:-auto}
export H3_B4_R72_FC1_BN=${H3_B4_R72_FC1_BN:-14}
export H3_B4_R72_FC1_GM=${H3_B4_R72_FC1_GM:-3}
export H3_W4N1_R72_BN=${H3_W4N1_R72_BN:-14}
export H3_W4N1_R72_GM=${H3_W4N1_R72_GM:-3}
export H3_MB3_RS_O_PARTS=${H3_MB3_RS_O_PARTS:-2}
export H3_W4_T_ATTN_NBLK=${H3_W4_T_ATTN_NBLK:-24}
export H3_W4_T_MLP_NBLK=${H3_W4_T_MLP_NBLK:-40}
export H3_MODOUT_L2_BYPASS=${H3_MODOUT_L2_BYPASS:-1}
export H3_MOD_BR_L2_BYPASS=${H3_MOD_BR_L2_BYPASS:-1}
export H3_V49_MOD5376_MODE=${H3_V49_MOD5376_MODE:-1}
export H3_V47_AO_BN=${H3_V47_AO_BN:-21}
export H3_V47_AO_GM=${H3_V47_AO_GM:-3}
export H3_V47_QKV_BN=${H3_V47_QKV_BN:-28}
export H3_V47_QKV_GM=${H3_V47_QKV_GM:-4}
export H3_V47_FC2_BN=${H3_V47_FC2_BN:-11}
export H3_V47_FC2_GM=${H3_V47_FC2_GM:-3}
export H3_V49_QKV_ROPE_CACHE=${H3_V49_QKV_ROPE_CACHE:-1}
export H3_V49_FC1_SWIGLU_PIPE=${H3_V49_FC1_SWIGLU_PIPE:-1}
export H3_V49_GEMM_MTE2_COALESCE=${H3_V49_GEMM_MTE2_COALESCE:-0}
export H3_V49_MODE2_C_L2_CACHE=${H3_V49_MODE2_C_L2_CACHE:-0}
export H3_V49_FC1_128_APIN=${H3_V49_FC1_128_APIN:-1}
export H3_V50_QKV_L1_APIN=${H3_V50_QKV_L1_APIN:-0}
export H3_VAE_ALIAS_DIT_POOL=${H3_VAE_ALIAS_DIT_POOL:-1}
export H3_V50_R110_STATS_CACHE=${H3_V50_R110_STATS_CACHE:-1}
export H3_W4_AO_ALLTOALL=${H3_W4_AO_ALLTOALL:-2}
export H3_W4_AO_DUAL_A=${H3_W4_AO_DUAL_A:-1}
export H3_W4_OVERLAP_TMOD=${H3_W4_OVERLAP_TMOD:-1}
export H3_W4_DAO_HIDE_A2A=${H3_W4_DAO_HIDE_A2A:-1}
export H3_W4_ALIGN64_SPLIT=${H3_W4_ALIGN64_SPLIT:-0}
export H3_HR_ALIGN=${H3_HR_ALIGN:-64}
export H3_STRICT_FP32_REDUCE=${H3_STRICT_FP32_REDUCE:-1}
export H3_VAE_R72_W2=${H3_VAE_R72_W2:-1}
export H3_VAE_R72_AO=${H3_VAE_R72_AO:-1}
export H3_VAE_QKV_FUSED=${H3_VAE_QKV_FUSED:-1}
export H3_VAE_PLAN_CACHE=${H3_VAE_PLAN_CACHE:-1}
export H3_R116_PRELAUNCH=${H3_R116_PRELAUNCH:-2}
export H3_R117_STABLE_KV_PIN=${H3_R117_STABLE_KV_PIN:-0}
export H3_R117_STABLE_FORCE_ALL=${H3_R117_STABLE_FORCE_ALL:-2}
export H3_R117_STRIP_GROUPS=${H3_R117_STRIP_GROUPS:-5}
export H3_R117_S_FP32=${H3_R117_S_FP32:-0}
export H3_R117_QK256X64=${H3_R117_QK256X64:-0}
export H3_R117_INTERLEAVE=${H3_R117_INTERLEAVE:-1}
export H3_R117_ILV_UF=${H3_R117_ILV_UF:-2}
export H3_R117_ILV_FA16=${H3_R117_ILV_FA16:-0}
export H3_R117_ILV_57BAR=${H3_R117_ILV_57BAR:-1}
export H3_R117_ILV_PRELAUNCH=${H3_R117_ILV_PRELAUNCH:-3}
export H3_R117_ILV_P0PREF=${H3_R117_ILV_P0PREF:-1}
export H3_R117_ILV_P64MID=${H3_R117_ILV_P64MID:-1}
export H3_R117_ILV_XHEAD=${H3_R117_ILV_XHEAD:-1}
export H3_R117_ILV_KEEPKV=${H3_R117_ILV_KEEPKV:-1}
export H3_R117_ILV_SEGKV=${H3_R117_ILV_SEGKV:-1}
export H3_R117_ILV_MASKED_TAIL=${H3_R117_ILV_MASKED_TAIL:-0}
export H3_R117_ILV_SP_SKEW=${H3_R117_ILV_SP_SKEW:-0}
export H3_R112_PREFER_QUAD_Q=${H3_R112_PREFER_QUAD_Q:-0}
export H3_R118_VEC_REDUCE=${H3_R118_VEC_REDUCE:-1}
export H3_R118_CERT=${H3_R118_CERT:-1}
export H3_R118_CERT_MODE=${H3_R118_CERT_MODE:-m0_only}
export H3_COLD_NFS_PREFETCH=${H3_COLD_NFS_PREFETCH:-1}
export H3_COLD_NFS_THREADS=${H3_COLD_NFS_THREADS:-16}
export H3_COLD_NFS_CHUNK_MB=${H3_COLD_NFS_CHUNK_MB:-4}
export H3_COLD_NFS_WINDOW_MB=${H3_COLD_NFS_WINDOW_MB:-512}
export H3_SKIP_MINDIESD_OPP=${H3_SKIP_MINDIESD_OPP:-1}
if [[ ${H3_SKIP_MINDIESD_OPP} == 1 && ${ASCEND_CUSTOM_OPP_PATH:-} == *mindiesd* ]]; then
    _h3_clean_opp=""
    IFS=':' read -ra _h3_opp_parts <<< "${ASCEND_CUSTOM_OPP_PATH}"
    for _h3_p in "${_h3_opp_parts[@]}"; do
        [[ -n $_h3_p && $_h3_p != *mindiesd* ]] && _h3_clean_opp="${_h3_clean_opp:+${_h3_clean_opp}:}${_h3_p}"
    done
    export ASCEND_CUSTOM_OPP_PATH="$_h3_clean_opp"
elif [[ ${H3_SKIP_MINDIESD_OPP} != 1 && ${ASCEND_CUSTOM_OPP_PATH:-} != *mindiesd* ]]; then
    _h3_py=$(command -v vllm 2>/dev/null || true)
    _h3_py=${_h3_py:+$(dirname -- "$_h3_py")/python3}
    [[ -x ${_h3_py:-} ]] || _h3_py=python3
    _h3_opp=$("$_h3_py" -c 'import os, mindiesd; print(os.environ.get("ASCEND_CUSTOM_OPP_PATH", ""))' 2>/dev/null || true)
    if [[ -n $_h3_opp ]]; then
        export ASCEND_CUSTOM_OPP_PATH="$_h3_opp"
    fi
fi
workspace_paths=""
if [[ -z ${VIRTUAL_ENV:-} ]]; then
    workspace_paths=":/vllm-workspace/vllm:${H3_OMNI_SRC:-/vllm-workspace/vllm-omni}"
fi
export PYTHONPATH="$SCRIPT_DIR${workspace_paths}${PYTHONPATH:+:$PYTHONPATH}"
exec vllm serve "$MODEL_DIR" --omni --host 127.0.0.1 --port "$MODEL_PORT" \
    --served-model-name MiniMaxAI/MiniMax-H3-Image --enforce-eager \
    --init-timeout 3600 --stage-init-timeout 3600 \
    --num-gpus 2 --tensor-parallel-size 2 --usp 1 --text-encoder-tp-size 2
