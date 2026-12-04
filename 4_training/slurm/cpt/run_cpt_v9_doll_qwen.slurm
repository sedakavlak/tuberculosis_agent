#!/bin/bash
#SBATCH --job-name=tb_cpt_v9_doll_qwen
#SBATCH --nodelist=gpu4
#SBATCH --partition=compute-gpu4
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/skavlak/finetuning/logs/cpt_v9_doll_qwen_%j.log
#SBATCH --error=/home/skavlak/finetuning/logs/cpt_v9_doll_qwen_%j.err

mkdir -p /home/skavlak/finetuning/logs

export CUDA_HOME=/home/skavlak/miniconda3/envs/autorag
export TRITON_CACHE_DIR=/tmp/triton_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/uss/skavlak/hf_models
export HF_TOKEN=$(cat /home/skavlak/.cache/huggingface/token)

TORCHRUN=/home/skavlak/miniconda3/envs/autorag/bin/torchrun
OUTPUT_DIR=/uss/skavlak/tb_cpt_v9_doll_qwen_full_checkpoints

echo "Starting full-parameter CPT (v9: same TB corpus as v5/v8's CPT, but base" \
     "model swapped to Qwen2.5-7B-Instruct - one of the three base models Doll" \
     "et al. 2026 (arXiv:2604.19394) themselves used, with their exact recipe" \
     "(lr 2e-5 linear w/ 500-step warmup, weight decay 0.01, seq len 8192," \
     "effective batch 1024, 2 epochs, full-parameter FSDP) - on $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

RESUME_ARG=""
if compgen -G "$OUTPUT_DIR/checkpoint-*/trainer_state.json" > /dev/null 2>&1; then
    RESUME_ARG="--resume-from latest"
    echo "Resuming from latest checkpoint in $OUTPUT_DIR"
else
    echo "No valid checkpoint found, starting from scratch"
fi

# Same corpus and recipe as run_cpt_v8_doll.slurm - only the base model
# changes (Llama-3.1-8B-Instruct -> Qwen2.5-7B-Instruct). FSDP auto-wrap
# class switched accordingly (Qwen2DecoderLayer, not LlamaDecoderLayer -
# train_cpt.py now takes this as a flag instead of hardcoding it).
$TORCHRUN \
    --nproc_per_node=4 \
    --master_port=29532 \
    /home/skavlak/finetuning/4_training/train_cpt.py \
    --corpus            /uss/skavlak/version_5/corpus_v5_train.jsonl \
    --model             Qwen/Qwen2.5-7B-Instruct \
    --fsdp-layer-cls    Qwen2DecoderLayer \
    --output-dir        $OUTPUT_DIR \
    --epochs            2 \
    --lr                2e-5 \
    --lr-scheduler-type linear \
    --warmup-steps      500 \
    --weight-decay      0.01 \
    --batch-size        1 \
    --grad-accum        256 \
    --max-seq-len       8192 \
    $RESUME_ARG
status=$?

if [ $status -ne 0 ]; then
    echo "CPT (v9, Doll et al. recipe, Qwen2.5-7B) FAILED (exit $status)"
    exit $status
fi
echo "CPT (v9, Doll et al. recipe, Qwen2.5-7B) complete."
