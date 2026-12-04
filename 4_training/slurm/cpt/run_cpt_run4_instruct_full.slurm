#!/bin/bash
#SBATCH --job-name=tb_cpt_run4_instruct_full
#SBATCH --nodelist=gpu4
#SBATCH --partition=compute-gpu4
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/home/skavlak/finetuning/logs/cpt_run4_instruct_full_%j.log
#SBATCH --error=/home/skavlak/finetuning/logs/cpt_run4_instruct_full_%j.err

mkdir -p /home/skavlak/finetuning/logs

export CUDA_HOME=/home/skavlak/miniconda3/envs/autorag
export TRITON_CACHE_DIR=/tmp/triton_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/uss/skavlak/hf_models
export HF_TOKEN=$(cat /home/skavlak/.cache/huggingface/token)

TORCHRUN=/home/skavlak/miniconda3/envs/autorag/bin/torchrun
OUTPUT_DIR=/uss/skavlak/tb_cpt_run4_instruct_full_checkpoints

echo "Starting full-parameter CPT (Run 4 corpus, starting from Instruct not raw" \
     "base - isolates CPT starting checkpoint from corpus size, holding the" \
     "corpus fixed at Run 4's 119,325-chunk post-cutoff set, since v5 changed" \
     "both the starting checkpoint AND the corpus at once) on $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

RESUME_ARG=""
if compgen -G "$OUTPUT_DIR/checkpoint-*/trainer_state.json" > /dev/null 2>&1; then
    RESUME_ARG="--resume-from latest"
    echo "Resuming from latest checkpoint in $OUTPUT_DIR"
else
    echo "No valid checkpoint found, starting from scratch"
fi

# Same hyperparameters and corpus as run_cpt_run4_full.slurm (the raw-base
# version) - only --model changes, to Instruct. This is the clean,
# single-variable comparison against that run.
$TORCHRUN \
    --nproc_per_node=4 \
    --master_port=29523 \
    /home/skavlak/finetuning/4_training/train_cpt.py \
    --corpus      /uss/skavlak/version_3/corpus_v3_train.jsonl \
    --model       meta-llama/Llama-3.1-8B-Instruct \
    --output-dir  $OUTPUT_DIR \
    --epochs      2 \
    --lr          1e-5 \
    --batch-size  4 \
    --grad-accum  4 \
    --max-seq-len 2048 \
    $RESUME_ARG
status=$?

if [ $status -ne 0 ]; then
    echo "CPT (Run 4, Instruct-start, full-parameter) FAILED (exit $status)"
    exit $status
fi
echo "CPT (Run 4, Instruct-start, full-parameter) complete."
