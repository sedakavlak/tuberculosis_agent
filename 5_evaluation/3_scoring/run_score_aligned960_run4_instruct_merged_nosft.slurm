#!/bin/bash
#SBATCH --job-name=tb_score_run4_instruct_merged_nosft
#SBATCH --nodelist=gpu4
#SBATCH --partition=compute-gpu4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=/home/skavlak/finetuning/logs/score_run4_instruct_merged_nosft_%j.log
#SBATCH --error=/home/skavlak/finetuning/logs/score_run4_instruct_merged_nosft_%j.err

mkdir -p /home/skavlak/finetuning/logs
PYTHON=/home/skavlak/venv/bin/python3
SCRIPT=/home/skavlak/finetuning/5_evaluation/3_scoring/score_explanations.py
MCQ=/uss/skavlak/version_3/aligned_mcq_eval_scaled.jsonl
OUT_DIR=/uss/skavlak/version_3/eval_results

echo "=== scoring run4_instruct_merged_nosft (aligned-960) ==="
$PYTHON "$SCRIPT" --mcq "$MCQ" \
    --results "$OUT_DIR/aligned960_run4_instruct_merged_nosft.jsonl" \
    --out "$OUT_DIR/aligned960_run4_instruct_merged_nosft_scored.jsonl" \
    --randomize-answers --seed 42 --resume
status=$?
if [ $status -ne 0 ]; then
    echo "SCORING FAILED, exit $status"
    exit $status
fi
echo "run4_instruct_merged_nosft scoring complete."
