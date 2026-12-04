#!/bin/bash
# Chain: wait for CPT (Run 4 corpus, Instruct-start) to finish -> submit SLERP
# merge -> wait -> submit merged-no-SFT eval on aligned-960 -> wait -> submit
# GPT-4o scoring. Isolates CPT starting checkpoint (Instruct vs raw base) as
# the only variable vs Run 4's original merge, holding the corpus fixed at
# Run 4's 119,325-chunk set (v5 changed both the checkpoint and the corpus
# at once, so this fills in the missing single-variable comparison).

cd /home/skavlak/finetuning
LOGFILE=/home/skavlak/finetuning/logs/watch_run4_instruct_chain.log
POLL_SECONDS=300
MERGED=/uss/skavlak/tb_cpt_run4_instruct_full_instruct_slerp_merged

echo "$(date) Starting CPT(run4, instruct-start) -> merge -> eval -> score chain watcher (PID $$)" >> "$LOGFILE"

# --- Step 1: wait for CPT completion ---
while true; do
    latest_log=$(ls -t /home/skavlak/finetuning/logs/cpt_run4_instruct_full_*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -q "^CPT (Run 4, Instruct-start, full-parameter) complete\.\$" "$latest_log"; then
        echo "$(date) CPT (run4, instruct-start) complete." >> "$LOGFILE"
        break
    fi
    if [ -n "$latest_log" ] && grep -qi "FAILED" "$latest_log"; then
        echo "$(date) CPT FAILED, see $latest_log. Resubmitting (train_cpt.py is resumable)." >> "$LOGFILE"
        sbatch /home/skavlak/finetuning/4_training/slurm/cpt/run_cpt_run4_instruct_full.slurm >> "$LOGFILE" 2>&1
    fi
    sleep "$POLL_SECONDS"
done

# --- Step 2: submit merge, wait for it ---
echo "$(date) Submitting SLERP merge" >> "$LOGFILE"
sbatch /home/skavlak/finetuning/4_training/slurm/merge/run_merge_run4_instruct_cpt_instruct.slurm >> "$LOGFILE" 2>&1
while true; do
    sleep "$POLL_SECONDS"
    latest_log=$(ls -t /home/skavlak/finetuning/logs/merge_run4_instruct_cpt_instruct_*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -q "^merge_run4_instruct_cpt_instruct complete\." "$latest_log"; then
        echo "$(date) Merge complete." >> "$LOGFILE"
        break
    fi
    if [ -n "$latest_log" ] && grep -qi "FAILED" "$latest_log"; then
        echo "$(date) MERGE FAILED, see $latest_log. Exiting chain." >> "$LOGFILE"
        exit 1
    fi
done

# --- Step 3: submit eval, wait for it ---
echo "$(date) Submitting merged-no-SFT aligned-960 eval" >> "$LOGFILE"
sbatch --export=ALL,COND_NAME=run4_instruct_merged_nosft,MODEL="$MERGED",TOKENIZER="$MERGED" /home/skavlak/finetuning/5_evaluation/2_inference/run_eval_aligned960_generic.slurm >> "$LOGFILE" 2>&1
while true; do
    sleep "$POLL_SECONDS"
    latest_log=$(ls -t /home/skavlak/finetuning/logs/eval_aligned960_*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -q "^eval_aligned960_run4_instruct_merged_nosft complete\.\$" "$latest_log"; then
        echo "$(date) Eval complete." >> "$LOGFILE"
        break
    fi
    if [ -n "$latest_log" ] && grep -qi "FAILED" "$latest_log"; then
        echo "$(date) EVAL FAILED, see $latest_log. Exiting chain." >> "$LOGFILE"
        exit 1
    fi
done

# --- Step 4: submit GPT-4o scoring for merged-no-SFT, wait for it ---
echo "$(date) Submitting GPT-4o scoring (merged-no-SFT)" >> "$LOGFILE"
sbatch /home/skavlak/finetuning/5_evaluation/3_scoring/run_score_aligned960_run4_instruct_merged_nosft.slurm >> "$LOGFILE" 2>&1
while true; do
    sleep "$POLL_SECONDS"
    latest_log=$(ls -t /home/skavlak/finetuning/logs/score_run4_instruct_merged_nosft_*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -q "^run4_instruct_merged_nosft scoring complete\.\$" "$latest_log"; then
        echo "$(date) Merged-no-SFT scoring complete." >> "$LOGFILE"
        break
    fi
    if [ -n "$latest_log" ] && grep -qi "FAILED" "$latest_log"; then
        echo "$(date) SCORING FAILED, see $latest_log. Exiting chain before SFT step." >> "$LOGFILE"
        exit 1
    fi
done

# --- Step 5: submit SFT on the merged model, wait for it ---
echo "$(date) Submitting SFT QLoRA on merged model" >> "$LOGFILE"
sbatch /home/skavlak/finetuning/4_training/slurm/cpt_sft/run_sft_qlora_run4_instruct_merged.slurm >> "$LOGFILE" 2>&1
while true; do
    sleep "$POLL_SECONDS"
    latest_log=$(ls -t /home/skavlak/finetuning/logs/sft_qlora_run4_instruct_merged_*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -q "^SFT QLoRA on Instruct-start merged model (Run 4 corpus) complete\.\$" "$latest_log"; then
        echo "$(date) SFT on merged model complete." >> "$LOGFILE"
        break
    fi
    if [ -n "$latest_log" ] && grep -qi "FAILED" "$latest_log"; then
        echo "$(date) SFT FAILED, see $latest_log. Resubmitting (train_sft.py QLoRA checkpoints are resumable)." >> "$LOGFILE"
        sbatch /home/skavlak/finetuning/4_training/slurm/cpt_sft/run_sft_qlora_run4_instruct_merged.slurm >> "$LOGFILE" 2>&1
    fi
done

# --- Step 6: submit merged+SFT eval, wait for it ---
ADAPTER=/uss/skavlak/tb_sft_run4_instruct_merged_qlora_checkpoints/final
echo "$(date) Submitting merged+SFT aligned-960 eval" >> "$LOGFILE"
sbatch --export=ALL,COND_NAME=run4_instruct_merged_sft,MODEL="$MERGED",TOKENIZER="$MERGED",ADAPTER="$ADAPTER" /home/skavlak/finetuning/5_evaluation/2_inference/run_eval_aligned960_generic.slurm >> "$LOGFILE" 2>&1
while true; do
    sleep "$POLL_SECONDS"
    latest_log=$(ls -t /home/skavlak/finetuning/logs/eval_aligned960_*.log 2>/dev/null | head -1)
    if [ -n "$latest_log" ] && grep -q "^eval_aligned960_run4_instruct_merged_sft complete\.\$" "$latest_log"; then
        echo "$(date) Merged+SFT eval complete." >> "$LOGFILE"
        break
    fi
    if [ -n "$latest_log" ] && grep -qi "FAILED" "$latest_log"; then
        echo "$(date) EVAL FAILED, see $latest_log. Exiting chain." >> "$LOGFILE"
        exit 1
    fi
done

# --- Step 7: submit GPT-4o scoring for merged+SFT ---
echo "$(date) Submitting GPT-4o scoring (merged+SFT)" >> "$LOGFILE"
sbatch /home/skavlak/finetuning/5_evaluation/3_scoring/run_score_aligned960_run4_instruct_merged_sft.slurm >> "$LOGFILE" 2>&1
echo "$(date) Chain watcher done (scoring runs independently from here)." >> "$LOGFILE"
