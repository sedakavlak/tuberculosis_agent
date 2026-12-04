#!/bin/bash
#SBATCH --job-name=tb_chat_demo
#SBATCH --nodelist=gpu4
#SBATCH --partition=compute-gpu4
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/skavlak/finetuning/logs/chat_demo_%j.log
#SBATCH --error=/home/skavlak/finetuning/logs/chat_demo_%j.err

# Runs the public demo UI: SFT-3 alone (no RAG, no CPT) behind HTTP Basic
# Auth, exposed off the lab network via a Cloudflare quick tunnel. Everything
# (Flask app + tunnel) lives inside this one SLURM job so it only occupies a
# GPU while the demo is actually needed - `scancel <jobid>` tears both down.
#
# Submit:   sbatch run_chat_demo.slurm
# Find URL: tail -f /home/skavlak/finetuning/logs/chat_demo_url_<jobid>.txt
# Stop:     scancel <jobid>

set -uo pipefail
mkdir -p /home/skavlak/finetuning/logs
export CUDA_HOME=/home/skavlak/miniconda3/envs/autorag
export TRITON_CACHE_DIR=/tmp/triton_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/uss/skavlak/hf_models
export HF_TOKEN=$(cat /home/skavlak/.cache/huggingface/token)

PYTHON=/home/skavlak/venv/bin/python3
PORT=8891
URL_FILE=/home/skavlak/finetuning/logs/chat_demo_url_${SLURM_JOB_ID}.txt
CLOUDFLARED=/home/skavlak/bin/cloudflared

# Shared demo credentials - override by exporting TB_UI_USER/TB_UI_PASS
# before `sbatch`'ing this script if you want to pick your own.
export TB_UI_USER="${TB_UI_USER:-tbdemo}"
export TB_UI_PASS="${TB_UI_PASS:-$(openssl rand -hex 6)}"

cleanup() {
    echo "Caught signal, shutting down chat_ui + cloudflared..."
    kill "${CHAT_PID:-}" "${TUNNEL_PID:-}" 2>/dev/null
    wait
}
trap cleanup TERM INT EXIT

echo "=== TB chat demo (SFT-3, no RAG, no CPT) ==="
cd /home/skavlak/finetuning/rag

$PYTHON chat_ui.py --no-rag --host 127.0.0.1 --port "$PORT" \
    > /home/skavlak/finetuning/logs/chat_demo_app_${SLURM_JOB_ID}.log 2>&1 &
CHAT_PID=$!

echo "Waiting for chat_ui to come up on port $PORT..."
for i in $(seq 1 180); do
    if curl -s -o /dev/null "http://127.0.0.1:${PORT}/" --max-time 2; then
        echo "chat_ui is up after ${i}0s-ish."
        break
    fi
    sleep 5
done

TUNNEL_LOG=/home/skavlak/finetuning/logs/chat_demo_tunnel_${SLURM_JOB_ID}.log
PUBLIC_URL=""
for attempt in $(seq 1 5); do
    echo "Starting cloudflared quick tunnel (attempt $attempt)..."
    : > "$TUNNEL_LOG"
    $CLOUDFLARED tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" >> "$TUNNEL_LOG" 2>&1 &
    TUNNEL_PID=$!

    # cloudflared prints the public URL (<subdomain>.trycloudflare.com, never
    # the literal api.trycloudflare.com it POSTs to) to its own log once the
    # quick-tunnel request succeeds.
    for i in $(seq 1 30); do
        PUBLIC_URL=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | grep -v '^https://api\.' | head -1)
        if [ -n "$PUBLIC_URL" ]; then
            break 2
        fi
        if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
            break  # cloudflared died (e.g. transient "context deadline exceeded") - retry
        fi
        sleep 2
    done
    kill "$TUNNEL_PID" 2>/dev/null
    wait "$TUNNEL_PID" 2>/dev/null
    sleep 3
done

{
    echo "Public URL:  ${PUBLIC_URL:-<not found yet - check chat_demo_tunnel_${SLURM_JOB_ID}.log>}"
    echo "Username:    $TB_UI_USER"
    echo "Password:    $TB_UI_PASS"
    echo "SLURM job:   $SLURM_JOB_ID  (stop with: scancel $SLURM_JOB_ID)"
} > "$URL_FILE"
cat "$URL_FILE"

wait -n "$CHAT_PID" "$TUNNEL_PID"
