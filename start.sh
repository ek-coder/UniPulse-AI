#!/usr/bin/env bash
set -euo pipefail

# Start local Ollama daemon inside the container
ollama serve >/tmp/ollama.log 2>&1 &

# Wait briefly for Ollama API to become reachable
for _ in $(seq 1 20); do
    if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

# Ensure the configured model is available (pulls in background if missing)
MODEL_NAME="${UNIPULSE_MODEL:-qwen2.5:3b}"
if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    if ! ollama list | grep -q "${MODEL_NAME%%:*}"; then
        ollama pull "${MODEL_NAME}" >/tmp/ollama-pull.log 2>&1 &
    fi
fi

# Launch Streamlit on Hugging Face Spaces port (7860) or Cloud Run $PORT
APP_PORT="${PORT:-7860}"
exec python3 -m streamlit run app.py \
    --server.port="${APP_PORT}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false
