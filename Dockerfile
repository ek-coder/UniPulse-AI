FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_MODELS=/home/user/.ollama/models \
    UNIPULSE_OLLAMA_URL=http://127.0.0.1:11434 \
    UNIPULSE_MODEL=qwen2.5:3b \
    UNIPULSE_NUM_CTX=2048 \
    UNIPULSE_MAX_TOKENS=320 \
    UNIPULSE_TIMEOUT_SEC=120

# System utilities required for Ollama installation and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama runtime
RUN curl -fsSL https://ollama.com/install.sh | sh

# Create non-root user (required by Hugging Face Spaces UID 1000)
RUN useradd -m -u 1000 user && \
    mkdir -p /home/user/.ollama/models /home/user/app/data && \
    chown -R user:user /home/user

WORKDIR /home/user/app

# Install Python dependencies
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source and sample assets
COPY --chown=user:user . .
RUN chmod +x /home/user/app/start.sh && \
    chown -R user:user /home/user/app

USER user

# Pre-pull Qwen2.5-3B-Instruct into the image so container startup is fast
RUN ollama serve >/tmp/ollama-build.log 2>&1 & \
    OLLAMA_PID=$!; \
    for i in $(seq 1 30); do \
        if curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi; \
        sleep 1; \
    done; \
    ollama pull qwen2.5:3b; \
    kill $OLLAMA_PID || true; \
    wait $OLLAMA_PID 2>/dev/null || true

EXPOSE 7860

CMD ["/home/user/app/start.sh"]
