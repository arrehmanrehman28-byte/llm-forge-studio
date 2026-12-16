FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt requirements-training.txt pyproject.toml ./
COPY backend/ ./backend/
COPY app.py ./

# Install Python dependencies. Install torch from its CPU index separately;
# requirements.txt pins the compatible Gradio/FastAPI/Starlette stack.
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt && \
    python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --no-cache-dir -r requirements-training.txt

# Copy rest of app
COPY . .

# Create necessary directories
RUN mkdir -p checkpoints exports scratch_models

# Expose ports
EXPOSE 7860 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# Start both servers
CMD ["sh", "-c", "python backend/server.py & python app.py"]

# Labels for GitHub
LABEL org.opencontainers.image.title="LLM Forge Studio"
LABEL org.opencontainers.image.description="Local-first Gradio workbench for data preparation, fine-tuning, evaluation, and model export"
LABEL org.opencontainers.image.source="https://github.com/arrehmanrehman28-byte/llm-forge-studio"
