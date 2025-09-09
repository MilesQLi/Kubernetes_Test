# Small, reproducible Python image
FROM python:3.10-slim

# Avoid interactive prompts; speed up pip
ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for torch wheels and basic build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-pull model weights into the image to avoid first-run downloads
# (keeps demos snappy and avoids outbound calls in restricted envs)
RUN python - <<'PY'
from transformers import AutoTokenizer, AutoModelForCausalLM
m = "gpt2"
AutoTokenizer.from_pretrained(m)
AutoModelForCausalLM.from_pretrained(m)
print("Cached", m)
PY

# Add app
COPY app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host=0.0.0.0", "--port=8000"]
