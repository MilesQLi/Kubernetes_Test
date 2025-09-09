FROM python:3.10-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Torch CPU wheels rely on libgomp
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Pre-cache model to avoid first-run download
RUN python - <<'PY'
from transformers import AutoTokenizer, AutoModelForCausalLM
m = "gpt2"
AutoTokenizer.from_pretrained(m)
AutoModelForCausalLM.from_pretrained(m)
print("Cached", m)
PY

COPY app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host=0.0.0.0", "--port=8000"]
