Awesome—let’s spin up a tiny “GPT-2 in a pod” with a web UI on your local Minikube. We’ll build one container that serves both:

* a FastAPI endpoint for text completion, and
* a minimal HTML page so you can type a prompt and get continuations.

Below are the files and the exact commands to run.

---

# 1) Project layout

```
gpt2-web/
├── app.py
├── requirements.txt
├── Dockerfile
└── k8s.yaml
```

---

# 2) App code (FastAPI + simple web page)

**app.py**

```python
import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "60"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.9"))
TOP_P = float(os.getenv("TOP_P", "0.95"))

app = FastAPI()

# Load model once at startup
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
device = torch.device("cpu")
model.to(device)

INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>GPT-2 Demo (Kubernetes)</title>
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem; max-width: 800px; }
    h1 { margin-bottom: .25rem; }
    .card { border: 1px solid #ddd; border-radius: 12px; padding: 1rem; box-shadow: 0 2px 8px rgba(0,0,0,.04); }
    textarea { width: 100%; height: 140px; font-size: 16px; }
    button { padding: .6rem 1rem; border-radius: 8px; border: 0; cursor: pointer; }
    button:disabled { opacity: .6; cursor: not-allowed; }
    .row { display: flex; gap: 1rem; align-items: center; }
    .small { color: #666; font-size: .9rem; }
    pre { white-space: pre-wrap; word-wrap: break-word; }
  </style>
</head>
<body>
  <h1>GPT-2 Text Completion</h1>
  <p class="small">This pod is running GPT-2 locally inside Kubernetes (Minikube).</p>
  <div class="card">
    <label for="prompt"><strong>Prompt</strong></label><br/>
    <textarea id="prompt" placeholder="Type a prompt..."></textarea>
    <div class="row" style="margin-top:.75rem;">
      <button id="go">Complete</button>
      <span id="status" class="small"></span>
    </div>
    <h3>Completion</h3>
    <pre id="out"></pre>
  </div>
<script>
const btn = document.getElementById('go');
const out = document.getElementById('out');
const status = document.getElementById('status');
btn.addEventListener('click', async () => {
  const prompt = document.getElementById('prompt').value || "";
  out.textContent = "";
  btn.disabled = true;
  status.textContent = "Generating...";
  try {
    const r = await fetch('/api/complete', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ prompt })
    });
    const data = await r.json();
    out.textContent = data.completion || "(no text)";
  } catch (e) {
    out.textContent = "Error: " + e;
  } finally {
    btn.disabled = false;
    status.textContent = "";
  }
});
</script>
</body>
</html>
"""

class CompleteReq(BaseModel):
    prompt: str

@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"

@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX_HTML)

@app.post("/api/complete")
def complete(req: CompleteReq):
    prompt = req.prompt or ""
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            do_sample=True,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    completion = full_text[len(prompt):] if full_text.startswith(prompt) else full_text
    return JSONResponse({"completion": completion})
```

**requirements.txt**

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
transformers==4.44.2
torch==2.3.1
```

> Notes:
>
> * This runs on CPU. It’s fine for a demo. If you want GPU later, we can adjust.
> * Generation defaults can be changed via env vars: `MODEL_NAME`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_P`.

---

# 3) Dockerfile

**Dockerfile**

```dockerfile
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
```

---

# 4) Kubernetes manifest (Deployment + Service)

**k8s.yaml**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: gpt2-web
  labels:
    app: gpt2-web
spec:
  replicas: 1
  selector:
    matchLabels:
      app: gpt2-web
  template:
    metadata:
      labels:
        app: gpt2-web
    spec:
      containers:
        - name: gpt2-web
          image: gpt2-web:0.1.0   # we'll build & load this into Minikube
          imagePullPolicy: IfNotPresent
          ports:
            - containerPort: 8000
          env:
            - name: MODEL_NAME
              value: "gpt2"
            - name: MAX_NEW_TOKENS
              value: "60"
            - name: TEMPERATURE
              value: "0.9"
            - name: TOP_P
              value: "0.95"
          readinessProbe:
            httpGet:
              path: /healthz
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 5
          livenessProbe:
            httpGet:
              path: /healthz
              port: 8000
            initialDelaySeconds: 15
            periodSeconds: 10
          resources:
            requests:
              cpu: "500m"
              memory: "1.5Gi"
            limits:
              cpu: "2"
              memory: "3Gi"
---
apiVersion: v1
kind: Service
metadata:
  name: gpt2-web
  labels:
    app: gpt2-web
spec:
  type: NodePort
  selector:
    app: gpt2-web
  ports:
    - name: http
      port: 80
      targetPort: 8000
      # nodePort will be assigned automatically; we'll use `minikube service` to open it
```

---

# 5) Build, load, deploy, and open

From the project root (`gpt2-web/`):

```bash
# A) Start Minikube (if not already)
minikube start

# B) Build the image directly into Minikube’s Docker daemon (two options):

# Option 1 (simple): build on your host, then load into Minikube
docker build -t gpt2-web:0.1.0 .
minikube image load gpt2-web:0.1.0

# Option 2 (build inside Minikube — also works great)
# minikube image build -t gpt2-web:0.1.0 .

# C) Apply the manifest
kubectl apply -f k8s.yaml

# D) Wait for the pod to become Ready
kubectl get pods -w

# E) Open the service in your browser (Minikube will print a URL)
minikube service gpt2-web --url
```

Copy the URL that `minikube service` prints (e.g., `http://127.0.0.1:xxxxx`) into your browser—you’ll see the web page. Type a prompt and hit **Complete**.

---

## Handy commands

```bash
# Logs
kubectl logs deploy/gpt2-web -f

# Port-forward (alternative to 'minikube service'):
kubectl port-forward svc/gpt2-web 8080:80
# then visit http://localhost:8080

# Update config (e.g., temperature) and rollout:
# edit k8s.yaml env values or use:
kubectl set env deployment/gpt2-web TEMPERATURE=1.1
kubectl rollout status deployment/gpt2-web
```

---

If you want an Ingress instead of NodePort (so it’s always at `http://gpt2.localdev.me/` or similar), say the word and I’ll add a tiny Ingress manifest using the Minikube NGINX addon.
