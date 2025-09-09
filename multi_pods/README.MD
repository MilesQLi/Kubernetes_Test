https://chatgpt.com/c/68be2275-588c-832a-a949-1389ebc98d29

Totally agree — let’s split this into multiple pods with proper services and an Ingress. We’ll have:

* **gpt2-api** (FastAPI) — serves `/api/complete` (scales with an HPA)
* **gpt2-web** (Nginx) — serves the static web UI at `/`
* **Ingress** — routes `/` → web, `/api/*` → api

Below are the updated files and exact steps.

---

# Project layout

```
gpt2-k8s/
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html
│   └── Dockerfile
└── k8s.yaml
```

---

# Backend (FastAPI)

**backend/app.py**

```python
import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = os.getenv("MODEL_NAME", "gpt2")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "60"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.9"))
TOP_P = float(os.getenv("TOP_P", "0.95"))

app = FastAPI(title="gpt2-api")

# CORS is handy during local dev; with Ingress same-origin it won’t be used, but harmless.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Load once at startup
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()
device = torch.device("cpu")
model.to(device)

class CompleteReq(BaseModel):
    prompt: str

@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"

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

**backend/requirements.txt**

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
transformers==4.44.2
torch==2.3.1
```

**backend/Dockerfile**

```dockerfile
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
```

---

# Frontend (Nginx static)

**frontend/index.html**

```html
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>GPT-2 Demo (Kubernetes, multi-pod)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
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
  <p class="small">Multi-pod setup: Frontend → Ingress → Backend (FastAPI).</p>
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
    // Ingress routes /api/* to the backend service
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
```

**frontend/Dockerfile**

```dockerfile
FROM nginx:alpine
COPY index.html /usr/share/nginx/html/index.html
# Default nginx.conf already serves /usr/share/nginx/html on :80
EXPOSE 80
```

---

# Kubernetes (Deployments, Services, Ingress, HPA)

**k8s.yaml**

```yaml
# --- Backend Deployment + Service
apiVersion: apps/v1
kind: Deployment
metadata:
  name: gpt2-api
  labels: { app: gpt2-api }
spec:
  replicas: 1
  selector:
    matchLabels: { app: gpt2-api }
  template:
    metadata:
      labels: { app: gpt2-api }
    spec:
      containers:
        - name: gpt2-api
          image: gpt2-api:0.2.0   # build & load into Minikube
          imagePullPolicy: IfNotPresent
          ports:
            - containerPort: 8000
          env:
            - { name: MODEL_NAME, value: "gpt2" }
            - { name: MAX_NEW_TOKENS, value: "60" }
            - { name: TEMPERATURE, value: "0.9" }
            - { name: TOP_P, value: "0.95" }
          readinessProbe:
            httpGet: { path: /healthz, port: 8000 }
            initialDelaySeconds: 5
            periodSeconds: 5
          livenessProbe:
            httpGet: { path: /healthz, port: 8000 }
            initialDelaySeconds: 20
            periodSeconds: 10
          resources:
            requests:
              cpu: "500m"
              memory: "1Gi"
            limits:
              cpu: "2"
              memory: "2Gi"
---
apiVersion: v1
kind: Service
metadata:
  name: gpt2-api
  labels: { app: gpt2-api }
spec:
  type: ClusterIP
  selector:
    app: gpt2-api
  ports:
    - name: http
      port: 8000
      targetPort: 8000

# --- Frontend Deployment + Service
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: gpt2-web
  labels: { app: gpt2-web }
spec:
  replicas: 2
  selector:
    matchLabels: { app: gpt2-web }
  template:
    metadata:
      labels: { app: gpt2-web }
    spec:
      containers:
        - name: gpt2-web
          image: gpt2-web:0.2.0
          imagePullPolicy: IfNotPresent
          ports:
            - containerPort: 80
          readinessProbe:
            httpGet: { path: /, port: 80 }
            initialDelaySeconds: 3
            periodSeconds: 5
          livenessProbe:
            httpGet: { path: /, port: 80 }
            initialDelaySeconds: 10
            periodSeconds: 10
          resources:
            requests:
              cpu: "50m"
              memory: "64Mi"
            limits:
              cpu: "200m"
              memory: "128Mi"
---
apiVersion: v1
kind: Service
metadata:
  name: gpt2-web
  labels: { app: gpt2-web }
spec:
  type: ClusterIP
  selector:
    app: gpt2-web
  ports:
    - name: http
      port: 80
      targetPort: 80

# --- Ingress (NGINX)
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: gpt2
  annotations:
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300"
spec:
  ingressClassName: nginx
  rules:
    - http:
        paths:
          - path: /api
            pathType: Prefix
            backend:
              service:
                name: gpt2-api
                port:
                  number: 8000
          - path: /
            pathType: Prefix
            backend:
              service:
                name: gpt2-web
                port:
                  number: 80

# --- Horizontal Pod Autoscaler for the API
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: gpt2-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: gpt2-api
  minReplicas: 1
  maxReplicas: 3
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 60
```

---

# Build, load, deploy, and open

From the project root:

```bash
# 0) Start Minikube
minikube start

# 1) Build images
docker build -t gpt2-api:0.2.0 ./backend
docker build -t gpt2-web:0.2.0 ./frontend

# 2) Load images into Minikube
minikube image load gpt2-api:0.2.0
minikube image load gpt2-web:0.2.0

# 3) Enable addons you'll use
minikube addons enable ingress
minikube addons enable metrics-server

# 4) Apply manifests
kubectl apply -f k8s.yaml

# 5) Wait for pods & ingress
kubectl get pods -w
kubectl get ingress

# 6) Open in browser (Ingress has no host, so just hit cluster IP)
echo "http://$(minikube ip)/"
```

If you prefer not to use Ingress, you can port-forward instead:

```bash
kubectl port-forward svc/gpt2-web 8080:80
kubectl port-forward svc/gpt2-api 8081:8000
# Then open http://localhost:8080 (frontend calls backend via http://localhost:8081/api/complete).
# If you do this, change the fetch URL in index.html accordingly, or keep Ingress to avoid CORS/config changes.
```

---

## Why this is meaningfully multi-pod

* Independent Deployments → independent scaling & rollouts.
* Stable Services → clean service discovery inside the cluster.
* Ingress → single entrypoint with path-based routing.
* HPA on backend → add replicas when CPU rises (needs `metrics-server`).

Want me to add a **Redis cache** for repeated prompts, or wire in **distilgpt2** for faster CPU inference?



Great—your pods and endpoints look perfect. The issue is just **how you’re reaching the Ingress** on Windows/Minikube.

On Minikube, the **ingress-nginx controller** is usually exposed as a **NodePort** Service. That means port **80 isn’t open on the node IP**; you must hit the controller’s **NodePort** (a high port like 31xxx). Here are three easy ways:

## Option 1 — Let Minikube print the right URL (easiest)

```cmd
minikube service -n ingress-nginx ingress-nginx-controller --url
```

It will output something like:

```
http://192.168.49.2:31579
```

Open that URL in your browser — it will route `/` → gpt2-web and `/api/*` → gpt2-api.

## Option 2 — Find the NodePort, then open it

```cmd
kubectl -n ingress-nginx get svc ingress-nginx-controller
```

Look for the `PORT(S)` column (e.g., `80:31579/TCP`). Then:

```cmd
for /f %i in ('minikube ip') do start http://%i:31579/
```

## Option 3 — Port-forward the ingress controller (no NodePort needed)

```cmd
kubectl -n ingress-nginx port-forward deploy/ingress-nginx-controller 8080:80
start http://localhost:8080/
```

## (Optional) If the controller is `LoadBalancer`

If `kubectl -n ingress-nginx get svc ingress-nginx-controller` shows `TYPE=LoadBalancer` with `EXTERNAL-IP <pending>`, run:

```cmd
minikube tunnel
```

Then check the service again; once it has an external IP, open `http://<that-external-ip>/`.

---

### Sanity check

Your Services now have endpoints:

```
gpt2-web   10.244.0.7:80,10.244.0.9:80
gpt2-api   10.244.0.8:8000
```

So once you reach the controller (via its NodePort, port-forward, or tunnel), your page should load at `/` and the button should POST to `/api/complete`.

If you get anything other than the UI (e.g., 404 from Ingress), share the output of:

```cmd
kubectl describe ingress gpt2
kubectl -n ingress-nginx get svc ingress-nginx-controller
```

…but odds are Option 1 will just work.
