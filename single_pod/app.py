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
