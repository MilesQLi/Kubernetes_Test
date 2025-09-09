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
