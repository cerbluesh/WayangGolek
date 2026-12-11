"""
Universal Agent Server — satu server, banyak provider API.
Mendukung: openai, anthropic, google, groq, mistral, deepseek, together, ollama, custom.
Jalankan: python universal_agent.py --port 9100
"""
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn, sys, os, requests, json

class Req(BaseModel):
    state: list[float] = [0.1] * 16
    prompt: str = ""

class AgentConfig(BaseModel):
    provider: str
    model: str
    api_key: str = ""
    base_url: str = ""

app = FastAPI()

# ============================================================
# PROVIDER ADAPTERS
# ============================================================
def call_openai(prompt, model, api_key, base_url=""):
    url = (base_url or "https://api.openai.com/v1") + "/chat/completions"
    r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": [{"role":"user","content":prompt}], "max_tokens": 300}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

def call_anthropic(prompt, model, api_key, base_url=""):
    url = (base_url or "https://api.anthropic.com/v1") + "/messages"
    r = requests.post(url, headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
        json={"model": model, "max_tokens": 300, "messages": [{"role":"user","content":prompt}]}, timeout=60)
    return r.json()["content"][0]["text"]

def call_google(prompt, model, api_key, base_url=""):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=60)
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]

def call_groq(prompt, model, api_key, base_url=""):
    from groq import Groq
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(model=model, messages=[{"role":"user","content":prompt}], max_tokens=300)
    return resp.choices[0].message.content

def call_mistral(prompt, model, api_key, base_url=""):
    url = "https://api.mistral.ai/v1/chat/completions"
    r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": [{"role":"user","content":prompt}], "max_tokens": 300}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

def call_deepseek(prompt, model, api_key, base_url=""):
    url = (base_url or "https://api.deepseek.com/v1") + "/chat/completions"
    r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": [{"role":"user","content":prompt}], "max_tokens": 300}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

def call_together(prompt, model, api_key, base_url=""):
    url = "https://api.together.xyz/v1/chat/completions"
    r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": [{"role":"user","content":prompt}], "max_tokens": 300}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

def call_ollama(prompt, model, api_key="", base_url=""):
    url = (base_url or "http://localhost:11434") + "/api/generate"
    r = requests.post(url, json={"model": model, "prompt": prompt, "stream": False}, timeout=120)
    return r.json()["response"]

def call_custom(prompt, model, api_key, base_url):
    """Custom: kirim ke URL apa saja, harap respons JSON {result: ...}"""
    r = requests.post(base_url, headers={"Authorization": f"Bearer {api_key}"},
        json={"prompt": prompt, "model": model}, timeout=60)
    d = r.json()
    return d.get("result") or d.get("text") or d.get("content") or str(d)

PROVIDERS = {
    "openai": call_openai, "anthropic": call_anthropic, "google": call_google,
    "groq": call_groq, "mistral": call_mistral, "deepseek": call_deepseek,
    "together": call_together, "ollama": call_ollama, "custom": call_custom,
}

# Config agent: dari file JSON atau env
from pathlib import Path
_candidates = [
    os.environ.get("AGENT_CONFIG"),
    str(Path.home() / ".wayang" / "agents_config.json"),
    "agents_config.json",
]
CONFIG_PATH = next((p for p in _candidates if p and os.path.exists(p)), "agents_config.json")
AGENTS = {}

def load_config():
    global AGENTS
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            data = json.load(f)
        for a in data.get("agents", []):
            AGENTS[a["id"]] = a

load_config()

@app.post("/run")
def run(req: Req):
    # Cari agent yang cocok dari config (default: agent 0)
    aid = 0
    cfg = AGENTS.get(aid) or AGENTS.get(str(aid))
    if not cfg:
        return {"reward": -1.0, "result": "no agent config", "model": "none"}
    provider = cfg.get("provider", "openai")
    model = cfg.get("model", "gpt-4o-mini")
    api_key = cfg.get("api_key", "") or os.environ.get(f"{provider.upper()}_API_KEY", "")
    base_url = cfg.get("base_url", "")
    try:
        fn = PROVIDERS.get(provider, call_openai)
        answer = fn(req.prompt, model, api_key, base_url)
        reward = min(len(answer) / 300.0, 1.0)
        return {"reward": reward, "result": answer, "model": f"{provider}:{model}"}
    except Exception as e:
        return {"reward": -1.0, "result": f"error: {e}", "model": f"{provider}:{model}"}

@app.post("/run/{agent_id}")
def run_agent(agent_id: int, req: Req):
    cfg = AGENTS.get(agent_id) or AGENTS.get(str(agent_id))
    if not cfg:
        return {"reward": -1.0, "result": f"agent {agent_id} tidak ada", "model": "none"}
    provider = cfg.get("provider", "openai")
    model = cfg.get("model", "gpt-4o-mini")
    api_key = cfg.get("api_key", "") or os.environ.get(f"{provider.upper()}_API_KEY", "")
    base_url = cfg.get("base_url", "")
    try:
        fn = PROVIDERS.get(provider, call_openai)
        answer = fn(req.prompt, model, api_key, base_url)
        reward = min(len(answer) / 300.0, 1.0)
        return {"reward": reward, "result": answer, "model": f"{provider}:{model}"}
    except Exception as e:
        return {"reward": -1.0, "result": f"error: {e}", "model": f"{provider}:{model}"}

@app.get("/health")
def health():
    return {"status": "ok", "agents": len(AGENTS), "providers": list(PROVIDERS.keys())}

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 9100
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
