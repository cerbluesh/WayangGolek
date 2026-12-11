from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn, sys, os
from groq import Groq

class Req(BaseModel):
    state: list[float]
    prompt: str = "Jelaskan apa itu AI dalam satu kalimat."

# Model Groq per agent (8 model/varian)
MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
]

def make_app(agent_id):
    app = FastAPI()
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    @app.post("/run")
    def run(req: Req):
        model = MODELS[agent_id % len(MODELS)]
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role":"user","content":req.prompt}],
                max_tokens=120,
                temperature=0.3,
            )
            answer = resp.choices[0].message.content.strip()
            # Reward: panjang jawaban (proxy kualitas) + bonus jika model besar
            # Reward kaya: panjang + keragaman kata + bonus model besar
            words = set(answer.lower().split())
            diversity = len(words) / max(len(answer.split()), 1)
            base = min(len(answer) / 200.0, 1.0)
            bonus = 1.0 if agent_id == 0 else (0.3 if agent_id < 4 else -0.5)
            # Penalti jika jawaban bukan Latin (Arab, CJK, dll)
            latin_chars = sum(1 for c in answer if c.isascii() and c.isalpha())
            total_chars = sum(1 for c in answer if c.isalpha()) or 1
            latin_ratio = latin_chars / total_chars
            lang_penalty = 0.0 if latin_ratio > 0.7 else -0.3
            reward = base * 0.5 + diversity * 0.3 + bonus * 0.2 + lang_penalty
            return {"reward": reward, "result": answer, "model": model}
        except Exception as e:
            return {"reward": -1.0, "result": f"error: {e}", "model": model}
    return app

if __name__ == "__main__":
    agent_id = int(sys.argv[1])
    port = 9001 + agent_id
    uvicorn.run(make_app(agent_id), host="0.0.0.0", port=port, log_level="error")
