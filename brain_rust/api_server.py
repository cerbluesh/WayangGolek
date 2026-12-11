from fastapi import FastAPI
from pydantic import BaseModel
import threading
from brain_rust import MoENetwork

app = FastAPI()
net = MoENetwork(in_dim=64, hidden=64, n_layer=8, n_experts=8, top_k=2, seed=42)
lock = threading.Lock()

class InferReq(BaseModel):
    x: list[float]

@app.post("/infer")
def infer(req: InferReq):
    with lock:
        out = net.forward(req.x)
    return {"out": out}

@app.get("/params")
def params():
    return {"total": net.count_total_params(), "active": net.count_active_params()}

@app.post("/save")
def save(path: str = "skill_moe.json"):
    net.save(path)
    return {"saved": path}

@app.post("/load")
def load(path: str = "skill_moe.json"):
    global net
    net = MoENetwork.load(path)
    return {"loaded": path}
