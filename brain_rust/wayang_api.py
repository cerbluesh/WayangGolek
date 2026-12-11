from fastapi import FastAPI
from pydantic import BaseModel
import threading, requests, time, json
from brain_rust import WayangBrain, WayangDB, WayangOrganism
from truth_filter import truth_filter
from chat_engine import chat_turn

app = FastAPI()
brain = WayangBrain(input_dim=64, hidden=64, n_layer=8, state_dim=16, n_actions=8, mode='dense', seed=42)
brain.set_noise(0.0)
db = WayangDB('wayang.db')
organism = WayangOrganism(16)
# Load organ dari DB
try:
    for aid, role, trust, absorbed, influence in db.load_organs():
        organism.add_organ(aid, role)
except Exception as e:
    print("load organs:", e)
lock = threading.Lock()

# ============================================================
# Model request
# ============================================================
class ForwardReq(BaseModel):
    x: list[float]
    state: list[float]
    mode: str = 'dense'  # 'dense' atau 'moe'

class StepReq(BaseModel):
    x: list[float]
    state: list[float]
    prompt: str = "Apa itu AI?"
    lr: float = 0.05

class TrainReq(BaseModel):
    x: list[float]
    target: list[float]
    lr: float = 0.05

class AgentReq(BaseModel):
    name: str
    url: str
    model: str | None = None

class AskReq(BaseModel):
    prompt: str
    state: list[float]
    consensus_threshold: float = 0.18

# ============================================================
# Brain endpoints
# ============================================================
@app.post("/forward")
def forward(req: ForwardReq):
    with lock:
        d, f, doubt, m, o, a, v = brain.forward(req.x, req.state)
    return {"draft":d, "final":f, "doubt":doubt, "motor":m, "otonom":o, "action":a, "value":v}

@app.post("/step")
def step(req: StepReq):
    with lock:
        _, _, _, _, _, a, _ = brain.forward(req.x, req.state)
        # ambil agent dari DB (round-robin atau acak)
        agents = db.list_agents()
        enabled = [ag for ag in agents if ag[4] == 1]
        if enabled:
            ag = enabled[a % len(enabled)]
            try:
                r = requests.post(ag[2], json={"state": req.state, "prompt": req.prompt}, timeout=30)
                d = r.json()
                reward = float(d.get("reward", 0.0))
                result = d.get("result", "")
                model = d.get("model")
            except Exception as e:
                reward, result, model = -0.5, f"error: {e}", None
        else:
            reward, result, model = -1.0, "no agents", None
        _, v, loss = brain.step(req.x, req.state, reward, req.lr)
        try:
            db.log_experience(req.prompt, req.state, a, reward, result, model, loss)
        except Exception as e:
            print("DB log error:", e)
    return {"action":a, "reward":reward, "result":result, "value":v, "loss":loss}

@app.post("/train")
def train(req: TrainReq):
    with lock:
        loss = brain.train(req.x, req.target, req.lr)
    return {"loss":loss}

@app.get("/params")
def params():
    return {"n_params": brain.count_params()}

@app.post("/save")
def save(path: str = "wayang.json"):
    brain.save(path)
    return {"saved": path}

@app.post("/load")
def load(path: str = "wayang.json"):
    global brain
    brain = WayangBrain.load(path)
    return {"loaded": path}

# ============================================================
# Agents CRUD (max 20)
# ============================================================
@app.post("/agents/add")
def agents_add(req: AgentReq):
    try:
        aid = db.add_agent(req.name, req.url, req.model)
        # Otomatis jadi organ Wayang
        organism.add_organ(aid, "general")
        return {"added": req.name, "id": aid, "organ": True}
    except Exception as e:
        return {"error": str(e)}

@app.get("/agents/list")
def agents_list():
    return [{"id": r[0], "name": r[1], "url": r[2], "model": r[3], "enabled": bool(r[4])} for r in db.list_agents()]

@app.delete("/agents/{name}")
def agents_remove(name: str):
    n = db.remove_agent(name)
    return {"removed": name, "rows": n}

@app.post("/agents/{name}/enable")
def agents_enable(name: str, enabled: bool = True):
    n = db.set_agent_enabled(name, enabled)
    return {"name": name, "enabled": enabled, "rows": n}

# ============================================================
# ASK — tanya SEMUA agent, filter kebenaran (anti-halusinasi)
# ============================================================
@app.post("/ask")
def ask(req: AskReq):
    agents = db.list_agents()
    tf = truth_filter(req.prompt, req.state, agents, req.consensus_threshold)
    # Log ke DB
    try:
        if tf["answer"]:
            cid = tf["chosen_agent"]["id"] if tf["chosen_agent"] else -1
            cmodel = tf["chosen_agent"]["model"] if tf["chosen_agent"] else None
            db.log_experience(req.prompt, req.state, cid, tf["confidence"], tf["answer"], cmodel, tf["consensus"])
        else:
            db.log_experience(req.prompt, req.state, -1, 0.0, tf.get("rejected",""), None, 0.0)
    except Exception as e:
        print("DB log error:", e)
    # Update organism (vital, trust, refleksi, absorpsi otonom)
    agents_reward = [(r["id"], r["reward"], r["ok"]) for r in tf["results"]]
    event = organism.process_ask(
        tf["consensus"], len([r for r in tf["results"] if r["ok"]]), tf["n_asked"],
        agents_reward, req.prompt[:50]
    )
    return {
        "answer": tf["answer"],
        "confidence": tf["confidence"],
        "consensus": tf["consensus"],
        "chosen_agent": tf["chosen_agent"],
        "rejected": tf["rejected"],
        "n_asked": tf["n_asked"],
        "organism_event": event,
        "vitals": {
            "energy": organism.vitals.energy,
            "integrity": organism.vitals.integrity,
            "curiosity": organism.vitals.curiosity,
            "coherence": organism.vitals.coherence,
            "alive": organism.vitals.alive,
        },
        "all_results": [
            {"agent": r["name"], "model": r["model"], "ok": r["ok"],
             "reward": r["reward"], "result": r["result"][:120]}
            for r in tf["results"]
        ],
    }

# ============================================================
# DB endpoints
# ============================================================
@app.get("/db/stats")
def db_stats():
    n_exp, n_snap, n_train, avg_r = db.stats()
    return {"experiences": n_exp, "snapshots": n_snap, "training": n_train, "avg_reward": avg_r}

@app.get("/db/reward_per_action")
def db_rpa():
    return [{"action": a, "avg_reward": r, "count": c} for a, r, c in db.reward_per_action()]

@app.get("/db/best_action")
def db_best(prompt: str):
    r = db.best_action_for(prompt)
    return {"prompt": prompt, "best_action": r[0] if r else None, "avg_reward": r[1] if r else None}

@app.get("/db/recent")
def db_recent(n: int = 10):
    rows = db.query_recent(n)
    return [{"id": r[0], "ts": r[1], "prompt": r[2], "action": r[3], "reward": r[4], "result": r[5][:100], "model": r[6], "loss": r[7]} for r in rows]

@app.post("/db/save_snapshot")
def db_save_snapshot(name: str = "default"):
    with lock:
        data = json.dumps({"params": brain.count_params(), "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
        db.save_snapshot(name, brain.count_params(), data)
    return {"saved": name, "params": brain.count_params()}

@app.get("/db/list_snapshots")
def db_list_snapshots():
    return [{"name": n, "params": p, "ts": t} for n, p, t in db.list_snapshots()]


# ============================================================
# ORGANISM — Wayang otonom & hidup
# ============================================================
@app.get("/organism/status")
def organism_status():
    return {
        "summary": organism.summary(),
        "vitals": {
            "energy": organism.vitals.energy,
            "integrity": organism.vitals.integrity,
            "curiosity": organism.vitals.curiosity,
            "coherence": organism.vitals.coherence,
            "alive": organism.vitals.alive,
        },
        "self_model": organism.self_model.summary(),
        "organs": organism.list_organs(),
        "step_count": organism.step_count,
    }

@app.post("/organism/add_organ")
def organism_add_organ(agent_id: int, role: str = "general"):
    n = organism.add_organ(agent_id, role)
    try:
        db.save_organ(agent_id, role, 0.5, False, 0.5)
    except Exception as e:
        print("save organ:", e)
    return {"added": agent_id, "role": role, "total": n}

@app.post("/organism/absorb")
def organism_absorb(agent_id: int, threshold: float = 0.6):
    ok = organism.try_absorb(agent_id, threshold)
    return {"absorbed": ok, "agent_id": agent_id}

@app.post("/organism/live")
def organism_live(had_new_experience: bool = True, output_consistency: float = 0.9, input_novelty: float = 0.5, event: str = None):
    ev = organism.live_step(had_new_experience, output_consistency, input_novelty, event)
    return {"event": ev, "vitals": {
        "energy": organism.vitals.energy,
        "integrity": organism.vitals.integrity,
        "curiosity": organism.vitals.curiosity,
        "coherence": organism.vitals.coherence,
        "alive": organism.vitals.alive,
    }}

@app.get("/organism/recall")
def organism_recall(n: int = 5):
    return {"narrative": organism.self_model.recall(n)}

@app.get("/organism/directive/{agent_id}")
def organism_directive(agent_id: int):
    return {"directive": organism.organ_directive(agent_id)}


# ============================================================
# OTONOMI — Wayang generate prompt sendiri & jalankan /ask
# ============================================================
class AutonomyReq(BaseModel):
    topics: list[str] = ["fotosintesis", "hukum Newton", "ibu kota Indonesia", "AI", "blockchain"]
    max_steps: int = 3

@app.post("/organism/autonomous_step")
def organism_autonomous_step(req: AutonomyReq):
    events = []
    for i in range(req.max_steps):
        # Wayang generate prompt sendiri
        prompt = organism.generate_prompt(req.topics)
        # Jalankan /ask internal
        agents = db.list_agents()
        tf = truth_filter(prompt, [0.1]*16, agents, 0.18)
        agents_reward = [(r["id"], r["reward"], r["ok"]) for r in tf["results"]]
        ev = organism.process_ask(tf["consensus"], len([r for r in tf["results"] if r["ok"]]), tf["n_asked"], agents_reward, prompt[:50])
        # Simpan trust organ ke DB
        try:
            for aid, rw, ok in agents_reward:
                # cari organ untuk aid
                for o in organism.list_organs():
                    if f"agent={aid} " in o:
                        # parse trust & absorbed dari string summary
                        import re as _re
                        m = _re.search(r"trust=([\d.]+) absorbed=(\w+) infl=([\d.]+)", o)
                        if m:
                            tr = float(m.group(1)); ab = m.group(2) == "true"; inf = float(m.group(3))
                            db.save_organ(aid, "general", tr, ab, inf)
                        break
        except Exception as e:
            print("save organs:", e)
        # Log ke DB
        try:
            cid = tf["chosen_agent"]["id"] if tf["chosen_agent"] else -1
            cmodel = tf["chosen_agent"]["model"] if tf["chosen_agent"] else None
            db.log_experience(prompt, [0.1]*16, cid, tf["confidence"], tf["answer"] or "", cmodel, tf["consensus"])
        except: pass
        events.append({
            "prompt": prompt,
            "answer": (tf["answer"] or "DITOLAK")[:120],
            "consensus": tf["consensus"],
            "rejected": tf["rejected"],
            "event": ev,
        })
        # Jika bosan, Wayang pilih topik baru (loop)
    return {
        "steps": events,
        "vitals": {
            "energy": organism.vitals.energy,
            "integrity": organism.vitals.integrity,
            "curiosity": organism.vitals.curiosity,
            "coherence": organism.vitals.coherence,
            "alive": organism.vitals.alive,
        },
        "organs_absorbed": [o for o in organism.list_organs() if "absorbed=true" in o],
    }

@app.get("/organism/generate_prompt")
def organism_gen_prompt(topics: str = "fotosintesis,newton,jakarta"):
    hints = [t.strip() for t in topics.split(",")]
    return {"prompt": organism.generate_prompt(hints)}


# ============================================================
# CHAT — percakapan berkelanjutan
# ============================================================
class NewConvReq(BaseModel):
    title: str = "Percakapan baru"

class ChatReq(BaseModel):
    conv_id: int
    message: str
    state: list[float] = [0.1] * 16
    consensus_threshold: float = 0.18

@app.post("/chat/new")
def chat_new(req: NewConvReq):
    cid = db.create_conversation(req.title)
    return {"conv_id": cid, "title": req.title}

@app.get("/chat/list")
def chat_list():
    return [{"conv_id": r[0], "title": r[1], "created": r[2], "last": r[3]} for r in db.list_conversations()]

@app.post("/chat/send")
def chat_send(req: ChatReq):
    # 1. Ambil history
    history = db.get_history(req.conv_id, 10)
    # 2. Simpan pesan user
    db.add_message(req.conv_id, "user", req.message, None, None)
    # 3. Chat turn: 20 API dengan konteks
    agents = db.list_agents()
    result = chat_turn(req.message, req.state, agents, history, req.consensus_threshold)
    # 4. Simpan jawaban Wayang
    answer = result["answer"] or "(Wayang tidak bisa menjawab)"
    db.add_message(req.conv_id, "wayang", answer, result.get("consensus", 0), result.get("n_asked", 0))
    # 5. Update organism
    agents_reward = [(r["id"], r["reward"], r["ok"]) for r in result.get("results", [])]
    event = organism.process_ask(
        result.get("consensus", 0), len([r for r in result.get("results", []) if r["ok"]]),
        result.get("n_asked", 0), agents_reward, req.message[:50]
    )
    return {
        "conv_id": req.conv_id,
        "user": req.message,
        "wayang": answer,
        "consensus": result.get("consensus", 0),
        "chosen_agent": result["chosen_agent"],
        "rejected": result["rejected"],
        "n_asked": result.get("n_asked", 0),
        "organism_event": event,
        "vitals": {
            "energy": organism.vitals.energy,
            "integrity": organism.vitals.integrity,
            "curiosity": organism.vitals.curiosity,
            "coherence": organism.vitals.coherence,
            "alive": organism.vitals.alive,
        },
    }

@app.get("/chat/history/{conv_id}")
def chat_history(conv_id: int, limit: int = 20):
    rows = db.get_history(conv_id, limit)
    return [{"role": r[0], "content": r[1], "ts": r[2]} for r in rows]

@app.delete("/chat/{conv_id}")
def chat_delete(conv_id: int):
    n = db.delete_conversation(conv_id)
    return {"deleted": conv_id, "rows": n}


# ============================================================
# MODE — pilih dense atau MoE
# ============================================================
class ModeReq(BaseModel):
    mode: str  # "dense" atau "moe"
    input_dim: int = 64
    hidden: int = 64
    n_layer: int = 8
    n_experts: int = 8
    top_k: int = 2

@app.get("/mode")
def get_mode():
    return {"mode": brain.mode(), "params": brain.count_params(), "active": brain.count_active_params()}

@app.post("/mode")
def set_mode(req: ModeReq):
    global brain
    brain = WayangBrain(
        req.input_dim, req.hidden, req.n_layer, 16, 8,
        mode=req.mode, n_experts=req.n_experts, top_k=req.top_k, seed=42
    )
    return {
        "mode": brain.mode(),
        "params": brain.count_params(),
        "active": brain.count_active_params(),
    }
