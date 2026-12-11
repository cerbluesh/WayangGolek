"""
Chat Engine — Wayang sebagai chat, bukan prompt sekali jalan.
- Setiap pesan user → 20 API → filter → jawaban
- Konteks: riwayat percakapan disisipkan ke prompt
- Kepribadian: Wayang punya "system prompt" sendiri
- Memori: conversation disimpan di DB
"""
import requests, numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
import re

STOPWORDS = set("""yang dan di ke dari untuk dengan adalah ini itu akan pada juga
sebagai oleh dalam atau tidak ada bisa sudah telah saat ini
the a an of to in is are was were be been being for on at by with""".split())

def tokenize(text: str) -> set:
    text = text.lower()
    text = re.sub(r"[*_`#>\[\](){}]", " ", text)
    words = re.findall(r"[a-zA-Z\u0600-\u06FF]{3,}", text)
    return set(w for w in words if w not in STOPWORDS)

def jaccard(a: set, b: set) -> float:
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)

def is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters: return True
    return sum(1 for c in letters if c.isascii()) / len(letters) > 0.5

# ============================================================
# KEPRIBADIAN WAYANG (system prompt)
# ============================================================
WAYANG_PERSONA = """Kamu adalah Wayang, organisme digital yang hidup.
Kepribadianmu: jujur, tidak mengarang, mengakui jika tidak tahu.
Kamu punya pengalaman dan belajar dari percakapan.
Jawab dengan ringkas, jelas, dan dalam Bahasa Indonesia.
Jika tidak yakin, katakan "Aku tidak yakin" daripada mengarang.
"""

def ask_agent_with_context(agent, prompt, state, history_text, timeout=60):
    """Kirim prompt + konteks ke agent."""
    full_prompt = prompt
    if history_text:
        full_prompt = f"{WAYANG_PERSONA}\n\nRiwayat percakapan:\n{history_text}\n\nUser: {prompt}\nWayang:"
    else:
        full_prompt = f"{WAYANG_PERSONA}\n\nUser: {prompt}\nWayang:"
    try:
        r = requests.post(agent["url"], json={"state": state, "prompt": full_prompt}, timeout=timeout)
        d = r.json()
        return {"id": agent["id"], "name": agent["name"], "model": agent.get("model"),
                "ok": True, "result": d.get("result", ""), "reward": d.get("reward", 0.0)}
    except Exception as e:
        return {"id": agent["id"], "name": agent["name"], "model": agent.get("model"),
                "ok": False, "result": f"error: {e}", "reward": -1.0}

def chat_turn(user_message, state, agents, history, consensus_threshold=0.18):
    """
    Satu giliran chat: kirim ke SEMUA agent (dengan konteks), filter, pilih.
    history: list of (role, content) — untuk konteks
    """
    enabled = [a for a in agents if a[4] == 1]
    if not enabled:
        return {"answer": None, "consensus": 0.0, "chosen_agent": None,
                "results": [], "rejected": "no agents", "n_asked": 0}

    # Format history jadi teks
    history_text = ""
    for item in history[-6:]:  # 6 pesan terakhir
        role, content = item[0], item[1]
        history_text += f"{role}: {content[:200]}\n"

    results = []
    with ThreadPoolExecutor(max_workers=min(len(enabled), 20)) as ex:
        futs = {ex.submit(ask_agent_with_context,
                          {"id": a[0], "name": a[1], "url": a[2], "model": a[3]},
                          user_message, state, history_text): a for a in enabled}
        for f in as_completed(futs):
            results.append(f.result())

    # Filter valid
    valid = [r for r in results if r["ok"] and len(r["result"].strip()) >= 5 and is_latin(r["result"])]
    if not valid:
        return {"answer": None, "consensus": 0.0, "chosen_agent": None,
                "results": results, "rejected": "all failed", "n_asked": len(enabled)}

    tokens = [tokenize(r["result"]) for r in valid]
    sims = []
    for i in range(len(valid)):
        for j in range(i+1, len(valid)):
            sims.append(jaccard(tokens[i], tokens[j]))
    consensus = float(np.mean(sims)) if sims else 0.0

    # Medoid
    if len(valid) == 1:
        best = valid[0]; confidence = 1.0
    else:
        scores = []
        for i in range(len(valid)):
            s = np.mean([jaccard(tokens[i], tokens[j]) for j in range(len(valid)) if i != j])
            scores.append((s, i))
        scores.sort(reverse=True)
        confidence, best_idx = scores[0]
        best = valid[best_idx]

    rejected = None
    if consensus < consensus_threshold:
        rejected = f"consensus rendah ({consensus:.2f}) — kemungkinan halusinasi"

    return {"answer": best["result"], "confidence": float(confidence), "consensus": consensus,
            "chosen_agent": {"id": best["id"], "name": best["name"], "model": best["model"]},
            "results": results, "rejected": rejected, "n_asked": len(enabled)}
