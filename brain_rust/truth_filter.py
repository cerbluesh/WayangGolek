"""
Truth Filter — WayangBrain memanggil SEMUA API terdaftar (hingga 20),
lalu memfilter output untuk memilih yang paling benar (anti-halusinasi).
Consensus dihitung dari overlap kata kunci (Jaccard), bukan string persis.
"""
import requests, re, numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

STOPWORDS = set("""yang dan di ke dari untuk dengan adalah ini itu akan pada juga
sebagai oleh dalam atau tidak ada bisa sudah telah saat ini
the a an of to in is are was were be been being for on at by with""".split())

def tokenize(text: str) -> set:
    """Ambil kata kunci (lowercase, tanpa stopword, min 3 huruf)."""
    text = text.lower()
    # hapus markdown & tanda baca
    text = re.sub(r"[*_`#>\[\](){}]", " ", text)
    words = re.findall(r"[a-zA-Z\u0600-\u06FF]{3,}", text)
    return set(w for w in words if w not in STOPWORDS)

def jaccard(a: set, b: set) -> float:
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return len(a & b) / len(a | b)

def is_latin(text: str) -> bool:
    """True jika >50% huruf adalah Latin (ASCII)."""
    letters = [c for c in text if c.isalpha()]
    if not letters: return True
    latin = sum(1 for c in letters if c.isascii())
    return latin / len(letters) > 0.5

def similarity(a: str, b: str) -> float:
    """Kesamaan berbasis kata kunci (Jaccard)."""
    return jaccard(tokenize(a), tokenize(b))

def ask_agent(agent, prompt, state, timeout=60):
    try:
        r = requests.post(agent["url"], json={"state": state, "prompt": prompt}, timeout=timeout)
        d = r.json()
        return {"id": agent["id"], "name": agent["name"], "model": agent.get("model"),
                "ok": True, "result": d.get("result", ""), "reward": d.get("reward", 0.0)}
    except Exception as e:
        return {"id": agent["id"], "name": agent["name"], "model": agent.get("model"),
                "ok": False, "result": f"error: {e}", "reward": -1.0}

def truth_filter(prompt, state, agents, consensus_threshold=0.18):
    enabled = [a for a in agents if a[4] == 1]
    if not enabled:
        return {"answer": None, "confidence": 0.0, "consensus": 0.0, "chosen_agent": None,
                "results": [], "rejected": "no enabled agents", "n_asked": 0}
    results = []
    with ThreadPoolExecutor(max_workers=min(len(enabled), 20)) as ex:
        futs = {ex.submit(ask_agent, {"id": a[0], "name": a[1], "url": a[2], "model": a[3]}, prompt, state): a for a in enabled}
        for f in as_completed(futs):
            results.append(f.result())
    prompt_tokens = tokenize(prompt)
    def is_echo(text):
        # jika jawaban mengandung >= 3 kata kunci prompt, anggap echo (bukan jawaban)
        overlap = len(tokenize(text) & prompt_tokens)
        return overlap >= 3 and len(text) < 50
    valid = [r for r in results if r["ok"] and len(r["result"].strip()) >= 5 and not is_echo(r["result"]) and is_latin(r["result"])]
    if not valid:
        return {"answer": None, "confidence": 0.0, "consensus": 0.0, "chosen_agent": None,
                "results": results, "rejected": "all failed", "n_asked": len(enabled)}
    # Token per jawaban
    tokens = [tokenize(r["result"]) for r in valid]
    # Consensus: rata-rata Jaccard antar pasangan
    sims = []
    for i in range(len(valid)):
        for j in range(i+1, len(valid)):
            sims.append(jaccard(tokens[i], tokens[j]))
    consensus = float(np.mean(sims)) if sims else 0.0
    # Medoid: jawaban dengan rata-rata similarity tertinggi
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
        rejected = f"consensus rendah ({consensus:.2f} < {consensus_threshold}) — kemungkinan halusinasi"
    return {"answer": best["result"], "confidence": float(confidence), "consensus": consensus,
            "chosen_agent": {"id": best["id"], "name": best["name"], "model": best["model"]},
            "results": results, "rejected": rejected, "n_asked": len(enabled)}
