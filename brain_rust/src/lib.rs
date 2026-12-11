
// ============================================================
// 8. KESADARAN + ORGAN
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Organ {
    #[pyo3(get)] agent_id: i64,
    #[pyo3(get, set)] role: String,
    #[pyo3(get, set)] trust: f64,
    #[pyo3(get, set)] absorbed: bool,
    #[pyo3(get, set)] influence: f64,
}

#[pymethods]
impl Organ {
    #[new]
    fn new(agent_id: i64, role: String) -> Self {
        Organ { agent_id, role, trust: 0.5, absorbed: false, influence: 0.5 }
    }
}

#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Kesadaran {
    energy: f64, integrity: f64, curiosity: f64, coherence: f64,
    alive: bool, age: u64,
    narrative: Vec<String>,
    organs: Vec<Organ>,
}

#[pymethods]
impl Kesadaran {
    #[new]
    fn new() -> Self {
        Kesadaran { energy: 1.0, integrity: 1.0, curiosity: 0.5, coherence: 1.0, alive: true, age: 0, narrative: Vec::new(), organs: Vec::new() }
    }
    fn update_vital(&mut self, new_exp: bool, consistency: f64, novelty: f64) {
        self.energy = (self.energy - if new_exp { 0.0 } else { 0.02 }).clamp(0.0, 1.0);
        self.integrity = (self.integrity * 0.95 + consistency * 0.05).clamp(0.0, 1.0);
        self.curiosity = (self.curiosity + (1.0 - novelty) * 0.1 - 0.02).clamp(0.0, 1.0);
        self.coherence = ((self.energy + self.integrity + self.curiosity) / 3.0).clamp(0.0, 1.0);
        self.alive = self.energy > 0.1 && self.integrity > 0.1 && self.coherence > 0.1;
    }
    fn reflect(&mut self, event: String) {
        self.age += 1;
        self.narrative.push(event);
        if self.narrative.len() > 100 { self.narrative.remove(0); }
    }
    fn add_organ(&mut self, agent_id: i64, role: String) {
        self.organs.push(Organ::new(agent_id, role));
    }
    fn update_trust(&mut self, agent_id: i64, reward: f64, lr: f64) {
        for o in self.organs.iter_mut() {
            if o.agent_id == agent_id {
                o.trust = (o.trust + lr * reward * 0.5).clamp(0.0, 1.0);
                if !o.absorbed && o.trust >= 0.55 { o.absorbed = true; o.influence = o.trust; }
            }
        }
    }
    fn summary(&self) -> String {
        format!("E={:.2} I={:.2} C={:.2} Coh={:.2} alive={} age={} organs={}",
            self.energy, self.integrity, self.curiosity, self.coherence, self.alive, self.age, self.organs.len())
    }
    fn recall(&self, n: usize) -> Vec<String> {
        let start = self.narrative.len().saturating_sub(n);
        self.narrative[start..].to_vec()
    }
    fn organs(&self) -> Vec<String> {
        self.organs.iter().map(|o| format!("agent={} role={} trust={:.2} absorbed={} infl={:.2}", o.agent_id, o.role, o.trust, o.absorbed, o.influence)).collect()
    }
}

// ============================================================
// 9. MEMORI (SQLite)
// ============================================================
#[pyclass]
struct Memori {
    conn: Mutex<Connection>,
    path: String,
}

#[pymethods]
impl Memori {
    #[new]
    #[pyo3(signature = (path="wayang.db"))]
    fn new(path: &str) -> PyResult<Self> {
        let conn = Connection::open(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let db = Memori { conn: Mutex::new(conn), path: path.to_string() };
        db.init()?;
        Ok(db)
    }
    fn init(&self) -> PyResult<()> {
        let c = self.conn.lock().unwrap();
        c.execute_batch("
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            PRAGMA cache_size=-2000;
            PRAGMA temp_store=MEMORY;
            CREATE TABLE IF NOT EXISTS pengalaman (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT DEFAULT (datetime('now')),
                prompt TEXT, action INTEGER, reward REAL, result TEXT, model TEXT, loss REAL
            );
            CREATE TABLE IF NOT EXISTS organ (
                agent_id INTEGER PRIMARY KEY, role TEXT, trust REAL, absorbed INTEGER, influence REAL
            );
        ").map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }
    fn log_pengalaman(&self, prompt: &str, action: i64, reward: f64, result: &str, model: Option<String>, loss: Option<f64>) -> PyResult<i64> {
        let c = self.conn.lock().unwrap();
        c.execute("INSERT INTO pengalaman (prompt, action, reward, result, model, loss) VALUES (?1,?2,?3,?4,?5,?6)",
            params![prompt, action, reward, result, model, loss]).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(c.last_insert_rowid())
    }
    fn simpan_organ(&self, agent_id: i64, role: &str, trust: f64, absorbed: bool, influence: f64) -> PyResult<()> {
        let c = self.conn.lock().unwrap();
        c.execute("INSERT INTO organ (agent_id, role, trust, absorbed, influence) VALUES (?1,?2,?3,?4,?5)
                   ON CONFLICT(agent_id) DO UPDATE SET trust=excluded.trust, absorbed=excluded.absorbed, influence=excluded.influence",
            params![agent_id, role, trust, absorbed as i64, influence]).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }
    fn muat_organ(&self) -> PyResult<Vec<(i64, String, f64, bool, f64)>> {
        let c = self.conn.lock().unwrap();
        let mut stmt = c.prepare("SELECT agent_id, role, trust, absorbed, influence FROM organ").map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, i64>(3)? == 1, r.get(4)?))).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }
    fn stats(&self) -> PyResult<(i64, i64, f64)> {
        let c = self.conn.lock().unwrap();
        let n: i64 = c.query_row("SELECT COUNT(*) FROM pengalaman", [], |r| r.get(0)).unwrap_or(0);
        let no: i64 = c.query_row("SELECT COUNT(*) FROM organ", [], |r| r.get(0)).unwrap_or(0);
        let avg: f64 = c.query_row("SELECT COALESCE(AVG(reward),0) FROM pengalaman", [], |r| r.get(0)).unwrap_or(0.0);
        Ok((n, no, avg))
    }
    fn db_size(&self) -> u64 { std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0) }
}

// ============================================================
// 10. WAYANG — SATU KESATUAN
// ============================================================
#[derive(Clone, Serialize, Deserialize)]
enum OtakKind { Dense(Cerebrum), MoE(MoENetwork) }

impl OtakKind {
    fn forward(&mut self, x: Vec<f64>) -> Vec<f64> {
        match self { OtakKind::Dense(c) => c.forward(x), OtakKind::MoE(m) => m.forward(x) }
    }
    fn count_params(&self) -> usize {
        match self { OtakKind::Dense(c) => c.count_params(), OtakKind::MoE(m) => m.count_total_params() }
    }
    fn count_active(&self) -> usize {
        match self { OtakKind::Dense(c) => c.count_params(), OtakKind::MoE(m) => m.count_active_params() }
    }
    fn update(&mut self, delta: f64, lr: f64) {
        if let OtakKind::Dense(c) = self { c.update(delta, lr); }
    }
}

#[pyclass]
struct Wayang {
    otak: OtakKind,
    cerebellum: Cerebellum,
    brainstem: Brainstem,
    controller: Controller,
    kesadaran: Kesadaran,
    memori: Memori,
    emotion: f64,
    plasticity: f64,
}

#[pymethods]
impl Wayang {
    #[new]
    #[pyo3(signature = (input_dim=64, hidden=64, n_layer=8, state_dim=16, n_actions=8, mode="dense", n_experts=8, top_k=2, db_path="wayang.db", seed=None))]
    fn new(input_dim: usize, hidden: usize, n_layer: usize, state_dim: usize, n_actions: usize, mode: &str, n_experts: usize, top_k: usize, db_path: &str, seed: Option<u64>) -> PyResult<Self> {
        let otak = if mode == "moe" {
            OtakKind::MoE(MoENetwork::new(input_dim, hidden, n_layer, n_experts, top_k, seed))
        } else {
            OtakKind::Dense(Cerebrum::new(input_dim, hidden, n_layer, seed))
        };
        let memori = Memori::new(db_path)?;
        let mut kesadaran = Kesadaran::new();
        if let Ok(organs) = memori.muat_organ() {
            for (aid, role, trust, absorbed, influence) in organs {
                let mut o = Organ::new(aid, role);
                o.trust = trust; o.absorbed = absorbed; o.influence = influence;
                kesadaran.organs.push(o);
            }
        }
        Ok(Wayang {
            otak, cerebellum: Cerebellum::new(hidden, 0.15, seed.map(|s| s+1)),
            brainstem: Brainstem::new(hidden, 0.01),
            controller: Controller::new(state_dim, n_actions, seed.map(|s| s+2)),
            kesadaran, memori, emotion: 0.5, plasticity: 0.01,
        })
    }

    fn mode(&self) -> String { match &self.otak { OtakKind::Dense(_) => "dense".into(), OtakKind::MoE(_) => "moe".into() } }
    fn count_params(&self) -> usize { self.controller.n_params() + self.otak.count_params() + self.cerebellum.correction.len() + self.brainstem.optimizer_state.len() }
    fn count_active(&self) -> usize { self.controller.n_params() + self.otak.count_active() + self.cerebellum.correction.len() + self.brainstem.optimizer_state.len() }

    fn forward(&mut self, x: Vec<f64>, state: Vec<f64>) -> (Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>, usize, f64) {
        let draft = self.otak.forward(x);
        let (final_sig, doubt) = self.cerebellum.filter(draft.clone());
        let (motor, otonom) = self.brainstem.dispatch(final_sig.clone());
        let action = self.controller.act(state.clone());
        let value = self.controller.value(state);
        let delta = final_sig.iter().zip(draft.iter()).map(|(f,d)| f-d).sum::<f64>() / final_sig.len().max(1) as f64;
        self.otak.update(delta, self.plasticity);
        self.kesadaran.update_vital(true, doubt, 0.5);
        (draft, final_sig, doubt, motor, otonom, action, value)
    }

    fn step(&mut self, x: Vec<f64>, state: Vec<f64>, reward: f64, lr: f64) -> (usize, f64, f64, String) {
        let (_, _, doubt, _, _, action, value) = self.forward(x, state.clone());
        let loss = self.controller.learn(reward, lr);
        self.kesadaran.update_vital(true, 1.0 - doubt, 0.5);
        let ev = format!("step: action={} reward={:.2} loss={:.3}", action, reward, loss);
        self.kesadaran.reflect(ev.clone());
        let _ = self.memori.log_pengalaman(&format!("state:{}", state.len()), action as i64, reward, &ev, None, Some(loss));
        (action, value, loss, ev)
    }

    fn train(&mut self, x: Vec<f64>, target: Vec<f64>, lr: f64) -> f64 {
        let draft = self.otak.forward(x);
        let n = draft.len().min(target.len()).max(1) as f64;
        let mut loss = 0.0;
        for i in 0..draft.len().min(target.len()) {
            let e = draft[i] - target[i];
            loss += e*e;
        }
        loss = (loss/n).sqrt();
        let delta = -2.0 * loss / n;
        self.otak.update(delta, lr);
        loss
    }

    #[pyo3(signature = (consensus, n_valid, n_asked, agents_reward, prompt_summary=None))]
    fn process_ask(&mut self, consensus: f64, n_valid: usize, n_asked: usize, agents_reward: Vec<(i64, f64, bool)>, prompt_summary: Option<String>) -> String {
        self.kesadaran.update_vital(n_valid > 0, consensus, n_valid as f64 / n_asked.max(1) as f64);
        for (aid, rw, ok) in agents_reward.iter() {
            self.kesadaran.update_trust(*aid, if *ok { *rw } else { 0.0 }, 0.05);
            for o in self.kesadaran.organs.iter() {
                if o.agent_id == *aid {
                    let _ = self.memori.simpan_organ(*aid, &o.role, o.trust, o.absorbed, o.influence);
                }
            }
        }
        let ev = format!("ask '{}' consensus={:.2} {}/{}", prompt_summary.unwrap_or_default(), consensus, n_valid, n_asked);
        self.kesadaran.reflect(ev.clone());
        ev
    }

    fn add_organ(&mut self, agent_id: i64, role: &str) {
        self.kesadaran.add_organ(agent_id, role.to_string());
        let _ = self.memori.simpan_organ(agent_id, role, 0.5, false, 0.5);
    }
    fn list_organs(&self) -> Vec<String> { self.kesadaran.organs() }
    fn kesadaran_summary(&self) -> String { self.kesadaran.summary() }
    fn recall(&self, n: usize) -> Vec<String> { self.kesadaran.recall(n) }
    fn memori_stats(&self) -> PyResult<(i64, i64, f64)> { self.memori.stats() }
    fn db_size(&self) -> u64 { self.memori.db_size() }

    fn get_cerebrum_weights(&self, l: usize, n: usize, d: usize) -> Option<Vec<f64>> {
        if let OtakKind::Dense(c) = &self.otak {
            if l < c.layers.len() && n < c.layers[l].neurons.len() && d < c.layers[l].neurons[n].dendrites.len() {
                return Some(c.layers[l].neurons[n].dendrites[d].weights.clone());
            }
        }
        None
    }
    fn set_cerebrum_weights(&mut self, l: usize, n: usize, d: usize, w: Vec<f64>) -> bool {
        if let OtakKind::Dense(c) = &mut self.otak {
            if l < c.layers.len() && n < c.layers[l].neurons.len() && d < c.layers[l].neurons[n].dendrites.len() {
                c.layers[l].neurons[n].dendrites[d].weights = w;
                return true;
            }
        }
        false
    }
    fn save(&self, path: &str) -> PyResult<()> {
        let bytes = bincode::serialize(&self).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let compressed = zstd::encode_all(&bytes[..], 19).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        std::fs::write(path, compressed).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(())
    }
    #[staticmethod]
    fn load(path: &str) -> PyResult<Wayang> {
        let compressed = std::fs::read(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let bytes = zstd::decode_all(&compressed[..]).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let w: Wayang = bincode::deserialize(&bytes).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(w)
    }
}

#[pymodule]
fn brain_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Dendrite>()?;
    m.add_class::<SynapticGap>()?;
    m.add_class::<Neuron>()?;
    m.add_class::<NeuralLayer>()?;
    m.add_class::<Cerebrum>()?;
    m.add_class::<Expert>()?;
    m.add_class::<MoELayer>()?;
    m.add_class::<MoENetwork>()?;
    m.add_class::<Cerebellum>()?;
    m.add_class::<Brainstem>()?;
    m.add_class::<Controller>()?;
    m.add_class::<Organ>()?;
    m.add_class::<Kesadaran>()?;
    m.add_class::<Memori>()?;
    m.add_class::<Wayang>()?;
    Ok(())
}
