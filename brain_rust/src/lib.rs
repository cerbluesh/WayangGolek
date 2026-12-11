use pyo3::prelude::*;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::distributions::Standard;
use serde::{Serialize, Deserialize};

// ============================================================
// 1. DENDRIT
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Dendrite {
    weights: Vec<f64>,
    threshold: f64,
    #[serde(skip)]
    last_signal: f64,
}

impl Dendrite {
    fn make(n: usize, seed: Option<u64>) -> Vec<f64> {
        match seed {
            Some(s) => { let mut r = StdRng::seed_from_u64(s); (0..n).map(|_| r.sample::<f64,_>(Standard)*0.1).collect() }
            None => { let mut r = rand::thread_rng(); (0..n).map(|_| r.sample::<f64,_>(Standard)*0.1).collect() }
        }
    }
}
#[pymethods]
impl Dendrite {
    #[new]
    #[pyo3(signature = (n_inputs, threshold, seed=None))]
    fn new(n_inputs: usize, threshold: f64, seed: Option<u64>) -> Self {
        Dendrite { weights: Self::make(n_inputs, seed), threshold, last_signal: 0.0 }
    }
    fn receive(&mut self, x: Vec<f64>) -> (f64, bool) {
        let n: f64 = x.iter().map(|v| v*v).sum::<f64>().sqrt().max(1e-8);
        let s: f64 = self.weights.iter().zip(x.iter()).map(|(w,v)| w*(v/n)).sum();
        self.last_signal = s;
        if s > self.threshold { (s, true) } else { (0.0, false) }
    }
    fn update(&mut self, delta: f64, lr: f64) {
        for w in self.weights.iter_mut() { *w = (*w + lr*delta*(*w)).tanh(); }
    }
    fn get_weights(&self) -> Vec<f64> { self.weights.clone() }
}

// ============================================================
// 2. GAP
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct SynapticGap { gap_weights: Vec<f64>, attenuation: f64, noise: f64 }
impl SynapticGap {
    fn make(n: usize, seed: Option<u64>) -> Vec<f64> {
        match seed {
            Some(s) => { let mut r = StdRng::seed_from_u64(s); (0..n).map(|_| r.sample::<f64,_>(Standard)*0.05).collect() }
            None => { let mut r = rand::thread_rng(); (0..n).map(|_| r.sample::<f64,_>(Standard)*0.05).collect() }
        }
    }
}
#[pymethods]
impl SynapticGap {
    #[new]
    #[pyo3(signature = (size, attenuation, noise, seed=None))]
    fn new(size: usize, attenuation: f64, noise: f64, seed: Option<u64>) -> Self {
        SynapticGap { gap_weights: Self::make(size, seed), attenuation, noise }
    }
    fn cross(&self, signal: Vec<f64>) -> Vec<f64> {
        let mut rng = rand::thread_rng();
        let mean = signal.iter().sum::<f64>() / signal.len().max(1) as f64;
        signal.iter().enumerate().map(|(i,s)| s*self.attenuation + self.gap_weights[i]*mean + rng.sample::<f64,_>(Standard)*self.noise).collect()
    }
    fn set_noise(&mut self, n: f64) { self.noise = n; }
    fn get_weights(&self) -> Vec<f64> { self.gap_weights.clone() }
}

// ============================================================
// 3. NEURON
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Neuron {
    dendrites: Vec<Dendrite>,
    #[serde(skip)]
    activation: f64,
    #[serde(skip)]
    fired: bool,
    gain: f64,
    #[serde(skip)]
    last_input: Vec<f64>,
}
#[pymethods]
impl Neuron {
    #[new]
    #[pyo3(signature = (n_inputs, n_dendrites, threshold, seed=None))]
    fn new(n_inputs: usize, n_dendrites: usize, threshold: f64, seed: Option<u64>) -> Self {
        let dendrites = (0..n_dendrites).map(|i| Dendrite::new(n_inputs, threshold, seed.map(|s| s+i as u64))).collect();
        Neuron { dendrites, activation: 0.0, fired: false, gain: 1.0, last_input: Vec::new() }
    }
    fn forward(&mut self, x: Vec<f64>) -> f64 {
        let mut total = 0.0; let mut count = 0;
        for d in self.dendrites.iter_mut() {
            let (s, f) = d.receive(x.clone());
            if f { total += s; count += 1; }
        }
        self.fired = count >= 1;
        self.activation = if self.fired { (total*self.gain).tanh() } else { 0.0 };
        self.activation
    }
    fn update(&mut self, delta: f64, lr: f64) {
        for d in self.dendrites.iter_mut() { d.update(delta, lr); }
    }
}

// ============================================================
// 4. LAYER
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct NeuralLayer { neurons: Vec<Neuron>, gap_out: SynapticGap }
#[pymethods]
impl NeuralLayer {
    #[new]
    #[pyo3(signature = (n_neurons, n_inputs, n_dendrites, threshold, seed=None))]
    fn new(n_neurons: usize, n_inputs: usize, n_dendrites: usize, threshold: f64, seed: Option<u64>) -> Self {
        let neurons = (0..n_neurons).map(|i| Neuron::new(n_inputs, n_dendrites, threshold, seed.map(|s| s+i as u64*1000))).collect();
        NeuralLayer { neurons, gap_out: SynapticGap::new(n_neurons, 0.85, 0.02, seed.map(|s| s+7)) }
    }
    fn forward(&mut self, x: Vec<f64>) -> Vec<f64> {
        let out: Vec<f64> = self.neurons.iter_mut().map(|n| n.forward(x.clone())).collect();
        self.gap_out.cross(out)
    }
    fn update(&mut self, delta: f64, lr: f64) {
        for n in self.neurons.iter_mut() { n.update(delta, lr); }
    }
}

// ============================================================
// 5. CEREBRUM
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Cerebrum { layers: Vec<NeuralLayer> }
#[pymethods]
impl Cerebrum {
    #[new]
    #[pyo3(signature = (input_dim, hidden, n_layers, seed=None))]
    fn new(input_dim: usize, hidden: usize, n_layers: usize, seed: Option<u64>) -> Self {
        let mut layers = Vec::new(); let mut dim = input_dim;
        for li in 0..n_layers {
            layers.push(NeuralLayer::new(hidden, dim, 4, 0.05, seed.map(|s| s+li as u64*100000)));
            dim = hidden;
        }
        Cerebrum { layers }
    }
    fn forward(&mut self, x: Vec<f64>) -> Vec<f64> {
        let mut h = x;
        for l in self.layers.iter_mut() { h = l.forward(h); }
        h
    }
    fn update(&mut self, delta: f64, lr: f64) {
        for l in self.layers.iter_mut() { l.update(delta, lr); }
    }
    fn set_noise(&mut self, n: f64) { for l in self.layers.iter_mut() { l.gap_out.set_noise(n); } }
}

// ============================================================
// 6. CEREBELLUM
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Cerebellum { correction: Vec<f64>, doubt_threshold: f64 }
#[pymethods]
impl Cerebellum {
    #[new]
    #[pyo3(signature = (dim, doubt_threshold, seed=None))]
    fn new(dim: usize, doubt_threshold: f64, seed: Option<u64>) -> Self {
        let correction = match seed {
            Some(s) => { let mut r = StdRng::seed_from_u64(s); (0..dim).map(|_| r.sample::<f64,_>(Standard)*0.1).collect() }
            None => { let mut r = rand::thread_rng(); (0..dim).map(|_| r.sample::<f64,_>(Standard)*0.1).collect() }
        };
        Cerebellum { correction, doubt_threshold }
    }
    fn filter(&mut self, draft: Vec<f64>) -> (Vec<f64>, f64) {
        let mean = draft.iter().sum::<f64>() / draft.len().max(1) as f64;
        let var = draft.iter().map(|v| (v-mean).powi(2)).sum::<f64>() / draft.len().max(1) as f64;
        let doubt = var.sqrt();
        let mut out = Vec::with_capacity(draft.len());
        for (i,d) in draft.iter().enumerate() {
            let err = d*0.1;
            let mut c = d - self.correction[i]*err.signum();
            if doubt > self.doubt_threshold { c = c*0.7 + mean*0.3; }
            out.push(c);
            self.correction[i] += 0.01*err;
        }
        (out, doubt)
    }
}

// ============================================================
// 7. BRAINSTEM
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Brainstem { optimizer_state: Vec<f64>, lr: f64 }
#[pymethods]
impl Brainstem {
    #[new]
    fn new(dim: usize, lr: f64) -> Self { Brainstem { optimizer_state: vec![0.0; dim], lr } }
    fn dispatch(&mut self, final_signal: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
        let mut motor = Vec::with_capacity(final_signal.len());
        let mut otonom = Vec::with_capacity(final_signal.len());
        for (i,s) in final_signal.iter().enumerate() {
            let grad = -s;
            self.optimizer_state[i] = 0.9*self.optimizer_state[i] + self.lr*grad;
            motor.push(s.tanh());
            otonom.push(1.0/(1.0+(-s).exp()));
        }
        (motor, otonom)
    }
}

// ============================================================
// 8. CONTROLLER (action + value head)
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Controller {
    w_action: Vec<f64>, b_action: Vec<f64>,
    w_value: Vec<f64>, b_value: f64,
    state_dim: usize, n_actions: usize,
    #[serde(skip)] last_state: Vec<f64>, #[serde(skip)] last_action: usize,
}
#[pymethods]
impl Controller {
    #[new]
    #[pyo3(signature = (state_dim, n_actions, seed=None))]
    fn new(state_dim: usize, n_actions: usize, seed: Option<u64>) -> Self {
        let mut rng: Box<dyn rand::RngCore> = match seed {
            Some(s) => Box::new(StdRng::seed_from_u64(s)),
            None => Box::new(rand::thread_rng()),
        };
        let w_action = (0..n_actions*state_dim).map(|_| rng.sample::<f64,_>(Standard)*0.1).collect();
        let b_action = vec![0.0; n_actions];
        let w_value = (0..state_dim).map(|_| rng.sample::<f64,_>(Standard)*0.1).collect();
        Controller { w_action, b_action, w_value, b_value: 0.0, state_dim, n_actions, last_state: vec![0.0; state_dim], last_action: 0 }
    }
    fn act(&mut self, state: Vec<f64>) -> usize {
        self.last_state = state.clone();
        let mut best = 0; let mut best_l = f64::NEG_INFINITY;
        for a in 0..self.n_actions {
            let mut s = self.b_action[a];
            for j in 0..self.state_dim.min(state.len()) { s += self.w_action[a*self.state_dim + j] * state[j]; }
            if s > best_l { best_l = s; best = a; }
        }
        self.last_action = best; best
    }
    fn value(&self, state: Vec<f64>) -> f64 {
        let mut s = self.b_value;
        for j in 0..self.state_dim.min(state.len()) { s += self.w_value[j]*state[j]; }
        s
    }
    fn learn(&mut self, reward: f64, lr: f64) -> f64 {
        let state = self.last_state.clone(); let a = self.last_action;
        let mut logits = vec![0.0; self.n_actions];
        for k in 0..self.n_actions {
            let mut s = self.b_action[k];
            for j in 0..self.state_dim.min(state.len()) { s += self.w_action[k*self.state_dim + j]*state[j]; }
            logits[k] = s;
        }
        let max_l = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|l| (l-max_l).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|e| e/sum).collect();
        for k in 0..self.n_actions {
            let g = if k == a { 1.0 - probs[k] } else { -probs[k] };
            let step = lr*reward*g;
            self.b_action[k] += step;
            for j in 0..self.state_dim.min(state.len()) { self.w_action[k*self.state_dim + j] += step*state[j]; }
        }
        let v = self.value(state.clone());
        let err = reward - v;
        for j in 0..self.state_dim.min(state.len()) { self.w_value[j] += lr*err*state[j]; }
        self.b_value += lr*err;
        (v-reward).abs()
    }
    fn n_params(&self) -> usize { self.w_action.len() + self.b_action.len() + self.w_value.len() + 1 }
}

// ============================================================
// 9. WAYANG BRAIN — SATU KESATUAN
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
enum CerebrumKind {
    Dense(Cerebrum),
    MoE(MoENetwork),
}

impl CerebrumKind {
    fn update(&mut self, delta: f64, lr: f64) {
        if let CerebrumKind::Dense(c) = self {
            c.update(delta, lr);
        }
        // MoE: update via learn_step terpisah (tidak di sini)
    }

    fn forward(&mut self, x: Vec<f64>) -> Vec<f64> {
        match self {
            CerebrumKind::Dense(c) => c.forward(x),
            CerebrumKind::MoE(m) => m.forward(x),
        }
    }



    fn count_params(&self) -> usize {
        match self {
            CerebrumKind::Dense(c) => {
                let mut total = 0;
                for layer in c.layers.iter() {
                    for n in layer.neurons.iter() {
                        for d in n.dendrites.iter() { total += d.weights.len(); }
                    }
                    total += layer.gap_out.gap_weights.len();
                }
                total
            }
            CerebrumKind::MoE(m) => m.count_total_params(),
        }
    }
    fn count_active_params(&self) -> usize {
        match self {
            CerebrumKind::Dense(c) => {
                let mut total = 0;
                for layer in c.layers.iter() {
                    for n in layer.neurons.iter() {
                        for d in n.dendrites.iter() { total += d.weights.len(); }
                    }
                    total += layer.gap_out.gap_weights.len();
                }
                total
            }
            CerebrumKind::MoE(m) => m.count_active_params(),
        }
    }
    fn plastic_update(&mut self, delta: f64, lr: f64) {
        if let CerebrumKind::Dense(c) = self {
            c.update(delta, lr);
        }
        // MoE: tidak update via plastic (pakai learn_step terpisah)
    }
    fn set_noise(&mut self, n: f64) {
        if let CerebrumKind::Dense(c) = self {
            c.set_noise(n);
        }
    }
}

#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct WayangBrain {
    cerebrum: CerebrumKind,
    cerebellum: Cerebellum,
    brainstem: Brainstem,
    controller: Controller,
    emotion: f64,
    plasticity: f64,
}

#[pymethods]
impl WayangBrain {
    #[new]
    #[pyo3(signature = (input_dim, hidden, n_layer, state_dim, n_actions, mode="dense", n_experts=8, top_k=2, seed=None))]
    fn new(input_dim: usize, hidden: usize, n_layer: usize, state_dim: usize, n_actions: usize, mode: &str, n_experts: usize, top_k: usize, seed: Option<u64>) -> Self {
        let cerebrum = if mode == "moe" {
            CerebrumKind::MoE(MoENetwork::new(input_dim, hidden, n_layer, n_experts, top_k, seed))
        } else {
            CerebrumKind::Dense(Cerebrum::new(input_dim, hidden, n_layer, seed))
        };
        WayangBrain {
            cerebrum,
            cerebellum: Cerebellum::new(hidden, 0.15, seed.map(|s| s+1)),
            brainstem: Brainstem::new(hidden, 0.01),
            controller: Controller::new(state_dim, n_actions, seed.map(|s| s+2)),
            emotion: 0.5,
            plasticity: 0.01,
        }
    }

    fn set_emotion(&mut self, v: f64) { self.emotion = v.clamp(0.0, 1.0); }
    fn set_noise(&mut self, n: f64) { self.cerebrum.set_noise(n); }

    /// FORWARD TERINTEGRASI: berpikir → saring → dispatch → pilih aksi
    /// Return: (draft, final, doubt, motor, otonom, action, value)
    fn forward(&mut self, x: Vec<f64>, state: Vec<f64>) -> (Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>, usize, f64) {
        // 1) otak besar
        let draft = self.cerebrum.forward(x);
        // 2) otak kecil
        let (final_sig, doubt) = self.cerebellum.filter(draft.clone());
        // 3) batang otak
        let (motor, otonom) = self.brainstem.dispatch(final_sig.clone());
        // 4) controller pilih aksi
        let action = self.controller.act(state.clone());
        let value = self.controller.value(state);
        // 5) neuroplastisitas (Cerebrum)
        let delta = final_sig.iter().zip(draft.iter()).map(|(f,d)| f-d).sum::<f64>() / final_sig.len().max(1) as f64;
        self.cerebrum.plastic_update(delta, self.plasticity);
        (draft, final_sig, doubt, motor, otonom, action, value)
    }

    /// STEP TERINTEGRASI: forward + dispatch ke agent + belajar dari reward
    /// reward_fn tidak bisa dari Rust; kita terima reward sebagai argumen.
    fn step(&mut self, x: Vec<f64>, state: Vec<f64>, reward: f64, lr: f64) -> (usize, f64, f64) {
        let (_, _, doubt, _, _, action, value) = self.forward(x, state.clone());
        let loss = self.controller.learn(reward, lr);
        (action, value, loss + doubt*0.1)
    }

    /// Training supervised di Cerebrum (loss turun) — terintegrasi
    fn train(&mut self, x: Vec<f64>, target: Vec<f64>, lr: f64) -> f64 {
        let draft = self.cerebrum.forward(x);
        let n = draft.len().min(target.len()).max(1) as f64;
        let mut loss = 0.0;
        let mut d_out = vec![0.0; draft.len()];
        for i in 0..draft.len().min(target.len()) {
            let e = draft[i] - target[i];
            loss += e*e;
            d_out[i] = -2.0*e/n;
        }
        loss = (loss/n).sqrt();
        let d_mean = d_out.iter().sum::<f64>() / d_out.len().max(1) as f64;
        self.cerebrum.plastic_update(d_mean, lr);
        loss
    }

    fn count_params(&self) -> usize {
        let mut total = self.controller.n_params();
        total += self.cerebrum.count_params();
        total += self.cerebellum.correction.len();
        total += self.brainstem.optimizer_state.len();
        total
    }

    fn count_active_params(&self) -> usize {
        let mut total = self.controller.n_params();
        total += self.cerebrum.count_active_params();
        total += self.cerebellum.correction.len();
        total += self.brainstem.optimizer_state.len();
        total
    }

    fn mode(&self) -> String {
        match &self.cerebrum {
            CerebrumKind::Dense(_) => "dense".to_string(),
            CerebrumKind::MoE(_) => "moe".to_string(),
        }
    }

    fn save(&self, path: &str) -> PyResult<()> {
        // bincode + zstd (5-10x lebih kecil dari JSON)
        let bytes = bincode::serialize(&self).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let compressed = zstd::encode_all(&bytes[..], 19).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        std::fs::write(path, compressed).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(())
    }
    #[staticmethod]
    fn load(path: &str) -> PyResult<WayangBrain> {
        let compressed = std::fs::read(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let bytes = zstd::decode_all(&compressed[..]).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let b: WayangBrain = bincode::deserialize(&bytes).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(b)
    }
    /// Simpan bobot sebagai int8 + scale (8x lebih kecil dari f64)
    fn save_quantized(&self, path: &str) -> PyResult<()> {
        use std::io::Write;
        let mut buf: Vec<u8> = Vec::new();
        fn quant(w: &[f64]) -> (Vec<i8>, f32) {
            let max = w.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-8);
            let scale = (max / 127.0) as f32;
            let q: Vec<i8> = w.iter().map(|v| ((v / scale as f64).round().clamp(-127.0, 127.0)) as i8).collect();
            (q, scale)
        }
        // Cerebrum (Dense/MoE)
        if let CerebrumKind::Dense(c) = &self.cerebrum {
            buf.write_all(&(c.layers.len() as u32).to_le_bytes()).ok();
            for layer in c.layers.iter() {
                buf.write_all(&(layer.neurons.len() as u32).to_le_bytes()).ok();
                for n in layer.neurons.iter() {
                    buf.write_all(&(n.dendrites.len() as u32).to_le_bytes()).ok();
                    for d in n.dendrites.iter() {
                        let (q, scale) = quant(&d.weights);
                        buf.write_all(&(q.len() as u32).to_le_bytes()).ok();
                        buf.write_all(&scale.to_le_bytes()).ok();
                        for v in q.iter() { buf.push(*v as u8); }
                    }
                }
            }
        }
        // Cerebellum, Brainstem, Controller
        for v in self.cerebellum.correction.iter() { buf.write_all(&(*v as f64).to_le_bytes()).ok(); }
        for v in self.brainstem.optimizer_state.iter() { buf.write_all(&(*v as f64).to_le_bytes()).ok(); }
        for v in self.controller.w_action.iter() { buf.write_all(&(*v as f64).to_le_bytes()).ok(); }
        for v in self.controller.b_action.iter() { buf.write_all(&(*v as f64).to_le_bytes()).ok(); }
        for v in self.controller.w_value.iter() { buf.write_all(&(*v as f64).to_le_bytes()).ok(); }
        buf.write_all(&(self.controller.b_value as f64).to_le_bytes()).ok();
        let compressed = zstd::encode_all(&buf[..], 19).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        std::fs::write(path, compressed).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(())
    }

}


// ============================================================
// MoE: Expert + MoELayer + MoENetwork (48B aktif)
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Expert {
    w1: Vec<f64>, w2: Vec<f64>,
    in_dim: usize, hidden: usize,
}

#[pymethods]
impl Expert {
    #[new]
    #[pyo3(signature = (in_dim, hidden, seed=None))]
    fn new(in_dim: usize, hidden: usize, seed: Option<u64>) -> Self {
        let mut rng: Box<dyn rand::RngCore> = match seed {
            Some(s) => Box::new(StdRng::seed_from_u64(s)),
            None => Box::new(rand::thread_rng()),
        };
        let h4 = hidden * 4;
        let w1: Vec<f64> = (0..h4*in_dim).map(|_| rng.sample::<f64,_>(Standard) * 0.02).collect();
        let w2: Vec<f64> = (0..hidden*h4).map(|_| rng.sample::<f64,_>(Standard) * 0.02).collect();
        Expert { w1, w2, in_dim, hidden }
    }
    fn forward(&self, x: Vec<f64>) -> Vec<f64> {
        let h4 = self.hidden * 4;
        let mut h = vec![0.0; h4];
        for i in 0..h4 {
            let mut s = 0.0;
            for j in 0..self.in_dim { s += self.w1[i*self.in_dim + j] * x[j]; }
            h[i] = s.max(0.0);
        }
        let mut y = vec![0.0; self.hidden];
        for i in 0..self.hidden {
            let mut s = 0.0;
            for j in 0..h4 { s += self.w2[i*h4 + j] * h[j]; }
            y[i] = s.tanh();   // normalisasi
        }
        y
    }
    fn n_params(&self) -> usize { self.w1.len() + self.w2.len() }
}

#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct MoELayer {
    experts: Vec<Expert>,
    router: Vec<f64>,
    in_dim: usize, hidden: usize,
    n_experts: usize, top_k: usize,
}

#[pymethods]
impl MoELayer {
    #[new]
    #[pyo3(signature = (in_dim, hidden, n_experts, top_k, seed=None))]
    fn new(in_dim: usize, hidden: usize, n_experts: usize, top_k: usize, seed: Option<u64>) -> Self {
        let experts = (0..n_experts)
            .map(|i| Expert::new(in_dim, hidden, seed.map(|s| s + i as u64 * 10000)))
            .collect();
        let mut rng: Box<dyn rand::RngCore> = match seed {
            Some(s) => Box::new(StdRng::seed_from_u64(s + 1)),
            None => Box::new(rand::thread_rng()),
        };
        let router: Vec<f64> = (0..n_experts*in_dim).map(|_| rng.sample::<f64,_>(Standard) * 0.02).collect();
        MoELayer { experts, router, in_dim, hidden, n_experts, top_k }
    }
    fn forward(&self, x: Vec<f64>) -> Vec<f64> {
        let mut logits = vec![0.0; self.n_experts];
        for e in 0..self.n_experts {
            let mut s = 0.0;
            for j in 0..self.in_dim { s += self.router[e*self.in_dim + j] * x[j]; }
            logits[e] = s;
        }
        let mut idx: Vec<usize> = (0..self.n_experts).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        let top: Vec<usize> = idx[..self.top_k].to_vec();
        let max_l = top.iter().map(|&i| logits[i]).fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = top.iter().map(|&i| (logits[i]-max_l).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let gates: Vec<f64> = exps.iter().map(|e| e/sum).collect();
        let mut out = vec![0.0; self.hidden];
        for (k, &e) in top.iter().enumerate() {
            let y = self.experts[e].forward(x.clone());
            for d in 0..self.hidden { out[d] += gates[k] * y[d]; }
        }
        out
    }
    fn n_params(&self) -> usize {
        self.experts.iter().map(|e| e.n_params()).sum::<usize>() + self.router.len()
    }
    fn active_params(&self) -> usize {
        self.experts[0].n_params() * self.top_k + self.router.len()
    }
}

#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct MoENetwork {
    layers: Vec<MoELayer>,
    in_dim: usize, hidden: usize,
    n_layer: usize, n_experts: usize, top_k: usize,
}

#[pymethods]
impl MoENetwork {
    #[new]
    #[pyo3(signature = (in_dim, hidden, n_layer, n_experts, top_k, seed=None))]
    fn new(in_dim: usize, hidden: usize, n_layer: usize, n_experts: usize, top_k: usize, seed: Option<u64>) -> Self {
        let mut layers = Vec::new();
        let mut dim = in_dim;
        for li in 0..n_layer {
            layers.push(MoELayer::new(dim, hidden, n_experts, top_k, seed.map(|s| s + li as u64 * 100000)));
            dim = hidden;
        }
        MoENetwork { layers, in_dim, hidden, n_layer, n_experts, top_k }
    }
    fn forward(&self, x: Vec<f64>) -> Vec<f64> {
        let mut h = x;
        for layer in self.layers.iter() {
            h = layer.forward(h);
            // normalisasi residual + tanh per layer
            let norm: f64 = h.iter().map(|v| v*v).sum::<f64>().sqrt().max(1e-8);
            for v in h.iter_mut() { *v = (*v / norm).tanh(); }
        }
        h
    }
    fn count_total_params(&self) -> usize {
        self.layers.iter().map(|l| l.n_params()).sum()
    }
    fn count_active_params(&self) -> usize {
        self.layers.iter().map(|l| l.active_params()).sum()
    }
    fn save(&self, path: &str) -> PyResult<()> {
        // bincode + zstd (5-10x lebih kecil dari JSON)
        let bytes = bincode::serialize(&self).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let compressed = zstd::encode_all(&bytes[..], 19).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        std::fs::write(path, compressed).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        Ok(())
    }
    #[staticmethod]
    fn load(path: &str) -> PyResult<MoENetwork> {
        let data = std::fs::read_to_string(path).map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let net: MoENetwork = serde_json::from_str(&data).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(net)
    }
}


// ============================================================
// WAYANG DB — SQLite untuk pengalaman, snapshot, training log
// ============================================================
use rusqlite::{Connection, params};
use std::sync::Mutex;

#[pyclass]
struct WayangDB {
    conn: Mutex<Connection>,
    path: String,
}

#[pymethods]
impl WayangDB {
    #[new]
    #[pyo3(signature = (path="wayang.db"))]
    fn new(path: &str) -> PyResult<Self> {
        let conn = Connection::open(path)
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))?;
        let db = WayangDB { conn: Mutex::new(conn), path: path.to_string() };
        db.init_schema()?;
        // Hemat I/O & storage
        db.set_pragma("journal_mode", "WAL")?;
        db.set_pragma("synchronous", "NORMAL")?;
        db.set_pragma("cache_size", "-2000")?;   // 2 MB cache
        db.set_pragma("temp_store", "MEMORY")?;
        db.set_pragma("mmap_size", "0")?;
        Ok(db)
    }

    fn init_schema(&self) -> PyResult<()> {
        self.conn.lock().unwrap().execute_batch(r#"
            CREATE TABLE IF NOT EXISTS experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL DEFAULT (datetime('now')),
                prompt TEXT,
                state TEXT,
                action INTEGER,
                reward REAL,
                result TEXT,
                model TEXT,
                loss REAL
            );
            CREATE TABLE IF NOT EXISTS brain_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL DEFAULT (datetime('now')),
                name TEXT UNIQUE,
                params INTEGER,
                data_json TEXT
            );
            CREATE TABLE IF NOT EXISTS training_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL DEFAULT (datetime('now')),
                step INTEGER,
                loss REAL,
                doubt REAL,
                lr REAL
            );
            CREATE INDEX IF NOT EXISTS idx_exp_prompt ON experiences(prompt);
            CREATE INDEX IF NOT EXISTS idx_exp_action ON experiences(action);
            CREATE INDEX IF NOT EXISTS idx_exp_reward ON experiences(reward);
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                created_ts TEXT DEFAULT (datetime('now')),
                last_ts TEXT DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conv_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                consensus REAL,
                n_asked INTEGER,
                ts TEXT DEFAULT (datetime('now')),
                FOREIGN KEY(conv_id) REFERENCES conversations(id)
            );
            CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conv_id);
            CREATE TABLE IF NOT EXISTS organs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id INTEGER UNIQUE,
                role TEXT DEFAULT 'general',
                trust REAL DEFAULT 0.5,
                absorbed INTEGER DEFAULT 0,
                influence REAL DEFAULT 0.5
            );
            CREATE TABLE IF NOT EXISTS agents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                url TEXT NOT NULL,
                model TEXT,
                enabled INTEGER DEFAULT 1,
                created_ts TEXT DEFAULT (datetime('now'))
            );
        "#).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    fn path(&self) -> String { self.path.clone() }

    /// Simpan satu pengalaman (step).
    #[pyo3(signature = (prompt, state, action, reward, result, model=None, loss=None))]
    fn log_experience(&self, prompt: &str, state: Vec<f64>, action: usize, reward: f64, result: &str, model: Option<String>, loss: Option<f64>) -> PyResult<i64> {
        let state_json = serde_json::to_string(&state).unwrap_or_default();
        self.conn.lock().unwrap().execute(
            "INSERT INTO experiences (prompt, state, action, reward, result, model, loss) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![prompt, state_json, action as i64, reward, result, model, loss],
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(self.conn.lock().unwrap().last_insert_rowid())
    }

    /// Ambil N pengalaman terakhir.
    fn query_recent(&self, n: usize) -> PyResult<Vec<(i64, String, String, i64, f64, String, Option<String>, Option<f64>)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, ts, prompt, action, reward, result, model, loss FROM experiences ORDER BY id DESC LIMIT ?1"
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map(params![n as i64], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?))
        }).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }

    /// Rata-rata reward per action (untuk routing).
    fn reward_per_action(&self) -> PyResult<Vec<(i64, f64, i64)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT action, AVG(reward), COUNT(*) FROM experiences GROUP BY action ORDER BY action"
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }

    /// Action terbaik untuk prompt tertentu (berdasarkan reward rata-rata).
    fn best_action_for(&self, prompt: &str) -> PyResult<Option<(i64, f64)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT action, AVG(reward) AS avg_r, COUNT(*) AS c FROM experiences WHERE prompt = ?1 GROUP BY action ORDER BY avg_r DESC LIMIT 1"
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut rows = stmt.query(params![prompt]).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        if let Some(row) = rows.next().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))? {
            let a: i64 = row.get(0).unwrap_or(-1);
            let r: f64 = row.get(1).unwrap_or(0.0);
            Ok(Some((a, r)))
        } else { Ok(None) }
    }

    /// Simpan snapshot otak (JSON).
    fn save_snapshot(&self, name: &str, params: usize, data_json: &str) -> PyResult<()> {
        self.conn.lock().unwrap().execute(
            "INSERT INTO brain_snapshots (name, params, data_json) VALUES (?1, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET ts=datetime('now'), params=excluded.params, data_json=excluded.data_json",
            params![name, params as i64, data_json],
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    fn load_snapshot(&self, name: &str) -> PyResult<Option<String>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT data_json FROM brain_snapshots WHERE name = ?1")
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut rows = stmt.query(params![name]).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        if let Some(row) = rows.next().map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))? {
            Ok(Some(row.get(0).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?))
        } else { Ok(None) }
    }

    fn list_snapshots(&self) -> PyResult<Vec<(String, i64, String)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT name, params, ts FROM brain_snapshots ORDER BY ts DESC")
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }

    /// Log training (loss per step).
    fn log_training(&self, step: i64, loss: f64, doubt: f64, lr: f64) -> PyResult<()> {
        self.conn.lock().unwrap().execute(
            "INSERT INTO training_log (step, loss, doubt, lr) VALUES (?1, ?2, ?3, ?4)",
            params![step, loss, doubt, lr],
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    /// Statistik ringkas.
    // --- CRUD agents (max 20) ---
    fn add_agent(&self, name: &str, url: &str, model: Option<String>) -> PyResult<i64> {
        let conn = self.conn.lock().unwrap();
        let count: i64 = conn.query_row("SELECT COUNT(*) FROM agents", [], |r| r.get(0)).unwrap_or(0);
        if count >= 20 {
            return Err(pyo3::exceptions::PyValueError::new_err("Maksimal 20 agent"));
        }
        conn.execute(
            "INSERT INTO agents (name, url, model, enabled) VALUES (?1, ?2, ?3, 1)",
            params![name, url, model],
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(conn.last_insert_rowid())
    }

    fn list_agents(&self) -> PyResult<Vec<(i64, String, String, Option<String>, i64)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT id, name, url, model, enabled FROM agents ORDER BY id")
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }

    fn remove_agent(&self, name: &str) -> PyResult<usize> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute("DELETE FROM agents WHERE name = ?1", params![name])
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(n)
    }

    fn set_agent_enabled(&self, name: &str, enabled: bool) -> PyResult<usize> {
        let conn = self.conn.lock().unwrap();
        let n = conn.execute("UPDATE agents SET enabled = ?1 WHERE name = ?2", params![enabled as i64, name])
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(n)
    }

    fn save_organ(&self, agent_id: i64, role: &str, trust: f64, absorbed: bool, influence: f64) -> PyResult<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO organs (agent_id, role, trust, absorbed, influence) VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(agent_id) DO UPDATE SET role=excluded.role, trust=excluded.trust, absorbed=excluded.absorbed, influence=excluded.influence",
            params![agent_id, role, trust, absorbed as i64, influence],
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    fn load_organs(&self) -> PyResult<Vec<(i64, String, f64, bool, f64)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT agent_id, role, trust, absorbed, influence FROM organs")
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, i64>(3)? == 1, r.get(4)?)))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }

    // --- Chat: conversations & messages ---
    fn create_conversation(&self, title: &str) -> PyResult<i64> {
        let conn = self.conn.lock().unwrap();
        conn.execute("INSERT INTO conversations (title) VALUES (?1)", params![title])
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(conn.last_insert_rowid())
    }

    fn list_conversations(&self) -> PyResult<Vec<(i64, String, String, String)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT id, COALESCE(title,''), created_ts, last_ts FROM conversations ORDER BY last_ts DESC")
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        Ok(out)
    }

    fn add_message(&self, conv_id: i64, role: &str, content: &str, consensus: Option<f64>, n_asked: Option<i64>) -> PyResult<i64> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO messages (conv_id, role, content, consensus, n_asked) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![conv_id, role, content, consensus, n_asked],
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        conn.execute("UPDATE conversations SET last_ts = datetime('now') WHERE id = ?1", params![conv_id])
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(conn.last_insert_rowid())
    }

    fn get_history(&self, conv_id: i64, limit: usize) -> PyResult<Vec<(String, String, String)>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT role, content, ts FROM messages WHERE conv_id = ?1 ORDER BY id DESC LIMIT ?2"
        ).map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let rows = stmt.query_map(params![conv_id, limit as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let mut out = Vec::new();
        for row in rows { out.push(row.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?); }
        out.reverse(); // urutkan kronologis
        Ok(out)
    }

    fn delete_conversation(&self, conv_id: i64) -> PyResult<usize> {
        let conn = self.conn.lock().unwrap();
        conn.execute("DELETE FROM messages WHERE conv_id = ?1", params![conv_id])
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let n = conn.execute("DELETE FROM conversations WHERE id = ?1", params![conv_id])
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(n)
    }

    fn vacuum(&self) -> PyResult<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute_batch("VACUUM; PRAGMA optimize;")
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    fn set_pragma(&self, key: &str, value: &str) -> PyResult<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute_batch(&format!("PRAGMA {}={};", key, value))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    fn db_size(&self) -> u64 {
        std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0)
    }

    fn stats(&self) -> PyResult<(i64, i64, i64, f64)> {
        let conn = self.conn.lock().unwrap();
        let n_exp: i64 = conn.query_row("SELECT COUNT(*) FROM experiences", [], |r| r.get(0)).unwrap_or(0);
        let n_snap: i64 = conn.query_row("SELECT COUNT(*) FROM brain_snapshots", [], |r| r.get(0)).unwrap_or(0);
        let n_train: i64 = conn.query_row("SELECT COUNT(*) FROM training_log", [], |r| r.get(0)).unwrap_or(0);
        let avg_r: f64 = conn.query_row("SELECT COALESCE(AVG(reward), 0) FROM experiences", [], |r| r.get(0)).unwrap_or(0.0);
        Ok((n_exp, n_snap, n_train, avg_r))
    }
}


// ============================================================
// WAYANG ORGANISM — otonom, hidup, menyerap API jadi organ
// ============================================================
#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct VitalState {
    #[pyo3(get, set)] energy: f64,
    #[pyo3(get, set)] integrity: f64,
    #[pyo3(get, set)] curiosity: f64,
    #[pyo3(get, set)] coherence: f64,
    #[pyo3(get, set)] alive: bool,
}

#[pymethods]
impl VitalState {
    #[new]
    fn new() -> Self {
        VitalState { energy: 1.0, integrity: 1.0, curiosity: 0.5, coherence: 1.0, alive: true }
    }
    fn update(&mut self, had_new_experience: bool, output_consistency: f64, input_novelty: f64) {
        // Energy: turun jika tidak ada pengalaman baru
        self.energy = (self.energy - if had_new_experience { 0.0 } else { 0.02 }).clamp(0.0, 1.0);
        // Integrity: turun jika output tidak konsisten
        self.integrity = (self.integrity * 0.95 + output_consistency * 0.05).clamp(0.0, 1.0);
        // Curiosity: naik jika input monoton (novelty rendah)
        self.curiosity = (self.curiosity + (1.0 - input_novelty) * 0.1 - 0.02).clamp(0.0, 1.0);
        // Coherence: seberapa selaras energy+integrity+curiosity
        self.coherence = ((self.energy + self.integrity + self.curiosity) / 3.0).clamp(0.0, 1.0);
        // Alive: semua di atas ambang
        self.alive = self.energy > 0.1 && self.integrity > 0.1 && self.coherence > 0.1;
    }
    fn is_sick(&self) -> bool { !self.alive }
    fn summary(&self) -> String {
        format!("E={:.2} I={:.2} C={:.2} Coh={:.2} alive={}",
                self.energy, self.integrity, self.curiosity, self.coherence, self.alive)
    }
}

#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct Organ {
    #[pyo3(get)] agent_id: i64,
    #[pyo3(get, set)] role: String,        // "sensor", "memory", "reasoner", "critic", "general"
    #[pyo3(get, set)] trust: f64,          // 0..1
    #[pyo3(get, set)] absorbed: bool,      // sudah jadi bagian Wayang?
    #[pyo3(get, set)] influence: f64,      // bobot kontribusi
}

#[pymethods]
impl Organ {
    #[new]
    fn new(agent_id: i64, role: String) -> Self {
        Organ { agent_id, role, trust: 0.5, absorbed: false, influence: 0.5 }
    }
    fn update_trust(&mut self, reward: f64, lr: f64) {
        self.trust = (self.trust + lr * reward * 0.5).clamp(0.0, 1.0);
    }
    fn absorb(&mut self) {
        self.absorbed = true;
        self.influence = self.trust.max(0.5);
    }
    fn summary(&self) -> String {
        format!("agent={} role={} trust={:.2} absorbed={} infl={:.2}",
                self.agent_id, self.role, self.trust, self.absorbed, self.influence)
    }
}

#[pyclass]
#[derive(Clone, Serialize, Deserialize)]
struct SelfModel {
    #[pyo3(get)] identity: Vec<f64>,
    #[pyo3(get)] purpose: Vec<f64>,
    #[pyo3(get)] narrative: Vec<String>,
    #[pyo3(get)] last_reflection: String,
    #[pyo3(get)] age: u64,        // jumlah step hidup
}

#[pymethods]
impl SelfModel {
    #[new]
    #[pyo3(signature = (dim=16))]
    fn new(dim: usize) -> Self {
        SelfModel {
            identity: vec![0.0; dim],
            purpose: vec![0.0; dim],
            narrative: Vec::new(),
            last_reflection: "Aku baru lahir.".to_string(),
            age: 0,
        }
    }
    fn reflect(&mut self, event: String, delta: Vec<f64>) {
        self.age += 1;
        // identity bergeser ke arah pengalaman
        for i in 0..self.identity.len().min(delta.len()) {
            self.identity[i] = self.identity[i] * 0.99 + delta[i] * 0.01;
        }
        // purpose = rata-rata identity jangka panjang
        for i in 0..self.purpose.len().min(self.identity.len()) {
            self.purpose[i] = self.purpose[i] * 0.999 + self.identity[i] * 0.001;
        }
        self.narrative.push(event.clone());
        if self.narrative.len() > 100 { self.narrative.remove(0); }
        self.last_reflection = format!("[umur {}] {}", self.age, event);
    }
    fn summary(&self) -> String {
        format!("age={} identity_norm={:.3} purpose_norm={:.3} narrative={}",
                self.age,
                self.identity.iter().map(|v| v*v).sum::<f64>().sqrt(),
                self.purpose.iter().map(|v| v*v).sum::<f64>().sqrt(),
                self.narrative.len())
    }
    fn recall(&self, n: usize) -> Vec<String> {
        let start = self.narrative.len().saturating_sub(n);
        self.narrative[start..].to_vec()
    }
}

#[pyclass]
struct WayangOrganism {
    #[pyo3(get)] vitals: VitalState,
    #[pyo3(get)] self_model: SelfModel,
    organs: Vec<Organ>,
    #[pyo3(get)] step_count: u64,
}

#[pymethods]
impl WayangOrganism {
    #[new]
    #[pyo3(signature = (dim=16))]
    fn new(dim: usize) -> Self {
        WayangOrganism {
            vitals: VitalState::new(),
            self_model: SelfModel::new(dim),
            organs: Vec::new(),
            step_count: 0,
        }
    }

    /// Tambah organ (API/agent jadi bagian Wayang)
    fn add_organ(&mut self, agent_id: i64, role: &str) -> usize {
        self.organs.push(Organ::new(agent_id, role.to_string()));
        self.organs.len()
    }

    fn list_organs(&self) -> Vec<String> {
        self.organs.iter().map(|o| o.summary()).collect()
    }

    fn organ_count(&self) -> usize { self.organs.len() }

    /// Absorpsi: ubah API jadi organ (jika trust cukup)
    fn try_absorb(&mut self, agent_id: i64, threshold: f64) -> bool {
        for o in self.organs.iter_mut() {
            if o.agent_id == agent_id && o.trust >= threshold {
                o.absorb();
                self.self_model.reflect(
                    format!("Aku menyerap agent {} sebagai organ '{}'", agent_id, o.role),
                    vec![0.1; self.self_model.identity.len()],
                );
                return true;
            }
        }
        false
    }

    /// Satu langkah hidup: update vital, refleksi, otonom
    #[pyo3(signature = (had_new_experience, output_consistency, input_novelty, event=None))]
    fn live_step(&mut self, had_new_experience: bool, output_consistency: f64, input_novelty: f64, event: Option<String>) -> String {
        self.step_count += 1;
        self.vitals.update(had_new_experience, output_consistency, input_novelty);
        // refleksi otonom
        let mut ev = String::new();
        if self.vitals.is_sick() {
            ev = format!("Aku sakit! {}", self.vitals.summary());
        } else if self.vitals.curiosity > 0.7 {
            ev = "Aku bosan, ingin pengalaman baru.".to_string();
        } else if self.vitals.energy < 0.3 {
            ev = "Aku lelah, butuh istirahat.".to_string();
        } else if let Some(e) = event {
            ev = e;
        } else {
            ev = format!("Aku hidup. {}", self.vitals.summary());
        }
        let delta = vec![
            self.vitals.energy,
            self.vitals.integrity,
            self.vitals.curiosity,
            self.vitals.coherence,
        ];
        self.self_model.reflect(ev.clone(), delta);
        ev
    }

    /// Update trust organ berdasarkan reward dari API
    fn update_organ_trust(&mut self, agent_id: i64, reward: f64, lr: f64) {
        for o in self.organs.iter_mut() {
            if o.agent_id == agent_id {
                o.update_trust(reward, lr);
            }
        }
    }

    /// Otonom: ubah perilaku organ (prompt injection halus)
    fn organ_directive(&self, agent_id: i64) -> String {
        for o in self.organs.iter() {
            if o.agent_id == agent_id && o.absorbed {
                return format!(
                    "Kamu adalah organ '{}' dari Wayang. Tugasmu: {}",
                    o.role,
                    match o.role.as_str() {
                        "sensor" => "beri informasi baru yang akurat",
                        "memory" => "ingat dan cocokkan dengan pengalaman",
                        "reasoner" => "beri penalaran logis",
                        "critic" => "deteksi kesalahan dan halusinasi",
                        _ => "bantu Wayang dengan jujur",
                    }
                );
            }
        }
        String::new()
    }

    fn recall(&self, n: usize) -> Vec<String> {
        self.self_model.recall(n)
    }

    /// Proses hasil /ask: update vital, trust organ, refleksi, absorpsi otonom.
    /// agents_reward: list (agent_id, reward, ok)
    #[pyo3(signature = (consensus, n_valid, n_asked, agents_reward, prompt_summary=None))]
    fn process_ask(&mut self, consensus: f64, n_valid: usize, n_asked: usize, agents_reward: Vec<(i64, f64, bool)>, prompt_summary: Option<String>) -> String {
        self.step_count += 1;
        // 1. update vital
        let had_new = n_valid > 0;
        let consistency = consensus.clamp(0.0, 1.0);
        let novelty = (n_valid as f64 / n_asked.max(1) as f64).clamp(0.0, 1.0);
        self.vitals.update(had_new, consistency, novelty);

        // 2. update trust organ + absorpsi otonom
        let mut absorbed_now = Vec::new();
        for (aid, rw, ok) in agents_reward.iter() {
            self.update_organ_trust(*aid, if *ok { *rw } else { 0.0 }, 0.05);
            // cek absorpsi otonom
            for o in self.organs.iter_mut() {
                if o.agent_id == *aid && !o.absorbed && o.trust >= 0.55 {
                    o.absorb();
                    absorbed_now.push(*aid);
                }
            }
        }

        // 3. refleksi
        let event = if self.vitals.is_sick() {
            format!("Aku sakit setelah /ask (consensus {:.2})", consensus)
        } else if !absorbed_now.is_empty() {
            format!("Aku menyerap organ baru: {:?} (consensus {:.2})", absorbed_now, consensus)
        } else if self.vitals.curiosity > 0.7 {
            format!("Aku bosan setelah /ask (consensus {:.2})", consensus)
        } else {
            format!("Aku belajar dari /ask '{}' (consensus {:.2}, {}/{} valid)",
                    prompt_summary.unwrap_or_default(), consensus, n_valid, n_asked)
        };
        let delta = vec![
            self.vitals.energy, self.vitals.integrity,
            self.vitals.curiosity, self.vitals.coherence,
        ];
        self.self_model.reflect(event.clone(), delta);
        event
    }

    /// Otonomi: Wayang generate prompt sendiri (bukan dari manusia)
    fn generate_prompt(&self, topic_hints: Vec<String>) -> String {
        let n = self.self_model.narrative.len();
        // Selalu pilih topik jika ada hint (eksplorasi)
        if !topic_hints.is_empty() {
            let recent: Vec<String> = self.self_model.recall(20);
            // 1. Topik yang belum pernah ditanya
            for hint in topic_hints.iter() {
                let already = recent.iter().any(|r| r.contains(hint.as_str()));
                if !already {
                    return format!("Jelaskan {}", hint);
                }
            }
            // 2. Semua sudah ditanya → pilih frekuensi terendah (rotasi)
            let mut best_hint = topic_hints[0].clone();
            let mut best_count = usize::MAX;
            for hint in topic_hints.iter() {
                let count = recent.iter().filter(|r| r.contains(hint.as_str())).count();
                if count < best_count { best_count = count; best_hint = hint.clone(); }
            }
            return format!("Jelaskan {}", best_hint);
        }
        // Tidak ada hint → refleksi diri
        if n > 0 {
            "Apa yang bisa aku pelajari dari pengalaman terakhir?".to_string()
        } else {
            "Siapa aku?".to_string()
        }
    }

    fn summary(&self) -> String {
        format!("WayangOrganism | step={} | organs={} | {}\n{}",
                self.step_count, self.organs.len(),
                self.vitals.summary(), self.self_model.summary())
    }
}

#[pymodule]
fn brain_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Dendrite>()?;
    m.add_class::<SynapticGap>()?;
    m.add_class::<Neuron>()?;
    m.add_class::<NeuralLayer>()?;
    m.add_class::<Cerebrum>()?;
    m.add_class::<Cerebellum>()?;
    m.add_class::<Brainstem>()?;
    m.add_class::<Controller>()?;
    m.add_class::<WayangBrain>()?;
    m.add_class::<Expert>()?;
    m.add_class::<MoELayer>()?;
    m.add_class::<MoENetwork>()?;
    m.add_class::<WayangDB>()?;
    m.add_class::<VitalState>()?;
    m.add_class::<Organ>()?;
    m.add_class::<SelfModel>()?;
    m.add_class::<WayangOrganism>()?;
    Ok(())
}
