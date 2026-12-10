use anyhow::Result;
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{
    embedding, init, layer_norm, linear, linear_no_bias, ops::softmax_last_dim,
    Embedding, LayerNorm, Linear, VarBuilder,
};

use crate::config::BrainConfig;

pub struct DendriticFront {
    branches: Vec<Linear>,
    gain: Tensor,
    inhibitor: Linear,
}

impl DendriticFront {
    pub fn new(d_in: usize, d_out: usize, nb: usize, vb: VarBuilder) -> Result<Self> {
        let branches = (0..nb)
            .map(|i| linear_no_bias(d_in, d_out, vb.pp(format!("b{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let gain = vb.get_with_hints(
            (nb, 1, 1, d_out),
            "gain",
            init::Init::Const(1.0 / nb as f64),
        )?;
        let inhibitor = linear(d_in, d_out, vb.pp("inh"))?;
        Ok(Self { branches, gain, inhibitor })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let outs: Vec<Tensor> =
            self.branches.iter().map(|b| b.forward(x)).collect::<Result<_>>()?;
        let stacked = Tensor::stack(&outs, 0)?;
        let gated = stacked.broadcast_mul(&self.gain)?;
        let exc = gated.sum(0)?;
        let inh = self.inhibitor.forward(x)?.sigmoid()?;
        let one_minus = inh.affine(-1.0, 1.0)?;
        exc.broadcast_mul(&one_minus)
    }
}

pub struct SynapticGap {
    gate: Linear,
    threshold: Tensor,
    gain: Tensor,
}

impl SynapticGap {
    pub fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate: linear(dim, dim, vb.pp("g"))?,
            threshold: vb.get_with_hints(dim, "thr", init::Init::Const(-1.0))?,
            gain: vb.get_with_hints(dim, "gain", init::Init::Const(1.0))?,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(x)?;
        let s = g.broadcast_sub(&self.threshold)?.sigmoid()?;
        x.broadcast_mul(&s)?.broadcast_mul(&self.gain)
    }
}

pub struct Expert {
    d1: DendriticFront,
    gap1: SynapticGap,
    d2: Linear,
    gap2: SynapticGap,
}

impl Expert {
    pub fn new(cfg: &BrainConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            d1: DendriticFront::new(cfg.d_model, cfg.expert_hidden, 4, vb.pp("d1"))?,
            gap1: SynapticGap::new(cfg.expert_hidden, vb.pp("g1"))?,
            d2: linear(cfg.expert_hidden, cfg.d_model, vb.pp("d2"))?,
            gap2: SynapticGap::new(cfg.d_model, vb.pp("g2"))?,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.d1.forward(x)?;
        let h = self.gap1.forward(&h)?;
        let h = h.gelu_erf()?;
        let h = self.d2.forward(&h)?;
        self.gap2.forward(&h)
    }
}

pub struct MHA {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl MHA {
    pub fn new(d: usize, nh: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            q: linear(d, d, vb.pp("q"))?,
            k: linear(d, d, vb.pp("k"))?,
            v: linear(d, d, vb.pp("v"))?,
            o: linear(d, d, vb.pp("o"))?,
            n_heads: nh,
            head_dim: d / nh,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let split = |y: Tensor| -> Result<Tensor> {
            y.reshape((b, t, self.n_heads, self.head_dim))?
                .permute((0, 2, 1, 3))
        };
        let q = split(self.q.forward(x)?)?;
        let k = split(self.k.forward(x)?)?;
        let v = split(self.v.forward(x)?)?;
        let kt = k.transpose(D::Minus2, D::Minus1)?;
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = q.matmul(&kt)?.affine(scale, 0.0)?;
        let attn = softmax_last_dim(&scores)?;
        let out = attn.matmul(&v)?;
        let out = out.permute((0, 2, 1, 3))?.reshape((b, t, d))?;
        self.o.forward(&out)
    }
}

pub struct CerebrumBlock {
    ln1: LayerNorm,
    attn: MHA,
    ln2: LayerNorm,
    s1: Linear,
    s2: Linear,
    gate: Linear,
    experts: Vec<Expert>,
    k: usize,
}

impl CerebrumBlock {
    pub fn new(cfg: &BrainConfig, vb: VarBuilder) -> Result<Self> {
        let experts = (0..cfg.n_experts)
            .map(|i| Expert::new(cfg, vb.pp(format!("e{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            ln1: layer_norm(cfg.d_model, 1e-5, vb.pp("ln1"))?,
            attn: MHA::new(cfg.d_model, cfg.n_heads, vb.pp("attn"))?,
            ln2: layer_norm(cfg.d_model, 1e-5, vb.pp("ln2"))?,
            s1: linear(cfg.d_model, cfg.expert_hidden, vb.pp("s1"))?,
            s2: linear(cfg.expert_hidden, cfg.d_model, vb.pp("s2"))?,
            gate: linear(cfg.d_model, cfg.n_experts, vb.pp("gate"))?,
            experts,
            k: cfg.n_active_experts,
        })
    }
    pub fn forward(&self, x: &Tensor, _train: bool) -> Result<Tensor> {
        let h = self.ln1.forward(x)?;
        let a = self.attn.forward(&h)?;
        let x = x.add(&a)?;
        let h = self.ln2.forward(&x)?;
        let h1 = self.s1.forward(&h)?.gelu_erf()?;
        let mut out = self.s2.forward(&h1)?;
        let pooled = h.mean(1)?.mean(0)?;
        let logits = self.gate.forward(&pooled)?;
        let lv = logits.to_vec1::<f32>()?;
        let mut idx_val: Vec<(usize, f32)> = lv.iter().copied().enumerate().collect();
        idx_val.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let idx: Vec<usize> = idx_val.iter().take(self.k).map(|(i, _)| *i).collect();
        let idx_u32: Vec<u32> = idx.iter().map(|&i| i as u32).collect();
        let idx_t = Tensor::new(idx_u32.as_slice(), x.device())?;
        let top_l = logits.index_select(&idx_t, 0)?;
        let weights = softmax_last_dim(&top_l)?;
        for (j, &eidx) in idx.iter().enumerate() {
            let w = weights.narrow(0, j, 1)?.squeeze(0)?;
            let eo = self.experts[eidx].forward(&h)?;
            out = out.add(&eo.broadcast_mul(&w)?)?;
        }
        x.add(&out)
    }
}

pub struct TfLayer {
    ln1: LayerNorm,
    attn: MHA,
    ln2: LayerNorm,
    m1: Linear,
    m2: Linear,
}

impl TfLayer {
    pub fn new(d: usize, nh: usize, hid: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln1: layer_norm(d, 1e-5, vb.pp("ln1"))?,
            attn: MHA::new(d, nh, vb.pp("attn"))?,
            ln2: layer_norm(d, 1e-5, vb.pp("ln2"))?,
            m1: linear(d, hid, vb.pp("m1"))?,
            m2: linear(hid, d, vb.pp("m2"))?,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.ln1.forward(x)?;
        let x = x.add(&self.attn.forward(&h)?)?;
        let h = self.ln2.forward(&x)?;
        let h = self.m1.forward(&h)?.gelu_erf()?;
        x.add(&self.m2.forward(&h)?)
    }
}

pub struct Cerebellum {
    blocks: Vec<TfLayer>,
    d1: Linear,
    d2: Linear,
    cor: Linear,
}

impl Cerebellum {
    pub fn new(cfg: &BrainConfig, vb: VarBuilder) -> Result<Self> {
        let blocks = (0..cfg.n_cerebellum_blocks)
            .map(|i| TfLayer::new(cfg.d_model, cfg.n_heads, cfg.expert_hidden, vb.pp(format!("b{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            blocks,
            d1: linear(cfg.d_model, cfg.d_model / 2, vb.pp("d1"))?,
            d2: linear(cfg.d_model / 2, 1, vb.pp("d2"))?,
            cor: linear(cfg.d_model, cfg.d_model, vb.pp("cor"))?,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut h = x.clone();
        for b in &self.blocks {
            h = b.forward(&h)?;
        }
        let d = self.d1.forward(&h)?.gelu_erf()?;
        let d = self.d2.forward(&d)?.sigmoid()?;
        let corr = self.cor.forward(&h)?;
        let corrected = h.add(&d.broadcast_mul(&corr)?)?;
        Ok((corrected, d.squeeze(D::Minus1)?))
    }
}

pub struct MemoryBank {
    mem: Tensor,
    head: Linear,
}

impl MemoryBank {
    pub fn new(cfg: &BrainConfig, vb: VarBuilder) -> Result<Self> {
        let mem = vb.get_with_hints(
            (cfg.max_memory, cfg.d_model),
            "mem",
            init::Init::Const(0.0),
        )?;
        Ok(Self { mem, head: linear_no_bias(cfg.d_model, cfg.d_model, vb.pp("h"))? })
    }
    pub fn retrieve(&self, q: &Tensor) -> Result<Tensor> {
        let kq = self.head.forward(q)?;
        let kv = self.mem.unsqueeze(0)?;
        let scale = 1.0 / (q.dim(D::Minus1)? as f64).sqrt();
        let scores = kq.matmul(&kv.transpose(D::Minus2, D::Minus1)?)?.affine(scale, 0.0)?;
        let attn = softmax_last_dim(&scores)?;
        let out = attn.matmul(&kv)?;
        q.add(&out)
    }
}

pub struct BrainNet {
    embed: Embedding,
    memory: MemoryBank,
    cerebrum: Vec<CerebrumBlock>,
    cerebellum: Cerebellum,
    ln_f: LayerNorm,
    head: Linear,
}

impl BrainNet {
    pub fn new(cfg: &BrainConfig, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            embed: embedding(cfg.vocab, cfg.d_model, vb.pp("emb"))?,
            memory: MemoryBank::new(cfg, vb.pp("mem"))?,
            cerebrum: (0..cfg.n_cerebrum_blocks)
                .map(|i| CerebrumBlock::new(cfg, vb.pp(format!("crb{i}"))))
                .collect::<Result<Vec<_>>>()?,
            cerebellum: Cerebellum::new(cfg, vb.pp("cbl"))?,
            ln_f: layer_norm(cfg.d_model, 1e-5, vb.pp("lnf"))?,
            head: linear_no_bias(cfg.d_model, cfg.vocab, vb.pp("hd"))?,
        })
    }
    pub fn forward(&self, tokens: &Tensor, train: bool) -> Result<(Tensor, Tensor)> {
        let mut x = self.embed.forward(tokens)?;
        x = self.memory.retrieve(&x)?;
        for b in &self.cerebrum {
            x = b.forward(&x, train)?;
        }
        let (x, doubt) = self.cerebellum.forward(&x)?;
        let logits = self.head.forward(&self.ln_f.forward(&x)?)?;
        Ok((logits, doubt))
    }
}
