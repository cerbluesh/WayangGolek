import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class BrainConfig:
    vocab: int = 32000
    d_model: int = 512
    n_experts: int = 8
    n_active_experts: int = 2
    expert_hidden: int = 2048
    n_cerebrum_blocks: int = 4
    n_heads: int = 8
    n_cerebellum_blocks: int = 2
    max_memory: int = 512
    hebbian_lr: float = 0.01

class DendriticFront(nn.Module):
    def __init__(self, d_in, d_out, n_branches=4, p=0.1):
        super().__init__()
        self.branches = nn.ModuleList([nn.Linear(d_in, d_out, bias=False) for _ in range(n_branches)])
        self.gain = nn.Parameter(torch.ones(n_branches, 1, 1, d_out) / n_branches)
        self.inhibitor = nn.Linear(d_in, d_out)
        self.drop = nn.Dropout(p)
    def forward(self, x):
        exc = torch.stack([b(x) for b in self.branches], 0)
        exc = (exc * self.gain).sum(0)
        inh = torch.sigmoid(self.inhibitor(x))
        return self.drop(exc * (1.0 - inh))

class SynapticGap(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, dim)
        self.threshold = nn.Parameter(torch.full((dim,), -1.0))
        self.gain = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        s = torch.sigmoid(self.gate(x) - self.threshold)
        return x * s * self.gain

class Expert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d1 = DendriticFront(cfg.d_model, cfg.expert_hidden)
        self.gap1 = SynapticGap(cfg.expert_hidden)
        self.d2 = nn.Linear(cfg.expert_hidden, cfg.d_model)
        self.gap2 = SynapticGap(cfg.d_model)
        self.register_buffer("usage", torch.zeros(1))
    def forward(self, x):
        h = F.gelu(self.gap1(self.d1(x)))
        return self.gap2(self.d2(h))

class BrainstemRouter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts)
        self.noise = nn.Linear(cfg.d_model, cfg.n_experts)
        self.k = cfg.n_active_experts
    def forward(self, x, training):
        logits = self.gate(x)
        if training:
            logits = logits + F.softplus(self.noise(x)) * torch.randn_like(logits) * 0.1
        top = logits.topk(self.k, dim=-1)
        return top.indices, F.softmax(top.values, dim=-1)

class CerebrumBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.n_active_experts
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.shared = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.expert_hidden), nn.GELU(),
            nn.Linear(cfg.expert_hidden, cfg.d_model),
        )
        self.router = BrainstemRouter(cfg)
        self.experts = nn.ModuleList([Expert(cfg) for _ in range(cfg.n_experts)])
    def forward(self, x, training):
        a, _ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        h = self.ln2(x)
        out = self.shared(h)
        route_in = h.mean(dim=(0, 1), keepdim=False).unsqueeze(0)
        idx, w = self.router(route_in, training)
        for j in range(self.k):
            e = self.experts[idx[0, j]]
            out = out + w[0, j] * e(h)
            e.usage += 1
        return x + out

class Cerebellum(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.expert_hidden, batch_first=True, norm_first=True)
            for _ in range(cfg.n_cerebellum_blocks)
        ])
        self.doubt = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2), nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1), nn.Sigmoid(),
        )
        self.correct = nn.Linear(cfg.d_model, cfg.d_model)
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        d = self.doubt(x)
        return x + d * self.correct(x), d.squeeze(-1)

class MemoryBank(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer("mem", torch.zeros(cfg.max_memory, cfg.d_model))
        self.register_buffer("age", torch.zeros(cfg.max_memory))
        self.head = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.max, self.slot = cfg.max_memory, 0
    def retrieve(self, q):
        if self.age.sum().item() == 0:
            return q
        kv = self.mem.unsqueeze(0)
        a = F.scaled_dot_product_attention(self.head(q).unsqueeze(1), kv, kv)
        return q + a.squeeze(1)
    @torch.no_grad()
    def consolidate(self, x):
        flat = x.detach().reshape(-1, x.shape[-1])[:8]
        n = flat.shape[0]
        idx = (torch.arange(n) + self.slot) % self.max
        self.mem[idx] = flat
        self.age[idx] += 1
        self.slot = int((self.slot + n) % self.max)

class BrainNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.memory = MemoryBank(cfg)
        self.cerebrum = nn.ModuleList([CerebrumBlock(cfg) for _ in range(cfg.n_cerebrum_blocks)])
        self.cerebellum = Cerebellum(cfg)
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
    def forward(self, tokens, training=True):
        x = self.embed(tokens)
        x = self.memory.retrieve(x)
        for blk in self.cerebrum:
            x = blk(x, training)
        x, doubt = self.cerebellum(x)
        if not training:
            self.memory.consolidate(x)
        return self.head(self.ln_f(x)), doubt
    @torch.no_grad()
    def hebbian_step(self, lr=None):
        lr = lr or self.cfg.hebbian_lr
        for blk in self.cerebrum:
            for e in blk.experts:
                u = e.usage.item()
                if u > 0:
                    e.gap2.gain.mul_(1 + lr * (u / (u + 50)))
                e.usage.zero_()

def param_report(model):
    total = sum(p.numel() for p in model.parameters())
    ex_total = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n)
    per = ex_total // (model.cfg.n_experts * model.cfg.n_cerebrum_blocks)
    active_ex = per * model.cfg.n_active_experts * model.cfg.n_cerebrum_blocks
    active = (total - ex_total) + active_ex
    return total, active
