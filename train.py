import os, urllib.request, torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from brainnet import BrainConfig, BrainNet, param_report

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CACHE = "tiny_shakespeare.txt"

def load_text():
    if not os.path.exists(CACHE):
        print("downloading dataset...")
        urllib.request.urlretrieve(DATA_URL, CACHE)
    return open(CACHE, encoding="utf-8").read()

class CharDataset(Dataset):
    def __init__(self, text, block):
        chars = sorted(set(text))
        self.vocab = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        self.block = block
    def __len__(self): return len(self.data) - self.block - 1
    def __getitem__(self, i):
        return self.data[i:i+self.block], self.data[i+1:i+self.block+1]

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    text = load_text()
    block = 128
    ds = CharDataset(text, block)
    print("vocab:", ds.vocab, "| samples:", len(ds))

    cfg = BrainConfig(
        vocab=ds.vocab, d_model=256, n_experts=8, n_active_experts=2,
        expert_hidden=1024, n_cerebrum_blocks=4, n_heads=8,
        n_cerebellum_blocks=2, max_memory=256,
    )
    model = BrainNet(cfg).to(device)
    t, a = param_report(model)
    print(f"total params: {t/1e6:.1f}M | active: {a/1e6:.1f}M")

    loader = DataLoader(ds, batch_size=16, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    model.train()
    step, max_steps = 0, 300
    for epoch in range(100):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, doubt = model(x, training=True)
            lm = F.cross_entropy(logits.reshape(-1, cfg.vocab), y.reshape(-1))
            with torch.no_grad():
                conf = F.cross_entropy(
                    logits.reshape(-1, cfg.vocab), y.reshape(-1), reduction="none"
                ).view(y.size(0), -1)
            doubt_loss = (doubt * conf.detach()).mean()
            loss = lm + 0.1 * doubt_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0:
                model.hebbian_step()
                print(f"step {step:5d} | lm {lm.item():.3f} | doubt {doubt_loss.item():.3f}")
            if step % 500 == 0 and step > 0:
                os.makedirs("checkpoints", exist_ok=True)
                torch.save({"cfg": cfg, "model": model.state_dict()}, f"checkpoints/step{step}.pt")
                print(f"saved checkpoint step{step}")
            step += 1
            if step >= max_steps:
                os.makedirs("checkpoints", exist_ok=True)
                torch.save({"cfg": cfg, "model": model.state_dict()}, "checkpoints/final.pt")
                print("training done, saved checkpoints/final.pt")
                return

if __name__ == "__main__":
    main()
