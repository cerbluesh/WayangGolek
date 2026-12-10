import sys, torch
from brainnet import BrainNet
from train import load_text

def main(ckpt="checkpoints/final.pt", prompt="ROMEO:", n=300, temp=0.9):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(ckpt, map_location=device)
    cfg = blob["cfg"]
    model = BrainNet(cfg).to(device)
    model.load_state_dict(blob["model"])
    model.eval()

    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}

    idx = torch.tensor([[stoi.get(c, 0) for c in prompt]], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(n):
            logits, _ = model(idx[:, -256:], training=False)
            logits = logits[:, -1, :] / temp
            probs = torch.softmax(logits, -1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
    print("".join(itos[i] for i in idx[0].tolist()))

if __name__ == "__main__":
    main(*(sys.argv[1:]) if len(sys.argv) > 1 else [])
