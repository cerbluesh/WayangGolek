import numpy as np
from brain_rust import BrainNetwork

class Brain:
    def __init__(self, input_dim=16, hidden=32):
        self.net = BrainNetwork(input_dim, hidden)
        self.input_dim = input_dim
        self.memory = []
        self.emotion_state = 0.5

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64).tolist()
        draft, final, doubt, motor, otonom = self.net.forward(x)
        final = np.array(final) * (0.8 + 0.4 * self.emotion_state)
        self.memory.append(final.copy())
        if len(self.memory) > 100: self.memory.pop(0)
        return {"draft": np.array(draft), "final": final, "doubt": float(doubt),
                "motor": np.array(motor), "otonom": np.array(otonom)}

    def set_emotion(self, v): self.emotion_state = float(np.clip(v, 0.0, 1.0))

if __name__ == "__main__":
    brain = Brain(input_dim=16, hidden=32)
    print("=== Simulasi Otak (Rust core + Python orchestration) ===")
    for step in range(5):
        out = brain.forward(np.random.randn(16))
        print(f"\nStep {step+1}")
        print(f"  Draft (otak besar) : {out['draft'][:4].round(3)} ...")
        print(f"  Final (otak kecil) : {out['final'][:4].round(3)} ...")
        print(f"  Keraguan (doubt)   : {out['doubt']:.4f}")
        print(f"  Motorik            : {out['motor'][:3].round(3)}")
        print(f"  Otonom             : {out['otonom'][:3].round(3)}")
