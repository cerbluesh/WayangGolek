import sys, os, re, time, torch
from transformers import pipeline

PROMPTS = [
    "Once upon a time", "The scientist discovered", "In the future",
    "She opened the door and", "The robot said", "Deep in the forest",
    "At the end of the day", "Nobody knew that", "The music stopped",
    "He looked at the sky", "The letter said", "When the sun rose",
    "In a small village", "The old man remembered", "Technology changed",
    "The child asked", "Beyond the mountains", "A strange feeling",
    "The king decided", "Everyone was silent", "The machine learned",
    "She smiled and said", "The stars were bright", "In the beginning",
]

def clean(text):
    text = ''.join(c for c in text if ord(c) < 128)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main(n_prompts=50, max_new=80, model_name="distilgpt2", out="distilled_data.txt"):
    print(f"loading teacher: {model_name}")
    gen = pipeline("text-generation", model=model_name, device=0)
    chunks = []
    t0 = time.time()
    for i in range(n_prompts):
        p = PROMPTS[i % len(PROMPTS)]
        try:
            r = gen(p, max_new_tokens=max_new, do_sample=True,
                    temperature=0.9, top_p=0.95,
                    num_return_sequences=1, pad_token_id=50256)
            text = clean(r[0]["generated_text"])
            if len(text) > 20:
                chunks.append(text + "\n\n")
            elapsed = time.time() - t0
            print(f"[{i+1}/{n_prompts}] {len(text):3d} chars | "
                  f"{elapsed/(i+1):.2f}s/sample | total {len(''.join(chunks))} chars")
        except Exception as e:
            print(f"  error: {e}")
    combined = "".join(chunks)
    with open(out, "w", encoding="utf-8") as f:
        f.write(combined)
    print(f"\nsaved {len(combined)} chars to {out}")

if __name__ == "__main__":
    a = sys.argv[1:]
    main(
        int(a[0]) if len(a) > 0 else 50,
        int(a[1]) if len(a) > 1 else 80,
        a[2] if len(a) > 2 else "distilgpt2",
        a[3] if len(a) > 3 else "distilled_data.txt",
    )
