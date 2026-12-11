"""
Wayang Setup Wizard — pengguna pilih provider, model, API key sendiri.
Jalankan: wayang setup  atau  python wayang_setup.py
"""
import os, json, sys, requests
from pathlib import Path

CONFIG_DIR = Path.home() / ".wayang"
CONFIG_PATH = CONFIG_DIR / "agents_config.json"
ENV_PATH = CONFIG_DIR / ".env"

PROVIDERS = {
    "openai": {
        "label": "OpenAI (GPT)",
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o1-mini"],
        "key_name": "OPENAI_API_KEY",
        "url": "https://api.openai.com/v1",
    },
    "anthropic": {
        "label": "Anthropic (Claude)",
        "models": ["claude-3-5-sonnet-20241022", "claude-3-haiku-20240307", "claude-3-opus-20240229"],
        "key_name": "ANTHROPIC_API_KEY",
        "url": "https://api.anthropic.com/v1",
    },
    "google": {
        "label": "Google (Gemini)",
        "models": ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash"],
        "key_name": "GOOGLE_API_KEY",
        "url": "https://generativelanguage.googleapis.com/v1beta",
    },
    "groq": {
        "label": "Groq (cepat)",
        "models": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"],
        "key_name": "GROQ_API_KEY",
        "url": "https://api.groq.com/openai/v1",
    },
    "mistral": {
        "label": "Mistral",
        "models": ["mistral-large-latest", "mistral-small-latest", "open-mistral-nemo"],
        "key_name": "MISTRAL_API_KEY",
        "url": "https://api.mistral.ai/v1",
    },
    "deepseek": {
        "label": "DeepSeek",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "key_name": "DEEPSEEK_API_KEY",
        "url": "https://api.deepseek.com/v1",
    },
    "together": {
        "label": "Together AI",
        "models": ["meta-llama/Llama-3.3-70B-Instruct-Turbo", "Qwen/Qwen2.5-72B-Instruct-Turbo"],
        "key_name": "TOGETHER_API_KEY",
        "url": "https://api.together.xyz/v1",
    },
    "ollama": {
        "label": "Ollama (lokal, gratis, offline)",
        "models": ["llama3.2", "qwen2.5", "mistral", "phi3", "gemma2"],
        "key_name": None,
        "url": "http://localhost:11434",
    },
    "custom": {
        "label": "Custom (URL sendiri, OpenAI-compatible)",
        "models": ["custom-model"],
        "key_name": "CUSTOM_API_KEY",
        "url": "",
    },
}

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def banner():
    print("=" * 60)
    print("  WAYANG SETUP WIZARD")
    print("  Pilih API/Provider yang akan dikendalikan Wayang")
    print("=" * 60)
    print()

def choose(prompt, options):
    print(prompt)
    for i, (k, v) in enumerate(options.items(), 1):
        print(f"  {i}. {v}")
    while True:
        try:
            n = input("Pilih nomor: ").strip()
            if n.isdigit() and 1 <= int(n) <= len(options):
                return list(options.keys())[int(n) - 1]
        except:
            pass
        print("  Pilihan tidak valid.")

def choose_model(provider, models):
    print(f"\nModel untuk {provider}:")
    for i, m in enumerate(models, 1):
        print(f"  {i}. {m}")
    print(f"  {len(models)+1}. Model lain (ketik manual)")
    while True:
        n = input("Pilih nomor: ").strip()
        if n.isdigit():
            idx = int(n) - 1
            if 0 <= idx < len(models):
                return models[idx]
            if idx == len(models):
                return input("Model: ").strip()
        print("  Pilihan tidak valid.")

def test_connection(provider, model, api_key, base_url):
    """Test koneksi ke provider. Return True jika OK."""
    print(f"\n→ Test koneksi ke {provider}:{model}...")
    try:
        if provider == "ollama":
            r = requests.post(f"{base_url or 'http://localhost:11434'}/api/generate",
                json={"model": model, "prompt": "test", "stream": False}, timeout=30)
            r.raise_for_status()
            return True
        elif provider == "custom":
            r = requests.post(base_url, json={"prompt": "test", "model": model}, timeout=15)
            return r.status_code < 500
        elif provider == "groq":
            from groq import Groq
            client = Groq(api_key=api_key)
            client.chat.completions.create(model=model, messages=[{"role":"user","content":"test"}], max_tokens=5)
            return True
        elif provider == "openai" or provider == "deepseek" or provider == "together" or provider == "mistral":
            url = (base_url or PROVIDERS[provider]["url"]) + "/chat/completions"
            r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"},
                json={"model": model, "messages": [{"role":"user","content":"test"}], "max_tokens": 5}, timeout=30)
            return r.status_code == 200
        elif provider == "anthropic":
            r = requests.post("https://api.anthropic.com/v1/messages",
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
                json={"model": model, "max_tokens": 5, "messages": [{"role":"user","content":"test"}]}, timeout=30)
            return r.status_code == 200
        elif provider == "google":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            r = requests.post(url, json={"contents": [{"parts": [{"text": "test"}]}]}, timeout=30)
            return r.status_code == 200
    except Exception as e:
        print(f"  ✗ Gagal: {e}")
        return False

def save_config(agents):
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps({"agents": agents}, indent=2))
    print(f"\n✓ Config disimpan: {CONFIG_PATH}")

def save_env(env_vars):
    if not env_vars:
        return
    lines = [f'export {k}="{v}"' for k, v in env_vars.items()]
    ENV_PATH.write_text("\n".join(lines) + "\n")
    print(f"✓ API key disimpan: {ENV_PATH}")

def main():
    clear()
    banner()
    agents = []
    env_vars = {}
    agent_id = 0

    while agent_id < 20:
        print(f"\n--- Agent #{agent_id + 1} ---")
        # 1. Pilih provider
        prov_keys = {k: v["label"] for k, v in PROVIDERS.items()}
        prov_keys["_done"] = "Selesai / Lanjut ke server"
        choice = choose("Pilih provider:", prov_keys)
        if choice == "_done":
            break
        provider = choice
        pinfo = PROVIDERS[provider]

        # 2. Pilih model
        model = choose_model(provider, pinfo["models"])

        # 3. API key (kecuali ollama)
        api_key = ""
        if pinfo["key_name"] and provider != "custom":
            existing = env_vars.get(pinfo["key_name"]) or os.environ.get(pinfo["key_name"], "")
            if existing:
                print(f"\nAPI key sudah ada di env ({pinfo['key_name']}). Gunakan? (y/n)")
                if input("> ").strip().lower() == "y":
                    api_key = existing
            if not api_key:
                api_key = input(f"Masukkan {pinfo['key_name']}: ").strip()
            env_vars[pinfo["key_name"]] = api_key

        # 4. Base URL (untuk custom / ollama / override)
        base_url = pinfo["url"]
        if provider == "custom" or provider == "ollama":
            custom_url = input(f"Base URL ({base_url or 'http://localhost:11434'}): ").strip()
            if custom_url:
                base_url = custom_url

        # 5. Test koneksi
        ok = test_connection(provider, model, api_key, base_url)
        if not ok:
            print("  ✗ Koneksi gagal. Lewati agent ini? (y/n)")
            if input("> ").strip().lower() == "y":
                continue

        # 6. Simpan agent
        agents.append({
            "id": agent_id,
            "provider": provider,
            "model": model,
            "base_url": base_url,
            "api_key_env": pinfo["key_name"],
        })
        print(f"  ✓ Agent #{agent_id + 1} ditambahkan: {provider}:{model}")
        agent_id += 1

        print("\nTambah agent lagi? (y/n)")
        if input("> ").strip().lower() != "y":
            break

    if not agents:
        print("\nTidak ada agent. Keluar.")
        return

    save_config(agents)
    save_env(env_vars)

    print("\n" + "=" * 60)
    print(f"  ✓ Setup selesai! {len(agents)} agent terdaftar.")
    print("=" * 60)
    print("\nJalankan Wayang:")
    print("  wayang")
    print("\nAtau dengan API key:")
    print(f"  source {ENV_PATH} && wayang")
    print("\nBuka: http://localhost:8000/docs")

if __name__ == "__main__":
    main()
