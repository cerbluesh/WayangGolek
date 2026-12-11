#!/usr/bin/env bash
set -e

# ============================================================
# Wayang Installer — Linux / macOS / Termux (Android)
# ============================================================
WAYANG_VERSION="0.1.0"
INSTALL_DIR="$HOME/.wayang"
BIN_DIR="$INSTALL_DIR/bin"

echo "=== Wayang Installer v$WAYANG_VERSION ==="
echo "OS: $(uname -s) | Arch: $(uname -m)"

# 1. Deteksi Termux (Android)
if [ -n "$TERMUX_VERSION" ] || [ -d "/data/data/com.termux" ]; then
    echo "→ Android (Termux) terdeteksi"
    pkg update -y
    pkg install -y python rust clang make sqlite git
    PIP="pip"
    PYTHON="python"
else
    # 2. Deteksi OS
    OS="$(uname -s)"
    case "$OS" in
        Linux*)
            echo "→ Linux terdeteksi"
            if command -v apt-get >/dev/null; then
                sudo apt-get update -y
                sudo apt-get install -y python3 python3-pip python3-venv build-essential curl git
            elif command -v dnf >/dev/null; then
                sudo dnf install -y python3 python3-pip gcc make curl git
            elif command -v pacman >/dev/null; then
                sudo pacman -Sy --noconfirm python python-pip base-devel curl git
            fi
            ;;
        Darwin*)
            echo "→ macOS terdeteksi"
            if ! command -v brew >/dev/null; then
                echo "Homebrew tidak ada. Install dulu: https://brew.sh"
                exit 1
            fi
            brew install python rust sqlite
            ;;
        *)
            echo "OS tidak dikenali: $OS"
            exit 1
            ;;
    esac
    PIP="pip3"
    PYTHON="python3"
fi

# 3. Install Rust (jika belum)
if ! command -v cargo >/dev/null; then
    echo "→ Install Rust..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    source "$HOME/.cargo/env"
fi

# 4. Buat direktori install
mkdir -p "$INSTALL_DIR" "$BIN_DIR"

# 5. Install Python deps
echo "→ Install Python dependencies..."
$PIP install --user --upgrade pip
$PIP install --user maturin numpy fastapi uvicorn pydantic requests

# 6. Clone / download Wayang
if [ -d "$INSTALL_DIR/src" ]; then
    echo "→ Update Wayang source..."
    cd "$INSTALL_DIR/src" && git pull
else
    echo "→ Clone Wayang..."
    git clone https://github.com/cerbluesh/WayangGolek.git "$INSTALL_DIR/src"
fi

# 7. Build
cd "$INSTALL_DIR/src/brain_rust"
echo "→ Build Wayang (Rust)..."
maturin build --release
$PIP install --user --force-reinstall target/wheels/brain_rust-*.whl

# 8. Buat launcher script
cat > "$BIN_DIR/wayang" << 'LAUNCHER'
#!/usr/bin/env bash
INSTALL_DIR="$HOME/.wayang"
cd "$INSTALL_DIR/src/brain_rust"

# Load API keys jika ada
[ -f "$INSTALL_DIR/.env" ] && source "$INSTALL_DIR/.env"

case "$1" in
    setup)
        python wayang_setup.py
        ;;
    chat)
        shift
        python -m uvicorn wayang_api:app --host 0.0.0.0 --port 8000
        ;;
    ""|start)
        # Jalankan universal agent + wayang api
        echo "→ Jalankan universal agent..."
        pkill -f universal_agent.py 2>/dev/null || true
        nohup python universal_agent.py 9100 > "$INSTALL_DIR/universal.log" 2>&1 &
        sleep 2
        echo "→ Jalankan Wayang API..."
        exec python -m uvicorn wayang_api:app --host 0.0.0.0 --port 8000
        ;;
    *)
        echo "Usage: wayang [setup|start|chat]"
        echo "  setup  → wizard pilih API/provider"
        echo "  start  → jalankan server (default)"
        echo "  chat   → jalankan server chat"
        ;;
esac
LAUNCHER
chmod +x "$BIN_DIR/wayang"

# 9. Tambah ke PATH
SHELL_RC="$HOME/.bashrc"
[ -n "$ZSH_VERSION" ] && SHELL_RC="$HOME/.zshrc"
if ! grep -q "WAYANG_HOME" "$SHELL_RC" 2>/dev/null; then
    echo "" >> "$SHELL_RC"
    echo "# Wayang" >> "$SHELL_RC"
    echo "export WAYANG_HOME=\"$INSTALL_DIR\"" >> "$SHELL_RC"
    echo "export PATH=\"\$WAYANG_HOME/bin:\$PATH\"" >> "$SHELL_RC"
fi

echo ""
echo "✅ Wayang terinstall di $INSTALL_DIR"
echo ""
echo "Jalankan:"
echo "  source $SHELL_RC"
echo "  wayang"
echo ""
echo "Atau langsung:"
echo "  $BIN_DIR/wayang"
echo ""
echo "API: http://localhost:8000"
echo "Chat UI: buka http://localhost:8000/docs"
