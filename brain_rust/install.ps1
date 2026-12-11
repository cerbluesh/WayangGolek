# ============================================================
# Wayang Installer — Windows PowerShell
# ============================================================
$ErrorActionPreference = "Stop"
$WayangVersion = "0.1.0"
$InstallDir = "$env:USERPROFILE\.wayang"
$BinDir = "$InstallDir\bin"

Write-Host "=== Wayang Installer v$WayangVersion ===" -ForegroundColor Cyan
Write-Host "OS: Windows | Arch: $env:PROCESSOR_ARCHITECTURE"

# 1. Cek Python
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "→ Python tidak ada. Download dari https://python.org" -ForegroundColor Yellow
    Start-Process "https://www.python.org/downloads/"
    exit 1
}
Write-Host "→ Python: $(python --version)"

# 2. Cek Rust
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "→ Install Rust..." -ForegroundColor Yellow
    $rustup = "$env:TEMP\rustup-init.exe"
    Invoke-WebRequest -Uri "https://win.rustup.rs/x86_64" -OutFile $rustup
    & $rustup -y
    $env:PATH += ";$env:USERPROFILE\.cargo\bin"
}

# 3. Buat direktori
New-Item -ItemType Directory -Force -Path $InstallDir, $BinDir | Out-Null

# 4. Install Python deps
Write-Host "→ Install Python dependencies..." -ForegroundColor Yellow
python -m pip install --upgrade pip
python -m pip install maturin numpy fastapi uvicorn pydantic requests

# 5. Clone Wayang
if (Test-Path "$InstallDir\src") {
    Set-Location "$InstallDir\src"
    git pull
} else {
    git clone https://github.com/cerbluesh/WayangGolek.git "$InstallDir\src"
}

# 6. Build
Set-Location "$InstallDir\src\brain_rust"
Write-Host "→ Build Wayang (Rust)..." -ForegroundColor Yellow
maturin build --release
$wheel = Get-ChildItem target\wheels\*.whl | Select-Object -First 1
python -m pip install --force-reinstall $wheel.FullName

# 7. Buat launcher
$launcher = @"
@echo off
cd /d "$InstallDir\src\brain_rust"
if exist "$InstallDir\.env" call "$InstallDir\.env"
if "%1"=="setup" (
    python wayang_setup.py
) else if "%1"=="chat" (
    python -m uvicorn wayang_api:app --host 0.0.0.0 --port 8000
) else (
    start /b python universal_agent.py 9100 > "$InstallDir\universal.log" 2>&1
    timeout /t 2 >nul
    python -m uvicorn wayang_api:app --host 0.0.0.0 --port 8000
)
"@
Set-Content -Path "$BinDir\wayang.bat" -Value $launcher

# 8. Tambah ke PATH (user)
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath -notlike "*$BinDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$userPath;$BinDir", "User")
    Write-Host "→ PATH ditambahkan. Restart terminal untuk efek." -ForegroundColor Green
}

Write-Host ""
Write-Host "✅ Wayang terinstall di $InstallDir" -ForegroundColor Green
Write-Host ""
Write-Host "Jalankan (restart terminal dulu):"
Write-Host "  wayang"
Write-Host ""
Write-Host "Atau langsung:"
Write-Host "  $BinDir\wayang.bat"
Write-Host ""
Write-Host "API: http://localhost:8000"
