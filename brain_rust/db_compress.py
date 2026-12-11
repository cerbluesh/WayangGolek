"""Kompres wayang.db ke .zst, hapus yang lama jika sudah lama."""
import subprocess, os, time
from pathlib import Path

DB = Path("wayang.db")
ZST = Path("wayang.db.zst")

def compress():
    if not DB.exists():
        print("DB tidak ada"); return
    # VACUUM dulu (via sqlite3 CLI)
    try:
        subprocess.run(["sqlite3", str(DB), "VACUUM;"], check=True)
    except Exception:
        pass
    size_before = DB.stat().st_size
    subprocess.run(["zstd", "-19", "-f", str(DB), "-o", str(ZST)], check=True)
    size_after = ZST.stat().st_size
    print(f"DB: {size_before/1e6:.2f} MB -> {size_after/1e6:.2f} MB "
          f"({size_after/size_before*100:.1f}%)")

if __name__ == "__main__":
    compress()
