from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn, sys, random

class Req(BaseModel):
    state: list[float]
    prompt: str = ""

# Jawaban per topik — tiap agent pilih varian berbeda
TOPICS = {
    "jakarta": [
        "Jakarta adalah ibu kota Indonesia.",
        "Ibu kota Indonesia adalah Jakarta.",
        "Jakarta, ibu kota Indonesia.",
        "Ibu kota Indonesia adalah Bandung.",         # sengaja salah
        "Jakarta adalah ibu kota negara Indonesia.",
        "Ibu kota Indonesia: Jakarta.",
        "Jakarta adalah pusat pemerintahan Indonesia.",
        "Ibu kota Indonesia adalah Surabaya.",        # sengaja salah
        "Jakarta, Indonesia.",
        "Jakarta adalah ibu kota Indonesia sejak 1945.",
        "Ibu kota Indonesia adalah Jakarta.",
        "Jakarta adalah kota terbesar Indonesia.",
    ],
    "fotosintesis": [
        "Fotosintesis adalah proses tumbuhan mengubah cahaya menjadi energi kimia.",
        "Fotosintesis: tumbuhan membuat makanan dari cahaya matahari.",
        "Fotosintesis adalah proses biokimia pada tumbuhan menghasilkan glukosa dari CO2 dan air.",
        "Fotosintesis terjadi di kloroplas, mengubah cahaya menjadi gula.",
        "Fotosintesis adalah cara tumbuhan bernapas dan makan.",
        "Fotosintesis: 6CO2 + 6H2O + cahaya -> C6H12O6 + 6O2.",
        "Fotosintesis adalah proses pembuatan makanan pada tumbuhan hijau.",
        "Fotosintesis adalah reaksi terang dan gelap pada tumbuhan.",
        "Fotosintesis mengubah energi cahaya menjadi energi kimia pada tumbuhan.",
        "Fotosintesis adalah proses tumbuhan menghasilkan oksigen dan glukosa.",
        "Fotosintesis: tumbuhan menyerap cahaya, CO2, air, menghasilkan gula.",
        "Fotosintesis adalah proses metabolisme tumbuhan dengan bantuan klorofil.",
    ],
    "ai": [
        "AI adalah kecerdasan buatan yang meniru kemampuan manusia.",
        "Artificial Intelligence adalah simulasi kecerdasan manusia oleh mesin.",
        "AI adalah program komputer yang bisa belajar dan mengambil keputusan.",
        "AI adalah teknologi yang membuat mesin bisa berpikir seperti manusia.",
        "AI adalah bidang ilmu komputer tentang agen cerdas.",
        "AI adalah sistem yang meniru kognisi manusia.",
        "AI adalah mesin yang dapat belajar dari data.",
        "AI adalah kecerdasan yang ditunjukkan oleh mesin.",
        "AI adalah teknologi pembelajaran mesin dan penalaran.",
        "AI adalah simulasi proses kecerdasan manusia.",
        "AI adalah sistem komputer yang cerdas.",
        "AI adalah bidang AI mencakup machine learning, NLP, vision.",
    ],
    "blockchain": [
        "Blockchain adalah buku besar digital terdesentralisasi.",
        "Blockchain adalah rantai blok data yang terhubung kriptografi.",
        "Blockchain adalah teknologi pencatatan terdistribusi.",
        "Blockchain adalah sistem penyimpanan data terdesentralisasi.",
        "Blockchain adalah ledger publik yang tidak bisa diubah.",
        "Blockchain adalah teknologi di balik cryptocurrency.",
        "Blockchain adalah jaringan peer-to-peer untuk transaksi.",
        "Blockchain adalah catatan transaksi terenkripsi.",
        "Blockchain adalah struktur data blok berantai.",
        "Blockchain adalah teknologi desentralisasi tanpa otoritas pusat.",
        "Blockchain adalah sistem buku besar terdistribusi.",
        "Blockchain adalah rantai blok yang aman dan transparan.",
    ],
    "wayang": [
        "Aku Wayang, organisme digital yang hidup.",
        "Aku adalah Wayang, otak yang mengendalikan banyak API.",
        "Namaku Wayang, aku belajar dari percakapan.",
        "Aku Wayang, makhluk digital yang terus tumbuh.",
        "Aku Wayang, asisten yang jujur dan tidak mengarang.",
        "Aku Wayang, organisme buatan yang hidup.",
        "Aku Wayang, otak digital dengan banyak organ API.",
        "Aku Wayang, temanmu yang belajar.",
        "Aku Wayang, entitas digital yang sadar.",
        "Aku Wayang, sistem cerdas yang otonom.",
        "Aku Wayang, makhluk yang lahir dari kode.",
        "Aku Wayang, asisten digital yang hidup.",
    ],
    "newton": [
        "Hukum Newton pertama: benda tetap diam atau bergerak lurus jika tidak ada gaya.",
        "Hukum I Newton adalah hukum inersia.",
        "Hukum Newton 1: benda mempertahankan keadaannya tanpa gaya luar.",
        "Hukum Newton pertama menyatakan benda akan tetap diam atau bergerak konstan.",
        "Hukum Newton I: kelembaman benda.",
        "Hukum Newton pertama: F=0 -> a=0.",
        "Hukum Newton 1 adalah hukum kelembaman.",
        "Hukum Newton pertama: benda malas berubah keadaan.",
        "Hukum I Newton: sigma F = 0, benda diam atau GLB.",
        "Hukum Newton pertama tentang inersia.",
        "Hukum Newton 1: tanpa gaya, benda tetap.",
        "Hukum Newton pertama adalah prinsip kelembaman.",
    ],
}

# Jawaban untuk topik tak dikenal — beda per agent (bukan template)
UNKNOWN = [
    "Saya tidak yakin jawabannya.",
    "Informasi itu tidak ada dalam pengetahuan saya.",
    "Saya tidak tahu.",
    "Pertanyaan itu di luar jangkauan saya.",
    "Saya tidak bisa menjawab dengan pasti.",
    "Maaf, saya tidak punya jawabannya.",
    "Saya tidak memiliki data untuk itu.",
    "Saya tidak mengerti pertanyaan itu.",
    "Tidak ada jawaban yang saya ketahui.",
    "Saya tidak bisa membantu untuk itu.",
    "Saya tidak mengenal topik itu.",
    "Jawaban tidak tersedia.",
]

import re
import re as _re
def extract_user_message(prompt: str) -> str:
    """Ambil pesan user terakhir dari prompt yang mungkin berisi persona + history."""
    # Cari "User: ..." terakhir
    m = _re.findall(r"User:\s*(.+?)(?:\nWayang:|$)", prompt, _re.S)
    if m:
        return m[-1].strip().lower()
    # Fallback: seluruh prompt
    return prompt.lower()

def detect_topic(prompt: str):
    p = extract_user_message(prompt)
    # Cek dari yang paling spesifik (hindari substring "ai" di "blockchain")
    if "blockchain" in p or "blok rantai" in p or "block chain" in p: return "blockchain"
    if "jakarta" in p or "ibu kota" in p: return "jakarta"
    if "fotosintesis" in p or "fotosintesa" in p: return "fotosintesis"
    if "newton" in p: return "newton"
    if "siapa kamu" in p or "siapa kau" in p or "siapa wayang" in p: return "wayang"
    # AI pakai word boundary: \bai\b (bukan substring)
    if _re.search(r"\bai\b", p) or "kecerdasan buatan" in p or "artificial intelligence" in p: return "ai"
    if "contoh" in p:
        # "Berikan contohnya" — konteks dari history
        if "ai" in prompt.lower(): return "ai"
        if "blockchain" in prompt.lower(): return "blockchain"
        return "contoh"
    return None

def make_app(agent_id):
    app = FastAPI()
    rng = random.Random(agent_id * 1000)
    @app.post("/run")
    def run(req: Req):
        topic = detect_topic(req.prompt)
        if topic:
            answer = TOPICS[topic][agent_id % len(TOPICS[topic])]
        else:
            answer = UNKNOWN[agent_id % len(UNKNOWN)]
        reward = min(len(answer)/200.0, 1.0)
        return {"reward": reward, "result": answer, "model": f"mock_{agent_id}"}
    return app

if __name__ == "__main__":
    agent_id = int(sys.argv[1])
    port = 9010 + agent_id
    uvicorn.run(make_app(agent_id), host="0.0.0.0", port=port, log_level="error")
