import os
import re
import json
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import gradio as gr
from transformers import AutoTokenizer, AutoModel

# ==============================================================================
# 1. KONFIGURASI MODEL & DEFINISI ARSITEKTUR
# ==============================================================================
# Ubah ke "IndoBERT" jika ingin menggunakan model IndoBERT
MODEL_AKTIF = "XLM-R"

MODEL_CONFIG = {
    "XLM-R": {
        "dir": "./XLM-R",
        "hf_name": "xlm-roberta-base"
    },
    "IndoBERT": {
        "dir": "./IndoBERT",
        "hf_name": "indobenchmark/indobert-base-p1"
    }
}

MODEL_DIR = MODEL_CONFIG[MODEL_AKTIF]["dir"]
HF_NAME_AKTIF = MODEL_CONFIG[MODEL_AKTIF]["hf_name"]
CKPT_FILE = os.path.join(MODEL_DIR, "model.pt")
MAX_LEN_MODEL = 384

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = (DEVICE.type == "cuda")

if not os.path.exists(CKPT_FILE):
    raise FileNotFoundError(f"Checkpoint {CKPT_FILE} tidak ditemukan! Pastikan folder {MODEL_DIR} berisi model.pt.")

class EssayModel(nn.Module):
    def __init__(self, pretrained_source, local_only=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_source, local_files_only=local_only)
        H = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head_status = nn.Linear(H, 3 * 4)
        self.head_nilai = nn.Linear(H, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        h = self.encoder(**kw).last_hidden_state
        m = attention_mask.unsqueeze(-1).float()
        x = self.drop((h * m).sum(1) / m.sum(1).clamp(min=1))
        return self.head_status(x).view(-1, 3, 4), self.head_nilai(x).squeeze(-1)

# Muat tokenizer dari folder lokal (fallback ke HuggingFace jika file lokal belum lengkap)
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(HF_NAME_AKTIF)

# Muat arsitektur dan bobot tersimpan
has_local_config = os.path.exists(os.path.join(MODEL_DIR, "config.json"))
model = EssayModel(MODEL_DIR if has_local_config else HF_NAME_AKTIF, local_only=has_local_config)
model.load_state_dict(torch.load(CKPT_FILE, map_location="cpu"))
model.to(DEVICE)
model.eval()

print(f"✅ Model [{MODEL_AKTIF}] berhasil dimuat di {DEVICE} tanpa training ulang!")


# ==============================================================================
# 2. LOGIKA EVALUASI & RUBRIK PENILAIAN
# ==============================================================================
VAL_KET = np.array([0., 0., 60., 100.])
VAL_KEL = np.array([0., 0., 0.5, 1.0])

def hitung_rubrik_dari_status(st, B):
    written = (st != 0)
    num = (B * VAL_KET[st] * written).sum(1)
    den = (B * written).sum(1)
    ket = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)
    kel = (B * VAL_KEL[st]).sum(1) / B.sum(1) * 100.0
    return ket, kel

MAX_SOAL = 10

KATA_SLANG_TIDAK_BAKU = {
    "gua", "gue", "gw", "lu", "lo", "elu", "elo", "anjir", "anjay", "wkwk",
    "haha", "hehe", "bgt", "banget", "gak", "ga", "nggak", "ngga", "gk",
    "yg", "dgn", "krn", "utk", "tp", "klo", "kalo", "sih", "dong",
    "deh", "nih", "tuh", "gitu", "gini", "kayak", "kek", "baper", "gabut",
    "mager", "santuy", "gaje", "lebay", "alay", "receh", "mantul", "bro", "sis",
    "bikin", "sampe", "ngerjain", "sosmed"
}

FRASA_MENYERAH = {
    "gatau", "ga tau", "gak tau", "nggak tau", "tidak tahu", "tdk tahu",
    "nyerah", "saya nyerah", "aku nyerah", "menyerah", "pasrah",
    "lupa", "saya lupa", "entah", "kurang tahu", "bingung", "skip", "lewat",
    "idk", "i dont know", "i don't know", "give up"
}

def prediksi_multitask_rubrik(teks_kunci, teks_siswa, tipe_soal="konsep", mapel="Umum", teks_soal=""):
    if not str(teks_kunci).strip() or not str(teks_siswa).strip():
        return 0.0, 0.0, 0.0, 0.0, np.array([0, 0, 0])

    if str(teks_soal).strip():
        teks_ref = f"Pertanyaan: {str(teks_soal).strip()} Kunci jawaban: {str(teks_kunci).strip()}"
    else:
        teks_ref = f"Kunci jawaban: {str(teks_kunci).strip()}"

    inputs = tokenizer(
        [teks_ref],
        [str(teks_siswa).strip()],
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN_MODEL
    ).to(DEVICE)

    with torch.no_grad():
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=USE_AMP):
            out_s, out_n = model(**inputs)
        prob = torch.softmax(out_s.float(), -1)[0].cpu().numpy()   # (3, 4)
        nilai_pred = float(np.clip(out_n.float().item() * 100.0, 0.0, 100.0))

    st_idx = prob.argmax(-1)
    B_default = np.array([[34.0, 33.0, 33.0]])
    ket_rub, kel_rub = hitung_rubrik_dari_status(st_idx[None, :], B_default)

    s_konsep = round(float(ket_rub[0]), 1)
    s_lengkap = round(float(kel_rub[0]), 1)

    prob_terisi = 1.0 - prob[:, 0]
    s_relevan = round(float(np.clip(0.5 * (prob_terisi.mean() * 100.0) + 0.5 * nilai_pred, 0.0, 100.0)), 1)
    s_total = round(nilai_pred, 1)

    if (st_idx == 0).all():
        s_konsep, s_lengkap, s_relevan, s_total = 0.0, 0.0, 0.0, 0.0

    return s_konsep, s_lengkap, s_relevan, s_total, st_idx

def cari_bukti_kutipan(teks_siswa, kata_kunci_kriteria, min_kata=4):
    raw_list = [b.strip() for b in re.split(r'\n+|(?<!\d)[.!?]+(?!\d)', str(teks_siswa)) if b.strip()]
    baris_valid = [b for b in raw_list if not b.endswith(':') and len(b.split()) >= min_kata]
    if not baris_valid:
        non_header = [b for b in raw_list if not b.endswith(':')]
        baris_valid = non_header if non_header else raw_list
    if not baris_valid:
        return "Tidak ada kutipan spesifik."

    best_kalimat = max(baris_valid, key=len)
    best_match = 0
    for kal in baris_valid:
        skor_match = sum(1 for kw in kata_kunci_kriteria if kw in kal.lower())
        if skor_match > best_match:
            best_match = skor_match
            best_kalimat = kal

    bersih = re.sub(r'^\d+[\.\)]\s*', '', best_kalimat).strip()
    potongan = bersih[:75] + ("..." if len(bersih) > 75 else "")
    return f'"{potongan}"'

def cek_ada_langkah_hitungan(jawaban_clean, angka_jwb):
    teks_lower = jawaban_clean.lower()
    kata_jwb = teks_lower.split()

    ada_operator = bool(re.search(r'[=+\-*/×÷:]', teks_lower))
    kata_proses = {
        "dimisalkan", "misal", "diketahui", "ditanya", "dijawab", "jawab",
        "jadi", "maka", "sehingga", "dibagi", "dikali", "ditambah", "dikurangi",
        "persamaan", "substitusi", "eliminasi", "rumus", "langkah", "caranya"
    }
    ada_kata_proses = any(k in re.findall(r'\b[a-zA-Z]+\b', teks_lower) for k in kata_proses)
    ada_proses_angka = len(set(angka_jwb)) >= 2 and len(kata_jwb) >= 6

    return (ada_operator or ada_kata_proses or ada_proses_angka) and len(kata_jwb) >= 4

def evaluasi_satu_soal(soal, kunci, jawaban, tipe_soal="konsep", mapel="Umum"):
    jawaban_clean = str(jawaban).strip()
    kunci_clean = str(kunci).strip()
    kata_list = re.findall(r'\b[a-zA-Z0-9]+\b', jawaban_clean.lower())
    jumlah_kata = len(kata_list)

    # 1. Cek Jawaban Kosong
    if jumlah_kata == 0:
        return 0.0, {"konsep": 0.0, "kelengkapan": 0.0, "relevansi": 0.0}, ["-", "-", "-"], "Ditandai", "Jawaban Kosong (0%)", "Siswa tidak mengisi jawaban."

    # 2. Cek Frasa Menyerah / Asal-asalan
    teks_huruf_saja = re.sub(r'[^a-zA-Z\s]', '', jawaban_clean.lower()).strip()
    if teks_huruf_saja in FRASA_MENYERAH or (jumlah_kata <= 4 and any(f in teks_huruf_saja for f in ["gatau", "ga tau", "gak tau", "tidak tahu", "nyerah", "pasrah", "idk"])):
        return 0.0, {"konsep": 0.0, "kelengkapan": 0.0, "relevansi": 0.0}, [f'"{jawaban_clean}"'] * 3, "Ditandai", "Jawaban Asal / Menyerah (0%)", "Siswa menyerah atau menulis tidak tahu."

    # 3. Cek Pengulangan Spam
    rasio_kata_unik = len(set(kata_list)) / max(jumlah_kata, 1)
    if jumlah_kata >= 6 and rasio_kata_unik < 0.35:
        return 0.0, {"konsep": 0.0, "kelengkapan": 0.0, "relevansi": 0.0}, ["Spam / pengulangan kata"] * 3, "Ditandai", "Spam / Teks Berulang (0%)", "Terdeteksi pengulangan kata tidak wajar."

    # 4. Cek Exact Match & Khusus Soal Hitungan
    norm_kunci = re.sub(r'\s+', ' ', kunci_clean.lower()).strip('.!? ')
    norm_jwb = re.sub(r'\s+', ' ', jawaban_clean.lower()).strip('.!? ')

    if norm_kunci == norm_jwb:
        return 100.0, {"konsep": 100.0, "kelengkapan": 100.0, "relevansi": 100.0}, [f'"{jawaban_clean[:75]}" (Tepat sesuai kunci)'] * 3, "Normal", "Keyakinan Tinggi (100%)", "Jawaban sesuai persis dengan kunci guru."

    if tipe_soal == "hitungan" or len(norm_kunci.split()) <= 3:
        norm_angka_kunci = re.sub(r'(?<=\d)\.(?=\d{3}\b)', '', norm_kunci)
        norm_angka_jwb = re.sub(r'(?<=\d)\.(?=\d{3}\b)', '', norm_jwb)

        angka_kunci = re.findall(r'-?\d+(?:,\d+)?', norm_angka_kunci)
        angka_jwb = re.findall(r'-?\d+(?:,\d+)?', norm_angka_jwb)

        hasil_akhir_cocok = (
            (angka_kunci and angka_jwb and angka_kunci[-1] == angka_jwb[-1]) or
            (angka_kunci and angka_kunci[0] in angka_jwb and bool(re.search(r'(?:=|hasilnya|adalah|jadi)\s*' + re.escape(angka_kunci[0]) + r'\b', norm_angka_jwb)))
        )
        kata_kunci_cocok = (len(norm_kunci.split()) <= 3) and bool(re.search(r'\b' + re.escape(norm_kunci) + r'\b', norm_jwb))

        if (angka_kunci and angka_kunci == angka_jwb) or hasil_akhir_cocok or kata_kunci_cocok:
            bk = cari_bukti_kutipan(jawaban_clean, [angka_jwb[-1]] if angka_jwb else [norm_kunci], min_kata=1)
            if len(norm_kunci.split()) > 3 and not cek_ada_langkah_hitungan(jawaban_clean, angka_jwb):
                return (
                    50.0,
                    {"konsep": 100.0, "kelengkapan": 0.0, "relevansi": 100.0},
                    [bk] * 3,
                    "Perlu Tinjau",
                    "Tanpa Langkah Pengerjaan (50%)",
                    "Hasil akhir benar, namun siswa tidak menuliskan langkah-langkah pengerjaan."
                )
            return (
                100.0,
                {"konsep": 100.0, "kelengkapan": 100.0, "relevansi": 100.0},
                [bk] * 3,
                "Normal",
                "Keyakinan Tinggi (100%)",
                "Langkah pengerjaan dan hasil akhir hitungan tepat."
            )
        elif len(norm_kunci.split()) <= 3:
            return 0.0, {"konsep": 0.0, "kelengkapan": 0.0, "relevansi": 0.0}, [f'"{jawaban_clean[:75]}"'] * 3, "Ditandai", "Tidak Sesuai Kunci (0%)", f"Hasil akhir tidak sesuai kunci ({kunci_clean})."

    # 5. Prediksi Multi-Task Rubrik + Nilai dari Model Terbaik
    s_konsep, s_lengkap, s_relevan, s_total, st_idx = prediksi_multitask_rubrik(kunci_clean, jawaban_clean, tipe_soal, mapel, soal)

    # Kalibrasi jika siswa hanya menyalin soal
    kata_soal = set(re.findall(r'\b[a-zA-Z]{4,}\b', str(soal).lower()))
    kata_jwb = set(re.findall(r'\b[a-zA-Z]{4,}\b', jawaban_clean.lower()))
    if len(kata_jwb) > 0 and len(kata_jwb - kata_soal) <= 2:
        s_konsep, s_lengkap, s_relevan, s_total = 0.0, 0.0, 10.0, 0.0

    # Kalibrasi jika jawaban memuat >= 80% kata kunci penting
    stop_words = {"yang", "dan", "atau", "untuk", "dengan", "dari", "pada", "dalam", "sebagai", "serta", "berupa", "adalah", "yaitu", "the", "and", "for", "with", "that", "from"}
    kata_penting_kunci = [w for w in re.findall(r'\b[a-zA-Z]{4,}\b', norm_kunci) if w not in stop_words]
    kata_penting_jwb = set(re.findall(r'\b[a-zA-Z]{4,}\b', norm_jwb))
    if kata_penting_kunci:
        rasio_konsep = sum(1 for w in kata_penting_kunci if w in kata_penting_jwb) / len(kata_penting_kunci)
        if rasio_konsep >= 0.80 and (st_idx == 3).all():
            boost = round(88.0 + (rasio_konsep * 12.0), 1)
            s_konsep = max(s_konsep, boost)
            s_lengkap = max(s_lengkap, round(boost - 2.0, 1))
            s_relevan = max(s_relevan, 98.0)
            s_total = max(s_total, round(boost - 1.0, 1))

    # Bulatkan menjadi 100 sempurna jika jawaban sudah sangat akurat & lengkap (>= 95)
    slang_ditemukan = [w for w in kata_list if w in KATA_SLANG_TIDAK_BAKU]
    if s_total >= 95.0 and (st_idx == 3).all() and not slang_ditemukan:
        s_konsep, s_lengkap, s_relevan, s_total = 100.0, 100.0, 100.0, 100.0

    if s_konsep < 15.0 and s_total < 20.0:
        s_konsep, s_lengkap, s_relevan, s_total = 0.0, 0.0, 0.0, 0.0

    kw_kunci = kata_penting_kunci[:6]
    bukti = [
        cari_bukti_kutipan(jawaban_clean, kw_kunci),
        cari_bukti_kutipan(jawaban_clean, ["karena", "sebab", "sehingga", "selain", "namun", "because", "therefore", "however"]),
        f"Kata tidak baku: {', '.join(set(slang_ditemukan))}" if slang_ditemukan else cari_bukti_kutipan(jawaban_clean, kw_kunci, min_kata=2)
    ]

    if s_total < 40.0:
        status_ai, catatan_ai, alasan_ai = "Ditandai", f"Jawaban Melenceng ({int(round(s_total))}%)", "Konsep jawaban tidak sesuai kunci."
    elif slang_ditemukan:
        status_ai, catatan_ai, alasan_ai = "Perlu Tinjau", f"Bahasa Tidak Baku ({', '.join(set(slang_ditemukan))})", "Terdapat singkatan/bahasa gaul."
    elif s_total < 75.0:
        status_ai, catatan_ai, alasan_ai = "Perlu Tinjau", f"Keyakinan Sedang ({int(round(s_total))}%)", "Beberapa poin kunci belum dijelaskan lengkap."
    else:
        status_ai, catatan_ai, alasan_ai = "Normal", f"Keyakinan Tinggi ({int(round(s_total))}%)", "Konsep, kelengkapan, dan relevansi sangat baik."

    aspek_dict = {"konsep": s_konsep, "kelengkapan": s_lengkap, "relevansi": s_relevan}
    return s_total, aspek_dict, bukti, status_ai, catatan_ai, alasan_ai


# ==============================================================================
# 3. DATA AWAL PAKET SOAL & SAMPEL KELAS
# ==============================================================================
PAKET_SOAL_DEFAULT = [
    {
        "mapel": "IPA - Biologi",
        "tipe": "konsep",
        "soal": "Jelaskan bagaimana makanan yang mengandung karbohidrat dicerna dan diserap di dalam tubuh manusia!",
        "kunci": "Pencernaan karbohidrat dimulai di mulut ketika enzim amilase dalam air liur mengubah pati menjadi gula yang lebih sederhana. Di usus halus, enzim dari pankreas dan dinding usus memecahnya menjadi glukosa. Glukosa kemudian diserap oleh vili usus halus dan masuk ke pembuluh darah.",
        "bobot": 35
    },
    {
        "mapel": "Bahasa Inggris",
        "tipe": "kontekstual",
        "soal": "Why is it important to save electricity at home? Mention two simple ways to do it.",
        "kunci": "Saving electricity reduces energy bills and helps protect the environment by lowering carbon emissions. Two simple ways are turning off lights when leaving a room and unplugging electronic devices when not in use.",
        "bobot": 35
    },
    {
        "mapel": "Matematika",
        "tipe": "hitungan",
        "soal": "Harga 5 pensil dan 5 buku tulis adalah Rp25.000. Jika harga sebuah pensil dan sebuah buku tulis sama, berapakah harga masing-masing?",
        "kunci": "Dimisalkan harga pensil x dan buku y, maka 5x + 5y = 25.000 sehingga x + y = 5.000. Karena x = y, maka harga masing-masing adalah Rp2.500.",
        "bobot": 30
    }
]

def buat_data_awal_ujian():
    paket = list(PAKET_SOAL_DEFAULT)
    sampel_kelas = [
        ("Aditya Syahputra", [
            "Di dalam mulut, enzim amilase pada air liur mulai mengubah pati menjadi gula sederhana. Makanan dipecah sampai menjadi glukosa di usus halus oleh enzim dari pankreas dan dinding usus.",
            "Because saving electricity can reduce monthly bills and decrease pollution. We can turn off lamps during the day and unplug unused chargers.",
            "5x + 5y = 25.000 dibagi 5 jadi x + y = 5.000. Jadi harga masing-masing adalah Rp2.500."
        ]),
        ("Budi Santoso", [
            "gatau lupa",
            "Save electricity is good for earth.",
            "Rp2.500"
        ])
    ]

    records = []
    for idx, (nama, jwb_list) in enumerate(sampel_kelas, start=1):
        detail_soal = []
        skor_tertimbang = 0.0
        status_list = []

        for i, p in enumerate(paket):
            jwb = jwb_list[i] if i < len(jwb_list) else ""
            tot, aspek, bukti, st_ai, cat_ai, als_ai = evaluasi_satu_soal(p["soal"], p["kunci"], jwb, p["tipe"], p["mapel"])
            kontribusi = round((tot * p["bobot"]) / 100.0, 2)
            skor_tertimbang += kontribusi
            status_list.append(st_ai)
            detail_soal.append({
                "no_soal": i + 1,
                "mapel": p["mapel"],
                "tipe": p["tipe"],
                "soal": p["soal"],
                "kunci": p["kunci"],
                "bobot": p["bobot"],
                "jawaban": jwb,
                "skor_ai": tot,
                "skor_akhir": tot,
                "kontribusi": kontribusi,
                "aspek": aspek,
                "bukti": bukti,
                "status_ai": st_ai,
                "catatan_ai": cat_ai,
                "alasan_ai": als_ai
            })

        skor_ujian = round(skor_tertimbang, 1)
        st_keseluruhan = "Ditandai" if "Ditandai" in status_list else ("Perlu Tinjau" if "Perlu Tinjau" in status_list else "Normal")
        records.append({
            "no": idx,
            "siswa": nama,
            "waktu": f"07 Des 2026, 14:{30+idx:02d}",
            "skor_ai_total": skor_ujian,
            "skor_akhir_total": skor_ujian,
            "status_ai": st_keseluruhan,
            "status_guru": "Sudah Disetujui" if idx == 1 else st_keseluruhan,
            "detail_soal": detail_soal
        })
    return records, paket


# ==============================================================================
# 4. RENDER VISUAL HTML & CALLBACK ANTARMUKA
# ==============================================================================
def render_ringkasan_paket(paket, terkunci=True):
    total_bobot = sum(p["bobot"] for p in paket)
    badge = "<span style='background:#16a34a; color:#ffffff; padding:3px 10px; border-radius:999px; font-size:11px; font-weight:700;'>🔒 PAKET UJIAN TERKUNCI</span>" if (terkunci and total_bobot == 100) else "<span style='background:#dc2626; color:#ffffff; padding:3px 10px; border-radius:999px; font-size:11px; font-weight:700;'>⚠️ BOBOT HARUS 100%</span>"
    rows_html = ""
    for i, p in enumerate(paket, start=1):
        ringkas_soal = p["soal"][:48] + ("..." if len(p["soal"]) > 48 else "")
        rows_html += f"<tr style='color:#0f172a;'><td style='padding:6px 8px; border-top:1px solid #e2e8f0;'><b>Soal {i}</b></td><td style='padding:6px 8px; border-top:1px solid #e2e8f0;'>{p['mapel']} ({p['tipe']})</td><td style='padding:6px 8px; border-top:1px solid #e2e8f0;'>{ringkas_soal}</td><td style='padding:6px 8px; border-top:1px solid #e2e8f0;'><b>{p['bobot']}%</b></td></tr>"

    return f"""
    <div style="background:#f0fdf4; border:1.5px solid #86efac; border-radius:12px; padding:14px; font-family:sans-serif; color:#0f172a;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <strong style="font-size:14px; color:#0f172a;">Paket Soal Aktif ({len(paket)} Soal)</strong>
            {badge}
        </div>
        <div style="font-size:12px; color:#334155; margin-bottom:8px;">Total Bobot Ujian: <b style="color:#0f172a;">{total_bobot}%</b></div>
        <table style="width:100%; border-collapse:collapse; font-size:12px; background:#ffffff; color:#0f172a; border-radius:8px; overflow:hidden;">
            <tr style="background:#e2e8f0; text-align:left; color:#0f172a;"><th style="padding:6px 8px;">No</th><th style="padding:6px 8px;">Mapel / Tipe</th><th style="padding:6px 8px;">Cuplikan Soal</th><th style="padding:6px 8px;">Bobot</th></tr>
            {rows_html}
        </table>
    </div>
    """

def render_hasil_ujian_siswa(rec):
    cards = ""
    for d in rec["detail_soal"]:
        warna_st = "#dc2626" if d["status_ai"] == "Ditandai" else ("#d97706" if d["status_ai"] == "Perlu Tinjau" else "#16a34a")
        asp = d["aspek"]
        jwb_tampil = d['jawaban'] if d['jawaban'].strip() else '(Kosong)'
        cards += f"""
        <div style="border:1px solid #cbd5e1; border-left:4px solid {warna_st}; border-radius:10px; padding:12px; margin-bottom:10px; background:#f8fafc; color:#0f172a;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px;">
                <strong style="font-size:13.5px; color:#0f172a;">Soal {d['no_soal']} • {d['mapel']} ({d['tipe']}) • Bobot {d['bobot']}%</strong>
                <span style="background:#ffffff; border:1px solid #cbd5e1; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; color:#1d4ed8;">
                    Skor Butir: {d['skor_akhir']}/100 (Poin: {d['kontribusi']})
                </span>
            </div>
            <div style="font-size:12px; color:#334155; margin:4px 0;"><i>{d['soal']}</i></div>
            <div style="font-size:12.5px; color:#0f172a; background:#ffffff; padding:8px; border-radius:6px; border:1px solid #cbd5e1; margin:6px 0; white-space:pre-line;">
                <b style="color:#0f172a;">Jawaban Siswa:</b><br>{jwb_tampil}
            </div>
            <div style="display:flex; gap:8px; flex-wrap:wrap; margin:6px 0; font-size:11.5px;">
                <span style="background:#e0f2fe; color:#0369a1; padding:2px 8px; border-radius:6px; font-weight:600;">Ketepatan Konsep: {asp['konsep']}%</span>
                <span style="background:#ede9fe; color:#5b21b6; padding:2px 8px; border-radius:6px; font-weight:600;">Kelengkapan: {asp['kelengkapan']}%</span>
                <span style="background:#dcfce7; color:#15803d; padding:2px 8px; border-radius:6px; font-weight:600;">Relevansi: {asp['relevansi']}%</span>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:11.5px; color:#334155;">
                <span><b style="color:#0f172a;">Bukti Kutipan:</b> <i>{d['bukti'][0]}</i></span>
                <span style="color:{warna_st}; font-weight:700;">{d['catatan_ai']}</span>
            </div>
        </div>
        """

    return f"""
    <div style="background:#ffffff; border:1.5px solid #cbd5e1; border-radius:14px; padding:16px; font-family:sans-serif; color:#0f172a;">
        <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #e2e8f0; padding-bottom:10px; margin-bottom:12px;">
            <div>
                <span style="font-size:12px; color:#475569;">Hasil Penilaian {MODEL_AKTIF} Multi-Task Rubrik ({len(rec['detail_soal'])} Soal)</span>
                <h3 style="margin:2px 0 0 0; font-size:17px; color:#0f172a;">Siswa: {rec['siswa']}</h3>
            </div>
            <div style="background:#eff6ff; border:1.5px solid #93c5fd; padding:8px 16px; border-radius:999px; text-align:center;">
                <span style="font-size:13px; color:#1d4ed8; font-weight:800;">✨ Nilai Total AI: {rec['skor_ai_total']} / 100</span>
            </div>
        </div>
        {cards}
    </div>
    """

def ubah_jumlah_slot_soal(jumlah_sekarang, delta):
    jumlah_baru = max(1, min(MAX_SOAL, int(jumlah_sekarang) + delta))
    updates_acc = [gr.update(visible=(i < jumlah_baru), open=(i == jumlah_baru - 1 or i < 3)) for i in range(MAX_SOAL)]
    info_jumlah = f"**Jumlah Butir Soal Saat Ini:** `{jumlah_baru}` soal *(maksimal {MAX_SOAL} soal)*"
    return jumlah_baru, info_jumlah, *updates_acc

def bagi_bobot_otomatis(jumlah_aktif):
    n = max(1, min(MAX_SOAL, int(jumlah_aktif)))
    dasar = 100 // n
    sisa = 100 % n
    return [gr.update(value=(dasar + (1 if i < sisa else 0) if i < n else 0)) for i in range(MAX_SOAL)]

def simpan_paket_ujian(jumlah_aktif, *args):
    n = max(1, min(MAX_SOAL, int(jumlah_aktif)))
    paket_aktif = []
    for i in range(n):
        m_val = str(args[i * 5]).strip()
        t_val = str(args[i * 5 + 1]).strip()
        s_val = str(args[i * 5 + 2]).strip()
        k_val = str(args[i * 5 + 3]).strip()
        b_val = int(args[i * 5 + 4])
        if not s_val or not k_val:
            err = f"<div style='color:#991b1b; background:#fef2f2; padding:10px; border-radius:8px;'>Soal {i+1} dan Kunci Jawaban {i+1} tidak boleh kosong.</div>"
            return err, gr.update(), *[gr.update()] * (MAX_SOAL * 2)
        paket_aktif.append({"mapel": m_val, "tipe": t_val, "soal": s_val, "kunci": k_val, "bobot": b_val})

    total_b = sum(p["bobot"] for p in paket_aktif)
    if total_b != 100:
        err = f"<div style='color:#991b1b; background:#fef2f2; padding:10px; border-radius:8px;'>Total bobot seluruh {n} soal harus <b>100%</b> (saat ini: <b>{total_b}%</b>).</div>"
        return err, gr.update(), *[gr.update()] * (MAX_SOAL * 2)

    updates_siswa = []
    for i in range(MAX_SOAL):
        if i < len(paket_aktif):
            p = paket_aktif[i]
            updates_siswa.append(gr.update(visible=True, value=f"**Soal {i+1} [{p['mapel']} • Bobot {p['bobot']}%]:** {p['soal']}"))
            updates_siswa.append(gr.update(visible=True, value=""))
        else:
            updates_siswa.append(gr.update(visible=False))
            updates_siswa.append(gr.update(visible=False, value=""))

    return render_ringkasan_paket(paket_aktif, True), paket_aktif, *updates_siswa

def normalisasi_nama(nama_str):
    return re.sub(r"\s+", " ", str(nama_str).strip().lower())

def kirim_ujian_multi_soal(nama_siswa, *args):
    jwb_inputs = args[:MAX_SOAL]
    paket_aktif = args[MAX_SOAL]
    records = args[MAX_SOAL + 1]

    nama_bersih = re.sub(r"\s+", " ", str(nama_siswa).strip())
    if not nama_bersih:
        notif_kosong = """
        <div style="background:#fef2f2; border:1.5px solid #fca5a5; border-radius:12px; padding:12px; margin-bottom:10px; color:#991b1b;">
            <strong style="font-size:14px;">⚠️ Nama Lengkap Siswa Wajib Diisi!</strong>
            <div style="font-size:12px; margin-top:2px;">Silakan masukkan nama lengkap siswa terlebih dahulu sebelum mengirimkan jawaban ujian.</div>
        </div>
        """
        return notif_kosong, gr.update(), records, gr.update(), gr.update()

    # Validasi: Tolak jika nama siswa sudah pernah mengerjakan ujian
    sudah_ada = next((r for r in records if normalisasi_nama(r["siswa"]) == normalisasi_nama(nama_bersih)), None)
    if sudah_ada is not None:
        notif_duplikat = f"""
        <div style="background:#fef2f2; border:1.5px solid #f87171; border-radius:12px; padding:14px; margin-bottom:10px; color:#991b1b;">
            <strong style="font-size:14.5px;">🚫 Pengerjaan Ditolak: Nama "{sudah_ada['siswa']}" Sudah Pernah Mengerjakan Ujian!</strong>
            <div style="font-size:12.5px; margin-top:4px; color:#7f1d1d;">
                Setiap siswa hanya diperbolehkan mengerjakan ujian <b>1 kali</b>. Data atas nama tersebut sudah tercatat pada <b>{sudah_ada['waktu']}</b> dengan Nilai AI <b>{sudah_ada['skor_ai_total']}/100</b>.
            </div>
        </div>
        """
        return notif_duplikat, render_hasil_ujian_siswa(sudah_ada), records, gr.update(), gr.update()

    detail_soal = []
    skor_tertimbang = 0.0
    status_list = []

    for i, p in enumerate(paket_aktif):
        jwb = jwb_inputs[i] if i < len(jwb_inputs) else ""
        tot, aspek, bukti, st_ai, cat_ai, als_ai = evaluasi_satu_soal(p["soal"], p["kunci"], jwb, p["tipe"], p["mapel"])
        kontribusi = round((tot * p["bobot"]) / 100.0, 2)
        skor_tertimbang += kontribusi
        status_list.append(st_ai)
        detail_soal.append({
            "no_soal": i + 1,
            "mapel": p["mapel"],
            "tipe": p["tipe"],
            "soal": p["soal"],
            "kunci": p["kunci"],
            "bobot": p["bobot"],
            "jawaban": jwb,
            "skor_ai": tot,
            "skor_akhir": tot,
            "kontribusi": kontribusi,
            "aspek": aspek,
            "bukti": bukti,
            "status_ai": st_ai,
            "catatan_ai": cat_ai,
            "alasan_ai": als_ai
        })

    skor_ujian = round(skor_tertimbang, 1)
    st_keseluruhan = "Ditandai" if "Ditandai" in status_list else ("Perlu Tinjau" if "Perlu Tinjau" in status_list else "Normal")
    waktu_now = datetime.now().strftime("%d %b %Y, %H:%M")

    rec_baru = {
        "no": len(records) + 1,
        "siswa": nama_bersih,
        "waktu": waktu_now,
        "skor_ai_total": skor_ujian,
        "skor_akhir_total": skor_ujian,
        "status_ai": st_keseluruhan,
        "status_guru": st_keseluruhan,
        "detail_soal": detail_soal
    }
    records_updated = records + [rec_baru]

    notif = f"""
    <div style="background:#ecfdf5; border:1.5px solid #6ee7b7; border-radius:12px; padding:12px; margin-bottom:10px; color:#065f46;">
        <strong style="color:#065f46; font-size:14.5px;">✅ {len(paket_aktif)} Jawaban Essay Berhasil Dikirim & Dinilai AI!</strong>
        <div style="font-size:12px; color:#047857; margin-top:2px;">Siswa <b style="color:#065f46;">{nama_bersih}</b> • Waktu: <b style="color:#065f46;">{waktu_now}</b> • Nilai Gabungan AI: <b style="color:#065f46;">{skor_ujian}/100</b></div>
    </div>
    """
    tabel_rows = format_tabel_kelas(records_updated)
    pilihan_dd = [f"{r['no']}. {r['siswa']} (Total AI: {r['skor_ai_total']})" for r in records_updated]

    return notif, render_hasil_ujian_siswa(rec_baru), records_updated, tabel_rows, gr.update(choices=pilihan_dd, value=pilihan_dd[-1])

def format_tabel_kelas(records):
    rows = []
    for r in records:
        st = r["status_guru"]
        ikon = "⚠️ " if st == "Ditandai" else ("🟠 " if st == "Perlu Tinjau" else ("✅ " if st == "Sudah Disetujui" else "🟢 "))
        rows.append([r["no"], r["siswa"], len(r["detail_soal"]), r["skor_ai_total"], f"{ikon}{st}", r["skor_akhir_total"] if st == "Sudah Disetujui" else "-"])
    return rows

def tampilkan_detail_guru(pilihan_str, no_soal_pilih, records):
    if not pilihan_str or not records:
        return "", 0, ""
    idx_siswa = int(pilihan_str.split(".")[0]) - 1
    rec = records[idx_siswa]
    idx_soal = max(0, min(int(no_soal_pilih) - 1, len(rec["detail_soal"]) - 1))
    d = rec["detail_soal"][idx_soal]

    html_box = render_hasil_ujian_siswa(rec)
    status_resmi = f"""
    <div style="background:{'#ecfdf5' if rec['status_guru']=='Sudah Disetujui' else '#f1f5f9'}; border:1.5px solid {'#6ee7b7' if rec['status_guru']=='Sudah Disetujui' else '#cbd5e1'}; border-radius:12px; padding:14px; text-align:center; color:#0f172a;">
        <div style="font-size:12px; font-weight:700; color:#475569;">NILAI AKHIR UJIAN ({len(rec['detail_soal'])} SOAL)</div>
        <div style="font-size:32px; font-weight:900; color:{'#059669' if rec['status_guru']=='Sudah Disetujui' else '#475569'}; margin:4px 0;">
            {rec['skor_akhir_total'] if rec['status_guru']=='Sudah Disetujui' else 'Belum Resmi'}
        </div>
        <div style="font-size:12px; color:#334155;">
            {'✅ Nilai resmi ujian telah disetujui guru.' if rec['status_guru']=='Sudah Disetujui' else '⏳ Menunggu validasi guru.'}
        </div>
    </div>
    """
    return html_box, d["skor_akhir"], status_resmi

def guru_validasi_multi(mode, pilihan_str, no_soal_pilih, skor_baru_butir, records):
    if not pilihan_str or not records:
        return records, [], "", ""
    idx_siswa = int(pilihan_str.split(".")[0]) - 1
    rec = records[idx_siswa]

    if mode == "ubah_butir":
        idx_soal = max(0, min(int(no_soal_pilih) - 1, len(rec["detail_soal"]) - 1))
        d = rec["detail_soal"][idx_soal]
        d["skor_akhir"] = round(max(0.0, min(100.0, float(skor_baru_butir))), 1)
        d["kontribusi"] = round((d["skor_akhir"] * d["bobot"]) / 100.0, 2)
        rec["detail_soal"][idx_soal] = d

    total_baru = round(sum(item["kontribusi"] for item in rec["detail_soal"]), 1)
    rec["skor_akhir_total"] = total_baru
    rec["status_guru"] = "Sudah Disetujui"
    records[idx_siswa] = rec

    html_box, _, status_resmi = tampilkan_detail_guru(pilihan_str, no_soal_pilih, records)
    return records, format_tabel_kelas(records), html_box, status_resmi

def ekspor_rekap_excel(records):
    if not records:
        return None
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    rows_excel = []
    for r in records:
        row = {
            "No": r["no"],
            "Nama Siswa": r["siswa"],
            "Waktu Submit": r["waktu"],
            "Jumlah Soal": len(r["detail_soal"]),
            "Nilai Total AI": r["skor_ai_total"],
            "Status Validasi": r["status_guru"],
            "Nilai Resmi Akhir": r["skor_akhir_total"] if r["status_guru"] == "Sudah Disetujui" else "-"
        }
        for d in r["detail_soal"]:
            no_s = d["no_soal"]
            jwb_rapi = re.sub(r"\s*\n+\s*", " | ", str(d["jawaban"]).strip())
            row[f"Soal {no_s} - Mapel"] = d["mapel"]
            row[f"Soal {no_s} - Bobot (%)"] = d["bobot"]
            row[f"Soal {no_s} - Jawaban"] = jwb_rapi if jwb_rapi else "(Kosong)"
            row[f"Soal {no_s} - Skor AI"] = d["skor_ai"]
            row[f"Soal {no_s} - Skor Akhir"] = d["skor_akhir"]
            row[f"Soal {no_s} - Poin Kontribusi"] = d["kontribusi"]
        rows_excel.append(row)

    df_out = pd.DataFrame(rows_excel)
    nama_file = os.path.join(tempfile.gettempdir(), f"rekap_nilai_essay_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")

    with pd.ExcelWriter(nama_file, engine="openpyxl") as writer:
        df_out.to_excel(writer, index=False, sheet_name="Rekap Nilai Ujian")
        ws = writer.sheets["Rekap Nilai Ujian"]

        header_fill = PatternFill(start_color="1D4ED8", end_color="1D4ED8", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
        thin_border = Border(
            left=Side(style="thin", color="CBD5E1"),
            right=Side(style="thin", color="CBD5E1"),
            top=Side(style="thin", color="CBD5E1"),
            bottom=Side(style="thin", color="CBD5E1"),
        )

        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = thin_border
        ws.row_dimensions[1].height = 28

        for r_idx, row_cells in enumerate(ws.iter_rows(min_row=2), start=2):
            for cell in row_cells:
                cell.border = thin_border
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                if r_idx % 2 == 1:
                    cell.fill = zebra_fill

        for col in ws.columns:
            col_letter = col[0].column_letter
            header_val = str(col[0].value or "")
            if "Jawaban" in header_val:
                ws.column_dimensions[col_letter].width = 45
            else:
                max_len = max(len(str(cell.value or "")) for cell in col)
                ws.column_dimensions[col_letter].width = min(max(max_len + 4, 14), 28)

        ws.freeze_panes = "C2"

    return nama_file


# ==============================================================================
# 5. PENGATURAN TAMPILAN DESKTOP & TEMA TERANG
# ==============================================================================
CUSTOM_HEAD = '<meta name="viewport" content="width=1100">'

CUSTOM_CSS = """
:root, .dark {
    color-scheme: light !important;
}
.gradio-container {
    min-width: 1024px !important;
    max-width: 1280px !important;
    margin: auto !important;
}
"""

data_init, paket_init = buat_data_awal_ujian()
pilihan_init = [f"{r['no']}. {r['siswa']} (Total AI: {r['skor_ai_total']})" for r in data_init]
MAPEL_CHOICES = ["Matematika", "IPA - Biologi", "IPA - Fisika", "IPA - Kimia dan Bumi", "IPS", "PPKn", "Bahasa Indonesia", "Bahasa Inggris", "Pendidikan Agama Islam", "PJOK", "Informatika", "Seni Budaya", "Prakarya"]

with gr.Blocks(title="EduExam AI - Penilaian Essay SMP") as demo:
    state_records = gr.State(data_init)
    state_paket = gr.State(paket_init)
    state_jml_soal = gr.State(len(paket_init))

    gr.HTML(f"""
    <div style="background:linear-gradient(135deg, #1d4ed8 0%, #2563eb 60%, #3b82f6 100%); color:#ffffff; padding:18px 24px; border-radius:16px; margin-bottom:12px;">
        <span style="background:rgba(255,255,255,0.2); color:#ffffff; padding:4px 12px; border-radius:999px; font-size:11.5px; font-weight:700;">
            🎓 EDUEXAM AI • {MODEL_AKTIF.upper()} MULTI-TASK RUBRIK (BILINGUAL ID/EN & MULTI-MAPEL)
        </span>
        <h1 style="margin:8px 0 4px 0; font-size:24px; font-weight:800; color:#ffffff;">
            Penilaian Otomatis Paket Ujian Essay SMP & Validasi Guru
        </h1>
        <p style="margin:0; font-size:13px; color:#f1f5f9;">
            Memprediksi langsung Ketepatan Konsep, Kelengkapan, Relevansi, dan Nilai Akhir lintas 13 mata pelajaran SMP (Bahasa Indonesia & Inggris).
        </p>
    </div>
    """)

    with gr.Tabs():
        # TAB 1: PENYUSUNAN PAKET SOAL DINAMIS
        with gr.Tab("1️⃣ Sisi Guru: Susun & Tambah Soal"):
            with gr.Row():
                with gr.Column(scale=2):
                    with gr.Row():
                        btn_tambah_soal = gr.Button("➕ Tambah Butir Soal", variant="secondary")
                        btn_hapus_soal = gr.Button("➖ Hapus Soal Terakhir", variant="secondary")
                        btn_bagi_bobot = gr.Button("⚖️ Bagi Bobot Otomatis (100%)", variant="secondary")
                    lbl_info_jml = gr.Markdown(f"**Jumlah Butir Soal Saat Ini:** `{len(paket_init)}` soal *(maksimal {MAX_SOAL} soal)*")

                    acc_soal_list, mapel_boxes, tipe_boxes, soal_boxes, kunci_boxes, bobot_boxes = [], [], [], [], [], []
                    for i in range(MAX_SOAL):
                        aktif = i < len(paket_init)
                        default_item = paket_init[i] if aktif else {"mapel": "IPA - Biologi", "tipe": "konsep", "soal": "", "kunci": "", "bobot": 0}
                        with gr.Accordion(f"Butir Soal {i+1}", open=(i < 3), visible=aktif) as acc:
                            with gr.Row():
                                m_in = gr.Dropdown(choices=MAPEL_CHOICES, value=default_item["mapel"], label="Mata Pelajaran")
                                t_in = gr.Dropdown(choices=["konsep", "kontekstual", "hitungan"], value=default_item["tipe"], label="Tipe Soal")
                            s_in = gr.Textbox(label=f"Pertanyaan Soal {i+1}", value=default_item["soal"], lines=2)
                            k_in = gr.Textbox(label=f"Kunci Jawaban Soal {i+1}", value=default_item["kunci"], lines=2)
                            b_in = gr.Slider(0, 100, value=default_item["bobot"], step=1, label=f"Bobot Soal {i+1} (%)")
                            acc_soal_list.append(acc)
                            mapel_boxes.append(m_in)
                            tipe_boxes.append(t_in)
                            soal_boxes.append(s_in)
                            kunci_boxes.append(k_in)
                            bobot_boxes.append(b_in)

                    btn_simpan_paket = gr.Button("🔒 Simpan & Kunci Paket Ujian", variant="primary", size="lg")

                with gr.Column(scale=1):
                    out_ringkasan_paket = gr.HTML(value=render_ringkasan_paket(paket_init, True))

        # TAB 2: LEMBAR UJIAN SISWA
        with gr.Tab("2️⃣ Sisi Siswa: Kerjakan Paket Ujian"):
            with gr.Row():
                with gr.Column(scale=5):
                    inp_nama_siswa = gr.Textbox(label="Nama Lengkap Siswa (1x Pengerjaan per Nama)", value="Nabila Putri (VIII-A)")
                    lbl_soal_siswa, jwb_soal_siswa = [], []
                    contoh_jwb = [
                        "Pencernaan karbohidrat dimulai di mulut oleh enzim amilase menjadi gula sederhana, lalu dipecah di usus halus menjadi glukosa dan diserap oleh vili usus halus ke pembuluh darah.",
                        "Saving electricity is important because it lowers monthly energy bills and reduces carbon emissions. We can turn off lights when leaving a room and unplug unused electronics.",
                        "harga pensil x dan buku y\n5x + 5y = 25.000\nKarena x = y, maka harga masing-masing adalah Rp2.500."
                    ]
                    for i in range(MAX_SOAL):
                        aktif = i < len(paket_init)
                        p = paket_init[i] if aktif else {"mapel": "", "soal": "", "bobot": 0}
                        lbl = gr.Markdown(value=f"**Soal {i+1} [{p['mapel']} • Bobot {p['bobot']}%]:** {p['soal']}", visible=aktif)
                        jwb = gr.Textbox(
                            label=f"Jawaban Soal {i+1}",
                            lines=3,
                            value=contoh_jwb[i] if i < len(contoh_jwb) else "",
                            visible=aktif
                        )
                        lbl_soal_siswa.append(lbl)
                        jwb_soal_siswa.append(jwb)
                    btn_kirim_ujian = gr.Button("🚀 Kirim Semua Jawaban Ujian & Nilai dengan AI", variant="primary", size="lg")

                with gr.Column(scale=6):
                    out_notif_ujian = gr.HTML(value="<div style='padding:14px; border:1px dashed #94a3b8; border-radius:12px; color:#64748b; text-align:center;'>Isi nama & seluruh jawaban soal di samping, lalu klik <b>Kirim Semua Jawaban Ujian</b> (maksimal 1x per siswa).</div>")
                    out_hasil_ujian = gr.HTML()

        # TAB 3: PENINJAUAN & VALIDASI GURU
        with gr.Tab("3️⃣ Sisi Guru: Rekap Nilai & Peninjauan Per Butir"):
            with gr.Row():
                with gr.Column(scale=4):
                    tabel_kelas = gr.Dataframe(
                        headers=["No", "Siswa", "Jml Soal", "Nilai AI", "Status", "Nilai Resmi"],
                        value=format_tabel_kelas(data_init),
                        interactive=False
                    )
                    dd_siswa_guru = gr.Dropdown(choices=pilihan_init, value=pilihan_init[0], label="Pilih Siswa")
                    with gr.Row():
                        num_butir_soal = gr.Number(label="Nomor Soal Dikoreksi", value=1, minimum=1, maximum=MAX_SOAL, precision=0)
                        num_skor_butir = gr.Number(label="Skor Butir Soal (0–100)", precision=1)
                    with gr.Row():
                        btn_setujui_semua = gr.Button("✅ Setujui Semua Nilai AI", variant="primary")
                        btn_koreksi_butir = gr.Button("✏️ Simpan Koreksi Nomor Ini", variant="secondary")
                    out_status_resmi_ujian = gr.HTML()
                    btn_unduh_excel = gr.Button("📥 Buat Rekap Nilai (Excel .xlsx)", variant="secondary")
                    file_excel = gr.File(label="File rekap (klik ukuran file untuk mengunduh)", interactive=False)

                with gr.Column(scale=6):
                    out_detail_ujian_guru = gr.HTML()

    # --- WIRING EVENTS ---
    btn_tambah_soal.click(
        fn=lambda jml: ubah_jumlah_slot_soal(jml, +1),
        inputs=[state_jml_soal],
        outputs=[state_jml_soal, lbl_info_jml, *acc_soal_list]
    )

    btn_hapus_soal.click(
        fn=lambda jml: ubah_jumlah_slot_soal(jml, -1),
        inputs=[state_jml_soal],
        outputs=[state_jml_soal, lbl_info_jml, *acc_soal_list]
    )

    btn_bagi_bobot.click(
        fn=bagi_bobot_otomatis,
        inputs=[state_jml_soal],
        outputs=bobot_boxes
    )

    inputs_paket = [state_jml_soal]
    for i in range(MAX_SOAL):
        inputs_paket.extend([mapel_boxes[i], tipe_boxes[i], soal_boxes[i], kunci_boxes[i], bobot_boxes[i]])

    outputs_siswa_ui = []
    for i in range(MAX_SOAL):
        outputs_siswa_ui.extend([lbl_soal_siswa[i], jwb_soal_siswa[i]])

    btn_simpan_paket.click(
        fn=simpan_paket_ujian,
        inputs=inputs_paket,
        outputs=[out_ringkasan_paket, state_paket, *outputs_siswa_ui]
    )

    btn_kirim_ujian.click(
        fn=kirim_ujian_multi_soal,
        inputs=[inp_nama_siswa, *jwb_soal_siswa, state_paket, state_records],
        outputs=[out_notif_ujian, out_hasil_ujian, state_records, tabel_kelas, dd_siswa_guru]
    )

    dd_siswa_guru.change(
        fn=tampilkan_detail_guru,
        inputs=[dd_siswa_guru, num_butir_soal, state_records],
        outputs=[out_detail_ujian_guru, num_skor_butir, out_status_resmi_ujian]
    )

    num_butir_soal.change(
        fn=tampilkan_detail_guru,
        inputs=[dd_siswa_guru, num_butir_soal, state_records],
        outputs=[out_detail_ujian_guru, num_skor_butir, out_status_resmi_ujian]
    )

    demo.load(
        fn=tampilkan_detail_guru,
        inputs=[dd_siswa_guru, num_butir_soal, state_records],
        outputs=[out_detail_ujian_guru, num_skor_butir, out_status_resmi_ujian]
    )

    btn_setujui_semua.click(
        fn=lambda p, no_s, sk, rec: guru_validasi_multi("setujui_semua", p, no_s, sk, rec),
        inputs=[dd_siswa_guru, num_butir_soal, num_skor_butir, state_records],
        outputs=[state_records, tabel_kelas, out_detail_ujian_guru, out_status_resmi_ujian]
    )

    btn_koreksi_butir.click(
        fn=lambda p, no_s, sk, rec: guru_validasi_multi("ubah_butir", p, no_s, sk, rec),
        inputs=[dd_siswa_guru, num_butir_soal, num_skor_butir, state_records],
        outputs=[state_records, tabel_kelas, out_detail_ujian_guru, out_status_resmi_ujian]
    )

    btn_unduh_excel.click(fn=ekspor_rekap_excel, inputs=[state_records], outputs=[file_excel])

if __name__ == "__main__":
    demo.launch(
        share=True,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo"),
        head=CUSTOM_HEAD,
        css=CUSTOM_CSS
    )