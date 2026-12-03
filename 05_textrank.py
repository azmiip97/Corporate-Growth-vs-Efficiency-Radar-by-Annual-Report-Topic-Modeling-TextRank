import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

INPUT_PATH = OUTPUT_DIR / "V4_kalimat_textrank.csv"
if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"File '{INPUT_PATH}' tidak ditemukan. Jalankan 03_preprocess.py terlebih dahulu."
    )

# ---------------------------------------------------------------------------
# Parameter TextRank (silakan disesuaikan)
# ---------------------------------------------------------------------------
DAMPING = 0.85            # faktor redaman PageRank (nilai standar)
MAX_ITER = 100            # iterasi maksimum power iteration
TOL = 1e-6                # batas konvergensi (selisih L1 antar iterasi)
MIN_SIM_EDGE = 0.05       # sisi graf dengan cosine < ambang ini dibuang (graf lebih jarang/sparse)
MAX_REDUNDANSI = 0.60     # kalimat dibuang jika terlalu mirip dengan kalimat yang sudah terpilih
TOP_N_DOKUMEN = 7         # jumlah kalimat ringkasan per dokumen (emiten-tahun)
TOP_N_BAGIAN = 5          # jumlah kalimat ringkasan per bagian (Laporan Manajemen / MD&A)
MIN_KATA_ASLI = 8         # kalimat terlalu pendek biasanya sisa judul/tabel
MAX_KATA_ASLI = 60        # kalimat terlalu panjang biasanya hasil ekstraksi PDF yang tidak terpisah

print(f"Memuat data kalimat dari '{INPUT_PATH.name}'...")
df = pd.read_csv(INPUT_PATH, dtype={"tahun": str})

df["kode_emiten"] = df["kode_emiten"].astype(str).str.strip().str.upper()
df["tahun"] = df["tahun"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
df["kalimat_asli"] = df["kalimat_asli"].fillna("").astype(str).str.strip()
df["kalimat_bersih"] = df["kalimat_bersih"].fillna("").astype(str).str.strip()
df = df[(df["kalimat_asli"] != "") & (df["kalimat_bersih"] != "")].reset_index(drop=True)


def pagerank(bobot: np.ndarray, d: float = DAMPING, max_iter: int = MAX_ITER, tol: float = TOL) -> np.ndarray:
    # PageRank (power iteration) untuk graf tak-berarah berbobot. Matriks bobot = cosine similarity antar kalimat.
    n = bobot.shape[0]
    if n == 0:
        return np.array([])

    total_kolom = bobot.sum(axis=0)
    # Matriks transisi kolom-stokastik: P[i, j] = peluang berpindah dari kalimat j ke kalimat i
    P = np.divide(bobot, total_kolom, out=np.zeros_like(bobot), where=total_kolom != 0)
    dangling = total_kolom == 0  # kalimat tanpa tetangga -> massa skor dibagi rata

    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        r_baru = (1 - d) / n + d * (P @ r + r[dangling].sum() / n)
        selisih = np.abs(r_baru - r).sum()
        r = r_baru
        if selisih < tol:
            break
    return r


def textrank_ringkas(df_sub: pd.DataFrame, top_n: int) -> pd.DataFrame:
    # Hitung skor TextRank tiap kalimat lalu pilih top_n kalimat tidak redundan.
    df_sub = df_sub.drop_duplicates(subset=["kalimat_asli"]).reset_index(drop=True).copy()
    if df_sub.empty:
        return df_sub.assign(skor_textrank=[], peringkat=[])

    # Dokumen terlalu kecil -> semua kalimat dipakai
    if len(df_sub) <= top_n:
        df_sub["skor_textrank"] = 1.0 / len(df_sub)
        df_sub["peringkat"] = np.arange(1, len(df_sub) + 1)
        return df_sub

    # 1) Representasi kalimat: TF-IDF dari kalimat_bersih (hasil stemming & stopword removal)
    try:
        X = TfidfVectorizer(sublinear_tf=True).fit_transform(df_sub["kalimat_bersih"])
    except ValueError:
        return df_sub.iloc[0:0].assign(skor_textrank=[], peringkat=[])

    # 2) Graf kemiripan antar kalimat
    sim_penuh = cosine_similarity(X)
    np.fill_diagonal(sim_penuh, 0.0)
    bobot = np.where(sim_penuh >= MIN_SIM_EDGE, sim_penuh, 0.0)

    # 3) PageRank -> skor TextRank
    df_sub["skor_textrank"] = pagerank(bobot)

    # 4) Seleksi greedy dari skor tertinggi, lewati kalimat yang terlalu mirip dengan yang sudah terpilih
    urutan = np.argsort(df_sub["skor_textrank"].to_numpy())[::-1]
    terpilih: list[int] = []
    for i in urutan:
        if len(terpilih) >= top_n:
            break
        if terpilih and sim_penuh[i, terpilih].max() > MAX_REDUNDANSI:
            continue
        terpilih.append(int(i))

    hasil = df_sub.iloc[terpilih].copy()
    hasil["peringkat"] = np.arange(1, len(hasil) + 1)
    return hasil


# ---------------------------------------------------------------------------
print("\n")
print("[1/4] PENYARINGAN KALIMAT KANDIDAT")
print("-" * 65)

df["kata_asli"] = df["kalimat_asli"].str.split().str.len()
sebelum = len(df)
df = df[df["kata_asli"].between(MIN_KATA_ASLI, MAX_KATA_ASLI)].reset_index(drop=True)
print(f"Kalimat sebelum disaring : {sebelum}")
print(f"Kalimat kandidat         : {len(df)} (panjang {MIN_KATA_ASLI}-{MAX_KATA_ASLI} kata)")
print(f"Jumlah dokumen           : {df.groupby(['kode_emiten', 'tahun']).ngroups}")

# ---------------------------------------------------------------------------
print("\n")
print("[2/4] TEXTRANK PER DOKUMEN (EMITEN-TAHUN) & PER BAGIAN")
print("-" * 65)

hasil_semua = []

# Level 1: seluruh narasi dokumen (Laporan Manajemen + MD&A digabung)
for (kode, tahun), grup in df.groupby(["kode_emiten", "tahun"]):
    r = textrank_ringkas(grup, TOP_N_DOKUMEN)
    if r.empty:
        continue
    r["level"] = "Dokumen"
    r["bagian_ringkasan"] = "Semua Bagian"
    hasil_semua.append(r)

# Level 2: tiap bab target secara terpisah
for (kode, tahun, bagian), grup in df.groupby(["kode_emiten", "tahun", "bagian"]):
    r = textrank_ringkas(grup, TOP_N_BAGIAN)
    if r.empty:
        continue
    r["level"] = "Bagian"
    r["bagian_ringkasan"] = bagian
    hasil_semua.append(r)

if not hasil_semua:
    raise ValueError("Tidak ada ringkasan yang dihasilkan. Periksa isi V4_kalimat_textrank.csv.")

df_hasil = pd.concat(hasil_semua, ignore_index=True)

# Urutkan kalimat terpilih sesuai urutan baca asli (halaman, nomor kalimat) agar ringkasan koheren
df_hasil = df_hasil.sort_values(
    ["kode_emiten", "tahun", "level", "bagian_ringkasan", "halaman", "no_kalimat"]
).reset_index(drop=True)
df_hasil["urutan_baca"] = df_hasil.groupby(
    ["kode_emiten", "tahun", "level", "bagian_ringkasan"]
).cumcount() + 1

kolom_out = [
    "kode_emiten", "tahun", "level", "bagian_ringkasan", "peringkat", "urutan_baca",
    "skor_textrank", "halaman", "bagian", "subjudul", "no_kalimat", "kalimat_asli",
]
df_hasil[kolom_out].to_csv(OUTPUT_DIR / "V4_textrank_kalimat_terpilih.csv", index=False)

# ---------------------------------------------------------------------------
print("\n")
print("[3/4] REKAP RINGKASAN & RASIO KOMPRESI")
print("-" * 65)

total_kandidat = df.groupby(["kode_emiten", "tahun"]).size().rename("kalimat_sumber")
df_dok_hasil = df_hasil[df_hasil["level"] == "Dokumen"]

rekap_rows = []
for (kode, tahun), g in df_dok_hasil.groupby(["kode_emiten", "tahun"]):
    g = g.sort_values("urutan_baca")
    rekap_rows.append({
        "kode_emiten": kode,
        "tahun": tahun,
        "kalimat_sumber": int(total_kandidat.loc[(kode, tahun)]),
        "kalimat_ringkasan": len(g),
        "rasio_kompresi_pct": round((1 - len(g) / total_kandidat.loc[(kode, tahun)]) * 100, 1),
        "kata_ringkasan": int(g["kata_asli"].sum()),
        "ringkasan": " ".join(g["kalimat_asli"]),
    })

df_rekap = pd.DataFrame(rekap_rows).sort_values(["kode_emiten", "tahun"]).reset_index(drop=True)
df_rekap.to_csv(OUTPUT_DIR / "V4_textrank_ringkasan.csv", index=False)

print(df_rekap[["kode_emiten", "tahun", "kalimat_sumber", "kalimat_ringkasan", "rasio_kompresi_pct", "kata_ringkasan"]].to_string(index=False))
print(f"\nRata-rata rasio kompresi : {df_rekap['rasio_kompresi_pct'].mean():.1f}%")

# ---------------------------------------------------------------------------
print("\n")
print("[4/4] LAPORAN RINGKASAN (MARKDOWN) PER EMITEN")
print("-" * 65)

baris_md = ["# Ringkasan Narasi Strategi Laporan Tahunan (TextRank)", ""]
baris_md.append(
    f"Metode: TF-IDF + cosine similarity antar kalimat, PageRank (d={DAMPING}), "
    f"filter redundansi > {MAX_REDUNDANSI}. Kalimat diurutkan sesuai urutan baca dokumen asli."
)
baris_md.append("")

for kode, g_kode in df_hasil.groupby("kode_emiten"):
    baris_md += [f"## {kode}", ""]
    for tahun, g_thn in g_kode.groupby("tahun"):
        baris_md += [f"### Tahun {tahun}", ""]
        for (level, bag), g in g_thn.groupby(["level", "bagian_ringkasan"], sort=False):
            judul = "Ringkasan Dokumen" if level == "Dokumen" else f"Ringkasan {bag}"
            baris_md += [f"**{judul}**", ""]
            for _, r in g.sort_values("urutan_baca").iterrows():
                baris_md.append(f"- {r['kalimat_asli']} _(hal. {int(r['halaman'])}, skor {r['skor_textrank']:.4f})_")
            baris_md.append("")

md_path = OUTPUT_DIR / "V4_textrank_ringkasan.md"
md_path.write_text("\n".join(baris_md), encoding="utf-8")

print(f"Kalimat terpilih (detail)  : {OUTPUT_DIR / 'V4_textrank_kalimat_terpilih.csv'} ({len(df_hasil)} baris)")
print(f"Rekap ringkasan / dokumen  : {OUTPUT_DIR / 'V4_textrank_ringkasan.csv'} ({len(df_rekap)} dokumen)")
print(f"Laporan ringkasan terbaca  : {md_path}")
