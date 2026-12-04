import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

INPUT_PATH = OUTPUT_DIR / "03_korpus_preprocessed.csv"
if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"File '{INPUT_PATH}' tidak ditemukan. Jalankan 03_preprocess.py terlebih dahulu."
    )

print(f"Memuat data hasil preprocessing dari '{INPUT_PATH.name}'...")
df = pd.read_csv(INPUT_PATH)

df["kode_emiten"] = df["kode_emiten"].astype(str).str.strip().str.upper()
df["tahun"] = (
    df["tahun"]
    .astype(str)
    .str.replace(r"\.0$", "", regex=True)
    .str.strip()
)
df["teks"] = df["teks"].fillna("").astype(str)
df["teks_bersih"] = df["teks_bersih"].fillna("").astype(str)
df = df[df["teks_bersih"].str.strip() != ""].reset_index(drop=True)


def pecah_kalimat(teks: str) -> set[str]:
    teks_aman = re.sub(r"\b(PT|Tbk|No|Rp|Dr|Ir|H|Hj)\.", r"\1<TITIK>", teks.strip())
    kalimat_list = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", teks_aman)
    hasil = set()
    for k in kalimat_list:
        k_norm = re.sub(r"\s+", " ", k.replace("<TITIK>", ".").strip().lower())
        if len(k_norm.split()) >= 6:
            hasil.add(k_norm)
    return hasil


def klasifikasi_pergeseran(skor_cosine: float) -> str:
    if skor_cosine < 0.45:
        return "Pergeseran Strategi Drastis"
    if skor_cosine < 0.70:
        return "Penyesuaian Strategi Moderat"
    return "Strategi Relatif Konsisten"


print("\n")
print("[1/4] AGREGASI HALAMAN KE DOKUMEN PER EMITEN & TAHUN")
print("-" * 65)

df_dok = (
    df.groupby(["kode_emiten", "tahun"], as_index=False)
    .agg(
        total_halaman=("halaman", "count"),
        total_kata_bersih=("kata_bersih", "sum"),
        teks_asli_dok=("teks", " ".join),
        teks_bersih_dok=("teks_bersih", " ".join),
    )
    .sort_values(["kode_emiten", "tahun"])
    .reset_index(drop=True)
)

print(f"Total dokumen teragregasi : {len(df_dok)} dokumen dari {df_dok['kode_emiten'].nunique()} emiten")
print(df_dok[["kode_emiten", "tahun", "total_halaman", "total_kata_bersih"]].to_string(index=False))


print("\n")
print("[2/4] AUDIT PASANGAN LINTAS TAHUN & TUMPANG TINDIH (OVERLAP) YoY")
print("-" * 65)

pasangan_valid = []
emiten_tidak_lengkap = []

for kode, grup in df_dok.groupby("kode_emiten"):
    # Tanpa reset_index agar indeks asli df_dok tetap terjaga untuk matriks TF-IDF
    grup_urut = grup.sort_values("tahun")
    if len(grup_urut) < 2:
        emiten_tidak_lengkap.append((kode, list(grup_urut["tahun"])))
        continue

    idx_t1, idx_t2 = int(grup_urut.index[0]), int(grup_urut.index[1])
    d1, d2 = df_dok.loc[idx_t1], df_dok.loc[idx_t2]

    kal_t1 = pecah_kalimat(d1["teks_asli_dok"])
    kal_t2 = pecah_kalimat(d2["teks_asli_dok"])

    irisan_kal = kal_t1 & kal_t2
    pct_overlap = (len(irisan_kal) / len(kal_t2) * 100) if kal_t2 else 0.0

    pasangan_valid.append({
        "kode_emiten": kode,
        "tahun_t1": d1["tahun"],
        "tahun_t2": d2["tahun"],
        "periode": f"{d1['tahun']} -> {d2['tahun']}",
        "idx_t1": idx_t1,
        "idx_t2": idx_t2,
        "hal_t1": int(d1["total_halaman"]),
        "hal_t2": int(d2["total_halaman"]),
        "kata_t1": int(d1["total_kata_bersih"]),
        "kata_t2": int(d2["total_kata_bersih"]),
        "kalimat_t1": len(kal_t1),
        "kalimat_t2": len(kal_t2),
        "kalimat_identik": len(irisan_kal),
        "persentase_overlap": round(pct_overlap, 2),
    })

if emiten_tidak_lengkap:
    print("[PERINGATAN] Emiten berikut dilewati karena tidak memiliki pasangan 2 tahun:")
    for kode, thn_list in emiten_tidak_lengkap:
        print(f"  - {kode} (tahun tersedia: {thn_list})")

if not pasangan_valid:
    raise ValueError("Tidak ada emiten yang memiliki dokumen berpasangan lintas tahun.")

df_pair = pd.DataFrame(pasangan_valid)
print(
    df_pair[[
        "kode_emiten", "periode", "kalimat_t1", "kalimat_t2",
        "kalimat_identik", "persentase_overlap"
    ]].to_string(index=False)
)


print("\n")
print("[3/4] PERHITUNGAN COSINE SIMILARITY (TF-IDF) LINTAS TAHUN (YoY)")
print("-" * 65)

tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000)
X_tfidf = tfidf_vec.fit_transform(df_dok["teks_bersih_dok"])
fitur_tfidf = np.array(tfidf_vec.get_feature_names_out())

hasil_yoy = []
for _, row in df_pair.iterrows():
    i1, i2 = int(row["idx_t1"]), int(row["idx_t2"])

    skor_cos = float(cosine_similarity(X_tfidf[i1], X_tfidf[i2])[0, 0])

    v1 = X_tfidf[i1].toarray().ravel()
    v2 = X_tfidf[i2].toarray().ravel()
    delta = v2 - v1

    top_naik_idx = np.argsort(delta)[::-1][:5]
    top_turun_idx = np.argsort(delta)[:5]
    kata_naik = ", ".join(fitur_tfidf[idx] for idx in top_naik_idx if delta[idx] > 0)
    kata_turun = ", ".join(fitur_tfidf[idx] for idx in top_turun_idx if delta[idx] < 0)

    hasil_yoy.append({
        "kode_emiten": row["kode_emiten"],
        "periode": row["periode"],
        "hal_t1": row["hal_t1"],
        "hal_t2": row["hal_t2"],
        "kata_t1": row["kata_t1"],
        "kata_t2": row["kata_t2"],
        "persentase_overlap": row["persentase_overlap"],
        "cosine_similarity": round(skor_cos, 4),
        "interpretasi_strategi": klasifikasi_pergeseran(skor_cos),
        "top_istilah_naik_t2": kata_naik,
        "top_istilah_turun_t1": kata_turun,
    })

df_yoy = pd.DataFrame(hasil_yoy).sort_values("cosine_similarity", ascending=True).reset_index(drop=True)

print("Hasil Cosine Similarity YoY (Diurutkan dari Pergeseran Tertinggi):")
print(
    df_yoy[[
        "kode_emiten", "periode", "persentase_overlap",
        "cosine_similarity", "interpretasi_strategi"
    ]].to_string(index=False)
)

print("\nStatistik Deskriptif Cosine Similarity YoY:")
print(df_yoy[["cosine_similarity", "persentase_overlap"]].describe().round(4))


print("\n")
print("[4/4] ANALISIS PER BAGIAN & PENYIMPANAN OUTPUT")
print("-" * 65)

df_bagian = (
    df.groupby(["kode_emiten", "tahun", "bagian"], as_index=False)
    .agg(teks_bersih_bag=("teks_bersih", " ".join))
)

hasil_bagian = []
for kode in df_yoy["kode_emiten"]:
    row_bag = {"kode_emiten": kode}
    for nama_bag, col_out in [("Laporan Manajemen", "cosine_lap_manajemen"), ("MD&A", "cosine_mda")]:
        sub = df_bagian[(df_bagian["kode_emiten"] == kode) & (df_bagian["bagian"] == nama_bag)].sort_values("tahun")
        if len(sub) >= 2:
            vecs = tfidf_vec.transform(sub["teks_bersih_bag"])
            row_bag[col_out] = round(float(cosine_similarity(vecs[0], vecs[1])[0, 0]), 4)
        else:
            row_bag[col_out] = np.nan
    hasil_bagian.append(row_bag)

df_yoy_bagian = pd.DataFrame(hasil_bagian)
print("Cosine Similarity per Bagian Dokumen:")
print(df_yoy_bagian.to_string(index=False))

out_yoy_path = OUTPUT_DIR / "04_yoy_similarity.csv"
out_bagian_path = OUTPUT_DIR / "04_yoy_similarity_per_bagian.csv"
df_yoy.to_csv(out_yoy_path, index=False)
df_yoy_bagian.to_csv(out_bagian_path, index=False)
print(f"\nTabel utama YoY tersimpan ke      : {out_yoy_path}")
print(f"Tabel YoY per bagian tersimpan ke : {out_bagian_path}")

try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.5, len(df_yoy) * 0.42)))

    # Panel 1: Skor Cosine Similarity (TF-IDF) per Emiten (urut dari terendah ke tertinggi)
    y_pos = np.arange(len(df_yoy))
    colors = [
        "#d9534f" if s < 0.45 else ("#f0ad4e" if s < 0.70 else "#2b5c8f")
        for s in df_yoy["cosine_similarity"]
    ]
    axes[0].barh(y_pos, df_yoy["cosine_similarity"], height=0.6, color=colors)
    axes[0].axvline(0.45, color="#d9534f", linestyle="--", linewidth=1, label="Batas Pergeseran Drastis (0.45)")
    axes[0].axvline(0.70, color="#f0ad4e", linestyle="--", linewidth=1, label="Batas Moderat (0.70)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_yoy["kode_emiten"])
    axes[0].set_xlim(0, 1.05)
    axes[0].set_xlabel("Skor Cosine Similarity (TF-IDF)")
    axes[0].set_title("Kemiripan Narasi Strategi Tahunan (YoY)")
    axes[0].legend(loc="lower right", fontsize=8)

    # Panel 2: Cosine Similarity pada Bab Laporan Manajemen vs MD&A
    df_plot_bag = df_yoy_bagian.dropna().sort_values("kode_emiten").copy()
    if not df_plot_bag.empty:
        x_pos = np.arange(len(df_plot_bag))
        w = 0.38
        axes[1].bar(x_pos - w / 2, df_plot_bag["cosine_lap_manajemen"], width=w, label="Laporan Manajemen", color="#2b5c8f")
        axes[1].bar(x_pos + w / 2, df_plot_bag["cosine_mda"], width=w, label="MD&A", color="#6baed6")
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(df_plot_bag["kode_emiten"], rotation=45, ha="right")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_ylabel("Skor Cosine Similarity (TF-IDF)")
        axes[1].set_title("Cosine Similarity YoY: Laporan Manajemen vs MD&A")
        axes[1].legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "04_yoy_similarity_chart.png"
    plt.savefig(chart_path, dpi=150)
    print(f"Visualisasi YoY tersimpan ke      : {chart_path}")
except ImportError:
    print("(Lewati penyimpanan grafik karena matplotlib belum terpasang)")