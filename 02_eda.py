import re
from collections import Counter
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
KORPUS_DIR = BASE_DIR / "korpus"
OUTPUT_DIR = BASE_DIR / "output"
KORPUS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Read all file CSV hasil ekstraksi V3 di folder korpus_v3 secara global
csv_files = sorted(KORPUS_DIR.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(
        f"Tidak ada file CSV di folder '{KORPUS_DIR.name}/'. Jalankan 01_extract_pdf.py terlebih dahulu."
    )

print(f"Memuat {len(csv_files)} file dari '{KORPUS_DIR.name}/':")
for f in csv_files:
    print(f"  - {f.name}")

df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# Gunakan kolom kode_emiten & tahun dari V2_main.py jika sudah ada, atau ekstrak dari nama file
if "kode_emiten" not in df.columns or "tahun" not in df.columns:
    ekstrak_id = df["emiten"].astype(str).str.extract(r"^([A-Za-z]{4})[_-](2024|2025)")
    df["kode_emiten"] = ekstrak_id[0].str.upper().fillna(df["emiten"])
    df["tahun"] = ekstrak_id[1].fillna("Unknown")
else:
    df["kode_emiten"] = df["kode_emiten"].astype(str)
    df["tahun"] = df["tahun"].astype(str)

kolom_inti = [
    c for c in ["emiten", "kode_emiten", "tahun", "halaman", "bagian", "subjudul", "teks"]
    if c in df.columns
]

print("\n")
print("[1/6] STRUKTUR & CAKUPAN KORPUS")
print("-" * 65)
print(f"Total baris (halaman) : {len(df)}")
print(f"Jumlah dokumen/PDF    : {df['emiten'].nunique()}")
print(f"Jumlah emiten unik    : {df['kode_emiten'].nunique()}")
print(f"Sebaran tahun         : {df['tahun'].value_counts().to_dict()}")
print("\nTipe data kolom:")
print(df[kolom_inti].dtypes)

print("\n")
print("[2/6] Check missing value (NULL & EMPTY STRING)")
print("-" * 65)
null_counts = df[kolom_inti].isnull().sum()
empty_counts = df[kolom_inti].apply(lambda col: col.astype(str).str.strip().eq("").sum())
missing_df = pd.DataFrame({
    "Null (NaN)": null_counts,
    "Empty String": empty_counts,
    "Total Missing": null_counts + empty_counts,
})
print(missing_df)

print("\n")
print("\n[3/6] Check duplikat")
print("-" * 65)
print(f"Duplikat baris identik              : {df.duplicated().sum()}")
print(f"Duplikat isi kolom 'teks'           : {df.duplicated(subset=['teks']).sum()}")
print(f"Duplikat kunci (emiten, halaman)    : {df.duplicated(subset=['emiten', 'halaman']).sum()}")
print(f"Duplikat kunci (kode, tahun, hal)   : {df.duplicated(subset=['kode_emiten', 'tahun', 'halaman']).sum()}")

print("\n")
print("[4/6] STATISTIK PANJANG TEKS PER BAGIAN")
print("-" * 65)
df["jumlah_karakter"] = df["teks"].astype(str).str.len()
df["jumlah_kata"] = df["teks"].astype(str).str.split().str.len()
df["jumlah_kalimat"] = df["teks"].astype(str).apply(
    lambda t: len(re.split(r"(?<=[.!?])\s+(?=[A-Z])", t.strip()))
)

ringkasan_bagian = df.groupby("bagian").agg(
    jumlah_halaman=("halaman", "count"),
    total_kata=("jumlah_kata", "sum"),
    rata2_kata=("jumlah_kata", "mean"),
    median_kata=("jumlah_kata", "median"),
    min_kata=("jumlah_kata", "min"),
    max_kata=("jumlah_kata", "max"),
)
print("Ringkasan per Bagian:")
print(ringkasan_bagian.round(2))

print("\nStatistik Deskriptif Keseluruhan:")
print(df[["jumlah_karakter", "jumlah_kata", "jumlah_kalimat"]].describe().round(2))

halaman_pendek = df[df["jumlah_kata"] < 80]
print(f"\nDeteksi halaman pendek (< 80 kata): {len(halaman_pendek)} baris")
for _, r in halaman_pendek.iterrows():
    print(f"  - {r['kode_emiten']} ({r['tahun']}) | Hal {r['halaman']} [{r['bagian']}] ({r['jumlah_kata']} kata)")

print("\n")
print("[5/6]REKAP PER EMITEN & TAHUN (AUDIT KELENGKAPAN EKSTRAKSI)")
print("-" * 65)
rekap_emiten = df.groupby(["kode_emiten", "tahun"]).agg(
    total_halaman=("halaman", "count"),
    hal_lap_manajemen=("bagian", lambda s: (s == "Laporan Manajemen").sum()),
    hal_mda=("bagian", lambda s: (s == "MD&A").sum()),
    total_kata=("jumlah_kata", "sum"),
)
print(rekap_emiten)

anomali_dok = rekap_emiten[
    (rekap_emiten["hal_lap_manajemen"] == 0) | (rekap_emiten["hal_mda"] == 0)
]
if not anomali_dok.empty:
    print("\n[PERINGATAN] Dokumen berikut kehilangan salah satu bab target:")
    print(anomali_dok)

print("\n")
print("[6/6] TOP 15 UNIGRAM & BIGRAM MENTAH (SEBELUM CLEANING)")
print("-" * 65)
semua_token = re.findall(r"[a-z]{3,}", " ".join(df["teks"].astype(str)).lower())
print("Top 15 Kata (Unigram):")
for kata, freq in Counter(semua_token).most_common(15):
    print(f"  {kata:<18} : {freq}")

print("\nTop 15 Frasa (Bigram):")
for (w1, w2), freq in Counter(zip(semua_token, semua_token[1:])).most_common(15):
    print(f"  {w1 + ' ' + w2:<26} : {freq}")



print("\n")
print("[7/7] AUDIT TUMPANG TINDIH (OVERLAP) & KESEIMBANGAN VOLUME 2024 VS 2025")
print("-" * 65)

def pecah_kalimat_audit(teks: str) -> set[str]:
    teks_aman = re.sub(r"\b(PT|Tbk|No|Rp|Dr|Ir|H|Hj)\.", r"\1<TITIK>", str(teks).strip())
    kal_list = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", teks_aman)
    return {
        re.sub(r"\s+", " ", k.replace("<TITIK>", ".").strip().lower())
        for k in kal_list
        if len(k.split()) >= 6
    }

df_dok_eda = (
    df.groupby(["kode_emiten", "tahun"], as_index=False)
    .agg(
        total_halaman=("halaman", "count"),
        total_kata=("jumlah_kata", "sum"),
        teks_gabung=("teks", " ".join),
    )
    .sort_values(["kode_emiten", "tahun"])
)

audit_rows = []
for kode, grp in df_dok_eda.groupby("kode_emiten"):
    grp = grp.sort_values("tahun")
    if len(grp) < 2:
        continue
    d24, d25 = grp.iloc[0], grp.iloc[1]
    kal24 = pecah_kalimat_audit(d24["teks_gabung"])
    kal25 = pecah_kalimat_audit(d25["teks_gabung"])
    irisan = kal24 & kal25

    rasio_kata = d25["total_kata"] / max(d24["total_kata"], 1)
    pct_overlap = (len(irisan) / max(len(kal25), 1)) * 100

    audit_rows.append({
        "kode_emiten": kode,
        "hal_2024": int(d24["total_halaman"]),
        "hal_2025": int(d25["total_halaman"]),
        "kata_2024": int(d24["total_kata"]),
        "kata_2025": int(d25["total_kata"]),
        "rasio_kata_25_24": round(rasio_kata, 2),
        "kalimat_identik": len(irisan),
        "overlap_pct": round(pct_overlap, 2),
    })

df_audit_yoy = pd.DataFrame(audit_rows)
print(df_audit_yoy.to_string(index=False))
print("\nRingkasan Rasio Volume & Overlap Lintas Tahun:")
print(df_audit_yoy[["rasio_kata_25_24", "overlap_pct"]].describe().round(2))
df_audit_yoy.to_csv(OUTPUT_DIR / "02_audit_overlap_dan_keseimbangan.csv", index=False)






# Simpan grafik EDA tahap 1 ke folder output_v4/
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["bagian"].value_counts().plot(
        kind="bar", ax=axes[0], color=["#2b5c8f", "#4a90e2"], rot=0
    )
    axes[0].set_title("Distribusi Halaman per Bagian")
    axes[0].set_ylabel("Jumlah Halaman")

    axes[1].hist(df["jumlah_kata"], bins=10, color="#2b5c8f", edgecolor="white")
    axes[1].set_title("Sebaran Jumlah Kata per Halaman")
    axes[1].set_xlabel("Jumlah Kata")
    axes[1].set_ylabel("Frekuensi")

    plt.tight_layout()
    chart_path = OUTPUT_DIR / "02_eda_tahap1.png"
    plt.savefig(chart_path, dpi=150)
    print(f"\nVisualisasi EDA tersimpan ke: {chart_path}")
except ImportError:
    print("\n(Lewati penyimpanan grafik karena matplotlib belum terpasang)")


