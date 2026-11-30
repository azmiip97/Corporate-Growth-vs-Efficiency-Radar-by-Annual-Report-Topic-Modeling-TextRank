import re
from collections import Counter
from pathlib import Path
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = Path(__file__).resolve().parent
KORPUS_DIR = BASE_DIR / "korpus"
OUTPUT_DIR = BASE_DIR / "output"
KORPUS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Read file CSV di folder korpus_v3 secara global
csv_files = sorted(KORPUS_DIR.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"Tidak ada file CSV di folder '{KORPUS_DIR.name}/'. Jalankan 01_extract_pdf.py terlebih dahulu.")

print(f"Memuat {len(csv_files)} file dari '{KORPUS_DIR.name}/'...")
df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)

# Remove duplikat halaman jika ada file CSV anggota yang tumpang tindih
df = df.drop_duplicates(subset=["emiten", "halaman"]).reset_index(drop=True)

# Add kolom kode_emiten & tahun untuk permudah analisis YoY
ekstrak_id = df["emiten"].astype(str).str.extract(r"^([A-Za-z]{4})[_-](\d{4})$")
df["kode_emiten"] = ekstrak_id[0].str.upper().fillna(df["emiten"])
df["tahun"] = ekstrak_id[1].fillna("Unknown")

# Inisialisasi Sastrawi
stemmer = StemmerFactory().create_stemmer()
stop_factory = StopWordRemoverFactory()
stopwords_id = set(stop_factory.get_stop_words())

# Stopwords tambahan khusus domain laporan tahunan
custom_stopwords = {
    "perseroan", "perusahaan", "pt", "tbk", "tahun", "sebesar", "tercatat",
    "mencapai", "melalui", "serta", "berbagai", "upaya", "hal", "tersebut",
    "dapat", "atas", "dalam", "untuk", "dengan", "pada", "dari", "oleh",
    "sebagai", "merupakan", "menjadi", "secara", "baik", "lebih", "terus",
    "laporan", "direksi", "dewan", "komisaris", "manajemen"
}
stopwords_all = stopwords_id | custom_stopwords

# Cache stemming agar eksekusi PDF cepat
stem_cache: dict[str, str] = {}


def stem_dengan_cache(kata: str) -> str:
    if kata not in stem_cache:
        stem_cache[kata] = stemmer.stem(kata)
    return stem_cache[kata]


def bersihkan_teks(teks: str) -> str:
    teks = str(teks).lower()
    # Hapus angka, tanda baca, dan karakter non-alfabet
    teks = re.sub(r"[^a-z\s]", " ", teks)
    tokens = [t for t in teks.split() if len(t) > 2 and t not in stopwords_all]
    stemmed = [stem_dengan_cache(t) for t in tokens]
    return " ".join(t for t in stemmed if len(t) > 2 and t not in stopwords_all)


def pecah_kalimat_textrank(teks: str) -> list[str]:
    # Lindungi singkatan umum agar pemecahan kalimat tidak terpotong keliru
    teks_aman = re.sub(r"\b(PT|Tbk|No|Rp|Dr|Ir|H|Hj)\.", r"\1<TITIK>", str(teks).strip())
    kalimat_list = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", teks_aman)
    hasil = []
    for k in kalimat_list:
        k_pulih = k.replace("<TITIK>", ".").strip()
        if len(k_pulih.split()) >= 6:
            hasil.append(k_pulih)
    return hasil


print("Memulai preprocessing korpus...")

# [Jalur 1] Dokumen bersih untuk Topic Modeling (LDA/NMF) & Cosine Similarity YoY
df["kata_mentah"] = df["teks"].astype(str).str.split().str.len()
df["teks_bersih"] = df["teks"].apply(bersihkan_teks)
df["kata_bersih"] = df["teks_bersih"].str.split().str.len()

out_doc_path = OUTPUT_DIR / "V4_korpus_preprocessed.csv"
df.to_csv(out_doc_path, index=False)

# [Jalur 2] Pecahan kalimat utuh untuk TextRank Summarization
rows_kalimat = []
for _, r in df.iterrows():
    kalimat_valid = pecah_kalimat_textrank(r["teks"])
    for idx_k, kal in enumerate(kalimat_valid, start=1):
        kal_bersih = bersihkan_teks(kal)
        if len(kal_bersih.split()) >= 3:
            rows_kalimat.append({
                "emiten": r["emiten"],
                "kode_emiten": r["kode_emiten"],
                "tahun": r["tahun"],
                "halaman": r["halaman"],
                "bagian": r["bagian"],
                "subjudul": r["subjudul"],
                "no_kalimat": idx_k,
                "kalimat_asli": kal,
                "kalimat_bersih": kal_bersih,
            })

df_kalimat = pd.DataFrame(rows_kalimat)
out_sent_path = OUTPUT_DIR / "V4_kalimat_textrank.csv"
df_kalimat.to_csv(out_sent_path, index=False)

# Ringkasan hasil sebelum vs sesudah preprocessing
total_mentah = df["kata_mentah"].sum()
total_bersih = df["kata_bersih"].sum()
reduksi = (1 - total_bersih / max(total_mentah, 1)) * 100

print("\n")
print("RINGKASAN HASIL PREPROCESSING")
print("-" * 65)
print(f"Total token mentah   : {total_mentah:,} kata")
print(f"Total token bersih   : {total_bersih:,} kata (reduksi {reduksi:.1f}%)")
print(f"Output dokumen       : {out_doc_path} ({len(df)} baris)")
print(f"Output kalimat       : {out_sent_path} ({len(df_kalimat)} kalimat)")

token_bersih_all = " ".join(df["teks_bersih"]).split()
print("\nTop 15 Kata Bersih (Setelah Stopword Removal & Stemming):")
for kata, freq in Counter(token_bersih_all).most_common(15):
    print(f"  {kata:<18} : {freq}")

