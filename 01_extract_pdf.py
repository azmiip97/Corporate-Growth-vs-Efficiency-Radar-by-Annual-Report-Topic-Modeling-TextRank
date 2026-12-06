import re
from collections import Counter
from pathlib import Path
import pymupdf
import pandas as pd

# Pemetaan variasi judul emiten ke kategori bab target
PETA_BAB = [
    ("STOP", r"laporan keuangan konsolidasian|laporan posisi keuangan"),
    ("SKIP", r"tata kelola perusahaan|good corporate governance|tanggung jawab sosial|keberlanjutan|pernyataan tanggung jawab|manajemen energi|kesehatan, keselamatan kerja|special section hse|sumber daya manusia"),
    ("MD&A", r"analisis dan pembahasan|analisa dan pembahasan|pembahasan dan analisis|diskusi dan analisis|analisa kinerja|tinjauan industri|tinjauan operasi|tinjauan keuangan"),
    ("SKIP", r"profil perusahaan|identitas perusahaan|sekilas perusahaan"),
    ("Laporan Manajemen", r"laporan direksi|sambutan direksi|sambutan direktur|surat direksi|surat dari direksi|laporan dewan komisaris|sambutan komisaris|surat dewan komisaris"),
]

ID_MARKERS = {"yang", "dan", "untuk", "pada", "dengan", "dalam", "dari", "perseroan", "tahun", "sebesar"}
EN_MARKERS = {"the", "and", "for", "with", "from", "company", "year", "million", "billion", "total"}


def deteksi_identitas_dokumen(pdf_path: Path, doc: pymupdf.Document) -> tuple[str, str]:
    # Ambil kode emiten & tahun (khusus 2024/2025) dari nama file atau sampul PDF.
    m_nama = re.match(r"^([A-Za-z]{4})[_-](2024|2025)", pdf_path.stem)
    if m_nama:
        return m_nama.group(1).upper(), m_nama.group(2)

    tahun = "Unknown"
    for page in doc[: min(5, len(doc))]:
        teks_awal = page.get_text("text")
        m_tahun = re.search(
            r"(?:laporan tahunan|annual report|tahun buku)\s*(2024|2025)",
            teks_awal,
            re.IGNORECASE,
        )
        if m_tahun:
            tahun = m_tahun.group(1)
            break

    return pdf_path.stem.upper(), tahun


def deteksi_ukuran_body(doc: pymupdf.Document) -> float:
    #Cari ukuran font paling umum (teks isi paragraf) dari sampel halaman.
    sizes = []
    for page in doc[: min(60, len(doc))]:
        for b in page.get_text("dict")["blocks"]:
            if b["type"] == 0:
                for l in b["lines"]:
                    for s in l["spans"]:
                        if len(s["text"].strip()) > 20:
                            sizes.append(round(s["size"], 1))
    return Counter(sizes).most_common(1)[0][0] if sizes else 10.0


def klasifikasi_bab(judul: str) -> str | None:
    t = judul.lower()
    for label, pola in PETA_BAB:
        if re.search(pola, t):
            return label
    return None


def bersihkan_mojibake(teks: str) -> str:
    #Hapus karakter kontrol atau simbol rusak akibat CMap font PDF.
    teks = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", teks)
    kata_bersih = [w for w in teks.split() if not re.search(r"[À-ÖØ-öø-ÿĀ-ž]", w)]
    return " ".join(kata_bersih)


def is_narasi_indonesia(teks: str) -> bool:
    kata = set(re.findall(r"[a-z]+", teks.lower()))
    if len(kata) < 8:
        return False
    id_score = len(kata & ID_MARKERS)
    en_score = len(kata & EN_MARKERS)
    rasio_angka = sum(c.isdigit() for c in teks) / max(len(teks), 1)
    return id_score >= 2 and id_score > en_score and rasio_angka < 0.12


STATS_BAHASA = {"id_lolos": 0, "non_id_dibuang": 0}

def ekstrak_pdf(pdf_path: Path) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    kode_emiten, tahun = deteksi_identitas_dokumen(pdf_path, doc)
    body_size = deteksi_ukuran_body(doc)
    bab_aktif = "SKIP"
    subjudul_aktif = ""
    records = []

    for page_idx, page in enumerate(doc):
        h = page.rect.height
        page_dict = page.get_text("dict")
        teks_mentah_hal = page.get_text("text").lower()
        is_daftar_isi = bool(re.search(r"daftar isi|table of contents", teks_mentah_hal))

        # [1/2] Cek judul pembatas bab tingkat halaman (menggabungkan judul besar multi-baris)
        if not is_daftar_isi:
            span_besar = [
                s["text"].strip()
                for b in page_dict["blocks"] if b["type"] == 0
                for l in b["lines"]
                for s in l["spans"]
                if s["size"] >= body_size + 1.5 and s["text"].strip()
            ]
            judul_halaman = bersihkan_mojibake(" ".join(span_besar))
            if judul_halaman:
                kategori_hal = klasifikasi_bab(judul_halaman)
                if kategori_hal == "STOP" and page_idx > 40:
                    return records
                if kategori_hal:
                    bab_aktif = kategori_hal
                    subjudul_aktif = judul_halaman[:120]

        # [2/2] Urutkan blok kiri-ke-kanan lalu atas-ke-bawah agar layout 2 kolom tetap urut
        blocks = sorted(page_dict["blocks"], key=lambda b: (int(b["bbox"][0] // 250), b["bbox"][1]))
        paragraf_halaman = []

        for b in blocks:
            if b["type"] != 0:
                continue
            y0, y1 = b["bbox"][1], b["bbox"][3]
            if y0 < h * 0.08 or y1 > h * 0.92:
                continue

            spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue

            teks = " ".join(s["text"].strip() for s in spans)
            teks = re.sub(r"-\s+", "-", " ".join(teks.split()))
            teks = bersihkan_mojibake(teks)
            if not teks:
                continue

            max_font = max(s["size"] for s in spans)

            # Deteksi judul/subjudul per blok berdasarkan ukuran font
            if max_font >= body_size + 1.8 and len(teks.split()) <= 18:
                if not is_daftar_isi:
                    kategori = klasifikasi_bab(teks)
                    if kategori == "STOP" and page_idx > 40:
                        return records
                    if kategori:
                        bab_aktif = kategori
                subjudul_aktif = teks
                continue

            # Ambil paragraf isi hanya jika berada di bab target
            # if bab_aktif in {"Laporan Manajemen", "MD&A"} and is_narasi_indonesia(teks):
            #     paragraf_halaman.append(teks)


            if bab_aktif in {"Laporan Manajemen", "MD&A"}:
                if is_narasi_indonesia(teks):
                    paragraf_halaman.append(teks)
                    STATS_BAHASA["id_lolos"] += 1
                else:
                    STATS_BAHASA["non_id_dibuang"] += 1




        teks_gabung = " ".join(paragraf_halaman)
        # Hapus subjudul kapital ber-font normal di awal blok
        teks_gabung = re.sub(r"^(?:[A-Z0-9&'(),/-]+\s+){3,}", "", teks_gabung).strip()

        if len(teks_gabung.split()) > 30:
            records.append({
                "emiten": pdf_path.stem,
                "kode_emiten": kode_emiten,
                "tahun": tahun,
                "halaman": page_idx + 1,
                "bagian": bab_aktif,
                "subjudul": subjudul_aktif,
                "teks": teks_gabung,
            })

    return records


# Ekstrak semua PDF di folder data_pdf/
BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "data_pdf"
KORPUS_DIR = BASE_DIR / "korpus"
PDF_DIR.mkdir(exist_ok=True)
KORPUS_DIR.mkdir(exist_ok=True)

pdf_files = sorted(PDF_DIR.glob("*.pdf"))
print(f"Ditemukan {len(pdf_files)} file PDF di {PDF_DIR.name}/")

semua_records = []
for pdf_file in pdf_files:
    print(f"Memproses: {pdf_file.name}")
    semua_records.extend(ekstrak_pdf(pdf_file))

if not semua_records:
    print(f"Tidak ada data terekstrak. Pastikan file PDF sudah dimasukkan ke folder '{PDF_DIR.name}/'.")
else:
    df = pd.DataFrame(semua_records)
    output_path = KORPUS_DIR / "01_korpus_narasi.csv"
    df.to_csv(output_path, index=False)
    total_blok = STATS_BAHASA["id_lolos"] + STATS_BAHASA["non_id_dibuang"]
    pct_id = (STATS_BAHASA["id_lolos"] / max(total_blok, 1)) * 100
    print(
        f"Filter Bahasa -> Lolos (ID): {STATS_BAHASA['id_lolos']} blok ({pct_id:.1f}%) | "
        f"Dibuang (EN/Non-narasi): {STATS_BAHASA['non_id_dibuang']} blok"
    )
    
    print(f"Tersimpan {len(df)} baris dari {df['emiten'].nunique()} emiten ke {output_path}.")


