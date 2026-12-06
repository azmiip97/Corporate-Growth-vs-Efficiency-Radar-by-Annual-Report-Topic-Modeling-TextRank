import os
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

INPUT_PATH = "output/03_korpus_preprocessed.csv"
OUTPUT_DIR = "output/"
N_TOPICS = 6                  # Jumlah topik laten yang diekstrak
TOP_N_KEYWORDS = 15           # Jumlah kata kunci teratas per topik
RANDOM_STATE = 42             # Seed agar hasil dekomposisi konsisten
RUN_LDA_BASELINE = False      # Pembanding LDA


def resolve_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise ValueError(
        f"Kolom {label} tidak ditemukan. Kandidat: {candidates}. "
        f"Kolom tersedia: {list(df.columns)}"
    )


def load_corpus(path: str) -> tuple[pd.DataFrame, str, str, str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File korpus tidak ditemukan: {path}")

    df = pd.read_csv(path)

    col_emiten = resolve_column(df, ["emiten", "ticker", "kode_emiten", "perusahaan"], "emiten")
    col_tahun = resolve_column(df, ["tahun", "year", "periode"], "tahun")
    col_text = resolve_column(
        df,
        ["teks_bersih", "clean_text", "text_clean", "preprocessed_text", "text", "konten"],
        "teks bersih",
    )

    # Hapus baris NaN dan seragamkan format teks serta kode emiten
    df = df.dropna(subset=[col_emiten, col_tahun, col_text]).copy()
    df[col_text] = df[col_text].astype(str).str.strip()
    df = df[df[col_text].str.len() > 0].reset_index(drop=True)
    df[col_emiten] = df[col_emiten].astype(str).str.strip().str.upper()

    return df, col_emiten, col_tahun, col_text


def extract_top_keywords(
    components: np.ndarray, feature_names: np.ndarray, top_n: int = 15) -> pd.DataFrame:
    # urutkan bobot fitur dari terbesar ke terkecil untuk mengambil top-N kata kunci tiap topik
    rows = []
    for topic_idx, weights in enumerate(components):
        top_indices = np.argsort(weights)[::-1][:top_n]
        keywords = [feature_names[i] for i in top_indices]
        scores = [round(float(weights[i]), 6) for i in top_indices]
        rows.append(
            {
                "topic_id": f"Topic_{topic_idx + 1}",
                "keywords": ", ".join(keywords),
                "weights": ", ".join(map(str, scores)),
            }
        )
    return pd.DataFrame(rows)


def run_nmf_modeling(
    df: pd.DataFrame, col_emiten: str, col_tahun: str, col_text: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Penyesuaian frekuensi dokumen (min_df & max_df) berdasarkan ukuran korpus
    n_docs = len(df)
    min_df = 2 if n_docs >= 20 else 1
    max_df = 0.90 if n_docs >= 10 else 1.0

    # Ekstraksi fitur TF-IDF (kombinasi unigram dan bigram)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=1500,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,    # Skala logaritmik (1 + log(tf)) untuk meredam dominasi kata berfrekuensi tinggi
    )
    tfidf_matrix = vectorizer.fit_transform(df[col_text])
    feature_names = vectorizer.get_feature_names_out()

    # Faktorisasi matriks TF-IDF (V ≈ W x H) menggunakan NMF
    nmf_model = NMF(
        n_components=N_TOPICS,
        init="nndsvda",       # Inisialisasi berbasis SVD
        random_state=RANDOM_STATE,
        max_iter=500,
    )
    doc_topic_raw = nmf_model.fit_transform(tfidf_matrix)

    # Normalisasi L1 per baris agar bobot topik tiap dokumen berjumlah 1.0 (proporsi)
    row_sums = doc_topic_raw.sum(axis=1, keepdims=True)
    doc_topic_norm = np.divide(
        doc_topic_raw,
        np.maximum(row_sums, 1e-12),  # cegah pembagian dengan nol
    )

    # Gabung matriks proporsi topik dengan metadata emiten dan tahun
    topic_cols = [f"Topic_{i + 1}" for i in range(N_TOPICS)]
    df_weights = pd.DataFrame(doc_topic_norm, columns=topic_cols)
    df_weights.insert(0, col_tahun, df[col_tahun].values)
    df_weights.insert(0, col_emiten, df[col_emiten].values)

    # Agregasi rata-rata proporsi topik per emiten dan tahun, lalu dapat topik dominan tiap emiten
    df_aggregated = (
        df_weights.groupby([col_emiten, col_tahun], as_index=False)[topic_cols]
        .mean()
        .sort_values([col_emiten, col_tahun])
    )
    df_aggregated["dominant_topic"] = df_aggregated[topic_cols].idxmax(axis=1)

    df_keywords = extract_top_keywords(nmf_model.components_, feature_names, TOP_N_KEYWORDS)
    return df_keywords, df_aggregated


def run_lda_baseline(df: pd.DataFrame, col_text: str) -> pd.DataFrame:
    # Penyesuaian batas frekuensi dokumen untuk vektorisasi Bag-of-Words
    n_docs = len(df)
    min_df = 2 if n_docs >= 20 else 1
    max_df = 0.90 if n_docs >= 10 else 1.0

    # LDA memodelkan distribusi frekuensi kemunculan kata menggunakan CountVectorizer
    count_vec = CountVectorizer(
        ngram_range=(1, 2),
        max_features=1500,
        min_df=min_df,
        max_df=max_df,
    )
    bow_matrix = count_vec.fit_transform(df[col_text])
    feature_names = count_vec.get_feature_names_out()

    # Pelatihan model probabilistik Latent Dirichlet Allocation
    lda_model = LatentDirichletAllocation(
        n_components=N_TOPICS,
        doc_topic_prior=0.1,      # Parameter alpha kecil: tiap dokumen fokus pada sedikit topik
        topic_word_prior=0.01,    # Parameter eta kecil: tiap topik didominasi kata kunci spesifik
        learning_method="batch",
        random_state=RANDOM_STATE,
        max_iter=100,
    )
    lda_model.fit(bow_matrix)
    return extract_top_keywords(lda_model.components_, feature_names, TOP_N_KEYWORDS)


os.makedirs(OUTPUT_DIR, exist_ok=True)
df, col_emiten, col_tahun, col_text = load_corpus(INPUT_PATH)

# pemodelan topik utama (NMF)
df_keywords, df_aggregated = run_nmf_modeling(df, col_emiten, col_tahun, col_text)

# hasil kata kunci topik dan skor proporsi per emiten
keywords_path = os.path.join(OUTPUT_DIR, "06_nmf_top15_keywords.csv")
weights_path = os.path.join(OUTPUT_DIR, "06_nmf_bobot_topik_emiten.csv")

df_keywords.to_csv(keywords_path, index=False)
df_aggregated.to_csv(weights_path, index=False)

print("TOP 15 KATA KUNCI PER TOPIK (NMF)")
for _, row in df_keywords.iterrows():
    print(f"{row['topic_id']}: {row['keywords']}\n")

#opsional
if RUN_LDA_BASELINE:
    df_lda_keywords = run_lda_baseline(df, col_text)
    lda_path = os.path.join(OUTPUT_DIR, "06_lda_top15_keywords.csv")
    df_lda_keywords.to_csv(lda_path, index=False)
    print(f"Baseline LDA disimpan ke: {lda_path}")

print(f"File output tersimpan di folder '{OUTPUT_DIR}/'.")



from sklearn.decomposition import TruncatedSVD

def hitung_topic_diversity(components: np.ndarray, feature_names: np.ndarray, top_n: int = 10) -> float:
    top_words = []
    for weights in components:
        idx = np.argsort(weights)[::-1][:top_n]
        top_words.extend(feature_names[i] for i in idx)
    return len(set(top_words)) / max(len(top_words), 1)

def pembandingan_metode_topik(df: pd.DataFrame, col_text: str):
    tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=1500, min_df=2, max_df=0.90, sublinear_tf=True)
    X_tfidf = tfidf_vec.fit_transform(df[col_text])
    terms_tfidf = tfidf_vec.get_feature_names_out()

    count_vec = CountVectorizer(ngram_range=(1, 2), max_features=1500, min_df=2, max_df=0.90)
    X_bow = count_vec.fit_transform(df[col_text])
    terms_bow = count_vec.get_feature_names_out()

    nmf = NMF(n_components=N_TOPICS, init="nndsvda", random_state=RANDOM_STATE, max_iter=500).fit(X_tfidf)
    lda = LatentDirichletAllocation(
        n_components=N_TOPICS, doc_topic_prior=0.1, topic_word_prior=0.01,
        learning_method="batch", random_state=RANDOM_STATE, max_iter=100
    ).fit(X_bow)
    lsa = TruncatedSVD(n_components=N_TOPICS, random_state=RANDOM_STATE).fit(X_tfidf)

    comp_df = pd.DataFrame([
        {
            "Metode": "NMF (Utama)",
            "Representasi": "TF-IDF (Sublinear)",
            "Sifat_Komponen": "Non-negatif & Aditif",
            "Topic_Diversity_Top10": round(hitung_topic_diversity(nmf.components_, terms_tfidf, 10), 4),
            "Sample_Topik_1": ", ".join(terms_tfidf[np.argsort(nmf.components_[0])[::-1][:5]]),
        },
        {
            "Metode": "LDA (Baseline)",
            "Representasi": "Bag-of-Words (Count)",
            "Sifat_Komponen": "Probabilistik (Dirichlet)",
            "Topic_Diversity_Top10": round(hitung_topic_diversity(lda.components_, terms_bow, 10), 4),
            "Sample_Topik_1": ", ".join(terms_bow[np.argsort(lda.components_[0])[::-1][:5]]),
        },
        {
            "Metode": "LSA / TruncatedSVD (Baseline)",
            "Representasi": "TF-IDF (Sublinear)",
            "Sifat_Komponen": "Ortogonal (Ada Nilai Negatif)",
            "Topic_Diversity_Top10": round(hitung_topic_diversity(lsa.components_, terms_tfidf, 10), 4),
            "Sample_Topik_1": ", ".join(terms_tfidf[np.argsort(lsa.components_[0])[::-1][:5]]),
        },
    ])
    comp_path = os.path.join(OUTPUT_DIR, "06_perbandingan_metode_topik.csv")
    comp_df.to_csv(comp_path, index=False)
    print("\nPERBANDINGAN METODE TOPIC MODELING:")
    print(comp_df.to_string(index=False))

pembandingan_metode_topik(df, col_text)



