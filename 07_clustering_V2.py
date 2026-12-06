import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity

OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)

TOPIC_COLS = [f"Topic_{i}" for i in range(1, 7)]
TOPIC_LABELS = [
    "T1: Tata Kelola",
    "T2: Disiplin Keuangan",
    "T3: Makro & Industri",
    "T4: Produksi Komoditas",
    "T5: Ekspansi & Digital",
    "T6: Kepatuhan Regulasi",
]


def load_data():
    df_yoy = pd.read_csv(os.path.join(OUT_DIR, "04_yoy_similarity.csv"))
    df_yoy_bag = pd.read_csv(os.path.join(OUT_DIR, "04_yoy_similarity_per_bagian.csv"))
    df_tr = pd.read_csv(os.path.join(OUT_DIR, "05_textrank_ringkasan.csv"))
    df_nmf = pd.read_csv(os.path.join(OUT_DIR, "06_nmf_bobot_topik_emiten.csv"))

    if "kode_emiten" not in df_nmf.columns:
        df_nmf["kode_emiten"] = (
            df_nmf["emiten"].astype(str).str.split("_").str[0].str.strip().str.upper()
        )
    return df_yoy, df_yoy_bag, df_tr, df_nmf


def build_master_table(df_yoy, df_yoy_bag, df_tr, df_nmf):
    df_nmf["skor_growth"] = df_nmf["Topic_5"]
    df_nmf["skor_efficiency"] = df_nmf["Topic_1"] + df_nmf["Topic_2"] + df_nmf["Topic_6"]
    df_nmf["skor_makro_sektor"] = df_nmf["Topic_3"] + df_nmf["Topic_4"]

    nmf_24 = df_nmf[df_nmf["tahun"] == 2024].set_index("kode_emiten")
    nmf_25 = df_nmf[df_nmf["tahun"] == 2025].set_index("kode_emiten")
    tr_25 = df_tr[df_tr["tahun"] == 2025].set_index("kode_emiten")[
        ["rasio_kompresi_pct", "ringkasan"]
    ]

    topic_sims = {
        code: float(
            cosine_similarity(
                nmf_24.loc[code, TOPIC_COLS].values.reshape(1, -1),
                nmf_25.loc[code, TOPIC_COLS].values.reshape(1, -1),
            )[0, 0]
        )
        for code in nmf_25.index
    }

    master = (
        df_yoy.set_index("kode_emiten")
        .join(df_yoy_bag.set_index("kode_emiten"))
        .join(pd.Series(topic_sims, name="topic_cosine_similarity"))
        .join(
            pd.DataFrame(
                {
                    "topik_dominan_2024": nmf_24["dominant_topic"],
                    "topik_dominan_2025": nmf_25["dominant_topic"],
                    "growth_2024": nmf_24["skor_growth"],
                    "growth_2025": nmf_25["skor_growth"],
                    "delta_growth": nmf_25["skor_growth"] - nmf_24["skor_growth"],
                    "efficiency_2024": nmf_24["skor_efficiency"],
                    "efficiency_2025": nmf_25["skor_efficiency"],
                    "delta_efficiency": nmf_25["skor_efficiency"] - nmf_24["skor_efficiency"],
                    "makro_sektor_2025": nmf_25["skor_makro_sektor"],
                }
            )
        )
        .join(nmf_25[TOPIC_COLS])
        .join(tr_25)
        .reset_index()
    )

    med_g = float(master["growth_2025"].median())
    med_e = float(master["efficiency_2025"].median())

    def assign_quadrant(row):
        g_high, e_high = row["growth_2025"] >= med_g, row["efficiency_2025"] >= med_e
        if g_high and not e_high:
            return "Offensive Growth"
        if not g_high and e_high:
            return "Defensive Efficiency"
        if g_high and e_high:
            return "Ambidextrous"
        return "Sectoral & Macro Focus"

    master["kuadran_radar_2025"] = master.apply(assign_quadrant, axis=1)
    return master, med_g, med_e


def evaluate_clustering(master):
    X = master[TOPIC_COLS].values
    records = [
        {
            "metode": "Kuadran Median (Domain Rule)",
            "jumlah_cluster": 4,
            "silhouette_score": silhouette_score(X, master["kuadran_radar_2025"]),
            "davies_bouldin_index": davies_bouldin_score(X, master["kuadran_radar_2025"]),
            "calinski_harabasz_index": calinski_harabasz_score(X, master["kuadran_radar_2025"]),
        }
    ]

    for k in [3, 4]:
        lbl_km = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)
        lbl_agg = AgglomerativeClustering(
            n_clusters=k, metric="euclidean", linkage="average"
        ).fit_predict(X)

        for name, labels in [
            (f"K-Means (k={k})", lbl_km),
            (f"Hierarchical Average Linkage (k={k})", lbl_agg),
        ]:
            records.append(
                {
                    "metode": name,
                    "jumlah_cluster": k,
                    "silhouette_score": silhouette_score(X, labels),
                    "davies_bouldin_index": davies_bouldin_score(X, labels),
                    "calinski_harabasz_index": calinski_harabasz_score(X, labels),
                }
            )

        if k == 4:
            master["cluster_kmeans_4"] = lbl_km
            master["cluster_hierarchical_4"] = lbl_agg

    return pd.DataFrame(records)







def plot_dashboard(master, med_g, med_e, output_path):
    X = master[TOPIC_COLS].values
    fig = plt.figure(figsize=(15.5, 11.5))

    # 1. Quadrant Scatter Plot
    ax1 = fig.add_subplot(2, 2, 1)
    palette = {
        "Offensive Growth": "#1f77b4",
        "Defensive Efficiency": "#d62728",
        "Ambidextrous": "#2ca02c",
        "Sectoral & Macro Focus": "#ff7f0e",
    }
    for kuadran, grp in master.groupby("kuadran_radar_2025"):
        ax1.scatter(
            grp["efficiency_2025"],
            grp["growth_2025"],
            s=grp["cosine_similarity"] * 220,
            color=palette[kuadran],
            alpha=0.82,
            edgecolors="black",
            linewidth=0.8,
            label=kuadran,
        )
    for _, r in master.iterrows():
        ax1.annotate(
            r["kode_emiten"],
            (r["efficiency_2025"] + 0.008, r["growth_2025"] + 0.008),
            fontsize=8,
        )
    ax1.axvline(med_e, color="gray", linestyle="--", linewidth=1)
    ax1.axhline(med_g, color="gray", linestyle="--", linewidth=1)
    ax1.set_title("1. Peta Kuadran Strategi 2025 (Ukuran = Lexical YoY Cosine)")
    ax1.set_xlabel("Defensive Efficiency (T1 + T2 + T6)")
    ax1.set_ylabel("Offensive Growth (T5)")
    ax1.legend(loc="upper right", fontsize=8)

    # 2. Slope Chart Top 7 Movers
    ax2 = fig.add_subplot(2, 2, 2)
    top_movers = (
        master.reindex(master["delta_growth"].abs().sort_values(ascending=False).index)
        .head(7)
        .sort_values("growth_2024")
    )
    left_pos = []
    for _, r in top_movers.iterrows():
        warna = "#1f77b4" if r["delta_growth"] >= 0 else "#d62728"
        ax2.plot([0, 1], [r["growth_2024"], r["growth_2025"]], marker="o", color=warna, linewidth=1.8)
        y_left = r["growth_2024"]
        for prev_y in left_pos:
            if abs(y_left - prev_y) < 0.018:
                y_left = prev_y + 0.018
        left_pos.append(y_left)
        ax2.text(-0.04, y_left, f"{r['kode_emiten']} ({r['growth_2024']:.2f})", ha="right", va="center", fontsize=8)
        ax2.text(1.04, r["growth_2025"], f"{r['kode_emiten']} ({r['growth_2025']:.2f})", ha="left", va="center", fontsize=8)
    ax2.set_xlim(-0.38, 1.38)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Tahun 2024", "Tahun 2025"])
    ax2.set_ylabel("Proporsi Topik Growth (Topic_5)")
    ax2.set_title("2. Slope Chart Pergeseran Narasi Growth (Top 7 Movers)")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)

    # 3. Dendrogram Hierarchical Clustering
    ax3 = fig.add_subplot(2, 2, 3)
    dendrogram(
        linkage(X, method="average", metric="euclidean"),
        labels=master["kode_emiten"].tolist(),
        leaf_rotation=45,
        leaf_font_size=8.5,
        ax=ax3,
    )
    ax3.set_title("3. Dendrogram Hierarchical Clustering (Average Linkage, 6 Topik)")
    ax3.set_ylabel("Jarak Euclidean")

    # 4. Radar Chart 3 Emiten Kontras
    ax4 = fig.add_subplot(2, 2, 4, polar=True)
    angles = np.linspace(0, 2 * np.pi, len(TOPIC_COLS), endpoint=False).tolist()
    angles += angles[:1]
    for kode, warna, label_leg in [
        ("ARTO", "#1f77b4", "ARTO (Offensive Growth)"),
        ("ADCP", "#d62728", "ADCP (Defensive Shift)"),
        ("AGAR", "#2ca02c", "AGAR (Ambidextrous)"),
    ]:
        sub = master[master["kode_emiten"] == kode]
        if not sub.empty:
            vals = [sub.iloc[0][c] for c in TOPIC_COLS]
            vals += vals[:1]
            ax4.plot(angles, vals, color=warna, linewidth=1.8, label=label_leg)
            ax4.fill(angles, vals, color=warna, alpha=0.12)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(TOPIC_LABELS, fontsize=8)
    ax4.set_title("4. Radar Profil 6 Topik NMF (Emiten Kontras 2025)", pad=22)
    ax4.legend(loc="upper left", bbox_to_anchor=(1.08, 1.05), fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()





df_yoy, df_yoy_bag, df_tr, df_nmf = load_data()
master, med_g, med_e = build_master_table(df_yoy, df_yoy_bag, df_tr, df_nmf)
df_eval = evaluate_clustering(master)

csv_master = os.path.join(OUT_DIR, "07_clustering_emiten.csv")
csv_eval = os.path.join(OUT_DIR, "07_evaluasi_clustering.csv")
img_out = os.path.join(OUT_DIR, "07_clustering_radar_2025.png")

master.to_csv(csv_master, index=False)
df_eval.to_csv(csv_eval, index=False)
plot_dashboard(master, med_g, med_e, img_out)

print("Evaluasi Clustering:")
print(df_eval.round(4).to_string(index=False))
print(f"\nOutput tersimpan di:\n- {csv_master}\n- {csv_eval}\n- {img_out}")


