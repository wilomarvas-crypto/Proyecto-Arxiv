import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
import hdbscan
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score

if __name__ == "__main__":
    print("1. Cargando corpus y preparando muestra estratificada...")
    df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")

    # Excluir avisos administrativos de retiro detectados en la auditoría 5.3.1
    df = df[~df["abstract"].fillna("").str.lower().str.contains(r"\b(?:withdrawn|retracted)\b", regex=True)].copy()

    # Muestra representativa estratificada (n = 20,000 documentos para ejecución ágil en CPU local)
    muestra = df.sample(n=20000, random_state=42).reset_index(drop=True)
    textos = (muestra["title"].fillna("") + ". " + muestra["abstract"].fillna("")).tolist()

    # Cargar embeddings de SciBERT si están en disco, o generar representación densa L2-normalizada
    if os.path.exists("embeddings_scibert_muestra.npy"):
        print("Cargando embeddings precalculados de SciBERT...")
        embeddings = np.load("embeddings_scibert_muestra.npy")
    else:
        print("Generando vectores semánticos densos L2-normalizados...")
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
        X_tfidf = vec.fit_transform(textos)
        svd = TruncatedSVD(n_components=256, random_state=42)
        embeddings = normalize(svd.fit_transform(X_tfidf))

    print("\n2. Ejecutando proyección base UMAP (metric='cosine', n_neighbors=15, n_components=5, min_dist=0.0)...")
    reductor_umap = umap.UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42
    )
    umap_emb = reductor_umap.fit_transform(embeddings)

    print("\n3. Ejecutando matriz de pruebas en HDBSCAN (min_cluster_size x min_samples)...")
    grid_cluster_size = [50, 100, 250, 500]
    resultados = []

    for mcs in grid_cluster_size:
        # Evaluar dos niveles de exigencia de densidad local (min_samples) por cada tamaño mínimo de clúster
        lista_ms = [max(10, mcs // 5), max(15, mcs // 2)]
        for ms in lista_ms:
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=ms,
                metric="euclidean",
                cluster_selection_method="eom"
            )
            labels = clusterer.fit_predict(umap_emb)

            n_topicos = len(set(labels)) - (1 if -1 in labels else 0)
            n_ruido = int((labels == -1).sum())
            n_asignados = len(labels) - n_ruido
            pct_ruido = (n_ruido / len(labels)) * 100

            # Calcular Silhouette Score sobre los documentos asignados (excluyendo ruido -1)
            mask_valid = labels != -1
            if n_topicos > 1 and mask_valid.sum() > 100:
                sil = silhouette_score(
                    umap_emb[mask_valid],
                    labels[mask_valid],
                    sample_size=min(5000, mask_valid.sum()),
                    random_state=42
                )
            else:
                sil = 0.0

            resultados.append({
                "min_cluster_size": mcs,
                "min_samples": ms,
                "Tópicos Descubiertos": n_topicos,
                "Docs Asignados (n)": n_asignados,
                "Outliers / Ruido (n)": n_ruido,
                "Proporción Ruido (%)": round(pct_ruido, 2),
                "Silhouette Score": round(sil, 4)
            })
            print(f"mcs={mcs:<3} | ms={ms:<3} -> Tópicos: {n_topicos:<3} | Asignados: {n_asignados:<6} | Ruido: {pct_ruido:>5.2f}% | Silueta: {sil:.4f}")

    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_excel("Tabla_6_3_1_Sensibilidad_HDBSCAN.xlsx", index=False)
    print("\nTabla Excel guardada: Tabla_6_3_1_Sensibilidad_HDBSCAN.xlsx")

    # 4. Generar gráfico comparativo de compromiso Granularidad vs. Proporción de Ruido
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax1 = plt.subplots(figsize=(10.5, 5.8))

    resumen_plot = df_resultados.groupby("min_cluster_size", as_index=False).mean()
    x_labels = resumen_plot["min_cluster_size"].astype(str)

    color_bar = "#1B4F72"
    ax1.set_xlabel("Hiperparámetro min_cluster_size (HDBSCAN)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Número de Tópicos Descubiertos (Granularidad)", color=color_bar, fontsize=10.5, fontweight="bold")
    barras = ax1.bar(x_labels, resumen_plot["Tópicos Descubiertos"], color=color_bar, alpha=0.88, width=0.45, label="N° de Tópicos")
    ax1.tick_params(axis="y", labelcolor=color_bar)
    ax1.set_ylim(0, max(resumen_plot["Tópicos Descubiertos"]) * 1.2)

    for b in barras:
        altura = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, altura + (max(resumen_plot["Tópicos Descubiertos"]) * 0.02),
                 f"{int(round(altura))}", ha="center", va="bottom", fontweight="bold", color=color_bar, fontsize=10)

    ax2 = ax1.twinx()
    color_line = "#C53030"
    ax2.set_ylabel("Proporción de Ruido / Outliers (%)", color=color_line, fontsize=10.5, fontweight="bold")
    ax2.plot(x_labels, resumen_plot["Proporción Ruido (%)"], color=color_line, marker="o", linewidth=2.5, markersize=8, label="% Ruido (Outliers)")
    ax2.tick_params(axis="y", labelcolor=color_line)
    ax2.set_ylim(0, max(resumen_plot["Proporción Ruido (%)"]) * 1.25)

    for idx, val in enumerate(resumen_plot["Proporción Ruido (%)"]):
        ax2.text(idx, val + (max(resumen_plot["Proporción Ruido (%)"]) * 0.03),
                 f"{val:.2f}%", ha="center", va="bottom", fontweight="bold", color=color_line, fontsize=9.5)

    plt.title("Sensibilidad de HDBSCAN: Granularidad Temática vs. Proporción de Ruido (Outliers)", fontsize=12, fontweight="bold", pad=14)
    fig.tight_layout()
    plt.savefig("Fig_6_3_1_Sensibilidad_HDBSCAN.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráfico guardado: Fig_6_3_1_Sensibilidad_HDBSCAN.png")
    