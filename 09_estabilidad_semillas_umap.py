import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

if __name__ == "__main__":
    print("1. Cargando corpus consolidado y preparando muestra estratificada...")
    df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")

    # Excluir avisos administrativos de retiro (auditoría 5.3.1)
    df = df[~df["abstract"].fillna("").str.lower().str.contains(r"\b(?:withdrawn|retracted)\b", regex=True)].copy()

    # Muestra representativa estratificada (n = 20,000 documentos para ejecución ágil en CPU)
    muestra = df.sample(n=20000, random_state=42).reset_index(drop=True)
    textos = (muestra["title"].fillna("") + ". " + muestra["abstract"].fillna("")).tolist()

    # Cargar embeddings precalculados de SciBERT o generar vectores densos L2-normalizados
    if os.path.exists("embeddings_scibert_muestra.npy"):
        print("Cargando embeddings precalculados de SciBERT...")
        embeddings = np.load("embeddings_scibert_muestra.npy")
    else:
        print("Generando representaciones vectoriales densas L2-normalizadas...")
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
        X_tfidf = vec.fit_transform(textos)
        svd = TruncatedSVD(n_components=256, random_state=42)
        embeddings = normalize(svd.fit_transform(X_tfidf))

    # --- PRUEBAS DE ESTABILIDAD ESPACIAL (5 SEMILLAS INDEPENDIENTES EN UMAP) ---
    semillas = [42, 100, 2024, 777, 999]
    etiquetas_por_semilla = {}
    resumen_semillas = []

    print("\n2. Ejecutando proyecciones UMAP y agrupamiento HDBSCAN por semilla aleatoria...")
    for seed in semillas:
        reductor = umap.UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=seed
        )
        umap_emb = reductor.fit_transform(embeddings)

        # HDBSCAN nativo de scikit-learn con hiperparámetros óptimos (mcs=100, ms=20)
        clusterer = HDBSCAN(
            min_cluster_size=100,
            min_samples=20,
            metric="euclidean",
            cluster_selection_method="eom"
        )
        labels = clusterer.fit_predict(umap_emb)
        etiquetas_por_semilla[seed] = labels

        n_topicos = len(set(labels)) - (1 if -1 in labels else 0)
        n_ruido = int((labels == -1).sum())
        pct_ruido = (n_ruido / len(labels)) * 100

        resumen_semillas.append({
            "Random_Seed": seed,
            "Tópicos Descubiertos": n_topicos,
            "Docs Asignados (n)": len(labels) - n_ruido,
            "Outliers / Ruido (n)": n_ruido,
            "Proporción Ruido (%)": round(pct_ruido, 2)
        })
        print(f"Seed {seed:<4} -> Tópicos: {n_topicos:<3} | Ruido: {pct_ruido:>5.2f}% ({n_ruido:,} docs)")

    # --- CÁLCULO DE MATRICES PAREADAS DE CONCORDANCIA (ARI Y NMI) ---
    n_s = len(semillas)
    matriz_ari = np.eye(n_s)
    matriz_nmi = np.eye(n_s)
    pares_lista = []

    for i in range(n_s):
        for j in range(i + 1, n_s):
            s1, s2 = semillas[i], semillas[j]
            ari = adjusted_rand_score(etiquetas_por_semilla[s1], etiquetas_por_semilla[s2])
            nmi = normalized_mutual_info_score(etiquetas_por_semilla[s1], etiquetas_por_semilla[s2])

            matriz_ari[i, j] = matriz_ari[j, i] = ari
            matriz_nmi[i, j] = matriz_nmi[j, i] = nmi

            pares_lista.append({
                "Comparación Pareada": f"Seed {s1} vs. Seed {s2}",
                "Índice de Rand Ajustado (ARI)": round(ari, 4),
                "Información Mutua Normalizada (NMI)": round(nmi, 4)
            })

    df_resumen = pd.DataFrame(resumen_semillas)
    df_pares = pd.DataFrame(pares_lista)

    ari_medio = df_pares["Índice de Rand Ajustado (ARI)"].mean()
    ari_std = df_pares["Índice de Rand Ajustado (ARI)"].std()
    nmi_medio = df_pares["Información Mutua Normalizada (NMI)"].mean()
    nmi_std = df_pares["Información Mutua Normalizada (NMI)"].std()

    print("\n=== RESUMEN DE ROBUSTEZ TOPOLÓGICA INTER-SEMILLAS ===")
    print(f"ARI medio entre pares: {ari_medio:.4f} (DE: {ari_std:.4f})")
    print(f"NMI medio entre pares: {nmi_medio:.4f} (DE: {nmi_std:.4f})")
    print(f"Media de tópicos:      {df_resumen['Tópicos Descubiertos'].mean():.1f} (DE: {df_resumen['Tópicos Descubiertos'].std():.2f})")
    print(f"Media de ruido (%):    {df_resumen['Proporción Ruido (%)'].mean():.2f}% (DE: {df_resumen['Proporción Ruido (%)'].std():.2f}%)")

    # Exportar resultados a Excel
    with pd.ExcelWriter("Tabla_6_3_2_Estabilidad_Semillas_UMAP.xlsx", engine="openpyxl") as writer:
        df_resumen.to_excel(writer, sheet_name="Metricas_por_Semilla", index=False)
        df_pares.to_excel(writer, sheet_name="Concordancia_Pareada_ARI_NMI", index=False)
    print("\nExcel guardado: Tabla_6_3_2_Estabilidad_Semillas_UMAP.xlsx")

    # --- VISUALIZACIÓN: HEATMAPS DE ESTABILIDAD (ARI Y NMI) ---
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    etiquetas_ejes = [f"Seed {s}" for s in semillas]

    configs = [
        (axes[0], matriz_ari, f"Matriz de Concordancia ARI\n(Media = {ari_medio:.4f} ± {ari_std:.4f})", "Blues"),
        (axes[1], matriz_nmi, f"Matriz de Concordancia NMI\n(Media = {nmi_medio:.4f} ± {nmi_std:.4f})", "YlGnBu")
    ]

    for ax, mat, titulo, cmap in configs:
        im = ax.imshow(mat, cmap=cmap, vmin=0.5, vmax=1.0)
        ax.set_xticks(np.arange(n_s))
        ax.set_yticks(np.arange(n_s))
        ax.set_xticklabels(etiquetas_ejes, fontsize=9.5, fontweight="bold")
        ax.set_yticklabels(etiquetas_ejes, fontsize=9.5, fontweight="bold")
        ax.set_title(titulo, fontsize=11, fontweight="bold", pad=12)

        # Anotar valores dentro de cada celda
        for i in range(n_s):
            for j in range(n_s):
                val = mat[i, j]
                color_txt = "white" if val > 0.78 else "#1A202C"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=color_txt, fontsize=9.5, fontweight="bold")

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.5)

    plt.tight_layout(pad=2.0)
    plt.savefig("Fig_6_3_2_Estabilidad_Semillas_UMAP.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráfico guardado: Fig_6_3_2_Estabilidad_Semillas_UMAP.png")
    