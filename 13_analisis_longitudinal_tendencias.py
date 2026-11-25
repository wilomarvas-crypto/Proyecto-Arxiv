import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

def limpiar_texto_ctfidf(serie_textos, stopwords_extra):
    limpios = []
    for t in serie_textos:
        t = re.sub(r"(\\[a-zA-Z]+|\$[^\$]+\$|https?://\S+)", " ", t.lower())
        tokens = [w for w in re.findall(r"\b[a-z]{3,}\b", t) if w not in stopwords_extra]
        limpios.append(" ".join(tokens))
    return limpios

def asignar_etiqueta_conceptual(top_words):
    wset = set(top_words[:8])
    reglas = [
        ({"visual", "multimodal", "modal", "vlm", "captioning"}, "Aprendizaje Multimodal Visión-Lenguaje"),
        ({"gaussian", "rendering", "nerf", "reconstruction", "scene"}, "Reconstrucción 3D y Campos de Radiancia (3DGS/NeRF)"),
        ({"segmentation", "instance", "semantic", "medical"}, "Segmentación Semántica y de Instancias"),
        ({"series", "forecasting", "temporal", "lstm"}, "Pronóstico y Modelado de Series Temporales"),
        ({"gradient", "stochastic", "convex", "convergence", "sgd"}, "Optimización Estocástica y Convergencia"),
        ({"graph", "graphs", "node", "gnn", "gnns"}, "Redes Neuronales de Grafos (GNN)"),
        ({"bayesian", "latent", "variational", "posterior"}, "Inferencia Variacional y Modelado Bayesiano"),
        ({"agent", "agents", "llm", "agentic", "tool"}, "Agentes Autónomos y Sistemas Multi-Agente LLM"),
        ({"conformal", "uncertainty", "calibration", "prediction"}, "Predicción Conformal y Cuantificación de Incertidumbre"),
        ({"adversarial", "attacks", "attack", "robustness"}, "Seguridad, Robustez y Ataques Adversarios"),
        ({"restoration", "denoising", "quality", "resolution", "fusion"}, "Restauración, Super-Resolución y Calidad de Imagen"),
        ({"reinforcement", "policy", "reward", "mdp", "q"}, "Aprendizaje por Refuerzo y Políticas"),
        ({"diffusion", "generative", "synthesis", "editing"}, "Modelos de Difusión y Síntesis Generativa"),
        ({"federated", "privacy", "differential", "client"}, "Aprendizaje Federado y Privacidad Diferencial"),
        ({"speech", "audio", "asr", "acoustic", "speaker"}, "Procesamiento del Habla y Modelado Acústico"),
        ({"detection", "object", "bounding", "yolo", "detector"}, "Detección de Objetos en Tiempo Real"),
        ({"code", "program", "software", "bug", "synthesis"}, "Generación de Código y Síntesis de Programas"),
        ({"reasoning", "mathematical", "chain", "thought", "logic"}, "Razonamiento Lógico en Modelos de Lenguaje"),
        ({"quantum", "qubit", "circuit", "variational"}, "Aprendizaje Automático Cuántico (Quantum ML)"),
        ({"recommendation", "recommender", "user", "item", "collaborative"}, "Sistemas de Recomendación y Filtrado Colaborativo")
    ]
    for claves, etiqueta in reglas:
        if len(wset.intersection(claves)) >= 2:
            return etiqueta
    return " / ".join([w.capitalize() for w in top_words[:3]])

if __name__ == "__main__":
    print("1. Cargando corpus y reconstruyendo asignación temática óptima...")
    df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")
    df = df[~df["abstract"].fillna("").str.lower().str.contains(r"\b(?:withdrawn|retracted)\b", regex=True)].copy()

    muestra = df.sample(n=20000, random_state=42).reset_index(drop=True)
    textos_crudos = (muestra["title"].fillna("") + ". " + muestra["abstract"].fillna("")).tolist()

    stopwords_acad = {
        "paper", "propose", "proposed", "method", "methods", "approach", "approaches",
        "result", "results", "show", "shows", "shown", "model", "models", "modeling",
        "based", "using", "used", "use", "performance", "task", "tasks", "dataset",
        "datasets", "state", "art", "experiment", "experiments", "experimental",
        "present", "presents", "presented", "work", "study", "new", "novel",
        "problem", "problems", "data", "algorithm", "algorithms", "framework",
        "improve", "improves", "improved", "improvement", "achieve", "achieves",
        "achieved", "demonstrate", "demonstrates", "evaluate", "evaluated", "evaluation",
        "existing", "different", "various", "however", "also", "two", "one", "first", "can"
    }
    docs_limpios = limpiar_texto_ctfidf(textos_crudos, stopwords_acad)

    if os.path.exists("embeddings_scibert_muestra.npy"):
        embeddings = np.load("embeddings_scibert_muestra.npy")
    else:
        vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")
        svd = TruncatedSVD(n_components=256, random_state=42)
        embeddings = normalize(svd.fit_transform(vec.fit_transform(textos_crudos)))

    umap_emb = umap.UMAP(
        n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42
    ).fit_transform(embeddings)

    labels = HDBSCAN(
        min_cluster_size=100, min_samples=20, metric="euclidean", cluster_selection_method="eom"
    ).fit_predict(umap_emb)

    muestra["topic_id"] = labels
    muestra["doc_limpio"] = docs_limpios
    df_valid = muestra[muestra["topic_id"] != -1].copy()

    # Extraer descriptores c-TF-IDF
    docs_por_topico = df_valid.groupby("topic_id")["doc_limpio"].apply(lambda x: " ".join(x)).reset_index()
    vec_ctfidf = CountVectorizer(max_features=15000, stop_words="english")
    tf = vec_ctfidf.fit_transform(docs_por_topico["doc_limpio"]).toarray()
    vocab = np.array(vec_ctfidf.get_feature_names_out())
    tf_norm = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
    idf = np.log(1 + ((tf.sum() / len(docs_por_topico)) / np.maximum(tf.sum(axis=0, keepdims=True), 1)))
    ctfidf = tf_norm * idf

    mapa_nombres = {}
    for idx, row in docs_por_topico.iterrows():
        tid = int(row["topic_id"])
        top_10 = vocab[np.argsort(ctfidf[idx])[::-1][:10]].tolist()
        mapa_nombres[tid] = asignar_etiqueta_conceptual(top_10)

    # 2. Tabla dinámica anual (2007 - 2026) por tópico
    anios_todos = list(range(2007, 2027))
    totales_anuales = df_valid["published_year"].value_counts().reindex(anios_todos, fill_value=1)

    tabla_anual = pd.crosstab(df_valid["topic_id"], df_valid["published_year"]).reindex(columns=anios_todos, fill_value=0)
    # Cuota relativa anual (%) para neutralizar el sesgo de crecimiento del repositorio
    tabla_cuota_rel = tabla_anual.div(totales_anuales, axis=1) * 100

    # 3. Calcular CAGR (2016 - 2025, 9 periodos cerrados) e Índice de Variación Interanual Reciente (IVIR)
    analisis_tendencias = []
    for tid in tabla_anual.index:
        serie_abs = tabla_anual.loc[tid]
        serie_rel = tabla_cuota_rel.loc[tid]

        v_2016 = serie_abs[2016]
        v_2025 = serie_abs[2025]
        # CAGR suavizado (+1) sobre década consolidada 2016-2025 (9 intervalos)
        cagr_16_25 = (((v_2025 + 1) / (v_2016 + 1)) ** (1 / 9) - 1) * 100

        # Variación interanual media 2021-2025 (%)
        yoy_vals = []
        for y in range(2021, 2026):
            prev = serie_abs[y - 1]
            curr = serie_abs[y]
            yoy_vals.append(((curr - prev) / max(prev, 1)) * 100)
        yoy_medio_reciente = float(np.mean(yoy_vals))

        # Índice de Variación de Cuota Relativa: Promedio (2024-2026) vs Promedio (2018-2022)
        cuota_prev = serie_rel.loc[2018:2022].mean()
        cuota_rec = serie_rel.loc[2024:2026].mean()
        ivir_cuota = ((cuota_rec - cuota_prev) / max(cuota_prev, 0.05)) * 100

        anio_mediana = int(df_valid[df_valid["topic_id"] == tid]["published_year"].median())
        total_docs = int(serie_abs.sum())

        # Regla de clasificación tripartita
        if ivir_cuota > 35 and cagr_16_25 > 22:
            patron = "Emergente / Explosivo"
        elif ivir_cuota < -25 or cagr_16_25 < 8:
            patron = "En Declive Relativo / Maduro"
        else:
            patron = "Consolidado / Estructural"

        analisis_tendencias.append({
            "Topic_ID": tid,
            "Línea de Investigación": mapa_nombres[tid],
            "Total Docs (n)": total_docs,
            "Año Mediano": anio_mediana,
            "Docs 2016": int(v_2016),
            "Docs 2025": int(v_2025),
            "Docs 2026 (Parcial)": int(serie_abs[2026]),
            "CAGR 2016–2025 (%)": round(cagr_16_25, 2),
            "Var. Interanual Media 21–25 (%)": round(yoy_medio_reciente, 2),
            "Cuota Rel. 18–22 (%)": round(cuota_prev, 2),
            "Cuota Rel. 24–26 (%)": round(cuota_rec, 2),
            "Índice Var. Cuota IVIR (%)": round(ivir_cuota, 1),
            "Patrón Evolutivo": patron
        })

    df_tend = pd.DataFrame(analisis_tendencias).sort_values(by="Total Docs (n)", ascending=False).reset_index(drop=True)

    # Resumen por patrón evolutivo
    resumen_patrones = df_tend.groupby("Patrón Evolutivo", as_index=False).agg(
        Numero_Topicos=("Topic_ID", "count"),
        Documentos_Totales=("Total Docs (n)", "sum"),
        CAGR_Medio_Pct=("CAGR 2016–2025 (%)", "mean"),
        IVIR_Medio_Pct=("Índice Var. Cuota IVIR (%)", "mean")
    )
    resumen_patrones["CAGR_Medio_Pct"] = resumen_patrones["CAGR_Medio_Pct"].round(2)
    resumen_patrones["IVIR_Medio_Pct"] = resumen_patrones["IVIR_Medio_Pct"].round(2)

    print("\n=== RESUMEN DE CLASIFICACIÓN LONGITUDINAL POR PATRÓN EVOLUTIVO ===")
    print(resumen_patrones.to_string(index=False))

    print("\n=== EJEMPLOS REPRESENTATIVOS POR PATRÓN (TOP 25 TÓPICOS) ===")
    top25 = df_tend.head(25)
    for pat in ["Emergente / Explosivo", "Consolidado / Estructural", "En Declive Relativo / Maduro"]:
        sub = top25[top25["Patrón Evolutivo"] == pat].head(4)
        print(f"\n--- {pat.upper()} ---")
        for _, r in sub.iterrows():
            print(f"  * {r['Línea de Investigación']} (n={r['Total Docs (n)']}) | CAGR: {r['CAGR 2016–2025 (%)']}% | IVIR Cuota: {r['Índice Var. Cuota IVIR (%)']:+.1f}% | Mediana: {r['Año Mediano']}")

    # Exportar Excel completo con 3 hojas
    tabla_anual_export = tabla_anual.copy()
    tabla_anual_export.insert(0, "Línea de Investigación", [mapa_nombres[i] for i in tabla_anual_export.index])

    with pd.ExcelWriter("Tabla_6_5_2_Analisis_Longitudinal_Tendencias.xlsx", engine="openpyxl") as writer:
        df_tend.to_excel(writer, sheet_name="Clasificacion_CAGR_Tendencias", index=False)
        resumen_patrones.to_excel(writer, sheet_name="Resumen_por_Patron", index=False)
        tabla_anual_export.to_excel(writer, sheet_name="Serie_Anual_2007_2026")
    print("\nExcel guardado: Tabla_6_5_2_Analisis_Longitudinal_Tendencias.xlsx")

    # 4. Visualización comparativa: Trayectorias de Cuota Relativa Anual (2015–2026) por Arquetipo
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    anios_plot = list(range(2015, 2027))

    # Panel A: Evolución de Cuota Relativa (%) de 6 líneas arquetípicas
    arquetipos = []
    for pat in ["Emergente / Explosivo", "Consolidado / Estructural", "En Declive Relativo / Maduro"]:
        candidatos = df_tend[df_tend["Patrón Evolutivo"] == pat].head(2)
        for _, c in candidatos.iterrows():
            arquetipos.append((c["Topic_ID"], c["Línea de Investigación"], pat))

    colores_pat = {
        "Emergente / Explosivo": ["#DC2626", "#EA580C"],
        "Consolidado / Estructural": ["#1D4ED8", "#0284C7"],
        "En Declive Relativo / Maduro": ["#4B5563", "#9CA3AF"]
    }
    cont_color = {"Emergente / Explosivo": 0, "Consolidado / Estructural": 0, "En Declive Relativo / Maduro": 0}

    for tid, nombre, pat in arquetipos:
        c = colores_pat[pat][cont_color[pat]]
        cont_color[pat] += 1
        serie = tabla_cuota_rel.loc[tid, anios_plot]
        etiqueta_corta = f"[{pat.split()[0]}] {nombre[:32]}"
        axes[0].plot(anios_plot, serie.values, marker="o", linewidth=2.2, markersize=5, color=c, label=etiqueta_corta)

    axes[0].set_title("Dinámica de Cuota Relativa Anual por Arquetipo (2015–2026)", fontsize=11, fontweight="bold", pad=12)
    axes[0].set_xlabel("Año de Publicación", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Participación Relativa Anual (% del Corpus)", fontsize=10, fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Mapa de Dispersión CAGR vs Índice de Variación de Cuota (Top 25 Tópicos)
    colores_scatter = {
        "Emergente / Explosivo": "#DC2626",
        "Consolidado / Estructural": "#1D4ED8",
        "En Declive Relativo / Maduro": "#6B7280"
    }
    for pat, grp in top25.groupby("Patrón Evolutivo"):
        axes[1].scatter(
            grp["CAGR 2016–2025 (%)"],
            grp["Índice Var. Cuota IVIR (%)"],
            s=grp["Total Docs (n)"] * 0.65,
            color=colores_scatter[pat],
            alpha=0.82,
            edgecolors="black",
            linewidth=0.8,
            label=pat
        )
        for _, row in grp.head(3).iterrows():
            axes[1].annotate(
                row["Línea de Investigación"][:24],
                (row["CAGR 2016–2025 (%)"], row["Índice Var. Cuota IVIR (%)"]),
                xytext=(5, 5), textcoords="offset points", fontsize=7.8, fontweight="bold"
            )

    axes[1].axhline(0, color="#718096", linestyle="--", linewidth=1)
    axes[1].axvline(22, color="#718096", linestyle=":", linewidth=1)
    axes[1].set_title("Clasificación de Tendencias: CAGR (2016–2025) vs. Variación de Cuota", fontsize=11, fontweight="bold", pad=12)
    axes[1].set_xlabel("Tasa de Crecimiento Anual Compuesto - CAGR (%)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Índice de Variación de Cuota Relativa IVIR (%)", fontsize=10, fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout(pad=2.0)
    plt.savefig("Fig_6_5_2_Dinamica_Longitudinal_Tendencias.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráfico guardado: Fig_6_5_2_Dinamica_Longitudinal_Tendencias.png")
    