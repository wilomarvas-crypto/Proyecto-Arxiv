import os
import re
import numpy as np
import pandas as pd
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
        ({"visual", "multimodal", "modal", "vlm", "captioning"}, "Aprendizaje Multimodal Visión-Lenguaje", "IA Multimodal y Generativa"),
        ({"gaussian", "rendering", "nerf", "reconstruction", "scene"}, "Reconstrucción 3D y Campos de Radiancia", "Visión por Computador"),
        ({"segmentation", "instance", "semantic", "medical"}, "Segmentación Semántica y de Instancias", "Visión por Computador"),
        ({"series", "forecasting", "temporal", "lstm"}, "Pronóstico de Series Temporales", "Aprendizaje Automático"),
        ({"gradient", "stochastic", "convex", "convergence", "sgd"}, "Optimización Estocástica y Convergencia", "Teoría y Optimización"),
        ({"graph", "graphs", "node", "gnn", "gnns"}, "Redes Neuronales de Grafos (GNN)", "Aprendizaje Estructurado"),
        ({"bayesian", "latent", "variational", "posterior"}, "Inferencia Variacional Bayesiana", "Estadística Computacional"),
        ({"agent", "agents", "llm", "agentic", "tool"}, "Agentes Autónomos y Multi-Agente LLM", "Procesamiento de Lenguaje Natural"),
        ({"conformal", "uncertainty", "calibration", "prediction"}, "Predicción Conformal e Incertidumbre", "IA Confiable y Seguridad"),
        ({"adversarial", "attacks", "attack", "robustness"}, "Seguridad y Ataques Adversarios", "IA Confiable y Seguridad"),
        ({"restoration", "denoising", "quality", "resolution", "fusion"}, "Restauración y Calidad de Imagen", "Visión por Computador"),
        ({"federated", "privacy", "differential", "client"}, "Aprendizaje Federado y Privacidad", "IA Distribuida y Privacidad"),
        ({"code", "program", "software", "bug", "synthesis"}, "Generación de Código y Programas", "Procesamiento de Lenguaje Natural"),
        ({"diffusion", "generative", "synthesis", "editing"}, "Modelos de Difusión Generativa", "IA Multimodal y Generativa"),
        ({"speech", "audio", "asr", "acoustic", "speaker"}, "Procesamiento del Habla y Audio", "Procesamiento de Lenguaje Natural")
    ]
    for claves, etiqueta, eje in reglas:
        if len(wset.intersection(claves)) >= 2:
            return etiqueta, eje
    return " / ".join([w.capitalize() for w in top_words[:3]]), "Dominio Interdisciplinar IA"

if __name__ == "__main__":
    print("1. Cargando corpus y reconstruyendo modelo temático óptimo...")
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

    # Proyección 5D para agrupamiento HDBSCAN
    umap_5d = umap.UMAP(
        n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42
    ).fit_transform(embeddings)

    clusterer = HDBSCAN(
        min_cluster_size=100, min_samples=20, metric="euclidean", cluster_selection_method="eom"
    )
    labels = clusterer.fit_predict(umap_5d)
    probs = clusterer.probabilities_

    # Proyección 2D (UMAP_X, UMAP_Y) optimizada para renderizado visual en Power BI (min_dist=0.1)
    print("2. Calculando coordenadas cartesianas 2D (UMAP_X, UMAP_Y) para mapa visual...")
    umap_2d = umap.UMAP(
        n_neighbors=15, n_components=2, min_dist=0.1, metric="cosine", random_state=42
    ).fit_transform(embeddings)

    # Extraer descriptores c-TF-IDF
    muestra["topic_id"] = labels
    muestra["doc_limpio"] = docs_limpios
    df_valid = muestra[muestra["topic_id"] != -1]

    docs_por_topico = df_valid.groupby("topic_id")["doc_limpio"].apply(lambda x: " ".join(x)).reset_index()
    vec_ctfidf = CountVectorizer(max_features=15000, stop_words="english")
    tf = vec_ctfidf.fit_transform(docs_por_topico["doc_limpio"]).toarray()
    vocab = np.array(vec_ctfidf.get_feature_names_out())
    tf_norm = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
    idf = np.log(1 + ((tf.sum() / len(docs_por_topico)) / np.maximum(tf.sum(axis=0, keepdims=True), 1)))
    ctfidf = tf_norm * idf

    mapa_info = {-1: ("Frontera Interdisciplinar / Ruido", "Frontera Transversal", "transversal, hibrido, frontera")}
    for idx, row in docs_por_topico.iterrows():
        tid = int(row["topic_id"])
        top_8 = vocab[np.argsort(ctfidf[idx])[::-1][:8]].tolist()
        etiqueta, eje = asignar_etiqueta_conceptual(top_8)
        mapa_info[tid] = (etiqueta, eje, ", ".join(top_8[:5]))

    # Ensamblar tabla analítica plana (Star Schema Fact Table) lista para Power BI
    df_pbi = pd.DataFrame({
        "arXiv_ID": muestra["arxiv_id"].astype(str),
        "Titulo": muestra["title"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip(),
        "Anio": muestra["published_year"].astype(int),
        "Periodo_Evolutivo": pd.cut(
            muestra["published_year"],
            bins=[2006, 2013, 2017, 2022, 2026],
            labels=["2007-2013 (Clásico)", "2014-2017 (Deep Learning)", "2018-2022 (Transformers)", "2023-2026 (IA Generativa)"]
        ).astype(str),
        "Categoria_Primaria": muestra["primary_category"].astype(str),
        "Topic_ID": labels.astype(int),
        "Estado_Asignacion": np.where(labels == -1, "Frontera / Outlier (-1)", "Núcleo Temático"),
        "Etiqueta_Topico": [mapa_info[t][0] for t in labels],
        "Macro_Eje_Disciplinar": [mapa_info[t][1] for t in labels],
        "Palabras_Clave_Top5": [mapa_info[t][2] for t in labels],
        "Probabilidad_Pertenencia": np.round(probs, 4),
        "UMAP_X": np.round(umap_2d[:, 0], 5),
        "UMAP_Y": np.round(umap_2d[:, 1], 5),
        "URL_arXiv": "https://arxiv.org/abs/" + muestra["arxiv_id"].astype(str)
    })

    df_pbi.to_parquet("dataset_visualizacion_powerbi.parquet", index=False)
    df_pbi.to_csv("dataset_visualizacion_powerbi.csv", index=False, encoding="utf-8-sig")

    print("\n=== DATASET CONSOLIDADO PARA POWER BI EXPORTADO EXITOSAMENTE ===")
    print(f"Dimensiones de la tabla: {df_pbi.shape[0]:,} filas x {df_pbi.shape[1]} columnas")
    print("Archivos generados: dataset_visualizacion_powerbi.parquet y dataset_visualizacion_powerbi.csv")
    print("\nVista previa de los primeros 5 registros:")
    print(df_pbi[["arXiv_ID", "Anio", "Categoria_Primaria", "Topic_ID", "Etiqueta_Topico", "UMAP_X", "UMAP_Y"]].head(5).to_string(index=False))
    