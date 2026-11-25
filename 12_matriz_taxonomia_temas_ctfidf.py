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
    """Asigna una etiqueta conceptual académica y un macro-dominio según los descriptores c-TF-IDF."""
    wset = set(top_words[:8])
    reglas = [
        ({"visual", "multimodal", "modal", "vlm", "captioning"}, "Aprendizaje Multimodal Visión-Lenguaje", "IA Multimodal y Generativa"),
        ({"gaussian", "rendering", "nerf", "reconstruction", "scene"}, "Reconstrucción 3D y Campos de Radiancia (NeRF / 3DGS)", "Visión por Computador (cs.CV)"),
        ({"segmentation", "instance", "semantic", "medical"}, "Segmentación Semántica y de Instancias", "Visión por Computador (cs.CV)"),
        ({"series", "forecasting", "temporal", "lstm"}, "Pronóstico y Modelado de Series Temporales", "Aprendizaje Automático (cs.LG)"),
        ({"gradient", "stochastic", "convex", "convergence", "sgd"}, "Optimización Estocástica y Teoría de Convergencia", "Teoría y Optimización (stat.ML)"),
        ({"graph", "graphs", "node", "gnn", "gnns"}, "Redes Neuronales de Grafos (GNN)", "Aprendizaje Estructurado (cs.LG)"),
        ({"bayesian", "latent", "variational", "posterior"}, "Inferencia Variacional y Modelado Bayesiano", "Estadística Computacional (stat.ML)"),
        ({"agent", "agents", "llm", "agentic", "tool"}, "Agentes Autónomos y Sistemas Multi-Agente basados en LLM", "Procesamiento de Lenguaje Natural (cs.CL)"),
        ({"conformal", "uncertainty", "calibration", "prediction"}, "Predicción Conformal y Cuantificación de Incertidumbre", "Aprendizaje Confiable (stat.ML)"),
        ({"adversarial", "attacks", "attack", "robustness"}, "Seguridad, Robustez y Ataques Adversarios", "IA Confiable y Seguridad (cs.LG)"),
        ({"restoration", "denoising", "quality", "resolution", "fusion"}, "Restauración, Super-Resolución y Calidad de Imagen", "Visión por Computador (cs.CV)"),
        ({"reinforcement", "policy", "reward", "mdp", "q"}, "Aprendizaje por Refuerzo y Optimización de Políticas", "Control y Decisiones (cs.AI)"),
        ({"diffusion", "generative", "synthesis", "editing"}, "Modelos de Difusión y Síntesis Generativa", "IA Multimodal y Generativa"),
        ({"federated", "privacy", "differential", "client"}, "Aprendizaje Federado y Privacidad Diferencial", "IA Distribuida y Privacidad (cs.LG)"),
        ({"speech", "audio", "asr", "acoustic", "speaker"}, "Procesamiento del Habla y Modelado Acústico", "Procesamiento de Audio/Habla (cs.CL)"),
        ({"detection", "object", "bounding", "yolo", "detector"}, "Detección de Objetos en Tiempo Real", "Visión por Computador (cs.CV)"),
        ({"code", "program", "software", "bug", "synthesis"}, "Generación de Código y Síntesis de Programas", "Procesamiento de Lenguaje Natural (cs.CL)"),
        ({"reasoning", "mathematical", "chain", "thought", "logic"}, "Razonamiento Simbólico y Lógico en Modelos de Lenguaje", "Inteligencia Artificial (cs.AI)"),
        ({"quantum", "qubit", "circuit", "variational"}, "Aprendizaje Automático Cuántico (Quantum ML)", "Paradigmas Emergentes (cs.LG)"),
        ({"recommendation", "recommender", "user", "item", "collaborative"}, "Sistemas de Recomendación y Filtrado Colaborativo", "Minería de Datos y Web (cs.IR)")
    ]
    for claves, etiqueta, dominio in reglas:
        if len(wset.intersection(claves)) >= 2:
            return etiqueta, dominio
    # Etiqueta descriptiva automática si no coincide con una regla específica
    principales = " / ".join([w.capitalize() for w in top_words[:3]])
    return f"Línea Especializada en {principales}", "Dominio Interdisciplinar IA"

if __name__ == "__main__":
    print("1. Cargando corpus y ejecutando pipeline óptimo (mcs=100, ms=20)...")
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
    total_validos = len(df_valid)

    # Cálculo de c-TF-IDF sobre todos los clústeres válidos
    docs_por_topico = df_valid.groupby("topic_id")["doc_limpio"].apply(lambda x: " ".join(x)).reset_index()
    vec_ctfidf = CountVectorizer(max_features=15000, stop_words="english")
    tf = vec_ctfidf.fit_transform(docs_por_topico["doc_limpio"]).toarray()
    vocab = np.array(vec_ctfidf.get_feature_names_out())

    tf_norm = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
    avg_palabras = tf.sum() / len(docs_por_topico)
    idf = np.log(1 + (avg_palabras / np.maximum(tf.sum(axis=0, keepdims=True), 1)))
    ctfidf = tf_norm * idf

    # Construir matriz formal ordenada por tamaño de clúster
    conteos = df_valid["topic_id"].value_counts()
    matriz_temas = []

    for idx, row in docs_por_topico.iterrows():
        tid = int(row["topic_id"])
        top_idx = np.argsort(ctfidf[idx])[::-1][:15]
        top_15 = vocab[top_idx].tolist()
        etiqueta, dominio = asignar_etiqueta_conceptual(top_15)
        n_docs = int(conteos[tid])
        anio_mediana = int(df_valid[df_valid["topic_id"] == tid]["published_year"].median())

        matriz_temas.append({
            "ID_Original": tid,
            "Documentos (n)": n_docs,
            "Cuota Asignada (%)": round((n_docs / total_validos) * 100, 2),
            "Año Mediano": anio_mediana,
            "Macro-Eje Disciplinar": dominio,
            "Etiqueta Conceptual Asignada": etiqueta,
            "Top-15 Palabras Clave Discriminantes (c-TF-IDF)": ", ".join(top_15)
        })

    df_taxonomia = pd.DataFrame(matriz_temas).sort_values(by="Documentos (n)", ascending=False).reset_index(drop=True)
    df_taxonomia.insert(0, "Rango_Taxonomico", [f"T-{i+1:02d}" for i in range(len(df_taxonomia))])

    df_taxonomia.to_excel("Tabla_6_5_1_Matriz_Taxonomia_Temas_cTFIDF.xlsx", index=False)
    print(f"\nMatriz completa exportada ({len(df_taxonomia)} tópicos): Tabla_6_5_1_Matriz_Taxonomia_Temas_cTFIDF.xlsx")

    # Mostrar Top 15 en consola
    print("\n=== TOP 15 TÓPICOS DE LA TAXONOMÍA DESCUBIERTA ===")
    for _, r in df_taxonomia.head(15).iterrows():
        print(f"{r['Rango_Taxonomico']} (n={r['Documentos (n)']:<3} | {r['Cuota Asignada (%)']:>4.2f}%) -> {r['Etiqueta Conceptual Asignada']}")
        print(f"    Keywords: {r['Top-15 Palabras Clave Discriminantes (c-TF-IDF)']}")

    # Visualización horizontal del Top-20 de la Taxonomía
    plt.style.use("seaborn-v0_8-whitegrid")
    top20 = df_taxonomia.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 8))

    etiquetas_y = [f"{r['Rango_Taxonomico']} | {r['Etiqueta Conceptual Asignada'][:46]}" for _, r in top20.iterrows()]
    barras = ax.barh(etiquetas_y, top20["Documentos (n)"], color="#1B4F72", height=0.72)

    ax.set_xlabel("Volumen de Documentos en Muestra Representativa (n)", fontsize=10.5, fontweight="bold")
    ax.set_title("Taxonomía Temática: Top 20 Tópicos Científicos Descubiertos mediante BERTopic (c-TF-IDF)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlim(0, max(top20["Documentos (n)"]) * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for b in barras:
        w = b.get_width()
        ax.text(w + 6, b.get_y() + b.get_height() / 2, f"{int(w)} ({w/total_validos*100:.1f}%)", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#2D3748")

    plt.tight_layout()
    plt.savefig("Fig_6_5_1_Taxonomia_Top20_Topicos.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráfico guardado: Fig_6_5_1_Taxonomia_Top20_Topicos.png")
    