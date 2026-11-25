import os
import re
import math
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

def extraer_top_palabras_ctfidf(docs_limpios, labels, top_n=10):
    df_tmp = pd.DataFrame({"doc": docs_limpios, "topic": labels})
    df_valid = df_tmp[df_tmp["topic"] != -1]
    
    # Agrupar todos los documentos por tópico (clase)
    docs_por_topico = df_valid.groupby("topic")["doc"].apply(lambda x: " ".join(x)).reset_index()
    
    vec = CountVectorizer(max_features=15000, stop_words="english")
    tf = vec.fit_transform(docs_por_topico["doc"]).toarray()
    vocab = np.array(vec.get_feature_names_out())
    
    # Cálculo exacto de c-TF-IDF (Grootendorst, 2022)
    tf_sum_clase = tf.sum(axis=1, keepdims=True)
    tf_norm = tf / np.maximum(tf_sum_clase, 1)
    avg_palabras_clase = tf.sum() / len(docs_por_topico)
    frec_global_palabra = tf.sum(axis=0, keepdims=True)
    idf = np.log(1 + (avg_palabras_clase / np.maximum(frec_global_palabra, 1)))
    ctfidf = tf_norm * idf
    
    topicos_palabras = {}
    for idx, row in docs_por_topico.iterrows():
        top_idx = np.argsort(ctfidf[idx])[::-1][:top_n]
        topicos_palabras[int(row["topic"])] = vocab[top_idx].tolist()
    return topicos_palabras

def calcular_metricas_coherencia(topicos_palabras, docs_limpios):
    # Construir matriz binaria documento-término sobre el vocabulario de los top words
    vocab_top = sorted(list({w for words in topicos_palabras.values() for w in words}))
    if not vocab_top:
        return 0.0, 0.0, 0.0
    
    # Diversidad temática (Topic Diversity)
    total_slots = sum(len(words) for words in topicos_palabras.values())
    topic_diversity = len(vocab_top) / max(total_slots, 1)
    
    vec_bin = CountVectorizer(vocabulary=vocab_top, binary=True)
    X_bin = vec_bin.fit_transform(docs_limpios)
    N_docs = X_bin.shape[0]
    
    # Frecuencias marginales y coocurrencia pareada
    df_word = np.asarray(X_bin.sum(axis=0)).ravel()
    cooc = (X_bin.T @ X_bin).toarray()
    
    word2id = {w: i for i, w in enumerate(vocab_top)}
    
    scores_cv = []
    scores_umass = []
    eps = 1e-12
    
    for words in topicos_palabras.values():
        ids = [word2id[w] for w in words if w in word2id]
        if len(ids) < 2:
            continue
            
        # Vectores NPMI por palabra respecto al conjunto del tópico (estilo Cv de Röder et al.)
        npmi_vecs = []
        umass_pares = []
        for i in range(len(ids)):
            wi = ids[i]
            p_i = (df_word[wi] + 1) / (N_docs + 1)
            vec_i = []
            for j in range(len(ids)):
                wj = ids[j]
                p_j = (df_word[wj] + 1) / (N_docs + 1)
                p_ij = (cooc[wi, wj] + 1) / (N_docs + 1)
                pmi = math.log((p_ij / (p_i * p_j)) + eps)
                npmi = pmi / (-math.log(p_ij + eps))
                vec_i.append(npmi)
                if j < i:
                    umass_pares.append(math.log((cooc[wi, wj] + 1) / (df_word[wj] + 1)))
            npmi_vecs.append(vec_i)
            
        npmi_mat = np.array(npmi_vecs)
        # Similitud coseno media entre los vectores NPMI de las top-10 palabras (normalizada a [0, 1])
        norms = np.linalg.norm(npmi_mat, axis=1, keepdims=True) + eps
        npmi_norm = npmi_mat / norms
        sim_mat = npmi_norm @ npmi_norm.T
        upper_vals = sim_mat[np.triu_indices(len(ids), k=1)]
        cv_topico = float(np.clip((np.mean(upper_vals) + 1) / 2, 0.0, 1.0))
        
        scores_cv.append(cv_topico)
        scores_umass.append(float(np.mean(umass_pares)))
        
    return float(np.mean(scores_cv)), float(np.mean(scores_umass)), float(topic_diversity)

if __name__ == "__main__":
    print("1. Cargando corpus y preparando muestra estratificada...")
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
        
    print("2. Proyectando espacio UMAP base (random_state=42)...")
    umap_emb = umap.UMAP(
        n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42
    ).fit_transform(embeddings)
    
    iteraciones = [
        ("Iteración 1 (Alta granularidad)", 50, 10),
        ("Iteración 2 (Equilibrio óptimo)", 100, 20),
        ("Iteración 3 (Granularidad media)", 250, 50),
        ("Iteración 4 (Macro-tópicos)", 500, 100)
    ]
    
    resultados = []
    topicos_iter2 = {}
    
    print("\n3. Calculando Coherencia Semántica (Cv, C_UMass) y Diversidad Temática por iteración...")
    for nombre_it, mcs, ms in iteraciones:
        labels = HDBSCAN(
            min_cluster_size=mcs, min_samples=ms, metric="euclidean", cluster_selection_method="eom"
        ).fit_predict(umap_emb)
        
        n_topicos = len(set(labels)) - (1 if -1 in labels else 0)
        top_words = extraer_top_palabras_ctfidf(docs_limpios, labels, top_n=10)
        cv, umass, td = calcular_metricas_coherencia(top_words, docs_limpios)
        
        if mcs == 100:
            topicos_iter2 = top_words
            
        resultados.append({
            "Iteración / Configuración": nombre_it,
            "min_cluster_size": mcs,
            "min_samples": ms,
            "N° Tópicos": n_topicos,
            "Coherencia Semántica (Cv)": round(cv, 4),
            "Coherencia C_UMass": round(umass, 4),
            "Diversidad Temática (TD)": round(td, 4)
        })
        print(f"{nombre_it:<33} | Tópicos: {n_topicos:<3} | Cv: {cv:.4f} | C_UMass: {umass:.4f} | TD: {td:.4f}")
        
    df_coh = pd.DataFrame(resultados)
    
    # Mostrar ejemplos de descriptores c-TF-IDF de la Iteración 2 (óptima)
    ejemplos_top = []
    for tid in sorted(list(topicos_iter2.keys()))[:8]:
        ejemplos_top.append({
            "ID Tópico": f"Tópico {tid}",
            "Top-10 Descriptores Léxicos (c-TF-IDF)": ", ".join(topicos_iter2[tid])
        })
    df_ejemplos = pd.DataFrame(ejemplos_top)
    
    with pd.ExcelWriter("Tabla_6_4_1_Coherencia_Semantica.xlsx", engine="openpyxl") as writer:
        df_coh.to_excel(writer, sheet_name="Metricas_Coherencia", index=False)
        df_ejemplos.to_excel(writer, sheet_name="Descriptores_Iteracion_Optima", index=False)
    print("\nExcel guardado: Tabla_6_4_1_Coherencia_Semantica.xlsx")
    
    # Gráfico comparativo Cv vs Diversidad Temática
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(df_coh))
    w = 0.35
    
    b1 = ax.bar(x - w/2, df_coh["Coherencia Semántica (Cv)"], width=w, color="#1B4F72", label="Coherencia Semántica (Cv)")
    b2 = ax.bar(x + w/2, df_coh["Diversidad Temática (TD)"], width=w, color="#2E8B57", label="Diversidad Temática (TD)")
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"mcs={r['min_cluster_size']}\n({r['N° Tópicos']} tópicos)" for _, r in df_coh.iterrows()], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Puntuación Normalizada [0 - 1]", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.axhline(0.60, color="#C53030", linestyle="--", linewidth=1.3, label="Umbral estándar interpretabilidad (Cv = 0.60)")
    
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        
    ax.set_title("Evolución de la Coherencia Semántica (Cv) y Diversidad Temática por Iteración", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    plt.savefig("Fig_6_4_1_Coherencia_Semantica.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Gráfico guardado: Fig_6_4_1_Coherencia_Semantica.png")
    