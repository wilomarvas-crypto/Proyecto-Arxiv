import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
import spacy

def extraer_top_ngramas(corpus, rango_n=(1, 1), top_k=15):
    vectorizador = CountVectorizer(ngram_range=rango_n, max_features=10000)
    matriz = vectorizador.fit_transform(corpus)
    conteos = matriz.sum(axis=0)
    frecuencias = [(palabra, int(conteos[0, idx])) for palabra, idx in vectorizador.vocabulary_.items()]
    return sorted(frecuencias, key=lambda x: x[1], reverse=True)[:top_k]

def preprocesar_corpus(serie_textos, nlp, stopwords_academicas):
    textos_limpios = []
    for doc in nlp.pipe(serie_textos, batch_size=1000, n_process=1):
        lemas = [
            token.lemma_ for token in doc
            if token.is_alpha
            and not token.is_stop
            and len(token.lemma_) > 2
            and token.lemma_ not in stopwords_academicas
        ]
        textos_limpios.append(" ".join(lemas))
    return textos_limpios

def graficar_comparativa(datos_antes, datos_despues, tipo_ngrama, nombre_archivo):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    
    configuraciones = [
        (axes[0], datos_antes, f"Top 15 {tipo_ngrama} — Antes de Limpieza (Texto Crudo)", "#7F8C8D"),
        (axes[1], datos_despues, f"Top 15 {tipo_ngrama} — Después de Lematización y Filtrado", "#1B4F72")
    ]
    
    for ax, datos, titulo, color in configuraciones:
        terminos, freqs = zip(*datos[::-1])
        barras = ax.barh(terminos, freqs, color=color, edgecolor="none", height=0.72)
        ax.set_title(titulo, fontsize=11.5, fontweight="bold", pad=12, color="#1A202C")
        ax.set_xlabel("Frecuencia Absoluta (muestra n = 50,000)", fontsize=10)
        ax.tick_params(axis="both", labelsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        
        max_freq = max(freqs)
        ax.set_xlim(0, max_freq * 1.15)
        for barra in barras:
            ancho = barra.get_width()
            ax.text(
                ancho + (max_freq * 0.015),
                barra.get_y() + barra.get_height() / 2,
                f"{int(ancho):,}",
                va="center", ha="left", fontsize=8.5, color="#2D3748"
            )
            
    plt.tight_layout(pad=2.0)
    plt.savefig(nombre_archivo, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Gráfico guardado exitosamente: {nombre_archivo}")

if __name__ == "__main__":
    print("Cargando corpus consolidado...")
    df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")

    muestra = df.sample(n=50000, random_state=42)
    textos_crudos = (muestra["title"].fillna("") + " " + muestra["abstract"].fillna("")).str.lower()

    print("Extrayendo n-gramas crudos (antes de limpieza)...")
    uni_antes = extraer_top_ngramas(textos_crudos, (1, 1))
    bi_antes  = extraer_top_ngramas(textos_crudos, (2, 2))
    tri_antes = extraer_top_ngramas(textos_crudos, (3, 3))

    print("Ejecutando lematización y filtrado morfológico con SpaCy...")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    stopwords_academicas = {
        "paper", "propose", "proposed", "method", "methods", "approach", "approaches",
        "result", "results", "show", "shows", "shown", "model", "models", "modeling",
        "based", "using", "used", "use", "performance", "task", "tasks", "dataset",
        "datasets", "state", "art", "experiment", "experiments", "experimental",
        "present", "presents", "presented", "work", "study", "new", "novel",
        "problem", "problems", "data", "algorithm", "algorithms", "framework",
        "improve", "improves", "improved", "improvement", "achieve", "achieves",
        "achieved", "demonstrate", "demonstrates", "evaluate", "evaluated", "evaluation",
        "existing", "different", "various", "however", "also", "two", "one", "first"
    }

    textos_limpios = preprocesar_corpus(textos_crudos, nlp, stopwords_academicas)

    print("Extrayendo n-gramas lematizados (después de limpieza)...")
    uni_despues = extraer_top_ngramas(textos_limpios, (1, 1))
    bi_despues  = extraer_top_ngramas(textos_limpios, (2, 2))
    tri_despues = extraer_top_ngramas(textos_limpios, (3, 3))

    graficar_comparativa(uni_antes, uni_despues, "Unigramas", "Fig_5_2_3a_Unigramas.png")
    graficar_comparativa(bi_antes, bi_despues, "Bigramas", "Fig_5_2_3b_Bigramas.png")
    graficar_comparativa(tri_antes, tri_despues, "Trigramas", "Fig_5_2_3c_Trigramas.png")
    print("Proceso completado al 100%.")
    