import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

print("Cargando corpus para prueba de suficiencia semántica...")
df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")

# Filtrar las 6 subdisciplinas primarias objetivo y tomar muestra estratificada de 60,000 artículos
cats_objetivo = ["cs.CV", "cs.LG", "cs.CL", "cs.AI", "stat.ML", "cs.NE"]
df_sub = df[df["primary_category"].isin(cats_objetivo)].sample(n=60000, random_state=42).copy()

df_sub["solo_titulo"] = df_sub["title"].fillna("")
df_sub["titulo_resumen"] = df_sub["title"].fillna("") + ". " + df_sub["abstract"].fillna("")

# 1. Estadísticas de longitud y cobertura de ventana SciBERT (512 tokens ≈ 380 palabras)
palabras_titulo = df_sub["solo_titulo"].str.split().str.len()
palabras_comb   = df_sub["titulo_resumen"].str.split().str.len()
tokens_aprox    = palabras_comb * 1.33  # Factor estándar WordPiece científico

cobertura_512 = (tokens_aprox <= 512).mean() * 100

# 2. Evaluación de discriminabilidad temática (Solo Título vs. Título + Resumen)
X_train_t, X_test_t, y_train, y_test = train_test_split(
    df_sub["solo_titulo"], df_sub["primary_category"], test_size=0.2, random_state=42, stratify=df_sub["primary_category"]
)
X_train_c, X_test_c, _, _ = train_test_split(
    df_sub["titulo_resumen"], df_sub["primary_category"], test_size=0.2, random_state=42, stratify=df_sub["primary_category"]
)

def evaluar_representacion(X_tr, X_te, y_tr, y_te):
    vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), stop_words="english")
    X_tr_vec = vec.fit_transform(X_tr)
    X_te_vec = vec.transform(X_te)
    clf = LogisticRegression(max_iter=500, n_jobs=-1)
    clf.fit(X_tr_vec, y_tr)
    preds = clf.predict(X_te_vec)
    acc = accuracy_score(y_te, preds) * 100
    f1  = f1_score(y_te, preds, average="macro") * 100
    return acc, f1

print("Evaluando capacidad discriminante: Solo Título...")
acc_t, f1_t = evaluar_representacion(X_train_t, X_test_t, y_train, y_test)

print("Evaluando capacidad discriminante: Título + Resumen...")
acc_c, f1_c = evaluar_representacion(X_train_c, X_test_c, y_train, y_test)

print("\n=== RESULTADOS EMPÍRICOS DE SUFICIENCIA SEMÁNTICA ===")
print(f"Longitud media Solo Título:           {palabras_titulo.mean():.2f} palabras")
print(f"Longitud media Título + Resumen:      {palabras_comb.mean():.2f} palabras (factor {palabras_comb.mean()/palabras_titulo.mean():.1f}x)")
print(f"Tokens WordPiece estimados (media):   {tokens_aprox.mean():.1f} tokens (Límite SciBERT = 512)")
print(f"Cobertura íntegra sin truncamiento:   {cobertura_512:.2f}%")
print(f"Accuracy clasificación (Solo Título): {acc_t:.2f}% | Macro-F1: {f1_t:.2f}%")
print(f"Accuracy clasificación (Título+Abs):  {acc_c:.2f}% | Macro-F1: {f1_c:.2f}%")
print(f"Ganancia neta de precisión:           +{acc_c - acc_t:.2f} puntos porcentuales")
