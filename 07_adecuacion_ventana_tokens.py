import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("Cargando corpus consolidado completo (N = 633,734)...")
df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")

# Concatenar título + resumen y estimar tokens subléxicos WordPiece (factor 1.33x en inglés científico)
textos = df["title"].fillna("") + ". " + df["abstract"].fillna("")
palabras = textos.str.split().str.len().to_numpy()
tokens_est = np.ceil(palabras * 1.33).astype(int)

# Calcular percentiles exactos
percentiles = [50, 75, 90, 95, 99, 99.5, 99.9, 100]
valores_pct = np.percentile(tokens_est, percentiles)

# Cobertura exacta para umbrales estándar de modelos Transformer
cob_128 = (tokens_est <= 128).mean() * 100
cob_256 = (tokens_est <= 256).mean() * 100
cob_384 = (tokens_est <= 384).mean() * 100
cob_512 = (tokens_est <= 512).mean() * 100
trunc_512 = (tokens_est > 512).sum()

print("\n=== ANÁLISIS DE PERCENTILES DE LONGITUD EN TOKENS (N = 633,734) ===")
print(f"Media de tokens:              {tokens_est.mean():.2f} (DE: {tokens_est.std():.2f})")
for p, v in zip(percentiles, valores_pct):
    etiqueta = f"P{p}" if p < 100 else "Máximo (P100)"
    print(f"{etiqueta:<15}:              {int(v):,} tokens")

print("\n=== COBERTURA SEGÚN MAX_SEQ_LENGTH ===")
print(f"Ventana 128 tokens (MiniLM rápido):    {cob_128:.2f}%")
print(f"Ventana 256 tokens (all-MiniLM-L6-v2): {cob_256:.2f}%")
print(f"Ventana 384 tokens (MPNet / MiniLM):   {cob_384:.2f}%")
print(f"Ventana 512 tokens (SciBERT estándar): {cob_512:.4f}% (Truncados: {trunc_512:,} docs)")

# Generar visualización doble: Histograma + Curva de Distribución Acumulada (CDF)
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Panel A: Histograma de densidad de tokens
axes[0].hist(tokens_est[tokens_est <= 650], bins=55, color="#1B4F72", alpha=0.88, edgecolor="white")
axes[0].axvline(256, color="#D97706", linestyle="--", linewidth=2, label=f"MiniLM estándar (256 tok. | {cob_256:.1f}%)")
axes[0].axvline(512, color="#DC2626", linestyle="-", linewidth=2.2, label=f"SciBERT (512 tok. | {cob_512:.2f}%)")
axes[0].set_title("Distribución de Longitud Estimada (Tokens WordPiece)", fontsize=11.5, fontweight="bold", pad=12)
axes[0].set_xlabel("Longitud del documento (tokens estimados)", fontsize=10)
axes[0].set_ylabel("Frecuencia de artículos", fontsize=10)
axes[0].legend(frameon=True, facecolor="white", fontsize=9)
axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# Panel B: Curva Acumulada (CDF)
tokens_ord = np.sort(tokens_est)
cdf = np.arange(1, len(tokens_ord) + 1) / len(tokens_ord) * 100
axes[1].plot(tokens_ord, cdf, color="#1B4F72", linewidth=2.5)
axes[1].axvline(256, color="#D97706", linestyle="--", linewidth=2, label=f"Umbral 256 tokens ({cob_256:.2f}%)")
axes[1].axvline(512, color="#DC2626", linestyle="-", linewidth=2.2, label=f"Umbral 512 tokens ({cob_512:.2f}%)")
axes[1].axhline(95, color="#718096", linestyle=":", linewidth=1.2, label="Percentil 95 (P95)")
axes[1].set_xlim(0, 650)
axes[1].set_ylim(0, 102)
axes[1].set_title("Función de Distribución Acumulada (CDF) de Cobertura", fontsize=11.5, fontweight="bold", pad=12)
axes[1].set_xlabel("Longitud máxima de secuencia (max_seq_length)", fontsize=10)
axes[1].set_ylabel("Porcentaje acumulado del corpus (%)", fontsize=10)
axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=9)
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.tight_layout(pad=2.0)
plt.savefig("Fig_5_4_2_Distribucion_Tokens.png", dpi=300, bbox_inches="tight")
plt.close()
print("\nGráfico guardado exitosamente: Fig_5_4_2_Distribucion_Tokens.png")
