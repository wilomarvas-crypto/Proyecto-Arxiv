import pandas as pd
import re

print("Cargando corpus consolidado para auditoría de calidad...")
df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")
total = len(df)

# 1. Nulos o vacíos exactos
nulos_title = df["title"].isna().sum() + (df["title"].fillna("").str.strip() == "").sum()
nulos_abs   = df["abstract"].isna().sum() + (df["abstract"].fillna("").str.strip() == "").sum()

# 2. Conteo de palabras en abstract
abs_palabras = df["abstract"].fillna("").str.split().str.len()
cortos_20 = (abs_palabras < 20).sum()
cortos_10 = (abs_palabras < 10).sum()
largos_350 = (abs_palabras > 350).sum()

# 3. Detección de caracteres no ASCII (símbolos matemáticos Unicode, acentos, encoding)
no_ascii_mask = df["abstract"].fillna("").apply(lambda x: not x.isascii())
total_no_ascii = no_ascii_mask.sum()

# 4. Detección de comandos LaTeX crudos o ruido de codificación (\frac, \mathbb, $, etc.)
latex_mask = df["abstract"].fillna("").str.contains(r"(\\[a-zA-Z]+|\$[^\$]+\$)", regex=True)
total_latex = latex_mask.sum()

# 5. Avisos administrativos de retiro ("withdrawn" / "retracted")
withdrawn_mask = df["abstract"].fillna("").str.lower().str.contains(r"\b(withdrawn|retracted)\b", regex=True)
total_withdrawn = withdrawn_mask.sum()

print("\n=== RESUMEN DE AUDITORÍA DE CALIDAD DE DATOS ===")
print(f"Total de registros evaluados:          {total:,}")
print(f"Títulos nulos o vacíos:                {nulos_title:,} ({nulos_title/total*100:.4f}%)")
print(f"Abstracts nulos o vacíos:              {nulos_abs:,} ({nulos_abs/total*100:.4f}%)")
print(f"Abstracts < 20 palabras:               {cortos_20:,} ({cortos_20/total*100:.4f}%)")
print(f"Abstracts < 10 palabras:               {cortos_10:,} ({cortos_10/total*100:.4f}%)")
print(f"Abstracts > 350 palabras (extensos):   {largos_350:,} ({largos_350/total*100:.4f}%)")
print(f"Registros con caracteres no ASCII:     {total_no_ascii:,} ({total_no_ascii/total*100:.4f}%)")
print(f"Registros con sintaxis LaTeX cruda:    {total_latex:,} ({total_latex/total*100:.4f}%)")
print(f"Artículos retirados (withdrawn):       {total_withdrawn:,} ({total_withdrawn/total*100:.4f}%)")

print("\n--- EJEMPLOS DE ABSTRACTS EXTREMADAMENTE CORTOS (< 20 PALABRAS) ---")
ejemplos_cortos = df[abs_palabras < 20][["arxiv_id", "published_year", "abstract"]].head(5)
for _, row in ejemplos_cortos.iterrows():
    print(f"[{row['arxiv_id']} | {row['published_year']}]: {row['abstract']}")

print("\n--- EJEMPLOS CON CARACTERES NO ASCII ---")
ejemplos_ascii = df[no_ascii_mask][["arxiv_id", "abstract"]].head(3)
for _, row in ejemplos_ascii.iterrows():
    print(f"[{row['arxiv_id']}]: {row['abstract'][:140]}...")
    