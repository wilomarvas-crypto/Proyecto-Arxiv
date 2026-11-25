import pandas as pd

df = pd.read_parquet("arxiv_ai_2007_2026_corpus.parquet")
total = len(df)

# Fecha mínima y máxima exacta del corpus
fecha_min = df["published_date"].min()
fecha_max = df["published_date"].max()

# Distribución por etapas históricas
p_2007_2013 = df[df["published_year"].between(2007, 2013)].shape[0]
p_2014_2017 = df[df["published_year"].between(2014, 2017)].shape[0]
p_2018_2021 = df[df["published_year"].between(2018, 2021)].shape[0]
p_2022_2025 = df[df["published_year"].between(2022, 2025)].shape[0]
p_2026      = df[df["published_year"] == 2026].shape[0]

print(f"Rango exacto de fechas: {fecha_min} hasta {fecha_max}")
print(f"2007–2013 (Pre-Deep Learning):      {p_2007_2013:,} ({p_2007_2013/total*100:.2f}%)")
print(f"2014–2017 (Auge Deep Learning):     {p_2014_2017:,} ({p_2014_2017/total*100:.2f}%)")
print(f"2018–2021 (Era Transformer):        {p_2018_2021:,} ({p_2018_2021/total*100:.2f}%)")
print(f"2022–2025 (Modelos Fundacionales):  {p_2022_2025:,} ({p_2022_2025/total*100:.2f}%)")
print(f"2026      (Corte parcial en curso): {p_2026:,} ({p_2026/total*100:.2f}%)")
