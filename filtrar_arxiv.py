import json
import re
import pandas as pd

json_file_path = "arxiv-metadata-oai-snapshot.json"
target_categories = {'cs.AI', 'cs.LG', 'cs.CL', 'cs.CV', 'cs.NE', 'stat.ML'}

filtered_data = []

with open(json_file_path, 'r', encoding='utf-8') as f:
    for line in f:
        item = json.loads(line)
        
        # 1. Filtro por categorías objetivo
        item_cats = set(item.get('categories', '').split())
        if not item_cats.intersection(target_categories):
            continue
            
        # 2. Extracción de fecha exacta de v1 y año de publicación
        versions = item.get('versions', [])
        pub_year = None
        exact_date = None
        
        if versions:
            created_str = versions[0].get('created', '')
            match = re.search(r'\b(19\d\d|20\d\d)\b', created_str)
            if match:
                pub_year = int(match.group(1))
                # Extrae fecha aproximada o parsea la cadena RFC de la v1
                exact_date = created_str

        if not pub_year:
            update_date = item.get('update_date', '')
            if update_date:
                pub_year = int(update_date.split('-')[0])
                exact_date = update_date

        # 3. Filtro temporal 2007-2026
        if pub_year and 2007 <= pub_year <= 2026:
            authors_parsed = item.get('authors_parsed', [])
            authors = [f"{a[1]} {a[0]}".strip() for a in authors_parsed] if authors_parsed else [item.get('authors', '')]
            
            filtered_data.append({
                'arxiv_id': item.get('id'),
                'title': item.get('title', '').replace('\n', ' ').strip(),
                'authors': ", ".join(authors),
                'primary_category': item.get('categories', '').split()[0],
                'all_categories': item.get('categories'),
                'published_year': pub_year,
                'published_date': exact_date,
                'doi': item.get('doi'),
                'abstract': item.get('abstract', '').replace('\n', ' ').strip()
            })

df = pd.DataFrame(filtered_data)
df.to_parquet("arxiv_ai_2007_2026_corpus.parquet", index=False)
print(f"Corpus procesado exitosamente: {len(df):,} artículos cargados.")