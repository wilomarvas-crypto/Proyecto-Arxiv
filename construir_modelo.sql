-- =====================================================================
-- Proyecto arXiv IA (2007-2026) · Capítulo 7: Arquitectura y modelo de datos
-- Construye la capa procesada (Parquet) a partir del volcado JSON de Kaggle.
-- Motor: DuckDB >= 1.0
-- Uso:
--   duckdb -c "SET VARIABLE archivo = 'arxiv-metadata-oai-snapshot.json';" -c ".read construir_modelo.sql"
--   (opcional) colocar muestra_ids.csv con columna id para marcar en_muestra
-- Salida: fact_articulo.parquet, articulo_categoria.parquet, dim_categoria.parquet
-- Las reglas aplicadas corresponden a la Tabla 29 del documento.
-- =====================================================================

-- 1. Capa cruda: lectura del JSON por líneas, sin modificar el original
CREATE OR REPLACE TEMP VIEW crudo AS
SELECT *
FROM read_json(getvariable('archivo'), format = 'newline_delimited',
               columns = {id: 'VARCHAR', title: 'VARCHAR', abstract: 'VARCHAR',
                          categories: 'VARCHAR', comments: 'VARCHAR',
                          update_date: 'VARCHAR',
                          versions: 'STRUCT(version VARCHAR, created VARCHAR)[]'});

-- 2. Filtro de IA, año de la primera versión (v1) y unicidad de id
CREATE OR REPLACE TEMP VIEW filtrado AS
SELECT *,
       CAST(strptime(versions[1].created, '%a, %d %b %Y %H:%M:%S GMT') AS DATE) AS fecha_v1
FROM crudo
WHERE list_has_any(string_split(categories, ' '),
                   ['cs.AI','cs.LG','cs.CL','cs.CV','cs.NE','stat.ML'])
QUALIFY row_number() OVER (PARTITION BY id ORDER BY update_date DESC) = 1;

-- 3. Tabla de hechos (Tabla 25)
CREATE OR REPLACE TABLE fact_articulo AS
SELECT
  id                                                    AS id_articulo,
  trim(regexp_replace(title,    '\s+', ' ', 'g'))       AS titulo,
  trim(regexp_replace(abstract, '\s+', ' ', 'g'))       AS resumen,
  split_part(categories, ' ', 1)                        AS primary_category,
  len(string_split(categories, ' '))                    AS n_categorias,
  fecha_v1,
  year(fecha_v1)                                        AS "year",
  TRY_CAST(update_date AS DATE)                         AS fecha_actualizacion,
  len(versions)                                         AS n_versiones,
  len(string_split(trim(regexp_replace(title,    '\s+', ' ', 'g')), ' ')) AS Title_Palabras,
  length(trim(regexp_replace(title,    '\s+', ' ', 'g')))                 AS Title_Caracteres,
  len(string_split(trim(regexp_replace(abstract, '\s+', ' ', 'g')), ' ')) AS Abstract_Palabras,
  length(trim(regexp_replace(abstract, '\s+', ' ', 'g')))                 AS Abstract_Caracteres,
  coalesce(regexp_matches(lower(coalesce(abstract,'') || ' ' || coalesce(comments,'')),
                          'withdrawn|retracted'), false) AS es_retirado,
  false                                                 AS en_muestra,
  'https://arxiv.org/abs/' || id                        AS URL_arXiv
FROM filtrado
WHERE year(fecha_v1) BETWEEN 2007 AND 2026                -- periodo válido
  AND title IS NOT NULL
  AND length(trim(coalesce(abstract, ''))) > 30;          -- texto suficiente

-- 4. Marca de la muestra de modelado (20 000 artículos, random_state = 42)
--    Solo si existe muestra_ids.csv generado por el script de muestreo.
-- UPDATE fact_articulo SET en_muestra = true
-- WHERE id_articulo IN (SELECT CAST(id AS VARCHAR) FROM read_csv('muestra_ids.csv'));

-- 5. Tabla puente artículo-categoría (Tabla 26)
CREATE OR REPLACE TABLE articulo_categoria AS
SELECT f.id_articulo, c.codigo_categoria, (c.pos = 1) AS es_principal
FROM fact_articulo f
JOIN (SELECT id,
             unnest(string_split(categories, ' '))                 AS codigo_categoria,
             generate_subscripts(string_split(categories, ' '), 1) AS pos
      FROM filtrado) c
  ON f.id_articulo = c.id;

-- 6. Dimensión de categorías (solo las seis de IA se marcan como objetivo)
CREATE OR REPLACE TABLE dim_categoria AS
SELECT DISTINCT codigo_categoria,
       codigo_categoria IN ('cs.AI','cs.LG','cs.CL','cs.CV','cs.NE','stat.ML') AS es_categoria_ia
FROM articulo_categoria;

-- 7. Controles de calidad (deben devolver 0 filas o los conteos esperados)
SELECT 'ids duplicados' AS control, count(*) - count(DISTINCT id_articulo) AS valor FROM fact_articulo
UNION ALL SELECT 'fuera de 2007-2026', count(*) FROM fact_articulo WHERE "year" NOT BETWEEN 2007 AND 2026
UNION ALL SELECT 'puente sin hecho', count(*) FROM articulo_categoria a
          ANTI JOIN fact_articulo f USING (id_articulo)
UNION ALL SELECT 'articulos', count(*) FROM fact_articulo;

-- 8. Capa procesada en Parquet
COPY fact_articulo      TO 'fact_articulo.parquet'      (FORMAT parquet, COMPRESSION zstd);
COPY articulo_categoria TO 'articulo_categoria.parquet' (FORMAT parquet, COMPRESSION zstd);
COPY dim_categoria      TO 'dim_categoria.parquet'      (FORMAT parquet, COMPRESSION zstd);
