# Diccionario de datos

Modelo de datos del proyecto *Mapa de la investigación en IA (2007–2026)*. Corresponde al capítulo 7 del documento (Tablas 23 a 29).

- Corpus final: **646,390 artículos únicos** de las categorías cs.AI, cs.LG, cs.CL, cs.CV, cs.NE y stat.ML (arXiv Dataset, Kaggle, versión 314).
- Año de análisis: año de la **primera versión (v1)**, no `update_date`.
- Almacenamiento: archivos **Apache Parquet** (capa procesada) consumidos por Python y Power BI.

## Tabla 23. Comparación de las alternativas de almacenamiento

| Criterio | MongoDB | Apache Parquet |
|---|---|---|
| Tipo de carga | Orientado a documentos con lecturas y escrituras frecuentes | Lectura analítica de columnas: conteos y agregaciones por año, categoría y tópico |
| Estructura de los datos | Esquema flexible, útil cuando los documentos varían entre sí | Esquema tabular fijo; adecuado porque todos los registros de arXiv comparten los mismos campos |
| Infraestructura | Requiere instalar y mantener un servidor | Archivos que se leen directamente desde Python y Power BI, sin instalar ningún servidor |
| Espacio en disco | Documentos BSON sin compresión por columnas | Compresión por columnas: el corpus de IA ocupa 489 MB |
| Integración con Power BI | Necesita un conector adicional o una exportación intermedia | Power BI importa archivos Parquet de forma nativa |
| Integración con Python | Mediante pymongo | pandas y pyarrow leen y escriben Parquet directamente |

## Tabla 24. Campos del volcado original de arXiv y uso en el proyecto

| Campo | Tipo | Descripción | Uso en el proyecto |
|---|---|---|---|
| id | Texto | Identificador único de arXiv (por ejemplo, 2301.00002) | Clave primaria |
| submitter | Texto | Persona que envió el artículo | Se descarta (dato personal) |
| authors | Texto | Autores en texto libre | Se descarta (dato personal) |
| title | Texto | Título del artículo | Texto para el modelado |
| comments | Texto | Notas del autor: páginas, figuras o aviso de retiro | Detección de artículos retirados |
| journal-ref | Texto | Referencia de publicación en revista | No se usa |
| doi | Texto | Identificador DOI | No se usa |
| report-no | Texto | Número de informe institucional | No se usa |
| categories | Texto | Códigos de categoría separados por espacios; el primero es la categoría principal | Filtro de IA y tabla puente |
| license | Texto | Licencia del artículo | No se usa |
| abstract | Texto | Resumen del artículo | Texto para el modelado |
| versions | Lista de objetos {version, created} | Historial de versiones con su fecha de envío | Fecha de la primera versión (v1) |
| update_date | Fecha | Última actualización del registro en arXiv | Solo referencia; no define el año |
| authors_parsed | Lista | Autores separados en apellido, nombre y sufijo | Se descarta (dato personal) |

## Tabla 25. Diccionario de datos de la tabla Fact_Articulo

| Campo | Tipo | Descripción | Regla de derivación |
|---|---|---|---|
| id_articulo | VARCHAR | Identificador de arXiv | Igual a id; único |
| titulo | VARCHAR | Título normalizado | Saltos de línea y espacios repetidos reducidos a uno |
| resumen | VARCHAR | Resumen normalizado | Misma normalización que el título |
| primary_category | VARCHAR | Categoría principal del artículo | Primer código de categories |
| n_categorias | INTEGER | Número de categorías asignadas | Longitud de la lista de categories |
| fecha_v1 | DATE | Fecha de envío de la primera versión | versions[0]['created'] |
| year | INTEGER | Año de publicación usado en todo el análisis | Año de fecha_v1; entre 2007 y 2026 |
| fecha_actualizacion | DATE | Última actualización del registro | update_date; solo referencia |
| n_versiones | INTEGER | Versiones publicadas del artículo | Longitud de versions |
| Title_Palabras, Title_Caracteres | INTEGER | Longitud del título | Conteo de palabras y caracteres; se usa en el EDA |
| Abstract_Palabras, Abstract_Caracteres | INTEGER | Longitud del resumen | Conteo de palabras y caracteres; se usa en el EDA para detectar atípicos |
| es_retirado | BOOLEAN | Artículo marcado como retirado | abstract o comments contienen el aviso «withdrawn» |
| en_muestra | BOOLEAN | Pertenece a la muestra de modelado | Verdadero para los 20 000 artículos muestreados |
| URL_arXiv | VARCHAR | Enlace a la ficha del artículo | «https://arxiv.org/abs/» + id |

## Tabla 26. Diccionario de datos de la tabla puente Articulo_Categoria

| Campo | Tipo | Descripción |
|---|---|---|
| id_articulo | VARCHAR | Clave foránea hacia Fact_Articulo |
| codigo_categoria | VARCHAR | Clave foránea hacia Dim_Categoria (por ejemplo, cs.LG) |
| es_principal | BOOLEAN | Verdadero si es la primera categoría declarada por los autores |

## Tabla 27. Diccionario de datos de las tablas de resultados y dimensiones

| Tabla | Campo | Tipo | Descripción |
|---|---|---|---|
| Fact_Muestra_Topicos | id_articulo | VARCHAR | Clave hacia Fact_Articulo |
|  | Topic_ID | INTEGER | Tópico asignado por HDBSCAN; −1 indica la región de frontera |
|  | probabilidad | DOUBLE | Fuerza de pertenencia al tópico, entre 0 y 1 |
|  | Estado_Asignacion | VARCHAR | «Núcleo» si Topic_ID ≥ 0; «Frontera» si es −1 |
|  | UMAP_X, UMAP_Y | DOUBLE | Coordenadas de la proyección bidimensional para el mapa |
| Dim_Topicos_Taxonomia | Topic_ID | INTEGER | Clave primaria del tópico |
|  | etiqueta_topico | VARCHAR | Nombre interpretable asignado tras la revisión manual |
|  | top_terminos | VARCHAR | Diez términos con mayor peso c-TF-IDF |
|  | Macro_Eje_Disciplinar | VARCHAR | Eje temático que agrupa tópicos afines |
|  | n_articulos | INTEGER | Artículos de la muestra asignados al tópico |
|  | coherencia_cv | DOUBLE | Coherencia Cv de los términos del tópico |
|  | centroide_x, centroide_y | DOUBLE | Promedio de UMAP_X y UMAP_Y del tópico, para la vista global del mapa |
| Dim_Tiempo | anio | INTEGER | Clave primaria, de 2007 a 2026 |
|  | Periodo_Evolutivo | VARCHAR | 2007–2013 Pre-Deep Learning; 2014–2017 Consolidación del Deep Learning; 2018–2021 Era Transformer; 2022–2025 Modelos fundacionales e IA generativa; 2026 corte parcial |
|  | anio_completo | BOOLEAN | Falso para 2026, cuyo registro está incompleto |
| Dim_Categoria | codigo_categoria | VARCHAR | Clave primaria (por ejemplo, cs.CL) |
|  | nombre_categoria | VARCHAR | Nombre de la categoría en la taxonomía de arXiv |
|  | es_categoria_ia | BOOLEAN | Verdadero para cs.AI, cs.LG, cs.CL, cs.CV, cs.NE y stat.ML; falso para las categorías principales externas (por ejemplo, física o matemáticas) |

## Tabla 28. Relaciones del modelo semántico

| Desde | Hacia | Cardinalidad | Filtro |
|---|---|---|---|
| Fact_Articulo[year] | Dim_Tiempo[anio] | Muchos a uno | Único |
| Articulo_Categoria[id_articulo] | Fact_Articulo[id_articulo] | Muchos a uno | Ambas direcciones |
| Articulo_Categoria[codigo_categoria] | Dim_Categoria[codigo_categoria] | Muchos a uno | Único |
| Fact_Articulo[primary_category] | Dim_Categoria[codigo_categoria] | Muchos a uno | Inactiva |
| Fact_Muestra_Topicos[id_articulo] | Fact_Articulo[id_articulo] | Uno a uno | Ambas direcciones |
| Fact_Muestra_Topicos[Topic_ID] | Dim_Topicos_Taxonomia[Topic_ID] | Muchos a uno | Único |

## Tabla 29. Reglas de calidad e integridad de los datos

| Regla | Campos | Tratamiento |
|---|---|---|
| Unicidad de la clave | id_articulo | Se eliminan los identificadores repetidos y se conserva un solo registro por artículo (1 710 duplicados eliminados) |
| Periodo válido | year (fecha_v1) | Se conservan los artículos de 2007 a 2026; 2026 se marca como año incompleto y se excluye del CAGR |
| Pertenencia a IA | categories | El artículo debe tener al menos una de las seis categorías de IA |
| Texto suficiente | resumen | Se excluyen los resúmenes de 30 caracteres o menos; los muy cortos o muy largos se revisan como atípicos |
| Artículos retirados | abstract y comments | Se marcan con es_retirado y se excluyen del modelado |
| Separación de flujos de texto | texto_modelo, texto_ctfidf | El texto para embeddings no se lematiza ni pierde palabras vacías; la depuración solo se aplica al flujo de c-TF-IDF |
| Reproducibilidad | Muestra y modelos | Semilla fija (random_state = 42) y scripts versionados en el repositorio |
