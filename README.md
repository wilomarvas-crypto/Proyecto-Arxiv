# Modelo de datos (capítulo 7)

Esta carpeta documenta la arquitectura y el modelo de datos que conectan el volcado de arXiv con el análisis en Python y el prototipo de Power BI.

| Archivo | Contenido | Apartado del documento |
|---|---|---|
| `construir_modelo.sql` | Construye la capa procesada en Parquet: filtro de las seis categorías de IA, año de la primera versión (v1), unicidad de `id`, reglas de calidad y tablas `fact_articulo`, `articulo_categoria` y `dim_categoria` | 7.5 y 7.6; Tabla 29 |
| `diccionario_datos.md` | Campos de origen, diccionario de cada tabla, relaciones del modelo y reglas de calidad | 7.2 a 7.6; Tablas 23 a 29 |
| `diagramas/fig_flujo.png` y `flujo.dot` | Flujo de datos de la capa cruda a la capa de consumo | 7.1; Figura 17 |
| `diagramas/fig_estrella.png` y `estrella.dot` | Esquema en estrella del modelo semántico de Power BI | 7.4; Figura 18 |

## Cómo ejecutar

Requiere [DuckDB](https://duckdb.org) 1.0 o superior y el archivo `arxiv-metadata-oai-snapshot.json` de Kaggle (versión 314).

```bash
duckdb -c "SET VARIABLE archivo = 'arxiv-metadata-oai-snapshot.json';" -c ".read construir_modelo.sql"
```

El script imprime controles de calidad (identificadores duplicados, años fuera de rango y filas huérfanas en la tabla puente) y escribe `fact_articulo.parquet`, `articulo_categoria.parquet` y `dim_categoria.parquet`. Los Parquet no se suben al repositorio por su tamaño; se regeneran con el script.

Los diagramas se regeneran con Graphviz:

```bash
dot -Tpng diagramas/flujo.dot -o diagramas/fig_flujo.png
dot -Tpng diagramas/estrella.dot -o diagramas/fig_estrella.png
```

El repositorio no contiene datos personales: los metadatos de arXiv se publican con licencia CC0 1.0 y el modelo no usa nombres de autores.
