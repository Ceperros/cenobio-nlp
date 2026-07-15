# Cenobio NLP Agent

Pipeline autónomo de procesamiento de lenguaje natural orientado al análisis político en español (LATAM). Lee artículos de noticias y publicaciones de redes sociales desde MongoDB, ejecuta análisis NLP en paralelo y persiste los resultados en Supabase con soporte de búsqueda vectorial.

## Qué hace

### Agente de artículos (`articulos_crudos`)
- Lee artículos con `procesado=false` desde MongoDB
- Ejecuta NER (spaCy `es_core_news_lg`), análisis de sentimiento/emociones (pysentimiento) y sesgo político LATAM (Ollama / Claude como fallback) en paralelo
- Genera embeddings semánticos de 768 dims (sentence-transformers)
- Escribe resultados en Supabase (`articulos_analizados`) y marca `procesado=true` en MongoDB

### Agente de RRSS (`social/`)
- Lee publicaciones con `status=pending_nlp` desde MongoDB (`social_posts`)
- Ejecuta sentimiento, sesgo político y NER vía Ollama (llama2) en paralelo
- Genera embeddings reales vía endpoint dedicado de Ollama (`nomic-embed-text`, 768 dims)
- Escribe en Supabase (`trending_embeddings`) con columna `VECTOR(768)` para búsqueda semántica por coseno (pgvector + HNSW)

## Stack

- **Python 3.11+** — pipelines paralelos con `ThreadPoolExecutor`
- **MongoDB** — fuente de datos (pymongo)
- **Supabase / PostgreSQL + pgvector** — almacén de resultados con búsqueda vectorial
- **Ollama** (remoto) — inferencia local de LLM + embeddings
- **spaCy**, **pysentimiento**, **sentence-transformers** — NLP tradicional para artículos
- **Loguru** — logging rotativo por fecha

## Estructura

```
cenobio-nlp/
├── config.py            # Settings del agente de artículos
├── models.py            # ArticuloAnalizado dataclass
├── pipeline.py          # Orquestador NLP por artículo
├── runner.py            # Loop infinito — agente de artículos
├── db/
│   ├── mongo_reader.py  # Lectura de articulos_crudos
│   └── supabase_writer.py
├── nlp/
│   ├── ner.py           # spaCy NER
│   ├── sentimiento.py   # pysentimiento
│   ├── sesgo.py         # Ollama / Claude bias
│   └── embeddings.py    # sentence-transformers
└── social/              # Módulo RRSS (independiente)
    ├── config.py
    ├── models.py        # PostAnalizado dataclass
    ├── pipeline.py
    ├── runner.py        # Loop infinito — agente RRSS
    ├── db/
    │   ├── mongo_reader.py   # social_posts
    │   └── supabase_writer.py  # trending_embeddings
    └── nlp/
        ├── _common.py   # Cliente Ollama compartido
        ├── sentimiento.py
        ├── sesgo.py
        ├── ner.py
        └── embeddings.py  # nomic-embed-text vía /v1/embeddings
```

## Setup

```bash
pip install -r requirements.txt
python -m spacy download es_core_news_lg

cp .env.example .env
# Editar .env con tus credenciales
```

### Tabla Supabase para RRSS

Ejecutar una vez en el SQL Editor de Supabase:

```sql
CREATE TABLE IF NOT EXISTS trending_embeddings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id TEXT UNIQUE NOT NULL,
    source TEXT,
    content TEXT,
    embedding VECTOR(768),
    metadata JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS trending_embeddings_embedding_idx
ON trending_embeddings USING hnsw (embedding vector_cosine_ops);
```

## Uso

```bash
# Agente de artículos
nohup python3 runner.py > logs/runner_stdout.log 2>&1 & disown

# Agente RRSS
nohup python3 -m social.runner > logs/social_runner.log 2>&1 & disown
```

Ambos agentes corren en loop infinito. Solo analizan — nunca escriben artículos nuevos ni tocan el scraper.
