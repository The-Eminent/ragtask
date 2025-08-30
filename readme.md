# 🧠 RAG Project - Elastic + Hybrid Retrieval + Ollama

A tiny end-to-end Retrieval-Augmented Generation (RAG) system:

* **Elasticsearch** for hybrid retrieval: **BM25 + ELSER (sparse)** + **Dense (384-dim)**
* **FastAPI** backend (`/query`, `/ingest`, `/ingest/gdrive`)
* **Streamlit** UI
* **Ollama** for a lightweight local LLM (default: **Qwen2.5 3B q4_K_M**)
* **Google Drive** ingestion (public/shared folder or file IDs)

---

## Features

* Hybrid retrieval (RRF) with per-channel scores
* "Citation-first" answers with inline refs `[1] [2]`
* Deterministic rule for "Which doc mentions …?" style questions
* ELSER v2 text expansion via ingest pipeline (stored in `elser_embedding`)
* One-click Drive ingestion: `/ingest/gdrive`

---

## Repo layout (key bits)

```
src/
  api/main.py          # FastAPI app
  generation/generate.py
  retrieval/retriever.py
  ingestion/pdf_loader.py
  ingestion/gdrive_loader.py
  ingestion/chunker.py
  indexing/indexer.py
  config.py            # loads .env into a typed config
ui/
  app.py               # Streamlit UI
```

---

## Prerequisites (both OSes)

* **Python 3.11+**
* **Ollama** installed and running
* **Docker Desktop** (to run Elasticsearch easily)
* **Git**

LLM model (pulled on first use):

```bash
ollama pull qwen2.5:3b-instruct-q4_K_M
```

> Tip: You can swap models later by editing `.env` (`LLM_MODEL=...`).

---

# 🍎 macOS Setup

### 1) Clone & create a virtualenv

```bash
git clone <your-repo-url> ragtask
cd ragtask
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Apple Silicon tip (only if FastEmbed complains):
# pip install onnxruntime-silicon
```

### 2) Start Elasticsearch (Docker)

This starts ES **without TLS** (HTTP on 9200) but with basic auth.

> If you already have ES, just note the URL/creds and skip.

```bash
export ELASTIC_PASSWORD=changeme
docker run -p 9200:9200 -e discovery.type=single-node \
  -e xpack.security.enabled=true \
  -e xpack.security.http.ssl.enabled=false \
  -e ELASTIC_PASSWORD=$ELASTIC_PASSWORD \
  --name es-rag --rm docker.elastic.co/elasticsearch/elasticsearch:8.15.3
```

### 3) Create your `.env`

Copy this into a new `.env` at repo root (tweak as needed):

```
# Index & data
INDEX_NAME=rag_chunks
DATA_DIR=./data

# Elasticsearch
ELASTIC_URL=http://localhost:9200
ELASTIC_USERNAME=elastic
ELASTIC_PASSWORD=changeme

# Embeddings (FastEmbed, 384-dim)
EMBED_DIMS=384

# Retrieval defaults
RETRIEVAL_MODE=hybrid
RETRIEVAL_PER_CHANNEL_K=20
RETRIEVAL_FINAL_TOP_K=5
RETRIEVAL_RRF_K=60
RETRIEVAL_USE_RERANKER=false

# Chunking
CHUNK_METHOD=heading_aware
CHUNK_TOKENS=300
CHUNK_OVERLAP=75

# LLM via Ollama
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:3b-instruct-q4_K_M
OLLAMA_HOST=http://localhost:11434
LLM_MAX_TOKENS=256
LLM_TEMPERATURE=0.2

# Google Drive (public/shared)
GOOGLE_DRIVE_FOLDER_ID=<your-public-folder-id-or-leave-empty>
# or comma-separated file IDs:
# GOOGLE_DRIVE_FILE_IDS=FILEID1,FILEID2
```

### 4) Create the index mapping (once)

```bash
curl -u "elastic:$ELASTIC_PASSWORD" -X PUT "http://localhost:9200/rag_chunks" \
  -H 'Content-Type: application/json' -d '{
  "mappings": {
    "properties": {
      "doc_id":         { "type": "keyword" },
      "chunk_id":       { "type": "keyword" },
      "title":          { "type": "text"    },
      "url":            { "type": "keyword" },
      "page_start":     { "type": "integer" },
      "page_end":       { "type": "integer" },
      "text":           { "type": "text"    },
      "dense_vector":   { "type": "dense_vector", "dims": 384, "index": true, "similarity": "cosine" },
      "elser_embedding":{ "type": "rank_features" }
    }
  }
}'
```

### 5) Start the API + UI

In one terminal:

```bash
uvicorn src.api.main:app --reload --port 8000
```

In another:

```bash
streamlit run ui/app.py
```

### 6) (Optional but recommended) Ingest local PDFs

Drop PDFs into `./data`, then:

```bash
curl -X POST http://127.0.0.1:8000/ingest -H "Content-Type: application/json" -d '{}'
```

### 7) Ingest from Google Drive

Make sure your Drive **folder or files are shared "Anyone with the link."**

* via `.env` (folder/file IDs already set):

```bash
curl -X POST http://127.0.0.1:8000/ingest/gdrive -H "Content-Type: application/json" -d '{}'
```

* or ad-hoc:

```bash
curl -X POST http://127.0.0.1:8000/ingest/gdrive -H "Content-Type: application/json" -d '{
  "folder_id": "<FOLDER_ID>"
}'
```

### 8) Add ELSER tokens (once per batch)

Define the ELSER v2 ingest pipeline:

```bash
curl -u "elastic:$ELASTIC_PASSWORD" -X PUT "http://localhost:9200/_ingest/pipeline/elser_v2_ingest" \
  -H 'Content-Type: application/json' -d '{
  "description": "ELSER v2 → top-level elser_embedding; drop ml.* to avoid field explosion",
  "processors": [
    { "inference": {
        "model_id": ".elser_model_2",
        "inference_config": { "text_expansion": { "results_field": "elser_embedding" } },
        "field_map": { "text": "text_field" }
    }},
    { "script": {
        "lang": "painless",
        "source": "if (ctx.containsKey(\"ml\") && ctx.ml.containsKey(\"inference\") && ctx.ml.inference instanceof List && ctx.ml.inference.size() > 0) { def first = ctx.ml.inference[0]; if (first.containsKey(\"elser_embedding\") && first.elser_embedding instanceof Map) { ctx.elser_embedding = first.elser_embedding; } }"
    }},
    { "remove": { "field": "ml", "ignore_missing": true } }
  ],
  "on_failure": [{ "set": { "field": "elser_error", "value": "{{ _ingest.on_failure_message }}" } }]
}'
```

Run it over all docs you just ingested:

```bash
curl -u "elastic:$ELASTIC_PASSWORD" -X POST \
  "http://localhost:9200/rag_chunks/_update_by_query?pipeline=elser_v2_ingest&conflicts=proceed&refresh=true" \
  -H 'Content-Type: application/json' -d '{"query":{"match_all":{}}}'
```

Sanity check (should return hits):

```bash
curl -u "elastic:$ELASTIC_PASSWORD" -H 'Content-Type: application/json' \
  "http://localhost:9200/rag_chunks/_search?pretty" -d '{
  "size": 3,
  "_source": ["title","text"],
  "query": { "text_expansion": {
    "elser_embedding": { "model_id": ".elser_model_2", "model_text": "Google Drive ingestion" }
  }}
}'
```

### 9) Ask questions

* API:

```bash
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"question":"Which doc mentions Google Drive ingestion?","mode":"hybrid","k":5}'
```

* UI: open the Streamlit page and chat away.

---

# 🪟 Windows Setup (PowerShell)

### 1) Clone & virtualenv

```powershell
git clone <your-repo-url> ragtask
cd ragtask
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) Start Elasticsearch (Docker)

```powershell
$env:ELASTIC_PASSWORD = "changeme"
docker run -p 9200:9200 -e discovery.type=single-node `
  -e xpack.security.enabled=true `
  -e xpack.security.http.ssl.enabled=false `
  -e ELASTIC_PASSWORD=$env:ELASTIC_PASSWORD `
  --name es-rag --rm docker.elastic.co/elasticsearch/elasticsearch:8.15.3
```

### 3) Create `.env`

Same contents as mac (see above), but ensure:

```
ELASTIC_URL=http://localhost:9200
ELASTIC_USERNAME=elastic
ELASTIC_PASSWORD=changeme
```

### 4) Create index mapping

```powershell
$body = @"
{
  "mappings": {
    "properties": {
      "doc_id":         { "type": "keyword" },
      "chunk_id":       { "type": "keyword" },
      "title":          { "type": "text"    },
      "url":            { "type": "keyword" },
      "page_start":     { "type": "integer" },
      "page_end":       { "type": "integer" },
      "text":           { "type": "text"    },
      "dense_vector":   { "type": "dense_vector", "dims": 384, "index": true, "similarity": "cosine" },
      "elser_embedding":{ "type": "rank_features" }
    }
  }
}
"@
Invoke-RestMethod -Method PUT -Uri http://localhost:9200/rag_chunks `
  -Headers @{ "Content-Type"="application/json" } `
  -Credential (New-Object PSCredential "elastic",(ConvertTo-SecureString $env:ELASTIC_PASSWORD -AsPlainText -Force)) `
  -Body $body
```

### 5) Start API + UI

```powershell
uvicorn src.api.main:app --reload --port 8000
# new terminal
streamlit run ui/app.py
```

### 6) Ingest (local)

```powershell
Invoke-RestMethod -Method POST -Uri http://127.0.0.1:8000/ingest `
  -Headers @{ "Content-Type"="application/json" } `
  -Body "{}"
```

### 7) Ingest (Google Drive)

Share folder/files "Anyone with the link", then either set IDs in `.env` or pass in JSON:

```powershell
Invoke-RestMethod -Method POST -Uri http://127.0.0.1:8000/ingest/gdrive `
  -Headers @{ "Content-Type"="application/json" } `
  -Body '{"folder_id":"<FOLDER_ID>"}'
```

### 8) ELSER pipeline + update

```powershell
$pipe = @"
{
  "description": "ELSER v2 → top-level elser_embedding; drop ml.* to avoid field explosion",
  "processors": [
    { "inference": {
        "model_id": ".elser_model_2",
        "inference_config": { "text_expansion": { "results_field": "elser_embedding" } },
        "field_map": { "text": "text_field" }
    }},
    { "script": {
        "lang": "painless",
        "source": "if (ctx.containsKey(\"ml\") && ctx.ml.containsKey(\"inference\") && ctx.ml.inference instanceof List && ctx.ml.inference.size() > 0) { def first = ctx.ml.inference[0]; if (first.containsKey(\"elser_embedding\") && first.elser_embedding instanceof Map) { ctx.elser_embedding = first.elser_embedding; } }"
    }},
    { "remove": { "field": "ml", "ignore_missing": true } }
  ],
  "on_failure": [{ "set": { "field": "elser_error", "value": "{{ _ingest.on_failure_message }}" } }]
}
"@
Invoke-RestMethod -Method PUT -Uri http://localhost:9200/_ingest/pipeline/elser_v2_ingest `
  -Headers @{ "Content-Type"="application/json" } `
  -Credential (New-Object PSCredential "elastic",(ConvertTo-SecureString $env:ELASTIC_PASSWORD -AsPlainText -Force)) `
  -Body $pipe

Invoke-RestMethod -Method POST -Uri "http://localhost:9200/rag_chunks/_update_by_query?pipeline=elser_v2_ingest&conflicts=proceed&refresh=true" `
  -Headers @{ "Content-Type"="application/json" } `
  -Credential (New-Object PSCredential "elastic",(ConvertTo-SecureString $env:ELASTIC_PASSWORD -AsPlainText -Force)) `
  -Body '{"query":{"match_all":{}}}'
```

---

## Quick sanity checks

**Health:**

```bash
curl http://127.0.0.1:8000/healthz
```

**Query API:**

```bash
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" \
  -d '{"question":"What are these PDFs about?","mode":"hybrid","k":5}'
```

**ELSER field exists (doc sample):**

```bash
curl -u "elastic:$ELASTIC_PASSWORD" \
  "http://localhost:9200/rag_chunks/_search?pretty" -H 'Content-Type: application/json' -d '{
  "size": 1, "_source": ["title","elser_embedding"], "query": { "match_all": {} }
}'
```

---

## Troubleshooting

* **FastEmbed / onnxruntime error (Apple Silicon):**
  `pip install onnxruntime-silicon`

* **ELSER errors or no `elser_embedding`:**
  Re-run the **pipeline** and then the **update_by_query** step above.

* **"Limit of total fields [1000] exceeded"**
  You likely indexed `ml.*` from inference directly. The pipeline **copies tokens to `elser_embedding` and removes `ml`**.
  Run the `update_by_query` with the pipeline; future ingests will be fine.

* **Elasticsearch timeouts on bulk:**
  Your machine is busy. Retry; or reduce Drive docs; or close heavy apps. The API already uses higher timeouts and retry.

* **LLM "I don't know." despite context:**
  The system includes guardrails and a rule-based shortcut for "Which doc mentions …?" questions; increase `k` to 10 and try hybrid mode.

---

## Notes

* This project uses **rank_features** for ELSER (`elser_embedding`) and **dense_vector** (384-dim) for kNN cosine.
* Drive ingestion expects **publicly shared** files/folders (no OAuth flow).
* The UI shows generation time as `0ms` when a **rule-based** answer was used (no LLM call). That's expected.