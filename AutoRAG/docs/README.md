# AutoRAG — Technical Documentation

AutoRAG is a **Flask** web application (server-rendered **Jinja2** UI + JSON APIs) that orchestrates end-to-end **RAG workflow experimentation**: document ingestion, multiple chunking strategies, multiple embedding models, persistent vector indexing (ChromaDB), optional evaluation, and optional embedding-model fine-tuning.

If you are deploying to a server, also read **[SERVER_DEPLOYMENT.md](SERVER_DEPLOYMENT.md)** (Docker, volumes, Ollama connectivity, reverse proxy, security checklist).

---

## Overall application structure

### Runtime entrypoint

- **Primary entrypoint (web app)**: [`simple_web_interface.py`](simple_web_interface.py)
  - Defines `app = Flask(...)`
  - Registers blueprints
  - Serves Jinja templates + JSON APIs

### Docker entrypoint

From the repository root (not from `AutoRAG/`):
- **Compose**: [`docker-compose.yml`](../docker-compose.yml)
- **Image**: [`Dockerfile`](../Dockerfile)

The production container runs:
- `gunicorn ... simple_web_interface:app` on **port `8888`**

See **[SERVER_DEPLOYMENT.md](SERVER_DEPLOYMENT.md)** for the authoritative server/Docker instructions.

### UI (server-rendered)

- **Templates**: [`templates/`](templates/)
  - Examples: `role_selection.html`, `scientist_interface.html`, `clinician_interface.html`, `vector_db_management.html`, `document_management.html`, `evaluation.html`
- **Static assets**: [`static/`](static/)
  - `static/js/main.js`, `static/css/main.css`, `static/js/update_progress.js`

### API surface (high level)

`simple_web_interface.py` exposes a mix of:
- **Page routes** (HTML)
- **API routes** (JSON, under `/api/...` and some legacy non-`/api` endpoints)

Important page routes include:
- `/` (role selection)
- `/scientist-interface`
- `/clinician-interface`
- `/evaluation` (redirects to vector indexing evaluation UI)
- `/vector_db_management`
- `/document_management`
- `/workflows`
- `/workflow/<workflow_id>/visualizations`

Important API routes include:
- `/api/start_workflow` (start a workflow run)
- `/api/workflow-status/<workflow_id>` and `/api/status/<workflow_id>` (status/progress)
- `/api/pubmed/search` / `/api/pubmed/preview` / `/api/pubmed/status` (PubMed integration)
- `/api/vector-db/overview` (vector DB overview for dashboard/management)

Blueprints are registered in [`simple_web_interface.py`](simple_web_interface.py), including:
- `evaluation_bp` → [`api/evaluation_routes.py`](api/evaluation_routes.py)
- `scientist_bp` → [`api/scientist_routes.py`](api/scientist_routes.py)
- `document_compat_bp` → [`api/document_compat_routes.py`](api/document_compat_routes.py)
- `enhanced_document_bp` → [`api/enhanced_document_routes.py`](api/enhanced_document_routes.py)
- `fine_tuning_bp` → [`api/fine_tuning_routes.py`](api/fine_tuning_routes.py)
- `vector_indexing_bp` → [`vector_indexing_routes.py`](vector_indexing_routes.py)
- `orphan_cleanup_bp` (optional) → [`api/orphan_cleanup_routes.py`](api/orphan_cleanup_routes.py)

---

## Architecture and data flow

At a high level, the system is a **workflow runner + persistent artefact store** with a web UI on top.

```mermaid
flowchart TD
  user[UserBrowser] --> flask[FlaskApp_simple_web_interface]
  flask --> ui[JinjaTemplates_staticAssets]
  flask --> api[JSON_APIs]

  api --> workflow[SimpleModelComparisonWorkflow]
  workflow --> docs[DocumentProcessing_unified_processor]
  workflow --> chunker[UnifiedChunkingEngine]
  workflow --> embed[EmbeddingEngines]
  embed --> chroma[ChromaDB_PersistentStore]
  workflow --> artefacts[WorkflowArtefacts_onDisk]

  api --> eval[EvaluationWorkflow_optional]
  eval --> chroma
  eval --> evalArtefacts[EvaluationResults_onDisk]

  api --> finetune[EmbeddingFineTuner_optional]
  finetune --> finetunedModels[FineTunedModels_onDisk]

  api --> ollama[OllamaLLM_external]
```

Key design decisions reflected in code:
- **Server-rendered UI**: there is no separate SPA frontend in this repo; Flask serves both HTML and JSON.
- **Persistent storage is filesystem-based** by default:
  - vector DB persisted in `./simple_vector_db` (ChromaDB)
  - workflow artefacts persisted in `./workflow_results`
- **Ollama is external** in the default Docker deployment (runs on host or another machine). The app connects via `OLLAMA_BASE_URL`.

---

## Key functionalities, methodologies, and technologies

### Workflows (orchestration)

- **Workflow orchestration**: [`simple_model_comparison_workflow.py`](simple_model_comparison_workflow.py)
  - Implements the “document → chunk(s) → embedding(s) → persistence → (optional evaluation)” pipeline.
  - Provides model alias normalization via `MODEL_NAME_MAP` (UI-friendly labels → canonical HF IDs).
  - Produces workflow artefacts under `./workflow_results` (see “Data layout”).

### Document ingestion and preprocessing

- **Document abstraction / processing**: [`core/unified_processor.py`](core/unified_processor.py)
  - Handles input documents and extracted content.
- File upload handling is implemented in [`simple_web_interface.py`](simple_web_interface.py) with an allowlist:
  - `pdf`, `txt`, `docx`

### Chunking (three strategies)

- **Unified chunking**: [`core/unified_chunking.py`](core/unified_chunking.py)
  - `recursive`: LangChain `RecursiveCharacterTextSplitter` (default: 512 chars, overlap 100)
  - `semantic`: sentence-boundary + embedding similarity (GTE-Large)
  - `propositional`: atomic proposition extraction via T5-style propositionizer model (`chentong00/propositionizer-wiki-flan-t5-large`)

### Embeddings (multiple models)

- **Unified embedding engine**: [`core/unified_embeddings.py`](core/unified_embeddings.py)
  - Uses `sentence-transformers` and/or Transformers depending on model type.
  - Supported model keys include (see `UnifiedEmbeddingEngine.MODELS`):
    - `gte-large` → `Alibaba-NLP/gte-large-en-v1.5`
    - `bge-large` → `BAAI/bge-large-en-v1.5`
    - `pubmed-bert` → `neuml/pubmedbert-base-embeddings` (embedding-tuned)
    - `med-gte-hybrid` → `MedAI-HS/med-gte-hybrid`

### Vector DB (ChromaDB) and collection layout

- **Vector store manager**: [`vector_db_manager.py`](vector_db_manager.py)
  - Uses `chromadb.PersistentClient(...)` for persistence.
  - Maintains a client cache to avoid “different settings” multi-client errors.
  - Uses **per-(embedding_model, chunk_type)** collections (e.g. `gte_large_recursive`, `bge_large_semantic`, etc.).

Default on-disk path:
- `./simple_vector_db`

### Evaluation (optional)

- **Evaluation pipeline**: [`evaluation/workflow.py`](evaluation/workflow.py) and modules under [`evaluation/`](evaluation/)
  - Implements evaluation orchestration, metrics, visualization, monitoring.
  - Produces outputs under `./evaluation_results` (as used by `simple_web_interface.py` dashboard pages).
  - Supports optional **few-shot prompt debug dumps** via `AUTORAG_FEWSHOT_DEBUG`.

### Fine-tuning embeddings (optional)

- **Fine-tuning core**: [`fine_tuning/embedding_fine_tuner.py`](fine_tuning/embedding_fine_tuner.py)
  - Uses SentenceTransformers training tooling and embedding-specific losses (e.g. Matryoshka + MultipleNegativesRankingLoss).
  - Persists fine-tuned artefacts under `./fine_tuned_models` and job metadata under `./fine_tuning_jobs` (also mounted as Docker volumes in Compose).

### PubMed integration

- **Retriever**: [`improved_pubmed_retriever.py`](improved_pubmed_retriever.py)
  - Uses NCBI E-utilities (requests-based) to search and fetch abstracts/metadata.
  - Integrated into the UI/API via routes in [`simple_web_interface.py`](simple_web_interface.py).

---

## Data layout (important directories)

AutoRAG stores most state on disk (and Docker deployment persists these via volumes).

Relative to `AutoRAG/` working directory:

- `./simple_uploads/`
  - Uploaded user documents
- `./workflow_results/`
  - Per-workflow artefacts (status, chunks, embedding outputs, metadata)
  - Includes `workflow_status.json` (legacy/backward-compat status store)
- `./simple_vector_db/`
  - ChromaDB persistent store and indices
- `./evaluation_results/`
  - Evaluation outputs used by dashboards
- `./fine_tuned_models/`
  - Fine-tuned embedding model checkpoints / “best_model” exports
- `./fine_tuning_jobs/`
  - Fine-tuning job metadata and intermediate artefacts

---

## Configuration

### Environment variables

AutoRAG loads environment variables from:
- `AutoRAG/.env` (loaded by [`simple_web_interface.py`](simple_web_interface.py))
- plus your shell environment (Docker `environment:` / Compose `env_file:`)

Common variables you will use:

- **Core runtime**
  - `OLLAMA_BASE_URL`: Where the app reaches Ollama (example: `http://localhost:11434` locally; see Docker notes below)
  - `USE_LOCAL_MODELS`: `true/false` toggling local (Ollama) vs hosted model usage in some components
  - `TESTING`: `true/false` to switch certain subsystems into lightweight/testing configurations

- **Model selection (Ollama / OpenAI)**
  - `OLLAMA_TEXT_MODEL`: text model for certain generation tasks
  - `OLLAMA_VISION_MODEL`: vision model for extraction (e.g. tables/images) when using local models
  - `GPT_VISION_MODEL`: OpenAI vision model when local models are disabled
  - `OPENAI_API_KEY`: required for OpenAI-based synthetic dataset generation / tasks when local models are not used
  - `GROQ_API_KEY`: used when Groq is enabled in the evaluation stack (see `USE_GROQ` usage in code)

- **Translation**
  - `DEEPL_API_KEY`: required if you enable translation via [`core/translation.py`](core/translation.py)

- **Hugging Face**
  - `HF_TOKEN`: optional, used to access gated models / higher rate limits

- **Fine-tuning**
  - `ENABLE_FINE_TUNING`: `true/false` (used by evaluation routes and CLI wrappers)

- **Synthetic dataset throughput knobs** (primarily for server/GPU usage; see [`remote_server_setup.md`](remote_server_setup.md))
  - `SYNTHETIC_DATASET_MAX_CONCURRENT_REQUESTS`
  - `SYNTHETIC_DATASET_MAX_TOKENS_PER_BATCH`
  - `SYNTHETIC_DATASET_RETRY_ATTEMPTS`
  - `SYNTHETIC_DATASET_REQUEST_TIMEOUT`
  - `SYNTHETIC_DATASET_USE_ASYNC`
  - `OLLAMA_CONNECT_TIMEOUT`

- **Debugging**
  - `AUTORAG_FEWSHOT_DEBUG`: `1/true/yes/on` to emit few-shot prompt debug previews (evaluation)

### System configuration objects (chunking/embedding/vector DB)

There is also a structured configuration layer in [`core/config.py`](core/config.py) supporting:
- JSON config file: `./config/system_config.json`
- Or env variables like `CHUNK_SIZE`, `EMBEDDING_BATCH_SIZE`, etc.

---

## Running AutoRAG locally (developer workflow)

### Prerequisites

- Python 3.12 recommended (Docker uses `python:3.12-slim-bookworm`)
- If you use semantic chunking: spaCy model `en_core_web_sm`
- If you use local LLMs: **Ollama** installed and running

### Install dependencies

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r AutoRAG/requirements.txt
```

Notes:
- The Docker image installs a superset of dependencies from [`requirements-docker.txt`](requirements-docker.txt) (includes `gunicorn`, `spacy`, `openai`, etc.).
- If you run locally and hit missing packages used by the UI/evaluation stack, install:
  - `pip install -r AutoRAG/requirements-docker.txt`

### Configure environment variables

Create `AutoRAG/.env` (do not commit secrets). Example template:

```bash
# LLM connectivity
OLLAMA_BASE_URL=http://localhost:11434
USE_LOCAL_MODELS=true

# Optional external APIs
OPENAI_API_KEY=REPLACE_ME
GROQ_API_KEY=REPLACE_ME
DEEPL_API_KEY=REPLACE_ME
HF_TOKEN=REPLACE_ME

# Optional feature toggles
ENABLE_FINE_TUNING=true
TESTING=false
```

### Run the web app

From the repository root:

```bash
python AutoRAG/simple_web_interface.py
```

Open:
- `http://127.0.0.1:8888/`

---

## Modifying / extending AutoRAG

### Adding or changing routes

- **Primary web app**: edit [`simple_web_interface.py`](simple_web_interface.py)
  - Page routes live directly in this file.
  - Most API features are implemented as **blueprints** in [`api/`](api/) and registered in `simple_web_interface.py`.

### Adding a new chunking method

- Implement in [`core/unified_chunking.py`](core/unified_chunking.py)
  - Add metadata under `UnifiedChunkingEngine.METHODS`
  - Add implementation in `_do_chunk(...)` dispatch + method body
  - Ensure chunk IDs and metadata remain consistent with existing storage conventions

### Adding a new embedding model

- Implement in [`core/unified_embeddings.py`](core/unified_embeddings.py)
  - Add model metadata under `UnifiedEmbeddingEngine.MODELS`
  - If you want it persisted in the global vector DB, also ensure collection naming exists in [`vector_db_manager.py`](vector_db_manager.py) (`GLOBAL_COLLECTIONS`).

### Changing ChromaDB persistence and collections

- Persistence path is typically `./simple_vector_db` (configurable at call sites).
- Collection layout and client caching live in [`vector_db_manager.py`](vector_db_manager.py).

### Secret key / production hardening

`simple_web_interface.py` sets:
- `app.secret_key = 'dev-secret-key'`

For any shared server environment, you should replace this with a secure value via environment variable or secret management, and run behind HTTPS (see deployment docs).

---

## Running on a server with Docker

**Use the dedicated guide**: **[SERVER_DEPLOYMENT.md](SERVER_DEPLOYMENT.md)**.

### Quick start (summary)

From the repository root on a Linux server:

```bash
docker compose up --build -d
```

Then open:
- `http://<SERVER_IP>:8888/`

### Key deployment facts (important)

- **Ollama is not inside the container by default**.
  - You run Ollama on the host (or another machine) and set `OLLAMA_BASE_URL` so the container can reach it.
  - In Docker, `localhost` is the container itself — not the host.
  - Compose defaults to `http://host.docker.internal:11434` (and maps it with `extra_hosts`).

- **Persistence is via named volumes** (see [`docker-compose.yml`](../docker-compose.yml) and the table in `SERVER_DEPLOYMENT.md`):
  - `autorag_uploads` → `/app/AutoRAG/simple_uploads`
  - `autorag_vector_db` → `/app/AutoRAG/simple_vector_db`
  - `autorag_workflows` → `/app/AutoRAG/workflow_results`
  - `autorag_evaluation` → `/app/AutoRAG/evaluation_results`
  - `autorag_fine_tuned` → `/app/AutoRAG/fine_tuned_models`
  - `autorag_fine_tuning_jobs` → `/app/AutoRAG/fine_tuning_jobs`
  - `huggingface_cache` → `/home/appuser/.cache/huggingface`

- **Gunicorn timeout is long** (`600s`) to accommodate heavy requests (see [`Dockerfile`](../Dockerfile)). If you add a reverse proxy, configure long timeouts.

---

## Troubleshooting (high-signal)

- **Ollama connection errors in Docker**
  - Confirm `OLLAMA_BASE_URL` is reachable *from inside the container* (see the exact checks in **[SERVER_DEPLOYMENT.md](SERVER_DEPLOYMENT.md)**).

- **First request is slow**
  - Expected due to heavy ML imports and model loading. Use the Hugging Face cache volume in Docker to reduce repeated downloads.

- **ChromaDB persistence issues**
  - Vector DB is stored under `./simple_vector_db` (or `/app/AutoRAG/simple_vector_db` in container). Ensure the directory/volume is writable and not corrupted.

- **GPU/remote performance tuning**
  - See [`remote_server_setup.md`](remote_server_setup.md) for single-GPU tuning guidance and synthetic dataset throughput knobs.

