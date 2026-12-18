# Google Drive RAG Engine

> A proof-of-concept enterprise knowledge assistant that turns a Google Drive folder into a searchable, conversational knowledge base. It uses Retrieval-Augmented Generation (RAG) with PostgreSQL + pgvector, a cross-encoder reranker, and Google Gemini.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/Framework-LlamaIndex-8A2BE2)
![PostgreSQL](https://img.shields.io/badge/Vector%20DB-PostgreSQL%20%2B%20pgvector-4169E1?logo=postgresql&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-4285F4?logo=google&logoColor=white)
![Status](https://img.shields.io/badge/Status-POC-orange)

---
## Overview

Organizations often keep internal knowledge (policies, specs, HR documents, slide decks) spread across Google Drive folders, where it is hard to find. This project:

1. **Ingests** documents from a Google Drive folder tree, including all subfolders and Shared Drives.
2. **Indexes** them incrementally into PostgreSQL as vector embeddings via pgvector.
3. **Answers** natural-language questions in a Streamlit chat UI. Answers are grounded in the retrieved documents and cite their sources with direct links back to Google Drive.

Ingestion (`sync_worker.py`) and serving (`app.py`) are **separate processes**. Syncing can run on a schedule, such as cron or systemd timers, and the chat UI stays read-only and responsive.

---

## Key Features

| Area | Capability |
|---|---|
| **Ingestion** | Recursively walks Drive folders and Shared Drives, accepts either a folder ID or a full folder URL, and skips binary/archive formats using an extension blacklist |
| **Fault isolation** | Each file is loaded in its own error boundary, so a corrupt or unsupported file is logged and skipped without stopping the sync |
| **Incremental sync** | Compares Drive `modifiedTime` against the DB per physical file. Unchanged files are skipped, and changed files have their chunks replaced inside one transaction |
| **Garbage collection** | Removes documents that no longer exist in Drive, using a sync-timestamp mark-and-sweep. A safety guard skips GC when the loader returns 0 files |
| **Two-stage retrieval** | Native pgvector cosine search (HNSW index) for recall, then the `bge-reranker-base` cross-encoder for precision |
| **Hybrid answering** | If no chunk passes the relevance threshold, the assistant answers from the LLM's general knowledge instead of forcing an irrelevant context |
| **Prompt hardening** | The system prompt resists prompt injection, treats retrieved context as untrusted data, and replies in the user's language (Traditional Chinese for any Chinese input) |
| **Source citations** | Every grounded answer lists its source chunks with file name, relevance score, and a link to the original Drive file |
| **Observability** | Sidebar health checks for the DB and LLM API (cached with a TTL), DB statistics, and an optional **debug panel** that shows vector-search and reranker scores side by side |
| **Resilience** | Automatic DB reconnects, graceful handling of Gemini rate limits (HTTP 429), and clear invalid-API-key (401) reporting |
| **Permission metadata** | Drive sharing permissions (users and domains) are captured per chunk in preparation for access-controlled retrieval |

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline / scheduled)"]
        GD[("Google Drive")] -->|"Drive API v3 (read-only OAuth)"| DL["drive_loader.py<br/>DriveService"]
        DL --> SW["sync_worker.py<br/>PostgresSyncWorker"]
        SW -->|"SentenceSplitter (512 / 50)"| CH["Chunks"]
        CH -->|"bge-small-zh-v1.5"| EMB["512-d Embeddings"]
    end

    EMB --> PG[("PostgreSQL + pgvector<br/>documents / document_chunks")]

    subgraph Serving["Serving (online)"]
        U["User"] --> UI["app.py<br/>Streamlit Chat UI"]
        UI --> RE["rag_engine.py<br/>RAGEngine"]
        RE -->|"1. Cosine search Top-15 (HNSW)"| PG
        RE -->|"2. Rerank Top-3"| RR["bge-reranker-base"]
        RE -->|"3. Similarity cutoff 0.3"| F{"Relevant context?"}
        F -->|"Yes"| SYN["Response Synthesizer<br/>(compact mode)"]
        F -->|"No"| GEN["General LLM answer"]
        SYN --> LLM["Google Gemini"]
        GEN --> LLM
        LLM --> UI
    end
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io/) |
| RAG orchestration | [LlamaIndex](https://www.llamaindex.ai/) (core, Google Drive reader, HuggingFace embeddings, FlagEmbedding reranker) |
| LLM | Google Gemini (`gemini-3.6-flash`, configurable) |
| Embedding model | [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5), runs locally (512 dimensions) |
| Reranker | [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base), runs locally (cross-encoder) |
| Vector store | PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) (HNSW, cosine distance) |
| DB driver | `psycopg2` with `pgvector.psycopg2` |
| Data source | Google Drive API v3 (`drive.readonly` scope) |
| Document parsing | `pypdf`, `docx2txt`, `python-pptx`, Google Docs/Sheets/Slides export |

---

## Project Structure

```text
gdrive_rag_project/
├── app.py                  # Streamlit chat UI: sidebar health/status, chat, citations, debug panel
├── rag_engine.py           # RAGEngine: pgvector retrieval → rerank → cutoff → Gemini synthesis
├── sync_worker.py          # CLI ingestion worker: incremental sync + garbage collection
├── drive_loader.py         # DriveService: OAuth, recursive folder walk, per-file isolated loading
├── config.py               # Models, RAG hyper-parameters, DB settings, system prompt
├── DB_Schema/
│   └── schema.sql          # pgvector extension, tables, and HNSW index
├── static/
│   └── style.css           # UI tweaks (layout padding, fixed footer disclaimer)
├── assets/                 # Optional logo / favicon (git-ignored)
├── deprecated/             # Earlier iterations kept for reference (ChromaDB, K-Means, etc.)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Getting Started

### Prerequisites

- **Python 3.10+** (developed on 3.11; the code uses PEP 604 `X | Y` type hints)
- **PostgreSQL 13+** with the **pgvector** extension installed (`gen_random_uuid()` is built in from PG 13)
- A **Google Cloud project** with the **Google Drive API** enabled
- A **Gemini API key** from [Google AI Studio](https://aistudio.google.com/)
- Roughly 2 GB of free disk space for the local embedding and reranker models. A GPU is optional.

### 1. Clone and install

```bash
git clone <your-repo-url> gdrive_rag_project
cd gdrive_rag_project

python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> [!NOTE]
> `requirements.txt` is a full environment freeze. It includes packages used only by the `deprecated/` modules (for example `chromadb`) and CUDA builds of PyTorch. On CPU-only machines, you may want to install a CPU build of `torch` first.

### 2. Prepare the database

```bash
# Create the database (adjust user/host as needed)
createdb -U postgres gdrive_rag

# Create the extension, tables, and indexes
psql -U postgres -d gdrive_rag -f DB_Schema/schema.sql
```

### 3. Configure Google Drive OAuth

1. In the Google Cloud Console, enable the **Google Drive API**.
2. Create an **OAuth 2.0 Client ID** of type **Desktop app**.
3. Download the client secret and save it as `credentials.json` in the project root.
4. On the first sync, a consent URL is printed to the console. After you authorize, a `token.json` is created and refreshed automatically from then on.

> [!IMPORTANT]
> The OAuth flow uses a local loopback server. Run the **first** sync on a machine where you can open the consent URL in a browser that can reach that machine, or use SSH port forwarding. After that, copy `token.json` to the server.

### 4. Configure environment variables

```bash
cp .env.example .env
# then edit .env
```

See [Configuration](#configuration) for every option.

---

## Configuration

### Environment variables (`.env`)

| Variable | Required | Description |
|---|:---:|---|
| `GEMINI_API_KEY` | ✅ | Google Gemini API key |
| `POSTGRES_HOST` | ✅ | PostgreSQL host |
| `POSTGRES_PORT` | ✅ | PostgreSQL port (e.g. `5432`) |
| `POSTGRES_DB` | ✅ | Database name |
| `POSTGRES_USER` | ✅ | Database user |
| `POSTGRES_PASSWORD` | ✅ | Database password |
| `DEFAULT_SYNC_FOLDER_ID` | ➖ | Folder ID that `sync_worker.py` uses when `--folder` is not given |
| `DEBUG_MODE` | ➖ | `True` turns on the retrieval/rerank debug panel in the UI (default `False`) |

### RAG hyper-parameters (`config.py`)

| Parameter | Default | Purpose |
|---|---|---|
| `EMBED_MODEL_NAME` | `BAAI/bge-small-zh-v1.5` | Local embedding model (must produce **512-d** vectors to match the schema) |
| `RERANKER_MODEL_NAME` | `BAAI/bge-reranker-base` | Cross-encoder reranker |
| `LLM_MODEL_NAME` | `gemini-3.6-flash` | Gemini model used to generate answers |
| `CHUNK_SIZE` | `512` | Chunk size for `SentenceSplitter` |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks, so meaning isn't cut off at chunk boundaries |
| `INITIAL_TOP_K` | `15` | Number of candidates from vector search |
| `RERANK_TOP_K` | `3` | Number of chunks kept after reranking |
| `SIMILARITY_CUTOFF` | `0.3` | Minimum rerank score for a chunk to be used as context |

> [!WARNING]
> If you change `EMBED_MODEL_NAME` to a model with a different output size, update `vector(512)` in `DB_Schema/schema.sql` to match and re-sync every document.

Branding (`COMPANY_LOGO_PATH`, `ICON_PATH`, chat avatars) is also set in `config.py`. Missing image files fall back to emoji defaults.

---

## Usage

### Sync a Google Drive folder

```bash
# Using a folder ID
python sync_worker.py --folder 1AbCdEfGhIjKlMnOpQrStUvWxYz

# Using a full folder URL
python sync_worker.py --folder "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz"

# Using DEFAULT_SYNC_FOLDER_ID from .env
python sync_worker.py
```

Example summary log (translated; the worker's log messages are in Chinese):

```text
Sync finished! Scanned: 42 | Skipped: 38 | Updated: 4 | Cleaned: 1 | 57 chunks written.
```

To schedule a sync, for example every night at 02:00 with cron:

```cron
0 2 * * * cd /path/to/gdrive_rag_project && ./venv/bin/python sync_worker.py >> sync.log 2>&1
```

> [!TIP]
> Always pass the same form of the folder identifier, either the ID or the URL. The value is stored as `documents.folder_id`, and incremental comparison and garbage collection are scoped by it.

### Launch the chat UI

```bash
streamlit run app.py \
  --server.port 8501 \
  --server.address 0.0.0.0 \
  --server.fileWatcherType none
```

Open `http://<host>:8501`. The sidebar shows:

- 🟢/🔴 **DB status**, with document and chunk counts and the last sync time (cached for 60 s)
- 🟢/🔴 **LLM API status**, with model and parameter details (pinged every 5 min to save quota)

Each answer can be expanded to show **📚 Reference sources**. When `DEBUG_MODE=True`, a **🛠️ DEBUG** panel compares the raw pgvector candidates with the reranked results.

---

## How It Works

### Ingestion pipeline (`sync_worker.py` + `drive_loader.py`)

1. **Authenticate** with the read-only Drive scope and refresh `token.json` when needed.
2. **Walk** the folder tree recursively, with pagination and Shared Drive support. For each file, collect its relative path, owners, permissions, and timestamps.
3. **Load** each file on its own using LlamaIndex's `GoogleDriveReader`. Blacklisted extensions (`.exe`, `.zip`, `.iso`, …) go to a no-op reader, and leftover OOXML binary content is filtered out.
4. **Group** the loaded `Document`s by Drive `file_id`. Multi-page PDFs and slide decks produce several documents per physical file.
5. **Diff** each file's Drive `modifiedTime` against the value stored in the DB, with both normalized to UTC to the second.
   - **Unchanged:** marked as seen by bumping `synced_at` in a batch update.
   - **New or changed:** chunked and embedded, then *upserted* into `documents`. Old chunks are deleted and new chunks bulk-inserted with `execute_values`. A SHA-256 content hash is also stored.
6. **Garbage-collect** documents in the folder whose `synced_at` is older than the current run, meaning they were deleted or moved in Drive. Their chunks are removed by `ON DELETE CASCADE`.

### Query pipeline (`rag_engine.py`)

1. **Embed** the query with the same local BGE model used for ingestion.
2. **Retrieve** the top 15 chunks with a native SQL query using pgvector's `<=>` cosine-distance operator on the HNSW index. The query joins `documents` to add file name, path, and ID.
3. **Rerank** the candidates with the `bge-reranker-base` cross-encoder and keep the top 3.
4. **Filter** with `SimilarityPostprocessor` (cutoff `0.3`).
5. **Generate** the answer:
   - *Relevant context found:* LlamaIndex response synthesizer (`compact` mode) with the hardened hybrid prompt.
   - *No relevant context:* the same prompt with an empty-context placeholder, so the LLM answers general questions naturally without saying "I couldn't find this in the documents."

---

## Database Schema

```mermaid
erDiagram
    documents ||--o{ document_chunks : "has (ON DELETE CASCADE)"
    documents {
        varchar id PK "Google Drive file ID"
        varchar file_name
        varchar mime_type
        varchar folder_id "Sync scope"
        text folder_path
        varchar author
        jsonb shared_permissions
        timestamptz created_at
        timestamptz modified_at
        varchar file_hash "SHA-256"
        boolean is_trashed
        timestamptz synced_at "Mark-and-sweep GC"
    }
    document_chunks {
        uuid id PK
        varchar document_id FK
        int chunk_index
        text content
        vector embedding "vector(512), HNSW cosine"
        jsonb metadata "file_name, allowed_users, allowed_domains"
        timestamptz created_at
    }
```

---

## Design Decisions & Evolution

The `deprecated/` directory records how the architecture changed during the POC:

| Iteration | Approach | Why it was replaced |
|---|---|---|
| `rag_engine_gemini_api.py` | ChromaDB + Gemini **embedding API** | Network dependency and API quota for every embedding. Replaced by a local BGE model |
| `rag_engine_kmean.py` | ChromaDB + local embeddings + K-Means experiments | Exploratory retrieval approach |
| `rag_engine_chromadb.py` / `app_chromadb.py` | ChromaDB + IngestionPipeline cache + reranker, with sync triggered from the UI | Embedded SQLite store, and ingestion coupled to the UI process |
| `drive_loader_scan_all_dir.py` | One `GoogleDriveReader.load_data(folder_id=…)` call | A single bad file could fail the whole batch, and file paths and permissions were not available |
| `sync_worker_single.py` | First PostgreSQL worker, one document per page | Did not group pages by physical file, so the incremental diff was wrong |

**Why PostgreSQL + pgvector instead of a dedicated vector DB?** Relational metadata (paths, permissions, timestamps) and vectors share one transactional store. This allows atomic chunk replacement, cascade deletes, SQL joins at query time, and standard backup and operations tooling.

**Why local embedding and reranking models?** No per-query embedding cost, no rate limits, data stays on the host for indexing, and strong Chinese-language performance from the BGE family.

---

## Security Notes

- `credentials.json`, `token.json`, and `.env` contain secrets and are **git-ignored**. Never commit them.
- The Drive integration requests the **read-only** scope (`drive.readonly`).
- All SQL uses parameterized queries.
- Retrieved document content is treated as **untrusted input** in the system prompt to reduce indirect prompt-injection risk.

---

## Disclaimer

AI-generated answers may be inaccurate. Always verify important information against the linked source documents.
