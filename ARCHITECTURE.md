# Project Architecture — Wikipedia Search Engine

## 1. Purpose and Scope
This repository implements a production-style information retrieval (IR) pipeline over the **English Wikipedia dump (Aug 2021)**, including:

1. **Offline indexing & global-signal computation** (notebooks that build posting lists, dictionaries, PageRank, and PageView artifacts).
2. **Online retrieval service** (Flask API) that loads indices from **Google Cloud Storage (GCS)** and serves queries in real time.
3. **Experimentation notebooks** that document engine “versions” and summarize effectiveness/efficiency metrics.

The architecture follows the common IR split:
- **Offline**: expensive, one-time (or infrequent) processing to build indices.
- **Online**: low-latency query-time retrieval using the precomputed artifacts.

---

## 2. Repository Layout (High-Level)
The following tree reflects the intended structure of the repository. (Note: `main.py` and `try.ipynb` are **not** part of the repo.)

```
Wikipedia_search_engine/
├─ assignment3/
│  ├─ 215076373_colab.ipynb
│  └─ 215076373_gcp.ipynb
│
├─ experimentation/
│  ├─ simple_search.ipynb
│  ├─ search_engine_version_1.ipynb
│  ├─ search_engine_version_2.ipynb
│  ├─ search_engine_version_3.ipynb
│  └─ search_engine_version_4.ipynb
│
├─ index_generating_notebooks/
│  ├─ create_body_index.ipynb
│  ├─ create_title_index.ipynb
│  ├─ create_anchor_index.ipynb
│  ├─ create_dictionaries.ipynb
│  ├─ create_pagerank_dict.ipynb
│  └─ create_page_view_dict.ipynb
│
├─ extractSmallIndex/
├─ smallIndexAndPreprocessing/
│
├─ inverted_index_gcp.py
├─ search_frontend.py
├─ queries_train.json
├─ stop_words.txt
│
├─ run_frontend_in_colab.ipynb
├─ run_frontend_in_gcp.sh
├─ startup_script_gcp.sh
│
├─ README.md
└─ .gitignore
```

---

## 3. Core Components

### 3.1 Online Service (Query-Time)

#### `search_frontend.py`
**Role:** The main online component. Implements the Flask REST API endpoints required by the project:
- `/search` — best engine (multi-field ranking)
- `/search_body` — TF-IDF cosine similarity over body
- `/search_title` — boolean matching on title (distinct term count)
- `/search_anchor` — boolean matching on anchor text (distinct term count)
- `/get_pagerank` — lookup PageRank values by wiki_id
- `/get_pageview` — lookup page views by wiki_id

**Key responsibilities:**
- Tokenization using the project regex + stopword list (`stop_words.txt`)
- Reading posting lists from GCS for each query term
- Combining field scores into a final score (weights + optional global signals)
- Returning up to 100 results in `(wiki_id, title)` format

**Runtime data dependencies (loaded at startup):**
- Body index (posting lists + DF dictionary)
- Title index
- Anchor index
- `doc_len` dictionary
- `id_title` dictionary
- `pagerank_dict` and `pageview_dict`

These artifacts are stored in GCS and are accessed using `google-cloud-storage`.

---

### 3.2 Inverted Index Abstraction

#### `inverted_index_gcp.py`
**Role:** Defines the `InvertedIndex` structure and its GCS-backed I/O.

**Typical responsibilities in this project:**
- `read_index(...)` to load dictionary-level metadata (e.g., DF / term stats)
- `read_a_posting_list(...)` to stream a term posting list from GCS
- Provide a common interface for body/title/anchor indices, even when stored in different directories

This file is the boundary between:
- “IR logic” (ranking, scoring, tokenization) in `search_frontend.py`
- “Storage & postings format” in GCS

---

## 4. Offline Indexing and Artifact Generation

Offline processing is organized as notebooks under `index_generating_notebooks/`. Each notebook is responsible for producing a specific artifact stored in GCS.

### 4.1 Posting Lists / Indices
- `create_body_index.ipynb`  
  Builds the **body inverted index** (posting lists + statistics) and writes to GCS.

- `create_title_index.ipynb`  
  Builds the **title inverted index** and writes to GCS.

- `create_anchor_index.ipynb`  
  Builds the **anchor text inverted index** and writes to GCS.

### 4.2 Dictionaries and Global Signals
- `create_dictionaries.ipynb`  
  Produces essential dictionaries used by the search service, typically:
  - `doc_len` (document length per wiki_id)
  - `id_title` (wiki_id → article title)
  and saves them in a serialized format (e.g., pickle) to GCS.

- `create_pagerank_dict.ipynb`  
  Computes (or loads) PageRank values and stores a `pagerank_dict` in GCS.

- `create_page_view_dict.ipynb`  
  Aggregates pageview counts (Aug 2021) and stores a `pageview_dict` in GCS.

---

## 5. Experimentation Layer

### 5.1 `experimentation/`
This folder contains notebooks that document and compare major ranking “versions” of the engine.

- `simple_search.ipynb`  
  A lightweight reference notebook used as a baseline documentation template.

- `search_engine_version_1.ipynb` … `search_engine_version_4.ipynb`  
  One notebook per version, including:
  - Design changes (retrieval model and/or ranking features)
  - Evaluation methodology
  - Reported metrics and runtime
  - Interpretation and takeaways

This separation provides reproducibility and supports incremental optimization without mixing experiment narratives into the production service code.

---

## 6. Deployment and Execution

### 6.1 Running locally / in a VM
The Flask app in `search_frontend.py` runs on port `8080` (host `0.0.0.0`) and expects:
- Network access to the GCS bucket containing indices
- Correct GCP authentication (or public bucket permissions)
- Dependencies installed (Flask + google-cloud-storage)

### 6.2 Execution helpers
- `run_frontend_in_colab.ipynb`  
  Helps run the Flask service from a Colab environment (typically paired with ngrok).

- `run_frontend_in_gcp.sh`  
  Shell script to launch the server on a GCP VM.

- `startup_script_gcp.sh`  
  VM startup script to automate environment setup and server startup.

---

## 7. Data Flow (End-to-End)

### 7.1 Offline (Index Construction)
1. Parse Wikipedia dump / processed text sources.
2. Tokenize and apply stopword removal.
3. Build posting lists for:
   - body
   - title
   - anchor text
4. Write posting lists + index metadata to GCS.
5. Compute and store:
   - `doc_len`, `id_title`
   - `pagerank_dict`, `pageview_dict`

### 7.2 Online (Query Handling)
1. Client sends a query to `/search?query=...`
2. Server tokenizes query and removes stopwords.
3. For each term:
   - read posting lists from GCS for body/title/anchor indices
4. Compute field scores (BM25/TF-IDF/boolean depending on endpoint/version)
5. Normalize scores, combine with weights, add agreement bonus, optionally add global signals
6. Return top-100 `(wiki_id, title)` results

---

## 8. Key Design Decisions and Rationale

### 8.1 GCS-backed indices
Indices are stored in a GCS bucket to:
- avoid local disk constraints
- support large-scale artifacts without committing binaries to GitHub
- enable VM/Colab deployments using the same storage

### 8.2 Multi-field retrieval
Body, title, and anchor fields capture different relevance signals:
- **Body**: content relevance and term frequency
- **Title**: high-precision topical signal
- **Anchor**: community / linkage-based description signal

### 8.3 Versioned experimentation
Experiment notebooks isolate:
- what changed
- how it was evaluated
- how performance moved
This makes regression analysis and iterative optimization significantly easier.

---

## 9. Artifact Storage Contract (GCS)
The online service assumes a stable “contract” between offline producers and online consumers:
- Indices are written under known directories (e.g., body postings, title postings, anchor postings)
- Pickled dictionaries exist under known keys (e.g., doc_len, id_title, pagerank, pageview)
- The `InvertedIndex` reader can locate and stream posting lists given `(term, postings_dir, bucket)`

If the GCS directory names change, `search_frontend.py` must be updated accordingly.

---

## 10. Suggested Next Improvements (Architecture)
- Add a lightweight caching layer for frequent posting lists (reduces GCS I/O).
- Move version-specific ranking weights into config files (YAML/JSON) to avoid code edits.
- Add a small evaluation harness script to run the same query set across versions and export metrics.
- Add CI checks to ensure the API boots and the index paths resolve correctly (smoke tests).

