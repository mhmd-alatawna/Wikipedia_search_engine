# Wikipedia Search Engine (IR Final Project)

## Overview
This repository contains the implementation of a **Wikipedia search engine** built over the **August 2021 English Wikipedia dump**.  
The system implements multiple retrieval and ranking strategies, integrates precomputed global signals (PageRank and PageView), and exposes a **RESTful search API** using Flask.

The project was developed iteratively, with multiple engine versions evaluated and documented. The current implementation corresponds to the **final and best-performing version** described in the accompanying report.

---

## Key Features
- Inverted-index–based retrieval over Wikipedia articles
- Multiple retrieval strategies:
  - TF-IDF + cosine similarity
  - BM25
  - Boolean retrieval (title & anchor)
- Multi-field ranking:
  - Body
  - Title
  - Anchor text
- Global signals:
  - PageRank
  - PageView counts
- Agreement bonus between fields
- Indexes stored on **Google Cloud Storage (GCS)**
- REST API compliant with course requirements

---

## System Architecture

### High-level pipeline
```
Query
  ↓
Tokenization + Stopword Removal
  ↓
Parallel Retrieval
  ├── Body (BM25)
  ├── Title (Boolean)
  └── Anchor (Boolean)
  ↓
Score Normalization
  ↓
Weighted Combination + Agreement Bonus
  ↓
PageRank / PageView Boost
  ↓
Top-100 Ranked Results
```

---

## Data and Indexes

All indexing data is stored **externally** in a public Google Cloud Storage bucket.

### Google Cloud Storage
- **Bucket name:** `mohammad_bucket1`
- **Stored data:**
  - Body inverted index postings
  - Title postings
  - Anchor text postings
  - Document length dictionary
  - ID → title mapping
  - PageRank dictionary
  - PageView dictionary

Indexes are streamed directly from GCS at query time.

---

## Tokenization and Preprocessing

### Tokenization
- Lowercasing
- Regex-based token extraction:
  ```
  [\#\@\w](['\-]?\w){2,24}
  ```
- Stopword removal using `stop_words.txt`
- **No stemming or lemmatization** (by design)

---

## Retrieval Methods

### Body Retrieval
- **TF-IDF + Cosine Similarity**
  - Baseline implementation
  - Query and document vector normalization
- **BM25 (final choice)**
  - Parameters:
    - `k1 = 1.5`
    - `b = 0.75`
    - `k3 = 100`
  - Document-length normalized
  - Significantly outperformed TF-IDF

### Title Retrieval
- **Boolean retrieval**
  - Ranks documents by number of **distinct query terms** in the title

### Anchor Text Retrieval
- **Boolean retrieval**
  - Counts distinct query terms appearing in anchor text linking to the page

---

## Ranking Function (Final Engine)

Final score computation:

```
score =
  0.55 · body_score_norm +
  0.30 · title_score_norm +
  0.15 · anchor_score_norm +
  0.05 · pagerank_norm +
  0.05 · pageview_norm
```

### Agreement Bonus
```
score += 0.10 · (title_score_norm × body_score_norm)
score += 0.05 · (anchor_score_norm × body_score_norm)
```

### Normalization
- Field scores normalized by **maximum per-query score**
- PageRank and PageView are log-scaled and normalized globally

---

## REST API Endpoints

### `/search`
Main search endpoint (best engine).

```
GET /search?query=machine+learning
```

Returns up to 100 ranked `(wiki_id, title)` pairs.

---

### `/search_body`
Body-only search using **TF-IDF + cosine similarity**.

```
GET /search_body?query=information+retrieval
```

---

### `/search_title`
Returns **all** documents containing query terms in the title.

```
GET /search_title?query=computer+science
```

---

### `/search_anchor`
Returns **all** documents containing query terms in anchor text.

```
GET /search_anchor?query=neural+networks
```

---

### `/get_pagerank` (POST)
Returns PageRank values for provided Wikipedia IDs.

```python
requests.post("/get_pagerank", json=[1, 5, 8])
```

---

### `/get_pageview` (POST)
Returns August 2021 pageview counts.

```python
requests.post("/get_pageview", json=[1, 5, 8])
```

---

## Running the Server

### Requirements
- Python 3.9+
- Flask
- google-cloud-storage
- Public access to the GCS bucket

### Install dependencies
```bash
pip install flask google-cloud-storage
```

### Run
```bash
python app.py
```

Server runs on:
```
http://0.0.0.0:8080
```

---

## Project Structure
```
.
├─ app.py                  # Flask API and ranking logic
├─ inverted_index_gcp.py   # Inverted index abstraction
├─ stop_words.txt          # English stopwords
├─ README.md
```

Index data is stored externally on GCS.

---

## Experimental Versions
- **V1:** TF-IDF + Boolean
- **V2:** BM25 on all fields
- **V3:** BM25 (body) + Boolean (title & anchor)
- **V4:** + PageRank & PageView

Versions are documented in the report and tagged in GitHub.

---

## Known Limitations
- Query latency dominated by GCS I/O
- No query expansion
- No semantic retrieval
- No caching layer

---

## Future Work
- Posting list caching
- Query expansion (PRF)
- Stemming / lemmatization
- Learning-to-rank models

---

## Author
**Mohammad Alatawna**  
Information Systems Engineering  
Ben-Gurion University of the Negev
