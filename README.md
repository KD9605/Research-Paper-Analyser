# Research Papers Analyser

![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&logoColor=white)
![Google GenAI](https://img.shields.io/badge/Google%20GenAI-Gemini-4285F4?logo=google&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-FF6F00)
![BM25](https://img.shields.io/badge/Lexical%20Search-BM25Okapi-2E7D32)
![PyMuPDF4LLM](https://img.shields.io/badge/PDF%20Parser-PyMuPDF4LLM-6A1B9A)
![LangChain](https://img.shields.io/badge/LangChain-Text%20Splitters-1C3C3C?logo=langchain&logoColor=white)

A modular Hybrid Retrieval-Augmented Generation (RAG) pipeline and retrieval benchmark for academic based research paper PDFs. It pairs **Structure-Aware Markdown Chunking** with **dual indexing—dense semantic search in ChromaD**B using Gemini embeddings and **sparse lexical search via `BM25Okapi`**—fused through **Reciprocal Rank Fusion (RRF)** for grounded, citation-backed question answering with explicit abstention.

---

## RAG Pipeline Architecture

```mermaid
flowchart TD
    A["PDF Corpus (data/*.pdf)"] --> B["Structure-Aware Chunking (PyMuPDF4LLM + LangChain)"]
    B --> C[("ChromaDB (Gemini Embeddings)")]
    B --> D[("BM25Okapi (Sparse Index)")]

    Q["User Query"] --> E["Dense Search"]
    Q --> F["BM25 Search"]
    C --> E
    D --> F

    E --> G["Reciprocal Rank Fusion (Top-K)"]
    F --> G
    G --> H["Grounded LLM Generation (Citations & Abstention)"]
    G -. "Evaluate" .-> I["Benchmark (Recall@K, MRR, Latency)"]
```

- **Offline indexing:** PDFs are parsed to Markdown, chunked with section/page metadata, and indexed into both ChromaDB (`chroma_db/`) and `BM25Okapi` (`bm25_indexed/`).
- **Online query & evaluation:** Each query runs dense and sparse retrieval (`candidate_k=15`), fuses rankings via RRF (`k_rrf=60`, `top_k=5`), and feeds the top chunks to Gemini (`temperature=0.0`) for cited answering or abstention. [`benchmark.ipynb`](benchmark.ipynb) evaluates retrieval modes against [`data/test_questions.json`](data/test_questions.json).

---

## Key Results & Visuals

All metrics below are computed directly from the saved run in [`benchmark_results.csv`](benchmark_results.csv) and [`benchmark.ipynb`](benchmark.ipynb) (`collection="recursive_gemini"`, **481 chunks**, **3072-dim** embeddings, `TOP_K=5`, `CANDIDATE_K=15`, `K_RRF=60`, `run_llm=False`). Summary values are averaged over the **10 answerable questions** (`q1`–`q10`) out of a total 12.

### Overall Retrieval & Latency Summary

| Experiment | Recall@5 | Hit@5 | MRR | Rank-1 Hits | Avg Embed (ms) | Avg Search (ms) | Avg Total Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recursive_gemini (bm25)` | 0.85 | 0.90 | **0.850** | **8 / 10** | **0.00** | **1.136** | **1.136** |
| `recursive_gemini (hybrid)` | 0.95 | **1.00** | 0.795 | 7 / 10 | 463.71 | 4.124 | 467.835 |
| `recursive_gemini (dense)` | **1.00** | **1.00** | 0.767 | 6 / 10 | 463.71 | 2.664 | 466.373 |

### Performance by Question Type

| Experiment | Conceptual Recall@5 (n=3) | Cross-Section Recall@5 (n=1, 2 pages) | Factoid Recall@5 (n=6) | Conceptual MRR | Cross-Section MRR | Factoid MRR |
|---|---:|---:|---:|---:|---:|---:|
| `recursive_gemini (bm25)` | 0.667 | 0.50 | **1.00** | 0.667 | **1.00** | **0.917** |
| `recursive_gemini (hybrid)` | **1.000** | 0.50 | **1.00** | 0.733 | 0.25 | **0.917** |
| `recursive_gemini (dense)` | **1.000** | **1.00** | **1.00** | **0.778** | 0.50 | 0.806 |

### Per-Question Retrieval Breakdown

| Question | Type | BM25 (R@5 / MRR) | Dense (R@5 / MRR) | Hybrid RRF (R@5 / MRR) |
|---|---|---:|---:|---:|
| `q1` | factoid | 1.0 / 1.000 | 1.0 / 0.500 | 1.0 / 1.000 |
| `q2` | factoid | 1.0 / 1.000 | 1.0 / 1.000 | 1.0 / 1.000 |
| `q3` | factoid | 1.0 / 1.000 | 1.0 / 1.000 | 1.0 / 1.000 |
| `q4` | factoid | 1.0 / 1.000 | 1.0 / 0.333 | 1.0 / 0.500 |
| `q5` | conceptual | 1.0 / 1.000 | 1.0 / 1.000 | 1.0 / 1.000 |
| `q6` | factoid | 1.0 / 1.000 | 1.0 / 1.000 | 1.0 / 1.000 |
| `q7` | conceptual | 0.0 / 0.000 | 1.0 / 0.333 | 1.0 / 0.200 |
| `q8` | cross_section | 0.5 / 1.000 | 1.0 / 0.500 | 0.5 / 0.250 |
| `q9` | conceptual | 1.0 / 1.000 | 1.0 / 1.000 | 1.0 / 1.000 |
| `q10` | factoid | 1.0 / 0.500 | 1.0 / 1.000 | 1.0 / 1.000 |

> **Visuals:** Comparison bar charts (Recall@5, MRR, Avg Index Search Latency) and the Recall@5-by-question-type heatmap are currently rendered inline in [`benchmark.ipynb`](benchmark.ipynb) (cells 4 and 5) and have not yet been exported to standalone PNGs in `assets/`. To display them directly on GitHub, save those two figures as `assets/retrieval_comparison.png` and `assets/recall_heatmap.png` and uncomment the embeds below.
>
> <!-- ![Retrieval Comparison: Recall@5, MRR, and Index Search Latency](assets/retrieval_comparison.png) -->
> <!-- ![Recall@5 Heatmap by Question Type](assets/recall_heatmap.png) -->

---

## RAG Components & Strategies

### Structure-Aware Recursive Chunking ([`src/chunking.py`](src/chunking.py))
- Parses PDFs page-by-page using `pymupdf4llm.to_markdown(str(path), page_chunks=True, use_ocr=False)`.
- Normalizes PDF line-break hyphenation before splitting:
  - Preserves hyphens before digits (e.g., `gpt-4o-\n2024-05-13` → `gpt-4o-2024-05-13`).
  - Rejoins broken prose words (e.g., `asso-\nciated` → `associated`).
- Performs two-stage splitting:
  1. `MarkdownHeaderTextSplitter` on `#` (`Title`), `##` (`Section`), `###` (`Subsection`), and `####` (`Subsubsection`) with `strip_headers=False`.
  2. `RecursiveCharacterTextSplitter` with `separators=["\n\n", "\n", ". ", " ", ""]` and `chunk_overlap=150`.
- Tracks `active_section` across pages so chunks without an explicit local header inherit the most recent section title (defaulting to `"Body"`). Each chunk stores `id` (`{stem}_c{idx}`), `text`, `source_file`, `section_title`, `page`, and `chunk_index`.
- Note on defaults: `structure_aware_recursive_chunking()` defaults to `chunk_size=1500`, whereas `load_and_chunk_folder()` defaults to `chunk_size=1000` (both with `chunk_overlap=150`).

### Embedding Setup ([`src/embeddings.py`](src/embeddings.py))
- Uses the `google-genai` SDK with the model configured via `EMBEDDING_MODEL_NAME` (`gemini-embedding-2` in [`.env.example`](.env.example)), defaulting to `output_dimensionality=3072`.
- Separates task types: `RETRIEVAL_DOCUMENT` for indexing chunks and `RETRIEVAL_QUERY` for queries.
- Wraps each document chunk in its own `types.Content(parts=[types.Part.from_text(text=txt)])` object so multimodal embedding models embed items individually rather than merging a batch into one input.
- Applies L2 normalization with NumPy whenever a vector's norm differs from `1.0` beyond `atol=1e-4`.
- Handles rate limits using `batch_size=20`, `sleep_seconds=15.0` between batches, and exponential backoff (`max_retries=5`, `base_delay=5.0`, `max_delay=60.0` with jitter). Daily quota exhaustion errors (`PERDAY`, `PER DAY`, `DAILY`) fail fast rather than retrying.

### BM25 Tokenization & Dual Indexing ([`src/indexing.py`](src/indexing.py))
- Builds two synchronized local stores keyed by `collection_name`:
  - **ChromaDB** (`chroma_db/`): persistent collection configured with `hnsw:space="cosine"`, storing `documents`, `embeddings`, and metadata (`source_file`, `section_title`, `page`, `chunk_index`), upserted in batches of 100. Collection metadata records `embedding_model`, `embedding_dim`, and `source_files`.
  - **BM25** (`bm25_indexed/<collection_name>.pkl`): `rank_bm25.BM25Okapi` index paired with `ids` and `chunks`.
- `tokenize()` lowercases text, applies the same line-break hyphen cleanup used during chunking, and extracts tokens with:
  ```regex
  [a-z0-9]+(?:[._-][a-z0-9]+)*
  ```
  This preserves technical identifiers common in research papers (e.g., `cve-2009-1918`, `gpt-4o-2024-05-13`, `v0.5.0`, `text-embedding-3-small`).
- `load_indexes()` caches loaded `(collection, bm25_data)` pairs in memory and verifies that ChromaDB and BM25 chunk counts match.

### Hybrid Retrieval & Reciprocal Rank Fusion ([`src/retrieval.py`](src/retrieval.py))
- `dense_search()` retrieves top `candidate_k` chunks from ChromaDB and converts cosine distance to similarity via `1.0 - distance`.
- `bm25_search()` scores tokenized queries with `BM25Okapi`, sorts descending, and stops once `score <= 0.0`.
- `hybrid_search()` fetches `candidate_k=15` candidates from both retrievers and merges them using Reciprocal Rank Fusion (with `k_rrf=60`, `top_k=5`):

  $$\text{RRF}(d) = \sum_{i \in \{\text{dense}, \text{bm25}\}} \frac{1}{k_{\text{rrf}} + \text{rank}_i(d)}$$

  Duplicate document IDs within a single ranked list are ignored (first rank kept). Each fused hit retains `rrf_score`, per-retriever `ranks`, and `component_scores`.

### Grounded Generation, Citations & Abstention ([`src/rag.py`](src/rag.py))
- Defaults to `GENERATION_MODEL_NAME` (`gemini-2.5-flash` in [`.env.example`](.env.example)) at `temperature=0.0`.
- Formats each chunk with explicit provenance headers: `[Chunk i] Source: {source_file} | Page: {page} | Section: {section_title}`.
- `SYSTEM_INSTRUCTION` enforces:
  1. Answer using **only** the provided context chunks.
  2. Cite every factual claim inline as `[source_file | p.page | section_title]`.
  3. Explicitly state that the answer is not found in the provided papers if context is insufficient—no guessing or outside knowledge.
  4. Keep responses concise, technical, and structured.
- Short-circuits empty retrieval lists directly to `"Not found in the provided papers."` without calling the LLM.

---

## Tech Stack

| Tool / Model | Purpose |
|---|---|
| Python `>=3.11` | Core runtime |
| `google-genai >=3.9.0` | Gemini SDK for embeddings and grounded answer generation |
| `gemini-embedding-2` (`.env.example`) | 3072-dim document/query embeddings (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) |
| `gemini-2.5-flash` (`.env.example`) | Generation LLM (`temperature=0.0`) for cited QA |
| `chromadb >=1.5.9` | Persistent local vector database (`hnsw:space="cosine"`) |
| `rank-bm25 >=0.2.2` | Sparse lexical retrieval (`BM25Okapi`) |
| `pymupdf4llm >=2.3` | Page-chunked PDF-to-Markdown extraction |
| `langchain-text-splitters >=1.2.0` | `MarkdownHeaderTextSplitter` and `RecursiveCharacterTextSplitter` |
| `numpy >=2.4.6` | Vector L2 normalization and BM25 score sorting |
| `python-dotenv >=1.2.4` | Loading API keys and model names from `.env` |
| `pandas`, `matplotlib`, `seaborn`, `ipykernel` | Optional `[benchmark]` extra for notebook evaluation and plots |

---

## Project Directory Structure

```text
.
├── bm25_indexed/             # [gitignored, local] Pickled BM25Okapi indexes (e.g., recursive_gemini.pkl)
├── chroma_db/                # [gitignored, local] Persistent ChromaDB vector store
├── data/
│   ├── rp1.pdf               # Network forensics evidence graphs paper (15 pages)
│   ├── rp2.pdf               # Heterogeneous entity matching survey (25 pages)
│   ├── rp3.pdf               # DIALOG digital forensic ontology paper (11 pages)
│   ├── rp4.pdf               # DF-GRAPH forensic Graph-RAG paper (10 pages)
│   └── test_questions.json   # 12 labeled evaluation questions with ground truth & expected sources
├── src/
│   ├── __init__.py           # Package marker
│   ├── chunking.py           # PDF-to-Markdown conversion and structure-aware recursive chunking
│   ├── embeddings.py         # Gemini embedding client, batching, L2 norm, and retry/backoff logic
│   ├── indexing.py           # BM25 tokenizer and synchronized ChromaDB + BM25 index build/load
│   ├── rag.py                # Context formatting, citation/abstention prompt, and ask() pipeline
│   └── retrieval.py          # Dense, BM25, RRF, and hybrid search implementations
├── .env                      # [gitignored, local] API key and model configuration
├── .env.example              # Template for GEMINI_API_KEY, embedding, and generation model names
├── .gitignore                # Ignores .env, .venv/, chroma_db/, bm25_indexed/, caches, and build artifacts
├── benchmark.ipynb           # End-to-end retrieval benchmark, metrics summary, and visualizations
├── benchmark_results.csv     # Saved per-query benchmark results (36 rows: 3 modes × 12 questions)
├── LICENSE                   # MIT License
├── pyproject.toml            # Package metadata, dependencies, and optional [benchmark] extras
└── README.md                 # Project documentation
```

> Note: `bm25_indexed/`, `chroma_db/`, and `.env` exist locally after setup/indexing and are excluded from version control via [`.gitignore`](.gitignore).

---

## Evaluation Methodology & Benchmark Dataset

### Paper Corpus (`data/`)

| File | Pages | Paper |
|---|---:|---|
| `rp1.pdf` | 15 | Liu, C., Singhal, A., & Wijesekera, D. (2013). *Creating Integrated Evidence Graphs for Network Forensics.* Advances in Digital Forensics IX, IFIP AICT 410, pp. 227–241. |
| `rp2.pdf` | 25 | Moslemi, M. H., Mousavi, A., Behkamal, B., & Milani, M. (2026). *Heterogeneity in entity matching: A survey and experimental analysis.* Data & Knowledge Engineering, 164, 102575. |
| `rp3.pdf` | 11 | Kahvedžić, D., & Kechadi, T. (2009). *DIALOG: A framework for modeling, analysis and reuse of digital forensic knowledge.* Digital Investigation, 6, S23–S33. |
| `rp4.pdf` | 10 | Lee, J., Lim, C., Jin, B., Min, M., & Kim, H. (2025). *DF-graph: Structured and explainable analysis of communication data for digital forensics.* Forensic Science International: Digital Investigation, 54, 301981. |

Indexing all 4 PDFs into `recursive_gemini` produced **481 chunks** (3072-dim embeddings) in **410.43 s** (recorded in [`benchmark.ipynb`](benchmark.ipynb), cell 1).

### Question Categories (`data/test_questions.json`)

The evaluation set contains **12 questions** across 4 categories:

| Category | Count | IDs | Purpose |
|---|---:|---|---|
| `factoid` | 6 | `q1`, `q2`, `q3`, `q4`, `q6`, `q10` | Exact metrics, model names, CVE IDs, coefficients, and Windows Registry paths |
| `conceptual` | 3 | `q5`, `q7`, `q9` | Time complexity, taxonomies, and framework sub-ontologies |
| `cross_section` | 1 | `q8` | Synthesis across 2 expected pages (`rp2.pdf` p.19 and p.20) |
| `negative` | 2 | `q11`, `q12` | Unanswerable questions testing abstention (`"Not found in the provided papers."`) |

### Metrics

Matching evaluates whether a retrieved chunk matches an expected `(source_file, page)` pair (case-insensitive filename, integer page match) within the top `K=5` chunks:
- **Recall@K:** Fraction of unique expected `(source_file, page)` pairs retrieved in the top `K`.
- **Hit@K:** `1.0` if at least one expected page appears in the top `K`, else `0.0`.
- **MRR (Mean Reciprocal Rank):** `1 / rank` of the first matching chunk in the top `K` (`0.0` if missed).
- **Latency (`embed_ms`, `search_ms`, `latency_ms`):** Query embedding time (cached across `dense` and `hybrid` modes per question in the benchmark loop, after one warmup call to `embed_query`), local index search time, and total time.
- **Abstention (`abstained`):** Checks `"not found" in answer.lower()` on `negative` questions when `run_llm=True`.

### Key Takeaways

1. **Dense leads on recall:** `recursive_gemini (dense)` achieved **1.00 Recall@5** and **1.00 Hit@5**, retrieving every required page across all 10 answerable questions (including both pages for `q8`).
2. **BM25 leads on rank-1 precision and speed:** `recursive_gemini (bm25)` achieved the highest **MRR (0.850, 8/10 rank-1 hits)** and fastest latency (**1.136 ms**, ~410× faster than embedding-backed modes), with **1.00 Recall@5** on factoids. It missed conceptual question `q7` completely (`0.0`) and retrieved only 1 of 2 pages for `q8` (`0.50`).
3. **Hybrid balances coverage and ranking, with page-crowding on `q8`:** `recursive_gemini (hybrid)` matched Dense's **1.00 Hit@5** and **1.00 Recall@5** on factoid and conceptual questions and beat Dense on **MRR (0.795 vs. 0.767)**. On `q8`, repeated chunks from the same pages (`rp2.pdf:p.15` and `rp2.pdf:p.19` each appeared twice in the top 5) crowded out `rp2.pdf:p.20`, lowering `q8` Recall@5 to `0.50` and MRR to `0.25`.
4. **Embedding API dominates latency:** For Dense and Hybrid, query embedding (`463.71 ms`) accounts for **>99%** of total query latency; local search takes only **2.66–4.12 ms**.
5. **End-to-end generation evaluation pending:** Negative questions (`q11`, `q12`) are excluded from retrieval metrics and have empty `abstained`/`answer` fields because the saved run used `run_llm=False`.

---

## Setup & Usage

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/KD9605/Research-Paper-Analyser.git
cd Research-Paper-Analyser

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Core package
pip install -e .

# With benchmark notebook dependencies (ipykernel, matplotlib, pandas, seaborn)
pip install -e ".[benchmark]"
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your Gemini API key:

```bash
# Windows (PowerShell):
Copy-Item .env.example .env
# Linux / macOS:
# cp .env.example .env
```

```env
GEMINI_API_KEY=your_api_key_here
EMBEDDING_MODEL_NAME=gemini-embedding-2
GENERATION_MODEL_NAME=gemini-2.5-flash
```

### 3. Index PDFs (`data/` → ChromaDB + BM25)

```python
from src.chunking import load_and_chunk_folder
from src.indexing import build_indexes

chunks = load_and_chunk_folder("data")
stats = build_indexes(chunks, collection_name="recursive_gemini", rebuild=True)
print(stats)
```

### 4. Run a Hybrid RAG Query

```python
from src.rag import ask

result = ask(
    collection_name="recursive_gemini",
    query="What exact match accuracy, BERTScore-F1, and faithfulness did DF-GRAPH achieve?",
    top_k=5,
    candidate_k=15,
    k_rrf=60,
)

print(result["answer"])
for src in result["sources"]:
    print(src["id"], src["metadata"], round(src["rrf_score"], 4))
```

### 5. Run the Benchmark Notebook

Open and execute [`benchmark.ipynb`](benchmark.ipynb) using your `.venv` Python kernel:
- On a **fresh clone** (no `chroma_db/` or `bm25_indexed/` yet), run step 3 above **or** set `REBUILD_INDEX = True` in cell 0 so the index is built from `data/*.pdf`.
- Once indexed, leave `REBUILD_INDEX = False` to reuse `chroma_db/` and `bm25_indexed/recursive_gemini.pkl`.
- Set `run_llm=True` in the `run_benchmark(...)` call (cell 2) to also score generated answers and negative-question abstention (`q11`, `q12`).
- Executing the notebook overwrites `benchmark_results.csv` and renders the comparison bar chart (cell 4) and Recall@5 heatmap (cell 5).

---

## References & Resources Used

- [Google GenAI Python SDK (`google-genai`)](https://googleapis.github.io/python-genai/) — Gemini embedding and text generation APIs
- [ChromaDB Documentation](https://docs.trychroma.com/) — Persistent vector store and cosine HNSW indexing
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) — `BM25Okapi` sparse retrieval library
- [PyMuPDF4LLM Documentation](https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/) — PDF-to-Markdown extraction for LLM/RAG pipelines
- [LangChain Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/) — `MarkdownHeaderTextSplitter` and `RecursiveCharacterTextSplitter`
- [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — Reference on combining hybrid BM25 + embeddings with RRF and contextual chunking
