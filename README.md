
# Vaidh - AI Legal Research Assistant

Vaidh is an experimental legal research and retrieval system developed for the Applied AI assignment. It indexes a supplied legal corpus and compares sparse, dense, hybrid, graph-expanded, and neural reranking approaches for retrieving relevant legal passages.

## Project objectives

- Inspect and validate the supplied legal corpus.
- Split source documents into overlapping passages while preserving source offsets.
- Implement BM25 sparse retrieval.
- Implement dense retrieval using Sentence Transformers.
- Combine sparse and dense rankings using Reciprocal Rank Fusion (RRF).
- Explore graph-expanded retrieval using shared statutory provisions and case-family relationships.
- Compare two frozen cross-encoder rerankers on a common hybrid candidate pool.
- Prepare training and validation passage-pair candidates.

## Dataset

The supplied assessment pack is located in `Applied_AI_Student_Pack/`.

The inspected legal corpus contains:

- 244 documents
- 1,000,000 whitespace-separated words
- 241 judgments
- 3 statutory extracts
- English-language documents

The meeting dataset and other assessment materials are retained in the supplied pack.

Do not modify the original source corpus or assessment reference files.

## Retrieval pipeline

### 1. Chunking

- Chunk size: 350 words
- Overlap: 60 words
- Source character offsets are preserved.
- Output: `artifacts/corpus_chunks.jsonl`

### 2. Sparse retrieval

BM25 provides lexical retrieval using tokenized passage text.

Implementation: `src/retrieval/bm25_search.py`

### 3. Dense retrieval

Dense retrieval uses `sentence-transformers/all-MiniLM-L6-v2` to encode smaller text windows within the source chunks.

Implementation: `src/retrieval/dense_search.py`

### 4. Hybrid retrieval

Sparse and dense rankings are combined using Reciprocal Rank Fusion (RRF).

Implementation: `src/retrieval/hybrid_search.py`

### 5. Graph-expanded retrieval

The experimental graph approach expands BM25 seed results through shared statutory provision and case-family relationships. It is not a full legal citation graph.

Implementation: `src/retrieval/graph_search.py`

### 6. Reranking

Two frozen cross-encoder models rerank the same hybrid candidate pool:

- `cross-encoder/ms-marco-MiniLM-L-6-v2`
- `BAAI/bge-reranker-base`

The experiment uses up to 20 hybrid candidates per official query.

Implementation: `src/retrieval/evaluate_rerankers.py`

## Evaluation

The consistent sparse, dense, and hybrid baseline evaluations use the same official query set and passage-matching rule.

| Method | Passage Recall@5 | Passage MRR@5 |
|---|---:|---:|
| Sparse (BM25) | 0.7500 | 0.6667 |
| Dense | 0.6500 | 0.5250 |
| Hybrid (RRF) | 0.6500 | 0.5750 |

Reranker experiment:

| Method | Passage Recall@5 | Passage MRR@5 |
|---|---:|---:|
| Hybrid candidate order | 0.6500 | 0.5750 |
| MiniLM reranker | 0.7500 | 0.4833 |
| BGE reranker | 0.8500 | 0.5983 |

The graph experiment was evaluated on a three-query subset and should not be directly compared with the full ten-query results.

These are results on the supplied assessment references, not a claim of exhaustive legal relevance.

## Training and validation candidates

Candidate preparation and review files are stored in `artifacts/`.

- Training candidates: 10 questions across 5 training case families.
- Validation candidates: 3 questions across 2 separate case families.
- Candidate labels must be manually inspected and confirmed before being described as human-verified annotations.

## Project structure

Vaidh-Lexora/
- Applied_AI_Student_Pack/
  - data/
- artifacts/
- scripts/
- src/
  - retrieval/
- README.md
## Environment setup

Python 3.13.5 was used during development.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project's Python dependencies using the submitted `requirements.txt` once it has been prepared:

```powershell
pip install -r requirements.txt
```

Some embedding and reranking models may need to be downloaded the first time they are used. The experiments were run on CPU.

## Important limitations

- Retrieval relevance is evaluated against the supplied reference passages and matching rules.
- The reference passages are positive evaluation anchors, not an exhaustive set of all relevant passages.
- The rerankers can only reorder passages present in the hybrid candidate pool. They cannot recover a relevant passage that was not retrieved.
- The graph experiment uses shared provision and case-family relationships; it does not represent a complete legal citation network.
- The system is an experimental research assistant and does not certify that retrieved legal material reflects current law.
- Outputs should be checked against the original legal sources before being relied upon.



