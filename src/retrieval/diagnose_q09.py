import json
from pathlib import Path

from hybrid_search import HybridSearch

ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = ROOT / "artifacts" / "corpus_chunks.jsonl"

with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
    chunks = [json.loads(line) for line in file if line.strip()]

query = (
    "In the supplied Indian Contract Act extract, what compensation "
    "does Section 74 describe when a contract names a penalty or a "
    "sum payable on breach?"
)

target_document = "statute-contract-extract"

print("Initializing Hybrid retrieval...")
retriever = HybridSearch(chunks)

print("\nSearching with candidate_k=1000...")
results = retriever.search(
    query,
    top_k=1000,
    filters=None,
    candidate_k=1000,
)

target_results = [
    (rank, result)
    for rank, result in enumerate(results, start=1)
    if result.get("document_id") == target_document
]

print(f"\nTotal returned: {len(results)}")
print(f"Statutory document matches: {len(target_results)}")

if target_results:
    for rank, result in target_results[:10]:
        print(f"\nRank: {rank}")
        print(f"Chunk: {result.get('chunk_id')}")
        print(f"RRF score: {result.get('rrf_score')}")
        print(f"Text: {result.get('text', '')[:700]}")
else:
    print("Statutory document was not retrieved in this expanded search.")