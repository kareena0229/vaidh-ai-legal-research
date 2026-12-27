
from pathlib import Path

from bm25_search import BM25Search, load_chunks
from dense_search import DenseSearch


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "corpus_chunks.jsonl"
)

RRF_K = 60


# --------------------------------------------------
# HYBRID RETRIEVAL ENGINE
# --------------------------------------------------

class HybridSearch:

    def __init__(self, chunks):

        if not chunks:
            raise ValueError(
                "Cannot create hybrid index without chunks."
            )

        print("\nInitializing BM25 retriever...")

        self.sparse_engine = BM25Search(chunks)

        print("\nInitializing dense retriever...")

        self.dense_engine = DenseSearch(chunks)

        print("\nHybrid retrieval engine initialized.")

    # --------------------------------------------------
    # RECIPROCAL RANK FUSION
    # --------------------------------------------------

    def search(
        self,
        query,
        top_k=20,
        filters=None,
        candidate_k=100
    ):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError(
                "top_k and candidate_k must be positive."
            )

        # Retrieve candidate rankings independently.
        sparse_results = self.sparse_engine.search(
            query,
            top_k=candidate_k,
            filters=filters
        )

        dense_results = self.dense_engine.search(
            query,
            top_k=candidate_k,
            filters=filters
        )

        fused_results = {}

        # Add BM25 reciprocal rank contributions.
        for rank, result in enumerate(
            sparse_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "dense_rank": None,
                    "bm25_score": None,
                    "dense_score": None
                }

            fused_results[chunk_id]["rrf_score"] += (
                1 / (RRF_K + rank)
            )

            fused_results[chunk_id]["bm25_rank"] = rank

            fused_results[chunk_id]["bm25_score"] = (
                result["score"]
            )

        # Add dense reciprocal rank contributions.
        for rank, result in enumerate(
            dense_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "dense_rank": None,
                    "bm25_score": None,
                    "dense_score": None
                }

            fused_results[chunk_id]["rrf_score"] += (
                1 / (RRF_K + rank)
            )

            fused_results[chunk_id]["dense_rank"] = rank

            fused_results[chunk_id]["dense_score"] = (
                result["score"]
            )

        # Rank candidates by their fused RRF score.
        ranked_results = sorted(
            fused_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return ranked_results[:top_k]


# --------------------------------------------------
# MANUAL SEARCH TEST
# --------------------------------------------------

def main():

    print("\nVAIDH - HYBRID LEGAL RETRIEVAL")

    print("=" * 55)

    chunks = load_chunks(CHUNKS_FILE)

    print(f"Legal chunks loaded: {len(chunks)}")

    engine = HybridSearch(chunks)

    print("\nHybrid retrieval is ready.")

    print("Type 'exit' to close.")

    while True:

        query = input("\nYour question: ").strip()

        if query.lower() == "exit":

            print("\nHybrid search session closed.")

            break

        if not query:

            print("Please enter a question.")

            continue

        results = engine.search(
            query,
            top_k=5
        )

        if not results:

            print("\nNo matching passages found.")

            continue

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"\nResult #{rank}")

            print(
                f"RRF Score: {result['rrf_score']:.6f}"
            )

            print(
                f"BM25 Rank: {result['bm25_rank']}"
            )

            print(
                f"Dense Rank: {result['dense_rank']}"
            )

            print(f"Title: {result['title']}")

            print(f"Court: {result['court']}")

            print(f"Date: {result['decision_date']}")

            print(f"Document ID: {result['document_id']}")

            print(f"Chunk ID: {result['chunk_id']}")

            print("\nPassage:")

            print(result["text"][:700])

            print("-" * 55)


if __name__ == "__main__":
    main()
