import json
import re
from collections import defaultdict
from pathlib import Path

from bm25_search import BM25Search


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Applied_AI_Student_Pack" / "data"
CHUNKS_FILE = PROJECT_ROOT / "artifacts" / "corpus_chunks.jsonl"
DOCUMENTS_FILE = DATA_ROOT / "clean_corpus" / "documents.jsonl"

PROVISION_PATTERN = re.compile(
    r"\b(?:section|sec\.?|s\.)\s*(\d+[a-z]?)",
    re.IGNORECASE
)


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def extract_provisions(text):
    """Extract explicit statutory section references."""
    return {
        f"section {match.lower()}"
        for match in PROVISION_PATTERN.findall(text or "")
    }


class GraphSearch:
    """
    Lightweight legal graph retrieval.

    Nodes:
      - Documents
      - Case families
      - Statutory provisions

    Edges:
      - document -> case family
      - document -> statutory provision

    BM25 supplies seed documents and ranks the expanded candidate passages.
    """

    def __init__(self, chunks, documents, seed_k=30):
        self.chunks = chunks
        self.documents = documents
        self.seed_k = seed_k

        self.document_by_id = {
            doc["document_id"]: doc for doc in documents
        }

        self.chunks_by_document = defaultdict(list)
        for chunk in chunks:
            self.chunks_by_document[chunk["document_id"]].append(chunk)

        self.family_to_documents = defaultdict(set)
        self.provision_to_documents = defaultdict(set)
        self.document_to_provisions = {}

        for doc in documents:
            doc_id = doc["document_id"]
            family_id = doc.get("case_family_id")

            if family_id:
                self.family_to_documents[family_id].add(doc_id)

            provisions = extract_provisions(doc.get("text", ""))
            self.document_to_provisions[doc_id] = provisions

            for provision in provisions:
                self.provision_to_documents[provision].add(doc_id)

        self.full_sparse_index = BM25Search(chunks)

    def _matches_filters(self, doc, filters):
        if not filters:
            return True

        court = filters.get("court")
        if court and doc.get("court") != court:
            return False

        cutoff = filters.get("decision_date_to")
        date = doc.get("decision_date")

        if cutoff and (not date or date > cutoff):
            return False

        document_type = filters.get("document_type")
        if document_type and doc.get("document_type") != document_type:
            return False

        return True

    def search(self, query, top_k=5, filters=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Stage 1: retrieve initial lexical seed passages.
        seed_results = self.full_sparse_index.search(
            query,
            top_k=self.seed_k,
            filters=filters
        )

        if not seed_results:
            return []

        seed_document_ids = {
            result["document_id"] for result in seed_results
        }

        # Stage 2: find graph neighbors through provision and family nodes.
        candidate_document_ids = set(seed_document_ids)
        matched_provisions = set()

        for doc_id in seed_document_ids:
            provisions = self.document_to_provisions.get(doc_id, set())

            for provision in provisions:
                matched_provisions.add(provision)
                candidate_document_ids.update(
                    self.provision_to_documents.get(provision, set())
                )

            doc = self.document_by_id.get(doc_id, {})
            family_id = doc.get("case_family_id")

            if family_id:
                candidate_document_ids.update(
                    self.family_to_documents.get(family_id, set())
                )

        # Apply the same official metadata restrictions to graph neighbors.
        candidate_document_ids = {
            doc_id
            for doc_id in candidate_document_ids
            if doc_id in self.document_by_id
            and self._matches_filters(
                self.document_by_id[doc_id], filters
            )
        }

        candidate_chunks = [
            chunk
            for doc_id in candidate_document_ids
            for chunk in self.chunks_by_document.get(doc_id, [])
        ]

        if not candidate_chunks:
            return []

        # Stage 3: rank passages inside the graph-expanded candidate pool.
        candidate_index = BM25Search(candidate_chunks)
        results = candidate_index.search(
            query,
            top_k=top_k
        )

        for result in results:
            doc_id = result["document_id"]
            result["graph_seed_document"] = doc_id in seed_document_ids
            result["graph_provisions"] = sorted(
                self.document_to_provisions.get(doc_id, set())
                & matched_provisions
            )
            result["graph_family_id"] = (
                self.document_by_id[doc_id].get("case_family_id")
            )

        return results


if __name__ == "__main__":
    chunks = read_jsonl(CHUNKS_FILE)
    documents = read_jsonl(DOCUMENTS_FILE)

    graph = GraphSearch(chunks, documents)

    print("Graph index ready.")
    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Provision nodes:", len(graph.provision_to_documents))
    print("Case-family nodes:", len(graph.family_to_documents))

    test_query = (
        "Can agreed damages be recovered where it is difficult "
        "to prove exact loss and the amount is a genuine pre-estimate?"
    )

    print("\n========== GRAPH SEARCH TEST ==========")

    for rank, result in enumerate(
        graph.search(test_query, top_k=5),
        start=1
    ):
        print(f"\nRank {rank}: {result['title']}")
        print("Document:", result["document_id"])
        print("BM25 score:", result["score"])
        print("Seed document:", result["graph_seed_document"])
        print("Connected provisions:", result["graph_provisions"])
        print("Passage:", result["text"][:350])
