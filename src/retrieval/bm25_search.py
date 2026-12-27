
import json
import math
import re
from collections import Counter
from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    PROJECT_ROOT / "artifacts" / "corpus_chunks.jsonl"
)


# --------------------------------------------------
# BM25 PARAMETERS
# --------------------------------------------------

K1 = 1.5
B = 0.75


# --------------------------------------------------
# TEXT TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    """
    Convert text into searchable terms.

    Keeps legal references such as 115(7) and 2(1)
    together instead of splitting them into separate numbers.
    """

    return re.findall(
        r"[a-z]+|\d+(?:\(\d+\))*",
        text.lower()
    )


# --------------------------------------------------
# LOAD LEGAL CHUNKS
# --------------------------------------------------

def load_chunks(file_path=CHUNKS_FILE):
    """Load generated legal passages from JSONL."""

    chunks = []

    if not file_path.exists():
        raise FileNotFoundError(
            f"Chunk file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                chunks.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    if not chunks:
        raise ValueError("No legal chunks were found.")

    return chunks


# --------------------------------------------------
# BM25 SEARCH ENGINE
# --------------------------------------------------

class BM25Search:

    def __init__(self, documents, k1=K1, b=B):

        if not documents:
            raise ValueError(
                "Cannot build BM25 index with empty documents."
            )

        self.documents = documents
        self.k1 = k1
        self.b = b

        self.term_counts = []
        self.document_frequency = Counter()
        self.document_lengths = []
        self.length_factors = []

        self.total_documents = len(documents)

        self._build_index()

    def _build_index(self):
        """Build term-frequency and document-frequency statistics."""

        for document in self.documents:

            tokens = tokenize(document["text"])

            term_count = Counter(tokens)

            self.term_counts.append(term_count)

            self.document_lengths.append(len(tokens))

            # Count each term only once per passage.
            self.document_frequency.update(set(tokens))

        total_length = sum(self.document_lengths)

        self.average_document_length = (
            total_length / self.total_documents
        )

        # Precompute BM25 document-length normalisation factors.
        # This avoids recalculating the same value for every query.
        if self.average_document_length > 0:
            self.length_factors = [
                (
                    1 - self.b
                    + self.b * length / self.average_document_length
                )
                for length in self.document_lengths
            ]
        else:
            self.length_factors = [0.0] * self.total_documents

        # Calculate inverse document frequency.
        self.idf = {}

        for term, frequency in self.document_frequency.items():

            numerator = (
                self.total_documents - frequency + 0.5
            )

            denominator = frequency + 0.5

            self.idf[term] = math.log(
                1 + numerator / denominator
            )

    # --------------------------------------------------
    # METADATA FILTERING
    # --------------------------------------------------

    def _matches_filters(self, document, filters):
        """
        Check whether a passage satisfies the requested
        court, decision date and document type restrictions.
        """

        if not filters:
            return True

        required_court = filters.get("court")

        date_limit = filters.get("decision_date_to")

        required_type = filters.get("document_type")

        # Court filter.
        if required_court:

            if document.get("court") != required_court:
                return False

        # Decision date filter.
        if date_limit:

            document_date = document.get("decision_date")

            # Missing dates are excluded when a date
            # restriction has explicitly been requested.
            if not document_date:
                return False

            if document_date > date_limit:
                return False

        # Document type filter.
        if required_type:

            if document.get("document_type") != required_type:
                return False

        return True

    # --------------------------------------------------
    # BM25 SEARCH
    # --------------------------------------------------

    def search(self, query, top_k=5, filters=None):
        """Return the highest-scoring legal passages."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Please provide a non-empty search query."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        query_frequency = Counter(query_tokens)

        scores = []

        # Calculate relevance score for every eligible passage.
        for index, document in enumerate(self.documents):

            # Apply metadata restrictions before ranking.
            if not self._matches_filters(document, filters):
                continue

            document_length = self.document_lengths[index]

            term_count = self.term_counts[index]

            document_score = 0.0

            if self.average_document_length == 0:
                continue

            # Use the precomputed normalisation factor.
            length_factor = self.length_factors[index]

            for term, query_count in query_frequency.items():

                frequency = term_count.get(term, 0)

                if frequency == 0:
                    continue

                inverse_frequency = self.idf.get(term, 0)

                numerator = (
                    frequency * (self.k1 + 1)
                )

                denominator = (
                    frequency + self.k1 * length_factor
                )

                term_score = (
                    inverse_frequency
                    * numerator
                    / denominator
                )

                document_score += query_count * term_score

            if document_score > 0:

                scores.append(
                    (document_score, index)
                )

        # Highest score first.
        scores.sort(
            key=lambda item: item[0],
            reverse=True
        )

        results = []

        for score, index in scores[:top_k]:

            document = self.documents[index]

            results.append({
                "score": round(score, 4),

                "chunk_id": document["chunk_id"],

                "document_id": document["document_id"],

                "case_family_id": document.get(
                    "case_family_id"
                ),

                "split": document.get("split"),

                "title": document.get("title"),

                "court": document.get("court"),

                "decision_date": document.get(
                    "decision_date"
                ),

                "document_type": document.get(
                    "document_type"
                ),

                "char_start": document["char_start"],

                "char_end": document["char_end"],

                # Required for source-version verification
                # during official passage evaluation.
                "source_text_sha256": document[
                    "source_text_sha256"
                ],

                "text": document["text"]
            })

        return results


# --------------------------------------------------
# MANUAL SEARCH TEST
# --------------------------------------------------

def main():

    print("\nVAIDH - BM25 LEGAL SEARCH")
    print("=" * 45)

    documents = load_chunks(CHUNKS_FILE)

    print(
        f"Legal passages indexed: {len(documents)}"
    )

    search_engine = BM25Search(documents)

    print("BM25 index built successfully.")

    print("\nEnter a legal question to search.")

    print("Type 'exit' to close the search engine.")

    while True:

        query = input("\nYour question: ").strip()

        if query.lower() == "exit":

            print("\nVaidh search session closed.")

            break

        if not query:

            print("\nPlease enter a question.")

            continue

        results = search_engine.search(
            query,
            top_k=5
        )

        if not results:

            print("\nNo matching passages found.")

            continue

        print(
            f"\nTop {len(results)} matching passages"
        )

        print("-" * 45)

        for rank, result in enumerate(results, start=1):

            print(f"\nResult #{rank}")

            print(f"BM25 Score: {result['score']}")

            print(f"Title: {result['title']}")

            print(f"Court: {result['court']}")

            print(f"Date: {result['decision_date']}")

            print(
                f"Document ID: {result['document_id']}"
            )

            print(f"Chunk ID: {result['chunk_id']}")

            print(
                f"Source offsets: "
                f"{result['char_start']} - "
                f"{result['char_end']}"
            )

            print("\nPassage:")

            print(result["text"][:700])

            print("\n" + "-" * 45)


if __name__ == "__main__":
    main()
