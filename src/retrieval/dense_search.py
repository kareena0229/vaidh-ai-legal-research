
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bm25_search import load_chunks


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    PROJECT_ROOT / "artifacts" / "corpus_chunks.jsonl"
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

EMBEDDINGS_FILE = (
    ARTIFACT_DIR / "dense_embeddings.npy"
)

METADATA_FILE = (
    ARTIFACT_DIR / "dense_index_metadata.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

WINDOW_SIZE = 120
WINDOW_OVERLAP = 30
BATCH_SIZE = 32


# --------------------------------------------------
# TEXT WINDOW GENERATION
# --------------------------------------------------

def create_windows(chunks):
    """
    Divide each legal chunk into smaller overlapping
    windows so that the embedding model can process
    the complete source passage.
    """

    windows = []
    window_chunk_indices = []

    step = WINDOW_SIZE - WINDOW_OVERLAP

    for chunk_index, chunk in enumerate(chunks):

        text = chunk["text"]

        word_matches = list(
            re.finditer(r"\S+", text)
        )

        if not word_matches:
            continue

        for start in range(0, len(word_matches), step):

            end = min(
                start + WINDOW_SIZE,
                len(word_matches)
            )

            window_text = text[
                word_matches[start].start():
                word_matches[end - 1].end()
            ]

            if not window_text.strip():
                continue

            windows.append(window_text)

            window_chunk_indices.append(chunk_index)

            if end == len(word_matches):
                break

    return windows, window_chunk_indices


# --------------------------------------------------
# DENSE RETRIEVAL ENGINE
# --------------------------------------------------

class DenseSearch:

    def __init__(self, chunks):

        if not chunks:
            raise ValueError(
                "Cannot create dense index without chunks."
            )

        self.chunks = chunks

        print("\nLoading embedding model:")

        print(MODEL_NAME)

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        print(
            "Model maximum sequence length:",
            self.model.max_seq_length
        )

        self.embeddings = None

        self.window_chunk_indices = None

        self._load_or_build_index()

    # --------------------------------------------------
    # INDEX BUILDING
    # --------------------------------------------------

    def _build_index(self):

        print("\nCreating overlapping text windows...")

        windows, window_chunk_indices = create_windows(
            self.chunks
        )

        print(f"Total embedding windows: {len(windows)}")

        print("\nGenerating dense embeddings...")

        embeddings = self.model.encode(
            windows,
            batch_size=BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        ARTIFACT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        np.save(
            EMBEDDINGS_FILE,
            embeddings
        )

        metadata = {
            "model_name": MODEL_NAME,
            "window_size": WINDOW_SIZE,
            "window_overlap": WINDOW_OVERLAP,
            "chunk_ids": [
                chunk["chunk_id"]
                for chunk in self.chunks
            ],
            "window_chunk_indices": window_chunk_indices
        }

        with open(
            METADATA_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=2
            )

        self.embeddings = embeddings

        self.window_chunk_indices = np.asarray(
            window_chunk_indices,
            dtype=np.int32
        )

        print("\nDense index created successfully.")

        print(
            f"Embedding dimensions: "
            f"{embeddings.shape[1]}"
        )

    # --------------------------------------------------
    # LOAD OR BUILD INDEX
    # --------------------------------------------------

    def _load_or_build_index(self):

        if (
            EMBEDDINGS_FILE.exists()
            and METADATA_FILE.exists()
        ):

            with open(
                METADATA_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            current_chunk_ids = [
                chunk["chunk_id"]
                for chunk in self.chunks
            ]

            if (
                metadata.get("model_name") == MODEL_NAME
                and metadata.get("chunk_ids") == current_chunk_ids
                and metadata.get("window_size") == WINDOW_SIZE
                and metadata.get("window_overlap") == WINDOW_OVERLAP
            ):

                print("\nLoading existing dense index...")

                embeddings = np.load(
                    EMBEDDINGS_FILE
                )

                window_indices = np.asarray(
                    metadata["window_chunk_indices"],
                    dtype=np.int32
                )

                if (
                    embeddings.ndim == 2
                    and embeddings.shape[0] == len(window_indices)
                    and len(window_indices) > 0
                    and np.all(window_indices >= 0)
                    and np.all(
                        window_indices < len(self.chunks)
                    )
                ):

                    self.embeddings = embeddings

                    self.window_chunk_indices = window_indices

                    print(
                        f"Loaded {len(embeddings)} embeddings."
                    )

                    return

                print(
                    "Existing index is invalid. Rebuilding..."
                )

        self._build_index()

    # --------------------------------------------------
    # METADATA FILTERING
    # --------------------------------------------------

    def _matches_filters(self, chunk, filters):

        if not filters:
            return True

        required_court = filters.get("court")

        date_limit = filters.get("decision_date_to")

        required_type = filters.get("document_type")

        if required_court:

            if chunk.get("court") != required_court:
                return False

        if date_limit:

            document_date = chunk.get("decision_date")

            if not document_date:
                return False

            if document_date > date_limit:
                return False

        if required_type:

            if chunk.get("document_type") != required_type:
                return False

        return True

    # --------------------------------------------------
    # SEARCH
    # --------------------------------------------------

    def search(self, query, top_k=5, filters=None):

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        # Cosine similarity because both vectors
        # are normalized.
        window_scores = (
            self.embeddings @ query_embedding
        )

        # Aggregate window scores into original chunk scores.
        chunk_scores = {}

        for window_index, chunk_index in enumerate(
            self.window_chunk_indices
        ):

            chunk_index = int(chunk_index)

            chunk = self.chunks[chunk_index]

            if not self._matches_filters(
                chunk,
                filters
            ):
                continue

            score = float(
                window_scores[window_index]
            )

            if (
                chunk_index not in chunk_scores
                or score > chunk_scores[chunk_index]
            ):

                chunk_scores[chunk_index] = score

        ranked_chunks = sorted(
            chunk_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        results = []

        for chunk_index, score in ranked_chunks[:top_k]:

            chunk = self.chunks[chunk_index]

            results.append({
                "score": round(score, 6),
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "case_family_id": chunk.get(
                    "case_family_id"
                ),
                "split": chunk.get("split"),
                "title": chunk.get("title"),
                "court": chunk.get("court"),
                "decision_date": chunk.get(
                    "decision_date"
                ),
                "document_type": chunk.get(
                    "document_type"
                ),
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
                "source_text_sha256": chunk[
                    "source_text_sha256"
                ],
                "text": chunk["text"]
            })

        return results


# --------------------------------------------------
# MANUAL SEARCH TEST
# --------------------------------------------------

def main():

    print("\nVAIDH - DENSE LEGAL RETRIEVAL")

    print("=" * 55)

    chunks = load_chunks(CHUNKS_FILE)

    print(f"Legal chunks loaded: {len(chunks)}")

    engine = DenseSearch(chunks)

    print("\nDense retrieval is ready.")

    print("Type 'exit' to close.")

    while True:

        query = input("\nYour question: ").strip()

        if query.lower() == "exit":

            print("\nDense search session closed.")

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

            print(f"Cosine Similarity: {result['score']}")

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
