
"""
Vaidh - Legal Corpus Chunker

Loads the supplied legal judgments and creates overlapping
passages while preserving their original character positions.

The original dataset is never modified.
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PACK_ROOT = PROJECT_ROOT / "Applied_AI_Student_Pack"
DATA_ROOT = PACK_ROOT / "data"

DOCUMENTS_FILE = (
    DATA_ROOT / "clean_corpus" / "documents.jsonl"
)

SPLITS_FILE = (
    DATA_ROOT / "clean_corpus" / "splits.jsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts"
OUTPUT_FILE = OUTPUT_DIR / "corpus_chunks.jsonl"

CHUNK_SIZE = 350
OVERLAP_SIZE = 60

ALLOWED_SPLITS = {
    "train",
    "dev",
    "public_eval",
    "shared_public_reference",
}


# --------------------------------------------------
# 2. Read JSONL records
# --------------------------------------------------

def read_jsonl(file_path):
    """Read JSON objects one line at a time."""

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from error


# --------------------------------------------------
# 3. Load document split information
# --------------------------------------------------

def load_document_splits():
    """
    Build a mapping between document IDs and their
    original case families and dataset splits.
    """

    split_lookup = {}

    for record in read_jsonl(SPLITS_FILE):
        document_id = record["document_id"]

        if document_id in split_lookup:
            raise ValueError(
                f"Duplicate split mapping: {document_id}"
            )

        split = record["split"]

        if split not in ALLOWED_SPLITS:
            raise ValueError(
                f"Unexpected split: {split}"
            )

        split_lookup[document_id] = {
            "case_family_id": record["case_family_id"],
            "split": split,
        }

    return split_lookup


# --------------------------------------------------
# 4. Generate overlapping chunks
# --------------------------------------------------

def generate_chunks(document):
    """
    Split document text into overlapping word windows.

    Character offsets refer to the original text.
    Python string positions are Unicode code points.
    """

    text = document["text"]

    # Find every non-whitespace token and its exact position.
    words = list(re.finditer(r"\S+", text))

    if not words:
        return

    start_index = 0
    chunk_number = 1

    while start_index < len(words):

        end_index = min(
            start_index + CHUNK_SIZE,
            len(words)
        )

        char_start = words[start_index].start()
        char_end = words[end_index - 1].end()

        chunk_text = text[char_start:char_end]

        # Ensure the chunk is an exact source slice.
        if text[char_start:char_end] != chunk_text:
            raise ValueError("Source offset verification failed.")

        chunk_hash = hashlib.sha256(
            chunk_text.encode("utf-8")
        ).hexdigest()

        yield {
            "chunk_id": (
                f"{document['document_id']}"
                f"::chunk-{chunk_number:04d}"
            ),
            "document_id": document["document_id"],
            "case_family_id": document["case_family_id"],
            "split": document["split"],
            "document_type": document.get("document_type"),
            "title": document.get("title"),
            "court": document.get("court"),
            "decision_date": document.get("decision_date"),
            "language": document.get("language"),
            "text": chunk_text,
            "char_start": char_start,
            "char_end": char_end,
            "word_count": len(chunk_text.split()),
            "text_sha256": chunk_hash,
            "source_text_sha256": document["source_text_sha256"],
        }

        # Move forward while retaining overlap.
        if end_index == len(words):
            break

        start_index = end_index - OVERLAP_SIZE
        chunk_number += 1


# --------------------------------------------------
# 5. Build the complete corpus
# --------------------------------------------------

def build_corpus():

    print("\nVAIDH - BUILDING LEGAL CORPUS")

    split_lookup = load_document_splits()

    document_count = 0
    chunk_count = 0
    split_counts = Counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as output:

        for document in read_jsonl(DOCUMENTS_FILE):

            document_id = document["document_id"]

            if document_id not in split_lookup:
                raise ValueError(
                    f"No split mapping for {document_id}"
                )

            split_info = split_lookup[document_id]

            if (
                document["case_family_id"]
                != split_info["case_family_id"]
            ):
                raise ValueError(
                    f"Case family mismatch: {document_id}"
                )

            # Verify original source text hash.
            actual_hash = hashlib.sha256(
                document["text"].encode("utf-8")
            ).hexdigest()

            if actual_hash != document["text_sha256"]:
                raise ValueError(
                    f"Source hash mismatch: {document_id}"
                )

            # Use the supplied split rather than guessing it.
            document_for_chunking = {
                **document,
                "split": split_info["split"],
                "source_text_sha256": document["text_sha256"],
            }

            document_chunks = list(
                generate_chunks(document_for_chunking)
            )

            for chunk in document_chunks:

                output.write(
                    json.dumps(
                        chunk,
                        ensure_ascii=False
                    ) + "\n"
                )

                chunk_count += 1
                split_counts[chunk["split"]] += 1

            document_count += 1

    if document_count != 244:
        raise ValueError(
            f"Expected 244 documents, found {document_count}"
        )

    if len(split_lookup) != document_count:
        raise ValueError(
            "Document and split mapping counts do not match."
        )

    print("\nCORPUS BUILD SUMMARY")
    print("-" * 40)

    print("Documents processed:", document_count)
    print("Chunks generated:", chunk_count)

    print("\nChunks by split:")

    for split_name, count in sorted(split_counts.items()):
        print(f"{split_name}: {count}")

    print("\nOutput:", OUTPUT_FILE)
    print("\nCorpus chunking completed successfully.")


# --------------------------------------------------
# 6. Program entry point
# --------------------------------------------------

if __name__ == "__main__":
    build_corpus()
