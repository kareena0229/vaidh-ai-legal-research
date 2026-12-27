
import json
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DOCUMENTS_FILE = (
    PROJECT_ROOT
    / "Applied_AI_Student_Pack"
    / "data"
    / "clean_corpus"
    / "documents.jsonl"
)

CHUNKS_FILE = PROJECT_ROOT / "artifacts" / "corpus_chunks.jsonl"


def load_jsonl(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    print("\nVAIDH - CHUNK SOURCE INTEGRITY CHECK")
    print("-" * 45)

    documents = load_jsonl(DOCUMENTS_FILE)
    chunks = load_jsonl(CHUNKS_FILE)

    documents_by_id = {
        document["document_id"]: document
        for document in documents
    }

    errors = []
    checked = 0
    seen_chunk_ids = set()

    for chunk in chunks:
        checked += 1

        chunk_id = chunk.get("chunk_id")
        document_id = chunk.get("document_id")

        if chunk_id in seen_chunk_ids:
            errors.append(f"Duplicate chunk ID: {chunk_id}")
        seen_chunk_ids.add(chunk_id)

        document = documents_by_id.get(document_id)

        if document is None:
            errors.append(
                f"{chunk_id}: source document not found"
            )
            continue

        source_text = document["text"]
        chunk_text = chunk["text"]

        start = chunk["char_start"]
        end = chunk["char_end"]

        if not (0 <= start <= end <= len(source_text)):
            errors.append(
                f"{chunk_id}: invalid character offsets"
            )
            continue

        original_slice = source_text[start:end]

        if original_slice != chunk_text:
            errors.append(
                f"{chunk_id}: chunk text differs from source slice"
            )

        if chunk["word_count"] != len(chunk_text.split()):
            errors.append(
                f"{chunk_id}: incorrect word count"
            )

        if chunk["text_sha256"] != sha256_text(chunk_text):
            errors.append(
                f"{chunk_id}: chunk hash mismatch"
            )

        source_hash = sha256_text(source_text)

        if chunk["source_text_sha256"] != source_hash:
            errors.append(
                f"{chunk_id}: original document hash mismatch"
            )

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks checked: {checked}")
    print(f"Unique chunk IDs: {len(seen_chunk_ids)}")
    print(f"Integrity errors: {len(errors)}")

    if errors:
        print("\nISSUES FOUND:")
        for error in errors[:15]:
            print("-", error)

        print("\nPlease fix these before retrieval.")
    else:
        print("\n[PASS] Every chunk matches its exact source slice.")
        print("[PASS] Character offsets are valid.")
        print("[PASS] Word counts are correct.")
        print("[PASS] SHA-256 hashes are correct.")
        print("\nChunk source integrity verified!")


if __name__ == "__main__":
    main()
