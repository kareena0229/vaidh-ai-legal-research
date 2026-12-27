
"""
Vaidh - Dataset Inspector

Purpose:
    Check the supplied legal corpus and meeting datasets
    before we begin document processing and model training.

Uses only Python's standard library.
"""

import json
from collections import Counter
from pathlib import Path


# Project locations
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACK_ROOT = PROJECT_ROOT / "Applied_AI_Student_Pack"
DATA_ROOT = PACK_ROOT / "data"

CORPUS_FILE = DATA_ROOT / "clean_corpus" / "documents.jsonl"

MEETING_FILES = {
    "train": DATA_ROOT / "meetings" / "train.jsonl",
    "dev": DATA_ROOT / "meetings" / "dev.jsonl",
    "public_eval": DATA_ROOT / "meetings" / "public_eval.jsonl",
}


def read_jsonl(file_path):
    """Read a JSONL file one record at a time."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number} "
                    f"in {file_path.name}: {error}"
                ) from error


def inspect_legal_corpus():
    """Check document records and calculate corpus statistics."""

    print("\n" + "=" * 55)
    print("LEGAL CORPUS INSPECTION")
    print("=" * 55)

    total_documents = 0
    total_words = 0

    document_types = Counter()
    languages = Counter()
    missing_fields = Counter()

    required_fields = [
        "document_id",
        "case_family_id",
        "document_type",
        "title",
        "text",
        "text_sha256",
    ]

    for document in read_jsonl(CORPUS_FILE):
        total_documents += 1

        text = document.get("text") or ""
        total_words += len(text.split())

        document_types[document.get("document_type", "unknown")] += 1
        languages[document.get("language", "unknown")] += 1

        for field in required_fields:
            if not document.get(field):
                missing_fields[field] += 1

        if total_documents == 1:
            print("\nFirst document:")
            print("ID:", document.get("document_id"))
            print("Title:", document.get("title"))
            print("Court:", document.get("court"))
            print("Date:", document.get("decision_date"))
            print("Words:", document.get("word_count"))

    print("\nCorpus summary")
    print("-" * 40)
    print("Total documents:", total_documents)
    print("Total whitespace-separated words:", total_words)

    print("\nDocument types:")
    for name, count in document_types.most_common():
        print(f"  {name}: {count}")

    print("\nLanguages:")
    for name, count in languages.most_common():
        print(f"  {name}: {count}")

    print("\nMissing required fields:")
    if missing_fields:
        for field, count in missing_fields.items():
            print(f"  {field}: {count}")
    else:
        print("  None")

    return total_documents, total_words


def inspect_meetings():
    """Check meeting records and source transcript offsets."""

    print("\n" + "=" * 55)
    print("MEETING DATASET INSPECTION")
    print("=" * 55)

    total_meetings = 0
    total_spans = 0
    total_offset_errors = 0

    for split_name, file_path in MEETING_FILES.items():
        meeting_count = 0
        span_count = 0
        offset_errors = 0

        for meeting in read_jsonl(file_path):
            meeting_count += 1
            spans = meeting.get("spans", [])
            span_count += len(spans)

            transcript_path = PACK_ROOT / meeting["source_file"]

            if not transcript_path.exists():
                print("Missing transcript:", transcript_path)
                offset_errors += 1
                continue

            transcript = transcript_path.read_text(encoding="utf-8")

            for span in spans:
                start = span["offset_start"]
                end = span["offset_end"]
                actual_text = transcript[start:end]

                if actual_text != span["text"]:
                    offset_errors += 1

        total_meetings += meeting_count
        total_spans += span_count
        total_offset_errors += offset_errors

        print(f"\n{split_name.upper()}")
        print("-" * 35)
        print("Meetings:", meeting_count)
        print("Annotated spans:", span_count)
        print("Transcript/offset errors:", offset_errors)

    print("\nOverall meeting summary")
    print("-" * 40)
    print("Total meetings:", total_meetings)
    print("Total annotated spans:", total_spans)
    print("Total transcript/offset errors:", total_offset_errors)

    return total_meetings, total_spans, total_offset_errors


def main():
    print("\nVAIDH - DATASET VALIDATION REPORT")

    document_count, word_count = inspect_legal_corpus()

    meeting_count, span_count, offset_errors = inspect_meetings()

    print("\n" + "=" * 55)
    print("FINAL VALIDATION")
    print("=" * 55)

    checks = {
        "Legal document count": document_count == 244,
        "Legal word count": word_count == 1_000_000,
        "Meeting count": meeting_count == 100,
        "Meeting annotation count": span_count == 4546,
        "Meeting source offsets": offset_errors == 0,
    }

    for check_name, passed in checks.items():
        status = "PASS" if passed else "CHECK"
        print(f"[{status}] {check_name}")

    if all(checks.values()):
        print("\nDataset validation completed successfully.")
    else:
        print("\nSome checks need attention. Review the report above.")


if __name__ == "__main__":
    main()
