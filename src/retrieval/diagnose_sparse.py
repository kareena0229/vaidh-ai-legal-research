
import json
from pathlib import Path

from bm25_search import BM25Search, load_chunks


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "Applied_AI_Student_Pack" / "data"

QUERY_FILE = DATA / "evaluation" / "retrieval_queries.jsonl"

REFERENCE_FILE = (
    DATA / "evaluation" / "retrieval_reference_passages.jsonl"
)

CHUNK_FILE = ROOT / "artifacts" / "corpus_chunks.jsonl"

TOP_K = 20

PETITION_QUESTION = (
    "Can a contractor claim unpaid money if they dispute "
    "the no-dues certificate they signed?"
)


def read_jsonl(path):

    with open(path, "r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def calculate_overlap(chunk, reference):

    overlap = max(
        0,
        min(chunk["char_end"], reference["offset_end"])
        - max(chunk["char_start"], reference["offset_start"])
    )

    reference_length = (
        reference["offset_end"] - reference["offset_start"]
    )

    if reference_length <= 0:
        return 0.0

    return overlap / reference_length


def main():

    print("\nVAIDH - SPARSE RETRIEVAL DIAGNOSTICS")
    print("=" * 65)

    chunks = load_chunks(CHUNK_FILE)

    queries = read_jsonl(QUERY_FILE)

    references = read_jsonl(REFERENCE_FILE)

    reference_map = {
        item["query_id"]: item
        for item in references
    }

    engine = BM25Search(chunks)

    for query_record in queries:

        query_id = query_record["query_id"]

        if query_id not in ("Q02", "Q10"):
            continue

        print("\n" + "=" * 65)
        print(f"ANALYSING {query_id}")
        print("=" * 65)

        if query_id == "Q10":
            question = PETITION_QUESTION
        else:
            question = query_record["question"]

        filters = {
            "court": query_record.get("court"),
            "decision_date_to": query_record.get(
                "decision_date_to"
            ),
            "document_type": query_record.get(
                "document_type"
            )
        }

        results = engine.search(
            question,
            top_k=TOP_K,
            filters=filters
        )

        reference_records = (
            reference_map[query_id]["relevant_passages"]
        )

        print("\nQUESTION:")
        print(question)

        print("\nTOP 20 RETRIEVED PASSAGES")

        for rank, result in enumerate(results, start=1):

            print(
                f"\nRank {rank} | "
                f"Score: {result['score']}"
            )

            print(f"Title: {result.get('title')}")

            print(f"Document: {result['document_id']}")

            print(f"Chunk: {result['chunk_id']}")

        print("\nREFERENCE OVERLAP ANALYSIS")

        for ref_index, reference in enumerate(
            reference_records,
            start=1
        ):

            print(f"\nReference {ref_index}")

            print(
                f"Document ID: {reference['document_id']}"
            )

            print(
                f"Reference offsets: "
                f"{reference['offset_start']} - "
                f"{reference['offset_end']}"
            )

            candidates = []

            for rank, result in enumerate(
                results,
                start=1
            ):

                if (
                    result["document_id"]
                    != reference["document_id"]
                ):
                    continue

                if (
                    result["source_text_sha256"]
                    != reference["text_sha256"]
                ):
                    continue

                overlap = calculate_overlap(
                    result,
                    reference
                )

                candidates.append(
                    (rank, result, overlap)
                )

            if not candidates:

                print(
                    "No matching source document/version "
                    "in the top 20."
                )

                continue

            candidates.sort(
                key=lambda item: item[2],
                reverse=True
            )

            for rank, result, overlap in candidates:

                print(
                    f"Rank {rank} | "
                    f"Chunk: {result['chunk_id']} | "
                    f"Overlap: {overlap:.2%} | "
                    f"Offsets: {result['char_start']}-"
                    f"{result['char_end']}"
                )

                if overlap >= 0.50:
                    print("MATCH: Meets 50% threshold.")
                else:
                    print("NO MATCH: Below 50% threshold.")

        # Also inspect all corpus chunks belonging to
        # each reference document, independently of rank.
        print("\nBEST OVERLAPPING CORPUS CHUNKS")

        for ref_index, reference in enumerate(
            reference_records,
            start=1
        ):

            candidates = []

            for chunk in chunks:

                if (
                    chunk["document_id"]
                    != reference["document_id"]
                ):
                    continue

                if (
                    chunk["source_text_sha256"]
                    != reference["text_sha256"]
                ):
                    continue

                overlap = calculate_overlap(
                    chunk,
                    reference
                )

                candidates.append(
                    (overlap, chunk)
                )

            candidates.sort(
                key=lambda item: item[0],
                reverse=True
            )

            print(f"\nReference {ref_index}:")

            for overlap, chunk in candidates[:3]:

                print(
                    f"Chunk: {chunk['chunk_id']} | "
                    f"Overlap: {overlap:.2%} | "
                    f"Offsets: {chunk['char_start']}-"
                    f"{chunk['char_end']}"
                )


if __name__ == "__main__":
    main()
