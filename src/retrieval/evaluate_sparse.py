
import json
from pathlib import Path

from bm25_search import BM25Search, load_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Applied_AI_Student_Pack" / "data"

QUERIES_FILE = DATA_ROOT / "evaluation" / "retrieval_queries.jsonl"
REFERENCES_FILE = DATA_ROOT / "evaluation" / "retrieval_reference_passages.jsonl"
DOCUMENTS_FILE = DATA_ROOT / "clean_corpus" / "documents.jsonl"
CHUNKS_FILE = PROJECT_ROOT / "artifacts" / "corpus_chunks.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "artifacts"

TOP_K = 5
MIN_REFERENCE_OVERLAP = 0.50

# Must exactly match evaluate_rerankers.py
PETITION_DERIVED_QUESTION = (
    "Can a supplier pursue an unpaid invoice claim or arbitration "
    "when it alleges that a no-dues certificate was required before "
    "payment and was not voluntarily signed?"
)


def read_jsonl(file_path):
    records = []

    if not file_path.exists():
        raise FileNotFoundError(f"Required file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {file_path}, line "
                    f"{line_number}: {error}"
                )

    return records


def reference_matches(result, reference):
    if result["document_id"] != reference["document_id"]:
        return False

    if result["source_text_sha256"] != reference["text_sha256"]:
        return False

    overlap = max(
        0,
        min(result["char_end"], reference["offset_end"])
        - max(result["char_start"], reference["offset_start"])
    )

    reference_length = (
        reference["offset_end"] - reference["offset_start"]
    )

    if reference_length <= 0:
        return False

    return overlap / reference_length >= MIN_REFERENCE_OVERLAP


def evaluate_query(engine, query_record, reference_record):
    query_id = query_record["query_id"]

    question = (
        PETITION_DERIVED_QUESTION
        if query_id == "Q10"
        else query_record["question"]
    )

    # Q09 must not be excluded by court/date/document filters.
    if query_id == "Q09":
        filters = None
    else:
        filters = {
            "court": query_record.get("court"),
            "decision_date_to": query_record.get("decision_date_to"),
            "document_type": query_record.get("document_type"),
        }

    results = engine.search(
        question,
        top_k=TOP_K,
        filters=filters,
    )

    references = reference_record["relevant_passages"]
    matched_indexes = set()
    first_relevant_rank = None

    for rank, result in enumerate(results, start=1):
        for ref_index, reference in enumerate(references):
            if ref_index in matched_indexes:
                continue

            if reference_matches(result, reference):
                matched_indexes.add(ref_index)

                if first_relevant_rank is None:
                    first_relevant_rank = rank

    recall = (
        len(matched_indexes) / len(references)
        if references else 0.0
    )

    mrr = (
        1 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return {
        "query_id": query_id,
        "question": question,
        "filters": filters,
        "retrieved_passages": len(results),
        "known_references": len(references),
        "matched_references": len(matched_indexes),
        "recall_at_5": round(recall, 4),
        "mrr_at_5": round(mrr, 4),
        "first_relevant_rank": first_relevant_rank,
        "results": [
            {
                "rank": rank,
                "document_id": result["document_id"],
                "chunk_id": result["chunk_id"],
                "title": result["title"],
                "score": result["score"],
            }
            for rank, result in enumerate(results, start=1)
        ],
    }


def main():
    print("\nVAIDH - CONSISTENT SPARSE BASELINE EVALUATION")
    print("=" * 55)

    documents = read_jsonl(DOCUMENTS_FILE)
    chunks = load_chunks(CHUNKS_FILE)
    queries = read_jsonl(QUERIES_FILE)
    references = read_jsonl(REFERENCES_FILE)

    reference_by_id = {
        record["query_id"]: record
        for record in references
    }

    if len(queries) != 10 or len(references) != 10:
        raise ValueError("Expected exactly 10 queries and 10 references.")

    if set(record["query_id"] for record in queries) != set(reference_by_id):
        raise ValueError("Query/reference IDs do not match.")

    print(f"Source documents: {len(documents)}")
    print(f"Indexed passages: {len(chunks)}")
    print(f"Evaluation questions: {len(queries)}")

    engine = BM25Search(chunks)
    print("\nBM25 index ready.\n")

    evaluation_results = []

    for query_record in queries:
        query_id = query_record["query_id"]

        result = evaluate_query(
            engine,
            query_record,
            reference_by_id[query_id],
        )

        evaluation_results.append(result)

        print(
            f"{query_id} | "
            f"Recall@5: {result['recall_at_5']:.4f} | "
            f"MRR@5: {result['mrr_at_5']:.4f} | "
            f"Matches: {result['matched_references']}/"
            f"{result['known_references']}"
        )

    average_recall = sum(
        result["recall_at_5"] for result in evaluation_results
    ) / len(evaluation_results)

    average_mrr = sum(
        result["mrr_at_5"] for result in evaluation_results
    ) / len(evaluation_results)

    summary = {
        "method": "BM25 Sparse Retrieval",
        "experiment": "consistent_baseline_v2",
        "evaluation_cases": len(evaluation_results),
        "top_k": TOP_K,
        "q09_filters": None,
        "q10_question": PETITION_DERIVED_QUESTION,
        "matching_rule": (
            "Same document_id and source_text_sha256; "
            "at least 50% reference-span overlap; "
            "each reference counted once."
        ),
        "average_recall_at_5": round(average_recall, 4),
        "average_mrr_at_5": round(average_mrr, 4),
        "per_query_results": evaluation_results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "sparse_evaluation_consistent.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print("\n" + "=" * 55)
    print("CONSISTENT SPARSE BASELINE SUMMARY")
    print("=" * 55)
    print(f"Average Recall@5: {average_recall:.4f}")
    print(f"Average MRR@5: {average_mrr:.4f}")
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
