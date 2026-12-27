import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from graph_search import GraphSearch, read_jsonl


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Applied_AI_Student_Pack" / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CHUNKS_FILE = ARTIFACTS_DIR / "corpus_chunks.jsonl"
QUERIES_FILE = DATA_ROOT / "evaluation" / "retrieval_queries.jsonl"
REFERENCES_FILE = (
    DATA_ROOT / "evaluation" / "retrieval_reference_passages.jsonl"
)

SELECTED_QUERY_IDS = {"Q01", "Q03", "Q09"}
TOP_K = 5
OVERLAP_THRESHOLD = 0.50


def passage_matches(result, reference):
    """Check source version and minimum reference-span overlap."""

    if result["document_id"] != reference["document_id"]:
        return False

    if (
        result["source_text_sha256"]
        != reference["text_sha256"]
    ):
        return False

    overlap_start = max(
        result["char_start"], reference["offset_start"]
    )
    overlap_end = min(
        result["char_end"], reference["offset_end"]
    )

    overlap = max(0, overlap_end - overlap_start)
    reference_length = (
        reference["offset_end"] - reference["offset_start"]
    )

    if reference_length <= 0:
        return False

    return overlap / reference_length >= OVERLAP_THRESHOLD


def evaluate_question(graph, query, reference_record):
    filters = {
        key: query.get(key)
        for key in ("court", "decision_date_to", "document_type")
        if query.get(key) is not None
    }

    question_text = query["question"]

    results = graph.search(
        question_text,
        top_k=TOP_K,
        filters=filters
    )

    references = reference_record["relevant_passages"]
    matched_reference_indexes = set()
    first_relevant_rank = None

    for rank, result in enumerate(results, start=1):
        for ref_index, reference in enumerate(references):
            if ref_index in matched_reference_indexes:
                continue

            if passage_matches(result, reference):
                matched_reference_indexes.add(ref_index)

                if first_relevant_rank is None:
                    first_relevant_rank = rank

    recall = (
        len(matched_reference_indexes) / len(references)
        if references else 0.0
    )

    mrr = (
        1.0 / first_relevant_rank
        if first_relevant_rank else 0.0
    )

    return {
        "query_id": query["query_id"],
        "question": question_text,
        "filters": filters,
        "retrieved": len(results),
        "reference_count": len(references),
        "matched_references": len(matched_reference_indexes),
        "Recall@5": round(recall, 4),
        "MRR@5": round(mrr, 4),
        "first_relevant_rank": first_relevant_rank,
        "results": [
            {
                "rank": rank,
                "document_id": result["document_id"],
                "title": result["title"],
                "score": result["score"],
                "graph_seed_document": result["graph_seed_document"],
                "graph_provisions": result["graph_provisions"],
                "graph_family_id": result["graph_family_id"],
                "chunk_id": result["chunk_id"]
            }
            for rank, result in enumerate(results, start=1)
        ]
    }


def main():
    chunks = read_jsonl(CHUNKS_FILE)
    queries = read_jsonl(QUERIES_FILE)
    reference_records = read_jsonl(REFERENCES_FILE)

    query_by_id = {
        item["query_id"]: item for item in queries
    }
    references_by_id = {
        item["query_id"]: item for item in reference_records
    }

    graph = GraphSearch(chunks, read_jsonl(
        DATA_ROOT / "clean_corpus" / "documents.jsonl"
    ))

    reports = []

    print("\n========== GRAPH RETRIEVAL EVALUATION ==========")
    print("Selected questions:", ", ".join(sorted(SELECTED_QUERY_IDS)))
    print("Top K:", TOP_K)
    print("Reference overlap threshold:", OVERLAP_THRESHOLD)

    for query_id in sorted(SELECTED_QUERY_IDS):
        report = evaluate_question(
            graph,
            query_by_id[query_id],
            references_by_id[query_id]
        )
        reports.append(report)

        print(f"\n{query_id}")
        print("Filters:", report["filters"])
        print("Recall@5:", report["Recall@5"])
        print("MRR@5:", report["MRR@5"])
        print(
            "Matched references:",
            f'{report["matched_references"]}/{report["reference_count"]}'
        )

        for result in report["results"]:
            print(
                f'  Rank {result["rank"]}: '
                f'{result["title"]} | '
                f'{result["document_id"]} | '
                f'provisions={result["graph_provisions"]}'
            )

    average_recall = sum(
        item["Recall@5"] for item in reports
    ) / len(reports)

    average_mrr = sum(
        item["MRR@5"] for item in reports
    ) / len(reports)

    output = {
        "method": "Graph-expanded BM25",
        "graph_relationships": [
            "document_to_statutory_provision",
            "document_to_case_family"
        ],
        "seed_k": graph.seed_k,
        "top_k": TOP_K,
        "overlap_threshold": OVERLAP_THRESHOLD,
        "average_Recall@5": round(average_recall, 4),
        "average_MRR@5": round(average_mrr, 4),
        "questions": reports
    }

    output_path = ARTIFACTS_DIR / "graph_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print("\n========== GRAPH SUMMARY ==========")
    print("Average Recall@5:", round(average_recall, 4))
    print("Average MRR@5:", round(average_mrr, 4))
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
