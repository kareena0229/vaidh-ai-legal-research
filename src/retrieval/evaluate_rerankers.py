
import gc
import json
import sys
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RETRIEVAL_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(RETRIEVAL_DIR))

from bm25_search import load_chunks
from hybrid_search import HybridSearch


DATA_ROOT = PROJECT_ROOT / "Applied_AI_Student_Pack" / "data"

QUERIES_FILE = DATA_ROOT / "evaluation" / "retrieval_queries.jsonl"
REFERENCES_FILE = (
    DATA_ROOT / "evaluation" / "retrieval_reference_passages.jsonl"
)
CHUNKS_FILE = PROJECT_ROOT / "artifacts" / "corpus_chunks.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "artifacts"

TOP_CANDIDATES = 20
TOP_K = 5
CANDIDATE_K = 100
MIN_REFERENCE_OVERLAP = 0.50
MAX_LENGTH = 512

MODELS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge": "BAAI/bge-reranker-base",
}

# Fixed question derived from the supplied synthetic petition.
PETITION_DERIVED_QUESTION = (
    "Can a supplier pursue an unpaid invoice claim or arbitration "
    "when it alleges that a no-dues certificate was required before "
    "payment and was not voluntarily signed?"
)


# --------------------------------------------------
# FILE HELPERS
# --------------------------------------------------

def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {error}"
                ) from error

    return records


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------
# QUERY AND FILTER HANDLING
# --------------------------------------------------

def get_question(query_record):
    if query_record["query_id"] == "Q10":
        return PETITION_DERIVED_QUESTION

    return query_record["question"]


def get_filters(query_record):
    # Q09 must not be restricted by court/date metadata.
    if query_record["query_id"] == "Q09":
        return None

    filters = {
        "court": query_record.get("court"),
        "decision_date_to": query_record.get("decision_date_to"),
        "document_type": query_record.get("document_type"),
    }

    return {key: value for key, value in filters.items() if value}


# --------------------------------------------------
# PASSAGE-LEVEL REFERENCE MATCHING
# --------------------------------------------------

def reference_matches(result, reference):
    if result["document_id"] != reference["document_id"]:
        return False

    if result["source_text_sha256"] != reference["text_sha256"]:
        return False

    result_start = result["char_start"]
    result_end = result["char_end"]

    reference_start = reference["offset_start"]
    reference_end = reference["offset_end"]

    overlap = max(
        0,
        min(result_end, reference_end)
        - max(result_start, reference_start),
    )

    reference_length = reference_end - reference_start

    if reference_length <= 0:
        return False

    return overlap / reference_length >= MIN_REFERENCE_OVERLAP


def evaluate_passages(results, references):
    matched_indexes = set()
    first_relevant_rank = None

    for rank, result in enumerate(results[:TOP_K], start=1):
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
        if first_relevant_rank is not None else 0.0
    )

    return {
        "matched_references": len(matched_indexes),
        "known_references": len(references),
        "recall_at_5": round(recall, 4),
        "mrr_at_5": round(mrr, 4),
        "first_relevant_rank": first_relevant_rank,
    }


# --------------------------------------------------
# DOCUMENT-LEVEL EVALUATION
# --------------------------------------------------

def deduplicate_documents(results):
    seen = set()
    unique_results = []

    for result in results:
        document_id = result["document_id"]

        if document_id in seen:
            continue

        seen.add(document_id)
        unique_results.append(result)

    return unique_results


def evaluate_documents(results, references):
    # Each reference document is counted only once.
    relevant_document_ids = {
        reference["document_id"] for reference in references
    }

    unique_results = deduplicate_documents(results)
    top_documents = unique_results[:TOP_K]

    retrieved_ids = {
        result["document_id"] for result in top_documents
    }

    matched_ids = retrieved_ids.intersection(relevant_document_ids)

    first_relevant_rank = None

    for rank, result in enumerate(top_documents, start=1):
        if result["document_id"] in relevant_document_ids:
            first_relevant_rank = rank
            break

    recall = (
        len(matched_ids) / len(relevant_document_ids)
        if relevant_document_ids else 0.0
    )

    mrr = (
        1 / first_relevant_rank
        if first_relevant_rank is not None else 0.0
    )

    return {
        "matched_relevant_documents": len(matched_ids),
        "known_relevant_documents": len(relevant_document_ids),
        "recall_at_5": round(recall, 4),
        "mrr_at_5": round(mrr, 4),
        "first_relevant_rank": first_relevant_rank,
        "unique_documents_available": len(unique_results),
    }


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def summarize_method(method_name, query_results):
    passage_recall = sum(
        item["passage_metrics"]["recall_at_5"]
        for item in query_results
    ) / len(query_results)

    passage_mrr = sum(
        item["passage_metrics"]["mrr_at_5"]
        for item in query_results
    ) / len(query_results)

    document_recall = sum(
        item["document_metrics"]["recall_at_5"]
        for item in query_results
    ) / len(query_results)

    document_mrr = sum(
        item["document_metrics"]["mrr_at_5"]
        for item in query_results
    ) / len(query_results)

    return {
        "method": method_name,
        "evaluation_queries": len(query_results),
        "passage_average_recall_at_5": round(passage_recall, 4),
        "passage_average_mrr_at_5": round(passage_mrr, 4),
        "document_average_recall_at_5": round(document_recall, 4),
        "document_average_mrr_at_5": round(document_mrr, 4),
        "per_query_results": query_results,
    }


# --------------------------------------------------
# RERANKER SCORING
# --------------------------------------------------

def rerank_candidates(model_name, model_id, candidate_pools):
    print("\n" + "=" * 65)
    print("Loading reranker:", model_id)
    print("=" * 65)

    model = CrossEncoder(
        model_id,
        device="cpu",
        max_length=MAX_LENGTH,
    )

    all_rankings = {}

    for query_id, pool_data in candidate_pools.items():
        question = pool_data["question"]
        candidates = pool_data["candidates"]

        pairs = [
            (question, candidate["text"])
            for candidate in candidates
        ]

        scores = model.predict(
            pairs,
            batch_size=4,
            show_progress_bar=False,
        )

        ranked = []

        for candidate, score in zip(candidates, scores):
            item = dict(candidate)
            item["reranker_score"] = float(score)
            ranked.append(item)

        ranked.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )

        all_rankings[query_id] = ranked

        print(
            f"{query_id}: scored {len(ranked)} candidates "
            f"with {model_name}"
        )

    del model
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return all_rankings


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():
    print("\nVAIDH - FROZEN RERANKER EVALUATION")
    print("=" * 65)

    queries = read_jsonl(QUERIES_FILE)
    reference_records = read_jsonl(REFERENCES_FILE)
    chunks = load_chunks(CHUNKS_FILE)

    if len(queries) != 10:
        raise ValueError(f"Expected 10 queries, found {len(queries)}")

    reference_by_id = {
        record["query_id"]: record
        for record in reference_records
    }

    if len(reference_by_id) != 10:
        raise ValueError("Expected references for all 10 queries.")

    if set(record["query_id"] for record in queries) != set(reference_by_id):
        raise ValueError("Query and reference IDs do not match.")

    print("Queries:", len(queries))
    print("References:", len(reference_records))
    print("Chunks:", len(chunks))
    print("Device: CPU")

    # Initialize Hybrid once.
    hybrid_engine = HybridSearch(chunks)

    # Generate candidate pools once.
    candidate_pools = {}
    candidate_records = []

    print("\nGenerating common Hybrid candidate pools...")

    for query_record in queries:
        query_id = query_record["query_id"]
        question = get_question(query_record)
        filters = get_filters(query_record)

        candidates = hybrid_engine.search(
            question,
            top_k=TOP_CANDIDATES,
            filters=filters,
            candidate_k=CANDIDATE_K,
        )

        if not candidates:
            raise ValueError(f"No Hybrid candidates for {query_id}")

        candidate_pools[query_id] = {
            "question": question,
            "filters": filters,
            "candidates": candidates,
        }

        for rank, candidate in enumerate(candidates, start=1):
            candidate_records.append({
                "query_id": query_id,
                "question": question,
                "candidate_rank": rank,
                "chunk_id": candidate["chunk_id"],
                "document_id": candidate["document_id"],
                "source_text_sha256": candidate["source_text_sha256"],
                "char_start": candidate["char_start"],
                "char_end": candidate["char_end"],
                "text": candidate["text"],
                "hybrid_rrf_score": candidate["rrf_score"],
                "filters": filters,
            })

        print(f"{query_id}: {len(candidates)} candidates")

    write_jsonl(
        OUTPUT_DIR / "reranker_candidate_pools.jsonl",
        candidate_records,
    )

    # Hybrid baseline uses the exact candidate pool in original order.
    hybrid_rankings = {
        query_id: data["candidates"]
        for query_id, data in candidate_pools.items()
    }

    # Score the same candidates with each model.
    minilm_rankings = rerank_candidates(
        "minilm",
        MODELS["minilm"],
        candidate_pools,
    )

    bge_rankings = rerank_candidates(
        "bge",
        MODELS["bge"],
        candidate_pools,
    )

    method_rankings = {
        "hybrid": hybrid_rankings,
        "minilm": minilm_rankings,
        "bge": bge_rankings,
    }

    summaries = {}
    detailed_rankings = []

    for method_name, rankings in method_rankings.items():
        per_query = []

        for query_record in queries:
            query_id = query_record["query_id"]
            references = reference_by_id[query_id]["relevant_passages"]
            question = get_question(query_record)

            results = rankings[query_id]

            passage_metrics = evaluate_passages(results, references)
            document_metrics = evaluate_documents(results, references)

            per_query.append({
                "query_id": query_id,
                "question": question,
                "candidate_count": len(results),
                "passage_metrics": passage_metrics,
                "document_metrics": document_metrics,
            })

            for rank, result in enumerate(results, start=1):
                detailed_rankings.append({
                    "method": method_name,
                    "query_id": query_id,
                    "rank": rank,
                    "chunk_id": result["chunk_id"],
                    "document_id": result["document_id"],
                    "source_text_sha256": result["source_text_sha256"],
                    "char_start": result["char_start"],
                    "char_end": result["char_end"],
                    "score": (
                        result.get("reranker_score")
                        if method_name != "hybrid"
                        else result["rrf_score"]
                    ),
                })

        summaries[method_name] = summarize_method(
            method_name,
            per_query,
        )

    # Save detailed ranking output.
    write_jsonl(
        OUTPUT_DIR / "reranker_candidate_rankings.jsonl",
        detailed_rankings,
    )

    # Save experiment metrics.
    evaluation = {
        "experiment": "Frozen cross-encoder reranker comparison",
        "device": "cpu",
        "models": MODELS,
        "candidate_generation": {
            "method": "Hybrid RRF",
            "candidate_k_per_retriever": CANDIDATE_K,
            "top_candidates": TOP_CANDIDATES,
            "same_candidate_pool_for_both_rerankers": True,
        },
        "reranker_configuration": {
            "max_length": MAX_LENGTH,
            "batch_size": 4,
            "weights_frozen": True,
            "fine_tuning_performed": False,
        },
        "matching": {
            "passage_rule": (
                "Same document_id and source_text_sha256; "
                "at least 50% reference-span overlap."
            ),
            "document_rule": (
                "Unique document_id; deduplicate before top-five evaluation."
            ),
            "reference_coverage": (
                "Known positive anchors, not exhaustive relevance labels."
            ),
        },
        "q09_filters": None,
        "q10_question": PETITION_DERIVED_QUESTION,
        "methods": summaries,
    }

    write_json(
        OUTPUT_DIR / "reranker_evaluation.json",
        evaluation,
    )

    # Record exact candidate identity for reproducibility.
    metadata = {
        "models": MODELS,
        "candidate_pool_file": "reranker_candidate_pools.jsonl",
        "rankings_file": "reranker_candidate_rankings.jsonl",
        "evaluation_file": "reranker_evaluation.json",
        "candidate_count_by_query": {
            query_id: len(data["candidates"])
            for query_id, data in candidate_pools.items()
        },
        "candidate_ids_by_query": {
            query_id: [
                candidate["chunk_id"]
                for candidate in data["candidates"]
            ]
            for query_id, data in candidate_pools.items()
        },
        "q09_filters": None,
        "q10_question": PETITION_DERIVED_QUESTION,
        "device": "cpu",
        "frozen_weights": True,
    }

    write_json(
        OUTPUT_DIR / "reranker_experiment_metadata.json",
        metadata,
    )

    print("\n" + "=" * 65)
    print("FINAL RERANKER COMPARISON")
    print("=" * 65)

    for method_name, summary in summaries.items():
        print(f"\n{method_name.upper()}")
        print(
            "Passage Recall@5:",
            summary["passage_average_recall_at_5"],
        )
        print(
            "Passage MRR@5:",
            summary["passage_average_mrr_at_5"],
        )
        print(
            "Document Recall@5:",
            summary["document_average_recall_at_5"],
        )
        print(
            "Document MRR@5:",
            summary["document_average_mrr_at_5"],
        )

    print("\nSaved:")
    print(OUTPUT_DIR / "reranker_candidate_pools.jsonl")
    print(OUTPUT_DIR / "reranker_candidate_rankings.jsonl")
    print(OUTPUT_DIR / "reranker_evaluation.json")
    print(OUTPUT_DIR / "reranker_experiment_metadata.json")


if __name__ == "__main__":
    main()
