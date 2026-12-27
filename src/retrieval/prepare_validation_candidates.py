import json
import re
import csv
from pathlib import Path

CHUNKS_PATH = Path("artifacts/corpus_chunks.jsonl")
JSONL_PATH = Path("artifacts/validation_pair_candidates.jsonl")
CSV_PATH = Path("artifacts/validation_pair_review.csv")

questions = [
    {
        "query_id": "VAL01",
        "family": "family-24c10e53ca5af7af",
        "document_id": "sc-1b274f17b9d58518",
        "question": "What must a plaintiff establish regarding readiness and willingness to perform the essential terms of a contract to obtain specific performance?",
        "terms": [
            "readiness and willingness",
            "specific performance",
            "essential terms",
            "Section 16",
            "performance"
        ]
    },
    {
        "query_id": "VAL02",
        "family": "family-24c10e53ca5af7af",
        "document_id": "sc-1b274f17b9d58518",
        "question": "Under what circumstances can a court extend the time for payment or rescind a decree for specific performance under Section 28?",
        "terms": [
            "Section 28",
            "extend time",
            "rescission",
            "purchase money",
            "specific performance"
        ]
    },
    {
        "query_id": "VAL03",
        "family": "family-7924c3e82fdc2b42",
        "document_id": "sc-8dc1834aef48911f",
        "question": "Why could the arbitration clause in the electricity licence not automatically make a dispute between the Board and the licensee referable to the Authority?",
        "terms": [
            "arbitration clause",
            "State Government",
            "licensee",
            "Electricity Board",
            "paragraph XVI"
        ]
    }
]

USED_TRAIN_FAMILIES = {
    "family-a330c08ff684ecce",
    "family-80aa1a79910b1c5a",
    "family-8d7e404719b57e7b",
    "family-5051b78ed81fd246",
    "family-13fa51170921fcb7"
}

def load_chunks():
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def tokenize(text):
    return set(re.findall(r"[a-z]+|\d+", text.lower()))

chunks = load_chunks()

train_chunks = [
    c for c in chunks
    if c.get("split") == "train"
    and c.get("document_type") == "judgment"
]

records = []

for q in questions:
    query_terms = tokenize(
        q["question"] + " " + " ".join(q["terms"])
    )

    target = [
        c for c in train_chunks
        if c["document_id"] == q["document_id"]
    ]

    negatives = [
        c for c in train_chunks
        if c["document_id"] != q["document_id"]
        and c["case_family_id"] not in {
            q["family"],
            *USED_TRAIN_FAMILIES
        }
    ]

    def score(chunk):
        return len(query_terms & tokenize(chunk["text"]))

    target.sort(key=score, reverse=True)
    negatives.sort(key=score, reverse=True)

    candidates = (
        [(c, "potential_positive") for c in target[:3]]
        + [(c, "potential_negative") for c in negatives[:3]]
    )

    for rank, (c, role) in enumerate(candidates, 1):
        records.append({
            "query_id": q["query_id"],
            "question": q["question"],
            "validation_family_id": q["family"],
            "candidate_role": role,
            "candidate_rank": rank,
            "candidate_document_id": c["document_id"],
            "candidate_family_id": c["case_family_id"],
            "candidate_chunk_id": c["chunk_id"],
            "candidate_split": c["split"],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
            "source_text_sha256": c["source_text_sha256"],
            "passage_text": c["text"],
            "relevance_label": "",
            "review_status": "not_reviewed",
            "review_notes": ""
        })

JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)

with JSONL_PATH.open("w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print("Validation questions:", len(questions))
print("Validation families:", len(set(q["family"] for q in questions)))
print("Candidate pairs:", len(records))
print("Potential positives:", sum(
    r["candidate_role"] == "potential_positive" for r in records
))
print("Potential negatives:", sum(
    r["candidate_role"] == "potential_negative" for r in records
))
print("All candidates from train split:", all(
    r["candidate_split"] == "train" for r in records
))
print("JSONL:", JSONL_PATH)
print("CSV:", CSV_PATH)