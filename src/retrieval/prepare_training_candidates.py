import json
import csv
import re
from pathlib import Path

CHUNKS = Path("artifacts/corpus_chunks.jsonl")
OUT_JSONL = Path("artifacts/training_pair_candidates.jsonl")
OUT_CSV = Path("artifacts/training_pair_review.csv")

questions = [
    {
        "query_id": "TR01",
        "family": "family-a330c08ff684ecce",
        "document_id": "sc-a2ed0c333c005b26",
        "question": "How do Sections 73 and 74 of the Indian Contract Act determine reasonable compensation for breach of contract?",
        "terms": ["section 73", "section 74", "reasonable compensation", "breach of contract", "actual loss"]
    },
    {
        "query_id": "TR02",
        "family": "family-a330c08ff684ecce",
        "document_id": "sc-a2ed0c333c005b26",
        "question": "Can earnest money be forfeited as a penalty when the party claiming it has not suffered loss?",
        "terms": ["earnest money", "forfeiture", "loss", "penalty", "compensation"]
    },
    {
        "query_id": "TR03",
        "family": "family-80aa1a79910b1c5a",
        "document_id": "sc-cfa7f5bb44d427fb",
        "question": "What action was taken regarding penalties and liquidated damages for non-compliance with telecom licence rollout obligations?",
        "terms": ["penalty", "liquidated damages", "roll out obligations", "license", "TRAI"]
    },
    {
        "query_id": "TR04",
        "family": "family-80aa1a79910b1c5a",
        "document_id": "sc-cfa7f5bb44d427fb",
        "question": "What concerns were raised about the first-come-first-served policy used to grant telecom licences?",
        "terms": ["first-come-first-served", "licences", "arbitrariness", "Article 14", "policy"]
    },
    {
        "query_id": "TR05",
        "family": "family-8d7e404719b57e7b",
        "document_id": "sc-2a0201a6338e4e2f",
        "question": "When can a High Court intervene in an order passed by an arbitral tribunal under Articles 226 or 227?",
        "terms": ["Article 226", "Article 227", "arbitral tribunal", "judicial intervention", "Section 37"]
    },
    {
        "query_id": "TR06",
        "family": "family-8d7e404719b57e7b",
        "document_id": "sc-2a0201a6338e4e2f",
        "question": "Why should parties generally wait for the arbitral award instead of challenging every interim order of the tribunal?",
        "terms": ["arbitral award", "intervention", "tribunal", "Section 37", "High Court"]
    },
    {
        "query_id": "TR07",
        "family": "family-5051b78ed81fd246",
        "document_id": "sc-f779aac6b4d00d4a",
        "question": "Does an arbitration clause remain valid when the contract containing it is void or legally non-existent?",
        "terms": ["arbitration clause", "void ab initio", "agreement", "contract", "validity"]
    },
    {
        "query_id": "TR08",
        "family": "family-5051b78ed81fd246",
        "document_id": "sc-f779aac6b4d00d4a",
        "question": "Can contractual obligations be assigned to another party without discharging the original contracting party?",
        "terms": ["contractual obligations", "assignment", "original contracting party", "agreement", "consent"]
    },
    {
        "query_id": "TR09",
        "family": "family-13fa51170921fcb7",
        "document_id": "sc-063a67367afddce7",
        "question": "How does res judicata apply when two separate suits involve common issues and an appeal in one suit has become final?",
        "terms": ["res judicata", "two suits", "appeal", "final", "common issues"]
    },
    {
        "query_id": "TR10",
        "family": "family-13fa51170921fcb7",
        "document_id": "sc-063a67367afddce7",
        "question": "Why was the later appeal treated as barred when the decision in the other suit had already become final?",
        "terms": ["limitation", "time barred", "res judicata", "separate suits", "appellate decree"]
    }
]

def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def tokens(value):
    return set(re.findall(r"[a-z]+|\d+(?:\(\d+\))*", value.lower()))

chunks = load_jsonl(CHUNKS)
train_chunks = [
    c for c in chunks
    if c.get("split") == "train"
    and c.get("document_type") == "judgment"
]

records = []

for q in questions:
    target = [c for c in train_chunks if c["document_id"] == q["document_id"]]
    other = [c for c in train_chunks if c["document_id"] != q["document_id"]]

    query_terms = tokens(q["question"] + " " + " ".join(q["terms"]))

    def score(c):
        passage_terms = tokens(c.get("text", ""))
        return len(query_terms & passage_terms)

    target = sorted(target, key=score, reverse=True)
    other = sorted(other, key=score, reverse=True)

    selected = (
        [(c, "potential_positive") for c in target[:4]]
        + [(c, "potential_hard_negative") for c in other[:4]]
    )

    for rank, (c, role) in enumerate(selected, start=1):
        records.append({
            "query_id": q["query_id"],
            "question": q["question"],
            "target_family_id": q["family"],
            "target_document_id": q["document_id"],
            "candidate_rank": rank,
            "candidate_role": role,
            "candidate_document_id": c["document_id"],
            "candidate_family_id": c["case_family_id"],
            "candidate_chunk_id": c["chunk_id"],
            "candidate_split": c["split"],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
            "source_text_sha256": c["source_text_sha256"],
            "text_sha256": c["text_sha256"],
            "passage_text": c["text"],
            "relevance_label": "",
            "review_status": "not_reviewed",
            "review_notes": ""
        })

OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)

with OUT_JSONL.open("w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)

print("Questions:", len(questions))
print("Candidate pairs:", len(records))
print("Potential positives:", sum(r["candidate_role"] == "potential_positive" for r in records))
print("Potential hard negatives:", sum(r["candidate_role"] == "potential_hard_negative" for r in records))
print("All candidates from train split:", all(r["candidate_split"] == "train" for r in records))
print("Unique target families:", len(set(q["family"] for q in questions)))
print("JSONL:", OUT_JSONL)
print("CSV review file:", OUT_CSV)
