import json
import re
from pathlib import Path

ROOT = Path("Applied_AI_Student_Pack/data")
CHUNKS = Path("artifacts/corpus_chunks.jsonl")

USED_FAMILIES = {
    "family-a330c08ff684ecce",
    "family-80aa1a79910b1c5a",
    "family-8d7e404719b57e7b",
    "family-5051b78ed81fd246",
    "family-13fa51170921fcb7",
}

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def normalize(text):
    return re.sub(r"\s+", " ", text.lower()).strip()

documents = read_jsonl(ROOT / "clean_corpus/documents.jsonl")
chunks = read_jsonl(CHUNKS)
queries = read_jsonl(ROOT / "evaluation/retrieval_queries.jsonl")
references = read_jsonl(ROOT / "evaluation/retrieval_reference_passages.jsonl")

train_ids = {
    c["document_id"] for c in chunks
    if c.get("split") == "train"
}

train_docs = [
    d for d in documents
    if d["document_id"] in train_ids
]

print("=" * 75)
print("PUBLIC EVALUATION DATA SUMMARY")
print("Public queries:", len(queries))
print("Query IDs:", [q["query_id"] for q in queries])
print("Reference groups:", len(references))

all_refs = [
    (group["query_id"], ref)
    for group in references
    for ref in group.get("relevant_passages", [])
]

print("Total reference passages:", len(all_refs))

# Audit exact normalized reference-text matches in training documents.
print("\n" + "=" * 75)
print("PUBLIC REFERENCE LEAKAGE AUDIT")

hits = []

for query_id, ref in all_refs:
    ref_text = normalize(ref.get("exact_text", ""))
    if len(ref_text) < 80:
        continue

    for doc in train_docs:
        doc_text = normalize(doc.get("text", ""))
        if ref_text in doc_text:
            hits.append((query_id, doc["document_id"], doc["case_family_id"]))

print("Exact normalized reference matches in train documents:", len(hits))

for hit in hits[:30]:
    print("MATCH:", hit)

if not hits:
    print("No exact normalized full-reference matches found.")

print("\nNote: This is an exact-text audit, not proof that all semantic leakage is absent.")

# Validation candidate discovery.
topics = {
    "limitation": [
        "limitation period", "condonation of delay",
        "time barred", "period of limitation"
    ],
    "specific_performance": [
        "specific performance", "agreement to sell",
        "performance of contract"
    ],
    "contract_interpretation": [
        "interpretation of contract", "terms of the agreement",
        "contractual obligation"
    ],
    "arbitration": [
        "arbitration agreement", "arbitral tribunal",
        "arbitration clause"
    ],
}

print("\n" + "=" * 75)
print("VALIDATION FAMILY CANDIDATES")
print("Only unused train families are shown.")

for topic, terms in topics.items():
    candidates = []

    for doc in train_docs:
        family = doc.get("case_family_id")
        if not family or family in USED_FAMILIES:
            continue

        text = doc.get("text", "").lower()
        found = [term for term in terms if term in text]

        if found:
            candidates.append((len(found), doc, found))

    candidates.sort(key=lambda item: item[0], reverse=True)

    print("\nTOPIC:", topic)
    shown_families = set()
    shown = 0

    for score, doc, found in candidates:
        family = doc["case_family_id"]
        if family in shown_families:
            continue

        shown_families.add(family)
        text = doc.get("text", "")
        term = found[0]
        pos = text.lower().find(term)
        excerpt = text[max(0, pos-250):pos+850]

        print("\nTitle:", doc["title"])
        print("Document:", doc["document_id"])
        print("Family:", family)
        print("Date:", doc.get("decision_date"))
        print("Matched terms:", found)
        print("Excerpt:", excerpt.replace("\n", " "))
        shown += 1

        if shown == 5:
            break
