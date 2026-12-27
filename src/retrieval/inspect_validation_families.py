import json
from pathlib import Path

families = {
    "family-24c10e53ca5af7af": "V.S. Palanichamy Chettiar Firm",
    "family-7924c3e82fdc2b42": "Gujarat Electricity Board",
}

path = Path("artifacts/corpus_chunks.jsonl")

chunks = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

for family_id, title in families.items():
    print("\n" + "=" * 80)
    print(title, "|", family_id)

    selected = [
        c for c in chunks
        if c.get("case_family_id") == family_id
        and c.get("split") == "train"
    ]

    print("Train chunks:", len(selected))

    for c in selected:
        print("\nChunk:", c["chunk_id"])
        print("Document:", c["document_id"])
        print("Offsets:", c["char_start"], "-", c["char_end"])
        print("Text:", c["text"][:1200].replace("\n", " "))