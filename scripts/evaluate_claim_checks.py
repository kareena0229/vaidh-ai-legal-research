from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.matter_review import assess_claim

DATASET = ROOT / "Applied_AI_Student_Pack" / "data" / "references" / "claim_checks.jsonl"

def main():
    records = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    correct = 0
    false_accepts = 0
    accepted = 0

    print("\nVAIDH CLAIM CHECK EVALUATION")
    print("=" * 65)

    for record in records:
        evidence = record["cited_evidence"]
        evidence_text = evidence.get("exact_text", "")
        source_file = evidence.get("source_file", evidence.get("document_id", ""))

        predicted, explanation = assess_claim(
            record["claim"],
            evidence_text,
            source_file,
            active_matter=record["matter_id"]
        )

        expected_supported = record["reference_status"].startswith("supported_")
        predicted_supported = predicted == "supported"

        passed = expected_supported == predicted_supported
        correct += int(passed)
        accepted += int(predicted_supported)

        if predicted_supported and not expected_supported:
            false_accepts += 1

        print(
            f'{record["claim_id"]}: '
            f'{"PASS" if passed else "FAIL"} | '
            f'expected={"supported" if expected_supported else "unsupported"} '
            f'predicted={predicted}'
        )
        print(f"  Explanation: {explanation}")

    total = len(records)
    unsupported_count = sum(
        not r["reference_status"].startswith("supported_")
        for r in records
    )

    accuracy = correct / total if total else 0
    far = false_accepts / unsupported_count if unsupported_count else 0

    print("\n" + "=" * 65)
    print(f"Total cases: {total}")
    print(f"Correct decisions: {correct}")
    print(f"Accuracy: {accuracy:.2%}")
    print(f"Accepted claims: {accepted}")
    print(f"False accepts: {false_accepts}")
    print(f"False acceptance rate: {far:.2%}")
    print("Note: This is a nine-case synthetic evaluation, not a generalization estimate.")

if __name__ == "__main__":
    main()
