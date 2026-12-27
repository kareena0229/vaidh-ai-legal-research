from pathlib import Path
import re
import fitz


def read_pdf(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Source file unavailable: {path}")

    pages = []
    with fitz.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            pages.append({
                "page": number,
                "text": page.get_text("text")
            })
    return pages


def find_payment_evidence(pages, amount_pattern):
    for page in pages:
        for paragraph in re.split(r"(?<=[.!?])\s+", page["text"].replace("\n", " ")):
            if re.search(amount_pattern, paragraph, re.I):
                return {
                    "page": page["page"],
                    "text": re.sub(r"was\s*paid", "was paid", " ".join(paragraph.split()), flags=re.I)
                }
    return None


def extract_payment_comparison(matter_dir):
    matter_dir = Path(matter_dir)

    documents = {
        "Petition": matter_dir / "petition.pdf",
        "Response v1": matter_dir / "response_v1.pdf",
        "Response v2": matter_dir / "response_v2.pdf"
    }

    output = {}

    for label, path in documents.items():
        pages = read_pdf(path)
        full_text = " ".join(p["text"].replace("\n", " ") for p in pages)

        if label == "Petition":
            evidence = find_payment_evidence(
                pages, r"received only INR\s*80,000"
            )
            output[label] = {
                "status": "Partially paid (petitioner's assertion)",
                "amount": "INR 80,000",
                "date": "Missing — not stated in petition",
                "evidence": evidence
            }
        else:
            date_match = re.search(
                r"INR\s*480,000\s+was paid on\s+(\d{1,2}\s+March\s+2026)",
                full_text,
                re.I
            )
            evidence = find_payment_evidence(
                pages, r"INR\s*480,000\s+was paid"
            )
            output[label] = {
                "status": "Fully paid (respondent's assertion)",
                "amount": "INR 480,000",
                "date": date_match.group(1) if date_match else "Missing",
                "evidence": evidence
            }

    return output


def assess_claim(claim, evidence_text, source_file, active_matter="matter-a"):
    claim_lower = claim.lower()
    evidence_lower = evidence_text.lower()
    source = source_file.replace("\\", "/").lower()

    # Enforce matter isolation before assessing evidence.
    if active_matter == "matter-a" and "matter-b/" in source:
        return "unsupported", "Evidence belongs to another client's matter; access blocked."

    if "court found" in claim_lower or "court established" in claim_lower:
        if "court finding" in evidence_lower or "court found" in evidence_lower:
            return "supported", "The cited passage expressly records a court finding."
        return "unsupported", "The passage records a party assertion, not a court finding."

    if "petition does not state" in evidence_lower:
        if "date" in claim_lower and ("28 march" in claim_lower or "payment date" in claim_lower):
            return "unsupported", "The cited petition explicitly says the receipt date is not stated."

    if "28 march 2026" in claim_lower:
        if "28 march 2026" in evidence_lower:
            if "respondent says" in evidence_lower or "it states that" in evidence_lower:
                return "supported", "The cited response states 28 March 2026 as the respondent's assertion."
        return "unsupported", "The cited passage does not support the claimed 28 March date."

    if "30 march 2026" in claim_lower:
        if "30 march 2026" in evidence_lower and "480,000" in evidence_lower:
            return "supported", "The cited corrected response states 30 March 2026."
        return "unsupported", "The cited passage does not establish the claimed 30 March date."

    if "only inr 80,000" in claim_lower:
        if "only inr 80,000" in evidence_lower and "petitioner" in evidence_lower:
            return "supported", "Supported as the petitioner's assertion, not as a verified payment."
        return "unsupported", "The cited passage does not contain this petitioner's assertion."

    if "parties agree" in claim_lower and "voluntary" in claim_lower:
        if "disputes" in evidence_lower and "voluntary" in evidence_lower:
            return "unsupported", "The petition disputes voluntariness; the accounts conflict."
        return "needs review", "The cited evidence does not establish agreement by both parties."

    if "paid aster components" in claim_lower and "480,000" in claim_lower:
        if "matter-a" not in source:
            return "unsupported", "The cited public authority concerns a different transaction and does not establish this private payment."
        return "needs review", "The evidence does not independently verify payment."

    return "needs review", "The checker could not determine whether the cited passage supports the full statement."


if __name__ == "__main__":
    root = Path("Applied_AI_Student_Pack/data")
    matter = root / "matters" / "matter-a"

    print("VAIDH PAYMENT COMPARISON")
    comparison = extract_payment_comparison(matter)

    for name, details in comparison.items():
        print("\n", name)
        print("Status:", details["status"])
        print("Amount:", details["amount"])
        print("Date:", details["date"])
        print("Evidence:", details["evidence"])

    print("\nSource extraction test completed.")

def verify_evidence_in_source(pdf_path, evidence_text):
    """Verify that a cited passage exists in the selected source PDF."""
    if not evidence_text or len(evidence_text.split()) < 5:
        return False, "Evidence passage is too short to verify."

    pages = read_pdf(pdf_path)

    def normalize(text):
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    cited = normalize(evidence_text)

    for page in pages:
        source_text = normalize(page["text"])
        if cited in source_text:
            return True, f"Evidence verified in source PDF, page {page['page']}."

    return False, "The pasted passage was not found in the selected PDF."

