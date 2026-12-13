import re
import sys
from typing import Any, Dict, List
import pdfplumber

SECTION_HEADERS = [
    "DIAGNOSIS",
    "DRUG ALLERGY",
    "CHIEF COMPLAINTS AND PROGRESS",
    "PREVIOUS MEDICAL/SURGICAL HISTORY",
    "PREVIOUS MEDICAL / SURGICAL HISTORY",
    "CLINICAL EXAMINATION ON ADMISSION",
    "RELEVANT INVESTIGATIONS",
    "COURSE IN THE HOSPITAL",
    "MEDICATIONS DURING HOSPITALISATION",
    "REFERENCE",
    "PROCEDURE DETAILS",
    "PROCEDURE PERFORMED",
    "SURGEON",
    "PHYSICIAN",
    "STATUS AT DISCHARGE",
    "DISCHARGE MEDICATIONS",
    "ADVICE ON DISCHARGE",
    "FOLLOW-UP",
    "FOLLOW UP",
    "SPECIAL NEEDS",
    "RED FLAG SIGNS",
    "GENERAL INSTRUCTIONS",
    "CONTACT DETAILS",
    "IN CASE OF EMERGENCY",
]

SKIP_SECTIONS = {"GENERAL INSTRUCTIONS", "CONTACT DETAILS"}

HEADER_REGEX = re.compile(
    r"^(?:" + "|".join(re.escape(h) for h in sorted(SECTION_HEADERS, key=len, reverse=True)) + r")\s*:?\s*$",
    flags=re.IGNORECASE | re.MULTILINE,
)

FOOTER_REGEX = re.compile(r"^(?:MRD No:\s*\S+|\d+/\d+)\s*$", flags=re.MULTILINE)


def clean_mrn(raw_mrn: str) -> str:
    digits = re.sub(r"\D", "", raw_mrn or "")
    return f"MRN{digits.zfill(3)}" if digits else "MRN_UNKNOWN"


def extract_mrn(text: str) -> str:
    match = re.search(r"\bMRN\s*[:\-]?\s*([A-Za-z0-9\-]+)", text, flags=re.IGNORECASE)
    return clean_mrn(match.group(1)) if match else "MRN_UNKNOWN"


def read_pdf_text(pdf_path: str) -> str:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text(layout=True) or "")
    text = "\n".join(pages).replace("\r\n", "\n").replace("\r", "\n")
    text = FOOTER_REGEX.sub("", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_by_sections(text: str) -> List[Dict[str, Any]]:
    matches = list(HEADER_REGEX.finditer(text))
    if not matches:
        return [{"section": "FULL_TEXT", "text": text, "chunk_index": 0}] if len(text) >= 40 else []

    chunks: List[Dict[str, Any]] = []
    idx = 0

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_name = re.sub(r"\s+", " ", m.group(0).rstrip(":").strip().upper())
        block = text[start:end].strip()

        if section_name in SKIP_SECTIONS or len(block) < 40:
            continue

        chunks.append({"section": section_name, "text": block, "chunk_index": idx})
        idx += 1

    return chunks


if __name__ == "__main__":
    pdf_file = sys.argv[1] if len(sys.argv) > 1 else "sample_pdfs/Discharge_Summary_002_new.pdf"
    raw = read_pdf_text(pdf_file)
    mrn = extract_mrn(raw)
    chunks = split_by_sections(raw)
    print(f"MRN: {mrn} | Total clean chunks: {len(chunks)}")
    for c in chunks:
        print(f"[{c['chunk_index']}] {c['section']} -> {len(c['text'])} chars")