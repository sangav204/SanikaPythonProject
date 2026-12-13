import sys
import pdfplumber

def extract_text(path: str) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)

if __name__ == "__main__":
    text = extract_text(sys.argv[1])
    print(text[:1500])
    print("\nTOTAL CHARS:", len(text))