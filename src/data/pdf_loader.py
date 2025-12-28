import pdfplumber
import re

def load_pdf_text(pdf_path: str, min_chars: int = 50):
    paragraphs = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text(
                x_tolerance=2,
                y_tolerance=2,
                layout=True
            )

            if not text:
                continue

            for para in text.split("\n\n"):
                para = para.strip()

                para = re.sub(r"\s+", " ", para)

                if len(para) >= min_chars:
                    paragraphs.append(para)

    return paragraphs
