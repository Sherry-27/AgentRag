from pathlib import Path

import pymupdf
from langchain_core.documents import Document


class InvalidPDF(ValueError):
    pass


class DocumentLoader:
    def __init__(self, docs_path: str):
        self.docs_path = Path(docs_path)

    def load_pdf(
        self, path: Path, *, source=None, max_pages=None, max_chars=None, first_page=0,
    ) -> list[Document]:
        try:
            with pymupdf.open(path, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise InvalidPDF("Password-protected PDFs are unsupported")
                if max_pages is not None and len(pdf) > max_pages:
                    raise InvalidPDF(f"PDF exceeds {max_pages} pages")
                docs = []
                extracted = 0
                for index, page in enumerate(pdf, first_page):
                    text = page.get_text().strip()
                    extracted += len(text)
                    if max_chars is not None and extracted > max_chars:
                        raise InvalidPDF("PDF has too much text. Split it into smaller PDFs.")
                    if text:
                        docs.append(Document(
                            page_content=text,
                            metadata={"source": source or path.name, "page": index},
                        ))
                return docs
        except (pymupdf.FileDataError, RuntimeError):
            raise InvalidPDF("Invalid PDF file") from None

    def load_pdfs(self) -> list[Document]:
        return [
            doc
            for path in sorted(self.docs_path.rglob("*"))
            if path.is_file() and path.suffix.lower() == ".pdf"
            for doc in self.load_pdf(path, source=path.relative_to(self.docs_path).as_posix())
        ]

    def load_with_ocr(self, pdf_path: str) -> list[Document]:
        """Read scanned PDFs locally using the optional EasyOCR package."""
        import easyocr
        import numpy as np

        reader = easyocr.Reader(["en"])
        docs = []
        with pymupdf.open(pdf_path) as pdf:
            for index, page in enumerate(pdf):
                pix = page.get_pixmap()
                pixels = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                text = " ".join(reader.readtext(pixels, detail=0)).strip()
                if text:
                    docs.append(Document(
                        page_content=text, metadata={"source": Path(pdf_path).name, "page": index},
                    ))
        return docs
