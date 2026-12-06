"""Prepare a private AgentRAG corpus from a directory of PDFs."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import pymupdf

DEFAULT_OUTPUT = Path(__file__).parent / "src" / "api" / "research_data" / "index.json"
WORDS_PER_PASSAGE = 105
OVERLAP = 22


def page_passages(text):
    words = text.split()
    for start in range(0, len(words), WORDS_PER_PASSAGE - OVERLAP):
        passage = words[start:start + WORDS_PER_PASSAGE]
        if len(passage) >= 3:
            yield " ".join(passage)
        if start + WORDS_PER_PASSAGE >= len(words):
            break


def build(source, ocr=False):
    documents = []
    passages = []
    for path in sorted(source.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if not path.is_file() or path.suffix.casefold() != ".pdf":
            continue
        relative = path.relative_to(source).as_posix()
        print(f"Indexing {relative}", flush=True)
        identifier = hashlib.sha256(relative.encode()).hexdigest()[:20]
        indexed_pages = 0
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise ValueError(f"PDF requires a password: {relative}")
            for number, page in enumerate(pdf, 1):
                text = page.get_text()
                if ocr and len(text.split()) < 12:
                    text_page = page.get_textpage_ocr(language="eng", dpi=160, full=True)
                    text = page.get_text(textpage=text_page)
                text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
                segments = list(page_passages(text))
                if segments:
                    indexed_pages += 1
                    passages.extend(
                        {"document": identifier, "page": number, "text": segment}
                        for segment in segments
                    )
            documents.append({
                "id": identifier, "name": relative,
                "pages": len(pdf), "indexed_pages": indexed_pages,
            })
    if not documents or not passages:
        raise ValueError("No readable PDF corpus found")
    return {"documents": documents, "passages": passages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ocr", action="store_true", help="Use installed Tesseract for image-only pages")
    args = parser.parse_args()
    index = build(args.source.resolve(strict=True), args.ocr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output.parent, delete=False,
    ) as output:
        json.dump(index, output, ensure_ascii=False, separators=(",", ":"))
    Path(output.name).replace(args.output)
    documents = index["documents"]
    print(
        f"{len(documents)} PDFs, {sum(doc['pages'] for doc in documents)} pages, "
        f"{sum(doc['indexed_pages'] for doc in documents)} indexed pages, "
        f"{len(index['passages'])} passages"
    )
    for doc in documents:
        if doc["indexed_pages"] != doc["pages"]:
            print(f"{doc['name']}: {doc['indexed_pages']}/{doc['pages']} pages have indexed text")


if __name__ == "__main__":
    main()
