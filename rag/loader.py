from dataclasses import dataclass
from pathlib import Path


@dataclass
class Document:
    source: str
    page: int | None
    text: str


def load_documents(folder: str) -> list[Document]:
    root = Path(folder)

    if not root.exists():
        raise SystemExit(f"Klasör bulunamadı: {folder}")

    docs: list[Document] = []

    for path in sorted(root.rglob("*")):
        suffix = path.suffix.lower()

        if suffix in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8")
            docs.append(Document(path.name, None, content))

        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                raise SystemExit("PDF okumak için: pip install pypdf")

            reader = PdfReader(str(path))
            for i, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                docs.append(Document(path.name, i, page_text))

    if not docs:
        raise SystemExit(f"{folder} içinde .md / .txt / .pdf dosyası yok.")

    return docs
