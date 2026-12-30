import re

from .loader import Document

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Markdown metnini (başlık, gövde) listesine çevirir."""
    title = ""
    sub = ""
    buf: list[str] = []
    sections: list[tuple[str, str]] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            if title and sub:
                heading = f"{title} › {sub}"
            else:
                heading = sub or title
            sections.append((heading, body))
        buf.clear()

    for line in text.splitlines():
        m = HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            if level == 1:
                title = m.group(2)
                sub = ""
            else:
                sub = m.group(2)
        else:
            buf.append(line)

    flush()
    return sections


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """max_chars'tan uzun bir paragrafı cümle sınırlarında böl."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: list[str] = []
    cur = ""

    for s in sentences:
        while len(s) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(s[:max_chars])
            s = s[max_chars:]

        if cur and len(cur) + 1 + len(s) > max_chars:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()

    if cur:
        pieces.append(cur)

    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """Önceki chunk'ın son `overlap` karakterini, kelime sınırına oturtarak döndür."""
    if overlap <= 0 or len(text) <= overlap:
        return ""

    tail = text[-overlap:]
    cut = tail.find(" ")

    if cut != -1:
        return tail[cut + 1:]
    return tail


def chunk_text(text: str, max_chars: int = 400, overlap: int = 60) -> list[str]:
    raw_paragraphs = re.split(r"\n\s*\n", text)
    pieces: list[str] = []

    for raw_p in raw_paragraphs:
        p = raw_p.strip()
        if not p:
            continue

        if len(p) <= max_chars:
            pieces.append(p)
        else:
            split_pieces = _split_long(p, max_chars)
            pieces.extend(split_pieces)

    chunks: list[str] = []
    cur = ""

    for piece in pieces:
        if cur and len(cur) + 2 + len(piece) > max_chars:
            chunks.append(cur)
            tail = _overlap_tail(cur, overlap)
            if tail:
                cur = f"{tail}\n\n{piece}"
            else:
                cur = piece
        else:
            if cur:
                cur = f"{cur}\n\n{piece}"
            else:
                cur = piece

    if cur:
        chunks.append(cur)

    return chunks


def chunk_documents(docs: list[Document], max_chars: int = 400, overlap: int = 60) -> list[dict]:
    """Tüm dokümanları chunk sözlüklerine çevirir (metin + metadata)."""
    chunks: list[dict] = []

    for doc in docs:
        sections = split_sections(doc.text)
        for heading, body in sections:
            pieces = chunk_text(body, max_chars, overlap)
            for piece in pieces:
                if heading:
                    full_text = f"{heading}\n{piece}"
                else:
                    full_text = piece

                chunk_item = {
                    "id": len(chunks),
                    "source": doc.source,
                    "page": doc.page,
                    "section": heading,
                    # Başlığı metne eklemek aramaya yardım eder: "İzin › Devir" gibi ipuçları taşır.
                    "text": full_text,
                }
                chunks.append(chunk_item)

    return chunks