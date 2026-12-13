"""Extract text from the PDFs in data/ and split it into overlapping chunks."""

from pathlib import Path

from pypdf import PdfReader

DATA_DIR = Path("data")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def find_chunk_end(text: str, start: int, size: int) -> int:
    """Return where the chunk beginning at `start` ends: at whitespace at or before `size` characters."""
    end = start + size
    if end >= len(text):
        return len(text)
    while end > start and not text[end].isspace():
        end -= 1
    return end if end > start else start + size


def find_word_start(text: str, pos: int) -> int:
    """Move `pos` forward to the first character of the next word, so a chunk never starts mid-word."""
    while pos < len(text) and not text[pos - 1].isspace():
        pos += 1
    return pos


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of up to `size` characters that start and end on whitespace, overlapping by about `overlap`."""
    chunks = []
    start = 0
    while True:
        end = find_chunk_end(text, start, size)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            return chunks
        start = max(find_word_start(text, end - overlap), start + 1)


def chunk_pdf(path: Path) -> list[dict]:
    """Return the chunks of one PDF, each tagged with its file name and page number."""
    chunks = []
    for page_number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            print(f"WARNING: {path.name} page {page_number} is empty, skipping")
            continue
        chunks.extend(
            {"file": path.name, "page": page_number, "text": chunk}
            for chunk in split_text(text)
        )
    return chunks


def ingest(data_dir: Path = DATA_DIR) -> list[dict]:
    """Chunk every PDF in `data_dir`."""
    return [chunk for path in sorted(data_dir.glob("*.pdf")) for chunk in chunk_pdf(path)]


def main() -> None:
    """Ingest all PDFs, then print the chunk count and three sample chunks."""
    chunks = ingest()
    print(f"Total chunks: {len(chunks)}")
    for chunk in chunks[:3]:
        print(f"\n--- {chunk['file']} (page {chunk['page']}, {len(chunk['text'])} chars) ---")
        print(chunk["text"])


if __name__ == "__main__":
    main()
