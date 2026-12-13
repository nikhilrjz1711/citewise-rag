"""Embed PDF chunks with Gemini, keep them in a persistent ChromaDB collection, and search them."""

import argparse
import os
import time
from collections.abc import Callable
from typing import TypeVar

import chromadb
from chromadb.api.models.Collection import Collection
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from ingest import ingest

EMBED_MODEL = "gemini-embedding-2"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "docqa"
BATCH_SIZE = 100
T = TypeVar("T")
MAX_RETRIES = 5
RETRY_BASE_SECONDS = 5
MAX_WAIT_SECONDS = 60
RATE_LIMIT_CODE = 429


def get_client() -> genai.Client:
    """Create a Gemini client with the API key from .env (never printed)."""
    load_dotenv()
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def format_document(file: str, text: str) -> str:
    """Format a chunk the way gemini-embedding-2 expects documents."""
    return f"title: {file} | text: {text}"


def format_query(question: str) -> str:
    """Format a question the way gemini-embedding-2 expects queries."""
    return f"task: question answering | query: {question}"


def suggested_delay(error: errors.APIError) -> float | None:
    """Return the retry delay in seconds that Gemini put in a 429 response, or None if it gave none."""
    body = error.details if isinstance(error.details, dict) else {}
    for detail in body.get("error", {}).get("details", []):
        if str(detail.get("@type", "")).endswith("RetryInfo"):
            try:
                return float(str(detail["retryDelay"]).rstrip("s"))
            except (KeyError, ValueError):
                return None
    return None


def retry_wait(error: errors.APIError, attempt: int) -> float | None:
    """Return how long to wait before retrying a 429, or None when waiting cannot help (e.g. a daily quota)."""
    wait = suggested_delay(error)
    if wait is None:
        wait = RETRY_BASE_SECONDS * 2**attempt
    return wait + 1 if wait <= MAX_WAIT_SECONDS else None


def call_with_retry(call: Callable[[], T]) -> T:
    """Run `call`, waiting out 429 (rate limited) responses as Gemini's retry hint says, then retrying."""
    for attempt in range(MAX_RETRIES):
        try:
            return call()
        except errors.ClientError as error:
            wait = retry_wait(error, attempt)
            if error.code != RATE_LIMIT_CODE or wait is None or attempt == MAX_RETRIES - 1:
                raise
            print(f"Rate limited, retrying in {wait:.0f}s ({attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
    raise AssertionError("unreachable: the last attempt returns or raises")


def embed_with_retry(client: genai.Client, contents: list[types.Content]) -> types.EmbedContentResponse:
    """Call the embedding API, waiting out rate limits."""
    return call_with_retry(lambda: client.models.embed_content(model=EMBED_MODEL, contents=contents))


def embed_batch(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """Embed texts as separate Content items, since a plain list of strings is merged into one vector."""
    contents = [types.Content(parts=[types.Part(text=text)]) for text in texts]
    vectors = [list(e.values) for e in embed_with_retry(client, contents).embeddings]
    if len(vectors) != len(texts):
        raise ValueError(f"Expected {len(texts)} vectors, got {len(vectors)}")
    return vectors


def embed_texts(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """Embed any number of texts in batches, returning one vector per text, in order."""
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        vectors.extend(embed_batch(client, texts[start : start + BATCH_SIZE]))
    return vectors


def get_collection(reset: bool = False) -> Collection:
    """Open the persistent cosine-distance collection, optionally deleting it first."""
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    if reset and COLLECTION_NAME in [c.name for c in db.list_collections()]:
        db.delete_collection(COLLECTION_NAME)
    return db.get_or_create_collection(COLLECTION_NAME, configuration={"hnsw": {"space": "cosine"}})


def build_index(client: genai.Client) -> Collection:
    """Chunk every PDF, embed the chunks, and store them in a fresh collection with file and page metadata."""
    chunks = ingest()
    vectors = embed_texts(client, [format_document(c["file"], c["text"]) for c in chunks])
    print(f"Embedded {len(chunks)} chunks -> {len(vectors)} vectors of {len(vectors[0])} dimensions")
    collection = get_collection(reset=True)
    collection.add(
        ids=[f"{c['file']}:{c['page']}:{i}" for i, c in enumerate(chunks)],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"file": c["file"], "page": c["page"]} for c in chunks],
    )
    return collection


def search(question: str, k: int = 4) -> list[dict]:
    """Return the `k` chunks closest to `question`, each with file, page, text and cosine distance."""
    [vector] = embed_texts(get_client(), [format_query(question)])
    result = get_collection().query(query_embeddings=[vector], n_results=k)
    return [
        {"file": meta["file"], "page": meta["page"], "text": text, "distance": distance}
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ]


def main() -> None:
    """Build the index when missing (or with --rebuild), then print the top matches for a question."""
    parser = argparse.ArgumentParser(description="Index the PDFs in data/ and search them.")
    parser.add_argument("question", nargs="?", default="How do I file a complaint with the RBI Ombudsman?")
    parser.add_argument("-k", type=int, default=4, help="number of chunks to return")
    parser.add_argument("--rebuild", action="store_true", help="re-embed all PDFs even if an index exists")
    args = parser.parse_args()

    if args.rebuild or get_collection().count() == 0:
        build_index(get_client())
    print(f"Index holds {get_collection().count()} chunks\n\nQuestion: {args.question}")
    for rank, hit in enumerate(search(args.question, args.k), start=1):
        print(f"\n#{rank}  {hit['file']} p.{hit['page']}  distance={hit['distance']:.4f}")
        print(hit["text"][:300].replace("\n", " "))


if __name__ == "__main__":
    main()
