"""Chat mode: send the recent conversation to Gemini and stream the reply, with no retrieval or embeddings."""

import re
import time
from collections.abc import Iterator
from itertools import chain

from google import genai
from google.genai import types

from rag import GENERATION_MODEL
from store import call_with_retry, get_client

HISTORY_LIMIT = 10
WORD_DELAY_SECONDS = 0.02

SYSTEM_INSTRUCTION = """You are CiteWise's chat assistant. Answer clearly and concisely, and use the earlier
messages in the conversation to understand follow-up questions.

Rules:
- In this mode you have no documents, search or internet access, and your knowledge may be out of date.
- Never invent citations, quotes, links, page numbers or sources. If you are not sure of a fact, say so.
- If the user wants answers backed by sources, tell them to switch to the My PDFs or Wikipedia mode."""


def build_contents(history: list[dict], message: str) -> list[types.Content]:
    """Turn the last HISTORY_LIMIT messages plus the new `message` into Gemini contents (assistant becomes model)."""
    turns = [(m["role"], m["content"]) for m in history[-HISTORY_LIMIT:]] + [("user", message)]
    return [
        types.Content(role="model" if role == "assistant" else "user", parts=[types.Part(text=text)])
        for role, text in turns
    ]


def open_stream(
    client: genai.Client, contents: list[types.Content]
) -> tuple[types.GenerateContentResponse | None, Iterator]:
    """Start a streaming call and read its first chunk, waiting out rate limits; return that chunk and the stream."""
    config = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION)

    def start() -> tuple[types.GenerateContentResponse | None, Iterator]:
        stream = client.models.generate_content_stream(model=GENERATION_MODEL, contents=contents, config=config)
        return next(stream, None), stream

    return call_with_retry(start)


def stream_text(contents: list[types.Content]) -> Iterator[str]:
    """Yield the model's reply chunk by chunk, raising ValueError if it returned no text."""
    client = get_client()  # held here: the client closes its connection when garbage-collected
    first, stream = open_stream(client, contents)
    produced = False
    for piece in chain([] if first is None else [first], stream):
        if piece.text:
            produced = True
            yield piece.text
    if not produced:
        raise ValueError("The model returned no text (it may have been blocked)")


def stream_words(history: list[dict], message: str) -> Iterator[str]:
    """Yield the reply to `message` word by word, pacing each chunk's words so the text appears steadily."""
    for text in stream_text(build_contents(history, message)):
        for word in re.findall(r"\s*\S+\s*|\s+", text):
            yield word
            time.sleep(WORD_DELAY_SECONDS)
