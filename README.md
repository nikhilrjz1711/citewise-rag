# CiteWise

A chat assistant that can also cite its sources. **Chat** mode talks with Gemini and remembers the conversation, with no sources. **My PDFs** and **Wikipedia** modes answer **only** from the text they retrieve, from your own PDFs or from live Wikipedia articles, and show the exact excerpts they used.

**Live app:** https://citewise-rag-beta.streamlit.app

## Features

- **Three modes, chosen with a selector.** **Chat** (the default) is an open conversation. **My PDFs** answers from the PDFs in `data/`. **Wikipedia** searches Wikipedia for each question and answers from the articles it finds.
- **Chat with follow-ups.** Each message is sent to the model together with the last 10 messages, so "when was she born?" works after "who wrote Frankenstein?". No retrieval and no embeddings are used. Replies stream in word by word.
- **Honest about sources.** Chat answers are labelled "No sources, may be wrong or out of date" and never show citations or source cards, because there are none.
- **Grounded, cited answers in the other two modes.** The model is told to use only the retrieved excerpts and to reply "I could not find that" when they don't contain the answer. My PDFs answers cite `[file, page]`, Wikipedia answers link to the article, and every answer has an expandable list of the excerpts behind it. These two modes answer each question on its own.
- **Plain-language search for Wikipedia.** A casual question such as "tell me about ai" is first turned into a short search query (for example "Artificial intelligence"), so the right article is found. If that step fails, the original question is searched.
- **Chat layout.** A centred conversation with the input pinned at the bottom, a **New chat** button, a header that shrinks once the chat starts, example-question buttons for each mode and a sidebar listing the loaded PDFs.
- **Friendly quota messages.** If the Gemini free tier is rate limited or out of daily quota, the app says so in plain words instead of showing an error.
- **No Gemini calls on page load.** The PDF index is built the first time a PDF question is asked, not when the page opens.
- **No RAG framework.** It calls `pypdf`, `chromadb`, `google-genai` and `streamlit` directly.

## How it works

```mermaid
flowchart TD
    Q[User message] --> M{Mode}

    M -->|Chat| C1[Last 10 messages plus the new one]
    C1 --> C2[Gemini streams a reply]
    C2 --> C3[Reply labelled: no sources]

    M -->|My PDFs| E1[Embed the question]
    E1 --> V[(ChromaDB index of PDF chunks)]
    V --> R1[Closest chunks]

    M -->|Wikipedia| W1[Gemini rewrites the question as a search query]
    W1 --> W2[Wikipedia search and article fetch]
    W2 --> W3[Cut each article to its first part, then chunk]
    W3 --> W4[Rank chunks locally with BM25 keyword matching]
    W4 --> R2[Best-matching chunks]

    R1 --> G[Gemini answers using only those chunks]
    R2 --> G
    G --> A[Answer with citations and source cards]

    P[PDFs in data/] -.->|first PDF question| I[Extract text, chunk, embed]
    I -.-> V
```

- **Chat mode** (see `chat.py`) skips everything below: no chunking, embeddings, search or citations. The last 10 messages plus the new one go straight to `gemini-3.5-flash-lite`, and the reply is streamed back.
- **Chunking:** text is split into overlapping chunks that start and end on whitespace (see `ingest.py`).
- **Embeddings (My PDFs mode):** `gemini-embedding-2`. PDF chunks are stored in a persistent ChromaDB collection (`chroma_db/`).
- **Keyword ranking (Wikipedia mode):** Wikipedia chunks are not embedded. They are ranked in memory with BM25 (see `bm25.py`), scoring each chunk's article title and text against the rewritten search query plus your original question. This uses no embedding quota.
- **Generation:** `gemini-3.5-flash-lite`, set once as `GENERATION_MODEL` in `rag.py` and used for Chat, the cited answers and the Wikipedia query rewrite.
- **Retrieval size:** the 4 best chunks go to the model; Wikipedia mode looks at the top 3 search results.

## Setup

Requires Python 3.13 and a [Gemini API key](https://aistudio.google.com/apikey).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file in the project root (it is git-ignored):

```
GEMINI_API_KEY=your-key-here
WIKIPEDIA_CONTACT=an email address or URL that identifies you
```

`WIKIPEDIA_CONTACT` is only needed for Wikipedia mode. Wikimedia asks automated clients to identify an operator in the `User-Agent`.

Run the app:

```powershell
streamlit run app.py
```

On Streamlit Cloud, put the same two names in the app's secrets instead of `.env`.

**Using your own PDFs:** put them in `data/`. The index is built once, the first time a PDF question is asked. It is not rebuilt when `data/` changes, so after adding or replacing PDFs delete `chroma_db/` (or run `python store.py --rebuild`).

**Command line:** `python rag.py "your question"` answers from the PDFs and prints the source chunks.

## Limitations

- **Wikipedia mode reads only the first part of each article** (about 12,000 characters) and only the top 3 search results, so details deep in a long article, or in a result that wasn't picked, can be missed.
- **Wikipedia ranking is keyword-based.** BM25 matches words, not meaning, so a question phrased very differently from the article (synonyms, paraphrases) can pull the wrong passages even when the right article was found.
- **No live data.** Wikipedia is an encyclopedia, so questions like "what was yesterday's cricket score" get "I could not find that".
- **Only Chat remembers the conversation.** Chat sees the last 10 messages (including earlier PDF and Wikipedia answers if you switched modes). My PDFs and Wikipedia answer each question on their own, so a follow-up like "and what about its history?" needs to name its subject there. History lives in the browser session and is lost on refresh or **New chat**.
- **Chat answers are not checked.** With no sources, Chat can be wrong, out of date or make things up, and it cannot see your PDFs or the web. Use My PDFs or Wikipedia when you need a citation.
- **PDFs need selectable text.** Scanned pages are not OCR'd; pages with no extractable text are skipped.
- **The PDF index does not update automatically** when files in `data/` change (see Setup).
- **Gemini quotas apply.** On a free-tier key, rate or daily limits can interrupt answers. Short rate limits are waited out automatically; a used-up daily quota shows a short message and resets the next day. Wikipedia mode no longer uses embeddings, so it is far less likely to hit the daily embedding limit. My PDFs mode still embeds each question, and the PDFs once. Chat uses one generation call per message.
- **Answers can still be wrong.** The model can misread or over-summarize the excerpts, so check the source cards for anything important.

## License and attribution

Wikipedia text is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). In Wikipedia mode the app links each answer to its source articles and their authors.
