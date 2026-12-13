# CiteWise

Ask a question and get an answer that cites its sources. CiteWise answers **only** from the text it retrieves, either from your own PDFs or from live Wikipedia articles, and shows the exact excerpts it used.

**Live app:** https://citewise-rag-beta.streamlit.app

## Features

- **Two modes.** PDF mode answers from the PDFs in `data/`. Wikipedia mode searches Wikipedia for each question and answers from the articles it finds.
- **Grounded answers.** The model is told to use only the retrieved excerpts and to reply "I could not find that" when they don't contain the answer.
- **Citations and source cards.** PDF answers cite `[file, page]`. Wikipedia answers link to the article. Every answer has an expandable list of the excerpts behind it.
- **Plain-language search for Wikipedia.** A casual question such as "tell me about ai" is first turned into a short search query (for example "Artificial intelligence"), so the right article is found. If that step fails, the original question is searched.
- **Chat history** for the current session, example-question buttons, a sidebar listing the loaded PDFs, a loading spinner and a **Clear chat** button.
- **No Gemini calls on page load.** The PDF index is built the first time a PDF question is asked, not when the page opens.
- **No RAG framework.** It calls `pypdf`, `chromadb`, `google-genai` and `streamlit` directly.

## How it works

```mermaid
flowchart TD
    Q[User question] --> M{Mode}

    M -->|PDF| E1[Embed the question]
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

- **Chunking:** text is split into overlapping chunks that start and end on whitespace (see `ingest.py`).
- **Embeddings (PDF mode):** `gemini-embedding-2`. PDF chunks are stored in a persistent ChromaDB collection (`chroma_db/`).
- **Keyword ranking (Wikipedia mode):** Wikipedia chunks are not embedded. They are ranked in memory with BM25 (see `bm25.py`), scoring each chunk's article title and text against the rewritten search query plus your original question. This uses no embedding quota.
- **Generation:** `gemini-3.5-flash-lite`, set once as `GENERATION_MODEL` in `rag.py` and used for answers and for the Wikipedia query rewrite.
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
- **Each question is answered on its own.** The chat history is shown for reading but is not sent to the model, so follow-ups like "and what about its history?" lack context. History lives in the browser session and is lost on refresh.
- **PDFs need selectable text.** Scanned pages are not OCR'd; pages with no extractable text are skipped.
- **The PDF index does not update automatically** when files in `data/` change (see Setup).
- **Gemini quotas apply.** On a free-tier key, rate or daily limits can interrupt answers. Short rate limits are waited out automatically; a used-up daily quota shows a short message and resets the next day. Wikipedia mode no longer uses embeddings, so it is far less likely to hit the daily embedding limit. PDF mode still embeds each question, and the PDFs once.
- **Answers can still be wrong.** The model can misread or over-summarize the excerpts, so check the source cards for anything important.

## License and attribution

Wikipedia text is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). In Wikipedia mode the app links each answer to its source articles and their authors.
