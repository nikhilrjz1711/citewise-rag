# CiteWise: a RAG assistant that only answers from what it retrieved

CiteWise is a chat app with three modes. Chat is an open conversation with Gemini and no sources. My PDFs and Wikipedia answer only from text they retrieve, show the exact excerpts behind each answer, and cite [file, page] or link to the article. If the excerpts do not contain the answer, the model says "I could not find that".

Repo: https://github.com/nikhilrjz1711/citewise-rag
Live app: https://citewise-rag-beta.streamlit.app

## Why no RAG framework

I call the SDKs directly: google-genai for Gemini (gemini-embedding-2 for embeddings, gemini-3.5-flash-lite for answers and query rewriting), chromadb for the persistent PDF index, pypdf for parsing and streamlit for the UI. I wanted to see every step myself (chunking, embedding, retrieval, prompt construction), because that is where most RAG bugs live.

## How it works

- **My PDFs:** text is split into overlapping chunks that start and end on whitespace. Chunks are embedded and stored in ChromaDB. A question is embedded, and the 4 closest chunks go to the model. The index is built on the first PDF question, not on page load, so the app opens without any Gemini call.
- **Wikipedia:** Gemini first rewrites a casual question ("tell me about ai") into a short search query ("Artificial intelligence"). The app fetches the top 3 results, keeps about the first 12,000 characters of each, chunks them and ranks the chunks in memory.
- **Chat:** the last 10 messages plus the new one go straight to the model and the reply streams back. It is labelled "No sources, may be wrong or out of date".

## A problem I hit: Wikipedia mode kept running out of embedding quota

My first version of Wikipedia mode embedded every fetched chunk, the same way PDF mode does. That means 3 articles split into dozens of chunks, embedded again for every question. On a Gemini free-tier key the daily embedding quota ran out quickly, and the app stopped answering.

I replaced embeddings in Wikipedia mode with BM25 keyword ranking that runs in memory (bm25.py). It scores each chunk's article title and text against the rewritten query plus the original question. This uses no embedding quota. PDF mode still uses embeddings, because those chunks are embedded once and stored.

The trade-off is that BM25 matches words, not meaning. A question phrased very differently from the article (synonyms, paraphrases) can pull the wrong passages even when the right article was found. I accepted that for the demo, kept the query-rewrite step to help the keywords line up, and documented the limitation in the README.

Next step: a hybrid approach that uses BM25 to shortlist chunks and embeds only the shortlist, and a small set of test questions to measure how often each approach retrieves the right passage. I have not built that test set yet, so the README reports no accuracy numbers.

## Other known limitations

Wikipedia mode reads only the first ~12,000 characters of each article, so details deep in a long article can be missed. Scanned PDFs are not OCR'd. The PDF index does not rebuild when data/ changes. Answers can still over-summarize a source, which is why the excerpts are shown with each one.
