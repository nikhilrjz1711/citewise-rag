"""Rank text passages against a query with BM25, entirely locally (no API calls)."""

import math
import re
from collections import Counter

K1 = 1.5
B = 0.75
WORD = re.compile(r"\w+")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was were what when "
    "where which who whom why will with about tell me did do does".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase `text` and split it into word tokens, dropping common stopwords."""
    return [word for word in WORD.findall(text.lower()) if word not in STOPWORDS]


def inverse_frequency(total: int, containing: int) -> float:
    """Return the BM25 weight of a term found in `containing` of `total` documents (always positive)."""
    return math.log(1 + (total - containing + 0.5) / (containing + 0.5))


def score_document(terms: list[str], tokens: list[str], idf: dict[str, float], average_length: float) -> float:
    """Return the BM25 score of one tokenized document for the query `terms`."""
    counts = Counter(tokens)
    length_norm = 1 - B + B * len(tokens) / average_length
    return sum(
        idf[term] * counts[term] * (K1 + 1) / (counts[term] + K1 * length_norm) for term in terms if counts[term]
    )


def score(query: str, documents: list[str]) -> list[float]:
    """Return one BM25 score per document for `query`, in the order of `documents`."""
    tokenized = [tokenize(document) for document in documents]
    terms = sorted(set(tokenize(query)))
    if not terms or not any(tokenized):
        return [0.0] * len(documents)
    containing = Counter(term for tokens in tokenized for term in set(tokens))
    idf = {term: inverse_frequency(len(documents), containing[term]) for term in terms}
    average_length = sum(len(tokens) for tokens in tokenized) / len(tokenized)
    return [score_document(terms, tokens, idf, average_length) for tokens in tokenized]
