"""Text normalization, stop-word removal, stemming and lemmatization.

The analyzer is a top-level class rather than a closure so that fitted
pipelines can be pickled with joblib and reused by the CLI predictor.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, List

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

TOKEN_RE = re.compile(r"(?u)\b[a-zA-Z][a-zA-Z]+\b")


@lru_cache(maxsize=1)
def _stemmer() -> PorterStemmer:
    return PorterStemmer()


@lru_cache(maxsize=1)
def _lemmatizer():
    """Return a WordNet lemmatizer, or None if the corpus is unavailable."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemma = WordNetLemmatizer()
        lemma.lemmatize("testing", pos="v")  # forces corpus lookup early
        return lemma
    except LookupError:
        return None


class TextAnalyzer:
    """Callable token analyzer for TfidfVectorizer.

    Parameters
    ----------
    strategy: "stem" (Porter), "lemma" (WordNet), or "none".
    remove_stopwords: drop scikit-learn's built-in English stop words.
    """

    def __init__(
        self,
        strategy: str = "stem",
        remove_stopwords: bool = True,
        min_token_len: int = 2,
        ngram_range: tuple[int, int] = (1, 2),
    ) -> None:
        if strategy not in {"stem", "lemma", "none"}:
            raise ValueError(f"Unknown normalization strategy: {strategy}")
        self.strategy = strategy
        self.remove_stopwords = remove_stopwords
        self.min_token_len = min_token_len
        self.ngram_range = ngram_range
        self.lemma_available = _lemmatizer() is not None if strategy == "lemma" else None

    def __call__(self, text: str) -> List[str]:
        tokens = [t for t in TOKEN_RE.findall(text.lower()) if len(t) >= self.min_token_len]
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]

        if self.strategy == "stem":
            tokens = [_stemmer().stem(t) for t in tokens]
        elif self.strategy == "lemma":
            lemma = _lemmatizer()
            if lemma is None:  # graceful offline fallback
                tokens = [_stemmer().stem(t) for t in tokens]
            else:
                tokens = [lemma.lemmatize(t, pos="v") for t in tokens]

        # scikit-learn ignores ngram_range when a callable analyzer is used,
        # so n-grams are produced here instead.
        min_n, max_n = self.ngram_range
        return [
            " ".join(tokens[i : i + n])
            for n in range(min_n, max_n + 1)
            for i in range(len(tokens) - n + 1)
        ]

    def describe(self) -> str:
        if self.strategy == "lemma" and not self.lemma_available:
            return "lemma (WordNet corpus missing; Porter stemmer used as fallback)"
        return f"{self.strategy} + stopword_removal={self.remove_stopwords}"


def make_vectorizer(
    analyzer: Callable[[str], List[str]] | None = None,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.85,
    max_features: int = 60000,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Build a TF-IDF vectorizer. ``analyzer=None`` uses sklearn's default tokenizer."""
    return TfidfVectorizer(
        analyzer=analyzer if analyzer is not None else "word",
        ngram_range=ngram_range if analyzer is None else (1, 1),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        lowercase=True,
    )
