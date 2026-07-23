"""Placeholder n-gram language model."""

from collections import Counter
from pathlib import Path


class NGramLM:
    """Very small n-gram language model placeholder."""

    def __init__(self, corpus_path: str | Path | None = None):
        self.corpus_path = Path(corpus_path or "data/lm_data/corpus.txt")
        self.unigrams = Counter()
        self.load()

    def load(self) -> None:
        with self.corpus_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                words = line.strip().split()
                for word in words:
                    self.unigrams[word.upper()] += 1

    def score(self, words: list[str]) -> float:
        if not words:
            return 0.0
        return sum(self.unigrams[word.upper()] for word in words)
