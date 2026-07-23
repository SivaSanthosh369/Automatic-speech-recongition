"""Simple lexicon parser placeholder."""

from pathlib import Path


def load_lexicon(path: str | Path | None = None) -> dict[str, list[str]]:
    """Load a simple lexicon file into a word -> phoneme list mapping."""
    lexicon_path = Path(path or "data/lexicon/lexicon.txt")
    lexicon: dict[str, list[str]] = {}

    with lexicon_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                word = parts[0].upper()
                phones = parts[1:]
                lexicon[word] = phones

    return lexicon
