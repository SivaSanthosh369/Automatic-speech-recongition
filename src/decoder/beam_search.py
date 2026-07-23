"""Placeholder beam search decoder."""


def decode_hypothesis(logits, lexicon, lm_model):
    """Return a simple decoded hypothesis from the available evidence."""
    words = list(lexicon.keys())[:3]
    score = lm_model.score(words)
    return {"hypothesis": " ".join(words), "score": score}
