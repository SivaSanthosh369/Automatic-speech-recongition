"""Combine outputs from multiple acoustic models."""


def combine_predictions(predictions):
    """Average logits across models."""
    if not predictions:
        return None
    return sum(pred["logits"] for pred in predictions) / len(predictions)
