"""End-to-end inference pipeline placeholder."""

import numpy as np

from data.lexicon.lexicon_parser import load_lexicon
from src.acoustic_models.combination import combine_predictions
from src.acoustic_models.model_1 import predict_am1
from src.acoustic_models.model_2 import predict_am2
from src.acoustic_models.model_n import predict_amn
from src.decoder.beam_search import decode_hypothesis
from src.feature_extraction.mfcc import extract_mfcc
from src.language_model.ngram_lm import NGramLM


def run_inference() -> dict:
    """Run a simple placeholder inference flow."""
    signal = np.zeros(16000, dtype=np.float32)
    features = extract_mfcc(signal)

    preds = [
        predict_am1(features),
        predict_am2(features),
        predict_amn(features),
    ]
    combined = combine_predictions(preds)
    lexicon = load_lexicon("data/lexicon/lexicon.txt")
    lm_model = NGramLM("data/lm_data/corpus.txt")
    return decode_hypothesis(combined, lexicon, lm_model)
