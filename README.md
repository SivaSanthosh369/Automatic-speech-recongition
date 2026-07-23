# ASR Project

This scaffold provides a starter structure for an end-to-end automatic speech recognition system.

## Structure

- config/: YAML configuration files for feature extraction, models, and decoding.
- data/: audio, lexicon, and language-model training data.
- src/: feature extraction, acoustic models, language models, and decoder modules.
- pipelines/: training and inference entry points.
- tests/: unit test placeholders.

## Quick start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the inference entry point:
   ```bash
   python main.py
   ```
