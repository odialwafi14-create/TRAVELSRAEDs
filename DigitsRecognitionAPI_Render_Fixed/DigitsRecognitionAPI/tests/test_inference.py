import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from app.inference import TorchInferenceEngine


def test_ctc_decoder_preserves_repeated_digits_and_leading_zero():
    sequence = [1, 0, 1, 2, 3, 4, 5]
    logits = np.full((1, len(sequence), 11), -8.0, dtype=np.float32)
    for t, token in enumerate(sequence):
        logits[0, t, token] = 8.0
    text, score = TorchInferenceEngine._decode_array(logits)
    assert text == "001234"
    assert score > 0.99
