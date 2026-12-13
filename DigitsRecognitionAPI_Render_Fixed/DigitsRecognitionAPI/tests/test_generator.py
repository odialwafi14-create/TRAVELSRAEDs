import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset_generator.synthetic import render_sample


def test_generator_returns_six_digits_and_expected_size():
    image, label = render_sample(seed=123)
    assert image.size == (202, 101)
    assert len(label) == 6 and label.isdigit()


def test_generator_is_reproducible_for_same_seed():
    image1, label1 = render_sample(seed=7)
    image2, label2 = render_sample(seed=7)
    assert label1 == label2
    assert image1.tobytes() == image2.tobytes()


def test_generator_preserves_leading_zero():
    image, label = render_sample(label="012039", seed=9)
    assert label == "012039"
