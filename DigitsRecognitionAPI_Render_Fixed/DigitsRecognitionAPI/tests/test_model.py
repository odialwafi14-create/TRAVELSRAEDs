import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from app.model import CRNN
from app.image_utils import preprocess
from PIL import Image


def test_preprocess_shape():
    tensor = preprocess(Image.new("RGB", (202, 101), "white"))
    assert tuple(tensor.shape) == (1, 3, 64, 192)


def test_crnn_output_shape():
    model = CRNN().eval()
    with torch.inference_mode():
        output = model(torch.zeros(2, 3, 64, 192))
    assert output.shape[0] == 2
    assert output.shape[2] == 11
    assert output.shape[1] >= 6
