"""Compare a PyTorch checkpoint and exported ONNX model on synthetic test images."""
import argparse, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import CRNN
from app.image_utils import preprocess
from dataset_generator.synthetic import render_sample

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "best_model.pt")
p.add_argument("--onnx", type=Path, default=ROOT / "models" / "model.onnx")
p.add_argument("--samples", type=int, default=100)
a = p.parse_args()
if a.samples < 1: p.error("--samples must be positive")
try:
    import onnxruntime as ort
except ImportError as exc:
    raise SystemExit("Install requirements-onnx.txt before running this validator") from exc
ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
model = CRNN().eval(); model.load_state_dict(ckpt["state_dict"])
session = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
in_name, out_name = session.get_inputs()[0].name, session.get_outputs()[0].name
max_abs, pred_equal = 0.0, 0
for i in range(a.samples):
    image, _ = render_sample(seed=91_000 + i)
    batch = preprocess(image).numpy()
    with torch.inference_mode():
        pt = model(torch.from_numpy(batch)).numpy()
    ox = session.run([out_name], {in_name: batch})[0]
    max_abs = max(max_abs, float(np.max(np.abs(pt - ox))))
    pred_equal += int(np.array_equal(pt.argmax(-1), ox.argmax(-1)))
report = {"samples": a.samples, "max_absolute_logit_difference": max_abs,
          "identical_argmax_timesteps": pred_equal, "identical_argmax_ratio": pred_equal / a.samples}
print(report)
if pred_equal != a.samples:
    raise SystemExit("PyTorch and ONNX argmax outputs differ. Do not switch production to ONNX until investigated.")
