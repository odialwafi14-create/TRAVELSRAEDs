"""Optional ONNX export. Install the 'onnx' package before running."""
import argparse, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model import CRNN

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "best_model.pt")
p.add_argument("--output", type=Path, default=ROOT / "models" / "model.onnx")
a = p.parse_args()
checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
model = CRNN().eval()
model.load_state_dict(checkpoint["state_dict"])
a.output.parent.mkdir(parents=True, exist_ok=True)
dummy = torch.zeros(1, 3, 64, 192)
torch.onnx.export(model, dummy, a.output, input_names=["images"], output_names=["logits"],
                  dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
print(f"Exported {a.output}. Validate parity against PyTorch before enabling it in production.")
