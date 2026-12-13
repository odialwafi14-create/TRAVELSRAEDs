from pathlib import Path
import torch
from app.model import CRNN
from app.image_utils import preprocess
import numpy as np


class ModelLoadError(RuntimeError):
    pass


class TorchInferenceEngine:
    def __init__(self, checkpoint_path: Path):
        if not checkpoint_path.is_file():
            raise ModelLoadError(f"Model checkpoint not found: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint.get("architecture") != "CRNN-CTC-v1":
                raise ModelLoadError("Unsupported model checkpoint architecture")
            self.model = CRNN()
            self.model.load_state_dict(checkpoint["state_dict"], strict=True)
            self.model.eval()
            self.device = torch.device("cpu")
            self.model.to(self.device)
            self.epoch = checkpoint.get("epoch")
            self.validation_metrics = checkpoint.get("validation_metrics", {})
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError("Could not load model checkpoint") from exc

    @staticmethod
    def _decode_array(logits):
        values = np.asarray(logits, dtype=np.float32)[0]
        values = values - values.max(axis=-1, keepdims=True)
        probabilities = np.exp(values)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        indices = probabilities.argmax(axis=-1)
        output, token_scores, previous = [], [], -1
        for time_index, token in enumerate(indices.tolist()):
            if token != 0 and token != previous:
                output.append(str(token - 1))
                token_scores.append(float(probabilities[time_index, token]))
            previous = token
        score = sum(token_scores) / len(token_scores) if token_scores else 0.0
        return "".join(output), score

    def predict(self, image):
        tensor = preprocess(image)
        with torch.inference_mode():
            logits = self.model(tensor).cpu().numpy()
        return self._decode_array(logits)


class OnnxInferenceEngine:
    def __init__(self, model_path: Path):
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
        except Exception as exc:
            raise ModelLoadError("Could not load ONNX model; install onnxruntime and validate the model") from exc

    def predict(self, image):
        tensor = preprocess(image).numpy()
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return TorchInferenceEngine._decode_array(logits)
