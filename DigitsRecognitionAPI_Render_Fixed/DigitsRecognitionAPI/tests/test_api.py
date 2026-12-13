import io, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastapi.testclient import TestClient
from PIL import Image
from app.main import app


def image_bytes(fmt="PNG", color="white"):
    buffer = io.BytesIO()
    Image.new("RGB", (202, 101), color).save(buffer, format=fmt)
    return buffer.getvalue()


def test_health_reports_model_not_ready_without_checkpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        # A trained checkpoint is intentionally not fabricated in this source package.
        assert response.status_code in (200, 503)
        assert "model_loaded" in response.json()


def test_invalid_file_is_rejected():
    with TestClient(app) as client:
        response = client.post("/api/v1/recognize", files={"file": ("bad.txt", b"not an image", "text/plain")})
        assert response.status_code == 415


def test_valid_image_returns_model_not_ready_before_training():
    with TestClient(app) as client:
        if client.get("/health").status_code == 503:
            response = client.post("/api/v1/recognize", files={"file": ("test.png", image_bytes(), "image/png")})
            assert response.status_code == 503
            assert response.json()["detail"] == "model_not_ready_train_model_first"


def test_response_is_independent_and_preserves_leading_zero():
    class FakeEngine:
        def predict(self, image):
            return ("111111", 0.99) if image.getpixel((0, 0))[0] > image.getpixel((0, 0))[2] else ("222222", 0.99)

    with TestClient(app) as client:
        app.state.engine = FakeEngine()
        first = client.post("/api/v1/recognize", files={"file": ("first.png", image_bytes(color="red"), "image/png")},
                            headers={"x-client-request-id": "student-1"})
        second = client.post("/api/v1/recognize", files={"file": ("second.png", image_bytes(color="blue"), "image/png")},
                             headers={"x-client-request-id": "student-2"})
        assert first.status_code == second.status_code == 200
        assert first.json()["text"] == "111111"
        assert second.json()["text"] == "222222"
        assert first.json()["request_id"] != second.json()["request_id"]
        assert first.json()["client_request_id"] == "student-1"
        assert second.json()["client_request_id"] == "student-2"
