from io import BytesIO
from PIL import Image, UnidentifiedImageError
import numpy as np
import torch

INPUT_HEIGHT, INPUT_WIDTH = 64, 192
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
Image.MAX_IMAGE_PIXELS = 4_000_000


class InvalidImage(ValueError):
    pass


def decode_image(data: bytes, max_width: int, max_height: int) -> Image.Image:
    if not data:
        raise InvalidImage("empty_file")
    try:
        with Image.open(BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise InvalidImage("unsupported_image_format")
            width, height = probe.size
            if width < 10 or height < 10 or width > max_width or height > max_height:
                raise InvalidImage("invalid_image_dimensions")
            probe.verify()
        with Image.open(BytesIO(data)) as image:
            image.load()
            return image.convert("RGB")
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImage("invalid_or_corrupt_image") from exc


def preprocess(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    scale = min(INPUT_WIDTH / image.width, INPUT_HEIGHT / image.height)
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(new_size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (INPUT_WIDTH, INPUT_HEIGHT), (248, 247, 242))
    canvas.paste(image, ((INPUT_WIDTH - new_size[0]) // 2, (INPUT_HEIGHT - new_size[1]) // 2))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
