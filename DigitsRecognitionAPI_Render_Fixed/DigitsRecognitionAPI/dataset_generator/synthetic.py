"""Synthetic six-digit image generator for datasets you own or are authorized to use."""
from __future__ import annotations
import random
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

WIDTH, HEIGHT = 202, 101
PALETTE = ["#1736ad", "#c72b2b", "#279447", "#d99b21", "#7b3442", "#202020", "#286aab"]


def _font_paths():
    roots = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/lato"),
             Path("/usr/share/fonts/opentype/inter")]
    paths = []
    for root in roots:
        if root.exists():
            paths.extend(root.rglob("*.ttf"))
            paths.extend(root.rglob("*.otf"))
    return [p for p in paths if p.is_file()]


_FONT_PATHS = _font_paths()


def _font(size: int, rng: random.Random):
    if _FONT_PATHS:
        try:
            return ImageFont.truetype(str(rng.choice(_FONT_PATHS)), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_sample(label: Optional[str] = None, seed: Optional[int] = None,
                  width: int = WIDTH, height: int = HEIGHT) -> tuple[Image.Image, str]:
    """Return an RGB image and its six-character ground-truth label."""
    rng = random.Random(seed)
    label = label if label is not None else "".join(str(rng.randrange(10)) for _ in range(6))
    if len(label) != 6 or not label.isdigit() or any(c not in "0123456789" for c in label):
        raise ValueError("label must contain exactly six ASCII digits")

    base = rng.choice([(247, 244, 232), (244, 245, 248), (250, 247, 239), (239, 242, 239)])
    arr = np.empty((height, width, 3), dtype=np.uint8)
    noise = np.random.default_rng(seed).normal(0, rng.uniform(1.5, 5.0), (height, width, 1))
    base_arr = np.array(base, dtype=np.float32).reshape(1, 1, 3)
    arr[:] = np.clip(base_arr + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr, "RGB")
    draw = ImageDraw.Draw(image)

    # Background speckles and faint thin lines; kept as a controllable augmentation.
    for _ in range(rng.randint(450, 1100)):
        x, y = rng.randrange(width), rng.randrange(height)
        c = rng.choice([(60, 67, 93), (120, 110, 90), (145, 130, 110), (35, 44, 80)])
        radius = rng.choice([0, 0, 0, 1])
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=c)
    for _ in range(rng.randint(2, 6)):
        p1 = (rng.randrange(width), rng.randrange(height))
        p2 = (rng.randrange(width), rng.randrange(height))
        draw.line((p1, p2), fill=rng.choice([(115, 115, 115), (160, 150, 135), (90, 100, 125)]),
                  width=rng.choice([1, 1, 2]))

    # Six horizontal reading zones with jitter. Avoids fixed, perfectly aligned glyphs.
    zone = width / 6
    for i, char in enumerate(label):
        size = rng.randint(27, 44)
        font = _font(size, rng)
        layer = Image.new("RGBA", (70, 65), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        color = rng.choice(PALETTE)
        bbox = ld.textbbox((0, 0), char, font=font, stroke_width=0)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        # Glyph is centered in its zone but vertically and horizontally jittered.
        tx = max(0, (70 - tw) // 2 - bbox[0] + rng.randint(-5, 5))
        ty = max(0, (65 - th) // 2 - bbox[1] + rng.randint(-7, 7))
        ld.text((tx, ty), char, font=font, fill=color)
        layer = layer.rotate(rng.uniform(-15, 15), resample=Image.Resampling.BICUBIC, expand=False)
        cx = int((i + 0.5) * zone + rng.uniform(-5, 5))
        cy = int(height * 0.52 + rng.uniform(-12, 12))
        image.alpha_composite(layer, (cx - 35, cy - 32)) if image.mode == "RGBA" else image.paste(layer, (cx - 35, cy - 32), layer)

    # Foreground speckles and crossing strokes create realistic overlap with glyphs.
    for _ in range(rng.randint(25, 85)):
        x, y = rng.randrange(width), rng.randrange(height)
        c = rng.choice([(95, 98, 115), (125, 111, 101), (160, 145, 130)])
        draw.point((x, y), fill=c)
    for _ in range(rng.randint(1, 3)):
        p1 = (rng.randrange(width), rng.randrange(height))
        p2 = (rng.randrange(width), rng.randrange(height))
        draw.line((p1, p2), fill=rng.choice([(130, 130, 135), (170, 155, 140)]), width=1)

    # Slight sensor blur is sampled sparingly.
    if rng.random() < 0.18:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.15, 0.55)))
    return image.convert("RGB"), label
