import argparse, csv, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset_generator.synthetic import render_sample

p = argparse.ArgumentParser(description="Create labelled synthetic preview images")
p.add_argument("--count", type=int, default=20)
p.add_argument("--output", type=Path, default=ROOT / "artifacts" / "preview")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
if a.count <= 0: p.error("--count must be positive")
a.output.mkdir(parents=True, exist_ok=True)
with (a.output / "labels.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f); writer.writerow(["filename", "label"])
    for i in range(a.count):
        image, label = render_sample(seed=a.seed + i)
        name = f"sample_{i+1:05d}.png"
        image.save(a.output / name)
        writer.writerow([name, label])
print(f"Generated {a.count} labelled samples in {a.output}")
