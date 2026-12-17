"""Create reproducibly blinded native-size comparisons from evaluation outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    order = np.random.default_rng(341).permutation(len(args.evaluations))
    key = {chr(65 + i): str(args.evaluations[index]) for i, index in enumerate(order)}
    (args.output / "answer-key.json").write_text(json.dumps(key, indent=2))
    for category in ("cat", "dog", "wild"):
        grid = Image.new("RGB", (8 * 128, len(order) * (4 * 128 + 22)), "white")
        draw = ImageDraw.Draw(grid)
        for row, index in enumerate(order):
            top = row * (4 * 128 + 22)
            draw.text((4, top + 4), chr(65 + row), fill="black")
            for i in range(32):
                path = args.evaluations[index] / "candidate128" / category / f"{i:03}.png"
                with Image.open(path) as image:
                    if image.size != (128, 128):
                        raise ValueError(f"Unexpected native resolution in {path}")
                    grid.paste(image, (i % 8 * 128, top + 22 + i // 8 * 128))
        grid.save(args.output / f"blind-{category}.png")


if __name__ == "__main__":
    main()
