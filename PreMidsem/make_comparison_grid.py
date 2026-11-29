"""
Stitches the per-method heatmap overlays produced by cam_comparison.py into a
single labeled grid image per input image — ready to drop straight into a
presentation slide (no manual screenshotting needed).

Run this AFTER cam_comparison.py has finished and populated ./outputs/.

Usage:
    python make_comparison_grid.py

Reads:  ./outputs/<image>_<Method>.png   (written by cam_comparison.py)
Writes: ./comparison_grid_<image>.png    (one grid per original input image)
"""

import os
import re
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "outputs"
GRID_COLS = 4
CELL_SIZE = 260          # each heatmap is resized to CELL_SIZE x CELL_SIZE
LABEL_H = 32             # strip under each cell for the method name
PADDING = 10

METHOD_ORDER = [
    "GradCAM", "GradCAM++", "ScoreCAM", "AblationCAM",
    "EigenCAM", "LayerCAM", "FullGrad",
]


def load_font(size=16):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def group_outputs_by_image():
    groups = defaultdict(dict)
    if not os.path.isdir(OUT_DIR):
        return groups
    for fname in os.listdir(OUT_DIR):
        if not fname.lower().endswith(".png"):
            continue
        # filenames are "<image_stem>_<Method>.png"
        matched = None
        for m in METHOD_ORDER:
            suffix = f"_{m}.png"
            if fname.endswith(suffix):
                matched = m
                image_stem = fname[: -len(suffix)]
                break
        if matched:
            groups[image_stem][matched] = os.path.join(OUT_DIR, fname)
    return groups


def build_grid(image_stem, method_paths):
    methods = [m for m in METHOD_ORDER if m in method_paths]
    if not methods:
        return None

    cols = min(GRID_COLS, len(methods))
    rows = (len(methods) + cols - 1) // cols

    grid_w = cols * CELL_SIZE + (cols + 1) * PADDING
    grid_h = rows * (CELL_SIZE + LABEL_H) + (rows + 1) * PADDING + 40

    canvas = Image.new("RGB", (grid_w, grid_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(20)
    label_font = load_font(15)

    draw.text((PADDING, 8), f"CAM Method Comparison \u2014 {image_stem}", fill="black", font=title_font)

    for idx, method in enumerate(methods):
        r, c = divmod(idx, cols)
        x = PADDING + c * (CELL_SIZE + PADDING)
        y = 40 + PADDING + r * (CELL_SIZE + LABEL_H + PADDING)

        img = Image.open(method_paths[method]).convert("RGB").resize((CELL_SIZE, CELL_SIZE))
        canvas.paste(img, (x, y))

        bbox = draw.textbbox((0, 0), method, font=label_font)
        tw = bbox[2] - bbox[0]
        draw.text((x + (CELL_SIZE - tw) / 2, y + CELL_SIZE + 6), method, fill="black", font=label_font)

    return canvas


def main():
    groups = group_outputs_by_image()
    if not groups:
        print(f"No method outputs found in ./{OUT_DIR}/ \u2014 run cam_comparison.py first.")
        return

    for image_stem, method_paths in groups.items():
        grid = build_grid(image_stem, method_paths)
        if grid is None:
            continue
        out_path = f"comparison_grid_{image_stem}.png"
        grid.save(out_path)
        print(f"Saved {out_path}  ({len(method_paths)} methods)")


if __name__ == "__main__":
    main()
