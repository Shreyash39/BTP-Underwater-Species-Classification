"""Shared inputs and outputs for the WildFish evaluation."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


IMAGE_SIZE = 224
METHODS = {
    "guided_backprop": "Guided Backprop",
    "cam": "CAM",
    "gradcam": "Grad-CAM",
    "gradcam++": "Grad-CAM++",
    "ablationcam": "Ablation-CAM",
    "eigencam": "Eigen-CAM",
    "fullgrad": "FullGrad",
    "layercam": "LayerCAM",
    "scorecam": "Score-CAM",
}
DEFAULT_RUN = Path("results/final_metric_pilot")
DEFAULT_PROJECT = Path(__file__).resolve().parent.parent
DEVICE_CHOICES = ("auto", "cpu", "mps", "cuda")
SEED = 42
SAMPLE_FIELDS = ("image_id", "source_name", "source_sha256", "preview_sha256")
BOX_FIELDS = ("x0", "y0", "x1", "y1")


@dataclass(frozen=True)
class Sample:
    image_id: str
    source_name: str
    preview: Path
    preview_sha256: str


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_csv(path, columns):
    if not path.is_file():
        raise ValueError(f"Missing {path}. See RUN_GUIDE.txt for the preceding step.")
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns {', '.join(sorted(missing))}.")
        return list(reader)


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w+b", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as file:
        temp = Path(file.name)
        try:
            write(file)
            file.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_csv(path, rows, columns):
    from io import StringIO

    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, lambda file: file.write(text.getvalue().encode("utf-8")))


def write_json(path, data):
    atomic_write(path, lambda file: file.write(json.dumps(data, indent=2).encode("utf-8")))


def load_samples(run):
    rows = read_csv(run / "sample.csv", SAMPLE_FIELDS)
    if not rows:
        raise ValueError("sample.csv is empty. Start by preparing the selected photos.")
    samples = []
    for index, row in enumerate(rows, start=1):
        image_id = row["image_id"]
        if image_id != f"image_{index:02d}":
            raise ValueError(f"Unexpected image ID {image_id}; use the sample.csv from preparation.")
        preview = run / "inputs" / f"{image_id}.png"
        if not preview.is_file() or file_digest(preview) != row["preview_sha256"]:
            raise ValueError(f"Missing or changed model input {preview}. Prepare a new run.")
        samples.append(Sample(image_id, row["source_name"], preview, row["preview_sha256"]))
    return samples


def load_boxes(run, samples):
    path = run / "annotations.csv"
    rows = read_csv(path, ("image_id", "run_id", "target", *BOX_FIELDS))
    known = {sample.image_id for sample in samples}
    run_id = file_digest(run / "sample.csv")
    target_names = set()
    boxes = {}
    for line, row in enumerate(rows, start=2):
        image_id = row["image_id"]
        if image_id not in known or row["run_id"] != run_id:
            raise ValueError(f"{path}:{line} does not match this run's selected photos.")
        target_names.add((row["target"] or "").strip())
        try:
            x0, y0, x1, y1 = (int(row[key]) for key in BOX_FIELDS)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line} needs four integer box coordinates.") from exc
        if not (0 <= x0 < x1 <= IMAGE_SIZE and 0 <= y0 < y1 <= IMAGE_SIZE):
            raise ValueError(f"{path}:{line} is outside the 224 × 224 input or has zero area.")
        box = (x0, y0, x1, y1)
        image_boxes = boxes.setdefault(image_id, [])
        if box not in image_boxes:
            image_boxes.append(box)
    missing = [sample.image_id for sample in samples if sample.image_id not in boxes]
    if missing:
        raise ValueError("Draw at least one box on each selected photo. Missing " + ", ".join(missing))
    if len(target_names) != 1 or "" in target_names:
        raise ValueError("Use one nonempty description of the annotation target throughout the run.")
    return boxes, target_names.pop()


def box_mask(boxes):
    mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def map_path(run, image_id, method):
    return run / "heatmaps" / f"{image_id}__{method}.npy"


def read_map(path):
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run generate_heatmaps.py first.")
    heat = np.load(path, allow_pickle=False)
    if (heat.shape != (IMAGE_SIZE, IMAGE_SIZE) or heat.dtype != np.float32
            or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1):
        raise ValueError(f"Invalid float32 heatmap in [0, 1] at {path}.")
    return heat


def save_scores(run, metric, per_image, image_columns, summary, summary_columns):
    folder = run / "metrics" / metric
    write_csv(folder / "per_image.csv", per_image, ("image_id", "method", *image_columns))
    write_csv(folder / "summary.csv", summary, ("method", "n_images", *summary_columns))
    print(f"Saved {metric} scores in {folder}", flush=True)


def method_summary(rows, field, summary_field=None):
    summary = []
    for method in METHODS:
        selected = [row[field] for row in rows if row["method"] == method]
        valid = [value for value in selected if value is not None]
        summary.append({
            "method": method,
            "n_images": len(selected),
            "n_scored": len(valid),
            summary_field or field: float(np.mean(valid)) if valid else None,
        })
    return summary


def run_cli(description, action, *, model=False, annotation_import=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help=f"Run folder (default: {DEFAULT_RUN})")
    if model:
        parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT,
                            help="BTP_WildFish folder with the existing CAM and ROAD code")
        parser.add_argument("--device", choices=DEVICE_CHOICES, default="cpu")
    if annotation_import:
        parser.add_argument("--annotations", type=Path,
                            help="Import the downloaded annotation JSON into this run before scoring")
    args = parser.parse_args()
    try:
        action(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Pilot stopped: {exc}\n")
