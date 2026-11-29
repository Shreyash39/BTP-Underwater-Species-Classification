"""Recompute relative-confidence ROAD-drop on the shared heatmaps."""

import json
from pathlib import Path

import numpy as np

from generate_heatmaps import read_predictions
from model_io import load_project_module, load_runtime
from pilot_common import (
    METHODS, SEED, file_digest, load_samples, map_path, method_summary, read_map,
    run_cli, save_scores, write_csv, write_json,
)


REMOVAL_PERCENTAGES = (20, 40, 60, 80)


def run(run_path, runtime, samples, project_root):
    source = load_project_module(project_root, "road_drop_experiment")
    predictions = read_predictions(run_path, samples)
    output = run_path / "metrics" / "road_drop"
    setup = {
        "model": "torchvision ResNet18 IMAGENET1K_V1",
        "probability": "Original top-1 ImageNet target, held fixed in all forward passes",
        "formula": "Mean over k of (p_LeRF(k) - p_MoRF(k)) / max(p_original, 1e-8)",
        "removal_percentages": list(REMOVAL_PERCENTAGES),
        "imputation": "Linear imputation in normalized input space, then independent Gaussian noise (std 0.01)",
        "base_seed": SEED,
        "device": str(runtime.device),
        "torch": str(runtime.torch.__version__),
        "source_sha256": file_digest(Path(source.__file__)),
    }
    per_image, curve = [], []
    for index, sample in enumerate(samples):
        cls = int(predictions[sample.image_id]["class_index"])
        x = runtime.input_tensor(sample)
        p0 = float(runtime.probabilities(x)[cls])
        seed = SEED + 1000 * index  # Match the pilot's seeding convention across methods.
        for method in METHODS:
            path = map_path(run_path, sample.image_id, method)
            heat = read_map(path)
            checkpoint = output / "checkpoints" / f"{sample.image_id}__{method}.json"
            config = dict(setup, input_sha256=sample.preview_sha256, heatmap_sha256=file_digest(path),
                          class_index=cls, original_probability=p0, image_seed=seed)
            saved = json.loads(checkpoint.read_text()) if checkpoint.is_file() else {}
            if saved.get("settings") == config:
                rows = saved["rows"]
            else:
                print(f"ROAD-drop {sample.image_id} · {METHODS[method]}", flush=True)
                rows, _ = source.road_drop(
                    runtime.model, x[0].numpy(), heat, cls, p0, REMOVAL_PERCENTAGES,
                    runtime.device, seed,
                )
                if not all(np.isfinite(list(row.values())).all() for row in rows):
                    raise ValueError(f"Non-finite ROAD-drop score for {sample.image_id} / {method}.")
                write_json(checkpoint, dict(settings=config, rows=rows))
            curve.extend(dict(image_id=sample.image_id, method=method, **row) for row in rows)
            per_image.append(dict(
                image_id=sample.image_id, method=method,
                road_drop=float(np.mean([row["gap"] for row in rows])),
                original_probability=p0,
            ))
    summary = method_summary(per_image, "road_drop", "mean_road_drop")
    save_scores(run_path, "road_drop", per_image, ("road_drop", "original_probability"),
                summary, ("n_scored", "mean_road_drop"))
    write_csv(output / "removal_curve.csv", curve, (
        "image_id", "method", "k", "p0", "p_morf", "p_lerf", "drop_morf", "drop_lerf", "gap",
    ))
    write_json(output / "setup.json", setup)


def main(args):
    samples = load_samples(args.run)
    run(args.run, load_runtime(args.project_root, args.device), samples, args.project_root)


if __name__ == "__main__":
    run_cli(__doc__, main, model=True)
