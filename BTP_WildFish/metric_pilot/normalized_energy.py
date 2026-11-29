"""Measure the heat share inside the annotation relative to its area share."""

import numpy as np

from annotations import load_annotations
from pilot_common import (
    METHODS, load_samples, map_path, method_summary,
    read_map, run_cli, save_scores,
)


def run(run_path, samples, annotations):
    masks = annotations.masks
    per_image = []
    for method in METHODS:
        for sample in samples:
            heat = read_map(map_path(run_path, sample.image_id, method))
            mask = masks[sample.image_id]
            area = float(mask.mean())
            total = float(heat.sum(dtype=np.float64))
            share = float(heat[mask].sum(dtype=np.float64) / total) if total else None
            per_image.append(dict(
                image_id=sample.image_id, method=method, region_area_fraction=area, heat_inside_fraction=share,
                normalized_energy=share / area if share is not None else None,
            ))
    summary = method_summary(per_image, "normalized_energy", "mean_normalized_energy")
    save_scores(run_path, "normalized_energy", per_image,
                ("region_area_fraction", "heat_inside_fraction", "normalized_energy"),
                summary, ("n_scored", "mean_normalized_energy"))


def main(args):
    samples = load_samples(args.run)
    run(args.run, samples, load_annotations(args.run, samples))


if __name__ == "__main__":
    run_cli(__doc__, main)
