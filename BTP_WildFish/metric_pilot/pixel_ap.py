"""Rank the pixels inside and outside each annotated region."""

import numpy as np
from sklearn.metrics import average_precision_score

from annotations import load_annotations
from pilot_common import (
    METHODS, load_samples, map_path, method_summary,
    read_map, run_cli, save_scores,
)


def run(run_path, samples, annotations):
    masks = {image_id: mask.ravel() for image_id, mask in annotations.masks.items()}
    pooled_mask = np.concatenate([masks[sample.image_id] for sample in samples])
    per_image, pooled = [], {}
    for method in METHODS:
        maps = []
        for sample in samples:
            heat = read_map(map_path(run_path, sample.image_id, method)).ravel()
            mask = masks[sample.image_id]
            per_image.append(dict(
                image_id=sample.image_id, method=method,
                pixel_ap=float(average_precision_score(mask, heat)),
                region_area_fraction=float(mask.mean()),
            ))
            maps.append(heat)
        pooled[method] = float(average_precision_score(pooled_mask, np.concatenate(maps)))
    summary = method_summary(per_image, "pixel_ap", "mean_pixel_ap")
    for row in summary:
        row["pooled_pixel_ap"] = pooled[row["method"]]
    save_scores(run_path, "pixel_ap", per_image, ("pixel_ap", "region_area_fraction"),
                summary, ("n_scored", "mean_pixel_ap", "pooled_pixel_ap"))


def main(args):
    samples = load_samples(args.run)
    run(args.run, samples, load_annotations(args.run, samples))


if __name__ == "__main__":
    run_cli(__doc__, main)
