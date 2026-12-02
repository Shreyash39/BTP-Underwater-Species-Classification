"""Reproduce the two model-independent pixel AP controls in the final report."""
import csv
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import average_precision_score

from annotations import load_annotations
from model_io import load_project_module
from pilot_common import load_samples


def main():
    project = Path(__file__).resolve().parents[1]
    run = project / "results" / "final_metric_pilot_corrected"
    annotations = load_annotations(run, load_samples(run))
    gaussian = load_project_module(project, "cam_experiment").control_map("center_blob", 42)
    writer = csv.writer(sys.stdout)
    writer.writerow(["image_id", "centre_gaussian_pixel_ap", "uniform_pixel_ap"])
    centre_scores, uniform_scores = [], []
    for image_id, mask in annotations.masks.items():
        centre = average_precision_score(mask.ravel(), gaussian.ravel())
        uniform = average_precision_score(mask.ravel(), np.ones(mask.size))
        writer.writerow([image_id, centre, uniform])
        centre_scores.append(centre)
        uniform_scores.append(uniform)
    writer.writerow(["mean", mean(centre_scores), mean(uniform_scores)])


if __name__ == "__main__":
    main()
