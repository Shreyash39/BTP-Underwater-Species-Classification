"""Save one scored heatmap grid per photo and a combined summary table."""

from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

from annotations import load_annotations
from generate_heatmaps import read_predictions
from pilot_common import METHODS, load_samples, map_path, read_csv, read_map, run_cli, write_csv


RESULT_COLUMNS = {
    "pixel_ap": ("pixel_ap", "mean_pixel_ap"),
    "maxboxacc_v2": ("box_hits", "maxboxacc_v2"),
    "normalized_energy": ("normalized_energy", "mean_normalized_energy"),
    "road_drop": ("road_drop", "mean_road_drop"),
}


def load_results(run_path, samples, include_rotated):
    expected = {(sample.image_id, method) for sample in samples for method in METHODS}
    scores, summaries = {}, {}
    for metric, (image_field, summary_field) in RESULT_COLUMNS.items():
        folder = run_path / "metrics" / metric
        rotated = include_rotated and metric == "maxboxacc_v2"
        image_fields = (image_field, "rotated_box_hits") if rotated else (image_field,)
        summary_fields = (summary_field, "rotated_box_accuracy") if rotated else (summary_field,)
        per_image = read_csv(folder / "per_image.csv", ("image_id", "method", *image_fields))
        rows = {(row["image_id"], row["method"]): row[image_field] for row in per_image}
        if set(rows) != expected or len(per_image) != len(expected):
            raise ValueError(f"{metric} scores do not cover the same images and nine methods.")
        scores[metric] = rows
        if rotated:
            scores["rotated"] = {(row["image_id"], row["method"]): row["rotated_box_hits"] for row in per_image}
        overview = read_csv(folder / "summary.csv", ("method", "n_images", *summary_fields))
        if (len(overview) != len(METHODS) or {row["method"] for row in overview} != set(METHODS)
                or any(int(row["n_images"]) != len(samples) for row in overview)):
            raise ValueError(f"{metric} summary does not match the run.")
        summaries[metric] = {row["method"]: row for row in overview}
    return scores, summaries


def make_grid(run_path, path, sample, annotations, prediction, scores):
    with Image.open(sample.preview) as image:
        rgb = np.asarray(image, dtype=np.float32) / 255.0
    cmap = plt.get_cmap("turbo")
    fig, axes = plt.subplots(2, 5, figsize=(17, 8.6))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.16, top=0.805, wspace=0.13, hspace=0.39)
    fig.suptitle(fill(f"{sample.image_id}  ·  {sample.source_name}", width=100), fontsize=19, y=0.99)
    probability = float(prediction["original_probability"])
    subtitle = f"ResNet18 ImageNet prediction  ·  {prediction['predicted_imagenet_class']} ({probability:.3f})"
    fig.text(0.5, 0.93, fill(f"{subtitle}    ·    Annotated region  ·  {annotations.target}", width=135),
             ha="center", va="top", fontsize=13)
    flat = axes.ravel()
    try:
        flat[0].imshow(rgb)
        flat[0].set_title("Input image\nCyan outline · pink slanted box" if annotations.rotated
                          else "Input image\nYellow outline = annotation", fontsize=12)
        for axis, (method, label) in zip(flat[1:], METHODS.items()):
            heat = read_map(map_path(run_path, sample.image_id, method))
            axis.imshow(0.48 * rgb + 0.52 * cmap(heat)[..., :3])
            key = sample.image_id, method
            energy = scores["normalized_energy"][key]
            energy_label = f"{float(energy):.2f}×" if energy else "N/A"
            box_label = f"Box {scores['maxboxacc_v2'][key]}/3"
            if "rotated" in scores:
                box_label += f"   ·   Slant {scores['rotated'][key]}/3"
            axis.set_title(
                f"{label}\n{box_label}\nAP {float(scores['pixel_ap'][key]):.3f}   ·   "
                f"Energy {energy_label}\nROAD {float(scores['road_drop'][key]):+.3f}",
                fontsize=11.8, linespacing=1.25,
            )
        for axis in flat:
            if annotations.rotated:
                for points in annotations.outlines[sample.image_id]:
                    axis.add_patch(Polygon(points - 0.5, fill=False, edgecolor="#4dffff", linewidth=1.6))
                for points in annotations.rotated[sample.image_id]:
                    axis.add_patch(Polygon(points - 0.5, fill=False, edgecolor="#ff80c8",
                                           linewidth=1.4, linestyle="--"))
            else:
                for x0, y0, x1, y1 in annotations.boxes[sample.image_id]:
                    axis.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                             edgecolor="#fff32b", linewidth=1.5, fill=False))
            axis.set_axis_off()
        bar_axis = fig.add_axes((0.389, 0.095, 0.222, 0.023))
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
                           cax=bar_axis, orientation="horizontal", ticks=(0, 0.5, 1))
        bar.set_label("Normalized heat", labelpad=2)
        legend = ("AP = mask-based Pixel AP   ·   Box / Slant = axis-aligned / rotated hits at IoU 0.30 / 0.50 / 0.70"
                  if annotations.rotated else "AP = box-based Pixel AP   ·   Box = hits at IoU 0.30 / 0.50 / 0.70")
        fig.text(0.5, 0.026, legend + "   ·   Energy = normalized energy   ·   ROAD = relative ROAD-drop",
                 ha="center", fontsize=11)
        fig.savefig(path, dpi=150, facecolor="white")
    finally:
        plt.close(fig)


def run(run_path, samples, annotations):
    predictions = read_predictions(run_path, samples)
    scores, summaries = load_results(run_path, samples, bool(annotations.rotated))
    overview = []
    for method, label in METHODS.items():
        row = dict(method=label, n_images=len(samples))
        for metric, (_, field) in RESULT_COLUMNS.items():
            row[field] = summaries[metric][method][field]
        if annotations.rotated:
            row["rotated_box_accuracy"] = summaries["maxboxacc_v2"][method]["rotated_box_accuracy"]
        row["n_energy_scored"] = summaries["normalized_energy"][method]["n_scored"]
        overview.append(row)
    metrics = [fields[1] for fields in RESULT_COLUMNS.values()]
    if annotations.rotated:
        metrics.insert(2, "rotated_box_accuracy")
    write_csv(run_path / "summary.csv", overview, ("method", "n_images", *metrics, "n_energy_scored"))

    grids = run_path / "grids"
    grids.mkdir(exist_ok=True)
    for sample in samples:
        make_grid(run_path, grids / f"{sample.image_id}.png", sample, annotations, predictions[sample.image_id], scores)
    print(f"Saved {len(samples)} comparison grids and the combined summary in {run_path}", flush=True)


def main(args):
    samples = load_samples(args.run)
    run(args.run, samples, load_annotations(args.run, samples))


if __name__ == "__main__":
    run_cli(__doc__, main)
