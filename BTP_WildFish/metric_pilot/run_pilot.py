"""Run the four metrics and render the comparison grids."""

import generate_heatmaps
import make_comparison_grids
import maxboxacc_v2
import normalized_energy
import pixel_ap
import road_drop
from annotations import load_annotations
from model_io import load_runtime
from pilot_common import METHODS, atomic_write, file_digest, load_samples, run_cli, write_json


def main(args):
    samples = load_samples(args.run)
    labels = load_annotations(args.run, samples, args.annotations)
    annotation_file = labels.path
    if args.annotations is not None:
        annotation_file = args.run / "annotations.json"
        if annotation_file.resolve() != labels.path.resolve():
            contents = labels.path.read_bytes()
            atomic_write(annotation_file, lambda file: file.write(contents))
            print(f"Imported annotations into {annotation_file}", flush=True)
    manifest = {
        "sample_type": "user-selected WildFish pilot",
        "n_images": len(samples),
        "annotation_target": labels.target,
        "annotations_file": annotation_file.name,
        "annotations_sha256": file_digest(annotation_file),
        "spatial_regions": "Freehand outlines and rotated reference rectangles" if labels.rotated else "Axis-aligned boxes",
        "methods": list(METHODS.values()),
        "heatmap_settings": "cam_setup.json",
        "road_settings": "metrics/road_drop/setup.json",
    }
    write_json(args.run / "run_info.json", dict(manifest, status="running"))
    runtime = load_runtime(args.project_root, args.device)
    generate_heatmaps.run(args.run, runtime, samples)
    pixel_ap.run(args.run, samples, labels)
    maxboxacc_v2.run(args.run, samples, labels)
    normalized_energy.run(args.run, samples, labels)
    road_drop.run(args.run, runtime, samples, args.project_root)
    make_comparison_grids.run(args.run, samples, labels)
    write_json(args.run / "run_info.json", dict(manifest, status="complete"))


if __name__ == "__main__":
    run_cli(__doc__, main, model=True, annotation_import=True)
