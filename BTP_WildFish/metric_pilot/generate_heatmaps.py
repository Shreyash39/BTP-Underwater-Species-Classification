"""Generate one shared set of maps for the nine PPT methods."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from model_io import load_runtime
from pilot_common import (
    IMAGE_SIZE, METHODS, SEED, atomic_write, file_digest, load_samples, map_path,
    read_csv, read_map, run_cli, write_csv, write_json,
)


PREDICTION_FIELDS = ("image_id", "class_index", "predicted_imagenet_class", "original_probability")


def read_predictions(run, samples):
    rows = read_csv(run / "predictions.csv", PREDICTION_FIELDS)
    if [row["image_id"] for row in rows] != [sample.image_id for sample in samples]:
        raise ValueError("predictions.csv does not match this run's selected images.")
    return {row["image_id"]: row for row in rows}


def run(run_path, runtime, samples):
    setup_path = run_path / "cam_setup.json"
    settings = {
        "sample_manifest_sha256": file_digest(run_path / "sample.csv"),
        "model": "torchvision ResNet18 IMAGENET1K_V1",
        "target": "top-1 ImageNet class on the original image; Eigen-CAM is class-agnostic",
        "input": "224 × 224 RGB, bilinear resize, ImageNet normalization",
        "map_postprocessing": "Existing WildFish method implementations with float32 maps in [0, 1]",
        "methods": list(METHODS),
        "layers": "layer4[-1] for Grad-CAM, Grad-CAM++, Ablation-CAM, Eigen-CAM, LayerCAM and Score-CAM; original CAM uses the layer4 output; FullGrad uses bias layers; Guided Backprop uses input gradients",
        "seed": SEED,
        "device": str(runtime.device),
        "guided_backprop_device": "cpu",
        "torch": runtime.torch.__version__,
        "torchvision": version("torchvision"),
        "grad_cam": version("grad-cam"),
        "cam_source_sha256": file_digest(Path(runtime.source.__file__)),
    }
    maps_exist = any((run_path / "heatmaps").glob("*.npy"))
    if maps_exist:
        if not setup_path.is_file() or json.loads(setup_path.read_text()) != settings:
            raise ValueError("Existing maps use a different setup. See the guide for changing devices.")
        predictions = read_predictions(run_path, samples)
    else:
        predictions = {}
        for sample in samples:
            probability = runtime.probabilities(runtime.input_tensor(sample))
            cls = int(probability.argmax())
            predictions[sample.image_id] = dict(
                image_id=sample.image_id, class_index=cls,
                predicted_imagenet_class=runtime.names[cls], original_probability=float(probability[cls]),
            )
        write_csv(run_path / "predictions.csv", predictions.values(), PREDICTION_FIELDS)
        write_json(setup_path, settings)

    tensors = {sample.image_id: runtime.input_tensor(sample) for sample in samples}
    for method in METHODS:
        pending = []
        for sample in samples:
            path = map_path(run_path, sample.image_id, method)
            if path.is_file():
                read_map(path)
            else:
                pending.append(sample)
        if not pending:
            continue
        engine = runtime.source.build_cam(method, runtime.model, runtime.model_cpu)
        try:
            for sample in pending:
                data = dict(x=tensors[sample.image_id], cls=int(predictions[sample.image_id]["class_index"]))
                print(f"Generating {METHODS[method]} for {sample.image_id}", flush=True)
                heat = runtime.source.compute_map(method, engine, data, runtime.device, SEED)
                if heat.shape != (IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(heat).all():
                    raise ValueError(f"{METHODS[method]} returned an invalid map for {sample.image_id}.")
                path = map_path(run_path, sample.image_id, method)
                atomic_write(path, lambda file: np.save(file, heat.astype(np.float32)))
        finally:
            if hasattr(engine, "release"):
                engine.release()
            elif hasattr(engine, "activations_and_grads"):
                engine.activations_and_grads.release()
    print(f"Ready: {len(samples) * len(METHODS)} maps in {run_path / 'heatmaps'}", flush=True)


def main(args):
    samples = load_samples(args.run)
    run(args.run, load_runtime(args.project_root, args.device), samples)


if __name__ == "__main__":
    run_cli(__doc__, main, model=True)
