"""Reuse the existing WildFish model and attribution routines."""

import copy
import importlib.util
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image

from pilot_common import SEED


def load_project_module(root, name):
    file = root / f"{name}.py"
    if not file.is_file():
        raise ValueError(f"Missing {file}. Place metric_pilot directly inside BTP_WildFish.")
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


@dataclass
class Runtime:
    source: object
    model: object
    model_cpu: object
    names: list
    device: object

    @property
    def torch(self):
        return self.source.torch

    def input_tensor(self, sample):
        with Image.open(sample.preview) as image:
            rgb = np.array(image, dtype=np.float32) / 255.0
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()
        return self.source.normalise(tensor)

    def probabilities(self, x):
        with self.torch.no_grad():
            logits = self.model(x.to(self.device))
            return logits.softmax(dim=1)[0].cpu()


def load_runtime(project_root, device_name):
    source = load_project_module(project_root, "cam_experiment")
    source.import_heavy()
    torch = source.torch
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = source.pick_device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use --device cpu.")
    model, names, _, _, _ = source.load_model(None)
    cpu = model if device.type == "cpu" else copy.deepcopy(model)
    return Runtime(source, model.to(device), cpu, names, device)
