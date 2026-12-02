"""
CAM Methods Comparison — replicating Anunandha's baseline study
before extending to underwater species.

Backbone : ResNet50, ImageNet-pretrained  (same as the existing study)
Dataset  : any small folder of sample images (put a few .jpg files in sample_images/)
Methods  : GradCAM, GradCAM++, ScoreCAM, AblationCAM, EigenCAM, LayerCAM, FullGrad
           (mirrors the exact method set compared in the existing lab report)

Install:  pip install grad-cam torch torchvision pandas
"""

import os
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image

from pytorch_grad_cam import (
    GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM,
    EigenCAM, LayerCAM, FullGrad,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from pytorch_grad_cam.metrics.cam_mult_image import CamMultImageConfidenceChange

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_DIR = "sample_images"     # drop a handful of test images here
OUT_DIR = "outputs"
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 1. Backbone -----------------------------------------------------
model = torchvision.models.resnet50(
    weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2
)
model.eval().to(DEVICE)
target_layers = [model.layer4[-1]]   # last conv block, standard choice

# ---- 2. CAM methods to compare ----------------------------------------
CAM_METHODS = {
    "GradCAM": GradCAM,
    "GradCAM++": GradCAMPlusPlus,
    "ScoreCAM": ScoreCAM,
    "AblationCAM": AblationCAM,
    "EigenCAM": EigenCAM,
    "LayerCAM": LayerCAM,
    "FullGrad": FullGrad,
}


def load_image(path):
    rgb_img = Image.open(path).convert("RGB").resize((224, 224))
    rgb_img_np = np.array(rgb_img).astype(np.float32) / 255.0
    input_tensor = preprocess_image(
        rgb_img_np, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    ).to(DEVICE)
    return rgb_img_np, input_tensor


# ---- 3. Run comparison across every image x every method --------------
records = []
confidence_metric = CamMultImageConfidenceChange()

image_files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
if not image_files:
    print(f"No images found in ./{IMG_DIR}/ — add a few .jpg files and re-run.")

for fname in image_files:
    rgb_img, input_tensor = load_image(os.path.join(IMG_DIR, fname))

    with torch.no_grad():
        output = model(input_tensor)
        pred_class = int(output.argmax(dim=1).item())
        confidence = float(torch.softmax(output, dim=1)[0, pred_class].item())

    targets = [ClassifierOutputTarget(pred_class)]

    for method_name, CAMClass in CAM_METHODS.items():
        try:
            with CAMClass(model=model, target_layers=target_layers) as cam:
                grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
                visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

                out_path = os.path.join(OUT_DIR, f"{os.path.splitext(fname)[0]}_{method_name}.png")
                Image.fromarray(visualization).save(out_path)

                score_change = confidence_metric(
                    input_tensor, [grayscale_cam], targets, model
                )

                records.append({
                    "image": fname,
                    "method": method_name,
                    "predicted_class_idx": pred_class,
                    "base_confidence": confidence,
                    "confidence_change": float(score_change[0]),
                })
        except Exception as e:
            # some methods (e.g. AblationCAM) are slow / can fail on odd layer shapes
            print(f"[skip] {method_name} on {fname}: {e}")

# ---- 4. Save the comparison table --------------------------------------
df = pd.DataFrame(records)
df.to_csv("cam_comparison_results.csv", index=False)
print(df)
print("\nHeatmap overlays saved in ./outputs/, table saved as cam_comparison_results.csv")
