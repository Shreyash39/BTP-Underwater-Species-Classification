#!/usr/bin/env python3
"""
cam_experiment.py   (ResNet18 version)
======================================
Compare saliency / CAM methods on WildFish163 images, all on the SAME ResNet18 backbone.
No training happens here: the model is only used for inference + explanation.

Methods : CAM, Guided Backprop, Grad-CAM, Grad-CAM++, LayerCAM, Score-CAM, Ablation-CAM,
          Eigen-CAM, FullGrad   (+ two control maps: random, centre blob)
Metrics : 1. Confidence Change = p(class | image x heatmap) - p(class | image)   (higher = better)
          2. ROAD (Combined, pytorch-grad-cam)                                    (higher = better)
The class explained is the model's own top-1 prediction.

  python cam_experiment.py --root "/path/to/WildFish163" --check
  python cam_experiment.py --root "/path/to/WildFish163" --n-images 1
  python cam_experiment.py --root "/path/to/WildFish163" --n-images 40 --ckpt resnet18_wildfish.pth
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # must be set before torch is imported

import argparse
import copy
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_EXT = {".jpg", ".jpeg", ".png"}

ALL_METHODS = ["cam", "guided_backprop", "gradcam", "gradcam++", "layercam",
               "scorecam", "ablationcam", "eigencam", "fullgrad"]
CONTROLS = ["random_map", "center_blob"]
LABEL = {
    "cam": "CAM", "guided_backprop": "Guided Backprop", "gradcam": "Grad-CAM",
    "gradcam++": "Grad-CAM++", "layercam": "LayerCAM", "layercam_multi": "LayerCAM (4 layers)",
    "scorecam": "Score-CAM", "ablationcam": "Ablation-CAM", "eigencam": "Eigen-CAM",
    "fullgrad": "FullGrad",
    "random_map": "Random map (control)", "center_blob": "Centre blob (control)",
}


# ----------------------------------------------------------------------------- dataset helpers
def class_table(root: Path):
    f = root / "class_table_filled.csv"
    if f.exists():
        return pd.read_csv(f).set_index("scientific_name")["common_name_en"].to_dict()
    return {}


def disk_classes(root: Path):
    """The class folders really present (alphabetical = the usual ImageFolder class order)."""
    d = root / "images" / "train"
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def scan_split(root: Path, split: str) -> pd.DataFrame:
    """List the images that are REALLY on disk: images/<split>/<species>/<file>."""
    base = root / "images" / split
    common = class_table(root)
    rows = []
    for sp in sorted(p for p in base.iterdir() if p.is_dir()):
        for f in sorted(sp.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                rows.append(dict(path=f, scientific_name=sp.name,
                                 common_name=common.get(sp.name, ""),
                                 output_relative_path=str(f.relative_to(root))))
    return pd.DataFrame(rows)


def run_check(root: Path, verify=False):
    print(f"\nDataset root: {root}")
    tot = 0
    for split in ("train", "validation"):
        if not (root / "images" / split).exists():
            print(f"!! folder images/{split} not found")
            continue
        df = scan_split(root, split)
        tot += len(df)
        print(f"{split:11s}: {len(df):5d} images, {df['scientific_name'].nunique():3d} classes")
    print(f"total      : {tot} images")
    mf = root / "manifest.csv"
    if mf.exists():
        m = pd.read_csv(mf)
        print(f"(manifest.csv lists {len(m)} images / {m['scientific_name'].nunique()} classes - "
              "it is a bigger list than what is on disk, so this script ignores it)")
    print("E-mail from the TA: 163 classes, 9137 images, train 7246 / validation 1891.")
    if verify:
        from PIL import Image
        bad = []
        for split in ("train", "validation"):
            for p in scan_split(root, split)["path"]:
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception:
                    bad.append(p)
        print(f"\nUnreadable image files: {len(bad)}")
        for p in bad[:30]:
            print("  ", p)


def select_images(df: pd.DataFrame, n: int, per_class: int, seed: int) -> pd.DataFrame:
    """Reproducible pick: shuffle classes, take `per_class` random images from each until n images."""
    rng = random.Random(seed)
    classes = sorted(df["scientific_name"].unique())
    rng.shuffle(classes)
    rows = []
    for c in classes:
        sub = df[df["scientific_name"] == c].sort_values("output_relative_path")
        for i in rng.sample(range(len(sub)), min(per_class, len(sub))):
            rows.append(sub.iloc[i])
        if len(rows) >= n:
            break
    return pd.DataFrame(rows[:n]).reset_index(drop=True)


# ----------------------------------------------------------------------------- heavy imports
def import_heavy():
    global torch, nn, F, cv2, plt, resnet18, ResNet18_Weights
    global GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM, EigenCAM, LayerCAM, FullGrad
    global GuidedBackpropReLUModel, ClassifierOutputTarget, SoftmaxTarget, show_cam_on_image, ROADCombined
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torchvision.models import resnet18, ResNet18_Weights
    try:
        from pytorch_grad_cam import (GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM, EigenCAM,
                                      LayerCAM, FullGrad, GuidedBackpropReLUModel)
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.metrics.road import ROADCombined
    except ImportError as e:
        sys.exit(f"\nCould not import pytorch-grad-cam ({e}).\nRun:  pip install grad-cam\n")
    try:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputSoftmaxTarget as SoftmaxTarget
    except ImportError:
        SoftmaxTarget = None


def pick_device(name: str):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------- model
def last_linear(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)][-1]


def load_model(ckpt):
    """Return (model on CPU, class_names or None, description, tag, n_outputs)."""
    if ckpt is None:
        w = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=w)
        names = list(w.meta["categories"])
        desc = "torchvision ResNet18, ImageNet weights (not fine-tuned on WildFish)"
        tag = "resnet18_imagenet"
    else:
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)  # only load files you trust
        if isinstance(obj, nn.Module):
            model = obj
        else:
            sd = obj
            for k in ("model_state_dict", "state_dict", "model"):
                if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
                    sd = sd[k]
                    break
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
            model = resnet18(weights=None)
            if "fc.weight" in sd:
                model.fc = nn.Linear(512, sd["fc.weight"].shape[0])
            elif "fc.1.weight" in sd:
                model.fc = nn.Sequential(nn.Dropout(0.0), nn.Linear(512, sd["fc.1.weight"].shape[0]))
            else:
                sys.exit(f"Cannot find the final layer in the checkpoint. Last keys: {list(sd)[-6:]}")
            model.load_state_dict(sd, strict=True)
        names = None
        desc = f"ResNet18 loaded from {Path(ckpt).name}"
        tag = Path(ckpt).stem
    model.eval()
    return model, names, desc, tag, last_linear(model).out_features


# ----------------------------------------------------------------------------- images / maps / metrics
def load_rgb(path) -> np.ndarray:
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True          # accept slightly cut-off files
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0          # float32 in [0,1], shape (H,W,3)


def normalise(x01):
    m = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (x01 - m) / s


def minmax(m):
    m = np.nan_to_num(m.astype(np.float32))
    m = m - m.min()
    return (m / (m.max() + 1e-8)).astype(np.float32)


def control_map(key, seed):
    if key == "random_map":
        g = np.random.default_rng(seed).random((7, 7)).astype(np.float32)
        return minmax(cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC))
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    c, s = (SIZE - 1) / 2, SIZE * 0.25
    return minmax(np.exp(-(((yy - c) ** 2 + (xx - c) ** 2) / (2 * s * s))))


def prob_of(model, x01, cls, device):
    with torch.no_grad():
        logits = model(normalise(x01).to(device))
        return F.softmax(logits, dim=1)[0, cls].item()


class PlainCAM:
    """Original CAM (Zhou et al., 2016): sum_k  w_k(class) * A_k  over the last conv feature maps.
    Works for ResNet because it ends with global-average-pool -> one linear layer.
    No ReLU here (as in the paper); the map is only min-max normalised afterwards."""
    def __init__(self, model):
        self.model = model
        self.feat = None
        self.hook = model.layer4.register_forward_hook(lambda m, i, o: setattr(self, "feat", o.detach()))
        self.w = last_linear(model).weight.detach()

    def explain(self, x, cls):
        with torch.no_grad():
            self.model(x)
        a = self.feat[0]                                            # (512, 7, 7)
        cam = torch.einsum("c,chw->hw", self.w[cls].to(a.device), a)
        return cv2.resize(cam.cpu().numpy().astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

    def release(self):
        self.hook.remove()


def build_cam(key, model, model_cpu):
    l4 = [model.layer4[-1]]
    if key == "cam":
        return PlainCAM(model)
    if key == "guided_backprop":                   # runs on its own CPU copy (it edits the ReLUs)
        gb_net = copy.deepcopy(model_cpu)
        try:
            return GuidedBackpropReLUModel(model=gb_net, device=torch.device("cpu"))
        except TypeError:
            return GuidedBackpropReLUModel(model=gb_net, use_cuda=False)
    if key == "gradcam":
        return GradCAM(model=model, target_layers=l4)
    if key == "gradcam++":
        return GradCAMPlusPlus(model=model, target_layers=l4)
    if key == "scorecam":
        return ScoreCAM(model=model, target_layers=l4)
    if key == "ablationcam":
        try:
            return AblationCAM(model=model, target_layers=l4, batch_size=16)
        except TypeError:
            return AblationCAM(model=model, target_layers=l4)
    if key == "eigencam":
        return EigenCAM(model=model, target_layers=l4)
    if key == "layercam":
        return LayerCAM(model=model, target_layers=l4)
    if key == "layercam_multi":
        return LayerCAM(model=model, target_layers=[model.layer1[-1], model.layer2[-1],
                                                    model.layer3[-1], model.layer4[-1]])
    if key == "fullgrad":
        return FullGrad(model=model, target_layers=[])
    raise ValueError(key)


def compute_map(key, cam, d, device, seed):
    """Return a (224,224) float32 heat-map in [0,1] for one image."""
    if key in CONTROLS:
        return control_map(key, seed)
    if key == "cam":
        return minmax(cam.explain(d["x"].to(device).clone(), d["cls"]))
    if key == "guided_backprop":
        g = cam(d["x"].clone(), target_category=d["cls"])            # (H,W,3) gradient picture (clone: it edits its input)
        m = np.abs(g).mean(axis=2)                                   # one number per pixel
        m = np.minimum(m, np.percentile(m, 99))                      # tame single-pixel spikes
        return minmax(m)
    m = cam(input_tensor=d["x"].to(device).clone(), targets=[ClassifierOutputTarget(d["cls"])])[0]
    m = minmax(m)
    return m if m.shape == (SIZE, SIZE) else minmax(cv2.resize(m, (SIZE, SIZE)))


# ----------------------------------------------------------------------------- reporting
def save_grid(info, keys, df, maps_dir, out_png, names):
    have = [k for k in keys if (maps_dir / f"{info['image_id']}__{k}.npy").exists()]
    if not have:
        return
    ncol = 4
    nrow = math.ceil((1 + len(have)) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.9 * nrow))
    axes = np.atleast_1d(axes).ravel()
    axes[0].imshow(info["rgb"])
    axes[0].set_title("Input image", fontsize=10)
    for ax, k in zip(axes[1:], have):
        cam = np.load(maps_dir / f"{info['image_id']}__{k}.npy").astype(np.float32)
        ax.imshow(show_cam_on_image(info["rgb"], cam, use_rgb=True))
        r = df[(df["image_id"] == info["image_id"]) & (df["method"] == k)]
        t = LABEL[k]
        if len(r):
            t += f"\nΔconf {r['conf_change'].iloc[0]:+.3f} | ROAD {r['road'].iloc[0]:+.3f}"
        ax.set_title(t, fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"true: {info['species']} ({info['common'] or '-'})   |   "
                 f"model predicts: {info['pred_name']} (p={info['top1']:.2f})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def summarise(df, out_dir):
    g = df.groupby("method").agg(
        n=("image_id", "nunique"),
        conf_change_mean=("conf_change", "mean"), conf_change_std=("conf_change", "std"),
        road_mean=("road", "mean"), road_std=("road", "std"),
        map_mean=("map_mean", "mean"), seconds_mean=("seconds", "mean"))
    order = [k for k in ALL_METHODS + ["layercam_multi"] + CONTROLS if k in g.index]
    g = g.loc[order]
    g.insert(0, "label", [LABEL[k] for k in g.index])
    g.to_csv(out_dir / "summary.csv")
    show = g[["label", "n", "conf_change_mean", "conf_change_std", "road_mean", "road_std", "map_mean"]]
    print("\n" + "=" * 100)
    print("SUMMARY  (higher is better for both Confidence Change and ROAD; map_mean = average heat value,")
    print("          i.e. how much of the image the map keeps - a diagnostic, NOT a quality score)")
    print("=" * 100)
    print(show.to_string(float_format=lambda v: f"{v:.3f}"))

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, (col, sd, title) in zip(ax, [("conf_change_mean", "conf_change_std", "Confidence Change (mean ± std)"),
                                          ("road_mean", "road_std", "ROAD Combined (mean ± std)")]):
        colors = ["#9e9e9e" if k in CONTROLS else "#351C75" for k in g.index]
        a.barh(g["label"], g[col], xerr=g[sd].fillna(0), color=colors, alpha=0.9, capsize=3)
        a.axvline(0, color="k", lw=0.6)
        a.invert_yaxis()
        a.set_title(title)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_bars.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="WildFish163 folder (contains images/train, images/validation)")
    ap.add_argument("--check", action="store_true", help="only count the dataset and exit")
    ap.add_argument("--verify", action="store_true", help="with --check: also list unreadable image files")
    ap.add_argument("--split", default="validation", choices=["train", "validation"])
    ap.add_argument("--ckpt", default=None, help="trained ResNet18 .pth (default: ImageNet ResNet18)")
    ap.add_argument("--class-names", default=None, help="optional text file, one class name per line")
    ap.add_argument("--only-correct", action="store_true",
                    help="keep only images the model classifies correctly (needs a 163-class checkpoint)")
    ap.add_argument("--device", default="auto", help="auto | mps | cpu | cuda")
    ap.add_argument("--n-images", type=int, default=40)
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image", default=None, help="explain ONE specific image file instead of a sample")
    ap.add_argument("--methods", default=",".join(ALL_METHODS),
                    help="comma list from: " + ",".join(ALL_METHODS + ["layercam_multi"]))
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--no-road", action="store_true", help="skip ROAD (much faster)")
    ap.add_argument("--road-percentiles", type=int, nargs="+", default=[20, 40, 60, 80])
    ap.add_argument("--min-conf", type=float, default=0.0, help="skip images whose top-1 prob is below this")
    ap.add_argument("--grids", type=int, default=-1, help="how many images get a picture grid (-1 = all)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier results and start again")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    if not (root / "images").exists():
        sys.exit(f"No 'images' folder inside {root} - check the --root path.")
    if args.check:
        run_check(root, args.verify)
        return

    import_heavy()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)

    # ---- model (a CPU copy is kept: ROAD and Guided Backprop run on CPU)
    model, names, desc, tag, n_out = load_model(args.ckpt)
    model_cpu = copy.deepcopy(model)
    model = model.to(device)
    classes = disk_classes(root)
    if args.class_names:
        names = [l.strip() for l in open(args.class_names) if l.strip()]
    elif names is None and n_out == len(classes):
        names = classes          # ASSUMES the model was trained with classes in alphabetical order
    print(f"Model : {desc}  ({n_out} outputs)\nDevice: {device}")
    name_to_idx = {n: i for i, n in enumerate(names)} if names else {}
    if args.only_correct and (args.ckpt is None or not name_to_idx):
        sys.exit("--only-correct needs a checkpoint with one output per WildFish class (e.g. 163).")

    out_dir = Path(args.out) / f"{tag}_{args.split}"
    maps_dir = out_dir / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    # ---- images
    if args.image:
        p = Path(args.image).expanduser()
        sel = pd.DataFrame([dict(path=p, scientific_name=p.parent.name, common_name="",
                                 output_relative_path=p.name)])
    else:
        df_all = scan_split(root, args.split)
        print(f"{args.split}: {len(df_all)} images, {df_all['scientific_name'].nunique()} classes on disk")
        pool = args.n_images * 4 if (args.only_correct or args.min_conf > 0) else args.n_images + 15
        sel = select_images(df_all, pool, args.per_class, args.seed)

    infos = []
    for i, r in sel.iterrows():
        if len(infos) >= args.n_images:
            break
        try:
            rgb = load_rgb(r["path"])
        except Exception as e:
            print(f"   skipping unreadable image {Path(r['path']).name} ({type(e).__name__})")
            continue
        x01 = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous().float()
        with torch.no_grad():
            pr = F.softmax(model(normalise(x01).to(device)), dim=1)[0]
        cls = int(pr.argmax())
        if float(pr[cls]) < args.min_conf:
            continue
        if args.only_correct and name_to_idx.get(r["scientific_name"]) != cls:
            continue
        infos.append(dict(image_id=Path(r["output_relative_path"]).stem, rgb=rgb, x01=x01,
                          x=normalise(x01), cls=cls, top1=float(pr[cls]), Y=float(pr[cls]),
                          pred_name=(names[cls] if names else f"class {cls}"),
                          species=r["scientific_name"], common=r["common_name"], idx=i))
    if not infos:
        sys.exit("No images left after filtering.")
    ncorrect = sum(1 for d in infos if name_to_idx.get(d["species"]) == d["cls"]) if name_to_idx else None
    print(f"Explaining {len(infos)} images; mean top-1 probability = {np.mean([d['top1'] for d in infos]):.3f}"
          + (f"; correctly classified: {ncorrect}/{len(infos)}" if ncorrect is not None else ""))

    print("\nImages selected   (true species -> what the model predicts):")
    for k, d in enumerate(infos, 1):
        print(f"  {k:3d}. {d['species']} ({d['common'] or '-'})  ->  {d['pred_name']}  (p={d['top1']:.2f})")

    # ---- which methods
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in methods:
        if m not in LABEL:
            sys.exit(f"Unknown method '{m}'")
    keys = methods + ([] if args.no_controls else CONTROLS)

    use_softmax = SoftmaxTarget is not None
    road_metric = None if args.no_road else ROADCombined(percentiles=args.road_percentiles)
    if road_metric is not None:
        print("ROAD  : probability scale (softmax target)" if use_softmax else
              "ROAD  : LOGIT scale (this grad-cam version has no softmax target)")

    # ---- resume
    csv_path = out_dir / "per_image.csv"
    rows = []
    if csv_path.exists() and not args.fresh:
        rows = pd.read_csv(csv_path).to_dict("records")
    if road_metric is not None and rows:
        kept = [r for r in rows if not (isinstance(r.get("road"), float) and math.isnan(r["road"]))]
        if len(kept) < len(rows):
            print(f"Re-computing {len(rows) - len(kept)} earlier results that have no ROAD value")
        rows = kept
    done = {(r["image_id"], r["method"]) for r in rows}
    warned = set()

    try:
        for key in keys:
            todo = [d for d in infos if (d["image_id"], key) not in done]
            if not todo:
                continue
            print(f"\n--- {LABEL[key]}  ({len(todo)} images)")
            cam = None
            if key not in CONTROLS:
                try:
                    cam = build_cam(key, model, model_cpu)
                except Exception as e:
                    print(f"   could not build {key}: {type(e).__name__}: {e}")
                    continue
            for n, d in enumerate(todo, 1):
                t0 = time.perf_counter()
                try:
                    cmap = compute_map(key, cam, d, device, args.seed * 1000 + d["idx"])
                except Exception as e:
                    print(f"   [{d['image_id']}] heat-map failed: {type(e).__name__}: {e}")
                    continue
                secs = time.perf_counter() - t0

                # metric 1: confidence change (soft mask on the raw pixels)
                masked = d["x01"] * torch.from_numpy(cmap).float()[None, None]
                O = prob_of(model, masked, d["cls"], device)
                cc = O - d["Y"]

                # metric 2: ROAD (library implementation, run on CPU)
                road = float("nan")
                if road_metric is not None:
                    try:
                        tgt = SoftmaxTarget(d["cls"]) if use_softmax else ClassifierOutputTarget(d["cls"])
                        s = road_metric(d["x"].detach().clone(), cmap[None, :, :], [tgt], model_cpu)
                        road = float(np.ravel(s)[0])
                    except Exception as e:
                        if key not in warned:
                            print(f"   ROAD failed for {key} ({type(e).__name__}: {e}) - further errors for this method hidden")
                            warned.add(key)

                np.save(maps_dir / f"{d['image_id']}__{key}.npy", cmap.astype(np.float16))
                rows.append(dict(image_id=d["image_id"], species=d["species"], common_name=d["common"],
                                 pred_idx=d["cls"], pred_name=(names[d["cls"]] if names else ""),
                                 correct=(name_to_idx.get(d["species"]) == d["cls"]) if name_to_idx else "",
                                 top1_prob=round(d["top1"], 4), method=key,
                                 conf_change=cc, prob_masked=O, road=road,
                                 map_mean=float(cmap.mean()), seconds=secs))
                pd.DataFrame(rows).to_csv(csv_path, index=False)
                print(f"   {n:3d}/{len(todo)}  {d['species'][:24]:24s} -> {d['pred_name'][:20]:20s}  "
                      f"Δconf {cc:+.3f}  ROAD {road:+.3f}  map_mean {cmap.mean():.2f}  {secs:.1f}s", flush=True)
            if cam is not None:
                try:
                    (cam.release if hasattr(cam, "release") else cam.activations_and_grads.release)()
                except Exception:
                    pass
                del cam
    except KeyboardInterrupt:
        print("\nStopped by you - partial results are saved; run the same command to continue.")

    if not rows:
        sys.exit("Nothing was computed.")
    res = pd.DataFrame(rows)
    res.to_csv(csv_path, index=False)
    summarise(res, out_dir)
    grid_dir = out_dir / "grids"
    grid_dir.mkdir(exist_ok=True)
    for k, d in enumerate(infos if args.grids < 0 else infos[:args.grids], 1):
        save_grid(d, keys, res, maps_dir, grid_dir / f"grid_{k:02d}_{d['species']}.png", names)
    print(f"Picture grids saved in: {grid_dir}")

    info = dict(args=vars(args), model=desc, device=str(device), n_images=len(infos),
                road_scale="probability" if use_softmax else "logit", torch=torch.__version__)
    try:
        from importlib.metadata import version
        info["grad-cam"] = version("grad-cam")
    except Exception:
        pass
    json.dump(info, open(out_dir / "run_info.json", "w"), indent=2, default=str)
    print(f"\nAll files are in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()