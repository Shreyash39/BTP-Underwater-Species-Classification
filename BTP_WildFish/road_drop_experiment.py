"""
ROAD-drop: a faithfulness score for CAM heatmaps (BTP - WildFish163, ResNet18).

Idea
----
For a heatmap H and the model's explained class c (its own top-1 prediction):
  1. Rank pixels by heat.
  2. MoRF: remove the HOTTEST k% pixels   (noisy-linear imputation, ROAD style)
     LeRF: remove the COOLEST k% pixels
  3. Re-run the model, read p(c) again.
  4. Relative drop:  D(k) = (p0 - p_k) / p0         (p0 = prob. on the intact image)
  5. Gap:            G(k) = D_MoRF(k) - D_LeRF(k)    (faithful map -> large positive)
  6. ROAD-drop score = mean_k G(k)  over k in {20,40,60,80}  (per image),
     then mean +- std over images.  ~0 means "no better than a random map".

Two control maps (random, centre blob) are scored the same way, so every method
can be read relative to them.

Run (from the BTP_WildFish folder):
    python road_drop_experiment.py
    python road_drop_experiment.py --n 5 --ks 20 40 60 80 --out results/road_drop
"""
import argparse
import glob
import os
import random
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pytorch_grad_cam import (GradCAM, GradCAMPlusPlus, LayerCAM, ScoreCAM,
                              AblationCAM, EigenCAM, FullGrad)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CAM_METHODS = {
    "Grad-CAM": GradCAM,
    "Grad-CAM++": GradCAMPlusPlus,
    "LayerCAM": LayerCAM,
    "Score-CAM": ScoreCAM,
    "Ablation-CAM": AblationCAM,
    "Eigen-CAM": EigenCAM,
    "FullGrad": FullGrad,
}
CONTROLS = ["Random map (control)", "Centre blob (control)"]


# --------------------------------------------------------------------------
# 1. Noisy linear imputation (Rong et al., ROAD):  every removed pixel is set
#    to a weighted average of its 8 neighbours + small Gaussian noise. The
#    neighbours may themselves be removed pixels, so it is a sparse linear
#    system, solved exactly. 4-neighbours weight 1/6, diagonals 1/12.
# --------------------------------------------------------------------------
def noisy_linear_impute(img, mask, noise=0.01, rng=None):
    """img: (C,H,W) float32 (normalised space). mask: (H,W) bool, True = remove."""
    rng = rng or np.random.default_rng(0)
    C, H, W = img.shape
    out = img.copy()
    U = np.flatnonzero(mask.ravel())
    nU = len(U)
    if nU == 0:
        return out
    if nU == H * W:
        raise ValueError("Cannot impute: every pixel removed.")

    idx = -np.ones(H * W, dtype=np.int64)
    idx[U] = np.arange(nU)
    idx = idx.reshape(H, W)
    ys, xs = np.divmod(U, W)

    offs = [(-1, 0, 1 / 6), (1, 0, 1 / 6), (0, -1, 1 / 6), (0, 1, 1 / 6),
            (-1, -1, 1 / 12), (-1, 1, 1 / 12), (1, -1, 1 / 12), (1, 1, 1 / 12)]
    nbrs, wsum = [], np.zeros(nU)
    for dy, dx, w in offs:
        ny, nx = ys + dy, xs + dx
        valid = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        wsum += w * valid
        nbrs.append((np.clip(ny, 0, H - 1), np.clip(nx, 0, W - 1), valid, w))

    rows, cols, vals = [np.arange(nU)], [np.arange(nU)], [np.ones(nU)]
    b = np.zeros((nU, C), dtype=np.float64)
    r_all = np.arange(nU)
    for ny, nx, valid, w in nbrs:
        wn = (w * valid) / wsum                      # renormalised at borders
        j = idx[ny, nx]
        unknown = valid & (j >= 0)
        known = valid & (j < 0)
        rows.append(r_all[unknown]); cols.append(j[unknown]); vals.append(-wn[unknown])
        b[known] += wn[known, None] * img[:, ny[known], nx[known]].T
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nU, nU))
    sol = spla.splu(A).solve(b)                      # (nU, C)
    # ROAD adds independent noise to the solved values. Perturbing b
    # instead propagates the noise through the missing region.
    sol += noise * rng.standard_normal(sol.shape)
    out[:, ys, xs] = sol.T.astype(np.float32)
    return out


# --------------------------------------------------------------------------
# 2. Heatmaps
# --------------------------------------------------------------------------
def control_maps(seed, H=224, W=224):
    rng = np.random.default_rng(seed)
    low = torch.from_numpy(rng.random((1, 1, 7, 7)).astype(np.float32))
    rnd = F.interpolate(low, size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    yy, xx = np.mgrid[0:H, 0:W]
    blob = np.exp(-(((yy - H / 2) / (0.25 * H)) ** 2 + ((xx - W / 2) / (0.25 * W)) ** 2) / 2)
    return {CONTROLS[0]: rnd, CONTROLS[1]: blob.astype(np.float32)}


def get_heatmaps(model, x, cls, seed):
    maps = {}
    tgt = [ClassifierOutputTarget(cls)]
    for name, M in CAM_METHODS.items():
        layers = [] if name == "FullGrad" else [model.layer4[-1]]
        with M(model=model, target_layers=layers) as cam:
            maps[name] = cam(input_tensor=x, targets=tgt)[0].astype(np.float32)
    maps.update(control_maps(seed))
    return maps


# --------------------------------------------------------------------------
# 3. ROAD drop for one image / one heatmap
# --------------------------------------------------------------------------
def removal_mask(heat, k, order, tie_rng):
    """True = pixel is removed. order: 'morf' (hottest first) or 'lerf' (coolest first)."""
    H, W = heat.shape
    n = int(round(k / 100 * H * W))
    h = heat.ravel() + 1e-9 * tie_rng.random(H * W)   # random tie-break (CAMs have flat zeros)
    srt = np.argsort(h)                               # ascending = coolest first
    sel = srt[::-1][:n] if order == "morf" else srt[:n]
    m = np.zeros(H * W, dtype=bool)
    m[sel] = True
    return m.reshape(H, W)


@torch.no_grad()
def class_prob(model, imgs_np, cls, device, bs=16):
    out = []
    for i in range(0, len(imgs_np), bs):
        xb = torch.from_numpy(np.stack(imgs_np[i:i + bs])).to(device)
        out += F.softmax(model(xb), dim=1)[:, cls].cpu().tolist()
    return np.array(out)


def road_drop(model, x_np, heat, cls, p0, ks, device, seed, keep_imgs=False):
    tie_rng = np.random.default_rng(seed)
    imp_rng = np.random.default_rng(seed + 1)
    imgs, tags = [], []
    for order in ("morf", "lerf"):
        for k in ks:
            m = removal_mask(heat, k, order, tie_rng)
            imgs.append(noisy_linear_impute(x_np, m, rng=imp_rng))
            tags.append((order, k))
    probs = class_prob(model, imgs, cls, device)
    rows = []
    p0s = max(p0, 1e-8)
    for k in ks:
        pm = probs[tags.index(("morf", k))]
        pl = probs[tags.index(("lerf", k))]
        dm, dl = (p0 - pm) / p0s, (p0 - pl) / p0s
        rows.append(dict(k=k, p0=p0, p_morf=pm, p_lerf=pl,
                         drop_morf=dm, drop_lerf=dl, gap=dm - dl))
    return rows, (dict(zip(tags, imgs)) if keep_imgs else None)


# --------------------------------------------------------------------------
# 4. Plots
# --------------------------------------------------------------------------
def denorm(x_np):
    return np.clip(x_np.transpose(1, 2, 0) * STD + MEAN, 0, 1)


def demo_figure(path, name, x_np, maps, kept, k):
    meths = list(maps.keys())
    fig, ax = plt.subplots(len(meths), 4, figsize=(10, 2.5 * len(meths)))
    for r, m in enumerate(meths):
        ax[r, 0].imshow(denorm(x_np)); ax[r, 0].set_title("input" if r == 0 else "")
        ax[r, 1].imshow(denorm(x_np)); ax[r, 1].imshow(maps[m], cmap="jet", alpha=0.5)
        ax[r, 1].set_title("heatmap" if r == 0 else "")
        ax[r, 2].imshow(denorm(kept[m][("morf", k)])); ax[r, 2].set_title(f"MoRF {k}% removed" if r == 0 else "")
        ax[r, 3].imshow(denorm(kept[m][("lerf", k)])); ax[r, 3].set_title(f"LeRF {k}% removed" if r == 0 else "")
        ax[r, 0].set_ylabel(m, fontsize=8)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"ROAD removal demo: {name}")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def summary_plots(out_dir, per_img, summ):
    order = summ.sort_values("score_mean")["method"].tolist()
    colors = ["#aaaaaa" if "control" in m else "#3b1f7a" for m in order]
    s = summ.set_index("method").loc[order]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(order, s["score_mean"], xerr=s["score_std"], color=colors, capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("ROAD-drop score  = mean_k [ D_MoRF - D_LeRF ]   (higher = more faithful)")
    ax.set_title("ROAD-drop score (mean ± std over images)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "road_drop_scores.png"), dpi=150); plt.close(fig)

    g = per_img.groupby(["method", "k"])[["drop_morf", "drop_lerf"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for m in order[::-1]:
        d = g[g.method == m]
        ls = "--" if "control" in m else "-"
        ax[0].plot(d.k, d.drop_morf, ls, marker="o", label=m)
        ax[1].plot(d.k, d.drop_lerf, ls, marker="o", label=m)
    ax[0].set_title("MoRF: remove HOTTEST k%  (want high drop)")
    ax[1].set_title("LeRF: remove COOLEST k% (want low drop)")
    for a in ax:
        a.set_xlabel("% pixels removed"); a.grid(alpha=.3)
    ax[0].set_ylabel("relative drop in p(class)")
    ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "road_drop_curves.png"), dpi=150); plt.close(fig)


# --------------------------------------------------------------------------
# 5. Main
# --------------------------------------------------------------------------
def list_all_images(root):
    files = []
    for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG"):
        files += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
    return sorted(set(files))


def pick_images(args):
    files = list_all_images(args.images_root)
    if not files:
        raise SystemExit(f"No images found under {args.images_root}")
    if args.csv:                                   # use the same images as Experiment 3
        df = pd.read_csv(args.csv)
        ids = list(dict.fromkeys(df[args.id_col].astype(str)))   # unique, keep order
        stem = {os.path.splitext(os.path.basename(f))[0]: f for f in files}
        paths, missing = [], []
        for i in ids:
            if i in stem:
                paths.append(stem[i])
            else:
                hits = [f for f in files if i in f]
                (paths.append(hits[0]) if hits else missing.append(i))
            if len(paths) == args.n:
                break
        if missing:
            print("WARNING: could not find files for ids:", missing[:5])
        if not paths:
            raise SystemExit("No csv image_id matched a file name. Check --images_root "
                             "(example file: %s)" % files[0])
        return paths
    random.Random(args.seed).shuffle(files)
    return files[:args.n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_root", default="WildFish163/images")
    ap.add_argument("--csv", default=None, help="e.g. results/resnet18_imagenet_train/per_image.csv")
    ap.add_argument("--id_col", default="image_id", help="column in --csv holding image ids")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 40, 60, 80])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/road_drop")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(), transforms.Normalize(MEAN.tolist(), STD.tolist())])

    paths = pick_images(args)
    print(f"{len(paths)} images, ks={args.ks}")
    rows = []
    t0 = time.time()
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            pr = F.softmax(model(x), 1)[0]
        cls = int(pr.argmax()); p0 = float(pr[cls])
        maps = get_heatmaps(model, x, cls, seed=args.seed + i)
        x_np = x[0].cpu().numpy().astype(np.float32)
        demo = (i == 0)
        kept_all = {}
        for m, heat in maps.items():
            r, kept = road_drop(model, x_np, heat, cls, p0, args.ks, device,
                                seed=args.seed + 1000 * i, keep_imgs=demo)
            if demo:
                kept_all[m] = kept
            for row in r:
                rows.append(dict(image=os.path.basename(p), path=p, cls=cls, method=m, **row))
        if demo:
            kk = 40 if 40 in args.ks else args.ks[len(args.ks) // 2]
            demo_figure(os.path.join(args.out, "demo_removal.png"), os.path.basename(p),
                        x_np, maps, kept_all, kk)
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "road_drop_per_image.csv"), index=False)
        print(f"[{i + 1}/{len(paths)}] {os.path.basename(p)}  p0={p0:.2f}  "
              f"elapsed {time.time() - t0:.0f}s")

    per_img = pd.DataFrame(rows)
    per_k = per_img.groupby(["method", "image"]).agg(
        score=("gap", "mean"), morf=("drop_morf", "mean"), lerf=("drop_lerf", "mean")).reset_index()
    summ = per_k.groupby("method").agg(
        score_mean=("score", "mean"), score_std=("score", "std"),
        morf_drop=("morf", "mean"), lerf_drop=("lerf", "mean")).reset_index()
    rnd = float(summ.loc[summ.method == CONTROLS[0], "score_mean"].iloc[0])
    summ["score_minus_random"] = summ["score_mean"] - rnd
    summ["rank"] = summ["score_mean"].rank(ascending=False).astype(int)
    summ = summ.sort_values("score_mean", ascending=False)
    summ.to_csv(os.path.join(args.out, "road_drop_summary.csv"), index=False)
    summary_plots(args.out, per_img, summ)
    print("\n", summ.round(3).to_string(index=False))
    print(f"\nSaved to {args.out}/")


if __name__ == "__main__":
    main()
