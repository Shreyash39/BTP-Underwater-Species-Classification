"""
aqua20_cam_experiment.py
========================
CAM-method comparison on the UNDERWATER AQUA20 dataset (ResNet50 + pytorch-grad-cam).

Dataset: Hugging Face  taufiktrf/AQUA20  (8,171 underwater images, 20 classes,
official split: train 6,559 / test 1,612).  Fuad, Ahmed, Ivan - arXiv:2506.17455.

Colab setup:
    !pip install grad-cam datasets scikit-learn pandas matplotlib opencv-python-headless

Stages (run in this order):
    python aqua20_cam_experiment.py train --epochs 8
    python aqua20_cam_experiment.py cams  --per_class 5            # optional: --exclude Diver
    python aqua20_cam_experiment.py hero  --cls Fish               # one class, or: --cls all
    python aqua20_cam_experiment.py hero  --image my_underwater_photo.jpg   # any image you choose

Notes
 * The Hugging Face column names are assumed to be "image" and "label" (as shown on the
   dataset viewer). If load_dataset() fails or names differ, print `ds` and adjust IMG_COL/LBL_COL.
 * Pytorch-grad-cam calls were checked against v1.5.x source; the script itself has NOT been run
   end to end by the author of this file -> do the smoke test first:
       train --epochs 1   then   cams --per_class 1
"""
import argparse, json, random, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from torchvision import models, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pytorch_grad_cam import (GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM,
                              EigenCAM, LayerCAM, FullGrad)
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import (ClassifierOutputTarget,
                                                  ClassifierOutputSoftmaxTarget)
from pytorch_grad_cam.metrics.cam_mult_image import CamMultImageConfidenceChange

HF_NAME, IMG_COL, LBL_COL = "taufiktrf/AQUA20", "image", "label"
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CKPT, VAL_JSON = "aqua20_resnet50.pt", "aqua20_val_split.json"

tf_eval = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                              transforms.Normalize(MEAN, STD)])
tf_train = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load_hf():
    from datasets import load_dataset
    local = Path(__file__).resolve().parent / "AQUA20"
    if (local / "data").is_dir():
        ds = load_dataset(str(local))
    else:
        ds = load_dataset(HF_NAME, revision="5ccc9d6b8d872f6f7be16803ee0020f2107aa732")
    names = ds["train"].features[LBL_COL].names
    return ds, names


class HFDS(torch.utils.data.Dataset):
    def __init__(self, split, idx, tf): self.s, self.idx, self.tf = split, list(idx), tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        ex = self.s[int(self.idx[i])]
        return self.tf(ex[IMG_COL].convert("RGB")), ex[LBL_COL]


def build_model(n):
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


@torch.no_grad()
def predict_all(model, loader):
    model.eval(); P, Y = [], []
    for x, y in loader:
        P += model(x.to(DEVICE)).argmax(1).cpu().tolist(); Y += y.tolist()
    return np.array(P), np.array(Y)


# ---------------------------------------------------------------- train ----
def train(a):
    seed_all(); ds, names = load_hf(); C = len(names)
    print("classes:", names)
    y_tr = np.array(ds["train"][LBL_COL])
    idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=0.1,
                                      stratify=y_tr, random_state=SEED)
    json.dump({"val_idx": idx_va.tolist(), "classes": names}, open(VAL_JSON, "w"))
    mk = lambda split, idx, tf, sh: torch.utils.data.DataLoader(
        HFDS(split, idx, tf), batch_size=32, shuffle=sh, num_workers=2)
    tr, va = mk(ds["train"], idx_tr, tf_train, True), mk(ds["train"], idx_va, tf_eval, False)
    te = mk(ds["test"], range(len(ds["test"])), tf_eval, False)

    # Class imbalance (Fish ~2200 train images, Squid ~24): square-root inverse-frequency weights
    cnt = np.bincount(y_tr[idx_tr], minlength=C).astype(float)
    w = (1.0 / np.sqrt(cnt)); w = w / w.mean()
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    model = build_model(C).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    best = -1.0
    for ep in range(a.epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad(); lossf(model(x.to(DEVICE)), y.to(DEVICE)).backward(); opt.step()
        p, y = predict_all(model, va)
        acc, f1 = (p == y).mean(), f1_score(y, p, average="macro")
        print(f"epoch {ep+1}/{a.epochs}  val_acc={acc:.4f}  val_macroF1={f1:.4f}")
        if f1 >= best:
            best = f1; torch.save({"state": model.state_dict(), "classes": names}, CKPT)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE)["state"])
    p, y = predict_all(model, te)
    print(f"\nTEST (official split) top-1 acc = {(p == y).mean():.4f} | macro-F1 = "
          f"{f1_score(y, p, average='macro'):.4f}")
    rep = classification_report(y, p, target_names=names, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv("aqua20_test_report.csv")
    print("saved aqua20_test_report.csv")


# ------------------------------------------------------------------ CAM ----
def load_model():
    ck = torch.load(CKPT, map_location=DEVICE)
    m = build_model(len(ck["classes"])); m.load_state_dict(ck["state"])
    return m.to(DEVICE).eval(), ck["classes"]


def make_methods(model):
    last = [model.layer4[-1]]
    multi = [model.layer1[-1], model.layer2[-1], model.layer3[-1], model.layer4[-1]]
    return {
        "Grad-CAM":     lambda: GradCAM(model=model, target_layers=last),
        "Grad-CAM++":   lambda: GradCAMPlusPlus(model=model, target_layers=last),
        "Score-CAM":    lambda: ScoreCAM(model=model, target_layers=last),
        "Ablation-CAM": lambda: AblationCAM(model=model, target_layers=last),
        "Eigen-CAM":    lambda: EigenCAM(model=model, target_layers=last),
        "LayerCAM":     lambda: LayerCAM(model=model, target_layers=multi),  # use `last` to match baseline
        "FullGrad":     lambda: FullGrad(model=model, target_layers=[]),     # ignores target_layers
    }


def prep(pil):
    img = pil.convert("RGB").resize((224, 224))
    return np.float32(np.array(img)) / 255.0, tf_eval(img).unsqueeze(0).to(DEVICE)


def explain_one(methods, x, cls):
    out = {}
    for name, ctor in methods.items():
        cam = ctor(); t0 = time.time()
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(cls)])[0]
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        out[name] = (g, time.time() - t0)
        if hasattr(cam, "__exit__"): cam.__exit__(None, None, None)
    return out


def conf_metrics(model, x, cams, cls):
    """Change = O - Y (softmax prob). Drop = max(0,Y-O)/Y*100. Increase = 100 if O>Y.
    The library multiplies the NORMALISED image by the CAM (soft mask)."""
    metric = CamMultImageConfidenceChange(); tgt = [ClassifierOutputSoftmaxTarget(cls)]
    with torch.no_grad(): Y = torch.softmax(model(x), 1)[0, cls].item()
    res = {}
    for n, g in cams.items():
        O = float(metric(x, g[None, :], tgt, model, return_diff=False)[0])
        res[n] = dict(orig_conf=Y, masked_conf=O, conf_change=O - Y,
                      avg_drop=max(0.0, Y - O) / max(Y, 1e-8) * 100, increase=float(O > Y) * 100)
    return res


def correct_test_indices(model, ds, names, cls_idx, limit=None, shuffle=False):
    """Indices of test images of class `cls_idx` that the model predicts correctly."""
    labels = np.array(ds["test"][LBL_COL]); pool = list(np.where(labels == cls_idx)[0])
    if shuffle: random.Random(SEED).shuffle(pool)
    keep = []
    for i in pool:
        _, x = prep(ds["test"][int(i)][IMG_COL])
        with torch.no_grad():
            if model(x).argmax(1).item() == cls_idx: keep.append(int(i))
        if limit and len(keep) >= limit: break
    return keep


def run_cams(a):
    model, names = load_model(); ds, _ = load_hf(); methods = make_methods(model); rows = []
    excl = {e.lower() for e in (a.exclude or [])}
    for ci, cname in enumerate(names):
        if cname.lower() in excl: continue
        ids = correct_test_indices(model, ds, names, ci, a.per_class, shuffle=True)
        print(f"[{cname}] explaining {len(ids)} correctly classified test images")
        for i in ids:
            rgb, x = prep(ds["test"][i][IMG_COL])
            res = explain_one(methods, x, ci)
            mets = conf_metrics(model, x, {k: v[0] for k, v in res.items()}, ci)
            for m in res:
                rows.append(dict(test_index=i, cls=cname, method=m, seconds=res[m][1], **mets[m]))
    df = pd.DataFrame(rows); df.to_csv("aqua20_results_per_image.csv", index=False)
    summ = df.groupby("method").agg(
        conf_change=("conf_change", "mean"), conf_change_std=("conf_change", "std"),
        avg_drop_pct=("avg_drop", "mean"), increase_pct=("increase", "mean"),
        sec_per_image=("seconds", "mean"), n=("test_index", "nunique")
    ).sort_values("conf_change", ascending=False).round(4)
    summ.to_csv("aqua20_results_summary.csv"); print("\n", summ.to_string())
    df.pivot_table(index="cls", columns="method", values="conf_change",
                   aggfunc="mean").round(3).to_csv("aqua20_per_class_conf_change.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(summ.index, summ["conf_change"], yerr=summ["conf_change_std"], capsize=3)
    ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("Mean confidence change")
    ax.set_title(f"AQUA20: confidence change by CAM method (n={int(summ['n'].iloc[0])} images)")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig("fig_aqua20_confidence_change.png", dpi=200)
    fig, ax = plt.subplots(figsize=(6, 4))            # quality vs cost
    ax.scatter(summ["sec_per_image"], summ["conf_change"])
    for n, r in summ.iterrows(): ax.annotate(n, (r["sec_per_image"], r["conf_change"]), fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("seconds per image (log)"); ax.set_ylabel("mean confidence change")
    plt.tight_layout(); plt.savefig("fig_aqua20_quality_vs_cost.png", dpi=200)


def draw_hero(model, names, methods, pil, tag, true_cls=None):
    rgb, x = prep(pil)
    with torch.no_grad(): p = torch.softmax(model(x), 1)[0]
    cls = p.argmax().item()
    res = explain_one(methods, x, cls)
    mets = conf_metrics(model, x, {k: v[0] for k, v in res.items()}, cls)
    fig, axs = plt.subplots(2, 4, figsize=(14, 7)); axs = axs.ravel()
    ttl = f"Input\npred: {names[cls]} ({p[cls]:.2f})" + (f"\ntrue: {names[true_cls]}" if true_cls is not None else "")
    axs[0].imshow(rgb); axs[0].set_title(ttl)
    for ax, (m, (g, sec)) in zip(axs[1:], res.items()):
        ax.imshow(show_cam_on_image(rgb, g, use_rgb=True))
        ax.set_title(f"{m}\nΔconf={mets[m]['conf_change']:+.3f} | {sec:.2f}s")
    for ax in axs: ax.axis("off")
    plt.tight_layout(); fn = f"fig_hero_{tag}.png"; plt.savefig(fn, dpi=200); plt.close(fig)
    print("saved", fn)


def hero(a):
    """Selection RULE (state it on the slide): first correctly classified test image of the
    chosen class in dataset order.  Use --cls all for one figure per class (gallery slide)."""
    model, names = load_model(); methods = make_methods(model)
    if a.image:
        draw_hero(model, names, methods, Image.open(a.image), Path(a.image).stem); return
    ds, _ = load_hf()
    targets = names if a.cls.lower() == "all" else [n for n in names if n.lower() == a.cls.lower()]
    for cname in targets:
        ci = names.index(cname)
        ids = correct_test_indices(model, ds, names, ci, limit=1)
        if not ids: print(f"[{cname}] no correctly classified test image"); continue
        draw_hero(model, names, methods, ds["test"][ids[0]][IMG_COL], f"{cname}_test{ids[0]}", ci)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--epochs", type=int, default=8)
    c = sp.add_parser("cams"); c.add_argument("--per_class", type=int, default=5)
    c.add_argument("--exclude", nargs="*", help="class names to skip, e.g. Diver")
    h = sp.add_parser("hero"); h.add_argument("--cls", default="Fish"); h.add_argument("--image")
    args = ap.parse_args()
    {"train": train, "cams": run_cams, "hero": hero}[args.cmd](args)