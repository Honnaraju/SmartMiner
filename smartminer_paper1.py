# %% [markdown]
# # SmartMiner – Paper 1
# ## Lightweight and Explainable Mineral Classification with Expert-Validated Grad-CAM
#
# **How to run (local PC / lab server):**
#     python smartminer_paper1.py                      # downloads MiNet automatically
#     python smartminer_paper1.py --data minerals.zip  # or use a downloaded zip / folder
# Results go to ./outputs. If the run stops, run the same command again: finished runs are reused.
#
# **What this notebook does**
# 1. Downloads the MiNet hand-specimen dataset (7 minerals) from Kaggle (or uses a zip you upload)
# 2. Removes near-duplicate images (prevents train/test leakage – reviewers check this)
# 3. Makes a fixed, stratified 70/15/15 split
# 4. Fine-tunes 6 lightweight ImageNet-pretrained CNNs, repeated over 3 seeds
# 5. Reports Accuracy, Macro-P/R/F1, Cohen's κ, Params, FLOPs, Size (MB), CPU/GPU latency
# 6. Produces confusion matrix, training curves, accuracy-vs-size plot, LaTeX tables
# 7. Generates Grad-CAM heatmaps + a quantitative deletion (faithfulness) test
# 8. Creates an **Excel rating sheet for the domain expert** (Dr. Madhu) and, after he fills it,
#    computes expert-agreement statistics for the paper
#
# Only the **CONFIG** cell normally needs editing.

# %% [markdown]
# ## 1. Install & import

# %%
import os, sys, subprocess, importlib
def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
for mod, pkg in [("imagehash", "imagehash"), ("thop", "thop"),
                 ("openpyxl", "openpyxl"), ("kagglehub", "kagglehub")]:
    try: importlib.import_module(mod)
    except ImportError: _pip(pkg)

import json, time, random, shutil, zipfile, glob, copy, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import imagehash
import torch, torch.nn as nn
import torchvision
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, cohen_kappa_score,
                             confusion_matrix, classification_report)
warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__, "| device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "NO GPU FOUND – this will be slow")

# %% [markdown]
# ## 2. CONFIG  ← edit here if needed

# %%
CONFIG = dict(
    KAGGLE_DATASET = "asiedubrempong/minerals-identification-dataset",  # MiNet (7 classes)
    LOCAL_ZIP      = "",          # optional: path to your own zip with one folder per mineral
    OUT_DIR        = "outputs",
    SAVE_TO_DRIVE  = False,       # local run: results stay in ./outputs
    IMG_SIZE       = 224,
    BATCH_SIZE     = 32,
    EPOCHS         = 30,
    PATIENCE       = 8,           # early stopping on validation macro-F1
    LR             = 3e-4,
    WEIGHT_DECAY   = 1e-4,
    SEEDS          = [42, 123, 2026],
    MODELS         = ["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0",
                      "shufflenet_v2_x1_0", "squeezenet1_1", "resnet18"],
    PRETRAINED     = True,
    DEDUP_HASH_DIST= 4,           # perceptual-hash distance treated as duplicate
    CAM_PER_CLASS  = 6,           # heatmaps per class for expert rating
    NUM_WORKERS    = 0 if os.name == "nt" else 4,   # Windows needs 0
)

import argparse
_ap = argparse.ArgumentParser(description="SmartMiner Paper 1 experiments")
_ap.add_argument("--data", default="", help="zip file or folder with one sub-folder per mineral")
_ap.add_argument("--out", default="outputs", help="results folder (default: outputs)")
_ap.add_argument("--seeds", default="", help="comma-separated seeds, e.g. 42,123,2026")
_ap.add_argument("--epochs", type=int, default=0, help="maximum epochs (default 30)")
_ap.add_argument("--batch", type=int, default=0, help="batch size (default 32; use 16 if GPU memory is small)")
_ap.add_argument("--workers", type=int, default=-1, help="data-loading workers")
_ap.add_argument("--quick-test", action="store_true", help="run the whole pipeline in ~2-5 min on CPU using examples/demo_dataset")
_args, _ = _ap.parse_known_args()
if _args.data:    CONFIG["LOCAL_ZIP"] = _args.data
if _args.out:     CONFIG["OUT_DIR"] = _args.out
if _args.seeds:   CONFIG["SEEDS"] = [int(x) for x in _args.seeds.split(",")]
if _args.epochs:  CONFIG["EPOCHS"] = _args.epochs
if _args.batch:   CONFIG["BATCH_SIZE"] = _args.batch
if _args.workers >= 0: CONFIG["NUM_WORKERS"] = _args.workers

# --- tiny self-test mode (used only for checking the code without a GPU) ---
if getattr(_args, "quick_test", False):
    os.environ["SMOKE_TEST"] = str(Path(__file__).resolve().parent / "examples" / "demo_dataset")
    CONFIG["OUT_DIR"] = _args.out if _args.out != "outputs" else "quick_test_outputs"
SMOKE = bool(os.environ.get("SMOKE_TEST"))
if SMOKE:
    CONFIG.update(EPOCHS=2, PATIENCE=2, SEEDS=[42], PRETRAINED=False, BATCH_SIZE=8,
                  MODELS=["mobilenet_v3_small", "squeezenet1_1"], IMG_SIZE=96,
                  CAM_PER_CLASS=2, NUM_WORKERS=0, LOCAL_ZIP=os.environ["SMOKE_TEST"])

OUT = Path(CONFIG["OUT_DIR"])
if CONFIG["SAVE_TO_DRIVE"] and not SMOKE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/SmartMiner_Paper1") / CONFIG["OUT_DIR"]
    except Exception as e:
        print("Google Drive not available, saving locally:", e)
OUT.mkdir(parents=True, exist_ok=True)
print("Results folder:", OUT)
for sub in ["tables", "figures", "gradcam", "models", "expert_rating", "checkpoints"]:
    (OUT / sub).mkdir(exist_ok=True)
json.dump(CONFIG, open(OUT / "config.json", "w"), indent=2)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

# %% [markdown]
# ## 3. Get the dataset

# %%
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def find_class_root(root):
    """Return the directory whose sub-folders are classes containing images."""
    best, best_n = None, 0
    for d in [Path(root)] + [p for p in Path(root).rglob("*") if p.is_dir()]:
        subs = [s for s in d.iterdir() if s.is_dir()]
        n = sum(1 for s in subs if any(f.suffix.lower() in IMG_EXT for f in s.iterdir() if f.is_file()))
        if n >= 2 and n > best_n:
            best, best_n = d, n
    if best is None:
        raise RuntimeError(f"No class folders with images found under {root}")
    return best

if CONFIG["LOCAL_ZIP"]:
    src = Path(CONFIG["LOCAL_ZIP"])
    if src.is_dir():
        raw_root = src
    else:
        raw_root = Path("data_raw"); shutil.rmtree(raw_root, ignore_errors=True)
        zipfile.ZipFile(src).extractall(raw_root)
else:
    try:
        import kagglehub
        raw_root = Path(kagglehub.dataset_download(CONFIG["KAGGLE_DATASET"]))
    except Exception as e:
        print("Automatic Kaggle download failed:", e)
        print("Download the zip manually from\n  https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset")
        print("then run:  python smartminer_paper1.py --data <path-to-zip>")
        sys.exit(1)

DATA_ROOT = find_class_root(raw_root)
CLASSES = sorted(s.name for s in DATA_ROOT.iterdir() if s.is_dir()
                 and any(f.suffix.lower() in IMG_EXT for f in s.iterdir()))
records = []
for ci, c in enumerate(CLASSES):
    for f in sorted((DATA_ROOT / c).iterdir()):
        if f.suffix.lower() in IMG_EXT:
            records.append((str(f), ci))
df_all = pd.DataFrame(records, columns=["path", "label"])
print("Data root:", DATA_ROOT)
print(df_all.label.map(dict(enumerate(CLASSES))).value_counts())

# %% [markdown]
# ## 4. Clean: remove unreadable and near-duplicate images (perceptual hash)

# %%
hashes, keep, bad = [], [], 0
for p in df_all.path:
    try:
        with Image.open(p) as im:
            hashes.append(imagehash.phash(im.convert("RGB")))
        keep.append(True)
    except Exception:
        hashes.append(None); keep.append(False); bad += 1
df_all["hash"] = hashes
df_all = df_all[keep].reset_index(drop=True)

dup_mask = np.zeros(len(df_all), bool)
H = df_all.hash.tolist()
for i in range(len(H)):
    if dup_mask[i]: continue
    for j in range(i + 1, len(H)):
        if not dup_mask[j] and (H[i] - H[j]) <= CONFIG["DEDUP_HASH_DIST"]:
            dup_mask[j] = True
n_before = len(df_all)
df = df_all[~dup_mask].drop(columns="hash").reset_index(drop=True)
clean_stats = pd.DataFrame({
    "class": CLASSES,
    "raw": [int((df_all.label == i).sum()) for i in range(len(CLASSES))],
    "after_dedup": [int((df.label == i).sum()) for i in range(len(CLASSES))]})
print(f"Unreadable: {bad} | near-duplicates removed: {n_before - len(df)} | final: {len(df)}")
print(clean_stats)
clean_stats.to_csv(OUT / "tables" / "dataset_statistics.csv", index=False)

# %% [markdown]
# ## 5. Fixed stratified split 70 / 15 / 15 (saved for reproducibility)

# %%
tr, tmp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=42)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=42)
split_df = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])
split_df.to_csv(OUT / "tables" / "split.csv", index=False)
print({k: len(v) for k, v in [("train", tr), ("val", va), ("test", te)]})

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
S = CONFIG["IMG_SIZE"]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(S, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.3, 0.3, 0.2, 0.03),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([
    transforms.Resize(int(S * 1.14)), transforms.CenterCrop(S),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class ImgDS(Dataset):
    def __init__(self, frame, tf): self.p, self.y, self.tf = frame.path.tolist(), frame.label.tolist(), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), self.y[i]

def loaders(seed):
    g = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=CONFIG["BATCH_SIZE"], num_workers=CONFIG["NUM_WORKERS"], pin_memory=True)
    return (DataLoader(ImgDS(tr, train_tf), shuffle=True, generator=g, drop_last=False, **kw),
            DataLoader(ImgDS(va, eval_tf), shuffle=False, **kw),
            DataLoader(ImgDS(te, eval_tf), shuffle=False, **kw))

# %% [markdown]
# ## 6. Models (torchvision, ImageNet-pretrained, new classifier head)

# %%
def build_model(name, n_cls, pretrained=True):
    w = "DEFAULT" if pretrained else None
    m = getattr(models, name)(weights=w)
    if name.startswith("mobilenet_v3"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    elif name.startswith("efficientnet"):
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_cls)
    elif name.startswith("shufflenet") or name.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, n_cls)
    elif name.startswith("squeezenet"):
        m.classifier[1] = nn.Conv2d(512, n_cls, kernel_size=1); m.num_classes = n_cls
    else:
        raise ValueError(name)
    return m

def cam_target_layer(m, name):
    if name.startswith("mobilenet_v3") or name.startswith("efficientnet"): return m.features[-1]
    if name.startswith("shufflenet"): return m.conv5
    if name.startswith("squeezenet"): return m.features[-1]
    if name.startswith("resnet"): return m.layer4[-1]

def complexity(m):
    params = sum(p.numel() for p in m.parameters()) / 1e6
    tmp = OUT / "models" / "_tmp.pt"; torch.save(m.state_dict(), tmp)
    size_mb = tmp.stat().st_size / 1e6; tmp.unlink()
    try:
        from thop import profile
        mc = copy.deepcopy(m).cpu().eval()
        macs, _ = profile(mc, inputs=(torch.randn(1, 3, 224, 224),), verbose=False)
        gflops = 2 * macs / 1e9
    except Exception:
        gflops = float("nan")
    return params, size_mb, gflops

@torch.no_grad()
def latency_ms(m, device, runs=50):
    m = copy.deepcopy(m).to(device).eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(10): m(x)
    if device.type == "cuda": torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs): m(x)
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000

# %% [markdown]
# ## 7. Training / evaluation loop

# %%
counts = np.bincount(tr.label, minlength=len(CLASSES))
class_w = torch.tensor(len(tr) / (len(CLASSES) * np.maximum(counts, 1)), dtype=torch.float32)

@torch.no_grad()
def predict(m, dl):
    m.eval(); P, Y = [], []
    for x, y in dl:
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            P.append(torch.softmax(m(x.to(DEVICE)).float(), 1).cpu())
        Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()

def metrics(y, prob):
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(acc=accuracy_score(y, pred), prec=p, rec=r, f1=f, kappa=cohen_kappa_score(y, pred))

def train_one(name, seed):
    set_seed(seed)
    dl_tr, dl_va, dl_te = loaders(seed)
    m = build_model(name, len(CLASSES), CONFIG["PRETRAINED"]).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=CONFIG["LR"], weight_decay=CONFIG["WEIGHT_DECAY"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG["EPOCHS"])
    crit = nn.CrossEntropyLoss(weight=class_w.to(DEVICE), label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    best_f1, best_state, wait, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(CONFIG["EPOCHS"]):
        m.train(); tl, n = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                loss = crit(m(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); n += len(y)
        sch.step()
        pv, yv = predict(m, dl_va); mv = metrics(yv, pv)
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, val_acc=mv["acc"], val_f1=mv["f1"]))
        if mv["f1"] > best_f1:
            best_f1, best_state, wait = mv["f1"], copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= CONFIG["PATIENCE"]: break
    train_time = time.time() - t0
    m.load_state_dict(best_state)
    pt, yt = predict(m, dl_te)
    return m, metrics(yt, pt), pt, yt, pd.DataFrame(hist), train_time

# %% [markdown]
# ## 8. Run all models × seeds  (≈ 1–1.5 h on a free T4 GPU)
# Each finished run is saved to `checkpoints/`. If Colab disconnects, just do **Runtime → Run all** again:
# finished runs are loaded in seconds and training continues where it stopped.

# %%
rows, store = [], {}
CKPT = OUT / "checkpoints"
for name in CONFIG["MODELS"]:
    for seed in CONFIG["SEEDS"]:
        f = CKPT / f"{name}_s{seed}.pt"
        if f.exists():                      # already trained earlier → reuse, no retraining
            ck = torch.load(f, map_location="cpu", weights_only=False)
            print(f"{name:20s} seed={seed}  loaded from checkpoint  F1={ck['metrics']['f1']:.4f}")
        else:
            m, mt, pt, yt, hist, tt = train_one(name, seed)
            ck = dict(state={k: v.cpu() for k, v in m.state_dict().items()}, metrics=mt,
                      prob=pt, y=yt, hist=hist, train_time=tt)
            torch.save(ck, f)
            print(f"{name:20s} seed={seed}  acc={mt['acc']:.4f}  F1={mt['f1']:.4f}  ({tt:.0f}s)  saved")
            del m
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        mt, hist = ck["metrics"], ck["hist"]
        rows.append(dict(model=name, seed=seed, train_time_s=ck["train_time"], epochs=len(hist), **mt))
        hist.to_csv(OUT / "tables" / f"history_{name}_s{seed}.csv", index=False)
        if name not in store or mt["f1"] > store[name]["f1"]:
            store[name] = dict(f1=mt["f1"], state=ck["state"], prob=ck["prob"], y=ck["y"], hist=hist)

runs = pd.DataFrame(rows); runs.to_csv(OUT / "tables" / "all_runs.csv", index=False)

# %% [markdown]
# ## 9. Main results table (mean ± std over seeds) + complexity

# %%
cpu = torch.device("cpu")
summary = []
for name in CONFIG["MODELS"]:
    r = runs[runs.model == name]
    m = build_model(name, len(CLASSES), False); m.load_state_dict(store[name]["state"])
    params, size_mb, gflops = complexity(m)
    torch.save(m.state_dict(), OUT / "models" / f"{name}_best.pt")
    row = dict(Model=name, Params_M=params, Size_MB=size_mb, GFLOPs=gflops,
               CPU_ms=latency_ms(m, cpu, runs=20 if SMOKE else 50),
               GPU_ms=latency_ms(m, DEVICE) if DEVICE.type == "cuda" else float("nan"))
    for k in ["acc", "prec", "rec", "f1", "kappa"]:
        row[f"{k}_mean"] = r[k].mean() * 100; row[f"{k}_std"] = r[k].std(ddof=0) * 100
    summary.append(row)
summ = pd.DataFrame(summary).sort_values("f1_mean", ascending=False)
summ.to_csv(OUT / "tables" / "main_results.csv", index=False)

def pm(m, s): return f"{m:.2f} $\\pm$ {s:.2f}"
latex = pd.DataFrame({
    "Model": summ.Model.str.replace("_", r"\_", regex=False),
    "Acc (\\%)": [pm(a, b) for a, b in zip(summ.acc_mean, summ.acc_std)],
    "Macro-F1 (\\%)": [pm(a, b) for a, b in zip(summ.f1_mean, summ.f1_std)],
    "$\\kappa$ (\\%)": [pm(a, b) for a, b in zip(summ.kappa_mean, summ.kappa_std)],
    "Params (M)": summ.Params_M.round(2), "Size (MB)": summ.Size_MB.round(2),
    "GFLOPs": summ.GFLOPs.round(3), "CPU (ms)": summ.CPU_ms.round(1)})
try:
    (OUT / "tables" / "main_results.tex").write_text(latex.to_latex(index=False, escape=False))
except Exception as e:   # e.g. old jinja2 on some servers – CSV is already saved
    print("LaTeX table skipped (run: pip install --user -U jinja2):", e)
BEST = summ.Model.iloc[0]
print("Best model:", BEST); summ.round(3)

# %% [markdown]
# ## 10. Figures: confusion matrix, per-class report, training curves, accuracy-vs-size

# %%
b = store[BEST]; pred = b["prob"].argmax(1)
cm = confusion_matrix(b["y"], pred, labels=range(len(CLASSES)))
cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES))); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels(CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix – {BEST}")
plt.colorbar(im, fraction=0.046); plt.tight_layout()
plt.savefig(OUT / "figures" / "confusion_matrix.png", dpi=300); plt.show()

rep = classification_report(b["y"], pred, labels=range(len(CLASSES)), target_names=CLASSES,
                            output_dict=True, zero_division=0)
pd.DataFrame(rep).T.round(4).to_csv(OUT / "tables" / f"per_class_{BEST}.csv")

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for name in CONFIG["MODELS"]:
    h = store[name]["hist"]
    axs[0].plot(h.epoch, h.train_loss, label=name); axs[1].plot(h.epoch, h.val_f1, label=name)
axs[0].set(xlabel="Epoch", ylabel="Training loss"); axs[1].set(xlabel="Epoch", ylabel="Validation macro-F1")
axs[1].legend(fontsize=8); plt.tight_layout()
plt.savefig(OUT / "figures" / "training_curves.png", dpi=300); plt.show()

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(summ.Size_MB, summ.acc_mean, s=summ.Params_M.clip(lower=0.3) * 60, alpha=0.6)
for _, r in summ.iterrows():
    ax.annotate(r.Model, (r.Size_MB, r.acc_mean), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set(xlabel="Model size (MB)", ylabel="Test accuracy (%)", title="Accuracy vs. model size")
ax.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUT / "figures" / "accuracy_vs_size.png", dpi=300); plt.show()

# %% [markdown]
# ## 11. Grad-CAM heatmaps + deletion faithfulness test (best model)

# %%
class GradCAM:
    def __init__(self, model, layer):
        self.m, self.acts, self.grads = model.eval(), None, None
        layer.register_forward_hook(lambda _, __, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda _, __, go: setattr(self, "grads", go[0]))
    def __call__(self, x, cls=None):
        self.m.zero_grad(); out = self.m(x)
        cls = out.argmax(1).item() if cls is None else cls
        out[0, cls].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = nn.functional.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.detach().cpu().numpy(), torch.softmax(out, 1)[0].detach().cpu().numpy()

def denorm(t):
    return np.clip(t.permute(1, 2, 0).numpy() * STD + MEAN, 0, 1)

def overlay(img, cam):
    hm = plt.cm.jet(cam)[..., :3]
    return np.clip(0.55 * img + 0.45 * hm, 0, 1)

best_m = build_model(BEST, len(CLASSES), False); best_m.load_state_dict(store[BEST]["state"])
best_m = best_m.to(DEVICE).float()
for mod in best_m.modules():               # in-place ReLUs break backward hooks
    if isinstance(mod, (nn.ReLU, nn.Hardswish, nn.SiLU)): mod.inplace = False
gc = GradCAM(best_m, cam_target_layer(best_m, BEST))

import torchvision.transforms.functional as TF
from scipy.stats import wilcoxon

@torch.no_grad()
def perturbation_auc(model, x, cam, cls, mode="morf", steps=10, seed=0):
    """Progressively replace image regions with a blurred copy of the image and track the
    probability of the predicted class (area under the curve, AUC).
      morf   = most-relevant-first by Grad-CAM  (faithful explanation -> fast drop, LOW AUC)
      lerf   = least-relevant-first by Grad-CAM (faithful explanation -> slow drop, HIGH AUC)
      random = random 16x16 patches (control)
    Blur filling and patch-wise random removal avoid the out-of-distribution artefacts of
    grey, scattered pixels, which otherwise make the random control drop artificially fast."""
    base = TF.gaussian_blur(x, kernel_size=51, sigma=15.0)
    H, W = cam.shape
    if mode == "random":
        p = 16; gh, gw = H // p, W // p
        rs = np.random.RandomState(seed)
        score = rs.rand(gh, gw).repeat(p, 0).repeat(p, 1)
        score = np.pad(score, ((0, H - score.shape[0]), (0, W - score.shape[1])), mode="edge")
        order = np.argsort(-score.flatten(), kind="stable")
    elif mode == "lerf":
        order = np.argsort(cam.flatten(), kind="stable")
    else:
        order = np.argsort(-cam.flatten(), kind="stable")
    probs = []
    for k in range(steps + 1):
        mask = np.ones(H * W, np.float32); mask[order[: int(H * W * k / steps)]] = 0
        mt = torch.tensor(mask.reshape(H, W), device=x.device)[None, None]
        probs.append(torch.softmax(model(x * mt + base * (1 - mt)), 1)[0, cls].item())
    _trap = getattr(np, "trapezoid", None) or np.trapz
    return float(_trap(probs, dx=1 / steps))

rate_dir = OUT / "expert_rating"; rows_rate, del_rows = [], []
rng = np.random.RandomState(0)
te_reset = te.reset_index(drop=True)
img_id = 0
for ci, c in enumerate(CLASSES):
    idx = te_reset.index[te_reset.label == ci].tolist()
    rng.shuffle(idx)
    for i in idx[: CONFIG["CAM_PER_CLASS"]]:
        p = te_reset.path[i]
        x = eval_tf(Image.open(p).convert("RGB"))[None].to(DEVICE)
        cam, prob = gc(x.clone().requires_grad_(True))
        pc = int(prob.argmax()); img = denorm(x[0].cpu())
        img_id += 1; tag = f"IMG_{img_id:03d}"
        fig, axs = plt.subplots(1, 2, figsize=(7, 3.6))
        axs[0].imshow(img); axs[0].set_title("Original"); axs[0].axis("off")
        axs[1].imshow(overlay(img, cam)); axs[1].set_title("Grad-CAM"); axs[1].axis("off")
        fig.suptitle(tag, fontsize=10); plt.tight_layout()
        plt.savefig(rate_dir / f"{tag}.png", dpi=150); plt.close()
        # NOTE: true/predicted labels are deliberately hidden from the expert (blind rating)
        rows_rate.append(dict(Image_ID=tag, File=f"{tag}.png", _true=c, _pred=CLASSES[pc],
                              _conf=round(float(prob.max()), 4)))
        del_rows.append(dict(Image_ID=tag, true=c, pred=CLASSES[pc],
                             auc_morf=perturbation_auc(best_m, x, cam, pc, "morf"),
                             auc_lerf=perturbation_auc(best_m, x, cam, pc, "lerf"),
                             auc_random=np.mean([perturbation_auc(best_m, x, cam, pc, "random", seed=s)
                                                 for s in range(3)])))

dele = pd.DataFrame(del_rows); dele.to_csv(OUT / "tables" / "deletion_faithfulness.csv", index=False)
def _w(a, b):
    try: return wilcoxon(a, b).pvalue
    except Exception: return float("nan")
faith = pd.DataFrame({
    "measure": ["AUC MoRF (Grad-CAM, most relevant first)", "AUC random patches", "AUC LeRF (least relevant first)",
                "Share of images MoRF < random (%)", "Share of images MoRF < LeRF (%)",
                "Wilcoxon p (MoRF vs random)", "Wilcoxon p (MoRF vs LeRF)"],
    "value": [dele.auc_morf.mean(), dele.auc_random.mean(), dele.auc_lerf.mean(),
              100 * (dele.auc_morf < dele.auc_random).mean(), 100 * (dele.auc_morf < dele.auc_lerf).mean(),
              _w(dele.auc_morf, dele.auc_random), _w(dele.auc_morf, dele.auc_lerf)],
    "sd": [dele.auc_morf.std(), dele.auc_random.std(), dele.auc_lerf.std(), np.nan, np.nan, np.nan, np.nan]})
faith.to_csv(OUT / "tables" / "faithfulness_summary.csv", index=False)
print(faith.round(4).to_string(index=False))

# grid figure for the paper: one example per class
fig, axs = plt.subplots(2, len(CLASSES), figsize=(2.3 * len(CLASSES), 4.8))
axs = np.array(axs).reshape(2, -1)
for ci, c in enumerate(CLASSES):
    r = next((r for r in rows_rate if r["_true"] == c), None)
    if r is None: continue
    x = eval_tf(Image.open(te_reset.path[te_reset.label == ci].iloc[0]).convert("RGB"))[None].to(DEVICE)
    cam, _ = gc(x.clone().requires_grad_(True)); img = denorm(x[0].cpu())
    axs[0, ci].imshow(img); axs[0, ci].set_title(c, fontsize=9); axs[0, ci].axis("off")
    axs[1, ci].imshow(overlay(img, cam)); axs[1, ci].axis("off")
plt.tight_layout(); plt.savefig(OUT / "figures" / "gradcam_grid.png", dpi=300); plt.show()

# %% [markdown]
# ## 12. Expert rating sheet for Dr. Madhu
# Send him the folder `expert_rating/` (images) and `Expert_Rating_Sheet.xlsx`.
# He fills the yellow columns **without seeing the model's prediction** (blind rating).

# %%
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.worksheet.datavalidation import DataValidation

key = pd.DataFrame(rows_rate)
key.to_csv(rate_dir / "_answer_key_DO_NOT_SEND.csv", index=False)
wb = Workbook(); ws = wb.active; ws.title = "Rating"
cols = ["Image_ID", "File", "Your mineral identification",
        "Heatmap focus (Mineral / Partly / Background)",
        "Relevance score (1-5)", "Main feature highlighted", "Comments"]
ws.append(cols)
for r in rows_rate: ws.append([r["Image_ID"], r["File"], "", "", "", "", ""])
yellow = PatternFill("solid", fgColor="FFF2CC")
for c in ws[1]: c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True)
for row in ws.iter_rows(min_row=2, min_col=3, max_col=7):
    for c in row: c.fill = yellow
for col, w in zip("ABCDEFG", [10, 14, 22, 24, 14, 26, 30]): ws.column_dimensions[col].width = w
n = len(rows_rate) + 1
for rng_, opts in [(f"C2:C{n}", ",".join(CLASSES + ["Unsure"])),
                   (f"D2:D{n}", "Mineral,Partly,Background"),
                   (f"E2:E{n}", "1,2,3,4,5"),
                   (f"F2:F{n}", "Lustre,Colour,Cleavage,Crystal habit,Texture,Edges/shape,Background,Other")]:
    dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True); ws.add_data_validation(dv); dv.add(rng_)
ins = wb.create_sheet("Instructions")
for line in [
    "For each image, open the PNG with the same Image_ID.",
    "Left = original photo, right = Grad-CAM (red = regions the AI relied on most).",
    "1) Write which mineral YOU think it is (from the photo).",
    "2) Does the red region lie on the mineral itself, partly, or on the background?",
    "3) Score 1-5: how well does the highlighted region match features an expert would use?",
    "   1 = irrelevant, 3 = partly relevant, 5 = exactly the diagnostic region.",
    "4) Which feature is mainly highlighted? 5) Optional comments."]:
    ins.append([line])
ins.column_dimensions["A"].width = 100
sheet = rate_dir / "Expert_Rating_Sheet.xlsx"
if sheet.exists() and pd.read_excel(sheet, sheet_name="Rating")["Relevance score (1-5)"].notna().any():
    print("Filled rating sheet already present – kept unchanged (not overwritten).")
else:
    wb.save(sheet)
print("Rating sheet ready:", rate_dir / "Expert_Rating_Sheet.xlsx", "|", len(rows_rate), "images")

# %% [markdown]
# ## 13. (Run later) Analyse the filled rating sheet
# Copy the completed `Expert_Rating_Sheet.xlsx` into `outputs/expert_rating/` and run the script again.

# %%
filled = rate_dir / "Expert_Rating_Sheet.xlsx"
er = pd.read_excel(filled, sheet_name="Rating")
if er["Relevance score (1-5)"].notna().sum() == 0:
    print("Rating sheet not filled yet – run this cell again after Dr. Madhu returns it.")
else:
    er = er.merge(key, on="Image_ID")
    er["score"] = pd.to_numeric(er["Relevance score (1-5)"], errors="coerce")
    er["model_correct"] = er._true == er._pred
    er["expert_correct"] = er["Your mineral identification"] == er._true
    res = {
        "n_rated": int(er.score.notna().sum()),
        "focus_on_mineral_%": 100 * (er["Heatmap focus (Mineral / Partly / Background)"] == "Mineral").mean(),
        "focus_partly_%": 100 * (er["Heatmap focus (Mineral / Partly / Background)"] == "Partly").mean(),
        "focus_background_%": 100 * (er["Heatmap focus (Mineral / Partly / Background)"] == "Background").mean(),
        "mean_relevance": er.score.mean(),
        "mean_relevance_when_model_correct": er.loc[er.model_correct, "score"].mean(),
        "mean_relevance_when_model_wrong": er.loc[~er.model_correct, "score"].mean(),
        "expert_visual_accuracy_%": 100 * er.expert_correct.mean(),
        "model_accuracy_on_rated_%": 100 * er.model_correct.mean(),
    }
    pd.Series(res).round(2).to_csv(OUT / "tables" / "expert_agreement_summary.csv")
    er.groupby("_true").score.agg(["mean", "std", "count"]).round(2).to_csv(
        OUT / "tables" / "expert_score_per_class.csv")
    er["Main feature highlighted"].value_counts().to_csv(OUT / "tables" / "expert_feature_counts.csv")
    print(pd.Series(res).round(2))

# %% [markdown]
# ## 14. Package everything for download

# %%
with zipfile.ZipFile("SmartMiner_Paper1_outputs.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in OUT.rglob("*"):
        if f.is_file() and "checkpoints" not in f.parts:   # checkpoints stay in Drive (large)
            z.write(f, f.relative_to(OUT))
print("Created SmartMiner_Paper1_outputs.zip")
print("All results are in:", OUT.resolve())
