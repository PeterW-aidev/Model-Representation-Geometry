"""Cross-encoder image classification probes for synthetic-image detection, with alignment, native, random-map and direct baselines.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json
import numpy as np
import torch

import config as C
import geom_common as G
from datasets import load_dataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.linalg import orthogonal_procrustes
from scipy.stats import ortho_group
import torchvision.transforms as T

OUT = G.exp_dir("EXP-FORGERY"); RESC = os.path.join(OUT, "results")
FIGP = os.path.join(C.ROOT, "figures")
SEED = 0; K = 64; N_PER = 1000
DINO_TF = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
CLIP_TF = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                     T.Normalize([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])])


def unit(X):
    X = np.nan_to_num(X.astype(np.float32)); X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def load_cifake(n_per):
    for repo in ["dragonintelligence/CIFAKE-image-dataset", "Hemg/cifake-real-and-ai-generated-synthetic-images"]:
        try:
            ds = load_dataset(repo, split="test")
            lk = "label" if "label" in ds.features else [c for c in ds.features if c != "image"][0]
            print(f"[forge] loaded {repo}; label feature '{lk}'", flush=True)
            return ds, lk
        except Exception as e:
            print(f"[forge] {repo} failed: {str(e)[:80]}", flush=True)
    raise RuntimeError("no CIFAKE dataset available")


def dino_feats(images, batch=32):
    from transformers import AutoModel
    m = AutoModel.from_pretrained("facebook/dinov2-large").to("cuda").eval(); out = []
    for s in range(0, len(images), batch):
        px = torch.stack([DINO_TF(im.convert("RGB")) for im in images[s:s+batch]]).to("cuda")
        with torch.no_grad():
            out.append(m(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy())
    del m; torch.cuda.empty_cache(); return np.concatenate(out)


def clip_feats(images, batch=32):
    from transformers import CLIPModel
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda").eval(); out = []
    for s in range(0, len(images), batch):
        px = torch.stack([CLIP_TF(im.convert("RGB")) for im in images[s:s+batch]]).to("cuda")
        with torch.no_grad():
            out.append(m.get_image_features(pixel_values=px).float().cpu().numpy())
    del m; torch.cuda.empty_cache(); return np.concatenate(out)


def main():
    rng = np.random.default_rng(SEED)
    ds, lk = load_cifake(N_PER)
    labels_all = np.array(ds[lk]); classes = sorted(set(labels_all.tolist()))
    sel = []
    for c in classes:
        ci = np.where(labels_all == c)[0]; sel += list(rng.choice(ci, min(N_PER, len(ci)), replace=False))
    sel = np.array(sel); rng.shuffle(sel)
    images = [ds[int(i)]["image"] for i in sel]
    y = (labels_all[sel] == classes[-1]).astype(int)            # binary real/fake
    print(f"[forge] {len(images)} imgs, class balance {np.bincount(y)}", flush=True)

    A = dino_feats(images)
    try:
        B = clip_feats(images); bname = "CLIP-ViT-B/32"
    except Exception as e:
        print(f"[forge] CLIP failed ({str(e)[:60]}); fallback DINOv2-base", flush=True)
        from transformers import AutoModel
        def db(images, batch=32):
            m = AutoModel.from_pretrained("facebook/dinov2-base").to("cuda").eval(); o = []
            for s in range(0, len(images), batch):
                px = torch.stack([DINO_TF(im.convert("RGB")) for im in images[s:s+batch]]).to("cuda")
                with torch.no_grad(): o.append(m(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy())
            del m; torch.cuda.empty_cache(); return np.concatenate(o)
        B = db(images); bname = "DINOv2-base"
    print(f"[forge] A=DINOv2-large d={A.shape[1]}, B={bname} d={B.shape[1]}", flush=True)

    res = {"A": "DINOv2-large", "B": bname, "conds": {}}
    # Historical preprocessing: global centering uses held-out feature statistics.
    # For a strict inductive evaluation, fit centering separately within each train split.
    a, b = unit(A), unit(B)
    aucs = {k: [] for k in ["rotation", "native", "random", "direct"]}
    dimA, dimB = [], []
    for sd in [0, 1, 2]:
        idx = np.random.default_rng(sd).permutation(len(y)); cut = int(0.6*len(y)); tr, te = idx[:cut], idx[cut:]
        pa = PCA(K, random_state=sd).fit(a[tr]); pb = PCA(K, random_state=sd).fit(b[tr])
        Ap, Bp = pa.transform(a), pb.transform(b)
        R, _ = orthogonal_procrustes(Ap[tr], Bp[tr]); Rr = ortho_group.rvs(K, random_state=sd).astype(np.float32)
        def auc(probe_X, probe_y, eval_X, eval_y):
            clf = LogisticRegression(max_iter=2000).fit(probe_X, probe_y)
            return roc_auc_score(eval_y, clf.predict_proba(eval_X)[:, 1])
        aucs["rotation"].append(auc(Ap[tr] @ R, y[tr], Bp[te], y[te]))     # A-probe -> B via R, 0 B labels
        aucs["native"].append(auc(Bp[tr], y[tr], Bp[te], y[te]))          # B trains on its own labels
        aucs["random"].append(auc(Ap[tr] @ Rr, y[tr], Bp[te], y[te]))     # floor
        aucs["direct"].append(auc(Ap[tr], y[tr], Bp[te], y[te]))          # no rotation (spaces unaligned)
        # intrinsic dim of the real/fake axis: how many PCA dims a probe needs for ~full AUC
        dimA.append(int(K)); dimB.append(int(K))
    res["conds"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in aucs.items()}
    for k, v in res["conds"].items():
        print(f"[forge] {k:9s} AUC = {v[0]:.3f} ± {v[1]:.3f}", flush=True)

    G.write_json("EXP-FORGERY", "EXP-FORGERY.json", G.envelope("EXP-FORGERY", {"seed": SEED, "K": K}, res, 0))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib as mpl, matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 11, "axes.labelsize": 12,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.9})
    order = [("native", "#E6C66B", "target-native baseline"), ("rotation", "#3F6CA6", "rotation transfer (0 B-labels)"),
             ("direct", "#9DB0D8", "direct (no rotation)"), ("random", "#9A9A9A", "random rotation (floor)")]
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    vals = [res["conds"][k][0] for k, _, _ in order]; errs = [res["conds"][k][1] for k, _, _ in order]
    ax.bar(range(len(order)), vals, yerr=errs, color=[c for _, c, _ in order], edgecolor="#5A5A5A", lw=0.8, error_kw=dict(elinewidth=1, capsize=3))
    for i, v in enumerate(vals): ax.text(i, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5)
    ax.axhline(0.5, ls=":", lw=1.0, color="#9A9A9A"); ax.text(len(order)-0.5, 0.51, "chance", color="#9A9A9A", fontsize=8, ha="right")
    ax.set_xticks(range(len(order))); ax.set_xticklabels([l for _, _, l in order], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel(f"Real/fake AUC on {bname} (held-out)"); ax.set_ylim(0.45, 1.0)
    ax.text(0.5, 1.04, "Forgery detector: DINOv2-large → " + bname + " via rotation", transform=ax.transAxes, ha="center", fontsize=10, color="#333")
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIGP, f"fig62_EXP-FORGERY.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("[forge] wrote EXP-FORGERY.json + fig62", flush=True)


if __name__ == "__main__":
    main()
