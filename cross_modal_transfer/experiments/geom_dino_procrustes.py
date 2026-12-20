"""Visual-to-text prototype classification using paired PCA and orthogonal Procrustes without gradient-based adapter training.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, time, json
import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from torchvision import transforms as T
from datasets import load_dataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.linalg import orthogonal_procrustes

ROOT = os.environ.get("RESEARCH_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DINO_ID = os.environ.get("DINO_ID", os.path.join(ROOT, "models/dinov3-vitl16"))
LLAMA = os.environ.get("LLAMA_MODEL", os.path.join(ROOT, "models/Llama-3.1-8B"))
RESDIR = os.path.join(ROOT, "experiments/activation_geometry/EXP-DINO-PROC/results")
FIGDIR = os.path.join(ROOT, "experiments/activation_geometry/EXP-DINO-PROC/figs")
FIGP = os.path.join(ROOT, "figures")
for d in (RESDIR, FIGDIR, FIGP):
    os.makedirs(d, exist_ok=True)
SEED = 0
K_REQ = 64
DSCFG = {"stl10": ("tanganke/stl10", "image", "label", 80),
         "cifar100": ("uoft-cs/cifar100", "img", "fine_label", 20)}


def unit(X):
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def dino_feats(images, batch=32):
    m = AutoModel.from_pretrained(DINO_ID).to("cuda").eval()
    tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    for s in range(0, len(images), batch):
        px = torch.stack([tf(im.convert("RGB")) for im in images[s:s + batch]]).to("cuda", torch.float32)
        with torch.no_grad():
            h = m(pixel_values=px).last_hidden_state[:, 0]
        out.append(h.float().cpu().numpy())
        if s % 320 == 0:
            print(f"  dino {s}/{len(images)}", flush=True)
    del m; torch.cuda.empty_cache()
    return np.concatenate(out)


def llama_text_feats(phrases, batch=16):
    tok = AutoTokenizer.from_pretrained(LLAMA)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    m = AutoModelForCausalLM.from_pretrained(LLAMA, torch_dtype=torch.bfloat16).to("cuda").eval()
    out = None
    for s in range(0, len(phrases), batch):
        enc = tok(phrases[s:s + batch], return_tensors="pt", padding=True).to("cuda")
        last = enc["attention_mask"].sum(1) - 1
        with torch.no_grad():
            hs = m(**enc, output_hidden_states=True).hidden_states
        if out is None:
            out = np.empty((len(phrases), len(hs), hs[0].shape[-1]), dtype=np.float32)
        for li in range(len(hs)):
            h = hs[li]
            out[s:s + batch, li] = h[torch.arange(h.shape[0]), last].float().cpu().numpy()
    del m; torch.cuda.empty_cache()
    return out


def procrustes_classify(Dtr, Ytr, Dte, protos, K):
    """Fit Procrustes (DINO->text) on train pairs; classify test by nearest prototype.

    Dtr,Dte: image feats. Ytr: per-train-image text target. protos: [C,d] candidate
    class-name vectors. All in raw space; we unit + PCA + rotate inside.
    """
    muD = Dtr.mean(0); muY = Ytr.mean(0)
    uDtr = (Dtr - muD) / (np.linalg.norm(Dtr - muD, axis=1, keepdims=True) + 1e-9)
    uYtr = (Ytr - muY) / (np.linalg.norm(Ytr - muY, axis=1, keepdims=True) + 1e-9)
    Kx = int(min(K, uDtr.shape[0] - 1, uDtr.shape[1], len(np.unique(Ytr, axis=0)) - 1))
    Kx = max(Kx, 2)
    px = PCA(Kx, random_state=SEED).fit(uDtr)
    py = PCA(Kx, random_state=SEED).fit(uYtr)
    R, _ = orthogonal_procrustes(px.transform(uDtr), py.transform(uYtr))
    uDte = (Dte - muD) / (np.linalg.norm(Dte - muD, axis=1, keepdims=True) + 1e-9)
    Z = px.transform(uDte) @ R
    uP = (protos - muY) / (np.linalg.norm(protos - muY, axis=1, keepdims=True) + 1e-9)
    P = py.transform(uP)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
    return (Z @ P.T).argmax(1)              # predicted prototype index per test image


def eval_layer(Dino, Tvec, labels, rng):
    C = len(Tvec); N = len(Dino); Y = Tvec[labels]
    # (a) held-out images, all classes seen
    idx = rng.permutation(N); tr, te = idx[:int(0.7 * N)], idx[int(0.7 * N):]
    pred = procrustes_classify(Dino[tr], Y[tr], Dino[te], Tvec, K_REQ)
    acc_img = float(np.mean(pred == labels[te]))
    # (b) zero-shot to unseen classes
    cls = rng.permutation(C); trc = set(cls[:int(0.7 * C)].tolist())
    tec = sorted(set(cls[int(0.7 * C):].tolist()))
    tri = np.array([i for i in range(N) if labels[i] in trc])
    tei = np.array([i for i in range(N) if labels[i] not in trc])
    remap = {c: j for j, c in enumerate(tec)}
    pred2 = procrustes_classify(Dino[tri], Y[tri], Dino[tei], Tvec[tec], K_REQ)
    acc_cls = float(np.mean(pred2 == np.array([remap[labels[i]] for i in tei])))
    return acc_img, acc_cls, len(tec)


def run_dataset(dset):
    rng = np.random.default_rng(SEED)
    repo, imgk, labk, n_per = DSCFG[dset]
    ds = load_dataset(repo, split="test")
    names = ds.features[labk].names
    labels_all = np.array(ds[labk])
    sel = []
    for c in range(len(names)):
        ci = np.where(labels_all == c)[0]
        sel += list(rng.choice(ci, size=min(n_per, len(ci)), replace=False))
    sel = np.array(sel); rng.shuffle(sel)
    images = [ds[int(i)][imgk] for i in sel]; labels = labels_all[sel]
    print(f"[dino-proc] {dset}: {len(images)} images, {len(names)} classes", flush=True)

    fcache = os.path.join(RESDIR, f"feats_{dset}.npz")
    if os.path.exists(fcache):
        z = np.load(fcache); Dino, Tall = z["dino"], z["text"]
        print("[dino-proc] loaded cached feats", flush=True)
    else:
        Dino = dino_feats(images)
        phrases = ["a photo of a " + n.replace("_", " ") for n in names]
        Tall = llama_text_feats(phrases)
        np.savez(fcache, dino=Dino, text=Tall)

    # DINO native-probe baseline
    ntr = int(0.7 * len(Dino)); sc = StandardScaler().fit(Dino[:ntr])
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Dino[:ntr]), labels[:ntr])
    dino_native = float(clf.score(sc.transform(Dino[ntr:]), labels[ntr:]))

    L = Tall.shape[1]; layers = list(range(0, L, 3))
    rows = []
    for li in layers:
        ai, ac, ntec = eval_layer(Dino, Tall[:, li, :], labels, np.random.default_rng(SEED))
        rows.append({"layer": li, "acc_heldout_images": ai, "acc_heldout_classes": ac,
                     "n_unseen": ntec})
        print(f"   Llama L{li:2d}: seen-images={ai:.3f} | zero-shot-unseen={ac:.3f} "
              f"(chance img {1/len(names):.3f}, unseen {1/ntec:.3f})", flush=True)
    return {"dataset": dset, "n_images": len(images), "n_classes": len(names),
            "dino_native": dino_native, "chance": 1.0 / len(names),
            "by_layer": rows,
            "best_seen": max(r["acc_heldout_images"] for r in rows),
            "best_unseen": max(r["acc_heldout_classes"] for r in rows)}


def main():
    t0 = time.time()
    out = {}
    for dset in ["stl10", "cifar100"]:
        out[dset] = run_dataset(dset)
        print(f"[dino-proc] {dset}: native={out[dset]['dino_native']:.3f}  "
              f"best seen={out[dset]['best_seen']:.3f}  best zero-shot={out[dset]['best_unseen']:.3f}", flush=True)
    json.dump({"method": "training-free Procrustes (no SGD, no OT)", "K": K_REQ,
               "results": out, "elapsed_sec": round(time.time() - t0, 1)},
              open(os.path.join(RESDIR, "EXP-DINO-PROC.json"), "w"), indent=2)

    # figure: seen + zero-shot vs Llama layer, both datasets
    import matplotlib; matplotlib.use("Agg")
    import matplotlib as mpl, matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 11,
                         "axes.labelsize": 12, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 0.9, "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1))
    for ax, dset in zip(axes, ["stl10", "cifar100"]):
        r = out[dset]; L = [b["layer"] for b in r["by_layer"]]
        seen = [b["acc_heldout_images"] for b in r["by_layer"]]
        uns = [b["acc_heldout_classes"] for b in r["by_layer"]]
        ax.plot(L, seen, "-o", ms=4.5, lw=2.2, color="#9DB0D8", mfc="white",
                mec="#9DB0D8", label="Seen classes (held-out images)")
        ax.plot(L, uns, "-s", ms=4.5, lw=2.2, color="#E29AA0", mfc="white",
                mec="#E29AA0", label="Unseen classes (zero-shot)")
        ax.axhline(r["dino_native"], ls="--", lw=1.3, color="#7FBEB6")
        ax.text(L[-1], r["dino_native"], " DINO native", color="#5A8F88",
                fontsize=8.5, va="bottom", ha="right")
        ax.axhline(r["chance"], ls=":", lw=1.1, color="#9A9A9A")
        ax.set_xlabel("Llama text layer (Procrustes target)")
        ax.set_ylabel(f"{dset.upper()} accuracy (training-free bridge)")
        ax.set_ylim(0, 1.02 if dset == "stl10" else 0.85)
        ax.legend(loc="center right", fontsize=8.5)
        ax.text(0.5, 1.04, dset.upper(), transform=ax.transAxes, ha="center", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIGP, f"fig20_EXP-DINO-PROC_trainingfree.{ext}"),
                    dpi=600 if ext == "png" else None, bbox_inches="tight")
    fig.savefig(os.path.join(FIGDIR, "dino_proc.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[dino-proc] wrote EXP-DINO-PROC.json + fig20 ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
