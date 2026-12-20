"""Visual-to-text feature mapping using ridge regression and an MLP on paired image features and class-name embeddings.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, time, json
import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from torchvision import transforms as T
from datasets import load_dataset
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = os.environ.get("RESEARCH_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DINO_ID = os.environ.get("DINO_ID", os.path.join(ROOT, "models/dinov3-vitl16"))
DSET = os.environ.get("DSET", "cifar100")
LLAMA = os.environ.get("LLAMA_MODEL", os.path.join(ROOT, "models/Llama-3.1-8B"))
SEED = 0
# dataset -> (hf repo, img key, label key, N per class)
DSCFG = {"cifar100": ("uoft-cs/cifar100", "img", "fine_label", 20),
         "stl10": ("tanganke/stl10", "image", "label", 80)}
TAG = f"{DSET}_{os.path.basename(DINO_ID).replace('dinov3-','')}"
RESDIR = os.path.join(ROOT, "experiments/activation_geometry/EXP-DINO/results")
FIGDIR = os.path.join(ROOT, "experiments/activation_geometry/EXP-DINO/figs")
os.makedirs(RESDIR, exist_ok=True); os.makedirs(FIGDIR, exist_ok=True)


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
            h = m(pixel_values=px).last_hidden_state[:, 0]      # CLS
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
    return out                                                  # [P, L+1, d]


BRIDGE = os.environ.get("BRIDGE", "ridge")


def fit_predict(Xtr, Ytr, Xte):
    if BRIDGE == "ridge":
        return Ridge(alpha=100.0).fit(Xtr, Ytr).predict(Xte)
    dev = "cuda"
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    Yt = torch.tensor(Ytr, dtype=torch.float32, device=dev)
    Yt = Yt / Yt.norm(dim=1, keepdim=True).clamp_min(1e-9)
    Xe = torch.tensor(Xte, dtype=torch.float32, device=dev)
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 1024), torch.nn.GELU(),
                              torch.nn.Dropout(0.1), torch.nn.Linear(1024, Yt.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(400):
        opt.zero_grad(); p = net(Xt); pn = p / p.norm(dim=1, keepdim=True).clamp_min(1e-9)
        loss = (1 - (pn * Yt).sum(1)).mean()                    # cosine loss
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(Xe).cpu().numpy()


def bridge_eval(Dino, Tvec, labels, rng):
    """Tvec: [C, d] class-name vectors at one layer; labels: [N] class id per image."""
    D = unit(Dino); Tn = unit(Tvec)
    Y = Tn[labels]                                              # [N, d] per-image target
    C = len(Tn); N = len(D)
    # (a) held-out IMAGES (all classes seen)
    idx = rng.permutation(N); tr, te = idx[:int(0.7 * N)], idx[int(0.7 * N):]
    P = unit(fit_predict(D[tr], Y[tr], D[te]))
    acc_img = float(np.mean((P @ Tn.T).argmax(1) == labels[te]))
    # (b) held-out CLASSES (zero-shot to unseen classes)
    cls = rng.permutation(C); trc = set(cls[:int(0.7 * C)].tolist()); tec = sorted(set(cls[int(0.7 * C):].tolist()))
    tri = np.array([i for i in range(N) if labels[i] in trc])
    tei = np.array([i for i in range(N) if labels[i] not in trc])
    P2 = unit(fit_predict(D[tri], Y[tri], D[tei]))
    Tec = unit(Tvec[tec]); remap = {c: j for j, c in enumerate(tec)}
    pred = P2 @ Tec.T
    acc_cls = float(np.mean(pred.argmax(1) == np.array([remap[labels[i]] for i in tei])))
    return acc_img, acc_cls, len(tec)


def main():
    t0 = time.time(); rng = np.random.default_rng(SEED)
    repo, imgk, labk, n_per = DSCFG[DSET]
    ds = load_dataset(repo, split="test")
    names = ds.features[labk].names
    labels_all = np.array(ds[labk])
    sel = []
    for c in range(len(names)):
        ci = np.where(labels_all == c)[0]
        sel += list(rng.choice(ci, size=min(n_per, len(ci)), replace=False))
    sel = np.array(sel); rng.shuffle(sel)
    images = [ds[int(i)][imgk] for i in sel]; labels = labels_all[sel]
    print(f"[dino] {DSET} {len(images)} images, {len(names)} classes, DINO={os.path.basename(DINO_ID)}", flush=True)

    print("[dino] DINOv3 image features ...", flush=True)
    Dino = dino_feats(images)
    print("[dino] Llama class-name features ...", flush=True)
    phrases = ["a photo of a " + n.replace("_", " ") for n in names]
    Tall = llama_text_feats(phrases)                            # [C, L+1, d]

    # DINO native linear-probe baseline (70/30)
    ntr = int(0.7 * len(Dino)); sc = StandardScaler().fit(Dino[:ntr])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Dino[:ntr]), labels[:ntr])
    dino_native = float(clf.score(sc.transform(Dino[ntr:]), labels[ntr:]))

    L = Tall.shape[1]
    layers = list(range(0, L, 3))
    rows = []
    for li in layers:
        ai, ac, ntec = bridge_eval(Dino, Tall[:, li, :], labels, np.random.default_rng(SEED))
        rows.append((li, ai, ac, ntec))
        print(f"  Llama layer {li:2d}: bridge held-out-IMAGES acc={ai:.3f} (chance {1/len(names):.3f}) | "
              f"held-out-CLASSES acc={ac:.3f} (chance {1/ntec:.3f})", flush=True)
    best = max(rows, key=lambda r: r[1])
    out = {"dino": DINO_ID, "n_images": len(images), "n_classes": len(names),
           "dino_native_probe_acc": dino_native, "chance": 1.0 / len(names),
           "by_layer": [{"layer": r[0], "acc_heldout_images": r[1], "acc_heldout_classes": r[2]} for r in rows],
           "best_layer": best[0], "best_heldout_images": best[1]}
    out["tag"] = TAG; out["bridge"] = BRIDGE
    json.dump(out, open(os.path.join(RESDIR, f"EXP-DINO_{TAG}_{BRIDGE}.json"), "w"), indent=2)
    print(f"\n[Exploratory depth sweep] DINO native probe={dino_native:.3f}; BEST bridge held-out-images={best[1]:.3f} "
          f"@Llama-L{best[0]} (chance {1/len(names):.3f}); held-out-CLASSES={best[2]:.3f}", flush=True)
    real = best[1] > 5 * (1 / len(names))
    print("[Exploratory check] " + ("The best observed image-classification score meets the exploratory threshold"
                          if real else "Exploratory threshold was not met"), flush=True)
    print(f"  elapsed {time.time()-t0:.0f}s; wrote EXP-DINO.json", flush=True)


if __name__ == "__main__":
    main()
