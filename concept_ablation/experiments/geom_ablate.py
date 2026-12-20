"""Exploratory measurement of how class-discriminant subspace projection affects fixed linear readouts in a locally held language model.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, time, json, hashlib
import numpy as np
import torch

import config as C
import geom_common as G
def unit(X):
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

from sklearn.linear_model import LogisticRegression

OUT = G.exp_dir("EXP-ABLATE"); RESC = os.path.join(OUT, "results")
FIGP = os.path.join(C.ROOT, "figures")
QWEN = os.path.join(C.MODELS, "Qwen2.5-1.5B")
SEEDS = [0, 1]; N_PER = 90; DEV = "cuda"


def U_(X):
    return unit(np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))


# ---------------- tasks ----------------
def t_sentiment():
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train")
    pos = [s.strip() for s, l in zip(ds["sentence"], ds["label"]) if l == 1 and 4 <= len(s.split()) <= 30][:2*N_PER]
    neg = [s.strip() for s, l in zip(ds["sentence"], ds["label"]) if l == 0 and 4 <= len(s.split()) <= 30][:2*N_PER]
    return "Sentiment", pos + neg, np.array([1]*len(pos)+[0]*len(neg)), 0.5, 96


def t_emotion():
    from datasets import load_dataset
    ds = load_dataset("dair-ai/emotion", split="train"); b = {}
    for t, l in zip(ds["text"], ds["label"]):
        t = t.strip()
        if 3 <= len(t.split()) <= 40:
            b.setdefault(l, [])
            if len(b[l]) < N_PER: b[l].append(t)
    cl = sorted(b); s = []; y = []
    for i, c in enumerate(cl): s += b[c]; y += [i]*len(b[c])
    return "Emotion", s, np.array(y), 1/len(cl), 96


def t_topic():
    from datasets import load_dataset
    ds = load_dataset("fancyzhx/ag_news", split="train"); b = {}
    for t, l in zip(ds["text"], ds["label"]):
        t = t.strip().replace("\\", " ")
        if 5 <= len(t.split()) <= 60:
            b.setdefault(l, [])
            if len(b[l]) < N_PER: b[l].append(t)
    cl = sorted(b); s = []; y = []
    for i, c in enumerate(cl): s += b[c]; y += [i]*len(b[c])
    return "Topic", s, np.array(y), 1/len(cl), 110


def t_mmlu():
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = np.random.default_rng(0); idx = rng.permutation(len(ds))
    b = {0: [], 1: [], 2: [], 3: []}; s = []; y = []
    for i in idx:
        r = ds[int(i)]; a = r["answer"]
        if a not in (0,1,2,3) or len(r["choices"]) != 4 or len(b[a]) >= N_PER: continue
        b[a].append(1); s.append(C.build_prompt(r["question"], r["choices"])); y.append(a)
        if all(len(b[k]) >= N_PER for k in b): break
    return "MMLU", s, np.array(y), 0.25, 320


TASKS = [t_sentiment, t_emotion, t_topic, t_mmlu]


class QwenAblator:
    def __init__(self, path=QWEN):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        tok.padding_side = "right"; self.tok = tok
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).model.to(DEV).eval()
        self.layers = self.model.layers; self.nl = self.model.config.num_hidden_layers + 1
        self.d = self.model.config.hidden_size

    def run(self, texts, Udict=None, batch=8, max_len=320):
        """Udict: {layer_index(1..L): np.array[d,k] orthonormal} project-out at that layer; None=clean.
        Returns last-token reps [n, nl, d]."""
        handles = []
        if Udict:
            for l, Umat in Udict.items():
                Ut = torch.from_numpy(Umat.astype(np.float32)).to(DEV)  # [d,k]
                mod = self.layers[l - 1]
                def mk(Ut):
                    def hook(m, i, o):
                        h = o[0]; proj = (h.float() @ Ut) @ Ut.T
                        return ((h.float() - proj).to(h.dtype),) + tuple(o[1:])
                    return hook
                handles.append(mod.register_forward_hook(mk(Ut)))
        out = np.empty((len(texts), self.nl, self.d), np.float16)
        try:
            for s in range(0, len(texts), batch):
                enc = self.tok(texts[s:s+batch], return_tensors="pt", padding=True, truncation=True,
                               max_length=max_len, add_special_tokens=True).to(DEV)
                last = enc["attention_mask"].sum(1) - 1; bi = torch.arange(len(last), device=DEV)
                with torch.no_grad():
                    hs = self.model(**enc, output_hidden_states=True).hidden_states
                for li in range(self.nl):
                    out[s:s+batch, li] = hs[li][bi, last].to(torch.float16).cpu().numpy()
        finally:
            for h in handles: h.remove()
        return out


def discriminant(reps_layer, y, k):
    """top-k orthonormal class-mean directions at one layer (from given rows)."""
    cls = sorted(set(y.tolist())); mus = np.stack([reps_layer[y == c].mean(0) for c in cls])
    mus = mus - mus.mean(0, keepdims=True)
    # PCA of class means -> top k
    Uc, S, Vt = np.linalg.svd(mus, full_matrices=False)
    B = Vt[:k].T  # [d,k]
    q, _ = np.linalg.qr(B)
    return q[:, :k]


def main():
    t0 = time.time()
    tdefs = [tf() for tf in TASKS]
    names = [t[0] for t in tdefs]
    print(f"[ablate] tasks {names}", flush=True)
    ab = QwenAblator()
    # clean reps per task (cached)
    clean = {}
    for nm, s, y, ch, ml in tdefs:
        h = hashlib.sha1((nm + "|" + "|".join(s)).encode()).hexdigest()[:10]
        f = os.path.join(RESC, f"clean_{nm}_{h}.npy")
        clean[nm] = np.load(f) if os.path.exists(f) else None
        if clean[nm] is None:
            print(f"[ablate] clean forward {nm} ...", flush=True)
            clean[nm] = ab.run(s, None, max_len=ml); np.save(f, clean[nm])
    L = ab.nl - 1
    kmap = {nm: (len(set(y.tolist())) - 1) for nm, s, y, ch, ml in tdefs}

    targets = names + ["Random"]
    retent = {t: {m: [] for m in names} for t in targets}
    absacc = {t: {m: [] for m in names} for t in targets}
    cleanacc = {m: [] for m in names}
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        # per task: split, readout layer (best clean val acc), probe, clean acc
        spl = {}; R = {}; probe = {}; ydict = {}
        for nm, s, y, ch, ml in tdefs:
            idx = rng.permutation(len(y)); tr, te = idx[:int(0.7*len(y))], idx[int(0.7*len(y)):]
            spl[nm] = (tr, te); ydict[nm] = y
            # readout layer = best clean val acc (within train)
            p = rng.permutation(len(tr)); fit, val = tr[p[:int(0.7*len(tr))]], tr[p[int(0.7*len(tr)):]]
            best, bl = -1, L
            for l in range(1, L+1):
                X = U_(clean[nm][:, l, :])
                a = LogisticRegression(max_iter=1200).fit(X[fit], y[fit]).score(X[val], y[val])
                if a > best: best, bl = a, l
            R[nm] = bl
            X = U_(clean[nm][:, bl, :])
            probe[nm] = LogisticRegression(max_iter=2000).fit(X[tr], y[tr])
            cleanacc[nm].append(float(probe[nm].score(X[te], y[te])))
        # build per-target ablation directions (all layers) from clean train reps
        for target in targets:
            if target == "Random":
                k = 3
                Ud = {}
                for l in range(1, L+1):
                    M = rng.normal(size=(ab.d, k)); q, _ = np.linalg.qr(M); Ud[l] = q[:, :k]
            else:
                k = kmap[target]; tr = spl[target][0]; y = ydict[target]
                Ud = {l: discriminant(clean[target][tr][:, l, :].astype(np.float32), y[tr], k) for l in range(1, L+1)}
            for (nm, s, y2, ch, ml) in tdefs:
                ab_reps = ab.run(s, Ud, max_len=ml)
                te = spl[nm][1]; X = U_(ab_reps[:, R[nm], :])
                a = float(probe[nm].score(X[te], ydict[nm][te]))
                absacc[target][nm].append(a)
            print(f"[ablate] seed{sd} target={target}: " +
                  " ".join(f"{m}={np.mean(absacc[target][m][-1:]):.2f}" for m in names), flush=True)

    # retention = ablated/clean
    chance = {nm: ch for nm, s, y, ch, ml in tdefs}
    mat = np.zeros((len(targets), len(names)))
    for i, t in enumerate(targets):
        for j, m in enumerate(names):
            ca = np.mean(cleanacc[m]); aa = np.mean(absacc[t][m])
            mat[i, j] = aa / ca if ca > 0 else np.nan
    res = {"model": "Qwen2.5-1.5B", "tasks": names, "chance": chance, "seeds": SEEDS,
           "clean_acc": {m: float(np.mean(cleanacc[m])) for m in names},
           "ablated_acc": {t: {m: float(np.mean(absacc[t][m])) for m in names} for t in targets},
           "retention_matrix": mat.tolist(), "rows": targets, "cols": names}
    G.write_json("EXP-ABLATE", "EXP-ABLATE.json", G.envelope("EXP-ABLATE", {"seeds": SEEDS}, res, t0))
    print("\n[ablate] clean acc:", {m: round(np.mean(cleanacc[m]), 2) for m in names}, flush=True)
    print("[ablate] retention matrix (rows=ablated, cols=measured):")
    for i, t in enumerate(targets):
        print(f"   {t:9s} " + " ".join(f"{mat[i,j]:.2f}" for j in range(len(names))), flush=True)

    # ---------- figure (retention; dark = destroyed) ----------
    import matplotlib; matplotlib.use("Agg")
    import matplotlib as mpl, matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 11, "axes.labelsize": 12})
    # 1 = intact (light), 0 = destroyed (dark blue)
    CMAP = LinearSegmentedColormap.from_list("pbr", ["#3F6CA6", "#6E97CC", "#A9C4E6", "#DCE6F4", "#FBFCFE"])
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    im = ax.imshow(np.clip(mat, 0, 1.1), cmap=CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_yticks(range(len(targets))); ax.set_yticklabels(targets)
    ax.set_xlabel("Measured capability (retention = ablated / clean)")
    ax.set_ylabel("Ablated capability")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5,
                color=("white" if v < 0.45 else "#333"))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Retention (1 = intact, 0 = destroyed)")
    ax.set_frame_on(False)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIGP, f"fig31_EXP-ABLATE_selective.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "figs", "ablate.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ablate] wrote EXP-ABLATE.json + fig31 ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
