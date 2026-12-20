"""Exploratory linear-probe transport through paired PCA/orthogonal alignment; includes native and random-map baselines.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, sys, json, time
import numpy as np
import config as C
import geom_common as G
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.linalg import orthogonal_procrustes

OUT = G.exp_dir("EXP-PROBETRANSPORT")
BND = os.environ.get("FEATURE_CACHE_DIR", os.path.join(C.ROOT, "feature_cache"))
K = 128; SEEDS = [0, 1, 2]; FRAC = 0.9
FILES = {("Llama", t): f"reps_Llama_{h}.npy" for t, h in [("sentiment", "sentiment"),
         ("emotion", "emotion"), ("topic", "topic"), ("mmlu", "mmlu")]}
for M in ["Qwen7B", "Qwen15"]:
    FILES.update({(M, t): f"reps_{M}_{h}.npy" for t, h in [("sentiment", "sentiment"),
                 ("emotion", "emotion"), ("topic", "topic"), ("mmlu", "mmlu")]})
PAIRS = [("Llama", "Qwen7B"), ("Qwen7B", "Qwen15")]
TASKS = ["sentiment", "emotion", "topic", "mmlu"]
CH = {"sentiment": 0.5, "emotion": 1 / 6, "topic": 0.25, "mmlu": 0.25}


def U(X):
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1.0
    return X / n


def layer(m, t):
    R = np.load(os.path.join(BND, FILES[(m, t)]), mmap_mode="r"); L = R.shape[1] - 1
    return U(np.array(R[:, int(round(FRAC * L)), :]))


def labels():
    from datasets import load_dataset
    y = {}
    ds = load_dataset("stanfordnlp/sst2", split="train")
    pos = [s for s, l in zip(ds["sentence"], ds["label"]) if l == 1 and 4 <= len(s.split()) <= 30][:200]
    neg = [s for s, l in zip(ds["sentence"], ds["label"]) if l == 0 and 4 <= len(s.split()) <= 30][:200]
    y["sentiment"] = np.array([1] * len(pos) + [0] * len(neg))
    ds = load_dataset("dair-ai/emotion", split="train"); b = {}
    for t, l in zip(ds["text"], ds["label"]):
        if 3 <= len(t.strip().split()) <= 40:
            b.setdefault(l, [])
            if len(b[l]) < 100: b[l].append(t)
    y["emotion"] = np.array(sum([[i] * len(b[c]) for i, c in enumerate(sorted(b))], []))
    ds = load_dataset("fancyzhx/ag_news", split="train"); b = {}
    for t, l in zip(ds["text"], ds["label"]):
        if 5 <= len(t.strip().split()) <= 60:
            b.setdefault(l, [])
            if len(b[l]) < 150: b[l].append(t)
    y["topic"] = np.array(sum([[i] * len(b[c]) for i, c in enumerate(sorted(b))], []))
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = np.random.default_rng(0); idx = rng.permutation(len(ds)); bb = {0: [], 1: [], 2: [], 3: []}; ym = []
    for i in idx:
        r = ds[int(i)]; a = r["answer"]
        if a not in (0, 1, 2, 3) or len(r["choices"]) != 4 or len(bb[a]) >= 150: continue
        bb[a].append(1); ym.append(a)
        if all(len(bb[k]) >= 150 for k in bb): break
    y["mmlu"] = np.array(ym)
    return y


def main():
    t0 = time.time(); Y = labels(); rows = []
    for src, tgt in PAIRS:
        for tk in TASKS:
            y = Y[tk]; n = len(y); ch = CH[tk]
            nat_, tr_, rnd_ = [], [], []
            for sd in SEEDS:
                As, At = layer(src, tk), layer(tgt, tk)
                tri = np.random.default_rng(100 + sd).permutation(n); tr, te = tri[:int(0.7 * n)], tri[int(0.7 * n):]
                pA = PCA(K, random_state=sd).fit(As[tr]); pB = PCA(K, random_state=sd).fit(At[tr])
                proj = lambda p, X: (lambda Z: Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9))(p.transform(X)).astype(np.float64)
                A, B = proj(pA, As), proj(pB, At)
                Rm, _ = orthogonal_procrustes(A[tr], B[tr])
                Rr = np.linalg.qr(np.random.default_rng(1).standard_normal((K, K)))[0]
                clfA = LogisticRegression(max_iter=2000).fit(A[tr], y[tr])
                nat = LogisticRegression(max_iter=2000).fit(B[tr], y[tr]).score(B[te], y[te])
                # transport probe: features in A-space -> classify B via B @ R^T using A's weights
                # equivalent: score B[te] with a classifier acting on (B @ R^T) (R orthogonal: A~B R^T)
                acc_t = clfA.score(B[te] @ Rm.T, y[te])
                acc_r = clfA.score(B[te] @ Rr.T, y[te])
                nat_.append(nat); tr_.append(acc_t); rnd_.append(acc_r)
            ret = (np.mean(tr_) - ch) / (np.mean(nat_) - ch) if np.mean(nat_) > ch + 1e-6 else np.nan
            rows.append({"pair": f"{src}->{tgt}", "task": tk, "native": float(np.mean(nat_)),
                         "transported": float(np.mean(tr_)), "transported_sd": float(np.std(tr_)),
                         "random": float(np.mean(rnd_)), "chance": ch, "retention": float(ret)})
            r = rows[-1]
            print(f"[probe] {src}->{tgt} {tk:9s} native={r['native']:.3f} transported={r['transported']:.3f}"
                  f"±{r['transported_sd']:.3f} random={r['random']:.3f} ret={r['retention']:+.2f}", flush=True)
    G.write_json("EXP-PROBETRANSPORT", "EXP-PROBETRANSPORT.json", G.envelope("EXP-PROBETRANSPORT", {"K": K}, {"rows": rows}, t0))
    print(f"[probe] DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
