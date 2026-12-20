"""Comparison of ridge regression, PCA/orthogonal Procrustes and CCA for representation alignment.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time
import numpy as np

import config as C
import geom_common as G
from geom_xmodel import reps_model, build_groups, unit, A_PATH, B_PATH
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import Ridge
from scipy.linalg import orthogonal_procrustes
from sklearn.metrics import roc_auc_score

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 0
K_PCA = 128
K_CCA = 40
GROUPS_F = os.path.join(G.exp_dir("EXP-XMODEL"), "results", "groups.json")


def pairs(gid):
    pos = [(i, j) for i in range(len(gid)) for j in range(i + 1, len(gid)) if gid[i] == gid[j]]
    rng = np.random.default_rng(SEED)
    neg = []
    while len(neg) < len(pos):
        i, j = int(rng.integers(len(gid))), int(rng.integers(len(gid)))
        if gid[i] != gid[j]:
            neg.append((i, j))
    return pos, neg


def within_model_lstar(R, gid):
    pos, neg = pairs(gid)
    aucs = []
    for l in range(R.shape[1]):
        X = unit(R[:, l, :].astype(np.float32)); S = X @ X.T
        sc = [S[i, j] for i, j in pos] + [S[i, j] for i, j in neg]
        lab = [1] * len(pos) + [0] * len(neg)
        aucs.append(roc_auc_score(lab, sc))
    return int(np.argmax(aucs)), np.array(aucs)


def split(gid):
    ug = np.unique(gid); np.random.default_rng(SEED).shuffle(ug)
    trg = set(ug[:int(0.7 * len(ug))].tolist())
    tr = np.array([i for i in range(len(gid)) if gid[i] in trg])
    te = np.array([i for i in range(len(gid)) if gid[i] not in trg])
    return tr, te


def retr(Aproj, Bproj, gte):
    A, B = unit(Aproj), unit(Bproj); S = A @ B.T
    same = float(np.mean(S.argmax(1) == np.arange(len(A))))
    np.fill_diagonal(S, -2)
    para = float(np.mean(gte[S.argmax(1)] == gte))
    return same, para


def align(XA, XB, gid):
    tr, te = split(gid); gte = gid[te]
    A, B = unit(XA.astype(np.float32)), unit(XB.astype(np.float32))
    out = {}
    # 1) ridge full-dim
    R = Ridge(alpha=100.0).fit(A[tr], B[tr])
    out["ridge"] = retr(R.predict(A[te]), B[te], gte)
    # 2) PCA -> orthogonal Procrustes
    pa, pb = PCA(K_PCA).fit(A[tr]), PCA(K_PCA).fit(B[tr])
    PA, PB = pa.transform(A), pb.transform(B)
    Rm, _ = orthogonal_procrustes(PA[tr], PB[tr])
    out["procrustes"] = retr(PA[te] @ Rm, PB[te], gte)
    # 3) CCA (fragile -> non-fatal; ridge/procrustes are the load-bearing aligners)
    try:
        cca = CCA(n_components=K_CCA, max_iter=1000).fit(A[tr], B[tr])
        ca, cb = cca.transform(A[te], B[te])  # pass both views -> (x_scores, y_scores)
        out["cca"] = retr(ca, cb, gte)
        out["cca_mean_corr"] = float(np.nanmean([np.corrcoef(ca[:, k], cb[:, k])[0, 1]
                                                 for k in range(ca.shape[1])]))
    except Exception as e:
        out["cca"] = (float("nan"), float("nan")); out["cca_mean_corr"] = float("nan")
    return out


def main():
    t0 = time.time()
    if os.path.exists(GROUPS_F):
        groups = json.load(open(GROUPS_F)); print(f"[xmodel2] loaded {len(groups)} cached groups", flush=True)
    else:
        print("[xmodel2] regenerating paraphrase triplets ...", flush=True)
        groups = build_groups(); G.write_json("EXP-XMODEL", "groups.json", groups)
    sents = [x for g in groups for x in g]; gid = np.repeat(np.arange(len(groups)), 3)

    print("[xmodel2] forwarding A=Llama ...", flush=True); A, La = reps_model(A_PATH, sents)
    print("[xmodel2] forwarding B=Qwen ...", flush=True); B, Lb = reps_model(B_PATH, sents)
    lsA, aucA = within_model_lstar(A, gid)
    lsB, aucB = within_model_lstar(B, gid)
    print(f"[xmodel2] own L*: A=L{lsA} (AUC {aucA[lsA]:.2f}), B=L{lsB} (AUC {aucB[lsB]:.2f})", flush=True)

    res = {"lexical_L0": align(A[:, 0, :], B[:, 0, :], gid),
           "functional_ownLstar": align(A[:, lsA, :], B[:, lsB, :], gid)}
    cs = 1.0 / len(split(gid)[1])
    for name, r in res.items():
        print(f"\n[{name}]  (same-sentence chance {cs:.3f})", flush=True)
        for k in ["ridge", "procrustes", "cca"]:
            print(f"   {k:11s}: same@1={r[k][0]:.3f}  paraphrase@1={r[k][1]:.3f}", flush=True)
        print(f"   cca_mean_corr={r['cca_mean_corr']:.3f}", flush=True)

    out = {"L_star_A": lsA, "L_star_B": lsB, "results": res, "chance_same": cs,
           "models": {"A": "Llama-3.1-8B", "B": "Qwen2.5-1.5B"}}
    G.write_json("EXP-XMODEL", "EXP-XMODEL2.json", G.envelope("EXP-XMODEL", {"seed": SEED}, out, t0))

    # figure: within-model paraphrase AUC by (relative) depth + alignment bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(np.linspace(0, 1, len(aucA)), aucA, "-o", ms=3, label=f"Llama (L*={lsA})", color="#0F4D92")
    ax1.plot(np.linspace(0, 1, len(aucB)), aucB, "-s", ms=3, label=f"Qwen (L*={lsB})", color="#B64342")
    ax1.axhline(0.5, color="gray", ls=":"); ax1.set_xlabel("relative depth"); ax1.set_ylabel("within-model paraphrase AUC")
    ax1.set_title("Each model's own functional layer"); ax1.legend(fontsize=8)
    methods = ["ridge", "procrustes", "cca"]
    x = np.arange(len(methods)); w = 0.35
    ax2.bar(x - w/2, [res["lexical_L0"][m][1] for m in methods], w, label="lexical L0", color="#CFCECE", edgecolor="k")
    ax2.bar(x + w/2, [res["functional_ownLstar"][m][1] for m in methods], w, label="functional L*", color="#0F4D92", edgecolor="k")
    ax2.axhline(res["functional_ownLstar"]["ridge"][1] * 0 + np.mean([res["lexical_L0"][m][1] for m in methods]), color="gray", ls=":")
    ax2.set_xticks(x); ax2.set_xticklabels(methods); ax2.set_ylabel("paraphrase-transfer@1 (cross-model)")
    ax2.set_title("Functional aligns across models; lexical doesn't"); ax2.legend(fontsize=8)
    fig.tight_layout()
    o = os.path.join(G.exp_dir("EXP-XMODEL"), "figs", "xmodel_align.png")
    fig.savefig(o, dpi=140, bbox_inches="tight"); fig.savefig(o.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote results/EXP-XMODEL2.json + figs/xmodel_align.png", flush=True)


if __name__ == "__main__":
    main()
