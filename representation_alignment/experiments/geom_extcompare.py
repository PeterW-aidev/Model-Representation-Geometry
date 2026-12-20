"""Cached representation comparison using nearest-neighbor overlap, linear CKA, SVCCA and RSA.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, sys, json, time, itertools
import numpy as np
import config as C
import geom_common as G
from scipy.stats import spearmanr

OUT = G.exp_dir("EXP-EXTCOMP")
BND = os.environ.get("FEATURE_CACHE_DIR", os.path.join(C.ROOT, "feature_cache"))
FIGP = os.path.join(C.ROOT, "figures")
K_NN = 10; N_SHUF = 20; N_BOOT = 100; PCA_K = 64
MODELS = {"Llama": "reps_Llama_{}.npy", "Qwen7B": "reps_Qwen7B_{}.npy", "Qwen3B": "reps_Qwen3B_{}.npy",
          "Qwen15": "reps_Qwen15_{}.npy", "Pythia14": "reps_Pythia_{}.npy"}
CORP = {"par": "par", "mmlu": "mmlu"}
PAR_MISSING = {("Qwen3B", "par"), ("Pythia14", "par")}   # those two lack par reps


def U(X):
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1.0
    return X / n


def layer(m, corp, frac):
    R = np.load(os.path.join(BND, MODELS[m].format(CORP[corp])), mmap_mode="r")
    L = R.shape[1] - 1
    return U(np.array(R[:, int(round(frac * L)), :]))


def knn_sets(X, k=K_NN):
    S = X @ X.T; np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, 1)[:, :k]


def mutual_knn(Xa, Xb, perm=None):
    A = knn_sets(Xa); B = knn_sets(Xb if perm is None else Xb[perm])
    if perm is not None:
        # under permuted pairing, i in A corresponds to perm[i] row of B's ORIGINAL indexing;
        # easier: recompute alignment: A-sets in original ids, B-sets of permuted matrix are
        # over permuted ids -> map back
        inv = np.empty(len(perm), int); inv[perm] = np.arange(len(perm))
        B = inv[B]
    return float(np.mean([len(set(A[i]) & set(B[i])) / K_NN for i in range(len(A))]))


def cka(Xa, Xb):
    Xa = Xa - Xa.mean(0); Xb = Xb - Xb.mean(0)
    num = np.linalg.norm(Xa.T @ Xb) ** 2
    den = np.linalg.norm(Xa.T @ Xa) * np.linalg.norm(Xb.T @ Xb)
    return float(num / (den + 1e-12))


def svcca(Xa, Xb, k=PCA_K):
    def white(X):
        X = X - X.mean(0)
        Uu, s, _ = np.linalg.svd(X, full_matrices=False)
        return Uu[:, :k]                      # whitened top-k (unit-variance directions)
    Za, Zb = white(Xa), white(Xb)
    sv = np.linalg.svd(Za.T @ Zb, compute_uv=False)
    return float(np.mean(np.clip(sv, 0, 1)))


def rsa(Xa, Xb):
    def rdm(X):
        S = X @ X.T
        iu = np.triu_indices(len(S), 1)
        return S[iu]
    r, _ = spearmanr(rdm(Xa), rdm(Xb))
    return float(r)


def main():
    t0 = time.time(); rng = np.random.default_rng(0)
    rows = []
    for corp in ["par", "mmlu"]:
        for frac in [0.6, 0.9]:
            avail = [m for m in MODELS if (m, corp) not in PAR_MISSING]
            reps = {m: layer(m, corp, frac) for m in avail}
            n = len(next(iter(reps.values())))
            for a, b in itertools.combinations(avail, 2):
                Xa, Xb = reps[a], reps[b]
                obs = {"mknn": mutual_knn(Xa, Xb), "cka": cka(Xa, Xb),
                       "svcca": svcca(Xa, Xb), "rsa": rsa(Xa, Xb)}
                nulls = {k2: [] for k2 in obs}
                for _ in range(N_SHUF):
                    p = rng.permutation(n)
                    nulls["mknn"].append(mutual_knn(Xa, Xb, perm=p))
                    nulls["cka"].append(cka(Xa, Xb[p]))
                    nulls["svcca"].append(svcca(Xa, Xb[p]))
                    nulls["rsa"].append(rsa(Xa, Xb[p]))
                boot = []
                for _ in range(N_BOOT):
                    idx = rng.choice(n, n, replace=True)
                    boot.append(mutual_knn(Xa[idx], Xb[idx]))
                rec = {"corpus": corp, "frac": frac, "pair": f"{a}|{b}", "n": int(n)}
                for k2 in obs:
                    nl = np.array(nulls[k2])
                    rec[k2] = obs[k2]; rec[k2 + "_null"] = float(nl.mean())
                    rec[k2 + "_p"] = float(np.mean(nl >= obs[k2]))
                rec["mknn_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                rows.append(rec)
                print(f"[{corp} f{frac}] {a:8s}|{b:8s} mkNN={rec['mknn']:.3f} "
                      f"CI[{rec['mknn_ci'][0]:.3f},{rec['mknn_ci'][1]:.3f}] (null {rec['mknn_null']:.3f}) | "
                      f"CKA={rec['cka']:.3f} SVCCA={rec['svcca']:.3f} RSA={rec['rsa']:.3f} "
                      f"p={max(rec['mknn_p'], rec['svcca_p']):.2f}", flush=True)
    G.write_json("EXP-EXTCOMP", "EXP-EXTCOMP.json",
                 G.envelope("EXP-EXTCOMP", {"k": K_NN, "pca_k": PCA_K, "n_shuf": N_SHUF}, {"rows": rows}, t0))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, corp, frac in [(axes[0], "par", 0.6), (axes[1], "mmlu", 0.9)]:
        rs = [r for r in rows if r["corpus"] == corp and r["frac"] == frac]
        rs = sorted(rs, key=lambda r: -r["mknn"])
        x = np.arange(len(rs))
        ax.bar(x, [r["mknn"] for r in rs],
               yerr=[[r["mknn"] - r["mknn_ci"][0] for r in rs], [r["mknn_ci"][1] - r["mknn"] for r in rs]],
               color="#3F6CA6", edgecolor="black", lw=0.5, capsize=2.5, width=0.62, label="mutual-kNN (k=10)")
        ax.plot(x, [r["mknn_null"] for r in rs], "_", color="red", ms=16, label="shuffled null")
        ax.set_xticks(x); ax.set_xticklabels([r["pair"] for r in rs], rotation=45, ha="right", fontsize=7.5)
        ax.set_ylabel("mutual-kNN overlap"); ax.set_title(f"{corp} corpus, frac {frac}", fontsize=10, loc="left")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("EXP-EXTCOMP: our model pairs on the community yardstick (Huh mutual-kNN, k=10) + nulls",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGP, "fig_EXP-EXTCOMP.png"), dpi=220, bbox_inches="tight")
    print(f"[extcomp] DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
