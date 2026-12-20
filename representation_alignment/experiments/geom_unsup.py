"""Exploratory unpaired alignment using structural initialization and self-learning Procrustes. Historical experiments did not establish reliable alignment.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time
import numpy as np

import geom_common as G
from geom_full2 import load_parallel, get_reps_cached, san, N, QWEN
from geom_xmodel import A_PATH
from geom_xmodel2 import within_model_lstar
from geom_xmodel3 import MAMBA
from sklearn.decomposition import PCA
from scipy.linalg import orthogonal_procrustes


def _unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def unsup_align(Aen, Ben, k=60, iters=50, seed=0):
    A, B = san(Aen), san(Ben)
    PA = _unit(PCA(k).fit_transform(A))           # NO whitening -> keep variance structure
    PB = _unit(PCA(k).fit_transform(B))
    n = len(PA)
    # structural init: match points by rotation/permutation-invariant sorted-sim signatures
    sigA = _unit(np.sort(PA @ PA.T, axis=1)); sigB = _unit(np.sort(PB @ PB.T, axis=1))
    seedB = (sigA @ sigB.T).argmax(1)             # each A-point -> B-point with nearest signature
    R, _ = orthogonal_procrustes(PA, PB[seedB])
    # self-learning: iterate mutual-NN matching + Procrustes
    for _ in range(iters):
        S = (PA @ R) @ PB.T
        a2b = S.argmax(1); b2a = S.argmax(0)
        mut = [(i, a2b[i]) for i in range(n) if b2a[a2b[i]] == i]
        if len(mut) < k:
            break
        Rn, _ = orthogonal_procrustes(PA[[m[0] for m in mut]], PB[[m[1] for m in mut]])
        if np.allclose(Rn, R, atol=1e-6):
            R = Rn; break
        R = Rn
    S = (PA @ R) @ PB.T
    same = float(np.mean(S.argmax(1) == np.arange(n)))         # scored with true labels (post hoc)
    nmut = sum(S.argmax(0)[S.argmax(1)[i]] == i for i in range(n))
    return same, int(nmut)


def main():
    t0 = time.time()
    en, fr, de = load_parallel(N)
    texts = en + fr + de; gid = np.tile(np.arange(N), 3)
    MODELS = {"Llama": (A_PATH, "hf"), "Qwen": (QWEN, "hf"), "Mamba": (MAMBA, "mamba")}
    reps, lstar = {}, {}
    for name, (path, kind) in MODELS.items():
        R = get_reps_cached(name, kind, path, texts)          # loads Full-2 cache
        ls, _ = within_model_lstar(R, gid); reps[name] = R; lstar[name] = ls

    out = {}
    print(f"[unsup] chance same@1 ~ {1.0/N:.4f}", flush=True)
    for B in ["Qwen", "Mamba"]:
        Aen = reps["Llama"][:N, lstar["Llama"]]; Ben = reps[B][:N, lstar[B]]
        same, nmut = unsup_align(Aen, Ben)
        out[B] = {"unsup_same@1": same, "n_mutual_nn": nmut}
        print(f"[Llama -> {B}] UNSUPERVISED (zero anchors): same-sentence@1 = {same:.3f}  "
              f"(mutual-NN matches {nmut}/{N})", flush=True)
    G.write_json("EXP-UNSUP", "EXP-UNSUP.json", G.envelope("EXP-UNSUP", {"N": N}, out, t0))
    print("  wrote results/EXP-UNSUP.json", flush=True)


if __name__ == "__main__":
    main()
