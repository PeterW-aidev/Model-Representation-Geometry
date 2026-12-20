"""Multilingual representation alignment, retrieval and shuffled-pair controls across data splits.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time, hashlib
import numpy as np

import config as C
import geom_common as G
from geom_xmodel import reps_model, unit, A_PATH
from geom_xmodel2 import within_model_lstar
from geom_xmodel3 import reps_mamba, MAMBA
from sklearn.decomposition import PCA
from scipy.linalg import orthogonal_procrustes

QWEN = os.path.join(C.MODELS, "Qwen2.5-1.5B")
EXP_ID = "EXP-FULL2"
N = 200
K = 128
SEED = 0
N_SPLITS = 20
LANGS = ["en", "fr", "de"]


def load_parallel(n):
    from datasets import load_dataset
    cols = {lang: [s.strip() for s in load_dataset("stsb_multi_mt", name=lang, split="train")["sentence1"]]
            for lang in LANGS}
    idx = [i for i in range(len(cols["en"])) if 5 <= len(cols["en"][i].split()) <= 15][:n]
    return [[cols[l][i] for i in idx] for l in LANGS]      # [en_list, fr_list, de_list]


def get_reps_cached(name, kind, path, texts):
    h = hashlib.sha1("|".join(texts).encode()).hexdigest()[:12]
    f = os.path.join(G.exp_dir(EXP_ID), "results", f"reps_{name}_{h}.npy")
    if os.path.exists(f):
        return np.load(f)
    R = reps_mamba(path, texts)[0] if kind == "mamba" else reps_model(path, texts)[0]
    np.save(f, R); return R


def san(Z):
    return unit(np.nan_to_num(Z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))


def retr_same(Ac, Bc):
    S = unit(Ac) @ unit(Bc).T
    return float(np.mean(S.argmax(1) == np.arange(len(Ac))))


def align_eval(A_en, B_en, A_other, B_other, rng, n_anchor=None, shuffle=False):
    """fit Procrustes on en anchors (train groups), eval same + cross-lingual on test."""
    ng = len(A_en); idx = rng.permutation(ng); ntr = int(0.7 * ng)
    tr, te = idx[:ntr], idx[ntr:]
    if n_anchor is not None:
        tr = tr[:n_anchor]
    Aen, Ben = san(A_en), san(B_en)
    k = min(K, len(tr) - 1)                               # PCA dim can't exceed #anchors-1
    pa, pb = PCA(k).fit(Aen[tr]), PCA(k).fit(Ben[tr])
    src = pa.transform(Aen[tr])
    tgt = pb.transform(Ben[tr])
    if shuffle:
        tgt = tgt[rng.permutation(len(tgt))]            # mis-paired anchors -> null
    Rm, _ = orthogonal_procrustes(src, tgt)
    # same-sentence en<->en on test
    same = retr_same(pa.transform(Aen[te]) @ Rm, pb.transform(Ben[te]))
    # cross-lingual: A en -> B other-language (fr), test
    Ao, Bo = san(A_other), san(B_other)
    cross = retr_same(pa.transform(Ao[te]) @ Rm, pb.transform(Bo[te]))
    return same, cross


def main():
    t0 = time.time()
    en, fr, de = load_parallel(N)
    texts = en + fr + de                                  # [en(N), fr(N), de(N)]
    gid = np.tile(np.arange(N), 3)
    print(f"[full2] {N} parallel meaning-groups x 3 langs = {len(texts)} sentences", flush=True)

    MODELS = [("Llama", A_PATH, "hf"), ("Qwen", QWEN, "hf"), ("Mamba", MAMBA, "mamba")]
    reps, lstar = {}, {}
    for name, path, kind in MODELS:
        print(f"[full2] reps {name} ...", flush=True)
        R = get_reps_cached(name, kind, path, texts)
        ls, auc = within_model_lstar(R, gid)             # cross-lingual occupancy peak
        reps[name], lstar[name] = R, ls
        print(f"   {name}: cross-lingual L*={ls}  (AUC L0={auc[0]:.2f} -> peak {auc[ls]:.2f})", flush=True)

    # ---- cross-model rigor: Llama -> {Qwen, Mamba} ----
    out = {"cross_lingual_Lstar": lstar, "N": N, "results": {}}
    for B in ["Qwen", "Mamba"]:
        lsA, lsB = lstar["Llama"], lstar[B]
        Aen, Ben = reps["Llama"][:N, lsA], reps[B][:N, lsB]
        Afr, Bfr = reps["Llama"][N:2*N, lsA], reps[B][N:2*N, lsB]
        sims, crs, nulls = [], [], []
        for s in range(N_SPLITS):
            rng = np.random.default_rng(s)
            sm, cr = align_eval(Aen, Ben, Afr, Bfr, rng)
            sm0, _ = align_eval(Aen, Ben, Afr, Bfr, np.random.default_rng(s), shuffle=True)
            sims.append(sm); crs.append(cr); nulls.append(sm0)
        sims, crs, nulls = map(np.array, (sims, crs, nulls))
        # anchor efficiency
        anchors = [5, 10, 20, 40, 80, int(0.7 * N)]
        eff = []
        for na in anchors:
            v = np.mean([align_eval(Aen, Ben, Afr, Bfr, np.random.default_rng(s), n_anchor=na)[0]
                         for s in range(8)])
            eff.append(float(v))
        out["results"][B] = {
            "same_sentence_mean": float(sims.mean()), "same_sentence_ci": [float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))],
            "cross_lingual_mean": float(crs.mean()), "cross_lingual_ci": [float(np.percentile(crs, 2.5)), float(np.percentile(crs, 97.5))],
            "null_same_mean": float(nulls.mean()), "anchors": anchors, "anchor_efficiency": eff}
        print(f"\n[Llama -> {B}]  (chance same ~{1.0/int(0.3*N):.3f})", flush=True)
        print(f"   same-sentence@1  = {sims.mean():.3f}  95%CI[{np.percentile(sims,2.5):.3f},{np.percentile(sims,97.5):.3f}]  | NULL {nulls.mean():.3f}", flush=True)
        print(f"   cross-lingual@1 (en_A->fr_B) = {crs.mean():.3f}  95%CI[{np.percentile(crs,2.5):.3f},{np.percentile(crs,97.5):.3f}]", flush=True)
        print(f"   anchor-efficiency same@1 vs {anchors}: {[round(e,2) for e in eff]}", flush=True)

    G.write_json(EXP_ID, "EXP-FULL2.json", G.envelope(EXP_ID, {"seed": SEED, "N": N, "K": K, "splits": N_SPLITS}, out, t0))

    # figure: anchor efficiency + within-model occupancy note
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for B, c in [("Qwen", "#0F4D92"), ("Mamba", "#B64342")]:
        r = out["results"][B]
        ax.plot(r["anchors"], r["anchor_efficiency"], "-o", ms=4, color=c, label=f"Llama->{B} same@1")
        ax.axhline(r["null_same_mean"], color=c, ls=":", alpha=0.5)
    ax.set_xlabel("# anchor pairs used to fit the rotation"); ax.set_ylabel("cross-model same-sentence@1")
    ax.set_title("Anchor-efficiency (parallel sentences) — toward unsupervised"); ax.legend(fontsize=8)
    fig.tight_layout(); o = os.path.join(G.exp_dir(EXP_ID), "figs", "full2_anchors.png")
    fig.savefig(o, dpi=140, bbox_inches="tight"); plt.close(fig)
    print("  wrote results/EXP-FULL2.json + figs/full2_anchors.png", flush=True)


if __name__ == "__main__":
    main()
