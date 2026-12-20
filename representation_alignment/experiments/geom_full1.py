"""Cross-model sentiment-probe transfer using an alignment fitted to independent text anchors.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time
import numpy as np

import config as C
import geom_common as G
from geom_xmodel import reps_model, unit, A_PATH
from geom_xmodel2 import within_model_lstar, split
from geom_xmodel3 import reps_mamba, MAMBA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from scipy.linalg import orthogonal_procrustes

QWEN = os.path.join(C.MODELS, "Qwen2.5-1.5B")
GROUPS_F = os.path.join(G.exp_dir("EXP-XMODEL"), "results", "groups.json")
N_TASK = 200          # per sentiment class
K = 128
SEED = 0


def load_sst(n_per):
    from datasets import load_dataset
    ds = load_dataset("stanfordnlp/sst2", split="train")
    pos = [s.strip() for s, l in zip(ds["sentence"], ds["label"]) if l == 1 and 4 <= len(s.split()) <= 30]
    neg = [s.strip() for s, l in zip(ds["sentence"], ds["label"]) if l == 0 and 4 <= len(s.split()) <= 30]
    sents = pos[:n_per] + neg[:n_per]
    y = np.array([1] * n_per + [0] * n_per)
    return sents, y


def get_reps(kind, path, texts):
    return reps_mamba(path, texts) if kind == "mamba" else reps_model(path, texts)


def transfer(Aal, Bal, At, Bt, y):
    """rotation on align reps; probe-transfer on task reps. returns acc dict."""
    san = lambda Z: unit(np.nan_to_num(Z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
    Aal, Bal, At, Bt = san(Aal), san(Bal), san(At), san(Bt)
    pa, pb = PCA(K).fit(Aal), PCA(K).fit(Bal)
    Rm, _ = orthogonal_procrustes(pa.transform(Aal), pb.transform(Bal))
    Ac = pa.transform(At) @ Rm           # A task -> common (PCA_B) space
    Bc = pb.transform(Bt)
    tr, te = split_task(len(y))
    clfA = LogisticRegression(max_iter=2000).fit(Ac[tr], y[tr])
    clfB = LogisticRegression(max_iter=2000).fit(Bc[tr], y[tr])
    return {"native_A": float(clfA.score(Ac[te], y[te])),
            "native_B": float(clfB.score(Bc[te], y[te])),
            "transfer_A2B": float(clfA.score(Bc[te], y[te])),
            "transfer_B2A": float(clfB.score(Ac[te], y[te]))}


def split_task(n):
    idx = np.random.default_rng(SEED).permutation(n)
    return idx[:int(0.7 * n)], idx[int(0.7 * n):]


def main():
    t0 = time.time()
    groups = json.load(open(GROUPS_F))
    align = [x for g in groups for x in g]
    gid = np.repeat(np.arange(len(groups)), 3)
    task, y = load_sst(N_TASK)
    texts = align + task
    na = len(align)
    print(f"[full1] {len(align)} paraphrase (align) + {len(task)} SST (task) sentences", flush=True)

    import hashlib
    htxt = hashlib.sha1("|".join(texts).encode()).hexdigest()[:12]
    MODELS = [("Llama", A_PATH, "hf"), ("Qwen", QWEN, "hf"), ("Mamba", MAMBA, "mamba")]
    reps, lstar = {}, {}
    for name, path, kind in MODELS:
        cf = os.path.join(G.exp_dir("EXP-FULL1"), "results", f"reps_{name}_{htxt}.npy")
        if os.path.exists(cf):
            print(f"[full1] loading cached {name} reps", flush=True); R = np.load(cf)
        else:
            print(f"[full1] forwarding {name} ...", flush=True)
            R, _ = get_reps(kind, path, texts); np.save(cf, R)
        ls, _ = within_model_lstar(R[:na], gid)
        reps[name], lstar[name] = R, ls
        print(f"   {name} own paraphrase-L* = {ls}", flush=True)

    # the task (sentiment) may live at a different depth than paraphrase-L* -> sweep
    # relative depth; rotation still fit task-blind on paraphrases AT THAT layer.
    nlayers = {nm: reps[nm].shape[1] - 1 for nm in reps}
    fracs = np.round(np.linspace(0.1, 0.95, 18), 3)
    sweep = {B: {"frac": [], "native_B": [], "transfer": []} for B in ["Qwen", "Mamba"]}
    lex = {}
    for B in ["Qwen", "Mamba"]:
        r0 = transfer(reps["Llama"][:na, 0], reps[B][:na, 0], reps["Llama"][na:, 0], reps[B][na:, 0], y)
        lex[B] = r0["transfer_A2B"]
        for f in fracs:
            laA, laB = round(f * nlayers["Llama"]), round(f * nlayers[B])
            r = transfer(reps["Llama"][:na, laA], reps[B][:na, laB],
                         reps["Llama"][na:, laA], reps[B][na:, laB], y)
            sweep[B]["frac"].append(float(f)); sweep[B]["native_B"].append(r["native_B"])
            sweep[B]["transfer"].append(r["transfer_A2B"])

    out = {}
    for B in ["Qwen", "Mamba"]:
        t = np.array(sweep[B]["transfer"]); nb = np.array(sweep[B]["native_B"]); i = int(t.argmax())
        out[B] = {"best_transfer": float(t[i]), "best_frac": sweep[B]["frac"][i],
                  "native_B_at_best": float(nb[i]), "lexical_L0_transfer": float(lex[B]),
                  "best_native_B": float(nb.max())}
        print(f"\n[Llama -> {B}] best observed transfer (exploratory depth sweep) = {t[i]:.3f} @depth {sweep[B]['frac'][i]:.2f}  "
              f"(native_B there {nb[i]:.3f}; lexical L0 {lex[B]:.3f}; chance 0.5)", flush=True)

    res = {"task": "SST-2 sentiment", "n_task": len(task), "sweep": sweep, "summary": out, "chance": 0.5}
    G.write_json("EXP-FULL1", "EXP-FULL1.json", G.envelope("EXP-FULL1", {"seed": SEED, "K": K}, res, t0))
    ok = all(out[B]["best_transfer"] > 0.62 and out[B]["best_transfer"] > out[B]["lexical_L0_transfer"] + 0.08
             for B in ["Qwen", "Mamba"])
    print(f"\nExploratory check: {'Both target models meet the exploratory transfer thresholds' if ok else 'transfer weak / inconclusive'}", flush=True)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for B, c in [("Qwen", "#0F4D92"), ("Mamba", "#B64342")]:
        ax.plot(sweep[B]["frac"], sweep[B]["transfer"], "-o", ms=3, color=c, label=f"Llama->{B} transfer")
        ax.plot(sweep[B]["frac"], sweep[B]["native_B"], "--", color=c, alpha=0.5, label=f"{B} native")
    ax.axhline(0.5, color="gray", ls=":"); ax.set_xlabel("relative depth"); ax.set_ylabel("SST-2 sentiment accuracy")
    ax.set_title("Cross-model probe transfer (rotation fitted on paraphrases)"); ax.legend(fontsize=7)
    fig.tight_layout(); o = os.path.join(G.exp_dir("EXP-FULL1"), "figs", "full1_transfer.png")
    fig.savefig(o, dpi=140, bbox_inches="tight"); plt.close(fig)
    print("  wrote results/EXP-FULL1.json + figs/full1_transfer.png", flush=True)


if __name__ == "__main__":
    main()
