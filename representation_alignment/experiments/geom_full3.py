"""Pairwise representation alignment across model families and architectures.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time, hashlib
import numpy as np

import config as C
import geom_common as G
from geom_xmodel import reps_model, unit, A_PATH
from geom_xmodel2 import within_model_lstar
from geom_xmodel3 import reps_mamba, MAMBA
from geom_full2 import load_parallel, align_eval, N

QWEN = os.path.join(C.MODELS, "Qwen2.5-1.5B")
PYTHIA = os.path.join(C.MODELS, "pythia-1.4b")
GPT2 = os.path.join(C.MODELS, "gpt2-large")
CACHE_DIR = os.path.join(G.exp_dir("EXP-FULL2"), "results")   # reuse Full-2 cache
MODELS = [("Llama", A_PATH, "inner"), ("Qwen", QWEN, "inner"), ("Mamba", MAMBA, "mamba"),
          ("Pythia", PYTHIA, "full"), ("GPT2", GPT2, "full")]


def reps_full(path, texts, batch=16, max_len=64):
    """generic last-token hidden states via full CausalLM (works for GPTNeoX, GPT-2, ...)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda").eval()
    out = None
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len).to("cuda")
        last = enc["attention_mask"].sum(1) - 1
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        if out is None:
            out = np.empty((len(texts), len(hs), hs[0].shape[-1]), dtype=np.float16)
        for li in range(len(hs)):
            h = hs[li]
            out[s:s + batch, li] = h[torch.arange(h.shape[0]), last].to(torch.float16).cpu().numpy()
    del model; torch.cuda.empty_cache()
    return out


def get_reps(name, kind, path, texts):
    h = hashlib.sha1("|".join(texts).encode()).hexdigest()[:12]
    f = os.path.join(CACHE_DIR, f"reps_{name}_{h}.npy")
    if os.path.exists(f):
        return np.load(f)
    if kind == "mamba":
        R = reps_mamba(path, texts)[0]
    elif kind == "inner":
        R = reps_model(path, texts)[0]
    else:
        R = reps_full(path, texts)
    np.save(f, R); return R


def main():
    t0 = time.time()
    en, fr, de = load_parallel(N)
    texts = en + fr + de; gid = np.tile(np.arange(N), 3)
    names = [m[0] for m in MODELS]
    reps, lstar = {}, {}
    for name, path, kind in MODELS:
        print(f"[full3] reps {name} ...", flush=True)
        R = get_reps(name, kind, path, texts)
        ls, auc = within_model_lstar(R, gid)
        reps[name], lstar[name] = R, ls
        print(f"   {name}: cross-lingual L*={ls} (AUC {auc[ls]:.2f}, {R.shape[1]-1} layers)", flush=True)

    M = len(names)
    same = np.full((M, M), np.nan); cross = np.full((M, M), np.nan)
    for i, A in enumerate(names):
        for j, B in enumerate(names):
            if i == j:
                same[i, j] = cross[i, j] = 1.0; continue
            Aen, Ben = reps[A][:N, lstar[A]], reps[B][:N, lstar[B]]
            Afr, Bfr = reps[A][N:2*N, lstar[A]], reps[B][N:2*N, lstar[B]]
            sv = [align_eval(Aen, Ben, Afr, Bfr, np.random.default_rng(s)) for s in range(8)]
            same[i, j] = float(np.mean([s for s, c in sv]))
            cross[i, j] = float(np.mean([c for s, c in sv]))
        print(f"   row {A} done", flush=True)

    out = {"models": names, "L_star": lstar, "same_sentence_matrix": same.tolist(),
           "cross_lingual_matrix": cross.tolist(), "chance_same": 1.0 / int(0.3 * N)}
    G.write_json("EXP-FULL3", "EXP-FULL3.json", G.envelope("EXP-FULL3", {"N": N}, out, t0))
    off = same[~np.eye(M, dtype=bool)]
    print(f"\n=== UNIVERSALITY MATRIX (same-sentence@1, chance {1.0/int(0.3*N):.3f}) ===", flush=True)
    print("        " + "  ".join(f"{n[:6]:>6}" for n in names), flush=True)
    for i, A in enumerate(names):
        print(f"{A[:7]:>7} " + "  ".join(f"{same[i,j]:6.2f}" for j in range(M)), flush=True)
    print(f"\noff-diagonal same@1: mean={off.mean():.3f}  min={off.min():.3f}  max={off.max():.3f}", flush=True)
    print(f"cross-lingual off-diagonal mean = {cross[~np.eye(M,dtype=bool)].mean():.3f}", flush=True)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, Mx, ttl in [(axes[0], same, "same-sentence@1"), (axes[1], cross, "cross-lingual@1 (en->fr)")]:
        im = ax.imshow(Mx, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(M)); ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_yticks(range(M)); ax.set_yticklabels(names)
        for i in range(M):
            for j in range(M):
                ax.text(j, i, f"{Mx[i,j]:.2f}", ha="center", va="center",
                        color="white" if Mx[i, j] < 0.6 else "black", fontsize=8)
        ax.set_title(f"Universality matrix: {ttl}"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); o = os.path.join(G.exp_dir("EXP-FULL3"), "figs", "universality_matrix.png")
    fig.savefig(o, dpi=140, bbox_inches="tight"); plt.close(fig)
    print("  wrote results/EXP-FULL3.json + figs/universality_matrix.png", flush=True)


if __name__ == "__main__":
    main()
