"""Representation alignment between Transformer and state-space architectures.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time
import numpy as np

import config as C
import geom_common as G
from geom_xmodel import reps_model, A_PATH
from geom_xmodel2 import within_model_lstar, align, split

MAMBA = os.path.join(C.MODELS, "mamba-790m-hf")
GROUPS_F = os.path.join(G.exp_dir("EXP-XMODEL"), "results", "groups.json")


def reps_mamba(path, texts, max_len=64):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda").eval()
    nl = model.config.num_hidden_layers + 1; d = model.config.hidden_size
    out = np.empty((len(texts), nl, d), dtype=np.float16)
    for i, t in enumerate(texts):
        enc = tok(t, return_tensors="pt", truncation=True, max_length=max_len).to("cuda")
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        for li in range(nl):
            out[i, li] = hs[li][0, -1].to(torch.float16).cpu().numpy()
        if i % 120 == 0:
            print(f"  mamba {i}/{len(texts)}", flush=True)
    del model; torch.cuda.empty_cache()
    return out, nl - 1


def main():
    t0 = time.time()
    groups = json.load(open(GROUPS_F))
    sents = [x for g in groups for x in g]; gid = np.repeat(np.arange(len(groups)), 3)
    print(f"[xmodel3] {len(groups)} groups, {len(sents)} sentences", flush=True)

    print("[xmodel3] forwarding A = Llama-3.1-8B (Transformer) ...", flush=True)
    A, La = reps_model(A_PATH, sents)
    print("[xmodel3] forwarding M = Mamba-790m (SSM, batch=1, slow path) ...", flush=True)
    M, Lm = reps_mamba(MAMBA, sents)

    lsA, _ = within_model_lstar(A, gid)
    lsM, aucM = within_model_lstar(M, gid)
    print(f"[xmodel3] own L*: Llama L{lsA}, Mamba L{lsM} (Mamba paraphrase AUC {aucM[lsM]:.2f})", flush=True)

    res = {"lexical_L0": align(A[:, 0, :], M[:, 0, :], gid),
           "functional_ownLstar": align(A[:, lsA, :], M[:, lsM, :], gid)}
    cs = 1.0 / len(split(gid)[1])
    print(f"\n=== Llama (Transformer) <-> Mamba (SSM)   chance same={cs:.3f} ===", flush=True)
    for name, r in res.items():
        print(f"[{name}]", flush=True)
        for k in ["ridge", "procrustes", "cca"]:
            print(f"   {k:11s}: same@1={r[k][0]:.3f}  paraphrase@1={r[k][1]:.3f}", flush=True)

    fun, lex = res["functional_ownLstar"], res["lexical_L0"]
    best = max(fun["ridge"][0], fun["procrustes"][0], fun["cca"][0])
    verdict = ("Cross-architecture alignment meets the exploratory retrieval thresholds"
               if best > lex["procrustes"][0] + 0.1 and fun["procrustes"][1] > 0.05
               else "Exploratory thresholds were not met; further evaluation is needed")
    print(f"\nExploratory check: {verdict}", flush=True)
    out = {"models": {"A": "Llama-3.1-8B (Transformer)", "M": "Mamba-790m (SSM)"},
           "L_star_A": lsA, "L_star_M": lsM, "chance_same": cs, "results": res, "verdict": verdict}
    G.write_json("EXP-XMODEL", "EXP-XARCH.json", G.envelope("EXP-XARCH", {"seed": 0}, out, t0))
    print("  wrote results/EXP-XARCH.json", flush=True)


if __name__ == "__main__":
    main()
