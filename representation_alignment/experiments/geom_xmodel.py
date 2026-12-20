"""Cross-model retrieval using a ridge map fitted on paired paraphrase groups.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, re, json, time
import numpy as np

import config as C
import geom_common as G
from sklearn.linear_model import Ridge

A_PATH = C.MODEL_PATH
B_PATH = os.path.join(C.MODELS, "Qwen2.5-1.5B")
SEED = 0
N_SEEDS = 500
N_GROUPS = 180


def build_groups():
    import geom_para as P  # Original paraphrase-generation helper; not distributed.
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    ds = load_dataset("sentence-transformers/stsb", split="train")
    seeds, seen = [], set()
    for s in ds["sentence1"]:
        s = s.strip()
        if 6 <= len(s.split()) <= 12 and s.lower() not in seen:
            seen.add(s.lower()); seeds.append(s)
    seeds = seeds[:N_SEEDS]
    gen = P.generate(seeds)
    mini = SentenceTransformer(C.EMB_MODEL, device="cuda")
    groups = []
    for s in seeds:
        cand = [p for p in gen[s] if len(p.split()) >= 3 and p.lower() != s.lower()]
        if len(cand) < 2:
            continue
        p1, p2 = cand[0], cand[1]
        e = mini.encode([s, p1, p2])
        sim = lambda a, b: float(np.dot(e[a], e[b]) / (np.linalg.norm(e[a]) * np.linalg.norm(e[b]) + 1e-9))
        if (sim(0, 1) >= P.SEM_MIN and sim(0, 2) >= P.SEM_MIN and P.lex_jac(s, p1) <= P.LEX_MAX
                and P.lex_jac(s, p2) <= P.LEX_MAX and P.lex_jac(p1, p2) <= P.LEX_MAX):
            groups.append([s, p1, p2])
        if len(groups) >= N_GROUPS:
            break
    return groups


def reps_model(model_path, texts, batch=8, max_len=64):
    """last-token hidden states at every layer for an arbitrary CausalLM. -> [n, L+1, d]"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16).model.to("cuda").eval()
    nl = model.config.num_hidden_layers + 1
    d = model.config.hidden_size
    out = np.empty((len(texts), nl, d), dtype=np.float16)
    for s in range(0, len(texts), batch):
        enc = tok(texts[s:s + batch], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=True).to("cuda")
        last = enc["attention_mask"].sum(1) - 1
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        for li in range(nl):
            h = hs[li]
            out[s:s + batch, li] = h[torch.arange(h.shape[0]), last].to(torch.float16).cpu().numpy()
    del model; torch.cuda.empty_cache()
    return out, nl - 1


def unit(X):
    X = X - X.mean(0, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def evaluate(A, B, gid, rng):
    """linear map A->B on train groups; retrieval on held-out groups."""
    A, B = unit(A.astype(np.float32)), unit(B.astype(np.float32))
    ug = np.unique(gid); rng.shuffle(ug)
    ntr = int(0.7 * len(ug)); trg = set(ug[:ntr].tolist())
    tr = np.array([i for i in range(len(gid)) if gid[i] in trg])
    te = np.array([i for i in range(len(gid)) if gid[i] not in trg])
    R = Ridge(alpha=100.0).fit(A[tr], B[tr])
    Bhat = unit(R.predict(A[te])); Bte = B[te]; gte = gid[te]
    S = Bhat @ Bte.T                                   # cosine sims
    same1 = float(np.mean(S.argmax(1) == np.arange(len(te))))
    # paraphrase: nearest OTHER sentence shares the group
    np.fill_diagonal(S, -2)
    nn = S.argmax(1)
    para1 = float(np.mean(gte[nn] == gte))
    chance_same = 1.0 / len(te)
    chance_para = float(np.mean([(np.sum(gte == g) - 1) / (len(te) - 1) for g in gte]))
    return same1, para1, chance_same, chance_para, len(te)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    print("[xmodel] regenerating paraphrase triplets (deterministic) ...", flush=True)
    groups = build_groups()
    sents = [x for g in groups for x in g]
    gid = np.repeat(np.arange(len(groups)), 3)
    print(f"[xmodel] {len(groups)} groups, {len(sents)} sentences", flush=True)

    print("[xmodel] forwarding through A = Llama-3.1-8B ...", flush=True)
    A, La = reps_model(A_PATH, sents)
    print("[xmodel] forwarding through B = Qwen2.5-1.5B ...", flush=True)
    B, Lb = reps_model(B_PATH, sents)
    la_func, lb_func = round(0.75 * La), round(0.75 * Lb)
    print(f"[xmodel] A layers={La} (func L{la_func}), B layers={Lb} (func L{lb_func})", flush=True)

    res = {}
    for name, (la, lb) in {"lexical_L0": (0, 0), "functional_Lstar": (la_func, lb_func)}.items():
        s1, p1, cs, cp, nte = evaluate(A[:, la, :], B[:, lb, :], gid, np.random.default_rng(SEED))
        res[name] = {"same_sentence@1": s1, "paraphrase@1": p1,
                     "chance_same": cs, "chance_para": cp, "n_test": nte}
        print(f"  [{name}] same-sentence@1={s1:.3f} (chance {cs:.3f}) | "
              f"paraphrase@1={p1:.3f} (chance {cp:.3f})", flush=True)

    lex, fun = res["lexical_L0"], res["functional_Lstar"]
    verdict = ("Selected hidden layers meet the exploratory retrieval thresholds"
               if fun["same_sentence@1"] > lex["same_sentence@1"] + 0.1
               and fun["paraphrase@1"] > fun["chance_para"] + 0.1
               else "Exploratory retrieval thresholds were not met")
    print(f"\nExploratory check: {verdict}", flush=True)
    out = {"models": {"A": "Llama-3.1-8B", "B": "Qwen2.5-1.5B"}, "n_groups": len(groups),
           "results": res, "verdict": verdict}
    G.write_json("EXP-XMODEL", "EXP-XMODEL.json", G.envelope("EXP-XMODEL", {"seed": SEED}, out, t0))
    print("  wrote results/EXP-XMODEL.json", flush=True)


if __name__ == "__main__":
    main()
