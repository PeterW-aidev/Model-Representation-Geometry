"""Follow-up scale experiment for unpaired representation alignment.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, time
import numpy as np

import config as C
import geom_common as G
from geom_xmodel import reps_model, A_PATH
from geom_unsup import unsup_align

QWEN = os.path.join(C.MODELS, "Qwen2.5-1.5B")
NBIG = 3000
LA, LB = 8, 11           # Llama / Qwen paraphrase-L* from earlier


def main():
    t0 = time.time()
    from datasets import load_dataset
    ds = load_dataset("sentence-transformers/stsb", split="train")
    seen, sents = set(), []
    for s in list(ds["sentence1"]) + list(ds["sentence2"]):
        s = s.strip()
        if 5 <= len(s.split()) <= 20 and s.lower() not in seen:
            seen.add(s.lower()); sents.append(s)
        if len(sents) >= NBIG:
            break
    print(f"[unsup-scale] {len(sents)} sentences", flush=True)
    h = str(len(sents))
    cf = os.path.join(G.exp_dir("EXP-UNSUP"), "results", f"scale_{{}}_{h}.npy")
    def reps(name, path):
        f = cf.format(name)
        if os.path.exists(f): return np.load(f)
        R = reps_model(path, sents)[0]; np.save(f, R); return R
    print("[unsup-scale] forwarding Llama ...", flush=True); A = reps("Llama", A_PATH)[:, LA]
    print("[unsup-scale] forwarding Qwen ...", flush=True); B = reps("Qwen", QWEN)[:, LB]

    for k in [100, 200]:
        same, nmut = unsup_align(A, B, k=k, iters=60)
        print(f"[Llama->Qwen] UNSUPERVISED n={len(sents)} k={k}: same@1={same:.3f}  "
              f"(mutual-NN {nmut}/{len(sents)}; chance {1.0/len(sents):.4f})", flush=True)
    G.write_json("EXP-UNSUP", "EXP-UNSUP-SCALE.json",
                 G.envelope("EXP-UNSUP", {"n": len(sents)}, {"note": "see stdout"}, t0))
    print("  done", flush=True)


if __name__ == "__main__":
    main()
