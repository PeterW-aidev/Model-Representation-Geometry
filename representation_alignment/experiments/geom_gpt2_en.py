"""English paraphrase alignment of GPT-2 and Pythia with a reference language model.

Research snapshot; see the repository README for prerequisites and limitations.
"""
import os, json, time
import numpy as np
import geom_common as G
from geom_xmodel import reps_model, A_PATH
from geom_xmodel2 import within_model_lstar, align
from geom_full3 import reps_full, GPT2, PYTHIA

GROUPS_F = os.path.join(G.exp_dir("EXP-XMODEL"), "results", "groups.json")


def main():
    t0 = time.time()
    groups = json.load(open(GROUPS_F))
    sents = [x for g in groups for x in g]; gid = np.repeat(np.arange(len(groups)), 3)
    A = reps_model(A_PATH, sents)[0]
    out = {}
    for name, path in [("GPT2", GPT2), ("Pythia", PYTHIA)]:
        print(f"[gpt2_en] forwarding {name} ...", flush=True)
        B = reps_full(path, sents)
        lsA, _ = within_model_lstar(A, gid); lsB, aucB = within_model_lstar(B, gid)
        r = align(A[:, lsA, :], B[:, lsB, :], gid)
        out[name] = {"L_star": lsB, "paraphrase_AUC": float(aucB[lsB]),
                     "same@1_procrustes": r["procrustes"][0], "paraphrase@1_procrustes": r["procrustes"][1]}
        print(f"[Llama <-> {name}] EN paraphrases: {name} own L*={lsB} (paraphrase AUC {aucB[lsB]:.2f}); "
              f"align same@1={r['procrustes'][0]:.3f}  paraphrase@1={r['procrustes'][1]:.3f}", flush=True)
    G.write_json("EXP-FULL3", "EXP-GPT2-EN.json", G.envelope("EXP-GPT2EN", {}, out, t0))
    print("  wrote results/EXP-GPT2-EN.json", flush=True)


if __name__ == "__main__":
    main()
