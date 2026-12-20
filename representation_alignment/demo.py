"""Synthetic illustration only; not a language-model benchmark."""
import numpy as np
from core import evaluate_probe_transfer, cka

def main():
    rng = np.random.default_rng(42)
    latent = rng.normal(size=(600, 12))
    qa, _ = np.linalg.qr(rng.normal(size=(24, 12)))
    qb, _ = np.linalg.qr(rng.normal(size=(32, 12)))
    source = latent @ qa.T + 0.01 * rng.normal(size=(600, 24))
    target = latent @ qb.T + 0.01 * rng.normal(size=(600, 32))
    labels = (latent[:, 0] + 0.5 * latent[:, 1] > 0).astype(int)
    train, test = slice(0, 400), slice(400, None)
    metrics = evaluate_probe_transfer(
        source[train], target[train], labels[train],
        source[test], target[test], labels[test], rank=12)
    print("Synthetic paired features (not LLM results):")
    for name, value in metrics.items():
        print(f"{name:20s}: {value:.4f}")
    print(f"linear CKA: {cka(source[test], target[test]):.4f}")
    assert metrics["transported"] > 0.85

if __name__ == "__main__":
    main()
