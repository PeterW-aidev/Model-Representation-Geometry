"""Synthetic linear-algebra check; not a language-model intervention study."""
import numpy as np
from core import discriminant, project_out


def main():
    rng = np.random.default_rng(42)
    # Generic two-class synthetic observations.
    labels = np.repeat([0, 1], 60)
    features = rng.normal(size=(120, 10))
    features[:, 0] += 3 * (2 * labels - 1)
    basis = discriminant(features, labels, k=1)
    sample = rng.normal(size=(30, 10))
    residual = project_out(sample, basis)
    error = float(np.max(np.abs(residual @ basis)))
    print(f"Residual projection along selected basis: {error:.3e}")
    assert error < 1e-10
    print("Projection identity verified on synthetic features.")


if __name__ == "__main__":
    main()
