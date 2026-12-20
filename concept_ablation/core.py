"""CPU-only class-mean subspace analysis.

The discriminant function is extracted from experiments/geom_ablate.py.
The separate projection helper implements its orthogonal projection formula.
"""
import numpy as np


def discriminant(reps_layer, y, k):
    """top-k orthonormal class-mean directions at one layer (from given rows)."""
    cls = sorted(set(y.tolist())); mus = np.stack([reps_layer[y == c].mean(0) for c in cls])
    mus = mus - mus.mean(0, keepdims=True)
    # PCA of class means -> top k
    Uc, S, Vt = np.linalg.svd(mus, full_matrices=False)
    B = Vt[:k].T  # [d,k]
    q, _ = np.linalg.qr(B)
    return q[:, :k]


def project_out(features, basis):
    """Remove the component in an orthonormal column basis."""
    features = np.asarray(features)
    basis = np.asarray(basis)
    return features - (features @ basis) @ basis.T
