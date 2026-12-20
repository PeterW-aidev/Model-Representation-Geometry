"""Array-only visual-to-text prototype classifier.

The classification function was extracted from the original
experiments/geom_dino_procrustes.py. Inputs are feature arrays rather
than images or model identifiers.
"""
import numpy as np
from sklearn.decomposition import PCA
from scipy.linalg import orthogonal_procrustes

SEED = 0


def procrustes_classify(Dtr, Ytr, Dte, protos, K):
    """Fit Procrustes (DINO->text) on train pairs; classify test by nearest prototype.

    Dtr,Dte: image feats. Ytr: per-train-image text target. protos: [C,d] candidate
    class-name vectors. All in raw space; we unit + PCA + rotate inside.
    """
    muD = Dtr.mean(0); muY = Ytr.mean(0)
    uDtr = (Dtr - muD) / (np.linalg.norm(Dtr - muD, axis=1, keepdims=True) + 1e-9)
    uYtr = (Ytr - muY) / (np.linalg.norm(Ytr - muY, axis=1, keepdims=True) + 1e-9)
    Kx = int(min(K, uDtr.shape[0] - 1, uDtr.shape[1], len(np.unique(Ytr, axis=0)) - 1))
    Kx = max(Kx, 2)
    px = PCA(Kx, random_state=SEED).fit(uDtr)
    py = PCA(Kx, random_state=SEED).fit(uYtr)
    R, _ = orthogonal_procrustes(px.transform(uDtr), py.transform(uYtr))
    uDte = (Dte - muD) / (np.linalg.norm(Dte - muD, axis=1, keepdims=True) + 1e-9)
    Z = px.transform(uDte) @ R
    uP = (protos - muY) / (np.linalg.norm(protos - muY, axis=1, keepdims=True) + 1e-9)
    P = py.transform(uP)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
    return (Z @ P.T).argmax(1)              # predicted prototype index per test image
