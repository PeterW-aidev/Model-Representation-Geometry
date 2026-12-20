"""Synthetic prototype illustration only; not an image benchmark."""
import numpy as np
from core import procrustes_classify


def main():
    rng = np.random.default_rng(42)
    n_classes, n_features = 8, 16
    prototypes = rng.normal(size=(n_classes, n_features))
    rotation, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
    train_labels = np.repeat(np.arange(n_classes), 20)
    test_labels = np.repeat(np.arange(n_classes), 10)
    train_image = prototypes[train_labels] @ rotation + 0.02 * rng.normal(size=(len(train_labels), n_features))
    test_image = prototypes[test_labels] @ rotation + 0.02 * rng.normal(size=(len(test_labels), n_features))
    predictions = procrustes_classify(train_image, prototypes[train_labels],
                                      test_image, prototypes, K=7)
    accuracy = float(np.mean(predictions == test_labels))
    print(f"Synthetic prototype accuracy: {accuracy:.4f}")
    print("This is a controlled array example, not a DINO/Llama result.")
    assert accuracy > 0.9


if __name__ == "__main__":
    main()
