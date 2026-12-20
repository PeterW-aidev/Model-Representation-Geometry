# Cross-Modal Feature Transfer

Exploratory research on geometric alignment between frozen vision encoders and
language representations, and transfer of task probes between visual encoders.

## Research questions

- Can vision features be aligned with text class-name representations using a
  compact linear map?
- How does a closed-form orthogonal map compare with learned regression bridges?
- Can an image-classification probe trained on one encoder operate on another
  encoder's representations when paired features are available?

## Methods

The selected scripts explore DINOv3 and Llama embeddings using ridge regression,
an MLP and PCA/orthogonal Procrustes, with nearest-prototype classification.
A separate DINOv2/CLIP experiment compares a transferred detector probe with a
native probe, an unaligned baseline and a random rotation.

The standalone example reproduces the computational structure of the
visual-to-text prototype map using synthetic embeddings.

## Run the small CPU example

From this repository's root, use a Python environment with the listed dependencies:

```bash
python -m pip install -r requirements.txt
python demo.py
```

The example uses synthetic arrays to exercise the mathematical implementation.
It is not an empirical result from a language model or vision benchmark.

## Scope of this repository

This is a curated public research-code subset, not the full historical training environment.
`core.py` and `demo.py` are portable examples adapted from the selected methods.
`experiments/` contains cleaned research-script snapshots; their original model-loading,
cache management and experimental workflow are retained for inspection. Some external
helpers, model weights, cached activations and results are not distributed, so these
snapshots are not advertised as directly reproducible. The indicative
`requirements-experiments.txt` lists major packages, not a verified environment lockfile.
No historical benchmark scores are claimed here.

## Selected research scripts

| File in `experiments/` | Purpose |
| --- | --- |
| `geom_dino.py` | Visual-to-text feature mapping using ridge regression and an MLP on paired image features and class-name embeddings. |
| `geom_dino_procrustes.py` | Visual-to-text prototype classification using paired PCA and orthogonal Procrustes without gradient-based adapter training. |
| `geom_forgery.py` | Cross-encoder image classification probes for synthetic-image detection, with alignment, native, random-map and direct baselines. |

## Evaluation limitations

- The historical DINO experiments select the best layer from evaluation results.
  A validation set and additional independent seeds are required for a rigorous
  estimate.
- The detector experiment uses global feature centering before data splits;
  strict inductive evaluation should instead fit preprocessing on the training
  data only.
- Paired frozen-encoder features are required. These experiments do not establish
  that a text-only language model independently acquires visual perception.
- The vision-language scripts use optional `RESEARCH_ROOT`, `DINO_ID` and
  `LLAMA_MODEL` settings. Original model weights and datasets are not bundled.
  The detector snapshot also references the original undistributed
  `config.py` and `geom_common.py` helpers.
