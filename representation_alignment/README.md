# Cross-Model Representation Alignment

Exploratory research on geometric relationships between the hidden representations of
independently trained language models.

## Research questions

- Can paired representations be aligned across model families and architectures?
- How do ridge regression, canonical correlation analysis and orthogonal alignment
  compare under retrieval evaluation?
- Can a linear probe fitted in one representation space be applied in another?
- How does the choice of representation layer affect the observed alignment?

## Methods

The experiments use hidden-state extraction, PCA, orthogonal Procrustes, CCA and
linear probes. Evaluation includes held-out text-group retrieval, multilingual
retrieval, native-probe comparisons, and random or shuffled mapping controls.
Several model families are investigated, including Llama, Qwen, Mamba, Pythia and GPT-2.

The portable example implements paired alignment in reduced spaces. For
corresponding feature matrices A and B, an orthogonal map R is fitted on the
training pairs, so A R approximates B. A source-space probe can then score a target
feature after multiplication by R transpose.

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
| `geom_xmodel.py` | Cross-model retrieval using a ridge map fitted on paired paraphrase groups. |
| `geom_xmodel2.py` | Comparison of ridge regression, PCA/orthogonal Procrustes and CCA for representation alignment. |
| `geom_xmodel3.py` | Representation alignment between Transformer and state-space architectures. |
| `geom_full1.py` | Cross-model sentiment-probe transfer using an alignment fitted to independent text anchors. |
| `geom_full2.py` | Multilingual representation alignment, retrieval and shuffled-pair controls across data splits. |
| `geom_full3.py` | Pairwise representation alignment across model families and architectures. |
| `geom_gpt2_en.py` | English paraphrase alignment of GPT-2 and Pythia with a reference language model. |
| `geom_extcompare.py` | Cached representation comparison using nearest-neighbor overlap, linear CKA, SVCCA and RSA. |
| `geom_probetransport.py` | Exploratory linear-probe transport through paired PCA/orthogonal alignment; includes native and random-map baselines. |
| `geom_unsup.py` | Exploratory unpaired alignment using structural initialization and self-learning Procrustes. Historical experiments did not establish reliable alignment. |
| `geom_unsup_scale.py` | Follow-up scale experiment for unpaired representation alignment. |

## Evaluation limitations

- Some historical experiments select layers using the full stimulus set or normalize
  features before splitting; rigorous independent evaluation requires train-only
  preprocessing and validation-based layer selection.
- Same-sentence retrieval alone does not establish semantic generalization.
- Unpaired self-learning alignment did not establish reliable correspondence in
  the historical setup.
- Probe transfer measures the accessibility of information through a particular
  readout, not knowledge acquisition or improved text generation.
- The cached comparison and probe-transport scripts use an optional
  `FEATURE_CACHE_DIR`; they expect aligned feature arrays named
  `reps_<model>_<task>.npy`. Those arrays and the original helper modules
  (`config.py`, `geom_common.py`, and `geom_para.py`) are not included.
